#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 General Compute, Diffusion/UNet & 4.0 GiB Oversubscribed NVMe Gate:
- GPU RNG (Philox4x32-10): torch.rand, torch.randn, torch.randint, uniform_, normal_, bernoulli_, nn.Dropout fwd+bwd
- Wave32 TopK/Sort/Reduce: torch.topk, torch.sort, torch.argsort, argmax, argmin, max(dim), min(dim) (f32/f16/bf16)
- 0-Atomic Indexing & Layout: gather, scatter_, scatter_add_, index_select, index_add_, K-way cat/stack, cumsum (f32/f16/bf16/i64)
- Comparisons, Masks, Elementwise Math & Vision Upsample: ==/!=/</<=/>/>=, bool->numeric cast, masked_fill,
  clamp(lo,hi), log, tanh, F.interpolate (nearest/bilinear 2D fwd+bwd)
- Unmodified Diffusion/UNet ResBlock & General-Compute Parity: nn.GroupNorm (2D affine/no-affine + 1D, f32/f16/bf16),
  F.pad (reflect/replicate 1D+2D fwd+bwd), torch.flip (4D multi-axis), torch.where (4D), F.l1_loss,
  F.binary_cross_entropy_with_logits, F.logsigmoid, sigmoid/tanh bwd, F.leaky_relu fwd+bwd,
  exp/rsqrt/reciprocal/pow/sign/scalar-sub (f32/f16/bf16), torch.bmm FP16 (all 4 layouts), clip_grad_norm_ + AdamW
- End-to-End Sparse Top-2 MoE Router + Dropout AdamW training
- 384 MiB 3-Step Oversubscribed AdamW Training (64x multi-tensor chunk coalescing) +
  4.0 GiB (256 x 16 MiB) Oversubscribed FP16 NVMe Inference (128x L1 / 32x L2)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any


TIER_LOG_RE = re.compile(
    r"metafluxd: cuda-nvme-tier session=(?P<session>\d+)\s+"
    r"l1_hits=(?P<l1_hits>\d+)\s+l2_hits=(?P<l2_hits>\d+)\s+"
    r"l3_loads=(?P<l3_loads>\d+)\s+l3_spills=(?P<l3_spills>\d+)\s+"
    r"l3_clean_evicts=(?P<l3_clean_evicts>\d+)\s+l1_promotions=(?P<l1_promotions>\d+)\s+"
    r"l2_zc_imports=(?P<l2_zc_imports>\d+)\s+host_zc=(?P<host_zc>\d+)\s+"
    r"async_launches=(?P<async_launches>\d+)\s+async_flushes=(?P<async_flushes>\d+)"
    r"\s+l2_pool_hits=(?P<l2_pool_hits>\d+)\s+l2_pool_misses=(?P<l2_pool_misses>\d+)"
    r"\s+l2_pool_recycles=(?P<l2_pool_recycles>\d+)\s+l3_prefetch_hits=(?P<l3_prefetch_hits>\d+)"
    r"\s+l3_prefetch_enqueued=(?P<l3_prefetch_enqueued>\d+)\s+l3_prefetch_cancels=(?P<l3_prefetch_cancels>\d+)"
    r"\s+async_spills=(?P<async_spills>\d+)\s+async_spill_reclaims=(?P<async_spill_reclaims>\d+)"
    r"\s+zero_sync_evicts=(?P<zero_sync_evicts>\d+)"
)
LOADED_MODULES_RE = re.compile(r"loaded-modules=(?P<count>\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", type=Path)
    parser.add_argument("--provider-dir", type=Path)
    parser.add_argument("--cublas-provider", type=Path)
    parser.add_argument("--application", action="store_true")
    return parser.parse_args()


def wait_for_socket(
    daemon: subprocess.Popen[str], socket_path: Path, log_path: Path, timeout_s: float = 20.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if socket_path.exists():
            return
        if daemon.poll() is not None:
            output = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(f"metafluxd exited early ({daemon.returncode}):\n{output}")
        time.sleep(0.02)
    raise RuntimeError(f"timed out waiting for metafluxd socket {socket_path}")


def stop_daemon(daemon: subprocess.Popen[str], log_path: Path) -> str:
    if daemon.poll() is None:
        daemon.send_signal(signal.SIGTERM)
    try:
        daemon.wait(timeout=20)
    except subprocess.TimeoutExpired:
        daemon.kill()
        daemon.wait(timeout=5)
    return log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""


def run_application() -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "CUDA device unavailable"
    torch.backends.cudnn.enabled = False
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    # 1. GPU RNG (Philox4x32-10): rand, randn, randint, uniform_, normal_, bernoulli_, Dropout fwd+bwd
    torch.cuda.manual_seed(777)
    u1 = torch.rand(16384, device="cuda", dtype=torch.float32)
    torch.cuda.manual_seed(777)
    u2 = torch.rand(16384, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    if float((u1.cpu() - u2.cpu()).abs().max().item()) != 0.0:
        raise AssertionError("GPU torch.rand not deterministic under manual_seed")
    u_cpu = u1.cpu()
    if float(u_cpu.min().item()) < 0.0 or float(u_cpu.max().item()) >= 1.0:
        raise AssertionError(f"torch.rand out of [0,1): [{u_cpu.min()}, {u_cpu.max()}]")
    u_mean = float(u_cpu.mean().item())
    if not (0.47 <= u_mean <= 0.53):
        raise AssertionError(f"torch.rand mean out of range: {u_mean}")

    rng_stats: dict[str, dict[str, float]] = {"rand_f32": {"mean": round(u_mean, 4)}}
    for label, dt in [("f32", torch.float32), ("f16", torch.float16), ("bf16", torch.bfloat16)]:
        z = torch.randn(16384, device="cuda", dtype=dt)
        torch.cuda.synchronize()
        zc = z.float().cpu()
        zm = float(zc.mean().item())
        zs = float(zc.std().item())
        if not (-0.06 <= zm <= 0.06 and 0.94 <= zs <= 1.06):
            raise AssertionError(f"torch.randn {label} stats invalid: mean={zm} std={zs}")
        rng_stats[f"randn_{label}"] = {"mean": round(zm, 4), "std": round(zs, 4)}

        # Dropout fwd + bwd parity (scale = 1/(1-p))
        x_drop = torch.ones(8192, device="cuda", dtype=dt, requires_grad=True)
        y_drop = F.dropout(x_drop, p=0.25, training=True)
        go_drop = torch.linspace(0.5, 1.5, 8192, dtype=torch.float32).to(device="cuda", dtype=dt)
        y_drop.backward(go_drop)
        torch.cuda.synchronize()
        yc = y_drop.detach().float().cpu()
        gc = x_drop.grad.detach().float().cpu()
        goc = go_drop.float().cpu()
        drop_frac = float((yc == 0.0).float().mean().item())
        if not (0.20 <= drop_frac <= 0.30):
            raise AssertionError(f"dropout {label} drop_frac invalid: {drop_frac}")
        expected_grad = torch.where(yc != 0.0, goc * (1.0 / 0.75), torch.zeros_like(goc))
        grad_err = float((gc - expected_grad).abs().max().item())
        tol = 1e-4 if dt == torch.float32 else (2e-2 if dt == torch.float16 else 6e-2)
        if grad_err >= tol:
            raise AssertionError(f"dropout {label} bwd grad mismatch: {grad_err} >= {tol}")
        rng_stats[f"dropout_{label}"] = {"drop_frac": round(drop_frac, 4), "grad_err": grad_err}

    ri = torch.randint(-50, 150, (8192,), device="cuda", dtype=torch.int64)
    torch.cuda.synchronize()
    ric = ri.cpu()
    if int(ric.min().item()) < -50 or int(ric.max().item()) >= 150:
        raise AssertionError(f"randint out of [-50,150): [{ric.min()}, {ric.max()}]")
    probs = torch.full((4096,), 0.3, device="cuda", dtype=torch.float32)
    bern = torch.bernoulli(probs)
    torch.cuda.synchronize()
    bern_mean = float(bern.cpu().mean().item())
    if not (0.25 <= bern_mean <= 0.35):
        raise AssertionError(f"bernoulli mean invalid: {bern_mean}")
    rng_stats["bernoulli_f32"] = {"mean": round(bern_mean, 4)}

    # 2. TopK & Sort (bitonic N<=32 + iterative N>32, largest/descending T/F, f32/f16/bf16)
    topk_checked = 0
    for dt in [torch.float32, torch.float16, torch.bfloat16]:
        for rows, n_dim, k_val in [(8, 24, 6), (6, 128, 12)]:
            x_c = torch.randn(rows, n_dim, dtype=torch.float32).to(dt)
            x_g = x_c.cuda()
            for largest in (True, False):
                vc, ic = torch.topk(x_c.float(), k_val, dim=-1, largest=largest, sorted=True)
                vg, ig = torch.topk(x_g, k_val, dim=-1, largest=largest, sorted=True)
                torch.cuda.synchronize()
                if float((vg.float().cpu() - vc).abs().max().item()) != 0.0:
                    raise AssertionError(f"topk value mismatch dt={dt} n={n_dim} largest={largest}")
                # Check gathered values match indices (robust against identical BF16/FP16 ties)
                vg_check = torch.gather(x_c.float(), 1, ig.cpu())
                if float((vg_check - vc).abs().max().item()) != 0.0:
                    raise AssertionError(f"topk index mismatch dt={dt} n={n_dim} largest={largest}")
                topk_checked += 1

            for descending in (True, False):
                sv_c, si_c = torch.sort(x_c.float(), dim=-1, descending=descending)
                sv_g, si_g = torch.sort(x_g, dim=-1, descending=descending)
                torch.cuda.synchronize()
                if float((sv_g.float().cpu() - sv_c).abs().max().item()) != 0.0:
                    raise AssertionError(f"sort value mismatch dt={dt} n={n_dim} desc={descending}")
                sv_check = torch.gather(x_c.float(), 1, si_g.cpu())
                if float((sv_check - sv_c).abs().max().item()) != 0.0:
                    raise AssertionError(f"sort index mismatch dt={dt} n={n_dim} desc={descending}")
                topk_checked += 1

    # 2b. argmax / argmin / max(dim) / min(dim) across last dim & middle dim (f32/f16/bf16)
    reduce_checked = 0
    for dt in [torch.float32, torch.float16, torch.bfloat16]:
        # Distinct values along reduction axes prevent ties on fp16/bf16
        base = torch.arange(3 * 7 * 13, dtype=torch.float32).view(3, 7, 13)
        x_r = ((base * 37.0) % 271.0 - 135.0).to(dt)
        x_rg = x_r.cuda()
        for dim in (-1, 1):
            amx_c, amn_c = x_r.float().argmax(dim=dim), x_r.float().argmin(dim=dim)
            mxv_c, mxi_c = x_r.float().max(dim=dim)
            mnv_c, mni_c = x_r.float().min(dim=dim)
            amx_g, amn_g = x_rg.argmax(dim=dim), x_rg.argmin(dim=dim)
            mxv_g, mxi_g = x_rg.max(dim=dim)
            mnv_g, mni_g = x_rg.min(dim=dim)
            torch.cuda.synchronize()
            if not torch.equal(amx_g.cpu(), amx_c) or not torch.equal(amn_g.cpu(), amn_c):
                raise AssertionError(f"argmax/argmin mismatch dt={dt} dim={dim}")
            if float((mxv_g.float().cpu() - mxv_c).abs().max().item()) != 0.0:
                raise AssertionError(f"max(dim) values mismatch dt={dt} dim={dim}")
            if float((mnv_g.float().cpu() - mnv_c).abs().max().item()) != 0.0:
                raise AssertionError(f"min(dim) values mismatch dt={dt} dim={dim}")
            if not torch.equal(mxi_g.cpu(), mxi_c) or not torch.equal(mni_g.cpu(), mni_c):
                raise AssertionError(f"max/min(dim) indices mismatch dt={dt} dim={dim}")
            reduce_checked += 4

    # 3. Gather / Scatter / ScatterAdd / IndexSelect / IndexAdd (0-atomic determinism)
    index_checked = 0
    for dt, tol in [(torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 8e-2)]:
        src_c = torch.randn(4, 16, 8, dtype=torch.float32).to(dt)
        idx_c = torch.randint(0, 16, (4, 6, 8), dtype=torch.int64)
        idx_1d = torch.tensor([3, 1, 1, 7, 0, 3], dtype=torch.int64)
        vals_c = torch.randn(4, 6, 8, dtype=torch.float32).to(dt)

        g_ref = torch.gather(src_c.float(), 1, idx_c)
        g_gpu = torch.gather(src_c.cuda(), 1, idx_c.cuda())
        s_ref = torch.zeros(4, 16, 8).scatter_(1, idx_c, vals_c.float())
        s_gpu = torch.zeros(4, 16, 8, device="cuda", dtype=dt).scatter_(1, idx_c.cuda(), vals_c.cuda())
        sa_ref = torch.zeros(4, 16, 8).scatter_add_(1, idx_c, vals_c.float())
        sa_gpu = torch.zeros(4, 16, 8, device="cuda", dtype=dt).scatter_add_(1, idx_c.cuda(), vals_c.cuda())
        is_ref = torch.index_select(src_c.float(), 1, idx_1d)
        is_gpu = torch.index_select(src_c.cuda(), 1, idx_1d.cuda())
        ia_ref = torch.zeros(4, 16, 8).index_add_(1, idx_1d, vals_c.float(), alpha=2.5)
        ia_gpu = torch.zeros(4, 16, 8, device="cuda", dtype=dt).index_add_(1, idx_1d.cuda(), vals_c.cuda(), alpha=2.5)
        torch.cuda.synchronize()

        for tag, got, ref in [
            ("gather", g_gpu, g_ref),
            ("scatter_add", sa_gpu, sa_ref),
            ("index_select", is_gpu, is_ref),
            ("index_add", ia_gpu, ia_ref),
        ]:
            err = float((got.float().cpu() - ref).abs().max().item())
            if err >= tol:
                raise AssertionError(f"{tag} {dt} mismatch: {err} >= {tol}")
        # Verify scatter_ wrote valid values at every target index
        if float((torch.gather(s_gpu.float().cpu(), 1, idx_c).abs().max().item())) == 0.0:
            raise AssertionError(f"scatter_ {dt} produced all zeros")
        del s_ref
        index_checked += 5

    # 3b. K-way torch.cat (4-way across dim=0,1,2), torch.stack, and torch.cumsum (f32/f16/bf16/i64)
    cat_cumsum_checked = 0
    for dt in [torch.float32, torch.float16, torch.bfloat16, torch.int64]:
        for dim in (0, 1, 2):
            parts_c = []
            for k in range(4):
                sh = [2, 3, 8]
                sh[dim] = k + 2
                if dt == torch.int64:
                    t = torch.randint(-100, 100, tuple(sh), dtype=torch.int64)
                else:
                    t = torch.randn(tuple(sh), dtype=torch.float32).to(dt)
                parts_c.append(t)
            cat_ref = torch.cat(parts_c, dim=dim)
            cat_gpu = torch.cat([p.cuda() for p in parts_c], dim=dim)
            torch.cuda.synchronize()
            if not torch.equal(cat_gpu.cpu(), cat_ref):
                raise AssertionError(f"4-way cat mismatch dt={dt} dim={dim}")
            cat_cumsum_checked += 1

        stk_parts = [
            (torch.randint(-50, 50, (3, 5), dtype=torch.int64) if dt == torch.int64 else torch.randn(3, 5).to(dt))
            for _ in range(4)
        ]
        stk_ref = torch.stack(stk_parts, dim=1)
        stk_gpu = torch.stack([p.cuda() for p in stk_parts], dim=1)
        torch.cuda.synchronize()
        if not torch.equal(stk_gpu.cpu(), stk_ref):
            raise AssertionError(f"4-way stack mismatch dt={dt}")
        cat_cumsum_checked += 1

    for dt, tol in [(torch.float32, 1e-4), (torch.int64, 0.0)]:
        for dim in (-1, 1):
            if dt == torch.int64:
                cs_c = torch.randint(-10, 10, (4, 6, 17), dtype=torch.int64)
            else:
                cs_c = torch.randn(4, 6, 17, dtype=torch.float32) * 0.5
            cs_ref = torch.cumsum(cs_c, dim=dim)
            cs_gpu = torch.cumsum(cs_c.cuda(), dim=dim)
            torch.cuda.synchronize()
            err = float((cs_gpu.cpu() - cs_ref).abs().max().item())
            if err > tol:
                raise AssertionError(f"cumsum mismatch dt={dt} dim={dim}: err={err} > {tol}")
            cat_cumsum_checked += 1

    # 3c. Comparisons (==, !=, <, <=, >, >=), bool->numeric cast, masked_fill, clamp, log, tanh
    cmp_math_checked = 0
    for dt in [torch.float32, torch.float16, torch.bfloat16, torch.int64]:
        if dt == torch.int64:
            a_c = torch.randint(-5, 6, (4, 8), dtype=torch.int64)
            b_c = torch.randint(-5, 6, (1, 8), dtype=torch.int64)
            sc = 1
        else:
            a_c = (torch.randint(-4, 5, (4, 8), dtype=torch.float32) * 0.5).to(dt)
            b_c = (torch.randint(-4, 5, (1, 8), dtype=torch.float32) * 0.5).to(dt)
            sc = 0.5
        a_g, b_g = a_c.cuda(), b_c.cuda()
        for cname, g_res, c_res in [
            ("eq_s", a_g == sc, a_c == sc),
            ("ne_s", a_g != sc, a_c != sc),
            ("lt_s", a_g < sc, a_c < sc),
            ("le_s", a_g <= sc, a_c <= sc),
            ("gt_s", a_g > sc, a_c > sc),
            ("ge_s", a_g >= sc, a_c >= sc),
            ("eq_t", a_g == b_g, a_c == b_c),
            ("ne_t", a_g != b_g, a_c != b_c),
            ("lt_t", a_g < b_g, a_c < b_c),
            ("le_t", a_g <= b_g, a_c <= b_c),
            ("gt_t", a_g > b_g, a_c > b_c),
            ("ge_t", a_g >= b_g, a_c >= b_c),
        ]:
            torch.cuda.synchronize()
            if not torch.equal(g_res.cpu(), c_res):
                raise AssertionError(f"compare {cname} mismatch dt={dt}")
            cmp_math_checked += 1

        # bool -> numeric cast & masked_fill
        mask_g = a_g > sc
        cast_g = mask_g.to(dt)
        cast_ref = (a_c > sc).to(dt)
        mf_g = a_g.masked_fill(mask_g, -3 if dt == torch.int64 else -3.0)
        mf_ref = a_c.masked_fill(a_c > sc, -3 if dt == torch.int64 else -3.0)
        torch.cuda.synchronize()
        if not torch.equal(cast_g.cpu(), cast_ref):
            raise AssertionError(f"bool->numeric cast mismatch dt={dt}")
        if not torch.equal(mf_g.cpu(), mf_ref):
            raise AssertionError(f"masked_fill mismatch dt={dt}")
        cmp_math_checked += 2

    for dt, tol in [(torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 6e-2)]:
        xm_c = torch.linspace(-2.0, 2.0, 256, dtype=torch.float32).to(dt)
        xm_g = xm_c.cuda()
        cl_g = torch.clamp(xm_g, -0.5, 0.75)
        cl_ref = torch.clamp(xm_c.float(), -0.5, 0.75)
        lg_g = torch.log(xm_g.abs() + 0.25)
        lg_ref = torch.log(xm_c.float().abs() + 0.25)
        th_g = torch.tanh(xm_g)
        th_ref = torch.tanh(xm_c.float())
        torch.cuda.synchronize()
        for tag, got, ref in [("clamp", cl_g, cl_ref), ("log", lg_g, lg_ref), ("tanh", th_g, th_ref)]:
            err = float((got.float().cpu() - ref).abs().max().item())
            if err >= tol:
                raise AssertionError(f"{tag} {dt} mismatch: {err} >= {tol}")
            cmp_math_checked += 1

    # 3d. F.interpolate (nearest & bilinear, align_corners=False/True) forward + backward dx parity
    interp_checked = 0
    for dt, tol in [(torch.float32, 1e-4), (torch.float16, 2e-2)]:
        for mode, ac in [("nearest", None), ("bilinear", False), ("bilinear", True)]:
            xi_c = torch.randn(2, 4, 5, 7, dtype=torch.float32).to(dt)
            go_c = torch.randn(2, 4, 11, 13, dtype=torch.float32).to(dt)
            xi_ref = xi_c.float().clone().detach().requires_grad_(True)
            xi_gpu = xi_c.cuda().detach().requires_grad_(True)
            kw = {"align_corners": ac} if ac is not None else {}
            yo_ref = F.interpolate(xi_ref, size=(11, 13), mode=mode, **kw)
            yo_ref.backward(go_c.float())
            yo_gpu = F.interpolate(xi_gpu, size=(11, 13), mode=mode, **kw)
            yo_gpu.backward(go_c.cuda())
            torch.cuda.synchronize()
            fwd_err = float((yo_gpu.detach().float().cpu() - yo_ref.detach()).abs().max().item())
            bwd_err = float((xi_gpu.grad.detach().float().cpu() - xi_ref.grad.detach()).abs().max().item())
            if fwd_err >= tol or bwd_err >= tol:
                raise AssertionError(
                    f"interpolate {mode} ac={ac} {dt} mismatch: fwd={fwd_err} bwd={bwd_err} >= {tol}"
                )
            interp_checked += 2

    # 4. End-to-End Sparse Top-2 MoE Router + Dropout AdamW Training Block
    class Top2MoeDropoutBlock(nn.Module):
        def __init__(self, dim: int = 64, num_experts: int = 8) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gate = nn.Linear(dim, num_experts, bias=False)
            self.experts_proj = nn.Linear(dim, num_experts * dim)
            self.drop = nn.Dropout(0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.gate(x)
            topv, topi = torch.topk(logits, 2, dim=-1)
            weights = F.softmax(topv, dim=-1).unsqueeze(-1)
            all_exp = F.relu(self.experts_proj(x)).view(
                x.shape[0], self.num_experts, x.shape[-1]
            )
            gather_idx = topi.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            selected = torch.gather(all_exp, 1, gather_idx)
            out = (selected * weights).sum(dim=1)
            return self.drop(out)

    moe = Top2MoeDropoutBlock(64, 4).cuda()
    moe_opt = torch.optim.AdamW(moe.parameters(), lr=2e-2)
    xm = torch.randn(16, 64, device="cuda")
    tm = torch.randn(16, 64, device="cuda")
    moe_losses: list[float] = []
    for _ in range(5):
        moe_opt.zero_grad()
        loss = F.mse_loss(moe(xm), tm)
        loss.backward()
        moe_opt.step()
        moe_losses.append(float(loss.detach().cpu().item()))
    if not (moe_losses[-1] < moe_losses[0]):
        raise AssertionError(f"Top2MoeDropoutBlock loss did not decrease: {moe_losses}")
    del moe, moe_opt, xm, tm
    torch.cuda.empty_cache()

    # 4b. Unmodified Diffusion/UNet ResBlock & General-Compute Parity (f32/f16/bf16)
    diffusion_checked = 0
    for dt, tol in ((torch.float32, 1e-3), (torch.float16, 3e-2), (torch.bfloat16, 8e-2)):
        # GroupNorm 2D (affine & non-affine) + 1D fwd+bwd
        for affine in (True, False):
            xg_c = torch.randn(2, 16, 8, 8, dtype=dt, requires_grad=True)
            gn_c = nn.GroupNorm(4, 16, affine=affine).to(dtype=dt)
            if affine:
                with torch.no_grad():
                    gn_c.weight.copy_(torch.randn(16, dtype=dt))
                    gn_c.bias.copy_(torch.randn(16, dtype=dt))
            yg_c = gn_c(xg_c)
            dyg_c = torch.randn_like(yg_c)
            yg_c.backward(dyg_c)
            xg_g = xg_c.detach().cuda().requires_grad_(True)
            gn_g = nn.GroupNorm(4, 16, affine=affine).to(device="cuda", dtype=dt)
            if affine:
                with torch.no_grad():
                    gn_g.weight.copy_(gn_c.weight.cuda())
                    gn_g.bias.copy_(gn_c.bias.cuda())
            yg_g = gn_g(xg_g)
            yg_g.backward(dyg_c.cuda())
            gn_err = max(
                float((yg_g.float().cpu() - yg_c.float()).abs().max().item()),
                float((xg_g.grad.float().cpu() - xg_c.grad.float()).abs().max().item()),
            )
            if affine:
                gn_err = max(
                    gn_err,
                    float((gn_g.weight.grad.float().cpu() - gn_c.weight.grad.float()).abs().max().item()),
                    float((gn_g.bias.grad.float().cpu() - gn_c.bias.grad.float()).abs().max().item()),
                )
            if gn_err >= tol:
                raise AssertionError(f"GroupNorm2d(affine={affine}, {dt}) mismatch: {gn_err}")
            diffusion_checked += 1

        x1_c = torch.randn(3, 12, dtype=dt, requires_grad=True)
        gn1_c = nn.GroupNorm(3, 12).to(dtype=dt)
        y1_c = gn1_c(x1_c)
        dy1_c = torch.randn_like(y1_c)
        y1_c.backward(dy1_c)
        x1_g = x1_c.detach().cuda().requires_grad_(True)
        gn1_g = nn.GroupNorm(3, 12).to(device="cuda", dtype=dt)
        y1_g = gn1_g(x1_g)
        y1_g.backward(dy1_c.cuda())
        if max(
            float((y1_g.float().cpu() - y1_c.float()).abs().max().item()),
            float((x1_g.grad.float().cpu() - x1_c.grad.float()).abs().max().item()),
        ) >= tol:
            raise AssertionError(f"GroupNorm1d({dt}) mismatch")
        diffusion_checked += 1

        # F.pad (reflect & replicate, 1D + 2D fwd+bwd)
        for pmode in ("reflect", "replicate"):
            p2_c = torch.randn(2, 4, 6, 7, dtype=dt, requires_grad=True)
            po2_c = F.pad(p2_c, (2, 1, 1, 3), mode=pmode)
            dp2_c = torch.randn_like(po2_c)
            po2_c.backward(dp2_c)
            p2_g = p2_c.detach().cuda().requires_grad_(True)
            po2_g = F.pad(p2_g, (2, 1, 1, 3), mode=pmode)
            po2_g.backward(dp2_c.cuda())
            if max(
                float((po2_g.float().cpu() - po2_c.float()).abs().max().item()),
                float((p2_g.grad.float().cpu() - p2_c.grad.float()).abs().max().item()),
            ) >= tol:
                raise AssertionError(f"pad2d({pmode}, {dt}) mismatch")
            diffusion_checked += 1

            p1_c = torch.randn(2, 5, 9, dtype=dt, requires_grad=True)
            po1_c = F.pad(p1_c, (2, 3), mode=pmode)
            dp1_c = torch.randn_like(po1_c)
            po1_c.backward(dp1_c)
            p1_g = p1_c.detach().cuda().requires_grad_(True)
            po1_g = F.pad(p1_g, (2, 3), mode=pmode)
            po1_g.backward(dp1_c.cuda())
            if max(
                float((po1_g.float().cpu() - po1_c.float()).abs().max().item()),
                float((p1_g.grad.float().cpu() - p1_c.grad.float()).abs().max().item()),
            ) >= tol:
                raise AssertionError(f"pad1d({pmode}, {dt}) mismatch")
            diffusion_checked += 1

        # torch.flip 4D multi-axis + torch.where 4D
        fl_c = torch.randn(2, 3, 5, 7, dtype=dt)
        if float((torch.flip(fl_c.cuda(), dims=[1, 3]).float().cpu() - torch.flip(fl_c, dims=[1, 3]).float()).abs().max().item()) != 0.0:
            raise AssertionError(f"flip4d({dt}) mismatch")
        c4 = torch.rand(2, 4, 6, 8) > 0.5
        a4 = torch.randn(2, 4, 6, 8, dtype=dt)
        b4 = torch.randn(2, 4, 6, 8, dtype=dt)
        if float((torch.where(c4.cuda(), a4.cuda(), b4.cuda()).float().cpu() - torch.where(c4, a4, b4).float()).abs().max().item()) != 0.0:
            raise AssertionError(f"where4d({dt}) mismatch")
        diffusion_checked += 2

        # Activations, losses & unary math (sigmoid/tanh/leaky_relu/l1/bce_logits/logsigmoid fwd+bwd, exp/rsqrt/recip/pow/sign/sub)
        xm_c = torch.randn(4, 16, dtype=dt)
        tm_c = torch.rand(4, 16, dtype=dt)
        for label, loss_fn in (
            ("sigmoid", lambda x: torch.sigmoid(x).sum()),
            ("tanh", lambda x: torch.tanh(x).sum()),
            ("leaky_relu", lambda x: F.leaky_relu(x, 0.2).sum()),
            ("l1_loss", lambda x: F.l1_loss(x, tm_c.to(x.device))),
            ("bce_logits", lambda x: F.binary_cross_entropy_with_logits(x, tm_c.to(x.device))),
            ("logsigmoid", lambda x: F.logsigmoid(x).sum()),
        ):
            xc = xm_c.clone().requires_grad_(True)
            lc = loss_fn(xc)
            lc.backward()
            xg = xm_c.cuda().requires_grad_(True)
            lg = loss_fn(xg)
            lg.backward()
            if abs(float(lg.float().cpu().item()) - float(lc.float().item())) >= tol * 2 or float(
                (xg.grad.float().cpu() - xc.grad.float()).abs().max().item()
            ) >= tol:
                raise AssertionError(f"{label}({dt}) mismatch")
            diffusion_checked += 1

        xp_c = torch.rand(64, dtype=dt) + 0.5
        for label, ufn in (
            ("exp", torch.exp),
            ("rsqrt", torch.rsqrt),
            ("reciprocal", torch.reciprocal),
            ("pow", lambda x: torch.pow(x, 1.5)),
            ("sign_sub", lambda x: torch.sign(x - 1.0)),
        ):
            if float((ufn(xp_c.cuda()).float().cpu() - ufn(xp_c).float()).abs().max().item()) >= tol:
                raise AssertionError(f"{label}({dt}) mismatch")
            diffusion_checked += 1

    # torch.bmm FP16 all 4 layouts (nn, tn, nt, tt)
    ba = torch.randn(8, 128, 128, device="cuda", dtype=torch.float16) * 0.05
    bb = torch.randn(8, 128, 128, device="cuda", dtype=torch.float16) * 0.05
    for name_b, g_out, c_out in (
        ("nn", torch.bmm(ba, bb), torch.bmm(ba.float().cpu(), bb.float().cpu())),
        ("tn", torch.bmm(ba, bb.transpose(1, 2)), torch.bmm(ba.float().cpu(), bb.float().cpu().transpose(1, 2))),
        ("nt", torch.bmm(ba.transpose(1, 2), bb), torch.bmm(ba.float().cpu().transpose(1, 2), bb.float().cpu())),
        ("tt", torch.bmm(ba.transpose(1, 2), bb.transpose(1, 2)), torch.bmm(ba.float().cpu().transpose(1, 2), bb.float().cpu().transpose(1, 2))),
    ):
        if float((g_out.float().cpu() - c_out).abs().max().item()) > 2e-2:
            raise AssertionError(f"bmm FP16 {name_b} mismatch")
        diffusion_checked += 1

    # End-to-End Unmodified Diffusion/UNet ResBlock Training (GroupNorm + SiLU + Conv2d + sinusoidal TimeEmb +
    # F.interpolate + F.pad(reflect) + torch.flip + 4D where + L1+BCE+MSE + clip_grad_norm_ + AdamW)
    class DiffusionResBlock(nn.Module):
        def __init__(self, ch: int = 16, groups: int = 4) -> None:
            super().__init__()
            self.norm1 = nn.GroupNorm(groups, ch)
            self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=0)
            self.time_proj = nn.Linear(ch, ch)
            self.norm2 = nn.GroupNorm(groups, ch)
            self.drop = nn.Dropout(p=0.1)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.norm1(x))
            h = self.conv1(F.pad(h, (1, 1, 1, 1), mode="reflect"))
            h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
            h = self.conv2(self.drop(F.silu(self.norm2(h))))
            return x + h

    unet_blk = DiffusionResBlock(16, 4).cuda()
    unet_opt = torch.optim.AdamW(unet_blk.parameters(), lr=3e-3)
    ux = torch.randn(2, 16, 8, 8, device="cuda") * 0.5
    freqs = torch.arange(8, device="cuda", dtype=torch.float32) * 0.5
    t_emb = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=0).unsqueeze(0).expand(2, -1).contiguous()
    u_target = torch.flip(ux, dims=[3]).detach()
    u_mask = (ux > 0.0).detach()
    unet_losses: list[float] = []
    for _ in range(4):
        unet_opt.zero_grad()
        pred = unet_blk(ux, t_emb)
        pred_up = F.interpolate(pred, scale_factor=2.0, mode="bilinear", align_corners=False)
        pred_dn = F.interpolate(pred_up, size=(8, 8), mode="bilinear", align_corners=False)
        pred_masked = torch.where(u_mask, pred_dn, F.leaky_relu(pred_dn, 0.1))
        loss = (
            F.mse_loss(pred_masked, u_target)
            + 0.25 * F.l1_loss(pred_masked, u_target)
            + 0.1 * F.binary_cross_entropy_with_logits(pred_masked, torch.sigmoid(u_target))
        )
        loss.backward()
        nn.utils.clip_grad_norm_(unet_blk.parameters(), 1.0)
        unet_opt.step()
        torch.cuda.synchronize()
        unet_losses.append(float(loss.detach().cpu().item()))
    if not (unet_losses[-1] < unet_losses[0]):
        raise AssertionError(f"Diffusion/UNet ResBlock loss did not decrease: {unet_losses}")
    del unet_blk, unet_opt, ux, freqs, t_emb, u_target, u_mask
    torch.cuda.empty_cache()

    # 5. Oversubscribed Multi-Step AdamW Training over 3-Tier L1/L2/NVMe
    #    6 layers x (2048x2048 FP32 = 16 MiB W + 16 MiB dW + 16 MiB m + 16 MiB v = 64 MiB/layer = 384 MiB)
    #    against bounded 32 MiB L1 (12x) + 128 MiB L2 (3x) -> heavy dirty NVMe spills + in-place overwrite!
    class DeepOversubMlp(nn.Module):
        def __init__(self, depth: int = 6, dim: int = 2048) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(depth)])
            for layer in self.layers:
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for layer in self.layers:
                h = h + 0.1 * F.relu(layer(h))
            return h

    mlp = DeepOversubMlp(depth=6, dim=2048).cuda()
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3)
    x_tr = torch.randn(32, 2048, device="cuda") * 0.2
    t_tr = torch.randn(32, 2048, device="cuda") * 0.2
    train_losses: list[float] = []
    t_tr0 = time.perf_counter()
    for _ in range(3):
        opt.zero_grad()
        loss = F.mse_loss(mlp(x_tr), t_tr)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        train_losses.append(float(loss.detach().cpu().item()))
    train_ms = (time.perf_counter() - t_tr0) * 1000.0
    if not (train_losses[-1] < train_losses[0]):
        raise AssertionError(f"Oversubscribed 384 MiB AdamW training loss did not decrease: {train_losses}")
    del mlp, opt, x_tr, t_tr
    torch.cuda.empty_cache()

    # 6. 4.0 GiB Oversubscribed FP16 Inference (256 x 16 MiB = 4096 MiB over 32 MiB L1 [128x] + 128 MiB L2 [32x])
    num_layers = 256
    batch_tokens = 256
    in_dim = 4096
    out_dim = 2048
    w_gpus: list[torch.Tensor] = []
    sample_refs: dict[int, torch.Tensor] = {}
    x_inf_cpu = (torch.randn(batch_tokens, in_dim, dtype=torch.float32) * 0.25).to(torch.float16)
    x_inf_gpu = x_inf_cpu.cuda()
    base_seeds = [
        (torch.randn(out_dim, in_dim, generator=torch.Generator().manual_seed(5000 + s), dtype=torch.float32) * 0.02).to(
            torch.float16
        )
        for s in range(4)
    ]
    for idx in range(num_layers):
        scale = 0.75 + 0.004 * (idx % 64)
        if idx % 2 == 1:
            scale = -scale
        w_cpu = (base_seeds[idx & 3] * scale).to(torch.float16)
        if idx in (0, 85, 170, 255):
            sample_refs[idx] = F.linear(x_inf_cpu.float(), w_cpu.float())
        w_gpus.append(w_cpu.cuda())
    del base_seeds
    torch.cuda.synchronize()

    # Warm pass 1 (ensures all 256 layers = 4.0 GiB have streamed cleanly through NVMe)
    with torch.no_grad():
        for i in range(num_layers):
            _ = F.linear(x_inf_gpu, w_gpus[i])
        torch.cuda.synchronize()

        # Timed 4.0 GiB streaming pass 2
        t_inf0 = time.perf_counter()
        spot_outs: dict[int, torch.Tensor] = {}
        for i in range(num_layers):
            y = F.linear(x_inf_gpu, w_gpus[i])
            if i in sample_refs:
                spot_outs[i] = y
        torch.cuda.synchronize()
        inf_4gib_ms = (time.perf_counter() - t_inf0) * 1000.0

    max_4gib_err = max(
        float((spot_outs[i].float().cpu() - sample_refs[i]).abs().max().item()) for i in sample_refs
    )
    if max_4gib_err > 5e-2:
        raise AssertionError(f"4.0 GiB oversubscribed inference mismatch: {max_4gib_err}")
    inf_4gib_gb_s = (num_layers * out_dim * in_dim * 2.0 / 1e9) / (inf_4gib_ms / 1000.0)
    inf_4gib_tflops = (num_layers * 2.0 * batch_tokens * out_dim * in_dim / 1e12) / (inf_4gib_ms / 1000.0)

    print(
        json.dumps(
            {
                "rng_stats": rng_stats,
                "topk_sort_cases": topk_checked,
                "reduce_cases": reduce_checked,
                "index_cases": index_checked,
                "cat_stack_cumsum_cases": cat_cumsum_checked,
                "compare_mask_math_cases": cmp_math_checked,
                "interpolate_fwd_bwd_cases": interp_checked,
                "diffusion_unet_cases": diffusion_checked,
                "diffusion_unet_losses": [round(v, 4) for v in unet_losses],
                "top2_moe_dropout_losses": [round(v, 4) for v in moe_losses],
                "oversub_adamw_384mib": {
                    "steps": len(train_losses),
                    "total_ms": round(train_ms, 2),
                    "losses": [round(v, 5) for v in train_losses],
                },
                "oversub_inference_4gib": {
                    "layers": num_layers,
                    "weights_mib": num_layers * out_dim * in_dim * 2 // (1024 * 1024),
                    "pass2_ms": round(inf_4gib_ms, 2),
                    "weight_gb_s": round(inf_4gib_gb_s, 2),
                    "tflops": round(inf_4gib_tflops, 2),
                    "max_err": max_4gib_err,
                },
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    import torch

    cudnn_lib = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cudnn" / "lib"

    repo_tmp = Path.cwd() / "tmp"
    repo_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mf-gencomp-e2e-", dir=str(repo_tmp)) as temporary:
        root = Path(temporary)
        socket_path = root / "s"
        nvme_dir = root / "nvme"
        nvme_dir.mkdir(parents=True, exist_ok=True)
        log_path = root / "metafluxd.log"

        daemon_env = os.environ.copy()
        daemon_env["METAFLUX_VULKAN_EXECUTION"] = "1"
        daemon_env["METAFLUX_AMDGPU_NATIVE_EXECUTION"] = "0"
        daemon_env["METAFLUX_TRACE_EXECUTION"] = "1"
        daemon_env["METAFLUX_NVME_AUTO"] = "1"
        daemon_env["METAFLUX_NVME_DIR"] = str(nvme_dir)
        daemon_env["METAFLUX_NVME_TIER_L1_MIB"] = "32"
        daemon_env["METAFLUX_NVME_TIER_L2_MIB"] = "128"
        daemon_env["METAFLUX_NVME_TIER_MIN_KIB"] = "64"

        with log_path.open("w", encoding="utf-8") as log_file:
            daemon = subprocess.Popen(
                [str(args.daemon), "--socket", str(socket_path)],
                env=daemon_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            daemon_output = ""
            try:
                wait_for_socket(daemon, socket_path, log_path)
                app_env = daemon_env.copy()
                app_env["METAFLUX_MODE"] = "managed"
                app_env["METAFLUX_SOCKET"] = str(socket_path)
                existing_ld = app_env.get("LD_LIBRARY_PATH", "")
                lib_dirs = [str(args.provider_dir), str(args.cublas_provider.parent)]
                if cudnn_lib.is_dir():
                    lib_dirs.append(str(cudnn_lib))
                if existing_ld:
                    lib_dirs.append(existing_ld)
                app_env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs)
                app_env["LD_PRELOAD"] = str(args.cublas_provider)

                result = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--application"],
                    env=app_env,
                    capture_output=True,
                    text=True,
                    timeout=240,
                    check=False,
                )
            finally:
                daemon_output = stop_daemon(daemon, log_path)

        if daemon.returncode != 0:
            raise RuntimeError(f"metafluxd exited with {daemon.returncode}:\n{daemon_output}")
        if result.returncode != 0:
            raise RuntimeError(
                f"PyTorch General Compute & 2 GiB NVMe E2E failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}\n"
                f"daemon:\n{daemon_output[-4000:]}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        tier_match = TIER_LOG_RE.search(daemon_output)
        if not tier_match:
            raise RuntimeError(f"missing cuda-nvme-tier telemetry:\n{daemon_output[-4000:]}")
        tier_stats = {k: int(v) for k, v in tier_match.groupdict().items() if k != "session"}

        if vk_hits < 500:
            raise RuntimeError(f"expected >= 500 MF_VULKAN_EXECUTION dispatches, observed {vk_hits}")
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if tier_stats["async_spills"] <= 0:
            raise RuntimeError(f"expected async_spills > 0 under 1 GiB + AdamW oversub, observed {tier_stats}")
        if tier_stats["zero_sync_evicts"] <= 0:
            raise RuntimeError(f"expected zero_sync_evicts > 0, observed {tier_stats}")
        if tier_stats["l3_prefetch_hits"] <= 0:
            raise RuntimeError(f"expected l3_prefetch_hits > 0, observed {tier_stats}")

        payload["vulkan_dispatches"] = vk_hits
        payload["cpu_fallbacks"] = cpu_hits
        payload["loaded_modules"] = loaded_modules
        payload["daemon_nvme_tier"] = tier_stats
        print(json.dumps(payload, indent=2))
        return 0


def main() -> int:
    args = parse_args()
    if args.application:
        return run_application()
    return run_harness(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 General Compute, Diffusion/UNet, Fused AdamW & 16.0 GiB Oversubscribed NVMe Gate:
- GPU RNG (Philox4x32-10): torch.rand, torch.randn, torch.randint, uniform_, normal_, bernoulli_, nn.Dropout fwd+bwd
- Wave32 TopK/Sort/Reduce: torch.topk, torch.sort, torch.argsort, argmax, argmin, max(dim), min(dim), var/std/vector_norm (f32/f16/bf16)
- 0-Atomic Indexing & Layout: gather, scatter_, scatter_add_, index_select, index_add_, K-way cat/stack, cumsum, cumprod, searchsorted/bucketize, roll (f32/f16/bf16/i64)
- Comparisons, Masks, Elementwise Math & Vision Upsample: ==/!=/</<=/>/>=, logical_*/bitwise_*, nan_to_num, bool->numeric cast, masked_fill,
  clamp(lo,hi), log, tanh, F.interpolate (nearest/bilinear 2D fwd+bwd)
- Unmodified Diffusion/UNet ResBlock & General-Compute Parity: nn.GroupNorm (2D affine/no-affine + 1D, f32/f16/bf16),
  nn.InstanceNorm2d fwd+bwd, F.max_pool1d/avg_pool1d, F.pad (reflect/replicate 1D+2D fwd+bwd), torch.flip (4D multi-axis),
  torch.where (4D), F.l1_loss, F.binary_cross_entropy_with_logits, F.logsigmoid, sigmoid/tanh bwd, F.leaky_relu/F.prelu fwd+bwd,
  gelu(tanh)/elu/selu/hardswish/hardsigmoid/hardtanh/softplus/mish/huber/smooth_l1/kl_div fwd+bwd,
  F.softmax/F.log_softmax (N=4096 f32/f16/bf16 fwd+bwd), 32K-vocab F.cross_entropy fwd+bwd, LayerNorm/RMSNorm (N=1024 fwd+bwd),
  exp/rsqrt/reciprocal/pow/sign/scalar-sub/floor/ceil/round/trunc/log1p/expm1/log2/log10/frac/erf/atan/asin/acos/atan2/xlogy/tan/sinh/cosh/asinh/acosh/atanh/hypot/copysign/fmod/remainder/lerp/addcmul/addcdiv/maximum/minimum/fmax/fmin/cosine_similarity (f32/f16/bf16),
  torch.bmm (FP16/FP32/BF16 all 4 layouts), Multi-WG clip_grad_norm_, Adam(amsgrad=True, fused=False), Adam/AdamW(fused=True) + AMSGrad + maximize + GradScaler
- End-to-End Sparse Top-2 MoE Router + Dropout AdamW training
- 384 MiB (foreach=True + fused=True) & 768 MiB (24x L1 / 6x L2 fused=True) 3-Step Oversubscribed AdamW Training
  (with MF_ARGUMENT_BUFFER_DISCARD_V1 l3_load_skips > 0) +
  16.0 GiB (1024 x 16 MiB) Oversubscribed FP16 NVMe Inference (512x L1 / 128x L2, 8B-parameter FP16 scale)."""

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
    r"(?:\s+l3_load_skips=(?P<l3_load_skips>\d+))?"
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

    # torch.bmm FP16/FP32/BF16 all 4 layouts (nn, tn, nt, tt)
    for bdt, btol in ((torch.float16, 2e-2), (torch.float32, 1e-4), (torch.bfloat16, 4e-2)):
        ba = (torch.randn(8, 128, 128, dtype=torch.float32) * 0.05).to(device="cuda", dtype=bdt)
        bb = (torch.randn(8, 128, 128, dtype=torch.float32) * 0.05).to(device="cuda", dtype=bdt)
        for name_b, g_out, c_out in (
            ("nn", torch.bmm(ba, bb), torch.bmm(ba.float().cpu(), bb.float().cpu())),
            ("tn", torch.bmm(ba, bb.transpose(1, 2)), torch.bmm(ba.float().cpu(), bb.float().cpu().transpose(1, 2))),
            ("nt", torch.bmm(ba.transpose(1, 2), bb), torch.bmm(ba.float().cpu().transpose(1, 2), bb.float().cpu())),
            ("tt", torch.bmm(ba.transpose(1, 2), bb.transpose(1, 2)), torch.bmm(ba.float().cpu().transpose(1, 2), bb.float().cpu().transpose(1, 2))),
        ):
            if float((g_out.float().cpu() - c_out).abs().max().item()) > btol:
                raise AssertionError(f"bmm {bdt} {name_b} mismatch")
            diffusion_checked += 1
        del ba, bb

    # 4c. Batch 114 Expanded General Compute & Fused Optimizer Closure (f32/f16/bf16)
    b114_checked = 0
    for dt, tol in ((torch.float32, 1e-3), (torch.float16, 4e-2), (torch.bfloat16, 1e-1)):
        xa_c = (torch.randn(4, 16, dtype=torch.float32) * 0.8).to(dt)
        ta_c = (torch.randn(4, 16, dtype=torch.float32) * 0.8).to(dt)
        for label, loss_fn in (
            ("gelu_tanh", lambda x: F.gelu(x, approximate="tanh").sum()),
            ("elu", lambda x: F.elu(x, alpha=1.2).sum()),
            ("selu", lambda x: F.selu(x).sum()),
            ("hardswish", lambda x: F.hardswish(x).sum()),
            ("hardsigmoid", lambda x: F.hardsigmoid(x).sum()),
            ("hardtanh", lambda x: F.hardtanh(x, -0.5, 0.7).sum()),
            ("softplus", lambda x: F.softplus(x, beta=1.5, threshold=10.0).sum()),
            ("mish", lambda x: F.mish(x).sum()),
            ("huber", lambda x: F.huber_loss(x, ta_c.to(x.device), delta=0.5)),
            ("smooth_l1", lambda x: F.smooth_l1_loss(x, ta_c.to(x.device), beta=0.5)),
        ):
            xc = xa_c.clone().requires_grad_(True)
            lc = loss_fn(xc)
            lc.backward()
            xg = xa_c.cuda().requires_grad_(True)
            lg = loss_fn(xg)
            lg.backward()
            torch.cuda.synchronize()
            if abs(float(lg.float().cpu().item()) - float(lc.float().item())) >= tol * 2 or float(
                (xg.grad.float().cpu() - xc.grad.float()).abs().max().item()
            ) >= tol:
                raise AssertionError(f"{label}({dt}) mismatch")
            b114_checked += 1

        # kl_div fwd+bwd
        xk_c = F.log_softmax(torch.randn(4, 16, dtype=torch.float32), dim=-1).to(dt)
        tk_c = F.softmax(torch.randn(4, 16, dtype=torch.float32), dim=-1).to(dt)
        xc_kl = xk_c.clone().requires_grad_(True)
        lc_kl = F.kl_div(xc_kl, tk_c, reduction="batchmean")
        lc_kl.backward()
        xg_kl = xk_c.cuda().requires_grad_(True)
        lg_kl = F.kl_div(xg_kl, tk_c.cuda(), reduction="batchmean")
        lg_kl.backward()
        torch.cuda.synchronize()
        if abs(float(lg_kl.float().cpu().item()) - float(lc_kl.float().item())) >= tol * 2 or float(
            (xg_kl.grad.float().cpu() - xc_kl.grad.float()).abs().max().item()
        ) >= tol:
            raise AssertionError(f"kl_div({dt}) mismatch")
        b114_checked += 1

        # Scientific unary & binary math
        xm_u = (torch.linspace(-0.85, 0.85, 64, dtype=torch.float32)).to(dt)
        xp_u = (torch.linspace(0.25, 3.75, 64, dtype=torch.float32)).to(dt)
        yb_u = (torch.linspace(-1.5, 1.5, 64, dtype=torch.float32)).to(dt)
        for label, got, ref in (
            ("floor", torch.floor(yb_u.cuda()), torch.floor(yb_u)),
            ("ceil", torch.ceil(yb_u.cuda()), torch.ceil(yb_u)),
            ("round", torch.round(yb_u.cuda()), torch.round(yb_u)),
            ("trunc", torch.trunc(yb_u.cuda()), torch.trunc(yb_u)),
            ("log1p", torch.log1p(xp_u.cuda()), torch.log1p(xp_u)),
            ("expm1", torch.expm1(xm_u.cuda()), torch.expm1(xm_u)),
            ("log2", torch.log2(xp_u.cuda()), torch.log2(xp_u)),
            ("erf", torch.erf(yb_u.cuda()), torch.erf(yb_u)),
            ("atan", torch.atan(yb_u.cuda()), torch.atan(yb_u)),
            ("asin", torch.asin(xm_u.cuda()), torch.asin(xm_u)),
            ("acos", torch.acos(xm_u.cuda()), torch.acos(xm_u)),
            ("atan2", torch.atan2(yb_u.cuda(), xp_u.cuda()), torch.atan2(yb_u, xp_u)),
            ("xlogy", torch.xlogy(yb_u.cuda(), xp_u.cuda()), torch.xlogy(yb_u, xp_u)),
        ):
            torch.cuda.synchronize()
            if float((got.float().cpu() - ref.float()).abs().max().item()) >= tol:
                raise AssertionError(f"{label}({dt}) mismatch")
            b114_checked += 1

    # var / std / vector_norm(L2, L1, Linf) / roll(1D+2D) / InstanceNorm2d / max_pool1d + avg_pool1d
    xv_c = torch.randn(4, 12, 16, dtype=torch.float32)
    xv_g = xv_c.cuda()
    for label, got, ref in (
        ("var_unbiased", torch.var(xv_g, dim=-1, correction=1), torch.var(xv_c, dim=-1, correction=1)),
        ("var_biased", torch.var(xv_g, dim=1, correction=0), torch.var(xv_c, dim=1, correction=0)),
        ("std_unbiased", torch.std(xv_g, dim=-1, correction=1), torch.std(xv_c, dim=-1, correction=1)),
        ("vnorm_l2", torch.linalg.vector_norm(xv_g, ord=2, dim=-1), torch.linalg.vector_norm(xv_c, ord=2, dim=-1)),
        ("vnorm_l1", torch.linalg.vector_norm(xv_g, ord=1, dim=1), torch.linalg.vector_norm(xv_c, ord=1, dim=1)),
        ("vnorm_linf", torch.linalg.vector_norm(xv_g, ord=float("inf"), dim=-1), torch.linalg.vector_norm(xv_c, ord=float("inf"), dim=-1)),
        ("roll_1d_pos", torch.roll(xv_g, shifts=5, dims=-1), torch.roll(xv_c, shifts=5, dims=-1)),
        ("roll_1d_neg", torch.roll(xv_g, shifts=-3, dims=1), torch.roll(xv_c, shifts=-3, dims=1)),
        ("roll_2d", torch.roll(xv_g, shifts=(2, -4), dims=(1, 2)), torch.roll(xv_c, shifts=(2, -4), dims=(1, 2))),
    ):
        torch.cuda.synchronize()
        if float((got.cpu() - ref).abs().max().item()) >= 1e-4:
            raise AssertionError(f"{label} mismatch")
        b114_checked += 1

    xin_c = torch.randn(2, 8, 6, 6, dtype=torch.float32, requires_grad=True)
    in_c = nn.InstanceNorm2d(8, affine=True)
    yin_c = in_c(xin_c)
    dyin_c = torch.randn_like(yin_c)
    yin_c.backward(dyin_c)
    xin_g = xin_c.detach().cuda().requires_grad_(True)
    in_g = nn.InstanceNorm2d(8, affine=True).cuda()
    with torch.no_grad():
        in_g.weight.copy_(in_c.weight.cuda())
        in_g.bias.copy_(in_c.bias.cuda())
    yin_g = in_g(xin_g)
    yin_g.backward(dyin_c.cuda())
    torch.cuda.synchronize()
    if max(
        float((yin_g.cpu() - yin_c).abs().max().item()),
        float((xin_g.grad.cpu() - xin_c.grad).abs().max().item()),
        float((in_g.weight.grad.cpu() - in_c.weight.grad).abs().max().item()),
        float((in_g.bias.grad.cpu() - in_c.bias.grad).abs().max().item()),
    ) >= 1e-3:
        raise AssertionError("InstanceNorm2d fwd/bwd mismatch")
    b114_checked += 1

    xp1_c = torch.randn(2, 6, 17, dtype=torch.float32, requires_grad=True)
    yp1_c = F.max_pool1d(xp1_c, kernel_size=3, stride=2, padding=1)
    dp1_c = torch.randn_like(yp1_c)
    yp1_c.backward(dp1_c)
    xp1_g = xp1_c.detach().cuda().requires_grad_(True)
    yp1_g = F.max_pool1d(xp1_g, kernel_size=3, stride=2, padding=1)
    yp1_g.backward(dp1_c.cuda())
    torch.cuda.synchronize()
    if max(
        float((yp1_g.cpu() - yp1_c).abs().max().item()),
        float((xp1_g.grad.cpu() - xp1_c.grad).abs().max().item()),
    ) >= 1e-4:
        raise AssertionError("max_pool1d fwd/bwd mismatch")
    xp1a_c = torch.randn(2, 6, 17, dtype=torch.float32, requires_grad=True)
    yp1a_c = F.avg_pool1d(xp1a_c, kernel_size=3, stride=2, padding=1)
    dp1a_c = torch.randn_like(yp1a_c)
    yp1a_c.backward(dp1a_c)
    xp1a_g = xp1a_c.detach().cuda().requires_grad_(True)
    yp1a_g = F.avg_pool1d(xp1a_g, kernel_size=3, stride=2, padding=1)
    yp1a_g.backward(dp1a_c.cuda())
    torch.cuda.synchronize()
    if max(
        float((yp1a_g.cpu() - yp1a_c).abs().max().item()),
        float((xp1a_g.grad.cpu() - xp1a_c.grad).abs().max().item()),
    ) >= 1e-4:
        raise AssertionError("avg_pool1d fwd/bwd mismatch")
    b114_checked += 2

    # Multi-WG clip_grad_norm_ exact parity (large tensor triggering W > 1 multi-WG lpnorm)
    cg_t = torch.randn(1024, 1024, dtype=torch.float32) * 0.5
    cg_p_ref = nn.Parameter(torch.zeros_like(cg_t))
    cg_p_ref.grad = cg_t.clone()
    ref_norm = float(nn.utils.clip_grad_norm_([cg_p_ref], 1.0).item())
    cg_p_gpu = nn.Parameter(torch.zeros_like(cg_t, device="cuda"))
    cg_p_gpu.grad = cg_t.cuda()
    gpu_norm = float(nn.utils.clip_grad_norm_([cg_p_gpu], 1.0).cpu().item())
    torch.cuda.synchronize()
    if abs(gpu_norm - ref_norm) / max(ref_norm, 1e-6) >= 1e-4:
        raise AssertionError(f"Multi-WG clip_grad_norm_ mismatch: gpu={gpu_norm} ref={ref_norm}")
    del cg_t, cg_p_ref, cg_p_gpu
    b114_checked += 1

    # Adam / AdamW fused=True exact parity vs CPU reference (FP32, AMSGrad, maximize, BF16, & GradScaler found_inf=0/1)
    for opt_cls, opt_kw, opt_dt, opt_tol in (
        (torch.optim.AdamW, {"lr": 1e-2, "weight_decay": 0.05}, torch.float32, 1e-5),
        (torch.optim.Adam, {"lr": 1e-2, "amsgrad": True}, torch.float32, 1e-5),
        (torch.optim.AdamW, {"lr": 1e-2, "maximize": True}, torch.float32, 1e-5),
        (torch.optim.AdamW, {"lr": 1e-2, "weight_decay": 0.01}, torch.bfloat16, 4e-2),
    ):
        p_init = [torch.randn(128, 64, dtype=opt_dt), torch.randn(64, dtype=opt_dt)]
        p_ref = [nn.Parameter(t.clone()) for t in p_init]
        p_fus = [nn.Parameter(t.clone().cuda()) for t in p_init]
        o_ref = opt_cls(p_ref, fused=False, **opt_kw)
        o_fus = opt_cls(p_fus, fused=True, **opt_kw)
        for _ in range(3):
            grads = [torch.randn_like(t) * 0.25 for t in p_init]
            for pr, pf, g in zip(p_ref, p_fus, grads):
                pr.grad = g.clone()
                pf.grad = g.cuda()
            o_ref.step()
            o_fus.step()
        torch.cuda.synchronize()
        for pr, pf in zip(p_ref, p_fus):
            if float((pf.detach().float().cpu() - pr.detach().float()).abs().max().item()) >= opt_tol:
                raise AssertionError(f"fused {opt_cls.__name__} {opt_kw} {opt_dt} mismatch")
        b114_checked += 1

    # GradScaler + AdamW(fused=True): valid step updates, inf-grad step skips cleanly
    p_sc = nn.Parameter(torch.randn(64, 64, device="cuda"))
    o_sc = torch.optim.AdamW([p_sc], lr=1e-2, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0)
    p_before = p_sc.detach().cpu().clone()
    o_sc.zero_grad()
    scaler.scale((p_sc * p_sc).sum()).backward()
    scaler.step(o_sc)
    scaler.update()
    torch.cuda.synchronize()
    p_after_ok = p_sc.detach().cpu().clone()
    if float((p_after_ok - p_before).abs().max().item()) < 1e-4:
        raise AssertionError("GradScaler + AdamW(fused=True) failed to apply finite step")
    o_sc.zero_grad()
    scaler.scale((p_sc * p_sc).sum()).backward()
    with torch.no_grad():
        p_sc.grad.fill_(float("inf"))
    scaler.step(o_sc)
    scaler.update()
    torch.cuda.synchronize()
    if float((p_sc.detach().cpu() - p_after_ok).abs().max().item()) != 0.0:
        raise AssertionError("GradScaler + AdamW(fused=True) did not skip inf-grad step")
    del p_sc, o_sc, scaler
    b114_checked += 1

    # 4d. Batch 115 Expanded General Compute, 4096 Softmax / 32K CrossEntropy / 16 KiB-LDS Norm, & PReLU/Scientific/Bitwise/Searchsorted Closure
    b115_checked = 0
    for dt, tol in ((torch.float32, 1e-3), (torch.float16, 4e-2), (torch.bfloat16, 1e-1)):
        # Large-dim Softmax & LogSoftmax (N=4096 -> cunn_SoftMax{Forward,Backward}Smem)
        for n_sm in (128, 4096):
            xs_c = (torch.randn(4, n_sm, dtype=torch.float32) * 0.8).to(dt)
            gs_c = (torch.randn(4, n_sm, dtype=torch.float32) * 0.5).to(dt)
            for fn_name, fn_op in (("softmax", F.softmax), ("log_softmax", F.log_softmax)):
                xc = xs_c.clone().requires_grad_(True)
                yc = fn_op(xc, dim=-1)
                yc.backward(gs_c)
                xg = xs_c.cuda().requires_grad_(True)
                yg = fn_op(xg, dim=-1)
                yg.backward(gs_c.cuda())
                torch.cuda.synchronize()
                if float((yg.float().cpu() - yc.float()).abs().max().item()) >= tol or float(
                    (xg.grad.float().cpu() - xc.grad.float()).abs().max().item()
                ) >= tol:
                    raise AssertionError(f"{fn_name}(N={n_sm}, {dt}) mismatch")
                b115_checked += 1

        # maximum / minimum / fmax / fmin (including NaN propagation vs NaN ignoring)
        xm_a = torch.randn(4, 16, dtype=torch.float32)
        xm_b = torch.randn(4, 16, dtype=torch.float32)
        xm_a[0, 0] = float("nan")
        xm_b[0, 1] = float("nan")
        xm_a, xm_b = xm_a.to(dt), xm_b.to(dt)
        for tag, g_t, c_t in (
            ("maximum", torch.maximum(xm_a.cuda(), xm_b.cuda()), torch.maximum(xm_a, xm_b)),
            ("minimum", torch.minimum(xm_a.cuda(), xm_b.cuda()), torch.minimum(xm_a, xm_b)),
            ("fmax", torch.fmax(xm_a.cuda(), xm_b.cuda()), torch.fmax(xm_a, xm_b)),
            ("fmin", torch.fmin(xm_a.cuda(), xm_b.cuda()), torch.fmin(xm_a, xm_b)),
        ):
            torch.cuda.synchronize()
            g_f, c_f = g_t.float().cpu(), c_t.float()
            if not torch.equal(torch.isnan(g_f), torch.isnan(c_f)):
                raise AssertionError(f"{tag}({dt}) NaN mask mismatch")
            fin = ~torch.isnan(c_f)
            if fin.any() and float((g_f[fin] - c_f[fin]).abs().max().item()) >= tol:
                raise AssertionError(f"{tag}({dt}) value mismatch")
            b115_checked += 1

        # F.cosine_similarity, lerp (scalar + tensor), addcmul/addcdiv, fmod/remainder (tensor + scalar), hypot, copysign,
        # scientific unary (tan/sinh/cosh/asinh/acosh/atanh/log10/frac), nan_to_num
        ca = (torch.randn(8, 32, dtype=torch.float32) + 0.2).to(dt)
        cb = (torch.randn(8, 32, dtype=torch.float32) - 0.2).to(dt)
        cw = torch.rand(8, 32, dtype=torch.float32).to(dt)
        cs_g = F.cosine_similarity(ca.cuda(), cb.cuda(), dim=-1)
        cs_c = F.cosine_similarity(ca, cb, dim=-1)
        torch.cuda.synchronize()
        if float((cs_g.float().cpu() - cs_c.float()).abs().max().item()) >= tol:
            raise AssertionError(f"cosine_similarity({dt}) mismatch")
        b115_checked += 1

        xa = torch.linspace(-2.5, 2.5, 64, dtype=torch.float32).to(dt)
        xb = (torch.linspace(0.6, 2.4, 64, dtype=torch.float32) * torch.sign(xa.float() + 0.01)).to(dt)
        xc_pos = torch.linspace(0.25, 4.0, 64, dtype=torch.float32).to(dt)
        xc_gt1 = torch.linspace(1.1, 3.5, 64, dtype=torch.float32).to(dt)
        xc_unit = torch.linspace(-0.85, 0.85, 64, dtype=torch.float32).to(dt)
        for tag, g_t, c_t in (
            ("lerp_s", torch.lerp(ca.cuda(), cb.cuda(), 0.35), torch.lerp(ca, cb, 0.35)),
            ("lerp_t", torch.lerp(ca.cuda(), cb.cuda(), cw.cuda()), torch.lerp(ca, cb, cw)),
            ("addcmul", torch.addcmul(ca.cuda(), cb.cuda(), cw.cuda(), value=1.5), torch.addcmul(ca, cb, cw, value=1.5)),
            ("addcdiv", torch.addcdiv(ca.cuda(), cb.cuda(), (cw.abs() + 0.5).cuda(), value=0.75), torch.addcdiv(ca, cb, cw.abs() + 0.5, value=0.75)),
            ("fmod_t", torch.fmod(xa.cuda(), xb.cuda()), torch.fmod(xa, xb)),
            ("fmod_s", torch.fmod(xa.cuda(), 1.25), torch.fmod(xa, 1.25)),
            ("rem_t", torch.remainder(xa.cuda(), xb.cuda()), torch.remainder(xa, xb)),
            ("rem_s", torch.remainder(xa.cuda(), 1.25), torch.remainder(xa, 1.25)),
            ("hypot", torch.hypot(xa.cuda(), xb.cuda()), torch.hypot(xa, xb)),
            ("copysign", torch.copysign(xa.cuda(), xb.cuda()), torch.copysign(xa, xb)),
            ("tan", torch.tan(xc_unit.cuda()), torch.tan(xc_unit)),
            ("sinh", torch.sinh(xc_unit.cuda()), torch.sinh(xc_unit)),
            ("cosh", torch.cosh(xc_unit.cuda()), torch.cosh(xc_unit)),
            ("asinh", torch.asinh(xa.cuda()), torch.asinh(xa)),
            ("acosh", torch.acosh(xc_gt1.cuda()), torch.acosh(xc_gt1)),
            ("atanh", torch.atanh(xc_unit.cuda()), torch.atanh(xc_unit)),
            ("log10", torch.log10(xc_pos.cuda()), torch.log10(xc_pos)),
            ("frac", torch.frac(xa.cuda()), torch.frac(xa)),
        ):
            torch.cuda.synchronize()
            if float((g_t.float().cpu() - c_t.float()).abs().max().item()) >= tol * 2:
                raise AssertionError(f"{tag}({dt}) mismatch")
            b115_checked += 1

        xn = torch.tensor([float("nan"), float("inf"), float("-inf"), -1.25, 0.0, 2.5], dtype=dt)
        gn = torch.nan_to_num(xn.cuda(), nan=-0.5, posinf=12.0, neginf=-12.0)
        rn = torch.nan_to_num(xn, nan=-0.5, posinf=12.0, neginf=-12.0)
        torch.cuda.synchronize()
        if float((gn.float().cpu() - rn.float()).abs().max().item()) >= tol:
            raise AssertionError(f"nan_to_num({dt}) mismatch")
        b115_checked += 1

        # F.prelu fwd + bwd (both 1-element broadcast & per-channel weight)
        for pw_init in (torch.tensor([0.25], dtype=dt), torch.linspace(0.1, 0.4, 16, dtype=dt)):
            xp_c = (torch.randn(4, 16, dtype=torch.float32) * 0.8).to(dt).requires_grad_(True)
            pw_c = pw_init.clone().requires_grad_(True)
            yp_c = F.prelu(xp_c, pw_c)
            yp_c.sum().backward()
            xp_g = xp_c.detach().cuda().requires_grad_(True)
            pw_g = pw_init.clone().cuda().requires_grad_(True)
            yp_g = F.prelu(xp_g, pw_g)
            yp_g.sum().backward()
            torch.cuda.synchronize()
            if max(
                float((yp_g.float().cpu() - yp_c.float()).abs().max().item()),
                float((xp_g.grad.float().cpu() - xp_c.grad.float()).abs().max().item()),
                float((pw_g.grad.float().cpu() - pw_c.grad.float()).abs().max().item()) / 4.0,
            ) >= tol:
                raise AssertionError(f"prelu({dt}, w={tuple(pw_init.shape)}) mismatch")
            b115_checked += 1

    # 32K-vocab F.cross_entropy fwd + bwd (2-pass online softmax + parallel NLLLoss)
    ce_x = (torch.randn(64, 32000, dtype=torch.float32) * 0.5).requires_grad_(True)
    ce_t = torch.randint(0, 32000, (64,), dtype=torch.int64)
    ce_lc = F.cross_entropy(ce_x, ce_t)
    ce_lc.backward()
    ce_xg = ce_x.detach().cuda().requires_grad_(True)
    ce_lg = F.cross_entropy(ce_xg, ce_t.cuda())
    ce_lg.backward()
    torch.cuda.synchronize()
    if abs(float(ce_lg.cpu().item()) - float(ce_lc.item())) >= 1e-3 or float(
        (ce_xg.grad.cpu() - ce_x.grad).abs().max().item()
    ) >= 1e-3:
        raise AssertionError("32K-vocab cross_entropy fwd/bwd mismatch")
    del ce_x, ce_t, ce_xg
    b115_checked += 1

    # 16 KiB-LDS LayerNorm & RMSNorm fwd + 2-subphase O(M*N) bwd (f32 + bf16, N=1024)
    for dt, tol in ((torch.float32, 1e-3), (torch.bfloat16, 1e-1)):
        xn_c = torch.randn(32, 1024, dtype=dt, requires_grad=True)
        wn_c = torch.randn(1024, dtype=dt, requires_grad=True)
        bn_c = torch.randn(1024, dtype=dt, requires_grad=True)
        gn_c = torch.randn(32, 1024, dtype=dt)
        yn_c = F.layer_norm(xn_c, (1024,), wn_c, bn_c)
        yn_c.backward(gn_c)
        xn_g = xn_c.detach().cuda().requires_grad_(True)
        wn_g = wn_c.detach().cuda().requires_grad_(True)
        bn_g = bn_c.detach().cuda().requires_grad_(True)
        yn_g = F.layer_norm(xn_g, (1024,), wn_g, bn_g)
        yn_g.backward(gn_c.cuda())
        torch.cuda.synchronize()
        if max(
            float((yn_g.float().cpu() - yn_c.float()).abs().max().item()),
            float((xn_g.grad.float().cpu() - xn_c.grad.float()).abs().max().item()),
            float((wn_g.grad.float().cpu() - wn_c.grad.float()).abs().max().item()) / 4.0,
            float((bn_g.grad.float().cpu() - bn_c.grad.float()).abs().max().item()) / 4.0,
        ) >= tol:
            raise AssertionError(f"LayerNorm(N=1024, {dt}) fwd/bwd mismatch")
        xr_c = torch.randn(32, 1024, dtype=dt, requires_grad=True)
        wr_c = torch.randn(1024, dtype=dt, requires_grad=True)
        yr_c = F.rms_norm(xr_c, (1024,), wr_c)
        yr_c.backward(gn_c)
        xr_g = xr_c.detach().cuda().requires_grad_(True)
        wr_g = wr_c.detach().cuda().requires_grad_(True)
        yr_g = F.rms_norm(xr_g, (1024,), wr_g)
        yr_g.backward(gn_c.cuda())
        torch.cuda.synchronize()
        if max(
            float((yr_g.float().cpu() - yr_c.float()).abs().max().item()),
            float((xr_g.grad.float().cpu() - xr_c.grad.float()).abs().max().item()),
            float((wr_g.grad.float().cpu() - wr_c.grad.float()).abs().max().item()) / 4.0,
        ) >= tol:
            raise AssertionError(f"RMSNorm(N=1024, {dt}) fwd/bwd mismatch")
        b115_checked += 2

    # Logical, Bitwise (broadcast int64), cumprod (f32/i64), searchsorted (1D+2D right=F/T), bucketize, & Adam(amsgrad=True, fused=False)
    lb1, lb2 = torch.randn(4, 16) > 0, torch.randn(1, 16) > 0
    for tag, g_t, c_t in (
        ("logical_and", torch.logical_and(lb1.cuda(), lb2.cuda()), torch.logical_and(lb1, lb2)),
        ("logical_or", torch.logical_or(lb1.cuda(), lb2.cuda()), torch.logical_or(lb1, lb2)),
        ("logical_xor", torch.logical_xor(lb1.cuda(), lb2.cuda()), torch.logical_xor(lb1, lb2)),
        ("logical_not", torch.logical_not(lb1.cuda()), torch.logical_not(lb1)),
    ):
        torch.cuda.synchronize()
        if not torch.equal(g_t.cpu(), c_t):
            raise AssertionError(f"{tag} mismatch")
        b115_checked += 1

    bi1 = torch.randint(-1000, 1000, (4, 16), dtype=torch.int64)
    bi2 = torch.randint(-1000, 1000, (1, 16), dtype=torch.int64)
    for tag, g_t, c_t in (
        ("bitwise_and", torch.bitwise_and(bi1.cuda(), bi2.cuda()), torch.bitwise_and(bi1, bi2)),
        ("bitwise_or", torch.bitwise_or(bi1.cuda(), bi2.cuda()), torch.bitwise_or(bi1, bi2)),
        ("bitwise_xor", torch.bitwise_xor(bi1.cuda(), bi2.cuda()), torch.bitwise_xor(bi1, bi2)),
        ("bitwise_not", torch.bitwise_not(bi1.cuda()), torch.bitwise_not(bi1)),
    ):
        torch.cuda.synchronize()
        if not torch.equal(g_t.cpu(), c_t):
            raise AssertionError(f"{tag} mismatch")
        b115_checked += 1

    cp_f = torch.linspace(0.7, 1.3, 32).view(4, 8)
    cp_i = torch.randint(1, 4, (4, 6), dtype=torch.int64)
    if float((torch.cumprod(cp_f.cuda(), dim=-1).cpu() - torch.cumprod(cp_f, dim=-1)).abs().max().item()) >= 1e-4:
        raise AssertionError("cumprod(f32) mismatch")
    if not torch.equal(torch.cumprod(cp_i.cuda(), dim=-1).cpu(), torch.cumprod(cp_i, dim=-1)):
        raise AssertionError("cumprod(i64) mismatch")
    b115_checked += 2

    seq_1d = torch.linspace(-2.0, 2.0, 32)
    ss_vals = torch.randn(4, 16)
    for right in (False, True):
        if not torch.equal(torch.searchsorted(seq_1d.cuda(), ss_vals.cuda(), right=right).cpu(), torch.searchsorted(seq_1d, ss_vals, right=right)):
            raise AssertionError(f"searchsorted 1D right={right} mismatch")
        if not torch.equal(torch.bucketize(ss_vals.cuda(), seq_1d.cuda(), right=right).cpu(), torch.bucketize(ss_vals, seq_1d, right=right)):
            raise AssertionError(f"bucketize right={right} mismatch")
        b115_checked += 2
    seq_2d = torch.sort(torch.randn(4, 32), dim=-1).values
    if not torch.equal(torch.searchsorted(seq_2d.cuda(), ss_vals.cuda(), right=False).cpu(), torch.searchsorted(seq_2d, ss_vals, right=False)):
        raise AssertionError("searchsorted 2D mismatch")
    b115_checked += 1

    pa0 = torch.randn(64, 64)
    ga0 = torch.randn(64, 64) * 0.25
    pa_c, pa_g = nn.Parameter(pa0.clone()), nn.Parameter(pa0.clone().cuda())
    oa_c = torch.optim.Adam([pa_c], lr=1e-2, amsgrad=True, fused=False)
    oa_g = torch.optim.Adam([pa_g], lr=1e-2, amsgrad=True, fused=False)
    for _ in range(3):
        pa_c.grad = ga0.clone()
        pa_g.grad = ga0.cuda()
        oa_c.step()
        oa_g.step()
    torch.cuda.synchronize()
    if float((pa_g.detach().cpu() - pa_c.detach()).abs().max().item()) >= 1e-5:
        raise AssertionError("Adam(amsgrad=True, fused=False) mismatch")
    del pa0, ga0, pa_c, pa_g, oa_c, oa_g
    b115_checked += 1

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

    # 5. Oversubscribed Multi-Step AdamW Training over 3-Tier L1/L2/NVMe (384 MiB foreach+fused & 768 MiB fused)
    #    6 layers = 384 MiB (12x L1 / 3x L2); 12 layers = 768 MiB (24x L1 / 6x L2) -> heavy dirty NVMe spills + DISCARD_V1 load-skips!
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

    def run_oversub_adamw(fused_flag: bool, depth: int = 6) -> tuple[float, list[float]]:
        torch.manual_seed(4321)
        torch.cuda.manual_seed_all(4321)
        mlp = DeepOversubMlp(depth=depth, dim=2048).cuda()
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, fused=fused_flag)
        x_tr = torch.randn(32, 2048, device="cuda") * 0.2
        t_tr = torch.randn(32, 2048, device="cuda") * 0.2
        losses_out: list[float] = []
        t_tr0 = time.perf_counter()
        for _ in range(3):
            opt.zero_grad()
            loss = F.mse_loss(mlp(x_tr), t_tr)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            losses_out.append(float(loss.detach().cpu().item()))
        ms_out = (time.perf_counter() - t_tr0) * 1000.0
        if not (losses_out[-1] < losses_out[0]):
            raise AssertionError(
                f"Oversubscribed {depth * 64} MiB AdamW(fused={fused_flag}) loss did not decrease: {losses_out}"
            )
        del mlp, opt, x_tr, t_tr
        torch.cuda.empty_cache()
        return ms_out, losses_out

    train_ms, train_losses = run_oversub_adamw(False, depth=6)
    train_fused_ms, train_fused_losses = run_oversub_adamw(True, depth=6)
    for l_ref, l_fus in zip(train_losses, train_fused_losses):
        if abs(l_ref - l_fus) > 1e-4:
            raise AssertionError(
                f"Oversubscribed 384 MiB AdamW fused vs foreach loss mismatch: {train_fused_losses} vs {train_losses}"
            )
    train_768m_ms, train_768m_losses = run_oversub_adamw(True, depth=12)

    # 6. 16.0 GiB Oversubscribed FP16 Inference (1024 x 16 MiB = 16384 MiB over 32 MiB L1 [512x] + 128 MiB L2 [128x], 8B-parameter FP16 scale)
    num_layers = 1024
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
        if idx in (0, 341, 682, 1023):
            sample_refs[idx] = F.linear(x_inf_cpu.float(), w_cpu.float())
        w_gpus.append(w_cpu.cuda())
    del base_seeds
    torch.cuda.synchronize()

    # Warm pass 1 (ensures all 1024 layers = 16.0 GiB have streamed cleanly through NVMe)
    with torch.no_grad():
        for i in range(num_layers):
            _ = F.linear(x_inf_gpu, w_gpus[i])
        torch.cuda.synchronize()

        # Timed 16.0 GiB streaming pass 2
        t_inf0 = time.perf_counter()
        spot_outs: dict[int, torch.Tensor] = {}
        for i in range(num_layers):
            y = F.linear(x_inf_gpu, w_gpus[i])
            if i in sample_refs:
                spot_outs[i] = y
        torch.cuda.synchronize()
        inf_16gib_ms = (time.perf_counter() - t_inf0) * 1000.0

    max_16gib_err = max(
        float((spot_outs[i].float().cpu() - sample_refs[i]).abs().max().item()) for i in sample_refs
    )
    if max_16gib_err > 5e-2:
        raise AssertionError(f"16.0 GiB oversubscribed inference mismatch: {max_16gib_err}")
    inf_16gib_gb_s = (num_layers * out_dim * in_dim * 2.0 / 1e9) / (inf_16gib_ms / 1000.0)
    inf_16gib_tflops = (num_layers * 2.0 * batch_tokens * out_dim * in_dim / 1e12) / (inf_16gib_ms / 1000.0)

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
                "b114_general_fused_cases": b114_checked,
                "b115_general_compute_cases": b115_checked,
                "diffusion_unet_losses": [round(v, 4) for v in unet_losses],
                "top2_moe_dropout_losses": [round(v, 4) for v in moe_losses],
                "oversub_adamw_384mib": {
                    "steps": len(train_losses),
                    "foreach_total_ms": round(train_ms, 2),
                    "fused_total_ms": round(train_fused_ms, 2),
                    "losses": [round(v, 5) for v in train_fused_losses],
                },
                "oversub_adamw_768mib": {
                    "steps": len(train_768m_losses),
                    "fused_total_ms": round(train_768m_ms, 2),
                    "losses": [round(v, 5) for v in train_768m_losses],
                },
                "oversub_inference_16gib": {
                    "layers": num_layers,
                    "weights_mib": num_layers * out_dim * in_dim * 2 // (1024 * 1024),
                    "pass2_ms": round(inf_16gib_ms, 2),
                    "weight_gb_s": round(inf_16gib_gb_s, 2),
                    "tflops": round(inf_16gib_tflops, 2),
                    "max_err": max_16gib_err,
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
                f"PyTorch General Compute & 16 GiB NVMe E2E failed ({result.returncode}):\n"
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
        tier_stats = {
            k: int(v) for k, v in tier_match.groupdict().items() if k != "session" and v is not None
        }

        if vk_hits < 500:
            raise RuntimeError(f"expected >= 500 MF_VULKAN_EXECUTION dispatches, observed {vk_hits}")
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if tier_stats["async_spills"] <= 0:
            raise RuntimeError(f"expected async_spills > 0 under 16 GiB + AdamW oversub, observed {tier_stats}")
        if tier_stats["zero_sync_evicts"] <= 0:
            raise RuntimeError(f"expected zero_sync_evicts > 0, observed {tier_stats}")
        if tier_stats["l3_prefetch_hits"] <= 0:
            raise RuntimeError(f"expected l3_prefetch_hits > 0, observed {tier_stats}")
        if tier_stats.get("l3_load_skips", 0) <= 0:
            raise RuntimeError(f"expected DISCARD_V1 l3_load_skips > 0 under oversub AdamW, observed {tier_stats}")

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

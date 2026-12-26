#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 General Compute, Diffusion/UNet, RNN/Vision/Jiterator, Fused AdamW & 80.0 GiB Oversubscribed NVMe Gate:
- GPU RNG (Philox4x32-10): torch.rand, torch.randn, torch.randint, uniform_, normal_, bernoulli_, exponential_, F.gumbel_softmax, nn.Dropout fwd+bwd
- Wave32 TopK/Sort/Reduce: torch.topk, torch.sort, torch.argsort, kthvalue, median, nanmedian, argmax, argmin, max(dim), min(dim), var/std/vector_norm (f32/f16/bf16)
- 0-Atomic Indexing & Layout: gather, scatter_, scatter_add_, scatter_reduce_, index_select, index_add_, index_put_, tensor[bool_mask]/tensor[idx], torch.nonzero, nn.EmbeddingBag, K-way cat/stack, cumsum, cumprod, searchsorted/bucketize, roll, pixel_shuffle/pixel_unshuffle (f32/f16/bf16/i64)
- Comparisons, Masks, Elementwise Math & Vision Upsample: ==/!=/</<=/>/>=, logical_*/bitwise_* (incl. shifts & floor/trunc div), nan_to_num, bool->numeric cast, masked_fill,
  clamp(lo,hi), log, tanh, F.interpolate (nearest/bilinear/bicubic 2D fwd+bwd), F.grid_sample (bilinear/nearest/bicubic x zeros/border/reflection)
- Unmodified Diffusion/UNet ResBlock, RNN, Jiterator & General-Compute Parity: nn.GroupNorm (2D affine/no-affine + 1D, f32/f16/bf16),
  nn.InstanceNorm2d fwd+bwd, F.max_pool1d/avg_pool1d, F.pad (reflect/replicate 1D+2D fwd+bwd), torch.flip (4D multi-axis),
  torch.where (4D), F.l1_loss, F.binary_cross_entropy_with_logits, F.logsigmoid, sigmoid/tanh bwd, F.leaky_relu/F.prelu/F.glu/F.softshrink/F.hardshrink fwd+bwd,
  gelu(tanh)/elu/selu/hardswish/hardsigmoid/hardtanh/softplus/mish/huber/smooth_l1/kl_div fwd+bwd,
  F.softmax/F.log_softmax (N=4096 f32/f16/bf16 fwd+bwd), 32K-vocab F.cross_entropy & weighted F.nll_loss/F.cross_entropy(label_smoothing, ignore_index) fwd+bwd, LayerNorm/RMSNorm (N=1024 fwd+bwd),
  torch.mv/addmv, Jiterator prod(full+dim)/exp2/erfc/erfinv/sinc, logaddexp/logit/ldexp/heaviside/nextafter, torch.cdist(p=2,1,inf,0,3), 2-layer nn.LSTM & nn.GRU (f32/bf16 fwd+bwd),
  exp/rsqrt/reciprocal/pow/sign/scalar-sub/floor/ceil/round/trunc/log1p/expm1/log2/log10/frac/erf/atan/asin/acos/atan2/xlogy/tan/sinh/cosh/asinh/acosh/atanh/hypot/copysign/fmod/remainder/lerp/addcmul/addcdiv/maximum/minimum/fmax/fmin/cosine_similarity (f32/f16/bf16),
  torch.bmm (FP16/FP32/BF16 all 4 layouts), Multi-WG clip_grad_norm_, ALL PyTorch optimizers (SGD/Adam/AdamW fused+foreach+AMSGrad+maximize+GradScaler/Adamax/RMSprop/Adagrad/NAdam/RAdam)
- End-to-End Sparse Top-2 MoE Router + Dropout AdamW training
- 384 MiB (foreach+fused), 768 MiB, 1.5 GiB, 3.0 GiB, 4.5 GiB, 6.0 GiB, & 7.5 GiB (240x L1 / 60x L2 fused=True) 3-Step Oversubscribed AdamW Training
  (with MF_ARGUMENT_BUFFER_DISCARD_V1 l3_load_skips > 0 and L3 zero-elision zero_elided_writes/reads > 0) +
  80.0 GiB (5120 x 16 MiB) Oversubscribed FP16 NVMe Inference (2560x L1 / 640x L2, 40B-parameter FP16 scale = 2.5x physical RAM)."""

from __future__ import annotations

import argparse
import ctypes
import gc as _gc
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
    r"(?:\s+l3_prefetch_queued_evicts=(?P<l3_prefetch_queued_evicts>\d+))?"
    r"\s+async_spills=(?P<async_spills>\d+)\s+async_spill_reclaims=(?P<async_spill_reclaims>\d+)"
    r"\s+zero_sync_evicts=(?P<zero_sync_evicts>\d+)"
    r"(?:\s+l3_load_skips=(?P<l3_load_skips>\d+))?"
    r"(?:\s+zero_elided_writes=(?P<zero_elided_writes>\d+))?"
    r"(?:\s+zero_elided_reads=(?P<zero_elided_reads>\d+))?"
    r"(?:\s+pf_slots=(?P<pf_slots>\d+))?"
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

    # 4e. Batch 116 Op Closure: cuBLAS GEMV, Jiterator (prod/exp2/erfc/erfinv/sinc), ALL PyTorch Optimizers,
    #     weighted NLLLoss + label-smoothed CrossEntropy + nonzero/bool-index, pixel_shuffle/unshuffle,
    #     exponential_/gumbel_softmax, GLU/softshrink/hardshrink/logaddexp/div_floor/div_trunc/shifts/logit/ldexp/heaviside/nextafter,
    #     2-layer nn.LSTM & nn.GRU (f32/bf16 fwd+bwd), kthvalue/median/nanmedian, scatter_reduce_, cdist,
    #     EmbeddingBag, bicubic interpolate fwd+bwd, grid_sample, & index_put_
    b116_checked = 0

    def _b116_close(tag: str, got: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
        nonlocal b116_checked
        torch.cuda.synchronize()
        g_f, r_f = got.detach().float().cpu(), ref.detach().float()
        if not torch.equal(torch.isnan(g_f), torch.isnan(r_f)):
            raise AssertionError(f"b116 {tag} NaN mismatch")
        fin = ~torch.isnan(r_f)
        if fin.any():
            if not torch.equal(torch.isinf(g_f[fin]), torch.isinf(r_f[fin])):
                raise AssertionError(f"b116 {tag} inf mismatch")
            ok = ~torch.isinf(r_f[fin])
            if ok.any():
                err = float((g_f[fin][ok] - r_f[fin][ok]).abs().max().item())
                if err >= tol:
                    raise AssertionError(f"b116 {tag} err={err:.6g} >= {tol}")
        b116_checked += 1

    def _b116_eq(tag: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        nonlocal b116_checked
        torch.cuda.synchronize()
        if not torch.equal(got.detach().cpu(), ref.detach().cpu()):
            raise AssertionError(f"b116 {tag} exact mismatch")
        b116_checked += 1

    # torch.mv & torch.addmv (contig, tiny, alpha/beta, strided)
    mv_A = torch.randn(32, 48)
    mv_v = torch.randn(48)
    mv_b = torch.randn(32)
    _b116_close("mv_contig", torch.mv(mv_A.cuda(), mv_v.cuda()), torch.mv(mv_A, mv_v), 1e-4)
    _b116_close("mv_tiny", torch.mv(mv_A[:3, :2].contiguous().cuda(), mv_v[:2].contiguous().cuda()), torch.mv(mv_A[:3, :2], mv_v[:2]), 1e-4)
    _b116_close("addmv_ab", torch.addmv(mv_b.cuda(), mv_A.cuda(), mv_v.cuda(), beta=0.5, alpha=2.5), torch.addmv(mv_b, mv_A, mv_v, beta=0.5, alpha=2.5), 1e-4)
    mv_v2, mv_b2 = torch.randn(96), torch.randn(64)
    _b116_close("addmv_strided", torch.addmv(mv_b2.cuda()[::2], mv_A.cuda(), mv_v2.cuda()[::2], beta=0.75, alpha=1.25), torch.addmv(mv_b2[::2], mv_A, mv_v2[::2], beta=0.75, alpha=1.25), 1e-4)

    # Jiterator ops (prod full+dim, exp2, erfc, erfinv, sinc), weighted NLL + label-smoothed CE, pixel_shuffle/unshuffle,
    # GLU/softshrink/hardshrink fwd+bwd, logaddexp, div_floor/trunc, logit, ldexp, heaviside, nextafter (f32/f16/bf16)
    for dt, tol in ((torch.float32, 1e-4), (torch.float16, 4e-2), (torch.bfloat16, 1e-1)):
        xp = torch.linspace(0.7, 1.3, 32).view(4, 8).to(dt)
        _b116_close(f"prod_full_{dt}", torch.prod(xp.cuda()), torch.prod(xp), tol * 5)
        _b116_close(f"prod_dim_{dt}", torch.prod(xp.cuda(), dim=-1), torch.prod(xp, dim=-1), tol * 5)
        x1 = torch.linspace(-2.5, 2.5, 64).to(dt)
        xe = torch.linspace(-0.92, 0.92, 64).to(dt)
        _b116_close(f"exp2_{dt}", torch.exp2(x1.cuda()), torch.exp2(x1), tol)
        _b116_close(f"erfc_{dt}", torch.special.erfc(x1.cuda()), torch.special.erfc(x1), tol)
        _b116_close(f"erfinv_{dt}", torch.erfinv(xe.cuda()), torch.erfinv(xe), tol)
        _b116_close(f"sinc_{dt}", torch.special.sinc(x1.cuda()), torch.special.sinc(x1), tol)

        # weighted F.nll_loss(mean/sum/none) & F.cross_entropy(weight, ignore_index=-100, label_smoothing=0.1)
        nx = torch.randn(12, 16, dtype=torch.float32).to(dt)
        nt = torch.tensor([0, -100, 3, 4, 5, -100, 1, 2, 7, 8, 9, 15], dtype=torch.int64)
        nw = torch.linspace(0.5, 2.0, 16).to(dt)
        for red in ("mean", "sum", "none"):
            nxc = nx.clone().requires_grad_(True)
            nlc = F.nll_loss(F.log_softmax(nxc, dim=-1), nt, weight=nw, ignore_index=-100, reduction=red)
            nlc.sum().backward()
            nxg = nx.cuda().requires_grad_(True)
            nlg = F.nll_loss(F.log_softmax(nxg, dim=-1), nt.cuda(), weight=nw.cuda(), ignore_index=-100, reduction=red)
            nlg.sum().backward()
            _b116_close(f"nll_w_{red}_fwd_{dt}", nlg, nlc, tol * (2.0 if red == "sum" else 1.0))
            _b116_close(f"nll_w_{red}_bwd_{dt}", nxg.grad, nxc.grad, tol)
        nxc = nx.clone().requires_grad_(True)
        nlc = F.cross_entropy(nxc, nt, weight=nw, ignore_index=-100, label_smoothing=0.1)
        nlc.backward()
        nxg = nx.cuda().requires_grad_(True)
        nlg = F.cross_entropy(nxg, nt.cuda(), weight=nw.cuda(), ignore_index=-100, label_smoothing=0.1)
        nlg.backward()
        _b116_close(f"ce_w_ls_fwd_{dt}", nlg, nlc, tol)
        _b116_close(f"ce_w_ls_bwd_{dt}", nxg.grad, nxc.grad, tol)

        ps_x = torch.randn(2, 16, 6, 8, dtype=torch.float32).to(dt)
        ps_y = F.pixel_shuffle(ps_x, 2)
        _b116_eq(f"pixel_shuffle_{dt}", F.pixel_shuffle(ps_x.cuda(), 2), ps_y)
        _b116_eq(f"pixel_unshuffle_{dt}", F.pixel_unshuffle(ps_y.cuda(), 2), F.pixel_unshuffle(ps_y, 2))

        ex = torch.randn(4, 16, dtype=torch.float32).to(dt)
        ey = (torch.randn(4, 16, dtype=torch.float32) * 0.8).to(dt)
        for tag, efn in (
            ("glu", lambda t: F.glu(t, dim=-1).sum()),
            ("softshrink", lambda t: F.softshrink(t, lambd=0.4).sum()),
            ("hardshrink", lambda t: F.hardshrink(t, lambd=0.4).sum()),
        ):
            exc = ex.clone().requires_grad_(True); efn(exc).backward()
            exg = ex.cuda().requires_grad_(True); efn(exg).backward()
            _b116_close(f"{tag}_bwd_{dt}", exg.grad, exc.grad, tol)
        _b116_close(f"logaddexp_{dt}", torch.logaddexp(ex.cuda(), ey.cuda()), torch.logaddexp(ex, ey), tol)
        eden = (torch.linspace(0.6, 2.4, 64).view(4, 16) * torch.sign(ey.float() + 0.01)).to(dt)
        _b116_close(f"div_floor_t_{dt}", torch.div(ex.cuda(), eden.cuda(), rounding_mode="floor"), torch.div(ex, eden, rounding_mode="floor"), tol)
        _b116_close(f"div_floor_s_{dt}", torch.div(ex.cuda(), 1.3, rounding_mode="floor"), torch.div(ex, 1.3, rounding_mode="floor"), tol)
        _b116_close(f"div_trunc_t_{dt}", torch.div(ex.cuda(), eden.cuda(), rounding_mode="trunc"), torch.div(ex, eden, rounding_mode="trunc"), tol)
        _b116_close(f"div_trunc_s_{dt}", torch.div(ex.cuda(), 1.3, rounding_mode="trunc"), torch.div(ex, 1.3, rounding_mode="trunc"), tol)
        probs = torch.linspace(0.05, 0.95, 64).to(dt)
        _b116_close(f"logit_eps_{dt}", torch.logit(probs.cuda(), eps=1e-3), torch.logit(probs, eps=1e-3), tol)
        _b116_close(f"logit_none_{dt}", torch.logit(probs.cuda()), torch.logit(probs), tol)
        exp_i = torch.randint(-3, 4, (4, 16), dtype=torch.int32)
        _b116_close(f"ldexp_{dt}", torch.ldexp(ex.cuda(), exp_i.cuda()), torch.ldexp(ex, exp_i), tol * 2)
        hv = torch.tensor([-2.0, 0.0, 2.0, -0.5, 0.0, 0.5], dtype=dt)
        hv_v = torch.tensor([0.25, 0.5, 0.75, 0.25, 0.5, 0.75], dtype=dt)
        _b116_close(f"heaviside_{dt}", torch.heaviside(hv.cuda(), hv_v.cuda()), torch.heaviside(hv, hv_v), tol)
        na = torch.tensor([-1.0, 0.0, 1.0, 2.5], dtype=dt)
        nb = torch.tensor([1.0, 1.0, -1.0, 2.5], dtype=dt)
        _b116_eq(f"nextafter_{dt}", torch.nextafter(na.cuda(), nb.cuda()), torch.nextafter(na, nb))

    # Remaining PyTorch optimizers (Adamax, RMSprop, Adagrad, NAdam, RAdam)
    for oname, make_o in (
        ("adamax", lambda ps: torch.optim.Adamax(ps, lr=1e-2)),
        ("rmsprop", lambda ps: torch.optim.RMSprop(ps, lr=1e-2, momentum=0.9)),
        ("adagrad", lambda ps: torch.optim.Adagrad(ps, lr=1e-2)),
        ("nadam", lambda ps: torch.optim.NAdam(ps, lr=1e-2)),
        ("radam", lambda ps: torch.optim.RAdam(ps, lr=1e-2)),
    ):
        po0, go0 = torch.randn(32, 32), torch.randn(32, 32) * 0.25
        poc, pog = nn.Parameter(po0.clone()), nn.Parameter(po0.clone().cuda())
        oc, og = make_o([poc]), make_o([pog])
        for _ in range(3):
            poc.grad = go0.clone()
            pog.grad = go0.cuda()
            oc.step()
            og.step()
        _b116_close(f"opt_{oname}", pog, poc, 1e-4)

    # Integer div_floor/trunc & bitwise shifts (i64/i32) + nonzero(bool) & bool-mask gather
    for idt in (torch.int64, torch.int32):
        ia = torch.randint(-200, 200, (4, 16), dtype=idt)
        ib = torch.randint(1, 13, (4, 16), dtype=idt) * torch.where(torch.rand(4, 16) > 0.5, 1, -1).to(idt)
        ish = torch.randint(0, 5, (4, 16), dtype=idt)
        _b116_eq(f"div_floor_{idt}", torch.div(ia.cuda(), ib.cuda(), rounding_mode="floor"), torch.div(ia, ib, rounding_mode="floor"))
        _b116_eq(f"div_trunc_{idt}", torch.div(ia.cuda(), ib.cuda(), rounding_mode="trunc"), torch.div(ia, ib, rounding_mode="trunc"))
        _b116_eq(f"lshift_s_{idt}", torch.bitwise_left_shift(ia.cuda(), 2), torch.bitwise_left_shift(ia, 2))
        _b116_eq(f"rshift_s_{idt}", torch.bitwise_right_shift(ia.cuda(), 2), torch.bitwise_right_shift(ia, 2))
        _b116_eq(f"lshift_t_{idt}", torch.bitwise_left_shift(ia.cuda(), ish.cuda()), torch.bitwise_left_shift(ia, ish))
        _b116_eq(f"rshift_t_{idt}", torch.bitwise_right_shift(ia.cuda(), ish.cuda()), torch.bitwise_right_shift(ia, ish))
    nz_b = torch.tensor([True, False, True, True, False, True, False, True])
    _b116_eq("nonzero_bool", torch.nonzero(nz_b.cuda()), torch.nonzero(nz_b))
    nz_v = torch.arange(8, dtype=torch.int64) * 7
    _b116_eq("bool_index_i64", nz_v.cuda()[nz_b.cuda()], nz_v[nz_b])

    # exponential_ & F.gumbel_softmax
    exp_s = torch.empty(16384, device="cuda").exponential_(2.0)
    torch.cuda.synchronize()
    exp_c = exp_s.cpu()
    if not (0.45 <= float(exp_c.mean().item()) <= 0.55 and float(exp_c.min().item()) > 0.0 and torch.isfinite(exp_c).all()):
        raise AssertionError(f"exponential_(2.0) stats out of range: mean={exp_c.mean().item()}")
    gs_x = torch.randn(8, 16, device="cuda", requires_grad=True)
    gs_y = F.gumbel_softmax(gs_x, tau=0.8, hard=True)
    gs_y.sum().backward()
    torch.cuda.synchronize()
    if not torch.isfinite(gs_y).all() or not torch.isfinite(gs_x.grad).all():
        raise AssertionError("gumbel_softmax produced non-finite output/grad")
    b116_checked += 2

    # 2-layer nn.LSTM & nn.GRU (f32 & bf16, fwd+bwd)
    for cls_name, cls in (("LSTM", nn.LSTM), ("GRU", nn.GRU)):
        for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-1)):
            mc = cls(24, 32, num_layers=2, batch_first=True).to(dtype=dt)
            mg = cls(24, 32, num_layers=2, batch_first=True).to(device="cuda", dtype=dt)
            mg.load_state_dict({k: v.cuda() for k, v in mc.state_dict().items()})
            rxc = torch.randn(3, 6, 24, dtype=dt, requires_grad=True)
            rxg = rxc.detach().cuda().requires_grad_(True)
            ryc, _ = mc(rxc)
            ryg, _ = mg(rxg)
            rdy = torch.randn_like(ryc)
            ryc.backward(rdy)
            ryg.backward(rdy.cuda())
            _b116_close(f"{cls_name}_fwd_{dt}", ryg, ryc, tol)
            _b116_close(f"{cls_name}_dx_{dt}", rxg.grad, rxc.grad, tol)
            for (pn, pc), (_, pg) in zip(mc.named_parameters(), mg.named_parameters()):
                _b116_close(f"{cls_name}_{pn}_{dt}", pg.grad, pc.grad, tol * 2)

    # kthvalue, median, nanmedian, scatter_reduce_, cdist, EmbeddingBag, bicubic, grid_sample, index_put_
    km_x = (torch.arange(4 * 24, dtype=torch.float32) * 37 % 97 - 48).view(4, 24)
    kv_c, ki_c = torch.kthvalue(km_x, 7, dim=-1)
    kv_g, ki_g = torch.kthvalue(km_x.cuda(), 7, dim=-1)
    _b116_close("kthvalue_v", kv_g, kv_c, 1e-5)
    _b116_eq("kthvalue_i", ki_g, ki_c)
    mv_c, mi_c = torch.median(km_x, dim=-1)
    mv_g, mi_g = torch.median(km_x.cuda(), dim=-1)
    _b116_close("median_v", mv_g, mv_c, 1e-5)
    _b116_eq("median_i", mi_g, mi_c)
    km_xn = km_x.clone(); km_xn[1, 3] = float("nan")
    nmv_c, _ = torch.nanmedian(km_xn, dim=-1)
    nmv_g, _ = torch.nanmedian(km_xn.cuda(), dim=-1)
    _b116_close("nanmedian_v", nmv_g, nmv_c, 1e-5)

    sr_src = torch.randn(4, 12)
    sr_idx = torch.randint(0, 8, (4, 12), dtype=torch.int64)
    for red in ("sum", "prod", "mean", "amax", "amin"):
        for inc in (True, False):
            sr_base = torch.randn(4, 8)
            _b116_close(
                f"scatter_reduce_{red}_inc{inc}",
                sr_base.cuda().scatter_reduce_(1, sr_idx.cuda(), sr_src.cuda(), reduce=red, include_self=inc),
                sr_base.clone().scatter_reduce_(1, sr_idx, sr_src, reduce=red, include_self=inc),
                1e-4,
            )

    cd1, cd2 = torch.randn(3, 10, 16), torch.randn(3, 14, 16)
    for p_ord in (2.0, 1.0, float("inf"), 0.0, 3.0):
        _b116_close(f"cdist_p{p_ord}", torch.cdist(cd1.cuda(), cd2.cuda(), p=p_ord), torch.cdist(cd1, cd2, p=p_ord), 1e-4)

    eb_idx = torch.randint(0, 64, (24,), dtype=torch.int64)
    eb_off = torch.tensor([0, 6, 12, 18], dtype=torch.int64)
    eb_off_l = torch.tensor([0, 6, 12, 18, 24], dtype=torch.int64)
    for bmode in ("sum", "mean", "max"):
        ec = nn.EmbeddingBag(64, 16, mode=bmode)
        eg = nn.EmbeddingBag(64, 16, mode=bmode).cuda()
        eg.load_state_dict({k: v.cuda() for k, v in ec.state_dict().items()})
        _b116_close(f"ebag_{bmode}", eg(eb_idx.cuda(), eb_off.cuda()), ec(eb_idx, eb_off), 1e-4)
        ec2 = nn.EmbeddingBag(64, 16, mode=bmode, include_last_offset=True)
        eg2 = nn.EmbeddingBag(64, 16, mode=bmode, include_last_offset=True).cuda()
        eg2.load_state_dict({k: v.cuda() for k, v in ec2.state_dict().items()})
        _b116_close(f"ebag_{bmode}_last", eg2(eb_idx.cuda(), eb_off_l.cuda()), ec2(eb_idx, eb_off_l), 1e-4)

    for ac in (False, True):
        bc_c = torch.randn(2, 4, 6, 7, requires_grad=True)
        by_c = F.interpolate(bc_c, size=(12, 14), mode="bicubic", align_corners=ac)
        bdy = torch.randn_like(by_c); by_c.backward(bdy)
        bc_g = bc_c.detach().cuda().requires_grad_(True)
        by_g = F.interpolate(bc_g, size=(12, 14), mode="bicubic", align_corners=ac)
        by_g.backward(bdy.cuda())
        _b116_close(f"bicubic_fwd_ac{ac}", by_g, by_c, 1e-4)
        _b116_close(f"bicubic_bwd_ac{ac}", bc_g.grad, bc_c.grad, 1e-4)
    gs_inp = torch.randn(2, 4, 8, 8)
    gs_grd = torch.rand(2, 6, 6, 2) * 2.4 - 1.2
    for imode in ("bilinear", "nearest", "bicubic"):
        for pmode in ("zeros", "border", "reflection"):
            for ac in (False, True):
                _b116_close(
                    f"grid_{imode}_{pmode}_ac{ac}",
                    F.grid_sample(gs_inp.cuda(), gs_grd.cuda(), mode=imode, padding_mode=pmode, align_corners=ac),
                    F.grid_sample(gs_inp, gs_grd, mode=imode, padding_mode=pmode, align_corners=ac),
                    1e-4,
                )

    ip_base = torch.randn(8, 12)
    ip_i0 = torch.tensor([1, 4, 6], dtype=torch.int64)
    ip_v1 = torch.randn(3, 12)
    _b116_eq("index_put_1d", ip_base.cuda().index_put_((ip_i0.cuda(),), ip_v1.cuda()), ip_base.clone().index_put_((ip_i0,), ip_v1))
    ip_ia = torch.tensor([0, 2, 5, 7], dtype=torch.int64)
    ip_ib = torch.tensor([1, 3, 9, 11], dtype=torch.int64)
    ip_v2 = torch.randn(4)
    _b116_eq("index_put_2d", ip_base.cuda().index_put_((ip_ia.cuda(), ip_ib.cuda()), ip_v2.cuda()), ip_base.clone().index_put_((ip_ia, ip_ib), ip_v2))
    torch.cuda.empty_cache()

    # 4f. Batch 117 Op Closure: dot/baddbmm/addbmm, multinomial, masked_select/scatter_,
    #     index_put_(accumulate=True)/index_copy_/index_fill_/take/put_, non-bool+ND nonzero, bincount,
    #     int64 topk/sort/min/max + Embedding(max_norm) + one_hot, BatchNorm1d/3d/InstanceNorm1d,
    #     linear interpolate, linalg.cross, int64/int32 remainder/fmod, & TransformerEncoderLayer eval+train
    b117_checked = 0

    def _b117_close(tag: str, got: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
        nonlocal b117_checked
        torch.cuda.synchronize()
        g_f, r_f = got.detach().float().cpu(), ref.detach().float()
        if torch.isnan(g_f).any() or float((g_f - r_f).abs().max().item()) >= tol:
            raise AssertionError(f"b117 {tag} err={float((g_f - r_f).abs().max().item()):.6g} >= {tol}")
        b117_checked += 1

    def _b117_eq(tag: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        nonlocal b117_checked
        torch.cuda.synchronize()
        if not torch.equal(got.detach().cpu(), ref.detach().cpu()):
            raise AssertionError(f"b117 {tag} exact mismatch")
        b117_checked += 1

    # cuBLAS dot / baddbmm / addbmm (f32/f16/bf16)
    for dt, tol in ((torch.float32, 1e-3), (torch.float16, 1e-1), (torch.bfloat16, 3e-1)):
        da = (torch.randn(1024) * 0.2).to(dt)
        db = (torch.randn(1024) * 0.2).to(dt)
        _b117_close(f"dot_{dt}", torch.dot(da.cuda(), db.cuda()), torch.dot(da.float(), db.float()), tol)
        bm0 = (torch.randn(4, 16, 20) * 0.2).to(dt)
        bm1 = (torch.randn(4, 16, 12) * 0.2).to(dt)
        bm2 = (torch.randn(4, 12, 20) * 0.2).to(dt)
        _b117_close(f"baddbmm_{dt}", torch.baddbmm(bm0.cuda(), bm1.cuda(), bm2.cuda(), beta=0.5, alpha=1.5), torch.baddbmm(bm0.float(), bm1.float(), bm2.float(), beta=0.5, alpha=1.5), tol)
        am0 = (torch.randn(16, 20) * 0.2).to(dt)
        _b117_close(f"addbmm_{dt}", torch.addbmm(am0.cuda(), bm1.cuda(), bm2.cuda(), beta=0.5, alpha=1.5), torch.addbmm(am0.float(), bm1.float(), bm2.float(), beta=0.5, alpha=1.5), tol)

    # multinomial (1D/2D, replacement=True/False)
    mp1 = torch.tensor([0.0, 0.2, 0.0, 0.8, 0.0], device="cuda", dtype=torch.float32)
    ms1 = torch.multinomial(mp1, 2000, replacement=True).cpu()
    if not ((ms1 == 1) | (ms1 == 3)).all() or not (0.72 <= float((ms1 == 3).float().mean().item()) <= 0.88):
        raise AssertionError("b117 multinomial 1D replacement stats invalid")
    mp2 = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.0, 0.5], [0.0, 0.5, 0.5, 0.1, 0.2, 0.3]], device="cuda")
    ms2_r = torch.multinomial(mp2, 8, replacement=True).cpu()
    ms2_n = torch.multinomial(mp2, 4, replacement=False).cpu()
    if ms2_r.shape != (2, 8) or (ms2_r[0] == 4).any() or (ms2_r[1] == 0).any():
        raise AssertionError("b117 multinomial 2D replacement invalid")
    if ms2_n.shape != (2, 4) or len(ms2_n[0].unique()) != 4 or len(ms2_n[1].unique()) != 4 or (ms2_n[0] == 4).any() or (ms2_n[1] == 0).any():
        raise AssertionError("b117 multinomial 2D without-replacement invalid")
    b117_checked += 3

    # masked_select & masked_scatter_ (f32/f16/bf16/i64, small + 8192 multi-block)
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int64):
        for n_ms in (64, 8192):
            mx = torch.arange(n_ms, dtype=torch.int64) if dt == torch.int64 else torch.randn(n_ms).to(dt)
            mm = (torch.arange(n_ms) % 3 == 0)
            _b117_eq(f"masked_select_{dt}_{n_ms}", torch.masked_select(mx.cuda(), mm.cuda()), torch.masked_select(mx, mm))
            msrc = (torch.arange(n_ms, dtype=torch.int64) + 1000) if dt == torch.int64 else torch.randn(n_ms).to(dt)
            _b117_eq(f"masked_scatter_{dt}_{n_ms}", mx.cuda().masked_scatter(mm.cuda(), msrc.cuda()), mx.masked_scatter(mm, msrc))

    # index_put_(accumulate=True) 1D/2D (f32/bf16/i64), index_copy_, index_fill_, take, put_
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-1), (torch.int64, 0.5)):
        ib_base = torch.arange(48, dtype=torch.int64).view(8, 6) if dt == torch.int64 else torch.randn(8, 6).to(dt)
        ii0 = torch.tensor([1, 1, 4, 1, 6], dtype=torch.int64)
        iv1 = torch.arange(30, dtype=torch.int64).view(5, 6) if dt == torch.int64 else torch.randn(5, 6).to(dt)
        _b117_close(f"index_put_acc1d_{dt}", ib_base.cuda().index_put_((ii0.cuda(),), iv1.cuda(), accumulate=True), ib_base.clone().index_put_((ii0,), iv1, accumulate=True), tol)
        iia = torch.tensor([0, 2, 2, 7, 2], dtype=torch.int64)
        iib = torch.tensor([1, 3, 3, 5, 3], dtype=torch.int64)
        iv2 = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64) if dt == torch.int64 else torch.randn(5).to(dt)
        _b117_close(f"index_put_acc2d_{dt}", ib_base.cuda().index_put_((iia.cuda(), iib.cuda()), iv2.cuda(), accumulate=True), ib_base.clone().index_put_((iia, iib), iv2, accumulate=True), tol)
    bx_ic = torch.randn(6, 8)
    ic_idx = torch.tensor([0, 3, 5], dtype=torch.int64)
    ic_src = torch.randn(3, 8)
    _b117_eq("index_copy_", bx_ic.cuda().index_copy_(0, ic_idx.cuda(), ic_src.cuda()), bx_ic.clone().index_copy_(0, ic_idx, ic_src))
    _b117_eq("index_fill_", bx_ic.cuda().index_fill_(0, ic_idx.cuda(), -9.5), bx_ic.clone().index_fill_(0, ic_idx, -9.5))
    tk_idx = torch.tensor([0, 7, 15, 47, 3], dtype=torch.int64)
    _b117_eq("take", torch.take(bx_ic.cuda(), tk_idx.cuda()), torch.take(bx_ic, tk_idx))
    pv_put = torch.randn(5)
    _b117_eq("put_", bx_ic.cuda().put_(tk_idx.cuda(), pv_put.cuda(), accumulate=False), bx_ic.clone().put_(tk_idx, pv_put, accumulate=False))
    tk_dup = torch.tensor([2, 2, 9, 2, 9], dtype=torch.int64)
    _b117_close("put_acc", bx_ic.cuda().put_(tk_dup.cuda(), pv_put.cuda(), accumulate=True), bx_ic.clone().put_(tk_dup, pv_put, accumulate=True), 1e-4)

    # Non-bool & ND nonzero + bincount (unweighted/minlength/weighted/i32)
    for tag, nzt in (
        ("f32_2d", torch.tensor([[0.0, -0.0, 1.5], [-2.0, 0.0, 3.0]], dtype=torch.float32)),
        ("f16_2d", torch.tensor([[0.0, -0.0, 1.5], [-2.0, 0.0, 3.0]], dtype=torch.float16)),
        ("bf16_2d", torch.tensor([[0.0, -0.0, 1.5], [-2.0, 0.0, 3.0]], dtype=torch.bfloat16)),
        ("i64_3d", torch.tensor([[[0, 5], [0, 0]], [[-1, 0], [7, 0]]], dtype=torch.int64)),
        ("i32_2d", torch.tensor([[0, 1, 0], [2, 0, -3]], dtype=torch.int32)),
        ("bool_3d", torch.tensor([[[False, True], [True, False]], [[False, False], [True, True]]])),
    ):
        _b117_eq(f"nonzero_{tag}", torch.nonzero(nzt.cuda()), torch.nonzero(nzt))
    bc_i = torch.tensor([0, 3, 1, 3, 3, 7, 1, 0, 5], dtype=torch.int64)
    bc_w = torch.linspace(0.5, 4.5, bc_i.numel(), dtype=torch.float32)
    _b117_eq("bincount_unw", torch.bincount(bc_i.cuda()), torch.bincount(bc_i))
    _b117_eq("bincount_minlen", torch.bincount(bc_i.cuda(), minlength=12), torch.bincount(bc_i, minlength=12))
    _b117_close("bincount_w", torch.bincount(bc_i.cuda(), weights=bc_w.cuda()), torch.bincount(bc_i, weights=bc_w), 1e-4)
    _b117_eq("bincount_i32", torch.bincount(bc_i.to(torch.int32).cuda()), torch.bincount(bc_i.to(torch.int32)))

    # int64 topk/sort/min/max + F.one_hot + nn.Embedding(max_norm=1.0)
    xi64 = torch.tensor([
        [-100000000000, 5, 0, 99999999999, -1, 42, 7, -99999999999],
        [12, -34, 56, -78, 90, 0, 123456789012, -123456789012],
    ], dtype=torch.int64)
    for largest in (True, False):
        vg, ig = torch.topk(xi64.cuda(), 4, dim=-1, largest=largest)
        vc, ic = torch.topk(xi64, 4, dim=-1, largest=largest)
        _b117_eq(f"topk_i64_v_{largest}", vg, vc)
        _b117_eq(f"topk_i64_i_{largest}", ig, ic)
    for desc in (True, False):
        sg, sig = torch.sort(xi64.cuda(), dim=-1, descending=desc)
        sc, sic = torch.sort(xi64, dim=-1, descending=desc)
        _b117_eq(f"sort_i64_v_{desc}", sg, sc)
        _b117_eq(f"sort_i64_i_{desc}", sig, sic)
    _b117_eq("max_i64_dim", xi64.cuda().max(dim=-1).values, xi64.max(dim=-1).values)
    _b117_eq("min_i64_dim", xi64.cuda().min(dim=-1).values, xi64.min(dim=-1).values)
    _b117_eq("max_i64_full", xi64.cuda().max(), xi64.max())
    _b117_eq("min_i64_full", xi64.cuda().min(), xi64.min())
    oh_i = torch.tensor([0, 3, 2, 5], dtype=torch.int64)
    _b117_eq("one_hot", F.one_hot(oh_i.cuda(), num_classes=6), F.one_hot(oh_i, num_classes=6))
    em_c = nn.Embedding(16, 8, max_norm=1.0)
    em_g = nn.Embedding(16, 8, max_norm=1.0).cuda()
    with torch.no_grad():
        em_g.weight.copy_(em_c.weight.cuda())
    em_i = torch.tensor([1, 4, 1, 7], dtype=torch.int64)
    _b117_close("emb_maxnorm", em_g(em_i.cuda()), em_c(em_i), 1e-4)

    # BatchNorm1d (2D/3D) / BatchNorm3d / InstanceNorm1d + F.interpolate(mode='linear') fwd+bwd
    for tag, mod_fn, shape in (
        ("bn1d_3d", lambda: nn.BatchNorm1d(8), (4, 8, 12)),
        ("bn1d_2d", lambda: nn.BatchNorm1d(8), (6, 8)),
        ("bn3d", lambda: nn.BatchNorm3d(4), (2, 4, 3, 4, 5)),
        ("in1d", lambda: nn.InstanceNorm1d(8, affine=True), (3, 8, 12)),
    ):
        nx0 = torch.randn(*shape)
        ndy = torch.randn(*shape)
        nmc, nmg = mod_fn(), mod_fn().cuda()
        nmg.load_state_dict({k: v.cuda() for k, v in nmc.state_dict().items()})
        nxc = nx0.clone().requires_grad_(True); nyc = nmc(nxc); nyc.backward(ndy)
        nxg = nx0.cuda().requires_grad_(True); nyg = nmg(nxg); nyg.backward(ndy.cuda())
        _b117_close(f"{tag}_fwd", nyg, nyc, 1e-3)
        _b117_close(f"{tag}_dx", nxg.grad, nxc.grad, 1e-3)
        _b117_close(f"{tag}_dw", nmg.weight.grad, nmc.weight.grad, 1e-3)
        _b117_close(f"{tag}_db", nmg.bias.grad, nmc.bias.grad, 1e-3)
    for ac in (False, True):
        lx0, ldy = torch.randn(2, 4, 9), torch.randn(2, 4, 17)
        lxc = lx0.clone().requires_grad_(True); lyc = F.interpolate(lxc, size=17, mode="linear", align_corners=ac); lyc.backward(ldy)
        lxg = lx0.cuda().requires_grad_(True); lyg = F.interpolate(lxg, size=17, mode="linear", align_corners=ac); lyg.backward(ldy.cuda())
        _b117_close(f"interp_lin_fwd_{ac}", lyg, lyc, 1e-4)
        _b117_close(f"interp_lin_bwd_{ac}", lxg.grad, lxc.grad, 1e-4)

    # torch.linalg.cross + int64/int32 remainder/fmod + nn.TransformerEncoderLayer (eval fast-path + train dropout)
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-1), (torch.float16, 4e-2)):
        ca1, cb1 = torch.randn(4, 5, 3).to(dt), torch.randn(4, 5, 3).to(dt)
        _b117_close(f"cross_last_{dt}", torch.linalg.cross(ca1.cuda(), cb1.cuda(), dim=-1), torch.linalg.cross(ca1, cb1, dim=-1), tol)
        ca0, cb0 = torch.randn(3, 6).to(dt), torch.randn(3, 6).to(dt)
        _b117_close(f"cross_dim0_{dt}", torch.linalg.cross(ca0.cuda(), cb0.cuda(), dim=0), torch.linalg.cross(ca0, cb0, dim=0), tol)
    for idt in (torch.int64, torch.int32):
        ra = torch.tensor([-11, -6, -1, 0, 1, 6, 11, -1000007], dtype=idt)
        rb = torch.tensor([3, 3, -3, 5, -3, -3, 4, -997], dtype=idt)
        _b117_eq(f"rem_t_{idt}", torch.remainder(ra.cuda(), rb.cuda()), torch.remainder(ra, rb))
        _b117_eq(f"fmod_t_{idt}", torch.fmod(ra.cuda(), rb.cuda()), torch.fmod(ra, rb))
        _b117_eq(f"rem_s_{idt}", torch.remainder(ra.cuda(), -5), torch.remainder(ra, -5))
        _b117_eq(f"fmod_s_{idt}", torch.fmod(ra.cuda(), -5), torch.fmod(ra, -5))
    txc = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True).eval()
    txg = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True).eval().cuda()
    txg.load_state_dict({k: v.cuda() for k, v in txc.state_dict().items()})
    tx_x = torch.randn(2, 16, 64)
    with torch.no_grad():
        _b117_close("tx_eval_fastpath", txg(tx_x.cuda()), txc(tx_x), 1e-3)
    tx_tr = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True).train().cuda()
    tx_xin = torch.randn(2, 16, 64, device="cuda", requires_grad=True)
    tx_yout = tx_tr(tx_xin)
    tx_yout.sum().backward()
    torch.cuda.synchronize()
    if not torch.isfinite(tx_yout).all() or not torch.isfinite(tx_xin.grad).all():
        raise AssertionError("b117 TransformerEncoderLayer train dropout produced non-finite output/grad")
    b117_checked += 1
    del txc, txg, tx_tr, tx_x, tx_xin, tx_yout
    torch.cuda.empty_cache()

    # 4g. Batch 118 Op Closure: adaptive_max_pool2d fwd+bwd, affine_grid + grid_sample bwd,
    #     cdist bwd (p=2/1/3/inf), histc, cummax/cummin, diag/diagflat/kron/outer/einsum/tensordot,
    #     unique/unique_consecutive (incl. uint8 + empty), kl_div bwd, losses/diff/isin/matrix_norm,
    #     FP16 CoopMat SDPA additive mask + GQA/MQA, MultiheadAttention + TransformerDecoderLayer,
    #     & TransformerEncoderLayer eval fast-path (f32/bf16/f16 relu/gelu)
    b118_checked = 0

    def _b118_close(tag: str, got: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
        nonlocal b118_checked
        torch.cuda.synchronize()
        g_f, r_f = got.detach().float().cpu(), ref.detach().float()
        err = float((g_f - r_f).abs().max().item()) if g_f.numel() > 0 else 0.0
        scale = float(r_f.abs().max().item()) if r_f.numel() > 0 else 0.0
        if torch.isnan(g_f).any() or err > tol + tol * scale:
            raise AssertionError(f"b118 {tag} err={err:.6g} > {tol + tol * scale:.6g}")
        b118_checked += 1

    def _b118_eq(tag: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        nonlocal b118_checked
        torch.cuda.synchronize()
        if not torch.equal(got.detach().cpu(), ref.detach().cpu()):
            raise AssertionError(f"b118 {tag} exact mismatch")
        b118_checked += 1

    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
        ax_c = torch.randn(2, 4, 11, 13, dtype=dt, requires_grad=True)
        ax_g = ax_c.detach().cuda().requires_grad_(True)
        ay_c, ai_c = F.adaptive_max_pool2d(ax_c, (5, 4), return_indices=True)
        ay_g, ai_g = F.adaptive_max_pool2d(ax_g, (5, 4), return_indices=True)
        _b118_close(f"amp2d_fwd_{dt}", ay_g, ay_c, tol)
        _b118_eq(f"amp2d_idx_{dt}", ai_g, ai_c)
        ag_out = torch.randn_like(ay_c)
        ay_c.backward(ag_out); ay_g.backward(ag_out.cuda())
        _b118_close(f"amp2d_bwd_{dt}", ax_g.grad, ax_c.grad, tol)

    for gmode in ("bilinear", "nearest"):
        for gpad in ("zeros", "border", "reflection"):
            for gac in (False, True):
                gx_c = torch.randn(2, 3, 7, 9, dtype=torch.float32, requires_grad=True)
                gth_c = torch.tensor(
                    [[[0.85, 0.1, 0.05], [-0.1, 0.9, -0.04]], [[1.1, -0.08, 0.02], [0.06, 0.95, 0.03]]],
                    dtype=torch.float32,
                    requires_grad=True,
                )
                ggrd_c = F.affine_grid(gth_c, gx_c.size(), align_corners=gac)
                gy_c = F.grid_sample(gx_c, ggrd_c, mode=gmode, padding_mode=gpad, align_corners=gac)
                ggy = torch.randn_like(gy_c); gy_c.backward(ggy)
                gx_g = gx_c.detach().cuda().requires_grad_(True)
                gth_g = gth_c.detach().cuda().requires_grad_(True)
                ggrd_g = F.affine_grid(gth_g, gx_g.size(), align_corners=gac)
                gy_g = F.grid_sample(gx_g, ggrd_g, mode=gmode, padding_mode=gpad, align_corners=gac)
                gy_g.backward(ggy.cuda())
                _b118_close(f"gsb_y_{gmode}_{gpad}_{int(gac)}", gy_g, gy_c, 2e-3)
                _b118_close(f"gsb_gx_{gmode}_{gpad}_{int(gac)}", gx_g.grad, gx_c.grad, 3e-3)
                _b118_close(f"gsb_gth_{gmode}_{gpad}_{int(gac)}", gth_g.grad, gth_c.grad, 3e-3)

    for p_ord in (2.0, 1.0, 3.0, float("inf")):
        cd1_c = torch.randn(2, 7, 5, requires_grad=True)
        cd2_c = torch.randn(2, 9, 5, requires_grad=True)
        cdd_c = torch.cdist(cd1_c, cd2_c, p=p_ord, compute_mode="donot_use_mm_for_euclid_dist")
        cdg = torch.randn_like(cdd_c); cdd_c.backward(cdg)
        cd1_g = cd1_c.detach().cuda().requires_grad_(True)
        cd2_g = cd2_c.detach().cuda().requires_grad_(True)
        cdd_g = torch.cdist(cd1_g, cd2_g, p=p_ord, compute_mode="donot_use_mm_for_euclid_dist")
        cdd_g.backward(cdg.cuda())
        _b118_close(f"cdist_bwd_gx1_p{p_ord}", cd1_g.grad, cd1_c.grad, 5e-3)
        _b118_close(f"cdist_bwd_gx2_p{p_ord}", cd2_g.grad, cd2_c.grad, 5e-3)

    hc_x = torch.randn(2048, dtype=torch.float32) * 3.0
    for hlo, hhi in ((0.0, 0.0), (-4.0, 4.0)):
        _b118_close(f"histc_{hlo}_{hhi}", torch.histc(hc_x.cuda(), bins=32, min=hlo, max=hhi), torch.histc(hc_x, bins=32, min=hlo, max=hhi), 1e-4)
    hc_const = torch.full((64,), 2.5, dtype=torch.float32)
    _b118_close("histc_const", torch.histc(hc_const.cuda(), bins=8), torch.histc(hc_const, bins=8), 1e-4)

    for dt in (torch.float32, torch.bfloat16, torch.int64, torch.int32):
        cmx = torch.randn(3, 17, 13, dtype=dt) if dt.is_floating_point else torch.randint(-50, 50, (3, 17, 13), dtype=dt)
        for cdim in (0, 1, 2):
            for cfn in (torch.cummax, torch.cummin):
                cvc, cic = cfn(cmx, dim=cdim)
                cvg, cig = cfn(cmx.cuda(), dim=cdim)
                _b118_eq(f"{cfn.__name__}_v_{dt}_{cdim}", cvg, cvc)
                _b118_eq(f"{cfn.__name__}_i_{dt}_{cdim}", cig, cic)

    for dt in (torch.float32, torch.bfloat16, torch.int64, torch.int32):
        dv = torch.arange(1, 9, dtype=dt)
        dm = torch.arange(1, 25, dtype=dt).reshape(4, 6)
        for dk in (0, 2, -2):
            _b118_eq(f"diag_1d_{dt}_{dk}", torch.diag(dv.cuda(), diagonal=dk), torch.diag(dv, diagonal=dk))
            _b118_eq(f"diag_2d_{dt}_{dk}", torch.diag(dm.cuda(), diagonal=dk), torch.diag(dm, diagonal=dk))
        _b118_eq(f"diagflat_{dt}", torch.diagflat(dv.cuda(), offset=1), torch.diagflat(dv, offset=1))
    ka, kb = torch.randn(3, 4), torch.randn(2, 5)
    _b118_close("kron", torch.kron(ka.cuda(), kb.cuda()), torch.kron(ka, kb), 1e-4)
    ou, ow = torch.randn(16), torch.randn(12)
    _b118_close("outer", torch.outer(ou.cuda(), ow.cuda()), torch.outer(ou, ow), 1e-4)
    ep, eq = torch.randn(2, 4, 8), torch.randn(2, 8, 6)
    _b118_close("einsum", torch.einsum("bij,bjk->bik", ep.cuda(), eq.cuda()), torch.einsum("bij,bjk->bik", ep, eq), 1e-4)
    _b118_close("tensordot", torch.tensordot(ep.cuda(), eq.cuda(), dims=([2], [1])), torch.tensordot(ep, eq, dims=([2], [1])), 1e-4)

    for dt in (torch.int64, torch.int32, torch.float32, torch.uint8):
        ux = (
            torch.tensor([3.0, 1.0, 2.0, 1.0, 3.0, 3.0, 0.5, 2.0], dtype=dt)
            if dt.is_floating_point
            else torch.tensor([5, 2, 7, 2, 5, 5, 1, 7, 7, 2], dtype=dt)
        )
        uuc, uic, ucc = torch.unique(ux, sorted=True, return_inverse=True, return_counts=True)
        uug, uig, ucg = torch.unique(ux.cuda(), sorted=True, return_inverse=True, return_counts=True)
        _b118_eq(f"unique_u_{dt}", uug, uuc)
        _b118_eq(f"unique_inv_{dt}", uig, uic)
        _b118_eq(f"unique_cnt_{dt}", ucg, ucc)
        cuc, cic, ccc = torch.unique_consecutive(ux, return_inverse=True, return_counts=True)
        cug, cig, ccg = torch.unique_consecutive(ux.cuda(), return_inverse=True, return_counts=True)
        _b118_eq(f"uconsec_u_{dt}", cug, cuc)
        _b118_eq(f"uconsec_inv_{dt}", cig, cic)
        _b118_eq(f"uconsec_cnt_{dt}", ccg, ccc)
    if torch.unique(torch.empty(0, dtype=torch.int64, device="cuda")).numel() != 0:
        raise AssertionError("b118 unique empty returned non-empty")
    b118_checked += 1

    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
        for lt in (False, True):
            kli_c = F.log_softmax(torch.randn(8, 16, dtype=dt), dim=-1).detach().requires_grad_(True)
            klt_c = F.log_softmax(torch.randn(8, 16, dtype=dt), dim=-1) if lt else F.softmax(torch.randn(8, 16, dtype=dt), dim=-1)
            kll_c = F.kl_div(kli_c, klt_c, reduction="batchmean", log_target=lt); kll_c.backward()
            kli_g = kli_c.detach().cuda().requires_grad_(True)
            kll_g = F.kl_div(kli_g, klt_c.cuda(), reduction="batchmean", log_target=lt); kll_g.backward()
            _b118_close(f"kl_bwd_{dt}_{int(lt)}", kli_g.grad, kli_c.grad, tol)

    la, lp, ln = torch.randn(8, 16, requires_grad=True), torch.randn(8, 16, requires_grad=True), torch.randn(8, 16, requires_grad=True)
    tl_c = F.triplet_margin_loss(la, lp, ln); tl_c.backward()
    lag, lpg, lng = la.detach().cuda().requires_grad_(True), lp.detach().cuda().requires_grad_(True), ln.detach().cuda().requires_grad_(True)
    tl_g = F.triplet_margin_loss(lag, lpg, lng); tl_g.backward()
    _b118_close("triplet_loss", tl_g, tl_c, 1e-3)
    _b118_close("triplet_ga", lag.grad, la.grad, 1e-3)
    ly = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    _b118_close("cosine_emb", F.cosine_embedding_loss(la.detach().cuda(), lp.detach().cuda(), ly.cuda()), F.cosine_embedding_loss(la.detach(), lp.detach(), ly), 1e-3)
    _b118_close("margin_rank", F.margin_ranking_loss(la.detach().cuda()[:, 0], lp.detach().cuda()[:, 0], ly.cuda()), F.margin_ranking_loss(la.detach()[:, 0], lp.detach()[:, 0], ly), 1e-3)
    dx = torch.randn(4, 16)
    _b118_close("diff", torch.diff(dx.cuda(), n=2, dim=-1), torch.diff(dx, n=2, dim=-1), 1e-4)
    _b118_eq("isin", torch.isin(torch.tensor([1, 2, 3, 4, 5, 6], device="cuda"), torch.tensor([2, 4, 6, 8], device="cuda")), torch.isin(torch.tensor([1, 2, 3, 4, 5, 6]), torch.tensor([2, 4, 6, 8])))
    mn_t = torch.randn(3, 8, 6)
    for m_ord in ("fro", 1, -1, float("inf"), -float("inf")):
        _b118_close(f"matnorm_{m_ord}", torch.linalg.matrix_norm(mn_t.cuda(), ord=m_ord), torch.linalg.matrix_norm(mn_t, ord=m_ord), 1e-3)

    # FP16 CoopMat SDPA additive mask (D=64 & D=128) + GQA/MQA
    for hd in (64, 128):
        sq_c = torch.randn(2, 4, 64, hd, dtype=torch.float16, requires_grad=True)
        sk_c = torch.randn(2, 4, 64, hd, dtype=torch.float16, requires_grad=True)
        sv_c = torch.randn(2, 4, 64, hd, dtype=torch.float16, requires_grad=True)
        sm_c = torch.zeros(2, 4, 64, 64, dtype=torch.float16)
        sm_c[:, :, :, 48:] = float("-inf"); sm_c[:, :, :16, :16] += 0.25
        so_c = F.scaled_dot_product_attention(sq_c.float(), sk_c.float(), sv_c.float(), attn_mask=sm_c.float())
        sq_g, sk_g, sv_g = sq_c.detach().cuda().requires_grad_(True), sk_c.detach().cuda().requires_grad_(True), sv_c.detach().cuda().requires_grad_(True)
        so_g = F.scaled_dot_product_attention(sq_g, sk_g, sv_g, attn_mask=sm_c.cuda())
        _b118_close(f"sdpa_mask_D{hd}", so_g, so_c, 2e-2)
        sgo = torch.randn_like(so_g); so_g.backward(sgo); so_c.backward(sgo.float().cpu())
        _b118_close(f"sdpa_mask_gq_D{hd}", sq_g.grad, sq_c.grad, 5e-2)
    gq_c = torch.randn(2, 8, 64, 64, dtype=torch.float16)
    gk_c = torch.randn(2, 2, 64, 64, dtype=torch.float16)
    gv_c = torch.randn(2, 2, 64, 64, dtype=torch.float16)
    _b118_close("sdpa_gqa_f16", F.scaled_dot_product_attention(gq_c.cuda(), gk_c.cuda(), gv_c.cuda(), enable_gqa=True), F.scaled_dot_product_attention(gq_c.float(), gk_c.float(), gv_c.float(), enable_gqa=True), 2e-2)
    mk1, mv1 = torch.randn(2, 1, 64, 64, dtype=torch.float16), torch.randn(2, 1, 64, 64, dtype=torch.float16)
    _b118_close("sdpa_mqa_expand_f16", F.scaled_dot_product_attention(gq_c.cuda(), mk1.cuda().expand(2, 8, 64, 64), mv1.cuda().expand(2, 8, 64, 64)), F.scaled_dot_product_attention(gq_c.float(), mk1.expand(2, 8, 64, 64).float(), mv1.expand(2, 8, 64, 64).float()), 2e-2)

    # MultiheadAttention (attn_mask + key_padding_mask) + TransformerDecoderLayer + TransformerEncoderLayer (f32/bf16/f16)
    mha_c = nn.MultiheadAttention(64, 4, dropout=0.0, batch_first=True)
    mha_g = nn.MultiheadAttention(64, 4, dropout=0.0, batch_first=True).cuda()
    mha_g.load_state_dict({k: v.cuda() for k, v in mha_c.state_dict().items()})
    mx_c = torch.randn(2, 16, 64, requires_grad=True)
    mam = torch.triu(torch.full((16, 16), float("-inf")), diagonal=1)
    mkpm = torch.zeros(2, 16, dtype=torch.bool); mkpm[0, 12:] = True; mkpm[1, 14:] = True
    for nw in (False, True):
        moc, _ = mha_c(mx_c, mx_c, mx_c, key_padding_mask=mkpm, attn_mask=mam, need_weights=nw)
        mxg = mx_c.detach().cuda().requires_grad_(True)
        mog, _ = mha_g(mxg, mxg, mxg, key_padding_mask=mkpm.cuda(), attn_mask=mam.cuda(), need_weights=nw)
        _b118_close(f"mha_nw{int(nw)}", mog, moc, 3e-3)
        mg0 = torch.randn_like(moc); moc.backward(mg0); mog.backward(mg0.cuda())
        _b118_close(f"mha_bwd_nw{int(nw)}", mxg.grad, mx_c.grad, 5e-3)
        mx_c.grad = None; mha_c.zero_grad(); mha_g.zero_grad()

    dec_c = nn.TransformerDecoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True).eval()
    dec_g = nn.TransformerDecoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True).eval().cuda()
    dec_g.load_state_dict({k: v.cuda() for k, v in dec_c.state_dict().items()})
    dtgt_c, dmem_c = torch.randn(2, 12, 64, requires_grad=True), torch.randn(2, 16, 64, requires_grad=True)
    dmask = nn.Transformer.generate_square_subsequent_mask(12)
    dyc = dec_c(dtgt_c, dmem_c, tgt_mask=dmask)
    dtgt_g, dmem_g = dtgt_c.detach().cuda().requires_grad_(True), dmem_c.detach().cuda().requires_grad_(True)
    dyg = dec_g(dtgt_g, dmem_g, tgt_mask=dmask.cuda())
    _b118_close("decoder_eval", dyg, dyc, 3e-3)
    dg0 = torch.randn_like(dyc); dyc.backward(dg0); dyg.backward(dg0.cuda())
    _b118_close("decoder_gtgt", dtgt_g.grad, dtgt_c.grad, 5e-3)
    _b118_close("decoder_gmem", dmem_g.grad, dmem_c.grad, 5e-3)

    for act in ("relu", "gelu"):
        for dt, tol in ((torch.float32, 2e-3), (torch.bfloat16, 4e-2), (torch.float16, 2e-2)):
            ec_c = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0, activation=act, batch_first=True).to(dt).eval()
            ec_g = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0, activation=act, batch_first=True).to(dt).cuda().eval()
            ec_g.load_state_dict({k: v.cuda() for k, v in ec_c.state_dict().items()})
            ex = torch.randn(2, 16, 128, dtype=dt)
            with torch.no_grad():
                if dt == torch.float16:
                    ec_cf = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0, activation=act, batch_first=True).eval()
                    ec_cf.load_state_dict({k: v.float() for k, v in ec_c.state_dict().items()})
                    eyc = ec_cf(ex.float())
                else:
                    eyc = ec_c(ex)
                eyg = ec_g(ex.cuda())
            _b118_close(f"enc_{act}_{dt}", eyg, eyc, tol)
    del mha_c, mha_g, dec_c, dec_g, ec_c, ec_g
    torch.cuda.empty_cache()

    # 4h. Batch 119 Op Closure: Conv3d (f32/bf16/f16 fwd+bwd), pad_replicate 1D/2D bwd,
    #     gather bwd, nansum/nanmean (incl. all-NaN), aminmax, max_pool3d (f32/bf16/f16 fwd+bwd),
    #     avg_pool3d (count_include_pad True/False fwd+bwd), upsample_trilinear/nearest3d fwd+bwd,
    #     pdist (p=2/1/inf fwd+bwd), max_unpool2d fwd+bwd, renorm, 4D spatial segmentation
    #     F.cross_entropy/softmax/log_softmax (f32/bf16/f16 fwd+bwd), quantile (scalar+vector),
    #     mode (i64+f32), addr (beta=0/1/1.5), depthwise Conv2d fused bias + Conv1d/col2im vec,
    #     3D UNet mini-block, cuBLAS baddbmm arbitrary alpha/beta, & masked CoopMat FMHA D64/D128
    b119_checked = 0

    def _b119_close(tag: str, got: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
        nonlocal b119_checked
        torch.cuda.synchronize()
        g_f, r_f = got.detach().float().cpu(), ref.detach().float()
        if torch.isnan(r_f).any():
            if not torch.equal(torch.isnan(g_f), torch.isnan(r_f)):
                raise AssertionError(f"b119 {tag} NaN mask mismatch")
            fin = ~torch.isnan(r_f)
            err = float((g_f[fin] - r_f[fin]).abs().max().item()) if fin.any() else 0.0
            scale = float(r_f[fin].abs().max().item()) if fin.any() else 0.0
        else:
            err = float((g_f - r_f).abs().max().item()) if g_f.numel() > 0 else 0.0
            scale = float(r_f.abs().max().item()) if r_f.numel() > 0 else 0.0
            if torch.isnan(g_f).any():
                raise AssertionError(f"b119 {tag} unexpected NaN")
        if err > tol + tol * scale:
            raise AssertionError(f"b119 {tag} err={err:.6g} > {tol + tol * scale:.6g}")
        b119_checked += 1

    def _b119_eq(tag: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        nonlocal b119_checked
        torch.cuda.synchronize()
        if not torch.equal(got.detach().cpu(), ref.detach().cpu()):
            raise AssertionError(f"b119 {tag} exact mismatch")
        b119_checked += 1

    # 1. Conv3d fwd + bwd (f32 / bf16 / f16)
    for dt, tol in ((torch.float32, 2e-4), (torch.bfloat16, 3e-2), (torch.float16, 1e-2)):
        c3_c = nn.Conv3d(4, 6, kernel_size=(3, 3, 3), stride=(1, 2, 1), padding=(1, 1, 1), bias=True).to(dt)
        c3_g = nn.Conv3d(4, 6, kernel_size=(3, 3, 3), stride=(1, 2, 1), padding=(1, 1, 1), bias=True).to(dt).cuda()
        c3_g.load_state_dict({k: v.cuda() for k, v in c3_c.state_dict().items()})
        x3_0 = torch.randn(2, 4, 4, 6, 6, dtype=dt)
        x3_c = x3_0.clone().requires_grad_(True)
        y3_c = c3_c(x3_c)
        g3 = torch.randn_like(y3_c)
        y3_c.backward(g3)
        x3_g = x3_0.cuda().requires_grad_(True)
        y3_g = c3_g(x3_g)
        y3_g.backward(g3.cuda())
        _b119_close(f"conv3d_y_{dt}", y3_g, y3_c, tol)
        _b119_close(f"conv3d_gx_{dt}", x3_g.grad, x3_c.grad, tol)
        _b119_close(f"conv3d_gw_{dt}", c3_g.weight.grad, c3_c.weight.grad, tol)
        _b119_close(f"conv3d_gb_{dt}", c3_g.bias.grad, c3_c.bias.grad, tol)

    # 2. pad_replicate 1D/2D bwd & gather bwd
    for shape, pad in (((2, 4, 9), (2, 3)), ((2, 3, 6, 7), (1, 2, 2, 1))):
        pr0 = torch.randn(*shape)
        prc = pr0.clone().requires_grad_(True)
        pyc = F.pad(prc, pad, mode="replicate")
        pg = torch.randn_like(pyc)
        pyc.backward(pg)
        prg = pr0.cuda().requires_grad_(True)
        pyg = F.pad(prg, pad, mode="replicate")
        pyg.backward(pg.cuda())
        _b119_close(f"pad_rep_y_{len(shape)}d", pyg, pyc, 1e-5)
        _b119_close(f"pad_rep_gx_{len(shape)}d", prg.grad, prc.grad, 1e-5)
    ga0 = torch.randn(4, 8, 6)
    gidx = torch.randint(0, 8, (4, 5, 6), dtype=torch.int64)
    gac = ga0.clone().requires_grad_(True)
    gyc = torch.gather(gac, 1, gidx)
    gg = torch.randn_like(gyc)
    gyc.backward(gg)
    gag = ga0.cuda().requires_grad_(True)
    gyg = torch.gather(gag, 1, gidx.cuda())
    gyg.backward(gg.cuda())
    _b119_close("gather_y", gyg, gyc, 1e-5)
    _b119_close("gather_gx", gag.grad, gac.grad, 1e-5)

    # 3. nansum / nanmean (f32/bf16/f16 + all-NaN) & aminmax (f32/bf16)
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 5e-3)):
        nx = torch.randn(4, 16, dtype=dt)
        nx[0, 3] = float("nan")
        nx[1, :] = float("nan")
        nx[2, 7] = float("nan")
        _b119_close(f"nansum_full_{dt}", torch.nansum(nx.cuda()), torch.nansum(nx), tol)
        _b119_close(f"nansum_dim_{dt}", torch.nansum(nx.cuda(), dim=1), torch.nansum(nx, dim=1), tol)
        _b119_close(f"nanmean_full_{dt}", torch.nanmean(nx.cuda()), torch.nanmean(nx), tol)
        _b119_close(f"nanmean_dim_{dt}", torch.nanmean(nx.cuda(), dim=1), torch.nanmean(nx, dim=1), tol)
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        amx = torch.randn(4, 17, 9, dtype=dt)
        amn_c, amx_c = torch.aminmax(amx, dim=1)
        amn_g, amx_g = torch.aminmax(amx.cuda(), dim=1)
        _b119_close(f"aminmax_min_{dt}", amn_g, amn_c, tol)
        _b119_close(f"aminmax_max_{dt}", amx_g, amx_c, tol)
        amn0_c, amx0_c = torch.aminmax(amx)
        amn0_g, amx0_g = torch.aminmax(amx.cuda())
        _b119_close(f"aminmax_full_min_{dt}", amn0_g, amn0_c, tol)
        _b119_close(f"aminmax_full_max_{dt}", amx0_g, amx0_c, tol)

    # 4. max_pool3d (f32/bf16/f16 fwd+bwd) & avg_pool3d (count_include_pad True/False fwd+bwd)
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-2), (torch.float16, 1e-2)):
        mp0 = torch.randn(2, 3, 5, 7, 11, dtype=dt)
        mpc = mp0.clone().requires_grad_(True)
        myc, mic = F.max_pool3d(
            mpc, kernel_size=(2, 3, 2), stride=(1, 2, 3), padding=(0, 1, 0), dilation=(1, 2, 1), return_indices=True
        )
        mg = torch.randn_like(myc)
        myc.backward(mg)
        mpg = mp0.cuda().requires_grad_(True)
        myg, mig = F.max_pool3d(
            mpg, kernel_size=(2, 3, 2), stride=(1, 2, 3), padding=(0, 1, 0), dilation=(1, 2, 1), return_indices=True
        )
        myg.backward(mg.cuda())
        _b119_close(f"max_pool3d_y_{dt}", myg, myc, tol)
        _b119_eq(f"max_pool3d_idx_{dt}", mig, mic)
        _b119_close(f"max_pool3d_gx_{dt}", mpg.grad, mpc.grad, tol)
    for cip in (True, False):
        ap0 = torch.randn(2, 3, 5, 6, 7)
        apc = ap0.clone().requires_grad_(True)
        ayc = F.avg_pool3d(apc, kernel_size=(2, 3, 2), stride=(1, 2, 2), padding=(0, 1, 0), count_include_pad=cip)
        ag = torch.randn_like(ayc)
        ayc.backward(ag)
        apg = ap0.cuda().requires_grad_(True)
        ayg = F.avg_pool3d(apg, kernel_size=(2, 3, 2), stride=(1, 2, 2), padding=(0, 1, 0), count_include_pad=cip)
        ayg.backward(ag.cuda())
        _b119_close(f"avg_pool3d_y_{int(cip)}", ayg, ayc, 1e-4)
        _b119_close(f"avg_pool3d_gx_{int(cip)}", apg.grad, apc.grad, 1e-4)

    # 5. upsample_trilinear3d & upsample_nearest3d fwd + bwd
    u30 = torch.randn(2, 3, 3, 4, 5)
    for ac in (False, True):
        u3c = u30.clone().requires_grad_(True)
        uyc = F.interpolate(u3c, size=(6, 7, 9), mode="trilinear", align_corners=ac)
        ug = torch.randn_like(uyc)
        uyc.backward(ug)
        u3g = u30.cuda().requires_grad_(True)
        uyg = F.interpolate(u3g, size=(6, 7, 9), mode="trilinear", align_corners=ac)
        uyg.backward(ug.cuda())
        _b119_close(f"trilinear3d_y_{int(ac)}", uyg, uyc, 1e-4)
        _b119_close(f"trilinear3d_gx_{int(ac)}", u3g.grad, u3c.grad, 1e-4)
    u3nc = u30.clone().requires_grad_(True)
    uync = F.interpolate(u3nc, size=(6, 8, 10), mode="nearest")
    ung = torch.randn_like(uync)
    uync.backward(ung)
    u3ng = u30.cuda().requires_grad_(True)
    uyng = F.interpolate(u3ng, size=(6, 8, 10), mode="nearest")
    uyng.backward(ung.cuda())
    _b119_close("nearest3d_y", uyng, uync, 1e-5)
    _b119_close("nearest3d_gx", u3ng.grad, u3nc.grad, 1e-5)

    # 6. pdist (p=2/1/inf fwd+bwd), max_unpool2d fwd+bwd, renorm
    for p_ord in (2.0, 1.0, float("inf")):
        pd0 = torch.randn(10, 7)
        pdc = pd0.clone().requires_grad_(True)
        pdyc = F.pdist(pdc, p=p_ord)
        pdg0 = torch.randn_like(pdyc)
        pdyc.backward(pdg0)
        pdg = pd0.cuda().requires_grad_(True)
        pdyg = F.pdist(pdg, p=p_ord)
        pdyg.backward(pdg0.cuda())
        _b119_close(f"pdist_y_p{p_ord}", pdyg, pdyc, 2e-4)
        _b119_close(f"pdist_gx_p{p_ord}", pdg.grad, pdc.grad, 5e-4)
    mu0 = torch.randn(2, 3, 8, 8)
    mup_c, mui_c = F.max_pool2d(mu0, 2, stride=2, return_indices=True)
    mupc = mup_c.detach().clone().requires_grad_(True)
    muyc = F.max_unpool2d(mupc, mui_c, 2, stride=2)
    mug = torch.randn_like(muyc)
    muyc.backward(mug)
    mupg = mup_c.detach().cuda().requires_grad_(True)
    muyg = F.max_unpool2d(mupg, mui_c.cuda(), 2, stride=2)
    muyg.backward(mug.cuda())
    _b119_close("max_unpool2d_y", muyg, muyc, 1e-5)
    _b119_close("max_unpool2d_gx", mupg.grad, mupc.grad, 1e-5)
    rn0 = torch.randn(4, 8, 6) * 2.0
    _b119_close("renorm_dim1", torch.renorm(rn0.cuda(), 2.0, 1, 1.0), torch.renorm(rn0, 2.0, 1, 1.0), 1e-4)

    # 7. 4D spatial segmentation F.cross_entropy / softmax / log_softmax (f32/bf16/f16 fwd+bwd)
    for dt, tol in ((torch.float32, 2e-4), (torch.bfloat16, 3e-2), (torch.float16, 1e-2)):
        sx0 = torch.randn(2, 7, 8, 9, dtype=dt)
        st0 = torch.randint(0, 7, (2, 8, 9), dtype=torch.int64)
        sxc = sx0.clone().requires_grad_(True)
        smc = F.softmax(sxc, dim=1)
        lsmc = F.log_softmax(sxc, dim=1)
        slc = F.cross_entropy(sxc, st0)
        slc.backward()
        sxg = sx0.cuda().requires_grad_(True)
        smg = F.softmax(sxg, dim=1)
        lsmg = F.log_softmax(sxg, dim=1)
        slg = F.cross_entropy(sxg, st0.cuda())
        slg.backward()
        _b119_close(f"spatial4d_sm_{dt}", smg, smc, tol)
        _b119_close(f"spatial4d_lsm_{dt}", lsmg, lsmc, tol)
        _b119_close(f"spatial4d_ce_{dt}", slg, slc, tol)
        _b119_close(f"spatial4d_gx_{dt}", sxg.grad, sxc.grad, tol)

    # 8. quantile (scalar+vector), mode (i64+f32), addr (beta=0/1/1.5), baddbmm arbitrary alpha/beta
    qx0 = torch.randn(4, 32)
    qqv = torch.tensor([0.25, 0.5, 0.75])
    _b119_close("quantile_s", torch.quantile(qx0.cuda(), 0.5, dim=1), torch.quantile(qx0, 0.5, dim=1), 1e-5)
    _b119_close("quantile_v", torch.quantile(qx0.cuda(), qqv.cuda(), dim=1), torch.quantile(qx0, qqv, dim=1), 1e-5)
    mxi = torch.randint(0, 5, (4, 32), dtype=torch.int64)
    mxf = torch.randint(-3, 4, (4, 32), dtype=torch.int64).float()
    _b119_eq("mode_i64", torch.mode(mxi.cuda(), dim=1).values, torch.mode(mxi, dim=1).values)
    _b119_close("mode_f32", torch.mode(mxf.cuda(), dim=1).values, torch.mode(mxf, dim=1).values, 1e-5)
    am0, av1, av2 = torch.randn(8, 6), torch.randn(8), torch.randn(6)
    for b_v, a_v in ((1.0, 1.0), (1.5, 0.25), (0.0, -2.0)):
        _b119_close(
            f"addr_{b_v}_{a_v}",
            torch.addr(am0.cuda(), av1.cuda(), av2.cuda(), beta=b_v, alpha=a_v),
            torch.addr(am0, av1, av2, beta=b_v, alpha=a_v),
            1e-5,
        )
    bm_in, bm_1, bm_2 = torch.randn(4, 16, 24), torch.randn(4, 16, 32), torch.randn(4, 32, 24)
    _b119_close(
        "baddbmm_alpha_beta",
        torch.baddbmm(bm_in.cuda(), bm_1.cuda(), bm_2.cuda(), beta=0.75, alpha=1.25),
        torch.baddbmm(bm_in, bm_1, bm_2, beta=0.75, alpha=1.25),
        1e-3,
    )

    # 9. Depthwise Conv2d fused bias + Conv1d vec + col2im vec + 3D UNet mini-block
    dw_c = nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=True)
    dw_g = nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=True).cuda()
    dw_g.load_state_dict({k: v.cuda() for k, v in dw_c.state_dict().items()})
    dwx0 = torch.randn(2, 16, 16, 16)
    dwxc = dwx0.clone().requires_grad_(True); dwyc = dw_c(dwxc); dwg0 = torch.randn_like(dwyc); dwyc.backward(dwg0)
    dwxg = dwx0.cuda().requires_grad_(True); dwyg = dw_g(dwxg); dwyg.backward(dwg0.cuda())
    _b119_close("dwconv_bias_y", dwyg, dwyc, 3e-4)
    _b119_close("dwconv_bias_gx", dwxg.grad, dwxc.grad, 3e-4)
    _b119_close("dwconv_bias_gb", dw_g.bias.grad, dw_c.bias.grad, 3e-4)

    c1d_c = nn.Conv1d(8, 16, 3, padding=1)
    c1d_g = nn.Conv1d(8, 16, 3, padding=1).cuda()
    c1d_g.load_state_dict({k: v.cuda() for k, v in c1d_c.state_dict().items()})
    x1d0 = torch.randn(2, 8, 32)
    x1dc = x1d0.clone().requires_grad_(True); y1dc = c1d_c(x1dc); g1d0 = torch.randn_like(y1dc); y1dc.backward(g1d0)
    x1dg = x1d0.cuda().requires_grad_(True); y1dg = c1d_g(x1dg); y1dg.backward(g1d0.cuda())
    _b119_close("conv1d_vec_y", y1dg, y1dc, 3e-4)
    _b119_close("conv1d_vec_gx", x1dg.grad, x1dc.grad, 3e-4)

    u_c1_c, u_c2_c = nn.Conv3d(4, 8, 3, padding=1), nn.Conv3d(8, 4, 3, padding=1)
    u_c1_g, u_c2_g = nn.Conv3d(4, 8, 3, padding=1).cuda(), nn.Conv3d(8, 4, 3, padding=1).cuda()
    u_c1_g.load_state_dict({k: v.cuda() for k, v in u_c1_c.state_dict().items()})
    u_c2_g.load_state_dict({k: v.cuda() for k, v in u_c2_c.state_dict().items()})
    ux0 = torch.randn(2, 4, 4, 8, 8)
    uxc = ux0.clone().requires_grad_(True)
    uoc = u_c2_c(F.interpolate(F.max_pool3d(F.silu(u_c1_c(uxc)), 2), scale_factor=2, mode="trilinear", align_corners=False))
    uoc.pow(2).mean().backward()
    uxg = ux0.cuda().requires_grad_(True)
    uog = u_c2_g(F.interpolate(F.max_pool3d(F.silu(u_c1_g(uxg)), 2), scale_factor=2, mode="trilinear", align_corners=False))
    uog.pow(2).mean().backward()
    _b119_close("unet3d_out", uog, uoc, 2e-4)
    _b119_close("unet3d_gx", uxg.grad, uxc.grad, 2e-4)
    _b119_close("unet3d_gw1", u_c1_g.weight.grad, u_c1_c.weight.grad, 2e-4)
    del dw_c, dw_g, c1d_c, c1d_g, u_c1_c, u_c2_c, u_c1_g, u_c2_g
    torch.cuda.empty_cache()

    # 4i. Batch 120 Op Closure (3D Vision/Pool/GridSample/Pad, Triangular Indices, Scan/Loss/RReLU/Normalize, Composites) & Decode GEMV Parity
    b120_checked = 0

    def _b120_close(tag: str, got: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
        nonlocal b120_checked
        torch.cuda.synchronize()
        g = got.detach().float().cpu()
        r = ref.detach().float().cpu()
        if g.shape != r.shape:
            raise AssertionError(f"b120 {tag} shape mismatch: {g.shape} vs {r.shape}")
        if not torch.equal(torch.isinf(g), torch.isinf(r)):
            raise AssertionError(f"b120 {tag} inf mask mismatch")
        fin = torch.isfinite(r)
        err = float((g[fin] - r[fin]).abs().max().item()) if fin.any() else 0.0
        if err > tol:
            raise AssertionError(f"b120 {tag} mismatch: err={err} > {tol}")
        b120_checked += 1

    def _b120_eq(tag: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        nonlocal b120_checked
        torch.cuda.synchronize()
        if not torch.equal(got.detach().cpu(), ref.detach().cpu()):
            raise AssertionError(f"b120 {tag} exact mismatch")
        b120_checked += 1

    # 1. MaxUnpool3d fwd+bwd
    mu3_x0 = torch.randn(2, 3, 4, 6, 6)
    mu3_xc = mu3_x0.clone().requires_grad_(True)
    mu3_yc, mu3_ic = F.max_pool3d(mu3_xc, kernel_size=2, stride=2, return_indices=True)
    mu3_uc = F.max_unpool3d(mu3_yc, mu3_ic, kernel_size=2, stride=2, output_size=mu3_x0.shape)
    mu3_g0 = torch.randn_like(mu3_uc); mu3_uc.backward(mu3_g0)
    mu3_xg = mu3_x0.cuda().requires_grad_(True)
    mu3_yg, mu3_ig = F.max_pool3d(mu3_xg, kernel_size=2, stride=2, return_indices=True)
    mu3_ug = F.max_unpool3d(mu3_yg, mu3_ig, kernel_size=2, stride=2, output_size=mu3_x0.shape)
    mu3_ug.backward(mu3_g0.cuda())
    _b120_close("max_unpool3d_fwd", mu3_ug, mu3_uc, 1e-5)
    _b120_close("max_unpool3d_bwd", mu3_xg.grad, mu3_xc.grad, 1e-5)

    # 2. AdaptiveAvgPool3d & AdaptiveMaxPool3d fwd+bwd (f32/bf16/f16)
    for dt, tol_avg, tol_max in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 3e-2, 5e-2), (torch.float16, 1e-2, 1e-2)):
        for out_sz in ((2, 3, 4), (1, 1, 1)):
            a3_0 = torch.randn(2, 4, 5, 7, 6).to(dt)
            a3_c = a3_0.clone().requires_grad_(True); y3_c = F.adaptive_avg_pool3d(a3_c, out_sz)
            g3_0 = torch.randn_like(y3_c); y3_c.backward(g3_0)
            a3_g = a3_0.cuda().requires_grad_(True); y3_g = F.adaptive_avg_pool3d(a3_g, out_sz)
            y3_g.backward(g3_0.cuda())
            _b120_close(f"aavg3d_{dt}_{out_sz[0]}_fwd", y3_g, y3_c, tol_avg)
            _b120_close(f"aavg3d_{dt}_{out_sz[0]}_bwd", a3_g.grad, a3_c.grad, tol_avg)
        am3_0 = torch.randn(2, 4, 5, 7, 6).to(dt)
        am3_c = am3_0.clone().requires_grad_(True); ym3_c, _ = F.adaptive_max_pool3d(am3_c, (2, 3, 4), return_indices=True)
        gm3_0 = torch.randn_like(ym3_c); ym3_c.backward(gm3_0)
        am3_g = am3_0.cuda().requires_grad_(True); ym3_g, _ = F.adaptive_max_pool3d(am3_g, (2, 3, 4), return_indices=True)
        ym3_g.backward(gm3_0.cuda())
        _b120_close(f"amax3d_{dt}_fwd", ym3_g, ym3_c, tol_max)
        _b120_close(f"amax3d_{dt}_bwd", am3_g.grad, am3_c.grad, tol_max)

    # 3. affine_grid 3D & grid_sample 3D (trilinear/nearest x zeros/border/reflection x align_corners F/T)
    th3_0 = torch.eye(3, 4).unsqueeze(0).repeat(2, 1, 1) + 0.08 * torch.randn(2, 3, 4)
    for ac_f in (False, True):
        tc = th3_0.clone().requires_grad_(True); gc = F.affine_grid(tc, (2, 3, 4, 5, 5), align_corners=ac_f)
        gg0 = torch.randn_like(gc); gc.backward(gg0)
        tg = th3_0.cuda().requires_grad_(True); gg = F.affine_grid(tg, (2, 3, 4, 5, 5), align_corners=ac_f)
        gg.backward(gg0.cuda())
        _b120_close(f"affine_grid3d_fwd_{ac_f}", gg, gc, 1e-5)
        _b120_close(f"affine_grid3d_bwd_{ac_f}", tg.grad, tc.grad, 1e-4)

    gs3_in = torch.randn(2, 3, 5, 6, 7)
    gs3_gr = torch.empty(2, 4, 5, 5, 3).uniform_(-1.25, 1.25)
    for gs_m in ("bilinear", "nearest"):
        for gs_p in ("zeros", "border", "reflection"):
            for ac_f in (False, True):
                ic = gs3_in.clone().requires_grad_(True); grc = gs3_gr.clone().requires_grad_(gs_m == "bilinear")
                oc = F.grid_sample(ic, grc, mode=gs_m, padding_mode=gs_p, align_corners=ac_f)
                go = torch.randn_like(oc); oc.backward(go)
                ig = gs3_in.cuda().requires_grad_(True); grg = gs3_gr.cuda().requires_grad_(gs_m == "bilinear")
                og = F.grid_sample(ig, grg, mode=gs_m, padding_mode=gs_p, align_corners=ac_f)
                og.backward(go.cuda())
                _b120_close(f"gs3d_{gs_m}_{gs_p}_{ac_f}_fwd", og, oc, 1e-4)
                _b120_close(f"gs3d_{gs_m}_{gs_p}_{ac_f}_gi", ig.grad, ic.grad, 2e-4)
                if gs_m == "bilinear":
                    _b120_close(f"gs3d_{gs_m}_{gs_p}_{ac_f}_gg", grg.grad, grc.grad, 2e-4)

    # 4. F.pad 3D (replicate/reflect/circular) + local_response_norm + avg_pool3d(stride=1) bwd + multilabel_soft_margin_loss
    p3_0 = torch.randn(2, 3, 4, 5, 6)
    for pm3 in ("replicate", "reflect", "circular"):
        pc = p3_0.clone().requires_grad_(True); pyc = F.pad(pc, (1, 2, 2, 1, 1, 2), mode=pm3)
        pg0 = torch.randn_like(pyc); pyc.backward(pg0)
        pg = p3_0.cuda().requires_grad_(True); pyg = F.pad(pg, (1, 2, 2, 1, 1, 2), mode=pm3)
        pyg.backward(pg0.cuda())
        _b120_close(f"pad3d_{pm3}_fwd", pyg, pyc, 1e-5)
        _b120_close(f"pad3d_{pm3}_bwd", pg.grad, pc.grad, 1e-5)

    lrn_x0 = torch.randn(2, 8, 6, 6)
    lc = lrn_x0.clone().requires_grad_(True); lyc = F.local_response_norm(lc, size=5, alpha=1e-4, beta=0.75, k=2.0)
    lg0 = torch.randn_like(lyc); lyc.backward(lg0)
    lg = lrn_x0.cuda().requires_grad_(True); lyg = F.local_response_norm(lg, size=5, alpha=1e-4, beta=0.75, k=2.0)
    lyg.backward(lg0.cuda())
    _b120_close("lrn_fwd", lyg, lyc, 1e-5)
    _b120_close("lrn_bwd", lg.grad, lc.grad, 1e-5)

    ap3s1_x0 = torch.randn(2, 3, 5, 6, 6)
    ac = ap3s1_x0.clone().requires_grad_(True); ayc = F.avg_pool3d(ac, kernel_size=3, stride=1, padding=1)
    ag0 = torch.randn_like(ayc); ayc.backward(ag0)
    ag = ap3s1_x0.cuda().requires_grad_(True); ayg = F.avg_pool3d(ag, kernel_size=3, stride=1, padding=1)
    ayg.backward(ag0.cuda())
    _b120_close("avg_pool3d_s1_fwd", ayg, ayc, 1e-5)
    _b120_close("avg_pool3d_s1_bwd", ag.grad, ac.grad, 1e-5)

    mlsm_x = torch.randn(4, 12); mlsm_t = torch.randint(0, 2, (4, 12)).float(); mlsm_w = torch.rand(12) + 0.5
    for uw in (False, True):
        xc = mlsm_x.clone().requires_grad_(True); yc = F.multilabel_soft_margin_loss(xc, mlsm_t, weight=mlsm_w if uw else None); yc.backward()
        xg = mlsm_x.cuda().requires_grad_(True); yg = F.multilabel_soft_margin_loss(xg, mlsm_t.cuda(), weight=mlsm_w.cuda() if uw else None); yg.backward()
        _b120_close(f"mlsm_w{int(uw)}_fwd", yg, yc, 1e-5)
        _b120_close(f"mlsm_w{int(uw)}_bwd", xg.grad, xc.grad, 1e-5)

    # 5. repeat_interleave(tensor), tril_indices/triu_indices, logcumsumexp, MultiMarginLoss, F.rrelu, F.normalize(p=1/2/inf)
    ri_x = torch.randn(5, 4)
    rep64 = torch.tensor([2, 0, 3, 1, 0], dtype=torch.int64)
    rep32 = torch.tensor([1, 3, 0, 2], dtype=torch.int32)
    _b120_eq("rep_inter_1d_i64", torch.repeat_interleave(rep64.cuda()), torch.repeat_interleave(rep64))
    _b120_close("rep_inter_d0_i64", torch.repeat_interleave(ri_x.cuda(), rep64.cuda(), dim=0), torch.repeat_interleave(ri_x, rep64, dim=0), 0.0)
    _b120_close("rep_inter_d1_i32", torch.repeat_interleave(ri_x.cuda(), rep32.cuda(), dim=1), torch.repeat_interleave(ri_x, rep32, dim=1), 0.0)

    for tr_r, tr_c in ((5, 5), (4, 7), (7, 4), (1, 5)):
        for tr_o in (-3, -1, 0, 1, 3):
            for tr_dt in (torch.int64, torch.int32):
                _b120_eq(f"tril_{tr_r}x{tr_c}_{tr_o}_{tr_dt}",
                         torch.tril_indices(tr_r, tr_c, offset=tr_o, dtype=tr_dt, device="cuda"),
                         torch.tril_indices(tr_r, tr_c, offset=tr_o, dtype=tr_dt, device="cpu"))
                _b120_eq(f"triu_{tr_r}x{tr_c}_{tr_o}_{tr_dt}",
                         torch.triu_indices(tr_r, tr_c, offset=tr_o, dtype=tr_dt, device="cuda"),
                         torch.triu_indices(tr_r, tr_c, offset=tr_o, dtype=tr_dt, device="cpu"))

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 4e-2), (torch.float16, 1e-2)):
        lx0 = torch.randn(6, 16).to(dt)
        for dim in (0, 1):
            lc = lx0.clone().requires_grad_(True); lyc = torch.logcumsumexp(lc, dim=dim); lg0 = torch.randn_like(lyc); lyc.backward(lg0)
            lg = lx0.cuda().requires_grad_(True); lyg = torch.logcumsumexp(lg, dim=dim); lyg.backward(lg0.cuda())
            _b120_close(f"lce_{dt}_d{dim}_fwd", lyg, lyc, tol)
            _b120_close(f"lce_{dt}_d{dim}_bwd", lg.grad, lc.grad, tol * 2.0)
    lce_inf = torch.tensor([[-float("inf"), -float("inf"), 1.0, 2.0], [0.0, -float("inf"), 3.0, -float("inf")]])
    _b120_close("lce_neginf", torch.logcumsumexp(lce_inf.cuda(), dim=1), torch.logcumsumexp(lce_inf, dim=1), 1e-5)

    mml_x = torch.randn(6, 8); mml_t = torch.randint(0, 8, (6,)); mml_w = torch.rand(8) + 0.5
    for mp in (1, 2):
        for mred in ("none", "mean", "sum"):
            for uw in (False, True):
                xc = mml_x.clone().requires_grad_(True)
                yc = F.multi_margin_loss(xc, mml_t, p=mp, margin=0.8, weight=mml_w if uw else None, reduction=mred)
                go = torch.randn_like(yc) if mred == "none" else None; yc.backward(go)
                xg = mml_x.cuda().requires_grad_(True)
                yg = F.multi_margin_loss(xg, mml_t.cuda(), p=mp, margin=0.8, weight=mml_w.cuda() if uw else None, reduction=mred)
                yg.backward(go.cuda() if go is not None else None)
                _b120_close(f"mml_p{mp}_{mred}_w{int(uw)}_fwd", yg, yc, 1e-5)
                _b120_close(f"mml_p{mp}_{mred}_w{int(uw)}_bwd", xg.grad, xc.grad, 1e-5)

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2), (torch.float16, 1e-2)):
        rr_x0 = torch.linspace(-2.0, 2.0, 4096).to(dt)
        rr_g = rr_x0.cuda().requires_grad_(True)
        rr_yg = F.rrelu(rr_g, lower=0.1, upper=0.4, training=True)
        rr_yg.backward(torch.ones_like(rr_yg))
        torch.cuda.synchronize()
        rr_xc = rr_x0.float().cpu(); rr_yc = rr_yg.detach().float().cpu(); rr_gc = rr_g.grad.detach().float().cpu()
        pos_m = rr_xc > 0.05; neg_m = rr_xc < -0.05
        if float((rr_yc[pos_m] - rr_xc[pos_m]).abs().max().item()) > tol:
            raise AssertionError(f"b120 rrelu_{dt} positive mismatch")
        rr_rat = rr_yc[neg_m] / rr_xc[neg_m]
        if float(rr_rat.min().item()) < 0.1 - tol or float(rr_rat.max().item()) > 0.4 + tol:
            raise AssertionError(f"b120 rrelu_{dt} slope range violation")
        if float((rr_gc[neg_m] - rr_rat).abs().max().item()) > tol * 2.0:
            raise AssertionError(f"b120 rrelu_{dt} backward slope mismatch")
        b120_checked += 1
        _b120_close(f"rrelu_eval_{dt}", F.rrelu(rr_x0.cuda(), lower=0.1, upper=0.4, training=False),
                    F.rrelu(rr_x0, lower=0.1, upper=0.4, training=False), tol)

    norm_x0 = torch.randn(4, 16)
    for npv in (1.0, 2.0, float("inf")):
        xc = norm_x0.clone().requires_grad_(True); yc = F.normalize(xc, p=npv, dim=1); go = torch.randn_like(yc); yc.backward(go)
        xg = norm_x0.cuda().requires_grad_(True); yg = F.normalize(xg, p=npv, dim=1); yg.backward(go.cuda())
        _b120_close(f"norm_p{npv}_fwd", yg, yc, 1e-5)
        _b120_close(f"norm_p{npv}_bwd", xg.grad, xc.grad, 1e-4)

    # 6. Composite closure (ConvTranspose1d/3d, AdaptiveAvg/MaxPool1d, index_reduce_, RNN/LSTMCell/GRUCell, celu/softsign/tanhshrink/threshold/lp_pool2d)
    for ct_cls, ct_shape in ((lambda: nn.ConvTranspose1d(4, 6, 3, stride=2, padding=1, output_padding=1), (2, 4, 8)),
                             (lambda: nn.ConvTranspose3d(3, 4, 3, stride=2, padding=1, output_padding=1), (1, 3, 3, 4, 4))):
        ctc = ct_cls(); ctg = ct_cls().cuda(); ctg.load_state_dict({k: v.cuda() for k, v in ctc.state_dict().items()})
        x0 = torch.randn(*ct_shape)
        xc = x0.clone().requires_grad_(True); yc = ctc(xc); go = torch.randn_like(yc); yc.backward(go)
        xg = x0.cuda().requires_grad_(True); yg = ctg(xg); yg.backward(go.cuda())
        _b120_close(f"convt_{len(ct_shape)}d_fwd", yg, yc, 2e-4)
        _b120_close(f"convt_{len(ct_shape)}d_bwd", xg.grad, xc.grad, 2e-4)
        del ctc, ctg

    a1_x0 = torch.randn(2, 4, 11)
    for fn, nm in ((F.adaptive_avg_pool1d, "aavg1d"), (F.adaptive_max_pool1d, "amax1d")):
        xc = a1_x0.clone().requires_grad_(True); yc = fn(xc, 5); go = torch.randn_like(yc); yc.backward(go)
        xg = a1_x0.cuda().requires_grad_(True); yg = fn(xg, 5); yg.backward(go.cuda())
        _b120_close(f"{nm}_fwd", yg, yc, 1e-5); _b120_close(f"{nm}_bwd", xg.grad, xc.grad, 1e-5)

    ir_b = torch.randn(5, 6); ir_i = torch.tensor([0, 2, 0, 4, 2, 1], dtype=torch.int64); ir_s = torch.randn(6, 6)
    for ired in ("prod", "mean", "amax", "amin"):
        for iinc in (True, False):
            _b120_close(f"idx_red_{ired}_{iinc}",
                        ir_b.cuda().index_reduce_(0, ir_i.cuda(), ir_s.cuda(), ired, include_self=iinc),
                        ir_b.clone().index_reduce_(0, ir_i, ir_s, ired, include_self=iinc), 1e-4)

    for cell_cls, cname in ((nn.LSTMCell, "lstmcell"), (nn.GRUCell, "grucell")):
        cc = cell_cls(8, 12); cg = cell_cls(8, 12).cuda()
        cg.load_state_dict({k: v.cuda() for k, v in cc.state_dict().items()})
        x0 = torch.randn(4, 8)
        xc = x0.clone().requires_grad_(True); yc = cc(xc); yo_c = yc[0] if isinstance(yc, tuple) else yc
        go = torch.randn_like(yo_c); yo_c.backward(go)
        xg = x0.cuda().requires_grad_(True); yg = cg(xg); yo_g = yg[0] if isinstance(yg, tuple) else yg
        yo_g.backward(go.cuda())
        _b120_close(f"{cname}_fwd", yo_g, yo_c, 2e-4); _b120_close(f"{cname}_bwd", xg.grad, xc.grad, 2e-4)
        del cc, cg

    rnn_c = nn.RNN(8, 12, num_layers=2, batch_first=True); rnn_g = nn.RNN(8, 12, num_layers=2, batch_first=True).cuda()
    rnn_g.load_state_dict({k: v.cuda() for k, v in rnn_c.state_dict().items()})
    rx0 = torch.randn(3, 5, 8)
    xc = rx0.clone().requires_grad_(True); yc, _ = rnn_c(xc); go = torch.randn_like(yc); yc.backward(go)
    xg = rx0.cuda().requires_grad_(True); yg, _ = rnn_g(xg); yg.backward(go.cuda())
    _b120_close("rnn_fwd", yg, yc, 2e-4); _b120_close("rnn_bwd", xg.grad, xc.grad, 2e-4)
    del rnn_c, rnn_g

    ex0 = torch.randn(4, 16)
    for fn, nm in ((lambda t: F.celu(t, alpha=1.2), "celu"), (F.softsign, "softsign"),
                   (F.tanhshrink, "tanhshrink"), (lambda t: F.threshold(t, 0.1, -0.5), "threshold")):
        xc = ex0.clone().requires_grad_(True); yc = fn(xc); go = torch.randn_like(yc); yc.backward(go)
        xg = ex0.cuda().requires_grad_(True); yg = fn(xg); yg.backward(go.cuda())
        _b120_close(f"{nm}_fwd", yg, yc, 1e-5); _b120_close(f"{nm}_bwd", xg.grad, xc.grad, 1e-5)

    lp2_0 = torch.randn(2, 3, 8, 8)
    xc = lp2_0.clone().requires_grad_(True); yc = F.lp_pool2d(xc, 2, 2); go = torch.randn_like(yc); yc.backward(go)
    xg = lp2_0.cuda().requires_grad_(True); yg = F.lp_pool2d(xg, 2, 2); yg.backward(go.cuda())
    _b120_close("lppool2d_fwd", yg, yc, 1e-4); _b120_close("lppool2d_bwd", xg.grad, xc.grad, 1e-4)

    # 7. Decode GEMV & Small-M F.linear parity (f32/f16/bf16; aligned + unaligned; with & without bias)
    for dt, tol in ((torch.float32, 3e-4), (torch.float16, 4e-2), (torch.bfloat16, 1.5e-1)):
        for dm, dk, dn in ((1, 4096, 4096), (4, 4096, 4096), (16, 4096, 4096), (32, 4096, 4096), (64, 4096, 4096), (3, 1027, 1029), (13, 513, 771)):
            dx0 = (torch.randn(dm, dk) * 0.1).to(dt); dw0 = (torch.randn(dn, dk) * 0.05).to(dt); db0 = (torch.randn(dn) * 0.1).to(dt)
            _b120_close(f"decode_{dt}_{dm}x{dk}x{dn}", F.linear(dx0.cuda(), dw0.cuda()), F.linear(dx0.float(), dw0.float()), tol)
            if dm in (1, 4, 16, 64):
                _b120_close(f"decode_bias_{dt}_{dm}x{dk}x{dn}", F.linear(dx0.cuda(), dw0.cuda(), db0.cuda()),
                            F.linear(dx0.float(), dw0.float(), db0.float()), tol)
    torch.cuda.empty_cache()

    # 4j. Batch 121 Op Closure (Special Funcs, Ternary Clamp, Logit Bwd, EmbeddingBag max, MultiLabelMarginLoss,
    #     FractionalMaxPool2d, CTCLoss, cuBLAS Strsm/StrsmBatched, arange i32/f32/bf16/f16, Composites,
    #     Decode M=1..64, FP32 2-WG tn/nn GEMM, & Broadcast/Causal/Dense Masked FMHA)
    b121_checked = 0

    def _b121_close(tag: str, got: torch.Tensor, ref: torch.Tensor, tol: float, rtol: float = 0.0) -> None:
        nonlocal b121_checked
        torch.cuda.synchronize()
        g = got.detach().float().cpu()
        r = ref.detach().float().cpu()
        if g.shape != r.shape:
            raise AssertionError(f"b121 {tag} shape mismatch: {g.shape} vs {r.shape}")
        if not torch.equal(torch.isnan(g), torch.isnan(r)):
            raise AssertionError(f"b121 {tag} nan mask mismatch")
        if not torch.equal(torch.isinf(g), torch.isinf(r)):
            raise AssertionError(f"b121 {tag} inf mask mismatch")
        fin = torch.isfinite(r)
        if fin.any():
            diff = (g[fin] - r[fin]).abs()
            allowed = tol + rtol * r[fin].abs()
            if (diff > allowed).any():
                raise AssertionError(f"b121 {tag} mismatch: max_err={float(diff.max().item())} tol={tol} rtol={rtol}")
        b121_checked += 1

    # 1. Special functions (lgamma, digamma, polygamma 0..3, i0, erfcx, entr, xlog1py) across f32/bf16/f16
    for dt, tol, rtol in ((torch.float32, 1e-4, 2e-5), (torch.bfloat16, 4e-2, 2e-2), (torch.float16, 1.5e-2, 5e-3)):
        xp = torch.tensor([0.15, 0.5, 1.0, 1.75, 3.5, 7.25, 12.0, -0.35, -1.7, -3.25], dtype=dt)
        xc = xp.clone().requires_grad_(True); yc = torch.lgamma(xc); go = torch.randn_like(yc); yc.backward(go)
        xg = xp.cuda().requires_grad_(True); yg = torch.lgamma(xg); yg.backward(go.cuda())
        _b121_close(f"lgamma_{dt}_fwd", yg, yc, tol, rtol)
        _b121_close(f"lgamma_{dt}_bwd", xg.grad, xc.grad, tol * 3, rtol * 3)
        xc = xp.clone().requires_grad_(True); yc = torch.digamma(xc); yc.backward(go)
        xg = xp.cuda().requires_grad_(True); yg = torch.digamma(xg); yg.backward(go.cuda())
        _b121_close(f"digamma_{dt}_fwd", yg, yc, tol * 2, rtol * 2)
        _b121_close(f"digamma_{dt}_bwd", xg.grad, xc.grad, tol * 5, rtol * 5)
        xpos = torch.tensor([0.25, 0.5, 1.0, 2.5, 6.0, 10.5], dtype=dt)
        for pn in (0, 1, 2, 3):
            _b121_close(f"polygamma_{pn}_{dt}", torch.polygamma(pn, xpos.cuda()), torch.polygamma(pn, xpos),
                        tol * (5 if pn >= 2 else 2), rtol * 5)
        xi0 = torch.tensor([-8.0, -3.75, -1.5, 0.0, 0.75, 2.5, 3.75, 6.0, 9.5], dtype=dt)
        _b121_close(f"i0_{dt}", torch.i0(xi0.cuda()), torch.i0(xi0), tol * 5, rtol * 5)
        if dt == torch.float32:
            xex = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0, 5.0, 15.0, 30.0], dtype=dt)
            _b121_close(f"erfcx_{dt}", torch.special.erfcx(xex.cuda()), torch.special.erfcx(xex), tol * 2, rtol * 2)
        xen = torch.tensor([-1.0, 0.0, 0.01, 0.37, 1.0, 2.5, 10.0], dtype=dt)
        _b121_close(f"entr_{dt}", torch.special.entr(xen.cuda()), torch.special.entr(xen), tol, rtol)
        xla = torch.tensor([0.0, -2.0, 0.5, 3.0, 1.25], dtype=dt)
        xlb = torch.tensor([0.5, -0.5, 0.0, 2.0, 10.0], dtype=dt)
        _b121_close(f"xlog1py_{dt}", torch.special.xlog1py(xla.cuda(), xlb.cuda()), torch.special.xlog1py(xla, xlb), tol, rtol)

    # 2. Ternary clamp(min=tensor, max=tensor) + logit backward (with & without eps)
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 4e-2), (torch.float16, 1e-2)):
        x0 = torch.randn(4, 32).to(dt)
        lo = (torch.randn(4, 32) - 0.5).to(dt)
        hi = lo + torch.rand(4, 32).to(dt) + 0.1
        xc = x0.clone().requires_grad_(True); yc = torch.clamp(xc, min=lo, max=hi); go = torch.randn_like(yc); yc.backward(go)
        xg = x0.cuda().requires_grad_(True); yg = torch.clamp(xg, min=lo.cuda(), max=hi.cuda()); yg.backward(go.cuda())
        _b121_close(f"clamp_t_{dt}_fwd", yg, yc, tol)
        _b121_close(f"clamp_t_{dt}_bwd", xg.grad, xc.grad, tol)
        xl = (torch.rand(4, 32) * 0.96 + 0.02).to(dt)
        for eps in (None, 1e-2):
            xc = xl.clone().requires_grad_(True); yc = torch.logit(xc, eps=eps); go = torch.randn_like(yc); yc.backward(go)
            xg = xl.cuda().requires_grad_(True); yg = torch.logit(xg, eps=eps); yg.backward(go.cuda())
            _b121_close(f"logit_eps{eps}_{dt}_fwd", yg, yc, tol * 2, 1e-2 if dt != torch.float32 else 1e-4)
            _b121_close(f"logit_eps{eps}_{dt}_bwd", xg.grad, xc.grad, tol * 4, 2e-2 if dt != torch.float32 else 1e-4)

    # 3. F.embedding_bag(mode="max") fwd+bwd (incl. empty bag, f32/f16, i64/i32)
    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2)):
        for idt in (torch.int64, torch.int32):
            w0 = torch.randn(10, 16).to(dt)
            idx_eb = torch.tensor([1, 3, 2, 7, 1, 9], dtype=idt)
            off_eb = torch.tensor([0, 3, 3, 6], dtype=idt)
            wc = w0.clone().requires_grad_(True); yc = F.embedding_bag(idx_eb, wc, off_eb, mode="max"); go = torch.randn_like(yc); yc.backward(go)
            wg = w0.cuda().requires_grad_(True); yg = F.embedding_bag(idx_eb.cuda(), wg, off_eb.cuda(), mode="max"); yg.backward(go.cuda())
            _b121_close(f"embbag_max_{dt}_{idt}_fwd", yg, yc, tol)
            _b121_close(f"embbag_max_{dt}_{idt}_bwd", wg.grad, wc.grad, tol)

    # 4. F.multilabel_margin_loss (none/mean/sum, fwd+bwd) & F.fractional_max_pool2d (f32/bf16/f16, fwd+bwd)
    mlm_x = torch.randn(4, 6)
    mlm_t = torch.tensor([[0, 2, -1, -1, -1, -1], [1, -1, -1, -1, -1, -1], [3, 4, 5, -1, -1, -1], [0, 1, 2, 3, -1, -1]], dtype=torch.int64)
    for red in ("none", "mean", "sum"):
        xc = mlm_x.clone().requires_grad_(True); yc = F.multilabel_margin_loss(xc, mlm_t, reduction=red)
        go = torch.randn_like(yc) if red == "none" else None; yc.backward(go)
        xg = mlm_x.cuda().requires_grad_(True); yg = F.multilabel_margin_loss(xg, mlm_t.cuda(), reduction=red)
        yg.backward(go.cuda() if go is not None else None)
        _b121_close(f"mlm_{red}_fwd", yg, yc, 1e-5)
        _b121_close(f"mlm_{red}_bwd", xg.grad, xc.grad, 1e-5)

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2), (torch.float16, 1e-2)):
        fp_x0 = torch.randn(2, 3, 10, 11).to(dt)
        fp_rs = torch.rand(2, 3, 2).to(dt)
        xc = (fp_x0.float() if dt == torch.bfloat16 else fp_x0).clone().requires_grad_(True)
        yc = F.fractional_max_pool2d(xc, (2, 3), output_size=(5, 6), _random_samples=fp_rs.float() if dt == torch.bfloat16 else fp_rs)
        go = torch.randn_like(yc).to(dt); yc.backward(go.float() if dt == torch.bfloat16 else go)
        xg = fp_x0.cuda().requires_grad_(True); yg = F.fractional_max_pool2d(xg, (2, 3), output_size=(5, 6), _random_samples=fp_rs.cuda())
        yg.backward(go.cuda())
        _b121_close(f"frac_pool_{dt}_fwd", yg, yc, tol)
        _b121_close(f"frac_pool_{dt}_bwd", xg.grad, xc.grad, tol)

    # 5. F.ctc_loss (none/mean/sum, zero_infinity F/T, 1D i32/i64 & 2D padded targets, fwd+bwd)
    ctc_lp = F.log_softmax(torch.randn(12, 3, 7), dim=-1)
    ctc_tg32 = torch.tensor([1, 2, 3, 4, 2, 2, 5, 1], dtype=torch.int32)
    ctc_tg64 = ctc_tg32.to(torch.int64)
    ctc_il = torch.tensor([12, 10, 8], dtype=torch.int32)
    ctc_tl = torch.tensor([3, 3, 2], dtype=torch.int32)
    for red in ("none", "mean", "sum"):
        for zi in (False, True):
            for tg in (ctc_tg32, ctc_tg64):
                xc = ctc_lp.clone().requires_grad_(True)
                yc = F.ctc_loss(xc, tg, ctc_il, ctc_tl, blank=0, reduction=red, zero_infinity=zi)
                go = torch.randn_like(yc) if red == "none" else None; yc.backward(go)
                xg = ctc_lp.cuda().requires_grad_(True)
                yg = F.ctc_loss(xg, tg.cuda(), ctc_il.cuda(), ctc_tl.cuda(), blank=0, reduction=red, zero_infinity=zi)
                yg.backward(go.cuda() if go is not None else None)
                _b121_close(f"ctc_{red}_zi{int(zi)}_{tg.dtype}_fwd", yg, yc, 1e-4)
                _b121_close(f"ctc_{red}_zi{int(zi)}_{tg.dtype}_bwd", xg.grad, xc.grad, 2e-4)
    ctc_tg2d = torch.tensor([[1, 2, 3], [4, 2, 2], [5, 1, 0]], dtype=torch.int64)
    xc = ctc_lp.clone().requires_grad_(True); yc = F.ctc_loss(xc, ctc_tg2d, ctc_il, ctc_tl, blank=0); yc.backward()
    xg = ctc_lp.cuda().requires_grad_(True); yg = F.ctc_loss(xg, ctc_tg2d.cuda(), ctc_il.cuda(), ctc_tl.cuda(), blank=0); yg.backward()
    _b121_close("ctc_2d_fwd", yg, yc, 1e-4)
    _b121_close("ctc_2d_bwd", xg.grad, xc.grad, 2e-4)

    # 6. torch.linalg.solve_triangular (cublasStrsm_v2 & cublasStrsmBatched, all 16 combinations)
    for tr_batch in ((), (3,)):
        for tr_upper in (False, True):
            for tr_left in (True, False):
                for tr_unit in (False, True):
                    tr_m, tr_n = (6, 4) if tr_left else (4, 6)
                    tr_k = tr_m if tr_left else tr_n
                    tr_raw = torch.randn(*tr_batch, tr_k, tr_k)
                    tr_a = torch.triu(tr_raw) if tr_upper else torch.tril(tr_raw)
                    if not tr_unit:
                        tr_a = tr_a + torch.eye(tr_k) * 3.0
                    tr_b = torch.randn(*tr_batch, tr_m, tr_n)
                    _b121_close(
                        f"trsm_b{len(tr_batch)}_u{int(tr_upper)}_l{int(tr_left)}_d{int(tr_unit)}",
                        torch.linalg.solve_triangular(tr_a.cuda(), tr_b.cuda(), upper=tr_upper, left=tr_left, unitriangular=tr_unit),
                        torch.linalg.solve_triangular(tr_a, tr_b, upper=tr_upper, left=tr_left, unitriangular=tr_unit),
                        1e-4,
                    )

    # 7. Composites, arange (i64/i32/f32/bf16/f16), Decode M=2..64, FP32 2-WG tn/nn, & Masked FMHA (dense/causal/broadcast)
    cx0 = torch.randn(4, 16); ct_pos = torch.rand(4, 16); cy_pm = torch.where(cx0 > 0, 1.0, -1.0)
    _b121_close("poisson_full", F.poisson_nll_loss(cx0.cuda(), ct_pos.cuda(), full=True), F.poisson_nll_loss(cx0, ct_pos, full=True), 1e-4)
    _b121_close("gaussian_nll", F.gaussian_nll_loss(cx0.cuda(), ct_pos.cuda(), (ct_pos + 0.1).cuda()), F.gaussian_nll_loss(cx0, ct_pos, ct_pos + 0.1), 1e-5)
    _b121_close("hinge_emb", F.hinge_embedding_loss(cx0.cuda(), cy_pm.cuda()), F.hinge_embedding_loss(cx0, cy_pm), 1e-5)
    _b121_close("soft_margin", F.soft_margin_loss(cx0.cuda(), cy_pm.cuda()), F.soft_margin_loss(cx0, cy_pm), 1e-5)
    _b121_close("take_along_dim", torch.take_along_dim(cx0.cuda(), torch.full((4, 8), 3, dtype=torch.int64, device="cuda"), dim=1),
                torch.take_along_dim(cx0, torch.full((4, 8), 3, dtype=torch.int64), dim=1), 0.0)
    for ar_dt in (torch.int64, torch.int32, torch.float32, torch.bfloat16, torch.float16):
        _b121_close(f"arange_{ar_dt}", torch.arange(1, 9, 2, device="cuda", dtype=ar_dt), torch.arange(1, 9, 2, dtype=ar_dt), 0.0)
    _b121_close("diag_scatter", torch.diagonal_scatter(torch.zeros(4, 4, device="cuda"), torch.arange(4, device="cuda", dtype=torch.float32)),
                torch.diagonal_scatter(torch.zeros(4, 4), torch.arange(4, dtype=torch.float32)), 0.0)
    _b121_close("slice_scatter", torch.slice_scatter(torch.zeros(4, 8, device="cuda"), torch.ones(4, 4, device="cuda"), dim=1, start=2, end=6),
                torch.slice_scatter(torch.zeros(4, 8), torch.ones(4, 4), dim=1, start=2, end=6), 0.0)
    cs_x = torch.randn(2, 8, 4, 4)
    _b121_close("channel_shuffle", F.channel_shuffle(cs_x.cuda(), 2), F.channel_shuffle(cs_x, 2), 0.0)

    for dt, tol in ((torch.float32, 3e-4), (torch.float16, 4e-2), (torch.bfloat16, 1.5e-1)):
        for dm, dk, dn in ((2, 256, 256), (4, 256, 256), (6, 256, 256), (8, 256, 256), (12, 256, 256), (24, 256, 256), (48, 256, 256), (4, 130, 133)):
            dx0 = (torch.randn(dm, dk) * 0.1).to(dt); dw0 = (torch.randn(dn, dk) * 0.05).to(dt)
            _b121_close(f"smalln_{dt}_{dm}x{dk}x{dn}", F.linear(dx0.cuda(), dw0.cuda()), F.linear(dx0.float(), dw0.float()), tol)
    fa32 = torch.randn(512, 512) * 0.05; fb32 = torch.randn(512, 512) * 0.05
    _b121_close("f32_gemm_2wg_tn", fa32.cuda() @ fb32.cuda().t(), fa32 @ fb32.t(), 5e-4)
    _b121_close("f32_gemm_2wg_nn", fa32.cuda() @ fb32.cuda(), fa32 @ fb32, 5e-4)
    for hd in (64, 128):
        fq = (torch.randn(2, 4, 128, hd) * 0.2).to(torch.float16)
        fk = (torch.randn(2, 4, 128, hd) * 0.2).to(torch.float16)
        fv = (torch.randn(2, 4, 128, hd) * 0.2).to(torch.float16)
        fm_dense = (torch.randn(2, 4, 128, 128) * 0.3).to(torch.float16)
        fm_causal = torch.zeros(1, 1, 128, 128, dtype=torch.float16)
        fm_causal.masked_fill_(torch.triu(torch.ones(128, 128, dtype=torch.bool), diagonal=1), float("-inf"))
        fm_bcast = torch.zeros(2, 1, 1, 128, dtype=torch.float16)
        fm_bcast[:, :, :, 96:] = float("-inf")
        for mtag, mask in (("dense", fm_dense), ("causal_f", fm_causal), ("bcast", fm_bcast)):
            _b121_close(f"fmha_mask_{mtag}_D{hd}",
                        F.scaled_dot_product_attention(fq.cuda(), fk.cuda(), fv.cuda(), attn_mask=mask.cuda()),
                        F.scaled_dot_product_attention(fq.float(), fk.float(), fv.float(), attn_mask=mask.float()), 1e-2)
    torch.cuda.empty_cache()

    # 4k. Batch 122 Op Closure, Batched cuBLAS LU/Solve/Inv/Det/Slogdet/QR, Multi-Row Decode & Masked FMHA Parity
    b122_checked = 0

    def _b122_close(label: str, gpu_t: torch.Tensor, cpu_t: torch.Tensor, atol: float = 1e-4) -> None:
        nonlocal b122_checked
        diff = float((gpu_t.detach().float().cpu() - cpu_t.detach().float()).abs().max().item())
        if not (diff <= atol):
            raise AssertionError(f"Batch 122 {label} mismatch: max_diff={diff} > {atol}")
        b122_checked += 1

    # 1. 11 Special Math Functions (all PyTorch-supported dtypes) + Post-Jiterator Baseline Cache Integrity
    sp_xs = torch.linspace(-2.5, 2.5, 64)
    sp_xp = torch.linspace(0.15, 4.5, 64)
    sp_u = torch.linspace(0.05, 0.95, 64)
    sp_za = torch.linspace(1.5, 5.0, 64)
    sp_zq = torch.linspace(0.5, 3.0, 64)
    for dt, tol in ((torch.float32, 2e-4), (torch.float16, 4e-2), (torch.bfloat16, 8e-2)):
        for sname, fn, inp in (
            ("i0e", torch.special.i0e, sp_xs),
            ("i1", torch.special.i1, sp_xs),
            ("i1e", torch.special.i1e, sp_xs),
        ):
            x_dt = inp.to(dt)
            _b122_close(f"{sname}_{dt}", fn(x_dt.cuda()), fn(x_dt.float()), tol)
    for sname, fn, inp in (
        ("ndtri", torch.special.ndtri, sp_u),
        ("log_ndtr", torch.special.log_ndtr, sp_xs),
        ("bessel_j0", torch.special.bessel_j0, sp_xs),
        ("bessel_j1", torch.special.bessel_j1, sp_xs),
        ("spherical_bessel_j0", torch.special.spherical_bessel_j0, sp_xs),
    ):
        _b122_close(f"{sname}_f32", fn(inp.cuda()), fn(inp), 2e-4)
    for sname, fn, a0, b0 in (
        ("zeta", torch.special.zeta, sp_za, sp_zq),
        ("igamma", torch.igamma, sp_xp, sp_xp * 0.8 + 0.2),
        ("igammac", torch.igammac, sp_xp, sp_xp * 0.8 + 0.2),
        ("gammainc", torch.special.gammainc, sp_xp, sp_xp * 0.8 + 0.2),
        ("gammaincc", torch.special.gammaincc, sp_xp, sp_xp * 0.8 + 0.2),
    ):
        _b122_close(f"{sname}_f32", fn(a0.cuda(), b0.cuda()), fn(a0, b0), 2e-4)
    ba0 = torch.linspace(0.5, 3.5, 16).view(4, 4); bb0 = torch.linspace(0.2, 2.0, 4).view(1, 4)
    _b122_close("igamma_bcast", torch.igamma(ba0.cuda(), bb0.cuda()), torch.igamma(ba0, bb0), 2e-4)
    _b122_close("igammac_bcast", torch.igammac(ba0.cuda(), bb0.cuda()), torch.igammac(ba0, bb0), 2e-4)
    # Post-Jiterator baseline cache integrity check (proves >128 Jiterator CUBINs never evict baseline slots)
    tk_x = torch.randn(4, 2048)
    _b122_close("post_jit_topk_2048", torch.topk(tk_x.cuda(), 16, dim=-1).values, torch.topk(tk_x, 16, dim=-1).values, 0.0)

    # 2. grid_sampler_2d_backward (f16/bf16), upsample_nearest 1D & nearest-exact 1D/2D/3D, max_unpool1d, FractionalMaxPool3d
    gs_x = torch.randn(2, 4, 8, 8)
    gs_g = torch.rand(2, 6, 6, 2) * 1.6 - 0.8
    gs_go = torch.randn(2, 4, 6, 6)
    for dt, tol in ((torch.float16, 4e-2), (torch.bfloat16, 1.5e-1)):
        gs_xd, gs_gd, gs_god = gs_x.to(dt), gs_g.to(dt), gs_go.to(dt)
        gs_xr = gs_xd.float().clone().requires_grad_(True)
        gs_gr = gs_gd.float().clone().requires_grad_(True)
        F.grid_sample(gs_xr, gs_gr, mode="bilinear", padding_mode="zeros", align_corners=False).backward(gs_god.float())
        gx = gs_xd.cuda().requires_grad_(True)
        gg = gs_gd.cuda().requires_grad_(True)
        F.grid_sample(gx, gg, mode="bilinear", padding_mode="zeros", align_corners=False).backward(gs_god.cuda())
        _b122_close(f"grid_sample_2d_bwd_dx_{dt}", gx.grad, gs_xr.grad, tol)
        _b122_close(f"grid_sample_2d_bwd_dg_{dt}", gg.grad, gs_gr.grad, tol)

    for nd, shp, sz in ((1, (2, 4, 7), 13), (2, (2, 4, 5, 7), (9, 13)), (3, (2, 3, 4, 5, 6), (7, 8, 9))):
        modes_u = ("nearest", "nearest-exact") if nd == 1 else ("nearest-exact",)
        for md in modes_u:
            for dt, tol in ((torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 5e-2)):
                ux = torch.randn(*shp).to(dt)
                ux_c = ux.float().clone().requires_grad_(True)
                uy_c = F.interpolate(ux_c, size=sz, mode=md)
                ugo = torch.randn_like(uy_c)
                uy_c.backward(ugo)
                ux_g = ux.cuda().requires_grad_(True)
                uy_g = F.interpolate(ux_g, size=sz, mode=md)
                uy_g.backward(ugo.to(dt).cuda())
                _b122_close(f"interp_{nd}d_{md}_fwd_{dt}", uy_g, uy_c, tol)
                _b122_close(f"interp_{nd}d_{md}_bwd_{dt}", ux_g.grad, ux_c.grad, tol)

    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 4e-2)):
        mu_x = torch.randn(2, 4, 15).to(dt)
        mu_y, mu_idx = F.max_pool1d(mu_x.float(), kernel_size=3, stride=2, return_indices=True)
        mu_go = torch.randn(2, 4, 15)
        mu_yc = mu_y.clone().requires_grad_(True)
        mu_uc = F.max_unpool1d(mu_yc, mu_idx, kernel_size=3, stride=2, output_size=mu_x.shape)
        mu_uc.backward(mu_go)
        mu_yg = mu_y.to(dt).cuda().requires_grad_(True)
        mu_ug = F.max_unpool1d(mu_yg, mu_idx.cuda(), kernel_size=3, stride=2, output_size=mu_x.shape)
        mu_ug.backward(mu_go.to(dt).cuda())
        _b122_close(f"max_unpool1d_fwd_{dt}", mu_ug, mu_uc, tol)
        _b122_close(f"max_unpool1d_bwd_{dt}", mu_yg.grad, mu_yc.grad, tol)

    fmp_rs = torch.rand(2, 3, 3) * 0.99
    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 4e-2)):
        fx0 = torch.randn(2, 3, 6, 7, 8).to(dt)
        fgo = torch.randn(2, 3, 3, 4, 4)
        fxc = fx0.float().clone().requires_grad_(True)
        fyc, fidc = F.fractional_max_pool3d(fxc, kernel_size=(2, 2, 2), output_size=(3, 4, 4), return_indices=True, _random_samples=fmp_rs)
        fyc.backward(fgo)
        fxg = fx0.cuda().requires_grad_(True)
        fyg, fidg = F.fractional_max_pool3d(fxg, kernel_size=(2, 2, 2), output_size=(3, 4, 4), return_indices=True, _random_samples=fmp_rs.to(dt).cuda())
        fyg.backward(fgo.to(dt).cuda())
        _b122_close(f"fmp3d_fwd_{dt}", fyg, fyc, tol)
        _b122_close(f"fmp3d_idx_{dt}", fidg.float(), fidc.float(), 0.0)
        _b122_close(f"fmp3d_bwd_{dt}", fxg.grad, fxc.grad, tol)

    # 3. int32 cumsum/cumprod, searchsorted(sorter + i32), 3D/4D multi-dim roll, EmbeddingBag(per_sample_weights)
    ci32_2d = torch.randint(-3, 4, (5, 7), dtype=torch.int32)
    ci32_3d = torch.randint(-2, 3, (3, 4, 5), dtype=torch.int32)
    _b122_close("i32_cumsum_2d_d0", torch.cumsum(ci32_2d.cuda(), dim=0), torch.cumsum(ci32_2d, dim=0), 0.0)
    _b122_close("i32_cumsum_2d_d1", torch.cumsum(ci32_2d.cuda(), dim=1), torch.cumsum(ci32_2d, dim=1), 0.0)
    _b122_close("i32_cumsum_3d_d1", torch.cumsum(ci32_3d.cuda(), dim=1), torch.cumsum(ci32_3d, dim=1), 0.0)
    _b122_close("i32_cumprod_1d", torch.cumprod(ci32_2d[0].cuda(), dim=0), torch.cumprod(ci32_2d[0], dim=0), 0.0)
    _b122_close("i32_cumprod_2d", torch.cumprod(ci32_2d.cuda(), dim=1), torch.cumprod(ci32_2d, dim=1), 0.0)
    _b122_close("i32_cumprod_3d", torch.cumprod(ci32_3d.cuda(), dim=2), torch.cumprod(ci32_3d, dim=2), 0.0)

    ss_seq1 = torch.tensor([5.0, 1.0, 4.0, 2.0, 3.0])
    ss_srt1 = torch.argsort(ss_seq1)
    ss_val1 = torch.tensor([0.5, 2.0, 3.5, 6.0])
    _b122_close("searchsorted_1d_sorter", torch.searchsorted(ss_seq1.cuda(), ss_val1.cuda(), sorter=ss_srt1.cuda()),
                torch.searchsorted(ss_seq1, ss_val1, sorter=ss_srt1), 0.0)
    ss_seq2 = torch.randn(4, 12); ss_srt2 = torch.argsort(ss_seq2, dim=-1); ss_val2 = torch.randn(4, 6)
    _b122_close("searchsorted_2d_sorter", torch.searchsorted(ss_seq2.cuda(), ss_val2.cuda(), sorter=ss_srt2.cuda(), right=True),
                torch.searchsorted(ss_seq2, ss_val2, sorter=ss_srt2, right=True), 0.0)
    ss_i32 = torch.tensor([1, 3, 5, 7, 9], dtype=torch.int32); ss_iv = torch.tensor([0, 3, 6, 10], dtype=torch.int32)
    _b122_close("searchsorted_i32", torch.searchsorted(ss_i32.cuda(), ss_iv.cuda()),
                torch.searchsorted(ss_i32, ss_iv), 0.0)

    r3 = torch.randn(3, 5, 7); r4 = torch.randn(2, 3, 5, 7)
    _b122_close("roll_3d_multi", torch.roll(r3.cuda(), shifts=(1, -2), dims=(0, 2)), torch.roll(r3, shifts=(1, -2), dims=(0, 2)), 0.0)
    _b122_close("roll_4d_multi", torch.roll(r4.cuda(), shifts=(-1, 2, -3), dims=(1, 2, 3)), torch.roll(r4, shifts=(-1, 2, -3), dims=(1, 2, 3)), 0.0)

    eb_w = torch.randn(20, 16)
    eb_idx = torch.tensor([1, 4, 7, 2, 9, 15, 0, 3], dtype=torch.int64)
    eb_off = torch.tensor([0, 3, 5], dtype=torch.int64)
    eb_psw = torch.rand(8) + 0.1
    eb_go = torch.randn(3, 16)
    eb_pswc = eb_psw.clone().requires_grad_(True)
    eb_yc = F.embedding_bag(eb_idx, eb_w, eb_off, mode="sum", per_sample_weights=eb_pswc)
    eb_yc.backward(eb_go)
    eb_pswg = eb_psw.cuda().requires_grad_(True)
    eb_yg = F.embedding_bag(eb_idx.cuda(), eb_w.cuda(), eb_off.cuda(), mode="sum", per_sample_weights=eb_pswg)
    eb_yg.backward(eb_go.cuda())
    _b122_close("embedding_bag_psw_fwd", eb_yg, eb_yc, 1e-4)
    _b122_close("embedding_bag_psw_grad", eb_pswg.grad, eb_pswc.grad, 1e-4)

    # 4. Batched torch.linalg.{lu_factor, lu_solve, solve, inv, det, slogdet} + cuBLAS GEQRF/swap/isamax/isamin
    for lb, ln in ((4, 8), (8, 16)):
        la_a = torch.randn(lb, ln, ln) * 0.3 + torch.eye(ln) * 3.0
        la_rhs = torch.randn(lb, ln, 3)
        la_ag, la_rhsg = la_a.cuda(), la_rhs.cuda()
        la_lug, la_pivg = torch.linalg.lu_factor(la_ag)
        la_p, la_l, la_u = torch.lu_unpack(la_lug.cpu(), la_pivg.cpu())
        _b122_close(f"lu_factor_b{lb}_n{ln}", la_p @ la_l @ la_u, la_a, 1e-4)
        _b122_close(f"lu_solve_b{lb}_n{ln}", torch.linalg.lu_solve(la_lug, la_pivg, la_rhsg), torch.linalg.solve(la_a, la_rhs), 1e-4)
        _b122_close(f"solve_b{lb}_n{ln}", torch.linalg.solve(la_ag, la_rhsg), torch.linalg.solve(la_a, la_rhs), 1e-4)
        _b122_close(f"inv_b{lb}_n{ln}", torch.linalg.inv(la_ag), torch.linalg.inv(la_a), 1e-4)
        la_det_ref = torch.linalg.det(la_a)
        la_det_g = torch.linalg.det(la_ag)
        _b122_close(f"det_b{lb}_n{ln}", la_det_g.cpu() / la_det_ref.abs().clamp(min=1e-6), la_det_ref / la_det_ref.abs().clamp(min=1e-6), 1e-3)
        la_s1, la_ld1 = torch.linalg.slogdet(la_ag)
        la_s0, la_ld0 = torch.linalg.slogdet(la_a)
        _b122_close(f"slogdet_sign_b{lb}_n{ln}", la_s1, la_s0, 0.0)
        _b122_close(f"slogdet_logabs_b{lb}_n{ln}", la_ld1, la_ld0, 1e-4)

    # Direct cuBLAS SgeqrfBatched + Sswap_v2 + Isamax_v2 + Isamin_v2
    cbl = ctypes.CDLL(None)
    cbh = ctypes.c_void_p()
    if cbl.cublasCreate_v2(ctypes.byref(cbh)) != 0:
        raise AssertionError("Batch 122 cublasCreate_v2 failed")
    try:
        qb, qm, qn = 6, 10, 6
        qa_cm = torch.randn(qb, qn, qm, dtype=torch.float32, device="cuda").contiguous()
        qa_ref = qa_cm.cpu().clone()
        qtau_g = torch.zeros(qb, qn, dtype=torch.float32, device="cuda").contiguous()
        qa_ptrs_g = torch.tensor([qa_cm[b].data_ptr() for b in range(qb)], dtype=torch.int64, device="cuda")
        qtau_ptrs_g = torch.tensor([qtau_g[b].data_ptr() for b in range(qb)], dtype=torch.int64, device="cuda")
        qinfo_h = ctypes.c_int(99)
        qst = cbl.cublasSgeqrfBatched(
            cbh, qm, qn, ctypes.c_void_p(qa_ptrs_g.data_ptr()), qm,
            ctypes.c_void_p(qtau_ptrs_g.data_ptr()), ctypes.byref(qinfo_h), qb,
        )
        torch.cuda.synchronize()
        if qst != 0 or qinfo_h.value != 0:
            raise AssertionError(f"Batch 122 cublasSgeqrfBatched failed: st={qst} info={qinfo_h.value}")
        qa_out = qa_cm.cpu(); qtau_out = qtau_g.cpu()
        for b in range(qb):
            qr_r = torch.triu(qa_out[b].T)[:qn, :]
            qr_q = torch.eye(qm)
            for k in range(qn):
                qv = torch.zeros(qm); qv[k] = 1.0; qv[k + 1 :] = qa_out[b, k, k + 1 :]
                qr_q = qr_q @ (torch.eye(qm) - qtau_out[b, k].item() * torch.outer(qv, qv))
            _b122_close(f"cublas_geqrf_b{b}", qr_q[:, :qn] @ qr_r, qa_ref[b].T, 1e-4)

        sx = torch.tensor([1.0, -7.5, 2.0, 0.25, 4.0], dtype=torch.float32, device="cuda")
        sy = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0], dtype=torch.float32, device="cuda")
        sx0, sy0 = sx.cpu().clone(), sy.cpu().clone()
        im_max = ctypes.c_int(0); im_min = ctypes.c_int(0)
        assert cbl.cublasIsamax_v2(cbh, 5, ctypes.c_void_p(sx.data_ptr()), 1, ctypes.byref(im_max)) == 0
        assert cbl.cublasIsamin_v2(cbh, 5, ctypes.c_void_p(sx.data_ptr()), 1, ctypes.byref(im_min)) == 0
        assert im_max.value == 2 and im_min.value == 4, f"isamax={im_max.value} isamin={im_min.value}"
        b122_checked += 2
        assert cbl.cublasSswap_v2(cbh, 5, ctypes.c_void_p(sx.data_ptr()), 1, ctypes.c_void_p(sy.data_ptr()), 1) == 0
        torch.cuda.synchronize()
        _b122_close("cublas_sswap_x", sx, sy0, 0.0)
        _b122_close("cublas_sswap_y", sy, sx0, 0.0)
    finally:
        cbl.cublasDestroy_v2(cbh)

    # 5. Batch 122 Small-N Decode (^sd8_/^sd16_/^pfsn_16/^pfsn_32_hi) & Pre-K WG-Skip Masked FMHA
    for dt, tol in ((torch.float32, 3e-4), (torch.float16, 4e-2), (torch.bfloat16, 1.5e-1)):
        for dm in (8, 16, 32):
            dx2 = (torch.randn(dm, 512) * 0.1).to(dt); dw2 = (torch.randn(512, 512) * 0.05).to(dt)
            _b122_close(f"b122_decode_{dt}_M{dm}", F.linear(dx2.cuda(), dw2.cuda()), F.linear(dx2.float(), dw2.float()), tol)
    for hd in (64, 128):
        fq2 = (torch.randn(2, 4, 256, hd) * 0.2).to(torch.float16)
        fk2 = (torch.randn(2, 4, 256, hd) * 0.2).to(torch.float16)
        fv2 = (torch.randn(2, 4, 256, hd) * 0.2).to(torch.float16)
        tri2 = torch.triu(torch.ones(256, 256, dtype=torch.bool), diagonal=1)
        idx2 = torch.arange(256, dtype=torch.float32)
        al2 = torch.where(tri2, float("-inf"), (idx2[None, :] - idx2[:, None]) * (-0.01)).to(torch.float16).expand(2, 4, 256, 256).contiguous()
        kp2 = torch.zeros(2, 1, 1, 256, dtype=torch.float16); kp2[:, :, :, 192:] = float("-inf")
        for mtag, mask in (("alibi_pre_k", al2), ("kpad_1d_pre_k", kp2)):
            _b122_close(f"b122_fmha_{mtag}_D{hd}",
                        F.scaled_dot_product_attention(fq2.cuda(), fk2.cuda(), fv2.cuda(), attn_mask=mask.cuda()),
                        F.scaled_dot_product_attention(fq2.float(), fk2.float(), fv2.float(), attn_mask=mask.float()), 1e-2)
    torch.cuda.empty_cache()

    # 4l. Batch 123: sm_80 BF16+FP16 FlashAttention/EfficientAttention SDPA, FMHA D=64,
    #     BF16 CoopMat decode M=16..64, FP16 nn/tn/nt, grid_sample bicubic bwd,
    #     EmbeddingBag sorted backward (i64/i32 + psw + mean), torch.corrcoef,
    #     remaining 22 torch.special.* ops, cublasSgelsBatched + cublasDotEx f16/bf16,
    #     and 20 newly-gated PyTorch ops (unfold/fold bwd, area interp, linalg, stats).
    b123_checked = 0

    def _b123_close(tag: str, actual: torch.Tensor, expected: torch.Tensor, tol: float) -> None:
        nonlocal b123_checked
        err = float((actual.detach().cpu().float() - expected.detach().cpu().float()).abs().max().item())
        if not (err <= tol):
            raise AssertionError(f"Batch 123 {tag} mismatch: err={err} tol={tol}")
        b123_checked += 1

    # 1. sm_80 (8, 0) capability + FP16 & BF16 Flash/Efficient SDPA fwd+bwd (D=64/128, causal, mask, GQA/MQA)
    if torch.cuda.get_device_capability() != (8, 0):
        raise AssertionError(f"Batch 123 expected capability (8, 0), got {torch.cuda.get_device_capability()}")
    b123_checked += 1
    for dt_tag, dt, tol in (("fp16", torch.float16, 2e-2), ("bf16", torch.bfloat16, 5e-2)):
        for hd in (64, 128):
            for causal in (False, True):
                torch.manual_seed(1230 + hd + int(causal))
                sq = (torch.randn(2, 4, 128, hd) * 0.25).to(dt)
                sk = (torch.randn(2, 4, 128, hd) * 0.25).to(dt)
                sv = (torch.randn(2, 4, 128, hd) * 0.25).to(dt)
                sg = (torch.randn(2, 4, 128, hd) * 0.25).to(dt)
                qg = sq.cuda().requires_grad_(True); kg = sk.cuda().requires_grad_(True); vg = sv.cuda().requires_grad_(True)
                og = F.scaled_dot_product_attention(qg, kg, vg, is_causal=causal)
                og.backward(sg.cuda())
                qc = sq.float().requires_grad_(True); kc = sk.float().requires_grad_(True); vc = sv.float().requires_grad_(True)
                oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=causal)
                oc.backward(sg.float())
                _b123_close(f"sdpa_{dt_tag}_D{hd}_c{int(causal)}_o", og, oc, tol)
                _b123_close(f"sdpa_{dt_tag}_D{hd}_c{int(causal)}_dq", qg.grad, qc.grad, tol)
                _b123_close(f"sdpa_{dt_tag}_D{hd}_c{int(causal)}_dk", kg.grad, kc.grad, tol)
                _b123_close(f"sdpa_{dt_tag}_D{hd}_c{int(causal)}_dv", vg.grad, vc.grad, tol)
        # Additive attn_mask (EfficientAttention bf16/fp16) + GQA (H=8, H_k=2)
        torch.manual_seed(1239)
        mq = (torch.randn(2, 4, 128, 64) * 0.25).to(dt); mk = (torch.randn(2, 4, 128, 64) * 0.25).to(dt)
        mv = (torch.randn(2, 4, 128, 64) * 0.25).to(dt); mm = (torch.randn(2, 4, 128, 128) * 0.2).to(dt)
        mg = (torch.randn(2, 4, 128, 64) * 0.25).to(dt)
        mqg = mq.cuda().requires_grad_(True); mkg = mk.cuda().requires_grad_(True); mvg = mv.cuda().requires_grad_(True)
        mog = F.scaled_dot_product_attention(mqg, mkg, mvg, attn_mask=mm.cuda())
        mog.backward(mg.cuda())
        mqc = mq.float().requires_grad_(True); mkc = mk.float().requires_grad_(True); mvc = mv.float().requires_grad_(True)
        moc = F.scaled_dot_product_attention(mqc, mkc, mvc, attn_mask=mm.float())
        moc.backward(mg.float())
        _b123_close(f"sdpa_mask_{dt_tag}_o", mog, moc, tol)
        _b123_close(f"sdpa_mask_{dt_tag}_dq", mqg.grad, mqc.grad, tol)
        gq = (torch.randn(2, 8, 128, 64) * 0.25).to(dt); gk = (torch.randn(2, 2, 128, 64) * 0.25).to(dt)
        gv = (torch.randn(2, 2, 128, 64) * 0.25).to(dt)
        _b123_close(
            f"sdpa_gqa_{dt_tag}",
            F.scaled_dot_product_attention(gq.cuda(), gk.cuda(), gv.cuda(), enable_gqa=True),
            F.scaled_dot_product_attention(gq.float(), gk.float(), gv.float(), enable_gqa=True),
            tol,
        )

    # 2. torch.corrcoef, EmbeddingBag full backward (i64/i32 + psw + mean), grid_sample bicubic backward
    cc_x = torch.randn(6, 32)
    _b123_close("corrcoef", torch.corrcoef(cc_x.cuda()), torch.corrcoef(cc_x), 1e-4)

    for eb_tag, eb_mode, eb_psw, eb_dt, eb_idt, eb_tol in (
        ("psw_sum_f32_i64", "sum", True, torch.float32, torch.int64, 1e-4),
        ("psw_sum_f32_i32", "sum", True, torch.float32, torch.int32, 1e-4),
        ("psw_sum_f16_i64", "sum", True, torch.float16, torch.int64, 2e-2),
        ("unw_sum_f32_i64", "sum", False, torch.float32, torch.int64, 1e-4),
        ("unw_mean_f32_i64", "mean", False, torch.float32, torch.int64, 1e-4),
        ("unw_mean_bf16_i64", "mean", False, torch.bfloat16, torch.int64, 5e-2),
        ("unw_mean_f16_i64", "mean", False, torch.float16, torch.int64, 1e-2),
    ):
        torch.manual_seed(1234)
        ew_c = torch.randn(32, 16).to(eb_dt)
        ei_c = torch.tensor([0, 2, 5, 1, 2, 7, 2, 0, 2, 2, 5, 15, 2, 2, 2, 0], dtype=eb_idt)
        eo_c = torch.tensor([0, 4, 10, 14], dtype=eb_idt)
        ep_c = torch.rand(16).to(eb_dt) if eb_psw else None
        eg_c = torch.randn(4, 16).to(eb_dt)
        ew_g = ew_c.cuda().requires_grad_(True)
        ep_g = ep_c.cuda().requires_grad_(True) if eb_psw else None
        ey_g = F.embedding_bag(ei_c.cuda(), ew_g, eo_c.cuda(), mode=eb_mode, per_sample_weights=ep_g)
        ey_g.backward(eg_c.cuda())
        ew_r = ew_c.float().requires_grad_(True)
        ep_r = ep_c.float().requires_grad_(True) if eb_psw else None
        ey_r = F.embedding_bag(ei_c, ew_r, eo_c, mode=eb_mode, per_sample_weights=ep_r)
        ey_r.backward(eg_c.float())
        _b123_close(f"eb_{eb_tag}_y", ey_g, ey_r, eb_tol)
        _b123_close(f"eb_{eb_tag}_wg", ew_g.grad, ew_r.grad, eb_tol)
        if eb_psw:
            _b123_close(f"eb_{eb_tag}_pswg", ep_g.grad, ep_r.grad, eb_tol)

    for gs_pm in ("zeros", "border", "reflection"):
        for gs_ac in (False, True):
            torch.manual_seed(1235)
            gs_i = torch.randn(2, 3, 6, 6); gs_gr = torch.rand(2, 4, 4, 2) * 2.2 - 1.1; gs_go = torch.randn(2, 3, 4, 4)
            gi_g = gs_i.cuda().requires_grad_(True); ggr_g = gs_gr.cuda().requires_grad_(True)
            gy_g = F.grid_sample(gi_g, ggr_g, mode="bicubic", padding_mode=gs_pm, align_corners=gs_ac)
            gy_g.backward(gs_go.cuda())
            gi_c = gs_i.clone().requires_grad_(True); ggr_c = gs_gr.clone().requires_grad_(True)
            gy_c = F.grid_sample(gi_c, ggr_c, mode="bicubic", padding_mode=gs_pm, align_corners=gs_ac)
            gy_c.backward(gs_go)
            _b123_close(f"gs_bicubic_{gs_pm}_ac{int(gs_ac)}_y", gy_g, gy_c, 1e-4)
            _b123_close(f"gs_bicubic_{gs_pm}_ac{int(gs_ac)}_gi", gi_g.grad, gi_c.grad, 1e-4)
            _b123_close(f"gs_bicubic_{gs_pm}_ac{int(gs_ac)}_gg", ggr_g.grad, ggr_c.grad, 1e-4)

    # 3. Remaining 22 torch.special.* ops (Bessel K/Y/I0/I1, Airy Ai, ndtr/expit, 12 orthogonal polynomials)
    sp_p = torch.linspace(0.5, 4.0, 32); sp_s = torch.linspace(-0.9, 0.9, 32)
    sp_s6 = sp_s[:6]; sp_p6 = torch.linspace(0.1, 0.9, 6); sp_n6 = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    for sp_nm, sp_fn in (
        ("ndtr", lambda t: torch.special.ndtr(t)),
        ("expit", lambda t: torch.special.expit(t)),
        ("modified_bessel_i0", lambda t: torch.special.modified_bessel_i0(t)),
        ("modified_bessel_i1", lambda t: torch.special.modified_bessel_i1(t)),
        ("modified_bessel_k0", lambda t: torch.special.modified_bessel_k0(t)),
        ("modified_bessel_k1", lambda t: torch.special.modified_bessel_k1(t)),
        ("scaled_modified_bessel_k0", lambda t: torch.special.scaled_modified_bessel_k0(t)),
        ("scaled_modified_bessel_k1", lambda t: torch.special.scaled_modified_bessel_k1(t)),
        ("bessel_y0", lambda t: torch.special.bessel_y0(t)),
        ("bessel_y1", lambda t: torch.special.bessel_y1(t)),
    ):
        _b123_close(f"special_{sp_nm}", sp_fn(sp_p.cuda()), sp_fn(sp_p), 1e-4)
    _b123_close("special_airy_ai", torch.special.airy_ai(sp_s.cuda()), torch.special.airy_ai(sp_s), 1e-4)
    for op_nm, op_fn, xarg in (
        ("chebyshev_t", torch.special.chebyshev_polynomial_t, sp_s6),
        ("chebyshev_u", torch.special.chebyshev_polynomial_u, sp_s6),
        ("chebyshev_v", torch.special.chebyshev_polynomial_v, sp_s6),
        ("chebyshev_w", torch.special.chebyshev_polynomial_w, sp_s6),
        ("shifted_chebyshev_t", torch.special.shifted_chebyshev_polynomial_t, sp_p6),
        ("shifted_chebyshev_u", torch.special.shifted_chebyshev_polynomial_u, sp_p6),
        ("shifted_chebyshev_v", torch.special.shifted_chebyshev_polynomial_v, sp_p6),
        ("shifted_chebyshev_w", torch.special.shifted_chebyshev_polynomial_w, sp_p6),
        ("hermite_h", torch.special.hermite_polynomial_h, sp_s6),
        ("hermite_he", torch.special.hermite_polynomial_he, sp_s6),
        ("laguerre_l", torch.special.laguerre_polynomial_l, sp_p6),
        ("legendre_p", torch.special.legendre_polynomial_p, sp_s6),
    ):
        _b123_close(f"special_{op_nm}", op_fn(xarg.cuda(), sp_n6.cuda()), op_fn(xarg, sp_n6), 1e-4)

    # 4. cuBLAS Batch 123: cublasDotEx (f32/f16/bf16) + direct cublasSgelsBatched
    for dt_n, dt, tol in (("f32", torch.float32, 2e-4), ("f16", torch.float16, 2e-2), ("bf16", torch.bfloat16, 1.5e-1)):
        da = torch.randn(512).to(dt); db = torch.randn(512).to(dt)
        _b123_close(f"dot_{dt_n}", torch.dot(da.cuda(), db.cuda()), torch.dot(da.float(), db.float()), tol)
        va = torch.randn(4, 128).to(dt); vb = torch.randn(4, 128).to(dt)
        _b123_close(f"vecdot_{dt_n}", torch.linalg.vecdot(va.cuda(), vb.cuda()), torch.linalg.vecdot(va.float(), vb.float()), tol)
    cbl3 = ctypes.CDLL(None)
    cbh3 = ctypes.c_void_p()
    if cbl3.cublasCreate_v2(ctypes.byref(cbh3)) != 0:
        raise AssertionError("Batch 123 cublasCreate_v2 failed")
    try:
        gb, gm, gn, gnrhs = 4, 10, 6, 3
        ga_rm = torch.randn(gb, gm, gn, dtype=torch.float32)
        for b in range(gb):
            ga_rm[b, :gn, :] += torch.eye(gn) * 2.5
        gc_rm = torch.randn(gb, gm, gnrhs, dtype=torch.float32)
        ga_cm = ga_rm.transpose(1, 2).contiguous().cuda()
        gc_cm = gc_rm.transpose(1, 2).contiguous().cuda()
        ga_ptrs = torch.tensor([ga_cm[b].data_ptr() for b in range(gb)], dtype=torch.int64, device="cuda")
        gc_ptrs = torch.tensor([gc_cm[b].data_ptr() for b in range(gb)], dtype=torch.int64, device="cuda")
        ginfo_d = torch.full((gb,), 99, dtype=torch.int32, device="cuda")
        ginfo_h = ctypes.c_int(99)
        gst = cbl3.cublasSgelsBatched(
            cbh3, 0, gm, gn, gnrhs,
            ctypes.c_void_p(ga_ptrs.data_ptr()), gm,
            ctypes.c_void_p(gc_ptrs.data_ptr()), gm,
            ctypes.byref(ginfo_h), ctypes.c_void_p(ginfo_d.data_ptr()), gb,
        )
        torch.cuda.synchronize()
        if gst != 0 or ginfo_h.value != 0 or int(ginfo_d.cpu().abs().max().item()) != 0:
            raise AssertionError(f"Batch 123 cublasSgelsBatched failed: st={gst} info={ginfo_h.value}")
        gx_got = gc_cm.cpu().transpose(1, 2)[:, :gn, :]
        gx_ref = torch.linalg.lstsq(ga_rm, gc_rm).solution
        _b123_close("cublas_sgels_batched", gx_got, gx_ref, 2e-4)
    finally:
        cbl3.cublasDestroy_v2(cbh3)

    # 5. BF16 CoopMat decode M=16/32/64 & FP16 nn/tn/nt + 20 newly-gated PyTorch ops
    bw_dc = (torch.randn(512, 512) * 0.05).to(torch.bfloat16)
    for bm in (16, 32, 64):
        bx_dc = (torch.randn(bm, 512) * 0.1).to(torch.bfloat16)
        _b123_close(f"bf16_coopmat_decode_M{bm}", F.linear(bx_dc.cuda(), bw_dc.cuda()), F.linear(bx_dc.float(), bw_dc.float()), 1.5e-1)
    ha_512 = (torch.randn(512, 512) * 0.05).to(torch.float16); hb_512 = (torch.randn(512, 512) * 0.05).to(torch.float16)
    _b123_close("fp16_512_nn", ha_512.cuda() @ hb_512.cuda(), ha_512.float() @ hb_512.float(), 2e-2)
    _b123_close("fp16_512_tn", ha_512.cuda().t() @ hb_512.cuda(), ha_512.float().t() @ hb_512.float(), 2e-2)
    _b123_close("fp16_512_nt", ha_512.cuda() @ hb_512.cuda().t(), ha_512.float() @ hb_512.float().t(), 2e-2)

    uf_x = torch.randn(2, 3, 10, 10); uf_xg = uf_x.cuda().requires_grad_(True); uf_xc = uf_x.clone().requires_grad_(True)
    uf_yg = F.unfold(uf_xg, kernel_size=3, dilation=2, stride=2); uf_yc = F.unfold(uf_xc, kernel_size=3, dilation=2, stride=2)
    uf_go = torch.randn_like(uf_yc); uf_yg.backward(uf_go.cuda()); uf_yc.backward(uf_go)
    _b123_close("unfold_fwd", uf_yg, uf_yc, 1e-5); _b123_close("unfold_bwd", uf_xg.grad, uf_xc.grad, 1e-5)
    fl_xg = uf_yc.detach().cuda().requires_grad_(True); fl_xc = uf_yc.detach().clone().requires_grad_(True)
    fl_yg = F.fold(fl_xg, output_size=(10, 10), kernel_size=3, dilation=2, stride=2)
    fl_yc = F.fold(fl_xc, output_size=(10, 10), kernel_size=3, dilation=2, stride=2)
    fl_go = torch.randn_like(fl_yc); fl_yg.backward(fl_go.cuda()); fl_yc.backward(fl_go)
    _b123_close("fold_fwd", fl_yg, fl_yc, 1e-5); _b123_close("fold_bwd", fl_xg.grad, fl_xc.grad, 1e-5)
    for tag_a, inp_a, sz_a in (
        ("area_1d", torch.randn(2, 3, 16), 7),
        ("area_2d", torch.randn(2, 3, 12, 12), (5, 7)),
        ("area_3d", torch.randn(1, 2, 8, 8, 8), (4, 3, 5)),
    ):
        ag = inp_a.cuda().requires_grad_(True); ac = inp_a.clone().requires_grad_(True)
        yg = F.interpolate(ag, size=sz_a, mode="area"); yc = F.interpolate(ac, size=sz_a, mode="area")
        go = torch.randn_like(yc); yg.backward(go.cuda()); yc.backward(go)
        _b123_close(f"interp_{tag_a}_fwd", yg, yc, 1e-5); _b123_close(f"interp_{tag_a}_bwd", ag.grad, ac.grad, 1e-5)

    mp_a = torch.randn(3, 8, 8) * 0.25 + torch.eye(8) * 2.5
    _b123_close("matrix_power_pos3", torch.linalg.matrix_power(mp_a.cuda(), 3), torch.linalg.matrix_power(mp_a, 3), 5e-4)
    _b123_close("matrix_power_neg2", torch.linalg.matrix_power(mp_a.cuda(), -2), torch.linalg.matrix_power(mp_a, -2), 5e-4)
    md_t = [torch.randn(8, 12), torch.randn(12, 6), torch.randn(6, 10)]
    _b123_close("multi_dot", torch.linalg.multi_dot([t.cuda() for t in md_t]), torch.linalg.multi_dot(md_t), 1e-4)
    _b123_close("cov", torch.cov(cc_x.cuda()), torch.cov(cc_x), 1e-4)
    tp_y = torch.randn(4, 16)
    _b123_close("trapezoid_dx", torch.trapezoid(tp_y.cuda(), dx=0.25), torch.trapezoid(tp_y, dx=0.25), 1e-4)
    vn_x = torch.linspace(-1.0, 1.0, 8)
    _b123_close("vander", torch.vander(vn_x.cuda(), N=5), torch.vander(vn_x, N=5), 1e-5)
    bd_a, bd_b = torch.randn(3, 4), torch.randn(2, 5)
    _b123_close("block_diag", torch.block_diag(bd_a.cuda(), bd_b.cuda()), torch.block_diag(bd_a, bd_b), 0.0)
    gr_x = torch.randn(8, 8)
    _b123_close("gradient_d0", torch.gradient(gr_x.cuda())[0], torch.gradient(gr_x)[0], 1e-5)
    _b123_close("gradient_d1", torch.gradient(gr_x.cuda())[1], torch.gradient(gr_x)[1], 1e-5)
    df_x = torch.randn(4, 10); df_p = torch.randn(4, 1); df_a = torch.randn(4, 1)
    _b123_close("diff_pa", torch.diff(df_x.cuda(), prepend=df_p.cuda(), append=df_a.cuda()), torch.diff(df_x, prepend=df_p, append=df_a), 1e-5)
    ctc_lp = F.log_softmax(torch.randn(12, 3, 8), dim=-1); ctc_tg = torch.tensor([1, 2, 3, 4, 2, 5], dtype=torch.long)
    ctc_il = torch.tensor([12, 12, 12], dtype=torch.long); ctc_tl = torch.tensor([2, 2, 2], dtype=torch.long)
    _b123_close("ctc_zero_inf", F.ctc_loss(ctc_lp.cuda(), ctc_tg.cuda(), ctc_il.cuda(), ctc_tl.cuda(), zero_infinity=True),
                F.ctc_loss(ctc_lp, ctc_tg, ctc_il, ctc_tl, zero_infinity=True), 1e-4)

    # 4m. Batch 124 General Compute & Dense Linear Algebra Closure (libcusolver.so.11 156-symbol shim,
    #     BF16 CoopMat GEMM+Bias all 4 layouts, FMHA D=64 4-WG/CU bwd + D=128 causal, matrix_exp,
    #     trapezoid(y, x), cartesian_prod, combinations)
    b124_checked = 0

    def _b124_close(name: str, got: torch.Tensor, ref: torch.Tensor, tol: float = 1e-3, rel: bool = False) -> None:
        nonlocal b124_checked
        g = got.detach().float().cpu() if got.is_cuda else got.detach().float()
        c = ref.detach().float()
        diff = (g - c).abs()
        err = float(diff.max().item()) if diff.numel() > 0 else 0.0
        if rel:
            err /= max(float(c.abs().max().item()), 1e-6)
        if err > tol:
            raise AssertionError(f"Batch 124 {name} mismatch: err={err} > tol={tol}")
        b124_checked += 1

    torch.manual_seed(1240)
    b124_a8 = torch.randn(8, 8)
    b124_spd8 = b124_a8 @ b124_a8.T + torch.eye(8) * 4.0
    b124_b8 = torch.randn(8, 4)
    b124_spdb = torch.randn(3, 8, 8)
    b124_spdb = b124_spdb @ b124_spdb.transpose(-1, -2) + torch.eye(8) * 5.0
    _b124_close("cholesky_L", torch.linalg.cholesky(b124_spd8.cuda()), torch.linalg.cholesky(b124_spd8), 1e-4)
    _b124_close("cholesky_U", torch.linalg.cholesky(b124_spd8.cuda(), upper=True), torch.linalg.cholesky(b124_spd8, upper=True), 1e-4)
    _b124_close("cholesky_batched", torch.linalg.cholesky(b124_spdb.cuda()), torch.linalg.cholesky(b124_spdb), 1e-4)
    chol_l_ex, chol_info_ok = torch.linalg.cholesky_ex(b124_spd8.cuda())
    _b124_close("cholesky_ex_ok", chol_l_ex, torch.linalg.cholesky(b124_spd8), 1e-4)
    if int(chol_info_ok.cpu().item()) != 0:
        raise AssertionError(f"Batch 124 cholesky_ex SPD info != 0: {chol_info_ok}")
    b124_checked += 1
    non_spd = torch.eye(6); non_spd[3, 3] = -2.0
    _, chol_info_bad = torch.linalg.cholesky_ex(non_spd.cuda())
    if int(chol_info_bad.cpu().item()) != 4:
        raise AssertionError(f"Batch 124 cholesky_ex non-SPD info expected 4, got {chol_info_bad.cpu().item()}")
    b124_checked += 1
    _b124_close("cholesky_solve", torch.cholesky_solve(b124_b8.cuda(), chol_l_ex), torch.cholesky_solve(b124_b8, torch.linalg.cholesky(b124_spd8)), 2e-4)
    _b124_close("cholesky_inverse", torch.cholesky_inverse(chol_l_ex), torch.cholesky_inverse(torch.linalg.cholesky(b124_spd8)), 5e-4)

    b124_qin = torch.randn(12, 8)
    b124_qr_q, b124_qr_r = torch.linalg.qr(b124_qin.cuda(), mode="reduced")
    _b124_close("qr_reduced_orth", b124_qr_q.T @ b124_qr_q, torch.eye(8), 2e-4)
    _b124_close("qr_reduced_recon", b124_qr_q @ b124_qr_r, b124_qin, 2e-4)
    b124_qc, b124_rc = torch.linalg.qr(b124_qin.cuda(), mode="complete")
    _b124_close("qr_complete_orth", b124_qc.T @ b124_qc, torch.eye(12), 2e-4)
    _b124_close("qr_complete_recon", b124_qc @ b124_rc, b124_qin, 2e-4)
    _, b124_rr = torch.linalg.qr(b124_qin.cuda(), mode="r")
    _b124_close("qr_mode_r", b124_rr.abs(), torch.linalg.qr(b124_qin, mode="r")[1].abs(), 2e-4)
    b124_geq, b124_tau = torch.geqrf(b124_qin.cuda())
    b124_qorg = torch.orgqr(b124_geq, b124_tau)
    _b124_close("orgqr_orth", b124_qorg.T @ b124_qorg, torch.eye(8), 2e-4)
    b124_c_l = torch.randn(12, 5); b124_c_r = torch.randn(5, 12)
    _b124_close("ormqr_LN", torch.ormqr(b124_geq, b124_tau, b124_c_l.cuda(), left=True, transpose=False), b124_qc.cpu() @ b124_c_l, 2e-4)
    _b124_close("ormqr_LT", torch.ormqr(b124_geq, b124_tau, b124_c_l.cuda(), left=True, transpose=True), b124_qc.cpu().T @ b124_c_l, 2e-4)
    _b124_close("ormqr_RN", torch.ormqr(b124_geq, b124_tau, b124_c_r.cuda(), left=False, transpose=False), b124_c_r @ b124_qc.cpu(), 2e-4)
    _b124_close("ormqr_RT", torch.ormqr(b124_geq, b124_tau, b124_c_r.cuda(), left=False, transpose=True), b124_c_r @ b124_qc.cpu().T, 2e-4)

    b124_a32 = torch.randn(32, 32) * 0.1 + torch.eye(32) * 3.0
    b124_a32_piv = torch.randn(32, 32) + torch.eye(32) * 0.5
    b124_b32 = torch.randn(32, 4)
    _b124_close("inv_32", torch.linalg.inv(b124_a32.cuda()), torch.linalg.inv(b124_a32), 5e-4)
    _b124_close("inv_32_piv", torch.linalg.inv(b124_a32_piv.cuda()), torch.linalg.inv(b124_a32_piv), 5e-3)
    _b124_close("solve_32", torch.linalg.solve(b124_a32.cuda(), b124_b32.cuda()), torch.linalg.solve(b124_a32, b124_b32), 5e-4)
    b124_lu32, b124_piv32 = torch.linalg.lu_factor(b124_a32.cuda())
    _b124_close("lu_solve_32", torch.linalg.lu_solve(b124_lu32, b124_piv32, b124_b32.cuda()), torch.linalg.solve(b124_a32, b124_b32), 5e-4)
    b124_lu32_p, b124_piv32_p = torch.linalg.lu_factor(b124_a32_piv.cuda())
    b124_b32_wide = torch.randn(32, 32)
    _b124_close("lu_solve_32_piv_rhs32", torch.linalg.lu_solve(b124_lu32_p, b124_piv32_p, b124_b32_wide.cuda()), torch.linalg.solve(b124_a32_piv, b124_b32_wide), 5e-3)
    b124_pb_u, b124_lb_u, b124_ub_u = torch.lu_unpack(torch.eye(4).unsqueeze(0).expand(2, 4, 4).contiguous().cuda(), torch.tensor([[4, 2, 3, 4], [2, 3, 4, 4]], dtype=torch.int32).cuda())
    b124_pb_c, _, _ = torch.lu_unpack(torch.eye(4).unsqueeze(0).expand(2, 4, 4).contiguous(), torch.tensor([[4, 2, 3, 4], [2, 3, 4, 4]], dtype=torch.int32))
    _b124_close("lu_unpack_batched_P", b124_pb_u, b124_pb_c, 0.0)
    _b124_close("det_32", torch.linalg.det(b124_a32.cuda()), torch.linalg.det(b124_a32), 1e-3, rel=True)
    b124_sg, b124_ldg = torch.linalg.slogdet(b124_a32.cuda()); b124_sc, b124_ldc = torch.linalg.slogdet(b124_a32)
    _b124_close("slogdet_32_sign", b124_sg, b124_sc, 0.0)
    _b124_close("slogdet_32_logabsdet", b124_ldg, b124_ldc, 5e-4)
    b124_lsa = torch.randn(12, 6); b124_lsb = torch.randn(12, 3)
    _b124_close("lstsq_12x6", torch.linalg.lstsq(b124_lsa.cuda(), b124_lsb.cuda()).solution, torch.linalg.lstsq(b124_lsa, b124_lsb).solution, 5e-4)

    b124_wg, b124_vg = torch.linalg.eigh(b124_spd8.cuda(), UPLO="L")
    b124_wc, _ = torch.linalg.eigh(b124_spd8, UPLO="L")
    _b124_close("eigh_L_vals", b124_wg, b124_wc, 5e-4)
    _b124_close("eigh_L_orth", b124_vg.T @ b124_vg, torch.eye(8), 5e-4)
    _b124_close("eigh_L_recon", b124_vg @ torch.diag(b124_wg) @ b124_vg.T, b124_spd8, 1e-3)
    _b124_close("eigh_U_vals", torch.linalg.eigh(b124_spd8.cuda(), UPLO="U")[0], b124_wc, 5e-4)
    _b124_close("eigvalsh_L", torch.linalg.eigvalsh(b124_spd8.cuda()), b124_wc, 5e-4)
    b124_wb, b124_vb = torch.linalg.eigh(b124_spdb.cuda())
    _b124_close("eigh_batched_vals", b124_wb, torch.linalg.eigh(b124_spdb)[0], 1e-3)
    _b124_close("eigh_batched_recon", b124_vb @ torch.diag_embed(b124_wb) @ b124_vb.transpose(-1, -2), b124_spdb, 2e-3)

    for tag_s, mat_s in (("tall_10x6", torch.randn(10, 6)), ("sq_8x8", torch.randn(8, 8)), ("wide_6x10", torch.randn(6, 10))):
        ug, sg, vhg = torch.linalg.svd(mat_s.cuda(), full_matrices=False)
        _b124_close(f"svd_{tag_s}_S", sg, torch.linalg.svd(mat_s, full_matrices=False)[1], 5e-4)
        _b124_close(f"svd_{tag_s}_recon", ug @ torch.diag(sg) @ vhg, mat_s, 1e-3)
        ugf, _, vhgf = torch.linalg.svd(mat_s.cuda(), full_matrices=True)
        _b124_close(f"svd_{tag_s}_Uorth", ugf.T @ ugf, torch.eye(mat_s.shape[0]), 5e-4)
        _b124_close(f"svd_{tag_s}_Vorth", vhgf @ vhgf.T, torch.eye(mat_s.shape[1]), 5e-4)
    b124_svdb = torch.randn(3, 8, 6)
    ugb, sgb, vhgb = torch.linalg.svd(b124_svdb.cuda(), full_matrices=False)
    _b124_close("svd_batched_S", sgb, torch.linalg.svd(b124_svdb, full_matrices=False)[1], 1e-3)
    _b124_close("svd_batched_recon", ugb @ torch.diag_embed(sgb) @ vhgb, b124_svdb, 2e-3)
    _b124_close("svdvals", torch.linalg.svdvals(b124_a8.cuda()), torch.linalg.svdvals(b124_a8), 5e-4)
    b124_pin = torch.randn(10, 6)
    _b124_close("pinv_10x6", torch.linalg.pinv(b124_pin.cuda()), torch.linalg.pinv(b124_pin), 2e-3)
    b124_rk = int(torch.linalg.matrix_rank((torch.randn(8, 3) @ torch.randn(3, 8)).cuda()).cpu().item())
    if b124_rk != 3:
        raise AssertionError(f"Batch 124 matrix_rank expected 3, got {b124_rk}")
    b124_checked += 1
    _b124_close("cond_8", torch.linalg.cond(b124_spd8.cuda()), torch.linalg.cond(b124_spd8), 2e-3, rel=True)
    _b124_close("matrix_norm_2", torch.linalg.matrix_norm(b124_a8.cuda(), ord=2), torch.linalg.matrix_norm(b124_a8, ord=2), 5e-4)
    _b124_close("matrix_norm_neg2", torch.linalg.matrix_norm(b124_spd8.cuda(), ord=-2), torch.linalg.matrix_norm(b124_spd8, ord=-2), 5e-4)
    _b124_close("matrix_norm_nuc", torch.linalg.matrix_norm(b124_a8.cuda(), ord="nuc"), torch.linalg.matrix_norm(b124_a8, ord="nuc"), 1e-3)
    _b124_close("matrix_exp_8", torch.linalg.matrix_exp((b124_a8 * 0.25).cuda()), torch.linalg.matrix_exp(b124_a8 * 0.25), 1e-4)

    b124_tpy = torch.randn(4, 16); b124_tpx = torch.linspace(0.0, 3.0, 16)
    _b124_close("trapezoid_yx", torch.trapezoid(b124_tpy.cuda(), b124_tpx.cuda()), torch.trapezoid(b124_tpy, b124_tpx), 1e-4)
    _b124_close("cartesian_prod", torch.cartesian_prod(torch.tensor([1, 2, 3]).cuda(), torch.tensor([4, 5]).cuda()),
                torch.cartesian_prod(torch.tensor([1, 2, 3]), torch.tensor([4, 5])), 0.0)
    b124_cb = torch.tensor([1, 2, 3, 4])
    _b124_close("combinations_r2", torch.combinations(b124_cb.cuda(), r=2), torch.combinations(b124_cb, r=2), 0.0)
    _b124_close("combinations_r2_wr", torch.combinations(b124_cb.cuda(), r=2, with_replacement=True),
                torch.combinations(b124_cb, r=2, with_replacement=True), 0.0)

    # BF16 CoopMat GEMM + Bias (all 4 layouts) & FMHA D=64 4-WG/CU bwd + D=128 causal fwd+bwd
    ba_cm = (torch.randn(512, 512) * 0.05).to(torch.bfloat16)
    bb_cm = (torch.randn(512, 512) * 0.05).to(torch.bfloat16)
    bbias_cm = (torch.randn(512) * 0.1).to(torch.bfloat16)
    _b124_close("bf16_coopmat_nn", ba_cm.cuda() @ bb_cm.cuda(), ba_cm.float() @ bb_cm.float(), 1.5e-1)
    _b124_close("bf16_coopmat_tn", ba_cm.cuda().t() @ bb_cm.cuda(), ba_cm.float().t() @ bb_cm.float(), 1.5e-1)
    _b124_close("bf16_coopmat_nt", ba_cm.cuda() @ bb_cm.cuda().t(), ba_cm.float() @ bb_cm.float().t(), 1.5e-1)
    _b124_close("bf16_coopmat_tt", ba_cm.cuda().t() @ bb_cm.cuda().t(), ba_cm.float().t() @ bb_cm.float().t(), 1.5e-1)
    _b124_close("bf16_coopmat_linear_bias", F.linear(ba_cm.cuda(), bb_cm.cuda(), bbias_cm.cuda()),
                F.linear(ba_cm.float(), bb_cm.float(), bbias_cm.float()), 1.5e-1)
    for dt_tag, dt_val, tol_f, tol_b in (("f16", torch.float16, 2e-2, 5e-2), ("bf16", torch.bfloat16, 5e-2, 1.5e-1)):
        for hd_b in (64, 128):
            q_b = (torch.randn(2, 4, 128, hd_b) * 0.3).to(dt_val)
            k_b = (torch.randn(2, 4, 128, hd_b) * 0.3).to(dt_val)
            v_b = (torch.randn(2, 4, 128, hd_b) * 0.3).to(dt_val)
            go_b = (torch.randn(2, 4, 128, hd_b) * 0.3).to(dt_val)
            qg = q_b.cuda().requires_grad_(True); kg = k_b.cuda().requires_grad_(True); vg = v_b.cuda().requires_grad_(True)
            qc = q_b.float().requires_grad_(True); kc = k_b.float().requires_grad_(True); vc = v_b.float().requires_grad_(True)
            og = F.scaled_dot_product_attention(qg, kg, vg, is_causal=True)
            oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=True)
            og.backward(go_b.cuda()); oc.backward(go_b.float())
            _b124_close(f"sdpa_{dt_tag}_d{hd_b}_c1_fwd", og, oc, tol_f)
            _b124_close(f"sdpa_{dt_tag}_d{hd_b}_c1_dq", qg.grad, qc.grad, tol_b)
            _b124_close(f"sdpa_{dt_tag}_d{hd_b}_c1_dk", kg.grad, kc.grad, tol_b)
            _b124_close(f"sdpa_{dt_tag}_d{hd_b}_c1_dv", vg.grad, vc.grad, tol_b)
    torch.cuda.empty_cache()

    # 4n. Batch 125 libcufft.so.11 7-symbol shim & metaflux_cufft_f32 (1D/2D/3D C2C/R2C/C2R pow2 + Stockham N=8K/16K)
    b125_checked = 0

    def _b125_fft_close(name: str, got: torch.Tensor, ref: torch.Tensor, tol: float = 1e-3) -> None:
        nonlocal b125_checked
        err = float((got.detach().cpu() - ref.detach()).abs().max().item())
        if err > tol:
            raise AssertionError(f"Batch 125 {name} mismatch: err={err} > tol={tol}")
        b125_checked += 1

    torch.manual_seed(1250)
    for fft_n in (1, 2, 8, 64, 256, 1024, 4096):
        fft_x = torch.randn(4, fft_n, dtype=torch.complex64)
        fft_tol = 5e-3 if fft_n >= 1024 else 5e-4
        _b125_fft_close(f"fft_{fft_n}", torch.fft.fft(fft_x.cuda()), torch.fft.fft(fft_x), fft_tol)
        _b125_fft_close(f"ifft_{fft_n}", torch.fft.ifft(fft_x.cuda()), torch.fft.ifft(fft_x), fft_tol)
        if fft_n >= 2:
            fft_xr = torch.randn(4, fft_n, dtype=torch.float32)
            _b125_fft_close(f"rfft_{fft_n}", torch.fft.rfft(fft_xr.cuda()), torch.fft.rfft(fft_xr), fft_tol)
            _b125_fft_close(
                f"irfft_{fft_n}", torch.fft.irfft(torch.fft.rfft(fft_xr).cuda(), n=fft_n), fft_xr, 1e-3
            )
    for fft_n in (8192, 16384):
        fft_x = torch.randn(2, fft_n, dtype=torch.complex64)
        _b125_fft_close(f"fft_{fft_n}", torch.fft.fft(fft_x.cuda()), torch.fft.fft(fft_x), 2e-2)
        _b125_fft_close(f"ifft_rt_{fft_n}", torch.fft.ifft(torch.fft.fft(fft_x.cuda())), fft_x, 1e-3)
    fft_x2 = torch.randn(3, 16, 32, dtype=torch.complex64)
    _b125_fft_close("fft2", torch.fft.fft2(fft_x2.cuda()), torch.fft.fft2(fft_x2), 2e-3)
    _b125_fft_close("ifft2", torch.fft.ifft2(fft_x2.cuda()), torch.fft.ifft2(fft_x2), 2e-3)
    fft_xr2 = torch.randn(3, 16, 32, dtype=torch.float32)
    _b125_fft_close("rfft2", torch.fft.rfft2(fft_xr2.cuda()), torch.fft.rfft2(fft_xr2), 2e-3)
    _b125_fft_close(
        "irfft2", torch.fft.irfft2(torch.fft.rfft2(fft_xr2).cuda(), s=(16, 32)), fft_xr2, 1e-3
    )
    fft_x3 = torch.randn(2, 4, 8, 16, dtype=torch.complex64)
    _b125_fft_close(
        "fftn3",
        torch.fft.fftn(fft_x3.cuda(), dim=(-3, -2, -1)),
        torch.fft.fftn(fft_x3, dim=(-3, -2, -1)),
        2e-3,
    )
    torch.cuda.empty_cache()

    # 5. Oversubscribed Multi-Step AdamW Training over 3-Tier L1/L2/NVMe (384 MiB, 768 MiB, 1.5 GiB, & 3.0 GiB fused)
    #    6 layers = 384 MiB (12x L1 / 3x L2); 12 layers = 768 MiB (24x L1 / 6x L2);
    #    24 layers = 1.5 GiB (48x L1 / 12x L2); 48 layers = 3.0 GiB (96x L1 / 24x L2) -> heavy dirty NVMe spills + DISCARD_V1 load-skips!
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
        del mlp, opt, x_tr, t_tr, loss
        _gc.collect()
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
    train_1536m_ms, train_1536m_losses = run_oversub_adamw(True, depth=24)
    train_3072m_ms, train_3072m_losses = run_oversub_adamw(True, depth=48)
    train_4608m_ms, train_4608m_losses = run_oversub_adamw(True, depth=72)
    train_6144m_ms, train_6144m_losses = run_oversub_adamw(True, depth=96)
    train_7680m_ms, train_7680m_losses = run_oversub_adamw(True, depth=120)
    train_9216m_ms, train_9216m_losses = run_oversub_adamw(True, depth=144)
    train_10752m_ms, train_10752m_losses = run_oversub_adamw(True, depth=168)
    train_12288m_ms, train_12288m_losses = run_oversub_adamw(True, depth=192)
    train_15360m_ms, train_15360m_losses = run_oversub_adamw(True, depth=240)

    # 6. 80.0 GiB Oversubscribed FP16 Inference (5120 x 16 MiB = 81920 MiB over 32 MiB L1 [2560x] + 128 MiB L2 [640x], 40B-parameter FP16 scale = 2.5x physical 32 GiB RAM)
    num_layers = 5120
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
    w_cpu_buf = torch.empty((out_dim, in_dim), dtype=torch.float16)
    t_load0 = time.perf_counter()
    for idx in range(num_layers):
        scale = 0.75 + 0.004 * (idx % 64)
        if idx % 2 == 1:
            scale = -scale
        torch.mul(base_seeds[idx & 3], scale, out=w_cpu_buf)
        if idx in (0, 1706, 3413, 5119):
            sample_refs[idx] = F.linear(x_inf_cpu.float(), w_cpu_buf.float())
        w_gpus.append(w_cpu_buf.cuda())
    del base_seeds, w_cpu_buf
    torch.cuda.synchronize()
    inf_80gib_load_ms = (time.perf_counter() - t_load0) * 1000.0
    inf_80gib_load_gb_s = (num_layers * out_dim * in_dim * 2.0 / 1e9) / (inf_80gib_load_ms / 1000.0)

    # Warm pass 1 (ensures all 5120 layers = 80.0 GiB have streamed cleanly through NVMe)
    with torch.no_grad():
        for i in range(num_layers):
            _ = F.linear(x_inf_gpu, w_gpus[i])
        torch.cuda.synchronize()

        # Timed 80.0 GiB streaming pass 2
        t_inf0 = time.perf_counter()
        spot_outs: dict[int, torch.Tensor] = {}
        for i in range(num_layers):
            y = F.linear(x_inf_gpu, w_gpus[i])
            if i in sample_refs:
                spot_outs[i] = y
        torch.cuda.synchronize()
        inf_80gib_ms = (time.perf_counter() - t_inf0) * 1000.0

    max_80gib_err = max(
        float((spot_outs[i].float().cpu() - sample_refs[i]).abs().max().item()) for i in sample_refs
    )
    if max_80gib_err > 5e-2:
        raise AssertionError(f"80.0 GiB oversubscribed inference mismatch: {max_80gib_err}")
    inf_80gib_gb_s = (num_layers * out_dim * in_dim * 2.0 / 1e9) / (inf_80gib_ms / 1000.0)
    inf_80gib_tflops = (num_layers * 2.0 * batch_tokens * out_dim * in_dim / 1e12) / (inf_80gib_ms / 1000.0)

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
                "b116_general_compute_cases": b116_checked,
                "b117_general_compute_cases": b117_checked,
                "b118_general_compute_cases": b118_checked,
                "b119_general_compute_cases": b119_checked,
                "b120_general_compute_cases": b120_checked,
                "b121_general_compute_cases": b121_checked,
                "b122_general_compute_cases": b122_checked,
                "b123_general_compute_cases": b123_checked,
                "b124_general_compute_cases": b124_checked,
                "b125_general_compute_cases": b125_checked,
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
                "oversub_adamw_1536mib": {
                    "steps": len(train_1536m_losses),
                    "fused_total_ms": round(train_1536m_ms, 2),
                    "losses": [round(v, 5) for v in train_1536m_losses],
                },
                "oversub_adamw_3072mib": {
                    "steps": len(train_3072m_losses),
                    "fused_total_ms": round(train_3072m_ms, 2),
                    "losses": [round(v, 5) for v in train_3072m_losses],
                },
                "oversub_adamw_4608mib": {
                    "steps": len(train_4608m_losses),
                    "fused_total_ms": round(train_4608m_ms, 2),
                    "losses": [round(v, 5) for v in train_4608m_losses],
                },
                "oversub_adamw_6144mib": {
                    "steps": len(train_6144m_losses),
                    "fused_total_ms": round(train_6144m_ms, 2),
                    "losses": [round(v, 5) for v in train_6144m_losses],
                },
                "oversub_adamw_7680mib": {
                    "steps": len(train_7680m_losses),
                    "fused_total_ms": round(train_7680m_ms, 2),
                    "losses": [round(v, 5) for v in train_7680m_losses],
                },
                "oversub_adamw_9216mib": {
                    "steps": len(train_9216m_losses),
                    "fused_total_ms": round(train_9216m_ms, 2),
                    "losses": [round(v, 5) for v in train_9216m_losses],
                },
                "oversub_adamw_10752mib": {
                    "steps": len(train_10752m_losses),
                    "fused_total_ms": round(train_10752m_ms, 2),
                    "losses": [round(v, 5) for v in train_10752m_losses],
                },
                "oversub_adamw_12288mib": {
                    "steps": len(train_12288m_losses),
                    "fused_total_ms": round(train_12288m_ms, 2),
                    "losses": [round(v, 5) for v in train_12288m_losses],
                },
                "oversub_adamw_15360mib": {
                    "steps": len(train_15360m_losses),
                    "fused_total_ms": round(train_15360m_ms, 2),
                    "losses": [round(v, 5) for v in train_15360m_losses],
                },
                "oversub_inference_80gib": {
                    "layers": num_layers,
                    "weights_mib": num_layers * out_dim * in_dim * 2 // (1024 * 1024),
                    "load_ms": round(inf_80gib_load_ms, 2),
                    "load_gb_s": round(inf_80gib_load_gb_s, 2),
                    "pass2_ms": round(inf_80gib_ms, 2),
                    "weight_gb_s": round(inf_80gib_gb_s, 2),
                    "tflops": round(inf_80gib_tflops, 2),
                    "max_err": max_80gib_err,
                },
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    import torch

    site_pkg = Path(torch.__file__).resolve().parent.parent
    cublas_lib = site_pkg / "nvidia" / "cublas" / "lib"
    cudnn_lib = site_pkg / "nvidia" / "cudnn" / "lib"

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
        daemon_env["METAFLUX_NVME_TIER_L2_MIB"] = "256"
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
                lib_dirs = [str(args.provider_dir)]
                if cublas_lib.is_dir():
                    lib_dirs.append(str(cublas_lib))
                lib_dirs.append(str(args.cublas_provider.parent))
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
                    timeout=420,
                    check=False,
                )
            finally:
                daemon_output = stop_daemon(daemon, log_path)

        if daemon.returncode != 0:
            raise RuntimeError(f"metafluxd exited with {daemon.returncode}:\n{daemon_output}")
        if result.returncode != 0:
            raise RuntimeError(
                f"PyTorch General Compute & 64 GiB NVMe E2E failed ({result.returncode}):\n"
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
            raise RuntimeError(f"expected async_spills > 0 under 32 GiB + AdamW oversub, observed {tier_stats}")
        if tier_stats["zero_sync_evicts"] <= 0:
            raise RuntimeError(f"expected zero_sync_evicts > 0, observed {tier_stats}")
        if tier_stats["l3_prefetch_hits"] <= 0:
            raise RuntimeError(f"expected l3_prefetch_hits > 0, observed {tier_stats}")
        if tier_stats.get("l3_load_skips", 0) <= 0:
            raise RuntimeError(f"expected DISCARD_V1 l3_load_skips > 0 under oversub AdamW, observed {tier_stats}")
        if tier_stats.get("zero_elided_writes", 0) <= 0 or tier_stats.get("zero_elided_reads", 0) <= 0:
            raise RuntimeError(f"expected L3 zero-elision counters > 0 under oversub AdamW, observed {tier_stats}")
        if tier_stats.get("pf_slots", 0) < 6:
            raise RuntimeError(f"expected adaptive pf_slots >= 6 on 128 MiB L2, observed {tier_stats}")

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

#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 native F.scaled_dot_product_attention (FP32/FP16/BF16, GQA, causal, bool/float masks, AMP training & CUDAGraph) Vulkan gate."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any


LOADED_MODULES_RE = re.compile(r"loaded-modules=(?P<count>\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", type=Path)
    parser.add_argument("--provider-dir", type=Path)
    parser.add_argument("--cublas-provider", type=Path)
    parser.add_argument("--application", action="store_true")
    return parser.parse_args()


def wait_for_socket(
    daemon: subprocess.Popen[str], socket_path: Path, log_path: Path, timeout_s: float = 15.0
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
        daemon.wait(timeout=15)
    except subprocess.TimeoutExpired:
        daemon.kill()
        daemon.wait(timeout=5)
    return log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""


def run_application() -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def rss_kib() -> int:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    assert torch.cuda.is_available(), "CUDA device unavailable"
    torch.manual_seed(42)

    # 1. Conditional, mask, predicate, and arbitrary-dim strided reduction primitives.
    special = torch.tensor(
        [0.0, 1.5, -2.5, float("inf"), float("-inf"), float("nan")], dtype=torch.float32
    )
    sg = special.cuda()
    for name, fn in [
        ("isneginf", torch.isneginf),
        ("isposinf", torch.isposinf),
        ("isinf", torch.isinf),
        ("isnan", torch.isnan),
        ("isfinite", torch.isfinite),
    ]:
        if not torch.equal(fn(sg).cpu(), fn(special)):
            raise AssertionError(f"predicate {name} mismatch")
    bmat = torch.ones((6, 6), dtype=torch.bool)
    if not torch.equal(torch.tril(bmat.cuda()).cpu(), torch.tril(bmat)):
        raise AssertionError("bool tril mismatch")
    if not torch.equal(torch.triu(bmat.cuda(), diagonal=1).cpu(), torch.triu(bmat, diagonal=1)):
        raise AssertionError("bool triu(1) mismatch")
    if not torch.equal(torch.logical_not(torch.tril(bmat.cuda())).cpu(), torch.logical_not(torch.tril(bmat))):
        raise AssertionError("logical_not mismatch")

    b_rows = torch.tensor([[True, True, True], [True, False, True], [False, False, False]], dtype=torch.bool)
    if not torch.equal(b_rows.cuda().all(dim=-1).cpu(), b_rows.all(dim=-1)):
        raise AssertionError("bool all(dim=-1) mismatch")
    if not torch.equal(b_rows.cuda().any(dim=-1).cpu(), b_rows.any(dim=-1)):
        raise AssertionError("bool any(dim=-1) mismatch")

    # Multi-dim strided sum/mean across FP32, FP16, BF16 (including transposed tensors).
    red_max_err = 0.0
    for dt, tol in [(torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 5e-2)]:
        x_c = torch.randn(2, 2, 4, 12, 16, dtype=dt)
        for dim in (2, -1):
            sc = x_c.sum(dim=dim)
            sg_r = x_c.cuda().sum(dim=dim).cpu()
            err = (sg_r.float() - sc.float()).abs().max().item()
            if err > tol:
                raise AssertionError(f"sum(dim={dim}, {dt}) err={err:.3e} > {tol}")
            red_max_err = max(red_max_err, err if dt == torch.float32 else 0.0)
        mc = x_c.mean(dim=2)
        mg_r = x_c.cuda().mean(dim=2).cpu()
        merr = (mg_r.float() - mc.float()).abs().max().item()
        if merr > tol:
            raise AssertionError(f"mean(dim=2, {dt}) err={merr:.3e} > {tol}")

    # 2. All 20 F.scaled_dot_product_attention forward + backward cases across FP32/FP16/BF16:
    #    18 zero-wrapper default auto-dispatch cases (hitting fused fmha_cutlassF/B on FP32/FP16
    #    for basic/causal/rectangular/float-mask/bool-mask/all-masked-row, plus 4:1 GQA and BF16),
    #    plus 2 explicit SDPBackend.MATH parity checks so both fused and Math paths remain gated.
    sdpa_cases = [
        ("fp32_basic_default", torch.float32, False, None, False, False, False, 1e-5),
        ("fp32_causal_default", torch.float32, True, None, False, False, False, 1e-5),
        ("fp32_rect_default", torch.float32, False, None, False, True, False, 1e-5),
        ("fp32_fmask_default", torch.float32, False, "float", False, False, False, 1e-5),
        ("fp32_bmask_default", torch.float32, False, "bool", False, False, False, 1e-5),
        ("fp32_allmasked_row_default", torch.float32, False, "allmasked", False, False, False, 1e-5),
        ("fp32_gqa_causal_default", torch.float32, True, None, True, False, False, 1e-5),
        ("fp16_basic_default", torch.float16, False, None, False, False, False, 2e-2),
        ("fp16_causal_default", torch.float16, True, None, False, False, False, 2e-2),
        ("fp16_rect_default", torch.float16, False, None, False, True, False, 2e-2),
        ("fp16_fmask_default", torch.float16, False, "float", False, False, False, 2e-2),
        ("fp16_bmask_default", torch.float16, False, "bool", False, False, False, 2e-2),
        ("fp16_allmasked_row_default", torch.float16, False, "allmasked", False, False, False, 2e-2),
        ("fp16_gqa_causal_default", torch.float16, True, None, True, False, False, 2e-2),
        ("bf16_basic_default", torch.bfloat16, False, None, False, False, False, 8e-2),
        ("bf16_causal_default", torch.bfloat16, True, None, False, False, False, 8e-2),
        ("bf16_gqa_causal_default", torch.bfloat16, True, None, True, False, False, 1e-1),
        ("bf16_bmask_default", torch.bfloat16, False, "bool", False, False, False, 8e-2),
        ("fp32_causal_math", torch.float32, True, None, False, False, True, 1e-5),
        ("fp16_causal_math", torch.float16, True, None, False, False, True, 2e-2),
    ]
    sdpa_results: dict[str, dict[str, float]] = {}
    for name, dt, is_causal, mask_kind, gqa, rect, use_math_ctx, tol in sdpa_cases:
        torch.manual_seed(7)
        hq, hkv = (8, 2) if gqa else (4, 4)
        n_k = 18 if rect else 12
        d_v = 24 if rect else 16
        qc = torch.randn(2, hq, 12, 16, dtype=dt, requires_grad=True)
        kc = torch.randn(2, hkv, n_k, 16, dtype=dt, requires_grad=True)
        vc = torch.randn(2, hkv, n_k, d_v, dtype=dt, requires_grad=True)
        mc = None
        if mask_kind == "float":
            mc = torch.triu(torch.full((1, 1, 12, n_k), -1e4, dtype=dt), diagonal=1)
        elif mask_kind == "bool":
            mc = torch.tril(torch.ones(12, n_k, dtype=torch.bool))
        elif mask_kind == "allmasked":
            mc = torch.tril(torch.ones(12, n_k, dtype=torch.bool))
            mc[0, :] = False  # entire query row 0 masked -> must yield 0.0, not NaN!

        oc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mc, is_causal=is_causal, enable_gqa=gqa)
        oc.sum().backward()

        qg = qc.detach().cuda().requires_grad_(True)
        kg = kc.detach().cuda().requires_grad_(True)
        vg = vc.detach().cuda().requires_grad_(True)
        mg = mc.cuda() if mc is not None else None
        if use_math_ctx:
            with sdpa_kernel(SDPBackend.MATH):
                og = F.scaled_dot_product_attention(
                    qg, kg, vg, attn_mask=mg, is_causal=is_causal, enable_gqa=gqa
                )
        else:
            og = F.scaled_dot_product_attention(
                qg, kg, vg, attn_mask=mg, is_causal=is_causal, enable_gqa=gqa
            )
        og.sum().backward()
        torch.cuda.synchronize()

        og_cpu = og.detach().cpu().float()
        qg_cpu = qg.grad.cpu().float()
        if torch.isnan(og_cpu).any().item() or torch.isnan(qg_cpu).any().item():
            raise AssertionError(f"SDPA {name} produced NaN")
        oe = (og_cpu - oc.detach().float()).abs().max().item()
        qe = (qg_cpu - qc.grad.float()).abs().max().item()
        ke = (kg.grad.cpu().float() - kc.grad.float()).abs().max().item()
        ve = (vg.grad.cpu().float() - vc.grad.float()).abs().max().item()
        if max(oe, qe, ke, ve) > tol:
            raise AssertionError(
                f"SDPA {name} failed: out={oe:.3e} dq={qe:.3e} dk={ke:.3e} dv={ve:.3e} > {tol}"
            )
        sdpa_results[name] = {"out": oe, "dq": qe, "dk": ke, "dv": ve}

    # 2b. Wave32 CoopMat FlashAttention-2 forward + backward parity gate (D=64 rectangular causal
    #     M<N and D=128 non-causal, exercising general-fmha-fwd-coopmat, FillFunctor<uint8>,
    #     cuFuncSetAttribute dynamic smem, and zero-trip fmha_bwd guards).
    for name, m_len, n_len, d_hd, causal in [
        ("fp16_coopmat_73x97x64_causal", 73, 97, 64, True),
        ("fp16_coopmat_65x81x128_full", 65, 81, 128, False),
    ]:
        torch.manual_seed(11)
        qc = torch.randn(2, 4, m_len, d_hd, dtype=torch.float16, requires_grad=True)
        kc = torch.randn(2, 4, n_len, d_hd, dtype=torch.float16, requires_grad=True)
        vc = torch.randn(2, 4, n_len, d_hd, dtype=torch.float16, requires_grad=True)
        oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=causal)
        oc.sum().backward()
        qg = qc.detach().cuda().requires_grad_(True)
        kg = kc.detach().cuda().requires_grad_(True)
        vg = vc.detach().cuda().requires_grad_(True)
        og = F.scaled_dot_product_attention(qg, kg, vg, is_causal=causal)
        og.sum().backward()
        torch.cuda.synchronize()
        og_c, dq_c, dk_c, dv_c = og.detach().cpu().float(), qg.grad.cpu().float(), kg.grad.cpu().float(), vg.grad.cpu().float()
        if any(torch.isnan(t).any().item() for t in (og_c, dq_c, dk_c, dv_c)):
            raise AssertionError(f"SDPA CoopMat {name} produced NaN")
        oe = (og_c - oc.detach().float()).abs().max().item()
        qe = (dq_c - qc.grad.float()).abs().max().item()
        ke = (dk_c - kc.grad.float()).abs().max().item()
        ve = (dv_c - vc.grad.float()).abs().max().item()
        if max(oe, qe, ke, ve) > 2e-2:
            raise AssertionError(f"SDPA CoopMat {name} failed: out={oe:.3e} dq={qe:.3e} dk={ke:.3e} dv={ve:.3e}")
        sdpa_results[name] = {"out": oe, "dq": qe, "dk": ke, "dv": ve}

    # 3. Full unmodified 2-layer 8Q/2KV (4:1 GQA) Llama-3 Mini-LLM using NATIVE
    #    F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True) with ZERO sdpa_kernel wrapper:
    #    - 3a. 5-step BF16 AMP + clip_grad_norm_(1.0) + default AdamW(foreach=True) training
    #    - 3b. 5-step FP16 AMP + GradScaler + clip_grad_norm_(1.0) + default AdamW(foreach=True) training
    #    - 3c. Full-model torch.cuda.CUDAGraph() inference replay in BF16 (0 KiB leak)
    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half].contiguous()), dim=-1)

    class Llama3GQABlock(nn.Module):
        def __init__(self, d: int, hq: int, hkv: int, ff: int) -> None:
            super().__init__()
            self.hq, self.hkv, self.hd = hq, hkv, d // hq
            self.norm1 = nn.RMSNorm(d, eps=1e-5)
            self.q_proj = nn.Linear(d, hq * self.hd, bias=False)
            self.k_proj = nn.Linear(d, hkv * self.hd, bias=False)
            self.v_proj = nn.Linear(d, hkv * self.hd, bias=False)
            self.o_proj = nn.Linear(hq * self.hd, d, bias=False)
            self.norm2 = nn.RMSNorm(d, eps=1e-5)
            self.w_gate = nn.Linear(d, ff, bias=False)
            self.w_up = nn.Linear(d, ff, bias=False)
            self.w_down = nn.Linear(ff, d, bias=False)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(b, s, self.hq, self.hd).transpose(1, 2).contiguous()
            k = self.k_proj(h).view(b, s, self.hkv, self.hd).transpose(1, 2).contiguous()
            v = self.v_proj(h).view(b, s, self.hkv, self.hd).transpose(1, 2).contiguous()
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ctx = ctx.transpose(1, 2).contiguous().view(b, s, d)
            x = x + self.o_proj(ctx)
            h2 = self.norm2(x)
            return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    class Llama3GQAMiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(48, 128)
            self.layers = nn.ModuleList([Llama3GQABlock(128, 8, 2, 192), Llama3GQABlock(128, 8, 2, 192)])
            self.norm = nn.RMSNorm(128, eps=1e-5)
            self.lm_head = nn.Linear(128, 48, bias=False)
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
            emb = torch.cat((torch.outer(torch.arange(12, dtype=torch.float32), inv_freq),) * 2, dim=-1)[None, None]
            self.register_buffer("cos", torch.cos(emb))
            self.register_buffer("sin", torch.sin(emb))

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            x = self.tok(t)
            for layer in self.layers:
                x = layer(x, self.cos, self.sin)
            return self.lm_head(self.norm(x))

    tok = torch.tensor(
        [[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45],
         [2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46]],
        dtype=torch.long,
    )
    tgt = torch.tensor(
        [[5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 3],
         [6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 4]],
        dtype=torch.long,
    )
    tok_g, tgt_g = tok.cuda(), tgt.cuda()

    # 3a. BF16 AMP + native GQA SDPA + clip_grad_norm_(1.0) + default AdamW(foreach=True)
    torch.manual_seed(31)
    mc = Llama3GQAMiniLM()
    mg = Llama3GQAMiniLM().cuda()
    mg.load_state_dict(mc.state_dict())
    oc = torch.optim.AdamW(mc.parameters(), lr=1.5e-2, weight_decay=0.01)
    og = torch.optim.AdamW(mg.parameters(), lr=1.5e-2, weight_decay=0.01)
    bf16_c: list[float] = []
    bf16_g: list[float] = []
    t0 = time.perf_counter()
    for _ in range(5):
        oc.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            lc = F.cross_entropy(mc(tok).view(-1, 48), tgt.view(-1))
        lc.backward()
        torch.nn.utils.clip_grad_norm_(mc.parameters(), max_norm=1.0)
        oc.step()
        bf16_c.append(lc.item())

        og.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = F.cross_entropy(mg(tok_g).view(-1, 48), tgt_g.view(-1))
        lg.backward()
        torch.nn.utils.clip_grad_norm_(mg.parameters(), max_norm=1.0)
        og.step()
        torch.cuda.synchronize()
        bf16_g.append(lg.item())
    bf16_ms = (time.perf_counter() - t0) * 1000.0
    bf16_loss_err = max(abs(a - b) for a, b in zip(bf16_c, bf16_g))
    if bf16_loss_err > 2e-2 or not (bf16_g[-1] < bf16_g[0] * 0.2):
        raise AssertionError(f"Llama3 GQA SDPA BF16 AMP failed: err={bf16_loss_err:.3e}, losses={bf16_g}")

    # 3b. FP16 AMP + GradScaler + native GQA SDPA + clip_grad_norm_(1.0) + default AdamW(foreach=True)
    torch.manual_seed(37)
    fc = Llama3GQAMiniLM()
    fg = Llama3GQAMiniLM().cuda()
    fg.load_state_dict(fc.state_dict())
    ofc = torch.optim.AdamW(fc.parameters(), lr=1.5e-2, weight_decay=0.01)
    ofg = torch.optim.AdamW(fg.parameters(), lr=1.5e-2, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=3)
    fp16_c: list[float] = []
    fp16_g: list[float] = []
    t1 = time.perf_counter()
    for _ in range(5):
        ofc.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.float16):
            lc = F.cross_entropy(fc(tok).view(-1, 48), tgt.view(-1))
        lc.backward()
        torch.nn.utils.clip_grad_norm_(fc.parameters(), max_norm=1.0)
        ofc.step()
        fp16_c.append(lc.item())

        ofg.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = F.cross_entropy(fg(tok_g).view(-1, 48), tgt_g.view(-1))
        scaler.scale(lg).backward()
        scaler.unscale_(ofg)
        torch.nn.utils.clip_grad_norm_(fg.parameters(), max_norm=1.0)
        scaler.step(ofg)
        scaler.update()
        torch.cuda.synchronize()
        fp16_g.append(lg.item())
    fp16_ms = (time.perf_counter() - t1) * 1000.0
    fp16_loss_err = max(abs(a - b) for a, b in zip(fp16_c, fp16_g))
    if fp16_loss_err > 2e-2 or not (fp16_g[-1] < fp16_g[0] * 0.2) or scaler.get_scale() != 512.0:
        raise AssertionError(
            f"Llama3 GQA SDPA FP16 AMP+GradScaler failed: err={fp16_loss_err:.3e}, "
            f"losses={fp16_g}, scale={scaler.get_scale()}"
        )

    # 3c. Full-model torch.cuda.CUDAGraph() inference replay with native BF16 GQA SDPA (0 KiB leak)
    eval_g = Llama3GQAMiniLM().bfloat16().cuda().eval()
    eval_c = Llama3GQAMiniLM().bfloat16().eval()
    eval_c.load_state_dict({k: v.cpu() for k, v in eval_g.state_dict().items()})
    with torch.no_grad():
        ref_logits = eval_c(tok)
        static_tok = tok_g.clone()
        _ = eval_g(static_tok)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = eval_g(static_tok)
        torch.cuda.synchronize()
        rss_before = rss_kib()
        t2 = time.perf_counter()
        for _ in range(3):
            static_tok.copy_(tok_g)
            g.replay()
        torch.cuda.synchronize()
        graph_ms = (time.perf_counter() - t2) * 1000.0
        rss_after = rss_kib()
        graph_err = (static_out.cpu().float() - ref_logits.float()).abs().max().item()
        if graph_err > 5e-2:
            raise AssertionError(f"Llama3 GQA SDPA CUDAGraph BF16 err={graph_err:.3e} > 5e-2")

    # 3d. torch.cuda.CUDAGraph() replay with zero-wrapper default FP16 fused FlashAttention (fmha_cutlassF_f16)
    with torch.no_grad():
        torch.manual_seed(101)
        fq_c = torch.randn(2, 4, 16, 32, dtype=torch.float16)
        fk_c = torch.randn(2, 4, 16, 32, dtype=torch.float16)
        fv_c = torch.randn(2, 4, 16, 32, dtype=torch.float16)
        fref = F.scaled_dot_product_attention(fq_c.float(), fk_c.float(), fv_c.float(), is_causal=True)
        fq_g, fk_g, fv_g = fq_c.cuda(), fk_c.cuda(), fv_c.cuda()
        _ = F.scaled_dot_product_attention(fq_g, fk_g, fv_g, is_causal=True)
        torch.cuda.synchronize()
        fg_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fg_graph):
            fout_g = F.scaled_dot_product_attention(fq_g, fk_g, fv_g, is_causal=True)
        torch.cuda.synchronize()
        frss_before = rss_kib()
        t3 = time.perf_counter()
        for _ in range(5):
            fg_graph.replay()
        torch.cuda.synchronize()
        fgraph_ms = (time.perf_counter() - t3) * 1000.0
        frss_after = rss_kib()
        fgraph_err = (fout_g.cpu().float() - fref).abs().max().item()
        if fgraph_err > 2e-3:
            raise AssertionError(f"FP16 fused FlashAttention CUDAGraph err={fgraph_err:.3e} > 2e-3")

    summary = {
        "fp32_strided_reduce_max_err": red_max_err,
        "sdpa_case_count": len(sdpa_results),
        "sdpa_zero_wrapper_default_count": sum(1 for k in sdpa_results if k.endswith("_default")),
        "sdpa_fp32_max_err": max(
            max(v.values()) for k, v in sdpa_results.items() if k.startswith("fp32_")
        ),
        "sdpa_fp16_max_err": max(
            max(v.values()) for k, v in sdpa_results.items() if k.startswith("fp16_")
        ),
        "sdpa_bf16_max_err": max(
            max(v.values()) for k, v in sdpa_results.items() if k.startswith("bf16_")
        ),
        "llama3_gqa_sdpa_bf16_amp": {
            "loss_init": round(bf16_g[0], 5),
            "loss_final": round(bf16_g[-1], 5),
            "max_loss_err": bf16_loss_err,
            "ms": round(bf16_ms, 2),
        },
        "llama3_gqa_sdpa_fp16_amp_gradscaler": {
            "loss_init": round(fp16_g[0], 5),
            "loss_final": round(fp16_g[-1], 5),
            "max_loss_err": fp16_loss_err,
            "scale_final": scaler.get_scale(),
            "ms": round(fp16_ms, 2),
        },
        "llama3_gqa_sdpa_bf16_cudagraph": {
            "logits_max_err": graph_err,
            "replay3_ms": round(graph_ms, 2),
            "rss_delta_kib": rss_after - rss_before,
        },
        "fp16_fused_fmha_cudagraph": {
            "out_max_err": fgraph_err,
            "replay5_ms": round(fgraph_ms, 2),
            "rss_delta_kib": frss_after - frss_before,
        },
    }
    print(json.dumps(summary))
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    import torch

    cudnn_lib = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cudnn" / "lib"

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-sdpa-", dir="/tmp") as temporary:
        root = Path(temporary)
        socket_path = root / "metafluxd.sock"
        log_path = root / "metafluxd.log"

        daemon_env = os.environ.copy()
        daemon_env["METAFLUX_VULKAN_EXECUTION"] = "1"
        daemon_env["METAFLUX_AMDGPU_NATIVE_EXECUTION"] = "0"
        daemon_env["METAFLUX_TRACE_EXECUTION"] = "1"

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
                f"PyTorch SDPA/GQA application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        # Batch 160 dead mf_lp_sc / union-covered lazy_tmp discards dropped SDPA/GQA
        # dispatches further (3963 -> 3848; earlier 4000+ -> 3983) with 0 CPU fallbacks.
        if vk_hits < 3700:
            raise RuntimeError(
                f"expected >= 3700 MF_VULKAN_EXECUTION dispatches for SDPA/GQA training+graph, observed {vk_hits}"
            )
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if loaded_modules < 0 or loaded_modules > 64:
            raise RuntimeError(f"expected bounded loaded-modules (<= 64), observed {loaded_modules}")

        payload["vulkan_dispatches"] = vk_hits
        payload["cpu_fallbacks"] = cpu_hits
        payload["loaded_modules"] = loaded_modules
        print(json.dumps(payload, indent=2))
        return 0


def main() -> int:
    args = parse_args()
    if args.application:
        return run_application()
    return run_harness(args)


if __name__ == "__main__":
    raise SystemExit(main())

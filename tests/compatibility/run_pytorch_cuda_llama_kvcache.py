#!/usr/bin/env python3
"""Live stock PyTorch Llama-style RoPE + Dynamic/Static KV-Cache (FP32 + FP16 + BF16) Vulkan gate."""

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

    def rss_kib() -> int:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    assert torch.cuda.is_available(), "CUDA device unavailable"
    torch.manual_seed(11)

    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half].contiguous()), dim=-1)

    def apply_rope(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)
        return q_rot, k_rot

    # 1. Mixed-precision verification of all 30 RoPE, GQA, tiled-GEMM edge & KV-Cache primitives across FP32, FP16, BF16.
    prim_errs: dict[str, float] = {}
    with torch.no_grad():
        for tag, dt, tol in [
            ("f32", torch.float32, 1e-5),
            ("f16", torch.float16, 1e-3),
            ("bf16", torch.bfloat16, 1e-2),
        ]:
            x = torch.randn(1, 4, 8, 16, dtype=dt)
            xg = x.cuda()
            k1 = torch.randn(1, 4, 8, 16, dtype=dt)
            k2 = torch.randn(1, 4, 1, 16, dtype=dt)
            freqs = torch.randn(1, 1, 8, 16, dtype=dt)
            fg = freqs.cuda()
            gqa_k = torch.randn(1, 2, 8, 16, dtype=dt)
            gqa_kg = gqa_k.cuda()
            a_edge = torch.randn(37, 53, dtype=dt)
            w_edge = torch.randn(41, 53, dtype=dt)
            b_edge = torch.randn(41, dtype=dt)

            checks = [
                (f"neg_{tag}", torch.neg(x), torch.neg(xg)),
                (f"cos_{tag}", torch.cos(x), torch.cos(xg)),
                (f"sin_{tag}", torch.sin(x), torch.sin(xg)),
                (
                    f"kv_cat_dim2_{tag}",
                    torch.cat([k1, k2], dim=2),
                    torch.cat([k1.cuda(), k2.cuda()], dim=2),
                ),
                (f"rotate_half_{tag}", rotate_half(x), rotate_half(xg)),
                (
                    f"gqa_expand_{tag}",
                    gqa_k[:, :, None, :, :].expand(1, 2, 4, 8, 16).reshape(1, 8, 8, 16),
                    gqa_kg[:, :, None, :, :].expand(1, 2, 4, 8, 16).reshape(1, 8, 8, 16),
                ),
                (
                    f"gqa_repeat_interleave_{tag}",
                    gqa_k.repeat_interleave(4, dim=1),
                    gqa_kg.repeat_interleave(4, dim=1),
                ),
                (
                    f"tiled_gemm_edge_bias_{tag}",
                    F.linear(a_edge, w_edge, b_edge),
                    F.linear(a_edge.cuda(), w_edge.cuda(), b_edge.cuda()),
                ),
            ]
            cache_c = torch.zeros(1, 4, 16, 16, dtype=dt)
            cache_g = torch.zeros(1, 4, 16, 16, dtype=dt, device="cuda")
            cache_c[:, :, 8:9, :].copy_(k2)
            cache_g[:, :, 8:9, :].copy_(k2.cuda())
            checks.append((f"kv_slice_copy_{tag}", cache_c, cache_g))

            cos_c, sin_c = torch.cos(freqs), torch.sin(freqs)
            cos_g, sin_g = torch.cos(fg), torch.sin(fg)
            checks.append(
                (
                    f"full_rope_{tag}",
                    (x * cos_c) + (rotate_half(x) * sin_c),
                    (xg * cos_g) + (rotate_half(xg) * sin_g),
                )
            )

            for cname, ref, got in checks:
                assert got.dtype == ref.dtype, f"{cname} dtype mismatch: {got.dtype} != {ref.dtype}"
                err = (ref.float() - got.cpu().float()).abs().max().item()
                prim_errs[cname] = err
                assert err <= tol, f"{cname} max_err={err:.3e} > {tol:.3e}"

    def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        if n_rep == 1:
            return x
        bsz, n_kv, slen, hdim = x.shape
        return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, hdim).reshape(bsz, n_kv * n_rep, slen, hdim)

    class LlamaBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.n_rep = n_heads // n_kv_heads
            self.head_dim = d_model // n_heads
            self.norm1 = nn.RMSNorm(d_model)
            self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.norm2 = nn.RMSNorm(d_model)
            self.w_gate = nn.Linear(d_model, d_ff, bias=False)
            self.w_up = nn.Linear(d_model, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d_model, bias=False)

        def forward_dynamic(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            mask: torch.Tensor | None,
            past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            bsz, seq, d_model = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
            k = self.k_proj(h).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2).contiguous()
            v = self.v_proj(h).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2).contiguous()
            q, k = apply_rope(q, k, cos, sin)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            k_full = repeat_kv(k, self.n_rep)
            v_full = repeat_kv(v, self.n_rep)
            scores = torch.matmul(q, k_full.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if mask is not None:
                scores = scores + mask
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_full).transpose(1, 2).contiguous().view(bsz, seq, d_model)
            x = x + self.o_proj(out)
            h2 = self.norm2(x)
            x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
            return x, (k, v)

        def forward_static_step(
            self,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            pos: int,
        ) -> torch.Tensor:
            bsz, seq, d_model = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
            k = self.k_proj(h).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2).contiguous()
            v = self.v_proj(h).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2).contiguous()
            q, k = apply_rope(q, k, cos, sin)
            k_cache[:, :, pos : pos + seq, :].copy_(k)
            v_cache[:, :, pos : pos + seq, :].copy_(v)
            k_active = repeat_kv(k_cache[:, :, : pos + seq, :].contiguous(), self.n_rep)
            v_active = repeat_kv(v_cache[:, :, : pos + seq, :].contiguous(), self.n_rep)
            scores = torch.matmul(q, k_active.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_active).transpose(1, 2).contiguous().view(bsz, seq, d_model)
            x = x + self.o_proj(out)
            h2 = self.norm2(x)
            x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
            return x

    class LlamaRoPEKVModel(nn.Module):
        def __init__(
            self,
            vocab: int = 256,
            d_model: int = 128,
            n_heads: int = 8,
            n_kv_heads: int = 2,
            d_ff: int = 192,
            n_layers: int = 2,
        ) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = d_model // n_heads
            self.tok = nn.Embedding(vocab, d_model)
            self.layers = nn.ModuleList(
                [LlamaBlock(d_model, n_heads, n_kv_heads, d_ff) for _ in range(n_layers)]
            )
            self.norm_f = nn.RMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def forward_dynamic(
            self,
            ids: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            mask: torch.Tensor | None,
            past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
            x = self.tok(ids)
            new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx, layer in enumerate(self.layers):
                past = None if past_kvs is None else past_kvs[idx]
                x, kv = layer.forward_dynamic(x, cos, sin, mask, past)
                new_kvs.append(kv)
            return self.lm_head(self.norm_f(x)), new_kvs

        def forward_static_step(
            self,
            ids: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            k_caches: list[torch.Tensor],
            v_caches: list[torch.Tensor],
            pos: int,
        ) -> torch.Tensor:
            x = self.tok(ids)
            for idx, layer in enumerate(self.layers):
                x = layer.forward_static_step(x, cos, sin, k_caches[idx], v_caches[idx], pos)
            return self.lm_head(self.norm_f(x))

    def build_rope_angles(max_seq: int, head_dim: int, dtype: torch.dtype) -> torch.Tensor:
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        return torch.cat([freqs, freqs], dim=-1).view(1, 1, max_seq, head_dim).to(dtype)

    def run_model_suite(tag: str, dtype: torch.dtype, tol: float, mask_val: float) -> dict[str, Any]:
        torch.manual_seed(17)
        model_cpu = LlamaRoPEKVModel().to(dtype).eval()
        model_gpu = LlamaRoPEKVModel().to(dtype).eval()
        model_gpu.load_state_dict(model_cpu.state_dict())
        model_gpu = model_gpu.cuda()

        max_seq = 24
        prefill_len = 8
        decode_steps = 8
        angles_cpu = build_rope_angles(max_seq, model_cpu.head_dim, dtype)
        angles_gpu = angles_cpu.cuda()
        cos_all_cpu, sin_all_cpu = torch.cos(angles_cpu), torch.sin(angles_cpu)
        cos_all_gpu, sin_all_gpu = torch.cos(angles_gpu), torch.sin(angles_gpu)

        prompt_ids = torch.tensor([[3, 19, 44, 7, 128, 63, 211, 95]], dtype=torch.long)
        mask_prefill_cpu = torch.triu(
            torch.full((1, 1, prefill_len, prefill_len), mask_val, dtype=dtype), diagonal=1
        )
        mask_prefill_gpu = mask_prefill_cpu.cuda()

        with torch.no_grad():
            # A. Prefill + 8-step O(1) incremental dynamic KV-cache greedy decode
            logits_c, kvs_c = model_cpu.forward_dynamic(
                prompt_ids,
                cos_all_cpu[:, :, :prefill_len, :].contiguous(),
                sin_all_cpu[:, :, :prefill_len, :].contiguous(),
                mask_prefill_cpu,
                None,
            )
            logits_g, kvs_g = model_gpu.forward_dynamic(
                prompt_ids.cuda(),
                cos_all_gpu[:, :, :prefill_len, :].contiguous(),
                sin_all_gpu[:, :, :prefill_len, :].contiguous(),
                mask_prefill_gpu,
                None,
            )
            prefill_err = (logits_c.float() - logits_g.cpu().float()).abs().max().item()
            assert prefill_err <= tol, f"{tag} prefill_err={prefill_err:.3e} > {tol:.3e}"

            gen_cpu = prompt_ids[0].tolist()
            gen_gpu = prompt_ids[0].tolist()
            next_c = int(torch.argmax(logits_c[0, -1]).item())
            next_g = int(torch.argmax(logits_g[0, -1]).item())
            gen_cpu.append(next_c)
            gen_gpu.append(next_g)
            max_step_err = 0.0
            for step in range(decode_steps - 1):
                pos = prefill_len + step
                tok_c = torch.tensor([[next_c]], dtype=torch.long)
                tok_g = torch.tensor([[next_g]], dtype=torch.long, device="cuda")
                lc, kvs_c = model_cpu.forward_dynamic(
                    tok_c,
                    cos_all_cpu[:, :, pos : pos + 1, :].contiguous(),
                    sin_all_cpu[:, :, pos : pos + 1, :].contiguous(),
                    None,
                    kvs_c,
                )
                lg, kvs_g = model_gpu.forward_dynamic(
                    tok_g,
                    cos_all_gpu[:, :, pos : pos + 1, :].contiguous(),
                    sin_all_gpu[:, :, pos : pos + 1, :].contiguous(),
                    None,
                    kvs_g,
                )
                step_err = (lc.float() - lg.cpu().float()).abs().max().item()
                if step_err > max_step_err:
                    max_step_err = step_err
                next_c = int(torch.argmax(lc[0, -1]).item())
                next_g = int(torch.argmax(lg[0, -1]).item())
                gen_cpu.append(next_c)
                gen_gpu.append(next_g)

            assert gen_cpu == gen_gpu, f"{tag} dynamic KV decode mismatch: cpu={gen_cpu} gpu={gen_gpu}"
            assert max_step_err <= tol, f"{tag} dynamic KV step err={max_step_err:.3e} > {tol:.3e}"

            # Verify final incremental KV-cache logits match full-sequence recompute logits!
            full_ids = torch.tensor([gen_gpu[:-1]], dtype=torch.long)
            full_len = full_ids.shape[1]
            full_mask = torch.triu(torch.full((1, 1, full_len, full_len), mask_val, dtype=dtype), diagonal=1)
            full_logits_g, _ = model_gpu.forward_dynamic(
                full_ids.cuda(),
                cos_all_gpu[:, :, :full_len, :].contiguous(),
                sin_all_gpu[:, :, :full_len, :].contiguous(),
                full_mask.cuda(),
                None,
            )
            kv_vs_full_err = (full_logits_g[0, -1].cpu().float() - lg[0, -1].cpu().float()).abs().max().item()
            assert kv_vs_full_err <= tol, f"{tag} KV vs full recompute err={kv_vs_full_err:.3e} > {tol:.3e}"

            # B. Static pre-allocated GQA KV-cache (2 KV-heads -> 4x compression) captured in CUDAGraph()!
            k_caches_g = [
                torch.zeros(1, model_gpu.n_kv_heads, max_seq, model_gpu.head_dim, dtype=dtype, device="cuda")
                for _ in range(2)
            ]
            v_caches_g = [
                torch.zeros(1, model_gpu.n_kv_heads, max_seq, model_gpu.head_dim, dtype=dtype, device="cuda")
                for _ in range(2)
            ]
            k_caches_c = [
                torch.zeros(1, model_cpu.n_kv_heads, max_seq, model_cpu.head_dim, dtype=dtype)
                for _ in range(2)
            ]
            v_caches_c = [
                torch.zeros(1, model_cpu.n_kv_heads, max_seq, model_cpu.head_dim, dtype=dtype)
                for _ in range(2)
            ]
            # Seed caches with prefill KV from dynamic pass (positions 0..prefill_len-1)
            for li in range(2):
                k_caches_c[li][:, :, :prefill_len, :].copy_(kvs_c[li][0][:, :, :prefill_len, :])
                v_caches_c[li][:, :, :prefill_len, :].copy_(kvs_c[li][1][:, :, :prefill_len, :])
                k_caches_g[li][:, :, :prefill_len, :].copy_(kvs_g[li][0][:, :, :prefill_len, :])
                v_caches_g[li][:, :, :prefill_len, :].copy_(kvs_g[li][1][:, :, :prefill_len, :])

            decode_pos = prefill_len
            static_tok = torch.tensor([[gen_gpu[prefill_len]]], dtype=torch.long, device="cuda")
            cos_step_g = cos_all_gpu[:, :, decode_pos : decode_pos + 1, :].contiguous()
            sin_step_g = sin_all_gpu[:, :, decode_pos : decode_pos + 1, :].contiguous()
            cos_step_c = cos_all_cpu[:, :, decode_pos : decode_pos + 1, :].contiguous()
            sin_step_c = sin_all_cpu[:, :, decode_pos : decode_pos + 1, :].contiguous()

            # Warmup before capture
            _ = model_gpu.forward_static_step(
                static_tok, cos_step_g, sin_step_g, k_caches_g, v_caches_g, decode_pos
            )
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_logits = model_gpu.forward_static_step(
                    static_tok, cos_step_g, sin_step_g, k_caches_g, v_caches_g, decode_pos
                )
            torch.cuda.synchronize()

            graph_errs: list[float] = []
            for test_tok in (12, 77, 203):
                tok_c = torch.tensor([[test_tok]], dtype=torch.long)
                static_tok.copy_(tok_c)
                graph.replay()
                torch.cuda.synchronize()
                ref_l = model_cpu.forward_static_step(
                    tok_c, cos_step_c, sin_step_c, k_caches_c, v_caches_c, decode_pos
                )
                g_err = (ref_l.float() - static_logits.cpu().float()).abs().max().item()
                graph_errs.append(g_err)
                assert g_err <= tol, f"{tag} CUDAGraph static KV decode err={g_err:.3e} > {tol:.3e}"

            rss_before = rss_kib()
            t0 = time.perf_counter()
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
            graph_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            rss_delta = max(0, rss_kib() - rss_before)
            assert rss_delta <= 512, f"{tag} RSS grew by {rss_delta} KiB across replays"
            assert graph_ms <= 75.0, f"{tag} CUDAGraph decode latency regressed: {graph_ms:.2f} ms > 75 ms"

        return {
            "dtype": str(dtype),
            "gqa_heads": f"{model_cpu.n_heads}Q/{model_cpu.n_kv_heads}KV",
            "prefill_logits_max_err": prefill_err,
            "dynamic_kv_step_max_err": max_step_err,
            "kv_vs_full_recompute_err": kv_vs_full_err,
            "autoregressive_tokens": gen_gpu[prefill_len:],
            "autoregressive_exact": gen_cpu == gen_gpu,
            "static_kv_graph_max_err": max(graph_errs),
            "static_kv_decode_graph_ms": round(graph_ms, 2),
            "rss_delta_kib": rss_delta,
        }

    fp32_res = run_model_suite("fp32", torch.float32, 2e-5, -1e9)
    bf16_res = run_model_suite("bf16", torch.bfloat16, 2e-2, -1e4)

    print(
        json.dumps(
            {
                "device_name": torch.cuda.get_device_name(0),
                "primitive_count": len(prim_errs),
                "primitive_f32_max_err": max(v for k, v in prim_errs.items() if k.endswith("_f32")),
                "primitive_f16_max_err": max(v for k, v in prim_errs.items() if k.endswith("_f16")),
                "primitive_bf16_max_err": max(v for k, v in prim_errs.items() if k.endswith("_bf16")),
                "fp32": fp32_res,
                "bf16": bf16_res,
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-llama-kv-", dir="/tmp") as temporary:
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
                if existing_ld:
                    lib_dirs.append(existing_ld)
                app_env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs)
                app_env["LD_PRELOAD"] = str(args.cublas_provider)

                result = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--application"],
                    env=app_env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
            finally:
                daemon_output = stop_daemon(daemon, log_path)

        if daemon.returncode != 0:
            raise RuntimeError(f"metafluxd exited with {daemon.returncode}:\n{daemon_output}")
        if result.returncode != 0:
            raise RuntimeError(
                f"PyTorch Llama RoPE+KV-Cache application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        if vk_hits < 1500:
            raise RuntimeError(
                f"expected >= 1500 MF_VULKAN_EXECUTION dispatches across FP32+FP16+BF16, observed {vk_hits}"
            )
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if loaded_modules < 0 or loaded_modules > 36:
            raise RuntimeError(f"expected bounded loaded-modules (<= 36), observed {loaded_modules}")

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

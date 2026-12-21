#!/usr/bin/env python3
"""Live stock PyTorch BF16 (model.bfloat16()) 2-layer 4-head Causal Mini-LLM Vulkan gate."""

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

    torch.manual_seed(7)

    # 1. Verify all 17 BF16 Transformer/LLM primitives against CPU PyTorch oracle.
    prim_errs: dict[str, float] = {}

    def check_op(name: str, cpu_out: torch.Tensor, gpu_out: torch.Tensor, tol: float) -> None:
        assert gpu_out.dtype == cpu_out.dtype, f"{name} dtype mismatch: {gpu_out.dtype} != {cpu_out.dtype}"
        err = (cpu_out.float() - gpu_out.cpu().float()).abs().max().item()
        prim_errs[name] = err
        assert err <= tol, f"{name} error {err:.3e} > {tol:.3e}"

    with torch.no_grad():
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        y = torch.randn(8, 64, dtype=torch.bfloat16)
        w64 = torch.randn(64, dtype=torch.bfloat16)
        b64 = torch.randn(64, dtype=torch.bfloat16)
        w_mm = torch.randn(64, 128, dtype=torch.bfloat16)
        w_lin = torch.randn(128, 64, dtype=torch.bfloat16)
        b_lin = torch.randn(128, dtype=torch.bfloat16)

        check_op("add_bf16", x + y, x.cuda() + y.cuda(), 1e-2)
        check_op("mul_bf16", x * y, x.cuda() * y.cuda(), 1e-2)
        check_op("scmul_bf16", x * 0.25, x.cuda() * 0.25, 1e-2)
        check_op("silu_bf16", F.silu(x), F.silu(x.cuda()), 2e-2)
        check_op("gelu_bf16", F.gelu(x), F.gelu(x.cuda()), 2e-2)
        check_op("gelu_tanh_bf16", F.gelu(x, approximate="tanh"),
                 F.gelu(x.cuda(), approximate="tanh"), 2e-2)
        check_op("ln_bf16_64", F.layer_norm(x, (64,), w64, b64, 1e-5),
                 F.layer_norm(x.cuda(), (64,), w64.cuda(), b64.cuda(), 1e-5), 2e-2)
        check_op("rms_bf16_64", F.rms_norm(x, (64,), w64, 1e-5),
                 F.rms_norm(x.cuda(), (64,), w64.cuda(), 1e-5), 2e-2)
        check_op("softmax_bf16_8x64", F.softmax(x, dim=-1), F.softmax(x.cuda(), dim=-1), 2e-2)
        check_op("matmul_bf16", torch.matmul(x, w_mm), torch.matmul(x.cuda(), w_mm.cuda()), 1e-1)
        check_op("linear_bf16_bias", F.linear(x, w_lin, b_lin),
                 F.linear(x.cuda(), w_lin.cuda(), b_lin.cuda()), 1e-1)

        ba = torch.randn(8, 16, 16, dtype=torch.bfloat16)
        bb = torch.randn(8, 16, 16, dtype=torch.bfloat16)
        check_op("bmm_bf16", torch.bmm(ba, bb), torch.bmm(ba.cuda(), bb.cuda()), 1e-1)

        x4 = torch.randn(2, 16, 4, 16, dtype=torch.bfloat16)
        check_op("transpose_4d_bf16", x4.transpose(1, 2).contiguous(),
                 x4.cuda().transpose(1, 2).contiguous(), 0.0)

        s4 = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
        m2 = torch.triu(torch.full((16, 16), -1e4, dtype=torch.bfloat16), diagonal=1)
        check_op("bcast_add_bf16", s4 + m2, s4.cuda() + m2.cuda(), 1e-2)

        w_emb = torch.randn(256, 64, dtype=torch.bfloat16)
        idx_large = torch.randint(0, 256, (2, 16), dtype=torch.long)
        idx_small = torch.randint(0, 256, (1, 1), dtype=torch.long)
        check_op("emb_bf16_large", F.embedding(idx_large, w_emb),
                 F.embedding(idx_large.cuda(), w_emb.cuda()), 0.0)
        check_op("emb_bf16_small_1tok", F.embedding(idx_small, w_emb),
                 F.embedding(idx_small.cuda(), w_emb.cuda()), 0.0)

        xl = torch.randn(4, 256, dtype=torch.bfloat16)
        assert torch.equal(torch.argmax(xl, dim=-1), torch.argmax(xl.cuda(), dim=-1).cpu())

    # 2. Full BF16 (model.bfloat16()) 2-layer 4-head Causal Mini-LLM (Layer 0: SwiGLU, Layer 1: GELU).
    class CausalMultiHeadBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, use_gelu: bool) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)
            self.use_gelu = use_gelu
            self.norm1 = nn.RMSNorm(d_model, eps=1e-5)
            self.q_proj = nn.Linear(d_model, d_model, bias=True)
            self.k_proj = nn.Linear(d_model, d_model, bias=True)
            self.v_proj = nn.Linear(d_model, d_model, bias=True)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
            if use_gelu:
                self.fc1 = nn.Linear(d_model, d_ff, bias=True)
                self.fc2 = nn.Linear(d_ff, d_model, bias=True)
            else:
                self.gate_proj = nn.Linear(d_model, d_ff, bias=True)
                self.up_proj = nn.Linear(d_model, d_ff, bias=False)
                self.down_proj = nn.Linear(d_ff, d_model, bias=True)

        def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
            bsz, seq, dim = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2).contiguous()
            k = self.k_proj(h).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2).contiguous()
            v = self.v_proj(h).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2).contiguous()
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_dh + causal_mask
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq, dim)
            x = x + self.o_proj(attn)
            h2 = self.norm2(x)
            if self.use_gelu:
                ffn = self.fc2(F.gelu(self.fc1(h2)))
            else:
                ffn = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
            return x + ffn

    class CausalMiniLLM(nn.Module):
        def __init__(self, vocab: int, max_seq: int, d_model: int, n_heads: int, d_ff: int) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab, d_model)
            self.pos_emb = nn.Embedding(max_seq, d_model)
            self.blocks = nn.ModuleList(
                [
                    CausalMultiHeadBlock(d_model, n_heads, d_ff, use_gelu=False),
                    CausalMultiHeadBlock(d_model, n_heads, d_ff, use_gelu=True),
                ]
            )
            self.final_norm = nn.RMSNorm(d_model, eps=1e-5)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def forward(
            self, token_ids: torch.Tensor, pos_ids: torch.Tensor, causal_mask: torch.Tensor
        ) -> torch.Tensor:
            x = self.tok_emb(token_ids) + self.pos_emb(pos_ids)
            for blk in self.blocks:
                x = blk(x, causal_mask)
            return self.lm_head(self.final_norm(x))

    torch.manual_seed(2026)
    vocab_size, max_seq, d_model, n_heads, d_ff = 256, 32, 64, 4, 128
    model_cpu = CausalMiniLLM(vocab_size, max_seq, d_model, n_heads, d_ff).eval().bfloat16()
    model_gpu = CausalMiniLLM(vocab_size, max_seq, d_model, n_heads, d_ff).eval().bfloat16()
    model_gpu.load_state_dict(model_cpu.state_dict())
    model_gpu = model_gpu.cuda()

    # Batched Eager BF16 (B=2, S=16)
    bsz, seq = 2, 16
    tok_cpu = torch.randint(0, vocab_size, (bsz, seq), dtype=torch.long)
    pos_cpu = torch.arange(seq, dtype=torch.long).unsqueeze(0).expand(bsz, seq).contiguous()
    mask_cpu = torch.triu(torch.full((seq, seq), -1e4, dtype=torch.bfloat16), diagonal=1)

    with torch.no_grad():
        logits_cpu = model_cpu(tok_cpu, pos_cpu, mask_cpu)
        next_cpu = torch.argmax(logits_cpu[:, -1, :].contiguous(), dim=-1)
        logits_gpu = model_gpu(tok_cpu.cuda(), pos_cpu.cuda(), mask_cpu.cuda())
        next_gpu = torch.argmax(logits_gpu[:, -1, :].contiguous(), dim=-1)
        torch.cuda.synchronize()
        assert logits_gpu.dtype == torch.bfloat16
        eager_err = (logits_cpu.float() - logits_gpu.cpu().float()).abs().max().item()
        assert eager_err <= 2e-2, f"BF16 CausalMiniLLM eager err {eager_err:.3e}"
        assert torch.equal(next_cpu, next_gpu.cpu()), "BF16 CausalMiniLLM eager argmax mismatch"

    # 6-step Autoregressive Greedy Token Generation in BF16 (B=1, S=8 -> 14)
    prompt = [12, 45, 78, 3, 201, 99, 17, 64]
    gen_cpu = list(prompt)
    gen_gpu = list(prompt)
    with torch.no_grad():
        for _ in range(6):
            cur = len(gen_cpu)
            p_c = torch.arange(cur, dtype=torch.long).unsqueeze(0)
            m_c = torch.triu(torch.full((cur, cur), -1e4, dtype=torch.bfloat16), diagonal=1)
            l_c = model_cpu(torch.tensor([gen_cpu], dtype=torch.long), p_c, m_c)
            gen_cpu.append(int(torch.argmax(l_c[:, -1, :].contiguous(), dim=-1).item()))

            l_g = model_gpu(
                torch.tensor([gen_gpu], dtype=torch.long).cuda(), p_c.cuda(), m_c.cuda()
            )
            nt_g = int(torch.argmax(l_g[:, -1, :].contiguous(), dim=-1).item())
            torch.cuda.synchronize()
            gen_gpu.append(nt_g)
    assert gen_cpu == gen_gpu, f"BF16 Autoregressive mismatch: cpu={gen_cpu} gpu={gen_gpu}"

    # Full BF16 2-layer 4-head Causal LLM inside torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    static_tok = tok_cpu.cuda()
    static_pos = pos_cpu.cuda()
    static_mask = mask_cpu.cuda()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(2):
            _ = torch.argmax(
                model_gpu(static_tok, static_pos, static_mask)[:, -1, :].contiguous(), dim=-1
            )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), torch.no_grad():
        static_logits = model_gpu(static_tok, static_pos, static_mask)
        static_next = torch.argmax(static_logits[:, -1, :].contiguous(), dim=-1)
    torch.cuda.synchronize()

    graph_errs: list[float] = []
    for seed in (11, 22, 33):
        torch.manual_seed(seed)
        new_tok = torch.randint(0, vocab_size, (bsz, seq), dtype=torch.long)
        with torch.no_grad():
            ref_l = model_cpu(new_tok, pos_cpu, mask_cpu)
            ref_n = torch.argmax(ref_l[:, -1, :].contiguous(), dim=-1)
        static_tok.copy_(new_tok, non_blocking=False)
        graph.replay()
        torch.cuda.synchronize()
        err = (ref_l.float() - static_logits.cpu().float()).abs().max().item()
        graph_errs.append(err)
        assert err <= 2e-2, f"BF16 CausalMiniLLM CUDAGraph err {err:.3e}"
        assert torch.equal(ref_n, static_next.cpu()), "BF16 CausalMiniLLM CUDAGraph argmax mismatch"

    rss0 = rss_kib()
    t0 = time.perf_counter()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1e3 / 5.0
    rss_delta = rss_kib() - rss0
    assert rss_delta <= 256, f"Unexpected RSS growth during BF16 CausalMiniLLM graph replay: {rss_delta} KiB"

    print(
        json.dumps(
            {
                "device_name": torch.cuda.get_device_name(0),
                "dtype": "torch.bfloat16",
                "primitive_count": len(prim_errs) + 1,
                "primitive_max_err": max(prim_errs.values()),
                "eager_logits_max_err": eager_err,
                "autoregressive_tokens": gen_gpu[8:],
                "autoregressive_exact": gen_cpu == gen_gpu,
                "graph_logits_max_err": max(graph_errs),
                "graph_e2e_ms": round(graph_ms, 2),
                "rss_delta_kib": rss_delta,
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-llm-bf16-", dir="/tmp") as temporary:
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
                f"PyTorch BF16 Causal LLM application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        if vk_hits < 700 or vk_hits > 950:
            raise RuntimeError(
                f"expected 700..950 MF_VULKAN_EXECUTION dispatches (single-dispatch batched GEMM), observed {vk_hits}"
            )
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if loaded_modules < 0 or loaded_modules > 20:
            raise RuntimeError(f"expected bounded loaded-modules (<= 20), observed {loaded_modules}")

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

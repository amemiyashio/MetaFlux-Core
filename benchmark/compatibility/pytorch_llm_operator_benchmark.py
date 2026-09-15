#!/usr/bin/env python3
"""Comprehensive PyTorch LLM Operator Benchmark Suite with TFLOPS/GFLOPS Compute Power Metrics.

Covers common LLM architectures (e.g. LLaMA-3 / Qwen-2 / Mistral):
- Prefill & Decode GEMMs (QKV-Proj, Out-Proj, Gate/Up-Proj, Down-Proj)
- Flash / Scaled Dot-Product Attention (SDPA)
- RMSNorm & LayerNorm
- SwiGLU / SiLU Activation
- RoPE (Rotary Position Embedding)
- Attention Softmax
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from typing import Callable, Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None


@dataclass
class OpBenchmarkResult:
    op_name: str
    phase: str
    shape_desc: str
    dtype: str
    latency_p50_us: float
    latency_p95_us: float
    latency_mean_us: float
    gflops: float
    tflops: float
    bandwidth_gb_s: float


def measure_op(
    name: str,
    phase: str,
    shape_desc: str,
    dtype_str: str,
    fn: Callable[[], Any],
    theoretical_flops: float,
    memory_bytes: float,
    warmup: int,
    samples: int,
    device: Any,
) -> OpBenchmarkResult:
    is_cuda = (device.type == "cuda")

    # Warmup
    for _ in range(warmup):
        fn()
        if is_cuda:
            torch.cuda.synchronize()

    times_ns: list[int] = []
    for _ in range(samples):
        t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        times_ns.append(t1 - t0)

    times_ns.sort()
    n = len(times_ns)
    p50_ns = times_ns[n // 2]
    p95_ns = times_ns[int(n * 0.95)]
    mean_ns = sum(times_ns) / n

    p50_sec = p50_ns / 1e9
    p50_us = p50_ns / 1e3
    p95_us = p95_ns / 1e3
    mean_us = mean_ns / 1e3

    gflops = (theoretical_flops / p50_sec) / 1e9 if p50_sec > 0 else 0.0
    tflops = gflops / 1e3
    bandwidth_gb_s = (memory_bytes / p50_sec) / 1e9 if p50_sec > 0 else 0.0

    print(f"METAFLUX_SAMPLE\t{name}_{phase}_{dtype_str}_latency_ns\t0\t{p50_ns}\tns")
    print(f"METAFLUX_SAMPLE\t{name}_{phase}_{dtype_str}_gflops\t0\t{int(gflops * 1000)}\tmilliflops")
    print(f"METAFLUX_METRIC_SUMMARY\t{name}_{phase}_{dtype_str}_latency_ns\tcount={n}\tmin={times_ns[0]}\tp50={p50_ns}\tp95={p95_ns}\tp99={times_ns[int(n*0.99)]}\tmax={times_ns[-1]}\tmean={int(mean_ns)}")
    print(f"METAFLUX_METRIC_SUMMARY\t{name}_{phase}_{dtype_str}_tflops\tcount=1\tmin={tflops:.3f}\tp50={tflops:.3f}\tp95={tflops:.3f}\tp99={tflops:.3f}\tmax={tflops:.3f}\tmean={tflops:.3f}")

    return OpBenchmarkResult(
        op_name=name,
        phase=phase,
        shape_desc=shape_desc,
        dtype=dtype_str,
        latency_p50_us=p50_us,
        latency_p95_us=p95_us,
        latency_mean_us=mean_us,
        gflops=gflops,
        tflops=tflops,
        bandwidth_gb_s=bandwidth_gb_s,
    )


def run_llm_benchmarks(
    device: Any,
    dtype: Any,
    dtype_str: str,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_heads: int,
    head_dim: int,
    warmup: int,
    samples: int,
) -> list[OpBenchmarkResult]:
    results: list[OpBenchmarkResult] = []
    elem_size = 4 if dtype == torch.float32 else 2
    tokens = batch_size * seq_len

    # -------------------------------------------------------------------------
    # 1. Linear / GEMM Projections (Prefill Phase: S > 1)
    # -------------------------------------------------------------------------
    # (a) QKV Projection: X [tokens, D] x W_qkv [3D, D]^T -> [tokens, 3D]
    x_prefill = torch.randn(tokens, hidden_dim, device=device, dtype=dtype)
    w_qkv = torch.randn(3 * hidden_dim, hidden_dim, device=device, dtype=dtype)
    qkv_flops = 2.0 * tokens * hidden_dim * (3 * hidden_dim)
    qkv_bytes = (tokens * hidden_dim + (3 * hidden_dim) * hidden_dim + tokens * (3 * hidden_dim)) * elem_size
    results.append(measure_op(
        "GEMM_QKV_Projection", "Prefill", f"M={tokens},K={hidden_dim},N={3*hidden_dim}", dtype_str,
        lambda: F.linear(x_prefill, w_qkv),
        qkv_flops, qkv_bytes, warmup, samples, device
    ))

    # (b) Out Projection: [tokens, D] x W_out [D, D]^T -> [tokens, D]
    w_out = torch.randn(hidden_dim, hidden_dim, device=device, dtype=dtype)
    out_flops = 2.0 * tokens * hidden_dim * hidden_dim
    out_bytes = (tokens * hidden_dim + hidden_dim * hidden_dim + tokens * hidden_dim) * elem_size
    results.append(measure_op(
        "GEMM_Out_Projection", "Prefill", f"M={tokens},K={hidden_dim},N={hidden_dim}", dtype_str,
        lambda: F.linear(x_prefill, w_out),
        out_flops, out_bytes, warmup, samples, device
    ))

    # (c) Gate & Up Projection (FFN): [tokens, D] x W_gateup [2*I, D]^T -> [tokens, 2*I]
    w_gateup = torch.randn(2 * intermediate_dim, hidden_dim, device=device, dtype=dtype)
    gateup_flops = 2.0 * tokens * hidden_dim * (2 * intermediate_dim)
    gateup_bytes = (tokens * hidden_dim + (2 * intermediate_dim) * hidden_dim + tokens * (2 * intermediate_dim)) * elem_size
    results.append(measure_op(
        "GEMM_GateUp_Projection", "Prefill", f"M={tokens},K={hidden_dim},N={2*intermediate_dim}", dtype_str,
        lambda: F.linear(x_prefill, w_gateup),
        gateup_flops, gateup_bytes, warmup, samples, device
    ))

    # (d) Down Projection (FFN): [tokens, I] x W_down [D, I]^T -> [tokens, D]
    x_inter = torch.randn(tokens, intermediate_dim, device=device, dtype=dtype)
    w_down = torch.randn(hidden_dim, intermediate_dim, device=device, dtype=dtype)
    down_flops = 2.0 * tokens * intermediate_dim * hidden_dim
    down_bytes = (tokens * intermediate_dim + hidden_dim * intermediate_dim + tokens * hidden_dim) * elem_size
    results.append(measure_op(
        "GEMM_Down_Projection", "Prefill", f"M={tokens},K={intermediate_dim},N={hidden_dim}", dtype_str,
        lambda: F.linear(x_inter, w_down),
        down_flops, down_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 2. Linear / GEMV Projections (Decode Phase: Seq=1, Tokens=Batch)
    # -------------------------------------------------------------------------
    x_decode = torch.randn(batch_size, hidden_dim, device=device, dtype=dtype)
    decode_qkv_flops = 2.0 * batch_size * hidden_dim * (3 * hidden_dim)
    decode_qkv_bytes = (batch_size * hidden_dim + (3 * hidden_dim) * hidden_dim + batch_size * (3 * hidden_dim)) * elem_size
    results.append(measure_op(
        "GEMV_QKV_Projection", "Decode", f"M={batch_size},K={hidden_dim},N={3*hidden_dim}", dtype_str,
        lambda: F.linear(x_decode, w_qkv),
        decode_qkv_flops, decode_qkv_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 3. Scaled Dot-Product Attention (SDPA)
    # Q, K, V: [B, H, S, d]
    # FLOPs = 4 * B * H * S^2 * d (2 * QK^T + 2 * PV)
    # -------------------------------------------------------------------------
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    sdpa_flops = 4.0 * batch_size * num_heads * (seq_len ** 2) * head_dim
    sdpa_bytes = (3 * batch_size * num_heads * seq_len * head_dim + batch_size * num_heads * seq_len * head_dim) * elem_size
    results.append(measure_op(
        "ScaledDotProductAttention", "Prefill", f"B={batch_size},H={num_heads},S={seq_len},d={head_dim}", dtype_str,
        lambda: F.scaled_dot_product_attention(q, k, v),
        sdpa_flops, sdpa_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 4. RMSNorm (Root Mean Square Normalization)
    # y = (x / sqrt(mean(x^2) + eps)) * weight
    # FLOPs ~ 4 * tokens * hidden_dim (sqr, sum, rsqrt, mul)
    # -------------------------------------------------------------------------
    rmsnorm_weight = torch.randn(hidden_dim, device=device, dtype=dtype)
    def run_rmsnorm(x_in: Any, w_in: Any) -> Any:
        variance = x_in.pow(2).mean(-1, keepdim=True)
        return x_in * torch.rsqrt(variance + 1e-6) * w_in
    rmsnorm_flops = 4.0 * tokens * hidden_dim
    rmsnorm_bytes = (2 * tokens * hidden_dim + hidden_dim) * elem_size
    results.append(measure_op(
        "RMSNorm", "LayerNorm", f"tokens={tokens},dim={hidden_dim}", dtype_str,
        lambda: run_rmsnorm(x_prefill, rmsnorm_weight),
        rmsnorm_flops, rmsnorm_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 5. LayerNorm (Standard Layer Normalization with Bias)
    # FLOPs ~ 6 * tokens * hidden_dim
    # -------------------------------------------------------------------------
    ln = torch.nn.LayerNorm(hidden_dim, elementwise_affine=True, device=device, dtype=dtype)
    ln_flops = 6.0 * tokens * hidden_dim
    ln_bytes = (2 * tokens * hidden_dim + 2 * hidden_dim) * elem_size
    results.append(measure_op(
        "LayerNorm", "LayerNorm", f"tokens={tokens},dim={hidden_dim}", dtype_str,
        lambda: ln(x_prefill),
        ln_flops, ln_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 6. SwiGLU FFN Activation: gate * silu(up)
    # FLOPs ~ 4 * tokens * intermediate_dim (silu = sigmoid * x ~ 2 ops, mul = 1 op)
    # -------------------------------------------------------------------------
    gate = torch.randn(tokens, intermediate_dim, device=device, dtype=dtype)
    up = torch.randn(tokens, intermediate_dim, device=device, dtype=dtype)
    swiglu_flops = 4.0 * tokens * intermediate_dim
    swiglu_bytes = (3 * tokens * intermediate_dim) * elem_size
    results.append(measure_op(
        "SwiGLU_Activation", "FFN", f"tokens={tokens},inter_dim={intermediate_dim}", dtype_str,
        lambda: gate * F.silu(up),
        swiglu_flops, swiglu_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 7. RoPE (Rotary Position Embedding)
    # FLOPs ~ 6 * B * H * S * d (2 mul, 1 sub, 2 mul, 1 add)
    # -------------------------------------------------------------------------
    cos = torch.randn(1, 1, seq_len, head_dim, device=device, dtype=dtype)
    sin = torch.randn(1, 1, seq_len, head_dim, device=device, dtype=dtype)
    def run_rope(q_in: Any, cos_in: Any, sin_in: Any) -> Any:
        # Rotate half: [-q1, q0]
        q1 = q_in[..., : head_dim // 2]
        q2 = q_in[..., head_dim // 2 :]
        q_rot = torch.cat((-q2, q1), dim=-1)
        return (q_in * cos_in) + (q_rot * sin_in)
    rope_flops = 6.0 * batch_size * num_heads * seq_len * head_dim
    rope_bytes = (batch_size * num_heads * seq_len * head_dim * 2 + 2 * seq_len * head_dim) * elem_size
    results.append(measure_op(
        "RotaryPosEmbedding_RoPE", "Attention", f"B={batch_size},H={num_heads},S={seq_len},d={head_dim}", dtype_str,
        lambda: run_rope(q, cos, sin),
        rope_flops, rope_bytes, warmup, samples, device
    ))

    # -------------------------------------------------------------------------
    # 8. Softmax (Attention Logits Softmax)
    # FLOPs ~ 3 * B * H * S * S (max, exp, sum, div)
    # -------------------------------------------------------------------------
    # Use bounded sequence size for attention matrix to prevent excessive memory
    attn_s = min(seq_len, 512)
    attn_logits = torch.randn(batch_size, num_heads, attn_s, attn_s, device=device, dtype=dtype)
    softmax_flops = 3.0 * batch_size * num_heads * (attn_s ** 2)
    softmax_bytes = (2 * batch_size * num_heads * (attn_s ** 2)) * elem_size
    results.append(measure_op(
        "Attention_Softmax", "Attention", f"B={batch_size},H={num_heads},S={attn_s}x{attn_s}", dtype_str,
        lambda: F.softmax(attn_logits, dim=-1),
        softmax_flops, softmax_bytes, warmup, samples, device
    ))

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Target execution device (auto/cpu/cuda)")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"],
                        help="Tensor data type")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length")
    parser.add_argument("--hidden-dim", type=int, default=4096, help="Hidden dimension (e.g. 4096 for LLaMA-8B)")
    parser.add_argument("--intermediate-dim", type=int, default=11008, help="FFN intermediate dimension")
    parser.add_argument("--num-heads", type=int, default=32, help="Attention query head count")
    parser.add_argument("--head-dim", type=int, default=128, help="Head dimension (D / H)")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup runs")
    parser.add_argument("--samples", type=int, default=15, help="Timed measurement runs")
    args = parser.parse_args()

    if torch is None:
        print("ERROR: torch is required to run PyTorch LLM operator benchmarks", file=sys.stderr)
        return 1

    if args.device == "auto":
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = args.device

    device = torch.device(dev_str)
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    print("=" * 115)
    print(" MetaFlux-Core PyTorch LLM Operator Benchmark (TFLOPS / GFLOPS Compute Power)")
    print(f" Device: {device} | Dtype: {args.dtype}")
    print(f" LLM Topology: Hidden={args.hidden_dim}, Intermediate={args.intermediate_dim}, Heads={args.num_heads}x{args.head_dim}")
    print(f" Context Shape: Batch={args.batch_size}, SeqLen={args.seq_len} ({args.batch_size * args.seq_len} tokens)")
    print("=" * 115)
    print(f"METAFLUX_METADATA\tbenchmark\tpytorch_llm_operators_{args.dtype}")
    print(f"METAFLUX_METADATA\tdevice\t{device}")
    print(f"METAFLUX_METADATA\tdtype\t{args.dtype}")

    results = run_llm_benchmarks(
        device=device,
        dtype=dtype,
        dtype_str=args.dtype,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        warmup=args.warmup,
        samples=args.samples,
    )

    print("\n" + "=" * 115)
    print(f"{'Operator':<26} | {'Phase':<10} | {'p50 Latency':<12} | {'p95 Latency':<12} | {'Compute (GFLOPS)':<16} | {'TFLOPS':<9} | {'Bandwidth':<10}")
    print("-" * 115)
    for r in results:
        lat_p50_str = f"{r.latency_p50_us:.2f} µs" if r.latency_p50_us < 1000 else f"{r.latency_p50_us/1000:.2f} ms"
        lat_p95_str = f"{r.latency_p95_us:.2f} µs" if r.latency_p95_us < 1000 else f"{r.latency_p95_us/1000:.2f} ms"
        print(f"{r.op_name:<26} | {r.phase:<10} | {lat_p50_str:<12} | {lat_p95_str:<12} | {r.gflops:<16.2f} | {r.tflops:<9.3f} | {r.bandwidth_gb_s:<8.2f} GB/s")
    print("=" * 115)

    return 0


if __name__ == "__main__":
    sys.exit(main())

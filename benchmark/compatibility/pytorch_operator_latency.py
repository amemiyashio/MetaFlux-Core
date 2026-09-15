#!/usr/bin/env python3
"""Measure end-to-end PyTorch CUDA client operator latency."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Callable

try:
    import torch
except ImportError:
    torch = None


def measure_latencies(name: str, op: Callable[[], None], warmup: int, samples: int) -> list[int]:
    # Warmup
    for _ in range(warmup):
        op()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    latencies_ns: list[int] = []
    for i in range(samples):
        t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        op()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        diff = t1 - t0
        latencies_ns.append(diff)
        print(f"METAFLUX_SAMPLE\t{name}_latency_ns\t{i}\t{diff}\tns")

    s = sorted(latencies_ns)
    n = len(s)
    p50 = s[n // 2]
    p95 = s[int(n * 0.95)]
    p99 = s[int(n * 0.99)]
    mean_val = sum(s) // n
    print(f"METAFLUX_METRIC_SUMMARY\t{name}_latency_ns\tcount={n}\tmin={s[0]}\tp50={p50}\tp95={p95}\tp99={p99}\tmax={s[-1]}\tmean={mean_val}")
    return latencies_ns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iteration count")
    parser.add_argument("--samples", type=int, default=30, help="Sample count")
    parser.add_argument("--size", type=int, default=1024, help="Vector/matrix dimension size")
    args = parser.parse_args()

    if torch is None:
        print("ERROR: torch is not installed in current environment", file=sys.stderr)
        return 1

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"METAFLUX_METADATA\tbenchmark\tpytorch_operator_latency")
    print(f"METAFLUX_METADATA\tdevice\t{device}")
    print(f"METAFLUX_METADATA\twarmup_count\t{args.warmup}")
    print(f"METAFLUX_METADATA\tsample_count\t{args.samples}")
    print(f"METAFLUX_METADATA\tdim_size\t{args.size}")

    N = args.size
    # 1. Elementwise Add F32
    a = torch.randn(N, N, device=device, dtype=torch.float32)
    b = torch.randn(N, N, device=device, dtype=torch.float32)
    out = torch.empty_like(a)
    measure_latencies("elementwise_add_f32", lambda: torch.add(a, b, out=out), args.warmup, args.samples)

    # 2. Elementwise Mul F32
    measure_latencies("elementwise_mul_f32", lambda: torch.mul(a, b, out=out), args.warmup, args.samples)

    # 3. Matmul F32
    measure_latencies("matmul_f32", lambda: torch.mm(a, b, out=out), args.warmup, args.samples)

    # 4. LayerNorm F32
    ln = torch.nn.LayerNorm(N, elementwise_affine=True, device=device, dtype=torch.float32)
    x = torch.randn(32, N, device=device, dtype=torch.float32)
    measure_latencies("layernorm_f32", lambda: ln(x), args.warmup, args.samples)

    return 0


if __name__ == "__main__":
    sys.exit(main())

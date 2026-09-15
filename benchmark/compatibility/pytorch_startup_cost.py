#!/usr/bin/env python3
"""Measure PyTorch startup latency, provider initialization, and first-kernel overhead."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def measure_startup_process(cmd: list[str]) -> int:
    t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    if res.returncode != 0:
        print(f"Warning: command failed: {res.stderr}", file=sys.stderr)
    return t1 - t0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5, help="Measurement samples")
    args = parser.parse_args()

    print("METAFLUX_METADATA\tbenchmark\tpytorch_startup_cost")
    print(f"METAFLUX_METADATA\tsample_count\t{args.samples}")

    # 1. Bare Python interpreter startup
    cmd_bare = [sys.executable, "-c", "pass"]
    bare_latencies: list[int] = []
    for i in range(args.samples):
        lat = measure_startup_process(cmd_bare)
        bare_latencies.append(lat)
        print(f"METAFLUX_SAMPLE\tpython_bare_startup_ns\t{i}\t{lat}\tns")

    # 2. PyTorch import startup
    cmd_import = [sys.executable, "-c", "import torch"]
    import_latencies: list[int] = []
    for i in range(args.samples):
        lat = measure_startup_process(cmd_import)
        import_latencies.append(lat)
        print(f"METAFLUX_SAMPLE\ttorch_import_startup_ns\t{i}\t{lat}\tns")

    # 3. PyTorch CUDA init startup (is_available / init)
    cmd_cuda = [sys.executable, "-c", "import torch; torch.cuda.is_available()"]
    cuda_latencies: list[int] = []
    for i in range(args.samples):
        lat = measure_startup_process(cmd_cuda)
        cuda_latencies.append(lat)
        print(f"METAFLUX_SAMPLE\ttorch_cuda_init_startup_ns\t{i}\t{lat}\tns")

    # 4. First eager kernel launch (includes cold driver setup)
    cmd_first_op = [sys.executable, "-c", "import torch; a = torch.randn(64, 64); b = torch.randn(64, 64); c = a + b"]
    first_op_latencies: list[int] = []
    for i in range(args.samples):
        lat = measure_startup_process(cmd_first_op)
        first_op_latencies.append(lat)
        print(f"METAFLUX_SAMPLE\ttorch_first_kernel_startup_ns\t{i}\t{lat}\tns")

    # Summary
    for name, series in [
        ("python_bare_startup_ns", bare_latencies),
        ("torch_import_startup_ns", import_latencies),
        ("torch_cuda_init_startup_ns", cuda_latencies),
        ("torch_first_kernel_startup_ns", first_op_latencies),
    ]:
        s = sorted(series)
        n = len(s)
        mean_val = sum(s) // n
        print(f"METAFLUX_METRIC_SUMMARY\t{name}\tcount={n}\tmin={s[0]}\tp50={s[n//2]}\tp95={s[int(n*0.95)]}\tp99={s[int(n*0.99)]}\tmax={s[-1]}\tmean={mean_val}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

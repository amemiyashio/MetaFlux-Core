#!/usr/bin/env python3
"""Unified benchmark suite executor and performance reporter for MetaFlux-Core.

Covers:
- Fastpath (Ring submit latency, argument encode throughput)
- Compiler (PTX parse, Kernel IR emit, MLIR JIT compile)
- CPU Backend (Dispatch latency, LayerNorm, Elementwise across modes)
- Pure CUDA (PTX FMA compute throughput, Driver launch latency, Memory H2D/D2H bandwidth)
- Physical Vulkan device (FMA compute throughput through the backend probe harness)
- PyTorch Compatibility (Startup cost, Operator latency, Full LLM operator suite)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def parse_output(raw_output: str) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    metadata: dict[str, str] = {}
    samples: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}

    for line in raw_output.splitlines():
        parts = line.strip().split("\t")
        if not parts:
            continue
        if parts[0] == "METAFLUX_METADATA" and len(parts) >= 3:
            metadata[parts[1]] = parts[2]
        elif parts[0] == "METAFLUX_SAMPLE" and len(parts) >= 5:
            samples.append({
                "metric": parts[1],
                "index": int(parts[2]),
                "value_ns": int(parts[3]),
                "unit": parts[4],
            })
        elif parts[0] == "METAFLUX_METRIC_SUMMARY" and len(parts) >= 3:
            metric_name = parts[1]
            fields: dict[str, Any] = {}
            for item in parts[2:]:
                if "=" in item:
                    k, v = item.split("=", 1)
                    fields[k] = float(v) if "." in v else int(v)
            summaries[metric_name] = fields

    return metadata, samples, summaries


def format_val(metric: str, val: float, unit: str | None = None) -> str:
    if "tflops" in metric:
        return f"{val:.3f} TFLOPS"
    if unit == "flop/s":
        if val >= 1e12:
            return f"{val / 1e12:.3f} TFLOPS"
        return f"{val / 1e9:.2f} GFLOPS"
    if "gflops" in metric:
        return f"{val:.2f} GFLOPS"
    if "bytes_per_sec" in metric or "bandwidth" in metric or unit == "B/s":
        return f"{val / 1e9:.2f} GB/s"
    # Treat as ns
    if val < 1_000:
        return f"{val:.1f} ns"
    elif val < 1_000_000:
        return f"{val / 1_000:.2f} µs"
    elif val < 1_000_000_000:
        return f"{val / 1_000_000:.2f} ms"
    else:
        return f"{val / 1_000_000_000:.3f} s"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("tmp/build/bench"),
                        help="Path to CMake build directory")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/bench_reports"),
                        help="Path to report output directory")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--samples", type=int, default=10, help="Measurement samples")
    parser.add_argument("--skip-compat", action="store_true", help="Skip python compatibility benchmarks")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = args.build_dir / "benchmark"
    daemon_bin = args.build_dir / "services/metafluxd/metafluxd"

    # Define standard micro-benchmark harnesses
    standard_harnesses = [
        ("Fastpath: Ring Submit Latency", bench_dir / "fastpath/bench_fastpath_ring_submit_latency", [str(args.warmup), str(args.samples)], False),
        ("Fastpath: Argument Encode Throughput", bench_dir / "fastpath/bench_fastpath_argument_encode_throughput", [str(args.warmup), str(args.samples)], False),
        ("Compiler: PTX Parse Throughput", bench_dir / "compiler/bench_compiler_ptx_parse_throughput", [str(args.warmup), str(args.samples)], False),
        ("Compiler: Kernel IR Emit Latency", bench_dir / "compiler/bench_compiler_kernel_ir_emit_latency", [str(args.warmup), str(args.samples)], False),
        ("Compiler: JIT Compile Latency", bench_dir / "compiler/bench_compiler_jit_compile_latency", [str(args.warmup), str(args.samples)], False),
        ("CPU Backend: Executor Dispatch Latency", bench_dir / "cpu_backend/bench_cpu_executor_dispatch_latency", ["1024", str(args.warmup), str(args.samples)], False),
        ("CPU Backend: LayerNorm Throughput", bench_dir / "cpu_backend/bench_cpu_layernorm_throughput", ["2048", "4096", str(args.warmup), str(args.samples)], False),
        ("CPU Backend: Elementwise Throughput", bench_dir / "cpu_backend/bench_cpu_elementwise_throughput", ["4194304", str(args.warmup), str(args.samples)], False),
        ("CUDA: PTX FMA Throughput", bench_dir / "cuda/bench_cuda_fma_throughput", [], False),
        ("CUDA: Driver Launch Latency", bench_dir / "cuda/bench_cuda_kernel_launch_latency", [str(args.warmup), str(args.samples)], True),
        ("CUDA: Driver Memory Bandwidth", bench_dir / "cuda/bench_cuda_driver_memory_bandwidth", [str(args.warmup), str(args.samples), "16777216"], True),
    ]

    # Physical-device Vulkan FMA benchmark: reuses the component-owned probe
    # harness (decision-0041); skipped when the build lacks the Vulkan backend.
    # The 8M x 8192 shape is the work-item-0.1.3.6 saturating configuration:
    # small shapes (1M x 64) only reach ~2.2 TFLOP/s because launch overhead
    # and the iGPU clock ramp dominate short bursts.
    vulkan_profile_bin = args.build_dir / "plugins/backend/vulkan/runtime/metaflux_vulkan_fma_profile"
    vulkan_fixture = vulkan_profile_bin.parent / "metaflux-fma.spv"
    if vulkan_profile_bin.exists() and vulkan_fixture.exists():
        standard_harnesses.append(
            ("Vulkan: Physical Device FMA Throughput", vulkan_profile_bin,
             [str(vulkan_fixture), "8388608", "8192", str(args.samples)], False))

    all_summaries: dict[str, Any] = {}
    all_samples: list[dict[str, Any]] = []
    metric_units: dict[str, str] = {}
    table_rows: list[dict[str, str]] = []

    print("=" * 80)
    print(" MetaFlux-Core Performance Benchmark Suite Execution")
    print(f" Build Directory: {args.build_dir}")
    print(f" Output Directory: {args.output_dir}")
    print(f" Parameters: warmup={args.warmup}, samples={args.samples}")
    print("=" * 80)

    # Spawn daemon if needed
    daemon_proc: subprocess.Popen[str] | None = None
    socket_path = Path("/tmp/metafluxd_bench_run.sock")
    if socket_path.exists():
        socket_path.unlink()

    if daemon_bin.exists():
        env_daemon = dict(os.environ)
        daemon_proc = subprocess.Popen(
            [str(daemon_bin), "--socket", str(socket_path)],
            env=env_daemon,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.4)

    try:
        for label, binary_path, harness_args, needs_daemon in standard_harnesses:
            if not binary_path.exists():
                print(f"[-] SKIPPED: {label} (binary not found: {binary_path})")
                continue

            if needs_daemon and (daemon_proc is None or daemon_proc.poll() is not None):
                print(f"[-] SKIPPED: {label} (metafluxd not running)")
                continue

            print(f"[>] Running: {label} ...", end="", flush=True)
            cmd = [str(binary_path)] + harness_args
            env_run = dict(os.environ)
            if needs_daemon:
                env_run["METAFLUX_MODE"] = "managed"
                env_run["METAFLUX_SOCKET"] = str(socket_path)

            res = subprocess.run(cmd, env=env_run, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f" FAILED (exit code {res.returncode})")
                print(res.stderr, file=sys.stderr)
                continue

            print(" DONE")
            meta, samples, summaries = parse_output(res.stdout)
            for s in samples:
                s["harness"] = label
                metric_units.setdefault(s["metric"], s["unit"])
            all_samples.extend(samples)

            bench_id = meta.get("benchmark", binary_path.stem)
            all_summaries[bench_id] = {
                "label": label,
                "metadata": meta,
                "summaries": summaries,
            }

            for metric, stats in summaries.items():
                summary_unit = metric_units.get(metric)
                table_rows.append({
                    "Harness": label,
                    "Metric": metric,
                    "p50": format_val(metric, stats.get("p50", 0), summary_unit),
                    "p95": format_val(metric, stats.get("p95", 0), summary_unit),
                    "Mean": format_val(metric, stats.get("mean", 0), summary_unit),
                })
    finally:
        if daemon_proc is not None:
            if daemon_proc.poll() is None:
                daemon_proc.terminate()
                try:
                    daemon_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    daemon_proc.kill()
            if socket_path.exists():
                socket_path.unlink()

    # Optional Python Compatibility & LLM benchmarks
    if not args.skip_compat:
        py_benchmarks = [
            ("PyTorch Startup Cost", Path("benchmark/compatibility/pytorch_startup_cost.py"), ["--samples", str(min(5, args.samples))]),
            ("PyTorch Operator Latency", Path("benchmark/compatibility/pytorch_operator_latency.py"), ["--warmup", str(args.warmup), "--samples", str(args.samples)]),
            ("PyTorch LLM Operators (FP32)", Path("benchmark/compatibility/pytorch_llm_operator_benchmark.py"), ["--device", "cpu", "--dtype", "float32", "--seq-len", "256", "--warmup", str(args.warmup), "--samples", str(args.samples)]),
            ("PyTorch LLM Operators (BF16)", Path("benchmark/compatibility/pytorch_llm_operator_benchmark.py"), ["--device", "cpu", "--dtype", "bfloat16", "--seq-len", "256", "--warmup", str(args.warmup), "--samples", str(args.samples)]),
        ]
        for label, script_path, py_args in py_benchmarks:
            if not script_path.exists():
                continue
            print(f"[>] Running: {label} ...", end="", flush=True)
            cmd = [sys.executable, str(script_path)] + py_args
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f" SKIPPED (notice: {res.stderr.strip()[:100]})")
                continue
            print(" DONE")
            meta, samples, summaries = parse_output(res.stdout)
            for s in samples:
                s["harness"] = label
                metric_units.setdefault(s["metric"], s["unit"])
            all_samples.extend(samples)
            all_summaries[label] = {
                "label": label,
                "metadata": meta,
                "summaries": summaries,
            }
            for metric, stats in summaries.items():
                summary_unit = metric_units.get(metric)
                table_rows.append({
                    "Harness": label,
                    "Metric": metric,
                    "p50": format_val(metric, stats.get("p50", 0), summary_unit),
                    "p95": format_val(metric, stats.get("p95", 0), summary_unit),
                    "Mean": format_val(metric, stats.get("mean", 0), summary_unit),
                })

    # Write summary.json
    summary_path = args.output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n[+] Written summary: {summary_path}")

    # Write raw-samples.csv
    csv_path = args.output_dir / "raw-samples.csv"
    if all_samples:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["harness", "metric", "index", "value_ns", "unit"])
            writer.writeheader()
            writer.writerows(all_samples)
        print(f"[+] Written raw samples: {csv_path}")

    # Print summary table
    print("\n" + "=" * 110)
    print(f"{'Harness':<38} | {'Metric':<36} | {'p50':<14} | {'Mean':<14}")
    print("-" * 110)
    for r in table_rows:
        print(f"{r['Harness']:<38} | {r['Metric']:<36} | {r['p50']:<14} | {r['Mean']:<14}")
    print("=" * 110)

    return 0


if __name__ == "__main__":
    sys.exit(main())

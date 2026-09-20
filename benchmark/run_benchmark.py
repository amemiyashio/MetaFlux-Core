#!/usr/bin/env python3
"""Standardized AMD GPU Hardware Benchmark Runner for MetaFlux-Core.

Enforces:
1. Pure GPU hardware timing: CPU verification is strictly isolated and never
   included in compute throughput (TFLOP/s / GB/s) calculations.
2. Single-test isolation: Each test runs independently in its own process.
   Mixed or cross-modal sweep testing is strictly prevented.
3. Safe DPM management: Session-level clock locking prevents rapid driver
   power-state thrashing and GPU SMU wedging.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Generator

# Repository root discovery
REPO_ROOT = Path(__file__).resolve().parents[1]
PRIVILEGE_HELPER = REPO_ROOT / "agent/skills/manage-host-privilege/scripts/host_privilege.py"
BUILD_DIR = REPO_ROOT / "tmp/build/dev"

# Import unified CPU+GPU power telemetry module
sys.path.insert(0, str(REPO_ROOT / "benchmark/common"))
try:
  from power_telemetry import (
      WorkloadTarget,
      PowerTelemetryMonitor,
      power_telemetry_session,
  )
except ImportError:
  from benchmark.common.power_telemetry import (
      WorkloadTarget,
      PowerTelemetryMonitor,
      power_telemetry_session,
  )


def read_sysfs(path: str) -> str:
  try:
    with open(path, "r", encoding="utf-8") as f:
      return f.read().strip()
  except Exception:
    return ""


def get_dpm_level() -> str:
  for card in ("card1", "card0"):
    lvl = read_sysfs(f"/sys/class/drm/{card}/device/power_dpm_force_performance_level")
    if lvl:
      return lvl
  return "unknown"


def get_sclk_info() -> str:
  for card in ("card1", "card0"):
    sclk = read_sysfs(f"/sys/class/drm/{card}/device/pp_dpm_sclk")
    if sclk:
      lines = sclk.splitlines()
      active = [l for l in lines if "*" in l]
      return active[0] if active else (lines[-1] if lines else "")
  return "unknown"


def get_gpu_busy() -> str:
  for card in ("card1", "card0"):
    busy = read_sysfs(f"/sys/class/drm/{card}/device/gpu_busy_percent")
    if busy:
      return f"{busy}%"
  return "unknown"


def set_dpm_level(level: str) -> bool:
  if not PRIVILEGE_HELPER.exists():
    return False
  cmd = [sys.executable, "-B", str(PRIVILEGE_HELPER), "driver", "dpm-set", level]
  try:
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return res.returncode == 0
  except Exception:
    return False


@contextlib.contextmanager
def dpm_session(keep_dpm: bool = False) -> Generator[None, None, None]:
  """Ensures DPM profile_peak is locked for the session without redundant toggling."""
  initial = get_dpm_level()
  changed = False

  if initial != "profile_peak":
    print(f"[*] Setting GPU DPM to profile_peak (current: {initial})...")
    if set_dpm_level("profile_peak"):
      changed = True
      time.sleep(0.05)  # Settle time for SMU frequency ramp
    else:
      print("[!] Warning: Failed to set profile_peak via host_privilege helper; continuing.")

  # Export environment flag so child C++ processes do not toggle DPM
  os.environ["MF_DPM_NO_TOGGLE"] = "1"
  os.environ["MF_DPM_PRESERVE"] = "1"

  try:
    yield
  finally:
    if changed and not keep_dpm:
      print("[*] Restoring GPU DPM to auto...")
      set_dpm_level("auto")


def print_header(title: str) -> None:
  print("=" * 68)
  print(f"  MetaFlux Standard Hardware Benchmark: {title}")
  print("=" * 68)


def check_kfd() -> bool:
  kfd = Path("/dev/kfd")
  if not kfd.exists() or not os.access(kfd, os.R_OK | os.W_OK):
    print("[!] ERROR: /dev/kfd is not accessible. Run inside appropriate environment.")
    return False
  return True


def cmd_status(_args: argparse.Namespace) -> int:
  print_header("Hardware & Platform Pre-Flight Status")
  print(f"  Target Architecture : AMD RDNA3 (gfx1103, Radeon 780M APU)")
  print(f"  KFD Driver Node     : {'Available (/dev/kfd accessible)' if check_kfd() else 'UNAVAILABLE'}")
  print(f"  Power DPM State     : {get_dpm_level()}")
  print(f"  Current SCLK Active : {get_sclk_info()}")
  print(f"  GPU Busy Load       : {get_gpu_busy()}")
  p_val, p_source = PowerTelemetryMonitor.read_instantaneous_power()
  if p_val is not None:
    print(f"  Package Power (PPT) : {p_val:.2f} W ({p_source})")
  else:
    print(f"  Package Power (PPT) : Unavailable ({p_source})")
  print(f"  Build Directory     : {BUILD_DIR}")
  print("=" * 68)
  return 0


def cmd_gemm(args: argparse.Namespace) -> int:
  if not check_kfd():
    return 1

  bin_path = BUILD_DIR / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_amdgpu_rdna3_kfd_direct_gemm_placement_benchmark"
  hsaco_path = Path(args.hsaco) if args.hsaco else (BUILD_DIR / "benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco")

  if not bin_path.exists() or not hsaco_path.exists():
    print(f"[!] Benchmark binary ({bin_path}) or hsaco ({hsaco_path}) missing. Run ninja first.")
    return 1

  shape_map = {
      "4096": "4096",
      "llama": "llama",
      "8192": "8192",
  }
  shape_key = shape_map.get(args.shape.lower(), args.shape)

  print_header(f"Single GEMM Isolated Benchmark [{shape_key} | {args.placement}]")
  print(f"  Hardware State     : DPM={get_dpm_level()} | SCLK={get_sclk_info()} | Busy={get_gpu_busy()}")
  print(f"  Benchmark Target   : Shape={shape_key}, Placement={args.placement}, Runs={args.runs}")
  if args.placement == "gpu-stage":
    print("  [NOTE] 'gpu-stage' placement is deprecated; use 'operands' for canonical zero-overhead execution")
  print(f"  Isolation Policy   : Standalone single-target execution, zero mixed sweeps")
  print("-" * 68)

  cmd = [
      str(bin_path),
      str(hsaco_path),
      "gemm_wmma",
      str(args.runs),
      shape_key,
      args.placement,
  ]

  # Target workload classification:
  # 'gpu-stage' coordinates CPU copy staging + GPU dispatch; other placements are pure GPU.
  workload = WorkloadTarget.COLLABORATIVE if args.placement == "gpu-stage" else WorkloadTarget.GPU_ONLY
  if getattr(args, "workload", None) == "cpu":
    workload = WorkloadTarget.CPU_ONLY
  elif getattr(args, "workload", None) == "collab":
    workload = WorkloadTarget.COLLABORATIVE

  flops_per_iter = 0.0
  if shape_key == "4096":
    flops_per_iter = 2.0 * (4096.0 ** 3)
  elif shape_key == "8192":
    flops_per_iter = 2.0 * (8192.0 ** 3)
  elif shape_key == "llama":
    flops_per_iter = 2.0 * 4096.0 * 11008.0 * 4096.0
  total_flops = flops_per_iter * args.runs

  monitor = None
  report = None
  with dpm_session(keep_dpm=args.keep_dpm):
    if not args.no_power:
      monitor = PowerTelemetryMonitor(workload_target=workload)
      monitor.start()
    res = subprocess.run(cmd, check=False)
    if monitor:
      report = monitor.stop()

  if report:
    print(report.format_banner(total_flops=total_flops))

  print("-" * 68)
  print(f"  Status: {'CLEAN PASS' if res.returncode == 0 else 'FAILED (code ' + str(res.returncode) + ')'}")
  print("=" * 68)
  return res.returncode


def cmd_attention(args: argparse.Namespace) -> int:
  if not check_kfd():
    return 1

  bin_path = BUILD_DIR / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_amdgpu_rdna3_kfd_direct_paged_attention_placement_benchmark"
  if not bin_path.exists():
    print(f"[!] Benchmark binary missing: {bin_path}. Run ninja first.")
    return 1

  print_header(f"Single PagedAttention Isolated Benchmark [{args.placement}]")
  print(f"  Hardware State     : DPM={get_dpm_level()} | SCLK={get_sclk_info()} | Busy={get_gpu_busy()}")
  print(f"  Benchmark Target   : PagedAttention GQA Decode, Placement={args.placement}, Runs={args.runs}")
  print(f"  Isolation Policy   : Standalone single-target execution, zero mixed sweeps")
  print("-" * 68)

  cmd = [
      str(bin_path),
      str(args.runs),
      args.placement,
  ]

  workload = WorkloadTarget.GPU_ONLY
  if getattr(args, "workload", None) == "cpu":
    workload = WorkloadTarget.CPU_ONLY
  elif getattr(args, "workload", None) == "collab":
    workload = WorkloadTarget.COLLABORATIVE

  monitor = None
  report = None
  with dpm_session(keep_dpm=args.keep_dpm):
    if not args.no_power:
      monitor = PowerTelemetryMonitor(workload_target=workload)
      monitor.start()
    res = subprocess.run(cmd, check=False)
    if monitor:
      report = monitor.stop()

  if report:
    print(report.format_banner())

  print("-" * 68)
  print(f"  Status: {'CLEAN PASS' if res.returncode == 0 else 'FAILED (code ' + str(res.returncode) + ')'}")
  print("=" * 68)
  return res.returncode


def cmd_mem_bw(args: argparse.Namespace) -> int:
  if not check_kfd():
    return 1

  bin_path = BUILD_DIR / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark"
  hsaco_path = BUILD_DIR / "benchmark/amdgpu_rdna3_kfd_direct/mem_bw_direct_stream.hsaco"
  if not bin_path.exists() or not hsaco_path.exists():
    print(f"[!] Memory benchmark binary or hsaco missing in {BUILD_DIR}. Run ninja first.")
    return 1

  print_header(f"Single Memory Streaming Isolated Benchmark [{args.tier}]")
  print(f"  Hardware State     : DPM={get_dpm_level()} | SCLK={get_sclk_info()} | Busy={get_gpu_busy()}")
  print(f"  Benchmark Target   : Memory Tier={args.tier}")
  print(f"  Isolation Policy   : Standalone single-target execution, zero mixed sweeps")
  print("-" * 68)

  cmd = [
      str(bin_path),
      str(hsaco_path),
      args.tier,
  ]

  workload = WorkloadTarget.GPU_ONLY
  if getattr(args, "workload", None) == "cpu":
    workload = WorkloadTarget.CPU_ONLY
  elif getattr(args, "workload", None) == "collab":
    workload = WorkloadTarget.COLLABORATIVE

  monitor = None
  report = None
  with dpm_session(keep_dpm=args.keep_dpm):
    if not args.no_power:
      monitor = PowerTelemetryMonitor(workload_target=workload)
      monitor.start()
    res = subprocess.run(cmd, check=False)
    if monitor:
      report = monitor.stop()

  if report:
    print(report.format_banner())

  print("-" * 68)
  print(f"  Status: {'CLEAN PASS' if res.returncode == 0 else 'FAILED (code ' + str(res.returncode) + ')'}")
  print("=" * 68)
  return res.returncode


def cmd_cpu(args: argparse.Namespace) -> int:
  bin_name = (
      f"bench_cpu_{args.bench}_throughput"
      if args.bench != "dispatch"
      else "bench_cpu_executor_dispatch_latency"
  )
  bin_path = BUILD_DIR / f"benchmark/cpu_backend/{bin_name}"
  if not bin_path.exists():
    print(f"[!] CPU benchmark binary missing: {bin_path}. Run ninja first.")
    return 1

  print_header(f"Single CPU Backend Isolated Benchmark [{args.bench}]")
  print(f"  Benchmark Target   : CPU Backend {args.bench}")
  print(f"  Workload Mode      : CPU-Only (Package Power Tracking)")
  print("-" * 68)

  monitor = None
  report = None
  if not args.no_power:
    monitor = PowerTelemetryMonitor(workload_target=WorkloadTarget.CPU_ONLY)
    monitor.start()

  res = subprocess.run([str(bin_path)], check=False)
  if monitor:
    report = monitor.stop()

  if report:
    print(report.format_banner())

  print("-" * 68)
  print(f"  Status: {'CLEAN PASS' if res.returncode == 0 else 'FAILED (code ' + str(res.returncode) + ')'}")
  print("=" * 68)
  return res.returncode


def cmd_list(_args: argparse.Namespace) -> int:
  print_header("Available Standardized Single Benchmarks")
  print("""
  1. Matrix Multiplication (GEMM):
     - gemm --shape 4096 --placement operands    (Prefill QKV 4096^3, operands placement)
     - gemm --shape llama --placement operands   (LLaMA-7B MLP Up/Gate, operands placement)
     - gemm --shape 8192 --placement operands    (Extreme Square 8192^3, operands placement)
     Placements available: operands (L2 cached, canonical), carveout, host (GTT), gpu-stage [deprecated]

  2. PagedAttention GQA Decode:
     - attention --placement host                (Production GTT KV cache placement)
     - attention --placement carveout            (Carveout KV cache comparison)

  3. Pure Physical Memory Streaming:
     - mem-bw --tier dram                       (DDR5 DRAM physical streaming peak)
     - mem-bw --tier l2                         (2048 KiB on-chip L2 crossbar punch-through)

  4. CPU Backend Execution:
     - cpu --bench elementwise                  (Vectorized CPU elementwise throughput)
     - cpu --bench layernorm                    (CPU LayerNorm throughput)
     - cpu --bench dispatch                     (Zero-overhead CPU dispatch latency)

  All benchmarks record unified CPU+GPU package power telemetry (PPT) in real time.
""")
  print("=" * 68)
  return 0


def main() -> int:
  parser = argparse.ArgumentParser(
      description="MetaFlux Standardized Hardware Benchmark Runner with Power Telemetry",
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument("--keep-dpm", action="store_true", help="Keep DPM state at profile_peak after completion")
  parser.add_argument("--no-power", action="store_true", help="Disable real-time CPU+GPU power telemetry sampling")
  parser.add_argument("--workload", choices=["gpu", "cpu", "collab"], default="gpu",
                      help="Workload classification for power attribution (default: gpu)")
  subparsers = parser.add_subparsers(dest="subcommand", required=True)

  # status
  p_status = subparsers.add_parser("status", help="Inspect GPU power, clocks, and platform pre-flight status")
  p_status.set_defaults(func=cmd_status)

  # list
  p_list = subparsers.add_parser("list", help="List all standardized single-target benchmarks")
  p_list.set_defaults(func=cmd_list)

  # gemm
  p_gemm = subparsers.add_parser("gemm", help="Run a single isolated GEMM benchmark")
  p_gemm.add_argument("--shape", choices=["4096", "llama", "8192"], default="8192",
                      help="Matrix shape to benchmark (default: 8192)")
  p_gemm.add_argument("--placement", choices=["operands", "carveout", "host", "gpu-stage"], default="operands",
                      help="Buffer pool placement (operands: canonical zero-overhead L2 cached, carveout: VRAM, host: GTT, gpu-stage: [deprecated] dynamic staging copy)")
  p_gemm.add_argument("--runs", type=int, default=15, help="Timed benchmark iterations (default: 15)")
  p_gemm.add_argument("--hsaco", type=str, default=None,
                      help="Path to custom HSACO kernel (default: gemm_wmma_pingpong.hsaco in build dir)")
  p_gemm.set_defaults(func=cmd_gemm)

  # attention
  p_attn = subparsers.add_parser("attention", help="Run a single isolated PagedAttention benchmark")
  p_attn.add_argument("--placement", choices=["host", "carveout"], default="host",
                      help="KV cache placement (default: host)")
  p_attn.add_argument("--runs", type=int, default=20, help="Timed benchmark iterations (default: 20)")
  p_attn.set_defaults(func=cmd_attention)

  # mem-bw
  p_mem = subparsers.add_parser("mem-bw", help="Run a single isolated memory bandwidth benchmark")
  p_mem.add_argument("--tier", choices=["dram", "l2"], default="dram",
                     help="Memory hierarchy tier (default: dram)")
  p_mem.set_defaults(func=cmd_mem_bw)

  # cpu
  p_cpu = subparsers.add_parser("cpu", help="Run a single isolated CPU backend benchmark")
  p_cpu.add_argument("--bench", choices=["elementwise", "layernorm", "dispatch"], default="elementwise",
                     help="CPU benchmark target (default: elementwise)")
  p_cpu.set_defaults(func=cmd_cpu)

  args = parser.parse_args()
  return args.func(args)


if __name__ == "__main__":
  sys.exit(main())

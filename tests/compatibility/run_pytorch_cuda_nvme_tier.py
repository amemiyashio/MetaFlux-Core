#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 E2E gate for automatic 3-tier L1/L2/NVMe auto-tiering,
VK_EXT_external_memory_host zero-copy pinned memory, async GPU batching, and FP16/BF16 ReLU + MSE."""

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
    r"(?:\s+l2_pool_hits=(?P<l2_pool_hits>\d+)\s+l2_pool_misses=(?P<l2_pool_misses>\d+)"
    r"\s+l2_pool_recycles=(?P<l2_pool_recycles>\d+)\s+l3_prefetch_hits=(?P<l3_prefetch_hits>\d+)"
    r"\s+l3_prefetch_enqueued=(?P<l3_prefetch_enqueued>\d+)\s+l3_prefetch_cancels=(?P<l3_prefetch_cancels>\d+))?"
    r"(?:\s+l3_prefetch_queued_evicts=(?P<l3_prefetch_queued_evicts>\d+))?"
    r"(?:\s+async_spills=(?P<async_spills>\d+)\s+async_spill_reclaims=(?P<async_spill_reclaims>\d+)"
    r"\s+zero_sync_evicts=(?P<zero_sync_evicts>\d+))?"
    r"(?:\s+l3_load_skips=(?P<l3_load_skips>\d+))?"
)
STAGED_SRC_RE = re.compile(r"staged-host-source-operations=(?P<count>\d+)")
STAGED_DST_RE = re.compile(r"staged-host-destination-operations=(?P<count>\d+)")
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
    torch.manual_seed(42)

    # 1. Verify live NVMe-backed virtual capacity via cuMemGetInfo / torch.cuda.mem_get_info().
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if total_bytes <= 16 * 1024**3:
        raise AssertionError(
            f"expected NVMe-backed virtual total_bytes > 16 GiB, observed {total_bytes}"
        )
    if free_bytes <= 0 or free_bytes > total_bytes:
        raise AssertionError(f"invalid mem_get_info: free={free_bytes} total={total_bytes}")

    # 2. Oversubscribed 3-tier NVMe compute: 20 x 16 MiB FP16 weight matrices = 320 MiB
    #    against bounded 32 MiB L1 (10x overcommit) and 64 MiB Zero-Copy L2 (5x thrash).
    num_layers = 20
    batch_tokens = 256
    in_dim = 4096
    out_dim = 2048
    weights_cpu: list[torch.Tensor] = []
    weights_gpu: list[torch.Tensor] = []
    for layer_idx in range(num_layers):
        g = torch.Generator().manual_seed(1000 + layer_idx)
        w = (torch.randn(out_dim, in_dim, generator=g, dtype=torch.float32) * 0.02).to(torch.float16)
        weights_cpu.append(w)
        weights_gpu.append(w.cuda())

    x_cpu = (torch.randn(batch_tokens, in_dim, dtype=torch.float32) * 0.5).to(torch.float16)
    x_gpu = x_cpu.cuda()
    torch.cuda.synchronize()

    # Sweep 1: cold restore from L3 NVMe -> L2 Zero-Copy -> GPU CoopMat FP16 GEMM.
    max_err_sweep1 = 0.0
    t0 = time.perf_counter()
    for i in range(num_layers):
        y_gpu = F.linear(x_gpu, weights_gpu[i])
        y_ref = F.linear(x_cpu.float(), weights_cpu[i].float())
        err = float((y_gpu.float().cpu() - y_ref).abs().max().item())
        if err > 5e-2:
            raise AssertionError(f"sweep1 layer {i} FP16 mismatch: err={err}")
        if err > max_err_sweep1:
            max_err_sweep1 = err
    torch.cuda.synchronize()
    sweep1_ms = (time.perf_counter() - t0) * 1000.0

    # Sweep 2: pure GPU pipelined pass (all 20 layers) — proves clean read-only NVMe
    # evictions (0-byte writeback) + sustained 3-tier NVMe streaming throughput.
    t1 = time.perf_counter()
    outputs_s2: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(num_layers):
            outputs_s2.append(F.linear(x_gpu, weights_gpu[i]))
    torch.cuda.synchronize()
    sweep2_ms = (time.perf_counter() - t1) * 1000.0

    max_err_sweep2 = 0.0
    for i in range(num_layers):
        y_ref = F.linear(x_cpu.float(), weights_cpu[i].float())
        err = float((outputs_s2[i].float().cpu() - y_ref).abs().max().item())
        if err > 5e-2:
            raise AssertionError(f"sweep2 layer {i} FP16 mismatch: err={err}")
        if err > max_err_sweep2:
            max_err_sweep2 = err

    sweep2_flops = float(num_layers) * 2.0 * batch_tokens * out_dim * in_dim
    sweep2_tflops = (sweep2_flops / 1e12) / (sweep2_ms / 1000.0)
    sweep2_weight_gb_s = (num_layers * out_dim * in_dim * 2.0 / 1e9) / (sweep2_ms / 1000.0)

    # Hot-layer Zipfian reuse: repeatedly touch layers 0 & 1 to trigger L2 -> L1 promotion.
    with torch.no_grad():
        for _ in range(4):
            _ = F.linear(x_gpu, weights_gpu[0])
            _ = F.linear(x_gpu, weights_gpu[1])
    torch.cuda.synchronize()

    # Release oversubscribed weights before steady-state L1 GEMM benchmark.
    del outputs_s2
    del weights_gpu
    del weights_cpu
    del x_gpu
    torch.cuda.empty_cache()

    # 3. Steady-state L1-resident FP16 2048^3 GEMM throughput benchmark.
    m = k = n = 2048
    a_gemm = (torch.randn(m, k, dtype=torch.float32) * 0.05).to(device="cuda", dtype=torch.float16)
    b_gemm = (torch.randn(k, n, dtype=torch.float32) * 0.05).to(device="cuda", dtype=torch.float16)
    with torch.no_grad():
        for _ in range(3):
            _ = torch.matmul(a_gemm, b_gemm)
        torch.cuda.synchronize()
        gemm_iters = 10
        tg0 = time.perf_counter()
        for _ in range(gemm_iters):
            c_gemm = torch.matmul(a_gemm, b_gemm)
        torch.cuda.synchronize()
        gemm_ms = (time.perf_counter() - tg0) * 1000.0 / gemm_iters
    gemm_tflops = (2.0 * m * n * k / 1e12) / (gemm_ms / 1000.0)
    del a_gemm, b_gemm, c_gemm

    # 4. Zero-copy pinned host memory (cuMemHostAlloc -> memfd -> VK_EXT_external_memory_host).
    pin_src = torch.randn(1024, 1024, dtype=torch.float32).pin_memory()
    assert pin_src.is_pinned(), "expected pin_src.is_pinned() == True"
    pin_dst = torch.empty(1024, 1024, dtype=torch.float32).pin_memory()
    assert pin_dst.is_pinned(), "expected pin_dst.is_pinned() == True"
    gpu_from_pin = pin_src.to("cuda", non_blocking=True)
    gpu_relu = F.relu(gpu_from_pin)
    pin_dst.copy_(gpu_relu, non_blocking=True)
    torch.cuda.synchronize()
    pin_err = float((pin_dst - F.relu(pin_src)).abs().max().item())
    if pin_err != 0.0:
        raise AssertionError(f"pinned memory zero-copy roundtrip mismatch: err={pin_err}")
    del pin_src, pin_dst, gpu_from_pin, gpu_relu

    # 5. Vision F.relu (FP32 / FP16 / BF16) + F.mse_loss fwd+bwd parity & ResBlock AdamW training.
    relu_mse_errors: dict[str, dict[str, float]] = {}
    for label, dt, tol in [
        ("fp32", torch.float32, 1e-5),
        ("fp16", torch.float16, 2e-2),
        ("bf16", torch.bfloat16, 1e-1),
    ]:
        x_base = torch.randn(4, 16, 16, 16, dtype=torch.float32)
        t_base = torch.randn(4, 16, 16, 16, dtype=torch.float32)

        xc = x_base.clone().detach().requires_grad_(True)
        yc = F.relu(xc)
        lc = F.mse_loss(yc, t_base)
        lc.backward()

        xg = x_base.to(device="cuda", dtype=dt).detach().requires_grad_(True)
        tg = t_base.to(device="cuda", dtype=dt)
        yg = F.relu(xg)
        lg = F.mse_loss(yg, tg)
        lg.backward()
        torch.cuda.synchronize()

        ey = float((yg.detach().float().cpu() - yc.detach()).abs().max().item())
        el = abs(float(lg.detach().float().cpu().item()) - float(lc.detach().item()))
        eg = float((xg.grad.detach().float().cpu() - xc.grad.detach()).abs().max().item())
        if not (ey < tol and el < tol and eg < tol):
            raise AssertionError(
                f"relu+mse {label} mismatch: ey={ey} el={el} eg={eg} tol={tol}"
            )
        relu_mse_errors[label] = {"relu_err": ey, "mse_loss_err": el, "grad_err": eg}

    class VisionReluResBlock(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(c, c, 3, padding=1)
            self.c2 = nn.Conv2d(c, c, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(x + self.c2(F.relu(self.c1(x))))

    model = VisionReluResBlock(32).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    xin = torch.randn(2, 32, 16, 16).cuda()
    tgt = torch.randn(2, 32, 16, 16).cuda()
    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        loss = F.mse_loss(model(xin), tgt)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
    if not (losses[-1] < losses[0]):
        raise AssertionError(f"VisionReluResBlock MSE loss did not decrease: {losses}")

    print(
        json.dumps(
            {
                "mem_get_info_gib": {
                    "free": round(free_bytes / (1024**3), 2),
                    "total": round(total_bytes / (1024**3), 2),
                },
                "oversubscribed_nvme_3tier": {
                    "layers": num_layers,
                    "weights_mib": num_layers * out_dim * in_dim * 2 // (1024 * 1024),
                    "sweep1_ms": round(sweep1_ms, 2),
                    "sweep1_max_err": max_err_sweep1,
                    "sweep2_ms": round(sweep2_ms, 2),
                    "sweep2_max_err": max_err_sweep2,
                    "sweep2_tflops": round(sweep2_tflops, 2),
                    "sweep2_weight_gb_s": round(sweep2_weight_gb_s, 2),
                },
                "gemm_2048_fp16": {
                    "ms": round(gemm_ms, 2),
                    "tflops": round(gemm_tflops, 2),
                },
                "pinned_zero_copy_err": pin_err,
                "relu_mse_errors": relu_mse_errors,
                "vision_resblock_mse_losses": [round(v, 4) for v in losses],
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    import torch

    cudnn_lib = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cudnn" / "lib"

    # Place NVMe store + short UNIX socket inside repo tmp/ so it resides on real NVMe storage.
    repo_tmp = Path.cwd() / "tmp"
    repo_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mf-nvme-e2e-", dir=str(repo_tmp)) as temporary:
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
        daemon_env["METAFLUX_NVME_TIER_L2_MIB"] = "64"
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
                f"PyTorch NVMe 3-tier E2E application failed ({result.returncode}):\n"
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
            raise RuntimeError(f"missing cuda-nvme-tier telemetry in daemon log:\n{daemon_output[-4000:]}")
        tier_stats = {
            k: int(v) for k, v in tier_match.groupdict().items() if k != "session" and v is not None
        }

        if vk_hits < 100:
            raise RuntimeError(f"expected >= 100 MF_VULKAN_EXECUTION dispatches, observed {vk_hits}")
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if tier_stats["l3_spills"] <= 0 or tier_stats["l3_loads"] <= 0:
            raise RuntimeError(f"expected live L3 NVMe spills and loads, observed {tier_stats}")
        if tier_stats["l3_clean_evicts"] <= 0:
            raise RuntimeError(
                f"expected clean 0-byte read-only NVMe evictions, observed {tier_stats}"
            )
        if tier_stats["l2_hits"] <= 0 or tier_stats["l1_hits"] <= 0:
            raise RuntimeError(f"expected L1 and L2 zero-copy hits, observed {tier_stats}")
        if tier_stats["l1_promotions"] <= 0:
            raise RuntimeError(f"expected Zipfian L2->L1 promotion, observed {tier_stats}")
        if tier_stats["l2_zc_imports"] <= 0:
            raise RuntimeError(
                f"expected VK_EXT_external_memory_host zero-copy L2 imports, observed {tier_stats}"
            )
        staged_src_m = STAGED_SRC_RE.search(daemon_output)
        staged_dst_m = STAGED_DST_RE.search(daemon_output)
        staged_src_ops = int(staged_src_m.group("count")) if staged_src_m else 0
        staged_dst_ops = int(staged_dst_m.group("count")) if staged_dst_m else 0
        if staged_src_ops <= 0 or staged_dst_ops <= 0:
            raise RuntimeError(
                f"expected persistent shared-memfd pin_memory H2D/D2H transfers, "
                f"observed src={staged_src_ops} dst={staged_dst_ops}"
            )
        if tier_stats["async_launches"] <= 0 or tier_stats["async_launches"] <= tier_stats["async_flushes"]:
            raise RuntimeError(
                f"expected multi-kernel async GPU batching (launches > flushes), observed {tier_stats}"
            )
        if tier_stats.get("l2_pool_hits", 0) <= 0 or tier_stats.get("l2_pool_recycles", 0) <= 0:
            raise RuntimeError(
                f"expected L2SlabPool reuse (l2_pool_hits > 0, l2_pool_recycles > 0), observed {tier_stats}"
            )
        if tier_stats.get("l3_prefetch_hits", 0) <= 0:
            raise RuntimeError(
                f"expected sequential async NVMe lookahead prefetch hits > 0, observed {tier_stats}"
            )
        if tier_stats.get("zero_sync_evicts", 0) <= 0:
            raise RuntimeError(
                f"expected zero-sync unpinned evictions > 0, observed {tier_stats}"
            )

        payload["vulkan_dispatches"] = vk_hits
        payload["cpu_fallbacks"] = cpu_hits
        payload["loaded_modules"] = loaded_modules
        payload["daemon_nvme_tier"] = tier_stats
        payload["pinned_memfd_ops"] = {"h2d": staged_src_ops, "d2h": staged_dst_ops}
        print(json.dumps(payload, indent=2))
        return 0


def main() -> int:
    args = parse_args()
    if args.application:
        return run_application()
    return run_harness(args)


if __name__ == "__main__":
    raise SystemExit(main())

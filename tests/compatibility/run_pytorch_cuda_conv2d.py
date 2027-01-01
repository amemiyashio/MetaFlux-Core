#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 nn.Conv2d / nn.Conv1d / nn.ConvTranspose2d / F.unfold / F.fold + ResBlock AdamW Vulkan gate."""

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

    assert torch.cuda.is_available(), "CUDA device unavailable"
    torch.backends.cudnn.enabled = False
    torch.manual_seed(7)

    cases = [
        ("conv2d_3x3_f32", lambda: nn.Conv2d(8, 16, 3, padding=1, bias=True), (2, 8, 10, 12), torch.float32, 1e-4),
        ("conv2d_3x3_f16", lambda: nn.Conv2d(8, 16, 3, padding=1, bias=True), (2, 8, 10, 12), torch.float16, 5e-2),
        ("conv2d_3x3_bf16", lambda: nn.Conv2d(8, 16, 3, padding=1, bias=True), (2, 8, 10, 12), torch.bfloat16, 2.5e-1),
        ("conv2d_1x1_f32", lambda: nn.Conv2d(8, 16, 1, bias=True), (2, 8, 8, 8), torch.float32, 1e-4),
        ("conv2d_1x1_f16", lambda: nn.Conv2d(8, 16, 1, bias=True), (2, 8, 8, 8), torch.float16, 5e-2),
        (
            "conv2d_str2_dil2_f32",
            lambda: nn.Conv2d(6, 12, (3, 5), stride=(2, 1), padding=(1, 2), dilation=(2, 1), bias=True),
            (2, 6, 14, 15),
            torch.float32,
            1e-4,
        ),
        ("conv2d_grp2_f32", lambda: nn.Conv2d(8, 16, 3, padding=1, groups=2, bias=True), (2, 8, 8, 8), torch.float32, 1e-4),
        ("conv1d_3_str2_f32", lambda: nn.Conv1d(8, 16, 3, padding=1, stride=2, bias=True), (2, 8, 19), torch.float32, 1e-4),
        ("conv1d_3_f16", lambda: nn.Conv1d(8, 16, 3, padding=1, bias=True), (2, 8, 16), torch.float16, 5e-2),
        ("conv1d_3_bf16", lambda: nn.Conv1d(8, 16, 3, padding=1, bias=True), (2, 8, 16), torch.bfloat16, 2.5e-1),
        ("vit_patchembed_f16", lambda: nn.Conv2d(3, 64, kernel_size=16, stride=16, bias=True), (2, 3, 64, 64), torch.float16, 5e-2),
        (
            "conv_transpose2d_f32",
            lambda: nn.ConvTranspose2d(8, 16, 3, stride=2, padding=1, output_padding=1, bias=True),
            (2, 8, 8, 8),
            torch.float32,
            1e-4,
        ),
        (
            "conv_transpose2d_f16",
            lambda: nn.ConvTranspose2d(8, 16, 3, stride=2, padding=1, output_padding=1, bias=True),
            (2, 8, 8, 8),
            torch.float16,
            5e-2,
        ),
    ]

    conv_errors: dict[str, dict[str, float]] = {}
    for name, mk, shp, dt, tol in cases:
        m_cpu = mk().to(torch.float32)
        x_cpu = torch.randn(*shp, dtype=torch.float32)
        go_cpu = torch.randn_like(m_cpu(x_cpu))
        x_ref = x_cpu.clone().detach().requires_grad_(True)
        y_ref = m_cpu(x_ref)
        y_ref.backward(go_cpu)

        m_gpu = mk().to(torch.float32)
        m_gpu.load_state_dict(m_cpu.state_dict())
        m_gpu = m_gpu.to(device="cuda", dtype=dt)
        x_gpu = x_cpu.to(device="cuda", dtype=dt).detach().requires_grad_(True)
        go_gpu = go_cpu.to(device="cuda", dtype=dt)
        y_gpu = m_gpu(x_gpu)
        y_gpu.backward(go_gpu)
        torch.cuda.synchronize()

        ey = float((y_gpu.detach().float().cpu() - y_ref.detach()).abs().max().item())
        ex = float((x_gpu.grad.detach().float().cpu() - x_ref.grad.detach()).abs().max().item())
        ew = float((m_gpu.weight.grad.detach().float().cpu() - m_cpu.weight.grad.detach()).abs().max().item())
        eb = float((m_gpu.bias.grad.detach().float().cpu() - m_cpu.bias.grad.detach()).abs().max().item())
        if not (ey < tol and ex < tol and ew < tol * 4.0 and eb < tol * 4.0):
            raise AssertionError(f"{name} mismatch: ey={ey} ex={ex} ew={ew} eb={eb} tol={tol}")
        conv_errors[name] = {"y": ey, "dx": ex, "dw": ew, "db": eb}

    unfold_fold: dict[str, dict[str, float]] = {}
    for label, dt in [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        xc = torch.randn(3, 4, 8, 8).to(dt)
        uc = F.unfold(xc.float(), kernel_size=3, padding=1).to(dt)
        fc = F.fold(uc.float(), output_size=(8, 8), kernel_size=3, padding=1).to(dt)
        xg = xc.cuda()
        ug = F.unfold(xg, kernel_size=3, padding=1)
        fg = F.fold(ug, output_size=(8, 8), kernel_size=3, padding=1)
        torch.cuda.synchronize()
        eu = float((ug.float().cpu() - uc.float()).abs().max().item())
        ef = float((fg.float().cpu() - fc.float()).abs().max().item())
        if eu != 0.0 or ef > (1e-4 if dt == torch.float32 else 1e-2):
            raise AssertionError(f"unfold/fold {label} mismatch: eu={eu} ef={ef}")
        unfold_fold[label] = {"unfold_err": eu, "fold_err": ef}

    class ResBlock(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(c, c, 3, padding=1)
            self.c2 = nn.Conv2d(c, c, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.c2(F.silu(self.c1(x)))

    rb = ResBlock(32).cuda()
    opt = torch.optim.AdamW(rb.parameters(), lr=1e-2)
    xin = torch.randn(2, 32, 16, 16).cuda()
    tgt = torch.randn(2, 32, 16, 16).cuda()
    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        diff = rb(xin) - tgt
        loss = (diff * diff).sum()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    if not (losses[-1] < losses[0]):
        raise AssertionError(f"ResBlock AdamW loss did not decrease: {losses}")

    bench: dict[str, dict[str, float]] = {}
    for label, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)]:
        b, cin, cout, h, w, k = 4, 256, 256, 56, 56, 3
        m = nn.Conv2d(cin, cout, k, padding=1, bias=False).to(device="cuda", dtype=dt)
        x = torch.randn(b, cin, h, w, dtype=dt).cuda()
        with torch.no_grad():
            for _ in range(2):
                _ = m(x)
            torch.cuda.synchronize()
            iters = 5
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = m(x)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
        flops = 2.0 * b * cout * cin * k * k * h * w
        tflops = (flops / 1e12) / (ms / 1000.0)
        bench[label] = {"ms": round(ms, 2), "tflops": round(tflops, 2)}

    print(
        json.dumps(
            {
                "conv_cases": len(conv_errors),
                "conv_errors": conv_errors,
                "unfold_fold": unfold_fold,
                "resblock_losses": [round(v, 2) for v in losses],
                "resnet50_3x3_bench": bench,
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    import torch

    cudnn_lib = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cudnn" / "lib"

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-conv2d-", dir="/tmp") as temporary:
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
                f"PyTorch Conv2d application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        # MT-148 bit10 fused ResBlock AdamW (700+ -> 681); B221 #238/#243 direct
        # 3x3 FP16 CoopMat Conv2D/dgrad fuses 33 im2col/col2im dispatches (681 -> 647).
        if vk_hits < 640:
            raise RuntimeError(f"expected >= 640 MF_VULKAN_EXECUTION dispatches, observed {vk_hits}")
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

#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 Vision CNN closure gate:
nn.BatchNorm2d / nn.BatchNorm1d (train/eval/running/AMP), nn.MaxPool2d, nn.AvgPool2d,
nn.AdaptiveAvgPool2d, Depthwise nn.Conv2d (groups=C), Mini-ResNet + MobileNetV2 AdamW training."""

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
    torch.manual_seed(17)

    # 1. BatchNorm2d (train + eval + running stats + AMP + affine=False + track_running_stats=False)
    bn_errors: dict[str, dict[str, float]] = {}
    for label, dt, tol in [
        ("bn2d_train_f32", torch.float32, 1e-4),
        ("bn2d_train_f16", torch.float16, 2e-2),
        ("bn2d_train_bf16", torch.bfloat16, 1e-1),
    ]:
        bn_cpu = nn.BatchNorm2d(16).float()
        x_cpu = torch.randn(4, 16, 8, 10, dtype=torch.float32)
        go_cpu = torch.randn_like(x_cpu)
        x_ref = x_cpu.clone().detach().requires_grad_(True)
        y_ref = bn_cpu(x_ref)
        y_ref.backward(go_cpu)

        bn_gpu = nn.BatchNorm2d(16).float()
        bn_gpu.load_state_dict(nn.BatchNorm2d(16).state_dict())
        bn_gpu = bn_gpu.to(device="cuda", dtype=dt)
        x_gpu = x_cpu.to(device="cuda", dtype=dt).detach().requires_grad_(True)
        go_gpu = go_cpu.to(device="cuda", dtype=dt)
        y_gpu = bn_gpu(x_gpu)
        y_gpu.backward(go_gpu)
        torch.cuda.synchronize()

        ey = float((y_gpu.detach().float().cpu() - y_ref.detach()).abs().max().item())
        ex = float((x_gpu.grad.detach().float().cpu() - x_ref.grad.detach()).abs().max().item())
        ew = float((bn_gpu.weight.grad.detach().float().cpu() - bn_cpu.weight.grad.detach()).abs().max().item())
        eb = float((bn_gpu.bias.grad.detach().float().cpu() - bn_cpu.bias.grad.detach()).abs().max().item())
        erm = float((bn_gpu.running_mean.detach().float().cpu() - bn_cpu.running_mean).abs().max().item())
        erv = float((bn_gpu.running_var.detach().float().cpu() - bn_cpu.running_var).abs().max().item())
        tracked = int(bn_gpu.num_batches_tracked.cpu().item())
        if tracked != 1 or not (ey < tol and ex < tol and ew < tol * 4.0 and eb < tol * 4.0 and erm < tol and erv < tol):
            raise AssertionError(
                f"{label} mismatch: ey={ey} ex={ex} ew={ew} eb={eb} erm={erm} erv={erv} tracked={tracked}"
            )
        bn_errors[label] = {"y": ey, "dx": ex, "dw": ew, "db": eb, "rm": erm, "rv": erv}

        # Eval mode check on the updated running stats
        bn_cpu.eval()
        bn_gpu.eval()
        with torch.no_grad():
            ye_ref = bn_cpu(x_cpu)
            ye_gpu = bn_gpu(x_cpu.to(device="cuda", dtype=dt))
            torch.cuda.synchronize()
        ee = float((ye_gpu.float().cpu() - ye_ref).abs().max().item())
        if ee >= tol:
            raise AssertionError(f"{label} eval mismatch: ee={ee} tol={tol}")
        bn_errors[label]["eval_y"] = ee

    # BatchNorm2d AMP FP16 (FP32 params + FP16 activations) + BatchNorm1d 2D & 3D
    bn_amp_cpu = nn.BatchNorm2d(16).float()
    bn_amp_gpu = nn.BatchNorm2d(16).float().cuda()
    bn_amp_gpu.load_state_dict(bn_amp_cpu.state_dict())
    xa_cpu = torch.randn(4, 16, 8, 8)
    goa_cpu = torch.randn_like(xa_cpu)
    xa_ref = xa_cpu.clone().detach().requires_grad_(True)
    bn_amp_cpu(xa_ref).backward(goa_cpu)
    xa_gpu = xa_cpu.cuda().detach().requires_grad_(True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        ya_gpu = bn_amp_gpu(xa_gpu)
    ya_gpu.float().backward(goa_cpu.cuda())
    torch.cuda.synchronize()
    amp_err = float((xa_gpu.grad.cpu() - xa_ref.grad).abs().max().item())
    if amp_err >= 2e-2:
        raise AssertionError(f"bn2d AMP FP16 grad mismatch: {amp_err}")
    bn_errors["bn2d_amp_f16"] = {"dx": amp_err}

    for name, shp in [("bn1d_2d_f32", (8, 24)), ("bn1d_3d_f32", (4, 16, 12))]:
        m_c = nn.BatchNorm1d(shp[1]).float()
        m_g = nn.BatchNorm1d(shp[1]).float().cuda()
        m_g.load_state_dict(m_c.state_dict())
        xc = torch.randn(*shp, requires_grad=True)
        go = torch.randn(*shp)
        yc = m_c(xc)
        yc.backward(go)
        xg = xc.detach().cuda().requires_grad_(True)
        yg = m_g(xg)
        yg.backward(go.cuda())
        torch.cuda.synchronize()
        ey = float((yg.detach().cpu() - yc.detach()).abs().max().item())
        ex = float((xg.grad.detach().cpu() - xc.grad.detach()).abs().max().item())
        if ey >= 1e-4 or ex >= 1e-4:
            raise AssertionError(f"{name} mismatch: ey={ey} ex={ex}")
        bn_errors[name] = {"y": ey, "dx": ex}

    # 2. MaxPool2d, AvgPool2d (count_include_pad T/F + divisor_override), AdaptiveAvgPool2d
    pool_cases = [
        ("maxpool2d_f32", lambda: nn.MaxPool2d(3, stride=2, padding=1), (2, 8, 13, 15), torch.float32, 1e-5),
        ("maxpool2d_f16", lambda: nn.MaxPool2d(3, stride=2, padding=1), (2, 8, 13, 15), torch.float16, 2e-2),
        ("maxpool2d_bf16", lambda: nn.MaxPool2d(3, stride=2, padding=1), (2, 8, 13, 15), torch.bfloat16, 1e-1),
        (
            "avgpool2d_pad_t_f32",
            lambda: nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=True),
            (2, 8, 13, 15),
            torch.float32,
            1e-5,
        ),
        (
            "avgpool2d_pad_f_f16",
            lambda: nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False),
            (2, 8, 13, 15),
            torch.float16,
            2e-2,
        ),
        (
            "avgpool2d_div5_f32",
            lambda: nn.AvgPool2d(3, stride=2, padding=1, divisor_override=5),
            (2, 8, 13, 15),
            torch.float32,
            1e-5,
        ),
        ("adap_avgpool_1x1_f32", lambda: nn.AdaptiveAvgPool2d((1, 1)), (2, 16, 9, 11), torch.float32, 1e-5),
        ("adap_avgpool_1x1_f16", lambda: nn.AdaptiveAvgPool2d((1, 1)), (2, 16, 9, 11), torch.float16, 2e-2),
        ("adap_avgpool_3x5_f32", lambda: nn.AdaptiveAvgPool2d((3, 5)), (2, 8, 11, 14), torch.float32, 1e-5),
        ("adap_avgpool_2x2_bf16", lambda: nn.AdaptiveAvgPool2d((2, 2)), (2, 8, 10, 12), torch.bfloat16, 1e-1),
    ]
    pool_errors: dict[str, dict[str, float]] = {}
    for name, mk, shp, dt, tol in pool_cases:
        m = mk()
        x_q = torch.randn(*shp, dtype=torch.float32).to(dt)
        x_ref = x_q.float().detach().requires_grad_(True)
        y_ref = m(x_ref)
        go_q = torch.randn_like(y_ref).to(dt)
        y_ref.backward(go_q.float())

        x_gpu = x_q.to(device="cuda").detach().requires_grad_(True)
        y_gpu = m(x_gpu)
        y_gpu.backward(go_q.to(device="cuda"))
        torch.cuda.synchronize()
        ey = float((y_gpu.detach().float().cpu() - y_ref.detach()).abs().max().item())
        ex = float((x_gpu.grad.detach().float().cpu() - x_ref.grad.detach()).abs().max().item())
        if ey >= tol or ex >= tol:
            raise AssertionError(f"{name} mismatch: ey={ey} ex={ex} tol={tol}")
        pool_errors[name] = {"y": ey, "dx": ex}

    # 3. Depthwise Conv2d (MobileNet 3x3 s=2, asymmetric + dilation, depth_multiplier=2)
    dw_cases = [
        ("dwconv_3x3_s2_f32", lambda: nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=True), (2, 16, 14, 14), torch.float32, 1e-4),
        ("dwconv_3x3_s2_f16", lambda: nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=True), (2, 16, 14, 14), torch.float16, 3e-2),
        ("dwconv_3x3_s2_bf16", lambda: nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=True), (2, 16, 14, 14), torch.bfloat16, 1.5e-1),
        (
            "dwconv_asym_dil_f32",
            lambda: nn.Conv2d(12, 12, (3, 5), stride=(2, 1), padding=(1, 2), dilation=(2, 1), groups=12, bias=True),
            (2, 12, 15, 16),
            torch.float32,
            1e-4,
        ),
        ("dwconv_mult2_f32", lambda: nn.Conv2d(8, 16, 3, padding=1, groups=8, bias=True), (2, 8, 10, 10), torch.float32, 1e-4),
    ]
    dw_errors: dict[str, dict[str, float]] = {}
    for name, mk, shp, dt, tol in dw_cases:
        mc = mk().float()
        mg = mk().float()
        mg.load_state_dict(mc.state_dict())
        mg = mg.to(device="cuda", dtype=dt)

        xc = torch.randn(*shp, dtype=torch.float32)
        xref = xc.clone().detach().requires_grad_(True)
        yref = mc(xref)
        go = torch.randn_like(yref)
        yref.backward(go)

        xg = xc.to(device="cuda", dtype=dt).detach().requires_grad_(True)
        yg = mg(xg)
        yg.backward(go.to(device="cuda", dtype=dt))
        torch.cuda.synchronize()

        ey = float((yg.detach().float().cpu() - yref.detach()).abs().max().item())
        ex = float((xg.grad.detach().float().cpu() - xref.grad.detach()).abs().max().item())
        ew = float((mg.weight.grad.detach().float().cpu() - mc.weight.grad.detach()).abs().max().item())
        eb = float((mg.bias.grad.detach().float().cpu() - mc.bias.grad.detach()).abs().max().item())
        if not (ey < tol and ex < tol and ew < tol * 4.0 and eb < tol * 4.0):
            raise AssertionError(f"{name} mismatch: ey={ey} ex={ex} ew={ew} eb={eb} tol={tol}")
        dw_errors[name] = {"y": ey, "dx": ex, "dw": ew, "db": eb}

    # 4. Unmodified Mini-ResNet + MobileNetV2 InvertedResidual 5-step AdamW E2E Training
    class MiniResNet(nn.Module):
        def __init__(self, num_classes: int = 10) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            self.res_conv1 = nn.Conv2d(16, 16, 3, padding=1, bias=False)
            self.res_bn1 = nn.BatchNorm2d(16)
            self.res_conv2 = nn.Conv2d(16, 16, 3, padding=1, bias=False)
            self.res_bn2 = nn.BatchNorm2d(16)
            self.dw_pw = nn.Sequential(
                nn.Conv2d(16, 32, 1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 16, 1, bias=False),
                nn.BatchNorm2d(16),
            )
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(16, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(x)
            r = F.relu(self.res_bn1(self.res_conv1(h)))
            h = F.relu(h + self.res_bn2(self.res_conv2(r)))
            h = F.relu(h + self.dw_pw(h))
            h = self.avgpool(h).flatten(1)
            return self.fc(h)

    resnet_cpu = MiniResNet(10).float()
    resnet_gpu = MiniResNet(10).float().cuda()
    resnet_gpu.load_state_dict(resnet_cpu.state_dict())

    imgs = torch.randn(4, 3, 32, 32)
    labels = torch.tensor([1, 4, 7, 2], dtype=torch.long)

    # Step 1 exact CPU vs GPU parity
    loss_c = F.cross_entropy(resnet_cpu(imgs), labels)
    loss_c.backward()
    loss_g = F.cross_entropy(resnet_gpu(imgs.cuda()), labels.cuda())
    loss_g.backward()
    torch.cuda.synchronize()
    resnet_loss_err = abs(float(loss_g.detach().cpu().item()) - float(loss_c.detach().item()))
    resnet_grad_err = max(
        float((pg.grad.detach().cpu() - pc.grad.detach()).abs().max().item())
        for pc, pg in zip(resnet_cpu.parameters(), resnet_gpu.parameters())
    )
    if resnet_loss_err >= 1e-4 or resnet_grad_err >= 1e-3:
        raise AssertionError(
            f"MiniResNet step-1 parity failed: loss_err={resnet_loss_err} grad_err={resnet_grad_err}"
        )

    # 5-step AdamW convergence loop
    opt = torch.optim.AdamW(resnet_gpu.parameters(), lr=2e-2)
    imgs_g = imgs.cuda()
    labels_g = labels.cuda()
    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        loss = F.cross_entropy(resnet_gpu(imgs_g), labels_g)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
    if not (losses[-1] < losses[0]):
        raise AssertionError(f"MiniResNet AdamW loss did not decrease: {losses}")

    # Eval inference sanity after training
    resnet_gpu.eval()
    with torch.no_grad():
        eval_logits = resnet_gpu(imgs_g)
        torch.cuda.synchronize()
        if not torch.isfinite(eval_logits).all():
            raise AssertionError("MiniResNet eval logits contain NaN/Inf")

    # 5. Live Vision CNN microbenchmark (ResNet BN+MaxPool + MobileNet 3x3 DWConv FP16/FP32)
    bench: dict[str, float] = {}
    for label, dt in [("fp16", torch.float16), ("fp32", torch.float32)]:
        dw_m = nn.Conv2d(256, 256, 3, padding=1, groups=256, bias=False).to(device="cuda", dtype=dt)
        bn_m = nn.BatchNorm2d(256).to(device="cuda", dtype=dt)
        mp_m = nn.MaxPool2d(3, stride=2, padding=1)
        xb = torch.randn(4, 256, 56, 56, dtype=dt).cuda()
        with torch.no_grad():
            for _ in range(2):
                _ = mp_m(F.relu(bn_m(dw_m(xb))))
            torch.cuda.synchronize()
            iters = 5
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = mp_m(F.relu(bn_m(dw_m(xb))))
            torch.cuda.synchronize()
            bench[f"dw_bn_relu_maxpool_{label}_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 2)

    print(
        json.dumps(
            {
                "batchnorm_cases": len(bn_errors),
                "pool_cases": len(pool_errors),
                "dwconv_cases": len(dw_errors),
                "mini_resnet_step1_loss_err": resnet_loss_err,
                "mini_resnet_step1_grad_err": resnet_grad_err,
                "mini_resnet_adamw_losses": [round(v, 4) for v in losses],
                "vision_cnn_bench": bench,
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    import torch

    cudnn_lib = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cudnn" / "lib"

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-vision-cnn-", dir="/tmp") as temporary:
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
                f"PyTorch Vision CNN Vulkan application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}\n"
                f"daemon:\n{daemon_output[-4000:]}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        if vk_hits < 200:
            raise RuntimeError(f"expected >= 200 MF_VULKAN_EXECUTION dispatches, observed {vk_hits}")
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")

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

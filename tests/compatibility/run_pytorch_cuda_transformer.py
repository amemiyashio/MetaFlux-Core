#!/usr/bin/env python3
"""Live stock PyTorch arbitrary-shape Transformer nn.Module Vulkan gate."""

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

    torch.manual_seed(42)

    # 1. Verify arbitrary-shape core Transformer primitives against CPU PyTorch oracle.
    op_errors: dict[str, float] = {}

    def check_op(name: str, cpu_out: torch.Tensor, gpu_out: torch.Tensor, tol: float) -> None:
        err = (cpu_out - gpu_out.cpu()).abs().max().item()
        op_errors[name] = err
        assert err <= tol, f"{name} error {err:.3e} > {tol:.3e}"

    with torch.no_grad():
        x64 = torch.randn(8, 64)
        w64 = torch.randn(64)
        b64 = torch.randn(64)
        check_op("ln_64_aff", F.layer_norm(x64, (64,), w64, b64, 1e-5),
                 F.layer_norm(x64.cuda(), (64,), w64.cuda(), b64.cuda(), 1e-5), 1e-5)
        check_op("ln_64_noaff", F.layer_norm(x64, (64,), None, None, 1e-5),
                 F.layer_norm(x64.cuda(), (64,), None, None, 1e-5), 1e-5)
        check_op("rms_64_aff", F.rms_norm(x64, (64,), w64, 1e-5),
                 F.rms_norm(x64.cuda(), (64,), w64.cuda(), 1e-5), 1e-5)

        x17 = torch.randn(4, 17)
        w17 = torch.randn(17)
        b17 = torch.randn(17)
        check_op("ln_17_aff", F.layer_norm(x17, (17,), w17, b17, 1e-5),
                 F.layer_norm(x17.cuda(), (17,), w17.cuda(), b17.cuda(), 1e-5), 1e-5)
        check_op("rms_17_noaff", F.rms_norm(x17, (17,), None, 1e-5),
                 F.rms_norm(x17.cuda(), (17,), None, 1e-5), 1e-5)

        x128 = torch.randn(8, 128)
        check_op("sm_8x64", F.softmax(x64, dim=-1), F.softmax(x64.cuda(), dim=-1), 1e-6)
        check_op("sm_8x128", F.softmax(x128, dim=-1), F.softmax(x128.cuda(), dim=-1), 1e-6)
        check_op("sm_4x17", F.softmax(x17, dim=-1), F.softmax(x17.cuda(), dim=-1), 1e-6)

        w_mm = torch.randn(64, 128)
        w_lin = torch.randn(128, 64)
        b_lin = torch.randn(128)
        check_op("mm_8x64_64x128", torch.matmul(x64, w_mm), torch.matmul(x64.cuda(), w_mm.cuda()), 1e-5)
        check_op("lin_8x64_128_nobias", F.linear(x64, w_lin, None),
                 F.linear(x64.cuda(), w_lin.cuda(), None), 1e-5)
        check_op("lin_8x64_128_bias", F.linear(x64, w_lin, b_lin),
                 F.linear(x64.cuda(), w_lin.cuda(), b_lin.cuda()), 1e-5)
        check_op("addmm_8x64_128", torch.addmm(b_lin, x64, w_mm),
                 torch.addmm(b_lin.cuda(), x64.cuda(), w_mm.cuda()), 1e-5)

    # 2. Full unmodified stock PyTorch nn.Module Transformer Block (Eager + CUDAGraph).
    class TransformerBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.inv_sqrt_d = 1.0 / math.sqrt(d_model)
            self.rms1 = nn.RMSNorm(d_model, eps=1e-5)
            self.q_proj = nn.Linear(d_model, d_model, bias=True)
            self.k_proj = nn.Linear(d_model, d_model, bias=True)
            self.v_proj = nn.Linear(d_model, d_model, bias=True)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
            self.gate_proj = nn.Linear(d_model, d_ff, bias=True)
            self.up_proj = nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_model, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.rms1(x)
            q = self.q_proj(h)
            k = self.k_proj(h)
            v = self.v_proj(h)
            scores = torch.matmul(q, k.t()) * self.inv_sqrt_d
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v)
            x = x + self.o_proj(attn)
            h2 = self.ln2(x)
            ffn = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
            return x + ffn

    block_reports: list[dict[str, Any]] = []
    for seq_len, d_model, d_ff in ((16, 64, 256), (32, 128, 256)):
        torch.manual_seed(2026 + d_model)
        block_cpu = TransformerBlock(d_model, d_ff).eval()
        block_gpu = TransformerBlock(d_model, d_ff).eval()
        block_gpu.load_state_dict(block_cpu.state_dict())
        block_gpu = block_gpu.cuda()

        x_cpu = torch.randn(seq_len, d_model)
        with torch.no_grad():
            ref = block_cpu(x_cpu)
            eager = block_gpu(x_cpu.cuda())
            torch.cuda.synchronize()
            eager_err = (ref - eager.cpu()).abs().max().item()
            assert eager_err <= 1e-4, f"Transformer S={seq_len} D={d_model} eager err {eager_err:.3e}"

        stream = torch.cuda.Stream()
        static_x = x_cpu.cuda()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                _ = block_gpu(static_x)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.no_grad():
            static_y = block_gpu(static_x)
        torch.cuda.synchronize()

        replay_errs: list[float] = []
        for seed in (101, 202, 303):
            torch.manual_seed(seed)
            x_new = torch.randn(seq_len, d_model)
            with torch.no_grad():
                ref_new = block_cpu(x_new)
            static_x.copy_(x_new, non_blocking=False)
            graph.replay()
            torch.cuda.synchronize()
            err = (ref_new - static_y.cpu()).abs().max().item()
            replay_errs.append(err)
            assert err <= 1e-4, f"Transformer S={seq_len} D={d_model} graph replay err {err:.3e}"

        # Pipelined >128-op graph replay loop verifying replay pacing & zero RSS leak.
        rss_before = rss_kib()
        t0 = time.perf_counter()
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
        graph_e2e_us = (time.perf_counter() - t0) * 1e6 / 10.0
        rss_delta_kib = rss_kib() - rss_before
        assert rss_delta_kib <= 256, f"Unexpected RSS growth during graph replay: {rss_delta_kib} KiB"

        block_reports.append(
            {
                "shape": [seq_len, d_model, d_ff],
                "eager_max_err": eager_err,
                "graph_max_err": max(replay_errs),
                "graph_e2e_us": round(graph_e2e_us, 1),
                "rss_delta_kib": rss_delta_kib,
            }
        )

    print(
        json.dumps(
            {
                "device_name": torch.cuda.get_device_name(0),
                "primitive_count": len(op_errors),
                "primitive_max_err": max(op_errors.values()),
                "blocks": block_reports,
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-tf-", dir="/tmp") as temporary:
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
                f"PyTorch Transformer application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        if vk_hits < 500:
            raise RuntimeError(f"expected >= 500 MF_VULKAN_EXECUTION dispatches, observed {vk_hits}")
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if loaded_modules < 0 or loaded_modules > 16:
            raise RuntimeError(f"expected bounded loaded-modules (<= 16), observed {loaded_modules}")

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

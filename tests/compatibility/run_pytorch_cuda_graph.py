#!/usr/bin/env python3
"""Live stock PyTorch torch.cuda.Stream and torch.cuda.CUDAGraph Vulkan gate."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--dot-path", type=Path)
    return parser.parse_args()


def wait_for_socket(daemon: subprocess.Popen[str], socket_path: Path, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if socket_path.exists():
            return
        if daemon.poll() is not None:
            output = daemon.stdout.read() if daemon.stdout is not None else ""
            raise RuntimeError(f"metafluxd exited early ({daemon.returncode}):\n{output}")
        time.sleep(0.02)
    raise RuntimeError(f"timed out waiting for metafluxd socket {socket_path}")


def stop_daemon(daemon: subprocess.Popen[str]) -> str:
    if daemon.poll() is None:
        daemon.send_signal(signal.SIGTERM)
    try:
        stdout, _ = daemon.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        daemon.kill()
        stdout, _ = daemon.communicate(timeout=5)
    return stdout


def run_application(dot_path: Path) -> int:
    import torch
    import torch.nn.functional as F

    def rss_kib() -> int:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    def chain10(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = F.silu(a)
        x = torch.add(x, b)
        x = torch.mul(x, c)
        x = torch.sub(x, b)
        x = F.relu(x)
        x = torch.sigmoid(x)
        x = torch.add(x, a)
        x = torch.mul(x, b)
        x = F.silu(x)
        x = torch.add(x, c)
        return x

    # 1. Explicit non-default stream creation & priority check
    stream = torch.cuda.Stream()
    assert stream.priority == 0, f"expected priority 0, got {stream.priority}"

    # 2. 10-op nonlinear elementwise chain CUDAGraph capture & mutated replay (N=4096)
    n = 4096
    a_h = torch.linspace(-1.5, 1.5, n, dtype=torch.float32)
    b_h = torch.linspace(0.25, 1.25, n, dtype=torch.float32)
    c_h = torch.full((n,), 0.75, dtype=torch.float32)
    a = a_h.to("cuda")
    b = b_h.to("cuda")
    c = c_h.to("cuda")

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            _ = chain10(a, b, c)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    # Measure eager vs graph enqueue latency across 10 iterations (100 ops < 128 pending cap)
    enq_iters = 10
    t0 = time.perf_counter()
    for _ in range(enq_iters):
        _ = chain10(a, b, c)
    t1 = time.perf_counter()
    eager_enqueue_us = (t1 - t0) * 1e6 / enq_iters
    torch.cuda.synchronize()

    g10 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g10):
        out10 = chain10(a, b, c)

    chain_errors: list[float] = []
    for step in range(1, 4):
        na = torch.linspace(-0.7 * step, 1.4 * step, n, dtype=torch.float32)
        nb = torch.linspace(0.2 * step, 1.1 * step, n, dtype=torch.float32)
        nc = torch.full((n,), 0.6 * step, dtype=torch.float32)
        a.copy_(na)
        b.copy_(nb)
        c.copy_(nc)
        g10.replay()
        torch.cuda.synchronize()
        ref = chain10(na, nb, nc)
        err = float((out10.cpu() - ref).abs().max())
        assert err < 2e-5, f"chain10 replay step={step} max_err={err}"
        chain_errors.append(err)

    t0 = time.perf_counter()
    for _ in range(enq_iters):
        g10.replay()
    t1 = time.perf_counter()
    graph_enqueue_us = (t1 - t0) * 1e6 / enq_iters
    torch.cuda.synchronize()
    assert graph_enqueue_us < eager_enqueue_us, (
        f"expected graph enqueue ({graph_enqueue_us:.1f} us) < eager enqueue ({eager_enqueue_us:.1f} us)"
    )
    del g10

    # 3. 5-op Transformer micro-graph (LayerNorm -> Softmax -> RMSNorm -> Linear(cuBLAS) -> SiLU)
    torch.manual_seed(42)
    x_h = torch.randn(2, 3, dtype=torch.float32)
    w_h = torch.randn(2, 3, dtype=torch.float32)
    x = x_h.to("cuda")
    w = w_h.to("cuda")

    def tf_block(t: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(t, (3,))
        h = F.softmax(h, dim=-1)
        h = F.rms_norm(h, (3,))
        h = F.linear(h, weight)
        h = F.silu(h)
        return h

    s2 = torch.cuda.Stream()
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s2):
        for _ in range(2):
            _ = tf_block(x, w)
    torch.cuda.current_stream().wait_stream(s2)
    torch.cuda.synchronize()

    g_tf = torch.cuda.CUDAGraph(keep_graph=True)
    g_tf.enable_debug_mode()
    with torch.cuda.graph(g_tf):
        y_tf = tf_block(x, w)

    g_tf.debug_dump(str(dot_path))
    dot_text = dot_path.read_text(encoding="utf-8")
    assert "kernel" in dot_text, f"unexpected DOT dump:\n{dot_text}"

    tf_errors: list[float] = []
    for step in range(1, 4):
        nx = torch.randn(2, 3, dtype=torch.float32)
        x.copy_(nx)
        g_tf.replay()
        torch.cuda.synchronize()
        ref = tf_block(nx, w_h)
        err = float((y_tf.cpu() - ref).abs().max())
        assert err < 1e-5, f"transformer replay step={step} max_err={err}"
        tf_errors.append(err)
    del g_tf

    # 4. Lifecycle RSS stability across 10 capture + replay + destroy cycles
    rss0 = rss_kib()
    for _ in range(10):
        gi = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gi):
            _ = torch.add(F.silu(x), x)
        gi.replay()
        torch.cuda.synchronize()
        del gi
    rss1 = rss_kib()
    rss_delta_kib = rss1 - rss0
    assert rss_delta_kib <= 256, f"unexpected RSS growth across 10 graph cycles: {rss_delta_kib} KiB"

    print(
        json.dumps(
            {
                "device_name": torch.cuda.get_device_name(0),
                "stream_priority": stream.priority,
                "eager_enqueue_us": round(eager_enqueue_us, 2),
                "graph_enqueue_us": round(graph_enqueue_us, 2),
                "enqueue_speedup": round(eager_enqueue_us / graph_enqueue_us, 2),
                "chain10_max_err": max(chain_errors),
                "transformer_max_err": max(tf_errors),
                "lifecycle_rss_delta_kib": rss_delta_kib,
            }
        )
    )
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-graph-", dir="/tmp") as temporary:
        root = Path(temporary)
        socket_path = root / "metafluxd.sock"
        dot_path = root / "graph.dot"

        daemon_env = os.environ.copy()
        daemon_env["METAFLUX_VULKAN_EXECUTION"] = "1"
        daemon_env["METAFLUX_AMDGPU_NATIVE_EXECUTION"] = "0"
        daemon_env["METAFLUX_TRACE_EXECUTION"] = "1"

        daemon = subprocess.Popen(
            [str(args.daemon), "--socket", str(socket_path)],
            env=daemon_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        daemon_output = ""
        try:
            wait_for_socket(daemon, socket_path)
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
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--application",
                    "--dot-path",
                    str(dot_path),
                ],
                env=app_env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        finally:
            daemon_output = stop_daemon(daemon)

        if daemon.returncode != 0:
            raise RuntimeError(f"metafluxd exited with {daemon.returncode}:\n{daemon_output}")
        if result.returncode != 0:
            raise RuntimeError(
                f"PyTorch CUDAGraph application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(match.group("count")) if match is not None else -1

        if vk_hits < 200 or cpu_hits != 0:
            raise RuntimeError(
                f"expected >=200 MF_VULKAN_EXECUTION and 0 MF_CPU_EXECUTION, "
                f"got vk={vk_hits} cpu={cpu_hits}:\n{daemon_output}"
            )
        if loaded_modules <= 0 or loaded_modules > 16:
            raise RuntimeError(
                f"expected per-context baseline cache to keep loaded-modules in [1, 16], "
                f"got loaded-modules={loaded_modules}"
            )

        payload["vulkan_executions"] = vk_hits
        payload["cpu_executions"] = cpu_hits
        payload["loaded_modules"] = loaded_modules
        print(json.dumps(payload, indent=2))
    return 0


def main() -> int:
    args = parse_args()
    if args.application:
        if args.dot_path is None:
            raise RuntimeError("--dot-path is required with --application")
        return run_application(args.dot_path)
    return run_harness(args)


if __name__ == "__main__":
    raise SystemExit(main())

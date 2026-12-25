#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 FP16 AMP + GradScaler dynamic loss scaling Vulkan gate."""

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

    assert torch.cuda.is_available(), "CUDA device unavailable"
    torch.manual_seed(42)

    # 1. FP32 <-> FP64 cast & FP64 reciprocal chain (used by GradScaler.unscale_) + pow(tensor, scalar).
    x_f32 = torch.tensor([0.25, 2.0, 256.0, 65536.0, -4.0, 1024.0], dtype=torch.float32)
    inv_c = x_f32.double().reciprocal().float()
    inv_g = x_f32.cuda().double().reciprocal().float().cpu()
    inv_scale_err = (inv_g - inv_c).abs().max().item()
    if inv_scale_err > 1e-7:
        raise AssertionError(f"f32->f64->recip->f32 parity failed: err={inv_scale_err:.3e}")

    base_c = torch.tensor([0.5, 1.5, 2.0, 4.0, 9.0, 16.0], dtype=torch.float32)
    pow_max_err = (torch.rsqrt(base_c.cuda()).cpu() - torch.rsqrt(base_c)).abs().max().item()
    for exp in (-2.0, -1.0, -0.5, 0.5, 2.0, 3.0, 1.5):
        pc = torch.pow(base_c, exp)
        pg = torch.pow(base_c.cuda(), exp).cpu()
        pow_max_err = max(pow_max_err, (pg - pc).abs().max().item())
    if pow_max_err > 1e-4:
        raise AssertionError(f"pow/rsqrt parity failed: err={pow_max_err:.3e}")

    # 2. _amp_foreach_non_finite_check_and_unscale_: finite multi-chunk (>65536) + Inf/-Inf/NaN detection.
    g0_ref = torch.randn(32, 16)
    g1_ref = torch.randn(100000)
    gs = [g0_ref.cuda(), g1_ref.cuda()]
    found_inf = torch.zeros((), device="cuda", dtype=torch.float32)
    inv_scale = torch.tensor(1.0 / 1024.0, device="cuda", dtype=torch.float32)
    torch._amp_foreach_non_finite_check_and_unscale_(gs, found_inf, inv_scale)
    torch.cuda.synchronize()
    unscale_err = max(
        (gs[0].cpu() - g0_ref / 1024.0).abs().max().item(),
        (gs[1].cpu() - g1_ref / 1024.0).abs().max().item(),
    )
    if found_inf.item() != 0.0 or unscale_err > 1e-6:
        raise AssertionError(f"finite unscale failed: found_inf={found_inf.item()}, err={unscale_err:.3e}")

    nonfinite_detected: dict[str, float] = {}
    for label, bad_val in [("inf", float("inf")), ("neg_inf", float("-inf")), ("nan", float("nan"))]:
        g_bad = torch.randn(128).cuda()
        g_bad[73] = bad_val
        fi = torch.zeros((), device="cuda", dtype=torch.float32)
        torch._amp_foreach_non_finite_check_and_unscale_([g_bad], fi, inv_scale)
        torch.cuda.synchronize()
        val = fi.item()
        if val != 1.0:
            raise AssertionError(f"non-finite {label} not detected: found_inf={val}")
        nonfinite_detected[label] = val

    # 3. Full GradScaler lifecycle: overflow -> skipped step (0.0 weight drift) + backoff -> 2 finite steps -> growth.
    p = torch.randn(16, 16).cuda().requires_grad_(True)
    opt = torch.optim.SGD([p], lr=0.1)
    scaler_unit = torch.amp.GradScaler(
        "cuda", init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2
    )
    _ = scaler_unit.scale(torch.tensor(1.0, device="cuda"))
    w_before = p.detach().cpu().clone()
    g_inf = torch.ones_like(p)
    g_inf[3, 5] = float("inf")
    p.grad = g_inf
    scaler_unit.step(opt)
    scaler_unit.update()
    torch.cuda.synchronize()
    w_drift_on_inf = (p.detach().cpu() - w_before).abs().max().item()
    scale_after_inf = scaler_unit.get_scale()
    if w_drift_on_inf != 0.0 or scale_after_inf != 512.0:
        raise AssertionError(
            f"GradScaler Inf backoff failed: weight_drift={w_drift_on_inf:.3e}, scale={scale_after_inf}"
        )

    for _ in range(2):
        p.grad = torch.full_like(p, 512.0)  # unscaled grad = 1.0
        scaler_unit.step(opt)
        scaler_unit.update()
    torch.cuda.synchronize()
    scale_after_growth = scaler_unit.get_scale()
    w_expected = w_before - 0.2  # 2 SGD steps of lr=0.1 * grad=1.0
    w_finite_err = (p.detach().cpu() - w_expected).abs().max().item()
    if scale_after_growth != 1024.0 or w_finite_err > 1e-6:
        raise AssertionError(
            f"GradScaler growth recovery failed: scale={scale_after_growth}, w_err={w_finite_err:.3e}"
        )

    # 4. Full unmodified 2-layer Llama Mini-LLM FP16 AMP + GradScaler + clip_grad_norm_(1.0) + default AdamW.
    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half].contiguous()), dim=-1)

    class LlamaBlock(nn.Module):
        def __init__(self, d: int, h: int, ff: int) -> None:
            super().__init__()
            self.h, self.hd = h, d // h
            self.norm1 = nn.RMSNorm(d, eps=1e-5)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.norm2 = nn.RMSNorm(d, eps=1e-5)
            self.w_gate = nn.Linear(d, ff, bias=False)
            self.w_up = nn.Linear(d, ff, bias=False)
            self.w_down = nn.Linear(ff, d, bias=False)

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            b, s, d = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(b, s, self.h, self.hd).transpose(1, 2).contiguous()
            k = self.k_proj(h).view(b, s, self.h, self.hd).transpose(1, 2).contiguous()
            v = self.v_proj(h).view(b, s, self.h, self.hd).transpose(1, 2).contiguous()
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.hd)) + mask
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, s, d)
            x = x + self.o_proj(ctx)
            h2 = self.norm2(x)
            return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    class MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(48, 64)
            self.layers = nn.ModuleList([LlamaBlock(64, 4, 128), LlamaBlock(64, 4, 128)])
            self.norm = nn.RMSNorm(64, eps=1e-5)
            self.lm_head = nn.Linear(64, 48, bias=False)
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
            emb = torch.cat((torch.outer(torch.arange(12, dtype=torch.float32), inv_freq),) * 2, dim=-1)[None, None]
            self.register_buffer("cos", torch.cos(emb))
            self.register_buffer("sin", torch.sin(emb))
            self.register_buffer("mask", torch.triu(torch.full((12, 12), -1e4), diagonal=1)[None, None])

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            x = self.tok(t)
            for layer in self.layers:
                x = layer(x, self.cos, self.sin, self.mask)
            return self.lm_head(self.norm(x))

    tok = torch.tensor(
        [[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45],
         [2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46]],
        dtype=torch.long,
    )
    tgt = torch.tensor(
        [[5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 3],
         [6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 4]],
        dtype=torch.long,
    )
    tok_g, tgt_g = tok.cuda(), tgt.cuda()

    torch.manual_seed(23)
    mc = MiniLM()
    mg = MiniLM().cuda()
    mg.load_state_dict(mc.state_dict())
    oc = torch.optim.AdamW(mc.parameters(), lr=2e-2, weight_decay=0.01)
    og = torch.optim.AdamW(mg.parameters(), lr=2e-2, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=3)

    rss_before = rss_kib()
    losses_c: list[float] = []
    losses_g: list[float] = []
    scales: list[float] = []
    t0 = time.perf_counter()
    for _ in range(5):
        oc.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.float16):
            lc = F.cross_entropy(mc(tok).view(-1, 48), tgt.view(-1))
        lc.backward()
        torch.nn.utils.clip_grad_norm_(mc.parameters(), max_norm=1.0)
        oc.step()
        losses_c.append(lc.item())

        og.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = F.cross_entropy(mg(tok_g).view(-1, 48), tgt_g.view(-1))
        scaler.scale(lg).backward()
        scaler.unscale_(og)
        torch.nn.utils.clip_grad_norm_(mg.parameters(), max_norm=1.0)
        scaler.step(og)
        scaler.update()
        torch.cuda.synchronize()
        losses_g.append(lg.item())
        scales.append(scaler.get_scale())
    train_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = rss_kib()

    max_loss_err = max(abs(a - b) for a, b in zip(losses_c, losses_g))
    if (
        not math.isfinite(max_loss_err)
        or max_loss_err > 1e-2
        or not (losses_g[-1] < losses_g[0] * 0.2)
        or scales[0] != 256.0
        or scales[-1] != 512.0
    ):
        raise AssertionError(
            f"FP16 AMP+GradScaler Llama failed: max_loss_err={max_loss_err:.3e}, "
            f"losses_g={losses_g}, scales={scales}"
        )

    summary = {
        "inv_scale_f64_chain_err": inv_scale_err,
        "pow_scalar_max_err": pow_max_err,
        "unscale_multichunk_err": unscale_err,
        "nonfinite_detected": nonfinite_detected,
        "gradscaler_lifecycle": {
            "weight_drift_on_inf": w_drift_on_inf,
            "scale_after_inf": scale_after_inf,
            "scale_after_growth": scale_after_growth,
            "finite_step_weight_err": w_finite_err,
        },
        "fp16_amp_gradscaler_llama": {
            "loss_init": round(losses_g[0], 5),
            "loss_final": round(losses_g[-1], 5),
            "max_loss_err": max_loss_err,
            "scale_init": scales[0],
            "scale_final": scales[-1],
            "ms": round(train_ms, 2),
        },
        "rss_delta_kib": rss_after - rss_before,
    }
    print(json.dumps(summary))
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-fp16-amp-", dir="/tmp") as temporary:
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
                f"PyTorch FP16 AMP/GradScaler application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        # Lowered from 2000 after Batch 135 eliminated ~210 redundant 1-float clip_grad_norm_ dispatches.
        if vk_hits < 1500:
            raise RuntimeError(
                f"expected >= 1500 MF_VULKAN_EXECUTION dispatches for FP16 AMP+GradScaler training, observed {vk_hits}"
            )
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if loaded_modules < 0 or loaded_modules > 56:
            raise RuntimeError(f"expected bounded loaded-modules (<= 56), observed {loaded_modules}")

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

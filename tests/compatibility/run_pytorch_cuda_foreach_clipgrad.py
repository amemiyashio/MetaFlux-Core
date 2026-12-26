#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 default foreach=True SGD/AdamW & clip_grad_norm_ Vulkan gate."""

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

    # 1. Multi-chunk (>65536 elements) clip_grad_norm_ across L2, L1, Linf & max_norm != 1.0.
    clip_stats: dict[str, dict[str, float]] = {}
    for tag, norm_type, max_norm in [
        ("l2_max0p5", 2.0, 0.5),
        ("l2_max2p5", 2.0, 2.5),
        ("l1_max10", 1.0, 10.0),
        ("linf_max0p5", float("inf"), 0.5),
    ]:
        ps_c = [
            torch.randn(32, 16, requires_grad=True),
            torch.randn(100000, requires_grad=True),
            torch.randn(8, 32, requires_grad=True),
        ]
        ps_g = [p.detach().cuda().requires_grad_(True) for p in ps_c]
        for pc, pg in zip(ps_c, ps_g):
            g = torch.randn_like(pc)
            pc.grad = g.clone()
            pg.grad = g.cuda()
        nc = torch.nn.utils.clip_grad_norm_(ps_c, max_norm=max_norm, norm_type=norm_type)
        ng = torch.nn.utils.clip_grad_norm_(ps_g, max_norm=max_norm, norm_type=norm_type)
        torch.cuda.synchronize()
        norm_rel_err = abs(ng.item() - nc.item()) / max(abs(nc.item()), 1.0)
        grad_err = max((pg.grad.cpu() - pc.grad).abs().max().item() for pc, pg in zip(ps_c, ps_g))
        if not math.isfinite(norm_rel_err) or norm_rel_err > 1e-5 or grad_err > 1e-6:
            raise AssertionError(
                f"clip_grad_norm_({tag}) failed: norm_rel_err={norm_rel_err:.3e}, grad_err={grad_err:.3e}"
            )
        clip_stats[tag] = {"norm_rel_err": norm_rel_err, "grad_err": grad_err}

    # 2. Default foreach=True SGD and AdamW over 5 steps (including 80,000-element multi-chunk tensor).
    opt_errs: dict[str, float] = {}
    for opt_name, make_opt in [
        ("sgd_default_5steps", lambda ps: torch.optim.SGD(ps, lr=0.1, momentum=0.9, weight_decay=0.01)),
        ("adamw_default_5steps", lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.01)),
    ]:
        ps_c = [
            torch.randn(32, 16, requires_grad=True),
            torch.randn(80000, requires_grad=True),
            torch.randn(8, requires_grad=True),
        ]
        ps_g = [p.detach().cuda().requires_grad_(True) for p in ps_c]
        oc = make_opt(ps_c)
        og = make_opt(ps_g)
        for _ in range(5):
            for pc, pg in zip(ps_c, ps_g):
                g = torch.randn_like(pc)
                pc.grad = g.clone()
                pg.grad = g.cuda()
            oc.step()
            og.step()
        torch.cuda.synchronize()
        w_err = max((pg.detach().cpu() - pc.detach()).abs().max().item() for pc, pg in zip(ps_c, ps_g))
        if not math.isfinite(w_err) or w_err > 1e-5:
            raise AssertionError(f"{opt_name} weight_err={w_err:.3e} > 1e-5")
        opt_errs[opt_name] = w_err

    # 3. Full unmodified 2-layer Llama Mini-LLM with clip_grad_norm_(1.0) + default AdamW(foreach=True)
    #    in BOTH FP32 and mixed-precision torch.amp.autocast('cuda', dtype=torch.bfloat16).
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

    # 3a. FP32 MiniLM + clip_grad_norm_(1.0) + default AdamW (foreach=True).
    torch.manual_seed(17)
    mc = MiniLM()
    mg = MiniLM().cuda()
    mg.load_state_dict(mc.state_dict())
    oc = torch.optim.AdamW(mc.parameters(), lr=2e-2, weight_decay=0.01)
    og = torch.optim.AdamW(mg.parameters(), lr=2e-2, weight_decay=0.01)
    fp32_losses_c: list[float] = []
    fp32_losses_g: list[float] = []
    fp32_norm_max_err = 0.0
    t0 = time.perf_counter()
    for _ in range(5):
        oc.zero_grad(set_to_none=True)
        lc = F.cross_entropy(mc(tok).view(-1, 48), tgt.view(-1))
        lc.backward()
        nc = torch.nn.utils.clip_grad_norm_(mc.parameters(), max_norm=1.0)
        oc.step()
        fp32_losses_c.append(lc.item())

        og.zero_grad(set_to_none=True)
        lg = F.cross_entropy(mg(tok_g).view(-1, 48), tgt_g.view(-1))
        lg.backward()
        ng = torch.nn.utils.clip_grad_norm_(mg.parameters(), max_norm=1.0)
        og.step()
        torch.cuda.synchronize()
        fp32_losses_g.append(lg.item())
        fp32_norm_max_err = max(fp32_norm_max_err, abs(ng.item() - nc.item()))
    fp32_ms = (time.perf_counter() - t0) * 1000.0
    fp32_loss_err = max(abs(a - b) for a, b in zip(fp32_losses_c, fp32_losses_g))
    if fp32_loss_err > 1e-5 or fp32_norm_max_err > 1e-5 or not (fp32_losses_g[-1] < fp32_losses_g[0] * 0.2):
        raise AssertionError(
            f"FP32 default-foreach Llama failed: loss_err={fp32_loss_err:.3e}, norm_err={fp32_norm_max_err:.3e}"
        )

    # 3b. AMP BF16 MiniLM + clip_grad_norm_(1.0) + default AdamW (foreach=True).
    torch.manual_seed(19)
    ac = MiniLM()
    ag = MiniLM().cuda()
    ag.load_state_dict(ac.state_dict())
    oac = torch.optim.AdamW(ac.parameters(), lr=2e-2, weight_decay=0.01)
    oag = torch.optim.AdamW(ag.parameters(), lr=2e-2, weight_decay=0.01)
    rss_before = rss_kib()
    amp_losses_c: list[float] = []
    amp_losses_g: list[float] = []
    amp_norm_max_err = 0.0
    t1 = time.perf_counter()
    for _ in range(5):
        oac.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            lc = F.cross_entropy(ac(tok).view(-1, 48), tgt.view(-1))
        lc.backward()
        nc = torch.nn.utils.clip_grad_norm_(ac.parameters(), max_norm=1.0)
        oac.step()
        amp_losses_c.append(lc.item())

        oag.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = F.cross_entropy(ag(tok_g).view(-1, 48), tgt_g.view(-1))
        lg.backward()
        ng = torch.nn.utils.clip_grad_norm_(ag.parameters(), max_norm=1.0)
        oag.step()
        torch.cuda.synchronize()
        amp_losses_g.append(lg.item())
        amp_norm_max_err = max(amp_norm_max_err, abs(ng.item() - nc.item()))
    amp_ms = (time.perf_counter() - t1) * 1000.0
    rss_after = rss_kib()
    amp_loss_err = max(abs(a - b) for a, b in zip(amp_losses_c, amp_losses_g))
    if amp_loss_err > 1e-2 or amp_norm_max_err > 2e-2 or not (amp_losses_g[-1] < amp_losses_g[0] * 0.2):
        raise AssertionError(
            f"AMP BF16 default-foreach Llama failed: loss_err={amp_loss_err:.3e}, norm_err={amp_norm_max_err:.3e}"
        )

    summary = {
        "clip_grad_norm_checks": clip_stats,
        "default_foreach_optimizers": opt_errs,
        "fp32_llama_clip_adamw_default": {
            "loss_init": round(fp32_losses_g[0], 5),
            "loss_final": round(fp32_losses_g[-1], 5),
            "max_loss_err": fp32_loss_err,
            "max_norm_err": fp32_norm_max_err,
            "ms": round(fp32_ms, 2),
        },
        "amp_bf16_llama_clip_adamw_default": {
            "loss_init": round(amp_losses_g[0], 5),
            "loss_final": round(amp_losses_g[-1], 5),
            "max_loss_err": amp_loss_err,
            "max_norm_err": amp_norm_max_err,
            "ms": round(amp_ms, 2),
        },
        "rss_delta_kib": rss_after - rss_before,
    }
    print(json.dumps(summary))
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-foreach-", dir="/tmp") as temporary:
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
                f"PyTorch Foreach/ClipGrad application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        # Batch 160 dead mf_lp_sc / union-covered lazy_tmp discards dropped foreach+clipgrad
        # dispatches further (2808 -> 2646; earlier 3000+ -> 2857 via 2-launch clip_grad_norm_).
        if vk_hits < 2500:
            raise RuntimeError(
                f"expected >= 2500 MF_VULKAN_EXECUTION dispatches for foreach+clipgrad training, observed {vk_hits}"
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

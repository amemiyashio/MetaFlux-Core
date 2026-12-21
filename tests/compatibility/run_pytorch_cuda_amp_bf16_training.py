#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 Mixed-Precision BF16 AMP & Pure BF16 Training Vulkan gate."""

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

    # 1. Exact IEEE-754 RNE FP32 <-> FP16/BF16 & int32 -> FP32 casts (0.0 bit-exact).
    x32 = torch.randn(32, 64, dtype=torch.float32)
    x16 = torch.randn(32, 64, dtype=torch.float16)
    xbf = torch.randn(32, 64, dtype=torch.bfloat16)
    xi32 = torch.randint(-100, 100, (32, 64), dtype=torch.int32)
    cast_errs = {
        "f32_to_f16": (x32.cuda().half().cpu() - x32.half()).abs().max().item(),
        "f16_to_f32": (x16.cuda().float().cpu() - x16.float()).abs().max().item(),
        "f32_to_bf16": (x32.cuda().bfloat16().cpu() - x32.bfloat16()).abs().max().item(),
        "bf16_to_f32": (xbf.cuda().float().cpu() - xbf.float()).abs().max().item(),
        "i32_to_f32": (xi32.cuda().float().cpu() - xi32.float()).abs().max().item(),
    }
    for name, err in cast_errs.items():
        if err != 0.0:
            raise AssertionError(f"cast {name} expected 0.0 bit-exact, got {err:.3e}")

    # 2. Mixed-dtype {BF16, FP16} x FP32 contiguous & broadcast add/mul parity.
    a_bf = torch.randn(2, 4, 8, 16, dtype=torch.bfloat16)
    b_f32_bcast = torch.randn(1, 1, 8, 16, dtype=torch.float32)
    c_f32_contig = torch.randn(2, 4, 8, 16, dtype=torch.float32)
    mixed_errs = {
        "bf16_mul_f32_bcast": ((a_bf.cuda() * b_f32_bcast.cuda()).cpu() - (a_bf * b_f32_bcast)).abs().max().item(),
        "f32_add_bf16_contig": ((c_f32_contig.cuda() + a_bf.cuda()).cpu() - (c_f32_contig + a_bf)).abs().max().item(),
        "bf16_add_f32_bcast": ((a_bf.cuda() + b_f32_bcast.cuda()).cpu() - (a_bf + b_f32_bcast)).abs().max().item(),
    }
    for name, err in mixed_errs.items():
        if not math.isfinite(err) or err > 1e-5:
            raise AssertionError(f"mixed binary {name} err={err:.3e} > 1e-5")

    # 3. BF16 & FP16 backward primitives parity vs CPU PyTorch oracle.
    bwd_errs: dict[str, float] = {}
    for tag, dt in [("f16", torch.float16), ("bf16", torch.bfloat16)]:
        x = torch.randn(4, 16, dtype=dt)
        g = torch.randn(4, 16, dtype=dt)

        xc = x.clone().requires_grad_(True)
        F.silu(xc).backward(g)
        xg = x.cuda().detach().requires_grad_(True)
        F.silu(xg).backward(g.cuda())
        bwd_errs[f"silu_bwd_{tag}"] = (xg.grad.cpu() - xc.grad).abs().max().item()

        xc = x.clone().requires_grad_(True)
        F.gelu(xc).backward(g)
        xg = x.cuda().detach().requires_grad_(True)
        F.gelu(xg).backward(g.cuda())
        bwd_errs[f"gelu_bwd_{tag}"] = (xg.grad.cpu() - xc.grad).abs().max().item()

        xc = x.clone().requires_grad_(True)
        F.softmax(xc, dim=-1).backward(g)
        xg = x.cuda().detach().requires_grad_(True)
        F.softmax(xg, dim=-1).backward(g.cuda())
        bwd_errs[f"softmax_bwd_{tag}"] = (xg.grad.cpu() - xc.grad).abs().max().item()

        xc = x.clone().requires_grad_(True)
        F.log_softmax(xc, dim=-1).backward(g)
        xg = x.cuda().detach().requires_grad_(True)
        F.log_softmax(xg, dim=-1).backward(g.cuda())
        bwd_errs[f"log_softmax_bwd_{tag}"] = (xg.grad.cpu() - xc.grad).abs().max().item()

    rms_c = nn.RMSNorm(16, eps=1e-5).bfloat16()
    rms_g = nn.RMSNorm(16, eps=1e-5).bfloat16().cuda()
    rms_g.load_state_dict(rms_c.state_dict())
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    g = torch.randn(4, 16, dtype=torch.bfloat16)
    xc = x.clone().requires_grad_(True)
    rms_c(xc).backward(g)
    xg = x.cuda().detach().requires_grad_(True)
    rms_g(xg).backward(g.cuda())
    bwd_errs["rmsnorm_bwd_dx_bf16"] = (xg.grad.cpu() - xc.grad).abs().max().item()
    bwd_errs["rmsnorm_bwd_dg_bf16"] = (rms_g.weight.grad.cpu() - rms_c.weight.grad).abs().max().item()

    ln_c = nn.LayerNorm(16, eps=1e-5).bfloat16()
    ln_g = nn.LayerNorm(16, eps=1e-5).bfloat16().cuda()
    ln_g.load_state_dict(ln_c.state_dict())
    xc = x.clone().requires_grad_(True)
    ln_c(xc).backward(g)
    xg = x.cuda().detach().requires_grad_(True)
    ln_g(xg).backward(g.cuda())
    bwd_errs["layernorm_bwd_dx_bf16"] = (xg.grad.cpu() - xc.grad).abs().max().item()
    bwd_errs["layernorm_bwd_dg_bf16"] = (ln_g.weight.grad.cpu() - ln_c.weight.grad).abs().max().item()
    bwd_errs["layernorm_bwd_db_bf16"] = (ln_g.bias.grad.cpu() - ln_c.bias.grad).abs().max().item()

    emb_c = nn.Embedding(32, 16).bfloat16()
    emb_g = nn.Embedding(32, 16).bfloat16().cuda()
    emb_g.load_state_dict(emb_c.state_dict())
    idx = torch.tensor([[1, 3, 1, 7], [2, 3, 5, 1]], dtype=torch.long)
    ge = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    emb_c(idx).backward(ge)
    emb_g(idx.cuda()).backward(ge.cuda())
    bwd_errs["embedding_bwd_bf16"] = (emb_g.weight.grad.cpu() - emb_c.weight.grad).abs().max().item()

    logits = torch.randn(8, 32, dtype=torch.bfloat16)
    tgt = torch.randint(0, 32, (8,), dtype=torch.long)
    lc = logits.clone().requires_grad_(True)
    F.cross_entropy(lc, tgt).backward()
    lg = logits.cuda().detach().requires_grad_(True)
    F.cross_entropy(lg, tgt.cuda()).backward()
    bwd_errs["cross_entropy_bwd_bf16"] = (lg.grad.cpu() - lc.grad).abs().max().item()

    for name, err in bwd_errs.items():
        tol = 5e-3 if name.endswith("_f16") else 3.2e-2
        if not math.isfinite(err) or err > tol:
            raise AssertionError(f"backward primitive {name} err={err:.3e} > {tol:.1e}")

    # 4. Full 2-layer Llama Mini-LLM (pure BF16 + mixed-precision BF16 AMP AdamW).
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
    tok_g = tok.cuda()
    tgt_g = tgt.cuda()

    # 4a. Pure BF16 2-Layer Llama Mini-LLM forward + backward parity across all 21 params.
    torch.manual_seed(7)
    mb_c = MiniLM().bfloat16()
    mb_g = MiniLM().bfloat16().cuda()
    mb_g.load_state_dict(mb_c.state_dict())
    lb_c = F.cross_entropy(mb_c(tok).view(-1, 48), tgt.view(-1))
    lb_c.backward()
    lb_g = F.cross_entropy(mb_g(tok_g).view(-1, 48), tgt_g.view(-1))
    lb_g.backward()
    torch.cuda.synchronize()

    pure_bf16_loss_err = abs(lb_g.item() - lb_c.item())
    pure_bf16_params = 0
    pure_bf16_grad_err = 0.0
    for (nc, pc), (ng, pg) in zip(mb_c.named_parameters(), mb_g.named_parameters()):
        assert nc == ng and pc.grad is not None and pg.grad is not None
        pure_bf16_grad_err = max(pure_bf16_grad_err, (pg.grad.cpu() - pc.grad).abs().max().item())
        pure_bf16_params += 1
    if pure_bf16_loss_err > 1e-2 or pure_bf16_grad_err > 2e-2:
        raise AssertionError(
            f"Pure BF16 Llama parity failed: loss_err={pure_bf16_loss_err:.3e}, grad_err={pure_bf16_grad_err:.3e}"
        )

    # 4b. Mixed-precision torch.amp.autocast('cuda', dtype=torch.bfloat16) + FP32 master AdamW 5 steps.
    torch.manual_seed(13)
    ma_c = MiniLM()
    ma_g = MiniLM().cuda()
    ma_g.load_state_dict(ma_c.state_dict())
    oc = torch.optim.AdamW(ma_c.parameters(), lr=2e-2, weight_decay=0.01, foreach=False)
    og = torch.optim.AdamW(ma_g.parameters(), lr=2e-2, weight_decay=0.01, foreach=False)

    rss_before = rss_kib()
    amp_losses_cpu: list[float] = []
    amp_losses_gpu: list[float] = []
    t0 = time.perf_counter()
    for _ in range(5):
        oc.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            l_cpu = F.cross_entropy(ma_c(tok).view(-1, 48), tgt.view(-1))
        l_cpu.backward()
        oc.step()
        amp_losses_cpu.append(l_cpu.item())

        og.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_gpu = F.cross_entropy(ma_g(tok_g).view(-1, 48), tgt_g.view(-1))
        l_gpu.backward()
        og.step()
        torch.cuda.synchronize()
        amp_losses_gpu.append(l_gpu.item())
    amp_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = rss_kib()

    amp_loss_max_err = max(abs(a - b) for a, b in zip(amp_losses_cpu, amp_losses_gpu))
    amp_weight_max_err = max(
        (pg.detach().cpu() - pc.detach()).abs().max().item()
        for pc, pg in zip(ma_c.parameters(), ma_g.parameters())
    )
    amp_weight_mean_err = sum(
        (pg.detach().cpu() - pc.detach()).abs().sum().item()
        for pc, pg in zip(ma_c.parameters(), ma_g.parameters())
    ) / sum(pc.numel() for pc in ma_c.parameters())
    if amp_loss_max_err > 2e-3 or amp_weight_mean_err > 2e-3 or amp_weight_max_err > 1e-1:
        raise AssertionError(
            f"AMP BF16 5-step parity failed: loss_err={amp_loss_max_err:.3e}, "
            f"weight_mean_err={amp_weight_mean_err:.3e}, weight_max_err={amp_weight_max_err:.3e}, "
            f"cpu={amp_losses_cpu}, gpu={amp_losses_gpu}"
        )
    if not (amp_losses_gpu[-1] < amp_losses_gpu[0] * 0.2):
        raise AssertionError(f"AMP BF16 did not converge: {amp_losses_gpu}")

    summary = {
        "casts_checked": len(cast_errs),
        "casts_max_err": max(cast_errs.values()),
        "mixed_binary_checked": len(mixed_errs),
        "mixed_binary_max_err": max(mixed_errs.values()),
        "bwd_16b_checked": len(bwd_errs),
        "bwd_16b_max_err": max(bwd_errs.values()),
        "pure_bf16_llama": {
            "params_checked": pure_bf16_params,
            "loss_err": pure_bf16_loss_err,
            "max_grad_err": pure_bf16_grad_err,
        },
        "amp_bf16_adamw_5steps": {
            "loss_init": round(amp_losses_gpu[0], 5),
            "loss_final": round(amp_losses_gpu[-1], 5),
            "max_loss_err": amp_loss_max_err,
            "mean_weight_err": amp_weight_mean_err,
            "max_weight_err": amp_weight_max_err,
            "ms": round(amp_ms, 2),
        },
        "rss_delta_kib": rss_after - rss_before,
    }
    print(json.dumps(summary))
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-amp-bf16-", dir="/tmp") as temporary:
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
                f"PyTorch AMP BF16 Training application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        if vk_hits < 1000:
            raise RuntimeError(
                f"expected >= 1000 MF_VULKAN_EXECUTION dispatches for AMP BF16 training, observed {vk_hits}"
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

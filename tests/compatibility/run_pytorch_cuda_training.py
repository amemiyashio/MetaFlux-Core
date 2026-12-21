#!/usr/bin/env python3
"""Live stock PyTorch 2.11+cu126 E2E Transformer/Mini-LLM Training (backward + SGD + AdamW) Vulkan gate."""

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

    # 1. All 11 training backward & optimizer primitives vs CPU PyTorch oracle (<= 1e-5).
    prim_errs: dict[str, float] = {}

    # 1a. F.linear backward (dX, dW)
    x = torch.randn(4, 16, requires_grad=True)
    w = torch.randn(12, 16, requires_grad=True)
    g = torch.randn(4, 12)
    F.linear(x, w).backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    wg = w.detach().cuda().requires_grad_(True)
    F.linear(xg, wg).backward(g.cuda())
    prim_errs["linear_bwd_dx"] = (xg.grad.cpu() - x.grad).abs().max().item()
    prim_errs["linear_bwd_dw"] = (wg.grad.cpu() - w.grad).abs().max().item()

    # 1b. SiLU backward
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.randn(4, 16)
    F.silu(x).backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    F.silu(xg).backward(g.cuda())
    prim_errs["silu_bwd"] = (xg.grad.cpu() - x.grad).abs().max().item()

    # 1c. GELU backward (exact erf)
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.randn(4, 16)
    F.gelu(x).backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    F.gelu(xg).backward(g.cuda())
    prim_errs["gelu_bwd"] = (xg.grad.cpu() - x.grad).abs().max().item()

    # 1d. Softmax backward
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.randn(4, 16)
    F.softmax(x, dim=-1).backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    F.softmax(xg, dim=-1).backward(g.cuda())
    prim_errs["softmax_bwd"] = (xg.grad.cpu() - x.grad).abs().max().item()

    # 1e. LogSoftmax forward & backward
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.randn(4, 16)
    yc = F.log_softmax(x, dim=-1)
    yc.backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    yg = F.log_softmax(xg, dim=-1)
    yg.backward(g.cuda())
    prim_errs["log_softmax_fwd"] = (yg.cpu() - yc).abs().max().item()
    prim_errs["log_softmax_bwd"] = (xg.grad.cpu() - x.grad).abs().max().item()

    # 1f. CrossEntropyLoss forward & backward
    logits = torch.randn(8, 32, requires_grad=True)
    tgt = torch.randint(0, 32, (8,), dtype=torch.long)
    lc = F.cross_entropy(logits, tgt)
    lc.backward()
    lg = logits.detach().cuda().requires_grad_(True)
    loss_g = F.cross_entropy(lg, tgt.cuda())
    loss_g.backward()
    prim_errs["cross_entropy_fwd"] = (loss_g.cpu() - lc).abs().max().item()
    prim_errs["cross_entropy_bwd"] = (lg.grad.cpu() - logits.grad).abs().max().item()

    # 1g. LayerNorm backward (dX, dGamma, dBeta)
    ln_c = nn.LayerNorm(16)
    ln_g = nn.LayerNorm(16).cuda()
    ln_g.load_state_dict(ln_c.state_dict())
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.randn(4, 16)
    ln_c(x).backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    ln_g(xg).backward(g.cuda())
    prim_errs["layernorm_bwd_dx"] = (xg.grad.cpu() - x.grad).abs().max().item()
    prim_errs["layernorm_bwd_dg"] = (ln_g.weight.grad.cpu() - ln_c.weight.grad).abs().max().item()
    prim_errs["layernorm_bwd_db"] = (ln_g.bias.grad.cpu() - ln_c.bias.grad).abs().max().item()

    # 1h. RMSNorm backward (dX, dGamma)
    rms_c = nn.RMSNorm(16, eps=1e-5)
    rms_g = nn.RMSNorm(16, eps=1e-5).cuda()
    rms_g.load_state_dict(rms_c.state_dict())
    x = torch.randn(4, 16, requires_grad=True)
    g = torch.randn(4, 16)
    rms_c(x).backward(g)
    xg = x.detach().cuda().requires_grad_(True)
    rms_g(xg).backward(g.cuda())
    prim_errs["rmsnorm_bwd_dx"] = (xg.grad.cpu() - x.grad).abs().max().item()
    prim_errs["rmsnorm_bwd_dg"] = (rms_g.weight.grad.cpu() - rms_c.weight.grad).abs().max().item()

    # 1i. Embedding backward
    emb_c = nn.Embedding(32, 16)
    emb_g = nn.Embedding(32, 16).cuda()
    emb_g.load_state_dict(emb_c.state_dict())
    idx = torch.tensor([[1, 3, 1, 7], [2, 3, 5, 1]], dtype=torch.long)
    g = torch.randn(2, 4, 16)
    emb_c(idx).backward(g)
    emb_g(idx.cuda()).backward(g.cuda())
    prim_errs["embedding_bwd"] = (emb_g.weight.grad.cpu() - emb_c.weight.grad).abs().max().item()

    # 1j. SGD(momentum=0.9, weight_decay=0.01, foreach=False) 3 steps
    p0 = torch.randn(32)
    pc = p0.clone().requires_grad_(True)
    pg = p0.cuda().detach().requires_grad_(True)
    oc = torch.optim.SGD([pc], lr=0.05, momentum=0.9, weight_decay=0.01, foreach=False)
    og = torch.optim.SGD([pg], lr=0.05, momentum=0.9, weight_decay=0.01, foreach=False)
    for _ in range(3):
        gr = torch.randn(32)
        pc.grad = gr.clone()
        pg.grad = gr.cuda()
        oc.step()
        og.step()
    prim_errs["sgd_mom_wd_3steps"] = (pg.detach().cpu() - pc.detach()).abs().max().item()

    # 1k. AdamW(lr=1e-2, weight_decay=0.01, foreach=False) 3 steps
    p0 = torch.randn(32)
    pc = p0.clone().requires_grad_(True)
    pg = p0.cuda().detach().requires_grad_(True)
    oc = torch.optim.AdamW([pc], lr=1e-2, weight_decay=0.01, foreach=False)
    og = torch.optim.AdamW([pg], lr=1e-2, weight_decay=0.01, foreach=False)
    for _ in range(3):
        gr = torch.randn(32)
        pc.grad = gr.clone()
        pg.grad = gr.cuda()
        oc.step()
        og.step()
    prim_errs["adamw_3steps"] = (pg.detach().cpu() - pc.detach()).abs().max().item()

    for name, err in prim_errs.items():
        if not math.isfinite(err) or err > 1e-5:
            raise AssertionError(f"primitive {name} err={err:.3e} > 1e-5")

    # 2. Full Unmodified Stock PyTorch 2-Layer Llama-Style Mini-LLM Training:
    #    nn.Embedding + RoPE + nn.RMSNorm + Q/K/V/O nn.Linear + Causal Softmax Attention
    #    + SwiGLU FFN + LM Head + F.cross_entropy.
    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half].contiguous()), dim=-1)

    class LlamaTrainBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.norm1 = nn.RMSNorm(d_model, eps=1e-5)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.norm2 = nn.RMSNorm(d_model, eps=1e-5)
            self.w_gate = nn.Linear(d_model, d_ff, bias=False)
            self.w_up = nn.Linear(d_model, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d_model, bias=False)

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            bsz, seqlen, d = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
            k = self.k_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
            v = self.v_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            scores = scores + mask
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seqlen, d)
            x = x + self.o_proj(ctx)
            h2 = self.norm2(x)
            ff = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
            return x + ff

    class LlamaMiniTrainLM(nn.Module):
        def __init__(self, vocab: int, d_model: int, n_heads: int, d_ff: int, n_layers: int, seqlen: int) -> None:
            super().__init__()
            self.tok = nn.Embedding(vocab, d_model)
            self.layers = nn.ModuleList(
                [LlamaTrainBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
            )
            self.norm = nn.RMSNorm(d_model, eps=1e-5)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)
            head_dim = d_model // n_heads
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            t = torch.arange(seqlen, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
            self.register_buffer("cos", torch.cos(emb))
            self.register_buffer("sin", torch.sin(emb))
            causal = torch.triu(torch.full((seqlen, seqlen), -1e4, dtype=torch.float32), diagonal=1)
            self.register_buffer("mask", causal[None, None, :, :])

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            x = self.tok(tokens)
            for layer in self.layers:
                x = layer(x, self.cos, self.sin, self.mask)
            return self.lm_head(self.norm(x))

    vocab, d_model, n_heads, d_ff, n_layers, seqlen = 48, 64, 4, 128, 2, 12
    tokens_cpu = torch.tensor(
        [[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45],
         [2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46]],
        dtype=torch.long,
    )
    targets_cpu = torch.tensor(
        [[5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 3],
         [6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 4]],
        dtype=torch.long,
    )
    tokens_gpu = tokens_cpu.cuda()
    targets_gpu = targets_cpu.cuda()

    # 2a. Exact single-step gradient parity across ALL parameters of the 2-layer Llama Mini-LLM.
    torch.manual_seed(7)
    m_cpu = LlamaMiniTrainLM(vocab, d_model, n_heads, d_ff, n_layers, seqlen)
    m_gpu = LlamaMiniTrainLM(vocab, d_model, n_heads, d_ff, n_layers, seqlen).cuda()
    m_gpu.load_state_dict(m_cpu.state_dict())

    loss_c0 = F.cross_entropy(m_cpu(tokens_cpu).view(-1, vocab), targets_cpu.view(-1))
    loss_c0.backward()
    loss_g0 = F.cross_entropy(m_gpu(tokens_gpu).view(-1, vocab), targets_gpu.view(-1))
    loss_g0.backward()
    torch.cuda.synchronize()

    fwd_loss_err = abs(loss_g0.item() - loss_c0.item())
    if fwd_loss_err > 1e-5:
        raise AssertionError(f"LlamaMiniTrainLM initial loss err={fwd_loss_err:.3e} > 1e-5")

    max_grad_err = 0.0
    worst_param = ""
    checked_params = 0
    for (nc, pc), (ng, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert nc == ng
        assert pc.grad is not None and pg.grad is not None, f"missing grad for {nc}"
        err = (pg.grad.cpu() - pc.grad).abs().max().item()
        if not math.isfinite(err) or err > 2e-5:
            raise AssertionError(f"param {nc} grad err={err:.3e} > 2e-5")
        if err > max_grad_err:
            max_grad_err = err
            worst_param = nc
        checked_params += 1

    # 2b. 5-step real SGD(momentum=0.9, weight_decay=0.01, foreach=False) training convergence vs CPU.
    torch.manual_seed(17)
    s_cpu = LlamaMiniTrainLM(vocab, d_model, n_heads, d_ff, n_layers, seqlen)
    s_gpu = LlamaMiniTrainLM(vocab, d_model, n_heads, d_ff, n_layers, seqlen).cuda()
    s_gpu.load_state_dict(s_cpu.state_dict())
    opt_sc = torch.optim.SGD(s_cpu.parameters(), lr=0.15, momentum=0.9, weight_decay=0.01, foreach=False)
    opt_sg = torch.optim.SGD(s_gpu.parameters(), lr=0.15, momentum=0.9, weight_decay=0.01, foreach=False)

    sgd_losses_cpu: list[float] = []
    sgd_losses_gpu: list[float] = []
    t0 = time.perf_counter()
    for _ in range(5):
        opt_sc.zero_grad(set_to_none=True)
        lc = F.cross_entropy(s_cpu(tokens_cpu).view(-1, vocab), targets_cpu.view(-1))
        lc.backward()
        opt_sc.step()
        sgd_losses_cpu.append(lc.item())

        opt_sg.zero_grad(set_to_none=True)
        lg = F.cross_entropy(s_gpu(tokens_gpu).view(-1, vocab), targets_gpu.view(-1))
        lg.backward()
        opt_sg.step()
        torch.cuda.synchronize()
        sgd_losses_gpu.append(lg.item())
    sgd_ms = (time.perf_counter() - t0) * 1000.0

    sgd_loss_max_err = max(abs(a - b) for a, b in zip(sgd_losses_cpu, sgd_losses_gpu))
    sgd_weight_max_err = max(
        (pg.detach().cpu() - pc.detach()).abs().max().item()
        for pc, pg in zip(s_cpu.parameters(), s_gpu.parameters())
    )
    if sgd_loss_max_err > 1e-4 or sgd_weight_max_err > 1e-4:
        raise AssertionError(
            f"SGD 5-step parity failed: loss_err={sgd_loss_max_err:.3e}, weight_err={sgd_weight_max_err:.3e}"
        )
    if not (sgd_losses_gpu[-1] < sgd_losses_gpu[0] * 0.5):
        raise AssertionError(f"SGD did not converge: {sgd_losses_gpu}")

    # 2c. 5-step real AdamW(lr=2e-2, weight_decay=0.01, foreach=False) training convergence vs CPU.
    torch.manual_seed(29)
    a_cpu = LlamaMiniTrainLM(vocab, d_model, n_heads, d_ff, n_layers, seqlen)
    a_gpu = LlamaMiniTrainLM(vocab, d_model, n_heads, d_ff, n_layers, seqlen).cuda()
    a_gpu.load_state_dict(a_cpu.state_dict())
    opt_ac = torch.optim.AdamW(a_cpu.parameters(), lr=2e-2, weight_decay=0.01, foreach=False)
    opt_ag = torch.optim.AdamW(a_gpu.parameters(), lr=2e-2, weight_decay=0.01, foreach=False)

    rss_before = rss_kib()
    adamw_losses_cpu: list[float] = []
    adamw_losses_gpu: list[float] = []
    t1 = time.perf_counter()
    for _ in range(5):
        opt_ac.zero_grad(set_to_none=True)
        lc = F.cross_entropy(a_cpu(tokens_cpu).view(-1, vocab), targets_cpu.view(-1))
        lc.backward()
        opt_ac.step()
        adamw_losses_cpu.append(lc.item())

        opt_ag.zero_grad(set_to_none=True)
        lg = F.cross_entropy(a_gpu(tokens_gpu).view(-1, vocab), targets_gpu.view(-1))
        lg.backward()
        opt_ag.step()
        torch.cuda.synchronize()
        adamw_losses_gpu.append(lg.item())
    adamw_ms = (time.perf_counter() - t1) * 1000.0
    rss_after = rss_kib()

    adamw_loss_max_err = max(abs(a - b) for a, b in zip(adamw_losses_cpu, adamw_losses_gpu))
    adamw_weight_max_err = max(
        (pg.detach().cpu() - pc.detach()).abs().max().item()
        for pc, pg in zip(a_cpu.parameters(), a_gpu.parameters())
    )
    if adamw_loss_max_err > 1e-5 or adamw_weight_max_err > 5e-4:
        raise AssertionError(
            f"AdamW 5-step parity failed: loss_err={adamw_loss_max_err:.3e}, weight_err={adamw_weight_max_err:.3e}"
        )
    if not (adamw_losses_gpu[-1] < adamw_losses_gpu[0] * 0.2):
        raise AssertionError(f"AdamW did not converge: {adamw_losses_gpu}")

    summary = {
        "primitives_checked": len(prim_errs),
        "primitives_max_err": max(prim_errs.values()),
        "model_params_checked": checked_params,
        "fwd_loss_err": fwd_loss_err,
        "max_grad_err": max_grad_err,
        "worst_grad_param": worst_param,
        "sgd_5steps": {
            "loss_init": round(sgd_losses_gpu[0], 5),
            "loss_final": round(sgd_losses_gpu[-1], 5),
            "max_loss_err": sgd_loss_max_err,
            "max_weight_err": sgd_weight_max_err,
            "ms": round(sgd_ms, 2),
        },
        "adamw_5steps": {
            "loss_init": round(adamw_losses_gpu[0], 5),
            "loss_final": round(adamw_losses_gpu[-1], 5),
            "max_loss_err": adamw_loss_max_err,
            "max_weight_err": adamw_weight_max_err,
            "ms": round(adamw_ms, 2),
        },
        "rss_delta_kib": rss_after - rss_before,
    }
    print(json.dumps(summary))
    return 0


def run_harness(args: argparse.Namespace) -> int:
    if args.daemon is None or args.provider_dir is None or args.cublas_provider is None:
        raise RuntimeError("--daemon, --provider-dir, and --cublas-provider are required")

    with tempfile.TemporaryDirectory(prefix="metaflux-pytorch-training-", dir="/tmp") as temporary:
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
                f"PyTorch Training application failed ({result.returncode}):\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )

        payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
        vk_hits = len(re.findall(r"^MF_VULKAN_EXECUTION ", daemon_output, re.M))
        cpu_hits = len(re.findall(r"^MF_CPU_EXECUTION ", daemon_output, re.M))
        mod_match = LOADED_MODULES_RE.search(daemon_output)
        loaded_modules = int(mod_match.group("count")) if mod_match else -1

        if vk_hits < 1000:
            raise RuntimeError(
                f"expected >= 1000 MF_VULKAN_EXECUTION dispatches for E2E training, observed {vk_hits}"
            )
        if cpu_hits != 0:
            raise RuntimeError(f"expected 0 MF_CPU_EXECUTION fallbacks, observed {cpu_hits}")
        if loaded_modules < 0 or loaded_modules > 40:
            raise RuntimeError(f"expected bounded loaded-modules (<= 40), observed {loaded_modules}")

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

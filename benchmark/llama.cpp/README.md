# llama.cpp Diagnostic Interposition Harness

Status: **diagnostic test vehicle, not a product surface.** The supported product
path is the CUDA compatibility layer (`plugins/compat/cuda/`) driving the native
AMDGPU RDNA3 KFD substrate. This directory exists to exercise stock `llama.cpp`
against that substrate while the native route is completed.

## Contents

| File | Purpose |
| --- | --- |
| `metaflux_accel.c` | Interposes `ggml_compute_forward_mul_mat`, packs each weight once into a GPU-visible form, and dispatches every linear projection through the tracked KFD driver bridge. |
| `build_accel.sh` | Generates the kernel blob header from the tracked code object and links the harness against the tracked bridge. |
| `start_server.sh` | Starts stock `llama-server` with `LD_PRELOAD` of the built library. |
| `run_cli.sh` | One-shot `llama-cli` prompt runner with the same preload. |

The harness compiles the **tracked** bridge (`plugins/compat/cuda/abi/driver/src/kfd_driver_bridge.c`)
and the **tracked** gfx1103 code object
(`plugins/backend/amd/direct/rdna3/include/.../native_kernels_blob.hpp`), so it
launches exactly the kernels the product route uses. Nothing here duplicates or
re-implements a kernel.

## Execution route

| Phase | Kernel | Notes |
| --- | --- | --- |
| Prefill (`M >= 16`) | `gemm_wmma_w8a16` | 128x128 WMMA tiles with on-chip dequantization; the M extent is padded to a multiple of 128 because the tile mapping divides by the tile height. |
| Decode (`M < 16`) | `gemm_wmma_w8a16` / `gemv_w8a16_split_k` per row | One dispatch per token row; no M padding, so a single token costs one GEMV rather than a full tile. |

Weight preparation happens once per tensor at load time: GGML rows are
dequantized, then either quantized to int8 with one f16 scale per 128-element
group (default) or stored as f16 (`MF_HARNESS_WEIGHTS=f16`). Preparation is
load-time work, not per-token compute.

No per-token work runs on the CPU. Every projection — including the tied LM head
with its 152064-wide output — dispatches to the GPU, and the harness counts each
CPU fallback so a silent fallback cannot hide a dead device path.

## Verification instruments

The harness carries its own evidence tools because the kernels are hardware-gated:

- Per-tensor parity probe: recomputes sampled output elements from the original
  dequantized weights and reports the worst error (`MF_HARNESS_VERBOSE=1`).
- Whole-dispatch verification: for dispatches below a size budget, recomputes
  every output element from the original weights and reports the worst error
  (`MF_VERIFY_ALL=<count>`).
- LM-head verification: recomputes all 152064 logits and compares both argmaxes
  (`MF_VERIFY_LM_HEAD=1`).
- Op trace: prints the real shapes, strides and thread parameters the backend
  receives (`MF_HARNESS_TRACE=<count>`).
- Pass-through mode: forwards every call to the stock backend, which is the
  control case for any behavioral comparison (`MF_HARNESS_PASSTHROUGH=1`).

## Measured state

Against stock `llama.cpp` with Qwen2.5-7B-Instruct Q4_K_M on the Radeon 780M:

- 394 GPU dispatches for a greedy one-token run, zero CPU fallbacks, zero skipped
  projections, and the first sampled token matches the pure-CPU baseline.
- Whole-dispatch verification on real weights and activations: worst relative
  error 0.18% - 0.39%, consistent with the int8 weight representation.
- LM-head verification: worst absolute logit error 0.21 on a logit of magnitude
  23, and the GPU argmax equals the recomputed reference argmax.

Open defect: the route is numerically correct per dispatch but less precise than
the f32 CPU baseline, because the kernels consume f16 activations. Over a full
28-layer decode the logits drift by roughly 0.2 absolute, which flips near-tie
argmaxes and makes greedy output diverge from the CPU baseline after a few
tokens; chat-templated prompts diverge at the first token. Raising activation
precision is the next slice (work-item-0.1.7.2).

## Invocation

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  bash -c "benchmark/llama.cpp/build_accel.sh"
PORT=8080 benchmark/llama.cpp/start_server.sh [model.gguf]
```

The build writes `libmetaflux_accel.so` beside the sources; it is intentionally
untracked (see `.gitignore`).

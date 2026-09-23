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

- Whole-dispatch verification on real weights and activations: worst relative
  error 0.18% - 0.39%, consistent with the int8 weight representation.
- LM-head verification: worst absolute logit error 0.21 on a logit of magnitude
  23.5, and the GPU argmax equals the recomputed reference argmax.
- `-t 1`: the harness reproduces the pure-CPU continuation ("The capital of
  France is Paris.") with every projection dispatched on gfx1103.
- `-t 12`: the same harness continues plausibly ("... is France") at 0.3
  tokens/s, because llama.cpp's prompt matmuls are not intercepted at all.

Two gaps keep this from being a usable accelerator, both measured here:

1. **Thread participation.** Dispatching only from the thread whose `params->ith`
   is 0 corrupts results as soon as llama.cpp runs more than one compute thread:
   the peers return instantly, the per-node progress accounting loses its
   symmetry, and later nodes read stale data. The harness therefore has every
   participating thread run the dispatch, serialised by a mutex and writing
   identical values. That is correct but pays for one dispatch per thread.

2. **The prompt pass never reaches the harness.** Across every configuration
   tried — `-t 1` and `-t 12`, `--no-op-offload`, prompts from five to sixty
   words — the observed batch sizes are only `m=1` and `m=2`; no dispatch has
   `m >= 16`, so the large prompt matmuls are computed outside the intercepted
   symbol. The BLAS backend's `supports_op` threshold (`ne0, ne1, ne10 >= 32`)
   was ruled out by disabling op offload, and the remaining candidate is a
   second CPU-side matmul entry point. Until this is resolved the prefill is not
   accelerated, and `prefill=0` in the summary reflects that.

A `--no-op-offload` flag is worth passing anyway: it keeps host tensor operations
on the intercepted backend.

## Invocation

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  bash -c "benchmark/llama.cpp/build_accel.sh"
PORT=8080 benchmark/llama.cpp/start_server.sh [model.gguf]
```

The build writes `libmetaflux_accel.so` beside the sources; it is intentionally
untracked (see `.gitignore`).

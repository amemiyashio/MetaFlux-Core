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

The harness interposes the CPU backend's graph entry point, `ggml_graph_compute`.
For each graph it walks the nodes in order, hands every stretch of stock nodes to
the untouched backend, and computes each matmul node on the GPU in between, so a
dispatched node always reads activations its predecessors have produced. The
node is then marked `GGML_OP_NONE` for the stock pass (and restored afterwards)
so the CPU never recomputes it.

| Phase | Kernel | Notes |
| --- | --- | --- |
| Matmul with `M >= 16` | `gemm_wmma_w8a16` | 128x128 WMMA tiles with on-chip dequantization; the M extent is padded to the tile height because the tile mapping divides by it. |
| Matmul with `M < 16` | `gemv_w8a16_split_k` + `split_k_reduce` | One dispatch per row plus one reduction. The k dimension is split (`MF_SPLIT_K`) because a narrow row produces only a handful of workgroups, which leaves the memory latency fully exposed. |

Weight preparation happens once per tensor at load time: GGML rows are
dequantized, then either quantized to int8 with one f16 scale per 128-element
group (default) or stored as f16 (`MF_HARNESS_WEIGHTS=f16`). Preparation is
load-time work, not per-token compute. No per-token work runs on the CPU.

## Measured state

Against stock `llama.cpp` with Qwen2.5-7B-Instruct Q4_K_M on the Radeon 780M,
with the GPU pinned to its peak performance level (`profile_peak`; at the default
`auto` the device idles near 900 MHz and every measurement roughly halves):

- `-t 1`: the harness reproduces the pure-CPU continuation exactly
  ("The capital of France is Paris.") with every matmul dispatched on gfx1103.
- `-t 12`: 4.5 tokens/s with zero CPU fallbacks and one dispatch per node;
  the reference build of this file dispatched twelve times per node and managed
  0.4 tokens/s. The pure-CPU baseline reaches 7.4 tokens/s.
- Whole-dispatch verification on real weights and activations: worst relative
  error 0.18% - 0.39%, consistent with the int8 weight representation.
- LM-head verification: worst absolute logit error 0.21 on a logit of magnitude
  23.5, with the GPU argmax equal to the recomputed reference argmax.

Why the decode rate is still below the CPU baseline, measured rather than
guessed:

- A decode token reads 6.5 GB of weights at the int8 representation. The split-K
  GEMV kernels reach about 27 GB/s on this machine (split_k 4 and 8 are equal
  best; 16 and 32 are worse), against 82 GB/s measured by the repository's own
  memory-bandwidth benchmark on the same path. The kernels, not the memory,
  bound the throughput.
- The pure-CPU baseline reads 4.36 GB per token because GGML's Q4_K packs 4.5
  bits per weight, so it needs roughly half the traffic to go the same distance.
- Closing the gap therefore needs a nibble-packed decode kernel. The repository's
  `gemv_w4a16_split_k` stores one byte per value despite its name, so it saves
  nothing, and its nibble-packed `gemm_wmma_w4a16` only applies to tile-sized M
  (padding a single token to 128 rows was measured at 1.1 tokens/s).
- The prompt pass still arrives as small batches: every observed dispatch has
  `m <= 2` regardless of prompt length, so `prefill` stays zero and the WMMA
  path is not exercised in normal runs.
- Halving the weight volume does not help, which locates the real limit. A
  nibble-packed decode kernel (`gemv_w4a16_nibble_split_k`, added to the tracked
  kernel library and compiled by `build_accel.sh` into a second code object that
  the bridge loads on request) reproduces the CPU continuation exactly under a
  single compute thread and halves the packed weight footprint to 3.25 GB, yet
  measured 4.7 tokens/s against 4.5 for the byte-per-value kernel. The kernel
  therefore is not limited by how many bytes it reads: it reads the weight one
  k step at a time, each step a row stride away from the last, so DRAM row
  locality is poor and only about a third of the streaming bandwidth is reached.
  Restaging the weights into LDS in contiguous tiles is the next step.

Selectable modes: `MF_NIBBLE_KERNEL=<path to the extra code object>` switches
decode to the nibble kernel, and `MF_WMMA_MIN_M`, `MF_SPLIT_K`,
`MF_HARNESS_WEIGHTS` and `MF_HARNESS_PASSTHROUGH` expose the other knobs.

## Invocation

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  bash -c "benchmark/llama.cpp/build_accel.sh"
PORT=8080 benchmark/llama.cpp/start_server.sh [model.gguf]
```

The build writes `libmetaflux_accel.so` beside the sources; it is intentionally
untracked (see `.gitignore`).

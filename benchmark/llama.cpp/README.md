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
with the GPU pinned to `profile_peak` through the repository's host-privilege
helper (at the default `auto` level the device idles near 900 MHz and every
measurement roughly halves):

- **Decode now exceeds the pure-CPU baseline**: 7.8 - 8.2 tokens/s over repeated
  runs against the baseline's 7.4 tokens/s, with zero CPU fallbacks and one
  dispatch per node.
  The reference build of this file dispatched twelve times per node and managed
  0.4 tokens/s.
- **Correctness**: under a single compute thread the harness reproduces the
  pure-CPU continuation exactly, "The capital of France is Paris.", with every
  matmul node dispatched on gfx1103.
- Whole-dispatch verification on real weights and activations: worst relative
  error 0.18% - 0.39% for the byte-per-value representation, consistent with
  int8.
- LM-head verification: worst absolute logit error 0.21 on a logit of magnitude
  23.5, with the GPU argmax equal to the recomputed reference argmax.

The decode path reached that rate through three measured steps, each of which
replaced a guess with evidence:

1. **Graph-level dispatch.** Computing inside `ggml_compute_forward_mul_mat` made
   every worker thread repeat the same dispatch and corrupted results through the
   per-node progress accounting. The harness now interposes the CPU backend's
   graph entry point, dispatches each matmul node once, and marks it a no-op for
   the stock pass (restoring the op afterwards so a reused graph is not skipped).
2. **Split-K decode.** A narrow row produced only a handful of workgroups and
   left the memory latency exposed, at a fixed ~0.86 ms per node. Splitting the k
   dimension with `split_k_reduce` removed that fixed cost.
3. **Four output columns per thread on nibble-packed weights.** The byte-per-
   value kernel read one 32-bit word per k step and re-read the activation for
   every word, which measured far below the bandwidth this device reaches. Taking
   four adjacent columns per thread makes each weight read a 16-byte vector and
   each activation read a 16-byte vector shared by those four columns.

Two further measurements from the multi-threaded accuracy work:

- **The pure-CPU baseline is thread-count independent**: it prints the same
  continuation with one compute thread and with twelve, so it is a valid
  reference for the GPU path.
- **Lossless f16 weights give exact multi-thread parity.** With `MF_F16_COL=1`
  the harness reproduces the CPU token stream at twelve threads as well, which
  locates the drift in the weight quantization rather than in the f16 activation
  representation. That mode is correct but not yet fast (0.3 against 7.4-8.2
  tokens/s), because f16 weights cost four times the nibble representation and
  its kernel is not tuned; making the precise path fast is the remaining work.

Two findings worth keeping:

- **A nibble kernel alone changed nothing** (4.7 against 4.5 tokens/s) because the
  first nibble kernel kept the same one-word-per-k-step load pattern; halving the
  bytes does not help when loads, not bytes, are the limit. The benefit appears
  only once the load count per weight byte drops with it.
- **A kernel built with `clang -c` cannot be loaded**: the runtime rejects it as
  an invalid code object (HSA status 4112) because a bare object carries no
  kernel descriptors. `build_accel.sh` therefore links with `-shared`, which is
  what the repository's own kernel library was built with.

Selectable modes: `MF_NIBBLE_KERNEL=<path to the extra code object>` switches
decode to the nibble kernel, and `MF_WMMA_MIN_M`, `MF_SPLIT_K`,
`MF_HARNESS_WEIGHTS` and `MF_HARNESS_PASSTHROUGH` expose the other knobs. A
streaming probe (`MF_STREAM_TEST=1`) measures the read bandwidth this device
reaches over the same buffers the decode kernels use.

Open items: the prompt pass still arrives as batches of at most two tokens, so
the WMMA prefill path is never exercised in normal runs, and the f16 activation
representation still lets a near-tie argmax differ from the f32 CPU path when
llama.cpp runs more than one compute thread (work-item-0.1.7.3).

## Invocation

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  bash -c "benchmark/llama.cpp/build_accel.sh"
PORT=8080 benchmark/llama.cpp/start_server.sh [model.gguf]
```

The build writes `libmetaflux_accel.so` beside the sources; it is intentionally
untracked (see `.gitignore`).

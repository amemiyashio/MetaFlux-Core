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

## Non-matmul operators

Matmuls are not the whole graph. A census of the decode graph counts 197 matmuls
against 57 RMS_NORM, 140 ADD, 57 MUL, 56 ROPE, 28 FLASH_ATTN_EXT and 28 GLU
nodes, so leaving those on the CPU only releases part of the repository's
kernels. Five families now dispatch through the repository's tracked kernels:
`rmsnorm_f32`, `elementwise_{add,mul}_f32`, `glu_silu_mul_f32`,
`rope_neox_f32` and `flash_attn_f32`, which covers every operator family of the
decode graph; only the matmul path used the device before.

llama.cpp allocates its tensors as plain host memory. The device cannot read
those pages, so the first dispatch attempt faulted the queue with a page-not-
present error. The gap was closed in the bridge rather than the harness:
`mf_kfd_bridge_register_host_range()` locks a host range with
`hsa_amd_memory_lock`, caches it by `(ptr, len)` and hands back the device
address, so a tensor is registered once and reused for every later dispatch.

Correspondence between the operand layouts is what makes a dispatch exact: a
kernel is only used when every operand is contiguous over the same extent, and
an elementwise destination is rejected unless it shares an operand's base address
or the ranges are pairwise disjoint. A few families carry their own rule:

- The gated linear unit is matched in its two-source form only,
  `dst = silu(src0) * src1`, which is what the measured graph produces; the
  single-source split form has a different indexing rule and is left to the stock
  pass.
- The attention node is matched for the shape the graph produces: grouped-query
  heads, an f16 key/value cache, an additive f16 mask, no sink, no bias, no
  softcap and F32 score precision. Its kernel gives one workgroup per (query
  token, query head): the score pass keeps each key's score in local memory, the
  workgroup reduces the maximum and then the sum, and the value pass walks the
  keys once per output element. A key the mask excludes scores minus infinity and
  contributes nothing. The value accumulator is rounded to f16 after every step,
  because that is what the stock implementation does for an f16 cache.
- **f16 storage must be reinterpreted, not converted.** Reading a cached f16
  value as an integer and casting it to a float converts the integer value
  instead of the bits it stands for, which produced 1e4-scale garbage in the
  attention output while the addressing and the dispatch were correct. The
  library's `as_half((ushort)...)` idiom is what reinterprets the bits, and the
  same mistake is worth remembering wherever a kernel reads f16 tensors.
- The rotation is matched for the halved-pair convention with a full rotation,
  no frequency factors and no YaRN extrapolation. Its cosine and sine table is
  built on the host with ggml's own formula (`theta` starts at the position and
  is multiplied by `freq_base^(-2/n_dims)` after each pair), so the device
  rotates by exactly the same angles rather than by its own approximation. One
  workitem rotates one pair and reads both elements before writing either, so an
  in-place rotation is safe.

**The dispatch is opt-in, and the reason is measured.** Against the same run with
the dispatch disabled, the device's rounding differs from the stock kernels' in
the last place, which is enough to flip a near-tie argmax in a long greedy run.
On a 120-token prompt that degenerates into a list, the first differing character
was 113 for the norm family alone, 453 for the rotation alone, and 196 with every
family enabled under lossless weights at twelve threads; short runs agree
exactly, and the one-thread and twelve-thread streams agree with each other. The
default therefore keeps the stock passes for these four families, which is the
configuration the harness's token-stream exactness was measured on, and
`MF_GPU_OPS` selects them explicitly: `1` for all of them, or one of `norm`,
`add`, `mul`, `ew`, `glu`, `rope`, `attn`. `0` is the default spelled out.

With `MF_GPU_OPS=1` at `-t 1` the run dispatches 513 norm, 1495 elementwise, 252
gated-linear-unit, 504 rotation and 252 attention nodes with
`rejected=0 direct_calls=0`, and reproduces "The capital of France is Paris."
exactly.

The attention kernel is verified against the arithmetic the stock implementation
documents, swept over every head, query token and a sample of output dimensions
of the checked dispatches (`MF_ATTN_CHECK=<n>`): the worst relative difference is
1.5e-05 at the first dispatch and reaches 2e-07 later. Two things are worth
recording about measuring it. The device result cannot be compared against a
stock pass restricted to the single node, because for this operator the stock
implementation's tiled path is planned for the whole graph and produces a wrong
result when it is handed a one-node plan; the check therefore compares against
the documented arithmetic. And on a long greedy run the attention dispatch
reproduces the stock text for the first ~140 characters and then flips a near-tie
token, which is the same last-place behaviour the other families show.

**The score pass had to become cooperative before the kernel was worth having.**
One workitem per key meant every thread of a wave walked a row of its own, so
every access landed on a different cache line; prompt processing measured 19.7
against the stock path's 34.9 tokens/s. Eight workitems now share a key row, each
summing one slice of it and combining the slices in local memory, which makes a
wave's reads consecutive. Measured on the same prompt and thread count:

| dispatch | prompt | generation |
| --- | --- | --- |
| off (stock attention) | 33.5-34.4 | 6.1-6.3 |
| on (this kernel) | 31.9-32.1 | 6.9 |

So prompt processing reaches 94% of the stock path and decode runs about 11%
ahead of it. Two defects were caught by the checks rather than by reading the
code, and both are worth keeping in mind: the lane slice used the wrong divisor,
which summed only a quarter of each key row and silently produced wrong text
while every counter looked healthy, and a lane whose key lies past the end of the
cache must not contribute to the maximum, because a maximum of zero against
scores near -124 underflows the exponentials to zero. Rate is parity within
run-to-run spread, because these operators are small enough that one dispatch
each costs what the CPU work cost; the throughput comes from the matmul path.

One defect found while verifying is worth recording, because it invalidated the
first attempt silently. When a node passed the cheap structural match but the
full layout or registration check then rejected it, the graph walk had already
advanced past the node, so the stock pass never computed it and the node vanished
from the graph. The dispatch counts looked healthy while the output was garbage.
The walk now restarts the stock stretch at that node, and a node is only retired
once its dispatch actually succeeded.

Every family of the decode graph now dispatches, and the attention kernel is at
or above the stock path's rate. What remains is the last-place agreement between
the device and the stock passes, and the native client route the work item's Exit
Gate asks for.

Selectable modes: `MF_NIBBLE_KERNEL=<path to the extra code object>` switches
decode to the nibble kernel, and `MF_WMMA_MIN_M`, `MF_SPLIT_K`,
`MF_HARNESS_WEIGHTS` and `MF_HARNESS_PASSTHROUGH` expose the other knobs. A
streaming probe (`MF_STREAM_TEST=1`) measures the read bandwidth this device
reaches over the same buffers the decode kernels use.

## Prefill

The prompt pass was not accelerated because it never reached the harness at all.
llama.cpp registers an OpenBLAS backend whose `supports_op` claims any matmul
whose dimensions reach 32, and that backend computes those on the CPU outside the
symbol this harness intercepts. The only lever is the device query itself, so the
harness interposes `ggml_backend_dev_supports_op` and reports the BLAS device as
unable to run an op (`MF_ALLOW_BLAS=1` restores the stock behaviour). Prompt
matmuls then stay on the CPU backend, where the harness dispatches them:

- The graph for a 60-token prompt now carries batches up to `max_m=199` instead
  of two, and the prefill dispatches 193 nodes through the WMMA kernel.
- With nibble-packed weights the harness routes a batched matmul to the embedded
  `gemm_wmma_w4a16`, which reads exactly the layout the harness packs, so prefill
  needs no second weight copy.
- Measured against the pure-CPU baseline on the same 60-token prompt:
  **37.7 tokens/s against 13.8** for prompt processing (about 2.7x), with decode
  at parity (6.1-8.2 against 6.8-8.2 depending on run and clock state).

Remaining: the multi-threaded token stream matches the CPU baseline only with
lossless f16 weights (`MF_F16_COL=1`), which is correct but slower than the
nibble path, so exactness and peak speed do not yet hold together
(work-item-0.1.7.3).

## Invocation

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  bash -c "benchmark/llama.cpp/build_accel.sh"
PORT=8080 benchmark/llama.cpp/start_server.sh [model.gguf]
```

The build writes `libmetaflux_accel.so` beside the sources; it is intentionally
untracked (see `.gitignore`).

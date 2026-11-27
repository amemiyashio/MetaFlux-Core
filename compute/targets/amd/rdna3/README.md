# AMD RDNA3 Mathematical Target

This module owns mathematical kernels, embedded code-object data, packing/tiling,
C17 dispatch and C++ worker math. Execution owns KFD memory/devices/queues;
runtime assembles the host.

| Entry | Current scope |
| --- | --- |
| dispatch/src/target.c, descriptor format | W4 group32 GEMM, Affine U4/I6B/I8 GEMM and causal GQA128 FlashAttention (`MF_COMPUTE_FLASH_ATTENTION`) with shape/layout/type/generation gates |
| dispatch/src/affine_matmul.c, descriptor format | Group16/group32 affine U4/I6B/I8 weights, per-group F32 scales, optional offsets and F32 activations/output |
| dispatch/src/target.c, native format | Matmul, norm, add/mul/GLU, RoPE and attention, each with its own validation |
| worker/src/worker.cpp, prepared format | Supported proven semantics using worker execution resources |
| src/* registry executors | Context dispatch (W4/Affine GEMM and FlashAttention verified on `gfx1103`), or context-free validation/planning followed by Unsupported |
| src/* source-string helpers | Some are algorithm sketches; separate from real kernels/native.cl assets |

Descriptor W4 requires F32/I4/F32, rank-2 row-major default strides, group32,
K divisible by 256, N divisible by 128, alpha=1, beta=0, no transpose/epilogue/
zero-point, valid addresses and bounded dimensions. Descriptor FlashAttention
supports BSHD and BHSD F16/F32 layouts (rejecting non-standard strides) and
builds/caches a thread-local causal mask when `is_causal` is set.
[Registered compute](../../../../tests/architecture/registered_compute.cpp)
checks real `gfx1103` output for W4 GEMM, Affine U4 GEMM and causal GQA128
FlashAttention through `OperatorRegistry`, and rejects FP8, invalid strides and
stale generations.

FP8, W2/W3, Direct-LDS, FlashDecoding, speculative, direct-to-KV and power-steering
names/models do not establish complete registered execution. New work needs a selected
entry and parameters verified with numerical and lifecycle tests. Benchmark
throughput is separate from full-model acceptance and retained performance failures.
See the [capability scan](../../../../docs/architecture/module-capabilities.md).

## Delivered native GPU path

[Matmul dispatch](dispatch/src/matmul.c) selects shared-row W4 GEMV for 2–31
rows and WMMA for supported M>=32 inputs; single-row split-K and the W8 M16
transition retain their existing routes. This avoids padding a sixteen-row
decode workload to a 128-row WMMA tile. Adapter tensor-format gates and the
descriptor restrictions above still apply.

For affine I8 GEMM with 5–8 active rows and multiple K partitions, dispatch
selects one row workgroup per partition. It shares decoded weights across
all live rows and writes partials in `[row][partition][column]` order for the
existing reducer. Both scale-only weights and weights with offsets take this
path. The selector uses the GEMM dimensions and launches the existing GPU
kernels with the same number of submissions. [Affine dispatch](dispatch/src/affine_matmul.c) · [Numerical and hardware validation](../../../../docs/performance/2026-11-19-i8-decode-study.md)

[Native attention](kernels/native.cl) keeps maximum and exponential-sum
reductions in separate existing LDS regions. This repairs a reproduced
cross-wave scratch overwrite without moving mathematics to CPU.
The [blob generator](tools/generate_kernel_blob.py) regenerates the embedded
gfx1103 code object; its `--check` mode verifies source/blob consistency in the
pinned ROCm environment.

The [W4](../../../../adapters/ggml/tests/test_w4a16_route.c) and
[affine](../../../../adapters/ggml/tests/test_affine_route.c) regressions cover
numerical behavior. The [full-model report](../../../../docs/performance/2026-11-10-gpu-midsize.md)
separately records logits, quality, generation, concurrency and telemetry,
including rejected baseline evidence. These results qualify the specified
short-context model route, not every registry executor or the hardware ceiling.

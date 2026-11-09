# AMD RDNA3 Mathematical Target

This module owns mathematical kernels, embedded code-object data, packing/tiling,
C17 dispatch and C++ worker math. Execution owns KFD memory/devices/queues;
runtime assembles the host.

| Entry | Current scope |
| --- | --- |
| dispatch/src/target.c, descriptor format | Exact W4 group32 GEMM subset with shape/layout/type/generation gates |
| dispatch/src/target.c, native format | Matmul, norm, add/mul/GLU, RoPE and attention, each with its own validation |
| worker/src/worker.cpp, prepared format | Supported proven semantics using worker execution resources |
| src/* registry executors | Context dispatch, or context-free validation/planning followed by Unsupported |
| src/* source-string helpers | Some are algorithm sketches; separate from real kernels/native.cl assets |

Descriptor W4 requires F32/I4/F32, rank-2 row-major default strides, group32,
K divisible by 256, N divisible by 128, alpha=1, beta=0, no transpose/epilogue/
zero-point, valid addresses and bounded dimensions.
[Registered compute](../../../../tests/architecture/registered_compute.cpp)
checks real output and rejects FP8 and stale generations.

FP8, W2/W3, Direct-LDS, FlashDecoding, speculative, direct-to-KV and power-steering
names/models do not establish complete registered execution. Direct native
attention does not imply generic descriptor attention. New work needs a selected
entry and parameters verified with numerical and lifecycle tests. Benchmark
throughput is separate from full-model acceptance and retained performance failures.
See the [capability scan](../../../../docs/architecture/module-capabilities.md).

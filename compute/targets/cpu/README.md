# CPU Mathematical Target

These executors register GEMM, attention, flash attention/decoding, speculative
verification, direct-to-KV, power steering and dequantization interfaces. A matching
mf_compute_context delegates descriptor execution through execute_context; actual
support belongs to the injected context. Without a context, current executors
validate arguments and sometimes plan work, then return Unsupported.

This is not a complete CPU numerical operator library. Working CPU Kernel IR
interpretation/JIT/AOT execution lives in [execution/cpu](../../../execution/cpu/README.md)
and [compiler](../../../compiler/README.md), with different inputs and semantics.
[Operator core tests](../../core/tests/operator_core_test.cpp) check planning,
validation and Unsupported behavior. Completion of an operator needs a numerical
implementation/context, output and invalid-input tests, and an application route
that invokes it. See the [scan](../../../docs/architecture/module-capabilities.md).

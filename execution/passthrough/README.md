# GPU Passthrough Backend Skeleton

**State: experimental skeleton; not a qualified execution backend.**
METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH defaults to ON, which builds this component.
The default native Provider registry does not add it.

The [source](src/gpu_passthrough.cpp) probes a vendor driver, enumerates devices
and forwards parts of module loading. Critical semantics remain incomplete:

- submit uses a fixed four-record argument sketch, ignores queue/event ownership,
  collapses either driver launch result to zero and returns success.
- synchronize_queue returns success without waiting for completion.
- copy returns Unsupported despite the advertised COPY capability.
- Context, queue and memory allocation/destruction callbacks are absent.

The [plugin loader](../../runtime/assembly/src/backend_plugin.cpp) rejects this
incomplete capability table. Direct calls to the exported entry points retain
these limitations; success is not evidence of completed work.

Completion requires correct function/argument decoding, capability reporting,
owned resources, error propagation and genuine completion, with numerical,
failure and destruction-order tests. This documentation does not repair or
promote the component. It is separate from the implemented C17
[CUDA/NVML vendor helper](../../adapters/cuda/passthrough/README.md).
See the [scan](../../docs/architecture/module-capabilities.md).

# Execution

Execution owns devices, contexts, memory, opaque code loading, queues, events,
completion and reclamation. Compute owns math; compiler owns source lowering.

| Module | Current state | Remaining boundary |
| --- | --- | --- |
| [cpu](cpu/README.md) | Interpreter and compiled-artifact execution | Accepted IR/ABI subset |
| amd/kfd | C17 bridge and C++ owners share low-level device/allocation/AQL/wait mechanisms; bridge symbol cache guarded by `symbol_cache_mutex` with owned names | Independent resources; C17 bridge retains a single process-global `g_kfd` owner |
| [vulkan](vulkan/README.md) | Bounded SPIR-V/device/queue/timeline and optional host integration | Fixed-backend framework, import and deployment matrices |
| [passthrough](passthrough/README.md) | Bounded C ABI v1 CUDA Driver forwarding + dynamic plugin `libmetaflux_passthrough_backend.so` with real error/timeout propagation, H2D/D2H/D2D copy, PTX launch and ordered teardown (mock-driver and `RuntimePluginLoader` tests passing) | Physical NVIDIA GPU/driver qualification remains separate from mock-driver contract tests |

Native providers are composed by runtime/assembly; C ABI availability does not
make every module a complete dynamic plugin. Pending/deferred reclamation after
a timeout is a lifetime mechanism, not itself missing implementation.
See the [capability scan](../docs/architecture/module-capabilities.md).

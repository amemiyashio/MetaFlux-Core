# Execution

Execution owns devices, contexts, memory, opaque code loading, queues, events,
completion and reclamation. Compute owns math; compiler owns source lowering.

| Module | Current state | Remaining boundary |
| --- | --- | --- |
| [cpu](cpu/README.md) | Interpreter and compiled-artifact execution | Accepted IR/ABI subset |
| amd/kfd | C17 bridge and C++ owners share low-level device/allocation/AQL/wait mechanisms | Independent resources; existing C bridge global state remains |
| [vulkan](vulkan/README.md) | Bounded SPIR-V/device/queue/timeline and optional host integration | Fixed-backend framework, import and deployment matrices |
| [passthrough](passthrough/README.md) | Experimental backend skeleton | Error propagation, resources and real completion |

Native providers are composed by runtime/assembly; C ABI availability does not
make every module a complete dynamic plugin. Pending/deferred reclamation after
a timeout is a lifetime mechanism, not itself missing implementation.
See the [capability scan](../docs/architecture/module-capabilities.md).

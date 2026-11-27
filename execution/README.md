# Execution

Execution owns devices, contexts, memory, opaque code loading, queues, events,
completion and reclamation. Compute owns math; compiler owns source lowering.

Every execution backend implements the uniform `mf_backend_api_v1` dynamic plugin
contract and declares its architectural role via `mf_backend_descriptor_ext_v1`
(`BackendClass` + `ArtifactFormat`):

| Backend class | Plugin library (`backend_id`) | Source directory | Artifact format | Remaining boundary |
| --- | --- | --- | --- | --- |
| `NATIVE_HARDWARE` | `libmetaflux_backend_amd_kfd.so` (`amd-kfd`) | `amd/kfd` | `AMD_HSACO` | Live `gfx1103` plugin + C17 bridge (`symbol_cache_mutex` guarded); C17 bridge retains single process-global `g_kfd` owner |
| `NATIVE_HARDWARE` | `libmetaflux_backend_nvidia_cuda.so` (`nvidia-cuda`) | [passthrough](passthrough/README.md) | `PTX` | Mock-driver & Session multi-plugin tests passing; physical NVIDIA GPU/driver qualification remains separate |
| `PORTABLE_API` | `libmetaflux_backend_vulkan.so` / `libmetaflux_vulkan_backend.so` (`vulkan-portable`) | [vulkan](vulkan/README.md) | `SPIRV` | Built under `vulkan` profile; fixed-backend framework, import and multi-vendor matrices remain separate |
| `HOST_REFERENCE` | `libmetaflux_backend_cpu.so` (`cpu-reference`) | [cpu](cpu/README.md) | `KERNEL_IR` | Accepted Kernel IR / ABI subset |

Hosts can assemble backends either via explicit dynamic plugin paths
(`METAFLUX_BACKEND_PLUGINS` / `make_registry_from_plugins()`) or via the default
static registry. Pending/deferred reclamation after a timeout is a lifetime
mechanism, not itself missing implementation.
See [plugin architecture](../docs/architecture/plugin-architecture.md) and the
[capability scan](../docs/architecture/module-capabilities.md).

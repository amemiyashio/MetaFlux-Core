# Execution (Layer 3 — Execution Model Engines)

Execution owns execution-model engines and target API stacks (native hardware
dispatch, CUDA Driver execution, Vulkan Compute execution). Hardware-specific
platform plugins (CPU, AMD KFD GPU, future ARM/RISC-V/FPGA/NPU) live below this
layer in [platform](../platform/README.md). Compute owns math; compiler owns
source lowering.

Every execution engine implements the uniform `mf_backend_api_v1` dynamic
plugin contract and self-describes via `mf_backend_descriptor_ext_v1`
(`BackendClass`, `DeviceKind`, `TargetArch`, `ArtifactFormat`):

| Backend class | Plugin library (`backend_id`) | Source directory | Artifact format | Remaining boundary |
| --- | --- | --- | --- | --- |
| `NATIVE_HARDWARE` | `libmetaflux_exec_native.so` (`exec-native`) | [native](native/README.md) | `AMD_HSACO \| KERNEL_IR \| PTX` | Zero compile-time link to `platform/`; dynamically loads Layer 2 platform plugins via `METAFLUX_NATIVE_PLATFORMS` (`session-native-exec` live `gfx1103` + CPU verified) |
| `NATIVE_HARDWARE` | `libmetaflux_exec_cuda.so` (`nvidia-cuda`) | [cuda](cuda/README.md) | `PTX` | Mock-driver & Session multi-plugin tests passing; physical NVIDIA GPU/driver qualification remains separate |
| `PORTABLE_API` | `libmetaflux_exec_vulkan.so` / `libmetaflux_vulkan_backend.so` (`vulkan-portable`) | [vulkan](vulkan/README.md) | `SPIRV` | Built under `vulkan` profile; fixed-backend framework, import and multi-vendor matrices remain separate |

Layer 2 hardware platform plugins (`libmetaflux_platform_amd_kfd.so` and
`libmetaflux_platform_cpu.so`) live in [platform](../platform/README.md) and can
be plugged into `exec-native` via `METAFLUX_NATIVE_PLATFORMS` or loaded
directly by `runtime/assembly`.

Hosts can assemble backends either via explicit dynamic plugin paths
(`METAFLUX_BACKEND_PLUGINS` / `make_registry_from_plugins()`) or via the default
static registry. Pending/deferred reclamation after a timeout is a lifetime
mechanism, not itself missing implementation.
See [plugin architecture](../docs/architecture/plugin-architecture.md) and the
[capability scan](../docs/architecture/module-capabilities.md).

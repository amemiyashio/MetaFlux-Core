# Execution (Layer 3 — Execution Model Engines)

Execution owns execution-model engines and target API stacks (native hardware
dispatch, CUDA Driver execution, Vulkan Compute execution). Hardware-specific
device drivers (CPU, AMD KFD GPU, future ARM/RISC-V/FPGA/NPU) live below this
layer in [drivers](../drivers/README.md). Compute owns math; compiler owns
source lowering.

Every execution engine implements the uniform `mf_backend_api_v1` dynamic
plugin contract and self-describes via `mf_backend_descriptor_ext_v1`
(`BackendClass`, `DeviceKind`, `TargetArch`, `ArtifactFormat`):

| Backend class | Plugin library (`backend_id`) | Source directory | Artifact format | Remaining boundary |
| --- | --- | --- | --- | --- |
| `NATIVE_HARDWARE` | `libmetaflux_exec_native.so` (`exec-native`) | [native](native/README.md) | `AMD_HSACO \| KERNEL_IR \| PTX` | Zero compile-time link to `drivers/`; dynamically loads Layer 2 driver plugins via `METAFLUX_NATIVE_DRIVERS` (`session-native-exec` live `gfx1103` + CPU verified) |
| `NATIVE_HARDWARE` | `libmetaflux_exec_cuda.so` (`nvidia-cuda`) | [cuda](cuda/README.md) | `PTX` | Mock-driver & Session multi-plugin tests passing; physical NVIDIA GPU/driver qualification remains separate |
| `PORTABLE_API` | `libmetaflux_exec_vulkan.so` / `libmetaflux_vulkan_backend.so` (`vulkan-portable`) | [vulkan](vulkan/README.md) | `SPIRV` | Built under `vulkan` profile; fixed-backend framework, import and multi-vendor matrices remain separate |

Layer 2 hardware device driver plugins (`libmetaflux_driver_amd_kfd.so` and
`libmetaflux_driver_cpu.so`) live in [drivers](../drivers/README.md) and can be
plugged into `exec-native` via `METAFLUX_NATIVE_DRIVERS` or loaded directly by
`runtime/assembly`.

Hosts can assemble backends either via explicit dynamic plugin paths
(`METAFLUX_BACKEND_PLUGINS` / `make_registry_from_plugins()`) or via the default
static registry. Pending/deferred reclamation after a timeout is a lifetime
mechanism, not itself missing implementation.
See [plugin architecture](../docs/architecture/plugin-architecture.md) and the
[capability scan](../docs/architecture/module-capabilities.md).

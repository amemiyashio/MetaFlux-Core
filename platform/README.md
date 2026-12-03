# Hardware Platforms (`platform/`)

Layer 2 of MetaFlux Core. Each hardware platform targets a concrete physical
device class and architecture (`CPU`, `GPU`, and future `FPGA` / `NPU` /
ISA-specific targets such as `x86_64`, `ARM64`, `RISC-V`), depends strictly on
`contracts/` plus OS/hardware interfaces, and exports a standalone dynamic
C ABI v1 plugin (`mf_backend_get_api_v1` + `mf_backend_descriptor_ext_v1`).

| Directory | Device Kind | Target Arch | Dynamic Plugin | Responsibility |
| --- | --- | --- | --- | --- |
| [cpu/](cpu/README.md) | `CPU` | `GENERIC` (extensible to `X86_64` / `ARM64` / `RISCV64`) | `libmetaflux_platform_cpu.so` (`cpu-reference`) | Host CPU memory, queue and Kernel IR execution |
| `gpu/amd-kfd/` | `GPU` | `AMD_RDNA3` | `libmetaflux_platform_amd_kfd.so` (`amd-kfd`) | Direct `/dev/kfd` + HSA AQL queues, zero-copy APU memory, fences and HSACO execution (plus C17 bridge for direct-path benchmarking) |
| `gpu/amd-power/` | `GPU` | `AMD` | static `MetaFlux::AmdPower` + `metaflux-power-ctl` | Model-scoped AMD GPU efficiency/performance power policies (`0x1002:0x1900` / `0x15bf`), config/telemetry, RAII restore (consumes OS permissions via top-level [os/](../os/README.md)) |
| [vulkan-uni/](vulkan-uni/README.md) | `GPU` | `VULKAN_SPIRV` | `libmetaflux_platform_vulkan_uni.so` (`vulkan-uni`) | Universal high-performance Vulkan 1.3/1.4 compute platform: pure `dlopen("libvulkan.so.1")`, dedicated Async Compute queues, 3-tier ReBAR/DeviceLocal slab allocator, `MFSPV2` BDA + 256B Push Constants, Wave32 `VK_KHR_cooperative_matrix`, 16-slot Command Batching Ring, persistent `VkPipelineCache`, hybrid spin-wait |

Host OS interaction primitives (such as Linux sysfs permissions and udev/tmpfiles/sudoers/polkit rule lifecycle) live in the dedicated top-level [os/](../os/README.md) layer rather than inside hardware `platform/`.

Execution engines such as [execution/native](../execution/native/README.md)
load platform plugins dynamically at runtime via `mf_backend_api_v1` with zero
compile-time link coupling. Future FPGA, NPU, ARM64 or RISC-V platforms plug
into this layer by implementing the same C ABI contract without modifying
`execution/` or `runtime/`.

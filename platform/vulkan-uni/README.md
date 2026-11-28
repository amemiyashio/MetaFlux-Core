# MetaFlux Universal Vulkan Hardware Platform (`platform/vulkan-uni`)

Layer 2 universal high-performance Vulkan 1.3/1.4 compute platform plugin
exporting `mf_backend_api_v1` and `mf_backend_vulkan_uni_ext_v1`.

## Design

- **Zero hard Vulkan ELF link**: compiled with `VK_NO_PROTOTYPES` and loads
  `libvulkan.so.1` (or `METAFLUX_VULKAN_UNI_LOADER`) dynamically via `dlopen`.
- **Dedicated Async Compute Queues**: prefers dedicated `COMPUTE && !GRAPHICS`
  queue families with multi-queue round-robin allocation.
- **3-Tier Slab Sub-Allocator**:
  - Tier A (`ReBAR / Unified VRAM`): persistently mapped
    `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` 64 MiB slabs with BDA.
  - Tier B (`Discrete VRAM + Staging`): pure `DEVICE_LOCAL` slabs backed by a
    reusable `HOST_CACHED` staging buffer for high-throughput H2D/D2H transfers.
- **Zero-Allocation Dispatch Path**:
  - Supports `MFSPV2` (BDA + 256-byte Push Constants, optional
    `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` Wave32/Wave64 control,
    SPIR-V specialization constants), legacy `MFSPV`, and raw SPIR-V.
  - 16-slot Command Buffer batching ring with pipeline-bind elision,
    lightweight `VkMemoryBarrier2` intra-batch barriers, `VK_KHR_push_descriptor`
    for SSBO kernels, persistent on-disk `VkPipelineCache`, and hybrid
    spin-then-`vkWaitSemaphores` completion waits.

## Environment Knobs

- `METAFLUX_VULKAN_UNI_LOADER`: override path to Vulkan ICD/loader shared library.
- `METAFLUX_VULKAN_UNI_ALLOW_SOFTWARE=1`: allow `VK_PHYSICAL_DEVICE_TYPE_CPU`
  adapters (skipped by default).
- `METAFLUX_VULKAN_UNI_BATCH_SIZE`: max compute dispatches coalesced per
  `vkQueueSubmit2` (default `32`, `1` for immediate submit).
- `METAFLUX_VULKAN_UNI_SPIN_US`: user-space timeline spin window in microseconds
  before falling back to `vkWaitSemaphores` (default `20`).
- `METAFLUX_VULKAN_UNI_MEMORY_TIER`: `auto` (default), `rebar`, or `device_local`.

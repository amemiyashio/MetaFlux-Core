# MetaFlux Universal Vulkan Hardware Platform (`platform/vulkan-uni`)

Layer 2 universal high-performance Vulkan 1.3/1.4 compute platform plugin
exporting `mf_backend_api_v1` and `mf_backend_vulkan_uni_ext_v1`.

## Design

- **Zero hard Vulkan ELF link**: compiled with `VK_NO_PROTOTYPES` and loads
  `libvulkan.so.1` (or `METAFLUX_VULKAN_UNI_LOADER`) dynamically via `dlopen`.
- **Dedicated Async Compute Queues + Lock-Free Multi-Queue Concurrency**:
  prefers dedicated `COMPUTE && !GRAPHICS` queue families with multi-queue
  round-robin allocation, O(1) flat generation-indexed `SlotTable<T>` handle
  registries, and `std::shared_mutex` reader locks on submission/sync hot paths.
- **3-Tier Slab Sub-Allocator + O(1) Segregated Size-Class Index**:
  - Tier A (`ReBAR / Unified VRAM`): persistently mapped
    `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` 64 MiB slabs with BDA.
  - Tier B (`Discrete VRAM + Pipelined Staging`): pure `DEVICE_LOCAL` slabs
    backed by a 4-slot pipelined `HOST_CACHED` staging ring (`4 x 4 MiB`) that
    overlaps CPU `memcpy` with GPU DMA.
  - Tier C (`Zero-Copy Host Import`): `import_host_memory` via
    `VK_EXT_external_memory_host` imports page-aligned CPU buffers directly as
    GPU BDA buffers with zero host-device copies.
- **Zero-Allocation Dispatch, Hazard Tracking & Command-Graph Replay**:
  - Supports `MFSPV2` (BDA + 256-byte Push Constants, optional
    `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` Wave32/Wave64 control,
    SPIR-V specialization constants), legacy `MFSPV`, and raw SPIR-V.
  - Fine-grained RAW/WAW/WAR hazard tracker using `PACKED_48B` read-only /
    write-only buffer access hints (`MF_BACKEND_ARG_BUFFER_ACCESS_RO/WO`) to
    elide redundant `VkMemoryBarrier2` barriers between independent dispatches
    (e.g. concurrent Q/K/V or Gate/Up projections) and defer `HOST_READ` flushes
    out of intermediate auto-flushes.
  - Reusable Command-Graph Capture & Replay (`begin_capture` / `end_capture` /
    `replay_graph` / `destroy_graph`) records dispatches and D2D copies once
    with `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT` and coalesces up to 64
    consecutive graph replays into a single `vkQueueSubmit2`.
  - GPU-Side Cross-Queue Timeline Event Wait (`queue_wait_event`) chains work
    across multiple Async Compute queues via hardware timeline semaphores with
    zero CPU stall.
  - Zero-syscall user-space completion polling via GPU `vkCmdFillBuffer` into a
    256B `HOST_CACHED | HOST_COHERENT` counter buffer, falling back cleanly to
    `vkWaitSemaphores` after the adaptive spin window.

## Environment Knobs

- `METAFLUX_VULKAN_UNI_LOADER`: override path to Vulkan ICD/loader shared library.
- `METAFLUX_VULKAN_UNI_ALLOW_SOFTWARE=1`: allow `VK_PHYSICAL_DEVICE_TYPE_CPU`
  adapters (skipped by default).
- `METAFLUX_VULKAN_UNI_BATCH_SIZE`: max compute dispatches coalesced per
  `vkQueueSubmit2` (default `64`, `1` for immediate submit).
- `METAFLUX_VULKAN_UNI_SPIN_US`: zero-syscall user-space spin window in
  microseconds before falling back to `vkWaitSemaphores` (default `50`).
- `METAFLUX_VULKAN_UNI_FORCE_BARRIER=1`: force intra-batch barriers between
  every dispatch (for hazard-elision A/B benchmarking).
- `METAFLUX_VULKAN_UNI_MEMORY_TIER`: `auto` (default), `rebar`, or `device_local`.

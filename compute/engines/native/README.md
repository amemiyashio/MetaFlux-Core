# Native Execution Engine (`execution/native`)

Layer 3 execution backend (`libmetaflux_exec_native.so`, `backend_id="exec-native"`)
that dynamically loads Layer 2 hardware platform plugins from `platform/` via
`METAFLUX_NATIVE_PLATFORMS=/path/plat1.so:/path/plat2.so` using only the stable
`mf_backend_api_v1` contract (`contracts/`).

- **Zero compile-time coupling to `platform/`**: links only `MetaFlux::BackendPluginApi`
  and `dl` — adding CPU ISA (`x86_64` / `ARM64` / `RISC-V`), AMD GPU, FPGA or NPU
  platforms requires zero code changes or rebuilds in `execution/native`.
- **Unified multi-device dispatch**: aggregates devices across all loaded platform
  plugins, translates the uniform 48-byte C ABI argument block into each platform's
  declared `argument_format` (`PACKED_48B` or `CPU_BLOCK_V1`), and tears down
  every resource in strict dependency order before calling `dlclose`.

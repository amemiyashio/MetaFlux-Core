# Runtime Assembly

Assembly connects compiler artifacts/semantics, compute implementations and
execution owners to the neutral Session. `make_default_registry()` orders AMD,
Vulkan and CPU capabilities when built and enabled. Factories allow explicit
composition; metafluxd uses this entry. The C17 direct AMD host stays separate.

RuntimePluginLoader accepts an explicit DSO path or built-in backend C table,
validates version, size, capabilities and callbacks, and retains code through
instance lifetime. Resource wrappers retain the instance until resource destruction;
host-context/extension pointers remain borrowed.

`make_plugin_provider()` and `make_registry_from_plugins()` bridge explicitly
loaded C ABI v1 backend plugins (`mf_backend_api_v1` + self-describing
`mf_backend_descriptor_ext_v1` classifying `NATIVE_HARDWARE`, `PORTABLE_API`,
and `HOST_REFERENCE` backends) directly into `runtime::Session`. Setting
`METAFLUX_BACKEND_PLUGINS=/path/a.so:/path/b.so` (with optional
`METAFLUX_BACKEND_PLUGINS_STRICT=1`) switches `make_default_registry()` — and
therefore `metafluxd` — to pure dynamic plugin assembly with zero static vendor
coupling. Discovery, hot upgrade and process isolation remain outside the loader.

[Loader/SDK tests](tests/CMakeLists.txt) and
[plugin integration tests](../../tests/architecture/registration.cmake)
cover independent C fixtures, an installed SDK consumer, multi-plugin
`libmetaflux_exec_cuda.so` + `libmetaflux_platform_cpu.so` Session routing
(`session-plugin`), live `gfx1103` `libmetaflux_platform_amd_kfd.so` +
`libmetaflux_platform_cpu.so` execution (`session-amd-plugin`), and 2-tier
zero-link `libmetaflux_exec_native.so` → `METAFLUX_NATIVE_PLATFORMS` live
`gfx1103` + CPU execution (`session-native-exec`). See
[plugin architecture](../../docs/architecture/plugin-architecture.md) and the
[capability scan](../../docs/architecture/module-capabilities.md).

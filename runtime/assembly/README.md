# Runtime Assembly

Assembly connects compiler artifacts/semantics, compute implementations and
execution owners to the neutral Session. `make_default_registry()` orders AMD,
Vulkan and CPU capabilities when built and enabled. Factories allow explicit
composition; metafluxd uses this entry. The C17 direct AMD host stays separate.

RuntimePluginLoader accepts an explicit DSO path or built-in backend C table,
validates version, size, capabilities and callbacks, and retains code through
instance lifetime. Resource wrappers retain the instance until resource destruction;
host-context/extension pointers remain borrowed.

Native providers are statically assembled. `make_plugin_provider()` bridges an
explicitly loaded C ABI v1 backend plugin plus a host artifact adapter into a
`runtime::Provider` that registers directly with `runtime::Session`. Discovery,
hot upgrade and process isolation are outside the current loader. C++ native
assembly is not an independently stable plugin ABI.

[Loader/SDK tests](tests/CMakeLists.txt) and
[passthrough/session plugin integration tests](../../tests/architecture/registration.cmake)
cover independent C fixtures, an installed SDK consumer, and real dynamic loading
of `libmetaflux_passthrough_backend.so` through both `BackendPlugin::load()` and
`runtime::Session` (with mock-driver numerical execution and ordered teardown);
native CPU/AMD/Vulkan providers remain statically assembled. See
[plugin architecture](../../docs/architecture/plugin-architecture.md) and the
[capability scan](../../docs/architecture/module-capabilities.md).

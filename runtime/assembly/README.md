# Runtime Assembly

Assembly connects compiler artifacts/semantics, compute implementations and
execution owners to the neutral Session. `make_default_registry()` orders AMD,
Vulkan and CPU capabilities when built and enabled. Factories allow explicit
composition; metafluxd uses this entry. The C17 direct AMD host stays separate.

RuntimePluginLoader accepts an explicit DSO path or built-in backend C table,
validates version, size, capabilities and callbacks, and retains code through
instance lifetime. Resource wrappers retain the instance until resource destruction;
host-context/extension pointers remain borrowed.

Native providers are statically assembled. An arbitrary loaded backend still
needs a host/Provider adapter for its artifact and argument formats. Discovery,
hot upgrade and process isolation are outside the current loader. C++ native
assembly is not an independently stable plugin ABI.

[Loader/SDK tests](tests/CMakeLists.txt) cover independent C fixtures and an installed
consumer, not every physical backend as a dynamic package. See
[plugin architecture](../../docs/architecture/plugin-architecture.md) and the
[capability scan](../../docs/architecture/module-capabilities.md).

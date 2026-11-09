# Runtime Session

This component owns prepare/launch orchestration, registry snapshots, capability
filtering, cancellation/generation checks and prepared-call ownership. Its link
dependencies are neutral contracts; [assembly](../assembly/README.md) composes
compilation, math and target implementations.

`Session()` provides the CPU callback route. Other hosts inject a ProviderRegistry.
Registration order sets selection priority. Unsupported preparation/arguments
may select another candidate; an attempted launch returns its result without
retrying on another target. Prepared kernels retain their provider and optional
CPU artifact owner; a borrowed callback requires host-managed executable lifetime.

Provider/PreparedCall is a same-build C++20 interface, not a stable DSO ABI or
multi-device optimizer. Sharing a registry may share provider owners; the host
serializes use unless an implementation explicitly supports concurrency.
[Provider tests](tests/CMakeLists.txt) cover selection, actual callback output,
invalid registration, failure, cancellation and retained owners. Backend deployment
qualification remains separate. See the [scan](../../docs/architecture/module-capabilities.md).

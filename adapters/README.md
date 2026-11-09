# Adapters

Adapters translate ecosystem APIs, handles and tensors into MetaFlux requests.
They own compatibility behavior; compute owns math and execution owns queues.

| Module | Current boundary | Remaining qualification |
| --- | --- | --- |
| [cuda](cuda/README.md) | C17 Driver/NVML and bounded cuBLAS providers; independent vendor mode | Per-API/profile, framework and model behavior |
| [ggml](ggml/README.md) | Pinned client ABI and supported shapes through the C17 AMD host | Additional graph/types, models and performance goals |

Provider DSOs, ggml backend DSOs and runtime Provider have different contracts.
An exported symbol or compatible plugin version does not establish complete
application support. See the [capability scan](../docs/architecture/module-capabilities.md).

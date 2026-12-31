# L04 `storage/` — Tiered Memory, Block I/O & NVMe Engine

Top-level Layer `L04` (`storage.*`, allowed dependencies: `{L00, L02, L03, L04}`).

- `storage/blockio/` — Pure-C17 NVMe self-check, bounded calibration, and dual-ring async `io_uring` + `O_DIRECT` block engine (consumes OS-neutral `metaflux/os/async_io.h`).
- `storage/kvstore/` — Pure-C17 persistent NVMe KV store, virtual KV hot/cold pager, 2-level spherical sparse router (`DeepSelect`), and MoE expert NVMe tiering.
- `storage/tiering/` — C++20 multi-ISA (`scalar`, `x86_64` AVX-512/AVX2, `arm64` NEON, `riscv64` RVV) 3-level NVMe codec, `L2SlabPool`, and asynchronous `NvmeSpiller`.

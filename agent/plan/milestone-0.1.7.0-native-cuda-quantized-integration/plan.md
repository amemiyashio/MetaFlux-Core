---
id: milestone-0.1.7.0
delivery: 0.1.7.0
release: v0.1.7
status: Active
budgets: provisional
depends_on: [milestone-0.1.0.0, milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.1.4.0, milestone-0.1.5.0, milestone-0.1.6.0]
areas: [compat.cuda, backend.amdgpu_rdna3_kfd_direct, driver, operators, performance]
updated: 2026-09-24
---

# milestone-0.1.7.0: Full-GPU Transparent Execution on the Radeon 780M

## Outcome

Unmodified accelerator applications execute their complete workload on the physical AMD Radeon 780M
APU (gfx1103) through the MetaFlux execution substrate: prefill and decode both dispatch to native
quantized kernels over `/dev/kfd` HSA queues, and no CPU compute path, padded-tile shortcut or
interposition bypass remains anywhere in the chain. The reference client is stock `llama.cpp`
serving Qwen2.5-7B-Instruct Q4_K_M, which must return correct text with a decode rate above the
pure-CPU baseline.

## Scope

Included:
- **GPU decode path**: M<=4 quantized projections dispatch to the native Split-K GEMV kernels
  rather than being padded to a 256-row WMMA tile, so decode costs scale with tokens, not tiles.
- **Zero CPU compute**: every CPU fallback inside a GPU execution route is removed, including the
  small-GEMM fallback in the direct execution route and the M<16 bypass in the diagnostic harness.
- **Native route qualification**: stock clients reach the substrate through `libcuda.so.1` and
  `libcublas.so` in `plugins/compat/cuda/`, not through `LD_PRELOAD` interposition.
- **Measured evidence**: prefill and decode throughput, launch latency and numerical parity are
  recorded as reproducible measurement artifacts rather than prose claims.

Excluded:
- Application-level model fine-tuning or quantization retraining.
- cuBLASLt surface breadth beyond the profiles exercised by the verified client corpora.

## Decisions to Close

- None (governed by decision-0075 and decision-0076).

## Workstreams

| Workstream | Status | Deliverable |
| --- | --- | --- |
| [work-item-0.1.7.1](work/work-item-0.1.7.1-cuda-driver-quantized-pipeline.md) | Active | Native KFD HSA queue submission on the driver hot-path |
| [work-item-0.1.7.2](work/work-item-0.1.7.2-cublas-quantized-gemv-dispatch.md) | Complete | GPU decode GEMV route and cuBLAS descriptor translation |
| [work-item-0.1.7.3](work/work-item-0.1.7.3-unmodified-client-verification.md) | Complete | Direct-route qualification: an unmodified client loads the repository's ggml backend, every operator family runs on the repository's kernels, decode at 2.1x and prompt at 9.6-11.4x the CPU baseline, harness retired |

## Delivery Notes

- **work-item-0.1.7.1** delivered its declared work with recorded parity and throughput evidence;
  its formal closure remains a Batch acceptance act and no further iterations are allocated to it
  under this objective. Its native queue hot path and measurement artifacts are prerequisites of
  work-item-0.1.7.2.
- The diagnostic interposition harness under `benchmark/llama.cpp/` was a test vehicle only, and it
  has retired: the direct route now carries the verified token stream with every operator family on
  the device, so the vehicle was removed rather than kept as a second implementation. Its final
  measurements are recorded on work-item-0.1.7.3.
- **epoch-0052 route.** The client reaches the GPU through the repository's own ggml backend plugin
  loaded by an unmodified llama.cpp: the installed client resolves backends dynamically and its plugin
  contract is `ggml_backend_score` plus `ggml_backend_init`, so no CUDA compatibility layer and no
  interposed symbol sits in the path, and the diagnostic harness retires instead of becoming the
  product. This replaced the milestone's earlier framing, under which the client had to link the CUDA
  providers; that route needed an unfree CUDA toolkit and provider-side admission of ggml-cuda's kernel
  families, and no pinnable prebuilt Linux CUDA client exists.
- **epoch-0051 route.** The Batch operation that refused the iteration-0002 checkpoint is closed by
  this Epoch: the checkpoint carried an empty verification plan, and acceptance requires the
  candidate's receipt to hold the executed results of a declared check plan. The lane re-delivers the
  same verified dispatch under its standard plan (harness build, agent-state, skill-routing); the
  checkpoint itself stays in history as a committed state, not as an accepted slice.

## Definition of Done

milestone-0.1.7.0 is complete when a stock `llama.cpp` binary linked against the MetaFlux
compatibility providers serves Qwen2.5-7B-Instruct Q4_K_M with correct output, every prefill and
decode projection executes on gfx1103, no CPU GEMM or bypass dispatch occurs in the execution log,
the recorded decode rate exceeds the pure-CPU baseline, and the regression suite is green.

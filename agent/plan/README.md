# MetaFlux Milestone Plans

This directory contains durable execution plans for MetaFlux releases.
Milestone and work-item identities derive from the four-part delivery coordinate defined by the
[release-versioning policy](../../docs/release-versioning.md); they are not
arbitrary serials. Under project governance, all development progresses cumulatively under the
`0.1.XXX` self-incrementing series.

| Milestone | Delivery | Release | Status | Goal |
| --- | --- | --- | --- | --- |
| [milestone-0.1.0.0](milestone-0.1.0.0-core-foundation/plan.md) | 0.1.0.0 | v0.1.0 | Complete | CPU-backed CUDA/NVML core foundation |
| [milestone-0.1.1.0](milestone-0.1.1.0-kernel-guest-transport/plan.md) | 0.1.1.0 | v0.1.1 | Complete | Local cdev and static guest transport |
| [milestone-0.1.2.0](milestone-0.1.2.0-vpci-lifecycle/plan.md) | 0.1.2.0 | v0.1.2 | Complete | Lifecycle and experimental vPCI presentation |
| [milestone-0.1.3.0](milestone-0.1.3.0-vulkan-backend/plan.md) | 0.1.3.0 | v0.1.3 | Complete | Vulkan execution backend |
| [milestone-0.1.4.0](milestone-0.1.4.0-pytorch-cuda-compatibility/plan.md) | 0.1.4.0 | v0.1.4 | Complete | PyTorch CUDA transparent compatibility foundation |
| [milestone-0.1.5.0](milestone-0.1.5.0-driver-compute-performance/plan.md) | 0.1.5.0 | v0.1.5 | Complete | Native AMD 780M zero-overhead driver and PyTorch operator performance |
| [milestone-0.1.6.0](milestone-0.1.6.0-quantized-compute-acceleration/plan.md) | 0.1.6.0 | v0.1.6 | Complete | Low-bit quantized compute & memory-bandwidth acceleration |
| [milestone-0.1.7.0](milestone-0.1.7.0-native-cuda-quantized-integration/plan.md) | 0.1.7.0 | v0.1.7 | Complete | Native CUDA driver transparency & quantized operator integration |
| [milestone-0.1.8.0](milestone-0.1.8.0-advanced-graph-serving/plan.md) | 0.1.8.0 | v0.1.8 | Active | High-throughput serving & macro-fusion execution pipeline |
| [milestone-0.1.9.0](milestone-0.1.9.0-physical-hardware-qualification/plan.md) | 0.1.9.0 | v0.1.9 | Queued | Extended hardware matrix & physical dual-driver qualification |

Cross-release research: [PyTorch compatibility](pytorch-compatibility-roadmap.md)
tracks optional baseline and frontier client probes. Its promotion vehicle is
[milestone-0.1.4.0](milestone-0.1.4.0-pytorch-cuda-compatibility/plan.md);
probe-only evidence stays diagnostic until a milestone work item records it as
qualification evidence. Performance tracking across layers is governed by the
[Benchmark Suite Architecture & Execution Plan](benchmark-suite-plan.md).

Each milestone owns one `plan.md` and a `work/` directory. The plan defines the
release outcome, scope, dependencies, global acceptance criteria, unresolved
decisions, and Definition of Done. Work documents define independently
verifiable, multi-change execution slices.

Allowed status values are `Draft`, `Queued`, `Active`, `Blocked`, `Complete`, and
`Superseded`.

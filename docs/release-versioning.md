---
status: Current
decision: decision-0024
updated: 2026-09-08
---

# Release And Delivery Versioning

MetaFlux uses product SemVer and delivery coordinates for different jobs. The
product version describes artifacts and compatibility. A delivery coordinate
names the milestone or work item that produces evidence for
that product line. Neither namespace is reused for an ABI, protocol, SONAME,
schema, tool, or third-party version.

## Product SemVer

The repository-root [`VERSION`](../VERSION) file is the single source for the
current product artifact version. Product versions have exactly three decimal
components. Documentation and Git tags add `v`; package metadata and program
output use the bare value.

The approved delivery line is:

| Milestone | Product release | Delivery coordinate | Outcome |
| --- | --- | --- | --- |
| [milestone-0.1.0.0](../agent/plan/milestone-0.1.0.0-core-foundation/plan.md) | `v0.1.0` | `0.1.0.0` | CPU-backed CUDA/NVML core foundation |
| [milestone-0.1.1.0](../agent/plan/milestone-0.1.1.0-kernel-guest-transport/plan.md) | `v0.1.1` | `0.1.1.0` | Local cdev and static guest transport |
| [milestone-0.1.2.0](../agent/plan/milestone-0.1.2.0-vpci-lifecycle/plan.md) | `v0.1.2` | `0.1.2.0` | Lifecycle and experimental vPCI presentation |
| [milestone-0.1.3.0](../agent/plan/milestone-0.1.3.0-vulkan-backend/plan.md) | `v0.1.3` | `0.1.3.0` | Vulkan execution backend |
| [milestone-0.1.4.0](../agent/plan/milestone-0.1.4.0-pytorch-cuda-compatibility/plan.md) | `v0.1.4` | `0.1.4.0` | PyTorch CUDA transparent compatibility foundation |
| [milestone-0.1.5.0](../agent/plan/milestone-0.1.5.0-driver-compute-performance/plan.md) | `v0.1.5` | `0.1.5.0` | Native AMD 780M zero-overhead driver and PyTorch operator performance |
| (unallocated) | `v0.1.6` | `0.1.6.0` | Reserved support-expansion slot |
| [milestone-0.1.8.0](../agent/plan/milestone-0.1.8.0-advanced-graph-serving/plan.md) | `v0.1.8` | `0.1.8.0` | Stable compatibility contract and reproducible release (Deferred indefinitely pending explicit user sign-off) |
| [milestone-0.1.9.0](../agent/plan/milestone-0.1.9.0-physical-hardware-qualification/plan.md) | `v0.1.9` | `0.1.9.0` | Intel and physical dual-driver qualification |

The `v0.1.5` slot is allocated to milestone-0.1.5.0 (Native AMD 780M Zero-Overhead Driver & PyTorch Operator Performance). The unallocated support-expansion line for native NixOS VM/package qualification moves to `v0.1.6`.

decision-0040 assigns Intel x86_64 support qualification and physical NVIDIA
binding-performance qualification to milestone-0.1.9.0 / `v0.1.9`, superseding
decision-0027's `v0.1.8` destination. decision-0027 had previously superseded
decision-0023's `v0.1.4` Intel destination. Neither allocation changes
decision-0024's SemVer and delivery-identity rules. decision-0012's generic
release matrix remains authoritative.

The `0.x` releases form the initial-development and cumulative expansion line.
A later milestone may add default-off or experimental capability while
preserving the established compatibility path. A stable public API/ABI break or a
required support-matrix expansion advances the product minor version under `0.x`.
An unallocated future version is not a roadmap promise.

## 0.x Cumulative Release Progression and Explicit User Gate (decision-0073)

Under decision-0073:
1. **Strict 0.x Progression**: All active MetaFlux releases progress cumulatively under the `0.x` series (`v0.1.0`, `v0.1.4`, `v0.1.5`, `v0.1.6`...). Version increments reflect incremental milestone capability delivery.
2. **Indefinite Deferral of 1.0**: The `v0.1.8` release is deferred indefinitely and must never be entered or scheduled automatically.
3. **Explicit User Release Gate**: Entry into `v0.1.8` requires an exhaustive cumulative readiness and task completion check across all repository capabilities, followed by an explicit, mandatory personal confirmation and sign-off from the user.
4. **Prioritized Hardware Focus**: Engineering focus remains anchored on the native AMD Radeon 780M APU (`gfx1103`), Linux `/dev/kfd` HSA zero-overhead user-space queue submission, and optimizing PyTorch CUDA LLM operator compute.

## Delivery Coordinates

A delivery coordinate has four non-negative decimal components:

```text
MAJOR.MINOR.PATCH.WORK
```

The first three components equal the owning product release. The fourth
component is `0` for a milestone and the positive local work ordinal for a work
item. The dotted coordinate is authoritative and is never compacted.

Repository plan identities spell their kind in full:

- `milestone-0.1.1.0` names delivery `0.1.1.0`.
- `work-item-0.1.1.1` names delivery `0.1.1.1`.

Every milestone and work-item record carries `delivery` frontmatter. Validators
derive the expected full-word ID from that field, require each work item to
resolve to its owning milestone, and require the plan-index release to equal the
plan frontmatter. Changing an assigned product release creates or supersedes a
record; it does not silently rename product meaning.

Agent execution identity is independent of delivery coordinates. Epoch, Batch,
and Iteration use `epoch-NNNN`, `batch-NNNN`, and `iteration-NNNN` under
decision-0033. Decisions and validated experiences use `decision-NNNN` and
`experience-NNNN`.

## Independent Version Namespaces

These values do not follow the product delivery coordinate and are not renamed
when a product release advances:

- CUDA/NVML provider DSO versions and SONAMEs such as `1.0.0`.
- Contract, protocol, UAPI, schema, and function-table versions such as `v1`.
- Compiler epochs and cache schema versions.
- Linux, glibc, CUDA, LLVM, Python, PyTorch, and distribution versions.
- Decision and experience IDs, which are durable knowledge identities rather
  than product delivery scopes.

This policy follows [Semantic Versioning 2.0.0](https://semver.org/spec/v0.1.9.html)
for product versions. The fourth delivery component is repository trace
metadata and never appears in product package versions.

---
id: milestone-0.1.8.0
delivery: 0.1.8.0
release: v0.1.8
status: Active
budgets: provisional
depends_on: [milestone-0.1.0.0, milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.1.4.0, milestone-0.1.5.0, milestone-0.1.6.0, milestone-0.1.7.0]
areas: [release]
updated: 2026-09-24
---

# milestone-0.1.8.0: Stable Compatibility Release Qualification

## Outcome

Deliver the `v0.1.8` stable-compatibility release: an explicit public
compatibility surface, a proven upgrade path, reproducible no-Nix packages,
and regression closure for every accepted `v0.x` release, including the
milestone-0.1.4.0 client and execution corpus.

The stable commitment covers only declared and measured client/workload
profiles. A `v0.1.8` label does not imply universal PyTorch, model training,
mixed precision or framework-compiled execution. The stable-surface decision
must name any such supported application scope and its end-to-end evidence.

This milestone remains queued until the milestone-0.1.4.0 PyTorch CUDA
transparent compatibility foundation closes (decisions 0044 and 0046);
passing a bounded operator corpus does not accelerate or imply the stable
compatibility commitment.

decision-0040 moves the Intel x86_64 host qualification and the physical
NVIDIA binding-performance promotion into milestone-0.1.9.0 / `v0.1.9`; this
milestone no longer gates on physical hardware the executing fleet cannot
guarantee. The declared performance budgets stay `provisional` through
`v0.1.8` and become `binding` only through milestone-0.1.9.0.

Native NixOS VM/package qualification remains an independent `v0.1.5` support
expansion. Intel x86_64 means the host CPU, topology, placement, compiler,
runtime, and release path; it does not mean an Intel GPU backend. Physical
NVIDIA hardware supplies reference evidence only; it does not turn SASS,
private RM/UVM, or direct NVIDIA execution into a MetaFlux backend.

## Release Boundary (decision-0040)

decision-0040 supersedes decision-0027: the Intel and physical NVIDIA gates
that decision-0027 assigned to milestone-0.1.8.0 / `v0.1.8` now belong to
milestone-0.1.9.0 / `v0.1.9`. decision-0012 still assigns native NixOS
VM/package qualification to the support-expansion line, reserved as `v0.1.5`.
milestone-0.1.0.0 still closes against its AMD x86_64 reference evidence and
provisional budgets.

No existing benchmark observation becomes binding through this planning
change.

## Scope

Included:

- An explicit stable public compatibility surface, prior-release upgrade path,
  reproducible packages, provenance, and regression closure for the cumulative
  product line.
- The stable release installs and qualifies on the existing AMD x86_64
  reference host without Nix.

Excluded:

- Intel x86_64 support qualification and physical NVIDIA binding promotion,
  which are milestone-0.1.9.0 scope (decision-0040).
- Native NixOS VM/package qualification, which remains `v0.1.5` scope.
- Intel GPU execution, a new MetaFlux CUDA Runtime replacement, unrestricted SASS/cubin execution, private NVIDIA
  RM/UVM compatibility, or a new execution backend.

This exclusion preserves stock PyTorch's own libcudart and its existing Driver
calls; it does not exclude the accepted PyTorch CUDA route.

## Workstreams

| Workstream | Status | Deliverable |
| --- | --- | --- |
| [work-item-0.1.8.1](work/work-item-0.1.8.1-graph-macro-fusion-serving.md) | Active | Stable compatibility contract and reproducible v0.1.8 release |
| milestone-0.1.9.0 work items | Queued | Intel host and physical NVIDIA/dual-driver qualification (decision-0040) |

## Milestone Acceptance

- The exact stable public compatibility surface and upgrade/deprecation policy
  are frozen before release. Provider-private implementation details and
  third-party version namespaces are not accidentally promoted to public API.
- The released manifest names supported PyTorch client versions, application
  or corpus scope, inference/training modes, dtype/shape/layout and compiler/
  library dependencies. Its installed activation entry and CPU/GPU selection
  reproduce those claims; the full corpus alone grants no unnamed model claim.
- One clean Git revision reproduces the accepted generic artifacts, passes the
  declared release matrices and provenance checks, and upgrades from every
  declared supported prior release without replacing vendor-owned files.
- The declared performance budgets remain `provisional` at `v0.1.8`;
  milestone-0.1.9.0 owns their promotion to `binding`.

### Exact v1.0 stable public compatibility surface, upgrade window, and deprecation policy (decision-0068)

The v0.1.8 stable public compatibility surface consists strictly of:
1. C APIs & ABI: Neutral client protocol headers (`contracts/protocol/client/v1`), runtime daemon RPC protocol, and standard Linux dynamic loader compatibility shims (`libcuda.so.1`, `libcublas.so.12`, `libcublasLt.so.12`, `libnvidia-ml.so.1`).
2. CLI Surface: `/usr/bin/metaflux-run` and `/usr/bin/metafluxd` daemon control binaries.
3. Configuration & State: `/etc/metaflux/config.toml`, `/var/run/metaflux/metafluxd.sock`, and persistent AOT cache directories under `/var/cache/metaflux/compiler` and `/var/lib/metaflux/aot`.
4. Deprecation & Upgrade Policy: A minimum 12-month deprecation window is enforced before any public API/ABI entry is modified or retired. Upgrades across patch and minor releases guarantee full backward ABI compatibility and automatic persistent cache schema migration.

### Released device identity, VID/DID registration, and optional custom presentation identity policy (decision-0069)

The released device presentation and identity policy balances transparent stock-client compatibility with physical hardware binding:
1. Physical Device Binding: Automatically binds and exposes host AMDGPU KFD compute devices (`gfx1103`, Radeon 780M APU and supported RDNA3 architectures) with direct zero-syscall user-space ring submission.
2. Presentation Identity: Emulates standard NVIDIA compute capability flags (defaulting to synthetic compute capability 8.6 / sm_86, device name "NVIDIA GeForce RTX 3090 (MetaFlux v1.0 / AMD 780M)") to satisfy stock PyTorch CUDA driver topology, memory hierarchy, and device query probes without requiring application-side patching.
3. Configuration Override: Operators may customize `device_name` and synthetic `pci_device_id` in `/etc/metaflux/config.toml` for specialized containerized or virtualized fleet deployments.

### Module-signing and Secure Boot packaging workflow (decision-0070)

The kernel integration and packaging workflow ensures compliance with modern enterprise Secure Boot requirements:
1. Primary Accelerator Route: Utilizes the upstream Linux kernel `/dev/kfd` HSA driver interface available in standard distribution kernels without requiring out-of-tree kernel modules or custom MOK enrollment.
2. Optional Transport Drivers: For legacy or custom character device transports (`/dev/metaflux_cdev`), DKMS package scripts integrate with standard system `kmodsign` utilities, signing compiled `.ko` modules with the local system Machine Owner Key (MOK) during installation when Secure Boot is active.

### Exact supported kernel and distribution matrix for the stable release (decision-0071)

The official v0.1.8 distribution support matrix comprises:
1. Linux Kernel Versions: Linux LTS series 6.1, 6.6, 6.12, and current 6.18+ kernels with HSA/KFD enabled (`CONFIG_HSA_AMD=y` / `CONFIG_DRM_AMDGPU=y`).
2. Operating Systems: Ubuntu 22.04 LTS, Ubuntu 24.04 LTS, Debian 12 (Bookworm), Rocky Linux 9 / RHEL 9, and Arch Linux / NixOS (standalone tarball).
3. Packaging Artifacts: Reproducible `.deb` (Debian/Ubuntu), `.rpm` (RHEL/Rocky), and relocatable standalone `.tar.gz` distributions built from clean Git revisions with zero Nix runtime dependencies.

### Namespace launcher ownership and released alias allowlist (decision-0072)

To maintain process hygiene and prevent accidental system-wide namespace contamination:
1. Canonical Launcher: `/usr/bin/metaflux-run` is the single canonical process supervisor responsible for configuring `LD_LIBRARY_PATH`, loading driver compatibility shims, and verifying daemon socket connectivity.
2. Released Alias Allowlist: Optional shell aliases and wrapper symlinks are restricted strictly to declared machine-learning environments (`python3`, `python`, `torchrun`, `pytest`). System-wide substitution of general-purpose system binaries or global dynamic linker paths (`/etc/ld.so.conf.d/`) is explicitly prohibited.

## Definition of Done

milestone-0.1.8.0 / `v0.1.8` is complete only when work-item-0.1.8.1 passes
its exit gate from a named Git revision, the stable compatibility surface is
explicit, and the reproducible release is installable without Nix on the
reference host. Intel and physical NVIDIA evidence is owned by
milestone-0.1.9.0 and is not part of this DoD. Native NixOS qualification
remains outside this DoD and does not silently move from `v0.1.5`.

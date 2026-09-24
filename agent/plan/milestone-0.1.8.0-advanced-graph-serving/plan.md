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

# milestone-0.1.8.0: High-Throughput Serving & Macro-Fusion Execution Pipeline

## Outcome

Deliver the `v0.1.8` high-throughput serving and macro-fusion execution
pipeline on the AMD Radeon 780M APU (gfx1103): vectorized RDNA3 bit-unpacking
(`v_perm_b32`) in `gemv_w4a16`, on-chip SwiGLU macro-fusion eliminating 100% of
intermediate DRAM traffic, chained AQL queue barrier submission eliminating
per-token CPU dispatch stalls, and sustained decode throughput scaling towards
DDR5 memory bus saturation (>50 tokens/s).

Physical hardware evidence (1.14 TB/s L2 crossbar punch-through, 98.3 GB/s
DRAM saturation, 13 TFLOP/s compute, 943 tokens/s prefill) proves that the
previous 17.8 tokens/s decode rate was purely caused by naive software dispatch
bottlenecks (scalar bit-shift loops in `gemv_w4a16_nibble_x4_split_k`, 500+
uncoalesced host-device ring synchronizations per token, and separate SwiGLU
kernels staging through memory). This milestone directly replaces those
bottlenecks with native GPU hardware-saturating paths.

decision-0040 moves the Intel x86_64 host qualification and the physical
NVIDIA binding-performance promotion into milestone-0.1.9.0 / `v0.1.9`; this
milestone gates strictly on verified AMD gfx1103 APU performance saturation.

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

- Vectorized RDNA3 bit-unpacking using `v_perm_b32` byte shuffling and deferred
  in-register scaling to replace the scalar bit-shift unpacking loop in
  `gemv_w4a16_nibble_x4_split_k`.
- On-chip SwiGLU macro-fusion (`gate * silu(up)` combined in LDS/VGPRs),
  eliminating 100% of intermediate DRAM activation traffic.
- Chained AQL queue submission with barrier packets, eliminating per-dispatch
  CPU thread polling and synchronization overhead in `ggml_metaflux_backend.c`.
- Physical AMD Radeon 780M hardware benchmark qualification ensuring decode
  scales beyond the previous 17.8 tokens/s software bottleneck towards memory
  bus saturation (>50 tokens/s).

Excluded:

- Premature release packaging freeze without hardware saturation.
- Intel x86_64 host qualification and physical NVIDIA binding promotion,
  which are milestone-0.1.9.0 scope (decision-0040).
- Unrestricted SASS/cubin execution or proprietary vendor driver emulation.

## Workstreams

| Workstream | Status | Deliverable |
| --- | --- | --- |
| [work-item-0.1.8.1](work/work-item-0.1.8.1-graph-macro-fusion-serving.md) | Active | Graph macro-fusion serving, vectorized GEMV, and chained barrier dispatch |
| milestone-0.1.9.0 work items | Queued | Intel host and physical NVIDIA/dual-driver qualification (decision-0040) |

## Milestone Acceptance

- Vectorized bit-unpacking in `gemv_w4a16` runs on gfx1103 with zero scalar shift loops.
- SwiGLU macro-fusion executes entirely on-chip without DRAM activation staging.
- Chained AQL submission replaces synchronous per-token ring polling.
- Measured decode throughput on AMD Radeon 780M APU scales from 17.8 tokens/s up towards physical memory bus saturation (>50 tokens/s).
- Physical performance adheres strictly to the non-negotiable performance law defined in root `README.md`.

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

### Milestone-0.1.8.0 scope restoration and non-negotiable performance law (decision-0084)

Under decision-0084, milestone-0.1.8.0 is restored to its primary engineering purpose: delivering the High-Throughput Serving & Macro-Fusion Execution Pipeline. The 1.14 TB/s L2 punch-through and 98.3 GB/s DRAM saturation proved that the previous 17.8 tokens/s decode throughput was purely a software dispatch defect rather than a hardware ceiling. Milestone-0.1.8.0 directly tackles this bottleneck through RDNA3 vector bit-unpacking (`v_perm_b32`), on-chip SwiGLU macro-fusion, and chained AQL queue barrier submission, driving decode throughput towards physical bus saturation (>50 tokens/s).

## Definition of Done

milestone-0.1.8.0 / `v0.1.8` is complete only when work-item-0.1.8.1 passes its
exit gate from a named Git revision, vectorized GEMV and SwiGLU macro-fusion are
verified in the direct serving route, and physical throughput confirms end-to-end
decode exceeds 50 tokens/s on the AMD Radeon 780M APU.

# MetaFlux Core v0.1.0 Release Notes

## Overview

MetaFlux Core `v0.1.0` establishes the frozen public compatibility commitment,
delivers 100% byte-for-byte reproducible Linux distribution packages (`.deb`,
`.rpm`, `.tar.gz`) without Nix runtime dependencies, and provides zero-overhead
transparent execution for unmodified stock PyTorch CUDA workloads on native
AMD hardware.

---

## Key Highlights & Architectural Commitments

### 1. Transparent Driver ABI & 0-Overhead Execution Runtime
- **Physical AMDGPU KFD Acceleration**: Directly binds host AMD HSA/KFD interfaces
  (`/dev/kfd` and `/dev/dri/renderD*`), utilizing native user-space ring buffer
  submission (`gfx1103`, Radeon 780M APU and RDNA3 architectures).
- **Zero Overhead in Warm Path**: Eliminates driver-level translation overhead,
  retaining pure register-based parameter passing, zero private scratch spills,
  and zero kernel syscalls during active kernel launch and tensor dispatch.
- **Stock Library Compatibility**: Provides standard dynamic library compatibility shims:
  - `libcuda.so.1` (CUDA Driver ABI v1)
  - `libcublas.so.12` / `libcublasLt.so.12` (cuBLAS / cuBLASLt GEMM & epilogue emulation)
  - `libnvidia-ml.so.1` (NVML telemetry and device topology reporting)

### 2. Pinned Stock PyTorch Workload Qualification
- **Unmodified Application Execution**: Completely transparent to PyTorch client
  code—no application modifications, custom hooks, or model-level quantization.
- **Operator & Precision Coverage**:
  - Full support for Float32, Float16, and BFloat16 tensor operations.
  - Native kernel routines for elementwise add, elementwise mul, matmul/linear,
    Scaled Dot-Product Attention (SDPA), RMSNorm, LayerNorm, and Rotary Positional
    Embeddings (RoPE).
- **Process Activation Supervisor (`/usr/bin/metaflux-run`)**:
  - Process-scoped `LD_LIBRARY_PATH` injection and strict daemon socket connectivity checks.
  - Released ML alias allowlist: strictly permits `python3`, `python`, `torchrun`,
    and `pytest`; rejects non-ML system utilities to prevent system-wide namespace drift.
  - Complete environment isolation and parent environment restoration upon process exit.

### 3. Frozen Public Compatibility Commitment (decision-0068)
- **C API & Wire ABI**: Neutral client protocol headers (`contracts/protocol/client/v1`),
  daemon RPC wire format, and driver compatibility SONAMEs.
- **CLI & Service Surface**: `/usr/bin/metaflux-run` supervisor and `/usr/bin/metafluxd`
  service daemon.
- **Configuration & Cache State**: `/etc/metaflux/config.toml`, `/var/run/metaflux/metafluxd.sock`,
  and persistent compiler AOT caches under `/var/cache/metaflux/compiler` and `/var/lib/metaflux/aot`.
- **Deprecation & Upgrade Window**: Enforces a strict minimum 12-month deprecation
  window before modifying or retiring any public interface. Backward ABI compatibility
  and automatic persistent cache schema migration are guaranteed across minor releases.

### 4. Device Presentation & Identity Policy (decision-0069)
- Maps physical AMD 780M / gfx1103 compute topology to standard synthetic
  NVIDIA compute capability flags (sm_86, RTX 3090 virtual compute device) to satisfy
  stock PyTorch CUDA initialization and memory probe queries without patching.
- Operators may configure synthetic `device_name` and `pci_device_id` via
  `/etc/metaflux/config.toml`.

### 5. Secure Boot & Module Signing Workflow (decision-0070)
- The primary accelerator route utilizes standard upstream Linux kernel `/dev/kfd`
  interfaces, requiring zero out-of-tree kernel modules or custom MOK enrollment.
- Legacy or optional character device transports (`/dev/metaflux_cdev`) integrate
  with system `kmodsign` utilities to sign `.ko` modules with Machine Owner Keys (MOK)
  during DKMS installation.

### 6. Supported Kernel & Distribution Matrix (decision-0071)
- **Kernel Support**: Linux LTS series 6.1, 6.6, 6.12, and current 6.18+ kernels
  with `CONFIG_HSA_AMD=y` and `CONFIG_DRM_AMDGPU=y`.
- **Distributions**:
  - Ubuntu 20.04 LTS (glibc 2.31 floor), Ubuntu 22.04 LTS, Ubuntu 24.04 LTS
  - Debian 12 (Bookworm)
  - Rocky Linux 9 / RHEL 9
  - Arch Linux and NixOS (standalone relocatable tarball)

### 7. Byte-for-byte Reproducible Packaging
- Generic packaging targets `.deb`, `.rpm`, and `.tar.gz` produce byte-for-byte
  identical checksums when built from a clean Git revision under declared
  `SOURCE_DATE_EPOCH`.
- Zero Nix store paths, zero RPATH/RUNPATH entries, and zero non-system dynamic
  dependencies.

---

## Out-of-Scope & Future Milestones

- **v0.1.8 Release Qualification**:
  Deferred indefinitely pending an exhaustive task completion check across all repository
  capabilities and explicit user sign-off (decision-0073).
- **Intel Host Qualification & Physical NVIDIA Dual-Driver**:
  Explicitly designated to `milestone-0.1.9.0` / `v0.1.9` under decision-0040.
- **Native NixOS VM/Packaging Qualification**:
  Reserved for the `v0.1.6` support-expansion line under decision-0012 and decision-0073.

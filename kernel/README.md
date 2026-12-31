# L01 `kernel/` — Host Ring-0 / System-Extension Drivers

Top-level Layer `L01` (`kernel.*`, allowed dependencies: `{L00}`).

- `kernel/linux/{cdev,vpci,vroot,tests}/` — Linux Kbuild/DKMS transport modules (`mf_cdev`, `mf_vpci`, `mf_vroot`) and companion userspace-testable C17 `vroot` PCI configuration model (`kernel.linux.vroot`).
- Organized by host OS (`kernel/linux/`, future `kernel/{bsd,macos,windows}/`) so kernel-mode driver lifecycles stay cleanly isolated from Ring-3 userspace layers.

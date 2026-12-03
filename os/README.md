# OS Interaction Layer (`os/`)

Standalone OS abstraction and host-interaction layer of MetaFlux Core,
orthogonal to hardware platforms (`platform/`), execution engines (`execution/`),
compute kernels (`compute/`), and neutral runtime (`runtime/`).

## Boundary & Rules

- **Strictly OS concerns only**: host permissions/privileges (`udev`,
  `systemd-tmpfiles`, `sudoers`, `polkit`, `EACCES` broker), and future OS-only
  facilities (cgroups, NUMA/affinity, memory locking, Windows/macOS equivalents).
- **Zero hardware/model/operator business logic**: `os/` never knows about GPU
  architectures, frequency profiles, kernels, or schedulers.
- **Zero upward dependencies**: `os/` depends strictly on the host OS C library
  (pure C17 / POSIX) and never links `platform/`, `execution/`, `compute/`,
  `runtime/`, `services/`, or `adapters/`.

## Layout

| Directory | Target OS | Components | Responsibility |
| --- | --- | --- | --- |
| `linux/privilege/` | Linux | `MetaFlux::OsLinuxPrivilege`, `metaflux-linux-priv-helper`, `metaflux-priv` | Thin direct-first sysfs permission broker, narrow-allowlist root helper (4 OS primitives), and udev/tmpfiles/sudoers/polkit rule lifecycle |

# Toolchains

This directory owns the declared tool versions and immutable external inputs
used to develop and qualify MetaFlux. Milestones consume these declarations;
they do not redefine them.

The local ROCr, ROCprofiler, rocminfo and amdgpu_top package entries for GPU
diagnostics are documented in [vendor/](../vendor/README.md).

## Ownership

| Concern | Owner |
| --- | --- |
| Project source identity and history | Git commits and trees |
| Research-only upstream source identity | `references/` manifests and exact Git submodule gitlinks |
| Tool versions, upstream identities, patches, and input hashes | `toolchains/` manifests and `flake.lock` |
| Materializing and exposing the declared tools | Nix |
| Configure and build graph | CMake and Ninja |
| Test selection and execution | CTest, component tests, and `tests/` harnesses |
| Release artifact construction and installation policy | `packaging/` |
| Qualification output | Owning test harnesses |
| Accepted work evidence | Git commits and owning test harnesses |
| Workspace scratch retention and cleanup | The invoking CMake, Ninja, CTest, or harness under `tmp/` (decision-0042) |
| Nix store retention and garbage collection | The host Nix installation and its operator |

## Tool Provider Boundary (decision-0022)

Nix fixes and provides tool versions. It may resolve locked inputs, build a tool
closure, and expose that closure through a development shell or tool output. It
does not own MetaFlux source identity, the CMake build graph, CTest policy,
release packaging, qualification semantics, evidence retention, build-directory
cleanup, or Nix store garbage-collection policy.

This boundary is strict: Nix declarations contain tool versions, source
identities, inputs, patches, hashes, and shell exposure only. They do not encode
task routing, Git operations, project configure/build/test/package commands,
qualification meaning, Agent execution governance, evidence, cleanup, or host
installation. `nix develop . --ignore-environment --keep HOME --keep USER --command TOOL ...` provides the tool closure;
the invoked tool and its owning workflow retain command semantics.

"Fixed" does not mean permanently immutable. It means the current repository
revision names a clear, reproducible, stable tool identity. A later governed
change updates the canonical manifest and lock together and revalidates affected
consumers; unrecorded ambient drift remains invalid.

A repeatable workflow names the tools it requires, and those tool versions are
added to the Nix-provided environment before the workflow relies on them. This
keeps ambient host installations out of recorded evidence without transferring
the workflow to Nix. decision-0022 supersedes decision-0021, whose broader "owning Nix
environment" wording blurred tool declaration with build, test, packaging, and
qualification ownership.

The default repository Python closure includes PyYAML for the static skill and
repository YAML validators. The pinned nixpkgs revision fixes both identities;
the validators, not Nix, continue to own schema meaning and acceptance.

Research-only upstream source under `references/` is outside the tool-provider
boundary. Nix does not fetch or expose those submodules, and their presence is
never a build, test, package, qualification, or release prerequisite. If a
reference later becomes an input to any of those workflows, its exact identity
must be promoted into the owning `toolchains/` manifest and validated there;
the reference catalog is not a second toolchain authority (decision-0047).

Under decision-0031, command resolution is Nix-first and the Nix shell is the
required execution environment. Development enters the Git-aware
flake through the clean entry below before any repository executable or
tool/version/capability probe; when a workflow needs a single named tool,
the preferred form is `nix shell .#<tool-output> --command TOOL ...`. This
includes shell inspection utilities,
Python/repository scripts, compilers, CMake, Ninja, CTest, packaging, and
qualification tools. Host Git and Nix are the only executable bootstrap
exceptions; repository file APIs may read tracked text directly. Agents do not
probe ambient PATH or search for an agent CLI first.

The raw-path flake form is not a project workflow because it treats the working
directory, including ignored build output, as a Nix source input. Git remains
the source snapshot authority. Qualification records a clean Git commit and
tree identity rather than a Nix source-store path or a second per-file source
snapshot. Nix-first resolution does not transfer CMake, CTest, packaging, or
qualification semantics to Nix.

A newly required repeatable tool is added to the narrow repository Nix
declaration before it is used. After a confirmed Nix provision/materialization
gap, compose `manage-host-privilege`; it may install one exact pacman-resolvable
package through the bounded root helper. The intended absolute host executable
then runs from inside the
Nix entry environment as explicit local prerequisite state. It is not a Nix
declaration, reproducibly fixed identity, generic ambient fallback, or release
evidence. The package helper never absorbs the consuming workflow.

decision-0032 separately provides enumerated root actions for MetaFlux module lifecycle,
kernel logs, kmemleak, and the named live cdev qualification binary. Those
actions are driver-debug privilege, not tool materialization, and remain outside
Nix ownership. Neither helper accepts arbitrary commands or credentials.

## Clean Tool Environment (decision-0057)

Initialize repository tools and their environment inside Nix. Application tool
calls enter with `nix develop . --ignore-environment --keep HOME --keep USER
--command TOOL ...`; shell grammar uses its `bash -c`, without login startup.
Keep only those two host context variables at this boundary. The declared Nix
closure supplies PATH, Python, compiler and library settings. Already initialized
repository processes invoke those tools directly; nested profile selection uses
the declared Nix executable. Per-command qualification settings belong inside
that initialized environment. Explicit host prerequisites retain the separate
proved-gap and privilege boundary above.

The shared development shells expose Bash, Git, Nix and ripgrep from the exact
`flake.lock` nixpkgs revision. Nix is needed by nested profile and fixture
commands; ripgrep serves repository searches. Neither is resolved through a
retained host PATH. The declaration adds tool exposure only, with no build,
test, Agent-state or publication commands in Nix.

Rationale and observed failure: inherited `LD_PRELOAD` caused the Nix Bash
startup to fail with `libgio-2.0.so.0` unresolved before the requested Python
command ran. Clean entry succeeded; retaining only `LD_PRELOAD` reproduced the
failure, while separately retaining PATH, SHELL, BASH_ENV, LD_LIBRARY_PATH,
NIX_BUILD_SHELL or NIX_LD_LIBRARY_PATH did not. This establishes an inherited
preload incompatibility at shell startup, not an absent repository dependency
or a reason to install host GLib. A shellHook executes after Bash loads and is
too late to fix that startup boundary.

Consequences: do not forward host search paths, preloads, Python paths or shell
startup variables. Diagnose launcher, Nix initialization and product-command
failures separately, retaining the exact error and causal comparison. Missing
tools in the clean environment are provisioned through Nix before use.

Verification: compare clean/inherited-variable entry, resolve required tools
under `/nix/store`, exercise nested profiles, and run the tool-gate isolation
scenarios, full dev build and CTest. Tool-origin checks establish provisioning;
they do not establish product compatibility or performance.

## Compiler Epoch 1 (decision-0018)


[`compiler-epoch-1.json`](compiler-epoch-1.json) is the machine-readable
compiler tool declaration. Compiler epoch 1 selects Clang, MLIR, and LLD 22.1.8
and the LLVM 22.1.8 libraries and tools with the single checked
[`LoopAccessAnalysis` correctness backport](patches/llvm-22.1.8/0001-laa-reject-same-invariant-address.patch).
The authoritative reconstruction inputs are the LLVM version and source
revision, the locked Nixpkgs input, the patch path and SHA-256, required targets,
and declared build flags.

Derivation paths, output store paths, NAR hashes, and upstream test totals are
qualification observations and therefore stay in the owning historical record,
not this descriptor. They do not create a source identity, retention rule,
garbage-collection root, or requirement to preserve a particular local store
path. The reproducer under [`reproducers/llvm-186922/`](reproducers/llvm-186922/)
remains the correctness gate for the selected patch.

Project PGO profiles are release optimization inputs, not compiler-tool
versions. Their generation, selection, evidence, and retention belong to the
performance and packaging workflows that consume them.

## Generic Linux ABI Floor (decision-0009)

Ubuntu 20.04 and glibc 2.31 are the mandatory minimum userspace compatibility
target for generic Linux artifacts. The fixed Ubuntu 20.04 target SDK supplies
the headers, startup objects, system libraries, loader contract, and GCC layout
used by the pinned unwrapped Clang and target LLD. A host distribution or a
development-shell compiler wrapper is never an ABI input for these artifacts.

The same target tuple applies to every executable used to make a generic
release claim, including package payloads, activation launchers, and acceptance
fixtures. The owning build or qualification workflow must reject a
`GLIBC_2.32` or newer reference, a non-system interpreter, an injected Nix store
path, or a host-only helper. Running the complete package and its fixtures in
the frozen Ubuntu 20.04 row is required evidence that the declared floor is
real; tool materialization alone is not that evidence.

## CUDA/NVML ABI Inputs (decision-0016)

[`nvidia-headers-1.json`](nvidia-headers-1.json) indexes the exact R535, R550,
R570, R580, and R610 CUDA Driver and NVML header inputs. The family manifests
under [`nvidia-headers/`](nvidia-headers/) pin signed repository metadata,
package identity and digest, extracted header digests, and license records.
[`nvidia-tools-1.json`](nvidia-tools-1.json) similarly pins the unmodified
`nvidia-smi` fixtures used by compatibility tests.

These manifests establish input identity only. Header compilation belongs to
the owning build/tests, and running stock tools against MetaFlux belongs to the
compatibility harness. Changing an existing family requires a new manifest
epoch rather than editing the meaning of an existing one.

## PyTorch CUDA Client Epoch 1

[`pytorch-cuda-clients-1.json`](pytorch-cuda-clients-1.json) declares two
isolated, on-demand client environments for compatibility probing. The
`baseline` profile fixes CPython 3.13.15, PyTorch `2.11.0+cu126`, the
torch-visible CUDA identity `12.6`, and the exact `cuda-toolkit` 12.6.3 wheel
closure. The `frontier` profile fixes the same Python, PyTorch `2.13.0+cu132`,
the torch-visible CUDA identity `13.2`, and the exact `cuda-toolkit` 13.2.1
wheel closure. Their locks under [`pytorch-cuda-clients/`](pytorch-cuda-clients/)
pin every transitively required wheel by filename, byte size, and SHA-256. Each
lock also carries mirror-first candidate URLs ordered for the configured timezone
where that lock was generated or refreshed, with canonical upstream last. A
different execution timezone may reorder only those transport candidates while
preserving the filenames, sizes, and hashes that define profile identity.

Nix exposes these declarations only as `pytorch-baseline` and
`pytorch-frontier` tool packages and development shells. They are absent from
the default, provider, runtime, and release shells, so normal development does
not fetch their multi-gigabyte closures. Enter one explicitly when its owning
probe requires it:

```sh
nix develop .#pytorch-baseline
nix develop .#pytorch-frontier
nix shell .#pytorch-baseline --command python -c 'import torch; print(torch.__version__)'
```

Each profile also exposes the pinned interpreter's own `pip3`, so the shell
never resolves an ambient user pip. It exists for inspection only: package
additions go through the wheel lock under
[`pytorch-cuda-clients/`](pytorch-cuda-clients/) and a client rebuild, never an
in-shell `pip install`.

These clients do not define product capability, framework qualification, test
selection, or release acceptance. The baseline is a current gap/regression
probe and the frontier is a future-target probe; success in either environment
does not change the PTX capability manifest or the CUDA-visible virtual compute
capability. The static lock gate is:

```sh
python3 toolchains/tests/verify_pytorch_cuda_clients.py
```

## Vulkan Compute Tool Epoch 1

[`vulkan-1.json`](vulkan-1.json) fixes the Vulkan 1.3 compute tool set used by
the milestone-0.1.3.0 capability and target-environment probe: Vulkan headers, loader,
`vulkaninfo`, `glslangValidator`, and `spirv-val` are taken from the pinned
nixpkgs input at the versions named by the manifest. They are exposed only by
the on-demand `vulkan-tools` package and `.#vulkan` shell; the default,
provider, runtime, release, and PyTorch shells do not fetch this closure.

Enter the shell when running the Vulkan capability slice:

```sh
nix develop .#vulkan
nix shell .#vulkan-tools --command vulkaninfo --summary
```

The package provides tools and headers only. Vulkan device selection,
capability truth, target-environment serialization, CMake configuration, build,
tests, and qualification remain owned by milestone-0.1.3.0/CMake/CTest. A host probe is
local evidence for the detected driver and does not satisfy the dual-driver
qualification gate.

## Vulkan Runtime Smoke Profile

[`vulkan-runtime-1.json`](vulkan-runtime-1.json) pins the Mesa Vulkan ICD and
Khronos validation layers used for an on-demand host smoke/probe environment.
Nix exposes the profile only as `vulkan-runtime` and `.#vulkan-runtime`; it is
separate from the lean `vulkan-tools` output so ordinary Vulkan builds do not
fetch the software ICD closure. The shell adds the runtime library, ICD, and
layer search paths but does not force a particular device; callers may select a
specific ICD with the Vulkan loader's normal environment variables.

This profile proves provisioning and can enable local RADV or lavapipe smoke
tests. Mesa is not a physical NVIDIA reference, and a single host smoke run
does not satisfy milestone-0.1.3.0's two-driver-family, performance, or release gates.

### Physical RADV device selection (decision-0041)

The pinned runtime output carries the Mesa RADV ICD, and that ICD is the only
sanctioned way to reach a physical AMD adapter from the Nix toolchain. The
system loader/ICD under `/usr/lib` cannot be mixed into Nix-built processes
(glibc private-symbol conflicts), so physical-device qualification selects the
pinned ICD through the loader's driver-files variable:

```sh
nix build .#vulkan-runtime --no-link --print-out-paths
nix develop .#vulkan --ignore-environment --keep HOME --keep USER --command \
  env VK_DRIVER_FILES="<printed-path>/share/vulkan/icd.d/radeon_icd.x86_64.json" <probe or test>
```

The ICD json inside the pinned output references its own store-path driver
library, so no absolute-path ICD rewriting is required. A capability probe that
prints `no-device` under this selection means the physical gate is open, never
that the test suite may fall back to the system ICD.

## Static vfio-user Qualification Tools

[`vfio-user-1.json`](vfio-user-1.json) pins the on-demand QEMU and Unix socket
tool set used by the static guest qualification workflow. Nix exposes it only
as `vfio-user-tools` and `.#vfio-user`; it is absent from the default, provider,
runtime, release, and Vulkan shells. The manifest also records that the current
nixpkgs input has no `libvfio-user` package attribute. That library remains an
explicit host-qualification prerequisite and is not silently replaced by a
different implementation or ambient copy.

Enter the shell when the owning guest workflow needs these executables:

```sh
nix develop .#vfio-user
nix shell .#vfio-user-tools --command qemu-system-x86_64 --version
```

## Artifact Download Routing (decision-0020)

Downloads first try a mirror in the current execution environment's configured
timezone, then a mirror in the nearest adjacent timezone, and finally the
canonical upstream endpoint. A mirror is eligible only when it serves the exact
frozen bytes or an upstream-signed Nix store object. No country or region has a
permanent priority independent of the configured timezone.

Canonical upstream URLs, immutable revisions, package and extracted-file
digests, NAR hashes where applicable, and trusted signatures define identity.
The selected mirror and timezone are per-run evidence, not persistent toolchain
identity. A missing, stale, challenged, or mismatched mirror never changes a
frozen hash.

## Inventory and Updates

| Path | Role |
| --- | --- |
| `compiler-epoch-1.json` | Compiler version, source, patch, and target declaration |
| `patches/` | Checked downstream tool patches named by a manifest |
| `reproducers/` | Focused correctness reproducers for declared patches |
| `nvidia-headers-1.json`, `nvidia-headers/` | CUDA Driver/NVML ABI input manifests |
| `nvidia-tools-1.json`, `nvidia-tools/` | Stock compatibility-tool manifests |
| `pytorch-cuda-clients-1.json`, `pytorch-cuda-clients/` | On-demand PyTorch CUDA client profiles and complete wheel locks |
| `vulkan-runtime-1.json` | On-demand Mesa ICD and Vulkan validation-layer profile for host smoke tests |
| `vfio-user-1.json` | On-demand QEMU and Unix socket tools plus the libvfio-user prerequisite declaration |
| `linux-debug-1.json` | Pinned Linux 6.12.105 LTS source identity for out-of-tree KUnit builds via ARCH=um |
| `ubuntu-20.04-target-sdk-provenance.json` | Generic Linux target SDK input provenance |
| `tests/` | Verification helpers for the declared inputs |

An update changes the smallest owning manifest, refreshes `flake.lock` only when
its resolved input changes, and runs the owning verifier. Build, test, packaging,
and qualification results are recorded by their owners rather than copied into
a milestone as a second toolchain specification.

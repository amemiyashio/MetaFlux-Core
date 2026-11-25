# Repository Tools

Repository scripts implement narrow checks owned by their domain. Nix provides
their executable toolchain; the scripts, CMake, CTest, and Git retain command
semantics and evidence ownership.

This directory owns repository commands and their support modules. Their
self-tests live under `tests/architecture/`, `tests/kernel/`, `tests/lifecycle/`,
`tests/performance/`, `tests/release/`, and `tests/transport/`. DKMS staging
entrypoints belong to [`packaging/dkms/`](../packaging/dkms/README.md).

## Build Directories

CMake presets and build entrypoints use `tmp/build/<name>` for workspace
builds. `build-generic-release.sh` consumes the `generic-release` configure
preset; `build-debug-kernel.sh`, debug qualification, KUnit, and optimization
entrypoints validate their build/cache directories before creating or resetting them.
`build_directory.py` is a Python adapter to the single path policy in
[`MetaFluxBuildDirectory.cmake`](../cmake/MetaFluxBuildDirectory.cmake).
External build directories remain supported. Retention and cleanup belong to
the invoking workflow; see [`tmp/README.md`](../tmp/README.md).

The `metaflux.architecture.build-directory` and
`metaflux.architecture.build-entrypoints` CTest gates exercise path handling,
early rejection, and explicit build selection without compiling product code.

`agent_diagnostics.py` provides the shared task-stop error shape used by Agent
workflow gates. Governed CLIs default to human stderr blocks and accept
`--diagnostic-format json` for a versioned error envelope. Successful payloads,
exit codes, and raw product-tool output remain owned by the invoking tool; the
diagnostic layer performs no repair and stores no state.

## Agent Harness

The rebuilt harness keeps project policy in `.agent/repo_project/`, operation
contracts in `.agent/repo_schemas/`, and execution in `.agent/repo_engine/`.
Contract tests are registered as architecture gates and run from the repository
root so their imports and path checks match `agentctl`:

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  env PYTHONPATH=.agent python3 -B -m unittest repo_tests.repo_project.repo_test_contracts
nix develop . --ignore-environment --keep HOME --keep USER --command \
  env PYTHONPATH=.agent python3 -B -m unittest repo_tests.repo_adapters.repo_test_contracts
nix develop . --ignore-environment --keep HOME --keep USER --command \
  env PYTHONPATH=.agent python3 -B -m unittest repo_tests.repo_core.repo_test_harness
```

`check-pytorch-cuda-readiness.py` remains a product declaration check. It
validates the compatibility corpus against `.agent/repo-goal.json` and
`.agent/repo_project/repo-product-facts.md`; it does not claim device execution evidence.

## Component Dependency Graph

`check-component-graph.py` validates the component graph emitted by
`cmake/MetaFluxComponentGraph.cmake`. It rejects edges outside the role
whitelist, C-to-C++ language-wall violations, and client links into the daemon.

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command python3 tools/check-component-graph.py \
  tmp/build/dev/metaflux-component-graph.json
```

The same check runs as `metaflux.architecture.component-graph` in test-enabled
CMake presets.

## Lifecycle Model

`check-lifecycle-model.py` verifies manifest imports and hashes, then explores
the bounded generation/epoch model, loss fence, and telemetry race model. Its
compact result belongs under `tmp/outputs/` (decision-0042).

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command python3 tools/check-lifecycle-model.py \
  --base-manifest contracts/protocol/transport/v1/schema/manifest.json \
  --manifest contracts/protocol/transport/v1/schema/extensions/lifecycle/v1/manifest.json \
  --model contracts/protocol/transport/v1/schema/extensions/lifecycle/v1/model.json \
  --bounds tests/lifecycle/model-bounds.json \
  --output tmp/outputs/lifecycle/model-check.json
```

Other scripts remain owned by the plan, component, release, or toolchain surface
that invokes them. Cross-component focused tests are registered in the matching
`tests/<domain>/registration.cmake`, included by `tests/CMakeLists.txt`;
component-owned gates retain their existing component registration.

#!/usr/bin/env python3
"""Load actual rule bodies and bind their versions to one operation.

This is evidence of emitted instructions, not authorization or proof of
comprehension. The host hook supplies the text to the current tool context.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, TextIO

import workflow_state as ws
import stage_rules

# The current operation's rule-emission ledger. It records which modules were
# already delivered in full, so a later action re-sends an identity instead of
# repeating unchanged bodies. It is cleared wherever the loaded-rule receipt is
# cleared, and the covered-write hook never consults it.
LEDGER = "emitted.json"

# Ownership requirements, not another skill roster. Available names come from
# the skill packages themselves; the existing state gate validates that roster.
# Deliberately unmapped: agent/ workflow content (owned by the main workflow and
# stage skills that always load), tools/ governance checkers (their -selftest
# twins are the specialists), docs/, and cmake modules beyond the component
# graph. tools/check-governance-preflight.py reports this effective coverage.
OWNERS = {
    "runtime-contracts-registry": ("runtime/core/", "contracts/protocol/", "contracts/shared/", "contracts/plugin/"),
    "cuda-driver-abi-compatibility": ("plugins/compat/cuda/abi/", "plugins/backend/gpu/"),
    "pytorch-cuda-profile": (
        "plugins/compat/cuda/abi/driver/src/provider.c",
        "plugins/compat/cuda/abi/driver/profiles/",
        "tests/compatibility/pytorch_cuda_cpu_frontier_corpus_v1.json",
        "tests/compatibility/pytorch_cuda_probe.py",
        "tests/compatibility/run_pytorch_cuda_stock_baseline.py",
        "tests/compatibility/test_pytorch_cuda_stock_baseline.py",
        "tests/compatibility/run_pytorch_cuda_cpu_frontier.py",
        "tests/compatibility/test_pytorch_cuda_cpu_frontier.py",
        "tests/compatibility/run_pytorch_cuda_matmul_admission.py",
        "tests/compatibility/run_pytorch_cuda_cat.py",
        "tests/compatibility/test_pytorch_cuda_cat.py",
        "tests/compatibility/test_pytorch_cuda_probe.py",
        "tools/check-pytorch-cuda-readiness.py",
    ),
    "cublas-compatibility": ("plugins/compat/cuda/libraries/cublas/",),
    "process-activation": (
        "plugins/compat/cuda/passthrough/",
        "packaging/",
        "tests/release/metaflux_activation_launcher.c",
    ),
    "daemon-execution-runtime": (
        "runtime/client/fastpath/",
        "transports/memfd/",
        "services/metafluxd/src/server.cpp", "services/metafluxd/src/server.hpp",
        "services/metafluxd/src/execution.cpp", "services/metafluxd/src/execution.hpp",
        "services/metafluxd/src/vulkan_execution.cpp", "services/metafluxd/src/vulkan_execution.hpp",
        "services/metafluxd/src/main.cpp", "services/metafluxd/tests/",
    ),
    "compiler-worker-isolation": (
        "services/metafluxd/src/compiler_worker.hpp",
        "services/metafluxd/src/compiler_worker_client.cpp",
        "services/metafluxd/src/compiler_worker_process.cpp",
        "services/metafluxd/src/compiler_worker_protocol.cpp",
        "services/metafluxd/src/compiler_worker_protocol.hpp",
        "services/metafluxd/tests/compiler_worker_test.cpp",
    ),
    "compiler-artifact-cache": (
        "compiler/core/src/cache.cpp", "compiler/core/src/artifact_cache.cpp",
        "compiler/core/include/metaflux/compiler/cache.hpp",
        "compiler/core/include/metaflux/compiler/artifact_cache.hpp",
        "compiler/core/tests/artifact_cache_test.cpp",
    ),
    "nvml-telemetry-compatibility": ("plugins/compat/cuda/management/",),
    "ptx-simt-semantics": ("plugins/compat/cuda/compiler/ptx/", "compiler/core/include/metaflux/compiler/kernel_ir.hpp", "compiler/core/src/kernel_ir.cpp"),
    "mlir-compiler-engineering": ("plugins/backend/cpu/compiler/", "plugins/backend/vulkan/compiler/"),
    "cpu-backend-performance": ("plugins/backend/cpu/", "tests/performance/"),
    "linux-device-driver-uapi": ("linux-kernel-drivers/", "contracts/uapi/linux/", "transports/cdev/", "tests/kernel/"),
    "gpu-virtualization-vfio-user": ("transports/vfio-user/", "services/metaflux-vfio-userd/", "contracts/protocol/transport/v1/schema/vfio_user.json", "tests/transport/"),
    "pcie-vpci-device-model": ("linux-kernel-drivers/vroot/", "linux-kernel-drivers/pci/", "contracts/protocol/transport/v1/schema/extensions/vroot/"),
    "device-lifecycle-resilience": ("runtime/core/", "tests/lifecycle/", "contracts/protocol/transport/v1/schema/extensions/lifecycle/"),
    "vulkan-spirv-compute": ("plugins/backend/vulkan/",),
    "manage-toolchain": ("nix/", "flake.nix", "flake.lock", "toolchains/"),
    "add-component": ("CMakeLists.txt", "cmake/MetaFluxComponentGraph.cmake", "cmake/MetaFluxTargets.cmake"),
}


def workflow(kind: str) -> str:
    ws.require(kind in {"maintenance", "iteration", "batch", "integration", "epoch", "read-only"}, "Unknown rule-loading workflow")
    return {"maintenance": "main", "read-only": "main", "integration": "batch"}.get(kind, kind)


def overlaps(path: str, owner: str) -> bool:
    return path == owner or (owner.endswith("/") and path.startswith(owner)) or (path.endswith("/") and owner.startswith(path))


def selected_skills(kind: str, paths: Iterable[str] = (), skills: Iterable[str] = ()) -> list[str]:
    selected = {"main", workflow(kind), *skills}
    for path in paths:
        selected.update(name for name, owners in OWNERS.items() if any(overlaps(path, owner) for owner in owners))
        # Skill package creation/removal belongs to its workflow. Treating the
        # edited package as a required reader would demand a nonexistent body
        # before creation or after deletion. Additional domain skills are
        # selected explicitly when the package's technical meaning needs them.
    for name in selected:
        ws.require(isinstance(name, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) is not None,
                   "Invalid required skill")
    return sorted(selected, key=lambda name: (name != "main", name))


def required(root: Path, kind: str, paths: Iterable[str] = (), skills: Iterable[str] = (),
             action: str | None = None) -> list[str]:
    selected = selected_skills(kind, paths if action is None or action in stage_rules.DOMAIN_ACTIONS else (), skills)
    if action is not None:
        ws.require(action in stage_rules.ACTIONS, "Unknown rule action")
        selected = list(dict.fromkeys(["main", *stage_rules.ACTION_SKILLS[action], *selected]))
    for name in selected:
        ws.require((root / "agent/skills" / name / "SKILL.md").is_file(), "Required skill is missing: " + name)
    return selected


def rule_paths(root: Path, selected: list[str], action: str, kind: str) -> list[str]:
    paths = ["AGENTS.md"]
    paths.extend("agent/skills/" + name + "/SKILL.md" for name in selected)
    paths.extend(stage_rules.references(action, kind))
    return list(dict.fromkeys(paths))


def covers(certificate: dict, action: str) -> bool:
    return action in stage_rules.COVERS.get(certificate.get("action"), set())


def ledger(root: Path, run: str | None) -> dict[str, list[str]]:
    """Return the modules already emitted in full for this exact operation.

    The ledger records delivery of rule text, not authority: certificates still
    bind every declared module's mode and blob. A ledger that belongs to another
    operation is ignored, so a replaced or manually cleared operation cannot
    leave earlier deliveries standing in for text this one never received. It is
    cleared wherever the loaded-rule receipt is cleared, so a new operation, a
    scope amendment, a repair or a compacted context reloads complete bodies.
    """
    path = ws.local_path(root, LEDGER)
    if not path.exists():
        return {}
    document = ws.read_json(path)
    ws.require(isinstance(document, dict) and document.get("schema_version") == 1 and
               isinstance(document.get("files"), dict),
               "Rule-emission ledger is invalid; use $main skill (main.py load-rules)")
    files = document["files"]
    ws.require(all(isinstance(name, str) and isinstance(value, list) and len(value) == 2
                   for name, value in files.items()),
               "Rule-emission ledger entries must be mode and blob pairs")
    if document.get("run") != run:
        return {}
    return files


def load(root: Path, kind: str, base_revision: str, *, skills: Iterable[str] = (),
         paths: Iterable[str] = (), action: str | None = None, full: bool = False,
         bodies: bool = False, output: TextIO | None = None) -> dict[str, Any]:
    # Resolve the default at call time: a default bound at import time would
    # ignore a redirected stdout for every caller that does not pass a sink.
    sink = sys.stdout if output is None else output
    ws.exact_commit(root, base_revision)
    state_path = ws.local_path(root, "state.json")
    state = ws.read_json(state_path) if state_path.exists() else {}
    # A load before any operation declares one: fall back to the declaration action.
    action = action or stage_rules.action_for(kind, state) or "prepare"
    ws.require(action in stage_rules.ACTIONS and (action == "integration") == (kind == "integration"),
               "Rule action does not match the workflow")
    selected = required(root, kind, paths, skills, action)
    values = ws.entries(root)
    emitted = {} if full else ledger(root, None if state.get("commit") else state.get("run"))
    files = {}
    rows = []
    repeated = 0
    for name in rule_paths(root, selected, action, kind):
        path = root / name
        ws.require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
                   "Rule must be a repository-owned regular file: " + name)
        ws.require(name in values, "Rule is missing from candidate inputs: " + name)
        files[name] = list(values[name])
        lines = str(len(path.read_text(encoding="utf-8").splitlines()))
        if emitted.get(name) == files[name]:
            # These exact bytes were already delivered to this context, so
            # identify the module instead of repeating the same text.
            repeated += 1
            rows.append("\n--- " + name + " ---\nmodule " + " ".join(files[name]) + " (" + lines +
                        " lines, already delivered at this version)\n")
        elif bodies:
            rows.append("\n--- " + name + " ---\n" + path.read_text(encoding="utf-8"))
        else:
            # Registration by default: the certificate binds these exact versions
            # and the reader takes the text from the repository.
            rows.append("\n--- " + name + " ---\nmodule " + " ".join(files[name]) + " (" + lines +
                        " lines, current version for this operation)\n")
    state_path = ws.local_path(root, "state.json")
    state = ws.read_json(state_path) if state_path.exists() else {}
    scope = tuple(paths or ())
    tolerated = [name for name in files
                 if action in stage_rules.TOLERANT_ACTIONS and any(overlaps(name, owner) for owner in scope)]
    certificate = {"schema_version": 3, "action": action, "base_revision": base_revision, "head": ws.oid(root),
                   "workflow": workflow(kind), "request": None if state.get("commit") else state.get("run"),
                   "skills": selected, "files": files, "tolerated": tolerated}
    certificate["digest"] = ws.digest(certificate)
    header = ("MetaFlux action: " + action + "; role: " + stage_rules.role(kind) + "\n" +
              ("Read these complete modules before the action. " if bodies else
               "These modules are current for the operation; read each from the repository. ") +
              "Done when: " + stage_rules.DONE[action] + "\n")
    if repeated:
        header += (str(repeated) + " of " + str(len(files)) +
                   " modules were already delivered to this context at their current bytes.\n")
    # No "already loaded" shortcut: an identical certificate says nothing about
    # whether this context received the text, so the rows always print.
    sink.write(header + "".join(rows) + "\n")
    sink.flush()
    # Failed output or concurrent edits must not leave a successful receipt.
    validate(root, certificate, kind=kind)
    ws.require(ws.oid(root) == certificate["head"], "HEAD changed while loading rules")
    # Only bodies actually delivered to a context count as delivered: a
    # registration load leaves the ledger alone.
    document = {"schema_version": 1, "run": certificate["request"],
                "files": {**emitted, **files} if bodies else dict(emitted)}
    ws.atomic_json(ws.local_path(root, LEDGER), document)
    ws.atomic_json(ws.local_path(root, "rules.json"), certificate)
    return certificate


def validate(root: Path, certificate: Any, *, kind: str,
             entries: dict[str, tuple[str, str]] | None = None) -> None:
    ws.require(isinstance(certificate, dict) and set(certificate) ==
               {"schema_version", "action", "base_revision", "head", "workflow", "request", "skills", "files", "tolerated", "digest"},
               "Missing actual rule-loading receipt; use $main skill (main.py load-rules)")
    ws.require(certificate["schema_version"] == 3 and certificate["digest"] ==
               ws.digest({k: v for k, v in certificate.items() if k != "digest"}), "Rule-loading receipt changed")
    ws.require(certificate["workflow"] == workflow(kind), "Loaded rules belong to another workflow")
    action = certificate["action"]
    ws.require(action in stage_rules.ACTIONS and (action == "integration") == (kind == "integration"),
               "Rule action does not match the workflow")
    selected = certificate["skills"]
    ws.require(isinstance(selected, list) and all(isinstance(s, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", s) for s in selected)
               and len(set(selected)) == len(selected) and {"main", workflow(kind)} <= set(selected), "Incomplete required skills")
    ws.require(set(certificate["files"]) == set(rule_paths(root, selected, action, kind)), "Rule-loading file set is incomplete")
    ws.require(isinstance(certificate["tolerated"], list) and all(name in certificate["files"] for name in certificate["tolerated"])
               and (action in stage_rules.TOLERANT_ACTIONS or not certificate["tolerated"]),
               "Tolerated rule drift requires a preparation or implementation action")
    values = ws.entries(root) if entries is None else entries
    ws.exact_commit(root, certificate["base_revision"])
    baseline = ws.entries(root, certificate["base_revision"])
    changed = [name for name in baseline.keys() | values.keys() if baseline.get(name) != values.get(name)]
    ws.require((set(selected_skills(kind, changed if action in stage_rules.DOMAIN_ACTIONS else ())) | set(stage_rules.ACTION_SKILLS[action])) <= set(selected),
               "Changed paths require additional skill bodies; use $main skill (main.py load-rules --skill NAME)")
    tolerated = set(certificate["tolerated"])
    for name, value in certificate["files"].items():
        if name in tolerated:
            # In-scope rule drift during preparation/implementation is the
            # governed edit itself; review and delivery revalidate content.
            continue
        ws.require(isinstance(value, list) and len(value) == 2 and value[0] in {"100644", "100755"}
                   and values.get(name) == tuple(value), "Loaded rule version changed: " + name + "; use $main skill (main.py load-rules)")


def current(root: Path, *, kind: str | None = None, action: str | None = None) -> dict[str, Any]:
    path = ws.local_path(root, "rules.json")
    ws.require(path.is_file(), "Load rule bodies with $main skill (main.py load-rules) before preparation or review")
    certificate = ws.read_json(path)
    recorded_kind = "integration" if certificate.get("action") == "integration" else {"main": "maintenance"}.get(certificate.get("workflow"), certificate.get("workflow"))
    validate(root, certificate, kind=kind or recorded_kind)
    ws.require(action is None or covers(certificate, action),
               "Load the current action modules with main.py load-rules --for " + str(action))
    ws.require(certificate["head"] == ws.oid(root), "Loaded rules have a stale HEAD; use $main skill (main.py load-rules)")
    return certificate

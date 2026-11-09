#!/usr/bin/env python3
"""Execute the CTest tests bound to one project acceptance ID."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.repo_engine.repo_evidence import repo_collect_check_metadata, repo_collect_check_records
from agent.repo_engine.repo_measurements import repo_artifact_record, repo_validate_measurements, repo_policy_digest
from agent.repo_engine.repo_policy import load_repo_acceptance_policy
from agent.repo_engine.repo_write_boundary import repo_boundary_command, repo_prepare_execution, repo_writable_path
from agent.repo_engine.repo_execution_context import require_repo_execution_context


# Required routes are explicit so a missing build option or registration cannot
# silently shrink architecture acceptance to whichever tests happen to exist.
REPO_LAYERED_REQUIRED_TESTS = {
    "execution-sharing": frozenset({
        "metaflux.execution-sharing.core",
        "metaflux.kfd-driver-repair.bridge",
        "metaflux.execution-sharing.worker",
        "metaflux.execution-sharing.modules",
        "metaflux.kfd",
        "metaflux.prefill_map",
    }),
    "compute-routing": frozenset({
        "metaflux.compute-routing.w4",
        "metaflux.compute-routing.registered",
        "metaflux.compute-routing.compiler-native",
        "metaflux.compute-routing.w8",
        "metaflux.unit.operator-core",
        "metaflux.compute-routing.ggml-ops",
        "metaflux.compute-routing.ggml-w4",
        "metaflux.scratch_pad",
    }),
    "architecture-integration": frozenset({
        "metaflux.architecture-integration.boundaries",
        "metaflux.architecture-integration.runtime-binding",
        "metaflux.architecture-integration.runtime-providers",
        "metaflux.architecture-integration.plugin-loader",
        "metaflux.architecture-integration.plugin-sdk",
        "metaflux.architecture-integration.session-cpu",
        "metaflux.architecture-integration.session-amd",
        "metaflux.architecture-integration.compiler-semantics",
        "metaflux.integration.provider.co-load",
        "metaflux.integration.daemon-cross-process",
        "metaflux.integration.daemon-execution-modes",
        "metaflux.integration.daemon-compiler-worker",
        "metaflux.unit.runtime-lifecycle",
        "metaflux.unit.runtime-lifecycle-normalizer",
        "metaflux.unit.runtime-lifecycle-dispatch",
        "metaflux.integration.runtime-registry-recovery",
        "metaflux.transport.cdev-lifecycle-failure",
        "metaflux.transport.vfio-user-lifecycle-failure",
        "metaflux.abi.provider.cuda.bootstrap",
        "metaflux.abi.provider.cuda.dynamic",
        "metaflux.abi.provider.cuda.exports",
        "metaflux.abi.provider.cublas.bootstrap",
        "metaflux.abi.provider.cublas.dynamic",
        "metaflux.abi.provider.cublas.exports",
        "metaflux.abi.provider.nvml.bootstrap",
        "metaflux.abi.provider.nvml.dynamic",
        "metaflux.abi.provider.nvml.exports",
        "metaflux.integration.cuda-add-copy-managed",
        "metaflux.integration.cuda-add-copy-managed.cold-jit",
        "metaflux.integration.cuda-add-copy-managed.warm-jit",
        "metaflux.integration.cuda-add-copy-managed.aot",
        "metaflux.integration.cuda-reduction-managed",
        "metaflux.integration.cuda-reduction-managed.cold-jit",
        "metaflux.integration.cuda-reduction-managed.warm-jit",
        "metaflux.integration.cuda-reduction-managed.aot",
    }),
}


def repo_select_acceptance_tests(catalog: dict, check_id: str) -> list[str]:
    pattern = re.compile(r"(^|\.)" + re.escape(check_id) + r"($|\.)")
    required = REPO_LAYERED_REQUIRED_TESTS.get(check_id, frozenset())
    names = {test["name"] for test in catalog.get("tests", [])}
    missing = required - names
    if missing:
        raise ValueError("required architecture tests are missing: " + ", ".join(sorted(missing)))
    selected = []
    for test in catalog.get("tests", []):
        labels = next((prop["value"] for prop in test.get("properties", []) if prop["name"] == "LABELS"), [])
        if test["name"] in required or pattern.search(test["name"]) or "check:" + check_id in labels:
            selected.append(test["name"])
    return selected



def run_repo_acceptance_check(root: Path, check_id: str, preset: str = "dev") -> dict:
    root = repo_writable_path(root)
    try:
        require_repo_execution_context(root, repo_check_id=check_id)
    except ValueError as error:
        return {"repo_id": check_id, "repo_status": "blocked", "repo_commands": [], "repo_blocker": str(error)}
    policy = load_repo_acceptance_policy(check_id, root)
    run_id = uuid.uuid4().hex
    execution_env = dict(os.environ)
    report = {"repo_id": check_id, "repo_status": "failed", "repo_commands": [], "repo_selected_tests": [], "repo_run_id": run_id}
    directory = repo_writable_path(root / "agent/agent_tmp/acceptance", root=root)
    directory.mkdir(parents=True, exist_ok=True)
    junit = directory / (run_id + ".xml")
    full_log = directory / (run_id + ".log")

    def command(argv):
        index = len(report["repo_commands"])
        try:
            completed = subprocess.run(repo_boundary_command(argv, cwd=root), cwd=root,
                                       capture_output=True, text=True, timeout=7200 if policy else 1500, env=execution_env)
        except subprocess.TimeoutExpired as error:
            completed = subprocess.CompletedProcess(argv, None, error.stdout or "", error.stderr or "")
        record = {"repo_argv": argv, "repo_returncode": completed.returncode,
                  "repo_timeout": completed.returncode is None}
        for stream in ("stdout", "stderr"):
            output = getattr(completed, stream)
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            record["repo_" + stream] = output
            path = directory / f"{run_id}-command-{index}-{stream}.log"
            path.write_text(output)
            record["repo_" + stream + "_path"] = str(path.relative_to(root))
        report["repo_commands"].append(record)
        if record["repo_timeout"]:
            raise ValueError("acceptance command timed out: " + " ".join(argv))
        if completed.returncode:
            raise ValueError("acceptance command failed: " + " ".join(argv))
        return completed.stdout

    try:
        if not os.environ.get("IN_NIX_SHELL"):
            raise ValueError("acceptance checks require the task's Nix environment")
        if not check_id or preset not in {"dev", "release", "provider", "vulkan"}:
            raise ValueError("invalid acceptance check ID or CMake preset")
        if policy:
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
            context_path = root / "agent/agent_tmp/harness/repo-scheduler.json"
            if context_path.is_file():
                environment_digest = json.loads(context_path.read_text())["repo_environment_digest"]
            else:
                from agent.repo_engine.repo_environment import resolve_repo_environment
                environment_digest = resolve_repo_environment(root, {"repo_shell_profile": "rocm"}).repo_environment_digest
            execution_env.update(METAFLUX_REPO_RUN_ID=run_id, METAFLUX_REPO_CHECK_ID=check_id,
                                 METAFLUX_REPO_HEAD_REVISION=head, METAFLUX_REPO_ENVIRONMENT_DIGEST=environment_digest,
                                 METAFLUX_REPO_POLICY_DIGEST=repo_policy_digest(policy),
                                 METAFLUX_REPO_PRESET=preset)
        configure = ["cmake", "--preset", preset]
        if check_id == "module-layout" or check_id in REPO_LAYERED_REQUIRED_TESTS or (policy and ("backend" in policy["repo_required_roles"] or check_id in {"memory-bandwidth", "compute-throughput"})):
            if check_id not in {"serving-baseline", "kfd-driver-repair", "module-layout"} and check_id not in REPO_LAYERED_REQUIRED_TESTS:
                from agent.repo_engine.repo_baseline import repo_inherit_serving_baseline
                repo_inherit_serving_baseline(root)
            command(["bash", "adapters/ggml/build.sh", "--client-only"])
            configure.extend(["-DMETAFLUX_BUILD_LLAMA_BACKEND=ON",
                              "-DMETAFLUX_LLAMA_CPP_SOURCE=" + str(root / "tmp/build/llama.cpp-source"),
                              "-DMETAFLUX_LLAMA_CPP_LIBRARY=" + str(root / "tmp/build/llama.cpp-client/bin/libggml-base.so")])
        configure_command = configure
        if check_id == "architecture-integration":
            from agent.repo_engine.repo_environment import RepoEnvironmentSpec, repo_nix_command
            context = json.loads((root / "agent/agent_tmp/harness/repo-scheduler.json").read_text())
            spec = RepoEnvironmentSpec("default", context["repo_flake_revision"], "")
            # Load the declared dependency inside its pinned environment, as the
            # optional Vulkan check already does for VULKAN_SDK. This is a read
            # of a build dependency; an absolute -D token is otherwise classified
            # by the generic command preflight as an external write target.
            configure_command = repo_nix_command(root, spec, [
                "python3", "-B", "-c",
                'import os,pathlib,subprocess,sys; '
                'headers=os.environ["METAFLUX_NVIDIA_HEADER_DIR"]; '
                'assert pathlib.Path(headers).is_absolute(), "pinned default shell did not supply NVIDIA headers"; '
                'subprocess.run(sys.argv[1:]+["-DMETAFLUX_NVIDIA_HEADER_DIR="+headers],check=True)',
                *configure])
        if check_id in {"memory-bandwidth", "compute-throughput"}:
            configure.append("-DMETAFLUX_BUILD_BENCHMARKS=ON")
        command(configure_command)
        build = repo_writable_path(root / "tmp/build" / preset, root=root)
        catalog = json.loads(command(["ctest", "--test-dir", str(build), "--show-only=json-v1"]))
        selected = repo_select_acceptance_tests(catalog, check_id)
        report["repo_selected_tests"] = selected
        if not selected:
            raise ValueError(f"No CTest matches check:{check_id}. Implement and register a focused test with LABELS 'check:{check_id}' or a '.{check_id}' name segment.")
        if policy and not set(policy["repo_required_tests"]) <= set(selected):
            raise ValueError("required acceptance tests are missing: " + ", ".join(sorted(set(policy["repo_required_tests"]) - set(selected))))
        command(["cmake", "--build", "--preset", preset, "--parallel", "2"])
        directory = repo_writable_path(root / "agent/agent_tmp/acceptance", root=root)
        directory.mkdir(parents=True, exist_ok=True)
        junit = repo_writable_path(directory / (run_id + ".xml"), root=root)
        full_log = repo_writable_path(directory / (run_id + ".log"), root=root)
        report["repo_result_path"] = str(junit)
        selector = "^(" + "|".join(re.escape(name) for name in selected) + ")$"
        command(["ctest", "--test-dir", str(build), "--tests-regex", selector,
                 "--verbose", "--output-on-failure", "--no-tests=error", "--output-junit", str(junit),
                 "--output-log", str(full_log), "--test-output-size-passed", "2147483647",
                 "--test-output-size-failed", "2147483647"])
        cases = list(ET.parse(junit).getroot().iter("testcase"))
        if sorted(case.get("name") for case in cases) != sorted(selected):
            raise ValueError("CTest did not produce a result for every selected acceptance test")
        if any(case.find("skipped") is not None or case.find("failure") is not None or case.find("error") is not None
               or case.get("status", "run") not in {"run", "passed"} for case in cases):
            raise ValueError("acceptance tests were skipped, disabled or failed")
        report["repo_metadata"] = repo_collect_check_metadata(
            output.text or "" for case in cases for output in case.findall("system-out"))
        report["repo_artifacts"], report["repo_measurements"] = repo_collect_check_records(
            output.text or "" for case in cases for output in case.findall("system-out"))
        if policy:
            expected_backend = (build / "adapters/ggml/libggml-metaflux.so").resolve()
            backends = [artifact for artifact in report["repo_artifacts"] if artifact.get("repo_role") == "backend"]
            if "backend" in policy["repo_required_roles"] and (not backends or any((root / artifact["repo_path"]).resolve() != expected_backend for artifact in backends)):
                raise ValueError("acceptance backend differs from this check's build artifact")
            if check_id == "kfd-driver-repair":
                expected_bridge = (build / "adapters/cuda/driver/tests/metaflux_kfd_driver_repair_bridge_test").resolve()
                bridges = [artifact for artifact in report["repo_artifacts"] if artifact.get("repo_role") == "bridge-test"]
                if not bridges or any((root / artifact["repo_path"]).resolve() != expected_bridge for artifact in bridges):
                    raise ValueError("kfd bridge-test differs from this check's build artifact")
                expected_native = (build / "execution/amd/kfd/tests/metaflux_kfd_driver_repair_native_test").resolve()
                natives = [artifact for artifact in report["repo_artifacts"] if artifact.get("repo_role") == "native-test"]
                if not natives or any((root / artifact["repo_path"]).resolve() != expected_native for artifact in natives):
                    raise ValueError("kfd native-test differs from this check's build artifact")
            if check_id == "memory-bandwidth":
                expected_inputs = {
                    "benchmark": build / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark",
                    "kernel": build / "benchmark/amdgpu_rdna3_kfd_direct/mem_bw_direct_stream.hsaco",
                    "backend": expected_backend,
                    "selection-driver": build / "adapters/ggml/metaflux_serving_selection",
                }
                for role, expected_input in expected_inputs.items():
                    bound = [artifact for artifact in report["repo_artifacts"] if artifact.get("repo_role") == role]
                    if not bound or any((root / artifact["repo_path"]).resolve() != expected_input.resolve()
                                        for artifact in bound):
                        raise ValueError("bandwidth input differs from this check's build artifact: " + role)
            if check_id == "compute-throughput":
                expected_inputs = {
                    "backend": expected_backend,
                    "benchmark": build / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark",
                    "selection-driver": build / "adapters/ggml/metaflux_serving_selection",
                }
                for role, expected_input in expected_inputs.items():
                    bound = [artifact for artifact in report["repo_artifacts"] if artifact.get("repo_role") == role]
                    if not bound or any((root / artifact["repo_path"]).resolve() != expected_input.resolve()
                                        for artifact in bound):
                        raise ValueError(f"compute-throughput input differs from this check's build artifact: {role}")
            computed = repo_validate_measurements(root, check_id, report["repo_artifacts"], report["repo_measurements"],
                                                 expected_head=head, expected_environment=environment_digest, expected_run=run_id,
                                                 expected_preset=preset)
            if check_id == "serving-baseline":
                from agent.repo_engine.repo_baseline import repo_accept_serving_baseline
                repo_accept_serving_baseline(root, report["repo_artifacts"], report["repo_measurements"], run_id)
            report["repo_metadata"].update(benchmark={"repo_status": "passed", "repo_passed": True, "repo_regression": False, **computed},
                                         hardware={"repo_status": "passed", "repo_available": True},
                                         qualification={"repo_status": "passed", "repo_passed": True, **computed})
        report["repo_result_digest"] = hashlib.sha256(junit.read_bytes()).hexdigest()
        report["repo_status"] = "passed"
    except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError, KeyError, TypeError) as error:
        report["repo_blocker"] = str(error)
        report.pop("repo_metadata", None)
    finally:
        # Keep diagnostics even when CTest exits before JUnit parsing or a
        # producer fails before printing its structured result.
        artifacts = report.setdefault("repo_artifacts", [])
        known = {item["repo_path"] for item in artifacts}
        paths = [(full_log, "ctest-log"), (junit, "junit")]
        paths.extend((root / command["repo_" + stream + "_path"], "command-log")
                     for command in report["repo_commands"] for stream in ("stdout", "stderr"))
        result_directory = directory / run_id
        if result_directory.is_dir():
            paths.extend((path, "failure-diagnostic") for path in sorted(result_directory.rglob("*")) if path.is_file())
        for index, (path, role) in enumerate(paths):
            if path.is_file() and str(path.relative_to(root)) not in known:
                artifacts.append(repo_artifact_record(root, path, role, f"{run_id}-diagnostic-{index}",
                                                       check_id=check_id, run_id=run_id))
    return report


def repo_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-check-id", required=True)
    parser.add_argument("--repo-preset", choices=("dev", "release", "provider", "vulkan"), default="dev")
    args = parser.parse_args(argv)
    report = run_repo_acceptance_check(Path.cwd(), args.repo_check_id, args.repo_preset)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["repo_status"] == "passed" else 2


if __name__ == "__main__":
    repo_prepare_execution()
    raise SystemExit(repo_main())

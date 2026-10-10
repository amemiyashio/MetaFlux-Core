#!/usr/bin/env python3
"""Collect native bandwidth results through the shared acceptance contract."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugins/compat/llama_cpp/tests"))
from serving_acceptance import _gpu_lock, _run
from agent.repo_engine.repo_measurements import repo_artifact_record, repo_configuration_order, repo_policy_digest, repo_file_digest
from agent.repo_engine.repo_policy import load_repo_acceptance_policy
from agent.repo_engine.repo_write_boundary import repo_writable_path


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        json.dump(value, output, allow_nan=False)
        output.write("\n")


def collect(args):
    check = "memory-bandwidth"
    policy = load_repo_acceptance_policy(check, ROOT)
    run = os.environ["METAFLUX_REPO_RUN_ID"]
    binding = {"repo_check_id": check, "repo_run_id": run, "repo_policy_digest": repo_policy_digest(policy),
               "repo_head_revision": os.environ["METAFLUX_REPO_HEAD_REVISION"],
               "repo_environment_digest": os.environ["METAFLUX_REPO_ENVIRONMENT_DIGEST"]}
    if binding["repo_policy_digest"] != os.environ["METAFLUX_REPO_POLICY_DIGEST"]:
        raise ValueError("collector policy differs from the current check")
    directory = repo_writable_path(ROOT / "agent/agent_tmp/acceptance" / run / check / args.operation)
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = []
    def artifact(path, role):
        identity = f"{run}-{args.operation}-{len(artifacts)}"
        artifacts.append(repo_artifact_record(ROOT, path, role, identity, check_id=check, run_id=run))
        return identity
    inputs = {"benchmark": artifact(repo_writable_path(args.binary), "benchmark"),
              "kernel": artifact(repo_writable_path(args.module), "kernel")}
    observations = {}
    counter = 0
    def execute(command, name, extra_env=None):
        path = directory / (name + ".log")
        _run(command, path, env=dict(os.environ, **(extra_env or {})))
        source_id = artifact(path, "bandwidth-log")
        text = path.read_text()
        executions = re.findall(r"^MF_REPO_EXECUTION (\{[^\n]+\})$", text, re.MULTILINE)
        if len(executions) != 1:
            raise ValueError("bandwidth command has no unique execution record")
        return text, json.loads(executions[0]), source_id
    def sample(value, execution, source_id, index, **identity):
        nonlocal counter
        counter += 1
        path = directory / f"sample-{counter}.json"
        record = {**value, **execution, **binding, **identity, "repo_sample_id": f"{run}-{args.operation}-{counter}"}
        record.update(repo_execution_artifact_id=source_id, repo_output_index=index)
        # Native latency describes the measured operation; process elapsed
        # includes initialization and remains separate diagnostic information.
        record["repo_process_elapsed_ns"] = execution["repo_elapsed_ns"]
        record["repo_elapsed_ns"] = value["repo_elapsed_ns"]
        _json(path, record)
        return artifact(path, "sample-log")
    try:
        with _gpu_lock():
            if args.operation == "oracle":
                text, execution, source_id = execute([args.binary, args.module, "oracle"], "oracle")
                rows = [json.loads(line)["repo_read_oracle"] for line in text.splitlines() if line.startswith('{"repo_read_oracle":')]
                if len(rows) != 1:
                    raise ValueError("native oracle did not produce a complete result")
                observations["read-oracle"] = [dict(row, repo_execution_artifact_id=source_id) for row in rows[0]]
            elif args.operation == "matrix":
                rows = []
                cases = [("cpu", "host", "read", size) for size in policy["repo_cpu_read_sizes"]]
                cases += [("gpu", pool, operation, size) for pool in ("shared-host", "coarse")
                          for operation in ("read", "write", "copy", "triad") for size in policy["repo_gpu_buffer_sizes"]]
                for index, (device, pool, operation, size) in enumerate(cases):
                    case_id = f"{device}:{pool}:{operation}:{size}"
                    command = [args.binary, args.module, "sample", device, pool, operation, str(size),
                               str(policy["repo_min_bandwidth_samples"]), "24"]
                    text, execution, source_id = execute(command, f"case-{index}")
                    values = [json.loads(line) for line in text.splitlines() if line.startswith('{"repo_elapsed_ns":')]
                    if len(values) != policy["repo_min_bandwidth_samples"] or any(v["repo_actual"] != v["repo_reference"] or v["repo_actual_pool"] != pool for v in values):
                        raise ValueError("native matrix omitted samples, failed correctness or changed placement")
                    factor = {"read": 1, "write": 1, "copy": 2, "triad": 3}[operation]
                    rows.append({"repo_device": device, "repo_pool": pool, "repo_actual_pool": pool,
                        "repo_operation": operation, "repo_buffer_bytes": size, "repo_repeat_count": 1,
                        "repo_resident_bytes": size * factor, "repo_transferred_bytes": size * factor,
                        "repo_workgroups": 24, "repo_workgroup_size": 256, "repo_metric": "logical-bandwidth",
                        "repo_actual": values[0]["repo_actual"], "repo_reference": values[0]["repo_reference"],
                        "repo_samples": [sample(v, execution, source_id, i, repo_case_id=case_id, repo_round_id=i, repo_order=0) for i, v in enumerate(values)]})
                observations["memory-matrix"] = rows
            else:
                saved_path = ROOT / "agent/agent_tmp/serving-baseline/repo-baseline.json"
                saved = json.loads(saved_path.read_text())
                if saved.get("repo_format") != 2 or saved.get("repo_weights_mode") != "w4":
                    raise ValueError("selection requires the inherited fixed W4 baseline")
                capsule = repo_writable_path(ROOT / saved["repo_directory"])
                client = capsule / "client/llama-cli"
                tokens = repo_writable_path(ROOT / saved["repo_tokens_path"])
                module = repo_writable_path(os.environ["METAFLUX_GGML_BACKEND_PATH"])
                driver = repo_writable_path(os.environ["METAFLUX_SELECTION_BINARY"])
                model = repo_writable_path(os.environ.get("METAFLUX_MODEL_PATH", str(ROOT / "benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")))
                match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", model.name)
                models = [model] if not match else [model.with_name(f"{model.name[:match.start()]}-{i:05d}-of-{int(match[2]):05d}.gguf") for i in range(1, int(match[2]) + 1)]
                frozen = {"repo_client_digest": repo_file_digest(client), "repo_tokens_digest": repo_file_digest(tokens),
                          "repo_model_digests": [repo_file_digest(path) for path in models]}
                if any(saved["repo_input_identity"].get(key) != value for key, value in frozen.items()):
                    raise ValueError("selection differs from fixed client/model/token inputs")
                bound = {"repo_client": artifact(client, "client"), "repo_backend": artifact(module, "backend"),
                         "repo_driver": artifact(driver, "selection-driver"), "repo_tokens": artifact(tokens, "tokens"),
                         "repo_models": [artifact(path, "model") for path in models],
                         "repo_client_libraries": [artifact(path, "client-library") for path in sorted(client.parent.iterdir()) if path.is_file() and path != client],
                         "repo_baseline_manifest": artifact(capsule / "repo-baseline.json", "baseline-manifest")}
                observations["configuration-inputs"] = bound
                selections = []
                for workload in policy["repo_required_selection_workloads"]:
                    configurations = {f"ubatch-{size}": [str(driver), str(models[0]), str(tokens), workload, str(size),
                        str(policy["repo_selection_decode_tokens"]), f"ubatch-{size}"] for size in policy["repo_selection_microbatches"]}
                    result = {"repo_workload_id": workload, "repo_search": {}, "repo_confirmation": {}}
                    medians = {}
                    for phase in ("search", "confirmation"):
                        timings = {name: [] for name in configurations}
                        logs = {name: [] for name in configurations}
                        for round_id in range(policy["repo_" + phase + "_samples"]):
                            for order, name in enumerate(repo_configuration_order(configurations, round_id)):
                                command = configurations[name]
                                if not isinstance(command, list) or not command or not all(isinstance(arg, str) and arg for arg in command):
                                    raise ValueError("client configuration has no explicit command")
                                text, execution, source_id = execute(command, f"{workload}-{phase}-{round_id}-{order}",
                                    {"METAFLUX_REPO_CONFIGURATION_ID": name, "METAFLUX_REPO_WORKLOAD_ID": workload,
                                     "METAFLUX_REPO_SAMPLE_PHASE": phase, "MF_REPO_ROUND_ID": str(round_id), "MF_REPO_ORDER": str(order),
                                     "GGML_BACKEND_PATH": str(module), "METAFLUX_CLIENT_DIR": str(client.parent),
                                     "LD_LIBRARY_PATH": os.pathsep.join(filter(None, (str(client.parent), os.environ.get("LD_LIBRARY_PATH")))),
                                     "MF_METAFLUX_WEIGHTS": "w4", "MF_METAFLUX_ASYNC": "0",
                                     "MF_REPO_MEMORY_TIMING": "1", "MF_REPO_ROUTE_TRACE": "1"})
                                matches = re.findall(r"^MF_REPO_SELECTION (\{[^\n]+\})$", text, re.MULTILINE)
                                if len(matches) != 1:
                                    raise ValueError("actual client command must emit unique transfer/completion timings")
                                value = json.loads(matches[0])
                                if value.get("repo_configuration_id") != name or value.get("repo_workload_id") != workload:
                                    raise ValueError("client command measured another workload/configuration")
                                logs[name].append(sample(value, execution, source_id, 0, repo_configuration_id=name, repo_workload_id=workload,
                                    repo_phase=phase, repo_round_id=round_id, repo_order=order))
                                timings[name].append(value["repo_elapsed_ns"])
                        result["repo_" + phase] = logs
                        if phase == "search":
                            medians = {name: statistics.median(values) for name, values in timings.items()}
                            result["repo_selected_id"] = min(sorted(medians), key=medians.get)
                    selections.append(result)
                observations["configuration-selection"] = selections
    finally:
        # A failed producer still exposes raw diagnostics; checkctl records
        # them without converting a partial result into accepted measurements.
        known = {a["repo_path"] for a in artifacts}
        for path in sorted(directory.glob("*.log")):
            if str(path.relative_to(ROOT)) not in known:
                artifact(path, "bandwidth-log")
        raw = directory / "measurements.json"
        _json(raw, {**binding, "repo_inputs": inputs, "repo_observations": observations})
        raw_id = artifact(raw, "raw-result")
        print(json.dumps({"repo_artifacts": artifacts, "repo_measurements": [{**binding, "repo_raw_artifact_id": raw_id}]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("oracle", "matrix", "selection"))
    parser.add_argument("--binary", required=True)
    parser.add_argument("--module", required=True)
    args = parser.parse_args()
    try:
        if not os.environ.get("IN_NIX_SHELL"):
            raise ValueError("bandwidth acceptance requires its Nix shell")
        collect(args)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"bandwidth acceptance failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

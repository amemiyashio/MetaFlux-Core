"""Validate project measurements from digest-bound raw artifacts.

This is the shared acceptance implementation for checks, challenge and dependency
consumption. Status flags are assertions, never measurement inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import random
import statistics
from typing import Any, Mapping, Sequence

from .repo_policy import load_repo_acceptance_policy
from .repo_route import repo_summarize_route


class RepoMeasurementError(ValueError):
    """A raw result is absent, stale, inconsistent or outside its budget."""


def repo_file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_policy_digest(policy: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def repo_command_digest(command: Sequence[str]) -> str:
    _require(isinstance(command, list) and bool(command) and all(isinstance(arg, str) and bool(arg) for arg in command),
             "repo_command must be a non-empty list of strings")
    return hashlib.sha256(json.dumps(list(command), separators=(",", ":")).encode("utf-8")).hexdigest()


def repo_artifact_record(root: Path, path: Path, role: str, artifact_id: str, *, check_id: str, run_id: str) -> dict:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise RepoMeasurementError(f"artifact escapes checked workspace or is missing: {path}")
    return {"repo_id": artifact_id, "repo_role": role, "repo_path": str(resolved.relative_to(root.resolve())),
            "repo_digest": repo_file_digest(resolved), "repo_size": resolved.stat().st_size,
            "repo_check_id": check_id, "repo_run_id": run_id}


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RepoMeasurementError(f"{label}: expected a finite number")
    if positive and value <= 0:
        raise RepoMeasurementError(f"{label}: expected a positive number")
    return float(value)


def _integer(value: Any, label: str, *, positive: bool = False, non_negative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or type(value) is not int:
        raise RepoMeasurementError(f"{label}: expected an integer")
    if positive and value <= 0:
        raise RepoMeasurementError(f"{label}: expected a positive integer")
    if non_negative and value < 0:
        raise RepoMeasurementError(f"{label}: expected a non-negative integer")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RepoMeasurementError(message)


def _validate_gpu_health(execution):
    health = execution.get("repo_gpu_health")
    _require(isinstance(health, dict), "driver reset and KFD teardown observations are missing")
    _require(isinstance(health.get("repo_device"), str)
             and re.fullmatch(r"/dev/dri/renderD[0-9]+", health["repo_device"]) is not None
             and type(health.get("repo_device_number")) is int and health["repo_device_number"] > 0
             and type(health.get("repo_context_id")) is int and health["repo_context_id"] >= 0,
             "GPU health observation has no kernel device/context identity")
    for key in ("repo_reset_flags_before", "repo_reset_flags_after"):
        _require(type(health.get(key)) is int and health[key] == 0, "driver observed a GPU reset or device error")
    pids = health.get("repo_observed_pids")
    group = health.get("repo_process_group")
    _require(type(group) is int and group > 0 and isinstance(pids, list) and group in pids
             and all(type(pid) is int and pid > 0 for pid in pids), "GPU process ownership is unverified")
    _require(health.get("repo_pid_scope") == "procfs" and health.get("repo_kfd_pid_scope") == "kernel-sysfs",
             "GPU teardown mixes process and kernel PID namespaces")
    for field in ("repo_kfd_pids_before", "repo_observed_kfd_pids"):
        _require(isinstance(health.get(field), list) and all(type(pid) is int and pid > 0 for pid in health[field]),
                 "kernel KFD process snapshot is missing")
    _require(not set(health["repo_kfd_pids_before"]) & set(health["repo_observed_kfd_pids"]),
             "KFD observation includes an existing unrelated context")
    _require(health.get("repo_remaining_pids") == [] and health.get("repo_kfd_remaining_pids") == []
             and health.get("repo_unexpected_children") is False, "GPU process/KFD teardown did not complete cleanly")


REPO_BOOTSTRAP_SEED = 1729
REPO_BOOTSTRAP_RESAMPLES = 10000


def _percentile(values: Sequence[float], fraction: float) -> float:
    _require(bool(values), "cannot calculate percentile of empty values")
    sorted_vals = sorted(values)
    position = (len(sorted_vals) - 1) * fraction
    lower = int(position)
    weight = position - lower
    return sorted_vals[lower] * (1.0 - weight) + sorted_vals[min(lower + 1, len(sorted_vals) - 1)] * weight


def _interval(rows, statistic):
    """Resample complete paired rounds; never independently shuffle backends."""
    generator = random.Random(REPO_BOOTSTRAP_SEED)
    count = len(rows)
    values = sorted(statistic([rows[generator.randrange(count)] for _ in range(count)])
                    for _ in range(REPO_BOOTSTRAP_RESAMPLES))
    return {"repo_lower": _percentile(values, 0.025), "repo_upper": _percentile(values, 0.975),
            "repo_confidence": 0.95, "repo_resamples": REPO_BOOTSTRAP_RESAMPLES,
            "repo_seed": REPO_BOOTSTRAP_SEED}


def _accept_ratio(ratio, interval, minimum, label):
    _require(ratio >= minimum, f"{label}: ratio {ratio:.9g} is below policy minimum {minimum:g}")
    _require(interval["repo_lower"] >= minimum,
             f"{label}: measurement evidence is insufficient; 95% interval "
             f"[{interval['repo_lower']:.9g}, {interval['repo_upper']:.9g}] crosses policy minimum {minimum:g}; "
             "repeat the complete run with a new run ID and preserve these samples")


def repo_configuration_order(configurations, round_id):
    """A reproducible complete-round order for the product sampler and checker."""
    order = sorted(configurations)
    random.Random(REPO_BOOTSTRAP_SEED + round_id).shuffle(order)
    return order


def repo_serving_workload(command):
    """Keep every option fixed; client/model identities are bound by digest."""
    _require(isinstance(command, list) and bool(command) and all(isinstance(arg, str) and arg for arg in command),
             "serving workload command is missing")
    _require(command.count("-m") == 1 and command.index("-m") + 1 < len(command), "serving workload model option is missing")
    workload = list(command)
    workload[0] = "<client>"
    workload[workload.index("-m") + 1] = "<model>"
    return workload


def _bandwidth_execution(artifact_id, paths, records, binding, *, gpu=True):
    _require(artifact_id in paths and records[artifact_id].get("repo_role") == "bandwidth-log",
             "bandwidth original execution log is missing")
    _require(records[artifact_id].get("repo_run_id") == binding["repo_run_id"], "stale bandwidth execution artifact")
    lines = paths[artifact_id].read_text(errors="replace").splitlines()
    executions = [json.loads(line[len("MF_REPO_EXECUTION "):]) for line in lines if line.startswith("MF_REPO_EXECUTION ")]
    _require(len(executions) == 1, "bandwidth log has no unique execution diagnostics")
    execution = executions[0]
    _require(isinstance(execution, dict), "bandwidth execution diagnostics must be an object")
    for field in ("repo_run_id", "repo_head_revision", "repo_environment_digest", "repo_policy_digest"):
        _require(execution.get(field) == binding[field], f"stale bandwidth execution: {field}")
    _require(type(execution.get("repo_exit_code")) is int and execution["repo_exit_code"] == 0
             and execution.get("repo_timeout") is False and execution.get("repo_gpu_reset") is False,
             "bandwidth original execution failed, timed out or reset")
    _number(execution.get("repo_elapsed_ns"), "bandwidth process duration", positive=True)
    _require(type(execution.get("repo_started_ns")) is int and execution["repo_started_ns"] > 0,
             "bandwidth original execution has no monotonic start identity")
    if gpu:
        _validate_gpu_health(execution)
    return lines, execution


def _bandwidth_samples(ids, paths, records, binding, seen, policy, *, case_id=None,
                       configuration=None, workload=None, phase=None):
    minimum = policy["repo_min_bandwidth_samples"] if phase is None else policy["repo_" + phase + "_samples"]
    _require(isinstance(ids, list) and (len(ids) >= minimum if phase is None else len(ids) == minimum),
             f"bandwidth requires {minimum} complete fresh samples for {phase or 'matrix'}")
    samples = []
    for artifact_id in ids:
        _require(isinstance(artifact_id, str) and artifact_id in paths,
                 "bandwidth sample log is missing")
        _require(records[artifact_id].get("repo_role") == "sample-log", "bandwidth sample has the wrong artifact role")
        sample = json.loads(paths[artifact_id].read_text())
        _require(isinstance(sample, dict), "bandwidth sample must be an object")
        for field in ("repo_run_id", "repo_head_revision", "repo_environment_digest", "repo_policy_digest"):
            _require(sample.get(field) == binding[field], f"stale bandwidth sample: {field}")
        _require(records[artifact_id].get("repo_run_id") == binding["repo_run_id"], "stale bandwidth sample artifact")
        sample_id = sample.get("repo_sample_id")
        _require(isinstance(sample_id, str) and bool(sample_id) and ("sample", sample_id) not in seen
                 and ("artifact", artifact_id) not in seen,
                 "bandwidth sample was reused or has no identity")
        seen.update((("sample", sample_id), ("artifact", artifact_id)))
        _require(sample.get("repo_exit_code") == 0 and not isinstance(sample.get("repo_exit_code"), bool)
                 and sample.get("repo_timeout") is False and sample.get("repo_gpu_reset") is False,
                 "bandwidth attempt failed, timed out, reset or lacks diagnostics")
        if phase is not None or not case_id.startswith("cpu:"):
            _validate_gpu_health(sample)
        duration = _number(sample.get("repo_elapsed_ns"), "bandwidth latency", positive=True)
        _require(isinstance(sample.get("repo_command"), list) and bool(sample["repo_command"])
                 and all(isinstance(arg, str) and arg for arg in sample["repo_command"]), "sample command is missing")
        if case_id is not None:
            _require(sample.get("repo_case_id") == case_id, "bandwidth sample belongs to another matrix case")
        if configuration is not None:
            _require(sample.get("repo_configuration_id") == configuration and sample.get("repo_workload_id") == workload,
                     "bandwidth sample belongs to another workload/configuration")
            _require(sample.get("repo_phase") == phase, "bandwidth sample belongs to another sampling phase")
            transfer = _number(sample.get("repo_transfer_ns"), "transfer latency")
            dispatch = _number(sample.get("repo_submit_to_fence_ns"), "submit-to-fence latency", positive=True)
            _require(transfer >= 0 and duration >= transfer + dispatch,
                     "selection timing excludes transfer or completion cost")
        source_id = sample.get("repo_execution_artifact_id")
        lines, execution = _bandwidth_execution(source_id, paths, records, binding,
                                               gpu=phase is not None or not case_id.startswith("cpu:"))
        index = sample.get("repo_output_index")
        _require(type(index) is int and index >= 0 and ("output", (source_id, index)) not in seen,
                 "bandwidth original output was reused or has no index")
        seen.add(("output", (source_id, index)))
        prefix = "MF_REPO_SELECTION " if phase is not None else ""
        values = [json.loads(line[len(prefix):]) for line in lines
                  if line.startswith(prefix if prefix else '{"repo_elapsed_ns":')]
        _require(index < len(values), "bandwidth original sample output is missing")
        value = values[index]
        _require(isinstance(value, dict), "bandwidth original sample must be an object")
        for field, expected in execution.items():
            if field in {"repo_round_id", "repo_order"}:
                continue  # One native process emits multiple ordered matrix samples.
            target = "repo_process_elapsed_ns" if field == "repo_elapsed_ns" else field
            _require(sample.get(target) == expected, f"bandwidth sample contradicts original execution: {field}")
        for field, expected in value.items():
            _require(sample.get(field) == expected, f"bandwidth sample contradicts original output: {field}")
        if sample.get("repo_contention_omitted") is True or value.get("repo_contention_omitted") is True:
            raise RepoMeasurementError("CPU/GPU contention observation is omitted")
        if sample.get("repo_cache_attribution") is not None or sample.get("repo_cache_hit") is not None or value.get("repo_cache_hit") is not None:
            _require_counter_support(records, paths, binding,
                                     device=case_id.split(":")[0] if case_id else None,
                                     workload=sample.get("repo_workload_id"), phase=sample.get("repo_phase"),
                                     attribution=sample.get("repo_cache_attribution"), hit=sample.get("repo_cache_hit"))
        if case_id is not None:
            _require(sample.get("repo_actual") == sample.get("repo_reference")
                     and isinstance(sample.get("repo_actual"), list) and bool(sample["repo_actual"]),
                     "bandwidth sample output differs from reference")
            _require(sample.get("repo_actual_pool") == case_id.split(":")[1], "bandwidth sample placement silently fell back")
        else:
            _require(len(values) == 1, "selection execution must contain exactly one timing")
            _require(execution.get("repo_phase") == phase and execution.get("repo_round_id") == str(sample["repo_round_id"])
                     and execution.get("repo_order") == str(sample["repo_order"]),
                     "configuration original phase/round/order differs from complete ordered samples")
        samples.append(sample)
    return samples


def _selection_rounds(samples, phase):
    count = len(next(iter(samples.values())))
    for round_id in range(count):
        order = repo_configuration_order(samples, round_id)
        for configuration, rows in samples.items():
            row = rows[round_id]
            _require(type(row.get("repo_round_id")) is int and row["repo_round_id"] == round_id
                     and type(row.get("repo_order")) is int and row["repo_order"] == order.index(configuration),
                     f"{phase} samples lack complete ordered configuration rounds")
    return [[samples[configuration][round_id]["repo_elapsed_ns"] for configuration in sorted(samples)]
            for round_id in range(count)]


# Attribution classes mapped to the counter names that can currently support
# them. No collection tool emits parseable hardware counters yet, so every
# class stays unsupported and logical-bandwidth remains the only accepted
# metric. Extend a set only together with a real collector and its
# recomputation, never to reward the mere presence of a counter file.
REPO_COUNTER_SUPPORTED_ATTRIBUTIONS: dict[str, frozenset[str]] = {}


def _counter_claim_class(*, metric=None, attribution=None, hit=None, exclusive=None) -> str:
    if metric in {"physical-dram", "exclusive-cache", "cache-hit"}:
        return metric
    if exclusive is not None:
        return "exclusive-cache"
    if hit is not None:
        return "cache-hit"
    if isinstance(attribution, str) and "dram" in attribution.lower():
        return "physical-dram"
    return "cache-attribution"


def _require_counter_support(records, paths, binding, *, device=None, workload=None, phase=None,
                             metric=None, attribution=None, hit=None, exclusive=None) -> None:
    """A cache/DRAM attribution demands real, parseable, run-bound counters."""
    counter_records = [record for record in records.values() if record.get("repo_role") in {"hardware-counter", "counter-log"}]
    if not counter_records:
        raise RepoMeasurementError("cache attribution claimed without hardware counter artifacts")
    claim_class = _counter_claim_class(metric=metric, attribution=attribution, hit=hit, exclusive=exclusive)
    matched = False
    for record in counter_records:
        artifact_id = record.get("repo_id")
        try:
            document = json.loads(paths[artifact_id].read_text())
        except (OSError, ValueError) as error:
            raise RepoMeasurementError(f"hardware counter artifact is not parseable counter data: {artifact_id}") from error
        _require(isinstance(document, dict), f"hardware counter artifact must be an object: {artifact_id}")
        _require(record.get("repo_run_id") == binding["repo_run_id"], f"stale hardware counter artifact: {artifact_id}")
        for field in ("repo_run_id", "repo_head_revision", "repo_environment_digest", "repo_policy_digest"):
            _require(document.get(field) == binding[field], f"stale hardware counter artifact {artifact_id}: {field}")
        counter_device = document.get("repo_device")
        _require(isinstance(counter_device, str) and bool(counter_device),
                 f"hardware counter artifact lacks a device binding: {artifact_id}")
        _require(isinstance(document.get("repo_source"), str) and bool(document["repo_source"]),
                 f"hardware counter artifact lacks a collection source: {artifact_id}")
        _require(isinstance(document.get("repo_workload_id"), str) and bool(document["repo_workload_id"]),
                 f"hardware counter artifact lacks a workload binding: {artifact_id}")
        _require(isinstance(document.get("repo_phase"), str) and bool(document["repo_phase"]),
                 f"hardware counter artifact lacks a phase binding: {artifact_id}")
        counters = document.get("repo_counters")
        _require(isinstance(counters, dict) and bool(counters),
                 f"hardware counter artifact carries no counters: {artifact_id}")
        for name, value in counters.items():
            _require(isinstance(name, str) and bool(name), f"hardware counter artifact has an unnamed counter: {artifact_id}")
            _require(_number(value, f"hardware counter {name}") >= 0, f"hardware counter {name} is negative: {artifact_id}")
        if device == "gpu":
            _require(re.fullmatch(r"/dev/dri/renderD[0-9]+", counter_device) is not None,
                     f"hardware counter artifact {artifact_id} does not cover the claimed GPU device")
        elif device == "cpu":
            _require(counter_device == "cpu", f"hardware counter artifact {artifact_id} does not cover the claimed CPU device")
        if workload is not None:
            _require(document["repo_workload_id"] == workload, f"hardware counter artifact {artifact_id} covers another workload")
        if phase is not None:
            _require(document["repo_phase"] == phase, f"hardware counter artifact {artifact_id} covers another phase")
        required = REPO_COUNTER_SUPPORTED_ATTRIBUTIONS.get(claim_class, frozenset())
        if required and required <= counters.keys():
            matched = True
    required = REPO_COUNTER_SUPPORTED_ATTRIBUTIONS.get(claim_class, frozenset())
    if required:
        _require(matched, f"{claim_class} attribution is not supported by the collected hardware counters")
    else:
        raise RepoMeasurementError(
            f"{claim_class} attribution has no supported hardware counter basis; "
            "keep the logical-bandwidth scope with verifiable working set and cold/warm preparation")


def _compute_execution(artifact_id, paths, records, binding, policy, *, gpu=True):
    """Read one original compute execution bound to this run and its inputs."""
    _require(isinstance(artifact_id, str) and artifact_id in paths and records[artifact_id].get("repo_role") == "compute-log",
             "compute original execution log is missing")
    _require(records[artifact_id].get("repo_run_id") == binding["repo_run_id"], "stale compute execution artifact")
    lines = paths[artifact_id].read_text(errors="replace").splitlines()
    executions = [json.loads(line[len("MF_REPO_EXECUTION "):]) for line in lines if line.startswith("MF_REPO_EXECUTION ")]
    _require(len(executions) == 1, "compute log has no unique execution diagnostics")
    execution = executions[0]
    _require(isinstance(execution, dict), "compute execution diagnostics must be an object")
    for field in ("repo_run_id", "repo_head_revision", "repo_environment_digest", "repo_policy_digest"):
        _require(execution.get(field) == binding[field], f"stale compute execution: {field}")
    _require(isinstance(execution.get("repo_workload"), str) and bool(execution["repo_workload"]),
             "compute original execution lacks a workload identity")
    _require(type(execution.get("repo_exit_code")) is int and execution["repo_exit_code"] == 0
             and execution.get("repo_timeout") is False and execution.get("repo_gpu_reset") is False,
             "compute original execution failed, timed out or reset")
    _number(execution.get("repo_elapsed_ns"), "compute process duration", positive=True)
    _require(type(execution.get("repo_started_ns")) is int and execution["repo_started_ns"] > 0,
             "compute original execution has no monotonic start identity")
    command = execution.get("repo_command")
    _require(isinstance(command, list) and bool(command) and all(isinstance(arg, str) and bool(arg) for arg in command),
             "compute original execution lacks a real command")
    _require_selection_invocation(command, execution, records, paths, policy)
    backend_records = [record for record in records.values() if record.get("repo_role") == "backend"]
    _require(len(backend_records) == 1, "compute execution backend identity is missing or ambiguous")
    _require(execution.get("repo_backend_digest") == backend_records[0]["repo_digest"],
             "compute execution backend digest contradicts the bound backend artifact")
    if gpu:
        _validate_gpu_health(execution)
    return lines, execution


def _compute_output_values(lines, artifact_id=None):
    """Recognize replay measurement rows by shape, not by field order or indentation."""
    values = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("MF_REPO_SELECTION "):
            continue  # Plain diagnostics and the execution record are not measurement rows.
        try:
            value = json.loads(stripped[len("MF_REPO_SELECTION "):])
        except ValueError as error:
            raise RepoMeasurementError(f"malformed compute measurement row in {artifact_id}") from error
        _require(isinstance(value, dict), f"compute measurement row must be an object: {artifact_id}")
        values.append(value)
    return values


def _require_selection_invocation(command, execution, records, paths, policy):
    """Bind the real fixed-token replay executor's exact invocation."""
    _require(len(command) == 7,
             "serving_selection requires exactly MODEL TOKENS WORKLOAD UBATCH DECODE_TOKENS CONFIGURATION")
    model_value, tokens_value, workload, ubatch, decode_tokens, configuration = command[1:]
    driver_paths = {path.resolve() for identity, path in paths.items()
                    if records[identity].get("repo_role") == "selection-driver"}
    _require(bool(driver_paths) and Path(command[0]).resolve() in driver_paths,
             "compute execution program is not the bound fixed-token replay executor")
    model_paths = {path.resolve() for identity, path in paths.items()
                   if records[identity].get("repo_role") == "model"}
    _require(bool(model_paths) and Path(model_value).resolve() in model_paths,
             "serving_selection MODEL input is not the bound model artifact")
    tokens_paths = {path.resolve() for identity, path in paths.items()
                    if records[identity].get("repo_role") == "tokens"}
    resolved_tokens = Path(tokens_value).resolve()
    _require(bool(tokens_paths) and resolved_tokens in tokens_paths,
             "serving_selection TOKENS input is not the bound token-sequence artifact")
    _require(workload == execution.get("repo_workload"),
             "serving_selection WORKLOAD parameter contradicts the measured workload")
    _require(re.fullmatch(r"[0-9]+", ubatch) is not None and int(ubatch) in policy["repo_selection_microbatches"],
             "serving_selection UBATCH parameter is outside the bounded microbatch sweep")
    _require(re.fullmatch(r"[0-9]+", decode_tokens) is not None
             and int(decode_tokens) == policy["repo_selection_decode_tokens"],
             "serving_selection DECODE_TOKENS parameter differs from the fixed workload")
    _require(configuration == "ubatch-" + ubatch,
             "serving_selection CONFIGURATION parameter contradicts its microbatch")
    # The replay reads whitespace-separated token IDs and consumes a fixed range:
    # prefill decodes tokens[0:512]; decode warms 128 then replays [128:128+256).
    try:
        token_ids = [int(item) for item in resolved_tokens.read_text(errors="replace").split()]
    except ValueError as error:
        raise RepoMeasurementError("bound token-sequence file is not token-ID formatted") from error
    _require(len(token_ids) >= 512, "bound token-sequence file cannot supply the replay's 512-token gate")
    consumed = 512 if workload == "client-prefill" else 128 + int(decode_tokens)
    _require(len(token_ids) >= consumed,
             "bound token-sequence file cannot supply the consumed replay range")


def _require_row_invocation(value, command, label):
    """A replay measurement row must agree with the invocation that produced it."""
    _require(value.get("repo_workload_id") == command[3], f"{label} workload differs from its invocation")
    _require(value.get("repo_microbatch") is not None and str(value["repo_microbatch"]) == command[4],
             f"{label} microbatch differs from its invocation")
    _require(value.get("repo_configuration_id") == command[6],
             f"{label} configuration differs from its invocation")
    _require(value.get("repo_timing_scope") == "metaflux-buffer-copy-and-synchronous-queue",
             f"{label} lacks the replay timing scope")


def _require_selection_timing(value, label):
    """Raw ns components: elapsed > 0, transfer >= 0, fence > 0, elapsed covers both."""
    elapsed = _number(value.get("repo_elapsed_ns"), f"{label} elapsed ns", positive=True)
    transfer = _number(value.get("repo_transfer_ns"), f"{label} transfer ns")
    _require(transfer >= 0, f"{label} transfer ns must be non-negative")
    fence = _number(value.get("repo_submit_to_fence_ns"), f"{label} submit-to-fence ns", positive=True)
    _require(elapsed >= transfer + fence,
             f"{label} elapsed ns is below its transfer and submit-to-fence components")


def _validate_contention(contention, records, paths, binding, policy):
    """Recompute the CPU/GPU contention impact from bound original executions."""
    _require(isinstance(contention, dict) and bool(contention),
             "CPU/GPU contention observation is empty or not an object")
    solo_id, concurrent_id = contention.get("repo_solo_execution"), contention.get("repo_concurrent_execution")
    _require(isinstance(solo_id, str) and bool(solo_id) and isinstance(concurrent_id, str) and bool(concurrent_id),
             "contention observation lacks solo/concurrent original executions")
    _require(solo_id != concurrent_id, "contention observation reuses one execution for both sides")

    def side(artifact_id, label):
        lines, execution = _compute_execution(artifact_id, paths, records, binding, policy)
        values = _compute_output_values(lines, artifact_id)
        _require(bool(values), f"{label} contention execution lacks an original output")
        value = values[0]
        tokens = _integer(value.get("repo_workload_tokens"), f"{label} contention tokens", positive=True)
        latency = _number(value.get("repo_elapsed_ns"), f"{label} contention latency", positive=True)
        _require(value.get("repo_workload_id") == execution["repo_workload"],
                 f"{label} contention row workload differs from its execution")
        _require_row_invocation(value, execution["repo_command"], label)
        _require_selection_timing(value, label)
        _require(latency <= execution["repo_elapsed_ns"],
                 f"{label} contention latency exceeds its original execution window")
        return execution, tokens, latency, len(values)

    solo, solo_tokens, solo_latency, solo_rows = side(solo_id, "solo")
    concurrent, concurrent_tokens, concurrent_latency, concurrent_rows = side(concurrent_id, "concurrent")
    for field in ("repo_command", "repo_workload", "repo_phase"):
        _require(solo.get(field) == concurrent.get(field) and isinstance(solo.get(field), (str, list)) and bool(solo.get(field)),
                 f"solo and concurrent contention executions are not comparable: {field}")
    declared_workloads = set(policy.get("repo_required_selection_workloads", ()))
    _require(solo.get("repo_workload") in declared_workloads,
             "contention observation runs outside the contract's declared workloads")
    solo_concurrency = _integer(solo.get("repo_concurrency"), "solo contention concurrency", positive=True)
    concurrent_concurrency = _integer(concurrent.get("repo_concurrency"), "concurrent contention concurrency", positive=True)
    _require(solo_concurrency == 1, "solo contention execution is not an isolated run")
    _require(concurrent_concurrency >= 2, "concurrent contention execution has no competing workload")
    _require(solo_tokens == concurrent_tokens, "solo and concurrent contention work differs in size")
    fixed_scale = policy["repo_selection_prefill_tokens"] if solo.get("repo_workload") == "client-prefill" else policy["repo_selection_decode_tokens"]
    _require(solo_tokens == fixed_scale, "contention work differs from the fixed workload scale")
    recomputed = concurrent_latency / solo_latency
    declared = contention.get("repo_impact")
    _require(declared is not None, "contention observation lacks a declared impact")
    _require(math.isclose(_number(declared, "contention impact"), recomputed, rel_tol=1e-4),
             "declared contention impact contradicts the original executions")
    return solo_id, concurrent_id, {solo_id: solo_rows, concurrent_id: concurrent_rows}


def _validate_configuration_selection(kinds, policy, records, paths, binding, seen):
    """The one complete configuration-selection acceptance shared by every check."""
    selections = kinds.get("configuration-selection")
    _require(isinstance(selections, list) and bool(selections), "configuration selection must be a non-empty array")
    inputs = kinds.get("configuration-inputs")
    _require(isinstance(inputs, dict) and bool(inputs), "configuration inputs must be a non-empty object")

    def bound(field, role):
        identity = inputs.get(field)
        _require(identity in paths and records[identity].get("repo_role") == role,
                 "configuration input artifact missing: " + role)
        _require(records[identity].get("repo_run_id") == binding["repo_run_id"], "stale configuration input: " + role)
        return identity

    client_id, backend_id, driver_id, tokens_id, manifest_id = [bound(field, role) for field, role in
        (("repo_client", "client"), ("repo_backend", "backend"), ("repo_driver", "selection-driver"),
         ("repo_tokens", "tokens"), ("repo_baseline_manifest", "baseline-manifest"))]
    model_ids, library_ids = inputs.get("repo_models"), inputs.get("repo_client_libraries")
    _require(isinstance(model_ids, list) and bool(model_ids) and len(model_ids) == len(set(model_ids)), "configuration model shards missing or duplicated")
    _require(isinstance(library_ids, list) and bool(library_ids) and len(library_ids) == len(set(library_ids)), "configuration fixed client libraries missing or duplicated")
    for identity in model_ids + library_ids:
        _require(identity in paths and records[identity].get("repo_role") == ("model" if identity in model_ids else "client-library")
                 and records[identity].get("repo_run_id") == binding["repo_run_id"], "configuration input role or run differs")
    manifest = json.loads(paths[manifest_id].read_text())
    _require(isinstance(manifest, dict), "configuration baseline manifest must be an object")
    _require(manifest.get("repo_format") == 2 and manifest.get("repo_weights_mode") == "w4", "configuration baseline is not fixed W4")
    frozen = manifest.get("repo_input_identity", {})
    _require(frozen.get("repo_client_digest") == records[client_id]["repo_digest"]
             and frozen.get("repo_tokens_digest") == records[tokens_id]["repo_digest"]
             and frozen.get("repo_model_digests") == [records[identity]["repo_digest"] for identity in model_ids],
             "configuration client/model/token identity differs from the fixed baseline")
    _require(manifest.get("repo_client_files") == {paths[identity].name: records[identity]["repo_digest"] for identity in [client_id] + library_ids},
             "configuration client package differs from fixed baseline")
    ratios = {}
    intervals = {}
    winners = {}
    for row in selections:
        _require(isinstance(row, dict), "configuration selection must be an object")
        workload = row.get("repo_workload_id")
        _require(isinstance(workload, str) and bool(workload) and workload not in ratios, "duplicate or missing selection workload")
        search, confirmation = row.get("repo_search"), row.get("repo_confirmation")
        _require(isinstance(search, dict) and isinstance(confirmation, dict) and len(search) >= 2
                 and set(search) == set(confirmation), "all valid search configurations require independent confirmation")
        _require(set(search) == {f"ubatch-{size}" for size in policy["repo_selection_microbatches"]},
                 "configuration search differs from the bounded client microbatch sweep")
        rates = {}
        discovery = {}
        search_samples, confirmation_samples = {}, {}
        for configuration in search:
            _require(isinstance(configuration, str) and bool(configuration), "configuration identity is missing")
            search_samples[configuration] = _bandwidth_samples(search[configuration], paths, records, binding, seen, policy,
                                                               configuration=configuration, workload=workload, phase="search")
            confirmation_samples[configuration] = _bandwidth_samples(confirmation[configuration], paths, records, binding, seen, policy,
                                                                     configuration=configuration, workload=workload, phase="confirmation")
            microbatch = int(configuration.split("-")[1])
            command = [str(paths[driver_id]), str(paths[model_ids[0]]), str(paths[tokens_id]), workload,
                       str(microbatch), str(policy["repo_selection_decode_tokens"]), configuration]
            tokens = policy["repo_selection_prefill_tokens"] if workload == "client-prefill" else policy["repo_selection_decode_tokens"]
            for sample in search_samples[configuration] + confirmation_samples[configuration]:
                _require(sample.get("repo_command") == command and sample.get("repo_weights_mode") == "w4"
                         and sample.get("repo_backend_digest") == records[backend_id]["repo_digest"],
                         "configuration command/backend or W4 mode differs")
                _require(sample.get("repo_microbatch") == microbatch and sample.get("repo_workload_tokens") == tokens
                         and sample.get("repo_timing_scope") == "metaflux-buffer-copy-and-synchronous-queue",
                         "configuration changed input work or lacks actual buffer/completion timings")
            discovery[configuration] = 1 / statistics.median(s["repo_elapsed_ns"] for s in search_samples[configuration])
            rates[configuration] = 1 / statistics.median(s["repo_elapsed_ns"] for s in confirmation_samples[configuration])
        for value in list(discovery.values()) + list(rates.values()):
            _number(value, "configuration bandwidth", positive=True)
        selected = row.get("repo_selected_id")
        _require(selected in rates, "selected configuration was not independently measured")
        _require(discovery[selected] == max(discovery.values()), "selected configuration was not the best discovery result")
        ratio = rates[selected] / max(rates.values())
        _selection_rounds(search_samples, "search")
        rounds = _selection_rounds(confirmation_samples, "confirmation")
        selected_index = sorted(confirmation_samples).index(selected)

        def statistic(resampled):
            medians = [statistics.median(row[i] for row in resampled) for i in range(len(rates))]
            return min(medians) / medians[selected_index]
        interval = _interval(rounds, statistic)
        _accept_ratio(ratio, interval, 1 - policy["repo_max_selection_gap"], f"configuration selection {workload}")
        intervals[workload] = interval
        ratios[workload], winners[workload] = ratio, selected
    _require(set(policy["repo_required_selection_workloads"]) <= ratios.keys(), "client prefill/decode confirmation is incomplete")
    return ratios, intervals, winners


def _validate_performance_baseline(root, perf, paths, records, policy, policy_root, head, environment):
    manifest_id = perf.get("repo_baseline_manifest")
    _require(manifest_id in paths and records[manifest_id].get("repo_role") == "baseline-manifest",
             "fixed W4 baseline manifest is missing")
    manifest = json.loads(paths[manifest_id].read_text())
    _require(manifest.get("repo_format") == 2 and manifest.get("repo_weights_mode") == "w4",
             "baseline is not the fixed W4 contract")
    source_head = manifest.get("repo_source_head")
    _require(isinstance(source_head, str) and re.fullmatch(r"[0-9a-f]{40}", source_head) is not None,
             "baseline source commit is missing")
    backend = records[perf["repo_baseline_backend"]]
    _require(backend["repo_digest"] == manifest.get("repo_backend_digest"), "baseline backend identity changed")
    _require(repo_serving_workload(perf.get("repo_argv")) == manifest.get("repo_workload"),
             "performance workload differs from the fixed W4 baseline")
    identity = manifest.get("repo_input_identity", {})
    references = [r for r in records.values() if r.get("repo_role") == "quality-reference"]
    _require(len(references) == 1 and references[0]["repo_digest"] == manifest.get("repo_reference_digest"),
             "fixed CPU quality reference changed")
    client_files = {Path(r["repo_path"]).name: r["repo_digest"] for r in records.values()
                    if r.get("repo_role") in {"client", "client-library"}}
    _require(client_files == manifest.get("repo_client_files") and bool(client_files), "baseline client package changed")
    for role in ("client", "corpus", "tokens"):
        matches = [r for r in records.values() if r.get("repo_role") == role]
        _require(len(matches) == 1 and matches[0]["repo_digest"] == identity.get("repo_" + role + "_digest"),
                 f"baseline input identity changed: {role}")
    _require([records[i]["repo_digest"] for i in perf["repo_model_artifacts"]] == identity.get("repo_model_digests"),
             "baseline model shards changed")
    if policy["repo_check_id"] == "serving-baseline":
        _require(source_head == head, "initial baseline commit differs from its checked tree")
        current = [r for r in records.values() if r.get("repo_role") == "backend"]
        _require(len(current) == 1 and current[0]["repo_digest"] == backend["repo_digest"],
                 "initial baseline must measure the same W4 backend on both sides")
    else:
        receipt_id = perf.get("repo_baseline_acceptance")
        _require(receipt_id in paths and records[receipt_id].get("repo_role") == "baseline-acceptance",
                 "baseline has no independently verified acceptance")
        receipt = json.loads(paths[receipt_id].read_text())
        _require(receipt.get("repo_source_head") == source_head, "baseline acceptance commit differs")
        baseline_policy = load_repo_acceptance_policy("serving-baseline", policy_root)
        _require(baseline_policy is not None and receipt.get("repo_policy_digest") == repo_policy_digest(baseline_policy),
                 "baseline acceptance uses an old contract")
        # Replay the accepted raw bundle through this same validator. The
        # baseline check itself has no receipt, so this recursion ends here.
        _require(any(r.get("repo_role") == "baseline-manifest" and r.get("repo_digest") == records[manifest_id]["repo_digest"]
                     for r in receipt.get("repo_artifacts", [])), "baseline acceptance manifest differs")
        repo_validate_measurements(root, "serving-baseline", receipt["repo_artifacts"], receipt["repo_measurements"],
                                   expected_head=source_head, expected_environment=environment,
                                   policy_root=policy_root, expected_run=receipt["repo_run_id"])


def _validate_bandwidth(kinds, policy, records, paths, binding):
    oracle = kinds["read-oracle"]
    _require(isinstance(oracle, list), "read oracle results must be an array")
    cases = set()
    for row in oracle:
        _require(isinstance(row, dict), "read oracle case must be an object")
        lines, _ = _bandwidth_execution(row.get("repo_execution_artifact_id"), paths, records, binding)
        outputs = [json.loads(line)["repo_read_oracle"] for line in lines if line.startswith('{"repo_read_oracle":')]
        _require(len(outputs) == 1 and {k: v for k, v in row.items() if k != "repo_execution_artifact_id"} in outputs[0],
                 "read oracle contradicts original execution output")
        case = row.get("repo_case")
        _require(isinstance(case, str) and case not in cases, "duplicate read oracle case")
        cases.add(case)
        actual, reference = row.get("repo_actual"), row.get("repo_reference")
        _require(isinstance(actual, list) and isinstance(reference, list) and bool(actual)
                 and len(actual) == len(reference), "read oracle lacks actual/reference output")
        _require(all(isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**64
                     for value in actual + reference), "read oracle output is not a finite integer fingerprint")
        _require((actual == reference) == (case == "legal"), f"read oracle missed injected fault or legal control: {case}")
    _require(set(policy["repo_required_oracle_cases"]) <= cases, "read oracle fault coverage is incomplete")
    oracle_sources = {row["repo_execution_artifact_id"] for row in oracle}
    _require(len(oracle_sources) == 1 and len(outputs[0]) == len(oracle), "oracle omits original fault results")
    matrix = kinds["memory-matrix"]
    _require(isinstance(matrix, list), "memory matrix must be an array")
    seen = set()
    medians = {}
    geometries = {}
    for row in matrix:
        _require(isinstance(row, dict), "memory matrix case must be an object")
        device, pool, operation = (row.get(key) for key in ("repo_device", "repo_pool", "repo_operation"))
        _require((device == "cpu" and pool == "host" and operation == "read") or
                 (device == "gpu" and pool in {"shared-host", "coarse"} and operation in {"read", "write", "copy", "triad"}),
                 "unknown memory matrix device/pool/operation")
        size, repeats = row.get("repo_buffer_bytes"), row.get("repo_repeat_count")
        _require(all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in (size, repeats)) and size < 2**64 and repeats < 2**32,
                 "memory matrix size/repeat count is invalid")
        actual, reference = row.get("repo_actual"), row.get("repo_reference")
        _require(isinstance(actual, list) and isinstance(reference, list) and bool(actual)
                 and len(actual) == len(reference), "memory matrix lacks actual/reference validation outputs")
        for value in actual + reference:
            _number(value, "memory validation output")
        _require(actual == reference, "memory matrix output differs from reference")
        _require(row.get("repo_actual_pool") == pool, "memory placement silently fell back")
        _require(row.get("repo_metric") == "logical-bandwidth", "unsupported physical DRAM or exclusive cache assertion")
        has_cache_claim = (
            row.get("repo_cache_attribution") is not None
            or row.get("repo_cache_hit") is not None
            or row.get("repo_exclusive_cache") is not None
        )
        if has_cache_claim:
            _require_counter_support(records, paths, binding, device=row.get("repo_device"),
                                     attribution=row.get("repo_cache_attribution"), hit=row.get("repo_cache_hit"),
                                     exclusive=row.get("repo_exclusive_cache"))

        if row.get("repo_contention_omitted") is True:
            raise RepoMeasurementError("CPU/GPU contention observation is omitted")
        if (device == "cpu" or pool == "shared-host") and policy.get("repo_require_contention", False):
            _require("repo_contention" in row, "CPU/GPU contention observation is omitted")

        if "repo_cpu_cache_locality" in row:
            _require(isinstance(row["repo_cpu_cache_locality"], str) and bool(row["repo_cpu_cache_locality"]), "invalid cpu cache locality")
        if "repo_gpu_cache_regime" in row:
            _require(isinstance(row["repo_gpu_cache_regime"], str) and bool(row["repo_gpu_cache_regime"]), "invalid gpu cache regime")
        if "repo_preparation" in row:
            _require(row["repo_preparation"] in {"cold", "warm"}, "preparation must be cold or warm")
        if "repo_working_set_bytes" in row:
            _integer(row["repo_working_set_bytes"], "working set bytes", positive=True)
        if "repo_thread_affinity" in row:
            _require(isinstance(row["repo_thread_affinity"], (str, dict, list)), "invalid thread affinity configuration")
        if "repo_phase_latency_ns" in row:
            _number(row["repo_phase_latency_ns"], "phase latency ns", positive=True)
        if "repo_power_thermal" in row:
            _require(isinstance(row["repo_power_thermal"], dict), "power/thermal reporting must be an object")
            if row["repo_power_thermal"].get("repo_available") is False:
                _require("repo_unavailable_reason" in row["repo_power_thermal"], "unavailable power/thermal state requires reason")

        factor = {"read": 1, "write": 1, "copy": 2, "triad": 3}[operation]
        _require(row.get("repo_resident_bytes") == size * factor, "multi-buffer residency is incorrect")
        transferred = size * factor * repeats
        _require(row.get("repo_transferred_bytes") == transferred, "logical byte count differs from workload")
        case_id = f"{device}:{pool}:{operation}:{size}"
        _require(case_id not in medians, "duplicate memory matrix case")
        if device == "gpu":
            geometry = tuple(row.get(key) for key in ("repo_workgroups", "repo_workgroup_size"))
            _require(all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in geometry),
                     "GPU geometry is missing or invalid")
            key = (operation, size)
            signature = (*geometry, repeats)
            _require(key not in geometries or geometries[key] == signature, "pool comparison changed geometry or repeats")
            geometries[key] = signature
        samples = _bandwidth_samples(row.get("repo_samples"), paths, records, binding, seen, policy, case_id=case_id)
        _require(all(sample["repo_actual"] == actual and sample["repo_reference"] == reference for sample in samples),
                 "memory matrix summary contradicts individual outputs")
        sources = {sample["repo_execution_artifact_id"] for sample in samples}
        _require(len(sources) == 1 and [s["repo_output_index"] for s in samples] == list(range(len(samples))),
                 "matrix samples omit or reorder original outputs")
        lines, execution = _bandwidth_execution(next(iter(sources)), paths, records, binding, gpu=device == "gpu")
        _require(sum(line.startswith('{"repo_elapsed_ns":') for line in lines) == len(samples),
                 "matrix samples omit original slow or failed outputs")
        command = execution.get("repo_command", [])
        _require(len(command) == 9 and command[2:] == ["sample", device, pool, operation, str(size), str(len(samples)), str(row["repo_workgroups"])],
                 "matrix command differs from recorded geometry/workload")
        duration = statistics.median(sample["repo_elapsed_ns"] for sample in samples)
        medians[case_id] = _number(transferred / duration, "logical bandwidth", positive=True)  # bytes/ns is decimal GB/s
    required = {f"cpu:host:read:{size}" for size in policy["repo_cpu_read_sizes"]}
    required.update(f"gpu:{pool}:{operation}:{size}" for pool in ("shared-host", "coarse")
                    for operation in ("read", "write", "copy", "triad") for size in policy["repo_gpu_buffer_sizes"])
    _require(required <= medians.keys(), "CPU/GPU memory matrix coverage is incomplete")
    ratios, intervals, winners = _validate_configuration_selection(kinds, policy, records, paths, binding, seen)
    all_logs = {artifact_id for artifact_id, record in records.items() if record.get("repo_role") == "sample-log"}
    _require(all_logs == {identity for kind, identity in seen if kind == "artifact"},
             "sample logs were omitted from acceptance; retries or slow/failing runs must remain visible")
    used_logs = {identity[0] for kind, identity in seen if kind == "output"}
    used_logs.update(row["repo_execution_artifact_id"] for row in oracle)
    _require(used_logs == {identity for identity, record in records.items() if record.get("repo_role") == "bandwidth-log"},
             "original bandwidth logs were omitted from acceptance")
    benchmark_paths = {path for identity, path in paths.items() if records[identity].get("repo_role") == "benchmark"}
    kernel_paths = {path for identity, path in paths.items() if records[identity].get("repo_role") == "kernel"}
    execution_ids = set()
    for identity in sorted(used_logs):
        _, execution = _bandwidth_execution(identity, paths, records, binding, gpu=False)
        execution_id = (execution["repo_started_ns"], (execution.get("repo_gpu_health") or {}).get("repo_process_group"))
        _require(execution_id not in execution_ids, "bandwidth original execution was copied and reused")
        execution_ids.add(execution_id)
        command = execution.get("repo_command", [])
        if identity in oracle_sources or (len(command) == 9 and command[2] == "sample"):
            _require(len(command) in {3, 9} and Path(command[0]).resolve() in benchmark_paths
                     and Path(command[1]).resolve() in kernel_paths, "native command differs from bound benchmark/kernel artifacts")
        if identity in oracle_sources:
            _require(len(command) == 3 and command[2] == "oracle", "oracle command differs from fault suite")
    return {"repo_metric": "logical-bandwidth", "repo_bandwidth_case_count": len(medians),
            "repo_bandwidth_medians_gb_s": medians, "repo_selected_configurations": winners,
            "repo_selection_ratios": ratios, "repo_selection_intervals": intervals}


def _validate_compute_throughput(kinds: Mapping[str, Any], policy: Mapping[str, Any],
                                  records: Mapping[str, Mapping[str, Any]], paths: Mapping[str, Path],
                                  binding: Mapping[str, Any]) -> dict[str, Any]:
    kt = kinds["kernel-throughput"]
    _require(isinstance(kt, dict) and bool(kt), "kernel-throughput observation must be a non-empty object")
    _require(kt.get("repo_status") != "passed" or "repo_phases" in kt or "repo_configurations" in kt,
             "fixed PASS assertion is not measurement evidence")

    has_cache_claim = (
        kt.get("repo_cache_attribution") is not None
        or kt.get("repo_cache_hit") is not None
        or kt.get("repo_exclusive_cache") is not None
        or kt.get("repo_metric") in {"physical-dram", "exclusive-cache", "cache-hit"}
    )
    if has_cache_claim:
        _require_counter_support(records, paths, binding, metric=kt.get("repo_metric"),
                                 attribution=kt.get("repo_cache_attribution"),
                                 hit=kt.get("repo_cache_hit"), exclusive=kt.get("repo_exclusive_cache"))

    if kt.get("repo_contention_omitted") is True or (kt.get("repo_cpu_assistance") and "repo_contention" not in kt):
        raise RepoMeasurementError("CPU/GPU contention observation is omitted")

    computed_throughputs = {}
    phase_latencies = {}
    used_compute_logs: set[str] = set()
    seen_outputs: set[tuple[str, int]] = set()
    referenced_outputs: dict[str, set[int]] = {}
    measured_rows: dict[str, int] = {}
    phases = kt.get("repo_phases", {})
    _require(isinstance(phases, dict) and bool(phases), "kernel-throughput requires non-empty phase measurements")
    for phase_name, pdata in phases.items():
        _require(isinstance(pdata, dict), f"phase {phase_name} must be an object")
        declared_tokens = _integer(pdata.get("repo_tokens"), f"phase {phase_name} tokens", positive=True)
        declared_latency = _number(pdata.get("repo_phase_latency_ns"), f"phase {phase_name} latency ns", positive=True)
        artifact_id = pdata.get("repo_execution_artifact_id")
        output_index = pdata.get("repo_output_index")
        _require(isinstance(artifact_id, str) and bool(artifact_id), f"phase {phase_name} lacks an original execution artifact")
        _require(type(output_index) is int and output_index >= 0, f"phase {phase_name} lacks an original output index")
        lines, execution = _compute_execution(artifact_id, paths, records, binding, policy)
        output = (artifact_id, output_index)
        _require(output not in seen_outputs, f"phase {phase_name} reuses another phase's original output")
        seen_outputs.add(output)
        used_compute_logs.add(artifact_id)
        values = _compute_output_values(lines, artifact_id)
        measured_rows[artifact_id] = len(values)
        referenced_outputs.setdefault(artifact_id, set()).add(output_index)
        _require(output_index < len(values), f"phase {phase_name} original output is missing")
        value = values[output_index]
        row_workload = value.get("repo_workload_id")
        _require(isinstance(row_workload, str) and row_workload in policy["repo_required_selection_workloads"],
                 f"phase {phase_name} original output belongs to an unbound workload")
        _require(phase_name == row_workload[len("client-"):],
                 f"phase {phase_name} contradicts its original execution output: repo_workload_id")
        _require(pdata.get("repo_workload_id") == row_workload,
                 f"phase {phase_name} declared workload differs from its original execution output")
        tokens = _integer(value.get("repo_workload_tokens"), f"phase {phase_name} tokens", positive=True)
        latency_ns = _number(value.get("repo_elapsed_ns"), f"phase {phase_name} latency ns", positive=True)
        _require(declared_tokens == tokens, f"phase {phase_name} contradicts its original execution output: repo_tokens")
        _require(declared_latency == latency_ns, f"phase {phase_name} contradicts its original execution output: repo_phase_latency_ns")
        _require_row_invocation(value, execution["repo_command"], f"phase {phase_name}")
        _require_selection_timing(value, f"phase {phase_name}")
        fixed_scale = policy["repo_selection_prefill_tokens"] if row_workload == "client-prefill" else policy["repo_selection_decode_tokens"]
        _require(tokens == fixed_scale,
                 f"phase {phase_name} input scale differs from the fixed {row_workload} workload")
        _require(latency_ns <= execution["repo_elapsed_ns"],
                 f"phase {phase_name} latency exceeds its original execution window")
        useful_tp = _number(tokens * 1e9 / latency_ns, f"useful throughput {phase_name}", positive=True)
        claimed = pdata.get("repo_useful_throughput")
        if claimed is not None:
            _number(claimed, "claimed useful throughput")
            _require(math.isclose(claimed, useful_tp, rel_tol=1e-4), "claimed useful throughput contradicts raw phase latency")
        computed_throughputs[phase_name] = useful_tp
        phase_latencies[phase_name] = latency_ns

    if policy.get("repo_require_contention", False) and "repo_contention" not in kt:
        raise RepoMeasurementError("CPU/GPU contention observation is omitted")
    if "repo_contention" in kt:
        solo_id, concurrent_id, contention_rows = _validate_contention(kt["repo_contention"], records, paths, binding, policy)
        for identity in (solo_id, concurrent_id):
            _require((identity, 0) not in seen_outputs,
                     "contention observation reuses an already consumed measurement output")
            seen_outputs.add((identity, 0))
            referenced_outputs.setdefault(identity, set()).add(0)
        used_compute_logs.update((solo_id, concurrent_id))
        measured_rows.update(contention_rows)

    seen = set()
    ratios, intervals, winners = _validate_configuration_selection(kinds, policy, records, paths, binding, seen)

    all_logs = {artifact_id for artifact_id, record in records.items() if record.get("repo_role") == "sample-log"}
    if seen:
        _require(all_logs == {identity for kind, identity in seen if kind == "artifact"},
                 "sample logs were omitted from acceptance; retries or slow/failing runs must remain visible")
    compute_logs = {artifact_id for artifact_id, record in records.items() if record.get("repo_role") == "compute-log"}
    _require(compute_logs == used_compute_logs,
             "compute execution logs were omitted from acceptance; retries or slow/failing runs must remain visible")
    for artifact_id, row_count in measured_rows.items():
        _require(referenced_outputs.get(artifact_id) == set(range(row_count)),
                 f"compute log {artifact_id} contains unreferenced or duplicated measurement outputs")

    return {
        "repo_metric": "compute-throughput",
        "repo_useful_throughputs": computed_throughputs,
        "repo_phase_latencies_ns": phase_latencies,
        "repo_selected_configurations": winners,
        "repo_selection_ratios": ratios,
        "repo_selection_intervals": intervals,
    }


def _validate_kfd_submit_overhead(kinds: Mapping[str, Any], policy: Mapping[str, Any],
                                   records: Mapping[str, Mapping[str, Any]], paths: Mapping[str, Path],
                                   binding: Mapping[str, Any], *, root: Path | None = None) -> dict[str, Any]:
    kfd_overhead = kinds["kfd-submit-overhead"]
    _require(isinstance(kfd_overhead, dict) and bool(kfd_overhead), "kfd-submit-overhead observation must be a non-empty object")
    _require(kfd_overhead.get("repo_status") == "passed", "kfd-submit-overhead observation failed")

    hotpath_allocs = _integer(kfd_overhead.get("repo_hotpath_allocations"), "hotpath allocations", non_negative=True)
    _require(hotpath_allocs == 0, f"steady hotpath allocations must be 0, observed {hotpath_allocs}")
    hotpath_regs = _integer(kfd_overhead.get("repo_hotpath_registrations"), "hotpath registrations", non_negative=True)
    _require(hotpath_regs == 0, f"steady hotpath registrations must be 0, observed {hotpath_regs}")
    hotpath_copies = _integer(kfd_overhead.get("repo_hotpath_tensor_copy_bytes"), "hotpath tensor copy bytes", non_negative=True)
    _require(hotpath_copies == 0, f"steady hotpath tensor copy bytes must be 0, observed {hotpath_copies}")
    hotpath_waits = _integer(kfd_overhead.get("repo_hotpath_blocking_waits"), "hotpath blocking waits", non_negative=True)
    _require(hotpath_waits == 0, f"steady hotpath blocking waits must be 0, observed {hotpath_waits}")
    hotpath_syscalls = _integer(kfd_overhead.get("repo_hotpath_syscalls"), "hotpath syscalls", non_negative=True)
    _require(hotpath_syscalls == 0, f"steady hotpath syscalls must be 0, observed {hotpath_syscalls}")

    packets_written = _integer(kfd_overhead.get("repo_hotpath_packets_written"), "hotpath packets written", positive=True)
    kernarg_written = _integer(kfd_overhead.get("repo_hotpath_kernarg_bytes_written"), "hotpath kernarg bytes written", positive=True)
    pub_fences = _integer(kfd_overhead.get("repo_hotpath_publication_fences"), "hotpath publication fences", positive=True)

    init_ns = _number(kfd_overhead.get("repo_initialization_elapsed_ns"), "initialization elapsed ns", positive=True)
    comp_ns = _number(kfd_overhead.get("repo_device_completion_elapsed_ns"), "device completion elapsed ns", positive=True)
    teardown_ns = _number(kfd_overhead.get("repo_teardown_elapsed_ns"), "teardown elapsed ns", positive=True)
    bp_events = _integer(kfd_overhead.get("repo_capacity_backpressure_events"), "capacity backpressure events", non_negative=True)
    cold_regs = _integer(kfd_overhead.get("repo_cold_registrations"), "cold registrations", non_negative=True)

    lifecycle_sources = kfd_overhead.get("repo_lifecycle_sources")
    if isinstance(lifecycle_sources, dict):
        init_src = lifecycle_sources.get("init") or lifecycle_sources.get("initialization")
        comp_src = lifecycle_sources.get("completion") or lifecycle_sources.get("device_completion")
        teardown_src = lifecycle_sources.get("teardown")
    else:
        init_src = kfd_overhead.get("repo_initialization_source")
        comp_src = kfd_overhead.get("repo_device_completion_source") or kfd_overhead.get("repo_completion_source")
        teardown_src = kfd_overhead.get("repo_teardown_source")
    _require(isinstance(init_src, str) and bool(init_src), "initialization cost measurement source must be declared")
    _require(isinstance(comp_src, str) and bool(comp_src), "device completion cost measurement source must be declared")
    _require(isinstance(teardown_src, str) and bool(teardown_src), "teardown cost measurement source must be declared")

    _require(kfd_overhead.get("repo_client_bridge_verified") is True, "client bridge route must be verified")
    _require(kfd_overhead.get("repo_daemon_caller_verified") is True, "daemon caller route must be verified")
    _require(kfd_overhead.get("repo_native_direct_verified") is True, "native direct route must be verified")
    _require(kfd_overhead.get("repo_producer_consumer_verified") is True, "producer-consumer pipeline must be verified")

    pairs = kfd_overhead.get("repo_pairs")
    min_pairs = policy.get("repo_min_paired_rounds", 20)
    _require(isinstance(pairs, list) and len(pairs) >= min_pairs, f"requires at least {min_pairs} complete paired rounds")

    required_command = policy.get("repo_required_command")
    _require(isinstance(required_command, list) and bool(required_command)
             and all(isinstance(arg, str) and bool(arg) for arg in required_command),
             "policy missing valid repo_required_command")

    benchmark_paths = {path.resolve() for identity, path in paths.items() if records[identity].get("repo_role") == "benchmark"}
    _require(bool(benchmark_paths), "bound benchmark artifact is missing")

    seen_sample_ids: set[str] = set()
    seen_log_ids: set[str] = set()
    expected_provenance: dict[str, str] = {}
    expected_workload_meta: dict[str, Any] = {}
    prev_sample_end_ns: int | None = None

    candidate_packets_sum = 0
    candidate_kernarg_sum = 0
    candidate_fences_sum = 0

    baselines: list[float] = []
    candidates: list[float] = []

    def validate_sample(sample: Mapping[str, Any], role: str, round_index: int) -> tuple[float, int, int, int]:
        nonlocal prev_sample_end_ns
        _require(isinstance(sample, dict), f"round {round_index} {role} sample missing or not an object")

        sample_id = sample.get("repo_sample_id")
        _require(isinstance(sample_id, str) and bool(sample_id), f"round {round_index} {role} missing repo_sample_id")
        _require(sample_id not in seen_sample_ids, f"duplicate sample ID: {sample_id}")
        seen_sample_ids.add(sample_id)

        log_id = sample.get("repo_log_artifact_id")
        _require(isinstance(log_id, str) and bool(log_id), f"round {round_index} {role} missing repo_log_artifact_id")
        _require(log_id not in seen_log_ids, f"duplicate or reused log artifact ID: {log_id}")
        seen_log_ids.add(log_id)

        _require(log_id in paths and log_id in records, f"sample log artifact {log_id} not found in artifacts")
        log_rec = records[log_id]
        _require(log_rec.get("repo_role") in {"raw-result", "sample-log", "benchmark-log"},
                 f"log artifact {log_id} has invalid role: {log_rec.get('repo_role')}")
        _require(log_rec.get("repo_run_id") == binding["repo_run_id"],
                 f"log artifact {log_id} run ID mismatch")

        log_content = paths[log_id].read_text(errors="replace")
        exec_matches = re.findall(r"^MF_REPO_EXECUTION (\{[^\n]+\})$", log_content, re.MULTILINE)
        _require(len(exec_matches) == 1, f"log artifact {log_id} must have exactly one MF_REPO_EXECUTION")
        execution = json.loads(exec_matches[0])
        _require(isinstance(execution, dict), f"MF_REPO_EXECUTION in {log_id} must be an object")

        exec_run_id = execution.get("repo_run_id")
        _require(isinstance(exec_run_id, str) and bool(exec_run_id),
                 f"raw log {log_id} missing repo_run_id")
        _require(exec_run_id == binding["repo_run_id"],
                 f"raw log {log_id} execution run ID ({exec_run_id}) mismatch with binding ({binding['repo_run_id']})")
        exec_sample_id = execution.get("repo_sample_id")
        _require(isinstance(exec_sample_id, str) and bool(exec_sample_id),
                 f"raw log {log_id} missing repo_sample_id")
        _require(exec_sample_id == sample_id,
                 f"raw log {log_id} execution sample ID ({exec_sample_id}) mismatch with observation ({sample_id})")

        _require(type(execution.get("repo_exit_code")) is int and execution["repo_exit_code"] == 0,
                 f"execution exit code non-zero in {log_id}")
        _require(execution.get("repo_timeout") is False, f"execution timed out in {log_id}")
        _require(execution.get("repo_gpu_reset") is False, f"execution observed GPU reset in {log_id}")
        _require(not execution.get("repo_has_error") and not execution.get("repo_stderr") and not execution.get("repo_error"),
                 f"execution contains unexpected error in {log_id}")

        command = execution.get("repo_command")
        _require(isinstance(command, list) and bool(command) and all(isinstance(arg, str) and bool(arg) for arg in command),
                 f"raw log {log_id} lacks actual repo_command")
        _require(command == required_command,
                 f"raw log {log_id} repo_command ({command}) contradicts policy repo_required_command ({required_command})")

        if root is not None:
            cmd_path = (root / command[0]).resolve()
            _require(cmd_path.is_relative_to(root.resolve()) and cmd_path.is_file(),
                     f"raw log {log_id} benchmark command path not found in workspace: {command[0]}")
            _require(cmd_path in benchmark_paths,
                     f"raw log {log_id} benchmark command {command[0]} differs from bound benchmark artifact")

        recomputed_cmd_digest = repo_command_digest(command)
        declared_cmd_digest = execution.get("repo_command_digest")
        _require(isinstance(declared_cmd_digest, str) and bool(declared_cmd_digest),
                 f"raw log {log_id} missing repo_command_digest")
        _require(declared_cmd_digest == recomputed_cmd_digest,
                 f"raw log {log_id} declared command digest ({declared_cmd_digest}) contradicts recomputed ({recomputed_cmd_digest})")

        _require(execution.get("repo_environment_digest") == binding["repo_environment_digest"],
                 f"environment digest mismatch in {log_id}")

        for key in ("repo_backend_digest", "repo_client_digest", "repo_kernel_digest"):
            digest = execution.get(key)
            _require(isinstance(digest, str) and bool(digest), f"missing {key} in {log_id}")
            if key not in expected_provenance:
                expected_provenance[key] = digest
            else:
                _require(digest == expected_provenance[key],
                         f"inconsistent {key} in {log_id}: expected {expected_provenance[key]}, got {digest}")

        queue_depth = _integer(execution.get("repo_queue_depth"), f"queue depth in {log_id}", positive=True)
        workload = execution.get("repo_workload")
        _require(isinstance(workload, str) and bool(workload), f"missing workload in {log_id}")
        completion = execution.get("repo_completion_semantics")
        _require(isinstance(completion, str) and bool(completion), f"missing completion semantics in {log_id}")

        if not expected_workload_meta:
            expected_workload_meta["command_digest"] = recomputed_cmd_digest
            expected_workload_meta["command"] = command
            expected_workload_meta["queue_depth"] = queue_depth
            expected_workload_meta["workload"] = workload
            expected_workload_meta["completion"] = completion
        else:
            _require(recomputed_cmd_digest == expected_workload_meta["command_digest"],
                     f"inconsistent repo_command_digest across samples in {log_id}")
            _require(command == expected_workload_meta["command"],
                     f"inconsistent repo_command across samples in {log_id}")
            _require(queue_depth == expected_workload_meta["queue_depth"],
                     f"inconsistent queue depth in {log_id}")
            _require(workload == expected_workload_meta["workload"],
                     f"inconsistent workload in {log_id}")
            _require(completion == expected_workload_meta["completion"],
                     f"inconsistent completion semantics in {log_id}")

        start_ns = _integer(execution.get("repo_started_ns"), f"started ns in {log_id}", positive=True)
        end_ns = _integer(execution.get("repo_ended_ns"), f"ended ns in {log_id}", positive=True)
        _require(end_ns > start_ns, f"ended ns ({end_ns}) must be greater than started ns ({start_ns}) in {log_id}")
        duration_ns = float(end_ns - start_ns)

        _require("repo_submit_elapsed_ns" in execution and execution["repo_submit_elapsed_ns"] is not None,
                 f"raw log {log_id} missing repo_submit_elapsed_ns")
        raw_elapsed_ns = _number(execution["repo_submit_elapsed_ns"], f"raw log {log_id} submit elapsed ns", positive=True)
        _require(math.isclose(raw_elapsed_ns, duration_ns, rel_tol=1e-5, abs_tol=1.0),
                 f"raw log {log_id} submit elapsed ns contradicts started/ended duration")

        if prev_sample_end_ns is not None:
            _require(start_ns >= prev_sample_end_ns,
                     f"execution timeline overlap: sample {log_id} started at {start_ns} before prior sample ended at {prev_sample_end_ns}")
        prev_sample_end_ns = end_ns

        raw_latencies = execution.get("repo_latencies_ns")
        _require(isinstance(raw_latencies, list) and bool(raw_latencies),
                 f"raw log {log_id} missing or empty repo_latencies_ns")
        for lat in raw_latencies:
            _number(lat, f"raw log {log_id} latency sample", positive=True)

        if "repo_packets_submitted" in execution and execution["repo_packets_submitted"] is not None:
            raw_packets = _integer(execution["repo_packets_submitted"], f"raw log {log_id} packets submitted", positive=True)
            _require(len(raw_latencies) == raw_packets,
                     f"raw log {log_id} latency count ({len(raw_latencies)}) differs from packets ({raw_packets})")
        else:
            raw_packets = len(raw_latencies)

        recomputed_throughput = raw_packets / (raw_elapsed_ns * 1e-9)
        comp_p50 = _percentile(raw_latencies, 0.50)
        comp_p95 = _percentile(raw_latencies, 0.95)
        comp_p99 = _percentile(raw_latencies, 0.99)
        comp_max = max(raw_latencies)
        _require(comp_p50 <= comp_p95 <= comp_p99 <= comp_max,
                 f"recomputed quantiles violate monotonicity in {log_id}")

        obs_packets = _integer(sample.get("repo_packets_submitted"), f"round {round_index} {role} packets submitted", positive=True)
        _require(obs_packets == raw_packets,
                 f"round {round_index} {role} observation packets ({obs_packets}) contradicts raw log ({raw_packets})")

        obs_elapsed = _number(sample.get("repo_submit_elapsed_ns"), f"round {round_index} {role} submit elapsed ns", positive=True)
        _require(math.isclose(obs_elapsed, raw_elapsed_ns, rel_tol=1e-6, abs_tol=1e-6),
                 f"round {round_index} {role} observation elapsed ({obs_elapsed}) contradicts raw log ({raw_elapsed_ns})")

        obs_latencies = sample.get("repo_latencies_ns")
        if obs_latencies is not None:
            _require(isinstance(obs_latencies, list), f"round {round_index} {role} repo_latencies_ns must be a list")
            _require(len(obs_latencies) == len(raw_latencies),
                     f"round {round_index} {role} observation latencies count ({len(obs_latencies)}) contradicts raw log ({len(raw_latencies)})")
            for idx, (o_val, r_val) in enumerate(zip(obs_latencies, raw_latencies)):
                _require(math.isclose(_number(o_val, f"obs latency {idx}"), r_val, rel_tol=1e-6, abs_tol=1e-6),
                         f"round {round_index} {role} observation latency at {idx} ({o_val}) contradicts raw log ({r_val})")

        dec_p50 = sample.get("repo_p50_submit_ns")
        dec_p95 = sample.get("repo_p95_submit_ns")
        dec_p99 = sample.get("repo_p99_submit_ns")
        dec_max = sample.get("repo_max_submit_ns")
        if dec_p50 is not None and dec_max is not None:
            _require(_number(dec_p50, "p50") <= _number(dec_max, "max"), f"declared p50 exceeds max in round {round_index}")
        if dec_p50 is not None and dec_p95 is not None:
            _require(_number(dec_p50, "p50") <= _number(dec_p95, "p95"), f"declared p50 exceeds p95 in round {round_index}")
        if dec_p95 is not None and dec_p99 is not None:
            _require(_number(dec_p95, "p95") <= _number(dec_p99, "p99"), f"declared p95 exceeds p99 in round {round_index}")
        if dec_p99 is not None and dec_max is not None:
            _require(_number(dec_p99, "p99") <= _number(dec_max, "max"), f"declared p99 exceeds max in round {round_index}")

        for q_name, dec_val, c_val in (
            ("p50", dec_p50, comp_p50),
            ("p95", dec_p95, comp_p95),
            ("p99", dec_p99, comp_p99),
            ("max", dec_max, comp_max),
        ):
            if dec_val is not None:
                dec_num = _number(dec_val, f"declared {q_name}", positive=True)
                _require(math.isclose(dec_num, c_val, rel_tol=1e-6, abs_tol=1e-6),
                         f"round {round_index} {role} declared {q_name} ({dec_num}) contradicts recomputed ({c_val})")


        for counter in ("repo_hotpath_allocations", "repo_hotpath_registrations",
                        "repo_hotpath_tensor_copy_bytes", "repo_hotpath_blocking_waits",
                        "repo_hotpath_syscalls"):
            log_c_val = _integer(execution.get(counter), f"raw log {log_id} {counter}", non_negative=True)
            _require(log_c_val == 0, f"raw log {log_id} {counter} must be 0, observed {log_c_val}")

            obs_c_val = _integer(sample.get(counter), f"round {round_index} {role} observation {counter}", non_negative=True)
            _require(obs_c_val == log_c_val,
                     f"round {round_index} {role} observation {counter} ({obs_c_val}) contradicts raw log ({log_c_val})")
            _require(obs_c_val == 0, f"round {round_index} {role} {counter} must be 0, observed {obs_c_val}")

        log_packets = _integer(execution.get("repo_hotpath_packets_written", raw_packets),
                               f"raw log {log_id} hotpath packets written", positive=True)
        _require(log_packets == raw_packets,
                 f"raw log {log_id} hotpath packets written ({log_packets}) differs from packets submitted ({raw_packets})")
        log_fences = _integer(execution.get("repo_hotpath_publication_fences"),
                              f"raw log {log_id} hotpath publication fences", positive=True)
        log_kernarg = _integer(execution.get("repo_hotpath_kernarg_bytes_written"),
                               f"raw log {log_id} hotpath kernarg bytes written", positive=True)

        obs_hotpath_pkts = _integer(sample.get("repo_hotpath_packets_written"),
                                    f"round {round_index} {role} observation hotpath packets written", positive=True)
        _require(obs_hotpath_pkts == log_packets,
                 f"round {round_index} {role} observation hotpath packets ({obs_hotpath_pkts}) contradicts raw log ({log_packets})")

        obs_fences = _integer(sample.get("repo_hotpath_publication_fences"),
                              f"round {round_index} {role} observation publication fences", positive=True)
        _require(obs_fences == log_fences,
                 f"round {round_index} {role} observation publication fences ({obs_fences}) contradicts raw log ({log_fences})")

        obs_kernarg = _integer(sample.get("repo_hotpath_kernarg_bytes_written"),
                               f"round {round_index} {role} observation kernarg bytes written", positive=True)
        _require(obs_kernarg == log_kernarg,
                 f"round {round_index} {role} observation kernarg bytes ({obs_kernarg}) contradicts raw log ({log_kernarg})")

        return recomputed_throughput, raw_packets, log_fences, log_kernarg

    for index, pair in enumerate(pairs):
        _require(isinstance(pair, dict), f"paired round {index} must be an object")
        _require(pair.get("repo_round_id") == index, f"paired round id mismatch at index {index}")
        order = pair.get("repo_execution_order")
        _require(isinstance(order, list) and len(order) == 2 and set(order) == {"baseline", "candidate"},
                 f"paired round {index} execution order must contain baseline and candidate")
        expected_first = "baseline" if index % 2 == 0 else "candidate"
        _require(order[0] == expected_first, f"paired round {index} order must alternate, expected first {expected_first}")

        base_sample = pair.get("repo_baseline_sample")
        cand_sample = pair.get("repo_candidate_sample")

        if order[0] == "baseline":
            base_thru, base_pkts, base_fences, base_kernarg = validate_sample(base_sample, "baseline", index)
            cand_thru, cand_pkts, cand_fences, cand_kernarg = validate_sample(cand_sample, "candidate", index)
        else:
            cand_thru, cand_pkts, cand_fences, cand_kernarg = validate_sample(cand_sample, "candidate", index)
            base_thru, base_pkts, base_fences, base_kernarg = validate_sample(base_sample, "baseline", index)

        _require(base_pkts == cand_pkts,
                 f"round {index} candidate workload ({cand_pkts}) differs from baseline ({base_pkts})")

        baselines.append(base_thru)
        candidates.append(cand_thru)

        candidate_packets_sum += cand_pkts
        candidate_fences_sum += cand_fences
        candidate_kernarg_sum += cand_kernarg

    _require(candidate_packets_sum == packets_written,
             f"sum of candidate packets ({candidate_packets_sum}) differs from top-level repo_hotpath_packets_written ({packets_written})")
    _require(candidate_fences_sum == pub_fences,
             f"sum of candidate publication fences ({candidate_fences_sum}) differs from top-level repo_hotpath_publication_fences ({pub_fences})")
    _require(candidate_kernarg_sum == kernarg_written,
             f"sum of candidate kernarg bytes ({candidate_kernarg_sum}) differs from top-level repo_hotpath_kernarg_bytes_written ({kernarg_written})")

    warmup = kfd_overhead.get("repo_warmup_round")
    _require(isinstance(warmup, dict), "warmup round is missing")
    _number(warmup.get("repo_baseline_submit_elapsed_ns"), "warmup baseline elapsed ns", positive=True)
    _number(warmup.get("repo_candidate_submit_elapsed_ns"), "warmup candidate elapsed ns", positive=True)

    ratio = statistics.median(candidates) / statistics.median(baselines)
    interval = _interval(list(zip(baselines, candidates)),
                         lambda rows: statistics.median(r[1] for r in rows) / statistics.median(r[0] for r in rows))
    min_ratio = policy.get("repo_min_throughput_ratio", 0.99)
    _accept_ratio(ratio, interval, min_ratio, "kfd submit throughput")

    return {
        "repo_kfd_submit_overhead_status": "passed",
        "repo_hotpath_allocations": 0,
        "repo_hotpath_registrations": 0,
        "repo_hotpath_tensor_copy_bytes": 0,
        "repo_hotpath_blocking_waits": 0,
        "repo_hotpath_syscalls": 0,
        "repo_hotpath_packets_written": packets_written,
        "repo_hotpath_kernarg_bytes_written": kernarg_written,
        "repo_hotpath_publication_fences": pub_fences,
        "repo_initialization_elapsed_ns": init_ns,
        "repo_device_completion_elapsed_ns": comp_ns,
        "repo_teardown_elapsed_ns": teardown_ns,
        "repo_capacity_backpressure_events": bp_events,
        "repo_cold_registrations": cold_regs,
        "repo_client_bridge_verified": True,
        "repo_daemon_caller_verified": True,
        "repo_native_direct_verified": True,
        "repo_producer_consumer_verified": True,
        "repo_throughput_ratio": ratio,
        "repo_throughput_interval": interval,
        "repo_bootstrap_p95_lower": interval["repo_lower"],
    }



def repo_validate_measurements(root: Path, check_id: str, artifacts: Sequence[Mapping], measurements: Sequence[Mapping],
                               *, expected_head: str | None = None, expected_environment: str | None = None,
                               policy_root: Path | None = None, expected_run: str | None = None,
                               expected_preset: str | None = None) -> dict:
    policy = load_repo_acceptance_policy(check_id, policy_root or root)
    if policy is None:
        return {}
    relevant = [m for m in measurements if m.get("repo_check_id") == check_id]
    _require(bool(relevant), f"{check_id}: required raw measurements are missing")
    records = {}
    paths = {}
    sample_paths = set()
    for artifact in artifacts:
        if artifact.get("repo_check_id") != check_id:
            continue
        artifact_id = artifact.get("repo_id")
        _require(isinstance(artifact_id, str) and artifact_id not in records, "duplicate or invalid artifact ID")
        path = (root / artifact.get("repo_path", "")).resolve()
        _require(path.is_relative_to(root.resolve()) and path.is_file(), f"artifact missing or outside workspace: {artifact_id}")
        _require(repo_file_digest(path) == artifact.get("repo_digest"), f"artifact digest mismatch: {artifact_id}")
        _require(path.stat().st_size == artifact.get("repo_size"), f"artifact size mismatch: {artifact_id}")
        if artifact.get("repo_role") in {"sample-log", "bandwidth-log", "compute-log"}:
            _require(path not in sample_paths, "bandwidth source/sample file was reused under another artifact ID")
            sample_paths.add(path)
        records[artifact_id], paths[artifact_id] = artifact, path
    by_run: dict[str, list[Mapping]] = {}
    for measurement in relevant:
        run_id = measurement.get("repo_run_id")
        _require(isinstance(run_id, str) and bool(run_id), "measurement run ID is missing")
        if expected_run is not None:
            _require(run_id == expected_run, "stale check invocation")
        by_run.setdefault(run_id, []).append(measurement)

    computed = {}
    for run_id, run_measurements in by_run.items():
        computed = _validate_single_run(
            root, check_id, policy, run_id, run_measurements,
            records, paths, expected_head, expected_environment, policy_root,
            expected_preset=expected_preset if expected_run == run_id else None
        )

    required_presets = policy.get("repo_required_presets")
    if required_presets:
        if expected_run is None:
            observed_presets: dict[str, str] = {}
            for r_id, r_measurements in by_run.items():
                p = r_measurements[0].get("repo_preset")
                _require(isinstance(p, str) and p in required_presets, f"invalid or missing preset in measurement: {p}")
                _require(p not in observed_presets, f"duplicate run for preset {p}")
                observed_presets[p] = r_id
            missing = set(required_presets) - set(observed_presets.keys())
            _require(not missing, f"missing required presets: {sorted(missing)}")
            _require(len(set(observed_presets.values())) == len(required_presets), "presets must use distinct run IDs")

    return computed


def _validate_single_run(
    root: Path, check_id: str, policy: Mapping, run_id: str,
    run_measurements: Sequence[Mapping], records: dict, paths: dict,
    expected_head: str | None, expected_environment: str | None,
    policy_root: Path | None, *, expected_preset: str | None = None
) -> dict:
    kinds = {}
    run_ids = {run_id}
    computed = {"repo_check_id": check_id, "repo_policy_digest": repo_policy_digest(policy)}
    run_preset = None
    for measurement in run_measurements:
        raw_id = measurement.get("repo_raw_artifact_id")
        _require(raw_id in records and records[raw_id].get("repo_role") == "raw-result", "raw measurement artifact is missing")
        raw = json.loads(paths[raw_id].read_text())

        meas_preset = measurement.get("repo_preset")
        raw_preset = raw.get("repo_preset")
        if meas_preset is not None or raw_preset is not None or policy.get("repo_required_presets"):
            _require(meas_preset == raw_preset, f"measurement preset differs from raw result: {meas_preset} != {raw_preset}")
            _require(isinstance(raw_preset, str) and bool(raw_preset), "missing preset in measurement")
            if expected_preset is not None:
                _require(raw_preset == expected_preset, f"expected preset {expected_preset}, observed {raw_preset}")
            if policy.get("repo_required_presets"):
                _require(raw_preset in policy["repo_required_presets"], f"preset {raw_preset} not in required presets {policy['repo_required_presets']}")
            if run_preset is not None:
                _require(raw_preset == run_preset, f"run {run_id} contains conflicting presets: {run_preset} and {raw_preset}")
            run_preset = raw_preset

        for field, expected in (("repo_run_id", run_id), ("repo_check_id", check_id),
                                ("repo_policy_digest", repo_policy_digest(policy))):
            _require(measurement.get(field) == expected and raw.get(field) == expected,
                     f"raw measurement binding differs: {field}")
        for field, expected in (("repo_head_revision", expected_head), ("repo_environment_digest", expected_environment)):
            _require(isinstance(raw.get(field), str) and bool(raw[field]), f"missing measurement binding: {field}")
            _require(measurement.get(field) == raw[field], f"measurement binding differs: {field}")
            if expected is not None:
                _require(raw[field] == expected, f"stale measurement binding: {field}")
        _require(records[raw_id].get("repo_run_id") == run_id, "raw artifact run differs")
        inputs = raw.get("repo_inputs", {})
        for role in policy["repo_required_roles"]:
            artifact_id = inputs.get(role)
            _require(artifact_id in records and records[artifact_id].get("repo_role") == role,
                     f"required input artifact missing: {role}")
            _require(records[artifact_id].get("repo_run_id") == run_id, f"stale input binding: {role}")
            if run_preset and role in {"backend", "bridge-test", "native-test"}:
                art_path = records[artifact_id].get("repo_path", "")
                _require(f"tmp/build/{run_preset}/" in art_path,
                         f"artifact {artifact_id} path {art_path} does not match preset {run_preset}")
        for kind, result in raw.get("repo_observations", {}).items():
            _require(kind not in kinds, f"duplicate observation kind: {kind}")
            kinds[kind] = result
    _require(set(policy["repo_required_kinds"]) <= kinds.keys(),
             "required observation kinds missing: " + ", ".join(sorted(set(policy["repo_required_kinds"]) - kinds.keys())))
    if "boundary" in kinds:
        rows = kinds["boundary"]
        required = {"unaligned-k", "unaligned-n", "batch-3d", "batch-4d", "activation-type", "activation-stride", "output-stride", "zero-rows"}
        if policy.get("repo_require_production_lds_regression"):
            required.add("production-lds-zero")
        _require(required <= {row.get("repo_case") for row in rows}, "boundary coverage is incomplete")
        for row in rows:
            _require(row.get("repo_control_accepted") is True and row.get("repo_rejected") is True,
                     "boundary test lacks an accepted legal control")
            _require(bool(row.get("repo_expected_reason")) and row["repo_expected_reason"] == row.get("repo_actual_reason"),
                     "boundary rejection hit the wrong branch")
            if row.get("repo_case") == "production-lds-zero":
                _require(row.get("repo_expected_reason") == "zero-lds",
                         "boundary rejection hit the wrong branch")
    if "scaling" in kinds:
        rows = kinds["scaling"]
        _require({"zero", "tiny", "half-max", "huge", "nan", "inf"} <= {row.get("repo_case") for row in rows}, "scaling coverage is incomplete")
        for row in rows:
            if row["repo_case"] in {"nan", "inf"}:
                _require(row.get("repo_rejected") is True, "non-finite weights were not rejected")
            else:
                _require(bool(row.get("repo_values")), "scaling result is empty")
                for value in row["repo_values"]:
                    _number(value, "scaling output")
    if "parity" in kinds:
        rows = kinds["parity"]
        required = {"q4-0", "q4-k", "q8-0", "split-k", "prefill-16", "prefill-32", "signed", "near-zero"}
        _require(required <= {row.get("repo_case") for row in rows}, "parity coverage is incomplete")
        errors = []
        for row in rows:
            actual, reference = row["repo_actual"], row["repo_reference"]
            _require(bool(actual) and len(actual) == len(reference), "parity outputs are empty or differ in length")
            error = max(abs(_number(a, "GPU output") - _number(b, "reference output")) / max(1.0, abs(b))
                        for a, b in zip(actual, reference))
            limit = policy["repo_wmma_tolerance"] if row["repo_case"].startswith("prefill") else policy["repo_gemv_tolerance"]
            _require(error <= limit, f"parity exceeds tolerance: {row['repo_case']}: {error}")
            errors.append(error)
        computed["repo_max_parity_error"] = max(errors)
    if "quality" in kinds:
        quality = kinds["quality"]
        reference_id, candidate_id = quality["repo_reference_artifact"], quality["repo_candidate_artifact"]
        _require(reference_id in paths and candidate_id in paths, "quality raw artifacts are missing")
        _require(records[reference_id].get("repo_role") == "quality-reference"
                 and records[candidate_id].get("repo_role") == "quality-candidate", "quality artifact roles differ")
        reference_doc = json.loads(paths[reference_id].read_text())
        candidate_doc = json.loads(paths[candidate_id].read_text())
        reference, candidate = reference_doc["repo_nll"], candidate_doc["repo_nll"]
        _require(reference_doc["repo_predicted_tokens"] == candidate_doc["repo_predicted_tokens"], "quality scored different tokens")
        _require(len(reference) == len(candidate) and len(reference) >= policy["repo_min_quality_tokens"], "quality token coverage is incomplete")
        _require(len(reference_doc["repo_predicted_tokens"]) == len(reference), "quality token count differs from NLL count")
        tokens_id = next(raw["repo_inputs"]["tokens"] for measurement in run_measurements
                         for raw in [json.loads(paths[measurement["repo_raw_artifact_id"]].read_text())])
        try:
            token_ids = [int(value) for value in paths[tokens_id].read_text().split()]
        except ValueError as error:
            raise RepoMeasurementError("pinned token sequence is malformed") from error
        predicted = [token_ids[start + i + 1] for start in range(0, len(token_ids) - 511, 512) for i in range(511)]
        _require(predicted == reference_doc["repo_predicted_tokens"], "quality token sequence differs from pinned tokens")
        ref_mean = statistics.fmean(_number(value, "reference NLL") for value in reference)
        candidate_mean = statistics.fmean(_number(value, "candidate NLL") for value in candidate)
        _require(ref_mean >= 0 and candidate_mean >= 0, "negative cross-entropy")
        delta = candidate_mean - ref_mean
        _require(delta <= math.log(policy["repo_max_quality_ratio"]),
                 f"perplexity ratio exceeds policy maximum {policy['repo_max_quality_ratio']:g}")
        computed["repo_quality_ratio"] = math.exp(delta)
        computed.update(repo_input_token_count=len(token_ids), repo_scored_token_count=len(reference),
                        repo_reference_mean_nll=ref_mean, repo_candidate_mean_nll=candidate_mean)
    if "route" in kinds:
        route = kinds["route"]
        target, dispatched, fallback = (route.get(key) for key in ("repo_target_ops", "repo_w4_dispatches", "repo_fallbacks"))
        _require(all(isinstance(value, int) and not isinstance(value, bool) for value in (target, dispatched, fallback)), "route counters are missing")
        _require(target > 0 and dispatched == target and fallback == 0, "declared supported W4 route is incomplete or falls back")
        route_id = route.get("repo_route_artifact")
        _require(route_id in paths and records[route_id].get("repo_role") == "route-log", "raw route artifact is missing")
        performance = kinds.get("performance", {})
        candidate_logs = [pair["repo_candidate_log"] for pair in performance.get("repo_pairs", [])]
        warmups = performance.get("repo_warmup_logs", [])
        if len(warmups) == 2:
            candidate_logs.append(warmups[1])
        quality_logs = [identity for identity, record in records.items()
                        if record.get("repo_role") == "quality-log" and record.get("repo_run_id") == run_id]
        _require(bool(quality_logs) and bool(candidate_logs) and all(identity in paths for identity in candidate_logs),
                 "route replay lacks quality or candidate execution logs")
        candidate_doc = json.loads(paths[kinds["quality"]["repo_candidate_artifact"]].read_text())
        require_named = policy.get("repo_require_named_route_trace", False)
        try:
            replay = repo_summarize_route((paths[i].read_text(errors="replace") for i in quality_logs),
                                          (paths[i].read_text(errors="replace") for i in candidate_logs),
                                          model_layers=candidate_doc.get("repo_model_layers"), require_named=require_named)
        except ValueError as error:
            raise RepoMeasurementError(str(error)) from error
        document = json.loads(paths[route_id].read_text())
        for key in ("repo_target_ops", "repo_w4_dispatches", "repo_fallbacks"):
            _require(replay[key] == route[key] == document.get(key), "route declaration contradicts raw execution traces")
        if require_named or "repo_quality" in document or "repo_inference" in document:
            _require(document == replay, "scoped route artifact contradicts raw execution traces")
        audit = candidate_doc.get("repo_route", {})
        if require_named:
            _require(bool(audit), "named route requires the independent quality audit")
        if audit:
            for key in ("repo_target_ops", "repo_w4_dispatches", "repo_fallbacks"):
                _require(audit.get(key) == replay["repo_quality"][key], "quality audit differs from raw quality route")
            if require_named:
                _require(audit.get("repo_cpu_retained_ops") == replay["repo_quality"]["repo_cpu_retained_ops"],
                         "CPU retention audit differs from raw quality route")
        computed["repo_route"] = replay
    if "performance" in kinds:
        perf = kinds["performance"]
        pairs = perf.get("repo_pairs", [])
        _require(len(pairs) == policy["repo_min_performance_pairs"],
                 f"{policy['repo_min_performance_pairs']} complete paired performance samples are required")
        model_artifacts = perf.get("repo_model_artifacts", [])
        _require(bool(model_artifacts), "performance workload has no model shard artifacts")
        baseline_backend = perf.get("repo_baseline_backend")
        _require(baseline_backend in records and records[baseline_backend].get("repo_role") == "baseline-backend",
                 "performance workload has no baseline backend artifact")
        for artifact_id in model_artifacts:
            _require(artifact_id in records and records[artifact_id].get("repo_role") == "model",
                     "performance workload is missing a model shard artifact")
        _require(len(perf.get("repo_warmup_logs", [])) == 2, "both backends require exactly one warmup")
        argv = perf.get("repo_argv", [])
        token_count = policy["repo_decode_tokens"]
        _require(argv.count("-n") == 1 and argv.index("-n") + 1 < len(argv)
                 and argv[argv.index("-n") + 1] == str(token_count)
                 and argv.count("--ignore-eos") == 1,
                 f"performance workload requires {token_count} generated tokens with EOS disabled")
        def rate(artifact_id):
            _require(artifact_id in records and records[artifact_id].get("repo_run_id") in run_ids, "performance log is missing or stale")
            matches = re.findall(r"^MF_REPO_TIMING (\{[^\n]+\})$", paths[artifact_id].read_text(errors="replace"), re.MULTILINE)
            _require(len(matches) == 1, "raw log lacks a unique high-precision decode timing")
            timing = json.loads(matches[0])
            tokens = timing.get("repo_generated_tokens")
            _require(type(tokens) is int and tokens == token_count,
                     f"incomplete steady decode: expected {token_count} generated tokens, observed {tokens}")
            elapsed = _number(timing.get("repo_decode_elapsed_ms"), "decode elapsed time", positive=True)
            return _number(tokens * 1000 / elapsed, "generation rate", positive=True)
        used = []
        execution_identity = {}
        for round_id, pair in enumerate(pairs):
            expected_order = ["baseline", "candidate"] if round_id % 2 == 0 else ["candidate", "baseline"]
            _require(type(pair.get("repo_round_id")) is int and pair["repo_round_id"] == round_id
                     and pair.get("repo_execution_order") == expected_order, "performance pairs lack alternating complete rounds")
            used.extend([pair["repo_baseline_log"], pair["repo_candidate_log"]])
            for role in expected_order:
                execution_identity[pair["repo_" + role + "_log"]] = (role, round_id, expected_order.index(role))
        used.extend(perf["repo_warmup_logs"])
        for position, artifact_id in enumerate(perf["repo_warmup_logs"]):
            execution_identity[artifact_id] = (["baseline", "candidate"][position], -1, position)
        _require(len(used) == len(set(used)), "performance samples reuse the same log")
        all_logs = {artifact_id for artifact_id, record in records.items()
                    if record.get("repo_role") == "performance-log" and record.get("repo_run_id") == run_id}
        _require(all_logs == set(used), "performance logs were omitted; failed or slow executions must remain visible")
        for artifact_id in used:
            _require(records[artifact_id].get("repo_role") == "performance-log", "performance artifact has the wrong role")
            log = paths[artifact_id].read_text(errors="replace")
            executions = re.findall(r"^MF_REPO_EXECUTION (\{[^\n]+\})$", log, re.MULTILINE)
            _require(len(executions) == 1, "performance log has no unique execution diagnostics")
            execution = json.loads(executions[0])
            role, round_id, position = execution_identity[artifact_id]
            backend_ids = [artifact_id for artifact_id, record in records.items()
                           if record.get("repo_role") == "backend" and record.get("repo_run_id") == run_id]
            _require(len(backend_ids) == 1, "candidate backend identity is missing or ambiguous")
            expected_backend = perf["repo_baseline_backend"] if role == "baseline" else backend_ids[0]
            _require(execution.get("repo_backend_digest") == records[expected_backend]["repo_digest"]
                     and execution.get("repo_round_id") == str(round_id) and execution.get("repo_order") == str(position),
                     "performance execution backend or round identity differs")
            _require(execution.get("repo_run_id") in run_ids and execution.get("repo_head_revision") == run_measurements[0]["repo_head_revision"]
                     and execution.get("repo_environment_digest") == run_measurements[0]["repo_environment_digest"]
                     and execution.get("repo_policy_digest") == repo_policy_digest(policy), "stale performance execution")
            _require(type(execution.get("repo_exit_code")) is int and execution["repo_exit_code"] == 0
                     and execution.get("repo_timeout") is False and execution.get("repo_gpu_reset") is False,
                     "performance execution failed, timed out, reset or lacks diagnostics")
            _number(execution.get("repo_elapsed_ns"), "process duration", positive=True)
            _require(execution.get("repo_command") == perf.get("repo_argv") and bool(perf.get("repo_argv")), "performance command differs from workload")
            _require(execution.get("repo_weights_mode") == "w4", "performance comparison changed the W4 quantization mode")
            _validate_gpu_health(execution)
        _validate_performance_baseline(root, perf, paths, records, policy, policy_root or root,
                                       run_measurements[0]["repo_head_revision"], run_measurements[0]["repo_environment_digest"])
        for artifact_id in perf["repo_warmup_logs"]:
            rate(artifact_id)
        baselines = [rate(pair["repo_baseline_log"]) for pair in pairs]
        candidates = [rate(pair["repo_candidate_log"]) for pair in pairs]
        ratio = statistics.median(candidates) / statistics.median(baselines)
        interval = _interval(list(zip(baselines, candidates)),
                             lambda rows: statistics.median(row[1] for row in rows) / statistics.median(row[0] for row in rows))
        _accept_ratio(ratio, interval, policy["repo_min_throughput_ratio"], "decode throughput")
        if "repo_min_decode_rate" in policy:
            _require(all(value > policy["repo_min_decode_rate"] for value in candidates),
                     f"every sustained decode sample must exceed {policy['repo_min_decode_rate']:g} tokens/s")
        computed.update(repo_baseline_rates=baselines, repo_candidate_rates=candidates,
                        repo_throughput_ratio=ratio, repo_throughput_interval=interval)
    if "teardown" in kinds:
        result = kinds["teardown"]
        probe_id = result.get("repo_lock_probe")
        _require(probe_id in paths, "GPU lock teardown raw probe is missing")
        probe = json.loads(paths[probe_id].read_text())
        _require(probe.get("repo_exit_code") == 17 and probe.get("repo_owner_exit_code") == 23 and probe.get("repo_reacquired") is True,
                 "GPU lock/abnormal-exit teardown is unverified")
        execution_logs = result.get("repo_execution_logs")
        expected_logs = {identity for identity, record in records.items()
                         if record.get("repo_role") in {"performance-log", "quality-log", "parity-log"}
                         and record.get("repo_run_id") == run_id}
        _require(sum(r.get("repo_role") == "quality-log" and r.get("repo_run_id") == run_id for r in records.values()) == (2 if check_id == "serving-baseline" else 1),
                 "teardown omitted quality execution evidence")
        if check_id == "w4a16-route":
            _require(sum(r.get("repo_role") == "parity-log" and r.get("repo_run_id") == run_id for r in records.values()) == 1,
                     "teardown omitted parity execution evidence")
        _require(isinstance(execution_logs, list) and bool(execution_logs) and len(set(execution_logs)) == len(execution_logs)
                 and set(execution_logs) == expected_logs, "teardown omitted execution logs")
        for identity in execution_logs:
            matches = re.findall(r"^MF_REPO_EXECUTION (\{[^\n]+\})$", paths[identity].read_text(errors="replace"), re.MULTILINE)
            _require(len(matches) == 1, "teardown lacks unique execution diagnostics")
            execution = json.loads(matches[0])
            _require(execution.get("repo_exit_code") == 0 and execution.get("repo_timeout") is False
                     and execution.get("repo_gpu_reset") is False, "teardown execution failed or reset")
            _require(execution.get("repo_run_id") in run_ids and execution.get("repo_head_revision") == run_measurements[0]["repo_head_revision"]
                     and execution.get("repo_environment_digest") == run_measurements[0]["repo_environment_digest"]
                     and execution.get("repo_policy_digest") == repo_policy_digest(policy), "stale teardown execution")
            _validate_gpu_health(execution)
    if "traffic" in kinds:
        result = kinds["traffic"]
        _require(_number(result.get("repo_intermediate_dram_bytes"), "intermediate DRAM traffic") == 0,
                 "FFN intermediate DRAM traffic was not eliminated")
    if "kfd-driver-repair" in kinds:
        kfd = kinds["kfd-driver-repair"]
        _require(isinstance(kfd, dict) and bool(kfd), "kfd-driver-repair observation must be a non-empty object")
        _require(kfd.get("repo_status") == "passed", "kfd-driver-repair observation failed")
        _require(kfd.get("repo_wedged_recovery") is True,
                 "kfd-driver-repair wedged queue recovery must be verified")
        aql_cap = _integer(kfd.get("repo_aql_queue_capacity"), "AQL queue capacity", positive=True)
        _require(aql_cap >= 64, "kfd-driver-repair requires valid AQL queue capacity >= 64")
        sig_cap = _integer(kfd.get("repo_signal_pool_capacity"), "signal pool capacity", positive=True)
        _require(sig_cap >= 64, "kfd-driver-repair requires valid signal pool capacity >= 64")
        ring_wrap = _integer(kfd.get("repo_ring_wrap_dispatches"), "ring wrap dispatches", positive=True)
        _require(ring_wrap >= 500, "kfd-driver-repair requires at least 500 ring wrap dispatches")
        _require(ring_wrap > aql_cap, f"kfd-driver-repair ring wrap dispatches ({ring_wrap}) must exceed AQL queue capacity ({aql_cap})")
        _require(ring_wrap > sig_cap, f"kfd-driver-repair ring wrap dispatches ({ring_wrap}) must exceed signal pool capacity ({sig_cap})")
        concurrent = _integer(kfd.get("repo_concurrent_dispatches"), "concurrent dispatches", positive=True)
        _require(concurrent >= 500, "kfd-driver-repair requires at least 500 concurrent dispatches")
        kernarg_wrap = _integer(kfd.get("repo_kernarg_wrap_dispatches"), "kernarg wrap dispatches", positive=True)
        _require(kernarg_wrap >= 1000, "kfd-driver-repair requires at least 1000 kernarg wrap dispatches")
        rounds = _integer(kfd.get("repo_prefill_rounds"), "prefill rounds", positive=True)
        _require(rounds >= 20, "kfd-driver-repair requires at least 20 prefill rounds")
        kernarg_bytes = _integer(kfd.get("repo_kernarg_allocated_bytes"), "kernarg allocated bytes", positive=True)
        _require(kernarg_bytes >= 4 * 1024 * 1024, "kfd-driver-repair requires kernarg allocated bytes to exceed 4MB ring")
        wrap_events = _integer(kfd.get("repo_kernarg_wrap_events"), "kernarg wrap events", positive=True)
        _require(wrap_events >= 1, "kfd-driver-repair requires at least 1 actual kernarg wrap event")
        completed = _integer(kfd.get("repo_completed_dispatches"), "completed dispatches", positive=True)
        _require(completed >= 1000, "kfd-driver-repair requires at least 1000 completed dispatches")
        _require(completed >= ring_wrap, "kfd-driver-repair completed dispatches cannot be less than ring wrap dispatches")
        computed.update(
            repo_kfd_status="passed",
            repo_ring_wrap_dispatches=kfd["repo_ring_wrap_dispatches"],
            repo_concurrent_dispatches=kfd["repo_concurrent_dispatches"],
            repo_kernarg_wrap_dispatches=kfd["repo_kernarg_wrap_dispatches"],
            repo_prefill_rounds=kfd["repo_prefill_rounds"],
            repo_wedged_recovery=True,
            repo_aql_queue_capacity=kfd["repo_aql_queue_capacity"],
            repo_signal_pool_capacity=kfd["repo_signal_pool_capacity"],
            repo_kernarg_allocated_bytes=kfd["repo_kernarg_allocated_bytes"],
            repo_kernarg_wrap_events=kfd["repo_kernarg_wrap_events"],
            repo_completed_dispatches=kfd["repo_completed_dispatches"],
        )
    if "kfd-submit-overhead" in kinds:
        computed.update(_validate_kfd_submit_overhead(kinds, policy, records, paths, run_measurements[0], root=root))
    if check_id == "memory-bandwidth":
        computed.update(_validate_bandwidth(kinds, policy, records, paths, run_measurements[0]))
    if check_id == "compute-throughput":
        computed.update(_validate_compute_throughput(kinds, policy, records, paths, run_measurements[0]))
    for measurement in run_measurements:
        for key, value in measurement.get("repo_claimed_results", {}).items():
            _require(key in computed, f"unverifiable result declaration: {key}")
            if isinstance(computed[key], (int, float)):
                _require(math.isclose(_number(value, key), computed[key], rel_tol=1e-8, abs_tol=1e-10), f"result declaration contradicts raw data: {key}")
            else:
                _require(value == computed[key], f"result declaration contradicts raw data: {key}")
    return computed


__all__ = ["RepoMeasurementError", "repo_file_digest", "repo_policy_digest", "repo_command_digest", "repo_artifact_record", "repo_validate_measurements", "repo_configuration_order", "repo_serving_workload", "_percentile"]

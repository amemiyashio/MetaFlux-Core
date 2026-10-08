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
import statistics
from typing import Any, Mapping, Sequence

from .repo_policy import load_repo_acceptance_policy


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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RepoMeasurementError(message)


def repo_validate_measurements(root: Path, check_id: str, artifacts: Sequence[Mapping], measurements: Sequence[Mapping],
                               *, expected_head: str | None = None, expected_environment: str | None = None,
                               policy_root: Path | None = None, expected_run: str | None = None) -> dict:
    policy = load_repo_acceptance_policy(check_id, policy_root or root)
    if policy is None:
        return {}
    relevant = [m for m in measurements if m.get("repo_check_id") == check_id]
    _require(bool(relevant), f"{check_id}: required raw measurements are missing")
    records = {}
    paths = {}
    for artifact in artifacts:
        if artifact.get("repo_check_id") != check_id:
            continue
        artifact_id = artifact.get("repo_id")
        _require(isinstance(artifact_id, str) and artifact_id not in records, "duplicate or invalid artifact ID")
        path = (root / artifact.get("repo_path", "")).resolve()
        _require(path.is_relative_to(root.resolve()) and path.is_file(), f"artifact missing or outside workspace: {artifact_id}")
        _require(repo_file_digest(path) == artifact.get("repo_digest"), f"artifact digest mismatch: {artifact_id}")
        _require(path.stat().st_size == artifact.get("repo_size"), f"artifact size mismatch: {artifact_id}")
        records[artifact_id], paths[artifact_id] = artifact, path
    kinds = {}
    run_ids = set()
    computed = {"repo_check_id": check_id, "repo_policy_digest": repo_policy_digest(policy)}
    for measurement in relevant:
        raw_id = measurement.get("repo_raw_artifact_id")
        _require(raw_id in records and records[raw_id].get("repo_role") == "raw-result", "raw measurement artifact is missing")
        raw = json.loads(paths[raw_id].read_text())
        run_id = measurement.get("repo_run_id")
        _require(isinstance(run_id, str) and bool(run_id), "measurement run ID is missing")
        if expected_run is not None:
            _require(run_id == expected_run, "stale check invocation")
        run_ids.add(run_id)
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
        for kind, result in raw.get("repo_observations", {}).items():
            _require(kind not in kinds, f"duplicate observation kind: {kind}")
            kinds[kind] = result
    # Multiple tests may contribute to one check, but only one controlled check
    # invocation may supply its current measurement bundle.
    _require(len(run_ids) == 1, "mixed measurement runs")
    _require(set(policy["repo_required_kinds"]) <= kinds.keys(),
             "required observation kinds missing: " + ", ".join(sorted(set(policy["repo_required_kinds"]) - kinds.keys())))
    if "boundary" in kinds:
        rows = kinds["boundary"]
        required = {"unaligned-k", "unaligned-n", "batch-3d", "batch-4d", "activation-type", "activation-stride", "output-stride", "zero-rows"}
        _require(required <= {row.get("repo_case") for row in rows}, "boundary coverage is incomplete")
        for row in rows:
            _require(row.get("repo_control_accepted") is True and row.get("repo_rejected") is True,
                     "boundary test lacks an accepted legal control")
            _require(bool(row.get("repo_expected_reason")) and row["repo_expected_reason"] == row.get("repo_actual_reason"),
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
        reference_doc = json.loads(paths[reference_id].read_text())
        candidate_doc = json.loads(paths[candidate_id].read_text())
        reference, candidate = reference_doc["repo_nll"], candidate_doc["repo_nll"]
        _require(reference_doc["repo_predicted_tokens"] == candidate_doc["repo_predicted_tokens"], "quality scored different tokens")
        _require(len(reference) == len(candidate) and len(reference) >= policy["repo_min_quality_tokens"], "quality token coverage is incomplete")
        _require(len(reference_doc["repo_predicted_tokens"]) == len(reference), "quality token count differs from NLL count")
        tokens_id = next(raw["repo_inputs"]["tokens"] for measurement in relevant
                         for raw in [json.loads(paths[measurement["repo_raw_artifact_id"]].read_text())])
        token_ids = [int(value) for value in paths[tokens_id].read_text().split()]
        predicted = [token_ids[start + i + 1] for start in range(0, len(token_ids) - 511, 512) for i in range(511)]
        _require(predicted == reference_doc["repo_predicted_tokens"], "quality token sequence differs from pinned tokens")
        ref_mean = statistics.fmean(_number(value, "reference NLL") for value in reference)
        candidate_mean = statistics.fmean(_number(value, "candidate NLL") for value in candidate)
        _require(ref_mean >= 0 and candidate_mean >= 0, "negative cross-entropy")
        delta = candidate_mean - ref_mean
        _require(delta <= math.log(policy["repo_max_quality_ratio"]), "perplexity degradation exceeds 3%")
        computed["repo_quality_ratio"] = math.exp(delta)
    if "route" in kinds:
        route = kinds["route"]
        target, dispatched, fallback = (route.get(key) for key in ("repo_target_ops", "repo_w4_dispatches", "repo_fallbacks"))
        _require(all(isinstance(value, int) and not isinstance(value, bool) for value in (target, dispatched, fallback)), "route counters are missing")
        _require(target > 0 and dispatched == target and fallback == 0, "declared supported W4 route is incomplete or falls back")
    if "performance" in kinds:
        perf = kinds["performance"]
        pairs = perf.get("repo_pairs", [])
        _require(len(pairs) >= policy["repo_min_performance_pairs"], "five paired performance samples are required")
        model_artifacts = perf.get("repo_model_artifacts", [])
        _require(bool(model_artifacts), "performance workload has no model shard artifacts")
        baseline_backend = perf.get("repo_baseline_backend")
        _require(baseline_backend in records and records[baseline_backend].get("repo_role") == "baseline-backend",
                 "performance workload has no baseline backend artifact")
        for artifact_id in model_artifacts:
            _require(artifact_id in records and records[artifact_id].get("repo_role") == "model",
                     "performance workload is missing a model shard artifact")
        _require(len(perf.get("repo_warmup_logs", [])) >= 2, "both backends require warmup")
        def rate(artifact_id):
            _require(artifact_id in records and records[artifact_id].get("repo_run_id") in run_ids, "performance log is missing or stale")
            matches = re.findall(r"Generation:\s*([0-9.eE+\-]+)", paths[artifact_id].read_text(errors="replace"))
            _require(bool(matches), "raw log has no generation rate")
            return _number(float(matches[-1]), "generation rate", positive=True)
        used = []
        for pair in pairs:
            used.extend([pair["repo_baseline_log"], pair["repo_candidate_log"]])
        used.extend(perf["repo_warmup_logs"])
        _require(len(used) == len(set(used)), "performance samples reuse the same log")
        baselines = [rate(pair["repo_baseline_log"]) for pair in pairs]
        candidates = [rate(pair["repo_candidate_log"]) for pair in pairs]
        ratio = statistics.median(candidates) / statistics.median(baselines)
        _require(ratio >= policy["repo_min_throughput_ratio"], "decode throughput regression exceeds 3%")
        if "repo_min_decode_rate" in policy:
            _require(all(value > policy["repo_min_decode_rate"] for value in candidates), "sustained decode must exceed 50 tokens/s")
        computed.update(repo_baseline_rates=baselines, repo_candidate_rates=candidates, repo_throughput_ratio=ratio)
    if "teardown" in kinds:
        result = kinds["teardown"]
        probe_id = result.get("repo_lock_probe")
        _require(probe_id in paths, "GPU lock teardown raw probe is missing")
        probe = json.loads(paths[probe_id].read_text())
        _require(probe.get("repo_exit_code") == 17 and probe.get("repo_reacquired") is True,
                 "GPU lock/abnormal-exit teardown is unverified")
        _require(bool(result.get("repo_exit_codes")) and all(code == 0 for code in result["repo_exit_codes"]), "GPU execution did not exit cleanly")
    if "traffic" in kinds:
        result = kinds["traffic"]
        _require(_number(result.get("repo_intermediate_dram_bytes"), "intermediate DRAM traffic") == 0,
                 "FFN intermediate DRAM traffic was not eliminated")
    for measurement in relevant:
        for key, value in measurement.get("repo_claimed_results", {}).items():
            _require(key in computed, f"unverifiable result declaration: {key}")
            if isinstance(computed[key], (int, float)):
                _require(math.isclose(_number(value, key), computed[key], rel_tol=1e-8, abs_tol=1e-10), f"result declaration contradicts raw data: {key}")
            else:
                _require(value == computed[key], f"result declaration contradicts raw data: {key}")
    return computed


__all__ = ["RepoMeasurementError", "repo_file_digest", "repo_policy_digest", "repo_artifact_record", "repo_validate_measurements"]

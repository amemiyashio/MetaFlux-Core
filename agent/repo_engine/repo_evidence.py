"""Execution repo_evidence aggregation for harness repo_checks."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from .repo_context import RepoCheckSpec
from .repo_write_boundary import repo_boundary_command


REPO_RESULT_STATUSES = frozenset({"passed", "failed", "skipped", "error", "timeout"})


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _command_argv(value: RepoCheckSpec | "RepoCheckResult" | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, (RepoCheckSpec, RepoCheckResult)):
        return tuple(value.repo_argv)
    return tuple(str(item) for item in value)


def _resolve_command(command: str, cwd: str | Path | None = None) -> Path | None:
    candidate = Path(command)
    if candidate.is_absolute() or "/" in command:
        if not candidate.is_absolute() and cwd is not None:
            candidate = Path(cwd) / candidate
        try:
            resolved = candidate.resolve()
        except OSError:
            return None
        return resolved if resolved.is_file() else None
    resolved = shutil.which(command)
    if not resolved:
        return None
    try:
        return Path(resolved).resolve()
    except OSError:
        return Path(resolved)


def repo_toolchain_identity(
    repo_checks: Iterable[RepoCheckSpec | "RepoCheckResult" | Sequence[str]],
    *,
    cwd: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect a stable, non-secret identity for tools used by repo_checks.

    The identity records command lines, resolved executable paths and file
    repo_metadata.  It deliberately omits the complete environment, which can
    contain credentials.  Callers may pass an explicit environment mapping
    when they need a reproducible subset for a custom runner.
    """

    commands = sorted({repo_argv[0] for repo_argv in (_command_argv(item) for item in repo_checks) if repo_argv})
    executable_records: list[dict[str, Any]] = []
    for command in commands:
        path = _resolve_command(command, cwd)
        record: dict[str, Any] = {"command": command, "path": str(path) if path else None}
        if path is not None:
            try:
                stat = path.stat()
                record.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            except OSError:
                record.update({"size": None, "mtime_ns": None})
        executable_records.append(record)
    env = environment if environment is not None else os.environ
    env_keys = ("PATH", "CC", "CXX", "CFLAGS", "CXXFLAGS", "CUDA_HOME", "CUDA_PATH", "NIX_STORE")
    relevant_environment = {key: env[key] for key in env_keys if key in env}
    return {
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "executable": str(Path(sys.executable).resolve()),
        },
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "commands": executable_records,
        "environment": relevant_environment,
    }


def compute_repo_toolchain_digest(
    repo_checks: Iterable[RepoCheckSpec | "RepoCheckResult" | Sequence[str]],
    *,
    cwd: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> str:
    """Hash the toolchain identity for a set of check commands."""

    return _digest(repo_toolchain_identity(repo_checks, cwd=cwd, environment=environment))



def repo_collect_check_metadata(outputs: Iterable[str]) -> dict[str, Any]:
    """Collect measurement sections from captured, successful check output.

    A producer emits a JSON object with repo_metadata. No command output
    creates a measurement implicitly, and execution/control identities are
    never accepted from it.
    """
    metadata: dict[str, Any] = {}
    for output in outputs:
        try:
            documents = [json.loads(output)]
        except (ValueError, TypeError):
            documents = []
            for line in output.splitlines():
                try:
                    documents.append(json.loads(line))
                except ValueError:
                    continue
        for document in documents:
            if not isinstance(document, dict) or "repo_metadata" not in document:
                continue
            sections = document["repo_metadata"]
            if not isinstance(sections, dict):
                raise ValueError("check repo_metadata must be an object")
            for name in ("benchmark", "hardware", "qualification"):
                if name not in sections:
                    continue
                value = sections[name]
                if not isinstance(value, dict):
                    raise ValueError(f"check measurement {name} must be an object")
                if name in metadata and metadata[name] != value:
                    raise ValueError(f"conflicting check measurement: {name}")
                metadata[name] = value
    return metadata

def repo_collect_check_records(outputs: Iterable[str]) -> tuple[list[dict], list[dict]]:
    artifacts, measurements = [], []
    for output in outputs:
        try:
            documents = [json.loads(output)]
        except ValueError:
            documents = []
            for line in output.splitlines():
                try:
                    documents.append(json.loads(line))
                except ValueError:
                    continue
        for document in documents:
            if not isinstance(document, dict):
                continue
            for key, target in (("repo_artifacts", artifacts), ("repo_measurements", measurements)):
                values = document.get(key, [])
                if not isinstance(values, list) or not all(isinstance(value, dict) for value in values):
                    raise ValueError(f"{key} must be an array of records")
                target.extend(values)
    return artifacts, measurements


@dataclass(frozen=True)
class RepoCheckResult:
    repo_id: str
    repo_argv: tuple[str, ...]
    repo_status: str
    repo_returncode: int | None = None
    repo_stdout: str = ""
    repo_stderr: str = ""
    repo_duration_ms: int = 0
    repo_optional: bool = False

    def __post_init__(self) -> None:
        if self.repo_status not in REPO_RESULT_STATUSES:
            raise ValueError(f"unknown check repo_status: {self.repo_status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "repo_argv": list(self.repo_argv),
            "repo_status": self.repo_status,
            "repo_returncode": self.repo_returncode,
            "repo_stdout": self.repo_stdout,
            "repo_stderr": self.repo_stderr,
            "repo_duration_ms": self.repo_duration_ms,
            "repo_optional": self.repo_optional,
        }


@dataclass(frozen=True)
class RepoEvidenceBundle:
    repo_results: tuple[RepoCheckResult, ...] = ()
    repo_base_revision: str | None = None
    repo_head_revision: str | None = None
    repo_content_digest: str | None = None
    repo_toolchain_digest: str | None = None
    repo_shell_profile: str | None = None
    repo_flake_revision: str | None = None
    repo_environment_digest: str | None = None
    repo_baseline_inputs: Mapping[str, Any] | None = None
    repo_metadata: Mapping[str, Any] = field(default_factory=dict)
    repo_artifacts: tuple[Mapping[str, Any], ...] = ()
    repo_measurements: tuple[Mapping[str, Any], ...] = ()

    @property
    def repo_passed(self) -> bool:
        checks_passed = bool(self.repo_results) and all(
            result.repo_status == "passed" or (result.repo_status == "skipped" and result.repo_optional)
            for result in self.repo_results
        )
        bound = self.repo_metadata.get("repo_success_conditions_satisfied")
        return checks_passed and bound is not False and not self.repo_metadata.get("repo_collection_errors")

    @property
    def repo_failed(self) -> bool:
        return any(result.repo_status in {"failed", "error", "timeout"} for result in self.repo_results)

    @property
    def repo_digest(self) -> str:
        """Return the content repo_digest of this bundle, including repo_metadata.

        The repo_digest is derived only from the persisted repo_evidence fields.  It is
        therefore safe to use as the state and delivery reference without
        storing a second copy of the check output in the task state.
        """

        return _digest(self._document())

    def with_metadata(self, values: Mapping[str, Any]) -> "RepoEvidenceBundle":
        """Return a bundle with a persisted repo_metadata overlay.

        Challenge inputs such as benchmark and hardware records are repo_evidence,
        not transient command options.  Merging them here makes them part of
        the canonical repo_evidence repo_digest used by challenge and delivery.
        """

        repo_metadata = dict(self.repo_metadata)
        repo_metadata.update(values)
        return replace(self, repo_metadata=repo_metadata)

    def _document(self) -> dict[str, Any]:
        document = {
            "repo_results": [result.to_dict() for result in self.repo_results],
            "repo_base_revision": self.repo_base_revision,
            "repo_head_revision": self.repo_head_revision,
            "repo_content_digest": self.repo_content_digest,
            "repo_toolchain_digest": self.repo_toolchain_digest,
            "repo_shell_profile": self.repo_shell_profile,
            "repo_flake_revision": self.repo_flake_revision,
            "repo_environment_digest": self.repo_environment_digest,
            "repo_metadata": dict(self.repo_metadata),
            "repo_artifacts": [dict(item) for item in self.repo_artifacts],
            "repo_measurements": [dict(item) for item in self.repo_measurements],
        }
        if self.repo_baseline_inputs is not None:
            document["repo_baseline_inputs"] = dict(self.repo_baseline_inputs)
        return document

    def to_dict(self) -> dict[str, Any]:
        document = self._document()
        document["repo_digest"] = self.repo_digest
        document["repo_passed"] = self.repo_passed
        document["repo_failed"] = self.repo_failed
        return document


def run_repo_check(check: RepoCheckSpec, *, cwd: str, max_output_chars: int = 16_384) -> RepoCheckResult:
    started = datetime.now(timezone.utc)
    try:
        completed = subprocess.run(
            repo_boundary_command(check.repo_argv, cwd=cwd),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=check.repo_timeout_seconds,
            check=False,
        )
        duration = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
        return RepoCheckResult(
            repo_id=check.repo_id,
            repo_argv=check.repo_argv,
            repo_status="passed" if completed.returncode == 0 else "failed",
            repo_returncode=completed.returncode,
            repo_stdout=completed.stdout[-max_output_chars:],
            repo_stderr=completed.stderr[-max_output_chars:],
            repo_duration_ms=duration,
            repo_optional=check.repo_optional,
        )
    except subprocess.TimeoutExpired as error:
        duration = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
        return RepoCheckResult(
            repo_id=check.repo_id,
            repo_argv=check.repo_argv,
            repo_status="timeout",
            repo_stdout=str(error.stdout or "")[-max_output_chars:],
            repo_stderr=str(error.stderr or "")[-max_output_chars:],
            repo_duration_ms=duration,
            repo_optional=check.repo_optional,
        )
    except OSError as error:
        duration = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
        return RepoCheckResult(
            repo_id=check.repo_id,
            repo_argv=check.repo_argv,
            repo_status="error",
            repo_stderr=str(error),
            repo_duration_ms=duration,
            repo_optional=check.repo_optional,
        )


def aggregate_repo_evidence(
    repo_results: Iterable[RepoCheckResult],
    *,
    repo_base_revision: str | None = None,
    repo_head_revision: str | None = None,
    repo_content_digest: str | None = None,
    repo_toolchain_digest: str | None = None,
    repo_shell_profile: str | None = None,
    repo_flake_revision: str | None = None,
    repo_environment_digest: str | None = None,
    repo_baseline_inputs: Mapping[str, Any] | None = None,
    repo_metadata: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
    repo_artifacts: Iterable[Mapping[str, Any]] = (),
    repo_measurements: Iterable[Mapping[str, Any]] = (),
) -> RepoEvidenceBundle:
    normalized = tuple(repo_results)
    ids = [result.repo_id for result in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("check result ids must be unique")
    if repo_toolchain_digest is None:
        repo_toolchain_digest = compute_repo_toolchain_digest(normalized, cwd=cwd)
    return RepoEvidenceBundle(
        repo_results=normalized,
        repo_base_revision=repo_base_revision,
        repo_head_revision=repo_head_revision,
        repo_content_digest=repo_content_digest,
        repo_toolchain_digest=repo_toolchain_digest,
        repo_shell_profile=repo_shell_profile,
        repo_flake_revision=repo_flake_revision,
        repo_environment_digest=repo_environment_digest,
        repo_baseline_inputs=repo_baseline_inputs,
        repo_metadata=dict(repo_metadata or {}),
        repo_artifacts=tuple(repo_artifacts),
        repo_measurements=tuple(repo_measurements),
    )


def repo_evidence_from_dict(value: Mapping[str, Any]) -> RepoEvidenceBundle:
    if not isinstance(value, Mapping):
        raise ValueError("persisted repo_evidence must be a JSON object")
    allowed = {
        "repo_results",
        "repo_artifacts",
        "repo_measurements",
        "repo_base_revision",
        "repo_head_revision",
        "repo_content_digest",
        "repo_toolchain_digest",
        "repo_shell_profile",
        "repo_flake_revision",
        "repo_environment_digest",
        "repo_baseline_inputs",
        "repo_metadata",
        "repo_digest",
        "repo_passed",
        "repo_failed",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError("persisted repo_evidence contains unknown fields: " + ", ".join(str(item) for item in unknown))
    missing = sorted((allowed - {"repo_digest", "repo_baseline_inputs"}) - set(value))
    if missing:
        raise ValueError("persisted repo_evidence is missing fields: " + ", ".join(missing))
    raw_results = value.get("repo_results")
    if not isinstance(raw_results, list):
        raise ValueError("persisted repo_evidence repo_results must be an array")
    repo_metadata = value.get("repo_metadata")
    if not isinstance(repo_metadata, Mapping):
        raise ValueError("persisted repo_evidence repo_metadata must be an object")
    for key in ("repo_artifacts", "repo_measurements"):
        if not isinstance(value[key], list) or not all(isinstance(item, Mapping) for item in value[key]):
            raise ValueError(f"persisted {key} must be an array of records")
    parsed_results: list[RepoCheckResult] = []
    result_fields = {
        "repo_id",
        "repo_argv",
        "repo_status",
        "repo_returncode",
        "repo_stdout",
        "repo_stderr",
        "repo_duration_ms",
        "repo_optional",
    }
    for index, item in enumerate(raw_results):
        if not isinstance(item, Mapping):
            raise ValueError(f"persisted repo_evidence result {index} must be an object")
        unknown_result = sorted(set(item) - result_fields)
        if unknown_result:
            raise ValueError(
                f"persisted repo_evidence result {index} contains unknown fields: "
                + ", ".join(str(field) for field in unknown_result)
            )
        result_id = item.get("repo_id")
        repo_argv = item.get("repo_argv")
        repo_status = item.get("repo_status")
        repo_returncode = item.get("repo_returncode")
        repo_stdout = item.get("repo_stdout")
        repo_stderr = item.get("repo_stderr")
        repo_duration_ms = item.get("repo_duration_ms")
        repo_optional = item.get("repo_optional")
        if not isinstance(result_id, str) or not result_id.strip():
            raise ValueError(f"persisted repo_evidence result {index} id must be a non-empty string")
        if not isinstance(repo_argv, list) or not repo_argv or not all(isinstance(argument, str) and argument for argument in repo_argv):
            raise ValueError(f"persisted repo_evidence result {result_id} repo_argv must be a non-empty string array")
        if not isinstance(repo_status, str) or repo_status not in REPO_RESULT_STATUSES:
            raise ValueError(f"persisted repo_evidence result {result_id} has an invalid repo_status")
        if repo_returncode is not None and (isinstance(repo_returncode, bool) or not isinstance(repo_returncode, int)):
            raise ValueError(f"persisted repo_evidence result {result_id} repo_returncode must be an integer or null")
        if not isinstance(repo_stdout, str) or not isinstance(repo_stderr, str):
            raise ValueError(f"persisted repo_evidence result {result_id} output must be strings")
        if isinstance(repo_duration_ms, bool) or not isinstance(repo_duration_ms, int) or repo_duration_ms < 0:
            raise ValueError(f"persisted repo_evidence result {result_id} repo_duration_ms must be a non-negative integer")
        if not isinstance(repo_optional, bool):
            raise ValueError(f"persisted repo_evidence result {result_id} repo_optional must be boolean")
        parsed_results.append(RepoCheckResult(
            repo_id=result_id,
            repo_argv=tuple(repo_argv),
            repo_status=repo_status,
            repo_returncode=repo_returncode,
            repo_stdout=repo_stdout,
            repo_stderr=repo_stderr,
            repo_duration_ms=repo_duration_ms,
            repo_optional=repo_optional,
        ))
    bundle = aggregate_repo_evidence(
        parsed_results,
        repo_base_revision=value.get("repo_base_revision"),
        repo_head_revision=value.get("repo_head_revision"),
        repo_content_digest=value.get("repo_content_digest"),
        repo_toolchain_digest=value.get("repo_toolchain_digest"),
        repo_shell_profile=value.get("repo_shell_profile"),
        repo_flake_revision=value.get("repo_flake_revision"),
        repo_environment_digest=value.get("repo_environment_digest"),
        repo_baseline_inputs=value.get("repo_baseline_inputs"),
        repo_metadata=repo_metadata,
        repo_artifacts=value["repo_artifacts"],
        repo_measurements=value["repo_measurements"],
    )
    recorded_digest = value.get("repo_digest")
    if not isinstance(recorded_digest, str) or not recorded_digest.strip():
        raise ValueError("persisted repo_evidence requires a repo_digest")
    if recorded_digest != bundle.repo_digest:
        raise ValueError("repo_evidence repo_digest does not match its persisted contents")
    if value.get("repo_passed") is not bundle.repo_passed:
        raise ValueError("persisted repo_evidence repo_passed flag does not match its contents")
    if value.get("repo_failed") is not bundle.repo_failed:
        raise ValueError("persisted repo_evidence repo_failed flag does not match its contents")
    return bundle


@dataclass(frozen=True)
class RepoSuccessConditionResult:
    """Evaluation of one explicit check-result success condition."""

    repo_condition: str
    repo_check_id: str | None
    repo_expected_status: str | None
    repo_actual_status: str | None
    repo_satisfied: bool
    repo_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_condition": self.repo_condition,
            "repo_check_id": self.repo_check_id,
            "repo_expected_status": self.repo_expected_status,
            "repo_actual_status": self.repo_actual_status,
            "repo_satisfied": self.repo_satisfied,
            "repo_reason": self.repo_reason,
        }


_CONDITION_PATTERNS = (
    re.compile(r"^check:(?P<id>[^:=\s]+)(?::|=)(?P<repo_status>[a-z-]+)$"),
    re.compile(r"^check/(?P<id>[^:=\s]+)(?:==|=)(?P<repo_status>[a-z-]+)$"),
    re.compile(r"^check:(?P<id>[^:=\s]+)$"),
    re.compile(r"^(?P<id>[A-Za-z0-9_.-]+)\s+(?:is|==)\s+(?P<repo_status>[a-z-]+)$"),
)


def _parse_success_condition(repo_condition: str) -> tuple[str, str] | None:
    value = repo_condition.strip()
    for pattern in _CONDITION_PATTERNS:
        match = pattern.fullmatch(value)
        if match:
            return match.group("id"), match.groupdict().get("repo_status") or "passed"
    return None


def bind_repo_success_conditions(
    conditions: Iterable[str],
    repo_results: Iterable[RepoCheckResult],
) -> tuple[RepoSuccessConditionResult, ...]:
    """Bind each condition to a concrete check id and observed result.

    Conditions use ``check:<id>`` for a passing check or
    ``check:<id>:<repo_status>`` to name an expected result.  Natural-language
    conditions are retained as unsatisfied findings instead of being silently
    treated as proof.
    """

    by_id = {result.repo_id: result for result in repo_results}
    evaluations: list[RepoSuccessConditionResult] = []
    for condition in conditions:
        if not isinstance(condition, str) or not condition.strip():
            evaluations.append(RepoSuccessConditionResult(str(condition), None, None, None, False, "condition is empty"))
            continue
        parsed = _parse_success_condition(condition)
        if parsed is None:
            evaluations.append(
                RepoSuccessConditionResult(
                    condition,
                    None,
                    None,
                    None,
                    False,
                    "condition must use check:<id> or check:<id>:<repo_status>",
                )
            )
            continue
        check_id, expected = parsed
        result = by_id.get(check_id)
        actual = result.repo_status if result is not None else None
        if expected not in REPO_RESULT_STATUSES:
            evaluations.append(
                RepoSuccessConditionResult(condition, check_id, expected, actual, False, f"unknown expected repo_status: {expected}")
            )
            continue
        if result is None:
            evaluations.append(RepoSuccessConditionResult(condition, check_id, expected, None, False, "check result is missing"))
            continue
        evaluations.append(
            RepoSuccessConditionResult(
                condition,
                check_id,
                expected,
                actual,
                actual == expected,
                "matched" if actual == expected else f"expected {expected}, observed {actual}",
            )
        )
    return tuple(evaluations)


def repo_success_conditions_satisfied(
    conditions: Iterable[str],
    repo_results: Iterable[RepoCheckResult],
) -> bool:
    """Return true only when every declared condition binds and matches."""

    evaluations = bind_repo_success_conditions(conditions, repo_results)
    return bool(evaluations) and all(item.repo_satisfied for item in evaluations)


def bind_repo_success_conditions_to_evidence(
    bundle: RepoEvidenceBundle,
    conditions: Iterable[str],
) -> RepoEvidenceBundle:
    """Attach condition evaluations to repo_evidence and make them affect ``repo_passed``."""

    evaluations = bind_repo_success_conditions(conditions, bundle.repo_results)
    repo_metadata = dict(bundle.repo_metadata)
    repo_metadata["repo_success_conditions"] = [item.to_dict() for item in evaluations]
    repo_metadata["repo_success_conditions_satisfied"] = bool(evaluations) and all(item.repo_satisfied for item in evaluations)
    return replace(bundle, repo_metadata=repo_metadata)


__all__ = [
    "RepoCheckResult",
    "RepoEvidenceBundle",
    "REPO_RESULT_STATUSES",
    "RepoSuccessConditionResult",
    "aggregate_repo_evidence",
    "bind_repo_success_conditions",
    "bind_repo_success_conditions_to_evidence",
    "compute_repo_toolchain_digest",
    "repo_collect_check_metadata",
    "repo_evidence_from_dict",
    "run_repo_check",
    "repo_success_conditions_satisfied",
    "repo_toolchain_identity",
]

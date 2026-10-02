"""Execution evidence aggregation for harness checks."""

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

from .context import CheckSpec


RESULT_STATUSES = frozenset({"passed", "failed", "skipped", "error", "timeout"})


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _command_argv(value: CheckSpec | "CheckResult" | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, (CheckSpec, CheckResult)):
        return tuple(value.argv)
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


def toolchain_identity(
    checks: Iterable[CheckSpec | "CheckResult" | Sequence[str]],
    *,
    cwd: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect a stable, non-secret identity for tools used by checks.

    The identity records command lines, resolved executable paths and file
    metadata.  It deliberately omits the complete environment, which can
    contain credentials.  Callers may pass an explicit environment mapping
    when they need a reproducible subset for a custom runner.
    """

    commands = sorted({argv[0] for argv in (_command_argv(item) for item in checks) if argv})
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


def compute_toolchain_digest(
    checks: Iterable[CheckSpec | "CheckResult" | Sequence[str]],
    *,
    cwd: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> str:
    """Hash the toolchain identity for a set of check commands."""

    return _digest(toolchain_identity(checks, cwd=cwd, environment=environment))


@dataclass(frozen=True)
class CheckResult:
    id: str
    argv: tuple[str, ...]
    status: str
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    optional: bool = False

    def __post_init__(self) -> None:
        if self.status not in RESULT_STATUSES:
            raise ValueError(f"unknown check status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "argv": list(self.argv),
            "status": self.status,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class EvidenceBundle:
    results: tuple[CheckResult, ...] = ()
    base_revision: str | None = None
    head_revision: str | None = None
    content_digest: str | None = None
    toolchain_digest: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        checks_passed = bool(self.results) and all(
            result.status == "passed" or (result.status == "skipped" and result.optional)
            for result in self.results
        )
        bound = self.metadata.get("success_conditions_satisfied")
        return checks_passed and bound is not False

    @property
    def failed(self) -> bool:
        return any(result.status in {"failed", "error", "timeout"} for result in self.results)

    @property
    def digest(self) -> str:
        """Return the content digest of this bundle, including metadata.

        The digest is derived only from the persisted evidence fields.  It is
        therefore safe to use as the state and delivery reference without
        storing a second copy of the check output in the task state.
        """

        return _digest(self._document())

    def with_metadata(self, values: Mapping[str, Any]) -> "EvidenceBundle":
        """Return a bundle with a persisted metadata overlay.

        Challenge inputs such as benchmark and hardware records are evidence,
        not transient command options.  Merging them here makes them part of
        the canonical evidence digest used by challenge and delivery.
        """

        metadata = dict(self.metadata)
        metadata.update(values)
        return replace(self, metadata=metadata)

    def _document(self) -> dict[str, Any]:
        return {
            "results": [result.to_dict() for result in self.results],
            "base_revision": self.base_revision,
            "head_revision": self.head_revision,
            "content_digest": self.content_digest,
            "toolchain_digest": self.toolchain_digest,
            "metadata": dict(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        document = self._document()
        document["digest"] = self.digest
        document["passed"] = self.passed
        document["failed"] = self.failed
        return document


def run_check(check: CheckSpec, *, cwd: str, max_output_chars: int = 16_384) -> CheckResult:
    started = datetime.now(timezone.utc)
    try:
        completed = subprocess.run(
            list(check.argv),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=check.timeout_seconds,
            check=False,
        )
        duration = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
        return CheckResult(
            id=check.id,
            argv=check.argv,
            status="passed" if completed.returncode == 0 else "failed",
            returncode=completed.returncode,
            stdout=completed.stdout[-max_output_chars:],
            stderr=completed.stderr[-max_output_chars:],
            duration_ms=duration,
            optional=check.optional,
        )
    except subprocess.TimeoutExpired as error:
        duration = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
        return CheckResult(
            id=check.id,
            argv=check.argv,
            status="timeout",
            stdout=str(error.stdout or "")[-max_output_chars:],
            stderr=str(error.stderr or "")[-max_output_chars:],
            duration_ms=duration,
            optional=check.optional,
        )
    except OSError as error:
        duration = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
        return CheckResult(
            id=check.id,
            argv=check.argv,
            status="error",
            stderr=str(error),
            duration_ms=duration,
            optional=check.optional,
        )


def aggregate_evidence(
    results: Iterable[CheckResult],
    *,
    base_revision: str | None = None,
    head_revision: str | None = None,
    content_digest: str | None = None,
    toolchain_digest: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> EvidenceBundle:
    normalized = tuple(results)
    ids = [result.id for result in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("check result ids must be unique")
    if toolchain_digest is None:
        toolchain_digest = compute_toolchain_digest(normalized, cwd=cwd)
    return EvidenceBundle(
        results=normalized,
        base_revision=base_revision,
        head_revision=head_revision,
        content_digest=content_digest,
        toolchain_digest=toolchain_digest,
        metadata=dict(metadata or {}),
    )


def evidence_from_dict(value: Mapping[str, Any]) -> EvidenceBundle:
    if not isinstance(value, Mapping):
        raise ValueError("persisted evidence must be a JSON object")
    allowed = {
        "results",
        "base_revision",
        "head_revision",
        "content_digest",
        "toolchain_digest",
        "metadata",
        "digest",
        "passed",
        "failed",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError("persisted evidence contains unknown fields: " + ", ".join(str(item) for item in unknown))
    missing = sorted((allowed - {"digest"}) - set(value))
    if missing:
        raise ValueError("persisted evidence is missing fields: " + ", ".join(missing))
    raw_results = value.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("persisted evidence results must be an array")
    metadata = value.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("persisted evidence metadata must be an object")
    parsed_results: list[CheckResult] = []
    result_fields = {
        "id",
        "argv",
        "status",
        "returncode",
        "stdout",
        "stderr",
        "duration_ms",
        "optional",
    }
    for index, item in enumerate(raw_results):
        if not isinstance(item, Mapping):
            raise ValueError(f"persisted evidence result {index} must be an object")
        unknown_result = sorted(set(item) - result_fields)
        if unknown_result:
            raise ValueError(
                f"persisted evidence result {index} contains unknown fields: "
                + ", ".join(str(field) for field in unknown_result)
            )
        result_id = item.get("id")
        argv = item.get("argv")
        status = item.get("status")
        returncode = item.get("returncode")
        stdout = item.get("stdout")
        stderr = item.get("stderr")
        duration_ms = item.get("duration_ms")
        optional = item.get("optional")
        if not isinstance(result_id, str) or not result_id.strip():
            raise ValueError(f"persisted evidence result {index} id must be a non-empty string")
        if not isinstance(argv, list) or not argv or not all(isinstance(argument, str) and argument for argument in argv):
            raise ValueError(f"persisted evidence result {result_id} argv must be a non-empty string array")
        if not isinstance(status, str) or status not in RESULT_STATUSES:
            raise ValueError(f"persisted evidence result {result_id} has an invalid status")
        if returncode is not None and (isinstance(returncode, bool) or not isinstance(returncode, int)):
            raise ValueError(f"persisted evidence result {result_id} returncode must be an integer or null")
        if not isinstance(stdout, str) or not isinstance(stderr, str):
            raise ValueError(f"persisted evidence result {result_id} output must be strings")
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms < 0:
            raise ValueError(f"persisted evidence result {result_id} duration_ms must be a non-negative integer")
        if not isinstance(optional, bool):
            raise ValueError(f"persisted evidence result {result_id} optional must be boolean")
        parsed_results.append(CheckResult(
            id=result_id,
            argv=tuple(argv),
            status=status,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            optional=optional,
        ))
    bundle = aggregate_evidence(
        parsed_results,
        base_revision=value.get("base_revision"),
        head_revision=value.get("head_revision"),
        content_digest=value.get("content_digest"),
        toolchain_digest=value.get("toolchain_digest"),
        metadata=metadata,
    )
    recorded_digest = value.get("digest")
    if not isinstance(recorded_digest, str) or not recorded_digest.strip():
        raise ValueError("persisted evidence requires a digest")
    if recorded_digest != bundle.digest:
        raise ValueError("evidence digest does not match its persisted contents")
    if value.get("passed") is not bundle.passed:
        raise ValueError("persisted evidence passed flag does not match its contents")
    if value.get("failed") is not bundle.failed:
        raise ValueError("persisted evidence failed flag does not match its contents")
    return bundle


@dataclass(frozen=True)
class SuccessConditionResult:
    """Evaluation of one explicit check-result success condition."""

    condition: str
    check_id: str | None
    expected_status: str | None
    actual_status: str | None
    satisfied: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "check_id": self.check_id,
            "expected_status": self.expected_status,
            "actual_status": self.actual_status,
            "satisfied": self.satisfied,
            "reason": self.reason,
        }


_CONDITION_PATTERNS = (
    re.compile(r"^check:(?P<id>[^:=\s]+)(?::|=)(?P<status>[a-z-]+)$"),
    re.compile(r"^check/(?P<id>[^:=\s]+)(?:==|=)(?P<status>[a-z-]+)$"),
    re.compile(r"^check:(?P<id>[^:=\s]+)$"),
    re.compile(r"^(?P<id>[A-Za-z0-9_.-]+)\s+(?:is|==)\s+(?P<status>[a-z-]+)$"),
)


def _parse_success_condition(condition: str) -> tuple[str, str] | None:
    value = condition.strip()
    for pattern in _CONDITION_PATTERNS:
        match = pattern.fullmatch(value)
        if match:
            return match.group("id"), match.groupdict().get("status") or "passed"
    return None


def bind_success_conditions(
    conditions: Iterable[str],
    results: Iterable[CheckResult],
) -> tuple[SuccessConditionResult, ...]:
    """Bind each condition to a concrete check id and observed result.

    Conditions use ``check:<id>`` for a passing check or
    ``check:<id>:<status>`` to name an expected result.  Natural-language
    conditions are retained as unsatisfied findings instead of being silently
    treated as proof.
    """

    by_id = {result.id: result for result in results}
    evaluations: list[SuccessConditionResult] = []
    for condition in conditions:
        if not isinstance(condition, str) or not condition.strip():
            evaluations.append(SuccessConditionResult(str(condition), None, None, None, False, "condition is empty"))
            continue
        parsed = _parse_success_condition(condition)
        if parsed is None:
            evaluations.append(
                SuccessConditionResult(
                    condition,
                    None,
                    None,
                    None,
                    False,
                    "condition must use check:<id> or check:<id>:<status>",
                )
            )
            continue
        check_id, expected = parsed
        result = by_id.get(check_id)
        actual = result.status if result is not None else None
        if expected not in RESULT_STATUSES:
            evaluations.append(
                SuccessConditionResult(condition, check_id, expected, actual, False, f"unknown expected status: {expected}")
            )
            continue
        if result is None:
            evaluations.append(SuccessConditionResult(condition, check_id, expected, None, False, "check result is missing"))
            continue
        evaluations.append(
            SuccessConditionResult(
                condition,
                check_id,
                expected,
                actual,
                actual == expected,
                "matched" if actual == expected else f"expected {expected}, observed {actual}",
            )
        )
    return tuple(evaluations)


def success_conditions_satisfied(
    conditions: Iterable[str],
    results: Iterable[CheckResult],
) -> bool:
    """Return true only when every declared condition binds and matches."""

    evaluations = bind_success_conditions(conditions, results)
    return bool(evaluations) and all(item.satisfied for item in evaluations)


def bind_success_conditions_to_evidence(
    bundle: EvidenceBundle,
    conditions: Iterable[str],
) -> EvidenceBundle:
    """Attach condition evaluations to evidence and make them affect ``passed``."""

    evaluations = bind_success_conditions(conditions, bundle.results)
    metadata = dict(bundle.metadata)
    metadata["success_conditions"] = [item.to_dict() for item in evaluations]
    metadata["success_conditions_satisfied"] = bool(evaluations) and all(item.satisfied for item in evaluations)
    return replace(bundle, metadata=metadata)


__all__ = [
    "CheckResult",
    "EvidenceBundle",
    "RESULT_STATUSES",
    "SuccessConditionResult",
    "aggregate_evidence",
    "bind_success_conditions",
    "bind_success_conditions_to_evidence",
    "compute_toolchain_digest",
    "evidence_from_dict",
    "run_check",
    "success_conditions_satisfied",
    "toolchain_identity",
]

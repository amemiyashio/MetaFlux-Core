"""Execution evidence aggregation for harness checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from .context import CheckSpec


RESULT_STATUSES = frozenset({"passed", "failed", "skipped", "error", "timeout"})


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
        return bool(self.results) and all(
            result.status == "passed" or (result.status == "skipped" and result.optional)
            for result in self.results
        )

    @property
    def failed(self) -> bool:
        return any(result.status in {"failed", "error", "timeout"} for result in self.results)

    def to_dict(self) -> dict[str, Any]:
        document = {
            "results": [result.to_dict() for result in self.results],
            "base_revision": self.base_revision,
            "head_revision": self.head_revision,
            "content_digest": self.content_digest,
            "toolchain_digest": self.toolchain_digest,
            "metadata": dict(self.metadata),
        }
        document["digest"] = _digest(document)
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
) -> EvidenceBundle:
    normalized = tuple(results)
    ids = [result.id for result in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("check result ids must be unique")
    return EvidenceBundle(
        results=normalized,
        base_revision=base_revision,
        head_revision=head_revision,
        content_digest=content_digest,
        toolchain_digest=toolchain_digest,
        metadata=dict(metadata or {}),
    )


def evidence_from_dict(value: Mapping[str, Any]) -> EvidenceBundle:
    results = tuple(
        CheckResult(
            id=item["id"],
            argv=tuple(item.get("argv", [])),
            status=item["status"],
            returncode=item.get("returncode"),
            stdout=item.get("stdout", ""),
            stderr=item.get("stderr", ""),
            duration_ms=item.get("duration_ms", 0),
            optional=item.get("optional", False),
        )
        for item in value.get("results", [])
    )
    return aggregate_evidence(
        results,
        base_revision=value.get("base_revision"),
        head_revision=value.get("head_revision"),
        content_digest=value.get("content_digest"),
        toolchain_digest=value.get("toolchain_digest"),
        metadata=value.get("metadata", {}),
    )

"""Persistent task state for the minimal harness."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .diagnostics import Finding, findings_digest, next_action


STATUSES = frozenset({"ready", "implementing", "checking", "repair-required", "blocked", "delivered"})
STATE_FIELDS = frozenset({
    "status",
    "objective",
    "scope",
    "owner",
    "task_id",
    "next_action",
    "blockers",
    "finding_ids",
    "findings_digest",
    "evidence_digest",
    "base_revision",
    "head_revision",
    "challenge_complete",
})


@dataclass
class WorkState:
    status: str
    objective: str
    scope: tuple[str, ...]
    owner: str
    task_id: str
    next_action: str = "implement"
    blockers: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    finding_ids: tuple[str, ...] = ()
    findings_digest: str | None = None
    evidence_digest: str | None = None
    base_revision: str | None = None
    head_revision: str | None = None
    challenge_complete: bool = False

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown work state: {self.status}")
        if self.findings:
            self.finding_ids = tuple(finding.id for finding in self.findings)
            self.findings_digest = findings_digest(self.findings)
        self.next_action = next_action(self.status, self.findings, self.blockers, self.challenge_complete)

    def to_dict(self) -> dict[str, Any]:
        finding_ids = tuple(finding.id for finding in self.findings) if self.findings else self.finding_ids
        return {
            "status": self.status,
            "objective": self.objective,
            "scope": list(self.scope),
            "owner": self.owner,
            "task_id": self.task_id,
            "next_action": self.next_action,
            "blockers": list(self.blockers),
            "finding_ids": list(finding_ids),
            "findings_digest": self.findings_digest,
            "evidence_digest": self.evidence_digest,
            "base_revision": self.base_revision,
            "head_revision": self.head_revision,
            "challenge_complete": self.challenge_complete,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WorkState":
        if not isinstance(value, dict) or set(value) != STATE_FIELDS:
            raise ValueError("state must use the current canonical field set")
        raw_finding_ids = value.get("finding_ids", [])
        if not isinstance(raw_finding_ids, (list, tuple)) or not all(
            isinstance(item, str) and item.strip() for item in raw_finding_ids
        ):
            raise ValueError("finding_ids must be a list of non-empty strings")
        raw_scope = value.get("scope")
        raw_blockers = value.get("blockers")
        if not isinstance(raw_scope, (list, tuple)) or not all(isinstance(item, str) and item.strip() for item in raw_scope):
            raise ValueError("scope must be a list of non-empty strings")
        if not isinstance(raw_blockers, (list, tuple)) or not all(isinstance(item, str) for item in raw_blockers):
            raise ValueError("blockers must be a list of strings")
        for field_name in ("status", "objective", "owner", "task_id", "next_action"):
            if not isinstance(value.get(field_name), str):
                raise ValueError(f"state {field_name} must be a string")
        if not isinstance(value.get("challenge_complete"), bool):
            raise ValueError("challenge_complete must be boolean")
        for field_name in ("evidence_digest", "base_revision", "head_revision"):
            field_value = value.get(field_name)
            if field_value is not None and not isinstance(field_value, str):
                raise ValueError(f"state {field_name} must be a string or null")
        raw_findings_digest = value.get("findings_digest")
        if raw_findings_digest is not None and (not isinstance(raw_findings_digest, str) or not raw_findings_digest.strip()):
            raise ValueError("findings_digest must be a non-empty string or null")
        if raw_finding_ids and raw_findings_digest is None:
            raise ValueError("finding_ids require a findings_digest")
        state = cls(
            status=value["status"],
            objective=value.get("objective", ""),
            scope=tuple(raw_scope),
            owner=value.get("owner", "project"),
            task_id=value.get("task_id", "task-0001"),
            blockers=list(raw_blockers),
            finding_ids=tuple(raw_finding_ids),
            findings_digest=raw_findings_digest,
            evidence_digest=value.get("evidence_digest"),
            base_revision=value.get("base_revision"),
            head_revision=value.get("head_revision"),
            challenge_complete=bool(value.get("challenge_complete", False)),
        )
        return state


def initial_state(*, objective: str, scope: Iterable[str], owner: str, task_id: str) -> WorkState:
    return WorkState("ready", objective, tuple(scope), owner, task_id)


def load_state(path: Path) -> WorkState:
    return WorkState.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_state(path: Path, state: WorkState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state.to_dict(), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

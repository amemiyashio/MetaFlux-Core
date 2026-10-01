"""Persistent task state for the minimal harness."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .diagnostics import Finding, next_action


STATUSES = frozenset({"ready", "implementing", "checking", "repair-required", "blocked", "delivered"})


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
    evidence: list[dict[str, Any]] = field(default_factory=list)
    base_revision: str | None = None
    head_revision: str | None = None
    challenge_complete: bool = False

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown work state: {self.status}")
        self.next_action = next_action(self.status, self.findings, self.blockers, self.challenge_complete)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "objective": self.objective,
            "scope": list(self.scope),
            "owner": self.owner,
            "task_id": self.task_id,
            "next_action": self.next_action,
            "blockers": list(self.blockers),
            "findings": [finding.to_dict() for finding in self.findings],
            "evidence": list(self.evidence),
            "base_revision": self.base_revision,
            "head_revision": self.head_revision,
            "challenge_complete": self.challenge_complete,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WorkState":
        findings = [Finding.from_dict(item) for item in value.get("findings", [])]
        state = cls(
            status=value["status"],
            objective=value.get("objective", ""),
            scope=tuple(value.get("scope", [])),
            owner=value.get("owner", "project"),
            task_id=value.get("task_id", "task-0001"),
            blockers=list(value.get("blockers", [])),
            findings=findings,
            evidence=list(value.get("evidence", [])),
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

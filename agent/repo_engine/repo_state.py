"""Persistent task state for the minimal harness."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .repo_diagnostics import RepoFinding, repo_findings_digest, repo_next_action


REPO_STATUSES = frozenset({"ready", "implementing", "checking", "repair-required", "blocked", "delivered"})
REPO_STATE_FIELDS = frozenset({
    "repo_status",
    "repo_objective",
    "repo_scope",
    "repo_owner",
    "repo_task_id",
    "repo_next_action",
    "repo_blockers",
    "repo_finding_ids",
    "repo_findings_digest",
    "repo_evidence_digest",
    "repo_base_revision",
    "repo_head_revision",
    "repo_challenge_complete",
})


@dataclass
class RepoWorkState:
    repo_status: str
    repo_objective: str
    repo_scope: tuple[str, ...]
    repo_owner: str
    repo_task_id: str
    repo_next_action: str = "implement"
    repo_blockers: list[str] = field(default_factory=list)
    repo_findings: list[RepoFinding] = field(default_factory=list)
    repo_finding_ids: tuple[str, ...] = ()
    repo_findings_digest: str | None = None
    repo_evidence_digest: str | None = None
    repo_base_revision: str | None = None
    repo_head_revision: str | None = None
    repo_challenge_complete: bool = False

    def __post_init__(self) -> None:
        if self.repo_status not in REPO_STATUSES:
            raise ValueError(f"unknown work state: {self.repo_status}")
        if self.repo_findings:
            self.repo_finding_ids = tuple(finding.repo_id for finding in self.repo_findings)
            self.repo_findings_digest = repo_findings_digest(self.repo_findings)
        self.repo_next_action = repo_next_action(self.repo_status, self.repo_findings, self.repo_blockers, self.repo_challenge_complete)

    def to_dict(self) -> dict[str, Any]:
        repo_finding_ids = tuple(finding.repo_id for finding in self.repo_findings) if self.repo_findings else self.repo_finding_ids
        return {
            "repo_status": self.repo_status,
            "repo_objective": self.repo_objective,
            "repo_scope": list(self.repo_scope),
            "repo_owner": self.repo_owner,
            "repo_task_id": self.repo_task_id,
            "repo_next_action": self.repo_next_action,
            "repo_blockers": list(self.repo_blockers),
            "repo_finding_ids": list(repo_finding_ids),
            "repo_findings_digest": self.repo_findings_digest,
            "repo_evidence_digest": self.repo_evidence_digest,
            "repo_base_revision": self.repo_base_revision,
            "repo_head_revision": self.repo_head_revision,
            "repo_challenge_complete": self.repo_challenge_complete,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RepoWorkState":
        if not isinstance(value, dict) or set(value) != REPO_STATE_FIELDS:
            raise ValueError("state must use the current canonical field set")
        raw_finding_ids = value.get("repo_finding_ids", [])
        if not isinstance(raw_finding_ids, (list, tuple)) or not all(
            isinstance(item, str) and item.strip() for item in raw_finding_ids
        ):
            raise ValueError("repo_finding_ids must be a list of non-empty strings")
        raw_scope = value.get("repo_scope")
        raw_blockers = value.get("repo_blockers")
        if not isinstance(raw_scope, (list, tuple)) or not all(isinstance(item, str) and item.strip() for item in raw_scope):
            raise ValueError("repo_scope must be a list of non-empty strings")
        if not isinstance(raw_blockers, (list, tuple)) or not all(isinstance(item, str) for item in raw_blockers):
            raise ValueError("repo_blockers must be a list of strings")
        for field_name in ("repo_status", "repo_objective", "repo_owner", "repo_task_id", "repo_next_action"):
            if not isinstance(value.get(field_name), str):
                raise ValueError(f"state {field_name} must be a string")
        if not isinstance(value.get("repo_challenge_complete"), bool):
            raise ValueError("repo_challenge_complete must be boolean")
        for field_name in ("repo_evidence_digest", "repo_base_revision", "repo_head_revision"):
            field_value = value.get(field_name)
            if field_value is not None and not isinstance(field_value, str):
                raise ValueError(f"state {field_name} must be a string or null")
        raw_findings_digest = value.get("repo_findings_digest")
        if raw_findings_digest is not None and (not isinstance(raw_findings_digest, str) or not raw_findings_digest.strip()):
            raise ValueError("repo_findings_digest must be a non-empty string or null")
        if raw_finding_ids and raw_findings_digest is None:
            raise ValueError("repo_finding_ids require a repo_findings_digest")
        state = cls(
            repo_status=value["repo_status"],
            repo_objective=value.get("repo_objective", ""),
            repo_scope=tuple(raw_scope),
            repo_owner=value.get("repo_owner", "project"),
            repo_task_id=value.get("repo_task_id", "task-0001"),
            repo_blockers=list(raw_blockers),
            repo_finding_ids=tuple(raw_finding_ids),
            repo_findings_digest=raw_findings_digest,
            repo_evidence_digest=value.get("repo_evidence_digest"),
            repo_base_revision=value.get("repo_base_revision"),
            repo_head_revision=value.get("repo_head_revision"),
            repo_challenge_complete=bool(value.get("repo_challenge_complete", False)),
        )
        return state


def initial_repo_state(*, repo_objective: str, repo_scope: Iterable[str], repo_owner: str, repo_task_id: str) -> RepoWorkState:
    return RepoWorkState("ready", repo_objective, tuple(repo_scope), repo_owner, repo_task_id)


def load_repo_state(path: Path) -> RepoWorkState:
    return RepoWorkState.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_repo_state(path: Path, state: RepoWorkState) -> None:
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

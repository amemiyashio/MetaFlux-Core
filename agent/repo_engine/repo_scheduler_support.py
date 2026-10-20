"""Shared scheduler primitives used by the operation modules."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid
from typing import Any, Iterable, Mapping

from .repo_git_guard import REPO_CONTROL_PATHS
from .repo_write_boundary import repo_writable_path


class RepoSchedulerError(RuntimeError):
    """Raised when a scheduling operation cannot be completed."""


def _agent_tmp_root(scheduler) -> Path:
    try:
        return repo_writable_path(scheduler.root / "agent" / "agent_tmp", root=scheduler.root)
    except ValueError as error:
        raise RepoSchedulerError(str(error)) from error


def _assert_agent_tmp_path(scheduler, path: Path) -> Path:
    """Enforce the hard boundary for every scheduler-created filesystem path."""
    resolved = path.resolve()
    root = _agent_tmp_root(scheduler)
    if resolved != root and root not in resolved.parents:
        raise RepoSchedulerError(f"scheduler path escapes agent/agent_tmp: {path}")
    return resolved


def _quarantine_workspaces(scheduler, connection) -> list[dict[str, Any]]:
    """Archive rejected runtime records without touching their filesystem paths."""
    rejected = []
    for row in connection.execute("SELECT * FROM repo_attempts").fetchall():
        try:
            _assert_agent_tmp_path(scheduler, Path(row["repo_workspace_path"]))
        except RepoSchedulerError:
            rejected.append(dict(row))
    if not rejected:
        return []
    ids = {row["repo_attempt_id"] for row in rejected}
    paths = {row["repo_workspace_path"] for row in rejected if row["repo_workspace_path"]}
    leases = [dict(row) for row in connection.execute("SELECT * FROM repo_leases") if row["repo_attempt_id"] in ids]
    events = [dict(row) for row in connection.execute("SELECT * FROM repo_events")
              if row["repo_attempt_id"] in ids or any(path in row["repo_payload_json"] for path in paths)]
    records = {"repo_attempts": rejected, "repo_leases": leases, "repo_events": events}
    archive = _assert_agent_tmp_path(scheduler, _agent_tmp_root(scheduler) / "diagnostics" /
                                   ("repo-rejected-workspaces-" + _digest(records) + ".json"))
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = _assert_agent_tmp_path(scheduler, archive.with_suffix(".tmp"))
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(_json(records) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, archive)
    connection.executemany("DELETE FROM repo_leases WHERE repo_lease_id = ?", [(row["repo_lease_id"],) for row in leases])
    connection.executemany("DELETE FROM repo_events WHERE repo_event_id = ?", [(row["repo_event_id"],) for row in events])
    connection.executemany("DELETE FROM repo_attempts WHERE repo_attempt_id = ?", [(row["repo_attempt_id"],) for row in rejected])
    for agent_id in {row["repo_agent_id"] for row in rejected}:
        connection.execute("UPDATE repo_agents SET repo_status = 'idle' WHERE repo_agent_id = ? AND NOT EXISTS (SELECT 1 FROM repo_leases WHERE repo_agent_id = ? AND repo_status = 'active')", (agent_id, agent_id))
    repairs = [{"repo_task_id": row["repo_task_id"], "repo_attempt_id": row["repo_attempt_id"],
                "repo_action": "quarantined-external-worktree", "repo_archive_path": str(archive)} for row in rejected]
    scheduler._event(connection, "workspaces-quarantined", {"repo_repairs": repairs})
    return repairs


def _utc_now() -> float:
    return time.time()


def _iso(timestamp: float | None = None) -> str:
    return datetime.fromtimestamp(timestamp if timestamp is not None else _utc_now(), tz=timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def _slug(value: str) -> str:
    result = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-")
    return result or "task"


def _plan_digest(plan: Mapping[str, Any]) -> str:
    structural = deepcopy(dict(plan))
    structural.pop("repo_plan_revision", None)
    for task in structural.get("repo_tasks", []):
        if isinstance(task, dict):
            task.pop("repo_status", None)
            task.pop("repo_next_action", None)
    return _digest(structural)


def _repo_product_dirty(root: Path) -> list[str]:
    result = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return [result.stderr.strip() or "git status failed"]
    return [
        line for line in result.stdout.splitlines()
        if line and "agent/agent_tmp/" not in line
        and not any(path in line for path in REPO_CONTROL_PATHS)
    ]


def _prune_empty_worktree_parents(scheduler, workspace: Path, *, kind: str = "worktrees") -> None:
    """Remove only empty scheduler-owned directory shells after cleanup."""
    root = _assert_agent_tmp_path(scheduler, scheduler.root / "agent" / "agent_tmp" / kind)
    _assert_agent_tmp_path(scheduler, workspace)
    current = workspace.parent
    while current == root or root in current.parents:
        try:
            current.rmdir()
        except OSError:
            break
        if current == root:
            break
        current = current.parent


def _required_check_ids(values: Iterable[str]) -> set[str]:
    result: set[str] = set()
    for value in values:
        item = str(value)
        if item.startswith("check:"):
            item = item[6:].split(":", 1)[0].split("=", 1)[0]
        result.add(item)
    return result


def _integration_record(connection, task_id: str) -> dict[str, Any]:
    row = connection.execute(
        "SELECT repo_payload_json FROM repo_events WHERE repo_event_type = 'parent-integrated' AND repo_task_id = ? ORDER BY repo_event_id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if row is None:
        raise RepoSchedulerError(f"delivered parent has no integration record: {task_id}")
    return json.loads(row[0])


def _normalize_policy_for_contract(policy: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if policy is None:
        return None
    return {k: v for k, v in policy.items() if k not in ("repo_contract_version", "repo_description", "repo_title")}


def repo_task_contract_digest(root: Path, task: Mapping[str, Any]) -> str:
    from .repo_policy import load_repo_acceptance_policy
    fields = ("repo_id", "repo_task_kind", "repo_parent_task_id", "repo_candidate_group_id", "repo_depends_on",
              "repo_outcome", "repo_scope", "repo_owner", "repo_risk", "repo_shell_profile", "repo_acceptance", "repo_checks")
    contract = {key: task.get(key) for key in fields}
    contract["repo_policies"] = [_normalize_policy_for_contract(load_repo_acceptance_policy(check, root))
                                 for check in sorted(_required_check_ids(task.get("repo_acceptance", [])))]
    return _digest(contract)



def repo_contract_attempt_count(connection, task_id: str, digest: str | None) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM repo_attempts WHERE repo_task_id = ? AND repo_contract_digest IS ?",
                                  (task_id, digest)).fetchone()[0])


def repo_contract_failure_count(connection, task_id: str, digest: str | None) -> int:
    """Resource handoffs do not consume the task's failed-execution budget."""
    return int(connection.execute(
        "SELECT COUNT(*) FROM repo_attempts WHERE repo_task_id = ? "
        "AND repo_contract_digest IS ? AND repo_status = 'failed' AND repo_evidence_digest IS NOT NULL",
        (task_id, digest),
    ).fetchone()[0])

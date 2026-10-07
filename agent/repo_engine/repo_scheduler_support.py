"""Shared scheduler primitives used by the operation modules."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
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

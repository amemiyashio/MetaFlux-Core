"""Validate internal executable entries against real scheduler facts."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

from .repo_admission import require_repo_admission, repo_harness_digest
from .repo_context import resolve_repo_task_checks
from .repo_plan import load_repo_plan
from .repo_scheduler_support import repo_task_contract_digest
from .repo_write_boundary import repo_writable_path


def require_repo_execution_context(workspace: Path, *, repo_check_id: str | None = None) -> dict:
    """A leaf needs a live lease; a parent needs its recorded integration run."""
    workspace = repo_writable_path(workspace)
    try:
        context_path = repo_writable_path(workspace / "agent/agent_tmp/harness/repo-scheduler.json")
        context = json.loads(context_path.read_text())
        owner = repo_writable_path(context["repo_scheduler_root"])
        require_repo_admission(owner)
        if workspace.resolve() != owner.resolve() and repo_harness_digest(workspace) != repo_harness_digest(owner):
            raise ValueError("execution worktree harness does not match admitted owner harness")
        task = next(task for task in load_repo_plan(owner)["repo_tasks"] if task["repo_id"] == context["repo_task_id"])
        if repo_check_id is not None and repo_check_id not in {check.repo_id for check in resolve_repo_task_checks(task)}:
            raise ValueError("check is outside the current task contract")
        database = repo_writable_path(owner / "agent/agent_tmp/harness/metaflux-agent-scheduler.sqlite")
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            if task["repo_task_kind"] == "execution":
                row = connection.execute(
                    "SELECT a.*, l.repo_status AS repo_lease_status, l.repo_expires_at FROM repo_attempts a "
                    "JOIN repo_leases l ON l.repo_attempt_id = a.repo_attempt_id "
                    "WHERE l.repo_lease_id = ? AND l.repo_agent_id = ? AND a.repo_attempt_id = ?",
                    (context["repo_lease_id"], context["repo_agent_id"], context["repo_attempt_id"]),
                ).fetchone()
                if (row is None or row["repo_lease_status"] != "active" or row["repo_expires_at"] <= time.time()
                    or row["repo_status"] != "running" or Path(row["repo_workspace_path"]).resolve() != workspace
                    or row["repo_task_id"] != task["repo_id"] or task["repo_status"] not in {"implementing", "checking"}
                    or row["repo_contract_digest"] != repo_task_contract_digest(owner, task)):
                    raise ValueError("execution entry requires the current task's live lease and worktree")
                for field in ("repo_base_revision", "repo_environment_digest", "repo_shell_profile", "repo_flake_revision"):
                    if context.get(field) != row[field]:
                        raise ValueError("execution context differs from the attempt: " + field)
                if context.get("repo_baseline_inputs") != json.loads(row["repo_baseline_inputs_json"] or "null"):
                    raise ValueError("execution context differs from the attempt: repo_baseline_inputs")
            else:
                event = connection.execute(
                    "SELECT repo_payload_json FROM repo_events WHERE repo_event_type = 'parent-integration-started' "
                    "AND repo_task_id = ? ORDER BY repo_event_id DESC LIMIT 1", (task["repo_id"],)
                ).fetchone()
                payload = json.loads(event[0]) if event else {}
                if (task["repo_status"] != "checking" or payload.get("repo_workspace_path") != str(workspace)
                    or payload.get("repo_contract_digest") != repo_task_contract_digest(owner, task)
                    or payload.get("repo_integration_id") != context.get("repo_integration_id")
                    or not context.get("repo_integration_id")
                    or any(payload.get(field) != context.get(field) for field in (
                        "repo_base_revision", "repo_environment_digest", "repo_shell_profile", "repo_flake_revision"))):
                    raise ValueError("execution entry requires the current parent's recorded integration")
        return context
    except (OSError, KeyError, TypeError, StopIteration, sqlite3.Error) as error:
        raise ValueError("execution entry requires run/settle context: " + str(error)) from error


__all__ = ["require_repo_execution_context"]

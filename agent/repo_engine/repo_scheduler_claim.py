"""Internal scheduler operation modules.

Each function receives a ``RepoScheduler`` instance and uses the shared
transaction, event, and persistence primitives from the facade.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import subprocess
from typing import Any, Iterable, Mapping, Sequence

from .repo_scheduler_support import (
    RepoSchedulerError,
    _iso,
    _json,
    _new_id,
    _plan_digest,
    _repo_product_dirty,
    _required_check_ids,
    _slug,
    _utc_now,
)
from .repo_challenge import challenge_repo_task
from .repo_context import RepoCheckSpec
from .repo_decompose import RepoPlanPatch, apply_repo_plan_patch
from .repo_diagnostics import repo_blocking_findings, repo_findings_from_dicts
from .repo_environment import RepoEnvironmentError, RepoEnvironmentSpec, resolve_repo_environment, run_repo_in_environment
from .repo_evidence import RepoCheckResult, aggregate_repo_evidence, repo_evidence_from_dict
from .repo_git_guard import RepoGitGuardError, repo_snapshot
from .repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_sync_coordination_status,
    repo_plan_sync_task_status,
    repo_plan_view,
    save_repo_plan,
)

def _worktree_path(scheduler, task_id: str, attempt_id: str) -> Path:
    return scheduler.root.parent / f"{scheduler.root.name}.repo-agent-worktrees" / _slug(task_id) / attempt_id


def _create_worktree(scheduler, task_id: str, attempt_id: str, *, base_revision: str = "HEAD") -> tuple[Path, str]:
    path = scheduler._worktree_path(task_id, attempt_id)
    branch = f"agent/{_slug(task_id)}/{attempt_id}"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["git", "worktree", "add", "-b", branch, str(path), base_revision], cwd=scheduler.root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RepoSchedulerError(f"could not create scheduler worktree: {result.stderr.strip() or result.stdout.strip()}")
    return path, branch


def _write_context(scheduler, workspace: Path, values: Mapping[str, Any]) -> None:
    context = workspace / "agent" / "repo_tmp" / "harness" / "repo-scheduler.json"
    context.parent.mkdir(parents=True, exist_ok=True)
    context.write_text(json.dumps(dict(values), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _aggregate_parent(plan: dict[str, Any], task_id: str) -> None:
    """Project child execution progress onto its coordination parent."""

    tasks = {task["repo_id"]: task for task in repo_plan_view(plan)["repo_tasks"]}
    child = tasks.get(task_id)
    if not child or child.get("repo_task_kind") != "execution":
        return
    parent_id = child.get("repo_parent_task_id")
    if not parent_id or parent_id not in tasks:
        return
    children = [task for task in tasks.values() if task.get("repo_parent_task_id") == parent_id]
    statuses = {task.get("repo_status") for task in children}
    required_children = [task for task in children if not task.get("repo_candidate_group_id")]
    if any(task.get("repo_status") == "blocked" for task in required_children):
        target = "blocked"
    elif children and all(status in {"delivered", "blocked"} for status in statuses):
        target = "checking" if "delivered" in statuses else "blocked"
    elif statuses & {"implementing", "checking", "delivered"}:
        target = "implementing"
    elif statuses & {"ready"}:
        target = "ready"
    else:
        return
    repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status=target)


def repo_scheduler_claim(scheduler, *, repo_agent_id: str, repo_task_id: str | None = None, repo_now: float | None = None) -> dict[str, Any]:
    now = _utc_now() if repo_now is None else float(repo_now)
    with scheduler._transaction() as connection:
        agent = scheduler._registered(connection, repo_agent_id)
        scheduler._reap_expired(connection, now)
        active_for_agent = connection.execute(
            "SELECT repo_lease_id FROM repo_leases WHERE repo_agent_id = ? AND repo_status = 'active'",
            (repo_agent_id,),
        ).fetchone()
        if active_for_agent is not None:
            raise RepoSchedulerError(f"agent already owns an active lease: {active_for_agent['repo_lease_id']}")
        plan = load_repo_plan(scheduler.root)
        dirty = _repo_product_dirty(scheduler.root)
        if dirty:
            raise RepoSchedulerError("main repository has uncommitted product changes: " + ", ".join(dirty[:8]))
        view = repo_plan_view(plan)
        tasks = {task["repo_id"]: task for task in view["repo_tasks"]}
        ready_ids = set(view["repo_ready_tasks"])
        candidates = [
            task for task in view["repo_tasks"]
            if task.get("repo_task_kind") == "execution"
            and task.get("repo_status") == "ready"
            and task.get("repo_id") in ready_ids
        ]
        if repo_task_id is not None:
            candidates = [task for task in candidates if task["repo_id"] == repo_task_id]
        capabilities = set(json.loads(agent["repo_capabilities_json"]))
        candidates = [task for task in candidates if set(task.get("repo_required_capabilities", [])) <= capabilities]
        candidates = [task for task in candidates if connection.execute("SELECT 1 FROM repo_leases WHERE repo_task_id = ? AND repo_status = 'active'", (task["repo_id"],)).fetchone() is None]
        if not candidates:
            raise RepoSchedulerError("no ready task matches the agent capabilities")
        def waiting_since(task: Mapping[str, Any]) -> float:
            row = connection.execute(
                "SELECT MIN(repo_created_at) FROM repo_events WHERE repo_event_type = 'task-ready' AND repo_task_id = ?",
                (task["repo_id"],),
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else 0.0

        candidates.sort(key=lambda task: (-int(task.get("repo_priority", 0)), waiting_since(task), task["repo_id"]))
        task = candidates[0]
        environment = None
        if (scheduler.root / "flake.nix").is_file():
            try:
                environment = resolve_repo_environment(scheduler.root, task)
            except RepoEnvironmentError as error:
                raise RepoSchedulerError(str(error)) from error
        base_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=scheduler.root, capture_output=True, text=True, check=True).stdout.strip()
        plan_digest = _plan_digest(plan)
        attempt_plan_revision = int(plan.get("repo_plan_revision", 1))
        attempt_count = int(connection.execute("SELECT COUNT(*) FROM repo_attempts WHERE repo_task_id = ?", (task["repo_id"],)).fetchone()[0])
        if attempt_count >= scheduler.max_attempts:
            repo_plan_sync_task_status(plan, repo_task_id=task["repo_id"], repo_status="blocked")
            scheduler._aggregate_parent(plan, task["repo_id"])
            save_repo_plan(scheduler.root, plan)
            scheduler._event(connection, "attempt-limit", {"repo_max_attempts": scheduler.max_attempts}, task_id=task["repo_id"], agent_id=repo_agent_id, now=now)
            return {"repo_task_id": task["repo_id"], "repo_status": "blocked", "repo_next_action": "handoff"}
        prior = connection.execute("SELECT * FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'interrupted' ORDER BY repo_updated_at DESC LIMIT 1", (task["repo_id"],)).fetchone()
        if prior is not None:
            if prior["repo_shell_profile"] and prior["repo_flake_revision"] and prior["repo_environment_digest"]:
                from .repo_environment import RepoEnvironmentSpec
                environment = RepoEnvironmentSpec(prior["repo_shell_profile"], prior["repo_flake_revision"], prior["repo_environment_digest"])
            else:
                environment = None
            base_revision = prior["repo_base_revision"] or base_revision
            plan_digest = prior["repo_plan_digest"] or plan_digest
            attempt_plan_revision = int(prior["repo_plan_revision"] or attempt_plan_revision)
        attempt_id = _new_id("attempt")
        created_workspace = False
        if prior is None:
            workspace, branch = scheduler._create_worktree(task["repo_id"], attempt_id, base_revision=base_revision)
            created_workspace = True
        else:
            workspace, branch = Path(prior["repo_workspace_path"]), prior["repo_branch"]
            if not workspace.exists():
                workspace, branch = scheduler._create_worktree(task["repo_id"], attempt_id, base_revision=base_revision)
                created_workspace = True
        lease_id = _new_id("lease")
        expires = now + scheduler.lease_seconds
        original_plan = deepcopy(plan)
        plan_saved = False
        try:
            environment_values = environment.to_dict() if environment is not None else {"repo_shell_profile": None, "repo_flake_revision": None, "repo_environment_digest": None}
            scheduler._write_context(workspace, {"repo_scheduler_root": str(scheduler.root), "repo_agent_id": repo_agent_id, "repo_lease_id": lease_id, "repo_attempt_id": attempt_id, "repo_task_id": task["repo_id"], **environment_values, "repo_base_revision": base_revision, "repo_plan_revision": attempt_plan_revision, "repo_plan_digest": plan_digest})
            connection.execute("INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, repo_branch, repo_commit, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, repo_started_at, repo_updated_at, repo_base_revision, repo_plan_revision, repo_plan_digest, repo_shell_profile, repo_flake_revision, repo_environment_digest) VALUES (?, ?, ?, ?, ?, NULL, ?, 'running', 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)", (attempt_id, task["repo_id"], repo_agent_id, str(workspace), branch, _json({}), attempt_count + 1, now, now, base_revision, attempt_plan_revision, plan_digest, environment_values["repo_shell_profile"], environment_values["repo_flake_revision"], environment_values["repo_environment_digest"]))
            connection.execute("INSERT INTO repo_leases (repo_lease_id, repo_task_id, repo_attempt_id, repo_agent_id, repo_status, repo_created_at, repo_heartbeat_at, repo_expires_at) VALUES (?, ?, ?, ?, 'active', ?, ?, ?)", (lease_id, task["repo_id"], attempt_id, repo_agent_id, now, now, expires))
            connection.execute("UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            scheduler._event(connection, "claim", {"repo_lease_id": lease_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_attempt_number": attempt_count + 1}, task_id=task["repo_id"], attempt_id=attempt_id, agent_id=repo_agent_id, now=now)
            repo_plan_sync_task_status(plan, repo_task_id=task["repo_id"], repo_status="implementing")
            scheduler._aggregate_parent(plan, task["repo_id"])
            plan_saved = True
            save_repo_plan(scheduler.root, plan)
        except BaseException:
            if plan_saved:
                save_repo_plan(scheduler.root, original_plan)
            if created_workspace:
                subprocess.run(["git", "worktree", "remove", "--force", str(workspace)], cwd=scheduler.root, capture_output=True, check=False)
            raise
        return {"repo_task": task, "repo_task_id": task["repo_id"], "repo_agent_id": repo_agent_id, "repo_lease_id": lease_id, "repo_attempt_id": attempt_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_expires_at": _iso(expires), "repo_attempt_number": attempt_count + 1, **environment_values, "repo_base_revision": base_revision, "repo_plan_revision": attempt_plan_revision, "repo_plan_digest": plan_digest}


def repo_scheduler_resume(scheduler, *, repo_agent_id: str, repo_lease_id: str) -> dict[str, Any]:
    """Reopen the current attempt context for the same agent.

    ``run`` uses this path after an agent has edited its claimed worktree;
    it keeps the public surface small while making check execution a real
    continuation of the claim operation.
    """

    now = _utc_now()
    with scheduler._transaction() as connection:
        scheduler._registered(connection, repo_agent_id)
        lease = scheduler._lease(connection, repo_agent_id, repo_lease_id, now=now)
        attempt = connection.execute(
            "SELECT * FROM repo_attempts WHERE repo_attempt_id = ?",
            (lease["repo_attempt_id"],),
        ).fetchone()
        if attempt is None:
            raise RepoSchedulerError(f"attempt not found for lease: {repo_lease_id}")
        workspace = Path(attempt["repo_workspace_path"])
        if not workspace.is_dir():
            raise RepoSchedulerError(f"attempt worktree is missing: {workspace}")
        plan = repo_plan_view(load_repo_plan(scheduler.root))
        task = next((item for item in plan["repo_tasks"] if item["repo_id"] == lease["repo_task_id"]), None)
        if task is None:
            raise RepoSchedulerError(f"task disappeared from plan: {lease['repo_task_id']}")
        expires = now + scheduler.lease_seconds
        connection.execute(
            "UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?",
            (now, expires, repo_lease_id),
        )
        connection.execute(
            "UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?",
            (now, now, repo_agent_id),
        )
        scheduler._event(
            connection,
            "resume",
            {"repo_lease_id": repo_lease_id, "repo_workspace_path": str(workspace)},
            task_id=lease["repo_task_id"],
            attempt_id=lease["repo_attempt_id"],
            agent_id=repo_agent_id,
            now=now,
        )
        return {
            "repo_task": task,
            "repo_task_id": task["repo_id"],
            "repo_agent_id": repo_agent_id,
            "repo_lease_id": repo_lease_id,
            "repo_attempt_id": lease["repo_attempt_id"],
            "repo_workspace_path": str(workspace),
            "repo_branch": attempt["repo_branch"],
            "repo_expires_at": _iso(expires),
            "repo_attempt_number": attempt["repo_attempt_number"],
            "repo_shell_profile": attempt["repo_shell_profile"],
            "repo_flake_revision": attempt["repo_flake_revision"],
            "repo_environment_digest": attempt["repo_environment_digest"],
            "repo_base_revision": attempt["repo_base_revision"],
            "repo_plan_revision": attempt["repo_plan_revision"],
            "repo_plan_digest": attempt["repo_plan_digest"],
        }

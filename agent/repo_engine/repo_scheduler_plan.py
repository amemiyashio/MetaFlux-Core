"""Internal scheduler operation modules.

Each function receives a ``RepoScheduler`` instance and uses the shared
transaction, event, and persistence primitives from the facade.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .repo_lifecycle import repo_transition_task
from .repo_scheduler_support import (
    RepoSchedulerError,
    _json,
    _new_id,
    _plan_digest,
    _slug,
    _utc_now,
)
from .repo_decompose import RepoPlanPatch, apply_repo_plan_patch, run_repo_decomposer
from .repo_plan import (
    RepoPlanError,
    _scheduling_dependencies,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_view,
    save_repo_plan,
)


def _rebind_running_attempts(scheduler, connection, plan) -> None:
    digest = _plan_digest(plan)
    for attempt in connection.execute("SELECT * FROM repo_attempts WHERE repo_status = 'running'").fetchall():
        connection.execute("UPDATE repo_attempts SET repo_plan_digest = ?, repo_plan_revision = ? WHERE repo_attempt_id = ?", (digest, plan.get("repo_plan_revision"), attempt["repo_attempt_id"]))
        scheduler._event(connection, "plan-binding-updated", {"repo_old_revision": attempt["repo_plan_revision"], "repo_new_revision": plan.get("repo_plan_revision")}, task_id=attempt["repo_task_id"], attempt_id=attempt["repo_attempt_id"])


def _block_decomposition(scheduler, connection, plan, parent_id: str, error: str) -> dict[str, Any]:
    parent = next((task for task in plan["repo_tasks"] if task["repo_id"] == parent_id), None)
    if parent and parent["repo_task_kind"] == "coordination" and parent["repo_status"] == "ready":
        repo_transition_task(plan, repo_reason="replan", repo_task_id=parent_id, repo_status="blocked")
        parent = next(task for task in plan["repo_tasks"] if task["repo_id"] == parent_id)
        parent["repo_decomposition_error"] = error
        save_repo_plan(scheduler.root, plan)
        scheduler._event(connection, "replan-blocked", {"repo_reason": error}, task_id=parent_id)
    return {"repo_status": "blocked", "repo_next_action": "replan", "repo_plan_revision": plan.get("repo_plan_revision"),
            "repo_plan": repo_plan_view(plan), "repo_blocker": error}


def repo_scheduler_decompose(scheduler, *, repo_parent_task_id: str, repo_command: tuple[str, ...], repo_goal: dict) -> dict[str, Any]:
    plan = load_repo_plan(scheduler.root)
    try:
        patch = run_repo_decomposer(scheduler.root, plan, repo_parent_task_id=repo_parent_task_id,
                                   repo_command=repo_command, repo_goal=repo_goal)
    except RepoPlanError as error:
        with scheduler._transaction(repo_plan_mutation=True, repo_kind="decompose") as connection:
            current = load_repo_plan(scheduler.root)
            if _plan_digest(current) != _plan_digest(plan):
                raise RepoSchedulerError("plan changed while planner failed; retry with the current graph") from error
            return _block_decomposition(scheduler, connection, current, repo_parent_task_id, str(error))
    return scheduler.replan(patch)

def repo_scheduler_propose(scheduler, *, repo_parent_task_id: str, repo_candidate_group_id: str | None, repo_title: str, repo_description: str, repo_depends_on: list[str] | None = None, repo_priority: int = 0, repo_required_capabilities: list[str] | None = None, repo_acceptance: list[str] | None = None, repo_scope: list[str] | None = None, repo_owner: str = "project", repo_risk: str = "component", repo_shell_profile: str | None = None, repo_task_id: str | None = None, repo_agent_id: str | None = None) -> dict[str, Any]:
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="propose") as connection:
        if repo_agent_id:
            scheduler._registered(connection, repo_agent_id)
        plan = load_repo_plan(scheduler.root)
        view = repo_plan_view(plan)
        parent = next((task for task in view["repo_tasks"] if task["repo_id"] == repo_parent_task_id), None)
        if parent is None or parent.get("repo_task_kind") != "coordination":
            raise RepoSchedulerError("proposal parent must be an existing coordination task")
        if parent.get("repo_retained"):
            raise RepoSchedulerError("retained tasks are read-only; use the active root")
        if parent.get("repo_status") in {"blocked", "checking", "delivered"}:
            raise RepoSchedulerError("proposal parent is not open for expansion")
        duplicate = next((task for task in view["repo_tasks"] if task.get("repo_parent_task_id") == repo_parent_task_id and task.get("repo_candidate_group_id") == repo_candidate_group_id and task.get("repo_title") == repo_title and task.get("repo_description") == repo_description), None)
        if duplicate is not None:
            raise RepoSchedulerError(f"duplicate candidate path: {duplicate['repo_id']}")
        task_id = repo_task_id or _new_id(f"task-{_slug(repo_candidate_group_id or repo_parent_task_id)}")
        repo_plan_add_task(plan, repo_task_id=task_id, repo_title=repo_title, repo_description=repo_description, repo_depends_on=list(repo_depends_on or []), repo_task_kind="execution", repo_parent_task_id=repo_parent_task_id, repo_candidate_group_id=repo_candidate_group_id, repo_priority=repo_priority, repo_required_capabilities=list(repo_required_capabilities or []), repo_acceptance=list(repo_acceptance or []), repo_scope=list(repo_scope or []), repo_owner=repo_owner, repo_risk=repo_risk, repo_shell_profile=repo_shell_profile)
        save_repo_plan(scheduler.root, plan)
        _rebind_running_attempts(scheduler, connection, plan)
        proposal_id = _new_id("proposal")
        now = _utc_now()
        payload = {"repo_title": repo_title, "repo_description": repo_description, "repo_depends_on": list(repo_depends_on or []), "repo_priority": repo_priority, "repo_required_capabilities": list(repo_required_capabilities or []), "repo_acceptance": list(repo_acceptance or [])}
        connection.execute("INSERT INTO repo_proposals (repo_proposal_id, repo_parent_task_id, repo_candidate_group_id, repo_task_id, repo_status, repo_payload_json, repo_created_at, repo_updated_at) VALUES (?, ?, ?, ?, 'accepted', ?, ?, ?)", (proposal_id, repo_parent_task_id, repo_candidate_group_id, task_id, _json(payload), now, now))
        scheduler._event(connection, "proposal-accepted", {"repo_proposal_id": proposal_id, "repo_payload": payload}, task_id=task_id, agent_id=repo_agent_id, now=now)
        scheduler._event(connection, "task-ready", {"repo_reason": "proposal"}, task_id=task_id, agent_id=repo_agent_id, now=now)
        return {"repo_proposal_id": proposal_id, "repo_task_id": task_id, "repo_status": "accepted", "repo_task": next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == task_id)}


def repo_scheduler_replan(scheduler, patch: RepoPlanPatch) -> dict[str, Any]:
    """Apply a project-level graph mutation with scheduler reconciliation."""
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="replan") as connection:
        active = connection.execute("SELECT repo_task_id FROM repo_leases WHERE repo_status = 'active'").fetchall()
        active_ids = {row[0] for row in active}
        if active_ids & set(patch.repo_remove_task_ids):
            raise RepoSchedulerError("cannot remove a task with an active lease")
        for task_id in patch.repo_remove_task_ids:
            historical = connection.execute("SELECT 1 FROM repo_attempts WHERE repo_task_id = ? LIMIT 1", (task_id,)).fetchone()
            if historical is not None:
                raise RepoSchedulerError(f"cannot remove task with scheduler history: {task_id}")
        for item in (*patch.repo_update_tasks, *patch.repo_add_tasks):
            task_id = item.get("repo_id")
            if task_id in active_ids and any(key != "repo_id" for key in item):
                raise RepoSchedulerError(f"cannot structurally edit active task: {task_id}")
        plan = load_repo_plan(scheduler.root)
        old_revision = int(plan.get("repo_plan_revision", 1))
        if patch.repo_activate_root_task_id is not None:
            if active_ids or any(task.get("repo_task_kind") == "coordination" and task.get("repo_status") == "checking"
                                 for task in plan["repo_tasks"]):
                raise RepoSchedulerError("root activation requires handoff of active leases and completion of pending integration")
        affected = {
            item.get("repo_id") for item in patch.repo_update_tasks
            if any(key in item for key in ("repo_depends_on", "repo_acceptance", "repo_shell_profile", "repo_scope", "repo_outcome", "repo_checks", "repo_risk", "repo_owner", "repo_task_kind", "repo_parent_task_id", "repo_candidate_group_id"))
        }
        tasks = {task["repo_id"]: task for task in plan["repo_tasks"]}
        # Checked downstream outputs embed the old prerequisite commits.
        # Reopen the dependent chain, including parent integration results.
        while True:
            dependents = {task_id for task_id in tasks if _scheduling_dependencies(tasks, task_id) & affected}
            if dependents <= affected:
                break
            affected.update(dependents)
        if active_ids & affected:
            raise RepoSchedulerError("replan requires handoff of active dependent tasks: " + ", ".join(sorted(active_ids & affected)))
        # A delivered execution task is delivered relative to its current
        # contract. Replanning that contract must reopen it before applying the
        # patch so stale evidence cannot continue to count as project progress.
        candidate_plan = deepcopy(plan)
        for task_id in affected:
            task = next((item for item in candidate_plan["repo_tasks"] if item["repo_id"] == task_id), None)
            if task and task.get("repo_status") in {"delivered", "blocked"}:
                repo_transition_task(candidate_plan, repo_task_id=task_id, repo_status="ready", repo_reason="replan")
        # Reopening the affected chain belongs to this one atomic replan.
        candidate_plan["repo_plan_revision"] = old_revision
        try:
            apply_repo_plan_patch(candidate_plan, patch)
        except RepoPlanError as error:
            if patch.repo_activate_root_task_id is not None:
                raise
            parent = next((item for item in repo_plan_view(plan)["repo_tasks"] if item["repo_id"] == patch.repo_parent_task_id), None)
            if parent is not None and parent.get("repo_task_kind") == "coordination" and parent.get("repo_status") == "ready":
                return _block_decomposition(scheduler, connection, plan, patch.repo_parent_task_id, str(error))
            raise
        plan = candidate_plan
        for task_id in affected:
            if not task_id:
                continue
            connection.execute("UPDATE repo_attempts SET repo_evidence_digest = NULL, repo_acceptance_passed = 0, repo_candidate_status = CASE WHEN repo_candidate_status = 'selected' THEN 'discarded' ELSE repo_candidate_status END, repo_status = CASE WHEN repo_status = 'interrupted' THEN 'abandoned' ELSE repo_status END WHERE repo_task_id = ? AND repo_status != 'failed'", (task_id,))
            scheduler._event(connection, "evidence-invalidated", {"repo_reason": "replan", "repo_plan_revision": plan.get("repo_plan_revision")}, task_id=str(task_id))
        save_repo_plan(scheduler.root, plan)
        # The validated edit cannot change a leased task's contract. Rebind
        # unaffected running attempts to the accepted graph so an unrelated
        # subtree edit does not revoke their lease during reconciliation.
        _rebind_running_attempts(scheduler, connection, plan)
        if patch.repo_activate_root_task_id is not None:
            scheduler._event(connection, "root-activated", {
                "repo_active_root_task_id": patch.repo_activate_root_task_id,
                "repo_retained_root_task_ids": repo_plan_view(plan)["repo_retained_root_task_ids"],
                "repo_reason": patch.repo_reason,
            })
        scheduler._event(connection, "replan", {"repo_reason": patch.repo_reason, "repo_old_revision": old_revision, "repo_new_revision": plan.get("repo_plan_revision")})
        return {"repo_status": "replanned", "repo_plan_revision": plan.get("repo_plan_revision"), "repo_plan": repo_plan_view(plan)}

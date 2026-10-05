"""Single owner of persisted product task lifecycle changes."""

from __future__ import annotations

from typing import Any

REPO_LIFECYCLE_STATUSES = frozenset({"ready", "implementing", "checking", "blocked", "delivered"})
REPO_LIFECYCLE_TRANSITIONS = {
    "ready": {"implementing", "blocked"},
    "implementing": {"checking", "blocked", "ready"},
    "checking": {"delivered", "blocked", "ready"},
    "blocked": {"ready", "implementing"},
    "delivered": set(),
}


def _write_status(plan: dict[str, Any], task: dict[str, Any], status: str) -> None:
    if task.get("repo_status", "ready") != status:
        task["repo_status"] = status
        plan["repo_plan_revision"] = int(plan.get("repo_plan_revision", 1)) + 1


def _aggregate_ancestors(plan: dict[str, Any], tasks: dict[str, dict[str, Any]], task_id: str) -> None:
    parent_id = tasks[task_id].get("repo_parent_task_id")
    while parent_id:
        parent = tasks[parent_id]
        # Aggregation never substitutes for integration or invalidates an
        # accepted result. Replan explicitly reopens that result.
        if parent.get("repo_status") == "delivered":
            break
        children = [task for task in tasks.values() if task.get("repo_parent_task_id") == parent_id]
        statuses = {task.get("repo_status", "ready") for task in children}
        required = [task for task in children if not task.get("repo_candidate_group_id")]
        if any(task.get("repo_status") == "blocked" for task in required):
            target = "blocked"
        elif children and statuses <= {"delivered", "blocked"}:
            target = "checking" if "delivered" in statuses else "blocked"
        elif statuses & {"implementing", "checking", "delivered"}:
            target = "implementing"
        else:
            target = "ready"
        _write_status(plan, parent, target)
        parent_id = parent.get("repo_parent_task_id")


def repo_transition_task(
    repo_plan: dict[str, Any], *, repo_task_id: str, repo_status: str,
    repo_reason: str = "execution",
) -> dict[str, Any]:
    """Change a task and aggregate ancestors through the same lifecycle writer.

    Execution follows the transition table. Coordination completion requires
    integration. Replan can reopen a delivered result and all its ancestors.
    Lease/evidence validation remains at the scheduler/integrator boundary.
    """
    from .repo_plan import RepoPlanError, _task_map

    tasks = _task_map(repo_plan)
    task = tasks.get(repo_task_id)
    if task is None:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    if repo_status not in REPO_LIFECYCLE_STATUSES:
        raise RepoPlanError(f"unknown repo plan status: {repo_status}")
    if repo_reason not in {"execution", "integration", "replan"}:
        raise RepoPlanError(f"unknown repo lifecycle reason: {repo_reason}")
    current = task.get("repo_status", "ready")
    coordination = task.get("repo_task_kind") == "coordination"
    if repo_reason == "replan":
        reopening = repo_status == "ready" and current in {"delivered", "blocked"}
        decomposition_failed = coordination and current == "ready" and repo_status == "blocked"
        if not (reopening or decomposition_failed):
            raise RepoPlanError("replan requires an invalidated result or decomposition outcome")
    elif coordination:
        if repo_reason != "integration" or repo_status not in {"checking", "blocked", "delivered"}:
            raise RepoPlanError("coordination status requires an integration result")
        if current == "delivered" and repo_status != current:
            raise RepoPlanError("delivered coordination result requires replan")
    elif repo_reason != "execution":
        raise RepoPlanError("execution task requires an execution transition")
    elif current != repo_status and repo_status not in REPO_LIFECYCLE_TRANSITIONS[current]:
        raise RepoPlanError(f"cannot move plan task {repo_task_id} from {current} to {repo_status}")
    _write_status(repo_plan, task, repo_status)
    if repo_reason == "replan" and repo_status == "ready":
        parent_id = task.get("repo_parent_task_id")
        while parent_id:
            parent = tasks[parent_id]
            _write_status(repo_plan, parent, "ready")
            parent_id = parent.get("repo_parent_task_id")
    else:
        _aggregate_ancestors(repo_plan, tasks, repo_task_id)
    repo_plan["repo_tasks"] = list(tasks.values())
    return repo_plan


__all__ = ["REPO_LIFECYCLE_STATUSES", "REPO_LIFECYCLE_TRANSITIONS", "repo_transition_task"]

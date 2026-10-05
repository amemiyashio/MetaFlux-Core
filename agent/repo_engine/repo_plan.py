"""CRUD and dependency planning for the repository's executable work plan."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from .repo_context import RepoCheckSpec, RepoContextError
from .repo_lifecycle import REPO_LIFECYCLE_STATUSES, REPO_LIFECYCLE_TRANSITIONS

REPO_PLAN_RELATIVE_PATH = "agent/repo_project/repo-plan.json"
REPO_PLAN_STATUSES = REPO_LIFECYCLE_STATUSES
REPO_PLAN_SCHEMA_VERSION = 3
REPO_TASK_KINDS = frozenset({"coordination", "execution"})
_TASK_RISKS = {"maintenance", "component", "cross-component", "performance", "release"}


class RepoPlanError(ValueError):
    """Raised when a plan edit would make the task graph invalid."""


def repo_plan_path(root: str | Path) -> Path:
    return Path(root) / REPO_PLAN_RELATIVE_PATH


def _task_map(repo_plan: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw_tasks = repo_plan.get("repo_tasks")
    if not isinstance(raw_tasks, list):
        raise RepoPlanError("repo plan must contain a repo_tasks array")
    tasks: dict[str, dict[str, Any]] = {}
    for raw_task in raw_tasks:
        if not isinstance(raw_task, Mapping):
            raise RepoPlanError("each repo plan task must be an object")
        task = dict(raw_task)
        task_id = task.get("repo_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise RepoPlanError("repo plan tasks need a non-empty repo_id")
        if task_id in tasks:
            raise RepoPlanError(f"duplicate repo plan task: {task_id}")
        if not isinstance(task.get("repo_title"), str) or not task["repo_title"].strip():
            raise RepoPlanError(f"repo plan task {task_id} needs a repo_title")
        status = task.get("repo_status", "ready")
        if status not in REPO_PLAN_STATUSES:
            raise RepoPlanError(f"unknown repo plan status for {task_id}: {status}")
        task["repo_status"] = status
        dependencies = task.get("repo_depends_on", [])
        if not isinstance(dependencies, list) or any(not isinstance(item, str) for item in dependencies):
            raise RepoPlanError(f"repo plan task {task_id} has invalid repo_depends_on")
        if task_id in dependencies:
            raise RepoPlanError(f"repo plan task {task_id} cannot depend on itself")
        task["repo_depends_on"] = list(dict.fromkeys(dependencies))
        task_kind = task.get("repo_task_kind", "execution")
        if task_kind not in REPO_TASK_KINDS:
            raise RepoPlanError(f"unknown repo task kind for {task_id}: {task_kind}")
        parent_task_id = task.get("repo_parent_task_id")
        if parent_task_id is not None and (not isinstance(parent_task_id, str) or not parent_task_id.strip()):
            raise RepoPlanError(f"repo task {task_id} has invalid repo_parent_task_id")
        candidate_group_id = task.get("repo_candidate_group_id")
        if candidate_group_id is not None and (not isinstance(candidate_group_id, str) or not candidate_group_id.strip()):
            raise RepoPlanError(f"repo task {task_id} has invalid repo_candidate_group_id")
        priority = task.get("repo_priority", 0)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise RepoPlanError(f"repo task {task_id} repo_priority must be an integer")
        required_capabilities = task.get("repo_required_capabilities", [])
        if not isinstance(required_capabilities, list) or not all(isinstance(item, str) and item.strip() for item in required_capabilities):
            raise RepoPlanError(f"repo task {task_id} has invalid repo_required_capabilities")
        task["repo_task_kind"] = task_kind
        task["repo_parent_task_id"] = parent_task_id
        task["repo_candidate_group_id"] = candidate_group_id
        task["repo_priority"] = priority
        task["repo_required_capabilities"] = list(dict.fromkeys(required_capabilities))
        acceptance = task.get("repo_acceptance", [])
        if not isinstance(acceptance, list) or any(not isinstance(item, str) or not item.strip() for item in acceptance):
            raise RepoPlanError(f"repo task {task_id} has invalid repo_acceptance")
        task["repo_acceptance"] = list(dict.fromkeys(acceptance))
        outcome = task.get("repo_outcome", task.get("repo_description", task.get("repo_title", task_id)))
        if not isinstance(outcome, str) or not outcome.strip():
            outcome = task_id
        scope = task.get("repo_scope", [])
        if not isinstance(scope, list) or any(not isinstance(item, str) or not item.strip() for item in scope):
            raise RepoPlanError(f"repo plan task {task_id} has invalid repo_scope")
        owner = task.get("repo_owner", "project")
        risk = task.get("repo_risk", "component")
        shell_profile = task.get("repo_shell_profile")
        if not isinstance(owner, str) or not owner.strip() or risk not in _TASK_RISKS:
            raise RepoPlanError(f"repo plan task {task_id} has invalid owner or risk")
        if shell_profile is not None and (not isinstance(shell_profile, str) or not shell_profile.strip()):
            raise RepoPlanError(f"repo plan task {task_id} has invalid repo_shell_profile")
        task["repo_outcome"] = outcome.strip()
        task["repo_scope"] = list(dict.fromkeys(scope))
        task["repo_owner"] = owner.strip()
        task["repo_risk"] = risk
        task["repo_shell_profile"] = shell_profile.strip() if isinstance(shell_profile, str) else None
        raw_checks = task.get("repo_checks", [])
        if not isinstance(raw_checks, list):
            raise RepoPlanError(f"repo plan task {task_id} has invalid repo_checks")
        try:
            checks = [RepoCheckSpec.from_dict(item, index) for index, item in enumerate(raw_checks)]
        except (RepoContextError, TypeError) as error:
            raise RepoPlanError(f"repo plan task {task_id} has invalid repo_checks: {error}") from error
        if len({check.repo_id for check in checks}) != len(checks):
            raise RepoPlanError(f"repo plan task {task_id} has duplicate repo_checks")
        task["repo_checks"] = [check.to_dict() for check in checks]
        tasks[task_id] = task
    for task_id, task in tasks.items():
        missing = [item for item in task["repo_depends_on"] if item not in tasks]
        if missing:
            raise RepoPlanError(f"repo plan task {task_id} depends on missing task(s): {', '.join(missing)}")
    for task_id, task in tasks.items():
        parent_task_id = task.get("repo_parent_task_id")
        if parent_task_id is not None and parent_task_id not in tasks:
            raise RepoPlanError(f"repo task {task_id} has missing parent task: {parent_task_id}")
        if parent_task_id is not None and tasks[parent_task_id].get("repo_task_kind") != "coordination":
            raise RepoPlanError(f"repo task {task_id} parent must be a coordination task: {parent_task_id}")
        if task.get("repo_task_kind") == "coordination" and task.get("repo_candidate_group_id") is not None:
            raise RepoPlanError(f"coordination task {task_id} cannot belong to a candidate group")
    for task_id in tasks:
        seen: set[str] = set()
        cursor: str | None = task_id
        while cursor is not None:
            if cursor in seen:
                raise RepoPlanError(f"repo plan parent cycle: {task_id}")
            seen.add(cursor)
            cursor = tasks[cursor].get("repo_parent_task_id")
    candidate_parents: dict[str, str | None] = {}
    for task in tasks.values():
        group_id = task.get("repo_candidate_group_id")
        if group_id is None:
            continue
        parent_id = task.get("repo_parent_task_id")
        if parent_id is None:
            raise RepoPlanError(f"candidate task {task['repo_id']} needs a coordination parent")
        if group_id in candidate_parents and candidate_parents[group_id] != parent_id:
            raise RepoPlanError(f"candidate group {group_id} spans multiple parents")
        candidate_parents[group_id] = parent_id
    return tasks


def _topological_order(tasks: Mapping[str, Mapping[str, Any]]) -> list[str]:
    remaining = {task_id: set(task["repo_depends_on"]) for task_id, task in tasks.items()}
    order: list[str] = []
    while remaining:
        ready = [task_id for task_id, dependencies in remaining.items() if not dependencies]
        if not ready:
            cycle = ", ".join(remaining)
            raise RepoPlanError(f"repo plan dependency cycle: {cycle}")
        for task_id in ready:
            order.append(task_id)
            del remaining[task_id]
        for dependencies in remaining.values():
            dependencies.difference_update(ready)
    return order


def repo_plan_view(repo_plan: Mapping[str, Any]) -> dict[str, Any]:
    repo_plan_refresh_readiness(repo_plan)
    tasks = _task_map(repo_plan)
    chain = _topological_order(tasks)
    ready = [
        task_id
        for task_id in chain
        if tasks[task_id].get("repo_task_kind") == "execution"
        and tasks[task_id].get("repo_status", "ready") == "ready"
        and all(tasks[dependency].get("repo_status", "ready") == "delivered" for dependency in tasks[task_id]["repo_depends_on"])
    ]
    decomposition_required = [
        task_id for task_id in chain
        if tasks[task_id].get("repo_task_kind") == "coordination"
        and tasks[task_id].get("repo_status") == "ready"
        and not any(item.get("repo_parent_task_id") == task_id for item in tasks.values())
    ]
    return {
        "repo_plan_id": repo_plan.get("repo_plan_id"),
        "repo_plan_revision": repo_plan.get("repo_plan_revision", 1),
        "repo_initiative": repo_plan.get("repo_initiative"),
        "repo_work_item": repo_plan.get("repo_work_item"),
        "repo_tasks": [tasks[task_id] for task_id in chain],
        "repo_chain": chain,
        "repo_ready_tasks": ready,
        "repo_decomposition_required": decomposition_required,
        "repo_planned_tasks": [
            task_id for task_id in chain
            if tasks[task_id].get("repo_task_kind") == "execution"
            and tasks[task_id].get("repo_status") == "ready"
            and task_id not in ready
        ],
        "repo_active_product_tasks": [
            tasks[task_id] for task_id in chain
            if tasks[task_id].get("repo_status") in {"implementing", "checking"}
        ],
    }


def load_repo_plan(root: str | Path) -> dict[str, Any]:
    path = repo_plan_path(root)
    if not path.is_file():
        raise RepoPlanError(f"repo plan is missing: {REPO_PLAN_RELATIVE_PATH}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RepoPlanError(f"invalid repo plan: {error}") from error
    if not isinstance(document, dict):
        raise RepoPlanError("repo plan must be an object")
    schema_version = document.get("repo_schema_version", 1)
    if schema_version not in {1, 2, REPO_PLAN_SCHEMA_VERSION}:
        raise RepoPlanError(f"unsupported repo plan schema version: {schema_version}")
    document["repo_schema_version"] = REPO_PLAN_SCHEMA_VERSION
    normalized_tasks = _task_map(document)
    document["repo_tasks"] = list(normalized_tasks.values())
    _topological_order(normalized_tasks)
    repo_plan_refresh_readiness(document)
    return document


def save_repo_plan(root: str | Path, repo_plan: Mapping[str, Any]) -> None:
    repo_plan_refresh_readiness(repo_plan)
    tasks = _task_map(repo_plan)
    if isinstance(repo_plan, dict):
        repo_plan["repo_schema_version"] = REPO_PLAN_SCHEMA_VERSION
        repo_plan["repo_tasks"] = list(tasks.values())
    _topological_order(tasks)
    path = repo_plan_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(repo_plan), indent=2, sort_keys=True) + "\n"
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def repo_plan_add_task(
    repo_plan: dict[str, Any],
    *,
    repo_task_id: str,
    repo_title: str,
    repo_description: str = "",
    repo_depends_on: list[str] | None = None,
    repo_status: str = "ready",
    repo_task_kind: str = "execution",
    repo_parent_task_id: str | None = None,
    repo_candidate_group_id: str | None = None,
    repo_priority: int = 0,
    repo_required_capabilities: list[str] | None = None,
    repo_acceptance: list[str] | None = None,
    repo_outcome: str | None = None,
    repo_scope: list[str] | None = None,
    repo_owner: str = "project",
    repo_risk: str = "component",
    repo_shell_profile: str | None = None,
    repo_checks: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    tasks = _task_map(repo_plan)
    if repo_task_id in tasks:
        raise RepoPlanError(f"repo plan task already exists: {repo_task_id}")
    if repo_status not in {"ready"}:
        raise RepoPlanError(f"unknown repo plan status: {repo_status}")
    if repo_task_kind not in REPO_TASK_KINDS:
        raise RepoPlanError(f"unknown repo task kind: {repo_task_kind}")
    if repo_parent_task_id is not None and repo_parent_task_id not in tasks:
        raise RepoPlanError(f"repo task {repo_task_id} has missing parent task: {repo_parent_task_id}")
    if repo_parent_task_id is not None and tasks[repo_parent_task_id].get("repo_task_kind") != "coordination":
        raise RepoPlanError(f"repo task {repo_task_id} parent must be a coordination task: {repo_parent_task_id}")
    if repo_task_kind == "execution" and repo_parent_task_id is not None:
        if not repo_scope or not repo_acceptance or not (repo_outcome or repo_description or repo_title):
            raise RepoPlanError("execution child requires repo_scope, repo_outcome and repo_acceptance")
    if isinstance(repo_priority, bool) or not isinstance(repo_priority, int):
        raise RepoPlanError("repo_priority must be an integer")
    task = {
        "repo_id": repo_task_id,
        "repo_title": repo_title,
        "repo_description": repo_description,
        "repo_depends_on": list(repo_depends_on or []),
        "repo_status": repo_status,
        "repo_task_kind": repo_task_kind,
        "repo_parent_task_id": repo_parent_task_id,
        "repo_candidate_group_id": repo_candidate_group_id,
        "repo_priority": repo_priority,
        "repo_required_capabilities": list(repo_required_capabilities or []),
        "repo_acceptance": list(repo_acceptance or []),
        "repo_outcome": repo_outcome or repo_description or repo_title,
        "repo_scope": list(repo_scope or []),
        "repo_owner": repo_owner,
        "repo_risk": repo_risk,
        "repo_shell_profile": repo_shell_profile,
        "repo_checks": list(repo_checks or []),
    }
    tasks[repo_task_id] = task
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    repo_plan_refresh_readiness(repo_plan)
    _topological_order(tasks)
    return repo_plan


def repo_plan_update_task(repo_plan: dict[str, Any], *, repo_task_id: str, **changes: Any) -> dict[str, Any]:
    tasks = _task_map(repo_plan)
    if repo_task_id not in tasks:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    if "repo_status" in changes:
        raise RepoPlanError("repo_status is lifecycle-managed; use agentctl lifecycle commands")
    task = tasks[repo_task_id]
    lifecycle_status = task.get("repo_status")
    structural_keys = {
        "repo_title", "repo_description", "repo_task_kind", "repo_parent_task_id",
        "repo_candidate_group_id", "repo_depends_on", "repo_priority",
        "repo_required_capabilities", "repo_acceptance", "repo_outcome", "repo_scope",
        "repo_owner", "repo_risk", "repo_shell_profile", "repo_checks",
    }
    if structural_keys.intersection(changes) and lifecycle_status in {"implementing", "checking", "blocked", "delivered"}:
        raise RepoPlanError(f"cannot change task structure after execution started: {repo_task_id}")
    for key in (
        "repo_title",
        "repo_description",
        "repo_depends_on",
        "repo_task_kind",
        "repo_parent_task_id",
        "repo_candidate_group_id",
        "repo_priority",
        "repo_required_capabilities",
        "repo_acceptance",
        "repo_outcome",
        "repo_scope",
        "repo_owner",
        "repo_risk",
        "repo_shell_profile",
        "repo_checks",
    ):
        if key in changes and changes[key] is not None:
            task[key] = changes[key]
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    _task_map(repo_plan)
    _topological_order(_task_map(repo_plan))
    repo_plan_refresh_readiness(repo_plan)
    return repo_plan


def repo_plan_remove_task(repo_plan: dict[str, Any], *, repo_task_id: str, repo_detach_dependents: bool = False) -> dict[str, Any]:
    tasks = _task_map(repo_plan)
    if repo_task_id not in tasks:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    if tasks[repo_task_id].get("repo_status") in {"implementing", "checking", "blocked", "delivered"}:
        raise RepoPlanError(f"cannot remove executing plan task: {repo_task_id}")
    dependents = [
        task_id
        for task_id, task in tasks.items()
        if repo_task_id in task["repo_depends_on"] or task.get("repo_parent_task_id") == repo_task_id
    ]
    if dependents and not repo_detach_dependents:
        raise RepoPlanError(
            f"repo plan task {repo_task_id} has dependents: {', '.join(dependents)}; "
            "update them or pass --detach-dependents"
        )
    del tasks[repo_task_id]
    for task in tasks.values():
        if repo_detach_dependents:
            task["repo_depends_on"] = [item for item in task["repo_depends_on"] if item != repo_task_id]
            if task.get("repo_parent_task_id") == repo_task_id:
                task["repo_parent_task_id"] = None
                task["repo_candidate_group_id"] = None
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    repo_plan_refresh_readiness(repo_plan)
    _topological_order(tasks)
    return repo_plan


def repo_plan_refresh_readiness(repo_plan: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize lifecycle records; dependency waiting stays derived in the view."""

    tasks = _task_map(repo_plan)
    for task_id, task in tasks.items():
        if task.get("repo_task_kind") == "coordination":
            continue
        dependencies_ready = all(tasks[dependency].get("repo_status") == "delivered" for dependency in task["repo_depends_on"])
        status = task.get("repo_status", "ready")
        if status not in REPO_PLAN_STATUSES:
            task["repo_status"] = "ready"
    if isinstance(repo_plan, dict):
        repo_plan["repo_tasks"] = list(tasks.values())
    return tasks


def repo_plan_sync_task_status(repo_plan: dict[str, Any], *, repo_task_id: str, repo_status: str) -> dict[str, Any]:
    """Apply a runtime lifecycle result to its canonical plan task."""

    tasks = _task_map(repo_plan)
    if repo_task_id not in tasks:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    if tasks[repo_task_id].get("repo_task_kind") == "coordination":
        raise RepoPlanError(f"coordination task {repo_task_id} is scheduler-managed")
    if repo_status not in REPO_PLAN_STATUSES:
        raise RepoPlanError(f"unknown repo plan status: {repo_status}")
    current = tasks[repo_task_id].get("repo_status", "ready")
    if current == repo_status:
        return repo_plan
    if repo_status == "ready" and not all(
        tasks[dependency].get("repo_status") == "delivered" for dependency in tasks[repo_task_id]["repo_depends_on"]
    ):
        raise RepoPlanError(f"plan task {repo_task_id} dependencies are not delivered")
    allowed = {
        current_status: set(events.values())
        for current_status, events in REPO_LIFECYCLE_TRANSITIONS.items()
    }
    if repo_status not in allowed.get(current, set()):
        raise RepoPlanError(f"cannot move plan task {repo_task_id} from {current} to {repo_status}")
    tasks[repo_task_id]["repo_status"] = repo_status
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    repo_plan_refresh_readiness(repo_plan)
    return repo_plan


def repo_plan_sync_coordination_status(repo_plan: dict[str, Any], *, repo_task_id: str, repo_status: str) -> dict[str, Any]:
    """Set a coordination node's aggregate lifecycle status.

    Coordination nodes never acquire a lease and therefore bypass the
    execution transition guard.  The scheduler is the only caller.
    """

    tasks = _task_map(repo_plan)
    task = tasks.get(repo_task_id)
    if task is None:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    if task.get("repo_task_kind") != "coordination":
        raise RepoPlanError(f"repo task {repo_task_id} is not a coordination task")
    if repo_status not in REPO_PLAN_STATUSES:
        raise RepoPlanError(f"unknown repo plan status: {repo_status}")
    if task.get("repo_status") != repo_status:
        task["repo_status"] = repo_status
        repo_plan["repo_tasks"] = list(tasks.values())
        repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    return repo_plan


__all__ = [
    "REPO_PLAN_RELATIVE_PATH",
    "REPO_PLAN_SCHEMA_VERSION",
    "REPO_PLAN_STATUSES",
    "REPO_TASK_KINDS",
    "RepoPlanError",
    "load_repo_plan",
    "repo_plan_add_task",
    "repo_plan_path",
    "repo_plan_remove_task",
    "repo_plan_refresh_readiness",
    "repo_plan_sync_task_status",
    "repo_plan_sync_coordination_status",
    "repo_plan_update_task",
    "repo_plan_view",
    "save_repo_plan",
]

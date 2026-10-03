"""CRUD and dependency planning for the repository's executable work plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


REPO_PLAN_RELATIVE_PATH = "agent/repo_project/repo-plan.json"
REPO_PLAN_STATUSES = frozenset({"planned", "active", "completed", "blocked"})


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
        status = task.get("repo_status", "planned")
        if status not in REPO_PLAN_STATUSES:
            raise RepoPlanError(f"unknown repo plan status for {task_id}: {status}")
        dependencies = task.get("repo_depends_on", [])
        if not isinstance(dependencies, list) or any(not isinstance(item, str) for item in dependencies):
            raise RepoPlanError(f"repo plan task {task_id} has invalid repo_depends_on")
        if task_id in dependencies:
            raise RepoPlanError(f"repo plan task {task_id} cannot depend on itself")
        task["repo_depends_on"] = list(dict.fromkeys(dependencies))
        tasks[task_id] = task
    for task_id, task in tasks.items():
        missing = [item for item in task["repo_depends_on"] if item not in tasks]
        if missing:
            raise RepoPlanError(f"repo plan task {task_id} depends on missing task(s): {', '.join(missing)}")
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
    tasks = _task_map(repo_plan)
    chain = _topological_order(tasks)
    ready = [
        task_id
        for task_id in chain
        if tasks[task_id].get("repo_status", "planned") == "planned"
        and all(tasks[dependency].get("repo_status", "planned") == "completed" for dependency in tasks[task_id]["repo_depends_on"])
    ]
    return {
        "repo_plan_id": repo_plan.get("repo_plan_id"),
        "repo_plan_revision": repo_plan.get("repo_plan_revision", 1),
        "repo_initiative": repo_plan.get("repo_initiative"),
        "repo_work_item": repo_plan.get("repo_work_item"),
        "repo_tasks": [tasks[task_id] for task_id in chain],
        "repo_chain": chain,
        "repo_ready_tasks": ready,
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
    _task_map(document)
    _topological_order(_task_map(document))
    return document


def save_repo_plan(root: str | Path, repo_plan: Mapping[str, Any]) -> None:
    tasks = _task_map(repo_plan)
    _topological_order(tasks)
    path = repo_plan_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(repo_plan), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def repo_plan_add_task(
    repo_plan: dict[str, Any],
    *,
    repo_task_id: str,
    repo_title: str,
    repo_description: str = "",
    repo_depends_on: list[str] | None = None,
    repo_status: str = "planned",
) -> dict[str, Any]:
    tasks = _task_map(repo_plan)
    if repo_task_id in tasks:
        raise RepoPlanError(f"repo plan task already exists: {repo_task_id}")
    if repo_status not in REPO_PLAN_STATUSES:
        raise RepoPlanError(f"unknown repo plan status: {repo_status}")
    task = {
        "repo_id": repo_task_id,
        "repo_title": repo_title,
        "repo_description": repo_description,
        "repo_depends_on": list(repo_depends_on or []),
        "repo_status": repo_status,
    }
    tasks[repo_task_id] = task
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    _topological_order(tasks)
    return repo_plan


def repo_plan_update_task(repo_plan: dict[str, Any], *, repo_task_id: str, **changes: Any) -> dict[str, Any]:
    tasks = _task_map(repo_plan)
    if repo_task_id not in tasks:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    task = tasks[repo_task_id]
    for key in ("repo_title", "repo_description", "repo_status", "repo_depends_on"):
        if key in changes and changes[key] is not None:
            task[key] = changes[key]
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    _task_map(repo_plan)
    _topological_order(_task_map(repo_plan))
    return repo_plan


def repo_plan_remove_task(repo_plan: dict[str, Any], *, repo_task_id: str, repo_detach_dependents: bool = False) -> dict[str, Any]:
    tasks = _task_map(repo_plan)
    if repo_task_id not in tasks:
        raise RepoPlanError(f"unknown repo plan task: {repo_task_id}")
    dependents = [task_id for task_id, task in tasks.items() if repo_task_id in task["repo_depends_on"]]
    if dependents and not repo_detach_dependents:
        raise RepoPlanError(
            f"repo plan task {repo_task_id} has dependents: {', '.join(dependents)}; "
            "update them or pass --detach-dependents"
        )
    del tasks[repo_task_id]
    for task in tasks.values():
        if repo_detach_dependents:
            task["repo_depends_on"] = [item for item in task["repo_depends_on"] if item != repo_task_id]
    repo_plan["repo_tasks"] = list(tasks.values())
    repo_plan["repo_plan_revision"] = int(repo_plan.get("repo_plan_revision", 1)) + 1
    _topological_order(tasks)
    return repo_plan


__all__ = [
    "REPO_PLAN_RELATIVE_PATH",
    "REPO_PLAN_STATUSES",
    "RepoPlanError",
    "load_repo_plan",
    "repo_plan_add_task",
    "repo_plan_path",
    "repo_plan_remove_task",
    "repo_plan_update_task",
    "repo_plan_view",
    "save_repo_plan",
]

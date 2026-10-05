"""Project-facing views and Goal synchronization.

This module is deliberately small: it reads the canonical Goal and Plan and
produces the project view consumed by the CLI. Scheduling and execution facts
remain in their own modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .repo_diagnostics import repo_next_action
from .repo_plan import RepoPlanError, load_repo_plan, repo_plan_view


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_repo_goal_objective(root: str | Path) -> str:
    goal = _read_json(Path(root) / "agent" / "repo-goal.json", {}) or {}
    value = goal.get("repo_objective", "") if isinstance(goal, Mapping) else ""
    return value if isinstance(value, str) else ""


def sync_repo_goal_from_plan(root: str | Path) -> None:
    """Refresh derived Goal execution fields from the canonical task graph."""

    root_path = Path(root)
    goal_path = root_path / "agent" / "repo-goal.json"
    scheduler_context = root_path / "agent" / "repo_tmp" / "harness" / "repo-scheduler.json"
    if scheduler_context.exists() or not goal_path.exists():
        return
    goal = _read_json(goal_path, {})
    if not isinstance(goal, dict):
        return
    try:
        view = repo_plan_view(load_repo_plan(root_path))
    except RepoPlanError:
        return

    tasks = view["repo_tasks"]
    active = next(
        (task for task in tasks if task.get("repo_status") in {"implementing", "checking", "blocked"}),
        None,
    )
    ready = view["repo_ready_tasks"]
    execution = goal.setdefault("repo_execution", {})
    if isinstance(execution, dict):
        if active is not None:
            status = active["repo_status"]
            execution["repo_active_task"] = active["repo_id"]
            execution["repo_next_action"] = "resolve-repo-blockers" if status == "blocked" else repo_next_action(status)
        else:
            execution["repo_active_task"] = None
            execution["repo_next_action"] = "run" if ready else ("wait-dependencies" if view.get("repo_planned_tasks") else "done")

    work_item_id = view.get("repo_work_item")
    work_items = goal.get("repo_work_items")
    if isinstance(work_items, list):
        work_item = next(
            (item for item in work_items if isinstance(item, dict) and item.get("repo_id") == work_item_id),
            None,
        )
        if isinstance(work_item, dict):
            product_root = next(
                (task for task in tasks if task.get("repo_task_kind") == "coordination" and task.get("repo_parent_task_id") is None),
                None,
            )
            statuses = [task.get("repo_status") for task in tasks if task.get("repo_task_kind") == "execution"]
            root_status = product_root.get("repo_status") if product_root else (
                "delivered" if statuses and all(status == "delivered" for status in statuses) else None
            )
            if root_status == "delivered":
                work_item["repo_status"] = "completed"
            elif root_status == "blocked" or "blocked" in statuses:
                work_item["repo_status"] = "blocked"
            elif any(status in {"implementing", "checking"} for status in statuses):
                work_item["repo_status"] = "active"
            else:
                work_item["repo_status"] = "ready"
            progress = work_item.get("repo_progress")
            if isinstance(progress, dict):
                progress["repo_iterations_completed"] = 1 if root_status == "delivered" else 0
                progress["repo_iterations_total"] = 1
            initiative = goal.get("repo_initiative")
            if isinstance(initiative, dict):
                initiative["repo_status"] = work_item.get("repo_status", "ready")

    goal_path.write_text(json.dumps(goal, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def select_repo_ready_task(root: str | Path, requested_task_id: str | None) -> str:
    view = repo_plan_view(load_repo_plan(root))
    if requested_task_id:
        task = next((item for item in view["repo_tasks"] if item.get("repo_id") == requested_task_id), None)
        if task is None:
            raise RepoPlanError(f"unknown repo plan task: {requested_task_id}")
        if task.get("repo_status") != "ready":
            raise RepoPlanError(f"repo plan task {requested_task_id} is not ready: {task.get('repo_status')}")
        return requested_task_id
    if not view["repo_ready_tasks"]:
        raise RepoPlanError("repo plan has no ready task")
    return view["repo_ready_tasks"][0]


__all__ = [
    "load_repo_goal_objective",
    "select_repo_ready_task",
    "sync_repo_goal_from_plan",
]

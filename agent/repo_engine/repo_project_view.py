"""Project-facing views over the canonical Goal and Plan.

This module is deliberately small: it reads the canonical Goal and Plan and
produces the project view consumed by the CLI. It never writes either file;
scheduling and execution facts remain in their own modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .repo_plan import RepoPlanError, load_repo_plan, repo_plan_view


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_repo_goal_objective(root: str | Path) -> str:
    goal = _read_json(Path(root) / "agent" / "repo-goal.json", {}) or {}
    value = goal.get("repo_objective", "") if isinstance(goal, Mapping) else ""
    return value if isinstance(value, str) else ""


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
]

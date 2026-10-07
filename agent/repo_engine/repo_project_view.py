"""Project-facing views over the canonical Goal and Plan.

This module is deliberately small: it reads the canonical Goal and Plan and
produces the project view consumed by the CLI. It never writes either file;
scheduling and execution facts remain in their own modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .repo_evidence import bind_repo_success_conditions_to_evidence, repo_evidence_from_dict
from .repo_delivery import RepoDeliveryIdentity
from .repo_git_guard import repo_snapshot


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_repo_goal_objective(root: str | Path) -> str:
    goal = _read_json(Path(root) / "agent" / "repo-goal.json", {}) or {}
    value = goal.get("repo_objective", "") if isinstance(goal, Mapping) else ""
    return value if isinstance(value, str) else ""


def repo_accepted_root_tasks(root: str | Path, roots: list[Mapping[str, Any]]) -> list[str]:
    """Count an exact main-tree receipt, never agents or intermediate parents."""
    harness = Path(root) / "agent" / "agent_tmp" / "harness"
    try:
        receipt = RepoDeliveryIdentity.from_dict(_read_json(harness / "repo-delivery.json", {})).to_dict()
        task = next((task for task in roots if task["repo_id"] == receipt.get("repo_task_id") and task.get("repo_status") == "delivered"), None)
        if task is None:
            return []
        evidence = repo_evidence_from_dict(_read_json(harness / f"repo-integration-{task['repo_id']}.json", {}))
        evidence = bind_repo_success_conditions_to_evidence(evidence, task.get("repo_acceptance", []))
        snapshot = repo_snapshot(root)
        if not evidence.repo_passed or evidence.repo_digest != receipt.get("repo_evidence_digest"):
            return []
        if any(receipt.get(field) != snapshot[field] or getattr(evidence, field) != snapshot[field] for field in ("repo_head_revision", "repo_content_digest")):
            return []
        return [str(task["repo_id"])]
    except (OSError, ValueError, TypeError, KeyError):
        return []


__all__ = [
    "load_repo_goal_objective",
    "repo_accepted_root_tasks",
]

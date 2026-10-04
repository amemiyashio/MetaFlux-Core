"""Deterministic recursive task decomposition and plan patch validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .repo_plan import RepoPlanError, _topological_order, _task_map, repo_plan_add_task, repo_plan_update_task


class RepoDecompositionError(RepoPlanError):
    """Raised when a decomposition would create an unusable project graph."""


@dataclass(frozen=True)
class RepoPlanPatch:
    repo_parent_task_id: str
    repo_add_tasks: tuple[Mapping[str, Any], ...] = ()
    repo_update_tasks: tuple[Mapping[str, Any], ...] = ()
    repo_remove_task_ids: tuple[str, ...] = ()
    repo_reason: str = "automatic decomposition"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_parent_task_id": self.repo_parent_task_id,
            "repo_add_tasks": [dict(item) for item in self.repo_add_tasks],
            "repo_update_tasks": [dict(item) for item in self.repo_update_tasks],
            "repo_remove_task_ids": list(self.repo_remove_task_ids),
            "repo_reason": self.repo_reason,
        }


def _scope_conflicts(tasks: list[Mapping[str, Any]]) -> list[str]:
    conflicts: list[str] = []
    for index, left in enumerate(tasks):
        left_scope = set(left.get("repo_scope", []))
        for right in tasks[index + 1:]:
            right_scope = set(right.get("repo_scope", []))
            if left_scope & right_scope and left.get("repo_candidate_group_id") is None and right.get("repo_candidate_group_id") is None:
                conflicts.append(f"{left.get('repo_id')} and {right.get('repo_id')} overlap scope")
    return conflicts


def validate_repo_plan_patch(plan: Mapping[str, Any], patch: RepoPlanPatch) -> None:
    tasks = _task_map(plan)
    parent = tasks.get(patch.repo_parent_task_id)
    if parent is None or parent.get("repo_task_kind") != "coordination":
        raise RepoDecompositionError("decomposition parent must be an existing coordination task")
    if parent.get("repo_status") in {"implementing", "checking", "delivered"} or (
        parent.get("repo_status") == "blocked" and not parent.get("repo_decomposition_error")
    ):
        raise RepoDecompositionError("decomposition parent is not open for expansion")
    remove_ids = set(patch.repo_remove_task_ids)
    if len(remove_ids) != len(patch.repo_remove_task_ids):
        raise RepoDecompositionError("decomposition removal ids must be unique")
    missing_removals = sorted(remove_ids - set(tasks))
    if missing_removals:
        raise RepoDecompositionError("decomposition removal task is missing: " + ", ".join(missing_removals))
    if patch.repo_parent_task_id in remove_ids:
        raise RepoDecompositionError("decomposition parent cannot be removed by its own patch")
    for task_id, task in tasks.items():
        if task_id in remove_ids:
            continue
        if set(task.get("repo_depends_on", ())) & remove_ids:
            raise RepoDecompositionError(f"cannot remove dependency of existing task: {task_id}")
        if task.get("repo_parent_task_id") in remove_ids:
            raise RepoDecompositionError(f"cannot remove parent of existing task: {task_id}")
    additions = [dict(item) for item in patch.repo_add_tasks]
    ids = [item.get("repo_id") for item in additions]
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise RepoDecompositionError("every decomposed task needs a repo_id")
    if len(ids) != len(set(ids)) or any(item in tasks for item in ids):
        raise RepoDecompositionError("decomposition task ids must be unique")
    remaining = [task for task_id, task in tasks.items() if task_id not in remove_ids]
    combined = remaining + additions
    combined_map = {item["repo_id"]: dict(item) for item in combined}
    update_ids = [item.get("repo_id") for item in patch.repo_update_tasks]
    if any(not isinstance(item, str) or item not in tasks or item in remove_ids for item in update_ids):
        raise RepoDecompositionError("decomposition update must target an existing retained task")
    if len(update_ids) != len(set(update_ids)):
        raise RepoDecompositionError("decomposition update ids must be unique")
    for update in patch.repo_update_tasks:
        task_id = str(update["repo_id"])
        candidate = dict(combined_map[task_id])
        candidate.update({key: value for key, value in dict(update).items() if key != "repo_id"})
        combined_map[task_id] = candidate
    for item in additions:
        if item.get("repo_task_kind", "execution") not in {"coordination", "execution"}:
            raise RepoDecompositionError(f"invalid repo_task_kind for {item['repo_id']}")
        if item.get("repo_task_kind", "execution") == "execution":
            required = ("repo_scope", "repo_outcome", "repo_acceptance")
            if any(not item.get(key) for key in required):
                raise RepoDecompositionError(f"leaf task {item['repo_id']} lacks scope, outcome or acceptance")
        item_parent = item.get("repo_parent_task_id")
        if item_parent not in combined_map:
            raise RepoDecompositionError(f"decomposed task {item['repo_id']} has missing parent: {item_parent}")
        if combined_map[item_parent].get("repo_task_kind") != "coordination":
            raise RepoDecompositionError(f"decomposed task {item['repo_id']} parent must be coordination")
    for item in additions:
        for dep in item.get("repo_depends_on", []):
            if dep not in combined_map:
                raise RepoDecompositionError(f"decomposition dependency is missing: {dep}")
    for task_id, item in combined_map.items():
        if item.get("repo_parent_task_id") in remove_ids:
            raise RepoDecompositionError(f"updated task {task_id} has a removed parent")
        if set(item.get("repo_depends_on", ())) & remove_ids:
            raise RepoDecompositionError(f"updated task {task_id} has a removed dependency")
        missing = set(item.get("repo_depends_on", ())) - set(combined_map)
        if missing:
            raise RepoDecompositionError(f"decomposition dependency is missing: {', '.join(sorted(missing))}")
    _topological_order(combined_map)
    conflicts = _scope_conflicts(additions)
    if conflicts:
        raise RepoDecompositionError("; ".join(conflicts))
    parent_acceptance = set(parent.get("repo_acceptance", []))
    child_acceptance = {condition for item in additions for condition in item.get("repo_acceptance", [])}
    missing = sorted(parent_acceptance - child_acceptance)
    if missing and additions:
        raise RepoDecompositionError("child acceptance does not cover parent conditions: " + ", ".join(missing))


def apply_repo_plan_patch(plan: dict[str, Any], patch: RepoPlanPatch) -> dict[str, Any]:
    validate_repo_plan_patch(plan, patch)
    old_revision = int(plan.get("repo_plan_revision", 1))
    for plan_task in plan.get("repo_tasks", []):
        if plan_task.get("repo_id") == patch.repo_parent_task_id:
            plan_task.pop("repo_decomposition_error", None)
            if plan_task.get("repo_status") == "blocked":
                plan_task["repo_status"] = "ready"
            break
    for task_id in patch.repo_remove_task_ids:
        tasks = _task_map(plan)
        if task_id in tasks:
            plan["repo_tasks"] = [item for item in tasks.values() if item["repo_id"] != task_id]
    pending = [dict(item) for item in patch.repo_add_tasks]
    while pending:
        ready = [item for item in pending if item.get("repo_parent_task_id") in _task_map(plan)]
        if not ready:
            raise RepoDecompositionError("decomposition additions have an unresolved parent order")
        for item in ready:
            pending.remove(item)
            values = dict(item)
            repo_plan_add_task(
                plan,
                repo_task_id=values["repo_id"], repo_title=values.get("repo_title", values["repo_id"]),
                repo_description=values.get("repo_description", ""), repo_depends_on=list(values.get("repo_depends_on", [])),
                repo_status="ready", repo_task_kind=values.get("repo_task_kind", "execution"),
                repo_parent_task_id=values.get("repo_parent_task_id"), repo_candidate_group_id=values.get("repo_candidate_group_id"),
                repo_priority=int(values.get("repo_priority", 0)), repo_required_capabilities=list(values.get("repo_required_capabilities", [])),
                repo_acceptance=list(values.get("repo_acceptance", [])), repo_outcome=values.get("repo_outcome"),
                repo_scope=list(values.get("repo_scope", [])), repo_owner=values.get("repo_owner", "project"),
                repo_risk=values.get("repo_risk", "component"), repo_shell_profile=values.get("repo_shell_profile"),
            )
    for item in patch.repo_update_tasks:
        values = dict(item)
        task_id = values.pop("repo_id", None)
        if not task_id:
            raise RepoDecompositionError("updated task needs repo_id")
        repo_plan_update_task(plan, repo_task_id=task_id, **values)
    plan["repo_plan_revision"] = old_revision + 1
    return plan


def decompose_repo_task(plan: Mapping[str, Any], *, repo_parent_task_id: str, repo_tasks: list[Mapping[str, Any]], repo_reason: str = "automatic decomposition") -> RepoPlanPatch:
    patch = RepoPlanPatch(repo_parent_task_id, tuple(repo_tasks), repo_reason=repo_reason)
    try:
        validate_repo_plan_patch(plan, patch)
    except RepoDecompositionError as error:
        if isinstance(plan, dict):
            tasks = _task_map(plan)
            parent = tasks.get(repo_parent_task_id)
            if parent is not None and parent.get("repo_task_kind") == "coordination" and parent.get("repo_status") == "ready":
                parent["repo_status"] = "blocked"
                parent["repo_next_action"] = "replan"
                plan["repo_tasks"] = list(tasks.values())
                plan["repo_plan_revision"] = int(plan.get("repo_plan_revision", 1)) + 1
                parent["repo_decomposition_error"] = str(error)
        raise
    return patch


__all__ = ["RepoDecompositionError", "RepoPlanPatch", "apply_repo_plan_patch", "decompose_repo_task", "validate_repo_plan_patch"]

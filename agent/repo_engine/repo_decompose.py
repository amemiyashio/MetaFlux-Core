"""Deterministic recursive task decomposition and plan patch validation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any, Mapping

from .repo_lifecycle import repo_transition_task
from .repo_context import RepoContextError, _validate_path
from .repo_environment import RepoEnvironmentError, repo_select_shell_profile, resolve_repo_environment, run_repo_in_environment
from .repo_plan import RepoPlanError, _active_task_ids, _scheduling_dependencies, _topological_order, _task_map


class RepoDecompositionError(RepoPlanError):
    """Raised when a decomposition would create an unusable project graph."""


@dataclass(frozen=True)
class RepoPlanPatch:
    repo_parent_task_id: str
    repo_add_tasks: tuple[Mapping[str, Any], ...] = ()
    repo_update_tasks: tuple[Mapping[str, Any], ...] = ()
    repo_remove_task_ids: tuple[str, ...] = ()
    repo_reason: str = "automatic decomposition"
    repo_activate_root_task_id: str | None = None
    repo_plan_context: Mapping[str, str] | None = None

    @classmethod
    def from_dict(cls, document: Mapping[str, Any], *, repo_parent_task_id: str | None = None) -> "RepoPlanPatch":
        parent_id = document.get("repo_parent_task_id", repo_parent_task_id)
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise RepoDecompositionError("patch needs a non-empty repo_parent_task_id")
        for field in ("repo_add_tasks", "repo_update_tasks", "repo_remove_task_ids"):
            values = document.get(field, [])
            if not isinstance(values, list):
                raise RepoDecompositionError(f"patch {field} must be an array")
            if field == "repo_remove_task_ids":
                valid = all(isinstance(item, str) and item.strip() for item in values)
            else:
                valid = all(isinstance(item, Mapping) for item in values)
            if not valid:
                raise RepoDecompositionError(f"patch {field} contains invalid entries")
        reason = document.get("repo_reason", "automatic decomposition")
        if not isinstance(reason, str):
            raise RepoDecompositionError("patch repo_reason must be a string")
        activation = document.get("repo_activate_root_task_id")
        if activation is not None and (not isinstance(activation, str) or not activation.strip()):
            raise RepoDecompositionError("repo_activate_root_task_id must be a non-empty string")
        context = document.get("repo_plan_context")
        if activation is not None and context is None:
            raise RepoDecompositionError("root activation needs a new plan context")
        if context is not None and (
            activation is None or not isinstance(context, Mapping)
            or set(context) != {"repo_plan_id", "repo_initiative", "repo_work_item"}
            or any(not isinstance(value, str) or not value.strip() for value in context.values())
        ):
            raise RepoDecompositionError("root activation context needs plan, initiative and work-item identities")
        return cls(parent_id, tuple(document.get("repo_add_tasks", [])), tuple(document.get("repo_update_tasks", [])),
                   tuple(document.get("repo_remove_task_ids", [])), reason, activation, context)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "repo_parent_task_id": self.repo_parent_task_id,
            "repo_add_tasks": [dict(item) for item in self.repo_add_tasks],
            "repo_update_tasks": [dict(item) for item in self.repo_update_tasks],
            "repo_remove_task_ids": list(self.repo_remove_task_ids),
            "repo_reason": self.repo_reason,
        }
        if self.repo_activate_root_task_id is not None:
            result["repo_activate_root_task_id"] = self.repo_activate_root_task_id
        if self.repo_plan_context is not None:
            result["repo_plan_context"] = dict(self.repo_plan_context)
        return result


def _scope_conflicts(tasks: Mapping[str, Mapping[str, Any]], changed_ids: set[str]) -> list[str]:
    def prerequisites(task_id: str) -> set[str]:
        result: set[str] = set()
        pending = list(_scheduling_dependencies(tasks, task_id))
        while pending:
            dependency = pending.pop()
            if dependency not in result:
                result.add(dependency)
                pending.extend(_scheduling_dependencies(tasks, dependency))
        return result

    leaves = [task for task in tasks.values() if task["repo_task_kind"] == "execution"]
    conflicts = []
    for index, left in enumerate(leaves):
        for right in leaves[index + 1:]:
            if not changed_ids.intersection({left["repo_id"], right["repo_id"]}):
                continue
            group = left.get("repo_candidate_group_id")
            if group is not None and group == right.get("repo_candidate_group_id"):
                continue
            if left["repo_id"] in prerequisites(right["repo_id"]) or right["repo_id"] in prerequisites(left["repo_id"]):
                continue
            left_paths = [PurePosixPath(path.replace("\\", "/")).parts for path in left["repo_scope"]]
            right_paths = [PurePosixPath(path.replace("\\", "/")).parts for path in right["repo_scope"]]
            if any(a[:len(b)] == b or b[:len(a)] == a for a in left_paths for b in right_paths):
                conflicts.append(f"{left['repo_id']} and {right['repo_id']} overlap scope")
    return conflicts


def _patched_tasks(plan: Mapping[str, Any], patch: RepoPlanPatch) -> dict[str, dict[str, Any]]:
    patch = RepoPlanPatch.from_dict(patch.to_dict())
    tasks = _task_map(plan)
    parent = tasks.get(patch.repo_parent_task_id)
    if parent is None or parent["repo_task_kind"] != "coordination":
        raise RepoDecompositionError("decomposition parent must be an existing coordination task")
    activation = patch.repo_activate_root_task_id
    if activation is not None:
        if (activation in tasks or parent["repo_parent_task_id"] is not None
            or patch.repo_parent_task_id not in _active_task_ids(plan, tasks)
            or patch.repo_update_tasks or patch.repo_remove_task_ids):
            raise RepoDecompositionError("root activation must add a new root while retaining every existing task")
    elif patch.repo_parent_task_id not in _active_task_ids(plan, tasks):
        raise RepoDecompositionError("retained tasks are read-only; replan the active root")
    if activation is None and ((patch.repo_add_tasks or patch.repo_remove_task_ids) and parent["repo_status"] in {"checking", "delivered"}
            or parent["repo_status"] == "blocked" and not parent.get("repo_decomposition_error")):
        raise RepoDecompositionError("decomposition parent is not open for expansion")
    remove_ids = set(patch.repo_remove_task_ids)
    if len(remove_ids) != len(patch.repo_remove_task_ids) or not remove_ids <= tasks.keys():
        raise RepoDecompositionError("decomposition removal ids must be unique existing tasks")
    if patch.repo_parent_task_id in remove_ids:
        raise RepoDecompositionError("decomposition parent cannot be removed by its own patch")
    candidate = {task_id: task for task_id, task in tasks.items() if task_id not in remove_ids}
    changed_ids: set[str] = set()
    for raw in patch.repo_add_tasks:
        if not isinstance(raw, Mapping):
            raise RepoDecompositionError("every decomposed task must be an object")
        item = dict(raw)
        task_id = item.get("repo_id")
        if not isinstance(task_id, str) or not task_id.strip() or task_id in tasks or task_id in candidate:
            raise RepoDecompositionError("decomposition task ids must be unique non-empty strings")
        item.setdefault("repo_title", task_id)
        item.setdefault("repo_description", item["repo_title"])
        item.setdefault("repo_owner", parent["repo_owner"])
        item.setdefault("repo_risk", parent["repo_risk"])
        item["repo_status"] = "ready"
        if item.get("repo_task_kind", "execution") == "execution" and any(not item.get(key) for key in ("repo_scope", "repo_outcome", "repo_acceptance")):
            raise RepoDecompositionError(f"leaf task {task_id} lacks scope, outcome or acceptance")
        if not item.get("repo_parent_task_id") and not (
            task_id == activation and item.get("repo_task_kind") == "coordination"
        ):
            raise RepoDecompositionError(f"decomposed task {task_id} needs a parent")
        candidate[task_id] = item
        changed_ids.add(task_id)
    updated_ids: set[str] = set()
    for raw in patch.repo_update_tasks:
        if not isinstance(raw, Mapping):
            raise RepoDecompositionError("updated task must be an object")
        task_id = raw.get("repo_id")
        if not isinstance(task_id, str) or task_id not in tasks or task_id not in candidate or task_id in updated_ids:
            raise RepoDecompositionError("decomposition update must target a unique retained task")
        if "repo_status" in raw:
            raise RepoDecompositionError("repo_status is lifecycle-managed")
        if len(raw) > 1 and tasks[task_id]["repo_status"] != "ready":
            raise RepoDecompositionError(f"cannot change task structure after execution started: {task_id}")
        candidate[task_id].update(raw)
        updated_ids.add(task_id)
        if any(key in raw for key in ("repo_scope", "repo_depends_on", "repo_task_kind", "repo_parent_task_id", "repo_candidate_group_id")):
            changed_ids.add(task_id)
    try:
        candidate_plan = {**plan, "repo_tasks": list(candidate.values())}
        if activation is not None:
            candidate_plan["repo_active_root_task_id"] = activation
        candidate = _task_map(candidate_plan)
        _topological_order(candidate)
    except RepoPlanError as error:
        raise RepoDecompositionError(str(error)) from error
    for task_id in changed_ids | updated_ids | remove_ids:
        cursor = task_id
        subtree = tasks if task_id in remove_ids else candidate
        expected_parent = activation or patch.repo_parent_task_id
        while cursor is not None and cursor != expected_parent:
            cursor = subtree[cursor].get("repo_parent_task_id")
        if cursor is None:
            raise RepoDecompositionError(f"patch task is outside its parent subtree: {task_id}")
    for task_id in changed_ids | updated_ids:
        item = candidate[task_id]
        if item["repo_task_kind"] == "execution" and any(not item[key] for key in ("repo_scope", "repo_outcome", "repo_acceptance")):
            raise RepoDecompositionError(f"leaf task {task_id} lacks scope, outcome or acceptance")
        try:
            for path in item["repo_scope"]:
                _validate_path(path, "repo_scope")
            repo_select_shell_profile(item)
        except (RepoContextError, RepoEnvironmentError) as error:
            raise RepoDecompositionError(str(error)) from error
    active_ids = _active_task_ids(candidate_plan, candidate)
    conflicts = _scope_conflicts({task_id: item for task_id, item in candidate.items() if task_id in active_ids}, changed_ids)
    if conflicts:
        raise RepoDecompositionError("; ".join(conflicts))
    # Coverage belongs to the resulting subtree, including retained children.
    if patch.repo_add_tasks or patch.repo_remove_task_ids:
        coverage_parent = activation or patch.repo_parent_task_id
        descendants = []
        for item in candidate.values():
            cursor = item.get("repo_parent_task_id")
            while cursor is not None:
                if cursor == coverage_parent:
                    descendants.append(item)
                    break
                cursor = candidate[cursor].get("repo_parent_task_id")
        coverage = {condition for item in descendants for condition in item["repo_acceptance"]}
        missing = set(candidate[coverage_parent]["repo_acceptance"]) - coverage
        if missing and descendants:
            raise RepoDecompositionError("child acceptance does not cover parent conditions: " + ", ".join(sorted(missing)))
    return candidate


def validate_repo_plan_patch(plan: Mapping[str, Any], patch: RepoPlanPatch) -> None:
    _patched_tasks(plan, patch)


def apply_repo_plan_patch(plan: dict[str, Any], patch: RepoPlanPatch) -> dict[str, Any]:
    candidate = _patched_tasks(plan, patch)
    result = deepcopy(plan)
    result["repo_tasks"] = list(candidate.values())
    if patch.repo_activate_root_task_id is not None:
        result["repo_active_root_task_id"] = patch.repo_activate_root_task_id
    if patch.repo_plan_context is not None:
        result.update(patch.repo_plan_context)
    parent = candidate[patch.repo_activate_root_task_id or patch.repo_parent_task_id]
    parent.pop("repo_decomposition_error", None)
    parent.pop("repo_next_action", None)
    if parent["repo_status"] == "blocked":
        repo_transition_task(result, repo_task_id=patch.repo_parent_task_id, repo_status="ready", repo_reason="replan")
    result["repo_plan_revision"] = int(plan.get("repo_plan_revision", 1)) + 1
    plan.clear()
    plan.update(result)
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
                repo_transition_task(plan, repo_task_id=repo_parent_task_id, repo_status="blocked", repo_reason="replan")
                parent = next(item for item in plan["repo_tasks"] if item["repo_id"] == repo_parent_task_id)
                parent["repo_next_action"] = "replan"
                parent["repo_decomposition_error"] = str(error)
        raise
    return patch


def run_repo_decomposer(
    root: str | Path,
    plan: Mapping[str, Any],
    *,
    repo_parent_task_id: str,
    repo_command: tuple[str, ...],
    repo_goal: Mapping[str, Any] | None = None,
    repo_timeout: int = 300,
) -> RepoPlanPatch:
    """Ask a project planner for a patch, then validate its shape locally.

    The planner is a stateless Nix command. It receives the current parent,
    plan, and optional goal as JSON on stdin and must emit one ``RepoPlanPatch``
    object on stdout. It never writes the plan directly; the scheduler remains
    the only mutation path.
    """

    tasks = _task_map(plan)
    parent = tasks.get(repo_parent_task_id)
    if parent is None or parent.get("repo_task_kind") != "coordination":
        raise RepoDecompositionError("planner parent must be an existing coordination task")
    if not repo_command or not all(isinstance(item, str) and item for item in repo_command):
        raise RepoDecompositionError("planner command must be a non-empty argv")
    environment = resolve_repo_environment(root, parent)
    project = Path(root) / "agent/repo_project"
    profile_path = project / "repo-profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
    owners = [json.loads(path.read_text()) for path in sorted((project / "repo_owners").glob("repo-*.json"))]
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True)
    source_paths = [path for path in tracked.stdout.split("\0") if path and not path.startswith(("agent/", "references/", ".git"))]
    request = {
        "repo_parent_task": dict(parent),
        "repo_plan": dict(plan),
        "repo_goal": dict(repo_goal or {}),
        "repo_project_context": {
            "repo_profile": profile,
            "repo_owners": owners,
            "repo_source_paths": source_paths,
        },
    }
    try:
        completed = run_repo_in_environment(
            root, environment, repo_command, timeout=repo_timeout,
            input_text=json.dumps(request, sort_keys=True),
        )
    except subprocess.TimeoutExpired as error:
        raise RepoDecompositionError(f"planner command timed out after {repo_timeout} seconds") from error
    if completed.returncode != 0:
        raise RepoDecompositionError(
            f"planner command failed ({completed.returncode}): {(completed.stderr or completed.stdout).strip()}"
        )
    try:
        document = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RepoDecompositionError(f"planner output is not valid JSON: {error}") from error
    if not isinstance(document, Mapping):
        raise RepoDecompositionError("planner output must be a JSON object")
    if document.get("repo_parent_task_id", repo_parent_task_id) != repo_parent_task_id:
        raise RepoDecompositionError("planner output targets a different parent")
    patch = RepoPlanPatch.from_dict(document, repo_parent_task_id=repo_parent_task_id)
    if not (patch.repo_add_tasks or patch.repo_update_tasks or patch.repo_remove_task_ids):
        raise RepoDecompositionError("planner produced an empty patch")
    validate_repo_plan_patch(plan, patch)
    return patch


__all__ = ["RepoDecompositionError", "RepoPlanPatch", "apply_repo_plan_patch", "decompose_repo_task", "run_repo_decomposer", "validate_repo_plan_patch"]

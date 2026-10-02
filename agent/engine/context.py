"""Task context and check-plan validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Mapping


class ContextError(ValueError):
    """Raised when a task context is incomplete or malformed."""


@dataclass(frozen=True)
class CheckSpec:
    """One executable check. Arguments are passed directly to subprocess."""

    id: str
    argv: tuple[str, ...]
    timeout_seconds: int = 300
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "argv": list(self.argv),
            "timeout_seconds": self.timeout_seconds,
            "optional": self.optional,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], index: int = 0) -> "CheckSpec":
        if not isinstance(value, Mapping):
            raise ContextError(f"check {index} must be an object")
        check_id = value.get("id")
        argv = value.get("argv")
        timeout = value.get("timeout_seconds", 300)
        optional = value.get("optional", False)
        if not isinstance(check_id, str) or not check_id.strip():
            raise ContextError(f"check {index} requires a non-empty id")
        if not isinstance(argv, (list, tuple)) or not argv or not all(
            isinstance(item, str) and item for item in argv
        ):
            raise ContextError(f"check {check_id} requires a non-empty argv list")
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ContextError(f"check {check_id} timeout_seconds must be a positive integer")
        if not isinstance(optional, bool):
            raise ContextError(f"check {check_id} optional must be boolean")
        return cls(check_id.strip(), tuple(argv), timeout, optional)


@dataclass(frozen=True)
class TaskContext:
    """The complete input needed to execute one harness task."""

    objective: str
    success_conditions: tuple[str, ...] = ()
    scope: tuple[str, ...] = ()
    owner: str = "project"
    risk: str = "component"
    checks: tuple[CheckSpec, ...] = ()
    publication: str = "local"
    task_id: str = "task-0001"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "objective": self.objective,
            "success_conditions": list(self.success_conditions),
            "scope": list(self.scope),
            "owner": self.owner,
            "risk": self.risk,
            "checks": [check.to_dict() for check in self.checks],
            "publication": self.publication,
            "metadata": dict(self.metadata),
        }


def _validate_path(path: str, field_name: str) -> None:
    if not isinstance(path, str) or not path.strip():
        raise ContextError(f"{field_name} entries must be non-empty strings")
    normalized = path.replace("\\", "/")
    parsed = PurePosixPath(normalized)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ContextError(f"{field_name} entry escapes the repository: {path}")


def validate_context(context: TaskContext) -> TaskContext:
    if not isinstance(context.objective, str) or not context.objective.strip():
        raise ContextError("objective must be a non-empty string")
    if not isinstance(context.success_conditions, tuple) or not context.success_conditions:
        raise ContextError("success_conditions must contain at least one condition")
    if not all(isinstance(item, str) and item.strip() for item in context.success_conditions):
        raise ContextError("success_conditions entries must be non-empty strings")
    if not isinstance(context.task_id, str) or not context.task_id.strip():
        raise ContextError("task_id must be a non-empty string")
    if not isinstance(context.owner, str) or not context.owner.strip():
        raise ContextError("owner must be a non-empty string")
    if not isinstance(context.metadata, Mapping):
        raise ContextError("metadata must be an object")
    if context.risk not in {"maintenance", "component", "cross-component", "performance", "release"}:
        raise ContextError("risk must be maintenance, component, cross-component, performance, or release")
    if context.publication not in {"local", "commit", "publish"}:
        raise ContextError("publication must be local, commit, or publish")
    if not isinstance(context.scope, tuple) or not context.scope or len(set(context.scope)) != len(context.scope):
        raise ContextError("scope must contain unique repository-relative paths")
    for path in context.scope:
        _validate_path(path, "scope")
    if not isinstance(context.checks, tuple) or not context.checks or len({check.id for check in context.checks}) != len(context.checks):
        raise ContextError("checks must contain at least one unique check")
    for index, check in enumerate(context.checks):
        if not isinstance(check, CheckSpec):
            raise ContextError(f"check {index} is not a CheckSpec")
        CheckSpec.from_dict(check.to_dict(), index)
    return context


def context_from_dict(value: Mapping[str, Any]) -> TaskContext:
    if not isinstance(value, Mapping):
        raise ContextError("task context must be an object")
    raw_checks = value.get("checks", [])
    if not isinstance(raw_checks, list):
        raise ContextError("checks must be a list")
    raw_success_conditions = value.get("success_conditions", [])
    if not isinstance(raw_success_conditions, list):
        raise ContextError("success_conditions must be a list")
    context = TaskContext(
        task_id=value.get("task_id", "task-0001"),
        objective=value.get("objective", ""),
        success_conditions=tuple(raw_success_conditions),
        scope=tuple(value.get("scope", [])),
        owner=value.get("owner", "project"),
        risk=value.get("risk", "component"),
        checks=tuple(CheckSpec.from_dict(item, index) for index, item in enumerate(raw_checks)),
        publication=value.get("publication", "local"),
        metadata=value.get("metadata", {}),
    )
    return validate_context(context)

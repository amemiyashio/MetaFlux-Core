"""Task context and check-plan validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Mapping

from .repo_environment import REPO_NIX_PROFILES, RepoEnvironmentError, repo_select_shell_profile
from .repo_policy import load_repo_acceptance_policy


class RepoContextError(ValueError):
    """Raised when a task context is incomplete or malformed."""


@dataclass(frozen=True)
class RepoCheckSpec:
    """One executable check. Arguments are repo_passed directly to subprocess."""

    repo_id: str
    repo_argv: tuple[str, ...]
    repo_timeout_seconds: int = 300
    repo_optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "repo_argv": list(self.repo_argv),
            "repo_timeout_seconds": self.repo_timeout_seconds,
            "repo_optional": self.repo_optional,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], index: int = 0) -> "RepoCheckSpec":
        if not isinstance(value, Mapping):
            raise RepoContextError(f"check {index} must be an object")
        check_id = value.get("repo_id")
        repo_argv = value.get("repo_argv")
        timeout = value.get("repo_timeout_seconds", 300)
        repo_optional = value.get("repo_optional", False)
        if not isinstance(check_id, str) or not check_id.strip():
            raise RepoContextError(f"check {index} requires a non-empty id")
        if not isinstance(repo_argv, (list, tuple)) or not repo_argv or not all(
            isinstance(item, str) and item for item in repo_argv
        ):
            raise RepoContextError(f"check {check_id} requires a non-empty repo_argv list")
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise RepoContextError(f"check {check_id} repo_timeout_seconds must be a positive integer")
        if not isinstance(repo_optional, bool):
            raise RepoContextError(f"check {check_id} repo_optional must be boolean")
        return cls(check_id.strip(), tuple(repo_argv), timeout, repo_optional)


def resolve_repo_task_checks(task: Mapping[str, Any]) -> tuple[RepoCheckSpec, ...]:
    """Bind acceptance IDs automatically; keep task-specific executable checks."""
    checks = [RepoCheckSpec.from_dict(item, index) for index, item in enumerate(task.get("repo_checks", []))]
    automatic_timeouts = {check.repo_id: check.repo_timeout_seconds for check in checks
                          if check.repo_argv[:3] == ("python3", "-B", "agent/repo_entry/repo_checkctl.py")}
    checks = [check for check in checks if check.repo_argv[:3] != (
        "python3", "-B", "agent/repo_entry/repo_checkctl.py")]
    required = list(dict.fromkeys(condition[6:].split(":", 1)[0].split("=", 1)[0]
                                 for condition in task.get("repo_acceptance", []) if condition.startswith("check:")))
    try:
        profile = repo_select_shell_profile(task)
    except RepoEnvironmentError as error:
        raise RepoContextError(str(error)) from error
    preset = {"provider": "provider", "vulkan": "vulkan", "vulkan-runtime": "vulkan"}.get(
        profile, "release" if profile == "release" or task.get("repo_risk") in {"performance", "release"} else "dev")
    for check_id in required:
        if not check_id:
            raise RepoContextError("acceptance check needs a non-empty ID")
        policy = load_repo_acceptance_policy(check_id)
        measured = policy and set(policy.get("repo_required_kinds", [])) & {"performance", "memory-matrix", "configuration-selection"}
        check_preset = "release" if measured else preset
        required_presets = policy.get("repo_required_presets") if policy else None
        if required_presets:
            for req_preset in required_presets:
                cid = check_id if req_preset == "dev" else f"{check_id}-{req_preset}"
                matches = [check for check in checks if check.repo_id == cid]
                if matches:
                    checks = [RepoCheckSpec(check.repo_id, check.repo_argv, check.repo_timeout_seconds, False)
                              if check.repo_id == cid else check for check in checks]
                else:
                    checks.append(RepoCheckSpec(cid, (
                        "python3", "-B", "agent/repo_entry/repo_checkctl.py",
                        "--repo-check-id", check_id, "--repo-preset", req_preset,
                    ), automatic_timeouts.get(cid, automatic_timeouts.get(check_id, 7200))))
        else:
            matches = [check for check in checks if check.repo_id == check_id]
            if matches:
                # An acceptance obligation is always required, even if its command
                # was mistakenly declared optional.
                checks = [RepoCheckSpec(check.repo_id, check.repo_argv, check.repo_timeout_seconds, False)
                          if check.repo_id == check_id else check for check in checks]
            else:
                checks.append(RepoCheckSpec(check_id, (
                    "python3", "-B", "agent/repo_entry/repo_checkctl.py",
                    "--repo-check-id", check_id, "--repo-preset", check_preset,
                ), automatic_timeouts.get(check_id, 14400 if check_id in {
                    "serving-baseline", "w4a16-route", "swiglu-fusion", "aql-chain",
                    "serving-qualification", "memory-bandwidth",
                } else 1800)))
    return tuple(checks)


@dataclass(frozen=True)
class RepoTaskContext:
    """The complete input needed to execute one harness task."""

    repo_objective: str
    repo_success_conditions: tuple[str, ...] = ()
    repo_scope: tuple[str, ...] = ()
    repo_owner: str = "project"
    repo_risk: str = "component"
    repo_checks: tuple[RepoCheckSpec, ...] = ()
    repo_publication: str = "local"
    repo_task_id: str = "task-0001"
    repo_outcome: str | None = None
    repo_shell_profile: str | None = None
    repo_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_task_id": self.repo_task_id,
            "repo_outcome": self.repo_outcome,
            "repo_shell_profile": self.repo_shell_profile,
            "repo_objective": self.repo_objective,
            "repo_success_conditions": list(self.repo_success_conditions),
            "repo_scope": list(self.repo_scope),
            "repo_owner": self.repo_owner,
            "repo_risk": self.repo_risk,
            "repo_checks": [check.to_dict() for check in self.repo_checks],
            "repo_publication": self.repo_publication,
            "repo_metadata": dict(self.repo_metadata),
        }


def _validate_path(path: str, field_name: str) -> None:
    if not isinstance(path, str) or not path.strip():
        raise RepoContextError(f"{field_name} entries must be non-empty strings")
    normalized = path.replace("\\", "/")
    parsed = PurePosixPath(normalized)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise RepoContextError(f"{field_name} entry escapes the repository: {path}")


def validate_repo_context(context: RepoTaskContext) -> RepoTaskContext:
    if not isinstance(context.repo_objective, str) or not context.repo_objective.strip():
        raise RepoContextError("repo_objective must be a non-empty string")
    if not isinstance(context.repo_success_conditions, tuple) or not context.repo_success_conditions:
        raise RepoContextError("repo_success_conditions must contain at least one condition")
    if not all(isinstance(item, str) and item.strip() for item in context.repo_success_conditions):
        raise RepoContextError("repo_success_conditions entries must be non-empty strings")
    if not isinstance(context.repo_task_id, str) or not context.repo_task_id.strip():
        raise RepoContextError("repo_task_id must be a non-empty string")
    if context.repo_outcome is not None and (not isinstance(context.repo_outcome, str) or not context.repo_outcome.strip()):
        raise RepoContextError("repo_outcome must be a non-empty string when present")
    if context.repo_shell_profile is not None and (not isinstance(context.repo_shell_profile, str) or not context.repo_shell_profile.strip()):
        raise RepoContextError("repo_shell_profile must be a non-empty string when present")
    if context.repo_shell_profile is not None and context.repo_shell_profile not in REPO_NIX_PROFILES:
        raise RepoContextError(f"unknown repo_shell_profile: {context.repo_shell_profile}")
    if not isinstance(context.repo_owner, str) or not context.repo_owner.strip():
        raise RepoContextError("repo_owner must be a non-empty string")
    if not isinstance(context.repo_metadata, Mapping):
        raise RepoContextError("repo_metadata must be an object")
    if context.repo_risk not in {"maintenance", "component", "cross-component", "performance", "release"}:
        raise RepoContextError("repo_risk must be maintenance, component, cross-component, performance, or release")
    if context.repo_publication not in {"local", "commit", "publish"}:
        raise RepoContextError("repo_publication must be local, commit, or publish")
    if not isinstance(context.repo_scope, tuple) or not context.repo_scope or len(set(context.repo_scope)) != len(context.repo_scope):
        raise RepoContextError("repo_scope must contain unique repository-relative paths")
    for path in context.repo_scope:
        _validate_path(path, "repo_scope")
    if not isinstance(context.repo_checks, tuple) or not context.repo_checks or len({check.repo_id for check in context.repo_checks}) != len(context.repo_checks):
        raise RepoContextError("repo_checks must contain at least one unique check")
    for index, check in enumerate(context.repo_checks):
        if not isinstance(check, RepoCheckSpec):
            raise RepoContextError(f"check {index} is not a RepoCheckSpec")
        RepoCheckSpec.from_dict(check.to_dict(), index)
    return context


def repo_context_from_dict(value: Mapping[str, Any]) -> RepoTaskContext:
    if not isinstance(value, Mapping):
        raise RepoContextError("task context must be an object")
    raw_checks = value.get("repo_checks", [])
    if not isinstance(raw_checks, list):
        raise RepoContextError("repo_checks must be a list")
    raw_success_conditions = value.get("repo_success_conditions", [])
    if not isinstance(raw_success_conditions, list):
        raise RepoContextError("repo_success_conditions must be a list")
    context = RepoTaskContext(
        repo_task_id=value.get("repo_task_id", "task-0001"),
        repo_outcome=value.get("repo_outcome"),
        repo_shell_profile=value.get("repo_shell_profile"),
        repo_objective=value.get("repo_objective", ""),
        repo_success_conditions=tuple(raw_success_conditions),
        repo_scope=tuple(value.get("repo_scope", [])),
        repo_owner=value.get("repo_owner", "project"),
        repo_risk=value.get("repo_risk", "component"),
        repo_checks=tuple(RepoCheckSpec.from_dict(item, index) for index, item in enumerate(raw_checks)),
        repo_publication=value.get("repo_publication", "local"),
        repo_metadata=value.get("repo_metadata", {}),
    )
    return validate_repo_context(context)

"""Canonical lifecycle vocabulary and transition rules for executable tasks."""

from __future__ import annotations

from typing import Mapping


REPO_LIFECYCLE_STATUSES = frozenset({"ready", "implementing", "checking", "blocked", "delivered"})

# Plan edits and runtime commands use this same transition table. Dependency
# waiting is derived by the plan view and is never persisted as a lifecycle state.
REPO_LIFECYCLE_TRANSITIONS: Mapping[str, Mapping[str, str]] = {
    "ready": {"implementing": "implementing", "blocked": "blocked"},
    "implementing": {"checking": "checking", "blocked": "blocked", "ready": "ready"},
    "checking": {"delivered": "delivered", "blocked": "blocked", "ready": "ready"},
    "blocked": {"ready": "ready", "implementing": "implementing"},
    "delivered": {},
}


def repo_lifecycle_target(current: str, target_status: str) -> str:
    """Validate and return a target project status."""

    if current not in REPO_LIFECYCLE_STATUSES:
        raise ValueError(f"unknown lifecycle status: {current}")
    target = REPO_LIFECYCLE_TRANSITIONS.get(current, {}).get(target_status)
    if target is None:
        raise ValueError(f"cannot move project task from {current!r} to {target_status!r}")
    return target


__all__ = [
    "REPO_LIFECYCLE_STATUSES",
    "REPO_LIFECYCLE_TRANSITIONS",
    "repo_lifecycle_target",
]

"""Canonical lifecycle vocabulary and transition rules for executable tasks."""

from __future__ import annotations

from typing import Mapping


REPO_LIFECYCLE_STATUSES = frozenset({"ready", "implementing", "checking", "blocked", "delivered"})

# Plan edits and runtime commands use this same transition table. Dependency
# waiting is derived by the plan view and is never persisted as a lifecycle state.
REPO_LIFECYCLE_TRANSITIONS: Mapping[str, Mapping[str, str]] = {
    "ready": {"start": "implementing", "block": "blocked"},
    "implementing": {"begin-check": "checking", "block": "blocked", "requeue": "ready"},
    "checking": {
        "challenge-fail": "checking",
        "repair": "checking",
        "deliver": "delivered",
        "block": "blocked",
        "requeue": "ready",
    },
    "blocked": {"recover": "implementing", "ready": "ready"},
    "delivered": {},
}


def repo_lifecycle_target(current: str, event: str) -> str:
    """Return the target status or raise for an invalid lifecycle transition."""

    if current not in REPO_LIFECYCLE_STATUSES:
        raise ValueError(f"unknown lifecycle status: {current}")
    target = REPO_LIFECYCLE_TRANSITIONS.get(current, {}).get(event)
    if target is None:
        raise ValueError(f"cannot apply {event!r} while state is {current!r}")
    return target


__all__ = [
    "REPO_LIFECYCLE_STATUSES",
    "REPO_LIFECYCLE_TRANSITIONS",
    "repo_lifecycle_target",
]

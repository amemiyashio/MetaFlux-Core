"""Small, explicit state repo_transition table."""

from __future__ import annotations

from .repo_diagnostics import repo_blocking_findings, repo_next_action
from .repo_lifecycle import repo_lifecycle_target
from .repo_state import RepoWorkState


class RepoTransitionError(ValueError):
    """Raised when a task event is not valid for the current state."""


def repo_transition(state: RepoWorkState, event: str, *, repo_blockers: list[str] | None = None) -> RepoWorkState:
    repo_blockers = list(repo_blockers or [])
    current = state.repo_status
    if event == "challenge-pass" and current == "checking":
        if state.repo_blockers or repo_blocking_findings(state.repo_findings):
            raise RepoTransitionError("blocking findings must be resolved before challenge can pass")
        state.repo_challenge_complete = True
    elif event == "deliver" and current == "checking":
        if state.repo_blockers or repo_blocking_findings(state.repo_findings):
            raise RepoTransitionError("blocking findings must be resolved before delivery")
        if not state.repo_challenge_complete:
            raise RepoTransitionError("challenge must pass before delivery")
        state.repo_status = repo_lifecycle_target(current, event)
    elif event == "block" and current != "delivered":
        state.repo_status = repo_lifecycle_target(current, event)
        state.repo_blockers = repo_blockers
    elif event == "recover" and current == "blocked":
        state.repo_status = repo_lifecycle_target(current, event)
        state.repo_blockers = []
        state.repo_challenge_complete = False
    elif event == "repair" and current == "checking":
        state.repo_status = repo_lifecycle_target(current, event)
        state.repo_challenge_complete = False
    elif event in {"start", "begin-check", "challenge-fail"}:
        try:
            state.repo_status = repo_lifecycle_target(current, event)
        except ValueError as error:
            raise RepoTransitionError(str(error)) from error
        if event == "challenge-fail":
            state.repo_challenge_complete = False
    else:
        raise RepoTransitionError(f"cannot apply {event!r} while state is {current!r}")
    state.repo_next_action = repo_next_action(state.repo_status, state.repo_findings, state.repo_blockers, state.repo_challenge_complete)
    return state

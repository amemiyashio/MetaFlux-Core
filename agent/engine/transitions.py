"""Small, explicit state transition table."""

from __future__ import annotations

from .diagnostics import blocking_findings, next_action
from .state import WorkState


class TransitionError(ValueError):
    """Raised when a task event is not valid for the current state."""


def transition(state: WorkState, event: str, *, blockers: list[str] | None = None) -> WorkState:
    blockers = list(blockers or [])
    current = state.status
    if event == "start" and current == "ready":
        state.status = "implementing"
    elif event == "begin-check" and current == "implementing":
        state.status = "checking"
    elif event == "challenge-pass" and current == "checking":
        if state.blockers or blocking_findings(state.findings):
            raise TransitionError("blocking findings must be resolved before challenge can pass")
        state.challenge_complete = True
    elif event == "challenge-fail" and current == "checking":
        state.status = "repair-required"
        state.challenge_complete = False
    elif event == "repair" and current == "repair-required":
        state.status = "implementing"
        state.challenge_complete = False
    elif event == "block" and current != "delivered":
        state.status = "blocked"
        state.blockers = blockers
    elif event == "recover" and current in {"blocked", "repair-required"}:
        state.status = "implementing"
        state.blockers = []
        state.challenge_complete = False
    elif event == "deliver" and current == "checking":
        if state.blockers or blocking_findings(state.findings):
            raise TransitionError("blocking findings must be resolved before delivery")
        if not state.challenge_complete:
            raise TransitionError("challenge must pass before delivery")
        state.status = "delivered"
    else:
        raise TransitionError(f"cannot apply {event!r} while state is {current!r}")
    state.next_action = next_action(state.status, state.findings, state.blockers, state.challenge_complete)
    return state

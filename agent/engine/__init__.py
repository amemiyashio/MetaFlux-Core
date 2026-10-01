"""Minimal project harness engine."""

from .context import CheckSpec, TaskContext, context_from_dict, validate_context
from .diagnostics import Finding, findings_from_dicts, next_action
from .evidence import CheckResult, EvidenceBundle, aggregate_evidence
from .state import WorkState, load_state, save_state
from .transitions import TransitionError, transition

__all__ = [
    "CheckResult",
    "CheckSpec",
    "EvidenceBundle",
    "Finding",
    "TaskContext",
    "TransitionError",
    "WorkState",
    "aggregate_evidence",
    "context_from_dict",
    "findings_from_dicts",
    "load_state",
    "next_action",
    "save_state",
    "transition",
    "validate_context",
]

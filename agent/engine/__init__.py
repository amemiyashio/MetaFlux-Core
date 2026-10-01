"""Minimal project harness engine."""

from .challenge import ChallengeResult, run_challenge
from .context import CheckSpec, TaskContext, context_from_dict, validate_context
from .delivery import Delivery, DeliveryIdentity
from .diagnostics import Finding, findings_from_dicts, next_action
from .evidence import CheckResult, EvidenceBundle, aggregate_evidence, bind_success_conditions_to_evidence
from .git_guard import changed_paths, commit_paths, snapshot, validate_scope
from .locks import FileLock, task_lock
from .policy import ProjectPolicy, route_task_context
from .state import WorkState, load_state, save_state
from .transitions import TransitionError, transition

__all__ = [
    "CheckResult",
    "CheckSpec",
    "ChallengeResult",
    "Delivery",
    "DeliveryIdentity",
    "EvidenceBundle",
    "FileLock",
    "Finding",
    "TaskContext",
    "TransitionError",
    "WorkState",
    "aggregate_evidence",
    "bind_success_conditions_to_evidence",
    "changed_paths",
    "commit_paths",
    "context_from_dict",
    "findings_from_dicts",
    "load_state",
    "next_action",
    "ProjectPolicy",
    "route_task_context",
    "run_challenge",
    "save_state",
    "snapshot",
    "task_lock",
    "transition",
    "validate_context",
    "validate_scope",
]

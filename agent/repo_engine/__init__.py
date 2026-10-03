"""Minimal project harness engine."""

from .repo_challenge import RepoChallengeResult, run_repo_challenge
from .repo_context import RepoCheckSpec, RepoTaskContext, repo_context_from_dict, validate_repo_context
from .repo_delivery import RepoDeliveryIdentity
from .repo_diagnostics import RepoFinding, repo_findings_digest, repo_findings_from_dicts, repo_next_action
from .repo_evidence import RepoCheckResult, RepoEvidenceBundle, aggregate_repo_evidence, bind_repo_success_conditions_to_evidence
from .repo_git_guard import repo_changed_paths, commit_repo_paths, repo_snapshot, validate_repo_scope
from .repo_locks import RepoFileLock, repo_task_lock
from .repo_policy import RepoProjectPolicy, route_repo_task_context
from .repo_publish import RepoPublishError, RepoPublishTransport, invoke_repo_transport, load_repo_transport, verify_repo_receipt
from .repo_state import RepoWorkState, load_repo_state, save_repo_state
from .repo_transitions import RepoTransitionError, repo_transition

__all__ = [
    "RepoCheckResult",
    "RepoCheckSpec",
    "RepoChallengeResult",
    "RepoDeliveryIdentity",
    "RepoEvidenceBundle",
    "RepoFileLock",
    "RepoFinding",
    "repo_findings_digest",
    "RepoTaskContext",
    "RepoTransitionError",
    "RepoWorkState",
    "aggregate_repo_evidence",
    "bind_repo_success_conditions_to_evidence",
    "repo_changed_paths",
    "commit_repo_paths",
    "repo_context_from_dict",
    "repo_findings_from_dicts",
    "load_repo_state",
    "repo_next_action",
    "RepoProjectPolicy",
    "RepoPublishError",
    "RepoPublishTransport",
    "route_repo_task_context",
    "invoke_repo_transport",
    "load_repo_transport",
    "run_repo_challenge",
    "save_repo_state",
    "repo_snapshot",
    "repo_task_lock",
    "repo_transition",
    "validate_repo_context",
    "validate_repo_scope",
    "verify_repo_receipt",
]

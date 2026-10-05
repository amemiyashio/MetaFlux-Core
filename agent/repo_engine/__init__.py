"""Minimal project harness engine."""

from .repo_challenge import RepoChallengeResult, challenge_repo_task, run_repo_challenge
from .repo_context import RepoCheckSpec, RepoTaskContext, repo_context_from_dict, validate_repo_context
from .repo_delivery import RepoDeliveryIdentity
from .repo_diagnostics import RepoFinding, repo_findings_digest, repo_findings_from_dicts, repo_project_next_action
from .repo_evidence import RepoCheckResult, RepoEvidenceBundle, aggregate_repo_evidence, bind_repo_success_conditions_to_evidence
from .repo_git_guard import repo_changed_paths, commit_repo_paths, repo_snapshot, validate_repo_scope
from .repo_locks import RepoFileLock, repo_scheduler_lock, repo_task_lock
from .repo_lifecycle import REPO_LIFECYCLE_STATUSES, REPO_LIFECYCLE_TRANSITIONS, repo_lifecycle_target
from .repo_scheduler import RepoScheduler, RepoSchedulerError, repo_scheduler_database_path
from .repo_environment import REPO_NIX_PROFILES, RepoEnvironmentError, RepoEnvironmentSpec, resolve_repo_environment, repo_select_shell_profile, run_repo_in_environment
from .repo_decompose import RepoDecompositionError, RepoPlanPatch, apply_repo_plan_patch, decompose_repo_task, run_repo_decomposer, validate_repo_plan_patch
from .repo_executor import RepoAttemptExecutionResult, RepoExecutionResult, execute_repo_attempt, execute_repo_leaf
from .repo_integrator import RepoIntegrationResult, RepoIntegrator, integrate_repo_parent, settle_repo_candidates
from .repo_policy import RepoProjectPolicy, route_repo_task_context
from .repo_publish import RepoPublishError, RepoPublishTransport, invoke_repo_transport, load_repo_transport, verify_repo_receipt

__all__ = [
    "RepoCheckResult",
    "RepoCheckSpec",
    "RepoChallengeResult",
    "challenge_repo_task",
    "RepoDeliveryIdentity",
    "RepoEvidenceBundle",
    "RepoFileLock",
    "RepoScheduler",
    "RepoSchedulerError",
    "RepoEnvironmentSpec",
    "RepoEnvironmentError",
    "RepoExecutionResult",
    "RepoAttemptExecutionResult",
    "RepoIntegrationResult",
    "RepoIntegrator",
    "RepoPlanPatch",
    "RepoDecompositionError",
    "REPO_NIX_PROFILES",
    "RepoFinding",
    "REPO_LIFECYCLE_STATUSES",
    "REPO_LIFECYCLE_TRANSITIONS",
    "repo_findings_digest",
    "RepoTaskContext",
    "aggregate_repo_evidence",
    "bind_repo_success_conditions_to_evidence",
    "repo_changed_paths",
    "commit_repo_paths",
    "repo_context_from_dict",
    "repo_findings_from_dicts",
    "repo_project_next_action",
    "repo_lifecycle_target",
    "RepoProjectPolicy",
    "RepoPublishError",
    "RepoPublishTransport",
    "route_repo_task_context",
    "invoke_repo_transport",
    "load_repo_transport",
    "run_repo_challenge",
    "repo_snapshot",
    "repo_task_lock",
    "repo_scheduler_database_path",
    "repo_scheduler_lock",
    "resolve_repo_environment",
    "repo_select_shell_profile",
    "run_repo_in_environment",
    "execute_repo_leaf",
    "execute_repo_attempt",
    "integrate_repo_parent",
    "settle_repo_candidates",
    "apply_repo_plan_patch",
    "decompose_repo_task",
    "run_repo_decomposer",
    "validate_repo_plan_patch",
    "validate_repo_context",
    "validate_repo_scope",
    "verify_repo_receipt",
]

"""Leaf task execution with Nix-bound evidence."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from threading import Event, Thread
import time
from typing import Any, Mapping, Sequence, TYPE_CHECKING

from .repo_context import RepoCheckSpec
from .repo_challenge import RepoChallengeResult, challenge_repo_task
from .repo_environment import RepoEnvironmentSpec, resolve_repo_environment, run_repo_in_environment
from .repo_evidence import repo_collect_check_records, RepoCheckResult, RepoEvidenceBundle, aggregate_repo_evidence, bind_repo_success_conditions_to_evidence, repo_collect_check_metadata
from .repo_git_guard import repo_snapshot, repo_task_changed_paths
from .repo_write_boundary import repo_boundary_command, repo_writable_path

if TYPE_CHECKING:
    from .repo_scheduler import RepoScheduler


@dataclass(frozen=True)
class RepoExecutionResult:
    repo_task_id: str
    repo_environment: RepoEnvironmentSpec | None
    repo_evidence: RepoEvidenceBundle

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_task_id": self.repo_task_id,
            "repo_environment": self.repo_environment.to_dict() if self.repo_environment else None,
            "repo_evidence": self.repo_evidence.to_dict(),
        }


@dataclass(frozen=True)
class RepoAttemptExecutionResult:
    """The execution boundary between a scheduler claim and lifecycle sync."""

    repo_execution: RepoExecutionResult
    repo_progress: Mapping[str, Any]
    repo_status: str
    repo_challenge: RepoChallengeResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_execution": self.repo_execution.to_dict(),
            "repo_progress": dict(self.repo_progress),
            "repo_status": self.repo_status,
            "repo_challenge": self.repo_challenge.to_dict(),
        }


def _write_json(path: Path, value: Any) -> None:
    path = repo_writable_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@contextmanager
def _maintain_lease(scheduler: "RepoScheduler", agent_id: str, lease_id: str):
    """Renew while commands run; stop before lifecycle closes the lease."""
    stopped = Event()
    errors: list[Exception] = []

    def renew() -> None:
        scheduler.heartbeat(repo_agent_id=agent_id, repo_lease_id=lease_id)

    def heartbeat() -> None:
        interval = min(scheduler.heartbeat_seconds, scheduler.lease_seconds / 3)
        while not stopped.wait(interval):
            try:
                renew()
            except Exception as error:
                errors.append(error)
                return

    renew()
    worker = Thread(target=heartbeat, name="repo-lease-heartbeat", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()
    if errors:
        raise errors[0]
    renew()


def run_repo_checks(
    root: str | Path,
    task: Mapping[str, Any],
    checks: Sequence[RepoCheckSpec],
    *,
    success_conditions: Sequence[str] | None = None,
    repo_base_revision: str | None = None,
    repo_baseline_inputs: Mapping[str, Any] | None = None,
    repo_environment: RepoEnvironmentSpec | None = None,
    repo_metadata: Mapping[str, Any] | None = None,
) -> RepoExecutionResult:
    root_path = Path(root).resolve()
    task_with_profile = dict(task)
    environment = repo_environment
    if environment is None and (root_path / "flake.nix").is_file():
        environment = resolve_repo_environment(root_path, task_with_profile)
    before = repo_snapshot(root_path)
    results: list[RepoCheckResult] = []
    for check in checks:
        start_ns = time.monotonic_ns()
        try:
            completed = (
                run_repo_in_environment(root_path, environment, check.repo_argv, timeout=check.repo_timeout_seconds)
                if environment is not None
                else subprocess.run(repo_boundary_command(check.repo_argv, cwd=root_path), cwd=root_path, capture_output=True, text=True, timeout=check.repo_timeout_seconds)
            )
            duration_ms = max(1, (time.monotonic_ns() - start_ns) // 1_000_000)
            results.append(RepoCheckResult(
                repo_id=check.repo_id, repo_argv=check.repo_argv,
                repo_status="passed" if completed.returncode == 0 else "failed",
                repo_returncode=completed.returncode, repo_stdout=completed.stdout,
                repo_stderr=completed.stderr, repo_duration_ms=duration_ms, repo_optional=check.repo_optional,
            ))
        except subprocess.TimeoutExpired as exc:
            duration_ms = max(1, (time.monotonic_ns() - start_ns) // 1_000_000)
            stdout = exc.stdout or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            stderr = exc.stderr or ""
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            results.append(RepoCheckResult(
                repo_id=check.repo_id, repo_argv=check.repo_argv,
                repo_status="timeout",
                repo_returncode=None, repo_stdout=stdout,
                repo_stderr=stderr, repo_duration_ms=duration_ms, repo_optional=check.repo_optional,
            ))
        except Exception as exc:
            duration_ms = max(1, (time.monotonic_ns() - start_ns) // 1_000_000)
            results.append(RepoCheckResult(
                repo_id=check.repo_id, repo_argv=check.repo_argv,
                repo_status="error",
                repo_returncode=None, repo_stdout="",
                repo_stderr=str(exc), repo_duration_ms=duration_ms, repo_optional=check.repo_optional,
            ))
    after = repo_snapshot(root_path)
    metadata = dict(repo_metadata or {})
    try:
        artifacts, measurements = repo_collect_check_records(result.repo_stdout for result in results if result.repo_status == "passed")
        sections = {result.repo_id: repo_collect_check_metadata([result.repo_stdout])
                    for result in results if result.repo_status == "passed"}
        metadata["repo_check_metadata"] = {check: values for check, values in sections.items() if values}
    except ValueError as error:
        artifacts, measurements = [], []
        metadata["repo_collection_errors"] = [str(error)]
    metadata["repo_changed_paths"] = repo_task_changed_paths(root_path, repo_base_revision or str(before["repo_head_revision"]))
    bundle = aggregate_repo_evidence(
        results,
        repo_base_revision=repo_base_revision or str(before.get("repo_head_revision")),
        repo_baseline_inputs=repo_baseline_inputs,
        repo_head_revision=str(after.get("repo_head_revision")),
        repo_content_digest=str(after.get("repo_content_digest")),
        repo_metadata=metadata,
        repo_artifacts=artifacts, repo_measurements=measurements,
        cwd=root_path,
        repo_shell_profile=environment.repo_shell_profile if environment else None,
        repo_flake_revision=environment.repo_flake_revision if environment else None,
        repo_environment_digest=environment.repo_environment_digest if environment else None,
    )
    bundle = bind_repo_success_conditions_to_evidence(bundle, success_conditions or task.get("repo_acceptance", []))
    evidence_path = root_path / "agent" / "agent_tmp" / "harness" / "repo-evidence.json"
    _write_json(evidence_path, bundle.to_dict())
    return RepoExecutionResult(str(task.get("repo_id")), environment, bundle)


def execute_repo_leaf(
    root: str | Path,
    task: Mapping[str, Any],
    checks: Sequence[RepoCheckSpec],
    *,
    success_conditions: Sequence[str] | None = None,
    repo_base_revision: str | None = None,
    repo_baseline_inputs: Mapping[str, Any] | None = None,
    repo_environment: RepoEnvironmentSpec | None = None,
) -> RepoExecutionResult:
    """Run the shared check/evidence pipeline for an execution leaf."""

    root_path = Path(root).resolve()
    environment = repo_environment or resolve_repo_environment(root_path, task)
    return run_repo_checks(
        root_path,
        task,
        checks,
        success_conditions=success_conditions,
        repo_base_revision=repo_base_revision,
        repo_baseline_inputs=repo_baseline_inputs,
        repo_environment=environment,
    )


def execute_repo_attempt(
    scheduler: "RepoScheduler",
    claim: Mapping[str, Any],
    *,
    repo_agent_id: str,
    checks: Sequence[RepoCheckSpec],
) -> RepoAttemptExecutionResult:
    """Execute one claimed leaf and synchronize its real evidence with the scheduler.

    This is deliberately the only bridge from command execution to scheduler
    progress.  Callers provide a claim returned by ``RepoScheduler.claim``;
    commit, evidence digest and environment identity are read from the actual
    worktree and persisted evidence.
    """

    if not checks:
        raise ValueError("an execution attempt requires at least one check")
    with _maintain_lease(scheduler, repo_agent_id, claim["repo_lease_id"]):
        execution = execute_repo_leaf(
            claim["repo_workspace_path"],
            claim["repo_task"],
            checks,
            repo_base_revision=claim.get("repo_base_revision"),
            repo_baseline_inputs=claim.get("repo_baseline_inputs"),
            repo_environment=RepoEnvironmentSpec(claim["repo_shell_profile"], claim["repo_flake_revision"], claim["repo_environment_digest"])
            if all(claim.get(key) for key in ("repo_shell_profile", "repo_flake_revision", "repo_environment_digest")) else None,
        )
        diff_base = claim.get("repo_base_revision") or execution.repo_evidence.repo_base_revision
        diff_result = subprocess.run(
            ["git", "diff", "--binary", str(diff_base)],
            cwd=claim["repo_workspace_path"], capture_output=True, text=True, check=False,
        )
        challenge = challenge_repo_task(
            claim["repo_task"],
            repo_root=claim["repo_workspace_path"],
            repo_checks=checks,
            repo_changed_paths=execution.repo_evidence.repo_metadata.get("repo_changed_paths", []),
            repo_evidence=execution.repo_evidence,
            repo_diff=diff_result.stdout,
        )
        findings_path = Path(claim["repo_workspace_path"]) / "agent" / "agent_tmp" / "harness" / "repo-findings.json"
        _write_json(findings_path, [finding.to_dict() for finding in challenge.repo_findings])
    passed = execution.repo_evidence.repo_passed and challenge.repo_decision == "pass"
    challenge_blockers = len(challenge.repo_blocking)
    progress = scheduler.progress(
        repo_agent_id=repo_agent_id,
        repo_lease_id=claim["repo_lease_id"],
        repo_phase="checking" if passed else "implementing",
        repo_next_action="settle" if passed else "run",
        repo_acceptance_passed=passed,
        repo_evidence_digest=execution.repo_evidence.repo_digest,
        repo_evidence_completeness=sum(item.repo_status == "passed" for item in execution.repo_evidence.repo_results),
        repo_blocking_findings=challenge_blockers,
    )
    if execution.repo_evidence.repo_passed:
        scheduler.sync_lifecycle(
            repo_agent_id=repo_agent_id,
            repo_lease_id=claim["repo_lease_id"],
            repo_task_id=claim["repo_task_id"],
            repo_status="checking",
            repo_commit=execution.repo_evidence.repo_head_revision,
        )
        if passed:
            lifecycle_result = scheduler.sync_lifecycle(
                repo_agent_id=repo_agent_id,
                repo_lease_id=claim["repo_lease_id"],
                repo_task_id=claim["repo_task_id"],
                repo_status="delivered",
                repo_commit=execution.repo_evidence.repo_head_revision,
            )
            progress = {
                **progress,
                **lifecycle_result,
                "repo_lease_status": "released",
            }
    if not passed:
        # A failed check or challenge is a completed attempt, not an active
        # lease. Keep its evidence and findings, then requeue the task so the
        # next project action is unambiguously another run or handoff.
        handoff = scheduler.handoff(
            repo_agent_id=repo_agent_id,
            repo_lease_id=claim["repo_lease_id"],
            repo_reason=f"execution-{challenge.repo_decision if execution.repo_evidence.repo_passed else 'checks-failed'}",
        )
        progress = {**progress, "repo_handoff": handoff, "repo_status": handoff["repo_status"], "repo_lease_status": "released"}
    return RepoAttemptExecutionResult(execution, progress, "delivered" if passed else handoff["repo_status"], challenge)


__all__ = ["RepoAttemptExecutionResult", "RepoExecutionResult", "execute_repo_attempt", "execute_repo_leaf"]

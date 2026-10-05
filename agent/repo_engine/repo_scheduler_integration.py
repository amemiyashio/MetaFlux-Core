"""Internal scheduler operation modules.

Each function receives a ``RepoScheduler`` instance and uses the shared
transaction, event, and persistence primitives from the facade.
"""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
from typing import Any, Iterable, Mapping, Sequence

from .repo_scheduler_support import (
    RepoSchedulerError,
    _iso,
    _json,
    _new_id,
    _plan_digest,
    _repo_product_dirty,
    _required_check_ids,
    _slug,
    _utc_now,
)
from .repo_challenge import challenge_repo_task
from .repo_context import RepoCheckSpec
from .repo_decompose import RepoPlanPatch, apply_repo_plan_patch
from .repo_diagnostics import repo_blocking_findings, repo_findings_from_dicts
from .repo_environment import RepoEnvironmentError, RepoEnvironmentSpec, resolve_repo_environment, run_repo_in_environment
from .repo_evidence import RepoCheckResult, aggregate_repo_evidence, repo_evidence_from_dict
from .repo_git_guard import RepoGitGuardError, repo_snapshot
from .repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_sync_coordination_status,
    repo_plan_sync_task_status,
    repo_plan_view,
    save_repo_plan,
)

def _challenge_integration(
    scheduler,
    task: Mapping[str, Any],
    integration_path: Path,
    base_revision: str,
    checks: Sequence[Sequence[str]],
    evidence: Any,
) -> dict[str, Any]:
    specs = tuple(RepoCheckSpec(f"integration-{index}", tuple(command)) for index, command in enumerate(checks, 1))
    diff = subprocess.run(
        ["git", "diff", "--binary", base_revision],
        cwd=integration_path, capture_output=True, text=True, check=False,
    ).stdout
    challenge = challenge_repo_task(
        task,
        repo_checks=specs,
        repo_changed_paths=evidence.repo_metadata.get("repo_changed_paths", []),
        repo_evidence=evidence,
        repo_diff=diff,
    )
    findings_path = scheduler.root / "agent" / "repo_tmp" / "harness" / f"repo-integration-findings-{task['repo_id']}.json"
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    findings_path.write_text(json.dumps([item.to_dict() for item in challenge.repo_findings], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if challenge.repo_decision != "pass":
        raise RepoSchedulerError(f"parent challenge {challenge.repo_decision}: {len(challenge.repo_blocking)} blocking findings")
    return challenge.to_dict()


def _run_integration_checks(
    scheduler,
    task: Mapping[str, Any],
    integration_path: Path,
    base_revision: str,
    commands: Sequence[Sequence[str]],
    metadata: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], Any, dict[str, Any]]:
    environment = resolve_repo_environment(scheduler.root, task) if (scheduler.root / "flake.nix").is_file() else None
    check_results: list[dict[str, Any]] = []
    evidence_results: list[RepoCheckResult] = []
    acceptance_ids = sorted(_required_check_ids(task.get("repo_acceptance", [])))
    for command in commands:
        checked = run_repo_in_environment(integration_path, environment, command) if environment is not None else subprocess.run(list(command), cwd=integration_path, capture_output=True, text=True, check=False)
        check_results.append({"repo_command": list(command), "repo_returncode": checked.returncode, "repo_stdout": checked.stdout, "repo_stderr": checked.stderr})
        result_id = acceptance_ids[len(evidence_results)] if len(evidence_results) < len(acceptance_ids) else f"integration-check-{len(evidence_results) + 1}"
        evidence_results.append(RepoCheckResult(result_id, tuple(command), "passed" if checked.returncode == 0 else "failed", checked.returncode, checked.stdout, checked.stderr))
        if checked.returncode != 0:
            raise RepoSchedulerError("parent integration check failed: " + " ".join(command))
    integration_snapshot = repo_snapshot(integration_path)
    evidence_metadata = {**dict(metadata), "repo_changed_paths": integration_snapshot.get("repo_changed_paths", [])}
    integration_evidence = aggregate_repo_evidence(
        evidence_results,
        repo_base_revision=base_revision,
        repo_head_revision=str(integration_snapshot.get("repo_head_revision")),
        repo_content_digest=str(integration_snapshot.get("repo_content_digest")),
        repo_shell_profile=environment.repo_shell_profile if environment else None,
        repo_flake_revision=environment.repo_flake_revision if environment else None,
        repo_environment_digest=environment.repo_environment_digest if environment else None,
        repo_metadata=evidence_metadata,
        cwd=integration_path,
    )
    integration_challenge = scheduler._challenge_integration(task, integration_path, base_revision, commands, integration_evidence)
    return check_results, integration_evidence, integration_challenge


def repo_scheduler_accept(scheduler, *, repo_candidate_group_id: str, repo_winner_task_id: str | None = None) -> dict[str, Any]:
    with scheduler._transaction() as connection:
        plan = load_repo_plan(scheduler.root)
        view = repo_plan_view(plan)
        candidates = [task for task in view["repo_tasks"] if task.get("repo_candidate_group_id") == repo_candidate_group_id]
        if not candidates:
            raise RepoSchedulerError(f"candidate group is empty: {repo_candidate_group_id}")
        rows = []
        for task in candidates:
            row = connection.execute("SELECT * FROM repo_attempts WHERE repo_task_id = ? ORDER BY repo_updated_at DESC LIMIT 1", (task["repo_id"],)).fetchone()
            if row is not None:
                rows.append((task, row))
        if len(rows) != len(candidates) or any(item[1]["repo_status"] not in {"completed", "abandoned"} or item[0].get("repo_status") not in {"delivered", "blocked"} for item in rows):
            raise RepoSchedulerError("all candidates must finish before convergence")
        eligible = [item for item in rows if item[0].get("repo_status") == "delivered" and item[1]["repo_status"] == "completed" and item[1]["repo_acceptance_passed"] and item[1]["repo_blocking_findings"] == 0 and item[1]["repo_evidence_digest"]]
        verified: list[tuple[dict[str, Any], sqlite3.Row]] = []
        for task, attempt in eligible:
            try:
                scheduler._verified_evidence(Path(attempt["repo_workspace_path"]), attempt["repo_evidence_digest"], task.get("repo_acceptance", []))
            except RepoSchedulerError:
                continue
            verified.append((task, attempt))
        eligible = verified
        if repo_winner_task_id:
            eligible = [item for item in eligible if item[0]["repo_id"] == repo_winner_task_id]
        if not eligible:
            raise RepoSchedulerError("no completed candidate has passing evidence and zero blocking findings")
        eligible.sort(key=lambda item: (-int(item[1]["repo_evidence_completeness"]), int(item[1]["repo_blocking_findings"]), -int(item[0].get("repo_priority", 0)), item[0]["repo_id"]))
        winner, winner_attempt = eligible[0]
        now = _utc_now()
        for task, attempt in rows:
            status = "selected" if task["repo_id"] == winner["repo_id"] else "superseded"
            connection.execute("UPDATE repo_attempts SET repo_candidate_status = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", (status, now, attempt["repo_attempt_id"]))
            scheduler._event(connection, "candidate-selected" if status == "selected" else "candidate-superseded", {"repo_candidate_group_id": repo_candidate_group_id, "repo_winner_task_id": winner["repo_id"]}, task_id=task["repo_id"], attempt_id=attempt["repo_attempt_id"], now=now)
        parent_id = winner.get("repo_parent_task_id")
        if parent_id:
            repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status="checking")
            save_repo_plan(scheduler.root, plan)
        return {"repo_candidate_group_id": repo_candidate_group_id, "repo_winner_task_id": winner["repo_id"], "repo_winner_attempt_id": winner_attempt["repo_attempt_id"], "repo_status": "selected", "repo_integration_required": True}


def repo_scheduler_settle(
    scheduler,
    *,
    repo_candidate_group_id: str,
    repo_winner_task_id: str | None = None,
    repo_checks: Iterable[Sequence[str]] = (),
) -> dict[str, Any]:
    """Select a candidate, merge it into a parent integration worktree and verify it.

    The selected leaf remains an audit record.  Only the parent integration
    result advances project progress.
    """
    repo_checks = tuple(repo_checks)
    selected = scheduler.accept(repo_candidate_group_id=repo_candidate_group_id, repo_winner_task_id=repo_winner_task_id)
    winner_attempt_id = selected["repo_winner_attempt_id"]
    with scheduler._transaction() as connection:
        attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (winner_attempt_id,)).fetchone()
        if attempt is None:
            raise RepoSchedulerError("selected attempt disappeared before integration")
        plan = load_repo_plan(scheduler.root)
        winner_task = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == selected["repo_winner_task_id"])
        parent_id = winner_task.get("repo_parent_task_id")
        if not parent_id:
            return {**selected, "repo_status": "delivered", "repo_integration_required": False}
        parent = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == parent_id)
        if parent.get("repo_acceptance") and not list(repo_checks):
            raise RepoSchedulerError("parent integration requires explicit acceptance checks")
        integration_id = _new_id(f"integration-{_slug(parent_id)}")
        integration_path = scheduler.root.parent / f"{scheduler.root.name}.repo-integrations" / _slug(parent_id) / integration_id
        integration_path.parent.mkdir(parents=True, exist_ok=True)
        branch = f"agent/integration/{_slug(parent_id)}/{integration_id}"
        created = False
        try:
            base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=scheduler.root, capture_output=True, text=True, check=True).stdout.strip()
            result = subprocess.run(["git", "worktree", "add", "-b", branch, str(integration_path), base], cwd=scheduler.root, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise RepoSchedulerError(result.stderr.strip() or "could not create integration worktree")
            created = True
            merge = subprocess.run(["git", "merge", "--no-ff", "--no-edit", attempt["repo_branch"]], cwd=integration_path, capture_output=True, text=True, check=False)
            if merge.returncode != 0:
                subprocess.run(["git", "merge", "--abort"], cwd=integration_path, capture_output=True, check=False)
                raise RepoSchedulerError("candidate integration conflict: " + (merge.stderr.strip() or merge.stdout.strip()))
            check_results, integration_evidence, integration_challenge = scheduler._run_integration_checks(
                parent,
                integration_path,
                str(attempt["repo_base_revision"] or base),
                repo_checks,
                {"repo_parent_task_id": parent_id, "repo_candidate_group_id": repo_candidate_group_id},
            )
            integration_evidence_path = scheduler.root / "agent" / "repo_tmp" / "harness" / f"repo-integration-{parent_id}.json"
            integration_evidence_path.parent.mkdir(parents=True, exist_ok=True)
            integration_evidence_path.write_text(json.dumps(integration_evidence.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status="delivered")
            save_repo_plan(scheduler.root, plan)
            scheduler._event(connection, "parent-integrated", {"repo_candidate_group_id": repo_candidate_group_id, "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_checks": check_results, "repo_evidence_digest": integration_evidence.repo_digest, "repo_challenge": integration_challenge}, task_id=parent_id, attempt_id=winner_attempt_id)
            return {**selected, "repo_status": "delivered", "repo_parent_task_id": parent_id, "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_integration_checks": check_results, "repo_integration_evidence_digest": integration_evidence.repo_digest, "repo_integration_evidence_path": str(integration_evidence_path)}
        except BaseException as error:
            try:
                repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status="blocked")
                save_repo_plan(scheduler.root, plan)
            except Exception:
                pass
            scheduler._event(connection, "parent-integration-blocked", {"repo_error": str(error), "repo_integration_path": str(integration_path)}, task_id=parent_id, attempt_id=winner_attempt_id)
            if created:
                # Keep the integration worktree for diagnosis; the candidate
                # worktree is also retained by design.
                pass
            raise


def repo_scheduler_integrate_parent(scheduler, *, repo_parent_task_id: str, repo_checks: Iterable[Sequence[str]] = ()) -> dict[str, Any]:
    """Integrate a coordination node whose children are ordinary leaves."""
    repo_checks = tuple(repo_checks)
    with scheduler._transaction() as connection:
        plan = load_repo_plan(scheduler.root)
        view = repo_plan_view(plan)
        parent = next((item for item in view["repo_tasks"] if item["repo_id"] == repo_parent_task_id), None)
        if parent is None or parent.get("repo_task_kind") != "coordination":
            raise RepoSchedulerError("integration parent must be a coordination task")
        children = [item for item in view["repo_tasks"] if item.get("repo_parent_task_id") == repo_parent_task_id]
        if not children or any(item.get("repo_status") != "delivered" for item in children):
            raise RepoSchedulerError("all parent children must be delivered before integration")
        if any(item.get("repo_candidate_group_id") for item in children):
            raise RepoSchedulerError("candidate children require settle by candidate group")
        if parent.get("repo_acceptance") and not list(repo_checks):
            raise RepoSchedulerError("parent integration requires explicit acceptance checks")
        child_attempts: list[sqlite3.Row] = []
        for child in children:
            attempt = connection.execute(
                "SELECT * FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'completed' ORDER BY repo_updated_at DESC LIMIT 1",
                (child["repo_id"],),
            ).fetchone()
            if attempt is None:
                raise RepoSchedulerError(f"delivered child has no completed attempt: {child['repo_id']}")
            child_attempts.append(attempt)
        integration_id = _new_id(f"integration-{_slug(repo_parent_task_id)}")
        integration_path = scheduler.root.parent / f"{scheduler.root.name}.repo-integrations" / _slug(repo_parent_task_id) / integration_id
        integration_path.parent.mkdir(parents=True, exist_ok=True)
        branch = f"agent/integration/{_slug(repo_parent_task_id)}/{integration_id}"
        created = False
        base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=scheduler.root, capture_output=True, text=True, check=True).stdout.strip()
        try:
            result = subprocess.run(["git", "worktree", "add", "-b", branch, str(integration_path), base], cwd=scheduler.root, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise RepoSchedulerError(result.stderr.strip() or "could not create integration worktree")
            created = True
            for attempt in child_attempts:
                merge = subprocess.run(["git", "merge", "--no-ff", "--no-edit", attempt["repo_branch"]], cwd=integration_path, capture_output=True, text=True, check=False)
                if merge.returncode != 0:
                    subprocess.run(["git", "merge", "--abort"], cwd=integration_path, capture_output=True, check=False)
                    raise RepoSchedulerError("child integration conflict: " + (merge.stderr.strip() or merge.stdout.strip()))
            checks, integration_evidence, integration_challenge = scheduler._run_integration_checks(
                parent,
                integration_path,
                base,
                repo_checks,
                {"repo_parent_task_id": repo_parent_task_id, "repo_children": [item["repo_id"] for item in children]},
            )
            repo_plan_sync_coordination_status(plan, repo_task_id=repo_parent_task_id, repo_status="delivered")
            save_repo_plan(scheduler.root, plan)
            evidence_path = scheduler.root / "agent" / "repo_tmp" / "harness" / f"repo-integration-{repo_parent_task_id}.json"
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            evidence_path.write_text(json.dumps(integration_evidence.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            scheduler._event(connection, "parent-integrated", {"repo_children": [item["repo_id"] for item in children], "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_checks": checks, "repo_evidence_digest": integration_evidence.repo_digest, "repo_challenge": integration_challenge}, task_id=repo_parent_task_id)
            return {"repo_status": "delivered", "repo_parent_task_id": repo_parent_task_id, "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_integration_checks": checks, "repo_integration_evidence_digest": integration_evidence.repo_digest, "repo_integration_evidence_path": str(evidence_path)}
        except BaseException as error:
            try:
                repo_plan_sync_coordination_status(plan, repo_task_id=repo_parent_task_id, repo_status="blocked")
                save_repo_plan(scheduler.root, plan)
            except Exception:
                pass
            scheduler._event(connection, "parent-integration-blocked", {"repo_error": str(error), "repo_integration_path": str(integration_path)}, task_id=repo_parent_task_id)
            if created:
                pass
            raise


def repo_scheduler_cleanup(scheduler, *, repo_attempt_id: str) -> dict[str, Any]:
    """Remove a completed, clean worktree while retaining its audit rows."""

    with scheduler._transaction() as connection:
        attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (repo_attempt_id,)).fetchone()
        if attempt is None:
            raise RepoSchedulerError(f"unknown attempt: {repo_attempt_id}")
        if attempt["repo_status"] != "completed":
            raise RepoSchedulerError("only completed attempts can be cleaned up")
        if attempt["repo_candidate_status"] == "selected":
            plan = load_repo_plan(scheduler.root)
            task = next((item for item in repo_plan_view(plan)["repo_tasks"] if item["repo_id"] == attempt["repo_task_id"]), None)
            parent_id = task.get("repo_parent_task_id") if task else None
            parent = next((item for item in repo_plan_view(plan)["repo_tasks"] if item["repo_id"] == parent_id), None) if parent_id else None
            if not parent or parent.get("repo_status") != "delivered":
                raise RepoSchedulerError("selected candidate worktree must be retained for guarded integration")
        workspace = Path(attempt["repo_workspace_path"])
        status = subprocess.run(["git", "status", "--porcelain"], cwd=workspace, capture_output=True, text=True, check=False)
        if status.returncode != 0:
            raise RepoSchedulerError(f"could not inspect worktree: {status.stderr.strip()}")
        dirty_paths = [
            line for line in status.stdout.splitlines()
            if line and not line.endswith("agent/repo_tmp/harness/repo-scheduler.json")
        ]
        if dirty_paths:
            raise RepoSchedulerError("worktree has uncommitted changes; preserve it for recovery")
        result = subprocess.run(["git", "worktree", "remove", str(workspace)], cwd=scheduler.root, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RepoSchedulerError(f"could not remove worktree: {result.stderr.strip() or result.stdout.strip()}")
        scheduler._event(connection, "worktree-cleaned", {"repo_workspace_path": str(workspace)}, task_id=attempt["repo_task_id"], attempt_id=repo_attempt_id, agent_id=attempt["repo_agent_id"])
        return {"repo_attempt_id": repo_attempt_id, "repo_workspace_path": str(workspace), "repo_status": "cleaned"}

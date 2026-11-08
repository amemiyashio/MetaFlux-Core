"""Internal candidate verification and project integration implementation."""

from __future__ import annotations

from pathlib import Path
import json
import os
import subprocess
import sqlite3
from typing import Any, Mapping, Sequence

from .repo_lifecycle import repo_transition_task
from .repo_locks import RepoFileLock
from .repo_scheduler_support import (
    RepoSchedulerError,
    _assert_agent_tmp_path,
    _integration_record,
    _new_id,
    _plan_digest,
    _required_check_ids,
    _slug,
    _utc_now,
    repo_task_contract_digest,
)
from .repo_challenge import challenge_repo_task
from .repo_context import RepoCheckSpec
from .repo_environment import resolve_repo_environment
from .repo_evidence import repo_evidence_from_dict
from .repo_executor import run_repo_checks
from .repo_git_guard import REPO_CONTROL_PATHS, repo_snapshot, repo_task_changed_paths
from .repo_plan import (
    load_repo_plan,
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
    specs = tuple(command if isinstance(command, RepoCheckSpec) else RepoCheckSpec(f"integration-{index}", tuple(command)) for index, command in enumerate(checks, 1))
    diff = subprocess.run(
        ["git", "diff", "--binary", base_revision],
        cwd=integration_path, capture_output=True, text=True, check=False,
    ).stdout
    challenge = challenge_repo_task(
        task,
        repo_root=str(integration_path),
        repo_checks=specs,
        repo_changed_paths=evidence.repo_metadata.get("repo_changed_paths", []),
        repo_evidence=evidence,
        repo_diff=diff,
    )
    findings_path = scheduler.root / "agent" / "agent_tmp" / "harness" / f"repo-integration-findings-{task['repo_id']}.json"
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
    context = {"repo_scheduler_root": str(scheduler.root), "repo_task_id": task["repo_id"],
               "repo_integration_id": integration_path.name,
               "repo_base_revision": base_revision,
               "repo_process_id": os.getpid(),
               **(environment.to_dict() if environment else {})}
    with scheduler._transaction() as connection:
        scheduler._event(connection, "parent-integration-started", {
            **context, "repo_workspace_path": str(integration_path),
            "repo_contract_digest": repo_task_contract_digest(scheduler.root, task),
        }, task_id=task["repo_id"])
    scheduler._write_context(integration_path, context)
    acceptance_ids = sorted(_required_check_ids(task.get("repo_acceptance", [])))
    specs = [command if isinstance(command, RepoCheckSpec) else RepoCheckSpec(acceptance_ids[index] if index < len(acceptance_ids) else f"integration-check-{index + 1}", tuple(command)) for index, command in enumerate(commands)]
    execution = run_repo_checks(
        integration_path,
        task,
        specs,
        repo_base_revision=base_revision,
        repo_environment=environment,
        repo_metadata=metadata,
    )
    integration_evidence = execution.repo_evidence
    check_results = [
        {
            "repo_command": list(result.repo_argv),
            "repo_returncode": result.repo_returncode,
            "repo_stdout": result.repo_stdout,
            "repo_stderr": result.repo_stderr,
        }
        for result in integration_evidence.repo_results
    ]
    integration_snapshot = repo_snapshot(integration_path)
    if integration_evidence.repo_failed:
        failed = next((result for result in integration_evidence.repo_results if result.repo_status not in {"passed", "skipped"}), None)
        command = " ".join(failed.repo_argv) if failed else "integration checks"
        raise RepoSchedulerError("parent integration check failed: " + command)
    if not integration_evidence.repo_passed:
        raise RepoSchedulerError("parent acceptance checks are missing or failed")
    if not integration_snapshot["clean"]:
        raise RepoSchedulerError("integration checks modified the checked tree")
    integration_challenge = _challenge_integration(scheduler, task, integration_path, base_revision, commands, integration_evidence)
    return check_results, integration_evidence, integration_challenge


def _select_candidates(scheduler, *, repo_candidate_group_id: str, repo_winner_task_id: str | None = None) -> dict[str, Any]:
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="candidate-selection") as connection:
        plan = load_repo_plan(scheduler.root)
        view = repo_plan_view(plan)
        candidates = [task for task in view["repo_tasks"] if task.get("repo_candidate_group_id") == repo_candidate_group_id]
        if not candidates:
            raise RepoSchedulerError(f"candidate group is empty: {repo_candidate_group_id}")
        if any(task.get("repo_retained") for task in candidates):
            raise RepoSchedulerError("retained candidates cannot be selected")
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
            repo_transition_task(plan, repo_reason="integration", repo_task_id=parent_id, repo_status="checking")
            save_repo_plan(scheduler.root, plan)
        return {"repo_candidate_group_id": repo_candidate_group_id, "repo_winner_task_id": winner["repo_id"], "repo_winner_attempt_id": winner_attempt["repo_attempt_id"], "repo_status": "selected", "repo_integration_required": True}


def _integration_lock(scheduler, parent_id: str) -> RepoFileLock:
    return RepoFileLock(scheduler.database_path.parent / f"metaflux-integration-{_slug(parent_id)}.lock")


def _integrate_children(scheduler, parent_id: str, commands) -> dict[str, Any]:
    # Serialize only this parent. Nix commands never hold the scheduler lock.
    with _integration_lock(scheduler, parent_id):
        return _integrate_children_unlocked(scheduler, parent_id, commands)


def _integrate_children_unlocked(scheduler, parent_id: str, commands) -> dict[str, Any]:
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="integration-start") as connection:
        plan = load_repo_plan(scheduler.root)
        tasks = repo_plan_view(plan)["repo_tasks"]
        parent = next((task for task in tasks if task["repo_id"] == parent_id), None)
        if parent is None or parent.get("repo_task_kind") != "coordination":
            raise RepoSchedulerError("integration parent must be a coordination task")
        if parent.get("repo_retained"):
            raise RepoSchedulerError("retained tasks cannot be integrated")
        children = [task for task in tasks if task.get("repo_parent_task_id") == parent_id]
        if not children:
            raise RepoSchedulerError("integration parent has no children")
        selected = {row[0] for row in connection.execute("SELECT repo_task_id FROM repo_attempts WHERE repo_candidate_status = 'selected'")}
        selected_children = [child for child in children if not child.get("repo_candidate_group_id") or child["repo_id"] in selected]
        for group in {child["repo_candidate_group_id"] for child in children if child.get("repo_candidate_group_id")}:
            if sum(child.get("repo_candidate_group_id") == group for child in selected_children) != 1:
                raise RepoSchedulerError(f"candidate group requires one selected winner: {group}")
        if any(task.get("repo_status") != "delivered" for task in selected_children):
            raise RepoSchedulerError("all required parent children must be delivered before integration")
        if not commands:
            commands = tuple(RepoCheckSpec.from_dict(item, index) for index, item in enumerate(parent.get("repo_checks", [])))
        if not commands:
            raise RepoSchedulerError("parent integration requires explicit acceptance checks")
        inputs = []
        for child in selected_children:
            if child.get("repo_task_kind") == "coordination":
                record = _integration_record(connection, child["repo_id"])
                workspace = Path(record["repo_integration_path"])
                evidence_path = scheduler.root / "agent" / "agent_tmp" / "harness" / f"repo-integration-{child['repo_id']}.json"
                digest, attempt = record["repo_evidence_digest"], None
            else:
                row = connection.execute("SELECT * FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'completed' ORDER BY repo_updated_at DESC LIMIT 1", (child["repo_id"],)).fetchone()
                if row is None:
                    raise RepoSchedulerError(f"delivered child has no completed attempt: {child['repo_id']}")
                attempt = dict(row)
                workspace = Path(attempt["repo_workspace_path"])
                evidence_path = workspace / "agent" / "agent_tmp" / "harness" / "repo-evidence.json"
                digest = attempt["repo_evidence_digest"]
            inputs.append((child, workspace, evidence_path, digest, attempt))
        contract = _plan_digest({"repo_tasks": sorted([parent, *children], key=lambda task: task["repo_id"])})
        repo_transition_task(plan, repo_reason="integration", repo_task_id=parent_id, repo_status="checking")
        save_repo_plan(scheduler.root, plan)

    integration_id = _new_id(f"integration-{_slug(parent_id)}")
    integration_path = _assert_agent_tmp_path(scheduler, scheduler.root / "agent" / "agent_tmp" / "integrations" / _slug(parent_id) / integration_id)
    branch = f"agent/integration/{_slug(parent_id)}/{integration_id}"
    try:
        base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=scheduler.root, capture_output=True, text=True, check=True).stdout.strip()
        commits = []
        for child, workspace, evidence_path, digest, attempt in inputs:
            evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text()))
            snapshot = repo_snapshot(workspace)
            if not evidence.repo_passed or evidence.repo_digest != digest or evidence.repo_head_revision != snapshot["repo_head_revision"] or evidence.repo_content_digest != snapshot["repo_content_digest"]:
                raise RepoSchedulerError(f"child evidence is stale or invalid: {child['repo_id']}")
            if not snapshot["clean"]:
                raise RepoSchedulerError(f"child worktree has uncommitted changes: {child['repo_id']}")
            if attempt:
                scheduler._verified_evidence(workspace, digest, child.get("repo_acceptance", []))
                for field in ("repo_base_revision", "repo_shell_profile", "repo_flake_revision", "repo_environment_digest"):
                    if attempt[field] and getattr(evidence, field) != attempt[field]:
                        raise RepoSchedulerError(f"child evidence {field} does not match the attempt")
                if attempt["repo_commit"] != evidence.repo_head_revision:
                    raise RepoSchedulerError("child commit does not match checked evidence")
            control_paths = set(repo_task_changed_paths(workspace, evidence.repo_base_revision)) & REPO_CONTROL_PATHS
            if control_paths:
                raise RepoSchedulerError("child changes canonical control files: " + ", ".join(sorted(control_paths)))
            commits.append(evidence.repo_head_revision)
        integration_path.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(["git", "worktree", "add", "-b", branch, str(integration_path), base], cwd=scheduler.root, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RepoSchedulerError(result.stderr.strip() or "could not create integration worktree")
        for commit in commits:
            merge = subprocess.run(["git", "merge", "--no-ff", "--no-edit", commit], cwd=integration_path, capture_output=True, text=True, check=False)
            if merge.returncode:
                subprocess.run(["git", "merge", "--abort"], cwd=integration_path, capture_output=True, check=False)
                raise RepoSchedulerError("child integration conflict: " + (merge.stderr.strip() or merge.stdout.strip()))
        checks, evidence, challenge = _run_integration_checks(scheduler, parent, integration_path, base, commands, {"repo_parent_task_id": parent_id, "repo_children": [task["repo_id"] for task in selected_children], "repo_plan_digest": contract})
        evidence_path = scheduler.root / "agent" / "agent_tmp" / "harness" / f"repo-integration-{parent_id}.json"
        record = {"repo_children": [task["repo_id"] for task in selected_children], "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_checks": checks, "repo_evidence_digest": evidence.repo_digest, "repo_challenge": challenge}
        with scheduler._transaction(repo_plan_mutation=True, repo_kind="integration-complete") as connection:
            current = load_repo_plan(scheduler.root)
            current_tasks = repo_plan_view(current)["repo_tasks"]
            relevant = [task for task in current_tasks if task["repo_id"] == parent_id or task.get("repo_parent_task_id") == parent_id]
            relevant.sort(key=lambda task: task["repo_id"])
            if _plan_digest({"repo_tasks": relevant}) != contract:
                raise RepoSchedulerError("integration contract changed while checks were running")
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            evidence_path.write_text(json.dumps(evidence.to_dict(), indent=2, sort_keys=True) + "\n")
            repo_transition_task(current, repo_reason="integration", repo_task_id=parent_id, repo_status="delivered")
            save_repo_plan(scheduler.root, current)
            scheduler._event(connection, "parent-integrated", record, task_id=parent_id)
        return {"repo_status": "delivered", "repo_parent_task_id": parent_id, **record, "repo_integration_evidence_digest": evidence.repo_digest, "repo_integration_evidence_path": str(evidence_path)}
    except Exception as error:
        with scheduler._transaction(repo_plan_mutation=True, repo_kind="integration-blocked") as connection:
            current = load_repo_plan(scheduler.root)
            if any(task["repo_id"] == parent_id for task in current["repo_tasks"]):
                repo_transition_task(current, repo_reason="integration", repo_task_id=parent_id, repo_status="blocked")
                save_repo_plan(scheduler.root, current)
            scheduler._event(connection, "parent-integration-blocked", {"repo_error": str(error), "repo_integration_path": str(integration_path)}, task_id=parent_id)
        raise


def _settle_candidates(scheduler, *, repo_candidate_group_id: str, repo_winner_task_id: str | None = None, repo_checks=()) -> dict[str, Any]:
    with scheduler._transaction() as connection:
        tasks = repo_plan_view(load_repo_plan(scheduler.root))["repo_tasks"]
        parents = {task.get("repo_parent_task_id") for task in tasks if task.get("repo_candidate_group_id") == repo_candidate_group_id}
    if len(parents) != 1 or None in parents:
        raise RepoSchedulerError("candidate delivery requires one integration parent")
    parent_id = parents.pop()
    with _integration_lock(scheduler, parent_id):
        selected = _select_candidates(scheduler, repo_candidate_group_id=repo_candidate_group_id, repo_winner_task_id=repo_winner_task_id)
        return {**selected, **_integrate_children_unlocked(scheduler, parent_id, tuple(repo_checks)), "repo_integration_required": True}

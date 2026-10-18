"""Internal scheduler operation modules.

Each function receives a ``RepoScheduler`` instance and uses the shared
transaction, event, and persistence primitives from the facade.
"""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sqlite3
from typing import Any, Iterable, Mapping

from .repo_scheduler_support import repo_contract_failure_count
from .repo_lifecycle import repo_transition_task
from .repo_scheduler_support import RepoSchedulerError, _iso, _json, _required_check_ids, _utc_now
from .repo_diagnostics import repo_blocking_findings, repo_findings_from_dicts
from .repo_evidence import repo_evidence_from_dict
from .repo_measurements import repo_validate_measurements
from .repo_git_guard import RepoGitGuardError, repo_snapshot
from .repo_plan import load_repo_plan, repo_plan_view, save_repo_plan

def repo_scheduler_register(scheduler, *, repo_agent_id: str, repo_adapter: str, repo_session_id: str, repo_capabilities: Iterable[str]) -> dict[str, Any]:
    if not all(isinstance(value, str) and value.strip() for value in (repo_agent_id, repo_adapter, repo_session_id)):
        raise RepoSchedulerError("repo_agent_id, repo_adapter and repo_session_id are required")
    capabilities = list(dict.fromkeys(str(item).strip() for item in repo_capabilities if str(item).strip()))
    now = _utc_now()
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="register") as connection:
        scheduler._reap_expired(connection, now)
        existing_lease = connection.execute(
            "SELECT repo_lease_id FROM repo_leases WHERE repo_agent_id = ? AND repo_status = 'active'",
            (repo_agent_id,),
        ).fetchone()
        if existing_lease is not None:
            raise RepoSchedulerError(f"agent already owns an active lease: {existing_lease['repo_lease_id']}")
        connection.execute(
            """INSERT INTO repo_agents
            (repo_agent_id, repo_adapter, repo_session_id, repo_capabilities_json,
             repo_status, repo_last_seen, repo_created_at, repo_updated_at)
            VALUES (?, ?, ?, ?, 'registered', ?, ?, ?)
            ON CONFLICT(repo_agent_id) DO UPDATE SET
                repo_adapter=excluded.repo_adapter,
                repo_session_id=excluded.repo_session_id,
                repo_capabilities_json=excluded.repo_capabilities_json,
                repo_status='registered', repo_last_seen=excluded.repo_last_seen,
                repo_updated_at=excluded.repo_updated_at""",
            (repo_agent_id, repo_adapter, repo_session_id, _json(capabilities), now, now, now),
        )
        scheduler._event(connection, "agent-registered", {"repo_adapter": repo_adapter, "repo_capabilities": capabilities}, agent_id=repo_agent_id, now=now)
    return {"repo_agent_id": repo_agent_id, "repo_adapter": repo_adapter, "repo_session_id": repo_session_id, "repo_capabilities": capabilities, "repo_status": "registered"}


def _failed_result(attempt: Mapping[str, Any]) -> tuple[bool, str | None]:
    if not attempt["repo_evidence_digest"]:
        return False, None
    path = Path(attempt["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json"
    try:
        evidence = repo_evidence_from_dict(json.loads(path.read_text()))
        if evidence.repo_digest != attempt["repo_evidence_digest"]:
            return False, "evidence differs from the recorded attempt"
        if evidence.repo_metadata.get("repo_collection_errors"):
            return False, None
        return not evidence.repo_passed or bool(attempt["repo_blocking_findings"]), None
    except (OSError, ValueError, TypeError) as error:
        # Damaged evidence must not prevent recovery or claim a verified failure.
        return False, str(error)


def _reap_expired(scheduler, connection: sqlite3.Connection, now: float) -> list[str]:
    rows = connection.execute(
        "SELECT * FROM repo_leases WHERE repo_status = 'active' AND repo_expires_at <= ?", (now,)
    ).fetchall()
    expired: list[str] = []
    for lease in rows:
        attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
        failed, evidence_error = _failed_result(attempt)
        connection.execute("UPDATE repo_attempts SET repo_status = ?, repo_interruption_reason = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", ("failed" if failed else "interrupted", "lease-expired", now, lease["repo_attempt_id"]))
        failures = repo_contract_failure_count(connection, lease["repo_task_id"], attempt["repo_contract_digest"])
        target = "blocked" if failures >= scheduler.max_failed_attempts else "ready"
        plan = load_repo_plan(scheduler.root)
        repo_transition_task(plan, repo_task_id=lease["repo_task_id"], repo_status=target)
        save_repo_plan(scheduler.root, plan)
        connection.execute("UPDATE repo_leases SET repo_status = 'expired' WHERE repo_lease_id = ?", (lease["repo_lease_id"],))
        connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_updated_at = ? WHERE repo_agent_id = ?", (now, lease["repo_agent_id"]))
        scheduler._event(connection, "lease-expired", {"repo_lease_id": lease["repo_lease_id"], "repo_next_status": target, "repo_evidence_error": evidence_error}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=lease["repo_agent_id"], now=now)
        if target == "ready":
            scheduler._event(connection, "task-ready", {"repo_reason": "lease-expired"}, task_id=lease["repo_task_id"], now=now)
        expired.append(lease["repo_lease_id"])
    return expired


def repo_scheduler_heartbeat(scheduler, *, repo_agent_id: str, repo_lease_id: str | None = None, repo_snapshot: Mapping[str, Any] | None = None, repo_now: float | None = None) -> dict[str, Any]:
    now = _utc_now() if repo_now is None else float(repo_now)
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="heartbeat") as connection:
        scheduler._reap_expired(connection, now)
        scheduler._registered(connection, repo_agent_id)
        if repo_lease_id is None:
            connection.execute("UPDATE repo_agents SET repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            return {"repo_agent_id": repo_agent_id, "repo_status": "alive", "repo_last_seen": _iso(now)}
        lease = connection.execute("SELECT * FROM repo_leases WHERE repo_lease_id = ? AND repo_agent_id = ?", (repo_lease_id, repo_agent_id)).fetchone()
        if lease is None or lease["repo_status"] != "active":
            raise RepoSchedulerError(f"active lease not found: {repo_lease_id}")
        expires = now + scheduler.lease_seconds
        connection.execute("UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?", (now, expires, repo_lease_id))
        if repo_snapshot is not None:
            connection.execute("UPDATE repo_attempts SET repo_snapshot_json = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", (_json(repo_snapshot), now, lease["repo_attempt_id"]))
        connection.execute("UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
        scheduler._event(connection, "heartbeat", {"repo_lease_id": repo_lease_id, "repo_expires_at": _iso(expires), "repo_snapshot": dict(repo_snapshot or {})}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
        return {"repo_lease_id": repo_lease_id, "repo_attempt_id": lease["repo_attempt_id"], "repo_expires_at": _iso(expires), "repo_status": "active"}


def _lease(scheduler, connection: sqlite3.Connection, agent_id: str, lease_id: str, *, now: float | None = None) -> sqlite3.Row:
    lease = connection.execute("SELECT * FROM repo_leases WHERE repo_lease_id = ? AND repo_agent_id = ?", (lease_id, agent_id)).fetchone()
    if lease is None or lease["repo_status"] != "active":
        raise RepoSchedulerError(f"active lease not found: {lease_id}")
    if lease["repo_expires_at"] <= (_utc_now() if now is None else now):
        raise RepoSchedulerError(f"lease has expired: {lease_id}")
    return lease


def repo_scheduler_progress(scheduler, *, repo_agent_id: str, repo_lease_id: str, repo_snapshot: Mapping[str, Any] | None = None, repo_phase: str | None = None, repo_next_action: str | None = None, repo_commit: str | None = None, repo_acceptance_passed: bool | None = None, repo_evidence_digest: str | None = None, repo_evidence_completeness: int = 0, repo_blocking_findings: int = 0) -> dict[str, Any]:
    now = _utc_now()
    snapshot = dict(repo_snapshot or {})
    if repo_phase is not None:
        snapshot["repo_phase"] = repo_phase
    if repo_next_action is not None:
        snapshot["repo_next_action"] = repo_next_action
    if repo_evidence_completeness < 0 or repo_blocking_findings < 0:
        raise RepoSchedulerError("evidence completeness and blocking findings must be non-negative")
    with scheduler._transaction() as connection:
        lease = scheduler._lease(connection, repo_agent_id, repo_lease_id, now=now)
        attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
        actual_commit = None
        try:
            actual_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=attempt["repo_workspace_path"], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            actual_commit = None
        if repo_acceptance_passed or (repo_acceptance_passed is None and attempt["repo_acceptance_passed"]):
            task = next(task for task in repo_plan_view(load_repo_plan(scheduler.root))["repo_tasks"] if task["repo_id"] == lease["repo_task_id"])
            verified_count = scheduler._verified_evidence(
                Path(attempt["repo_workspace_path"]),
                repo_evidence_digest or attempt["repo_evidence_digest"] or "",
                task.get("repo_acceptance", []),
            )
            evidence_path = Path(attempt["repo_workspace_path"]) / "agent" / "agent_tmp" / "harness" / "repo-evidence.json"
            try:
                evidence_record = repo_evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
            except (OSError, ValueError, json.JSONDecodeError) as error:
                raise RepoSchedulerError(f"invalid scheduler environment evidence: {error}") from error
            for field in ("repo_shell_profile", "repo_flake_revision", "repo_environment_digest"):
                expected = attempt[field]
                if expected and getattr(evidence_record, field) != expected:
                    raise RepoSchedulerError(f"scheduler evidence {field} does not match the attempt")
            repo_evidence_completeness = verified_count
            repo_blocking_findings = 0
        if actual_commit:
            repo_commit = actual_commit
        expires = now + scheduler.lease_seconds
        connection.execute("UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?", (now, expires, repo_lease_id))
        fields = ["repo_snapshot_json = ?", "repo_updated_at = ?", "repo_evidence_completeness = ?", "repo_blocking_findings = ?"]
        values: list[Any] = [_json(snapshot), now, int(repo_evidence_completeness), int(repo_blocking_findings)]
        if repo_commit is not None:
            fields.append("repo_commit = ?")
            values.append(repo_commit)
        if repo_acceptance_passed is not None:
            fields.append("repo_acceptance_passed = ?")
            values.append(int(repo_acceptance_passed))
        if repo_evidence_digest is not None:
            fields.append("repo_evidence_digest = ?")
            values.append(repo_evidence_digest)
        values.append(lease["repo_attempt_id"])
        connection.execute(f"UPDATE repo_attempts SET {', '.join(fields)} WHERE repo_attempt_id = ?", values)
        scheduler._event(connection, "progress", {"repo_snapshot": snapshot, "repo_commit": repo_commit, "repo_acceptance_passed": repo_acceptance_passed, "repo_evidence_digest": repo_evidence_digest, "repo_evidence_completeness": repo_evidence_completeness, "repo_blocking_findings": repo_blocking_findings}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
        return {"repo_lease_id": repo_lease_id, "repo_attempt_id": lease["repo_attempt_id"], "repo_expires_at": _iso(expires), "repo_snapshot": snapshot, "repo_status": "active"}


def repo_scheduler_handoff(scheduler, *, repo_agent_id: str, repo_lease_id: str, repo_reason: str) -> dict[str, Any]:
    now = _utc_now()
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="handoff") as connection:
        lease = scheduler._lease(connection, repo_agent_id, repo_lease_id)
        attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
        failed, evidence_error = _failed_result(attempt)
        connection.execute("UPDATE repo_leases SET repo_status = 'released', repo_expires_at = ? WHERE repo_lease_id = ?", (now, repo_lease_id))
        connection.execute("UPDATE repo_attempts SET repo_status = ?, repo_interruption_reason = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", ("failed" if failed else "interrupted", repo_reason, now, lease["repo_attempt_id"]))
        connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
        plan = load_repo_plan(scheduler.root)
        failures = repo_contract_failure_count(connection, lease["repo_task_id"], attempt["repo_contract_digest"])
        target = "blocked" if failures >= scheduler.max_failed_attempts else "ready"
        repo_transition_task(plan, repo_task_id=lease["repo_task_id"], repo_status=target)
        save_repo_plan(scheduler.root, plan)
        scheduler._event(connection, "handoff", {"repo_lease_id": repo_lease_id, "repo_reason": repo_reason, "repo_next_status": target, "repo_workspace_path": attempt["repo_workspace_path"], "repo_failure_count": failures, "repo_evidence_error": evidence_error}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
        if target == "ready":
            scheduler._event(connection, "task-ready", {"repo_reason": "handoff"}, task_id=lease["repo_task_id"], now=now)
        return {"repo_task_id": lease["repo_task_id"], "repo_attempt_id": lease["repo_attempt_id"], "repo_workspace_path": attempt["repo_workspace_path"], "repo_status": target, "repo_next_action": "run" if target == "ready" else "inspect"}


def repo_scheduler_release(scheduler, *, repo_agent_id: str, repo_lease_id: str, repo_outcome: str = "completed") -> dict[str, Any]:
    if repo_outcome in {"handoff", "failed", "interrupted"}:
        return scheduler.handoff(repo_agent_id=repo_agent_id, repo_lease_id=repo_lease_id, repo_reason=repo_outcome)
    now = _utc_now()
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="release") as connection:
        lease = scheduler._lease(connection, repo_agent_id, repo_lease_id)
        plan = load_repo_plan(scheduler.root)
        task = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == lease["repo_task_id"])
        if repo_outcome == "completed" and task["repo_status"] != "delivered":
            raise RepoSchedulerError("completed release requires delivered task status")
        if repo_outcome == "completed":
            attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
            scheduler._verified_evidence(Path(attempt["repo_workspace_path"]), attempt["repo_evidence_digest"] or "", task.get("repo_acceptance", []))
            evidence_path = Path(attempt["repo_workspace_path"]) / "agent" / "agent_tmp" / "harness" / "repo-evidence.json"
            evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
            for field in ("repo_shell_profile", "repo_flake_revision", "repo_environment_digest"):
                if attempt[field] and getattr(evidence, field) != attempt[field]:
                    raise RepoSchedulerError(f"scheduler evidence {field} does not match the attempt")
        if repo_outcome == "abandoned":
            repo_transition_task(plan, repo_task_id=lease["repo_task_id"], repo_status="blocked")
            save_repo_plan(scheduler.root, plan)
        attempt_status = "completed" if repo_outcome == "completed" else "abandoned"
        connection.execute("UPDATE repo_leases SET repo_status = 'released', repo_expires_at = ? WHERE repo_lease_id = ?", (now, repo_lease_id))
        connection.execute("UPDATE repo_attempts SET repo_status = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", (attempt_status, now, lease["repo_attempt_id"]))
        connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
        scheduler._event(connection, "release", {"repo_lease_id": repo_lease_id, "repo_outcome": repo_outcome}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
        return {"repo_lease_id": repo_lease_id, "repo_attempt_id": lease["repo_attempt_id"], "repo_status": attempt_status}


def repo_scheduler_sync_lifecycle(scheduler, *, repo_agent_id: str, repo_lease_id: str, repo_task_id: str, repo_status: str, repo_commit: str | None = None) -> dict[str, Any]:
    now = _utc_now()
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="sync_lifecycle") as connection:
        lease = scheduler._lease(connection, repo_agent_id, repo_lease_id)
        if lease["repo_task_id"] != repo_task_id:
            raise RepoSchedulerError("lease task does not match lifecycle task")
        plan = load_repo_plan(scheduler.root)
        attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
        if repo_status == "delivered":
            task = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == repo_task_id)
            digest = attempt["repo_evidence_digest"] if attempt is not None else None
            scheduler._verified_evidence(Path(attempt["repo_workspace_path"]), digest or "", task.get("repo_acceptance", []))
            evidence = repo_evidence_from_dict(json.loads((Path(attempt["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json").read_text()))
            if evidence.repo_baseline_inputs != json.loads(attempt["repo_baseline_inputs_json"] or "null"):
                raise RepoSchedulerError("accepted evidence differs from the attempt's baseline inputs")
        repo_transition_task(plan, repo_task_id=repo_task_id, repo_status=repo_status)
        save_repo_plan(scheduler.root, plan)
        connection.execute("UPDATE repo_attempts SET repo_commit = COALESCE(?, repo_commit), repo_updated_at = ?, repo_status = ? WHERE repo_attempt_id = ?", (repo_commit, now, "completed" if repo_status == "delivered" else "running", lease["repo_attempt_id"]))
        if repo_status == "delivered":
            connection.execute("UPDATE repo_leases SET repo_status = 'released', repo_expires_at = ? WHERE repo_lease_id = ?", (now, repo_lease_id))
            connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
        else:
            connection.execute("UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?", (now, now + scheduler.lease_seconds, repo_lease_id))
        scheduler._event(connection, "lifecycle", {"repo_status": repo_status, "repo_commit": repo_commit}, task_id=repo_task_id, attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
        return {"repo_task_id": repo_task_id, "repo_status": repo_status, "repo_lease_id": repo_lease_id}


def _verified_evidence(workspace: Path, expected_digest: str, required_checks: Iterable[str], *, policy_root: Path | None = None) -> int:
    evidence_path = workspace / "agent" / "agent_tmp" / "harness" / "repo-evidence.json"
    if not expected_digest or not evidence_path.is_file():
        raise RepoSchedulerError("acceptance requires a persisted repo-evidence.json and repo_evidence_digest")
    try:
        evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
        snapshot = repo_snapshot(workspace)
    except (OSError, ValueError, TypeError, RepoGitGuardError, json.JSONDecodeError) as error:
        raise RepoSchedulerError(f"invalid scheduler evidence: {error}") from error
    if evidence.repo_digest != expected_digest or not evidence.repo_passed:
        raise RepoSchedulerError("scheduler evidence digest or pass status is invalid")
    if evidence.repo_head_revision != snapshot["repo_head_revision"] or evidence.repo_content_digest != snapshot["repo_content_digest"]:
        raise RepoSchedulerError("scheduler evidence is stale for the candidate worktree")
    for result in evidence.repo_results:
        try:
            repo_validate_measurements(workspace, result.repo_id, evidence.repo_artifacts, evidence.repo_measurements,
                                       expected_head=evidence.repo_head_revision,
                                       expected_environment=evidence.repo_environment_digest, policy_root=policy_root)
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RepoSchedulerError(f"invalid dependency measurements: {error}") from error
    passed_checks = {item.repo_id for item in evidence.repo_results if item.repo_status == "passed"}
    if not _required_check_ids(required_checks) <= passed_checks:
        raise RepoSchedulerError("candidate acceptance checks are missing from passing evidence")
    findings_path = workspace / "agent" / "agent_tmp" / "harness" / "repo-findings.json"
    if findings_path.is_file():
        try:
            findings_data = json.loads(findings_path.read_text(encoding="utf-8"))
            if not isinstance(findings_data, list):
                raise ValueError("scheduler findings must be an array")
            findings = repo_findings_from_dicts(findings_data)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            raise RepoSchedulerError(f"invalid scheduler findings: {error}") from error
        if repo_blocking_findings(findings):
            raise RepoSchedulerError("candidate has blocking findings")
    return len(passed_checks)

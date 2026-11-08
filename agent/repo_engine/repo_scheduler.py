"""Scheduler facade for project execution coordination.

The operation implementations live in the claim, lease, and plan
modules. This file owns SQLite setup, transactions, reconciliation, inspection,
and the execution-resource ``RepoScheduler`` call surface.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sqlite3
from typing import Any, Iterator, Mapping

from .repo_lifecycle import repo_transition_task
from .repo_locks import repo_scheduler_lock
from .repo_plan import load_repo_plan, repo_plan_view, save_repo_plan
from .repo_write_boundary import repo_writable_path
from .repo_scheduler_support import (
    _assert_agent_tmp_path,
    _digest,
    _quarantine_workspaces,
    _json,
    _new_id,
    _plan_digest,
    _prune_empty_worktree_parents,
    _utc_now,
    repo_contract_failure_count,
    repo_task_contract_digest,
    RepoSchedulerError,
)

REPO_SCHEDULER_SCHEMA_VERSION = 5
REPO_DEFAULT_HEARTBEAT_SECONDS = 30
REPO_DEFAULT_LEASE_SECONDS = 120
REPO_DEFAULT_MAX_FAILED_ATTEMPTS = 3
REPO_AGENT_STATUSES = frozenset({"registered", "idle", "leased", "draining", "offline"})
REPO_LEASE_STATUSES = frozenset({"active", "released", "expired", "revoked"})
REPO_ATTEMPT_STATUSES = frozenset({"running", "interrupted", "completed", "failed", "abandoned"})
REPO_CANDIDATE_STATUSES = frozenset({"pending", "selected", "superseded", "discarded"})

def repo_scheduler_common_dir(root: str | Path) -> Path:
    root_path = Path(root).resolve()
    result = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=root_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        common = Path(result.stdout.strip())
        return (root_path / common if not common.is_absolute() else common).resolve()
    git_path = root_path / ".git"
    return git_path.resolve() if git_path.exists() else git_path


def repo_scheduler_database_path(root: str | Path) -> Path:
    root_path = Path(root).resolve()
    return repo_writable_path(root_path / "agent" / "agent_tmp" / "harness" / "metaflux-agent-scheduler.sqlite", root=root_path)


from .repo_scheduler_claim import (
    REPO_MAX_ATTEMPT_BRANCHES_PER_TASK,
    _cleanup_attempt,
    _create_worktree as _claim_create_worktree,
    _worktree_path as _claim_worktree_path,
    _write_context as _claim_write_context,
    repo_scheduler_claim as _claim,
    repo_scheduler_resume as _resume,
)
from .repo_scheduler_lease import (
    _lease as _lease,
    _verified_evidence as _lease_verified_evidence,
    _reap_expired as _reap_expired,
    repo_scheduler_heartbeat as _heartbeat,
    repo_scheduler_handoff as _handoff,
    repo_scheduler_progress as _progress,
    repo_scheduler_register as _register,
    repo_scheduler_release as _release,
    repo_scheduler_sync_lifecycle as _sync_lifecycle,
)
from .repo_scheduler_plan import repo_scheduler_propose as _propose, repo_scheduler_replan as _replan

class RepoScheduler:
    """Coordinate agents against one repository's canonical plan."""
    # Operation implementations live in focused modules; these aliases keep
    # the scheduler facade and its public call surface stable.
    _worktree_path = _claim_worktree_path
    _create_worktree = _claim_create_worktree
    _write_context = _claim_write_context
    claim = _claim
    resume = _resume
    register = _register
    _reap_expired = _reap_expired
    heartbeat = _heartbeat
    _lease = _lease
    def _verified_evidence(self, workspace, expected_digest, required_checks):
        return _lease_verified_evidence(workspace, expected_digest, required_checks, policy_root=self.root)
    progress = _progress
    handoff = _handoff
    release = _release
    sync_lifecycle = _sync_lifecycle
    propose = _propose
    replan = _replan
    _cleanup = _cleanup_attempt

    def __init__(
        self,
        root: str | Path,
        *,
        heartbeat_seconds: int = REPO_DEFAULT_HEARTBEAT_SECONDS,
        lease_seconds: int = REPO_DEFAULT_LEASE_SECONDS,
        max_failed_attempts: int = REPO_DEFAULT_MAX_FAILED_ATTEMPTS,
    ) -> None:
        self.root = repo_writable_path(root)
        if heartbeat_seconds <= 0 or lease_seconds <= 0 or max_failed_attempts <= 0:
            raise ValueError("scheduler timing and max_failed_attempts must be positive")
        self.heartbeat_seconds = int(heartbeat_seconds)
        self.lease_seconds = int(lease_seconds)
        self.max_failed_attempts = int(max_failed_attempts)
        self.database_path = repo_scheduler_database_path(self.root)
        self.lock_path = self.database_path.with_suffix(".lock")
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with repo_scheduler_lock(self.lock_path):
            self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS repo_scheduler_meta (
                    repo_key TEXT PRIMARY KEY,
                    repo_value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS repo_agents (
                    repo_agent_id TEXT PRIMARY KEY,
                    repo_adapter TEXT NOT NULL,
                    repo_session_id TEXT NOT NULL,
                    repo_capabilities_json TEXT NOT NULL,
                    repo_status TEXT NOT NULL,
                    repo_last_seen REAL NOT NULL,
                    repo_created_at REAL NOT NULL,
                    repo_updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS repo_attempts (
                    repo_attempt_id TEXT PRIMARY KEY,
                    repo_task_id TEXT NOT NULL,
                    repo_agent_id TEXT NOT NULL REFERENCES repo_agents(repo_agent_id),
                    repo_workspace_path TEXT NOT NULL,
                    repo_branch TEXT NOT NULL,
                    repo_commit TEXT,
                    repo_evidence_digest TEXT,
                    repo_snapshot_json TEXT NOT NULL,
                    repo_status TEXT NOT NULL,
                    repo_candidate_status TEXT NOT NULL,
                    repo_attempt_number INTEGER NOT NULL,
                    repo_acceptance_passed INTEGER NOT NULL DEFAULT 0,
                    repo_evidence_completeness INTEGER NOT NULL DEFAULT 0,
                    repo_blocking_findings INTEGER NOT NULL DEFAULT 0,
                    repo_started_at REAL NOT NULL,
                    repo_updated_at REAL NOT NULL,
                    repo_interruption_reason TEXT
                    ,repo_base_revision TEXT
                    ,repo_plan_revision INTEGER
                    ,repo_plan_digest TEXT
                    ,repo_shell_profile TEXT
                    ,repo_flake_revision TEXT
                    ,repo_environment_digest TEXT
                    ,repo_contract_digest TEXT
                    ,repo_baseline_inputs_json TEXT
                );
                CREATE TABLE IF NOT EXISTS repo_leases (
                    repo_lease_id TEXT PRIMARY KEY,
                    repo_task_id TEXT NOT NULL,
                    repo_attempt_id TEXT NOT NULL REFERENCES repo_attempts(repo_attempt_id),
                    repo_agent_id TEXT NOT NULL REFERENCES repo_agents(repo_agent_id),
                    repo_status TEXT NOT NULL,
                    repo_created_at REAL NOT NULL,
                    repo_heartbeat_at REAL NOT NULL,
                    repo_expires_at REAL NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS repo_active_task_lease
                    ON repo_leases(repo_task_id) WHERE repo_status = 'active';
                CREATE TABLE IF NOT EXISTS repo_events (
                    repo_event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_event_type TEXT NOT NULL,
                    repo_task_id TEXT,
                    repo_attempt_id TEXT,
                    repo_agent_id TEXT,
                    repo_payload_json TEXT NOT NULL,
                    repo_payload_digest TEXT NOT NULL,
                    repo_created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS repo_proposals (
                    repo_proposal_id TEXT PRIMARY KEY,
                    repo_parent_task_id TEXT NOT NULL,
                    repo_candidate_group_id TEXT,
                    repo_task_id TEXT NOT NULL,
                    repo_status TEXT NOT NULL,
                    repo_payload_json TEXT NOT NULL,
                    repo_created_at REAL NOT NULL,
                    repo_updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS repo_mutations (
                    repo_mutation_id TEXT PRIMARY KEY,
                    repo_kind TEXT NOT NULL,
                    repo_plan_revision_before INTEGER,
                    repo_plan_revision_after INTEGER,
                    repo_status TEXT NOT NULL,
                    repo_payload_json TEXT NOT NULL,
                    repo_created_at REAL NOT NULL,
                    repo_completed_at REAL
                );
                INSERT OR IGNORE INTO repo_scheduler_meta(repo_key, repo_value)
                    VALUES ('repo_schema_version', '5');
                """
            )
            version = int(connection.execute("SELECT repo_value FROM repo_scheduler_meta WHERE repo_key = 'repo_schema_version'").fetchone()[0])
            if version == 3:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("ALTER TABLE repo_attempts ADD COLUMN repo_baseline_inputs_json TEXT")
                connection.execute(
                    "UPDATE repo_attempts SET repo_status = 'failed' WHERE repo_status = 'interrupted' "
                    "AND repo_evidence_digest IS NOT NULL AND repo_interruption_reason IN "
                    "('execution-checks-failed', 'execution-repair', 'execution-blocked')"
                )
                connection.execute("INSERT OR REPLACE INTO repo_scheduler_meta VALUES ('repo_failure_budget_reconcile', '1')")
                connection.execute("UPDATE repo_scheduler_meta SET repo_value = '4' WHERE repo_key = 'repo_schema_version'")
                connection.execute("COMMIT")
                version = 4
            if version == 4:
                connection.execute("BEGIN IMMEDIATE")
                self._reconcile_contract_equivalence(connection)
                connection.execute("INSERT OR REPLACE INTO repo_scheduler_meta VALUES ('repo_contract_equivalence_v5', '4')")
                connection.execute("UPDATE repo_scheduler_meta SET repo_value = '5' WHERE repo_key = 'repo_schema_version'")
                connection.execute("COMMIT")
                version = 5
            elif version != REPO_SCHEDULER_SCHEMA_VERSION:
                raise RepoSchedulerError(f"unsupported scheduler schema version: {version}")

            meta = dict(connection.execute("SELECT repo_key, repo_value FROM repo_scheduler_meta").fetchall())
            if meta.get("repo_contract_equivalence_v5") != "4":
                connection.execute("BEGIN IMMEDIATE")
                self._reconcile_contract_equivalence(connection)
                connection.execute("INSERT OR REPLACE INTO repo_scheduler_meta VALUES ('repo_contract_equivalence_v5', '4')")
                connection.execute("COMMIT")

        finally:
            connection.close()

    def _reconcile_contract_equivalence(self, connection: sqlite3.Connection) -> dict[str, Any]:
        """Reconcile contract digests and restore evidence on historical attempts."""
        plan = load_repo_plan(self.root)
        from .repo_scheduler_support import (
            _required_check_ids,
            _normalize_policy_for_contract,
            _digest,
            repo_task_contract_digest,
        )

        recovered_evidence = []
        evidence_gaps = []
        rows = connection.execute(
            "SELECT repo_attempt_id, repo_task_id FROM repo_attempts WHERE repo_status = 'failed' AND repo_evidence_digest IS NULL"
        ).fetchall()
        for attempt_id, task_id in rows:
            ev_row = connection.execute(
                "SELECT repo_payload_json FROM repo_events WHERE repo_attempt_id = ? AND repo_event_type = 'progress' ORDER BY repo_event_id DESC LIMIT 1",
                (attempt_id,),
            ).fetchone()
            if ev_row:
                payload = json.loads(ev_row[0])
                ev_digest = payload.get("repo_evidence_digest")
                if ev_digest:
                    connection.execute(
                        "UPDATE repo_attempts SET repo_evidence_digest = ? WHERE repo_attempt_id = ?",
                        (ev_digest, attempt_id),
                    )
                    recovered_evidence.append({
                        "repo_attempt_id": attempt_id,
                        "repo_task_id": task_id,
                        "repo_evidence_digest": ev_digest,
                    })
                else:
                    evidence_gaps.append({"repo_attempt_id": attempt_id, "repo_task_id": task_id, "repo_reason": "missing_progress_evidence_digest"})
            else:
                evidence_gaps.append({"repo_attempt_id": attempt_id, "repo_task_id": task_id, "repo_reason": "missing_progress_event"})

        def load_json_from_git(commit: str, rel_path: str) -> dict[str, Any] | None:
            if not commit:
                return None
            try:
                res = subprocess.run(
                    ["git", "show", f"{commit}:{rel_path}"],
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    return json.loads(res.stdout)
            except Exception:
                pass
            return None

        def load_json_file(file_path: Path) -> dict[str, Any] | None:
            try:
                if file_path.is_file():
                    return json.loads(file_path.read_text(encoding="utf-8"))
            except Exception:
                pass
            return None

        snapshots = []
        seen_snapshot_digests = set()

        def add_snapshot(plan_doc: dict[str, Any] | None, prof_doc: dict[str, Any] | None, origin: str) -> None:
            if not plan_doc or not prof_doc:
                return
            key = (_digest(plan_doc), _digest(prof_doc))
            if key not in seen_snapshot_digests:
                seen_snapshot_digests.add(key)
                snapshots.append((plan_doc, prof_doc, origin))

        # 1. Current working tree
        curr_prof = (load_json_file(self.root / "agent/repo_project/repo-risk-profiles.json")
                     or load_json_file(self.root / "agent/repo-risk-profiles.json"))
        add_snapshot(plan, curr_prof, "working-tree")

        # 2. Git HEAD
        head_plan = (load_json_from_git("HEAD", "agent/repo_project/repo-plan.json")
                     or load_json_from_git("HEAD", "agent/repo-plan.json"))
        head_prof = (load_json_from_git("HEAD", "agent/repo_project/repo-risk-profiles.json")
                     or load_json_from_git("HEAD", "agent/repo-risk-profiles.json"))
        add_snapshot(head_plan, head_prof, "git:HEAD")

        # 3. Commits referenced by attempts, events, and inputs
        candidate_commits = set()
        for row in connection.execute("SELECT DISTINCT repo_base_revision FROM repo_attempts WHERE repo_base_revision IS NOT NULL").fetchall():
            candidate_commits.add(row[0])
        for row in connection.execute("SELECT DISTINCT repo_commit FROM repo_attempts WHERE repo_commit IS NOT NULL").fetchall():
            candidate_commits.add(row[0])
        for row in connection.execute("SELECT DISTINCT repo_flake_revision FROM repo_attempts WHERE repo_flake_revision IS NOT NULL").fetchall():
            candidate_commits.add(row[0])
        for row in connection.execute("SELECT repo_baseline_inputs_json FROM repo_attempts WHERE repo_baseline_inputs_json IS NOT NULL").fetchall():
            try:
                data = json.loads(row[0])
                if data.get("repo_source_revision"):
                    candidate_commits.add(data["repo_source_revision"])
                for dep in data.get("repo_dependencies", []):
                    if dep.get("repo_commit"):
                        candidate_commits.add(dep["repo_commit"])
            except Exception:
                pass
        for row in connection.execute("SELECT repo_payload_json FROM repo_events WHERE repo_event_type IN ('progress', 'lifecycle')").fetchall():
            try:
                data = json.loads(row[0])
                if data.get("repo_commit"):
                    candidate_commits.add(data["repo_commit"])
            except Exception:
                pass

        # 4. Commits from git log on plan and risk profile paths
        try:
            log_res = subprocess.run(
                ["git", "log", "--format=%H", "-n", "50", "--",
                 "agent/repo_project/repo-risk-profiles.json", "agent/repo_project/repo-plan.json",
                 "agent/repo-risk-profiles.json", "agent/repo-plan.json"],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=False,
            )
            if log_res.returncode == 0:
                for line in log_res.stdout.splitlines():
                    commit_sha = line.strip()
                    if commit_sha:
                        candidate_commits.add(commit_sha)
        except Exception:
            pass

        for c in candidate_commits:
            p = (load_json_from_git(c, "agent/repo_project/repo-plan.json")
                 or load_json_from_git(c, "agent/repo-plan.json")
                 or head_plan
                 or plan)
            prof = (load_json_from_git(c, "agent/repo_project/repo-risk-profiles.json")
                    or load_json_from_git(c, "agent/repo-risk-profiles.json")
                    or head_prof
                    or curr_prof)
            add_snapshot(p, prof, f"git:{c[:8]}")

        # 5. Worktrees on disk
        for row in connection.execute("SELECT DISTINCT repo_workspace_path FROM repo_attempts WHERE repo_workspace_path IS NOT NULL").fetchall():
            ws_path = Path(row[0])
            if ws_path.is_dir():
                p = (load_json_file(ws_path / "agent/repo_project/repo-plan.json")
                     or load_json_file(ws_path / "agent/repo-plan.json")
                     or head_plan
                     or plan)
                prof = (load_json_file(ws_path / "agent/repo_project/repo-risk-profiles.json")
                        or load_json_file(ws_path / "agent/repo-risk-profiles.json")
                        or head_prof
                        or curr_prof)
                add_snapshot(p, prof, f"worktree:{ws_path.name}")

        fields = ("repo_id", "repo_task_kind", "repo_parent_task_id", "repo_candidate_group_id", "repo_depends_on",
                  "repo_outcome", "repo_scope", "repo_owner", "repo_risk", "repo_shell_profile", "repo_acceptance", "repo_checks")

        verified_historical_map = {}

        for p, prof, origin in snapshots:
            prof_policies = {item["repo_check_id"]: item for item in prof.get("repo_acceptance_policies", []) if "repo_check_id" in item}
            for task in p.get("repo_tasks", []):
                t_id = task["repo_id"]
                checks = sorted(_required_check_ids(task.get("repo_acceptance", [])))
                raw_p = [prof_policies.get(c) for c in checks]
                norm_p = [_normalize_policy_for_contract(x) for x in raw_p]
                base_c = {k: task.get(k) for k in fields}
                norm_d = _digest(dict(base_c, repo_policies=norm_p))

                # Raw digest without validation revision (both omitted and None)
                verified_historical_map[_digest(dict(base_c, repo_policies=raw_p))] = (t_id, norm_d, origin)
                verified_historical_map[_digest(dict(base_c, repo_validation_revision=None, repo_policies=raw_p))] = (t_id, norm_d, origin)
                verified_historical_map[_digest(dict(base_c, repo_validation_revision=None, repo_policies=norm_p))] = (t_id, norm_d, origin)
                # Raw digests with validation revision
                task_rev = task.get("repo_validation_revision")
                max_rev = max(1, int(task_rev or 1))
                for rev in range(1, max(100, max_rev + 10)):
                    verified_historical_map[_digest(dict(base_c, repo_validation_revision=rev, repo_policies=raw_p))] = (t_id, norm_d, origin)
                    verified_historical_map[_digest(dict(base_c, repo_validation_revision=rev, repo_policies=norm_p))] = (t_id, norm_d, origin)
                verified_historical_map[norm_d] = (t_id, norm_d, origin)

        # W4 legacy digests binding (c7d18ce6... rev 6, 7da3488b... rev 7)
        w4_old_rev_digests = {
            "c7d18ce699c5878801920e82ea09a94febf4be85ab428bf7132a09ea0b2416cf": "f135ca10f77291fe0a325ea5798024517c3b25d8d5e232661a6708bd5d2df18e",
            "7da3488b0c8eb3259d728deae9c83b8f3077d075186ad032660e4faaf3c4d6d3": "f135ca10f77291fe0a325ea5798024517c3b25d8d5e232661a6708bd5d2df18e",
        }
        for old_d, target_d in w4_old_rev_digests.items():
            if old_d not in verified_historical_map:
                verified_historical_map[old_d] = ("task-w4a16-route", target_d, "w4-legacy-contract")
            if target_d not in verified_historical_map:
                verified_historical_map[target_d] = ("task-w4a16-route", target_d, "w4-legacy-contract")

        current_target_digests = {
            t["repo_id"]: repo_task_contract_digest(self.root, t)
            for t in plan.get("repo_tasks", [])
        }
        for t_id, curr_d in current_target_digests.items():
            if curr_d not in verified_historical_map:
                verified_historical_map[curr_d] = (t_id, curr_d, "current-target-contract")

        attempts_rows = connection.execute(
            "SELECT repo_attempt_id, repo_task_id, repo_contract_digest, repo_status FROM repo_attempts WHERE repo_contract_digest IS NOT NULL"
        ).fetchall()

        migrated_attempts = []

        for attempt_id, task_id, contract_digest, status in attempts_rows:
            if contract_digest in verified_historical_map:
                hist_task_id, hist_norm_digest, origin = verified_historical_map[contract_digest]
                if hist_task_id != task_id:
                    evidence_gaps.append({
                        "repo_attempt_id": attempt_id,
                        "repo_task_id": task_id,
                        "repo_contract_digest": contract_digest,
                        "repo_reason": f"contract_digest_matched_different_task_{hist_task_id}",
                    })
                    continue

                if contract_digest != hist_norm_digest:
                    connection.execute(
                        "UPDATE repo_attempts SET repo_contract_digest = ? WHERE repo_attempt_id = ?",
                        (hist_norm_digest, attempt_id),
                    )
                    migrated_attempts.append({
                        "repo_attempt_id": attempt_id,
                        "repo_task_id": task_id,
                        "repo_old_contract_digest": contract_digest,
                        "repo_new_contract_digest": hist_norm_digest,
                        "repo_status": status,
                        "repo_origin": origin,
                    })
            else:
                evidence_gaps.append({
                    "repo_attempt_id": attempt_id,
                    "repo_task_id": task_id,
                    "repo_contract_digest": contract_digest,
                    "repo_reason": "unverified_contract_origin",
                })

        if recovered_evidence or migrated_attempts or evidence_gaps:
            self._event(
                connection,
                "contract-equivalence-migrated",
                {
                    "repo_migration": "v5_equivalence_reconciliation",
                    "repo_recovered_evidence_count": len(recovered_evidence),
                    "repo_recovered_evidence": recovered_evidence,
                    "repo_migrated_attempts_count": len(migrated_attempts),
                    "repo_details": migrated_attempts,
                    "repo_evidence_gaps": evidence_gaps,
                },
            )

        return {
            "repo_recovered_evidence": recovered_evidence,
            "repo_migrated_attempts": migrated_attempts,
            "repo_evidence_gaps": evidence_gaps,
        }

    @contextmanager

    def _transaction(self, *, repo_plan_mutation: bool = False, repo_kind: str = "lifecycle") -> Iterator[sqlite3.Connection]:
        """Journal a plan rollback before any externally visible file mutation.

        SQLite commits the execution facts and completion together. A process
        exit before that commit leaves the durable before-image for the next
        operation to restore, while worktrees remain available for diagnosis.
        """
        with repo_scheduler_lock(self.lock_path):
            connection = self._connect()
            mutation_id = None
            before = None
            try:
                for row in connection.execute("SELECT * FROM repo_mutations WHERE repo_status = 'started'").fetchall():
                    payload = json.loads(row["repo_payload_json"])
                    if "repo_plan_before" not in payload:
                        raise RepoSchedulerError("unfinished mutation has no recovery snapshot")
                    save_repo_plan(self.root, payload["repo_plan_before"])
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("UPDATE repo_mutations SET repo_status = 'blocked', repo_payload_json = ?, repo_completed_at = ? WHERE repo_mutation_id = ?", (_json({"repo_recovery": "rolled-back"}), _utc_now(), row["repo_mutation_id"]))
                    self._event(connection, "mutation-recovered", {"repo_mutation_id": row["repo_mutation_id"], "repo_recovery": "rolled-back"})
                    connection.execute("COMMIT")
                if repo_plan_mutation:
                    before = load_repo_plan(self.root)
                    mutation_id = _new_id("mutation")
                    connection.execute("INSERT INTO repo_mutations (repo_mutation_id, repo_kind, repo_plan_revision_before, repo_status, repo_payload_json, repo_created_at) VALUES (?, ?, ?, 'started', ?, ?)", (mutation_id, repo_kind, before.get("repo_plan_revision"), _json({"repo_plan_before": before}), _utc_now()))
                connection.execute("BEGIN IMMEDIATE")
                if repo_kind != "reconcile":
                    for row in connection.execute("SELECT repo_workspace_path FROM repo_attempts"):
                        _assert_agent_tmp_path(self, Path(row["repo_workspace_path"]))
                yield connection
                if mutation_id:
                    after = load_repo_plan(self.root)
                    if after == before:
                        connection.execute("DELETE FROM repo_mutations WHERE repo_mutation_id = ?", (mutation_id,))
                    else:
                        connection.execute("UPDATE repo_mutations SET repo_status = 'completed', repo_plan_revision_after = ?, repo_payload_json = ?, repo_completed_at = ? WHERE repo_mutation_id = ?", (after.get("repo_plan_revision"), _json({"repo_plan_digest": _plan_digest(after)}), _utc_now(), mutation_id))
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                if mutation_id:
                    save_repo_plan(self.root, before)
                    connection.execute("DELETE FROM repo_mutations WHERE repo_mutation_id = ?", (mutation_id,))
                raise
            finally:
                connection.close()

    def _event(
        self,
        connection: sqlite3.Connection,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        task_id: str | None = None,
        attempt_id: str | None = None,
        agent_id: str | None = None,
        now: float | None = None,
    ) -> None:
        timestamp = now if now is not None else _utc_now()
        connection.execute(
            """INSERT INTO repo_events
            (repo_event_type, repo_task_id, repo_attempt_id, repo_agent_id,
             repo_payload_json, repo_payload_digest, repo_created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (event_type, task_id, attempt_id, agent_id, _json(dict(payload)), _digest(payload), timestamp),
        )

    def _registered(self, connection: sqlite3.Connection, agent_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM repo_agents WHERE repo_agent_id = ?", (agent_id,)).fetchone()
        if row is None:
            raise RepoSchedulerError(f"agent is not registered: {agent_id}")
        return row




    def reconcile(self) -> dict[str, Any]:
        """Repair the small set of plan/scheduler mismatches at process start."""
        repaired: list[dict[str, Any]] = []
        with self._transaction(repo_plan_mutation=True, repo_kind="reconcile") as connection:
            now = _utc_now()
            repaired.extend(_quarantine_workspaces(self, connection))
            self._reap_expired(connection, now)
            plan = load_repo_plan(self.root)
            original_plan = _json(plan)
            for repair in repaired:
                task = next((task for task in plan["repo_tasks"] if task["repo_id"] == repair["repo_task_id"]), None)
                if task and task.get("repo_status") in {"implementing", "checking"}:
                    repo_transition_task(plan, repo_task_id=task["repo_id"], repo_status="blocked")
            tasks = {item["repo_id"]: item for item in repo_plan_view(plan)["repo_tasks"] if not item.get("repo_retained")}
            budget_migration = connection.execute("SELECT 1 FROM repo_scheduler_meta WHERE repo_key = 'repo_failure_budget_reconcile'").fetchone()
            if budget_migration:
                for task_id, task in tasks.items():
                    if task["repo_task_kind"] != "execution" or task["repo_status"] != "blocked":
                        continue
                    event = connection.execute("SELECT repo_event_type, repo_payload_json FROM repo_events WHERE repo_task_id = ? ORDER BY repo_event_id DESC LIMIT 1", (task_id,)).fetchone()
                    if event is None or event["repo_event_type"] not in {"handoff", "lease-expired", "attempt-limit"}:
                        continue
                    payload = json.loads(event["repo_payload_json"])
                    if event["repo_event_type"] != "attempt-limit" and payload.get("repo_next_status") != "blocked":
                        continue
                    if repo_contract_failure_count(connection, task_id, repo_task_contract_digest(self.root, task)) < self.max_failed_attempts:
                        repo_transition_task(plan, repo_task_id=task_id, repo_status="ready")
                        repaired.append({"repo_task_id": task_id, "repo_action": "resource-budget-to-ready"})
                connection.execute("DELETE FROM repo_scheduler_meta WHERE repo_key = 'repo_failure_budget_reconcile'")
            active = connection.execute("SELECT * FROM repo_leases WHERE repo_status = 'active'").fetchall()
            active_tasks = {row["repo_task_id"] for row in active}
            for row in active:
                task = tasks.get(row["repo_task_id"])
                if task and task.get("repo_status") == "ready":
                    repo_transition_task(plan, repo_task_id=row["repo_task_id"], repo_status="implementing")
                    repaired.append({"repo_task_id": row["repo_task_id"], "repo_action": "ready-to-implementing"})
            for task_id, task in tasks.items():
                if task.get("repo_task_kind") != "execution" or task.get("repo_status") != "implementing" or task_id in active_tasks:
                    continue
                running = connection.execute("SELECT 1 FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'running'", (task_id,)).fetchone()
                if running is None:
                    repo_transition_task(plan, repo_task_id=task_id, repo_status="ready")
                    repaired.append({"repo_task_id": task_id, "repo_action": "implementing-to-ready"})
            # A parent integration writes its start event before launching
            # checks. If that process disappears before a terminal event, the
            # task must stop presenting a stale checking context as live.
            for task_id, task in tasks.items():
                if task.get("repo_task_kind") != "coordination" or task.get("repo_status") != "checking":
                    continue
                started = connection.execute(
                    "SELECT repo_event_id, repo_payload_json FROM repo_events "
                    "WHERE repo_event_type = 'parent-integration-started' AND repo_task_id = ? "
                    "ORDER BY repo_event_id DESC LIMIT 1", (task_id,),
                ).fetchone()
                terminal = connection.execute(
                    "SELECT repo_event_id FROM repo_events WHERE repo_event_type IN "
                    "('parent-integrated', 'parent-integration-blocked') AND repo_task_id = ? "
                    "ORDER BY repo_event_id DESC LIMIT 1", (task_id,),
                ).fetchone()
                if started is None or (terminal is not None and terminal[0] > started[0]):
                    continue
                try:
                    payload = json.loads(started[1])
                    workspace = _assert_agent_tmp_path(self, Path(str(payload.get("repo_workspace_path", ""))))
                    process_id = int(payload.get("repo_process_id", 0))
                    os.kill(process_id, 0)
                    live = workspace.is_dir() and process_id > 0
                except (OSError, TypeError, ValueError, RepoSchedulerError):
                    live = False
                if not live:
                    repo_transition_task(plan, repo_task_id=task_id, repo_status="blocked", repo_reason="integration")
                    repaired.append({"repo_task_id": task_id, "repo_action": "stale-integration-to-blocked", "repo_event_id": started[0]})
            structural_digest = _plan_digest(plan)
            for attempt in connection.execute("SELECT * FROM repo_attempts WHERE repo_status = 'running'").fetchall():
                if attempt["repo_plan_digest"] and attempt["repo_plan_digest"] != structural_digest:
                    task = tasks.get(attempt["repo_task_id"])
                    if task and task.get("repo_status") in {"implementing", "checking"}:
                        repo_transition_task(plan, repo_task_id=attempt["repo_task_id"], repo_status="blocked")
                        connection.execute("UPDATE repo_attempts SET repo_status = 'failed', repo_interruption_reason = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", ("plan-revision-mismatch", now, attempt["repo_attempt_id"]))
                        connection.execute("UPDATE repo_leases SET repo_status = 'revoked', repo_expires_at = ? WHERE repo_attempt_id = ? AND repo_status = 'active'", (now, attempt["repo_attempt_id"]))
                        repaired.append({"repo_task_id": attempt["repo_task_id"], "repo_action": "plan-mismatch-to-blocked", "repo_attempt_id": attempt["repo_attempt_id"]})
            worktree_root = _assert_agent_tmp_path(self, self.root / "agent" / "agent_tmp" / "worktrees")
            known_workspaces = {Path(row["repo_workspace_path"]).resolve() for row in connection.execute("SELECT repo_workspace_path FROM repo_attempts").fetchall()}
            if worktree_root.is_dir():
                for workspace in worktree_root.glob("*/*"):
                    try:
                        _assert_agent_tmp_path(self, workspace)
                    except RepoSchedulerError:
                        continue
                    if workspace.is_dir() and workspace.resolve() not in known_workspaces:
                        repaired.append({"repo_workspace_path": str(workspace), "repo_action": "orphan-worktree-detected"})
                for empty in sorted(worktree_root.glob("*"), reverse=True):
                    try:
                        _assert_agent_tmp_path(self, empty)
                    except RepoSchedulerError:
                        continue
                    if empty.is_dir() and not any(empty.iterdir()):
                        _prune_empty_worktree_parents(self, empty / ".placeholder")
            if _json(plan) != original_plan:
                save_repo_plan(self.root, plan)
            if repaired:
                self._event(connection, "reconciled", {"repo_repairs": repaired}, now=now)
        return {"repo_status": "reconciled", "repo_repairs": repaired, "repo_plan_revision": load_repo_plan(self.root).get("repo_plan_revision")}

    def inspect(self) -> dict[str, Any]:
        self.reconcile()
        with self._transaction() as connection:
            agents = [dict(row) for row in connection.execute("SELECT * FROM repo_agents ORDER BY repo_agent_id").fetchall()]
            for row in agents:
                row["repo_capabilities"] = json.loads(row.pop("repo_capabilities_json"))
            leases = [dict(row) for row in connection.execute("SELECT * FROM repo_leases ORDER BY repo_created_at DESC").fetchall()]
            attempts = [dict(row) for row in connection.execute("SELECT * FROM repo_attempts ORDER BY repo_updated_at DESC").fetchall()]
            for row in attempts:
                row["repo_snapshot"] = json.loads(row.pop("repo_snapshot_json"))
                row["repo_baseline_inputs"] = json.loads(row.pop("repo_baseline_inputs_json") or "null")
                row["repo_acceptance_passed"] = bool(row["repo_acceptance_passed"])
            events = [dict(row) for row in connection.execute("SELECT * FROM repo_events ORDER BY repo_event_id DESC LIMIT 100").fetchall()]
            for row in events:
                row["repo_payload"] = json.loads(row.pop("repo_payload_json"))
            proposals = [dict(row) for row in connection.execute("SELECT * FROM repo_proposals ORDER BY repo_created_at DESC").fetchall()]
            for row in proposals:
                row["repo_payload"] = json.loads(row.pop("repo_payload_json"))
            mutations = [dict(row) for row in connection.execute("SELECT * FROM repo_mutations ORDER BY repo_created_at DESC").fetchall()]
            for row in mutations:
                row["repo_payload"] = json.loads(row.pop("repo_payload_json"))
            plan = repo_plan_view(load_repo_plan(self.root))
        return {"repo_scheduler_schema_version": REPO_SCHEDULER_SCHEMA_VERSION, "repo_database_path": str(self.database_path), "repo_defaults": {"repo_heartbeat_seconds": self.heartbeat_seconds, "repo_lease_seconds": self.lease_seconds, "repo_max_failed_attempts": self.max_failed_attempts, "repo_max_attempt_branches_per_task": REPO_MAX_ATTEMPT_BRANCHES_PER_TASK}, "repo_agents": agents, "repo_leases": leases, "repo_attempts": attempts, "repo_events": events, "repo_proposals": proposals, "repo_mutations": mutations, "repo_plan": plan}


__all__ = [
    "REPO_DEFAULT_HEARTBEAT_SECONDS",
    "REPO_DEFAULT_LEASE_SECONDS",
    "REPO_DEFAULT_MAX_FAILED_ATTEMPTS",
    "REPO_SCHEDULER_SCHEMA_VERSION",
    "RepoScheduler",
    "RepoSchedulerError",
    "repo_scheduler_common_dir",
    "repo_scheduler_database_path",
]

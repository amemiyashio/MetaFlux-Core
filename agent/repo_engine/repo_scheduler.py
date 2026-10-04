"""Local multi-agent scheduling runtime for the repository harness.

The plan remains the authority for task lifecycle.  This module stores only
ephemeral coordination facts: agents, leases, attempts, events and proposals.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import time
import uuid
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .repo_locks import repo_scheduler_lock
from .repo_environment import RepoEnvironmentError, resolve_repo_environment, run_repo_in_environment
from .repo_decompose import RepoPlanPatch, apply_repo_plan_patch
from .repo_diagnostics import repo_blocking_findings, repo_findings_from_dicts
from .repo_evidence import RepoCheckResult, aggregate_repo_evidence, repo_evidence_from_dict
from .repo_git_guard import REPO_CONTROL_PATHS, RepoGitGuardError, repo_snapshot
from .repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_sync_coordination_status,
    repo_plan_sync_task_status,
    repo_plan_view,
    save_repo_plan,
)

REPO_SCHEDULER_SCHEMA_VERSION = 3
REPO_DEFAULT_HEARTBEAT_SECONDS = 30
REPO_DEFAULT_LEASE_SECONDS = 120
REPO_DEFAULT_MAX_ATTEMPTS = 3
REPO_AGENT_STATUSES = frozenset({"registered", "idle", "leased", "draining", "offline"})
REPO_LEASE_STATUSES = frozenset({"active", "released", "expired", "revoked"})
REPO_ATTEMPT_STATUSES = frozenset({"running", "interrupted", "completed", "failed", "abandoned"})
REPO_CANDIDATE_STATUSES = frozenset({"pending", "selected", "superseded", "discarded"})


class RepoSchedulerError(RuntimeError):
    """Raised when a scheduling operation cannot be completed."""


def _utc_now() -> float:
    return time.time()


def _iso(timestamp: float | None = None) -> str:
    return datetime.fromtimestamp(timestamp if timestamp is not None else _utc_now(), tz=timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def _slug(value: str) -> str:
    result = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-")
    return result or "task"


def _plan_digest(plan: Mapping[str, Any]) -> str:
    structural = deepcopy(dict(plan))
    structural.pop("repo_plan_revision", None)
    for task in structural.get("repo_tasks", []):
        if isinstance(task, dict):
            task.pop("repo_status", None)
            task.pop("repo_next_action", None)
    return _digest(structural)


def _repo_product_dirty(root: Path) -> list[str]:
    result = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return [result.stderr.strip() or "git status failed"]
    return [
        line for line in result.stdout.splitlines()
        if line and "agent/repo_tmp/" not in line
        and not any(path in line for path in REPO_CONTROL_PATHS)
    ]


def _required_check_ids(values: Iterable[str]) -> set[str]:
    result: set[str] = set()
    for value in values:
        item = str(value)
        if item.startswith("check:"):
            item = item[6:].split(":", 1)[0].split("=", 1)[0]
        result.add(item)
    return result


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
    return repo_scheduler_common_dir(root) / "metaflux-agent-scheduler.sqlite"


class RepoScheduler:
    """Coordinate agents against one repository's canonical plan."""

    def __init__(
        self,
        root: str | Path,
        *,
        heartbeat_seconds: int = REPO_DEFAULT_HEARTBEAT_SECONDS,
        lease_seconds: int = REPO_DEFAULT_LEASE_SECONDS,
        max_attempts: int = REPO_DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        self.root = Path(root).resolve()
        if heartbeat_seconds <= 0 or lease_seconds <= 0 or max_attempts <= 0:
            raise ValueError("scheduler timing and max_attempts must be positive")
        self.heartbeat_seconds = int(heartbeat_seconds)
        self.lease_seconds = int(lease_seconds)
        self.max_attempts = int(max_attempts)
        self.database_path = repo_scheduler_database_path(self.root)
        self.lock_path = self.database_path.with_suffix(".lock")
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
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
                    VALUES ('repo_schema_version', '3');
                """
            )
            version = int(connection.execute("SELECT repo_value FROM repo_scheduler_meta WHERE repo_key = 'repo_schema_version'").fetchone()[0])
            if version in {1, 2}:
                attempt_columns = {row[1] for row in connection.execute("PRAGMA table_info(repo_attempts)").fetchall()}
                if "repo_evidence_digest" not in attempt_columns:
                    connection.execute("ALTER TABLE repo_attempts ADD COLUMN repo_evidence_digest TEXT")
                for name, definition in (
                    ("repo_base_revision", "TEXT"), ("repo_plan_revision", "INTEGER"),
                    ("repo_plan_digest", "TEXT"), ("repo_shell_profile", "TEXT"),
                    ("repo_flake_revision", "TEXT"), ("repo_environment_digest", "TEXT"),
                ):
                    if name not in attempt_columns:
                        connection.execute(f"ALTER TABLE repo_attempts ADD COLUMN {name} {definition}")
                connection.execute("UPDATE repo_scheduler_meta SET repo_value = '3' WHERE repo_key = 'repo_schema_version'")
            elif version == REPO_SCHEDULER_SCHEMA_VERSION:
                attempt_columns = {row[1] for row in connection.execute("PRAGMA table_info(repo_attempts)").fetchall()}
                for name, definition in (
                    ("repo_evidence_digest", "TEXT"), ("repo_base_revision", "TEXT"),
                    ("repo_plan_revision", "INTEGER"), ("repo_plan_digest", "TEXT"),
                    ("repo_shell_profile", "TEXT"), ("repo_flake_revision", "TEXT"),
                    ("repo_environment_digest", "TEXT"),
                ):
                    if name not in attempt_columns:
                        connection.execute(f"ALTER TABLE repo_attempts ADD COLUMN {name} {definition}")
            elif version != REPO_SCHEDULER_SCHEMA_VERSION:
                raise RepoSchedulerError(f"unsupported scheduler schema version: {version}")
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with repo_scheduler_lock(self.lock_path):
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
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

    def register(self, *, repo_agent_id: str, repo_adapter: str, repo_session_id: str, repo_capabilities: Iterable[str]) -> dict[str, Any]:
        if not all(isinstance(value, str) and value.strip() for value in (repo_agent_id, repo_adapter, repo_session_id)):
            raise RepoSchedulerError("repo_agent_id, repo_adapter and repo_session_id are required")
        capabilities = list(dict.fromkeys(str(item).strip() for item in repo_capabilities if str(item).strip()))
        now = _utc_now()
        with self._transaction() as connection:
            self._reap_expired(connection, now)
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
            self._event(connection, "agent-registered", {"repo_adapter": repo_adapter, "repo_capabilities": capabilities}, agent_id=repo_agent_id, now=now)
        return {"repo_agent_id": repo_agent_id, "repo_adapter": repo_adapter, "repo_session_id": repo_session_id, "repo_capabilities": capabilities, "repo_status": "registered"}

    def _reap_expired(self, connection: sqlite3.Connection, now: float) -> list[str]:
        rows = connection.execute(
            "SELECT * FROM repo_leases WHERE repo_status = 'active' AND repo_expires_at <= ?", (now,)
        ).fetchall()
        expired: list[str] = []
        for lease in rows:
            attempt_count = int(connection.execute(
                "SELECT COUNT(*) FROM repo_attempts WHERE repo_task_id = ?", (lease["repo_task_id"],)
            ).fetchone()[0])
            target = "blocked" if attempt_count >= self.max_attempts else "ready"
            plan = load_repo_plan(self.root)
            repo_plan_sync_task_status(plan, repo_task_id=lease["repo_task_id"], repo_status=target)
            self._aggregate_parent(plan, lease["repo_task_id"])
            save_repo_plan(self.root, plan)
            connection.execute("UPDATE repo_leases SET repo_status = 'expired' WHERE repo_lease_id = ?", (lease["repo_lease_id"],))
            connection.execute("UPDATE repo_attempts SET repo_status = 'interrupted', repo_interruption_reason = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", ("lease-expired", now, lease["repo_attempt_id"]))
            connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_updated_at = ? WHERE repo_agent_id = ?", (now, lease["repo_agent_id"]))
            self._event(connection, "lease-expired", {"repo_lease_id": lease["repo_lease_id"], "repo_next_status": target}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=lease["repo_agent_id"], now=now)
            if target == "ready":
                self._event(connection, "task-ready", {"repo_reason": "lease-expired"}, task_id=lease["repo_task_id"], now=now)
            expired.append(lease["repo_lease_id"])
        return expired

    def heartbeat(self, *, repo_agent_id: str, repo_lease_id: str | None = None, repo_snapshot: Mapping[str, Any] | None = None, repo_now: float | None = None) -> dict[str, Any]:
        now = _utc_now() if repo_now is None else float(repo_now)
        with self._transaction() as connection:
            self._reap_expired(connection, now)
            self._registered(connection, repo_agent_id)
            if repo_lease_id is None:
                connection.execute("UPDATE repo_agents SET repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
                return {"repo_agent_id": repo_agent_id, "repo_status": "alive", "repo_last_seen": _iso(now)}
            lease = connection.execute("SELECT * FROM repo_leases WHERE repo_lease_id = ? AND repo_agent_id = ?", (repo_lease_id, repo_agent_id)).fetchone()
            if lease is None or lease["repo_status"] != "active":
                raise RepoSchedulerError(f"active lease not found: {repo_lease_id}")
            expires = now + self.lease_seconds
            connection.execute("UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?", (now, expires, repo_lease_id))
            if repo_snapshot is not None:
                connection.execute("UPDATE repo_attempts SET repo_snapshot_json = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", (_json(repo_snapshot), now, lease["repo_attempt_id"]))
            connection.execute("UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            self._event(connection, "heartbeat", {"repo_lease_id": repo_lease_id, "repo_expires_at": _iso(expires), "repo_snapshot": dict(repo_snapshot or {})}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
            return {"repo_lease_id": repo_lease_id, "repo_attempt_id": lease["repo_attempt_id"], "repo_expires_at": _iso(expires), "repo_status": "active"}

    def _worktree_path(self, task_id: str, attempt_id: str) -> Path:
        return self.root.parent / f"{self.root.name}.repo-agent-worktrees" / _slug(task_id) / attempt_id

    def _create_worktree(self, task_id: str, attempt_id: str, *, base_revision: str = "HEAD") -> tuple[Path, str]:
        path = self._worktree_path(task_id, attempt_id)
        branch = f"agent/{_slug(task_id)}/{attempt_id}"
        path.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(["git", "worktree", "add", "-b", branch, str(path), base_revision], cwd=self.root, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RepoSchedulerError(f"could not create scheduler worktree: {result.stderr.strip() or result.stdout.strip()}")
        return path, branch

    def _write_context(self, workspace: Path, values: Mapping[str, Any]) -> None:
        context = workspace / "agent" / "repo_tmp" / "harness" / "repo-scheduler.json"
        context.parent.mkdir(parents=True, exist_ok=True)
        context.write_text(json.dumps(dict(values), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @staticmethod
    def _verified_evidence(workspace: Path, expected_digest: str, required_checks: Iterable[str]) -> int:
        evidence_path = workspace / "agent" / "repo_tmp" / "harness" / "repo-evidence.json"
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
        passed_checks = {item.repo_id for item in evidence.repo_results if item.repo_status == "passed"}
        if not _required_check_ids(required_checks) <= passed_checks:
            raise RepoSchedulerError("candidate acceptance checks are missing from passing evidence")
        findings_path = workspace / "agent" / "repo_tmp" / "harness" / "repo-findings.json"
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

    @staticmethod
    def _aggregate_parent(plan: dict[str, Any], task_id: str) -> None:
        """Project child execution progress onto its coordination parent."""

        tasks = {task["repo_id"]: task for task in repo_plan_view(plan)["repo_tasks"]}
        child = tasks.get(task_id)
        if not child or child.get("repo_task_kind") != "execution":
            return
        parent_id = child.get("repo_parent_task_id")
        if not parent_id or parent_id not in tasks:
            return
        children = [task for task in tasks.values() if task.get("repo_parent_task_id") == parent_id]
        statuses = {task.get("repo_status") for task in children}
        required_children = [task for task in children if not task.get("repo_candidate_group_id")]
        if any(task.get("repo_status") == "blocked" for task in required_children):
            target = "blocked"
        elif children and all(status in {"delivered", "blocked"} for status in statuses):
            target = "checking" if "delivered" in statuses else "blocked"
        elif statuses & {"implementing", "checking", "delivered"}:
            target = "implementing"
        elif statuses & {"ready"}:
            target = "ready"
        else:
            return
        repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status=target)

    def claim(self, *, repo_agent_id: str, repo_task_id: str | None = None, repo_now: float | None = None) -> dict[str, Any]:
        now = _utc_now() if repo_now is None else float(repo_now)
        with self._transaction() as connection:
            agent = self._registered(connection, repo_agent_id)
            self._reap_expired(connection, now)
            active_for_agent = connection.execute(
                "SELECT repo_lease_id FROM repo_leases WHERE repo_agent_id = ? AND repo_status = 'active'",
                (repo_agent_id,),
            ).fetchone()
            if active_for_agent is not None:
                raise RepoSchedulerError(f"agent already owns an active lease: {active_for_agent['repo_lease_id']}")
            plan = load_repo_plan(self.root)
            dirty = _repo_product_dirty(self.root)
            if dirty:
                raise RepoSchedulerError("main repository has uncommitted product changes: " + ", ".join(dirty[:8]))
            view = repo_plan_view(plan)
            tasks = {task["repo_id"]: task for task in view["repo_tasks"]}
            ready_ids = set(view["repo_ready_tasks"])
            candidates = [
                task for task in view["repo_tasks"]
                if task.get("repo_task_kind") == "execution"
                and task.get("repo_status") == "ready"
                and task.get("repo_id") in ready_ids
            ]
            if repo_task_id is not None:
                candidates = [task for task in candidates if task["repo_id"] == repo_task_id]
            capabilities = set(json.loads(agent["repo_capabilities_json"]))
            candidates = [task for task in candidates if set(task.get("repo_required_capabilities", [])) <= capabilities]
            candidates = [task for task in candidates if connection.execute("SELECT 1 FROM repo_leases WHERE repo_task_id = ? AND repo_status = 'active'", (task["repo_id"],)).fetchone() is None]
            if not candidates:
                raise RepoSchedulerError("no ready task matches the agent capabilities")
            def waiting_since(task: Mapping[str, Any]) -> float:
                row = connection.execute(
                    "SELECT MIN(repo_created_at) FROM repo_events WHERE repo_event_type = 'task-ready' AND repo_task_id = ?",
                    (task["repo_id"],),
                ).fetchone()
                return float(row[0]) if row and row[0] is not None else 0.0

            candidates.sort(key=lambda task: (-int(task.get("repo_priority", 0)), waiting_since(task), task["repo_id"]))
            task = candidates[0]
            environment = None
            if (self.root / "flake.nix").is_file():
                try:
                    environment = resolve_repo_environment(self.root, task)
                except RepoEnvironmentError as error:
                    raise RepoSchedulerError(str(error)) from error
            base_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()
            plan_digest = _plan_digest(plan)
            attempt_plan_revision = int(plan.get("repo_plan_revision", 1))
            attempt_count = int(connection.execute("SELECT COUNT(*) FROM repo_attempts WHERE repo_task_id = ?", (task["repo_id"],)).fetchone()[0])
            if attempt_count >= self.max_attempts:
                repo_plan_sync_task_status(plan, repo_task_id=task["repo_id"], repo_status="blocked")
                self._aggregate_parent(plan, task["repo_id"])
                save_repo_plan(self.root, plan)
                self._event(connection, "attempt-limit", {"repo_max_attempts": self.max_attempts}, task_id=task["repo_id"], agent_id=repo_agent_id, now=now)
                return {"repo_task_id": task["repo_id"], "repo_status": "blocked", "repo_next_action": "resolve-blockers"}
            prior = connection.execute("SELECT * FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'interrupted' ORDER BY repo_updated_at DESC LIMIT 1", (task["repo_id"],)).fetchone()
            if prior is not None:
                if prior["repo_shell_profile"] and prior["repo_flake_revision"] and prior["repo_environment_digest"]:
                    from .repo_environment import RepoEnvironmentSpec
                    environment = RepoEnvironmentSpec(prior["repo_shell_profile"], prior["repo_flake_revision"], prior["repo_environment_digest"])
                else:
                    environment = None
                base_revision = prior["repo_base_revision"] or base_revision
                plan_digest = prior["repo_plan_digest"] or plan_digest
                attempt_plan_revision = int(prior["repo_plan_revision"] or attempt_plan_revision)
            attempt_id = _new_id("attempt")
            created_workspace = False
            if prior is None:
                workspace, branch = self._create_worktree(task["repo_id"], attempt_id, base_revision=base_revision)
                created_workspace = True
            else:
                workspace, branch = Path(prior["repo_workspace_path"]), prior["repo_branch"]
                if not workspace.exists():
                    workspace, branch = self._create_worktree(task["repo_id"], attempt_id, base_revision=base_revision)
                    created_workspace = True
            lease_id = _new_id("lease")
            expires = now + self.lease_seconds
            original_plan = deepcopy(plan)
            plan_saved = False
            try:
                environment_values = environment.to_dict() if environment is not None else {"repo_shell_profile": None, "repo_flake_revision": None, "repo_environment_digest": None}
                self._write_context(workspace, {"repo_scheduler_root": str(self.root), "repo_agent_id": repo_agent_id, "repo_lease_id": lease_id, "repo_attempt_id": attempt_id, "repo_task_id": task["repo_id"], **environment_values, "repo_base_revision": base_revision, "repo_plan_revision": attempt_plan_revision, "repo_plan_digest": plan_digest})
                connection.execute("INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, repo_branch, repo_commit, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, repo_started_at, repo_updated_at, repo_base_revision, repo_plan_revision, repo_plan_digest, repo_shell_profile, repo_flake_revision, repo_environment_digest) VALUES (?, ?, ?, ?, ?, NULL, ?, 'running', 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)", (attempt_id, task["repo_id"], repo_agent_id, str(workspace), branch, _json({}), attempt_count + 1, now, now, base_revision, attempt_plan_revision, plan_digest, environment_values["repo_shell_profile"], environment_values["repo_flake_revision"], environment_values["repo_environment_digest"]))
                connection.execute("INSERT INTO repo_leases (repo_lease_id, repo_task_id, repo_attempt_id, repo_agent_id, repo_status, repo_created_at, repo_heartbeat_at, repo_expires_at) VALUES (?, ?, ?, ?, 'active', ?, ?, ?)", (lease_id, task["repo_id"], attempt_id, repo_agent_id, now, now, expires))
                connection.execute("UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
                self._event(connection, "claim", {"repo_lease_id": lease_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_attempt_number": attempt_count + 1}, task_id=task["repo_id"], attempt_id=attempt_id, agent_id=repo_agent_id, now=now)
                repo_plan_sync_task_status(plan, repo_task_id=task["repo_id"], repo_status="implementing")
                self._aggregate_parent(plan, task["repo_id"])
                plan_saved = True
                save_repo_plan(self.root, plan)
            except BaseException:
                if plan_saved:
                    save_repo_plan(self.root, original_plan)
                if created_workspace:
                    subprocess.run(["git", "worktree", "remove", "--force", str(workspace)], cwd=self.root, capture_output=True, check=False)
                raise
            return {"repo_task": task, "repo_task_id": task["repo_id"], "repo_agent_id": repo_agent_id, "repo_lease_id": lease_id, "repo_attempt_id": attempt_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_expires_at": _iso(expires), "repo_attempt_number": attempt_count + 1, **environment_values, "repo_base_revision": base_revision, "repo_plan_revision": attempt_plan_revision, "repo_plan_digest": plan_digest}

    def _lease(self, connection: sqlite3.Connection, agent_id: str, lease_id: str, *, now: float | None = None) -> sqlite3.Row:
        lease = connection.execute("SELECT * FROM repo_leases WHERE repo_lease_id = ? AND repo_agent_id = ?", (lease_id, agent_id)).fetchone()
        if lease is None or lease["repo_status"] != "active":
            raise RepoSchedulerError(f"active lease not found: {lease_id}")
        if lease["repo_expires_at"] <= (_utc_now() if now is None else now):
            raise RepoSchedulerError(f"lease has expired: {lease_id}")
        return lease

    def progress(self, *, repo_agent_id: str, repo_lease_id: str, repo_snapshot: Mapping[str, Any] | None = None, repo_phase: str | None = None, repo_next_action: str | None = None, repo_commit: str | None = None, repo_acceptance_passed: bool | None = None, repo_evidence_digest: str | None = None, repo_evidence_completeness: int = 0, repo_blocking_findings: int = 0) -> dict[str, Any]:
        now = _utc_now()
        snapshot = dict(repo_snapshot or {})
        if repo_phase is not None:
            snapshot["repo_phase"] = repo_phase
        if repo_next_action is not None:
            snapshot["repo_next_action"] = repo_next_action
        if repo_evidence_completeness < 0 or repo_blocking_findings < 0:
            raise RepoSchedulerError("evidence completeness and blocking findings must be non-negative")
        with self._transaction() as connection:
            lease = self._lease(connection, repo_agent_id, repo_lease_id, now=now)
            attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
            actual_commit = None
            try:
                actual_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=attempt["repo_workspace_path"], capture_output=True, text=True, check=True).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                actual_commit = None
            if repo_acceptance_passed or (repo_acceptance_passed is None and attempt["repo_acceptance_passed"]):
                task = next(task for task in repo_plan_view(load_repo_plan(self.root))["repo_tasks"] if task["repo_id"] == lease["repo_task_id"])
                verified_count = self._verified_evidence(
                    Path(attempt["repo_workspace_path"]),
                    repo_evidence_digest or attempt["repo_evidence_digest"] or "",
                    task.get("repo_acceptance", []),
                )
                evidence_path = Path(attempt["repo_workspace_path"]) / "agent" / "repo_tmp" / "harness" / "repo-evidence.json"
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
            expires = now + self.lease_seconds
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
            self._event(connection, "progress", {"repo_snapshot": snapshot, "repo_commit": repo_commit, "repo_acceptance_passed": repo_acceptance_passed, "repo_evidence_digest": repo_evidence_digest, "repo_evidence_completeness": repo_evidence_completeness, "repo_blocking_findings": repo_blocking_findings}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
            return {"repo_lease_id": repo_lease_id, "repo_attempt_id": lease["repo_attempt_id"], "repo_expires_at": _iso(expires), "repo_snapshot": snapshot, "repo_status": "active"}

    def handoff(self, *, repo_agent_id: str, repo_lease_id: str, repo_reason: str) -> dict[str, Any]:
        now = _utc_now()
        with self._transaction() as connection:
            lease = self._lease(connection, repo_agent_id, repo_lease_id)
            attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
            count = int(connection.execute("SELECT COUNT(*) FROM repo_attempts WHERE repo_task_id = ?", (lease["repo_task_id"],)).fetchone()[0])
            connection.execute("UPDATE repo_leases SET repo_status = 'released', repo_expires_at = ? WHERE repo_lease_id = ?", (now, repo_lease_id))
            connection.execute("UPDATE repo_attempts SET repo_status = 'interrupted', repo_interruption_reason = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", (repo_reason, now, lease["repo_attempt_id"]))
            connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            plan = load_repo_plan(self.root)
            target = "blocked" if count >= self.max_attempts else "ready"
            repo_plan_sync_task_status(plan, repo_task_id=lease["repo_task_id"], repo_status=target)
            self._aggregate_parent(plan, lease["repo_task_id"])
            save_repo_plan(self.root, plan)
            self._event(connection, "handoff", {"repo_lease_id": repo_lease_id, "repo_reason": repo_reason, "repo_next_status": target, "repo_workspace_path": attempt["repo_workspace_path"]}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
            if target == "ready":
                self._event(connection, "task-ready", {"repo_reason": "handoff"}, task_id=lease["repo_task_id"], now=now)
            return {"repo_task_id": lease["repo_task_id"], "repo_attempt_id": lease["repo_attempt_id"], "repo_workspace_path": attempt["repo_workspace_path"], "repo_status": target, "repo_next_action": "claim" if target == "ready" else "resolve-blockers"}

    def release(self, *, repo_agent_id: str, repo_lease_id: str, repo_outcome: str = "completed") -> dict[str, Any]:
        if repo_outcome in {"handoff", "failed", "interrupted"}:
            return self.handoff(repo_agent_id=repo_agent_id, repo_lease_id=repo_lease_id, repo_reason=repo_outcome)
        now = _utc_now()
        with self._transaction() as connection:
            lease = self._lease(connection, repo_agent_id, repo_lease_id)
            plan = load_repo_plan(self.root)
            task = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == lease["repo_task_id"])
            if repo_outcome == "completed" and task["repo_status"] != "delivered":
                raise RepoSchedulerError("completed release requires delivered task status")
            if repo_outcome == "completed":
                attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
                self._verified_evidence(Path(attempt["repo_workspace_path"]), attempt["repo_evidence_digest"] or "", task.get("repo_acceptance", []))
                evidence_path = Path(attempt["repo_workspace_path"]) / "agent" / "repo_tmp" / "harness" / "repo-evidence.json"
                evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
                for field in ("repo_shell_profile", "repo_flake_revision", "repo_environment_digest"):
                    if attempt[field] and getattr(evidence, field) != attempt[field]:
                        raise RepoSchedulerError(f"scheduler evidence {field} does not match the attempt")
            if repo_outcome == "abandoned":
                repo_plan_sync_task_status(plan, repo_task_id=lease["repo_task_id"], repo_status="blocked")
                self._aggregate_parent(plan, lease["repo_task_id"])
                save_repo_plan(self.root, plan)
            attempt_status = "completed" if repo_outcome == "completed" else "abandoned"
            connection.execute("UPDATE repo_leases SET repo_status = 'released', repo_expires_at = ? WHERE repo_lease_id = ?", (now, repo_lease_id))
            connection.execute("UPDATE repo_attempts SET repo_status = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", (attempt_status, now, lease["repo_attempt_id"]))
            connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            self._event(connection, "release", {"repo_lease_id": repo_lease_id, "repo_outcome": repo_outcome}, task_id=lease["repo_task_id"], attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
            return {"repo_lease_id": repo_lease_id, "repo_attempt_id": lease["repo_attempt_id"], "repo_status": attempt_status}

    def sync_lifecycle(self, *, repo_agent_id: str, repo_lease_id: str, repo_task_id: str, repo_status: str, repo_commit: str | None = None) -> dict[str, Any]:
        now = _utc_now()
        with self._transaction() as connection:
            lease = self._lease(connection, repo_agent_id, repo_lease_id)
            if lease["repo_task_id"] != repo_task_id:
                raise RepoSchedulerError("lease task does not match lifecycle task")
            plan = load_repo_plan(self.root)
            attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (lease["repo_attempt_id"],)).fetchone()
            if repo_status == "delivered":
                task = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == repo_task_id)
                digest = attempt["repo_evidence_digest"] if attempt is not None else None
                self._verified_evidence(Path(attempt["repo_workspace_path"]), digest or "", task.get("repo_acceptance", []))
            repo_plan_sync_task_status(plan, repo_task_id=repo_task_id, repo_status=repo_status)
            self._aggregate_parent(plan, repo_task_id)
            save_repo_plan(self.root, plan)
            connection.execute("UPDATE repo_attempts SET repo_commit = COALESCE(?, repo_commit), repo_updated_at = ?, repo_status = ? WHERE repo_attempt_id = ?", (repo_commit, now, "completed" if repo_status == "delivered" else "running", lease["repo_attempt_id"]))
            if repo_status == "delivered":
                connection.execute("UPDATE repo_leases SET repo_status = 'released', repo_expires_at = ? WHERE repo_lease_id = ?", (now, repo_lease_id))
                connection.execute("UPDATE repo_agents SET repo_status = 'idle', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            else:
                connection.execute("UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?", (now, now + self.lease_seconds, repo_lease_id))
            self._event(connection, "lifecycle", {"repo_status": repo_status, "repo_commit": repo_commit}, task_id=repo_task_id, attempt_id=lease["repo_attempt_id"], agent_id=repo_agent_id, now=now)
            return {"repo_task_id": repo_task_id, "repo_status": repo_status, "repo_lease_id": repo_lease_id}

    def propose(self, *, repo_parent_task_id: str, repo_candidate_group_id: str | None, repo_title: str, repo_description: str, repo_depends_on: list[str] | None = None, repo_priority: int = 0, repo_required_capabilities: list[str] | None = None, repo_acceptance: list[str] | None = None, repo_scope: list[str] | None = None, repo_owner: str = "project", repo_risk: str = "component", repo_shell_profile: str | None = None, repo_task_id: str | None = None, repo_agent_id: str | None = None) -> dict[str, Any]:
        with self._transaction() as connection:
            if repo_agent_id:
                self._registered(connection, repo_agent_id)
            plan = load_repo_plan(self.root)
            view = repo_plan_view(plan)
            parent = next((task for task in view["repo_tasks"] if task["repo_id"] == repo_parent_task_id), None)
            if parent is None or parent.get("repo_task_kind") != "coordination":
                raise RepoSchedulerError("proposal parent must be an existing coordination task")
            if parent.get("repo_status") in {"blocked", "delivered"}:
                raise RepoSchedulerError("proposal parent is not open for expansion")
            duplicate = next((task for task in view["repo_tasks"] if task.get("repo_parent_task_id") == repo_parent_task_id and task.get("repo_candidate_group_id") == repo_candidate_group_id and task.get("repo_title") == repo_title and task.get("repo_description") == repo_description), None)
            if duplicate is not None:
                raise RepoSchedulerError(f"duplicate candidate path: {duplicate['repo_id']}")
            task_id = repo_task_id or _new_id(f"task-{_slug(repo_candidate_group_id or repo_parent_task_id)}")
            repo_plan_add_task(plan, repo_task_id=task_id, repo_title=repo_title, repo_description=repo_description, repo_depends_on=list(repo_depends_on or []), repo_task_kind="execution", repo_parent_task_id=repo_parent_task_id, repo_candidate_group_id=repo_candidate_group_id, repo_priority=repo_priority, repo_required_capabilities=list(repo_required_capabilities or []), repo_acceptance=list(repo_acceptance or []), repo_scope=list(repo_scope or []), repo_owner=repo_owner, repo_risk=repo_risk, repo_shell_profile=repo_shell_profile)
            save_repo_plan(self.root, plan)
            proposal_id = _new_id("proposal")
            now = _utc_now()
            payload = {"repo_title": repo_title, "repo_description": repo_description, "repo_depends_on": list(repo_depends_on or []), "repo_priority": repo_priority, "repo_required_capabilities": list(repo_required_capabilities or []), "repo_acceptance": list(repo_acceptance or [])}
            connection.execute("INSERT INTO repo_proposals (repo_proposal_id, repo_parent_task_id, repo_candidate_group_id, repo_task_id, repo_status, repo_payload_json, repo_created_at, repo_updated_at) VALUES (?, ?, ?, ?, 'accepted', ?, ?, ?)", (proposal_id, repo_parent_task_id, repo_candidate_group_id, task_id, _json(payload), now, now))
            self._event(connection, "proposal-accepted", {"repo_proposal_id": proposal_id, "repo_payload": payload}, task_id=task_id, agent_id=repo_agent_id, now=now)
            self._event(connection, "task-ready", {"repo_reason": "proposal"}, task_id=task_id, agent_id=repo_agent_id, now=now)
            return {"repo_proposal_id": proposal_id, "repo_task_id": task_id, "repo_status": "accepted", "repo_task": next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == task_id)}

    def replan(self, patch: RepoPlanPatch) -> dict[str, Any]:
        """Apply a project-level graph mutation with scheduler reconciliation."""
        with self._transaction() as connection:
            active = connection.execute("SELECT repo_task_id FROM repo_leases WHERE repo_status = 'active'").fetchall()
            active_ids = {row[0] for row in active}
            if active_ids & set(patch.repo_remove_task_ids):
                raise RepoSchedulerError("cannot remove a task with an active lease")
            for task_id in patch.repo_remove_task_ids:
                historical = connection.execute("SELECT 1 FROM repo_attempts WHERE repo_task_id = ? LIMIT 1", (task_id,)).fetchone()
                if historical is not None:
                    raise RepoSchedulerError(f"cannot remove task with scheduler history: {task_id}")
            for item in (*patch.repo_update_tasks, *patch.repo_add_tasks):
                task_id = item.get("repo_id")
                if task_id in active_ids and any(key in item for key in ("repo_depends_on", "repo_acceptance", "repo_shell_profile", "repo_task_kind", "repo_parent_task_id")):
                    raise RepoSchedulerError(f"cannot structurally edit active task: {task_id}")
            plan = load_repo_plan(self.root)
            old_revision = int(plan.get("repo_plan_revision", 1))
            affected = {
                item.get("repo_id") for item in patch.repo_update_tasks
                if any(key in item for key in ("repo_depends_on", "repo_acceptance", "repo_shell_profile", "repo_scope", "repo_outcome"))
            }
            mutation_id = _new_id("mutation")
            now = _utc_now()
            connection.execute("INSERT INTO repo_mutations (repo_mutation_id, repo_kind, repo_plan_revision_before, repo_status, repo_payload_json, repo_created_at) VALUES (?, 'replan', ?, 'started', ?, ?)", (mutation_id, old_revision, _json(patch.to_dict()), now))
            try:
                apply_repo_plan_patch(plan, patch)
            except RepoPlanError as error:
                parent = next((item for item in repo_plan_view(plan)["repo_tasks"] if item["repo_id"] == patch.repo_parent_task_id), None)
                if parent is not None and parent.get("repo_task_kind") == "coordination" and parent.get("repo_status") == "ready":
                    repo_plan_sync_coordination_status(plan, repo_task_id=patch.repo_parent_task_id, repo_status="blocked")
                    for plan_task in plan.get("repo_tasks", []):
                        if plan_task.get("repo_id") == patch.repo_parent_task_id:
                            plan_task["repo_decomposition_error"] = str(error)
                            break
                    save_repo_plan(self.root, plan)
                    connection.execute("UPDATE repo_mutations SET repo_status = 'failed', repo_plan_revision_after = ?, repo_completed_at = ? WHERE repo_mutation_id = ?", (plan.get("repo_plan_revision"), _utc_now(), mutation_id))
                    self._event(connection, "replan-blocked", {"repo_reason": str(error)}, task_id=patch.repo_parent_task_id)
                    return {"repo_status": "blocked", "repo_next_action": "replan", "repo_plan_revision": plan.get("repo_plan_revision"), "repo_plan": repo_plan_view(plan), "repo_blocker": str(error)}
                raise
            save_repo_plan(self.root, plan)
            for task_id in affected:
                if not task_id:
                    continue
                connection.execute("UPDATE repo_attempts SET repo_evidence_digest = NULL, repo_acceptance_passed = 0, repo_candidate_status = CASE WHEN repo_candidate_status = 'selected' THEN 'discarded' ELSE repo_candidate_status END WHERE repo_task_id = ?", (task_id,))
                self._event(connection, "evidence-invalidated", {"repo_reason": "replan", "repo_plan_revision": plan.get("repo_plan_revision")}, task_id=str(task_id))
            connection.execute("UPDATE repo_mutations SET repo_plan_revision_after = ?, repo_status = 'completed', repo_completed_at = ? WHERE repo_mutation_id = ?", (plan.get("repo_plan_revision"), _utc_now(), mutation_id))
            self._event(connection, "replan", {"repo_reason": patch.repo_reason, "repo_old_revision": old_revision, "repo_new_revision": plan.get("repo_plan_revision")})
            return {"repo_status": "replanned", "repo_plan_revision": plan.get("repo_plan_revision"), "repo_plan": repo_plan_view(plan)}

    def accept(self, *, repo_candidate_group_id: str, repo_winner_task_id: str | None = None) -> dict[str, Any]:
        with self._transaction() as connection:
            plan = load_repo_plan(self.root)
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
                    self._verified_evidence(Path(attempt["repo_workspace_path"]), attempt["repo_evidence_digest"], task.get("repo_acceptance", []))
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
                self._event(connection, "candidate-selected" if status == "selected" else "candidate-superseded", {"repo_candidate_group_id": repo_candidate_group_id, "repo_winner_task_id": winner["repo_id"]}, task_id=task["repo_id"], attempt_id=attempt["repo_attempt_id"], now=now)
            parent_id = winner.get("repo_parent_task_id")
            if parent_id:
                repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status="checking")
                save_repo_plan(self.root, plan)
            return {"repo_candidate_group_id": repo_candidate_group_id, "repo_winner_task_id": winner["repo_id"], "repo_winner_attempt_id": winner_attempt["repo_attempt_id"], "repo_status": "selected", "repo_integration_required": True}

    def settle(
        self,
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
        selected = self.accept(repo_candidate_group_id=repo_candidate_group_id, repo_winner_task_id=repo_winner_task_id)
        winner_attempt_id = selected["repo_winner_attempt_id"]
        with self._transaction() as connection:
            attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (winner_attempt_id,)).fetchone()
            if attempt is None:
                raise RepoSchedulerError("selected attempt disappeared before integration")
            plan = load_repo_plan(self.root)
            winner_task = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == selected["repo_winner_task_id"])
            parent_id = winner_task.get("repo_parent_task_id")
            if not parent_id:
                return {**selected, "repo_status": "delivered", "repo_integration_required": False}
            parent = next(task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == parent_id)
            if parent.get("repo_acceptance") and not list(repo_checks):
                raise RepoSchedulerError("parent integration requires explicit acceptance checks")
            integration_id = _new_id(f"integration-{_slug(parent_id)}")
            integration_path = self.root.parent / f"{self.root.name}.repo-integrations" / _slug(parent_id) / integration_id
            integration_path.parent.mkdir(parents=True, exist_ok=True)
            branch = f"agent/integration/{_slug(parent_id)}/{integration_id}"
            created = False
            try:
                base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()
                result = subprocess.run(["git", "worktree", "add", "-b", branch, str(integration_path), base], cwd=self.root, capture_output=True, text=True, check=False)
                if result.returncode != 0:
                    raise RepoSchedulerError(result.stderr.strip() or "could not create integration worktree")
                created = True
                merge = subprocess.run(["git", "merge", "--no-ff", "--no-edit", attempt["repo_branch"]], cwd=integration_path, capture_output=True, text=True, check=False)
                if merge.returncode != 0:
                    subprocess.run(["git", "merge", "--abort"], cwd=integration_path, capture_output=True, check=False)
                    raise RepoSchedulerError("candidate integration conflict: " + (merge.stderr.strip() or merge.stdout.strip()))
                environment = resolve_repo_environment(self.root, parent) if (self.root / "flake.nix").is_file() else None
                check_results: list[dict[str, Any]] = []
                evidence_results: list[RepoCheckResult] = []
                acceptance_ids = sorted(_required_check_ids(parent.get("repo_acceptance", [])))
                for command in repo_checks:
                    checked = run_repo_in_environment(integration_path, environment, command) if environment is not None else subprocess.run(list(command), cwd=integration_path, capture_output=True, text=True, check=False)
                    check_results.append({"repo_command": list(command), "repo_returncode": checked.returncode, "repo_stdout": checked.stdout, "repo_stderr": checked.stderr})
                    result_id = acceptance_ids[len(evidence_results)] if len(evidence_results) < len(acceptance_ids) else f"integration-check-{len(evidence_results) + 1}"
                    evidence_results.append(RepoCheckResult(result_id, tuple(command), "passed" if checked.returncode == 0 else "failed", checked.returncode, checked.stdout, checked.stderr))
                    if checked.returncode != 0:
                        raise RepoSchedulerError("parent integration check failed: " + " ".join(command))
                integration_snapshot = repo_snapshot(integration_path)
                integration_evidence = aggregate_repo_evidence(
                    evidence_results,
                    repo_base_revision=str(attempt["repo_base_revision"] or base),
                    repo_head_revision=str(integration_snapshot["repo_head_revision"]),
                    repo_content_digest=str(integration_snapshot["repo_content_digest"]),
                    repo_shell_profile=environment.repo_shell_profile if environment else None,
                    repo_flake_revision=environment.repo_flake_revision if environment else None,
                    repo_environment_digest=environment.repo_environment_digest if environment else None,
                    repo_metadata={"repo_parent_task_id": parent_id, "repo_candidate_group_id": repo_candidate_group_id},
                    cwd=integration_path,
                )
                integration_evidence_path = self.root / "agent" / "repo_tmp" / "harness" / f"repo-integration-{parent_id}.json"
                integration_evidence_path.parent.mkdir(parents=True, exist_ok=True)
                integration_evidence_path.write_text(json.dumps(integration_evidence.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
                repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status="delivered")
                save_repo_plan(self.root, plan)
                self._event(connection, "parent-integrated", {"repo_candidate_group_id": repo_candidate_group_id, "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_checks": check_results, "repo_evidence_digest": integration_evidence.repo_digest}, task_id=parent_id, attempt_id=winner_attempt_id)
                return {**selected, "repo_status": "delivered", "repo_parent_task_id": parent_id, "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_integration_checks": check_results, "repo_integration_evidence_digest": integration_evidence.repo_digest, "repo_integration_evidence_path": str(integration_evidence_path)}
            except BaseException as error:
                try:
                    repo_plan_sync_coordination_status(plan, repo_task_id=parent_id, repo_status="blocked")
                    save_repo_plan(self.root, plan)
                except Exception:
                    pass
                self._event(connection, "parent-integration-blocked", {"repo_error": str(error), "repo_integration_path": str(integration_path)}, task_id=parent_id, attempt_id=winner_attempt_id)
                if created:
                    # Keep the integration worktree for diagnosis; the candidate
                    # worktree is also retained by design.
                    pass
                raise

    def integrate_parent(self, *, repo_parent_task_id: str, repo_checks: Iterable[Sequence[str]] = ()) -> dict[str, Any]:
        """Integrate a coordination node whose children are ordinary leaves."""
        repo_checks = tuple(repo_checks)
        with self._transaction() as connection:
            plan = load_repo_plan(self.root)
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
            integration_path = self.root.parent / f"{self.root.name}.repo-integrations" / _slug(repo_parent_task_id) / integration_id
            integration_path.parent.mkdir(parents=True, exist_ok=True)
            branch = f"agent/integration/{_slug(repo_parent_task_id)}/{integration_id}"
            created = False
            base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()
            try:
                result = subprocess.run(["git", "worktree", "add", "-b", branch, str(integration_path), base], cwd=self.root, capture_output=True, text=True, check=False)
                if result.returncode != 0:
                    raise RepoSchedulerError(result.stderr.strip() or "could not create integration worktree")
                created = True
                for attempt in child_attempts:
                    merge = subprocess.run(["git", "merge", "--no-ff", "--no-edit", attempt["repo_branch"]], cwd=integration_path, capture_output=True, text=True, check=False)
                    if merge.returncode != 0:
                        subprocess.run(["git", "merge", "--abort"], cwd=integration_path, capture_output=True, check=False)
                        raise RepoSchedulerError("child integration conflict: " + (merge.stderr.strip() or merge.stdout.strip()))
                environment = resolve_repo_environment(self.root, parent) if (self.root / "flake.nix").is_file() else None
                checks: list[dict[str, Any]] = []
                evidence_results: list[RepoCheckResult] = []
                acceptance_ids = sorted(_required_check_ids(parent.get("repo_acceptance", [])))
                for command in repo_checks:
                    if environment is None:
                        result = subprocess.run(list(command), cwd=integration_path, capture_output=True, text=True, check=False)
                    else:
                        result = run_repo_in_environment(integration_path, environment, command)
                    checks.append({"repo_command": list(command), "repo_returncode": result.returncode, "repo_stdout": result.stdout, "repo_stderr": result.stderr})
                    result_id = acceptance_ids[len(evidence_results)] if len(evidence_results) < len(acceptance_ids) else f"integration-check-{len(evidence_results) + 1}"
                    evidence_results.append(RepoCheckResult(result_id, tuple(command), "passed" if result.returncode == 0 else "failed", result.returncode, result.stdout, result.stderr))
                    if result.returncode != 0:
                        raise RepoSchedulerError("parent integration check failed: " + " ".join(command))
                integration_snapshot = repo_snapshot(integration_path)
                integration_evidence = aggregate_repo_evidence(
                    evidence_results,
                    repo_base_revision=base,
                    repo_head_revision=str(integration_snapshot.get("repo_head_revision")),
                    repo_content_digest=str(integration_snapshot.get("repo_content_digest")),
                    repo_shell_profile=environment.repo_shell_profile if environment else None,
                    repo_flake_revision=environment.repo_flake_revision if environment else None,
                    repo_environment_digest=environment.repo_environment_digest if environment else None,
                    repo_metadata={"repo_parent_task_id": repo_parent_task_id, "repo_children": [item["repo_id"] for item in children]},
                    cwd=integration_path,
                )
                repo_plan_sync_coordination_status(plan, repo_task_id=repo_parent_task_id, repo_status="delivered")
                save_repo_plan(self.root, plan)
                evidence_path = self.root / "agent" / "repo_tmp" / "harness" / f"repo-integration-{repo_parent_task_id}.json"
                evidence_path.parent.mkdir(parents=True, exist_ok=True)
                evidence_path.write_text(json.dumps(integration_evidence.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
                self._event(connection, "parent-integrated", {"repo_children": [item["repo_id"] for item in children], "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_checks": checks, "repo_evidence_digest": integration_evidence.repo_digest}, task_id=repo_parent_task_id)
                return {"repo_status": "delivered", "repo_parent_task_id": repo_parent_task_id, "repo_integration_path": str(integration_path), "repo_integration_branch": branch, "repo_integration_checks": checks, "repo_integration_evidence_digest": integration_evidence.repo_digest, "repo_integration_evidence_path": str(evidence_path)}
            except BaseException as error:
                try:
                    repo_plan_sync_coordination_status(plan, repo_task_id=repo_parent_task_id, repo_status="blocked")
                    save_repo_plan(self.root, plan)
                except Exception:
                    pass
                self._event(connection, "parent-integration-blocked", {"repo_error": str(error), "repo_integration_path": str(integration_path)}, task_id=repo_parent_task_id)
                if created:
                    pass
                raise

    def cleanup(self, *, repo_attempt_id: str) -> dict[str, Any]:
        """Remove a completed, clean worktree while retaining its audit rows."""

        with self._transaction() as connection:
            attempt = connection.execute("SELECT * FROM repo_attempts WHERE repo_attempt_id = ?", (repo_attempt_id,)).fetchone()
            if attempt is None:
                raise RepoSchedulerError(f"unknown attempt: {repo_attempt_id}")
            if attempt["repo_status"] != "completed":
                raise RepoSchedulerError("only completed attempts can be cleaned up")
            if attempt["repo_candidate_status"] == "selected":
                plan = load_repo_plan(self.root)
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
            result = subprocess.run(["git", "worktree", "remove", str(workspace)], cwd=self.root, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise RepoSchedulerError(f"could not remove worktree: {result.stderr.strip() or result.stdout.strip()}")
            self._event(connection, "worktree-cleaned", {"repo_workspace_path": str(workspace)}, task_id=attempt["repo_task_id"], attempt_id=repo_attempt_id, agent_id=attempt["repo_agent_id"])
            return {"repo_attempt_id": repo_attempt_id, "repo_workspace_path": str(workspace), "repo_status": "cleaned"}

    def reconcile(self) -> dict[str, Any]:
        """Repair the small set of plan/scheduler mismatches at process start."""
        repaired: list[dict[str, Any]] = []
        with self._transaction() as connection:
            now = _utc_now()
            self._reap_expired(connection, now)
            plan = load_repo_plan(self.root)
            tasks = {item["repo_id"]: item for item in repo_plan_view(plan)["repo_tasks"]}
            active = connection.execute("SELECT * FROM repo_leases WHERE repo_status = 'active'").fetchall()
            active_tasks = {row["repo_task_id"] for row in active}
            for row in active:
                task = tasks.get(row["repo_task_id"])
                if task and task.get("repo_status") == "ready":
                    repo_plan_sync_task_status(plan, repo_task_id=row["repo_task_id"], repo_status="implementing")
                    repaired.append({"repo_task_id": row["repo_task_id"], "repo_action": "ready-to-implementing"})
            for task_id, task in tasks.items():
                if task.get("repo_task_kind") != "execution" or task.get("repo_status") != "implementing" or task_id in active_tasks:
                    continue
                running = connection.execute("SELECT 1 FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'running'", (task_id,)).fetchone()
                if running is None:
                    repo_plan_sync_task_status(plan, repo_task_id=task_id, repo_status="ready")
                    repaired.append({"repo_task_id": task_id, "repo_action": "implementing-to-ready"})
            structural_digest = _plan_digest(plan)
            for attempt in connection.execute("SELECT * FROM repo_attempts WHERE repo_status = 'running'").fetchall():
                if attempt["repo_plan_digest"] and attempt["repo_plan_digest"] != structural_digest:
                    task = tasks.get(attempt["repo_task_id"])
                    if task and task.get("repo_status") in {"implementing", "checking"}:
                        repo_plan_sync_task_status(plan, repo_task_id=attempt["repo_task_id"], repo_status="blocked")
                        connection.execute("UPDATE repo_attempts SET repo_status = 'failed', repo_interruption_reason = ?, repo_updated_at = ? WHERE repo_attempt_id = ?", ("plan-revision-mismatch", now, attempt["repo_attempt_id"]))
                        connection.execute("UPDATE repo_leases SET repo_status = 'revoked', repo_expires_at = ? WHERE repo_attempt_id = ? AND repo_status = 'active'", (now, attempt["repo_attempt_id"]))
                        repaired.append({"repo_task_id": attempt["repo_task_id"], "repo_action": "plan-mismatch-to-blocked", "repo_attempt_id": attempt["repo_attempt_id"]})
            worktree_root = self.root.parent / f"{self.root.name}.repo-agent-worktrees"
            known_workspaces = {Path(row["repo_workspace_path"]).resolve() for row in connection.execute("SELECT repo_workspace_path FROM repo_attempts").fetchall()}
            if worktree_root.is_dir():
                for workspace in worktree_root.glob("*/*"):
                    if workspace.is_dir() and workspace.resolve() not in known_workspaces:
                        repaired.append({"repo_workspace_path": str(workspace), "repo_action": "orphan-worktree-detected"})
            if repaired:
                save_repo_plan(self.root, plan)
            self._event(connection, "reconciled", {"repo_repairs": repaired}, now=now)
        return {"repo_status": "reconciled", "repo_repairs": repaired, "repo_plan_revision": load_repo_plan(self.root).get("repo_plan_revision")}

    def inspect(self) -> dict[str, Any]:
        self.reconcile()
        with self._transaction() as connection:
            self._reap_expired(connection, _utc_now())
            agents = [dict(row) for row in connection.execute("SELECT * FROM repo_agents ORDER BY repo_agent_id").fetchall()]
            for row in agents:
                row["repo_capabilities"] = json.loads(row.pop("repo_capabilities_json"))
            leases = [dict(row) for row in connection.execute("SELECT * FROM repo_leases ORDER BY repo_created_at DESC").fetchall()]
            attempts = [dict(row) for row in connection.execute("SELECT * FROM repo_attempts ORDER BY repo_updated_at DESC").fetchall()]
            for row in attempts:
                row["repo_snapshot"] = json.loads(row.pop("repo_snapshot_json"))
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
        return {"repo_scheduler_schema_version": REPO_SCHEDULER_SCHEMA_VERSION, "repo_database_path": str(self.database_path), "repo_defaults": {"repo_heartbeat_seconds": self.heartbeat_seconds, "repo_lease_seconds": self.lease_seconds, "repo_max_attempts": self.max_attempts}, "repo_agents": agents, "repo_leases": leases, "repo_attempts": attempts, "repo_events": events, "repo_proposals": proposals, "repo_mutations": mutations, "repo_plan": repo_plan_view(load_repo_plan(self.root))}


__all__ = [
    "REPO_DEFAULT_HEARTBEAT_SECONDS",
    "REPO_DEFAULT_LEASE_SECONDS",
    "REPO_DEFAULT_MAX_ATTEMPTS",
    "REPO_SCHEDULER_SCHEMA_VERSION",
    "RepoScheduler",
    "RepoSchedulerError",
    "repo_scheduler_common_dir",
    "repo_scheduler_database_path",
]

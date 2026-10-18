"""Internal scheduler operation modules.

Each function receives a ``RepoScheduler`` instance and uses the shared
transaction, event, and persistence primitives from the facade.
"""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
from typing import Any, Mapping, Sequence

from .repo_scheduler_support import repo_task_contract_digest, repo_contract_attempt_count
from .repo_lifecycle import repo_transition_task
from .repo_scheduler_support import RepoSchedulerError, _assert_agent_tmp_path, _integration_record, _iso, _json, _new_id, _plan_digest, _prune_empty_worktree_parents, _repo_product_dirty, _slug, _utc_now
from .repo_environment import RepoEnvironmentError, RepoEnvironmentSpec, resolve_repo_environment
from .repo_evidence import repo_evidence_from_dict
from .repo_git_guard import repo_snapshot
from .repo_plan import _task_dependencies, load_repo_plan, repo_plan_view, save_repo_plan

def _worktree_path(scheduler, task_id: str, attempt_id: str) -> Path:
    return _assert_agent_tmp_path(scheduler, scheduler.root / "agent" / "agent_tmp" / "worktrees" / _slug(task_id) / attempt_id)


def _create_worktree(scheduler, task_id: str, attempt_id: str, *, base_revision: str = "HEAD") -> tuple[Path, str]:
    path = scheduler._worktree_path(task_id, attempt_id)
    branch = f"agent/{_slug(task_id)}/{attempt_id}"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["git", "worktree", "add", "-b", branch, str(path), base_revision], cwd=scheduler.root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RepoSchedulerError(f"could not create scheduler worktree: {result.stderr.strip() or result.stdout.strip()}")
    return path, branch


def _write_context(scheduler, workspace: Path, values: Mapping[str, Any]) -> None:
    context = _assert_agent_tmp_path(scheduler, workspace / "agent" / "agent_tmp" / "harness" / "repo-scheduler.json")
    context.parent.mkdir(parents=True, exist_ok=True)
    context.write_text(json.dumps(dict(values), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _is_ancestor(commit_a: str, commit_b: str, *, cwd: Path) -> bool:
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit_a, commit_b],
        cwd=cwd,
        capture_output=True,
    ).returncode == 0


def _is_worktree_derived_from_baseline(
    root: Path,
    prior_base: str,
    ws_head: str,
    base_revision: str,
    dep_commits: Sequence[str],
    *,
    cwd: Path,
) -> bool:
    if _is_ancestor(prior_base, ws_head, cwd=cwd):
        return True
    mb_res = subprocess.run(
        ["git", "merge-base", prior_base, base_revision],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if mb_res.returncode != 0 or not mb_res.stdout.strip():
        return False
    prior_root = mb_res.stdout.strip()
    if not _is_ancestor(prior_root, ws_head, cwd=cwd):
        return False
    if not _is_ancestor(prior_root, prior_base, cwd=root):
        return False
    for dep in dep_commits:
        if not _is_ancestor(dep, ws_head, cwd=cwd):
            return False
        if not _is_ancestor(dep, prior_base, cwd=root):
            return False
    try:
        prior_tree = subprocess.run(
            ["git", "rev-parse", f"{prior_base}^{{tree}}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        expected_commit = _construct_baseline(root, prior_root, dep_commits)
        expected_tree = subprocess.run(
            ["git", "rev-parse", f"{expected_commit}^{{tree}}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return prior_tree == expected_tree
    except (subprocess.CalledProcessError, RepoSchedulerError):
        return False


def _construct_baseline(root: Path, base_commit: str, dep_commits: Sequence[str]) -> str:
    current = base_commit
    for dep in dep_commits:
        if _is_ancestor(dep, current, cwd=root):
            continue
        merge_res = subprocess.run(
            ["git", "merge-tree", "--write-tree", current, dep],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if merge_res.returncode != 0:
            raise RepoSchedulerError(f"dependency baseline conflict: cannot merge dependency {dep} onto {current}: {merge_res.stderr.strip() or merge_res.stdout.strip()}")
        tree = merge_res.stdout.strip()
        current = subprocess.run(
            ["git", "commit-tree", tree, "-p", current, "-p", dep, "-m", f"harness: baseline integration {dep}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    return current


def _dependency_commits(scheduler, connection, task, tasks, base_revision: str) -> list[str]:
    """Resolve verified upstream outputs before constructing the task baseline."""
    commits = []
    for task_id in sorted(_task_dependencies(tasks, task["repo_id"])):
        dependency = tasks[task_id]
        if dependency["repo_status"] != "delivered":
            raise RepoSchedulerError(f"dependency is not delivered: {task_id}")
        if dependency["repo_task_kind"] == "coordination":
            record = _integration_record(connection, task_id)
            workspace = _assert_agent_tmp_path(scheduler, Path(record["repo_integration_path"]))
            evidence_path = scheduler.root / "agent/agent_tmp/harness" / f"repo-integration-{task_id}.json"
            evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text()))
            if not evidence.repo_passed or evidence.repo_digest != record["repo_evidence_digest"]:
                raise RepoSchedulerError(f"dependency integration evidence is invalid: {task_id}")
            commit, digest = evidence.repo_head_revision, evidence.repo_digest
            attempt = None
        else:
            row = connection.execute("SELECT * FROM repo_attempts WHERE repo_task_id = ? AND repo_status = 'completed' ORDER BY repo_updated_at DESC LIMIT 1", (task_id,)).fetchone()
            if row is None or not row["repo_evidence_digest"] or not row["repo_commit"] or row["repo_candidate_status"] in {"discarded", "superseded"}:
                raise RepoSchedulerError(f"dependency has no accepted attempt: {task_id}")
            attempt = dict(row)
            if attempt["repo_contract_digest"] != repo_task_contract_digest(scheduler.root, dependency):
                raise RepoSchedulerError(f"dependency acceptance uses an old task contract; replan and reverify: {task_id}")
            workspace = _assert_agent_tmp_path(scheduler, Path(attempt["repo_workspace_path"]))
            commit, digest = attempt["repo_commit"], attempt["repo_evidence_digest"]
        if workspace.is_dir():
            scheduler._verified_evidence(workspace, digest, dependency.get("repo_acceptance", []))
            if not repo_snapshot(workspace)["clean"]:
                raise RepoSchedulerError(f"dependency worktree has uncommitted changes: {task_id}")
            evidence = repo_evidence_from_dict(json.loads((workspace / "agent/agent_tmp/harness/repo-evidence.json").read_text()))
            if evidence.repo_head_revision != commit:
                raise RepoSchedulerError(f"dependency commit differs from checked evidence: {task_id}")
            if attempt:
                for field in ("repo_base_revision", "repo_shell_profile", "repo_flake_revision", "repo_environment_digest"):
                    if attempt[field] and getattr(evidence, field) != attempt[field]:
                        raise RepoSchedulerError(f"dependency evidence {field} differs from the attempt: {task_id}")
        elif subprocess.run(["git", "merge-base", "--is-ancestor", commit, base_revision], cwd=scheduler.root, capture_output=True).returncode:
            raise RepoSchedulerError(f"dependency worktree is missing before project integration: {task_id}")
        commits.append(commit)
    return list(dict.fromkeys(commits))


def repo_scheduler_claim(scheduler, *, repo_agent_id: str, repo_task_id: str | None = None, repo_now: float | None = None) -> dict[str, Any]:
    now = _utc_now() if repo_now is None else float(repo_now)
    with scheduler._transaction(repo_plan_mutation=True, repo_kind="claim") as connection:
        agent = scheduler._registered(connection, repo_agent_id)
        scheduler._reap_expired(connection, now)
        active_for_agent = connection.execute(
            "SELECT repo_lease_id FROM repo_leases WHERE repo_agent_id = ? AND repo_status = 'active'",
            (repo_agent_id,),
        ).fetchone()
        if active_for_agent is not None:
            raise RepoSchedulerError(f"agent already owns an active lease: {active_for_agent['repo_lease_id']}")
        plan = load_repo_plan(scheduler.root)
        dirty = _repo_product_dirty(scheduler.root)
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
        if (scheduler.root / "flake.nix").is_file():
            try:
                environment = resolve_repo_environment(scheduler.root, task)
            except RepoEnvironmentError as error:
                raise RepoSchedulerError(str(error)) from error
        base_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=scheduler.root, capture_output=True, text=True, check=True).stdout.strip()
        plan_digest = _plan_digest(plan)
        attempt_plan_revision = int(plan.get("repo_plan_revision", 1))
        contract_digest = repo_task_contract_digest(scheduler.root, task)
        attempt_count = repo_contract_attempt_count(connection, task["repo_id"], contract_digest)
        if attempt_count >= scheduler.max_attempts:
            repo_transition_task(plan, repo_task_id=task["repo_id"], repo_status="blocked")
            save_repo_plan(scheduler.root, plan)
            scheduler._event(connection, "attempt-limit", {"repo_max_attempts": scheduler.max_attempts}, task_id=task["repo_id"], agent_id=repo_agent_id, now=now)
            return {"repo_task_id": task["repo_id"], "repo_status": "blocked", "repo_next_action": "handoff"}
        prior = connection.execute("SELECT * FROM repo_attempts WHERE repo_task_id = ? AND repo_contract_digest = ? AND repo_status = 'interrupted' ORDER BY repo_updated_at DESC LIMIT 1", (task["repo_id"], contract_digest)).fetchone()
        if prior is not None:
            prior_workspace = Path(prior["repo_workspace_path"]) if prior["repo_workspace_path"] else None
            prior_base = prior["repo_base_revision"]
            rebased = False
            new_base = prior_base or base_revision
            if prior_workspace and prior_workspace.is_dir() and prior_base:
                ws_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=prior_workspace, capture_output=True, text=True, check=True).stdout.strip()
                dep_commits = _dependency_commits(scheduler, connection, task, tasks, base_revision)
                missing = [dep for dep in dep_commits if not _is_ancestor(dep, ws_head, cwd=prior_workspace)]
                if missing:
                    raise RepoSchedulerError(
                        f"rebased or updated worktree has unverified dependency provenance: accepted dependencies {missing} are not ancestors of HEAD; "
                        f"re-merge verified dependencies or rebase with verified provenance: {task['repo_id']}"
                    )
                root_advanced = (base_revision != prior_base and not _is_ancestor(base_revision, prior_base, cwd=prior_workspace))
                if root_advanced and _is_ancestor(base_revision, ws_head, cwd=prior_workspace):
                    new_base = _construct_baseline(scheduler.root, base_revision, dep_commits)
                    rebased = True
                else:
                    if not _is_worktree_derived_from_baseline(scheduler.root, prior_base, ws_head, base_revision, dep_commits, cwd=prior_workspace):
                        raise RepoSchedulerError(
                            f"worktree HEAD is not derived from prior baseline {prior_base}: {task['repo_id']}"
                        )
            if rebased:
                base_revision = new_base
            else:
                if prior["repo_shell_profile"] and prior["repo_flake_revision"] and prior["repo_environment_digest"]:
                    environment = RepoEnvironmentSpec(prior["repo_shell_profile"], prior["repo_flake_revision"], prior["repo_environment_digest"])
                else:
                    environment = None
                base_revision = prior_base or base_revision
        attempt_id = _new_id("attempt")
        dependency_commits = _dependency_commits(scheduler, connection, task, tasks, base_revision) if prior is None else []
        created_workspace = False
        if prior is None:
            workspace, branch = scheduler._create_worktree(task["repo_id"], attempt_id, base_revision=base_revision)
            created_workspace = True
        else:
            workspace, branch = _assert_agent_tmp_path(scheduler, Path(prior["repo_workspace_path"])), prior["repo_branch"]
            if not workspace.exists():
                workspace, branch = scheduler._create_worktree(task["repo_id"], attempt_id, base_revision=base_revision)
                created_workspace = True
        merge_error = None
        for commit in dependency_commits:
            merged = subprocess.run(["git", "merge", "--no-ff", "--no-edit", commit], cwd=workspace, capture_output=True, text=True, check=False)
            if merged.returncode:
                subprocess.run(["git", "merge", "--abort"], cwd=workspace, capture_output=True, check=False)
                merge_error = merged.stderr.strip() or merged.stdout.strip()
                break
        if dependency_commits:
            base_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=workspace, capture_output=True, text=True, check=True).stdout.strip()
        lease_id = _new_id("lease")
        expires = now + scheduler.lease_seconds
        try:
            environment_values = environment.to_dict() if environment is not None else {"repo_shell_profile": None, "repo_flake_revision": None, "repo_environment_digest": None}
            scheduler._write_context(workspace, {"repo_scheduler_root": str(scheduler.root), "repo_agent_id": repo_agent_id, "repo_lease_id": lease_id, "repo_attempt_id": attempt_id, "repo_task_id": task["repo_id"], **environment_values, "repo_base_revision": base_revision, "repo_plan_revision": attempt_plan_revision, "repo_plan_digest": plan_digest})
            connection.execute("INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, repo_branch, repo_commit, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, repo_started_at, repo_updated_at, repo_base_revision, repo_plan_revision, repo_plan_digest, repo_shell_profile, repo_flake_revision, repo_environment_digest, repo_contract_digest) VALUES (?, ?, ?, ?, ?, NULL, ?, 'running', 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (attempt_id, task["repo_id"], repo_agent_id, str(workspace), branch, _json({}), attempt_count + 1, now, now, base_revision, attempt_plan_revision, plan_digest, environment_values["repo_shell_profile"], environment_values["repo_flake_revision"], environment_values["repo_environment_digest"], contract_digest))
            connection.execute("INSERT INTO repo_leases (repo_lease_id, repo_task_id, repo_attempt_id, repo_agent_id, repo_status, repo_created_at, repo_heartbeat_at, repo_expires_at) VALUES (?, ?, ?, ?, 'active', ?, ?, ?)", (lease_id, task["repo_id"], attempt_id, repo_agent_id, now, now, expires))
            connection.execute("UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?", (now, now, repo_agent_id))
            scheduler._event(connection, "claim", {"repo_lease_id": lease_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_attempt_number": attempt_count + 1, "repo_contract_digest": contract_digest}, task_id=task["repo_id"], attempt_id=attempt_id, agent_id=repo_agent_id, now=now)
            if merge_error:
                connection.execute("UPDATE repo_attempts SET repo_status = 'failed', repo_interruption_reason = ? WHERE repo_attempt_id = ?", (merge_error, attempt_id))
                connection.execute("UPDATE repo_leases SET repo_status = 'revoked' WHERE repo_lease_id = ?", (lease_id,))
                connection.execute("UPDATE repo_agents SET repo_status = 'idle' WHERE repo_agent_id = ?", (repo_agent_id,))
                repo_transition_task(plan, repo_task_id=task["repo_id"], repo_status="blocked")
                save_repo_plan(scheduler.root, plan)
                scheduler._event(connection, "dependency-integration-blocked", {"repo_error": merge_error, "repo_workspace_path": str(workspace), "repo_dependency_commits": dependency_commits}, task_id=task["repo_id"], attempt_id=attempt_id, agent_id=repo_agent_id)
                return {"repo_status": "blocked", "repo_task_id": task["repo_id"], "repo_attempt_id": attempt_id, "repo_lease_id": lease_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_blocker": merge_error}
            repo_transition_task(plan, repo_task_id=task["repo_id"], repo_status="implementing")
            save_repo_plan(scheduler.root, plan)
        except BaseException:
            if created_workspace:
                subprocess.run(["git", "worktree", "remove", "--force", str(workspace)], cwd=scheduler.root, capture_output=True, check=False)
                _prune_empty_worktree_parents(scheduler, workspace)
            raise
        return {"repo_task": task, "repo_task_id": task["repo_id"], "repo_agent_id": repo_agent_id, "repo_lease_id": lease_id, "repo_attempt_id": attempt_id, "repo_workspace_path": str(workspace), "repo_branch": branch, "repo_expires_at": _iso(expires), "repo_attempt_number": attempt_count + 1, **environment_values, "repo_base_revision": base_revision, "repo_plan_revision": attempt_plan_revision, "repo_plan_digest": plan_digest}


def repo_scheduler_resume(scheduler, *, repo_agent_id: str, repo_lease_id: str) -> dict[str, Any]:
    """Reopen the current attempt context for the same agent.

    ``run`` uses this path after an agent has edited its claimed worktree;
    it keeps the public surface small while making check execution a real
    continuation of the claim operation.
    """

    now = _utc_now()
    with scheduler._transaction() as connection:
        scheduler._registered(connection, repo_agent_id)
        lease = scheduler._lease(connection, repo_agent_id, repo_lease_id, now=now)
        attempt = connection.execute(
            "SELECT * FROM repo_attempts WHERE repo_attempt_id = ?",
            (lease["repo_attempt_id"],),
        ).fetchone()
        if attempt is None:
            raise RepoSchedulerError(f"attempt not found for lease: {repo_lease_id}")
        workspace = _assert_agent_tmp_path(scheduler, Path(attempt["repo_workspace_path"]))
        if not workspace.is_dir():
            raise RepoSchedulerError(f"attempt worktree is missing: {workspace}")
        plan = repo_plan_view(load_repo_plan(scheduler.root))
        task = next((item for item in plan["repo_tasks"] if item["repo_id"] == lease["repo_task_id"]), None)
        if task is None:
            raise RepoSchedulerError(f"task disappeared from plan: {lease['repo_task_id']}")
        expires = now + scheduler.lease_seconds
        connection.execute(
            "UPDATE repo_leases SET repo_heartbeat_at = ?, repo_expires_at = ? WHERE repo_lease_id = ?",
            (now, expires, repo_lease_id),
        )
        connection.execute(
            "UPDATE repo_agents SET repo_status = 'leased', repo_last_seen = ?, repo_updated_at = ? WHERE repo_agent_id = ?",
            (now, now, repo_agent_id),
        )
        scheduler._event(
            connection,
            "resume",
            {"repo_lease_id": repo_lease_id, "repo_workspace_path": str(workspace)},
            task_id=lease["repo_task_id"],
            attempt_id=lease["repo_attempt_id"],
            agent_id=repo_agent_id,
            now=now,
        )
        return {
            "repo_task": task,
            "repo_task_id": task["repo_id"],
            "repo_agent_id": repo_agent_id,
            "repo_lease_id": repo_lease_id,
            "repo_attempt_id": lease["repo_attempt_id"],
            "repo_workspace_path": str(workspace),
            "repo_branch": attempt["repo_branch"],
            "repo_expires_at": _iso(expires),
            "repo_attempt_number": attempt["repo_attempt_number"],
            "repo_shell_profile": attempt["repo_shell_profile"],
            "repo_flake_revision": attempt["repo_flake_revision"],
            "repo_environment_digest": attempt["repo_environment_digest"],
            "repo_base_revision": attempt["repo_base_revision"],
            "repo_plan_revision": attempt["repo_plan_revision"],
            "repo_plan_digest": attempt["repo_plan_digest"],
        }


def _cleanup_attempt(scheduler, *, repo_attempt_id: str) -> dict[str, Any]:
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
        workspace = _assert_agent_tmp_path(scheduler, Path(attempt["repo_workspace_path"]))
        shared = connection.execute(
            "SELECT 1 FROM repo_attempts a LEFT JOIN repo_leases l ON l.repo_attempt_id = a.repo_attempt_id "
            "WHERE a.repo_workspace_path = ? AND (l.repo_status = 'active' OR a.repo_status = 'running' "
            "OR (a.repo_started_at > ? AND a.repo_status NOT IN ('completed', 'abandoned'))) LIMIT 1",
            (str(workspace), attempt["repo_started_at"]),
        ).fetchone()
        if shared:
            raise RepoSchedulerError("worktree belongs to an active or recoverable attempt; preserve it")
        status = subprocess.run(["git", "status", "--porcelain"], cwd=workspace, capture_output=True, text=True, check=False)
        if status.returncode != 0:
            raise RepoSchedulerError(f"could not inspect worktree: {status.stderr.strip()}")
        dirty_paths = [
            line for line in status.stdout.splitlines()
            if line and not line.endswith("agent/agent_tmp/harness/repo-scheduler.json")
        ]
        if dirty_paths:
            raise RepoSchedulerError("worktree has uncommitted changes; preserve it for recovery")
        result = subprocess.run(["git", "worktree", "remove", str(workspace)], cwd=scheduler.root, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RepoSchedulerError(f"could not remove worktree: {result.stderr.strip() or result.stdout.strip()}")
        _prune_empty_worktree_parents(scheduler, workspace)
        scheduler._event(connection, "worktree-cleaned", {"repo_workspace_path": str(workspace)}, task_id=attempt["repo_task_id"], attempt_id=repo_attempt_id, agent_id=attempt["repo_agent_id"])
        return {"repo_attempt_id": repo_attempt_id, "repo_workspace_path": str(workspace), "repo_status": "cleaned"}

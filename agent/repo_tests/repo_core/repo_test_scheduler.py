"""Focused coverage for the local multi-agent scheduler."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_plan import RepoPlanError, load_repo_plan, save_repo_plan
from agent.repo_engine.repo_decompose import RepoPlanPatch
from agent.repo_engine.repo_diagnostics import RepoFinding
from agent.repo_engine.repo_evidence import RepoCheckResult, aggregate_repo_evidence
from agent.repo_engine.repo_git_guard import repo_snapshot
from agent.repo_engine.repo_scheduler import RepoScheduler, RepoSchedulerError
from agent.repo_engine.repo_scheduler_support import _assert_agent_tmp_path, repo_task_contract_digest
from agent.repo_engine.repo_integration import _select_candidates
from agent.repo_engine.repo_context import RepoCheckSpec
from agent.repo_engine.repo_executor import execute_repo_attempt


class SchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name) / "repo"
        self.root.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Scheduler Test"], cwd=self.root, check=True)
        plan = {
            "repo_schema_version": 2,
            "repo_plan_id": "scheduler-test",
            "repo_plan_revision": 1,
            "repo_initiative": "initiative-test",
            "repo_work_item": "work-item-test",
            "repo_tasks": [
                {"repo_id": "parent", "repo_title": "Parent", "repo_description": "", "repo_depends_on": [], "repo_status": "ready", "repo_task_kind": "coordination", "repo_parent_task_id": None, "repo_candidate_group_id": None, "repo_priority": 0, "repo_required_capabilities": [], "repo_acceptance": []},
                {"repo_id": "child-a", "repo_title": "A", "repo_description": "", "repo_depends_on": [], "repo_status": "ready", "repo_task_kind": "execution", "repo_parent_task_id": "parent", "repo_candidate_group_id": "group-a", "repo_priority": 5, "repo_required_capabilities": ["gpu"], "repo_acceptance": ["check:check-a"]},
                {"repo_id": "child-b", "repo_title": "B", "repo_description": "", "repo_depends_on": [], "repo_status": "ready", "repo_task_kind": "execution", "repo_parent_task_id": "parent", "repo_candidate_group_id": "group-a", "repo_priority": 1, "repo_required_capabilities": ["cpu"], "repo_acceptance": ["check:check-b"]},
            ],
        }
        for task in plan["repo_tasks"][1:]:
            task["repo_scope"] = ["runtime/"]
        plan_path = self.root / "agent" / "repo_project" / "repo-plan.json"
        plan_path.parent.mkdir(parents=True)
        save_repo_plan(self.root, plan)
        (self.root / "README").write_text("scheduler fixture\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("agent/agent_tmp/\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=self.root, check=True)
        self.scheduler = RepoScheduler(self.root, lease_seconds=120, max_failed_attempts=3)
        self.scheduler.register(repo_agent_id="agent-gpu", repo_adapter="codex", repo_session_id="session-gpu", repo_capabilities=["gpu"])
        self.scheduler.register(repo_agent_id="agent-cpu", repo_adapter="claude", repo_session_id="session-cpu", repo_capabilities=["cpu"])

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def architecture_activation(self) -> RepoPlanPatch:
        root = {"repo_id": "architecture", "repo_title": "Architecture", "repo_task_kind": "coordination",
                "repo_parent_task_id": None, "repo_scope": ["runtime/"], "repo_outcome": "Separate modules",
                "repo_acceptance": ["check:architecture"], "repo_risk": "maintenance"}
        leaf = {"repo_id": "relocate", "repo_title": "Relocate sources", "repo_task_kind": "execution",
                "repo_parent_task_id": "architecture", "repo_scope": ["runtime/"], "repo_outcome": "Named source modules",
                "repo_acceptance": ["check:architecture"], "repo_risk": "maintenance"}
        return RepoPlanPatch("parent", (root, leaf), repo_activate_root_task_id="architecture",
                             repo_plan_context={"repo_plan_id": "architecture-plan", "repo_initiative": "architecture",
                                                "repo_work_item": "architecture-work"})

    def test_root_activation_preserves_failed_attempts_evidence_and_contracts(self) -> None:
        from agent.repo_entry.repo_agentctl import _cmd_inspect
        from agent.repo_engine.repo_integrator import RepoIntegrator
        from agent.repo_engine.repo_scheduler_support import repo_contract_failure_count
        plan = load_repo_plan(self.root)
        plan["repo_tasks"][1]["repo_candidate_group_id"] = None
        save_repo_plan(self.root, plan)
        workspace = None
        for _ in range(3):
            claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
            workspace = Path(claim["repo_workspace_path"])
            execute_repo_attempt(self.scheduler, claim, repo_agent_id="agent-gpu",
                                 checks=(RepoCheckSpec("check-a", (sys.executable, "-c", "raise SystemExit(1)")),))
        before = self.scheduler.inspect()
        before_tasks = {item["repo_id"]: item for item in load_repo_plan(self.root)["repo_tasks"]}
        contract = repo_task_contract_digest(self.root, before_tasks["child-a"])
        evidence = workspace / "agent/agent_tmp/harness/repo-evidence.json"
        evidence_bytes = evidence.read_bytes()
        result = self.scheduler.replan(self.architecture_activation())
        self.assertEqual(result["repo_plan"]["repo_ready_tasks"], ["relocate"])
        after = self.scheduler.inspect()
        after_tasks = {item["repo_id"]: item for item in load_repo_plan(self.root)["repo_tasks"]}
        for task_id, previous in before_tasks.items():
            self.assertEqual(after_tasks[task_id], previous)
        self.assertEqual(after["repo_attempts"], before["repo_attempts"])
        self.assertEqual(after["repo_leases"], before["repo_leases"])
        self.assertEqual(evidence.read_bytes(), evidence_bytes)
        self.assertTrue(workspace.exists())
        self.assertEqual(repo_task_contract_digest(self.root, after_tasks["child-a"]), contract)
        with closing(self.scheduler._connect()) as connection:
            self.assertEqual(repo_contract_failure_count(connection, "child-a", contract), 3)
        with patch("agent.repo_entry.repo_agentctl.inspect_repo_admission", return_value={"repo_gate_status": "approved"}):
            view = _cmd_inspect(self.root, detail=True)
        self.assertEqual(view["repo_status"], "ready")
        self.assertEqual(view["repo_project_view"]["repo_claimable_tasks"], ["relocate"])
        self.assertEqual(view["repo_project_view"]["repo_retained_roots"], [{"repo_id": "parent", "repo_status": "blocked"}])
        self.assertEqual(view["repo_project_view"]["repo_failure_summary"], [])
        self.assertEqual(view["repo_scheduler"]["repo_attempts"], before["repo_attempts"])
        with self.assertRaisesRegex(RepoSchedulerError, "no ready task"):
            self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        with self.assertRaisesRegex(RepoSchedulerError, "retained tasks"):
            RepoIntegrator(self.scheduler).integrate_parent(repo_parent_task_id="parent")
        with self.assertRaisesRegex(ValueError, "retained tasks"):
            RepoIntegrator(self.scheduler).deliver_parent(repo_parent_task_id="parent")
        with self.assertRaisesRegex(RepoPlanError, "retained tasks"):
            self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_outcome": "reset"},)))
        self.assertEqual(evidence.read_bytes(), evidence_bytes)
        self.assertEqual(load_repo_plan(self.root)["repo_tasks"][1], before_tasks["child-a"])
        restarted = RepoScheduler(self.root)
        self.assertEqual(restarted.inspect()["repo_attempts"], before["repo_attempts"])
        self.assertEqual(restarted.claim(repo_agent_id="agent-gpu")["repo_task_id"], "relocate")

    def test_root_activation_requires_handoff_and_preserves_live_lease(self) -> None:
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        before = self.scheduler.inspect()
        with self.assertRaisesRegex(RepoSchedulerError, "handoff"):
            self.scheduler.replan(self.architecture_activation())
        after = self.scheduler.inspect()
        self.assertEqual(after["repo_plan"], before["repo_plan"])
        self.assertEqual(after["repo_attempts"], before["repo_attempts"])
        self.assertEqual(after["repo_leases"], before["repo_leases"])
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=claim["repo_lease_id"], repo_reason="switch objective")
        self.scheduler.replan(self.architecture_activation())
        self.assertTrue(Path(claim["repo_workspace_path"]).exists())

    def test_root_activation_rejects_pending_parent_integration(self) -> None:
        plan = load_repo_plan(self.root)
        plan["repo_tasks"][0]["repo_status"] = "checking"
        save_repo_plan(self.root, plan)
        before = load_repo_plan(self.root)
        with self.assertRaisesRegex(RepoSchedulerError, "pending integration"):
            self.scheduler.replan(self.architecture_activation())
        self.assertEqual(load_repo_plan(self.root), before)

    def test_invalid_root_activation_preserves_the_previous_plan_and_history(self) -> None:
        before = self.scheduler.inspect()
        document = self.architecture_activation().to_dict()
        document["repo_update_tasks"] = [{"repo_id": "child-a", "repo_outcome": "changed old contract"}]
        with self.assertRaisesRegex(RepoPlanError, "retaining every existing task"):
            self.scheduler.replan(RepoPlanPatch.from_dict(document))
        after = self.scheduler.inspect()
        self.assertEqual(after["repo_plan"], before["repo_plan"])
        self.assertEqual(after["repo_attempts"], before["repo_attempts"])
        self.assertEqual(after["repo_leases"], before["repo_leases"])

    @staticmethod
    def write_evidence(workspace: str, check_id: str, repo_base_revision: str | None = None) -> str:
        ws_path = Path(workspace)
        context_file = ws_path / "agent" / "agent_tmp" / "harness" / "repo-scheduler.json"
        shell_profile, flake_rev, env_digest, baseline_inputs = None, None, None, None
        if context_file.is_file():
            ctx = json.loads(context_file.read_text(encoding="utf-8"))
            shell_profile = ctx.get("repo_shell_profile")
            flake_rev = ctx.get("repo_flake_revision")
            env_digest = ctx.get("repo_environment_digest")
            baseline_inputs = ctx.get("repo_baseline_inputs")
            if repo_base_revision is None:
                repo_base_revision = ctx.get("repo_base_revision")
        current = repo_snapshot(ws_path)
        bundle = aggregate_repo_evidence(
            (RepoCheckResult(check_id, ("python3", "-c", "pass"), "passed", 0),),
            repo_base_revision=repo_base_revision or str(current["repo_head_revision"]),
            repo_head_revision=str(current["repo_head_revision"]),
            repo_content_digest=str(current["repo_content_digest"]),
            repo_shell_profile=shell_profile,
            repo_flake_revision=flake_rev,
            repo_environment_digest=env_digest,
            repo_baseline_inputs=baseline_inputs,
        )
        path = ws_path / "agent" / "agent_tmp" / "harness" / "repo-evidence.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bundle.to_dict(), sort_keys=True) + "\n", encoding="utf-8")
        return bundle.repo_digest

    def test_capabilities_and_single_lease(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu")
        self.assertEqual(first["repo_task_id"], "child-a")
        self.assertTrue(Path(first["repo_workspace_path"]).is_relative_to(self.root / "agent" / "agent_tmp"))
        self.assertFalse(Path(first["repo_workspace_path"]).is_relative_to(self.root.parent / f"{self.root.name}.repo-agent-worktrees"))
        self.assertTrue(self.scheduler.database_path.is_relative_to(self.root / "agent" / "agent_tmp"))
        with self.assertRaises(RepoSchedulerError):
            self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu")
        self.assertEqual(second["repo_task_id"], "child-b")
        self.assertNotEqual(first["repo_workspace_path"], second["repo_workspace_path"])

    def test_scheduler_rejects_paths_outside_agent_tmp(self) -> None:
        with self.assertRaisesRegex(RepoSchedulerError, "escapes agent/agent_tmp"):
            _assert_agent_tmp_path(self.scheduler, self.root.parent / "outside")

    def test_reconcile_quarantines_legacy_external_workspace_records(self) -> None:
        legacy = self.root.parent / "legacy-agent-worktree" / "child-a" / "attempt-legacy"
        with closing(self.scheduler._connect()) as connection:
            connection.execute(
                """INSERT INTO repo_attempts
                (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path,
                 repo_branch, repo_snapshot_json, repo_status, repo_candidate_status,
                 repo_attempt_number, repo_started_at, repo_updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'interrupted', 'pending', 1, 0, 0)""",
                ("attempt-legacy", "child-a", "agent-gpu", str(legacy),
                 "agent/child-a/attempt-legacy", "{}"),
            )
            self.scheduler._event(connection, "legacy-path", {"repo_workspace_path": str(legacy)},
                                  task_id="child-a", attempt_id="attempt-legacy")
            original = dict(connection.execute("SELECT * FROM repo_events WHERE repo_event_type = 'legacy-path'").fetchone())
        plan_path = self.root / "agent/repo_project/repo-plan.json"
        plan_before = plan_path.read_bytes()
        repaired = self.scheduler.reconcile()["repo_repairs"]
        self.assertEqual(plan_path.read_bytes(), plan_before)
        archive = Path(repaired[0]["repo_archive_path"])
        self.assertTrue(archive.is_relative_to(self.root / "agent/agent_tmp/diagnostics"))
        records = json.loads(archive.read_text())
        self.assertEqual(records["repo_attempts"][0]["repo_workspace_path"], str(legacy))
        self.assertEqual(records["repo_events"], [original])
        with closing(self.scheduler._connect()) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM repo_attempts WHERE repo_attempt_id = 'attempt-legacy'").fetchone())
            self.assertIsNone(connection.execute("SELECT 1 FROM repo_events WHERE repo_event_type = 'legacy-path'").fetchone())
        self.assertFalse(legacy.exists())
        self.assertEqual(self.scheduler.reconcile()["repo_repairs"], [])

    def test_persisted_external_workspace_rejected_before_execution(self) -> None:
        claim = self.scheduler.claim(repo_agent_id="agent-gpu")
        external = self.root.parent / "denied-worktree"
        with closing(self.scheduler._connect()) as connection:
            connection.execute("UPDATE repo_attempts SET repo_workspace_path = ? WHERE repo_attempt_id = ?",
                               (str(external), claim["repo_attempt_id"]))
        restarted = RepoScheduler(self.root)
        with patch("agent.repo_engine.repo_scheduler_lease.subprocess.run") as commands:
            with self.assertRaisesRegex(RepoSchedulerError, "escapes agent/agent_tmp"):
                restarted.progress(repo_agent_id="agent-gpu", repo_lease_id=claim["repo_lease_id"])
            commands.assert_not_called()
        restarted.reconcile()
        with closing(restarted._connect()) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM repo_leases WHERE repo_lease_id = ?", (claim["repo_lease_id"],)).fetchone())
        task = next(task for task in load_repo_plan(self.root)["repo_tasks"] if task["repo_id"] == claim["repo_task_id"])
        self.assertEqual(task["repo_status"], "blocked")
        self.assertFalse(external.exists())
        self.assertTrue(Path(claim["repo_workspace_path"]).exists())

    def test_persisted_symlink_workspace_is_quarantined(self) -> None:
        claim = self.scheduler.claim(repo_agent_id="agent-gpu")
        link = self.root / "agent/agent_tmp/worktrees/escape"
        link.symlink_to(self.root.parent, target_is_directory=True)
        with closing(self.scheduler._connect()) as connection:
            connection.execute("UPDATE repo_attempts SET repo_workspace_path = ? WHERE repo_attempt_id = ?",
                               (str(link), claim["repo_attempt_id"]))
        self.scheduler.reconcile()
        with closing(self.scheduler._connect()) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM repo_attempts WHERE repo_attempt_id = ?", (claim["repo_attempt_id"],)).fetchone())
        self.assertTrue(link.is_symlink())

    def _configure_dependencies(self, *, conflict: bool = False) -> None:
        plan = load_repo_plan(self.root)
        first, second = plan["repo_tasks"][1:]
        for task, path in ((first, "left.txt"), (second, "right.txt")):
            task["repo_candidate_group_id"] = None
            task["repo_scope"] = ["shared.txt" if conflict else path]
        downstream = dict(second)
        downstream.update(repo_id="child-c", repo_title="Downstream", repo_depends_on=["child-a", "child-b"],
                          repo_scope=["total.txt"], repo_acceptance=["check:check-c"])
        plan["repo_tasks"].append(downstream)
        save_repo_plan(self.root, plan)
        if conflict:
            (self.root / "shared.txt").write_text("base\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "dependency graph"], cwd=self.root, check=True)

    def _complete_product(self, claim: dict, path: str, content: str, check_id: str) -> None:
        workspace = Path(claim["repo_workspace_path"])
        (workspace / path).write_text(content)
        subprocess.run(["git", "add", path], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", "checked product"], cwd=workspace, check=True)
        command = (sys.executable, "-c", f"from pathlib import Path; assert Path({path!r}).read_text() == {content!r}")
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment",
                   side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            result = execute_repo_attempt(self.scheduler, claim, repo_agent_id=claim["repo_agent_id"],
                                          checks=(RepoCheckSpec(check_id, command),))
        self.assertEqual(result.repo_status, "delivered")

    def test_dependency_outputs_form_the_downstream_baseline(self) -> None:
        self._configure_dependencies()
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        self._complete_product(first, "left.txt", "19\n", "check-a")
        self._complete_product(second, "right.txt", "23\n", "check-b")
        claimed = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-c")
        workspace = Path(claimed["repo_workspace_path"])
        self.assertEqual((workspace / "left.txt").read_text(), "19\n")
        self.assertEqual((workspace / "right.txt").read_text(), "23\n")
        self.assertEqual(repo_snapshot(workspace)["repo_head_revision"], claimed["repo_base_revision"])
        self._complete_product(claimed, "total.txt", "42\n", "check-c")
        changed = subprocess.check_output(["git", "diff", "--name-only", claimed["repo_base_revision"], "HEAD"], cwd=workspace, text=True)
        self.assertEqual(changed.splitlines(), ["total.txt"])
        self.assertFalse((self.root / "left.txt").exists())

    def test_dependency_conflict_blocks_and_preserves_worktrees(self) -> None:
        self._configure_dependencies(conflict=True)
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        self._complete_product(first, "shared.txt", "left\n", "check-a")
        self._complete_product(second, "shared.txt", "right\n", "check-b")
        claimed = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-c")
        self.assertEqual(claimed["repo_status"], "blocked")
        self.assertTrue(claimed["repo_blocker"])
        for item in (first, second, claimed):
            self.assertTrue(Path(item["repo_workspace_path"]).is_dir())
        state = self.scheduler.inspect()
        self.assertFalse(any(lease["repo_status"] == "active" for lease in state["repo_leases"]))
        self.assertEqual(next(task["repo_status"] for task in state["repo_plan"]["repo_tasks"] if task["repo_id"] == "child-c"), "blocked")
        self.assertEqual((self.root / "shared.txt").read_text(), "base\n")

    def test_stale_dependency_is_rejected_before_creating_an_attempt(self) -> None:
        self._configure_dependencies()
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        self._complete_product(first, "left.txt", "19\n", "check-a")
        self._complete_product(second, "right.txt", "23\n", "check-b")
        (Path(first["repo_workspace_path"]) / "left.txt").write_text("unchecked\n")
        with self.assertRaisesRegex(RepoSchedulerError, "stale|uncommitted"):
            self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-c")
        state = self.scheduler.inspect()
        self.assertFalse(any(attempt["repo_task_id"] == "child-c" for attempt in state["repo_attempts"]))
        self.assertFalse(any(lease["repo_status"] == "active" for lease in state["repo_leases"]))

    def test_replan_upstream_reopens_completed_downstream_evidence(self) -> None:
        self._configure_dependencies()
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        self._complete_product(first, "left.txt", "19\n", "check-a")
        self._complete_product(second, "right.txt", "23\n", "check-b")
        downstream = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-c")
        self._complete_product(downstream, "total.txt", "42\n", "check-c")
        self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_outcome": "revised upstream result"},)))
        state = self.scheduler.inspect()
        tasks = {task["repo_id"]: task for task in state["repo_plan"]["repo_tasks"]}
        self.assertEqual(tasks["child-c"]["repo_status"], "ready")
        attempt = next(attempt for attempt in state["repo_attempts"] if attempt["repo_attempt_id"] == downstream["repo_attempt_id"])
        self.assertIsNone(attempt["repo_evidence_digest"])
        self.assertFalse(attempt["repo_acceptance_passed"])
        self.assertEqual(tasks["child-b"]["repo_status"], "delivered")

    def test_replan_upstream_requires_handoff_of_active_downstream(self) -> None:
        self._configure_dependencies()
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        self._complete_product(first, "left.txt", "19\n", "check-a")
        self._complete_product(second, "right.txt", "23\n", "check-b")
        downstream = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-c")
        original_plan = (self.root / "agent/repo_project/repo-plan.json").read_bytes()
        with self.assertRaisesRegex(RepoSchedulerError, "active dependent"):
            self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_outcome": "revised upstream result"},)))
        self.assertEqual((self.root / "agent/repo_project/repo-plan.json").read_bytes(), original_plan)
        self.assertEqual(self.scheduler.resume(repo_agent_id="agent-cpu", repo_lease_id=downstream["repo_lease_id"])["repo_workspace_path"], downstream["repo_workspace_path"])

    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_claimed_attempt_executes_checks_and_closes_leaf(self, run_check) -> None:
        run_check.return_value = subprocess.CompletedProcess(["python3"], 0, "ok\n", "")
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        execution = execute_repo_attempt(
            self.scheduler,
            claim,
            repo_agent_id="agent-gpu",
            checks=(RepoCheckSpec("check-a", ("python3", "-c", "pass")),),
        )
        self.assertEqual(execution.repo_status, "delivered")
        self.assertEqual(execution.repo_execution.repo_evidence.repo_passed, True)
        self.assertEqual(execution.repo_challenge.repo_decision, "pass")
        findings_path = Path(claim["repo_workspace_path"]) / "agent" / "agent_tmp" / "harness" / "repo-findings.json"
        self.assertEqual(json.loads(findings_path.read_text(encoding="utf-8")), [])
        task = next(item for item in self.scheduler.inspect()["repo_plan"]["repo_tasks"] if item["repo_id"] == "child-a")
        self.assertEqual(task["repo_status"], "delivered")
        self.assertEqual(run_check.call_count, 1)

    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_failed_execution_requeues_without_active_lease(self, run_check) -> None:
        run_check.return_value = subprocess.CompletedProcess(["python3"], 1, "failed\n", "")
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        execution = execute_repo_attempt(
            self.scheduler,
            claim,
            repo_agent_id="agent-gpu",
            checks=(RepoCheckSpec("check-a", ("python3", "-c", "fail")),),
        )
        self.assertEqual(execution.repo_status, "ready")
        task = next(item for item in self.scheduler.inspect()["repo_plan"]["repo_tasks"] if item["repo_id"] == "child-a")
        self.assertEqual(task["repo_status"], "ready")
        self.assertFalse(any(item["repo_status"] == "active" for item in self.scheduler.inspect()["repo_leases"]))

    def test_handoff_reuses_complete_context(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        marker = Path(first["repo_workspace_path"]) / "unfinished.txt"
        marker.write_text("preserve\n", encoding="utf-8")
        handed = self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_reason="interrupted")
        self.assertEqual(handed["repo_status"], "ready")
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="zcode", repo_session_id="session-2", repo_capabilities=["gpu"])
        second = self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-a")
        self.assertEqual(second["repo_workspace_path"], first["repo_workspace_path"])
        self.assertTrue(marker.exists())

    def test_rebased_interrupted_attempt_updates_base_revision(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        old_base = first["repo_base_revision"]
        handed = self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_reason="interrupted")
        self.assertEqual(handed["repo_status"], "ready")
        probe = self.root / "probe.txt"
        probe.write_text("advanced root\n", encoding="utf-8")
        subprocess.run(["git", "add", "probe.txt"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "chore: advance root"], cwd=self.root, check=True)
        new_root_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()
        self.assertNotEqual(old_base, new_root_head)
        subprocess.run(["git", "rebase", new_root_head], cwd=first["repo_workspace_path"], check=True)
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="zcode", repo_session_id="session-2", repo_capabilities=["gpu"])
        second = self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-a", repo_refresh_baseline=True)
        self.assertEqual(second["repo_workspace_path"], first["repo_workspace_path"])
        self.assertEqual(second["repo_base_revision"], new_root_head)


    def _deliver_upstream_tasks_and_setup_child(self) -> tuple[dict[str, Any], str, str]:
        (self.root / "flake.nix").write_text("{ }\n", encoding="utf-8")
        subprocess.run(["git", "add", "flake.nix"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "chore: add flake.nix"], cwd=self.root, check=True)

        plan = load_repo_plan(self.root)
        plan["repo_tasks"].append({
            "repo_id": "child-c",
            "repo_title": "C",
            "repo_description": "",
            "repo_depends_on": ["child-a", "child-b"],
            "repo_status": "ready",
            "repo_task_kind": "execution",
            "repo_parent_task_id": "parent",
            "repo_candidate_group_id": None,
            "repo_priority": 3,
            "repo_required_capabilities": ["gpu"],
            "repo_acceptance": ["check:check-c"],
            "repo_scope": ["rocm/child_c.txt"],
        })
        save_repo_plan(self.root, plan)

        commits = []
        for task_id, agent_id, suffix in (("child-a", "agent-gpu", "a"), ("child-b", "agent-cpu", "b")):
            claim = self.scheduler.claim(repo_agent_id=agent_id, repo_task_id=task_id)
            workspace = Path(claim["repo_workspace_path"])
            relative = f"runtime/dep_{suffix}.txt"
            workspace.joinpath("runtime").mkdir(parents=True, exist_ok=True)
            workspace.joinpath(relative).write_text(f"dep_{suffix}\n", encoding="utf-8")
            subprocess.run(["git", "add", relative], cwd=workspace, check=True)
            subprocess.run(["git", "commit", "-qm", f"dependency {suffix}"], cwd=workspace, check=True)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
            digest = self.write_evidence(str(workspace), f"check-{suffix}", repo_base_revision=claim["repo_base_revision"])
            self.scheduler.progress(repo_agent_id=agent_id, repo_lease_id=claim["repo_lease_id"],
                                    repo_commit=commit, repo_acceptance_passed=True, repo_evidence_digest=digest)
            self.scheduler.sync_lifecycle(repo_agent_id=agent_id, repo_lease_id=claim["repo_lease_id"],
                                          repo_task_id=task_id, repo_status="checking")
            self.scheduler.sync_lifecycle(repo_agent_id=agent_id, repo_lease_id=claim["repo_lease_id"],
                                          repo_task_id=task_id, repo_status="delivered", repo_commit=commit)
            commits.append(commit)
        first_c = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-c")
        return first_c, *commits

    def test_handoff_reclaim_preserves_dependency_baseline_and_empty_diff(self) -> None:
        first_c, commit_a, commit_b = self._deliver_upstream_tasks_and_setup_child()
        ws_c = Path(first_c["repo_workspace_path"])
        diff0 = subprocess.check_output(["git", "diff", "--name-only", first_c["repo_base_revision"], "HEAD"], cwd=ws_c, text=True).strip()
        self.assertEqual(diff0, "")
        self.assertTrue((ws_c / "runtime" / "dep_a.txt").is_file())
        self.assertTrue((ws_c / "runtime" / "dep_b.txt").is_file())
        self.assertEqual(first_c["repo_shell_profile"], "rocm")
        self.assertTrue(first_c["repo_flake_revision"])
        self.assertTrue(first_c["repo_environment_digest"])

        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first_c["repo_lease_id"], repo_reason="interrupted")
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="codex", repo_session_id="session-gpu-2", repo_capabilities=["gpu"])
        second_c = self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-c")

        self.assertEqual(second_c["repo_base_revision"], first_c["repo_base_revision"])
        diff1 = subprocess.check_output(["git", "diff", "--name-only", second_c["repo_base_revision"], "HEAD"], cwd=ws_c, text=True).strip()
        self.assertEqual(diff1, "")
        self.assertEqual(second_c["repo_workspace_path"], first_c["repo_workspace_path"])
        self.assertEqual(second_c["repo_shell_profile"], "rocm")
        self.assertEqual(second_c["repo_shell_profile"], first_c["repo_shell_profile"])
        self.assertEqual(second_c["repo_flake_revision"], first_c["repo_flake_revision"])
        self.assertEqual(second_c["repo_environment_digest"], first_c["repo_environment_digest"])

    def test_handoff_reclaim_with_child_edits_preserves_only_own_diff(self) -> None:
        first_c, commit_a, commit_b = self._deliver_upstream_tasks_and_setup_child()
        ws_c = Path(first_c["repo_workspace_path"])
        (ws_c / "rocm").mkdir(parents=True, exist_ok=True)
        (ws_c / "rocm" / "child_c.txt").write_text("child_c implementation\n", encoding="utf-8")
        subprocess.run(["git", "add", "rocm/child_c.txt"], cwd=ws_c, check=True)
        subprocess.run(["git", "commit", "-m", "feat: child_c"], cwd=ws_c, check=True)

        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first_c["repo_lease_id"], repo_reason="interrupted")
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="codex", repo_session_id="session-gpu-2", repo_capabilities=["gpu"])
        second_c = self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-c")

        self.assertEqual(second_c["repo_base_revision"], first_c["repo_base_revision"])
        diff = subprocess.check_output(["git", "diff", "--name-only", second_c["repo_base_revision"], "HEAD"], cwd=ws_c, text=True).strip()
        self.assertEqual(diff, "rocm/child_c.txt")
        self.assertEqual(second_c["repo_shell_profile"], "rocm")
        self.assertEqual(second_c["repo_shell_profile"], first_c["repo_shell_profile"])
        self.assertEqual(second_c["repo_flake_revision"], first_c["repo_flake_revision"])
        self.assertEqual(second_c["repo_environment_digest"], first_c["repo_environment_digest"])

    def test_merge_new_main_preserves_child_implementation_in_diff(self) -> None:
        first_c, commit_a, commit_b = self._deliver_upstream_tasks_and_setup_child()
        ws_c = Path(first_c["repo_workspace_path"])
        (ws_c / "rocm").mkdir(parents=True, exist_ok=True)
        (ws_c / "rocm" / "child_c.txt").write_text("child_c implementation\n", encoding="utf-8")
        subprocess.run(["git", "add", "rocm/child_c.txt"], cwd=ws_c, check=True)
        subprocess.run(["git", "commit", "-m", "feat: child_c"], cwd=ws_c, check=True)

        probe = self.root / "probe.txt"
        probe.write_text("advanced root\n", encoding="utf-8")
        subprocess.run(["git", "add", "probe.txt"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "chore: advance root"], cwd=self.root, check=True)
        new_main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()

        subprocess.run(["git", "merge", "--no-ff", "--no-edit", new_main], cwd=ws_c, check=True)

        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first_c["repo_lease_id"], repo_reason="interrupted")
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="codex", repo_session_id="session-gpu-2", repo_capabilities=["gpu"])
        second_c = self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-c", repo_refresh_baseline=True)

        diff = subprocess.check_output(["git", "diff", "--name-only", second_c["repo_base_revision"], "HEAD"], cwd=ws_c, text=True).strip().splitlines()
        self.assertEqual(diff, ["rocm/child_c.txt"])
        self.assertEqual(second_c["repo_shell_profile"], "rocm")
        self.assertEqual(second_c["repo_flake_revision"], new_main)
        self.assertTrue(second_c["repo_environment_digest"])


    def _exercise_consecutive_reclaim(self, *, child_edits: bool):
        claim, _, _ = self._deliver_upstream_tasks_and_setup_child()
        workspace = Path(claim["repo_workspace_path"])
        if child_edits:
            workspace.joinpath("rocm").mkdir(parents=True)
            workspace.joinpath("rocm/child_c.txt").write_text("implementation\n")
            subprocess.run(["git", "add", "rocm/child_c.txt"], cwd=workspace, check=True)
            subprocess.run(["git", "commit", "-qm", "child implementation"], cwd=workspace, check=True)
        self.root.joinpath("probe.txt").write_text("main advances\n")
        subprocess.run(["git", "add", "probe.txt"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "main update"], cwd=self.root, check=True)
        main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        subprocess.run(["git", "merge", "--no-ff", "--no-edit", main], cwd=workspace, check=True, capture_output=True)
        refreshed = None
        for number in (2, 3):
            self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=claim["repo_lease_id"], repo_reason="handoff")
            claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-c",
                                         repo_refresh_baseline=number == 2)
            self.assertEqual(claim["repo_attempt_number"], number)
            self.assertEqual(claim["repo_shell_profile"], "rocm")
            self.assertEqual(claim["repo_flake_revision"], main)
            self.assertTrue(claim["repo_environment_digest"])
            if refreshed is not None:
                for key in ("repo_base_revision", "repo_baseline_inputs", "repo_environment_digest"):
                    self.assertEqual(claim[key], refreshed[key])
            refreshed = claim
            changed = subprocess.check_output(["git", "diff", "--name-only", claim["repo_base_revision"], "HEAD"],
                                              cwd=workspace, text=True).splitlines()
            self.assertEqual(changed, ["rocm/child_c.txt"] if child_edits else [])
        return claim, workspace

    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_consecutive_reclaim_with_child_edits_preserves_reconstructed_baseline_and_diff(self, run_check) -> None:
        run_check.return_value = subprocess.CompletedProcess(["python3"], 0, "ok\n", "")
        claim, workspace = self._exercise_consecutive_reclaim(child_edits=True)
        workspace.joinpath("compiler").mkdir()
        workspace.joinpath("compiler/out_of_scope.txt").write_text("out of scope\n")
        subprocess.run(["git", "add", "compiler/out_of_scope.txt"], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", "out of scope"], cwd=workspace, check=True)
        execution = execute_repo_attempt(self.scheduler, claim, repo_agent_id="agent-gpu",
                                        checks=(RepoCheckSpec("check-c", ("python3", "-c", "pass")),))
        self.assertNotEqual(execution.repo_status, "delivered")
        self.assertTrue(any(f.repo_id.startswith("MF-BOUNDARY") and f.repo_severity == "blocking"
                            for f in execution.repo_challenge.repo_findings))

    def test_consecutive_reclaim_without_child_edits_preserves_reconstructed_baseline_and_empty_diff(self) -> None:
        self._exercise_consecutive_reclaim(child_edits=False)

    def test_rebase_without_dependency_provenance_explicitly_blocked(self) -> None:
        first_c, commit_a, commit_b = self._deliver_upstream_tasks_and_setup_child()
        ws_c = Path(first_c["repo_workspace_path"])
        (ws_c / "rocm").mkdir(parents=True, exist_ok=True)
        (ws_c / "rocm" / "child_c.txt").write_text("child_c implementation\n", encoding="utf-8")
        subprocess.run(["git", "add", "rocm/child_c.txt"], cwd=ws_c, check=True)
        subprocess.run(["git", "commit", "-m", "feat: child_c"], cwd=ws_c, check=True)

        probe = self.root / "probe.txt"
        probe.write_text("advanced root\n", encoding="utf-8")
        subprocess.run(["git", "add", "probe.txt"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "chore: advance root"], cwd=self.root, check=True)
        new_main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()

        # A real rebase rewrites the dependency commits, preserving their files
        # but losing the exact accepted ancestry.
        subprocess.run(["git", "rebase", new_main], cwd=ws_c, check=True, capture_output=True)
        self.assertTrue((ws_c / "runtime/dep_a.txt").is_file())
        self.assertTrue((ws_c / "runtime/dep_b.txt").is_file())
        self.assertNotEqual(subprocess.run(["git", "merge-base", "--is-ancestor", commit_a, "HEAD"], cwd=ws_c).returncode, 0)

        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first_c["repo_lease_id"], repo_reason="interrupted")
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="codex", repo_session_id="session-gpu-2", repo_capabilities=["gpu"])
        with self.assertRaisesRegex(RepoSchedulerError, "unverified dependency provenance"):
            self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-c", repo_refresh_baseline=True)


    def test_rebase_after_main_update_refreshes_baseline_and_preserves_dependencies(self) -> None:
        first_c, commit_a, commit_b = self._deliver_upstream_tasks_and_setup_child()
        ws_c = Path(first_c["repo_workspace_path"])
        (ws_c / "rocm").mkdir(parents=True, exist_ok=True)
        (ws_c / "rocm" / "child_c.txt").write_text("child_c implementation\n", encoding="utf-8")
        subprocess.run(["git", "add", "rocm/child_c.txt"], cwd=ws_c, check=True)
        subprocess.run(["git", "commit", "-m", "feat: child_c"], cwd=ws_c, check=True)

        probe = self.root / "probe.txt"
        probe.write_text("advanced root\n", encoding="utf-8")
        subprocess.run(["git", "add", "probe.txt"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "chore: advance root"], cwd=self.root, check=True)
        subprocess.run(["git", "merge", "--no-ff", "--no-edit", commit_a], cwd=self.root, check=True)
        subprocess.run(["git", "merge", "--no-ff", "--no-edit", commit_b], cwd=self.root, check=True)
        new_main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()

        subprocess.run(["git", "rebase", new_main], cwd=ws_c, check=True)

        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first_c["repo_lease_id"], repo_reason="interrupted")
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="codex", repo_session_id="session-gpu-2", repo_capabilities=["gpu"])
        second_c = self.scheduler.claim(repo_agent_id="agent-gpu-2", repo_task_id="child-c", repo_refresh_baseline=True)

        self.assertEqual(second_c["repo_base_revision"], new_main)
        self.assertTrue((ws_c / "runtime" / "dep_a.txt").is_file())
        self.assertTrue((ws_c / "runtime" / "dep_b.txt").is_file())
        diff = subprocess.check_output(["git", "diff", "--name-only", second_c["repo_base_revision"], "HEAD"], cwd=ws_c, text=True).strip()
        self.assertEqual(diff, "rocm/child_c.txt")
        self.assertEqual(second_c["repo_shell_profile"], "rocm")
        self.assertEqual(second_c["repo_flake_revision"], new_main)
        self.assertTrue(second_c["repo_environment_digest"])


    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_out_of_scope_edit_intercepted_by_challenge(self, run_check) -> None:
        run_check.return_value = subprocess.CompletedProcess(["python3"], 0, "ok\n", "")
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        workspace = Path(claim["repo_workspace_path"])
        (workspace / "compiler").mkdir(parents=True, exist_ok=True)
        (workspace / "compiler" / "out_of_scope.txt").write_text("out of scope\n", encoding="utf-8")
        subprocess.run(["git", "add", "compiler/out_of_scope.txt"], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-m", "chore: out of scope edit"], cwd=workspace, check=True)

        execution = execute_repo_attempt(
            self.scheduler,
            claim,
            repo_agent_id="agent-gpu",
            checks=(RepoCheckSpec("check-a", ("python3", "-c", "pass")),),
        )
        self.assertNotEqual(execution.repo_challenge.repo_decision, "pass")
        boundary_findings = [f for f in execution.repo_challenge.repo_findings if f.repo_id.startswith("MF-BOUNDARY")]
        self.assertTrue(len(boundary_findings) > 0)
        self.assertEqual(boundary_findings[0].repo_severity, "blocking")
        self.assertNotEqual(execution.repo_status, "delivered")

    def test_candidate_convergence_keeps_loser_diagnostics(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        first_digest = self.write_evidence(first["repo_workspace_path"], "check-a")
        second_digest = self.write_evidence(second["repo_workspace_path"], "check-b")
        self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=first_digest, repo_evidence_completeness=2)
        self.scheduler.progress(repo_agent_id="agent-cpu", repo_lease_id=second["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=second_digest, repo_evidence_completeness=1)
        self.scheduler.sync_lifecycle(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_task_id="child-a", repo_status="checking")
        self.scheduler.sync_lifecycle(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_task_id="child-a", repo_status="delivered")
        self.scheduler.sync_lifecycle(repo_agent_id="agent-cpu", repo_lease_id=second["repo_lease_id"], repo_task_id="child-b", repo_status="checking")
        self.scheduler.sync_lifecycle(repo_agent_id="agent-cpu", repo_lease_id=second["repo_lease_id"], repo_task_id="child-b", repo_status="delivered")
        result = _select_candidates(self.scheduler, repo_candidate_group_id="group-a")
        self.assertEqual(result["repo_winner_task_id"], "child-a")
        self.assertEqual(next(task["repo_status"] for task in self.scheduler.inspect()["repo_plan"]["repo_tasks"] if task["repo_id"] == "parent"), "checking")
        state = self.scheduler.inspect()
        statuses = {item["repo_task_id"]: item["repo_candidate_status"] for item in state["repo_attempts"]}
        self.assertEqual(statuses["child-a"], "selected")
        self.assertEqual(statuses["child-b"], "superseded")
        self.assertEqual({item["repo_evidence_completeness"] for item in state["repo_attempts"]}, {1})
        with self.assertRaisesRegex(RepoSchedulerError, "guarded integration"):
            self.scheduler._cleanup(repo_attempt_id=result["repo_winner_attempt_id"])
        self.assertTrue(Path(first["repo_workspace_path"]).is_dir())

    def test_cleanup_of_old_attempt_preserves_shared_handoff_worktree(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_reason="switch")
        second = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.assertEqual(first["repo_workspace_path"], second["repo_workspace_path"])
        # A completed historical row still must not authorize deleting a path
        # now reused by another active or interrupted attempt.
        with closing(self.scheduler._connect()) as connection:
            connection.execute("UPDATE repo_attempts SET repo_status = 'completed' WHERE repo_attempt_id = ?",
                               (first["repo_attempt_id"],))
            connection.commit()
        with self.assertRaisesRegex(RepoSchedulerError, "active or recoverable"):
            self.scheduler._cleanup(repo_attempt_id=first["repo_attempt_id"])
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=second["repo_lease_id"], repo_reason="pause")
        with self.assertRaisesRegex(RepoSchedulerError, "active or recoverable"):
            self.scheduler._cleanup(repo_attempt_id=first["repo_attempt_id"])
        self.assertTrue(Path(first["repo_workspace_path"]).is_dir())

    def test_reconcile_blocks_parent_after_integration_process_disappears(self) -> None:
        plan = load_repo_plan(self.root)
        next(item for item in plan["repo_tasks"] if item["repo_id"] == "parent")["repo_status"] = "checking"
        save_repo_plan(self.root, plan)
        integration_path = self.root / "agent/agent_tmp/integrations/stale-parent"
        with closing(self.scheduler._connect()) as connection:
            self.scheduler._event(
                connection,
                "parent-integration-started",
                {"repo_workspace_path": str(integration_path), "repo_integration_id": "stale-parent",
                 "repo_process_id": 999999999, "repo_contract_digest": "stale"},
                task_id="parent",
            )
            connection.commit()
        repairs = self.scheduler.reconcile()["repo_repairs"]
        self.assertTrue(any(item["repo_action"] == "stale-integration-to-blocked" for item in repairs))
        current = load_repo_plan(self.root)
        self.assertEqual(next(item for item in current["repo_tasks"] if item["repo_id"] == "parent")["repo_status"], "blocked")

    def test_proposal_rejects_missing_dependency(self) -> None:
        with self.assertRaises(Exception):
            self.scheduler.propose(repo_parent_task_id="parent", repo_candidate_group_id="group-b", repo_title="Invalid", repo_description="bad", repo_depends_on=["missing"])

    def test_expired_lease_requeues_task(self) -> None:
        scheduler = RepoScheduler(self.root, lease_seconds=10, max_failed_attempts=3)
        first = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a", repo_now=100.0)
        self.assertTrue(first["repo_lease_id"])
        scheduler.heartbeat(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_now=105.0)
        second = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a", repo_now=200.0)
        self.assertEqual(second["repo_task_id"], "child-a")
        self.assertEqual(second["repo_attempt_number"], 2)

    def test_concurrent_claim_only_one_agent_wins(self) -> None:
        self.scheduler.register(repo_agent_id="agent-gpu-2", repo_adapter="deepseek-harness", repo_session_id="session-2", repo_capabilities=["gpu"])

        def claim(agent_id: str) -> str:
            try:
                return self.scheduler.claim(repo_agent_id=agent_id, repo_task_id="child-a")["repo_lease_id"]
            except RepoSchedulerError:
                return "blocked"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(claim, ("agent-gpu", "agent-gpu-2")))
        self.assertEqual(sum(item != "blocked" for item in outcomes), 1)
        active = [item for item in self.scheduler.inspect()["repo_leases"] if item["repo_status"] == "active"]
        self.assertEqual(len(active), 1)

    def test_unverified_or_stale_evidence_is_rejected(self) -> None:
        claimed = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        with self.assertRaisesRegex(RepoSchedulerError, "persisted repo-evidence"):
            self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest="invented")
        digest = self.write_evidence(claimed["repo_workspace_path"], "check-a")
        (Path(claimed["repo_workspace_path"]) / "changed.txt").write_text("after check\n", encoding="utf-8")
        with self.assertRaisesRegex(RepoSchedulerError, "stale"):
            self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=digest)

    def test_open_fatal_finding_rejects_acceptance(self) -> None:
        claimed = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        digest = self.write_evidence(claimed["repo_workspace_path"], "check-a")
        findings_path = Path(claimed["repo_workspace_path"]) / "agent" / "agent_tmp" / "harness" / "repo-findings.json"
        fatal = RepoFinding("fatal-1", "fatal", "correctness", "Unresolved failure", ("check-a",), "Repair it")
        findings_path.write_text(json.dumps([fatal.to_dict()]), encoding="utf-8")
        with self.assertRaisesRegex(RepoSchedulerError, "blocking findings"):
            self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=digest)
        resolved = RepoFinding("fatal-1", "fatal", "correctness", "Resolved failure", ("check-a",), "", "resolved")
        findings_path.write_text(json.dumps([resolved.to_dict()]), encoding="utf-8")
        progress = self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=digest)
        self.assertEqual(progress["repo_status"], "active")

    def test_accept_waits_for_all_candidates(self) -> None:
        claimed = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        digest = self.write_evidence(claimed["repo_workspace_path"], "check-a")
        self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=digest)
        self.scheduler.sync_lifecycle(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_task_id="child-a", repo_status="checking")
        self.scheduler.sync_lifecycle(repo_agent_id="agent-gpu", repo_lease_id=claimed["repo_lease_id"], repo_task_id="child-a", repo_status="delivered")
        with self.assertRaisesRegex(RepoSchedulerError, "all candidates must finish"):
            _select_candidates(self.scheduler, repo_candidate_group_id="group-a")

    def test_failed_candidate_does_not_block_winner(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        second = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        digest = self.write_evidence(first["repo_workspace_path"], "check-a")
        self.scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_acceptance_passed=True, repo_evidence_digest=digest)
        self.scheduler.sync_lifecycle(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_task_id="child-a", repo_status="checking")
        self.scheduler.sync_lifecycle(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_task_id="child-a", repo_status="delivered")
        self.scheduler.release(repo_agent_id="agent-cpu", repo_lease_id=second["repo_lease_id"], repo_outcome="abandoned")
        result = _select_candidates(self.scheduler, repo_candidate_group_id="group-a", repo_winner_task_id="child-a")
        self.assertEqual(result["repo_winner_task_id"], "child-a")

    def test_expiry_does_not_consume_failed_execution_budget(self) -> None:
        scheduler = RepoScheduler(self.root, lease_seconds=10, max_failed_attempts=1)
        scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a", repo_now=100.0)
        scheduler.inspect()
        task = next(item for item in scheduler.inspect()["repo_plan"]["repo_tasks"] if item["repo_id"] == "child-a")
        self.assertEqual(task["repo_status"], "ready")

    def test_claim_context_failure_preserves_plan_and_removes_new_worktree(self) -> None:
        with patch.object(self.scheduler, "_write_context", side_effect=OSError("context write failed")):
            with self.assertRaisesRegex(OSError, "context write failed"):
                self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        state = self.scheduler.inspect()
        task = next(item for item in state["repo_plan"]["repo_tasks"] if item["repo_id"] == "child-a")
        self.assertEqual(task["repo_status"], "ready")
        self.assertEqual(state["repo_attempts"], [])
        worktrees = subprocess.check_output(["git", "worktree", "list", "--porcelain"], cwd=self.root, text=True)
        self.assertEqual(worktrees.count("worktree "), 1)
        refs = subprocess.check_output(["git", "for-each-ref", "refs/heads/agent/child-a/"], cwd=self.root, text=True)
        self.assertEqual(refs, "")

    def test_failed_claim_keeps_branch_that_advanced(self) -> None:
        advanced = {}

        def fail_after_commit(workspace, values):
            commit = subprocess.check_output(
                ["git", "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "preserved work"],
                cwd=workspace, text=True).strip()
            branch = subprocess.check_output(["git", "symbolic-ref", "HEAD"], cwd=workspace, text=True).strip()
            subprocess.run(["git", "update-ref", branch, commit], cwd=workspace, check=True)
            advanced.update(branch=branch, commit=commit)
            raise OSError("context write failed")

        with patch.object(self.scheduler, "_write_context", side_effect=fail_after_commit):
            with self.assertRaisesRegex(OSError, "context write failed"):
                self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.assertEqual(subprocess.check_output(["git", "rev-parse", advanced["branch"]],
                                                cwd=self.root, text=True).strip(), advanced["commit"])
        self.assertEqual(self.scheduler.inspect()["repo_attempts"], [])

    def test_branch_limit_counts_orphan_refs_without_spending_attempts(self) -> None:
        for index in range(3):
            subprocess.run(["git", "branch", f"agent/child-a/attempt-retained-{index}"], cwd=self.root, check=True)
        before = self.scheduler.inspect()
        with self.assertRaisesRegex(RepoSchedulerError, "retains 3 attempt branches; limit is 3"):
            self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        after = self.scheduler.inspect()
        self.assertEqual(after["repo_attempts"], before["repo_attempts"])
        self.assertEqual(after["repo_leases"], before["repo_leases"])
        self.assertEqual(after["repo_plan"], before["repo_plan"])
        self.assertFalse((self.root / "agent/agent_tmp/worktrees/child-a").exists())
        self.assertEqual(after["repo_defaults"]["repo_max_attempt_branches_per_task"], 3)
        other = self.scheduler.claim(repo_agent_id="agent-cpu", repo_task_id="child-b")
        self.assertEqual(other["repo_task_id"], "child-b")

    def test_branch_limit_spans_contracts_preserving_failed_evidence(self) -> None:
        scheduler = RepoScheduler(self.root, max_failed_attempts=1)
        evidence_files = {}
        for index in range(3):
            claim = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
            execution = execute_repo_attempt(scheduler, claim, repo_agent_id="agent-gpu",
                checks=(RepoCheckSpec("check-a", (sys.executable, "-c", "raise SystemExit(1)")),))
            self.assertEqual(execution.repo_status, "blocked")
            evidence = Path(claim["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json"
            evidence_files[evidence] = evidence.read_bytes()
            scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=(
                {"repo_id": "child-a", "repo_outcome": f"Fixture outcome {index + 1}"},)))
        before = scheduler.inspect()
        self.assertEqual(len(before["repo_attempts"]), 3)
        self.assertEqual(len({row["repo_branch"] for row in before["repo_attempts"]}), 3)
        self.assertTrue(all(row["repo_status"] == "failed" for row in before["repo_attempts"]))
        with self.assertRaisesRegex(RepoSchedulerError, "limit is 3 across all contracts"):
            scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        after = scheduler.inspect()
        self.assertEqual(after["repo_attempts"], before["repo_attempts"])
        self.assertEqual(after["repo_plan"], before["repo_plan"])
        for path, raw in evidence_files.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_attempt_budget_changes_only_with_task_contract(self) -> None:
        scheduler = RepoScheduler(self.root, lease_seconds=10, max_failed_attempts=1)
        first = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        execution = execute_repo_attempt(scheduler, first, repo_agent_id="agent-gpu",
            checks=(RepoCheckSpec("check-a", (sys.executable, "-c", "raise SystemExit(1)")),))
        self.assertEqual(execution.repo_status, "blocked")
        before = scheduler.inspect()["repo_plan"]["repo_plan_revision"]
        unrelated = scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-b", "repo_priority": 9},)))
        self.assertEqual(unrelated["repo_plan_revision"], before + 1)
        with self.assertRaises(RepoSchedulerError):
            scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        # Bumping validation revision alone, updating description, or changing priority must NOT change contract digest or reset budget
        task_a_before = next(t for t in scheduler.inspect()["repo_plan"]["repo_tasks"] if t["repo_id"] == "child-a")
        digest_before = repo_task_contract_digest(self.root, task_a_before)
        scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_validation_revision": 2, "repo_priority": 10, "repo_description": "Updated description"},)))
        task_a_after = next(t for t in scheduler.inspect()["repo_plan"]["repo_tasks"] if t["repo_id"] == "child-a")
        digest_after = repo_task_contract_digest(self.root, task_a_after)
        self.assertEqual(digest_before, digest_after)
        with self.assertRaises(RepoSchedulerError):
            scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_outcome": "A revised product outcome"},)))
        second = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.assertNotEqual(first["repo_attempt_id"], second["repo_attempt_id"])
        attempts = scheduler.inspect()["repo_attempts"]
        self.assertEqual(len([item for item in attempts if item["repo_task_id"] == "child-a"]), 2)
        self.assertEqual(next(item for item in attempts if item["repo_attempt_id"] == second["repo_attempt_id"])["repo_attempt_number"], 1)
        self.assertTrue(Path(first["repo_workspace_path"]).is_dir())

    def test_ten_handoffs_preserve_baseline_without_consuming_failure_budget(self) -> None:
        scheduler = RepoScheduler(self.root, max_failed_attempts=1)
        first = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        # Legacy excess refs must not block reuse, or permit more branches.
        for index in range(3):
            subprocess.run(["git", "branch", f"agent/child-a/attempt-retained-{index}"], cwd=self.root, check=True)
        claim = first
        marker = Path(first["repo_workspace_path"]) / "unfinished.txt"
        marker.write_text("preserved dirty work\n")
        for number in range(10):
            scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=claim["repo_lease_id"], repo_reason="switch worker")
            claim = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
            self.assertEqual(claim["repo_base_revision"], first["repo_base_revision"])
            self.assertEqual(claim["repo_baseline_inputs"], first["repo_baseline_inputs"])
            self.assertEqual(claim["repo_workspace_path"], first["repo_workspace_path"])
            self.assertEqual(claim["repo_branch"], first["repo_branch"])
        self.assertEqual(claim["repo_attempt_number"], 11)
        self.assertEqual(marker.read_text(), "preserved dirty work\n")
        refs = subprocess.check_output(["git", "for-each-ref", "--format=%(refname)", "refs/heads/agent/child-a/"],
                                       cwd=self.root, text=True).splitlines()
        self.assertEqual(len(refs), 4)

    def test_expiry_after_recorded_failure_still_consumes_failure_budget(self) -> None:
        scheduler = RepoScheduler(self.root, max_failed_attempts=1)
        claim = scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        workspace = Path(claim["repo_workspace_path"])
        bundle = aggregate_repo_evidence([RepoCheckResult("check-a", ("false",), "failed", 1)],
                                         repo_base_revision=claim["repo_base_revision"])
        path = workspace.joinpath("agent/agent_tmp/harness/repo-evidence.json")
        path.write_text(json.dumps(bundle.to_dict()))
        scheduler.progress(repo_agent_id="agent-gpu", repo_lease_id=claim["repo_lease_id"],
                           repo_acceptance_passed=False, repo_evidence_digest=bundle.repo_digest)
        with closing(scheduler._connect()) as connection:
            connection.execute("UPDATE repo_leases SET repo_expires_at = 0")
        state = scheduler.inspect()
        self.assertEqual(state["repo_attempts"][0]["repo_status"], "failed")
        self.assertEqual(next(task["repo_status"] for task in state["repo_plan"]["repo_tasks"] if task["repo_id"] == "child-a"), "blocked")

    def test_normal_reclaim_keeps_baseline_until_explicit_refresh(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_reason="pause")
        (self.root / "probe.txt").write_text("new main\n")
        subprocess.run(["git", "add", "probe.txt"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "main advances"], cwd=self.root, check=True)
        new_main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        subprocess.run(["git", "merge", "--no-ff", "--no-edit", new_main], cwd=first["repo_workspace_path"], check=True, capture_output=True)
        second = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.assertEqual(second["repo_base_revision"], first["repo_base_revision"])
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=second["repo_lease_id"], repo_reason="refresh requested")
        third = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a", repo_refresh_baseline=True)
        self.assertEqual(third["repo_base_revision"], new_main)

    def test_replan_rejects_active_edits_and_reopens_delivered_evidence(self) -> None:
        claimed = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        with self.assertRaisesRegex(RepoSchedulerError, "active lease"):
            self.scheduler.replan(RepoPlanPatch("parent", repo_remove_task_ids=("child-a",)))
        with self.assertRaisesRegex(RepoSchedulerError, "active task"):
            self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_acceptance": ["check:new"]},)))
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", return_value=subprocess.CompletedProcess(["python3"], 0, "ok\n", "")):
            execution = execute_repo_attempt(
                self.scheduler,
                claimed,
                repo_agent_id="agent-gpu",
                checks=(RepoCheckSpec("check-a", ("python3", "-c", "pass")),),
            )
        self.assertEqual(execution.repo_status, "delivered")
        result = self.scheduler.replan(RepoPlanPatch(
            "parent",
            repo_update_tasks=({"repo_id": "child-a", "repo_acceptance": ["check:new"]},),
            repo_reason="acceptance changed",
        ))
        self.assertEqual(result["repo_status"], "replanned")
        plan_task = next(item for item in result["repo_plan"]["repo_tasks"] if item["repo_id"] == "child-a")
        self.assertEqual(plan_task["repo_status"], "ready")
        attempt = next(item for item in self.scheduler.inspect()["repo_attempts"] if item["repo_task_id"] == "child-a")
        self.assertIsNone(attempt["repo_evidence_digest"])
        self.assertTrue(any(event["repo_event_type"] == "evidence-invalidated" for event in self.scheduler.inspect()["repo_events"]))

    def test_v3_migration_preserves_history_and_recounts_only_product_failures(self) -> None:
        for task_id, agent_id, count in (("child-a", "agent-gpu", 2), ("child-b", "agent-cpu", 3)):
            for _ in range(count):
                claim = self.scheduler.claim(repo_agent_id=agent_id, repo_task_id=task_id)
                with patch("agent.repo_engine.repo_executor.run_repo_in_environment", return_value=subprocess.CompletedProcess(["false"], 1, "failed\n", "")):
                    execute_repo_attempt(self.scheduler, claim, repo_agent_id=agent_id,
                                         checks=(RepoCheckSpec("check-a" if task_id == "child-a" else "check-b", ("false",)),))
        interrupted = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=interrupted["repo_lease_id"],
                               repo_reason="execution-error: conflicting check measurement: benchmark")
        plan = load_repo_plan(self.root)
        for task in plan["repo_tasks"][1:]:
            task["repo_status"] = "blocked"
        save_repo_plan(self.root, plan)
        with closing(sqlite3.connect(self.scheduler.database_path)) as connection:
            with connection:
                connection.execute("UPDATE repo_attempts SET repo_status = 'interrupted' WHERE repo_status = 'failed'")
                self.scheduler._event(connection, "attempt-limit", {"repo_limit": 3}, task_id="child-a")
                self.scheduler._event(connection, "attempt-limit", {"repo_limit": 3}, task_id="child-b")
                connection.execute("ALTER TABLE repo_attempts DROP COLUMN repo_baseline_inputs_json")
                connection.execute("UPDATE repo_scheduler_meta SET repo_value = '3' WHERE repo_key = 'repo_schema_version'")
                events_before = connection.execute("SELECT COUNT(*) FROM repo_events").fetchone()[0]
        migrated = RepoScheduler(self.root)
        repairs = migrated.reconcile()["repo_repairs"]
        state = migrated.inspect()
        self.assertEqual(len(state["repo_attempts"]), 6)
        self.assertEqual(sum(item["repo_status"] == "failed" for item in state["repo_attempts"]), 5)
        self.assertEqual(next(item["repo_status"] for item in state["repo_attempts"] if item["repo_attempt_id"] == interrupted["repo_attempt_id"]), "interrupted")
        self.assertEqual({task["repo_id"]: task["repo_status"] for task in state["repo_plan"]["repo_tasks"][1:]}, {"child-a": "ready", "child-b": "blocked"})
        self.assertIn({"repo_task_id": "child-a", "repo_action": "resource-budget-to-ready"}, repairs)
        self.assertGreaterEqual(len(state["repo_events"]), events_before)
        self.assertTrue(Path(interrupted["repo_workspace_path"]).is_dir())
        with closing(sqlite3.connect(migrated.database_path)) as connection:
            version = connection.execute("SELECT repo_value FROM repo_scheduler_meta WHERE repo_key = 'repo_schema_version'").fetchone()[0]
            columns = {row[1] for row in connection.execute("PRAGMA table_info(repo_attempts)")}
        self.assertEqual(version, "5")
        self.assertIn("repo_baseline_inputs_json", columns)
        self.assertEqual(migrated.reconcile()["repo_repairs"], [])

    def test_unsupported_scheduler_schema_is_rejected(self) -> None:
        with closing(sqlite3.connect(self.scheduler.database_path)) as connection:
            with connection:
                connection.execute("UPDATE repo_scheduler_meta SET repo_value = '1' WHERE repo_key = 'repo_schema_version'")
        with self.assertRaisesRegex(RepoSchedulerError, "unsupported scheduler schema version: 1"):
            RepoScheduler(self.root)

    def test_invalid_replan_preserves_delivered_task_and_evidence(self) -> None:
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", return_value=subprocess.CompletedProcess(["python3"], 0, "ok\n", "")):
            execute_repo_attempt(self.scheduler, claim, repo_agent_id="agent-gpu", checks=(RepoCheckSpec("check-a", ("python3", "-c", "pass")),))
        plan_path = self.root / "agent/repo_project/repo-plan.json"
        original_plan = plan_path.read_bytes()
        original_attempts = self.scheduler.inspect()["repo_attempts"]
        with self.assertRaises(RepoPlanError):
            self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_depends_on": ["child-a"]},)))
        self.assertEqual(plan_path.read_bytes(), original_plan)
        self.assertEqual(self.scheduler.inspect()["repo_attempts"], original_attempts)
        self.assertFalse(any(item["repo_kind"] == "replan" for item in self.scheduler.inspect()["repo_mutations"]))

    def test_changing_checks_invalidates_delivered_attempt(self) -> None:
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", return_value=subprocess.CompletedProcess(["python3"], 0, "ok\n", "")):
            execute_repo_attempt(self.scheduler, claim, repo_agent_id="agent-gpu", checks=(RepoCheckSpec("check-a", ("python3", "-c", "pass")),))
        result = self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({
            "repo_id": "child-a", "repo_checks": [{"repo_id": "check-a", "repo_argv": ["python3", "-c", "print('new contract')"]}],
        },)))
        task_record = next(item for item in result["repo_plan"]["repo_tasks"] if item["repo_id"] == "child-a")
        self.assertEqual(task_record["repo_status"], "ready")
        attempt = next(item for item in self.scheduler.inspect()["repo_attempts"] if item["repo_task_id"] == "child-a")
        self.assertIsNone(attempt["repo_evidence_digest"])
        self.assertFalse(attempt["repo_acceptance_passed"])

    def test_replan_keeps_an_unrelated_running_task_leased(self) -> None:
        claimed = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-b", "repo_priority": 9},)))
        state = self.scheduler.inspect()
        lease = next(item for item in state["repo_leases"] if item["repo_lease_id"] == claimed["repo_lease_id"])
        self.assertEqual(lease["repo_status"], "active")
        self.assertEqual(next(task["repo_status"] for task in state["repo_plan"]["repo_tasks"] if task["repo_id"] == "child-a"), "implementing")

    def test_running_parent_accepts_a_new_unclaimed_child(self) -> None:
        claimed = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.scheduler.replan(RepoPlanPatch("parent", repo_add_tasks=({
            "repo_id": "new-child", "repo_title": "Independent implementation",
            "repo_parent_task_id": "parent", "repo_task_kind": "execution",
            "repo_outcome": "new checked result", "repo_scope": ["compiler/"],
            "repo_acceptance": ["check:new-child"],
        },)))
        state = self.scheduler.inspect()
        self.assertIn("new-child", state["repo_plan"]["repo_ready_tasks"])
        self.assertEqual(next(item["repo_status"] for item in state["repo_leases"] if item["repo_lease_id"] == claimed["repo_lease_id"]), "active")

    def test_replan_changed_interrupted_contract_preserves_old_scene_without_reusing_it(self) -> None:
        first = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        marker = Path(first["repo_workspace_path"]) / "unfinished.txt"
        marker.write_text("old contract implementation\n")
        self.scheduler.handoff(repo_agent_id="agent-gpu", repo_lease_id=first["repo_lease_id"], repo_reason="replan")
        self.scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "child-a", "repo_outcome": "revised product result"},)))
        second = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")
        self.assertNotEqual(first["repo_workspace_path"], second["repo_workspace_path"])
        self.assertTrue(marker.exists())
        state = self.scheduler.inspect()
        self.assertEqual(next(item["repo_status"] for item in state["repo_attempts"] if item["repo_attempt_id"] == first["repo_attempt_id"]), "abandoned")
        self.assertEqual(next(task["repo_status"] for task in state["repo_plan"]["repo_tasks"] if task["repo_id"] == "child-a"), "implementing")

    def test_repeated_inspect_does_not_emit_noop_reconciliation_events(self) -> None:
        first = self.scheduler.inspect()
        event_count = len(first["repo_events"])
        second = self.scheduler.inspect()
        self.assertEqual(len(second["repo_events"]), event_count)

    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_long_checks_renew_the_lease_until_completion(self, run_check) -> None:
        self.scheduler.lease_seconds = 1
        self.scheduler.heartbeat_seconds = 1
        claim = self.scheduler.claim(repo_agent_id="agent-gpu", repo_task_id="child-a")

        def slow_check(*args, **kwargs):
            time.sleep(1.4)
            return subprocess.CompletedProcess(["python3"], 0, "checked\n", "")

        run_check.side_effect = slow_check
        result = execute_repo_attempt(self.scheduler, claim, repo_agent_id="agent-gpu", checks=(RepoCheckSpec("check-a", ("python3", "-c", "pass")),))
        state = self.scheduler.inspect()
        self.assertEqual(result.repo_status, "delivered")
        self.assertFalse(any(item["repo_status"] == "active" for item in state["repo_leases"]))
        self.assertGreater(sum(item["repo_event_type"] == "heartbeat" for item in state["repo_events"]), 2)

    def test_process_exit_between_plan_replace_and_sqlite_commit_recovers(self) -> None:
        code = """
import os, sys
from agent.repo_engine.repo_scheduler import RepoScheduler
from agent.repo_engine.repo_plan import load_repo_plan, save_repo_plan
from agent.repo_engine.repo_lifecycle import repo_transition_task
scheduler = RepoScheduler(sys.argv[1])
with scheduler._transaction(repo_plan_mutation=True, repo_kind='crash-test') as connection:
    plan = load_repo_plan(scheduler.root)
    repo_transition_task(plan, repo_task_id='child-a', repo_status='implementing')
    save_repo_plan(scheduler.root, plan)
    connection.execute("UPDATE repo_agents SET repo_status = 'offline'")
    os._exit(17)
"""
        child = subprocess.run([sys.executable, "-B", "-c", code, str(self.root)], cwd=Path(__file__).resolve().parents[3])
        self.assertEqual(child.returncode, 17)
        state = self.scheduler.inspect()
        self.assertEqual(next(task["repo_status"] for task in state["repo_plan"]["repo_tasks"] if task["repo_id"] == "child-a"), "ready")
        self.assertTrue(all(agent["repo_status"] == "registered" for agent in state["repo_agents"]))
        self.assertTrue(any(event["repo_event_type"] == "mutation-recovered" for event in state["repo_events"]))
        self.assertTrue(all(item["repo_status"] != "started" and "repo_plan_before" not in item["repo_payload"] for item in state["repo_mutations"]))

    def test_schema_migration_v4_to_v5_consolidates_equivalent_contracts(self) -> None:
        db_path = self.scheduler.database_path
        # Setup real plan and risk profiles in self.root for W4 migration testing
        real_root = Path(__file__).resolve().parents[3]
        real_plan = load_repo_plan(real_root)
        save_repo_plan(self.root, real_plan)

        target_risk_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        target_risk_path.write_bytes((real_root / "agent/repo_project/repo-risk-profiles.json").read_bytes())


        old_rev6_digest = "c7d18ce699c5878801920e82ea09a94febf4be85ab428bf7132a09ea0b2416cf"
        old_rev7_digest = "7da3488b0c8eb3259d728deae9c83b8f3077d075186ad032660e4faaf3c4d6d3"
        old_consolidated_digest = "f135ca10f77291fe0a325ea5798024517c3b25d8d5e232661a6708bd5d2df18e"
        ev_digest_6 = "f562177086c55703c7d48d0fb7d7ba8324395e3cbe45c29dd001252b50e27889"
        ev_digest_7 = "af1defe53625d4f106fa4fee699bcf72c24d9e8e31a4910e6ba91f7bef4e1f7a"
        ev_digest_pass = "af2fac273465522060a31190fe06647fb842c43b24f3d84b562fb4c3bae990c9"

        with sqlite3.connect(db_path) as conn:
            # Simulate database already at v5 with equivalence reconciliation unperformed
            conn.execute("UPDATE repo_scheduler_meta SET repo_value = '5' WHERE repo_key = 'repo_schema_version'")
            conn.execute("DELETE FROM repo_scheduler_meta WHERE repo_key = 'repo_contract_equivalence_v5'")
            # Attempt 1: Rev 6 failure with NULL evidence digest in repo_attempts
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                ("attempt-test-rev6-fail", "task-w4a16-route", "agent-gpu", str(self.root), "b6", "{}", "failed", "pending", 1, 0.0, 0.0, old_rev6_digest)
            )
            # Record progress event in repo_events containing the true evidence digest
            conn.execute(
                "INSERT INTO repo_events (repo_event_type, repo_task_id, repo_attempt_id, repo_agent_id, repo_payload_json, repo_payload_digest, repo_created_at) "
                "VALUES ('progress', 'task-w4a16-route', 'attempt-test-rev6-fail', 'agent-gpu', ?, 'digest', 0.0)",
                (json.dumps({"repo_evidence_digest": ev_digest_6}),)
            )
            # Attempt 2: Rev 7 failure with evidence digest present
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-test-rev7-fail", "task-w4a16-route", "agent-gpu", str(self.root), "b7", "{}", "failed", "pending", 2, 0.0, 0.0, old_rev7_digest, ev_digest_7)
            )
            # Attempt 3: Rev 7 completed pass with evidence digest
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-test-rev7-pass", "task-w4a16-route", "agent-gpu", str(self.root), "b7-pass", "{}", "completed", "selected", 3, 0.0, 0.0, old_rev7_digest, ev_digest_pass)
            )
            conn.commit()

        # Step 1: Reinitialize scheduler on existing v5 database triggers reconciliation
        scheduler = RepoScheduler(self.root)
        with sqlite3.connect(db_path) as conn:
            meta = dict(conn.execute("SELECT repo_key, repo_value FROM repo_scheduler_meta").fetchall())
            self.assertEqual(meta["repo_schema_version"], "5")
            self.assertEqual(meta["repo_contract_equivalence_v5"], "4")

            # Verify missing evidence digest was restored from repo_events progress record
            row6 = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-test-rev6-fail'").fetchone()
            self.assertEqual(row6[0], old_consolidated_digest)
            self.assertEqual(row6[1], ev_digest_6)

            # Verify rev 7 failure consolidated into old semantic contract
            row7 = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-test-rev7-fail'").fetchone()
            self.assertEqual(row7[0], old_consolidated_digest)
            self.assertEqual(row7[1], ev_digest_7)

            # Verify rev 7 pass consolidated into old semantic contract
            row_pass = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-test-rev7-pass'").fetchone()
            self.assertEqual(row_pass[0], old_consolidated_digest)
            self.assertEqual(row_pass[1], ev_digest_pass)

            # Verify migration event was emitted
            event = conn.execute("SELECT repo_payload_json FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated' ORDER BY repo_event_id DESC LIMIT 1").fetchone()
            self.assertIsNotNone(event)
            payload = json.loads(event[0])
            self.assertGreaterEqual(payload.get("repo_recovered_evidence_count", 0), 1)

            # Step 2: Double-run idempotence check
            # Reinitializing scheduler again does not change records or emit duplicate events
            events_count_before = conn.execute("SELECT COUNT(*) FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated'").fetchone()[0]

        RepoScheduler(self.root)
        with sqlite3.connect(db_path) as conn:
            events_count_after = conn.execute("SELECT COUNT(*) FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated'").fetchone()[0]
            self.assertEqual(events_count_before, events_count_after)

            # Step 3: Upgraded LDS contract has distinct digest and rejects old pass
            task_w4 = next(t for t in load_repo_plan(self.root)["repo_tasks"] if t["repo_id"] == "task-w4a16-route")
            new_lds_digest = repo_task_contract_digest(self.root, task_w4)
            self.assertNotEqual(new_lds_digest, old_consolidated_digest)

            # The new contract has 0 prior attempts and 0 prior failures
            from agent.repo_engine.repo_scheduler_support import repo_contract_attempt_count, repo_contract_failure_count
            self.assertEqual(repo_contract_attempt_count(conn, "task-w4a16-route", new_lds_digest), 0)
            self.assertEqual(repo_contract_failure_count(conn, "task-w4a16-route", new_lds_digest), 0)

            # The old pass is tied strictly to the old contract and cannot satisfy the new contract
            self.assertNotEqual(row_pass[0], new_lds_digest)

    def test_policy_version_bump_does_not_grant_new_budget(self) -> None:
        target_risk_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        doc = {
            "repo_schema_version": 1,
            "repo_profiles": {},
            "repo_acceptance_policies": [
                {
                    "repo_check_id": "check-a",
                    "repo_contract_version": 1,
                    "repo_required_kinds": ["test-kind"],
                }
            ],
        }
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")

        task_a = next(t for t in load_repo_plan(self.root)["repo_tasks"] if t["repo_id"] == "child-a")
        digest_1 = repo_task_contract_digest(self.root, task_a)

        # Modifying only repo_contract_version in risk profiles must NOT alter contract digest
        doc["repo_acceptance_policies"][0]["repo_contract_version"] = 2
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")

        digest_2 = repo_task_contract_digest(self.root, task_a)
        self.assertEqual(digest_1, digest_2)

        # Substantive change (e.g. adding a required kind) MUST produce a new contract digest
        doc["repo_acceptance_policies"][0]["repo_required_kinds"].append("new-kind")
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")

        digest_3 = repo_task_contract_digest(self.root, task_a)
        self.assertNotEqual(digest_1, digest_3)

    def test_historical_policy_version_bump_shares_failure_budget_across_migration(self) -> None:
        target_risk_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        doc = {
            "repo_schema_version": 1,
            "repo_profiles": {},
            "repo_acceptance_policies": [
                {
                    "repo_check_id": "check-a",
                    "repo_contract_version": 1,
                    "repo_required_kinds": ["test-kind"],
                },
                {
                    "repo_check_id": "check-b",
                    "repo_contract_version": 1,
                    "repo_required_kinds": ["test-kind"],
                },
            ],
        }
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")

        # Add a task with multiple policy checks (check-a and check-b)
        plan = load_repo_plan(self.root)
        plan["repo_tasks"].append({
            "repo_id": "child-multi",
            "repo_title": "Multi Policy Task",
            "repo_description": "",
            "repo_depends_on": [],
            "repo_status": "ready",
            "repo_task_kind": "execution",
            "repo_parent_task_id": "parent",
            "repo_candidate_group_id": "group-a",
            "repo_priority": 1,
            "repo_required_capabilities": ["cpu"],
            "repo_acceptance": ["check:check-a", "check:check-b"],
            "repo_scope": ["runtime/"],
        })
        save_repo_plan(self.root, plan)

        # Commit initial version 1 state to Git
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "feat: initial policies v1 and child-multi"], cwd=self.root, check=True)
        rev_v1 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()

        from agent.repo_engine.repo_scheduler_support import _digest, repo_contract_failure_count
        task_a = next(t for t in plan["repo_tasks"] if t["repo_id"] == "child-a")
        task_multi = next(t for t in plan["repo_tasks"] if t["repo_id"] == "child-multi")

        fields = ("repo_id", "repo_task_kind", "repo_parent_task_id", "repo_candidate_group_id", "repo_depends_on",
                  "repo_outcome", "repo_scope", "repo_owner", "repo_risk", "repo_shell_profile", "repo_acceptance", "repo_checks")

        # 1. Historical multi-policy contract: both policies at version 1
        old_contract_multi = {k: task_multi.get(k) for k in fields}
        old_contract_multi["repo_validation_revision"] = 1
        old_contract_multi["repo_policies"] = [doc["repo_acceptance_policies"][0], doc["repo_acceptance_policies"][1]]
        old_digest_multi_v1 = _digest(old_contract_multi)

        # 2. Historical high-version contract: check-a at version 16 (> 15)
        doc["repo_acceptance_policies"][0]["repo_contract_version"] = 16
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "feat: policy check-a to version 16"], cwd=self.root, check=True)
        rev_v16 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()

        old_contract_a_v16 = {k: task_a.get(k) for k in fields}
        old_contract_a_v16["repo_validation_revision"] = 1
        old_contract_a_v16["repo_policies"] = [doc["repo_acceptance_policies"][0]]
        old_digest_a_v16 = _digest(old_contract_a_v16)

        # 3. Current target state:
        # - check-a bumped from 16 to 17 (Case 2: single policy version > 15)
        # - check-b bumped from 1 to 2 (Case 1: combined with check-a bump from 1 to 17, both policies bumped simultaneously)
        doc["repo_acceptance_policies"][0]["repo_contract_version"] = 17
        doc["repo_acceptance_policies"][1]["repo_contract_version"] = 2
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "feat: current target policies v17 and v2"], cwd=self.root, check=True)

        target_digest_a = repo_task_contract_digest(self.root, task_a)
        target_digest_multi = repo_task_contract_digest(self.root, task_multi)

        db_path = self.scheduler.database_path
        with sqlite3.connect(db_path) as conn:
            # Simulate database already at v5 with old migration marker '2'
            conn.execute("UPDATE repo_scheduler_meta SET repo_value = '5' WHERE repo_key = 'repo_schema_version'")
            conn.execute("INSERT OR REPLACE INTO repo_scheduler_meta VALUES ('repo_contract_equivalence_v5', '2')")

            # Insert Case 1 failed attempt: multi-policy simultaneous bump
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest, repo_base_revision) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-multi-v1-fail", "child-multi", "agent-cpu", str(self.root), "b-multi", "{}", "failed", "pending", 1, 0.0, 0.0, old_digest_multi_v1, "ev-multi-digest", rev_v1)
            )

            # Insert Case 2 failed attempt: single policy version > 15 bump (v16 -> v17)
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest, repo_base_revision) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-a-v16-fail", "child-a", "agent-gpu", str(self.root), "b-a", "{}", "failed", "pending", 1, 0.0, 0.0, old_digest_a_v16, "ev-v16-digest", rev_v16)
            )

            # Insert unverified origin attempt (must NOT be migrated, must be reported in gaps)
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest, repo_base_revision) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-unverified-fail", "child-a", "agent-gpu", str(self.root), "b-unverified", "{}", "failed", "pending", 2, 0.0, 0.0, "unverified_contract_digest_xyz", "ev-unverified", rev_v16)
            )
            conn.commit()

        # Step 1: Initializing scheduler on existing v5 (marker '2') triggers reconciliation and upgrades marker to '4'
        RepoScheduler(self.root)
        with sqlite3.connect(db_path) as conn:
            meta = dict(conn.execute("SELECT repo_key, repo_value FROM repo_scheduler_meta").fetchall())
            self.assertEqual(meta["repo_contract_equivalence_v5"], "4")

            # Case 1: Multi-policy attempt migrated to target_digest_multi
            row_multi = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-multi-v1-fail'").fetchone()
            self.assertEqual(row_multi[0], target_digest_multi)
            self.assertEqual(row_multi[1], "ev-multi-digest")
            self.assertEqual(repo_contract_failure_count(conn, "child-multi", target_digest_multi), 1)

            # Case 2: Policy version > 15 attempt migrated to target_digest_a
            row_a = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-a-v16-fail'").fetchone()
            self.assertEqual(row_a[0], target_digest_a)
            self.assertEqual(row_a[1], "ev-v16-digest")
            self.assertEqual(repo_contract_failure_count(conn, "child-a", target_digest_a), 1)

            # Unverified origin attempt is NOT migrated to target_digest_a
            row_unverified = conn.execute("SELECT repo_contract_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-unverified-fail'").fetchone()
            self.assertEqual(row_unverified[0], "unverified_contract_digest_xyz")

            # Evidence gaps reported in migration event
            ev_row = conn.execute("SELECT repo_payload_json FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated' ORDER BY repo_event_id DESC LIMIT 1").fetchone()
            self.assertIsNotNone(ev_row)
            ev_data = json.loads(ev_row[0])
            gap_ids = [g["repo_attempt_id"] for g in ev_data.get("repo_evidence_gaps", [])]
            self.assertIn("attempt-unverified-fail", gap_ids)

            # Step 2: Double-run idempotence check
            events_count_before = conn.execute("SELECT COUNT(*) FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated'").fetchone()[0]

        RepoScheduler(self.root)
        with sqlite3.connect(db_path) as conn:
            events_count_after = conn.execute("SELECT COUNT(*) FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated'").fetchone()[0]
            self.assertEqual(events_count_before, events_count_after)

            # Step 3: Substantive policy change creates independent contract and does NOT inherit old failure
            doc["repo_acceptance_policies"][0]["repo_required_kinds"].append("substantive-kind")
            target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
            substantive_digest = repo_task_contract_digest(self.root, task_a)
            self.assertNotEqual(substantive_digest, target_digest_a)

            # The substantive contract has a fresh 0-failure budget
            self.assertEqual(repo_contract_failure_count(conn, "child-a", substantive_digest), 0)

    def test_historical_equivalent_contracts_consolidated_when_current_is_substantively_different(self) -> None:
        target_risk_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        doc = {
            "repo_schema_version": 1,
            "repo_profiles": {},
            "repo_acceptance_policies": [
                {
                    "repo_check_id": "check-a",
                    "repo_contract_version": 1,
                    "repo_required_kinds": ["kind-x"],
                }
            ],
        }
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "feat: check-a policy v1"], cwd=self.root, check=True)
        rev_v1 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()

        from agent.repo_engine.repo_scheduler_support import _digest, repo_contract_failure_count, repo_contract_attempt_count
        task_a = next(t for t in load_repo_plan(self.root)["repo_tasks"] if t["repo_id"] == "child-a")
        fields = ("repo_id", "repo_task_kind", "repo_parent_task_id", "repo_candidate_group_id", "repo_depends_on",
                  "repo_outcome", "repo_scope", "repo_owner", "repo_risk", "repo_shell_profile", "repo_acceptance", "repo_checks")

        # Historical raw digest for v1
        old_contract_v1 = {k: task_a.get(k) for k in fields}
        old_contract_v1["repo_validation_revision"] = 1
        old_contract_v1["repo_policies"] = [doc["repo_acceptance_policies"][0]]
        old_digest_v1 = _digest(old_contract_v1)

        # Policy v2 (pure version bump, same semantics)
        doc["repo_acceptance_policies"][0]["repo_contract_version"] = 2
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "feat: check-a policy v2"], cwd=self.root, check=True)
        rev_v2 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()

        old_contract_v2 = {k: task_a.get(k) for k in fields}
        old_contract_v2["repo_validation_revision"] = 1
        old_contract_v2["repo_policies"] = [doc["repo_acceptance_policies"][0]]
        old_digest_v2 = _digest(old_contract_v2)

        norm_digest_v1_v2 = repo_task_contract_digest(self.root, task_a)

        # Current target policy v3: substantive change (adds new required kind)
        doc["repo_acceptance_policies"][0]["repo_contract_version"] = 3
        doc["repo_acceptance_policies"][0]["repo_required_kinds"].append("kind-substantive-new")
        target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "feat: check-a policy v3 substantive change"], cwd=self.root, check=True)

        target_digest_v3 = repo_task_contract_digest(self.root, task_a)
        self.assertNotEqual(norm_digest_v1_v2, target_digest_v3)

        db_path = self.scheduler.database_path
        with sqlite3.connect(db_path) as conn:
            # Simulate database already at v5 with migration marker '3'
            conn.execute("UPDATE repo_scheduler_meta SET repo_value = '5' WHERE repo_key = 'repo_schema_version'")
            conn.execute("INSERT OR REPLACE INTO repo_scheduler_meta VALUES ('repo_contract_equivalence_v5', '3')")

            # Attempt 1: Failed under v1
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest, repo_base_revision) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-subst-v1-fail", "child-a", "agent-gpu", str(self.root), "b-v1", "{}", "failed", "pending", 1, 0.0, 0.0, old_digest_v1, "ev-v1-digest", rev_v1)
            )

            # Attempt 2: Failed under v2
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest, repo_base_revision) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-subst-v2-fail", "child-a", "agent-gpu", str(self.root), "b-v2", "{}", "failed", "pending", 2, 0.0, 0.0, old_digest_v2, "ev-v2-digest", rev_v2)
            )

            # Attempt 3: Historical PASS completed under v2
            conn.execute(
                "INSERT INTO repo_attempts (repo_attempt_id, repo_task_id, repo_agent_id, repo_workspace_path, "
                "repo_branch, repo_snapshot_json, repo_status, repo_candidate_status, repo_attempt_number, "
                "repo_started_at, repo_updated_at, repo_contract_digest, repo_evidence_digest, repo_base_revision) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("attempt-subst-v2-pass", "child-a", "agent-gpu", str(self.root), "b-v2-pass", "{}", "completed", "selected", 3, 0.0, 0.0, old_digest_v2, "ev-v2-pass", rev_v2)
            )
            conn.commit()

        # Step 1: Initializing scheduler on existing v5 with marker '3' triggers reconciliation and upgrades marker to '4'
        RepoScheduler(self.root)
        with sqlite3.connect(db_path) as conn:
            meta = dict(conn.execute("SELECT repo_key, repo_value FROM repo_scheduler_meta").fetchall())
            self.assertEqual(meta["repo_contract_equivalence_v5"], "4")

            # Both v1 and v2 failures migrated into the old equivalent contract digest norm_digest_v1_v2
            row_v1 = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-subst-v1-fail'").fetchone()
            self.assertEqual(row_v1[0], norm_digest_v1_v2)
            self.assertEqual(row_v1[1], "ev-v1-digest")

            row_v2 = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-subst-v2-fail'").fetchone()
            self.assertEqual(row_v2[0], norm_digest_v1_v2)
            self.assertEqual(row_v2[1], "ev-v2-digest")

            # Historical pass migrated into the old equivalent contract
            row_pass = conn.execute("SELECT repo_contract_digest, repo_evidence_digest FROM repo_attempts WHERE repo_attempt_id = 'attempt-subst-v2-pass'").fetchone()
            self.assertEqual(row_pass[0], norm_digest_v1_v2)
            self.assertEqual(row_pass[1], "ev-v2-pass")

            # Old semantic group correctly tallies both failures (= 2)
            self.assertEqual(repo_contract_failure_count(conn, "child-a", norm_digest_v1_v2), 2)

            # Current substantive target contract v3 has fresh 0 failures and 0 prior attempts
            self.assertEqual(repo_contract_failure_count(conn, "child-a", target_digest_v3), 0)
            self.assertEqual(repo_contract_attempt_count(conn, "child-a", target_digest_v3), 0)

            # Historical pass stays tied to old contract and does NOT satisfy current substantive v3 contract
            self.assertNotEqual(row_pass[0], target_digest_v3)

            # Step 2: Restoring the old contract recovers original failure budget
            doc["repo_acceptance_policies"][0]["repo_required_kinds"].remove("kind-substantive-new")
            target_risk_path.write_text(json.dumps(doc), encoding="utf-8")
            restored_digest = repo_task_contract_digest(self.root, task_a)
            self.assertEqual(restored_digest, norm_digest_v1_v2)
            self.assertEqual(repo_contract_failure_count(conn, "child-a", restored_digest), 2)

            # Step 3: Double-run idempotence check (re-initialization does not alter records or duplicate events)
            events_count_before = conn.execute("SELECT COUNT(*) FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated'").fetchone()[0]

        RepoScheduler(self.root)
        with sqlite3.connect(db_path) as conn:
            events_count_after = conn.execute("SELECT COUNT(*) FROM repo_events WHERE repo_event_type = 'contract-equivalence-migrated'").fetchone()[0]
            self.assertEqual(events_count_before, events_count_after)





if __name__ == "__main__":
    unittest.main()

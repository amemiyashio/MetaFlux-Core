#!/usr/bin/env python3
"""Tests for the project-facing agentctl command surface."""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from agent.repo_tests.repo_fixtures import repo_fixture_plan, repo_fixture_self_check

from agent.repo_entry.repo_agentctl import _parser, _emit, _finding_groups, _checked_diagnostics, repo_main
from agent.repo_engine.repo_evidence import RepoCheckResult, aggregate_repo_evidence
from agent.repo_engine.repo_scheduler import RepoScheduler
from agent.repo_engine.repo_decompose import RepoPlanPatch
from agent.repo_engine.repo_scheduler import RepoSchedulerError
from agent.repo_engine.repo_integrator import RepoIntegrator
from agent.repo_engine.repo_integration import _run_integration_checks
from agent.repo_engine.repo_plan import RepoPlanError, load_repo_plan, save_repo_plan


class AgentCtlIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        source_project = Path(__file__).resolve().parents[2] / "repo_project"
        shutil.copytree(source_project, self.root / "agent" / "repo_project")
        repo_fixture_plan(self.root)
        (self.root / "agent" / "repo-goal.json").write_text(
            json.dumps({"repo_objective": "exercise the project harness"}) + "\n", encoding="utf-8"
        )
        (self.root / ".gitignore").write_text("agent/agent_tmp/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "harness@example.invalid"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Harness Test"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=self.root, check=True)
        repo_fixture_self_check(self.root)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def invoke(self, *args: str) -> tuple[int, dict]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = repo_main(["--json", "--root", str(self.root), *args])
        return code, json.loads(output.getvalue())

    def test_inspect_returns_project_view(self) -> None:
        code, document = self.invoke("inspect")
        self.assertEqual(code, 0, document)
        self.assertIn("repo_project_view", document)
        self.assertEqual(document["repo_next_action"], "run")
        self.assertEqual(document["repo_project_view"]["repo_active_product_tasks"], [])
        self.assertNotIn("repo_plan", document)
        self.assertNotIn("repo_scheduler", document)
        self.assertEqual(document["repo_next_action_args"], document["repo_project_view"]["repo_next_action_args"])
        self.assertIn("--repo-task-id", document["repo_next_action_args"])

    def test_active_leaf_reports_diagnostics_instead_of_claiming_again(self) -> None:
        self.configure_delivery()
        code, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
        self.assertEqual(code, 0, claimed)
        code, view = self.invoke("inspect")
        self.assertEqual(view["repo_next_action_args"], ["inspect", "--detail"])
        self.assertEqual(view["repo_project_view"]["repo_active_product_tasks"], ["parent", "leaf"])

    def test_failed_acceptance_stays_visible_after_requeue_and_clears_after_recheck(self) -> None:
        self.configure_delivery()
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            code, failed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf",
                                       "--repo-execute", "--repo-check", "leaf:python3 -c 'raise SystemExit(1)'")
            self.assertEqual(code, 0, failed)
            self.assertEqual(failed["repo_status"], "ready")
            code, view = self.invoke("inspect")
            self.assertEqual(code, 0, view)
            self.assertIn("leaf: acceptance failed", view["repo_blockers"][0])
            self.assertEqual(view["repo_project_view"]["repo_blockers"], view["repo_blockers"])
            self.assertEqual(view["repo_project_view"]["repo_acceptance_progress"]["repo_passed"], 0)
            code, checked = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf",
                                        "--repo-execute", "--repo-check", "leaf:python3 -c pass")
            self.assertEqual(checked["repo_status"], "delivered", checked)
            code, view = self.invoke("inspect")
            self.assertEqual(view["repo_blockers"], [])
            self.assertEqual(view["repo_project_view"]["repo_acceptance_progress"]["repo_passed"], 0)

    def test_old_contract_findings_do_not_block_replanned_acceptance(self) -> None:
        self.configure_delivery()
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf",
                        "--repo-execute", "--repo-check", "leaf:python3 -c 'raise SystemExit(1)'")
        self.assertTrue(self.invoke("inspect")[1]["repo_blockers"])
        patch_value = {"repo_parent_task_id": "parent", "repo_update_tasks": [{"repo_id": "leaf", "repo_validation_revision": 2}]}
        code, replanned = self.invoke("replan", "--repo-patch", json.dumps(patch_value))
        self.assertEqual(code, 0, replanned)
        self.assertTrue(self.invoke("inspect")[1]["repo_blockers"])
        substantive_patch = {"repo_parent_task_id": "parent", "repo_update_tasks": [{"repo_id": "leaf", "repo_outcome": "Revised leaf contract"}]}
        code, replanned = self.invoke("replan", "--repo-patch", json.dumps(substantive_patch))
        self.assertEqual(code, 0, replanned)
        self.assertEqual(self.invoke("inspect")[1]["repo_blockers"], [])

    def test_handoff_does_not_hide_the_latest_checked_failure(self) -> None:
        self.configure_delivery()
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            code, failed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf",
                                       "--repo-execute", "--repo-check", "leaf:python3 -c 'raise SystemExit(1)'")
        self.assertEqual(code, 0, failed)
        checked = self.invoke("inspect")[1]["repo_project_view"]["repo_failure_summary"][0]
        code, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
        self.assertEqual(code, 0, claimed)
        self.invoke("handoff", "--repo-agent-id", "worker", "--repo-lease-id",
                    claimed["repo_scheduler"]["repo_lease_id"], "--repo-reason", "resource interruption")
        _, document = self.invoke("inspect")
        summary = document["repo_project_view"]["repo_failure_summary"][0]
        self.assertEqual(summary["repo_attempt_id"], checked["repo_attempt_id"])
        self.assertEqual(summary["repo_verified_failed_executions"], 1)
        self.assertEqual(summary["repo_infrastructure_interruptions"], 1)
        self.assertEqual(summary["repo_blocking_diagnostic_count"], checked["repo_blocking_diagnostic_count"])
        self.assertEqual(summary["repo_failed_check_count"], 1)
        self.assertIn("leaf: acceptance failed", document["repo_blockers"][0])

    def test_unchecked_interruption_is_not_a_verified_failure(self) -> None:
        self.configure_delivery()
        _, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
        self.invoke("handoff", "--repo-agent-id", "worker", "--repo-lease-id",
                    claimed["repo_scheduler"]["repo_lease_id"], "--repo-reason", "resource interruption")
        summary = self.invoke("inspect")[1]["repo_project_view"]["repo_failure_summary"][0]
        self.assertEqual(summary["repo_verified_failed_executions"], 0)
        self.assertEqual(summary["repo_infrastructure_interruptions"], 1)
        self.assertEqual(summary["repo_blocking_diagnostic_count"], 0)

    def test_zero_diagnostic_failed_execution_remains_visible(self) -> None:
        self.configure_delivery()
        _, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
        claim = claimed["repo_scheduler"]
        bundle = aggregate_repo_evidence([RepoCheckResult("leaf", ("false",), "failed", 1)])
        path = Path(claim["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bundle.to_dict()))
        path.with_name("repo-findings.json").write_text("[]")
        scheduler = RepoScheduler(self.root)
        scheduler.progress(repo_agent_id="worker", repo_lease_id=claim["repo_lease_id"],
                           repo_evidence_digest=bundle.repo_digest, repo_blocking_findings=0)
        scheduler.handoff(repo_agent_id="worker", repo_lease_id=claim["repo_lease_id"], repo_reason="checked failure")
        _, document = self.invoke("inspect")
        summary = document["repo_project_view"]["repo_failure_summary"][0]
        self.assertEqual(summary["repo_verified_failed_executions"], 1)
        self.assertEqual(summary["repo_blocking_diagnostic_count"], 0)
        self.assertEqual(summary["repo_failed_check_count"], 1)
        self.assertIn("leaf: acceptance failed", document["repo_blockers"][0])

    def test_retained_digest_interruptions_do_not_hide_checked_failure(self) -> None:
        self.configure_delivery()
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf",
                        "--repo-execute", "--repo-check", "leaf:python3 -c 'raise SystemExit(1)'")
        checked = self.invoke("inspect")[1]["repo_project_view"]["repo_failure_summary"][0]
        for index, kind in enumerate(("collection error", "digest mismatch", "invalid JSON"), 1):
            with self.subTest(kind=kind):
                _, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
                claim = claimed["repo_scheduler"]
                bundle = aggregate_repo_evidence([RepoCheckResult("leaf", ("false",), "failed", 1)],
                    repo_metadata={"repo_collection_errors": ["interrupted collector"]} if index == 1 else {})
                path = Path(claim["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json"
                path.write_text("invalid JSON" if index == 3 else json.dumps(bundle.to_dict()))
                scheduler = RepoScheduler(self.root)
                recorded_digest = "mismatched digest" if index == 2 else bundle.repo_digest
                scheduler.progress(repo_agent_id="worker", repo_lease_id=claim["repo_lease_id"],
                                   repo_evidence_digest=recorded_digest, repo_blocking_findings=3)
                running = self.invoke("inspect")[1]["repo_project_view"]["repo_failure_summary"][0]
                self.assertEqual(running["repo_attempt_id"], checked["repo_attempt_id"])
                self.assertEqual(running["repo_verified_failed_executions"], 1)
                scheduler.handoff(repo_agent_id="worker", repo_lease_id=claim["repo_lease_id"], repo_reason=kind)
                state = scheduler.inspect()
                attempt = next(item for item in state["repo_attempts"] if item["repo_attempt_id"] == claim["repo_attempt_id"])
                self.assertEqual(attempt["repo_status"], "interrupted")
                self.assertEqual(attempt["repo_evidence_digest"], recorded_digest)
                summary = self.invoke("inspect")[1]["repo_project_view"]["repo_failure_summary"][0]
                self.assertEqual(summary["repo_attempt_id"], checked["repo_attempt_id"])
                self.assertEqual(summary["repo_verified_failed_executions"], 1)
                self.assertEqual(summary["repo_infrastructure_interruptions"], index)
                self.assertEqual(summary["repo_blocking_diagnostic_count"], checked["repo_blocking_diagnostic_count"])

    def test_collection_error_with_digest_is_only_an_interruption(self) -> None:
        self.configure_delivery()
        _, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
        claim = claimed["repo_scheduler"]
        bundle = aggregate_repo_evidence([RepoCheckResult("leaf", ("false",), "failed", 1)],
                                         repo_metadata={"repo_collection_errors": ["interrupted collector"]})
        path = Path(claim["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bundle.to_dict()))
        scheduler = RepoScheduler(self.root)
        scheduler.progress(repo_agent_id="worker", repo_lease_id=claim["repo_lease_id"],
                           repo_evidence_digest=bundle.repo_digest, repo_blocking_findings=3)
        scheduler.handoff(repo_agent_id="worker", repo_lease_id=claim["repo_lease_id"], repo_reason="collection error")
        summary = self.invoke("inspect")[1]["repo_project_view"]["repo_failure_summary"][0]
        self.assertEqual(summary["repo_verified_failed_executions"], 0)
        self.assertEqual(summary["repo_infrastructure_interruptions"], 1)
        self.assertEqual(summary["repo_blocking_diagnostic_count"], 0)
        self.assertIsNone(summary["repo_attempt_id"])

    def test_check_grouping_preserves_three_canonical_findings(self) -> None:
        findings = [{"repo_id": name, "repo_severity": "blocking", "repo_status": "open",
                     "repo_claim": name, "repo_evidence": [f"repo_evidence.{field}[memory-bandwidth]"]}
                    for name, field in (("MF-CHECK-memory-bandwidth", "repo_results"),
                                        ("MF-MEASUREMENT-memory-bandwidth", "repo_measurements"),
                                        ("MF-CORRECTNESS-memory-bandwidth", "repo_results"))]
        results = [RepoCheckResult("memory-bandwidth", ("false",), "failed", 1).to_dict()]
        original = json.loads(json.dumps(findings))
        groups = _finding_groups(findings, results)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["repo_check_id"], "memory-bandwidth")
        self.assertEqual(groups[0]["repo_findings"], original)
        document = {"repo_status": "ready", "repo_challenge": {"repo_findings": findings},
                    "repo_execution": {"repo_evidence": {"repo_results": results}}}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _emit(document, False)
        self.assertEqual(output.getvalue().count("check: memory-bandwidth"), 1)
        self.assertIn("3 diagnostics", output.getvalue())
        self.assertEqual(findings, original)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _emit(document, True)
        self.assertEqual(json.loads(output.getvalue())["repo_challenge"]["repo_findings"], original)

    def test_unknown_check_references_remain_unassociated(self) -> None:
        results = [RepoCheckResult("memory-bandwidth", ("false",), "failed", 1).to_dict(),
                   RepoCheckResult("serving-baseline", ("true",), "passed", 0).to_dict()]
        findings = [{"repo_id": "unknown", "repo_evidence": ["repo_evidence.repo_results[w4a16-route]"]},
                    {"repo_id": "known", "repo_evidence": ["repo_evidence.repo_measurements[serving-baseline]"]}]
        groups = _finding_groups(findings, results)
        self.assertEqual([item["repo_check_id"] for item in groups], ["memory-bandwidth", None, "serving-baseline"])
        self.assertEqual(groups[1]["repo_findings"], [findings[0]])
        self.assertEqual(groups[2]["repo_status"], "passed")
        self.assertEqual(groups[2]["repo_findings"], [findings[1]])

    def test_mismatched_or_invalid_evidence_keeps_cached_failure_visible(self) -> None:
        workspace = self.root / "agent/agent_tmp/worktrees/evidence"
        path = workspace / "agent/agent_tmp/harness/repo-evidence.json"
        path.parent.mkdir(parents=True)
        bundle = aggregate_repo_evidence([RepoCheckResult("one", ("false",), "failed", 1)])
        path.write_text(json.dumps(bundle.to_dict()))
        attempt = {"repo_attempt_id": "checked", "repo_workspace_path": str(workspace),
                   "repo_evidence_digest": "different-recorded-digest", "repo_blocking_findings": 3}
        for contents in (path.read_text(), "invalid JSON"):
            path.write_text(contents)
            summary = _checked_diagnostics(self.root, attempt)
            self.assertFalse(summary["repo_details_available"])
            self.assertEqual(summary["repo_blocking_diagnostic_count"], 3)
            self.assertIsNone(summary["repo_failed_check_count"])
            self.assertEqual(summary["repo_finding_groups"], [])

    def test_invalid_findings_do_not_replace_the_checked_failure(self) -> None:
        workspace = self.root / "agent/agent_tmp/worktrees/evidence"
        path = workspace / "agent/agent_tmp/harness/repo-evidence.json"
        path.parent.mkdir(parents=True)
        bundle = aggregate_repo_evidence([RepoCheckResult("one", ("false",), "failed", 1)])
        path.write_text(json.dumps(bundle.to_dict()))
        raw = json.dumps([{"repo_severity": [], "repo_evidence": [5]}])
        path.with_name("repo-findings.json").write_text(raw)
        attempt = {"repo_attempt_id": "checked", "repo_workspace_path": str(workspace),
                   "repo_evidence_digest": bundle.repo_digest, "repo_blocking_findings": 3}
        summary = _checked_diagnostics(self.root, attempt)
        self.assertTrue(summary["repo_details_available"])
        self.assertFalse(summary["repo_findings_available"])
        self.assertEqual(summary["repo_blocking_diagnostic_count"], 3)
        self.assertEqual(summary["repo_failed_check_count"], 1)
        self.assertEqual(summary["repo_finding_groups"][0]["repo_check_id"], "one")
        self.assertEqual(path.with_name("repo-findings.json").read_text(), raw)

    @patch("agent.repo_engine.repo_decompose.run_repo_in_environment")
    def test_planner_failure_is_persisted_and_recoverable(self, run_planner) -> None:
        self.configure_delivery()
        plan = load_repo_plan(self.root)
        plan["repo_tasks"] = plan["repo_tasks"][:1]
        save_repo_plan(self.root, plan)
        run_planner.return_value = subprocess.CompletedProcess(["planner"], 0, "not-json", "")
        code, failed = self.invoke("replan", "--repo-parent-task-id", "parent", "--repo-decompose-command", "planner")
        self.assertEqual(code, 0, failed)
        self.assertEqual(failed["repo_status"], "blocked")
        persisted = load_repo_plan(self.root)["repo_tasks"][0]
        self.assertEqual(persisted["repo_status"], "blocked")
        self.assertIn("JSON", persisted["repo_decomposition_error"])
        self.assertEqual(self.invoke("inspect", "--detail")[1]["repo_next_action"], "replan")
        run_planner.return_value = subprocess.CompletedProcess(["planner"], 0, json.dumps({
            "repo_add_tasks": [{"repo_id": "leaf", "repo_title": "Leaf", "repo_parent_task_id": "parent",
                                "repo_scope": ["runtime/"], "repo_outcome": "checked result", "repo_acceptance": ["check:integrated"]}],
        }), "")
        code, recovered = self.invoke("replan", "--repo-parent-task-id", "parent", "--repo-decompose-command", "planner")
        self.assertEqual(code, 0, recovered)
        self.assertEqual(recovered["repo_status"], "replanned")
        self.assertEqual(recovered["repo_next_action"], "run")
        self.assertNotIn("repo_decomposition_error", load_repo_plan(self.root)["repo_tasks"][0])
        state = RepoScheduler(self.root).inspect()
        self.assertEqual(state["repo_plan"]["repo_ready_tasks"], ["leaf"])
        self.assertTrue(any(event["repo_event_type"] == "replan-blocked" for event in state["repo_events"]))


    def test_run_claims_a_leaf_without_legacy_lifecycle_steps(self) -> None:
        code, document = self.invoke(
            "run",
            "--repo-agent-id", "fixture-agent",
            "--repo-adapter", "generic",
            "--repo-session-id", "fixture-session",
            "--repo-task-id", "task-w4a16-route",
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_project_action"], "run")
        self.assertEqual(document["repo_status"], "implementing")
        self.assertIn("repo_lease_id", document["repo_scheduler"])

    def test_invalid_execution_input_requeues_claim(self) -> None:
        code, document = self.invoke(
            "run",
            "--repo-execute",
            "--repo-check", '{"repo_id":"broken","repo_argv":[]}',
            "--repo-agent-id", "fixture-agent",
            "--repo-adapter", "generic",
            "--repo-session-id", "fixture-session",
            "--repo-task-id", "task-w4a16-route",
        )
        self.assertEqual(code, 2)
        self.assertIn("invalid task repo_checks", document["repo_blockers"][0])
        state = RepoScheduler(self.root).inspect()
        task = next(item for item in state["repo_plan"]["repo_tasks"] if item["repo_id"] == "task-w4a16-route")
        self.assertEqual(task["repo_status"], "ready")
        self.assertFalse(any(item["repo_status"] == "active" for item in state["repo_leases"]))


    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_run_resumes_claim_for_execution(self, run_check) -> None:
        run_check.return_value = subprocess.CompletedProcess(["python3"], 0, "ok\n", "")
        code, first = self.invoke(
            "run",
            "--repo-agent-id", "fixture-agent",
            "--repo-adapter", "generic",
            "--repo-session-id", "fixture-session",
            "--repo-task-id", "task-w4a16-route",
        )
        self.assertEqual(code, 0, first)
        lease_id = first["repo_scheduler"]["repo_lease_id"]
        code, second = self.invoke(
            "run",
            "--repo-agent-id", "fixture-agent",
            "--repo-adapter", "generic",
            "--repo-session-id", "fixture-session",
            "--repo-lease-id", lease_id,
            "--repo-execute",
            "--repo-check", "unit:python3 -c pass",
        )
        self.assertEqual(code, 0, second)
        self.assertEqual(second["repo_status"], "delivered")
        self.assertEqual(second["repo_scheduler"]["repo_lease_id"], lease_id)
        self.assertEqual(second["repo_scheduler"]["repo_status"], "delivered")
        self.assertEqual(second["repo_scheduler"]["repo_task"]["repo_status"], "delivered")
        self.assertEqual(second["repo_progress"]["repo_status"], "delivered")
        self.assertEqual(second["repo_progress"]["repo_lease_status"], "released")

    @patch("agent.repo_engine.repo_executor.run_repo_in_environment")
    def test_run_uses_automatic_acceptance_without_cli_checks(self, runner) -> None:
        runner.return_value = subprocess.CompletedProcess(["acceptance"], 0, "verified\n", "")
        code, result = self.invoke("run", "--repo-execute", "--repo-agent-id", "auto-worker",
                                   "--repo-task-id", "task-w4a16-route")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["repo_status"], "delivered")
        self.assertIn("repo_checkctl.py", " ".join(runner.call_args.args[2]))
        self.assertIn("unit", runner.call_args.args[2])

    def test_removed_commands_are_rejected_by_the_parser(self) -> None:
        for command in ("start", "next", "check", "challenge", "repair", "recover", "scheduler"):
            with self.subTest(command=command):
                with self.assertRaises(SystemExit):
                    _parser().parse_args([command])

    def configure_delivery(self, *, acceptance: list[str] | None = None) -> None:
        plan = load_repo_plan(self.root)
        parent, child = plan["repo_tasks"][:2]
        parent.update(repo_id="parent", repo_risk="component", repo_scope=["runtime/"],
                      repo_acceptance=acceptance or ["check:integrated"], repo_shell_profile="default")
        child.update(repo_id="leaf", repo_parent_task_id="parent", repo_risk="component",
                     repo_scope=["runtime/"], repo_acceptance=["check:leaf"], repo_shell_profile="default")
        plan["repo_tasks"] = [parent, child]
        save_repo_plan(self.root, plan)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "delivery graph"], cwd=self.root, check=True)

    def complete_leaf(self, *, path: str = "runtime/result.txt") -> dict:
        code, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "leaf")
        self.assertEqual(code, 0, claimed)
        claim = claimed["repo_scheduler"]
        workspace = Path(claim["repo_workspace_path"])
        target = workspace / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("verified product\n", encoding="utf-8")
        subprocess.run(["git", "add", path], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", "product result"], cwd=workspace, check=True)
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            code, completed = self.invoke("run", "--repo-agent-id", "worker", "--repo-lease-id", claim["repo_lease_id"],
                                          "--repo-execute", "--repo-check", "leaf:python3 -c pass")
        self.assertEqual(code, 0, completed)
        return completed

    def test_parent_integration_executes_its_declared_checks(self) -> None:
        self.configure_delivery()
        plan = load_repo_plan(self.root)
        plan["repo_tasks"][0]["repo_checks"] = [{
            "repo_id": "integrated",
            "repo_argv": ["python3", "-c", "from pathlib import Path; assert Path('runtime/result.txt').read_text() == 'verified product\\n'; print('parent verified')"],
        }]
        save_repo_plan(self.root, plan)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "declared integration check"], cwd=self.root, check=True)
        self.complete_leaf()
        code, settled = self.invoke("settle", "--repo-parent-task-id", "parent")
        self.assertEqual(code, 0, settled)
        self.assertEqual(settled["repo_status"], "delivered")
        self.assertEqual(settled["repo_next_action"], "deliver")
        self.assertEqual(settled["repo_scheduler"]["repo_checks"][0]["repo_stdout"], "parent verified\n")
        self.assertTrue(Path(settled["repo_scheduler"]["repo_integration_path"]).is_relative_to(self.root / "agent" / "agent_tmp"))

    def configure_candidate_delivery(self) -> None:
        plan = load_repo_plan(self.root)
        parent = plan["repo_tasks"][0]
        parent.update(
            repo_id="parent", repo_task_kind="coordination", repo_parent_task_id=None,
            repo_risk="component", repo_scope=["runtime/"],
            repo_acceptance=["check:integrated"], repo_shell_profile="default",
            repo_status="ready",
        )
        candidates = []
        for task_id, check_id, priority in (("candidate-a", "check:leaf-a", 5), ("candidate-b", "check:leaf-b", 1)):
            candidates.append({
                "repo_id": task_id, "repo_title": task_id, "repo_description": task_id,
                "repo_task_kind": "execution", "repo_parent_task_id": "parent",
                "repo_candidate_group_id": "candidate-group", "repo_depends_on": [],
                "repo_status": "ready", "repo_acceptance": [check_id],
                "repo_outcome": f"{task_id} result", "repo_scope": ["runtime/"],
                "repo_owner": "runtime", "repo_risk": "component", "repo_priority": priority,
                "repo_required_capabilities": [], "repo_shell_profile": "default",
                "repo_checks": [],
            })
        plan["repo_tasks"] = [parent, *candidates]
        save_repo_plan(self.root, plan)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "candidate graph"], cwd=self.root, check=True)

    def complete_candidate_leaf(self, task_id: str, check_id: str, content: str) -> dict:
        code, claimed = self.invoke("run", "--repo-agent-id", task_id + "-agent", "--repo-task-id", task_id)
        self.assertEqual(code, 0, claimed)
        claim = claimed["repo_scheduler"]
        workspace = Path(claim["repo_workspace_path"])
        target = workspace / "runtime/result.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        subprocess.run(["git", "add", "runtime/result.txt"], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", task_id + " result"], cwd=workspace, check=True)
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            code, completed = self.invoke(
                "run", "--repo-agent-id", task_id + "-agent", "--repo-lease-id", claim["repo_lease_id"],
                "--repo-execute", "--repo-check", f"{check_id.removeprefix('check:')}:python3 -c pass",
            )
        self.assertEqual(code, 0, completed)
        return completed

    def settle_parent(self, *checks: str) -> tuple[int, dict]:
        return self.invoke("settle", "--repo-parent-task-id", "parent", *sum((["--repo-check", check] for check in checks), []))

    def test_full_delivery_preserves_plan_and_counts_only_integrated_parent(self) -> None:
        self.configure_delivery()
        completed = self.complete_leaf()
        self.assertEqual(completed["repo_status"], "delivered")
        code, view = self.invoke("inspect")
        self.assertEqual(view["repo_project_view"]["repo_delivered_blocks"], [])
        code, settled = self.settle_parent("python3 -c \"from pathlib import Path; assert Path('runtime/result.txt').read_text() == 'verified product\\\\n'\"")
        self.assertEqual(code, 0, settled)
        code, before_delivery = self.invoke("inspect")
        self.assertEqual(before_delivery["repo_next_action"], "deliver")
        self.assertEqual(before_delivery["repo_project_view"]["repo_acceptance_progress"]["repo_passed"], 0)
        code, delivered = self.invoke("deliver", "--repo-parent-task-id", "parent")
        self.assertEqual(code, 0, delivered)
        self.assertEqual((self.root / "runtime/result.txt").read_text(), "verified product\n")
        self.assertFalse(Path(settled["repo_scheduler"]["repo_integration_path"]).exists())
        self.assertEqual(subprocess.check_output(["git", "worktree", "list", "--porcelain"], cwd=self.root, text=True).count("worktree "), 1)
        self.assertEqual(next(task["repo_status"] for task in load_repo_plan(self.root)["repo_tasks"] if task["repo_id"] == "parent"), "delivered")
        code, view = self.invoke("inspect")
        self.assertEqual(view["repo_project_view"]["repo_delivered_blocks"], ["parent"])
        self.assertEqual(view["repo_next_action"], "inspect")
        self.assertEqual(view["repo_project_view"]["repo_acceptance_progress"]["repo_passed"], 1)

    def test_delivery_record_survives_more_than_100_later_events(self) -> None:
        self.configure_delivery()
        self.complete_leaf()
        code, settled = self.settle_parent("python3 -c pass")
        self.assertEqual(code, 0, settled)
        scheduler = RepoScheduler(self.root)
        with scheduler._transaction() as connection:
            for index in range(110):
                scheduler._event(connection, "heartbeat", {"repo_sequence": index})
        code, delivered = self.invoke("deliver", "--repo-parent-task-id", "parent")
        self.assertEqual(code, 0, delivered)
        self.assertTrue(Path(delivered["repo_delivery"]["repo_artifact"]["repo_workspace_path"]).is_dir())

    def test_parent_checks_leave_scheduler_available_to_other_agents(self) -> None:
        self.configure_delivery()
        self.complete_leaf()
        scheduler = RepoScheduler(self.root)
        scheduler.register(repo_agent_id="observer", repo_adapter="generic", repo_session_id="observer", repo_capabilities=[])
        entered, resume = Event(), Event()

        def slow_checks(*args, **kwargs):
            entered.set()
            self.assertTrue(resume.wait(5), "test must release integration checks")
            return _run_integration_checks(*args, **kwargs)

        with patch("agent.repo_engine.repo_integration._run_integration_checks", side_effect=slow_checks), ThreadPoolExecutor(max_workers=2) as pool:
            integration = pool.submit(RepoIntegrator(scheduler).integrate_parent, repo_parent_task_id="parent", repo_checks=[("python3", "-c", "pass")])
            try:
                self.assertTrue(entered.wait(5))
                heartbeat = pool.submit(scheduler.heartbeat, repo_agent_id="observer")
                self.assertEqual(heartbeat.result(timeout=1)["repo_status"], "alive")
            finally:
                resume.set()
            self.assertEqual(integration.result(timeout=5)["repo_status"], "delivered")

    def test_inspect_reconciles_expired_lease_before_both_views(self) -> None:
        code, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "task-w4a16-route")
        self.assertEqual(code, 0, claimed)
        scheduler = RepoScheduler(self.root)
        with scheduler._transaction() as connection:
            connection.execute("UPDATE repo_leases SET repo_expires_at = 0")
        code, view = self.invoke("inspect")
        self.assertEqual(code, 0, view)
        self.assertNotIn("repo_plan", view)
        self.assertEqual(next(task["repo_status"] for task in view["repo_project_view"]["repo_leaf_tasks"] if task["repo_task_id"] == "task-w4a16-route"), "ready")
        code, detailed = self.invoke("inspect", "--detail")
        self.assertEqual(code, 0, detailed)
        self.assertEqual(detailed["repo_plan"], detailed["repo_scheduler"]["repo_plan"])

    def test_out_of_band_contract_change_rejects_the_old_integration_result(self) -> None:
        self.configure_delivery()
        self.complete_leaf()
        scheduler = RepoScheduler(self.root)
        entered, resume = Event(), Event()

        def slow_checks(*args, **kwargs):
            entered.set()
            self.assertTrue(resume.wait(5))
            return _run_integration_checks(*args, **kwargs)

        with patch("agent.repo_engine.repo_integration._run_integration_checks", side_effect=slow_checks), ThreadPoolExecutor(max_workers=1) as pool:
            integration = pool.submit(RepoIntegrator(scheduler).integrate_parent, repo_parent_task_id="parent", repo_checks=[("python3", "-c", "pass")])
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(RepoPlanError):
                    scheduler.replan(RepoPlanPatch("parent", repo_update_tasks=({"repo_id": "parent", "repo_acceptance": ["check:revised"]},)))
                # Simulate a file edit outside the guarded replan API. The
                # completion transaction must still reject the obsolete result.
                changed = load_repo_plan(self.root)
                next(task for task in changed["repo_tasks"] if task["repo_id"] == "parent")["repo_acceptance"] = ["check:revised"]
                save_repo_plan(self.root, changed)
            finally:
                resume.set()
            with self.assertRaisesRegex(RepoSchedulerError, "contract changed"):
                integration.result(timeout=5)
        state = scheduler.inspect()
        parent = next(task for task in state["repo_plan"]["repo_tasks"] if task["repo_id"] == "parent")
        self.assertEqual(parent["repo_status"], "blocked")
        self.assertEqual(parent["repo_acceptance"], ["check:revised"])
        diagnostic = next(event for event in state["repo_events"] if event["repo_event_type"] == "parent-integration-blocked")
        self.assertTrue(Path(diagnostic["repo_payload"]["repo_integration_path"]).is_dir())


    def test_committed_out_of_scope_changes_fail_challenge(self) -> None:
        self.configure_delivery()
        completed = self.complete_leaf(path="compiler/outside.txt")
        self.assertEqual(completed["repo_status"], "ready")
        self.assertTrue(completed["repo_challenge"]["repo_findings"])

    def test_parent_requires_all_acceptance_checks(self) -> None:
        self.configure_delivery(acceptance=["check:integrated", "check:second"])
        self.complete_leaf()
        code, result = self.settle_parent("integrated:python3 -c pass")
        self.assertEqual(code, 2, result)
        self.assertNotEqual(next(task["repo_status"] for task in load_repo_plan(self.root)["repo_tasks"] if task["repo_id"] == "parent"), "delivered")

    def test_delivery_rejects_stale_integration_before_merging(self) -> None:
        self.configure_delivery()
        self.complete_leaf()
        code, settled = self.settle_parent("python3 -c pass")
        self.assertEqual(code, 0, settled)
        workspace = Path(settled["repo_scheduler"]["repo_integration_path"])
        (workspace / "runtime/result.txt").write_text("changed after validation\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", "stale evidence"], cwd=workspace, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True)
        code, result = self.invoke("deliver", "--repo-parent-task-id", "parent")
        self.assertEqual(code, 2, result)
        self.assertIn("stale", result["repo_blockers"][0])
        self.assertEqual(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True), head)

    def test_failed_integration_retains_diagnostic_event(self) -> None:
        self.configure_delivery()
        self.complete_leaf()
        code, result = self.settle_parent("python3 -c 'raise SystemExit(1)'")
        self.assertEqual(code, 2, result)
        events = RepoScheduler(self.root).inspect()["repo_events"]
        self.assertTrue(any(event["repo_event_type"] == "parent-integration-blocked" for event in events))

    def test_candidate_settle_integrates_only_the_selected_winner(self) -> None:
        self.configure_candidate_delivery()
        first = self.complete_candidate_leaf("candidate-a", "check:leaf-a", "winner\n")
        second = self.complete_candidate_leaf("candidate-b", "check:leaf-b", "loser\n")
        self.assertEqual(first["repo_status"], "delivered")
        self.assertEqual(second["repo_status"], "delivered")
        code, settled = self.invoke(
            "settle", "--repo-candidate-group-id", "candidate-group",
            "--repo-check", "python3 -c \"from pathlib import Path; assert Path('runtime/result.txt').read_text() == 'winner\\\\n'\"",
        )
        self.assertEqual(code, 0, settled)
        self.assertEqual(settled["repo_status"], "delivered")
        state = RepoScheduler(self.root).inspect()
        statuses = {item["repo_task_id"]: item["repo_candidate_status"] for item in state["repo_attempts"]}
        self.assertEqual(statuses, {"candidate-a": "selected", "candidate-b": "superseded"})
        self.assertEqual(next(item["repo_status"] for item in load_repo_plan(self.root)["repo_tasks"] if item["repo_id"] == "parent"), "delivered")
        code, delivered = self.invoke("deliver", "--repo-parent-task-id", "parent")
        self.assertEqual(code, 0, delivered)
        self.assertEqual((self.root / "runtime/result.txt").read_text(), "winner\n")

    def test_nested_coordination_integrates_up_to_root(self) -> None:
        plan = load_repo_plan(self.root)
        root = plan["repo_tasks"][0]
        root.update(repo_id="root", repo_task_kind="coordination", repo_parent_task_id=None,
                    repo_status="ready", repo_risk="component", repo_scope=["runtime/"],
                    repo_acceptance=["check:root"], repo_shell_profile="default")
        mid = {
            "repo_id": "mid", "repo_title": "mid", "repo_description": "mid",
            "repo_task_kind": "coordination", "repo_parent_task_id": "root", "repo_candidate_group_id": None,
            "repo_depends_on": [], "repo_status": "ready", "repo_acceptance": ["check:mid"],
            "repo_outcome": "mid integration", "repo_scope": ["runtime/"], "repo_owner": "runtime",
            "repo_risk": "component", "repo_priority": 0, "repo_required_capabilities": [],
            "repo_shell_profile": "default", "repo_checks": [],
        }
        leaf = {
            "repo_id": "nested-leaf", "repo_title": "nested leaf", "repo_description": "nested leaf",
            "repo_task_kind": "execution", "repo_parent_task_id": "mid", "repo_candidate_group_id": None,
            "repo_depends_on": [], "repo_status": "ready", "repo_acceptance": ["check:leaf"],
            "repo_outcome": "nested result", "repo_scope": ["runtime/"], "repo_owner": "runtime",
            "repo_risk": "component", "repo_priority": 0, "repo_required_capabilities": [],
            "repo_shell_profile": "default", "repo_checks": [],
        }
        plan["repo_tasks"] = [root, mid, leaf]
        save_repo_plan(self.root, plan)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "nested graph"], cwd=self.root, check=True)
        code, claimed = self.invoke("run", "--repo-agent-id", "nested-agent", "--repo-task-id", "nested-leaf")
        self.assertEqual(code, 0, claimed)
        claim = claimed["repo_scheduler"]
        workspace = Path(claim["repo_workspace_path"])
        target = workspace / "runtime/result.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("nested\n", encoding="utf-8")
        subprocess.run(["git", "add", "runtime/result.txt"], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", "nested result"], cwd=workspace, check=True)
        with patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=lambda root, spec, command, **kwargs: subprocess.run(command, cwd=root, capture_output=True, text=True, **kwargs)):
            code, completed = self.invoke("run", "--repo-agent-id", "nested-agent", "--repo-lease-id", claim["repo_lease_id"],
                                          "--repo-execute", "--repo-check", "leaf:python3 -c pass")
        self.assertEqual(code, 0, completed)
        code, mid_result = self.invoke("settle", "--repo-parent-task-id", "mid", "--repo-check", "python3 -c pass")
        self.assertEqual(code, 0, mid_result)
        self.assertEqual(mid_result["repo_next_action"], "settle")
        code, progress = self.invoke("inspect")
        self.assertEqual(progress["repo_project_view"]["repo_acceptance_progress"]["repo_required"], 1)
        self.assertEqual(progress["repo_project_view"]["repo_acceptance_progress"]["repo_passed"], 0)
        code, root_result = self.invoke("settle", "--repo-parent-task-id", "root", "--repo-check", "python3 -c pass")
        self.assertEqual(code, 0, root_result)
        self.assertEqual(root_result["repo_status"], "delivered")
        self.assertEqual(root_result["repo_next_action"], "deliver")
        scheduler = RepoScheduler(self.root)
        with scheduler._transaction() as connection:
            for index in range(110):
                scheduler._event(connection, "heartbeat", {"repo_sequence": index})
        code, delivered = self.invoke("deliver", "--repo-parent-task-id", "root")
        self.assertEqual(code, 0, delivered)
        self.assertEqual(subprocess.check_output(["git", "worktree", "list", "--porcelain"], cwd=self.root, text=True).count("worktree "), 1)

    def test_candidate_loser_does_not_block_project_view(self) -> None:
        plan = {
            "repo_schema_version": 3,
            "repo_plan_id": "candidate-view",
            "repo_plan_revision": 1,
            "repo_initiative": "initiative-test",
            "repo_work_item": "work-item-test",
            "repo_tasks": [
                {"repo_id": "parent", "repo_title": "Parent", "repo_task_kind": "coordination", "repo_parent_task_id": None, "repo_candidate_group_id": None, "repo_depends_on": [], "repo_status": "checking", "repo_acceptance": []},
                {"repo_id": "winner", "repo_title": "Winner", "repo_task_kind": "execution", "repo_parent_task_id": "parent", "repo_candidate_group_id": "group", "repo_depends_on": [], "repo_status": "delivered", "repo_acceptance": ["check:winner"], "repo_scope": ["runtime/"]},
                {"repo_id": "loser", "repo_title": "Loser", "repo_task_kind": "execution", "repo_parent_task_id": "parent", "repo_candidate_group_id": "group", "repo_depends_on": [], "repo_status": "blocked", "repo_acceptance": ["check:loser"], "repo_scope": ["runtime/"]},
            ],
        }
        save_repo_plan(self.root, plan)
        code, document = self.invoke("inspect")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_project_view"]["repo_blocked_product_tasks"], [])


if __name__ == "__main__":
    unittest.main()

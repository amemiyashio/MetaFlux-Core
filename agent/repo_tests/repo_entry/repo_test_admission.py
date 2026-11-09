"""Rehearsal and human review are enforced by the real project entrypoint."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator
from agent.repo_engine.repo_admission import (
    RepoAdmissionError, inspect_repo_admission, record_repo_self_check,
    review_repo_self_check, repo_harness_digest,
)
from agent.repo_entry.repo_agentctl import repo_main
from agent.repo_adapters.repo_runtime import RepoAdapterRuntime
from agent.repo_tests.repo_fixtures import repo_fixture_plan, repo_fixture_self_check


class RepoAdmissionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        source = Path(__file__).resolve().parents[2]
        shutil.copytree(source / "repo_project", self.root / "agent/repo_project")
        repo_fixture_plan(self.root)
        (self.root / "agent/repo-goal.json").write_text(json.dumps({"repo_objective": "admission fixture"}))
        (self.root / ".gitignore").write_text("agent/agent_tmp/\n")
        for argv in (["git", "init", "-q"], ["git", "config", "user.name", "Fixture"],
                     ["git", "config", "user.email", "fixture@example.invalid"],
                     ["git", "add", "."], ["git", "commit", "-qm", "fixture"]):
            subprocess.run(argv, cwd=self.root, check=True)

    def tearDown(self):
        self.temporary.cleanup()

    def invoke(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = repo_main(["--json", "--root", str(self.root), *args])
        return code, json.loads(output.getvalue())

    def review(self, report, decision="approve"):
        return self.invoke("review", "--repo-report", str(report), "--repo-decision", decision,
                           "--repo-reviewer", "fixture human")

    def test_missing_rehearsal_blocks_all_product_mutations(self):
        plan = self.root / "agent/repo_project/repo-plan.json"
        original = plan.read_bytes()
        code, view = self.invoke("inspect")
        self.assertEqual(code, 0)
        self.assertEqual(view["repo_next_action"], "self-check")
        self.assertEqual(view["repo_project_view"]["repo_acceptance_progress"]["repo_passed"], 0)
        for args in (("run",), ("replan", "--repo-patch", "{}"),
                     ("settle", "--repo-parent-task-id", "parent"), ("deliver",)):
            code, result = self.invoke(*args)
            self.assertEqual(code, 2, result)
            self.assertEqual(result["repo_next_action"], "self-check")
        self.assertEqual(plan.read_bytes(), original)

    def test_passed_report_still_requires_human_then_run_can_claim(self):
        report = repo_fixture_self_check(self.root, approve=False)
        code, result = self.invoke("run")
        self.assertEqual(code, 2)
        self.assertEqual(result["repo_next_action"], "review")
        code, approved = self.review(report)
        self.assertEqual(code, 0, approved)
        self.assertEqual(approved["repo_admission"]["repo_gate_status"], "approved")
        self.assertNotIn("repo_scheduler", approved)
        code, claimed = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "task-w4a16-route")
        self.assertEqual(code, 0, claimed)
        self.assertEqual(claimed["repo_status"], "implementing")
        # Recovery remains possible even after qualification inputs change.
        (self.root / "AGENTS.md").write_text("updated policy")
        code, handoff = self.invoke("handoff", "--repo-agent-id", "worker", "--repo-lease-id",
                                  claimed["repo_scheduler"]["repo_lease_id"], "--repo-reason", "switch")
        self.assertEqual(code, 0, handoff)
        self.assertEqual(handoff["repo_next_action"], "self-check")

    def test_reject_and_failed_or_incomplete_report_never_admit_work(self):
        report = repo_fixture_self_check(self.root, approve=False)
        self.assertEqual(self.review(report, "reject")[0], 0)
        self.assertEqual(self.invoke("run")[1]["repo_next_action"], "self-check")
        repo_fixture_self_check(self.root, approve=False, status="failed")
        self.assertEqual(self.review(report)[0], 2)
        report = repo_fixture_self_check(self.root, approve=False)
        document = json.loads(report.read_text())
        document["repo_checks"] = document["repo_checks"][:-1]
        report.write_text(json.dumps(document))
        record_repo_self_check(self.root, report)
        self.assertEqual(self.review(report)[0], 2)

    def test_review_binds_exact_current_report_and_harness_inputs(self):
        report = repo_fixture_self_check(self.root, approve=False)
        other = report.with_name("other-report.json")
        shutil.copyfile(report, other)
        self.assertEqual(self.review(other)[0], 2)
        self.assertEqual(self.review(report)[0], 0)
        # A product plan revision does not require another admission ceremony.
        before = repo_harness_digest(self.root)
        plan = self.root / "agent/repo_project/repo-plan.json"
        document = json.loads(plan.read_text())
        document["repo_plan_revision"] += 1
        plan.write_text(json.dumps(document))
        self.assertEqual(before, repo_harness_digest(self.root))
        self.assertEqual(inspect_repo_admission(self.root)["repo_gate_status"], "approved")
        (self.root / "flake.lock").write_text("changed environment")
        self.assertEqual(inspect_repo_admission(self.root)["repo_next_action"], "self-check")

    def test_changed_report_blocks_work_and_pending_health_keeps_review_anchor(self):
        report = repo_fixture_self_check(self.root)
        report.write_text(report.read_text() + " ")
        self.assertEqual(self.invoke("run")[0], 2)
        report = repo_fixture_self_check(self.root)
        record_repo_self_check(self.root, report.parent / "pending-report.json")
        self.assertEqual(inspect_repo_admission(self.root)["repo_next_action"], "self-check")
        self.assertEqual(inspect_repo_admission(self.root)["repo_review"]["repo_report_path"], str(report))

    def test_same_version_recheck_preserves_exact_approved_report(self):
        approved = repo_fixture_self_check(self.root)
        original_review = inspect_repo_admission(self.root)["repo_review"]
        latest = repo_fixture_self_check(self.root, approve=False)
        gate = inspect_repo_admission(self.root)
        self.assertNotEqual(approved, latest)
        self.assertEqual(gate["repo_gate_status"], "approved")
        self.assertEqual(gate["repo_report_path"], str(latest))
        self.assertEqual(gate["repo_approved_report_path"], str(approved))
        self.assertEqual(gate["repo_review"], original_review)

    def test_product_records_readmes_and_development_tests_retain_review(self):
        paths = ("agent/repo-goal.json", "agent/repo_project/repo-plan.json",
                 "agent/repo-readme.md", "agent/repo_project/repo-readme.md",
                 "agent/repo_tests/repo_core/repo_test_scheduler.py")
        for relative in paths:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text("initial development content\n")
        approved = repo_fixture_self_check(self.root)
        original_review = inspect_repo_admission(self.root)["repo_review"]
        before = repo_harness_digest(self.root)
        for relative in paths:
            with self.subTest(path=relative):
                path = self.root / relative
                path.write_text(path.read_text() + "\n")
                self.assertEqual(repo_harness_digest(self.root), before)
                self.assertEqual(inspect_repo_admission(self.root)["repo_gate_status"], "approved")
        # New development tests also retain the reviewed execution version.
        (self.root / "agent/repo_tests/repo_core/repo_test_new.py").write_text("# regression\n")
        self.assertEqual(repo_harness_digest(self.root), before)
        latest = repo_fixture_self_check(self.root, approve=False)
        gate = inspect_repo_admission(self.root)
        self.assertNotEqual(approved, latest)
        self.assertEqual(gate["repo_gate_status"], "approved")
        self.assertEqual(gate["repo_review"], original_review)

    def test_development_test_health_failure_blocks_until_recovery_without_new_review(self):
        approved = repo_fixture_self_check(self.root)
        path = self.root / "agent/repo_tests/repo_core/repo_test_new.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# changed regression\n")
        record_repo_self_check(self.root, approved.parent / "pending-report.json")
        self.assertEqual(inspect_repo_admission(self.root)["repo_gate_status"], "self-check-required")
        repo_fixture_self_check(self.root, approve=False, status="failed")
        self.assertEqual(self.invoke("run")[0], 2)
        repo_fixture_self_check(self.root, approve=False)
        gate = inspect_repo_admission(self.root)
        self.assertEqual(gate["repo_gate_status"], "approved")
        self.assertEqual(gate["repo_approved_report_path"], str(approved))

    def test_execution_policy_and_acceptance_inputs_still_require_new_review(self):
        for relative in (
            "agent/repo_engine/repo_executor.py",
            "agent/repo_engine/repo_measurements.py",
            "agent/repo_engine/new_runtime.py",
            "agent/repo_engine/repo-plan.json",  # Only the actual product plan is exempt.
            "agent/repo_entry/repo-protocol.md",
            "agent/repo_project/repo-profile.json",
            "agent/repo_project/repo-risk-profiles.json",
            "agent/repo_schemas/repo-task.schema.json",
            "agent/repo_tests/repo_core/repo_test_measurements.py",
            "agent/repo_tests/repo_core/repo_test_route.py",
            "agent/repo_tests/repo_fixtures.py",
            "agent/repo_tests/repo_core/__init__.py",
            ".agents/skills/repo-agent-conformance/SKILL.md",
            "nix/runtime.nix", "flake.lock",
            "tests/architecture/registration.cmake",
            "tests/architecture/test_module_layout.py",
            "tests/architecture/test_layer_boundaries.py",
            "tests/architecture/worker_lifetime.cpp",
            "runtime/session/tests/providers.cpp",
            "runtime/session/tests/CMakeLists.txt",
            "runtime/assembly/tests/backend_fixture.c",
            "runtime/assembly/tests/plugin_loader.cpp",
            "runtime/assembly/tests/sdk.py",
            "runtime/assembly/tests/CMakeLists.txt",
            "compute/targets/amd/rdna3/worker/tests/worker_access.hpp",
            "runtime/execution/tests/execution_test.c",
            "tests/architecture/compute_semantics.cpp",
            "compiler/core/tests/CMakeLists.txt",
            "tests/architecture/execution_modules.cpp",
            "tests/architecture/registered_compute.cpp",
            "execution/amd/kfd/tests/test_kernel_fixture.hpp",
            "execution/amd/kfd/core/tests/core_test.c",
            "compute/targets/amd/rdna3/dispatch/tests/dispatch_test.c",
            "tools/check-component-graph.py",
            "cmake/MetaFluxComponentGraph.cmake",
        ):
            with self.subTest(path=relative):
                repo_fixture_self_check(self.root)
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text((path.read_text() if path.exists() else "") + "\n")
                self.assertEqual(inspect_repo_admission(self.root)["repo_gate_status"], "self-check-required")
                repo_fixture_self_check(self.root, approve=False)
                gate = inspect_repo_admission(self.root)
                self.assertEqual(gate["repo_gate_status"], "awaiting-human-review")
                self.assertIsNone(gate["repo_review"])

    def test_failed_health_blocks_then_same_version_recovery_uses_original_review(self):
        approved = repo_fixture_self_check(self.root)
        repo_fixture_self_check(self.root, approve=False, status="failed")
        self.assertEqual(self.invoke("run")[0], 2)
        latest = repo_fixture_self_check(self.root, approve=False)
        gate = inspect_repo_admission(self.root)
        self.assertEqual(gate["repo_gate_status"], "approved")
        self.assertEqual(gate["repo_report_path"], str(latest))
        self.assertEqual(gate["repo_approved_report_path"], str(approved))

    def test_changed_harness_recheck_requires_new_human_review(self):
        repo_fixture_self_check(self.root)
        (self.root / "AGENTS.md").write_text("new trust inputs")
        repo_fixture_self_check(self.root, approve=False)
        gate = inspect_repo_admission(self.root)
        self.assertEqual(gate["repo_gate_status"], "awaiting-human-review")
        self.assertIsNone(gate["repo_review"])

    def test_each_project_hook_change_invalidates_review(self):
        for relative in (".codex/hooks.json", ".claude/settings.json", ".zcode/config.json", ".githooks/pre-commit"):
            with self.subTest(hook=relative):
                repo_fixture_self_check(self.root)
                self.assertEqual(inspect_repo_admission(self.root)["repo_gate_status"], "approved")
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("changed project hook\n")
                self.assertEqual(inspect_repo_admission(self.root)["repo_next_action"], "self-check")

    def test_public_self_check_records_gate_without_claiming_task(self):
        def execute(root, *, full):
            self.assertEqual(root, self.root)
            self.assertTrue(full)
            report = repo_fixture_self_check(root, approve=False)
            return {**json.loads(report.read_text()), "repo_report_path": str(report),
                    "repo_gate_status": "awaiting-human-review", "repo_next_action": "review"}
        with patch("agent.repo_engine.repo_conformance.run_repo_conformance", side_effect=execute):
            code, checked = self.invoke("self-check", "--full")
        self.assertEqual(code, 0, checked)
        self.assertEqual(checked["repo_next_action"], "review")
        self.assertEqual(self.invoke("run")[0], 2)

    def test_all_adapters_observe_gate_and_cannot_auto_approve(self):
        for adapter in ("generic", "codex", "claude", "zcode", "deepseek-harness"):
            runtime = RepoAdapterRuntime(adapter, self.root)
            start = runtime.handle({"event": "session-start"})
            self.assertEqual(start["next_action"], "self-check")
            response = runtime.handle({"event": "task-request", "payload": {
                "task_id": "task-w4a16-route", "repo_parent_task_id": "parent", "repo_plan_patch": {},
            }})
            self.assertEqual(response["status"], "blocked")
            self.assertEqual(response["next_action"], "self-check")
            review = runtime.handle({"event": "tool-call", "payload": {"command": "review"}})
            self.assertEqual(review["status"], "blocked")
            self.assertIn("direct CLI", review["diagnostics"][0])
            event = runtime.normalize({"event": "tool-call", "payload": {"command": "self-check", "repo_full": True}})
            self.assertEqual(runtime._event_args(event), ["self-check", "--full"])

    def test_gate_record_matches_schema(self):
        repo_fixture_self_check(self.root)
        source = Path(__file__).resolve().parents[2]
        schema = json.loads((source / "repo_schemas/repo-admission.schema.json").read_text())
        document = json.loads((self.root / "agent/agent_tmp/harness/repo-admission.json").read_text())
        self.assertEqual([], list(Draft202012Validator(schema).iter_errors(document)))

    def test_internal_check_needs_live_task_context_and_current_admission(self):
        from agent.repo_engine.repo_execution_context import require_repo_execution_context
        from agent.repo_entry.repo_checkctl import run_repo_acceptance_check
        with self.assertRaises(ValueError):
            require_repo_execution_context(self.root, repo_check_id="unit")
        report = run_repo_acceptance_check(self.root, "unit")
        self.assertEqual(report["repo_status"], "blocked")
        self.assertEqual(report["repo_commands"], [])
        self.assertFalse((self.root / "agent/agent_tmp/acceptance").exists())
        repo_fixture_self_check(self.root)
        code, result = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "task-w4a16-route")
        self.assertEqual(code, 0, result)
        claim = result["repo_scheduler"]
        workspace = Path(claim["repo_workspace_path"])
        context = require_repo_execution_context(workspace, repo_check_id="unit")
        self.assertEqual(context["repo_attempt_id"], claim["repo_attempt_id"])
        with self.assertRaises(ValueError):
            require_repo_execution_context(workspace, repo_check_id="other")
        (self.root / "AGENTS.md").write_text("changed policy")
        with self.assertRaises(RepoAdmissionError):
            require_repo_execution_context(workspace, repo_check_id="unit")
        self.invoke("handoff", "--repo-agent-id", "worker", "--repo-lease-id", claim["repo_lease_id"], "--repo-reason", "fixture switch")
        repo_fixture_self_check(self.root)
        with self.assertRaises(ValueError):
            require_repo_execution_context(workspace, repo_check_id="unit")

    def test_context_file_alone_does_not_authorize_execution(self):
        from agent.repo_engine.repo_execution_context import require_repo_execution_context
        repo_fixture_self_check(self.root)
        code, result = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "task-w4a16-route")
        claim = result["repo_scheduler"]
        workspace = Path(claim["repo_workspace_path"])
        path = workspace / "agent/agent_tmp/harness/repo-scheduler.json"
        context = json.loads(path.read_text())
        context["repo_attempt_id"] = "invented"
        path.write_text(json.dumps(context))
        with self.assertRaises(ValueError):
            require_repo_execution_context(workspace, repo_check_id="unit")

    def test_host_helper_blocks_before_starting_subprocess_without_context(self):
        from agent.repo_entry.repo_host_privilege import repo_main as host_main
        with patch("agent.repo_entry.repo_host_privilege.Path.cwd", return_value=self.root), \
             patch("agent.repo_entry.repo_host_privilege.subprocess.run") as runner, \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(host_main(["driver", "gpu-recover"]), 2)
        runner.assert_not_called()

    def test_expired_lease_and_changed_contract_reject_internal_checks(self):
        from agent.repo_engine.repo_execution_context import require_repo_execution_context
        repo_fixture_self_check(self.root)
        code, result = self.invoke("run", "--repo-agent-id", "worker", "--repo-task-id", "task-w4a16-route")
        self.assertEqual(code, 0, result)
        claim = result["repo_scheduler"]
        workspace = Path(claim["repo_workspace_path"])
        database = self.root / "agent/agent_tmp/harness/metaflux-agent-scheduler.sqlite"
        with contextlib.closing(sqlite3.connect(database)) as connection:
            connection.execute("UPDATE repo_leases SET repo_expires_at = 0 WHERE repo_lease_id = ?", (claim["repo_lease_id"],))
            connection.commit()
        with self.assertRaises(ValueError):
            require_repo_execution_context(workspace, repo_check_id="unit")
        with contextlib.closing(sqlite3.connect(database)) as connection:
            connection.execute("UPDATE repo_leases SET repo_expires_at = 1e20 WHERE repo_lease_id = ?", (claim["repo_lease_id"],))
            connection.commit()
        path = self.root / "agent/repo_project/repo-plan.json"
        plan = json.loads(path.read_text())
        next(task for task in plan["repo_tasks"] if task["repo_id"] == claim["repo_task_id"])["repo_outcome"] = "Changed acceptance contract"
        path.write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            require_repo_execution_context(workspace, repo_check_id="unit")

    def test_fabricated_parent_context_requires_a_real_integration_event(self):
        from agent.repo_engine.repo_execution_context import require_repo_execution_context
        from agent.repo_engine.repo_scheduler import RepoScheduler
        repo_fixture_self_check(self.root)
        RepoScheduler(self.root)
        context = self.root / "agent/agent_tmp/harness/repo-scheduler.json"
        context.write_text(json.dumps({"repo_scheduler_root": str(self.root),
            "repo_task_id": "goal-serving", "repo_integration_id": "invented"}))
        with self.assertRaises(ValueError):
            require_repo_execution_context(self.root, repo_check_id="integrated")

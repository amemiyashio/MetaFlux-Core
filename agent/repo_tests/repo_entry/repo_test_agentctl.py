#!/usr/bin/env python3
"""End-to-end tests for the single agentctl entrypoint."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent.repo_engine.repo_delivery import RepoDeliveryIdentity
from agent.repo_entry.repo_agentctl import repo_main


class AgentCtlIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "agent" / "repo_project").mkdir(parents=True)
        source_project = Path(__file__).resolve().parents[2] / "repo_project"
        shutil.copy(source_project / "repo-risk-profiles.json", self.root / "agent" / "repo_project" / "repo-risk-profiles.json")
        shutil.copytree(source_project / "repo_owners", self.root / "agent" / "repo_project" / "repo_owners")
        source_project = Path(__file__).resolve().parents[2] / "repo_project"
        shutil.copytree(source_project, self.root / "agent" / "repo_project", dirs_exist_ok=True)
        (self.root / "agent" / "repo-goal.json").write_text(
            json.dumps({"repo_objective": "exercise the harness"}) + "\n", encoding="utf-8"
        )
        (self.root / ".gitignore").write_text("agent/repo_tmp/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "harness@example.invalid"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Harness Test"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=self.root, check=True)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def invoke(self, *args: str) -> tuple[int, dict]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = repo_main(["--json", "--root", str(self.root), *args])
        return code, json.loads(output.getvalue())

    def assert_delivery_shape(self, document: dict) -> RepoDeliveryIdentity:
        schema = json.loads(
            (Path(__file__).resolve().parents[2] / "repo_schemas" / "repo-delivery.schema.json").read_text(encoding="utf-8")
        )
        delivery_document = document["repo_delivery"]
        self.assertEqual(set(delivery_document), set(schema["properties"]))
        self.assertTrue(set(schema["required"]).issubset(delivery_document))
        return RepoDeliveryIdentity.from_dict(delivery_document)

    def start(self, *, check: str = 'unit:python3 -c "print(\'ok\')"', repo_publication: str = "local") -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "exercise the harness",
            "--success-condition",
            "check:unit" if check.startswith("unit:") else "check:bad",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "component",
            "--repo-publication",
            repo_publication,
            "--check",
            check,
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "ready")
        code, document = self.invoke("next")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "implementing")

    def test_successful_task_records_delivery_identity(self) -> None:
        self.start()
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        code, document = self.invoke("check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "checking")
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_decision"], "pass")
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "delivered")
        delivery = self.assert_delivery_shape(document)
        self.assertEqual(delivery.repo_publication, "local")
        self.assertEqual(delivery.repo_artifact["repo_artifact_type"], "local-delivery")
        self.assertIsNone(delivery.repo_commit)
        self.assertEqual(document["repo_delivery"]["repo_commit_or_artifact"]["repo_commit"], None)
        self.assertEqual(document["repo_delivery"]["repo_identity_digest"], delivery.repo_identity_digest)

    def test_plan_task_is_the_same_lifecycle_as_runtime_state(self) -> None:
        self.start()

        def task_status() -> str:
            plan = json.loads((self.root / "agent" / "repo_project" / "repo-plan.json").read_text(encoding="utf-8"))
            return next(item["repo_status"] for item in plan["repo_tasks"] if item["repo_id"] == "task-w4a16-route")

        self.assertEqual(task_status(), "implementing")
        goal = json.loads((self.root / "agent" / "repo-goal.json").read_text(encoding="utf-8"))
        self.assertEqual(goal["repo_execution"]["repo_active_task"], "task-w4a16-route")
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(task_status(), "checking")
        self.assertEqual(self.invoke("challenge")[0], 0)
        self.assertEqual(task_status(), "checking")
        self.assertEqual(self.invoke("deliver")[0], 0)
        self.assertEqual(task_status(), "delivered")
        goal = json.loads((self.root / "agent" / "repo-goal.json").read_text(encoding="utf-8"))
        self.assertIsNone(goal["repo_execution"]["repo_active_task"])
        self.assertEqual(goal["repo_execution"]["repo_next_action"], "start-task")

    def test_commit_publication_creates_exact_delivery_commit(self) -> None:
        self.start(repo_publication="commit")
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        delivery = self.assert_delivery_shape(document)
        after = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        self.assertNotEqual(after, before)
        self.assertEqual(delivery.repo_publication, "commit")
        self.assertEqual(delivery.repo_commit, after)
        self.assertEqual(delivery.repo_head_revision, after)
        self.assertEqual(document["repo_delivery"]["repo_commit_or_artifact"]["repo_commit"], after)

    def test_failed_check_enters_repair_and_recovery_invalidates_evidence(self) -> None:
        self.start(check='bad:python3 -c "raise SystemExit(3)"')
        (self.root / "src").mkdir()
        (self.root / "src" / "value.txt").write_text("bad\n", encoding="utf-8")
        code, document = self.invoke("check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "checking")
        self.assertTrue(document["repo_findings"])
        code, document = self.invoke("recover", "--reason", "fix the failing check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "implementing")
        self.assertTrue(document["repo_invalidated_evidence"])
        self.assertTrue((self.root / "agent" / "repo_tmp" / "harness" / "repo-diagnostics.json").exists())
        self.assertFalse((self.root / "agent" / "repo_tmp" / "harness" / "repo-evidence.json").exists())

    def test_missing_success_condition_enters_repair_with_evidence_finding(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "require a concrete success condition",
            "--success-condition",
            "check:missing",
            "--repo-scope",
            "src/",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        code, document = self.invoke("check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "checking")
        self.assertTrue(any(item["repo_id"] == "MF-SUCCESS-001" for item in document["repo_findings"]))

    def test_stale_evidence_becomes_repair_required(self) -> None:
        self.start()
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("one\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        source.write_text("two\n", encoding="utf-8")
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "checking")
        self.assertTrue(any(item["repo_id"] == "MF-EVIDENCE-STALE" for item in document["repo_findings"]))

    def test_publish_without_transport_is_blocked(self) -> None:
        self.start(repo_publication="publish")
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("deliver")
        self.assertEqual(code, 2)
        self.assertEqual(document["repo_status"], "blocked")
        self.assertIn("transport", document["repo_blockers"][0])

    def test_publish_with_recorded_transport_binds_commit_and_receipt(self) -> None:
        config = self.root / "agent" / "repo_tmp" / "transport.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            json.dumps({
                "repo_id": "recorded-fixture",
                "repo_kind": "recorded",
                "repo_record_path": "agent/repo_tmp/harness/publish-request.json",
            }) + "\n",
            encoding="utf-8",
        )
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "exercise canonical publish",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "component",
            "--repo-publication",
            "publish",
            "--publish-transport",
            "agent/repo_tmp/transport.json",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "delivered")
        delivery = self.assert_delivery_shape(document)
        self.assertEqual(delivery.repo_publication, "publish")
        self.assertEqual(delivery.repo_commit, document["repo_head_revision"])
        self.assertEqual(delivery.repo_artifact["repo_artifact_type"], "canonical-publish")
        self.assertTrue((self.root / "agent" / "repo_tmp" / "harness" / "publish-request.json").exists())
        request = json.loads(
            (self.root / "agent" / "repo_tmp" / "harness" / "publish-request.json").read_text(encoding="utf-8")
        )
        self.assertEqual(request["repo_delivery"]["repo_commit"], delivery.repo_commit)
        self.assertEqual(delivery.repo_artifact["repo_request_id"], request["repo_delivery"]["repo_identity_digest"])

    def test_publish_defaults_to_repository_origin_remote(self) -> None:
        remote = self.root.parent / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
        subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=self.root, check=True)
        self.start(repo_publication="publish")
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        delivery = self.assert_delivery_shape(document)
        self.assertEqual(delivery.repo_artifact["repo_artifact_type"], "canonical-publish")
        self.assertEqual(delivery.repo_artifact["receipt"]["repo_artifact"]["repo_artifact_type"], "git-publish")
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=self.root, text=True).strip()
        remote_head = subprocess.check_output(
            ["git", "ls-remote", "--heads", "origin", f"refs/heads/{branch}"], cwd=self.root, text=True
        ).split()[0]
        self.assertEqual(remote_head, delivery.repo_commit)

    def test_requested_roast_checker_is_reported_and_uses_common_findings(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "exercise roast",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "performance",
            "--checker",
            "roast",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.py"
        source.parent.mkdir()
        source.write_text("# TODO: finish this path\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertIn("roast", document["repo_checkers"])
        self.assertTrue(any(item["repo_id"] == "MF-ROAST-UNFINISHED-MARKER" for item in document["repo_findings"]))

    def test_high_risk_checker_selection_keeps_roast_enabled(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "qualify performance behavior",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "benchmark/",
            "--repo-risk",
            "performance",
            "--checker",
            "correctness",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertIn("roast", document["repo_checkers"])

    def test_performance_delivery_accepts_explicit_benchmark_and_hardware_metadata(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "qualify benchmark behavior",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "benchmark/",
            "--repo-risk",
            "performance",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "benchmark" / "result.txt"
        source.parent.mkdir()
        source.write_text("baseline=1\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        code, document = self.invoke(
            "challenge",
            "--repo-metadata",
            json.dumps({
                "benchmark": {"repo_status": "passed", "repo_regression": False},
                "hardware": {"repo_status": "passed", "repo_available": True},
            }),
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_decision"], "pass")
        self.assertIn("roast", document["repo_checkers"])

    def test_challenge_metadata_is_persisted_and_state_keeps_only_references(self) -> None:
        self.start()
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        evidence_path = self.root / "agent" / "repo_tmp" / "harness" / "repo-evidence.json"
        before = json.loads(evidence_path.read_text(encoding="utf-8"))["repo_digest"]
        code, document = self.invoke(
            "challenge",
            "--repo-metadata",
            json.dumps({"hardware": {"repo_status": "passed", "repo_available": True}}),
        )
        self.assertEqual(code, 0, document)
        persisted = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.assertNotEqual(before, persisted["repo_digest"])
        self.assertEqual(persisted["repo_metadata"]["hardware"]["repo_status"], "passed")
        state = json.loads((self.root / "agent" / "repo_tmp" / "harness" / "repo-run.json").read_text(encoding="utf-8"))["repo_state"]
        self.assertEqual(state["repo_evidence_digest"], persisted["repo_digest"])
        self.assertEqual(state["repo_findings_digest"], document["repo_findings_digest"])
        self.assertNotIn("evidence", state)
        self.assertNotIn("repo_findings", state)

    def test_maintenance_uses_focused_path_without_component_challenge(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "refresh generated repo_metadata",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "maintenance",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        task = json.loads((self.root / "agent" / "repo_tmp" / "harness" / "repo-run.json").read_text(encoding="utf-8"))["repo_context"]
        self.assertEqual(task["repo_risk"], "maintenance")
        self.assertEqual(task["repo_metadata"]["policy"]["repo_risk"], "maintenance")
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_checkers"], [])
        self.assertEqual(document["repo_decision"], "pass")

    def test_repair_command_reopens_repair_required_task(self) -> None:
        self.start(check='bad:python3 -c "raise SystemExit(3)"')
        (self.root / "src").mkdir()
        (self.root / "src" / "value.txt").write_text("bad\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        code, document = self.invoke("repair", "--reason", "fix failing check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "checking")
        self.assertTrue(document["repo_invalidated_evidence"])
        self.assertFalse((self.root / "agent" / "repo_tmp" / "harness" / "repo-evidence.json").exists())

    def test_repair_then_recheck_and_deliver_closes_the_task(self) -> None:
        self.start(check='unit:python3 -c "import pathlib; raise SystemExit(3) if pathlib.Path(\'src/value.txt\').read_text() == \'bad\\n\' else SystemExit(0)"')
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("bad\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("repair", "--reason", "repair fixture")[0], 0)
        source.write_text("good\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "delivered")

    def test_tampered_findings_with_same_id_is_rejected(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "exercise findings repo_digest",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "performance",
            "--checker",
            "roast",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("# TODO: repo_digest fixture\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        findings_path = self.root / "agent" / "repo_tmp" / "harness" / "repo-findings.json"
        findings = json.loads(findings_path.read_text(encoding="utf-8"))
        findings[0]["repo_claim"] = "tampered"
        findings_path.write_text(json.dumps(findings) + "\n", encoding="utf-8")
        code, document = self.invoke("inspect")
        self.assertEqual(code, 2)
        self.assertIn("repo_digest", document["repo_blockers"][0])

    def test_check_persists_checking_before_runner_failure(self) -> None:
        from unittest.mock import patch

        self.start()
        with patch("agent.repo_entry.repo_agentctl.run_repo_check", side_effect=RuntimeError("runner interrupted")):
            with self.assertRaises(RuntimeError):
                self.invoke("check")
        state = json.loads((self.root / "agent" / "repo_tmp" / "harness" / "repo-run.json").read_text(encoding="utf-8"))["repo_state"]
        self.assertEqual(state["repo_status"], "checking")
        code, document = self.invoke("recover", "--reason", "runner interrupted")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["repo_status"], "implementing")

    def test_missing_canonical_findings_file_is_rejected(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "exercise canonical findings",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "performance",
            "--checker",
            "roast",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("# TODO: inspect this warning\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        findings_path = self.root / "agent" / "repo_tmp" / "harness" / "repo-findings.json"
        findings_path.unlink()
        code, document = self.invoke("inspect")
        self.assertEqual(code, 2)
        self.assertIn("repo_findings", document["repo_blockers"][0])

    def test_inspect_expands_canonical_findings_for_agent_response(self) -> None:
        code, document = self.invoke(
            "start",
            "--repo-objective",
            "inspect canonical findings",
            "--success-condition",
            "check:unit",
            "--repo-scope",
            "src/",
            "--repo-risk",
            "performance",
            "--checker",
            "roast",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("# TODO: inspect this warning\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("inspect")
        self.assertEqual(code, 0, document)
        self.assertTrue(document["repo_findings"])
        self.assertTrue(all("repo_remediation" in item for item in document["repo_findings"]))


if __name__ == "__main__":
    unittest.main()

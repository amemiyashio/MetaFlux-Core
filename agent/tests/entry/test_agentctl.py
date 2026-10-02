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

from agent.engine.delivery import Delivery
from agent.entry.agentctl import main


class AgentCtlIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "agent" / "project").mkdir(parents=True)
        source_project = Path(__file__).resolve().parents[2] / "project"
        shutil.copy(source_project / "risk-profiles.json", self.root / "agent" / "project" / "risk-profiles.json")
        shutil.copytree(source_project / "owners", self.root / "agent" / "project" / "owners")
        source_project = Path(__file__).resolve().parents[2] / "project"
        shutil.copytree(source_project, self.root / "agent" / "project", dirs_exist_ok=True)
        (self.root / "agent" / "goal.json").write_text(
            json.dumps({"objective": "exercise the harness"}) + "\n", encoding="utf-8"
        )
        (self.root / ".gitignore").write_text("agent/tmp/\n", encoding="utf-8")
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
            code = main(["--json", "--root", str(self.root), *args])
        return code, json.loads(output.getvalue())

    def assert_delivery_shape(self, document: dict) -> Delivery:
        schema = json.loads(
            (Path(__file__).resolve().parents[2] / "schemas" / "delivery.schema.json").read_text(encoding="utf-8")
        )
        delivery_document = document["delivery"]
        self.assertEqual(set(delivery_document), set(schema["properties"]))
        self.assertTrue(set(schema["required"]).issubset(delivery_document))
        return Delivery.from_dict(delivery_document)

    def start(self, *, check: str = 'unit:python3 -c "print(\'ok\')"', publication: str = "local") -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "exercise the harness",
            "--success-condition",
            "check:unit" if check.startswith("unit:") else "check:bad",
            "--scope",
            "src/",
            "--risk",
            "component",
            "--publication",
            publication,
            "--check",
            check,
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "ready")
        code, document = self.invoke("next")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "implementing")

    def test_successful_task_records_delivery_identity(self) -> None:
        self.start()
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        code, document = self.invoke("check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "checking")
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["decision"], "pass")
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "delivered")
        delivery = self.assert_delivery_shape(document)
        self.assertEqual(delivery.publication, "local")
        self.assertEqual(delivery.artifact["artifact_type"], "local-delivery")
        self.assertIsNone(delivery.commit)
        self.assertEqual(document["delivery"]["commit_or_artifact"]["commit"], None)
        self.assertEqual(document["delivery"]["identity_digest"], delivery.identity_digest)

    def test_commit_publication_creates_exact_delivery_commit(self) -> None:
        self.start(publication="commit")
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
        self.assertEqual(delivery.publication, "commit")
        self.assertEqual(delivery.commit, after)
        self.assertEqual(delivery.head_revision, after)
        self.assertEqual(document["delivery"]["commit_or_artifact"]["commit"], after)

    def test_failed_check_enters_repair_and_recovery_invalidates_evidence(self) -> None:
        self.start(check='bad:python3 -c "raise SystemExit(3)"')
        (self.root / "src").mkdir()
        (self.root / "src" / "value.txt").write_text("bad\n", encoding="utf-8")
        code, document = self.invoke("check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "repair-required")
        self.assertTrue(document["findings"])
        code, document = self.invoke("recover", "--reason", "fix the failing check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "implementing")
        self.assertTrue(document["invalidated_evidence"])
        self.assertTrue((self.root / "agent" / "tmp" / "harness" / "diagnostics.json").exists())
        self.assertFalse((self.root / "agent" / "tmp" / "harness" / "evidence.json").exists())

    def test_missing_success_condition_enters_repair_with_evidence_finding(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "require a concrete success condition",
            "--success-condition",
            "check:missing",
            "--scope",
            "src/",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(self.invoke("next")[0], 0)
        code, document = self.invoke("check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "repair-required")
        self.assertTrue(any(item["id"] == "MF-SUCCESS-001" for item in document["findings"]))

    def test_stale_evidence_becomes_repair_required(self) -> None:
        self.start()
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("one\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        source.write_text("two\n", encoding="utf-8")
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "repair-required")
        self.assertTrue(any(item["id"] == "MF-EVIDENCE-STALE" for item in document["findings"]))

    def test_publish_without_transport_is_blocked(self) -> None:
        self.start(publication="publish")
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("deliver")
        self.assertEqual(code, 2)
        self.assertEqual(document["status"], "blocked")
        self.assertIn("transport", document["blockers"][0])

    def test_publish_with_recorded_transport_binds_commit_and_receipt(self) -> None:
        config = self.root / "agent" / "tmp" / "transport.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            json.dumps({
                "id": "recorded-fixture",
                "kind": "recorded",
                "record_path": "agent/tmp/harness/publish-request.json",
            }) + "\n",
            encoding="utf-8",
        )
        code, document = self.invoke(
            "start",
            "--objective",
            "exercise canonical publish",
            "--success-condition",
            "check:unit",
            "--scope",
            "src/",
            "--risk",
            "component",
            "--publication",
            "publish",
            "--publish-transport",
            "agent/tmp/transport.json",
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
        self.assertEqual(document["status"], "delivered")
        delivery = self.assert_delivery_shape(document)
        self.assertEqual(delivery.publication, "publish")
        self.assertEqual(delivery.commit, document["head_revision"])
        self.assertEqual(delivery.artifact["artifact_type"], "canonical-publish")
        self.assertTrue((self.root / "agent" / "tmp" / "harness" / "publish-request.json").exists())
        request = json.loads(
            (self.root / "agent" / "tmp" / "harness" / "publish-request.json").read_text(encoding="utf-8")
        )
        self.assertEqual(request["delivery"]["commit"], delivery.commit)
        self.assertEqual(delivery.artifact["request_id"], request["delivery"]["identity_digest"])

    def test_publish_defaults_to_repository_origin_remote(self) -> None:
        remote = self.root.parent / "origin.git"
        subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
        subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=self.root, check=True)
        self.start(publication="publish")
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        code, document = self.invoke("deliver")
        self.assertEqual(code, 0, document)
        delivery = self.assert_delivery_shape(document)
        self.assertEqual(delivery.artifact["artifact_type"], "canonical-publish")
        self.assertEqual(delivery.artifact["receipt"]["artifact"]["artifact_type"], "git-publish")
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=self.root, text=True).strip()
        remote_head = subprocess.check_output(
            ["git", "ls-remote", "--heads", "origin", f"refs/heads/{branch}"], cwd=self.root, text=True
        ).split()[0]
        self.assertEqual(remote_head, delivery.commit)

    def test_requested_roast_checker_is_reported_and_uses_common_findings(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "exercise roast",
            "--success-condition",
            "check:unit",
            "--scope",
            "src/",
            "--risk",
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
        self.assertIn("roast", document["checkers"])
        self.assertTrue(any(item["id"] == "MF-ROAST-UNFINISHED-MARKER" for item in document["findings"]))

    def test_high_risk_checker_selection_keeps_roast_enabled(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "qualify performance behavior",
            "--success-condition",
            "check:unit",
            "--scope",
            "benchmark/",
            "--risk",
            "performance",
            "--checker",
            "correctness",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        self.assertIn("roast", document["checkers"])

    def test_performance_delivery_accepts_explicit_benchmark_and_hardware_metadata(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "qualify benchmark behavior",
            "--success-condition",
            "check:unit",
            "--scope",
            "benchmark/",
            "--risk",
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
            "--metadata",
            json.dumps({
                "benchmark": {"status": "passed", "regression": False},
                "hardware": {"status": "passed", "available": True},
            }),
        )
        self.assertEqual(code, 0, document)
        self.assertEqual(document["decision"], "pass")
        self.assertIn("roast", document["checkers"])

    def test_challenge_metadata_is_persisted_and_state_keeps_only_references(self) -> None:
        self.start()
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        evidence_path = self.root / "agent" / "tmp" / "harness" / "evidence.json"
        before = json.loads(evidence_path.read_text(encoding="utf-8"))["digest"]
        code, document = self.invoke(
            "challenge",
            "--metadata",
            json.dumps({"hardware": {"status": "passed", "available": True}}),
        )
        self.assertEqual(code, 0, document)
        persisted = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.assertNotEqual(before, persisted["digest"])
        self.assertEqual(persisted["metadata"]["hardware"]["status"], "passed")
        state = json.loads((self.root / "agent" / "tmp" / "harness" / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["evidence_digest"], persisted["digest"])
        self.assertEqual(state["findings_digest"], document["findings_digest"])
        self.assertNotIn("evidence", state)
        self.assertNotIn("findings", state)

    def test_maintenance_uses_focused_path_without_component_challenge(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "refresh generated metadata",
            "--success-condition",
            "check:unit",
            "--scope",
            "src/",
            "--risk",
            "maintenance",
            "--check",
            'unit:python3 -c "print(\'ok\')"',
        )
        self.assertEqual(code, 0, document)
        task = json.loads((self.root / "agent" / "tmp" / "harness" / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(task["risk"], "maintenance")
        self.assertEqual(task["metadata"]["policy"]["risk"], "maintenance")
        self.assertEqual(self.invoke("next")[0], 0)
        source = self.root / "src" / "value.txt"
        source.parent.mkdir()
        source.write_text("ok\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        code, document = self.invoke("challenge")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["checkers"], [])
        self.assertEqual(document["decision"], "pass")

    def test_repair_command_reopens_repair_required_task(self) -> None:
        self.start(check='bad:python3 -c "raise SystemExit(3)"')
        (self.root / "src").mkdir()
        (self.root / "src" / "value.txt").write_text("bad\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        code, document = self.invoke("repair", "--reason", "fix failing check")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "implementing")
        self.assertTrue(document["invalidated_evidence"])
        self.assertFalse((self.root / "agent" / "tmp" / "harness" / "evidence.json").exists())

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
        self.assertEqual(document["status"], "delivered")

    def test_tampered_findings_with_same_id_is_rejected(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "exercise findings digest",
            "--success-condition",
            "check:unit",
            "--scope",
            "src/",
            "--risk",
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
        source.write_text("# TODO: digest fixture\n", encoding="utf-8")
        self.assertEqual(self.invoke("check")[0], 0)
        self.assertEqual(self.invoke("challenge")[0], 0)
        findings_path = self.root / "agent" / "tmp" / "harness" / "findings.json"
        findings = json.loads(findings_path.read_text(encoding="utf-8"))
        findings[0]["claim"] = "tampered"
        findings_path.write_text(json.dumps(findings) + "\n", encoding="utf-8")
        code, document = self.invoke("inspect")
        self.assertEqual(code, 2)
        self.assertIn("digest", document["blockers"][0])

    def test_check_persists_checking_before_runner_failure(self) -> None:
        from unittest.mock import patch

        self.start()
        with patch("agent.entry.agentctl.run_check", side_effect=RuntimeError("runner interrupted")):
            with self.assertRaises(RuntimeError):
                self.invoke("check")
        state = json.loads((self.root / "agent" / "tmp" / "harness" / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "checking")
        code, document = self.invoke("recover", "--reason", "runner interrupted")
        self.assertEqual(code, 0, document)
        self.assertEqual(document["status"], "implementing")

    def test_missing_canonical_findings_file_is_rejected(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "exercise canonical findings",
            "--success-condition",
            "check:unit",
            "--scope",
            "src/",
            "--risk",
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
        findings_path = self.root / "agent" / "tmp" / "harness" / "findings.json"
        findings_path.unlink()
        code, document = self.invoke("inspect")
        self.assertEqual(code, 2)
        self.assertIn("findings", document["blockers"][0])

    def test_inspect_expands_canonical_findings_for_agent_response(self) -> None:
        code, document = self.invoke(
            "start",
            "--objective",
            "inspect canonical findings",
            "--success-condition",
            "check:unit",
            "--scope",
            "src/",
            "--risk",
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
        self.assertTrue(document["findings"])
        self.assertTrue(all("remediation" in item for item in document["findings"]))


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Tests for the project-facing agentctl command surface."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agent.repo_entry.repo_agentctl import _parser, repo_main
from agent.repo_engine.repo_scheduler import RepoScheduler


class AgentCtlIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        source_project = Path(__file__).resolve().parents[2] / "repo_project"
        shutil.copytree(source_project, self.root / "agent" / "repo_project")
        (self.root / "agent" / "repo-goal.json").write_text(
            json.dumps({"repo_objective": "exercise the project harness"}) + "\n", encoding="utf-8"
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

    def test_inspect_returns_project_view(self) -> None:
        code, document = self.invoke("inspect")
        self.assertEqual(code, 0, document)
        self.assertIn("repo_project_view", document)
        self.assertEqual(document["repo_next_action"], "run")
        self.assertEqual(document["repo_project_view"]["repo_active_product_tasks"], [])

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
            "--repo-agent-id", "fixture-agent",
            "--repo-adapter", "generic",
            "--repo-session-id", "fixture-session",
            "--repo-task-id", "task-w4a16-route",
        )
        self.assertEqual(code, 2)
        self.assertIn("requires task repo_checks", document["repo_blockers"][0])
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
            "--repo-check", "w4a16-route:python3 -c pass",
        )
        self.assertEqual(code, 0, second)
        self.assertEqual(second["repo_status"], "delivered")
        self.assertEqual(second["repo_scheduler"]["repo_lease_id"], lease_id)

    def test_removed_commands_are_rejected_by_the_parser(self) -> None:
        for command in ("start", "next", "check", "challenge", "repair", "recover", "scheduler"):
            with self.subTest(command=command):
                with self.assertRaises(SystemExit):
                    _parser().parse_args([command])


if __name__ == "__main__":
    unittest.main()

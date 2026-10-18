"""External access decisions are simulated only in repository-local fixtures."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_access import repo_access_path
from agent.repo_engine.repo_admission import review_repo_self_check, record_repo_self_check
from agent.repo_engine.repo_command_paths import repo_check_command_paths
from agent.repo_tests.repo_fixtures import repo_fixture_self_check
from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError
from agent.repo_entry.repo_write_hook import repo_check_tool, repo_main


class RepoAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=REPO_WORKSPACE / "agent/agent_tmp/tmp")
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root, self.external, self.other = (base / name for name in ("repo", "external", "external-neighbor"))
        for path in (self.root, self.external, self.other):
            path.mkdir()
        self.patch = patch("agent.repo_engine.repo_access.REPO_WORKSPACE", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.report = repo_fixture_self_check(self.root, approve=False)

    def event(self, tool, target):
        key = "file_path" if tool in {"Read", "Write", "Edit"} else "path"
        return {"hook_event_name": "PreToolUse", "cwd": str(self.root),
                "tool_name": tool, "tool_input": {key: str(target)}}

    def approve(self, access):
        return review_repo_self_check(self.root, repo_report_path=self.report, repo_decision="approve",
            repo_paths=(str(self.external),), repo_access=access,
            repo_reviewer="simulated-fixture-reviewer", repo_reason="isolated fixture decision")

    def revoke(self):
        return review_repo_self_check(self.root, repo_report_path=self.report, repo_decision="approve",
            repo_revoke_paths=(str(self.external),), repo_reviewer="simulated-fixture-reviewer",
            repo_reason="revoke fixture permission")

    def read_policy(self, directories):
        profile = self.root / "agent/repo_project/repo-profile.json"
        profile.parent.mkdir(parents=True, exist_ok=True)
        profile.write_text(json.dumps({"repo_read_only_directories": directories}))

    def test_project_read_policy_works_before_review_and_after_harness_change(self):
        self.read_policy([str(self.external)])
        for tool in ("Read", "Glob", "Grep"):
            self.assertEqual(repo_check_tool(self.event(tool, self.external / "input"))["hookSpecificOutput"]["permissionDecision"], "allow")
        repo_check_command_paths(["cat", str(self.external / "input")], cwd=self.root)
        record_repo_self_check(self.root, self.report)
        (self.root / "AGENTS.md").write_text("changed harness")
        self.assertEqual(repo_access_path(self.external / "input"), self.external / "input")

    def test_project_read_policy_rejects_writes_and_neighbor_paths(self):
        self.read_policy([str(self.external)])
        for tool in ("Write", "Edit"):
            with self.subTest(tool=tool), self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event(tool, self.external / "output"))
        for command in (f"cat input > {self.external}/output", f"find . -fprint {self.external}/output"):
            with self.subTest(command=command), self.assertRaises(RepoWriteBoundaryError):
                repo_check_command_paths(command, cwd=self.root)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.other / "input")

    def test_project_read_policy_resolves_symlinks_without_expanding_scope(self):
        self.read_policy([str(self.external)])
        (self.root / "read-link").symlink_to(self.external, target_is_directory=True)
        self.assertEqual(repo_access_path(self.root / "read-link/input"), self.external / "input")
        (self.external / "outside-link").symlink_to(self.other, target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external / "outside-link/input")
        (self.external / "outside-link").unlink()
        self.external.rmdir()
        self.external.symlink_to(self.other, target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external / "input")

    def test_malformed_project_read_policy_fails_closed(self):
        for directories in ("/external", ["relative"], [None], [str(self.external / "../external-neighbor")]):
            with self.subTest(directories=directories):
                self.read_policy(directories)
                with self.assertRaisesRegex(RepoWriteBoundaryError, "invalid project read-only directories"):
                    repo_access_path(self.external / "input")
                self.assertEqual(repo_access_path(self.root / "allowed"), self.root / "allowed")

    def test_external_read_write_and_symlink_access_require_approval(self):
        (self.root / "link").symlink_to(self.external, target_is_directory=True)
        for tool in ("Read", "Glob", "Grep", "Write", "Edit"):
            for path in (self.external / "input", self.root / "link/input"):
                with self.subTest(tool=tool, path=path), self.assertRaises(RepoWriteBoundaryError):
                    repo_check_tool(self.event(tool, path))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool({"hook_event_name": "PreToolUse", "cwd": str(self.root),
                "tool_name": "Glob", "tool_input": {"pattern": str(self.external / "*.txt")}})

    def test_read_approval_never_authorizes_write_or_neighbor(self):
        self.approve("read")
        for tool in ("Read", "Glob", "Grep"):
            result = repo_check_tool(self.event(tool, self.external / "input"))
            self.assertEqual(result["hookSpecificOutput"]["permissionDecision"], "allow")
        for tool in ("Write", "Edit"):
            with self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event(tool, self.external / "output"))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.other / "input")

    def test_write_approval_and_revocation(self):
        document = self.approve("write")
        self.assertEqual(document["repo_gate_status"], "approved")
        for tool in ("Read", "Write", "Edit"):
            self.assertEqual(repo_check_tool(self.event(tool, self.external / "output"))["hookSpecificOutput"]["permissionDecision"], "allow")
        self.revoke()
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)

    def test_retargeted_symlink_does_not_move_the_grant(self):
        self.approve("write")
        self.external.rmdir()
        self.external.symlink_to(self.other, target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external / "output", repo_access="write")
        document = self.revoke()
        self.assertEqual(document["repo_review"].get("repo_path_grants", []), [])

    def test_invalid_or_other_workspace_records_fail_closed(self):
        self.approve("read")
        path = self.root / "agent/agent_tmp/harness/repo-admission.json"
        document = json.loads(path.read_text())
        document["repo_report_path"] = str(self.other / "report.json")
        path.write_text(json.dumps(document))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)
        path.write_text("not json")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)
        self.assertEqual(repo_access_path(self.root / "allowed"), self.root / "allowed")

    def test_grants_require_exact_current_report_and_purpose(self):
        for report, reason in ((self.external / "report.json", "fixture"), (self.report, "")):
            with self.assertRaises(ValueError):
                review_repo_self_check(self.root, repo_report_path=report, repo_decision="approve",
                    repo_reviewer="fixture human", repo_paths=(str(self.external),), repo_reason=reason)
        self.approve("read")
        record_repo_self_check(self.root, self.report)
        self.assertEqual(repo_access_path(self.external), self.external)
        record_repo_self_check(self.root, self.report.parent / "pending-report.json")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)
        repo_fixture_self_check(self.root, approve=False, status="failed")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)
        repo_fixture_self_check(self.root, approve=False)
        self.assertEqual(repo_access_path(self.external), self.external)

    def test_harness_change_revokes_directory_access(self):
        self.approve("write")
        (self.root / "AGENTS.md").write_text("changed policy")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)

    def test_declared_shell_write_is_rejected_with_only_read_approval(self):
        self.approve("read")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(repo_main(["--cwd", str(self.root), "--repo-write-path", str(self.external / "output"), "--", "true"]), 2)
        self.assertFalse((self.external / "output").exists())

    def test_shell_read_grant_does_not_allow_redirection_or_find_outputs(self):
        self.approve("read")
        repo_check_command_paths(["cat", str(self.external / "input")], cwd=self.root)
        for command in (f"cat input > {self.external}/output",
                        f"find . -fprint {self.external}/output"):
            with self.subTest(command=command), self.assertRaises(RepoWriteBoundaryError):
                repo_check_command_paths(command, cwd=self.root)
        self.assertFalse((self.external / "output").exists())

    def test_relative_glob_patterns_are_not_misread_as_absolute_paths(self):
        repo_check_command_paths(
            "python3 -c 'from pathlib import Path; sorted(Path(\"agent_tmp\").glob(\"*/repo-report.json\"))'",
            cwd=self.root,
        )


if __name__ == "__main__":
    unittest.main()

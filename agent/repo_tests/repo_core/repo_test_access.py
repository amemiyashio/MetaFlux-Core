"""External access decisions are simulated only in repository-local fixtures."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_access import repo_access_path, repo_set_path_access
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

    def event(self, tool, target):
        key = "file_path" if tool in {"Read", "Write", "Edit"} else "path"
        return {"hook_event_name": "PreToolUse", "cwd": str(self.root),
                "tool_name": tool, "tool_input": {key: str(target)}}

    def approve(self, access):
        return repo_set_path_access(self.external, repo_access=access,
            repo_reviewer="simulated-fixture-reviewer", repo_reason="isolated fixture decision")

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
        self.assertEqual(document["repo_workspace"], str(self.root))
        for tool in ("Read", "Write", "Edit"):
            self.assertEqual(repo_check_tool(self.event(tool, self.external / "output"))["hookSpecificOutput"]["permissionDecision"], "allow")
        repo_set_path_access(self.external, repo_access=None)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)

    def test_retargeted_symlink_does_not_move_the_grant(self):
        self.approve("write")
        self.external.rmdir()
        self.external.symlink_to(self.other, target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external / "output", repo_access="write")
        document = repo_set_path_access(self.external, repo_access=None)
        self.assertEqual(document["repo_grants"], [])

    def test_invalid_or_other_workspace_records_fail_closed(self):
        self.approve("read")
        path = self.root / "agent/agent_tmp/harness/repo-access.json"
        document = json.loads(path.read_text())
        document["repo_workspace"] = str(self.other)
        path.write_text(json.dumps(document))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)
        path.write_text("not json")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_access_path(self.external)
        self.assertEqual(repo_access_path(self.root / "allowed"), self.root / "allowed")

    def test_approval_cli_requires_named_human_decision_and_purpose(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(repo_main(["--repo-approve-path", str(self.external)]), 2)
            self.assertEqual(repo_main(["--repo-approve-path", str(self.external), "--repo-reviewer", "simulated-fixture-reviewer", "--repo-reason", "isolated fixture decision", "--", "true"]), 2)
            self.assertEqual(repo_main(["--repo-approve-path", str(self.external), "--repo-reviewer", "simulated-fixture-reviewer", "--repo-reason", "isolated fixture decision"]), 0)
        self.assertEqual(repo_access_path(self.external), self.external)

    def test_declared_shell_write_is_rejected_with_only_read_approval(self):
        self.approve("read")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(repo_main(["--cwd", str(self.root), "--repo-write-path", str(self.external / "output"), "--", "true"]), 2)
        self.assertFalse((self.external / "output").exists())


if __name__ == "__main__":
    unittest.main()

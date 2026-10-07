"""Exercise host-hook decisions and actual kernel write denial."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

from agent.repo_engine.repo_scheduler import RepoScheduler, repo_scheduler_database_path
from agent.repo_engine.repo_scheduler_support import RepoSchedulerError, _assert_agent_tmp_path
from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError, repo_boundary_command, repo_writable_path
from agent.repo_entry.repo_write_hook import repo_check_tool


class RepoWriteBoundaryTests(unittest.TestCase):
    def setUp(self):
        base = REPO_WORKSPACE / "agent/agent_tmp/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.outside = Path("/tmp") / ("metaflux-denied-" + uuid.uuid4().hex)

    def event(self, tool, payload):
        return {"hook_event_name": "PreToolUse", "cwd": str(self.root), "tool_name": tool, "tool_input": payload}

    def run_bounded(self, code):
        return subprocess.run(repo_boundary_command([sys.executable, "-B", "-c", code], cwd=self.root), capture_output=True, text=True)

    def test_paths_resolve_traversal_and_symlinks(self):
        self.assertEqual(repo_writable_path(self.root / "new"), self.root / "new")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_writable_path(self.outside)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_writable_path(REPO_WORKSPACE / "../outside")
        (self.root / "escape").symlink_to("/tmp", target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_writable_path(self.root / "escape" / "new")

    def test_native_edits_and_patch_move_targets_are_checked(self):
        result = repo_check_tool(self.event("Write", {"file_path": "new.txt"}))
        self.assertEqual(result["hookSpecificOutput"]["permissionDecision"], "allow")
        for tool, payload in [
            ("Edit", {"file_path": str(self.outside)}),
            ("apply_patch", {"command": f"*** Begin Patch\n*** Update File: local\n*** Move to: {self.outside}\n*** End Patch"}),
            ("apply_patch", {"command": f"*** Add File: {self.outside}\n+hello"}),
        ]:
            with self.subTest(tool=tool), self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event(tool, payload))

    def test_unknown_and_malformed_tools_fail_closed(self):
        for tool, payload in [("mcp__filesystem__write_file", {"path": str(self.outside)}), ("Write", {}), ("Bash", {})]:
            with self.subTest(tool=tool), self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event(tool, payload))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool({"tool_name": "Write", "tool_input": {"file_path": "x"}})

    def test_missing_runtime_has_no_unrestricted_fallback(self):
        with patch("agent.repo_engine.repo_write_boundary.shutil.which", return_value=None), patch("agent.repo_engine.repo_write_boundary.Path.is_file", return_value=False):
            with self.assertRaises(RepoWriteBoundaryError):
                repo_boundary_command(["true"])

    def test_kernel_blocks_creation_truncation_rename_and_symlink_escape(self):
        (self.root / "escape").symlink_to("/tmp", target_is_directory=True)
        source = self.root / "source"
        source.write_text("preserved")
        code = f"""
from pathlib import Path
outside=Path({str(self.outside)!r})
operations=[lambda: outside.mkdir(), lambda: outside.write_text('bad'),
    lambda: Path('source').rename(outside),
    lambda: Path('escape/{self.outside.name}').write_text('bad'),
    lambda: Path('/etc/hosts').chmod(0o600)]
for operation in operations:
    try:
        operation()
    except OSError:
        continue
    raise AssertionError('external mutation was allowed')
Path('allowed').write_text('ok')
"""
        result = self.run_bounded(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.outside.exists())
        self.assertEqual(source.read_text(), "preserved")
        self.assertEqual((self.root / "allowed").read_text(), "ok")

    def test_rewritten_shell_contains_all_redirection_and_subprocesses(self):
        script = f"printf ok > allowed; python3 -B -c {shlex.quote('from pathlib import Path; Path(' + repr(str(self.outside)) + ').write_text("bad")')}"
        result = repo_check_tool(self.event("Bash", {"command": script}))
        rewritten = result["hookSpecificOutput"]["updatedInput"]["command"]
        completed = subprocess.run(rewritten, shell=True, cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertFalse(self.outside.exists())
        self.assertEqual((self.root / "allowed").read_text(), "ok")

    def test_interactive_input_and_temporary_files_inherit_the_boundary(self):
        process = subprocess.run(repo_boundary_command([sys.executable, "-B", "-"], cwd=self.root), input=f"from pathlib import Path\nPath({str(self.outside)!r}).write_text('bad')\n", capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertFalse(self.outside.exists())
        result = self.run_bounded("import tempfile; from pathlib import Path; p=Path(tempfile.gettempdir()); assert p.is_relative_to(Path(" + repr(str(REPO_WORKSPACE)) + ")); print(p)")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_nested_boundaries_work_without_environment_bypass(self):
        command = repo_boundary_command(repo_boundary_command([sys.executable, "-B", "-c", "from pathlib import Path; Path('nested').write_text('ok')"], cwd=self.root), cwd=self.root)
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_internal_worktree_keeps_git_metadata_inside_the_main_workspace(self):
        engine = self.root / "agent/repo_engine"
        entry = self.root / "agent/repo_entry"
        engine.mkdir(parents=True)
        entry.mkdir(parents=True)
        for relative in ("agent/repo_engine/repo_write_boundary.py", "agent/repo_entry/repo_write_hook.py"):
            shutil.copyfile(REPO_WORKSPACE / relative, self.root / relative)
        for command in (["git", "init", "-q"], ["git", "add", "agent"], ["git", "-c", "user.name=Boundary Fixture", "-c", "user.email=fixture@example.invalid", "-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture"]):
            subprocess.run(command, cwd=self.root, check=True, capture_output=True)
        workspace = self.root / "agent/agent_tmp/worktrees/fixture"
        subprocess.run(["git", "worktree", "add", "--detach", str(workspace)], cwd=self.root, check=True, capture_output=True)
        hook = workspace / "agent/repo_entry/repo_write_hook.py"
        result = subprocess.run([sys.executable, "-B", str(hook), "--cwd", str(workspace), "--", "git", "config", "repo.boundary", "passed"], cwd=workspace, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("passed", (self.root / ".git/config").read_text())
        subprocess.run(["git", "worktree", "remove", str(workspace)], cwd=self.root, check=True, capture_output=True)

    def test_guard_detection_rejects_an_extra_writable_host_mount(self):
        probe = "from agent.repo_engine.repo_write_boundary import repo_boundary_active; assert not repo_boundary_active()"
        command = repo_boundary_command([sys.executable, "-B", "-c", probe])
        index = command.index("--proc")
        # A bind of the already read-only host /tmp stays read-only when this
        # test itself is bounded. Use an empty namespace-local mount to probe
        # detection of extra writable roots without any host scratch writes.
        command[index:index] = ["--tmpfs", "/tmp"]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_scheduler_rejects_tmp_root_and_database_symlink_escapes(self):
        (self.root / "agent").mkdir()
        (self.root / "agent/agent_tmp").symlink_to("/tmp", target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_scheduler_database_path(self.root)
        class FakeScheduler:
            root = self.root
        with self.assertRaises(RepoSchedulerError):
            _assert_agent_tmp_path(FakeScheduler(), self.root / "agent/agent_tmp/worktrees/task")
        with self.assertRaises(RepoWriteBoundaryError):
            RepoScheduler(self.root)

    def test_hook_cli_returns_deny_and_exit_two(self):
        hook = REPO_WORKSPACE / "agent/repo_entry/repo_write_hook.py"
        result = subprocess.run([sys.executable, "-B", str(hook)], input=json.dumps(self.event("Write", {"file_path": str(self.outside)})), capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_both_tracked_hosts_install_the_same_pre_tool_guard(self):
        for name in (".codex/hooks.json", ".claude/settings.json"):
            config = json.loads((REPO_WORKSPACE / name).read_text())
            hook = config["hooks"]["PreToolUse"][0]
            expected = "Bash|apply_patch|Edit|Write" if name.startswith(".codex") else "Bash|Edit|Write|MultiEdit|NotebookEdit"
            self.assertEqual(hook["matcher"], expected)
            self.assertIn("repo_write_hook.py", hook["hooks"][0]["command"])


if __name__ == "__main__":
    unittest.main()

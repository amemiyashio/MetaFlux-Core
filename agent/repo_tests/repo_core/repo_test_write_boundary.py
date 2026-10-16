"""Exercise repository path rules and direct command execution."""

from __future__ import annotations

import json
from contextlib import redirect_stdout
import io
import os
import select
import shutil
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unittest
import uuid
from unittest.mock import patch

from agent.repo_engine.repo_scheduler import RepoScheduler, repo_scheduler_database_path
from agent.repo_engine.repo_scheduler_support import RepoSchedulerError, _assert_agent_tmp_path
from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError, repo_boundary_command, repo_hook_applies, repo_writable_path
from agent.repo_entry.repo_write_hook import repo_check_tool, repo_main


class RepoWriteBoundaryTests(unittest.TestCase):
    def setUp(self):
        base = REPO_WORKSPACE / "agent/agent_tmp/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        # This path is used only as rejected hook/path input, never executed.
        self.outside = Path("/tmp") / ("metaflux-denied-" + uuid.uuid4().hex)

    def event(self, tool, payload):
        return {"hook_event_name": "PreToolUse", "cwd": str(self.root), "tool_name": tool, "tool_input": payload}

    def run_command(self, code):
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
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool({**self.event("Write", {"file_path": "../outside"}), "cwd": str(REPO_WORKSPACE)})

    def test_unknown_and_malformed_tools_fail_closed(self):
        for tool, payload in [("mcp__filesystem__write_file", {"path": str(self.outside)}), ("Write", {}), ("Bash", {})]:
            with self.subTest(tool=tool), self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event(tool, payload))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool({"tool_name": "Write", "tool_input": {"file_path": "x"}})

    def test_shell_and_launcher_reject_external_working_directories(self):
        for payload in [{"command": "true", "workdir": "/tmp"}, {"cmd": "true", "workdir": str(self.outside)}]:
            with self.subTest(payload=payload), self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event("Bash", payload))
        with self.assertRaises(RepoWriteBoundaryError):
            repo_boundary_command(["true"], cwd="/tmp")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_boundary_command(["true"], cwd=self.root / "missing")
        for command in ([], [""], [None]):
            with self.subTest(command=command), self.assertRaises(RepoWriteBoundaryError):
                repo_boundary_command(command, cwd=self.root)

    def test_rewritten_shell_preserves_redirects_and_subprocesses(self):
        code = "from pathlib import Path; Path('child').write_text('child output')"
        script = f"printf ok > allowed; python3 -B -c {shlex.quote(code)}"
        result = repo_check_tool(self.event("Bash", {"command": script}))
        rewritten = result["hookSpecificOutput"]["updatedInput"]["command"]
        completed = subprocess.run(rewritten, shell=True, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual((self.root / "allowed").read_text(), "ok")
        self.assertEqual((self.root / "child").read_text(), "child output")

    def test_interactive_input_and_temporary_files_stay_in_the_repository(self):
        code = "from pathlib import Path\nPath('allowed').write_text('stdin output')\n"
        process = subprocess.run(repo_boundary_command([sys.executable, "-B", "-"], cwd=self.root), input=code, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual((self.root / "allowed").read_text(), "stdin output")
        result = self.run_command("import tempfile,os; from pathlib import Path; "
                                  + "p=Path(tempfile.gettempdir()); assert p.is_relative_to(Path(" + repr(str(REPO_WORKSPACE)) + ")); "
                                  + "assert Path(os.environ['XDG_CACHE_HOME']).is_relative_to(Path(" + repr(str(REPO_WORKSPACE)) + ")); "
                                  + "f=tempfile.TemporaryFile(); f.write(b'fixture'); f.close()")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_nested_launchers_preserve_working_directory(self):
        command = repo_boundary_command(repo_boundary_command([sys.executable, "-B", "-c", "from pathlib import Path; Path('nested').write_text('ok')"], cwd=self.root), cwd=REPO_WORKSPACE)
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "nested").read_text(), "ok")

    def test_sibling_hooks_observe_the_actual_process_id(self):
        code = "import json,os,sys; print(json.dumps({'repo_pid':os.getpid(), 'repo_cwd':os.getcwd()}), flush=True); sys.stdin.read(1)"
        hook = REPO_WORKSPACE / "agent/repo_entry/repo_write_hook.py"
        command = [sys.executable, "-B", str(hook), "--cwd", str(self.root), "--", sys.executable, "-B", "-c", code]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertTrue(select.select([process.stdout], [], [], 10)[0], "child did not announce its PID")
            identity = json.loads(process.stdout.readline())
            self.assertEqual(identity["repo_pid"], process.pid)
            self.assertEqual(identity["repo_cwd"], str(self.root))
            sibling_code = f"import subprocess; result=subprocess.run(['ps','-p',{str(process.pid)!r},'-o','pid='], capture_output=True, text=True, check=True); assert int(result.stdout) == {process.pid}"
            sibling = subprocess.run([sys.executable, "-B", str(hook), "--cwd", str(self.root), "--", sys.executable, "-B", "-c", sibling_code], capture_output=True, text=True)
            self.assertEqual(sibling.returncode, 0, sibling.stderr)
            self.assertEqual(Path(f"/proc/{process.pid}/cwd").resolve(), self.root)
            _, stderr = process.communicate(input="x", timeout=10)
            self.assertEqual(process.returncode, 0, stderr)
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)

    def test_internal_worktree_keeps_git_metadata_inside_the_main_workspace(self):
        engine = self.root / "agent/repo_engine"
        entry = self.root / "agent/repo_entry"
        engine.mkdir(parents=True)
        entry.mkdir(parents=True)
        for relative in ("agent/repo_engine/repo_write_boundary.py", "agent/repo_engine/repo_access.py", "agent/repo_engine/repo_admission.py", "agent/repo_engine/repo_command_paths.py", "agent/repo_engine/repo_locks.py", "agent/repo_entry/repo_write_hook.py"):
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

    def test_shell_literal_paths_are_rejected_before_launch(self):
        hook = REPO_WORKSPACE / "agent/repo_entry/repo_write_hook.py"
        for command in (f"printf x > {self.outside}",
                        f"python3 -c 'from pathlib import Path; Path(\"{self.outside}\").write_text(\"x\")'",
                        f"cat {self.outside}"):
            with self.subTest(command=command):
                with self.assertRaises(RepoWriteBoundaryError):
                    repo_check_tool(self.event("Bash", {"command": command}))
                with self.assertRaises(RepoWriteBoundaryError):
                    repo_boundary_command(["bash", "-c", command], cwd=self.root)
                result = subprocess.run([sys.executable, "-B", str(hook), "--cwd", str(self.root),
                                         "--shell", command], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.outside.exists())

    def test_plain_relative_symlink_target_is_rejected(self):
        (self.root / "escape").symlink_to("/tmp", target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool(self.event("Bash", {"command": "cat escape"}))

    def test_native_tools_do_not_edit_permission_records(self):
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool(self.event("Write", {"file_path": "agent/agent_tmp/harness/repo-admission.json"}))
        for command in (
            "printf '{}' > agent/agent_tmp/harness/repo-admission.json",
            "python3 -c 'from pathlib import Path; Path(\"agent/agent_tmp/harness/repo-admission.json\").write_text(\"{}\")'",
        ):
            with self.subTest(command=command), self.assertRaises(RepoWriteBoundaryError):
                repo_check_tool(self.event("Bash", {"command": command}))

    def test_review_target_exception_only_applies_to_the_repository_entry(self):
        entry = REPO_WORKSPACE / "agent/repo_entry/repo_agentctl.py"
        command = f"python3 -B {entry} --json review --repo-path {self.outside}"
        self.assertEqual(repo_check_tool(self.event("Bash", {"command": command}))[
            "hookSpecificOutput"]["permissionDecision"], "allow")
        fake = self.root / "repo_agentctl.py"
        fake.write_text("# fixture: never executed\n")
        with self.assertRaises(RepoWriteBoundaryError):
            repo_check_tool(self.event("Bash", {"command": f"python3 {fake} review --repo-path {self.outside}"}))

    def test_project_execution_config_uses_hook_path_policy(self):
        config = tomllib.loads((REPO_WORKSPACE / ".codex/config.toml").read_text())
        self.assertEqual(config["sandbox_mode"], "danger-full-access")
        self.assertNotIn("sandbox_workspace_write", config)

    def test_both_tracked_hosts_install_the_same_pre_tool_guard(self):
        for name in (".codex/hooks.json", ".claude/settings.json", ".zcode/config.json"):
            config = json.loads((REPO_WORKSPACE / name).read_text())
            events = config["hooks"].get("events", config["hooks"])
            hook = events["PreToolUse"][0]
            expected = "Bash|exec_command|shell_command|apply_patch|Edit|Write|Read|Glob|Grep" if name.startswith(".codex") else "Bash|Edit|Write|MultiEdit|NotebookEdit|Read|Glob|Grep"
            self.assertEqual(hook["matcher"], expected)
            self.assertIn("repo_write_hook.py", hook["hooks"][0]["command"])


class RepoHookScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=REPO_WORKSPACE / "agent/agent_tmp/tmp")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "project"
        self.other = self.base / "other-project"
        for directory in (self.root, self.other):
            directory.mkdir()
            subprocess.run(["git", "init", "-q", str(directory)], check=True, capture_output=True)

    def test_scope_uses_directory_and_git_ownership(self):
        child = self.root / "src"
        child.mkdir()
        self.assertTrue(repo_hook_applies(child, root=self.root))
        self.assertFalse(repo_hook_applies(self.other, root=self.root))
        self.assertFalse(repo_hook_applies(self.root / "missing", root=self.root))
        nested = self.root / "independent"
        subprocess.run(["git", "init", "-q", str(nested)], check=True, capture_output=True)
        self.assertFalse(repo_hook_applies(nested, root=self.root))
        link = self.root / "external-link"
        link.symlink_to(self.other, target_is_directory=True)
        self.assertFalse(repo_hook_applies(link, root=self.root))

    def test_git_environment_does_not_change_project_ownership(self):
        with patch.dict(os.environ, {"GIT_DIR": str(self.other / ".git"), "GIT_WORK_TREE": str(self.other)}):
            self.assertTrue(repo_hook_applies(self.root, root=self.root))
        with patch.dict(os.environ, {"GIT_DIR": str(self.root / ".git"), "GIT_WORK_TREE": str(self.root)}):
            self.assertFalse(repo_hook_applies(self.other, root=self.root))

    def test_only_internal_worktrees_share_hook_scope(self):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Scope Fixture", "-c",
                        "user.email=fixture@example.invalid", "-c", "core.hooksPath=/dev/null",
                        "commit", "--allow-empty", "-qm", "fixture"], check=True, capture_output=True)
        for directory, expected in ((self.root / "agent/agent_tmp/worktrees/internal", True),
                                    (self.base / "external-worktree", False)):
            subprocess.run(["git", "-C", str(self.root), "worktree", "add", "--detach", str(directory)], check=True, capture_output=True)
            self.assertEqual(repo_hook_applies(directory, root=self.root), expected)

    def test_foreign_tool_event_is_ignored_even_with_project_launch_directory(self):
        document = {"hook_event_name": "PreToolUse", "cwd": str(self.other),
                    "tool_name": "Write", "tool_input": {"file_path": str(self.other / "untouched")}}
        self.assertEqual(repo_check_tool(document), {})
        with patch("sys.stdin", io.StringIO(json.dumps(document))), redirect_stdout(io.StringIO()) as output:
            with patch("agent.repo_engine.repo_write_boundary._runtime_environment") as prepare:
                self.assertEqual(repo_main([]), 0)
                prepare.assert_not_called()
        self.assertEqual(output.getvalue(), "")
        self.assertFalse((self.other / "untouched").exists())

    def test_foreign_lifecycle_event_stops_before_nix_and_runtime_writes(self):
        document = {"hook_event_name": "SessionStart", "cwd": str(self.other)}
        with patch("sys.stdin", io.StringIO(json.dumps(document))), redirect_stdout(io.StringIO()) as output:
            with patch("agent.repo_entry.repo_write_hook.repo_boundary_command") as launch:
                self.assertEqual(repo_main(["--repo-lifecycle"]), 0)
                launch.assert_not_called()
        self.assertEqual(output.getvalue(), "")
        hook = REPO_WORKSPACE / "agent/repo_entry/repo-hook.sh"
        for raw in (json.dumps(document), ""):
            result = subprocess.run(["bash", str(hook)], cwd=self.other, input=raw, text=True, capture_output=True)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertFalse((self.other / "agent").exists())

    def test_project_host_registrations_are_silent_in_other_projects(self):
        environment = {**os.environ, "CLAUDE_PROJECT_DIR": str(REPO_WORKSPACE),
                       "ZCODE_PROJECT_DIR": str(REPO_WORKSPACE)}
        for name in (".codex/hooks.json", ".claude/settings.json", ".zcode/config.json"):
            config = json.loads((REPO_WORKSPACE / name).read_text())
            events = config["hooks"].get("events", config["hooks"])
            for event, definitions in events.items():
                for definition in definitions:
                    for hook in definition["hooks"]:
                        with self.subTest(host=name, event=event):
                            document = {"hook_event_name": event, "cwd": str(self.other)}
                            result = subprocess.run(["bash", "-c", hook["command"]], cwd=self.other,
                                                    env=environment, input=json.dumps(document), text=True, capture_output=True)
                            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertFalse((self.other / "agent").exists())

    def test_reused_git_hook_does_not_run_checks_in_other_projects(self):
        result = subprocess.run(["bash", str(REPO_WORKSPACE / ".githooks/pre-commit")], cwd=self.other,
                                env={**os.environ, "GIT_DIR": str(self.other / ".git")}, text=True, capture_output=True)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertFalse((self.other / "agent").exists())


if __name__ == "__main__":
    unittest.main()

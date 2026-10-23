"""Real isolated claims exercise development-command cwd, renewal and signals."""

from contextlib import closing
import json
import os
from pathlib import Path
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from agent.repo_engine.repo_scheduler import RepoScheduler
from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE
from agent.repo_tests.repo_fixtures import repo_fixture_plan, repo_fixture_self_check


class RepoWriteHookRuntimeTests(unittest.TestCase):
    def setUp(self):
        base = REPO_WORKSPACE / "agent/agent_tmp/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base, prefix="hook-runtime-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shutil.copytree(REPO_WORKSPACE / "agent", self.root / "agent",
                        ignore=shutil.ignore_patterns("agent_tmp", "repo_tests", "__pycache__"))
        repo_fixture_plan(self.root)
        (self.root / "agent/repo-goal.json").write_text(json.dumps({"repo_objective": "isolated hook runtime fixture"}))
        (self.root / ".gitignore").write_text("agent/agent_tmp/\n")
        (self.root / "runtime").mkdir()
        (self.root / "runtime/fixture").write_text("fixture\n")
        for command in (["git", "init", "-q"], ["git", "config", "user.name", "Hook Fixture"],
                        ["git", "config", "user.email", "fixture@example.invalid"],
                        ["git", "config", "core.hooksPath", "/dev/null"],
                        ["git", "add", "."], ["git", "commit", "-qm", "fixture"]):
            subprocess.run(command, cwd=self.root, check=True, capture_output=True)
        # Only the fixture receives a simulated review. Real project admission,
        # plan, scheduler and bandwidth worktree remain outside this fixture.
        repo_fixture_self_check(self.root)
        self.scheduler = RepoScheduler(self.root, heartbeat_seconds=1, lease_seconds=3)
        self.hook = REPO_WORKSPACE / "agent/repo_entry/repo_write_hook.py"
        self.runner = self.root / "agent/agent_tmp/hook_runner.py"
        self.runner.parent.mkdir(parents=True, exist_ok=True)
        self.runner.write_text(
            "import os,signal,sys\nfrom contextlib import contextmanager\n"
            f"sys.path.insert(0,{str(REPO_WORKSPACE)!r})\n"
            "from agent.repo_entry import repo_write_hook\n"
            "from agent.repo_engine import repo_scheduler,repo_executor\n"
            "factory=repo_scheduler.RepoScheduler\n"
            "repo_scheduler.RepoScheduler=lambda root:factory(root,heartbeat_seconds=1,lease_seconds=3)\n"
            "failure=os.environ.get('REPO_TEST_RENEW_FAILURE')\n"
            "if failure:\n"
            " @contextmanager\n"
            " def failing(*args):\n"
            "  if failure=='before':raise ValueError('fixture renewal before command')\n"
            "  yield\n"
            "  raise ValueError('fixture renewal after command')\n"
            " repo_executor._maintain_lease=failing\n"
            "ignored=os.environ.get('REPO_TEST_IGNORE_SIGNAL')\n"
            "if ignored:signal.signal(int(ignored),signal.SIG_IGN)\n"
            "raise SystemExit(repo_write_hook.repo_main(sys.argv[1:]))\n"
        )

    def claim(self):
        self.scheduler.register(repo_agent_id="fixture-worker", repo_adapter="generic",
                                repo_session_id="fixture-session", repo_capabilities=[])
        claim = self.scheduler.claim(repo_agent_id="fixture-worker", repo_task_id="task-w4a16-route")
        self.claimed = claim
        return Path(claim["repo_workspace_path"])

    def lease(self):
        with closing(sqlite3.connect(self.scheduler.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            return dict(connection.execute("SELECT * FROM repo_leases WHERE repo_lease_id = ?",
                                           (self.claimed["repo_lease_id"],)).fetchone())

    def command(self, code, *, runner=False, cwd_args=()):
        return [sys.executable, "-B", str(self.runner if runner else self.hook),
                *cwd_args, "--", sys.executable, "-B", "-c", code]

    def test_default_and_relative_cwd_use_actual_invoking_directory(self):
        nested = self.root / "runtime"
        for cwd_args, expected in (((), nested), (("--cwd", ".."), self.root)):
            with self.subTest(cwd_args=cwd_args):
                code = "import json,os;print(json.dumps({'pid':os.getpid(),'cwd':os.getcwd()}))"
                process = subprocess.Popen(self.command(code, cwd_args=cwd_args), cwd=nested,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                identity = json.loads(stdout)
                self.assertEqual(identity, {"pid": process.pid, "cwd": str(expected)})

    def test_live_claim_renews_beyond_original_expiry_and_preserves_stdio_status(self):
        workspace = self.claim()
        original = self.lease()
        code = ("import json,os,sys,time;value=sys.stdin.readline().strip();time.sleep(4);"
                "print(json.dumps({'cwd':os.getcwd(),'input':value}));"
                "print('child diagnostic',file=sys.stderr);sys.exit(7)")
        result = subprocess.run(self.command(code, runner=True), cwd=workspace / "runtime",
                                input="interactive input\n", capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"cwd": str(workspace / "runtime"), "input": "interactive input"})
        self.assertEqual(result.stderr, "child diagnostic\n")
        renewed = self.lease()
        self.assertEqual(renewed["repo_status"], "active")
        self.assertGreater(renewed["repo_heartbeat_at"], original["repo_expires_at"])
        self.assertGreater(renewed["repo_expires_at"], time.time())

    def test_copied_and_fabricated_contexts_execute_diagnostics_without_renewal(self):
        workspace = self.claim()
        original = self.lease()
        copied = self.root / "agent/agent_tmp/worktrees/copied-context"
        subprocess.run(["git", "worktree", "add", "--detach", str(copied), "HEAD"],
                       cwd=self.root, check=True, capture_output=True)
        source = workspace / "agent/agent_tmp/harness/repo-scheduler.json"
        target = copied / "agent/agent_tmp/harness/repo-scheduler.json"
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
        for directory in (copied, workspace):
            with self.subTest(directory=directory):
                if directory == workspace:
                    context = json.loads(source.read_text())
                    context["repo_attempt_id"] = "copied-invented-attempt"
                    source.write_text(json.dumps(context))
                code = "import os;print(os.getpid())"
                process = subprocess.Popen(self.command(code, runner=True), cwd=directory,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                self.assertEqual(int(stdout), process.pid)
                self.assertEqual(self.lease()["repo_heartbeat_at"], original["repo_heartbeat_at"])
                self.assertEqual(self.lease()["repo_expires_at"], original["repo_expires_at"])

    def test_expired_context_does_not_resurrect_lease_or_block_diagnostic(self):
        workspace = self.claim()
        original = self.lease()
        time.sleep(max(0, original["repo_expires_at"] - time.time()) + 0.05)
        result = subprocess.run(self.command("print('expired diagnostic')", runner=True), cwd=workspace,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "expired diagnostic\n", ""))
        self.assertEqual(self.lease(), original)

    def test_child_terminating_signals_remain_signals(self):
        workspace = self.claim()
        for number in (signal.SIGTERM, signal.SIGKILL):
            with self.subTest(number=number):
                code = f"import os;os.kill(os.getpid(),{int(number)})"
                result = subprocess.run(self.command(code, runner=True), cwd=workspace,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, -number, result.stderr)

    def test_leased_command_keeps_exec_signal_dispositions(self):
        workspace = self.claim()
        # Python ignores SIGPIPE. An exec preserves that ignored disposition;
        # Popen's usual restore_signals=True would change it for this shell.
        command = [sys.executable, "-B", str(self.runner), "--", "sh", "-c", "kill -PIPE $$; exit 23"]
        result = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 23, result.stderr)

    def test_host_signal_is_forwarded_to_running_command(self):
        workspace = self.claim()
        code = "import os,time;print(os.getpid(),flush=True);time.sleep(30)"
        process = subprocess.Popen(self.command(code, runner=True), cwd=workspace,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertTrue(select.select([process.stdout], [], [], 10)[0])
            child = int(process.stdout.readline())
            self.assertNotEqual(child, process.pid)
            process.send_signal(signal.SIGTERM)
            _, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, -signal.SIGTERM, stderr)
            with self.assertRaises(ProcessLookupError):
                os.kill(child, 0)
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)

    def test_leased_command_preserves_ignored_forwarding_signals(self):
        workspace = self.claim()
        for number in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(number=number):
                code = (f"import os,signal;assert signal.getsignal({int(number)})==signal.SIG_IGN;"
                        f"os.kill(os.getpid(),{int(number)});raise SystemExit(23)")
                env = {**os.environ, "REPO_TEST_IGNORE_SIGNAL": str(int(number))}
                result = subprocess.run(self.command(code, runner=True), cwd=workspace,
                                        capture_output=True, text=True, env=env, timeout=10)
                self.assertEqual(result.returncode, 23, result.stderr)

    def test_renewal_failure_keeps_child_exit_and_signal(self):
        workspace = self.claim()
        for failure, code, expected in (("before", "raise SystemExit(9)", 9),
                                        ("after", "raise SystemExit(8)", 8),
                                        ("after", "import os;os.kill(os.getpid(),15)", -15)):
            with self.subTest(failure=failure, expected=expected):
                env = {**os.environ, "REPO_TEST_RENEW_FAILURE": failure}
                result = subprocess.run(self.command(code, runner=True), cwd=workspace,
                                        capture_output=True, text=True, env=env, timeout=10)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertIn("repository lease renewal: fixture renewal", result.stderr)


if __name__ == "__main__":
    unittest.main()

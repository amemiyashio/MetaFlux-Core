"""Canonical launcher reads and writes keep their resolved path policy."""
from __future__ import annotations

import errno
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_command_paths import repo_check_command_paths
from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError, repo_boundary_command


class RepoCommandWrapperTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=REPO_WORKSPACE / "agent/agent_tmp/tmp")
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root, self.readonly, self.denied = (base / name for name in ("repo", "read-only", "denied"))
        for path in (self.root, self.readonly, self.denied):
            path.mkdir()
        (self.readonly / "input").write_text("fixture input")
        (self.denied / "input").write_text("denied input")
        self.hook = self.root / "agent/repo_entry/repo_write_hook.py"
        self.hook.parent.mkdir(parents=True)
        self.hook.write_text("# Canonical fixture launcher; never executed.\n")
        profile = self.root / "agent/repo_project/repo-profile.json"
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({"repo_read_only_directories": [str(self.readonly)]}))
        self.git(self.root, "init", "-q")
        self.git(self.root, "add", "agent")
        self.git(self.root, "-c", "user.name=Wrapper Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
        for target in ("agent.repo_engine.repo_command_paths.REPO_WORKSPACE", "agent.repo_engine.repo_access.REPO_WORKSPACE",
                       "agent.repo_engine.repo_write_boundary.REPO_WORKSPACE"):
            marker = patch(target, self.root)
            marker.start()
            self.addCleanup(marker.stop)
        # Fixture policy grants only reads. No real admission or scheduler state
        # participates in these command-input tests.
        marker = patch("agent.repo_engine.repo_access._grants", return_value=[])
        marker.start()
        self.addCleanup(marker.stop)

    def git(self, cwd, *args):
        return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=cwd,
                              check=True, capture_output=True, text=True)

    def wrapper(self, *args, hook=None):
        return [sys.executable, "-B", str(hook or self.hook), *args]

    def check(self, command, cwd=None):
        repo_check_command_paths(command, cwd=cwd or self.root)

    def test_argv_and_quoted_shell_read_the_granted_file(self):
        for command in (self.wrapper("--", "cat", str(self.readonly / "input")),
                        self.wrapper("--shell", shlex.join(["cat", str(self.readonly / "input")])),
                        self.wrapper("--shell=" + shlex.join(["cat", str(self.readonly / "input")]))):
            with self.subTest(command=command):
                self.check(command)
                self.check(shlex.join(command))
        self.check(["nix", "develop", ".", "--command", *self.wrapper("--", "cat", str(self.readonly / "input"))])

    def test_nested_wrapper_uses_actual_relative_and_last_cwd(self):
        child = self.root / "child"
        child.mkdir()
        (child / "source").symlink_to(self.readonly, target_is_directory=True)
        inner = self.wrapper("--shell", "cat source/input")
        self.check(self.wrapper("--cwd", "missing", "--cwd=child", "--", *inner))
        # The runner's exact env --chdir wrapper also changes the default cwd.
        bounded = repo_boundary_command(self.wrapper("--", "cat", "source/input"), cwd=child)
        self.check(bounded)

    def test_wrapper_shell_takes_precedence_and_remainder_stays_inner(self):
        self.check(self.wrapper("--shell", "cat " + shlex.quote(str(self.readonly / "input")),
                                "--", "python3", str(self.denied / "ignored.py")))
        self.check(self.wrapper("--", "cat", str(self.readonly / "input"), "--cwd", "missing"))

    def test_declared_paths_keep_independent_read_write_checks(self):
        self.check(self.wrapper("--repo-read-path", str(self.readonly / "input"), "--", "cat", str(self.readonly / "input")))
        for args in (("--repo-write-path", str(self.readonly / "output")),
                     ("--repo-read-path", str(self.denied / "input"))):
            with self.subTest(args=args), self.assertRaises(RepoWriteBoundaryError):
                self.check(self.wrapper(*args, "--", "cat", str(self.readonly / "input")))

    def test_inner_and_outer_redirects_and_write_options_remain_writes(self):
        source = self.root / "input"
        source.write_text("fixture")
        for command in (self.wrapper("--shell", "cat input > " + shlex.quote(str(self.readonly / "output"))),
                        shlex.join(self.wrapper("--", "cat", "input")) + " > " + shlex.quote(str(self.readonly / "output")),
                        "nix develop .#rocm --command " + shlex.join(self.wrapper("--shell", "cat input")) + " > " + shlex.quote(str(self.readonly / "output")),
                        self.wrapper("--shell", "cat " + shlex.quote(str(self.readonly / "input")) + " $(touch " + shlex.quote(str(self.readonly / "output")) + ")"),
                        self.wrapper("--shell", "cat " + shlex.quote(str(self.readonly / "input")) + " `touch " + shlex.quote(str(self.readonly / "output")) + "`"),
                        self.wrapper("--", "find", ".", "-fprint", str(self.readonly / "output")),
                        self.wrapper("--", "python3", "-c", "from pathlib import Path; Path(" + repr(str(self.readonly / "output")) + ").write_text('x')")):
            with self.subTest(command=command), self.assertRaises(RepoWriteBoundaryError):
                self.check(command)
        self.assertFalse((self.readonly / "output").exists())

    def test_symlink_reads_resolve_and_retargeting_does_not_extend_scope(self):
        link = self.root / "source"
        link.symlink_to(self.readonly, target_is_directory=True)
        self.check(self.wrapper("--", "cat", "source/input"))
        (self.readonly / "escape").symlink_to(self.denied, target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            self.check(self.wrapper("--", "cat", "source/escape/input"))
        link.unlink()
        link.symlink_to(self.denied, target_is_directory=True)
        with self.assertRaises(RepoWriteBoundaryError):
            self.check(self.wrapper("--", "cat", "source/input"))

    def test_outer_shell_substitutions_keep_write_classification(self):
        for template in ('"$(touch TARGET)"', '"`touch TARGET`"'):
            argument = template.replace("TARGET", str(self.readonly / "output"))
            for command in (shlex.join(self.wrapper("--", "cat")) + " " + argument,
                            "env -- FOO=" + argument + " " + shlex.join(self.wrapper("--", "cat", "AGENTS.md"))):
                with self.subTest(command=command), self.assertRaises(RepoWriteBoundaryError):
                    self.check(command)
            # In an argv command the same text is a literal cat argument.
            self.check(self.wrapper("--", "cat", argument))
        self.assertFalse((self.readonly / "output").exists())

    def test_external_read_cwd_does_not_authorize_writes(self):
        self.check(self.wrapper("--cwd", str(self.readonly), "--", "cat", "input"))
        with self.assertRaises(RepoWriteBoundaryError):
            self.check(self.wrapper("--cwd", str(self.readonly), "--shell", "printf x > output"))

    def test_same_name_and_fake_canonical_subdirectory_are_not_unwrapped(self):
        for relative in ("foo/repo_write_hook.py", "foo/agent/repo_entry/repo_write_hook.py"):
            fake = self.root / relative
            fake.parent.mkdir(parents=True, exist_ok=True)
            fake.write_text("# Same-named fixture, never executed.\n")
            with self.subTest(relative=relative), self.assertRaises(RepoWriteBoundaryError):
                self.check(self.wrapper("--", "cat", str(self.readonly / "input"), hook=fake))
        with self.assertRaises(RepoWriteBoundaryError):
            self.check([sys.executable, "-c", str(self.hook), "--", "cat", str(self.readonly / "input")])

    def test_symlink_to_external_fake_entry_is_not_unwrapped(self):
        external = self.readonly / "agent/repo_entry/repo_write_hook.py"
        external.parent.mkdir(parents=True)
        external.write_text("# External fixture, never executed.\n")
        link = self.root / "repo_write_hook.py"
        link.symlink_to(external)
        with self.assertRaises(RepoWriteBoundaryError):
            self.check(self.wrapper("--", "cat", str(self.readonly / "input"), hook=link))

    def test_internal_worktree_entry_matches_common_dir_but_foreign_one_does_not(self):
        worktree = self.root / "agent/agent_tmp/worktrees/fixture"
        worktree.parent.mkdir(parents=True)
        self.git(self.root, "worktree", "add", "--detach", str(worktree))
        self.check(self.wrapper("--", "cat", str(self.readonly / "input"), hook=worktree / "agent/repo_entry/repo_write_hook.py"))
        foreign_root = self.denied / "foreign"
        foreign_root.mkdir()
        self.git(foreign_root, "init", "-q")
        entry = foreign_root / "agent/repo_entry/repo_write_hook.py"
        entry.parent.mkdir(parents=True)
        entry.write_text("# Foreign fixture, never executed.\n")
        self.git(foreign_root, "add", "agent")
        self.git(foreign_root, "-c", "user.name=Wrapper Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
        foreign_worktree = self.root / "foreign-worktree"
        self.git(foreign_root, "worktree", "add", "--detach", str(foreign_worktree))
        with self.assertRaises(RepoWriteBoundaryError):
            self.check(self.wrapper("--", "cat", str(self.readonly / "input"), hook=foreign_worktree / "agent/repo_entry/repo_write_hook.py"))

    def test_complete_ctest_argv_accepts_the_original_266_character_selector(self):
        # The exact ten-test serving selector and full runner flags that failed
        # filename probing before CTest. Only fixture output directories differ.
        names = ("metaflux.memory-bandwidth.signal_wait", "metaflux.bld",
                 "metaflux.serving-baseline.fixed_client", "metaflux.kver", "metaflux.ksrc",
                 "metaflux.kfd", "metaflux.scratch_pad", "metaflux.prefill_map",
                 "metaflux.serving-baseline.parity", "metaflux.serving-baseline.direct_route")
        selector = "^(" + "|".join(re.escape(name) for name in names) + ")$"
        self.assertEqual(len(selector), 266)
        command = ["ctest", "--test-dir", str(self.root / "tmp/build/release"),
                   "--tests-regex", selector, "--verbose", "--output-on-failure", "--no-tests=error",
                   "--output-junit", str(self.root / "agent/agent_tmp/acceptance/fixture.xml"),
                   "--output-log", str(self.root / "agent/agent_tmp/acceptance/fixture.log"),
                   "--test-output-size-passed", "2147483647", "--test-output-size-failed", "2147483647"]
        for value in (command, self.wrapper("--", *command), self.wrapper("--shell", shlex.join(command))):
            with self.subTest(wrapped=value != command):
                self.check(value)
        self.assertFalse((self.root / "agent/agent_tmp/acceptance/fixture.xml").exists())

    def test_long_literal_write_paths_still_resolve_and_reject_read_only_targets(self):
        (self.root / "escape").symlink_to(self.readonly, target_is_directory=True)
        for target in (str(self.readonly / ("x" * 300)), "../read-only/" + "x" * 300,
                       "escape/" + "x" * 300):
            for command in (["ctest", "--output-log", target], self.wrapper("--", "ctest", "--output-log", target)):
                with self.subTest(target=target), self.assertRaises(RepoWriteBoundaryError):
                    self.check(command)

    def test_filename_probe_does_not_hide_other_os_errors(self):
        with patch.object(Path, "exists", side_effect=PermissionError(errno.EACCES, "fixture permission error")):
            with self.assertRaises(PermissionError):
                self.check(["ctest", "ordinary-argument"])


if __name__ == "__main__":
    unittest.main()

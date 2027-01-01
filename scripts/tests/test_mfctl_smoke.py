"""Read-only end-to-end smoke tests for the ``scripts/metaflux`` CLI.

These tests invoke the real CLI entrypoint via ``subprocess.run`` without
mutating the repository, touching GPU state, or starting daemons.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_PATH = REPO_ROOT / "scripts" / "metaflux"
EXPECTED_ENVELOPE_KEYS = frozenset(
    {
        "schema_version",
        "command",
        "ok",
        "exit_code",
        "duration_ms",
        "data",
        "errors",
    }
)


def _run_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(CLI_PATH), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _parse_and_assert_envelope(
    test: unittest.TestCase,
    proc: subprocess.CompletedProcess[str],
    *,
    expected_exit_code: int | None = None,
    expected_ok: bool | None = None,
) -> dict:
    stdout = proc.stdout.strip()
    test.assertTrue(
        stdout,
        msg=f"expected JSON on stdout; rc={proc.returncode}; stderr={proc.stderr!r}",
    )
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        test.fail(
            f"stdout is not valid JSON: {exc}\nstdout={stdout!r}\nstderr={proc.stderr!r}"
        )

    test.assertIsInstance(payload, dict)
    missing = EXPECTED_ENVELOPE_KEYS - payload.keys()
    test.assertFalse(missing, msg=f"missing envelope keys {sorted(missing)} in {payload!r}")
    test.assertEqual(payload["schema_version"], 1)
    test.assertIsInstance(payload["command"], str)
    test.assertTrue(payload["command"])
    test.assertIsInstance(payload["ok"], bool)
    test.assertIsInstance(payload["exit_code"], int)
    test.assertEqual(
        payload["exit_code"],
        proc.returncode,
        msg=f"envelope exit_code {payload['exit_code']} != process rc {proc.returncode}",
    )
    test.assertIsInstance(payload["duration_ms"], (int, float))
    test.assertGreaterEqual(payload["duration_ms"], 0)
    test.assertIsInstance(payload["data"], dict)
    test.assertIsInstance(payload["errors"], list)
    test.assertEqual(payload["ok"], payload["exit_code"] == 0)

    if expected_exit_code is not None:
        test.assertEqual(
            proc.returncode,
            expected_exit_code,
            msg=f"unexpected rc={proc.returncode}; payload={payload!r}; stderr={proc.stderr!r}",
        )
    if expected_ok is not None:
        test.assertIs(
            payload["ok"],
            expected_ok,
            msg=f"unexpected ok={payload['ok']}; payload={payload!r}; stderr={proc.stderr!r}",
        )

    return payload


@unittest.skipUnless(CLI_PATH.is_file(), f"CLI entrypoint not found: {CLI_PATH}")
class TestMfctlSmoke(unittest.TestCase):
    """Read-only smoke tests validating CLI contract and JSON envelope v1."""

    def test_help_exits_zero(self) -> None:
        proc = _run_cli("--help")
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr!r}")
        combined = f"{proc.stdout}\n{proc.stderr}"
        self.assertIn("metaflux", combined.lower())
        self.assertIn("doctor", combined)
        self.assertIn("status", combined)

    def test_doctor_quick_json(self) -> None:
        proc = _run_cli("--json", "doctor", "--quick")
        _parse_and_assert_envelope(self, proc)

    def test_status_json_prefix_and_trailing(self) -> None:
        prefix_proc = _run_cli("--json", "status")
        prefix_payload = _parse_and_assert_envelope(
            self, prefix_proc, expected_exit_code=0, expected_ok=True
        )
        trailing_proc = _run_cli("status", "--json")
        trailing_payload = _parse_and_assert_envelope(
            self, trailing_proc, expected_exit_code=0, expected_ok=True
        )
        self.assertEqual(prefix_payload["command"], trailing_payload["command"])

    def test_env_json(self) -> None:
        proc = _run_cli("--json", "env")
        _parse_and_assert_envelope(self, proc, expected_exit_code=0, expected_ok=True)

    def test_audit_elf_json(self) -> None:
        proc = _run_cli("--json", "audit", "elf")
        _parse_and_assert_envelope(self, proc)

    def test_audit_symbols_json(self) -> None:
        proc = _run_cli("--json", "audit", "symbols")
        _parse_and_assert_envelope(self, proc)

    def test_audit_contributors_json(self) -> None:
        proc = _run_cli("--json", "audit", "contributors")
        _parse_and_assert_envelope(self, proc)

    def test_graph_all_json(self) -> None:
        build_dirs = (
            REPO_ROOT / "tmp" / "build" / "vulkan-worker-check",
            REPO_ROOT / "tmp" / "build" / "vulkan-uni",
            REPO_ROOT / "tmp" / "build" / "provider",
        )
        if not any(path.is_dir() for path in build_dirs):
            self.skipTest("none of wc/vu/provider build directories exist")
        proc = _run_cli("--json", "graph", "all")
        _parse_and_assert_envelope(self, proc)

    def test_dry_run_commands_json(self) -> None:
        cases: list[tuple[str, ...]] = [
            ("build", "all"),
            ("test", "pytorch"),
            ("syncval", "core"),
            ("soak", "--duration", "60", "--workload", "mixed"),
            ("daemon", "start", "metafluxd"),
            (
                "package",
                "provider",
                "--build-dir",
                "tmp/build/provider",
                "--out-dir",
                "tmp/outputs/pkg-dry",
            ),
        ]
        for cmd_args in cases:
            with self.subTest(command=" ".join(cmd_args)):
                proc = _run_cli("--dry-run", "--json", *cmd_args)
                _parse_and_assert_envelope(
                    self, proc, expected_exit_code=0, expected_ok=True
                )

    def test_clean_nonexistent_target_returns_exit_3(self) -> None:
        proc = _run_cli("--dry-run", "--json", "clean", "b999-test")
        payload = _parse_and_assert_envelope(
            self, proc, expected_exit_code=3, expected_ok=False
        )
        self.assertTrue(
            any("does not exist" in str(err) for err in payload["errors"]),
            msg=f"expected missing-dir reason in errors: {payload!r}",
        )

    def test_clean_protected_dir_refused(self) -> None:
        proc = _run_cli("--dry-run", "--json", "clean", "vulkan-worker-check")
        payload = _parse_and_assert_envelope(
            self, proc, expected_exit_code=2, expected_ok=False
        )
        self.assertTrue(
            payload["errors"],
            msg=f"expected refusal reason in errors: {payload!r}",
        )

    def test_git_check_identity(self) -> None:
        proc = _run_cli("--json", "git", "check-identity")
        payload = _parse_and_assert_envelope(
            self, proc, expected_exit_code=0, expected_ok=True
        )
        serialized = json.dumps(payload)
        self.assertIn("Shion Amamiya", serialized)
        self.assertIn("amamiyashion@local.com", serialized)

    def test_completion_and_console_commands(self) -> None:
        for shell_name, marker in (
            ("bash", "_metaflux_completions"),
            ("zsh", "#compdef metaflux"),
            ("fish", "complete -c metaflux"),
        ):
            with self.subTest(shell=shell_name):
                proc = _run_cli("completion", shell_name)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn(marker, proc.stdout)

        proc_inst = _run_cli("--dry-run", "--json", "install-cli")
        payload_inst = _parse_and_assert_envelope(
            self, proc_inst, expected_exit_code=0, expected_ok=True
        )
        self.assertTrue(payload_inst["data"]["dry_run"])

        proc_check = _run_cli("--json", "check")
        payload_check = _parse_and_assert_envelope(
            self, proc_check, expected_exit_code=0, expected_ok=True
        )
        self.assertEqual(payload_check["data"]["passed"], 4)

        proc_watch = _run_cli("--json", "watch", "--count", "1")
        payload_watch = _parse_and_assert_envelope(
            self, proc_watch, expected_exit_code=0, expected_ok=True
        )
        self.assertEqual(payload_watch["data"]["iterations"], 1)

        for alias_args in (("up", "--dry-run"), ("down", "--dry-run"), ("ps",)):
            with self.subTest(alias=" ".join(alias_args)):
                proc = _run_cli("--json", *alias_args)
                _parse_and_assert_envelope(
                    self, proc, expected_exit_code=0, expected_ok=True
                )

    def test_shell_scripted_menu_and_quit(self) -> None:
        proc = subprocess.run(
            [str(CLI_PATH), "shell", "--no-color"],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            input="menu\nquit\n",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("MetaFlux Control Menu", proc.stdout)
        self.assertIn("shell exited", proc.stdout)


if __name__ == "__main__":
    unittest.main()

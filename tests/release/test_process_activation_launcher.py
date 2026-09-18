#!/usr/bin/env python3
"""Tests for MetaFlux Canonical Process Activation Supervisor (decision-0072).

Validates:
1. Command execution, argument forwarding, and exit code propagation.
2. Process-scoped environment isolation and parent environment restoration.
3. Explicit CPU/GPU device selection flags (--device cpu, --device gpu, --device auto).
4. Daemon socket access inspection and strict socket verification.
5. Physical accelerator (/dev/kfd) and render-node access validation.
6. Released ML alias allowlist enforcement (python3, python, torchrun, pytest vs rejected aliases).
7. Preflight check mode (--check-only).
8. Real stock-client execution compatibility.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LAUNCHER_PATH = PROJECT_ROOT / "packaging/launcher/metaflux-run"


class ProcessActivationLauncherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(LAUNCHER_PATH.is_file(), f"launcher not found at {LAUNCHER_PATH}")
        self.assertTrue(os.access(LAUNCHER_PATH, os.X_OK), "launcher is not executable")
        self.env_backup = dict(os.environ)

    def tearDown(self) -> None:
        # Verify parent environment remains pristine
        self.assertEqual(
            dict(os.environ),
            self.env_backup,
            "parent process environment was modified",
        )

    def test_check_only_preflight(self) -> None:
        result = subprocess.run(
            [str(LAUNCHER_PATH), "--check-only"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, f"check-only failed: {result.stderr}")
        self.assertIn("MetaFlux Activation Preflight", result.stdout)
        self.assertIn("Provider directory:", result.stdout)
        self.assertIn("Daemon socket", result.stdout)
        self.assertIn("Accelerator (/dev/kfd):", result.stdout)

    def test_basic_command_execution_and_argument_forwarding(self) -> None:
        code = "import sys; print(' '.join(sys.argv[1:]))"
        result = subprocess.run(
            [str(LAUNCHER_PATH), "--", sys.executable, "-c", code, "arg1", "arg2", "arg 3"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "arg1 arg2 arg 3")

    def test_exit_code_propagation(self) -> None:
        for code in (0, 1, 42):
            result = subprocess.run(
                [str(LAUNCHER_PATH), "--", sys.executable, "-c", f"import sys; sys.exit({code})"],
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, code)

    def test_environment_isolation_and_restoration(self) -> None:
        # Check that child process receives METAFLUX_* variables while parent remains pristine
        probe_code = (
            "import os, json; "
            "print(json.dumps({"
            "'socket': os.environ.get('METAFLUX_SOCKET'),"
            "'device': os.environ.get('METAFLUX_DEVICE_SELECT'),"
            "'ld': os.environ.get('LD_LIBRARY_PATH')"
            "}))"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_provider = Path(tmpdir) / "providers"
            fake_provider.mkdir()
            fake_socket = Path(tmpdir) / "metafluxd.sock"

            result = subprocess.run(
                [
                    str(LAUNCHER_PATH),
                    "--provider-dir", str(fake_provider),
                    "--socket", str(fake_socket),
                    "--device", "cpu",
                    "--",
                    sys.executable,
                    "-c",
                    probe_code,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0)
            import json
            data = json.loads(result.stdout.strip())
            self.assertEqual(data["socket"], str(fake_socket))
            self.assertEqual(data["device"], "cpu")
            self.assertTrue(str(fake_provider) in (data["ld"] or ""))

        # Verify parent environment did not acquire these variables
        self.assertNotIn("METAFLUX_DEVICE_SELECT", os.environ)

    def test_device_selection_cpu(self) -> None:
        probe_code = (
            "import os; "
            "print(os.environ.get('METAFLUX_DEVICE_SELECT'), os.environ.get('METAFLUX_EXECUTION_MODE'))"
        )
        result = subprocess.run(
            [str(LAUNCHER_PATH), "--device", "cpu", "--", sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "cpu cpu")

    def test_device_selection_gpu(self) -> None:
        probe_code = (
            "import os; "
            "print(os.environ.get('METAFLUX_DEVICE_SELECT'), os.environ.get('METAFLUX_EXECUTION_MODE'))"
        )
        result = subprocess.run(
            [str(LAUNCHER_PATH), "--device", "gpu", "--", sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=False,
        )
        # If /dev/kfd is accessible, this succeeds; if not, fails cleanly with code 3
        if Path("/dev/kfd").exists() and os.access("/dev/kfd", os.R_OK | os.W_OK):
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout.strip(), "gpu gpu")
        else:
            self.assertEqual(result.returncode, 3)
            self.assertIn("metaflux-run", result.stderr)

    def test_strict_socket_failure(self) -> None:
        nonexistent = Path("/tmp/nonexistent-metafluxd-test.sock")
        result = subprocess.run(
            [
                str(LAUNCHER_PATH),
                "--strict-socket",
                "--socket", str(nonexistent),
                "--",
                sys.executable,
                "-c",
                "print('should not run')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 3)
        self.assertIn("is not accessible", result.stderr)

    def test_live_socket_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = Path(tmpdir) / "test.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(sock_path))
            server.listen(1)

            probe_code = "print('socket alive')"
            result = subprocess.run(
                [
                    str(LAUNCHER_PATH),
                    "--strict-socket",
                    "--socket", str(sock_path),
                    "--",
                    sys.executable,
                    "-c",
                    probe_code,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            server.close()
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout.strip(), "socket alive")

    def test_alias_allowlist_enforcement(self) -> None:
        # Allowed aliases: python3, python, torchrun, pytest
        for allowed in ("python3", "python", "torchrun", "pytest"):
            result = subprocess.run(
                [
                    str(LAUNCHER_PATH),
                    "--alias", allowed,
                    "--",
                    sys.executable,
                    "-c",
                    "print('allowed')",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, f"allowed alias {allowed} failed: {result.stderr}")
            self.assertEqual(result.stdout.strip(), "allowed")

        # Disallowed aliases: ls, bash, sh, cat, curl
        for forbidden in ("ls", "bash", "sh", "cat", "curl", "arbitrary_binary"):
            result = subprocess.run(
                [
                    str(LAUNCHER_PATH),
                    "--alias", forbidden,
                    "--",
                    sys.executable,
                    "-c",
                    "print('should fail')",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("is not permitted under released alias allowlist", result.stderr)

    def test_alias_symlink_invocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            allowed_symlink = Path(tmpdir) / "python3"
            allowed_symlink.symlink_to(LAUNCHER_PATH)

            result = subprocess.run(
                [str(allowed_symlink), "-c", "print('invoked via python3 symlink')"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout.strip(), "invoked via python3 symlink")

            forbidden_symlink = Path(tmpdir) / "bash"
            forbidden_symlink.symlink_to(LAUNCHER_PATH)

            result = subprocess.run(
                [str(forbidden_symlink), "-c", "print('should fail')"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("is not permitted under released alias allowlist", result.stderr)

    def test_stock_pytorch_workload_activation(self) -> None:
        daemon_candidates = (
            PROJECT_ROOT / "tmp/build/dev/services/metafluxd/metafluxd",
            PROJECT_ROOT / "tmp/build/release/services/metafluxd/metafluxd",
        )
        daemon_bin = next((p for p in daemon_candidates if p.is_file() and os.access(p, os.X_OK)), None)
        if daemon_bin is None:
            self.skipTest("metafluxd daemon executable not found in build directories")

        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch is not available in the current Python environment")

        with tempfile.TemporaryDirectory() as tmpdir:
            test_socket = Path(tmpdir) / "metafluxd.sock"
            daemon_proc = subprocess.Popen(
                [str(daemon_bin), "--socket", str(test_socket)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            import time
            time.sleep(0.5)
            self.assertTrue(test_socket.exists(), "daemon failed to create socket")

            probe_script = (
                "import torch\n"
                "assert torch.cuda.is_available(), 'CUDA must be available under metafluxd'\n"
                "assert torch.cuda.device_count() >= 1, 'At least 1 CUDA device expected'\n"
                "x = torch.zeros(64, device='cuda')\n"
                "assert x.device.type == 'cuda'\n"
                "assert x.shape == (64,)\n"
                "print('PyTorch CUDA stock activation journey passed')\n"
            )

            try:
                result = subprocess.run(
                    [
                        str(LAUNCHER_PATH),
                        "--socket", str(test_socket),
                        "--device", "auto",
                        "--",
                        sys.executable,
                        "-c",
                        probe_script,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, f"PyTorch activation failed: {result.stderr}")
                self.assertIn("PyTorch CUDA stock activation journey passed", result.stdout)
            finally:
                daemon_proc.terminate()
                try:
                    daemon_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    daemon_proc.kill()
                if daemon_proc.stdout is not None:
                    daemon_proc.stdout.close()
                if daemon_proc.stderr is not None:
                    daemon_proc.stderr.close()


if __name__ == "__main__":
    unittest.main()

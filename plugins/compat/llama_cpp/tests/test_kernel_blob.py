"""The kernel verifier must reject changed bytes even at the same size."""
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("kernel_generator", ROOT / "plugins/backend/amd/direct/rdna3/tools/generate_kernel_blob.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)

class KernelVerifierTests(unittest.TestCase):
    def run_check(self, committed, version="22.1.8"):
        temporary_root = ROOT / "agent/agent_tmp/kernel-verifier-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
            root = Path(temporary)
            (root / "toolchains").mkdir()
            (root / "toolchains/compiler-epoch-1.json").write_text(json.dumps({"llvm_version": "22.1.8"}))
            source = root / "kernels.cl"; source.write_text("fixture")
            header = root / "blob.hpp"
            header.write_text("kernels_hsaco_size = 2; kernels_hsaco[2] = {" + committed + "};")
            def compile_command(argv, **kwargs):
                if argv[-1] == "--version":
                    return subprocess.CompletedProcess(argv, 0, f"clang version {version}", "")
                Path(argv[argv.index("-o") + 1]).write_bytes(bytes([1, 2]))
                return subprocess.CompletedProcess(argv, 0, "", "")
            with patch.object(generator, "REPO_ROOT", root), patch.object(generator, "KERNEL_SOURCE", source), \
                 patch.object(generator, "BLOB_HEADER", header), patch.object(sys, "argv", ["generator", "--check", "--clang", "fixture-clang"]), \
                 patch.object(generator.subprocess, "run", compile_command), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return generator.main()

    def test_exact_payload_passes(self):
        self.assertEqual(self.run_check("0x01, 0x02"), 0)

    def test_same_size_changed_payload_fails(self):
        self.assertEqual(self.run_check("0x01, 0x03"), 1)

    def test_unpinned_compiler_fails(self):
        self.assertEqual(self.run_check("0x01, 0x02", "21.1.0"), 1)

if __name__ == "__main__":
    unittest.main()

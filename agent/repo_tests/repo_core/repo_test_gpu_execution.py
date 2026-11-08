"""Exercise the real process supervisor with synthetic kernel observations."""
from __future__ import annotations
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


class RepoGpuExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3]
        source = root / ("adapters/ggml" if (root / "adapters/ggml/tests/gpu_acceptance.py").is_file() else "plugins/compat/llama_cpp")
        path = source / "tests/gpu_acceptance.py"
        spec = importlib.util.spec_from_file_location("repo_gpu_execution_fixture", path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def execute(self, code, timeout=5):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            class Observer:
                proc = root
                def finish(self, pids):
                    return {"repo_observed_pids": sorted(pids), "repo_kfd_remaining_pids": []}
                def close(self):
                    pass
                def observe(self):
                    return []
            with patch.object(self.module, "GpuObserver", Observer), (root / "output.log").open("w") as output:
                return self.module.execute([sys.executable, "-B", "-c", code], cwd=root, env=dict(os.environ),
                                           stdout=output, stderr=output, timeout=timeout)

    def test_clean_process_exit_is_observed(self):
        code, timeout, health = self.execute("print('fixture')")
        self.assertEqual(code, 0)
        self.assertFalse(timeout)
        self.assertFalse(health["repo_unexpected_children"])
        self.assertEqual(health["repo_remaining_pids"], [])
        self.assertIn(health["repo_process_group"], health["repo_observed_pids"])

    def test_timeout_kills_and_observes_the_whole_process_group(self):
        code, timeout, health = self.execute("import os,time; os.fork(); time.sleep(60)", timeout=0.2)
        self.assertLess(code, 0)
        self.assertTrue(timeout)
        self.assertGreaterEqual(len(health["repo_observed_pids"]), 2)
        self.assertEqual(health["repo_remaining_pids"], [])

    def test_successful_parent_with_lingering_child_is_not_clean_teardown(self):
        code, timeout, health = self.execute("import os,time; child=os.fork(); os._exit(0) if child else time.sleep(60)")
        self.assertEqual(code, 0)
        self.assertFalse(timeout)
        self.assertTrue(health["repo_unexpected_children"])
        self.assertEqual(health["repo_remaining_pids"], [])

    def test_query_state2_uses_kernel_union_layout_and_preserves_flags(self):
        observer = self.module.GpuObserver.__new__(self.module.GpuObserver)
        observer.fd, observer.context = 123, 17
        def ioctl(fd, request, payload, mutate):
            self.assertEqual((fd, request, mutate), (123, 0xC0106442, True))
            self.assertEqual(struct.unpack("=IIIi", payload), (4, 0, 17, 0))
            payload[:] = struct.pack("=QII", 33, 0, 0)
        with patch.object(self.module.fcntl, "ioctl", side_effect=ioctl):
            self.assertEqual(observer._flags(), 33)

    def test_kernel_contexts_are_observed_independently_of_process_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = self.module.GpuObserver.__new__(self.module.GpuObserver)
            observer.proc = Path(directory)
            (observer.proc / "90001").mkdir()
            observer.before_kfd, observer.seen_kfd = {90001}, set()
            (observer.proc / "90002").mkdir()
            self.assertEqual(observer.observe(), [90002])
            (observer.proc / "90002").rmdir()
            self.assertEqual(observer.observe(), [])
            self.assertEqual(observer.seen_kfd, {90002})


if __name__ == "__main__":
    unittest.main()

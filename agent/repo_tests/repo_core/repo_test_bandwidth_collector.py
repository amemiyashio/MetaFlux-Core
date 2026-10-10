"""Run the real collector with synthetic native/client protocol outputs."""
from __future__ import annotations
from contextlib import nullcontext
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_evidence import repo_collect_check_records
from agent.repo_engine.repo_measurements import RepoMeasurementError, repo_policy_digest, repo_validate_measurements
from agent.repo_tests.repo_core.repo_test_bandwidth import repo_create_selection_fixture


class RepoBandwidthCollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location("repo_bandwidth_collector", cls.source / "benchmark/amdgpu_rdna3_kfd_direct/mem_bw_acceptance.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        policies = json.loads((self.source / "agent/repo_project/repo-risk-profiles.json").read_text())
        self.policy = next(p for p in policies["repo_acceptance_policies"] if p["repo_check_id"] == "memory-bandwidth")
        path = self.root / "agent/repo_project/repo-risk-profiles.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(policies))
        self.env = {"IN_NIX_SHELL": "pure", "METAFLUX_REPO_RUN_ID": "fixture-run",
                    "METAFLUX_REPO_POLICY_DIGEST": repo_policy_digest(self.policy),
                    "METAFLUX_REPO_HEAD_REVISION": "fixture-head", "METAFLUX_REPO_ENVIRONMENT_DIGEST": "fixture-environment"}
        self.binary, self.kernel = self.root / "benchmark", self.root / "kernel"
        self.binary.write_text("synthetic benchmark")
        self.kernel.write_text("synthetic kernel")

    def run_collector(self, operation, *, fail=False):
        args = SimpleNamespace(operation=operation, binary=str(self.binary), module=str(self.kernel))
        def execute(command, path, *, env):
            self.execution_counter = getattr(self, "execution_counter", 0) + 1
            if operation == "oracle":
                values = [{"repo_read_oracle": [{"repo_case": name, "repo_reference": [123, 456],
                    "repo_actual": [123, 456] if name == "legal" else [122, 456]} for name in self.policy["repo_required_oracle_cases"]]}]
            elif operation == "matrix":
                values = [{"repo_elapsed_ns": 1000, "repo_actual": [123, 456], "repo_reference": [123, 456],
                           "repo_actual_pool": command[4]} for _ in range(int(command[7]))]
            else:
                values = []
            health = {"repo_device": "/dev/dri/renderD128", "repo_device_number": 123, "repo_context_id": 1,
                "repo_reset_flags_before": 0, "repo_reset_flags_after": 0, "repo_process_group": 42,
                "repo_observed_pids": [42], "repo_remaining_pids": [], "repo_pid_scope": "procfs", "repo_kfd_pid_scope": "kernel-sysfs", "repo_kfd_pids_before": [90001], "repo_observed_kfd_pids": [90002], "repo_kfd_remaining_pids": [], "repo_unexpected_children": False}
            diagnostic = {"repo_run_id": self.env["METAFLUX_REPO_RUN_ID"], "repo_head_revision": self.env["METAFLUX_REPO_HEAD_REVISION"],
                          "repo_environment_digest": self.env["METAFLUX_REPO_ENVIRONMENT_DIGEST"], "repo_policy_digest": self.env["METAFLUX_REPO_POLICY_DIGEST"],
                          "repo_command": command, "repo_exit_code": 1 if fail else 0, "repo_timeout": False,
                          "repo_elapsed_ns": 1000000, "repo_gpu_reset": False, "repo_gpu_health": health}
            diagnostic.update(repo_weights_mode=env.get("MF_METAFLUX_WEIGHTS"),
                              repo_started_ns=self.execution_counter,
                              repo_round_id=env.get("MF_REPO_ROUND_ID"), repo_order=env.get("MF_REPO_ORDER"),
                              repo_phase=env.get("METAFLUX_REPO_SAMPLE_PHASE"), repo_configuration_id=env.get("METAFLUX_REPO_CONFIGURATION_ID"),
                              repo_workload_id=env.get("METAFLUX_REPO_WORKLOAD_ID"),
                              repo_backend_digest=self.module.repo_file_digest(Path(env["GGML_BACKEND_PATH"])) if env.get("GGML_BACKEND_PATH") else None)
            text = "\n".join(json.dumps(value, separators=(",", ":")) for value in values)
            if operation == "selection":
                timing = {"repo_elapsed_ns": 1000 if env["METAFLUX_REPO_CONFIGURATION_ID"] == "ubatch-128" else 1005,
                    "repo_transfer_ns": 10, "repo_submit_to_fence_ns": 800,
                    "repo_configuration_id": env["METAFLUX_REPO_CONFIGURATION_ID"], "repo_workload_id": env["METAFLUX_REPO_WORKLOAD_ID"]}
                timing.update(repo_microbatch=int(command[4]), repo_workload_tokens=512 if command[3] == "client-prefill" else 256,
                              repo_timing_scope="metaflux-buffer-copy-and-synchronous-queue")
                text += "MF_REPO_SELECTION " + json.dumps(timing)
            path.write_text(text + "\nMF_REPO_EXECUTION " + json.dumps(diagnostic) + "\n")
            if fail:
                raise ValueError("synthetic dispatch failed")
        output = io.StringIO()
        with patch.object(self.module, "ROOT", self.root), patch.object(self.module, "_run", side_effect=execute), \
             patch.object(self.module, "_gpu_lock", nullcontext), patch.dict(os.environ, self.env), patch("sys.stdout", output):
            if fail:
                with self.assertRaisesRegex(ValueError, "dispatch failed"):
                    self.module.collect(args)
            else:
                self.module.collect(args)
        return output.getvalue()

    def configurations(self):
        files = repo_create_selection_fixture(self.root)
        self.env.update(METAFLUX_GGML_BACKEND_PATH=str(files["backend"]), METAFLUX_SELECTION_BINARY=str(files["selection-driver"]),
                        METAFLUX_MODEL_PATH=str(files["model"]))

    def test_three_registered_operations_feed_the_shared_validator(self):
        self.configurations()
        outputs = [self.run_collector(part) for part in ("oracle", "matrix", "selection")]
        artifacts, measurements = repo_collect_check_records(outputs)
        result = repo_validate_measurements(self.root, "memory-bandwidth", artifacts, measurements,
            expected_head="fixture-head", expected_environment="fixture-environment", expected_run="fixture-run")
        self.assertEqual(result["repo_bandwidth_case_count"], 78)
        self.assertEqual(set(result["repo_selected_configurations"].values()), {"ubatch-128"})
        self.assertEqual(result["repo_selection_ratios"]["client-decode"], 1.0)

    def test_first_failure_retains_raw_output_and_does_not_produce_a_pass(self):
        artifacts, measurements = repo_collect_check_records([self.run_collector("matrix", fail=True)])
        logs = [row for row in artifacts if row["repo_role"] == "bandwidth-log"]
        self.assertEqual(len(logs), 1)
        self.assertIn('"repo_exit_code": 1', (self.root / logs[0]["repo_path"]).read_text())
        with self.assertRaisesRegex(RepoMeasurementError, "required observation"):
            repo_validate_measurements(self.root, "memory-bandwidth", artifacts, measurements)

    def test_absent_frozen_client_inputs_fail_and_preserve_partial_result(self):
        output = io.StringIO()
        args = SimpleNamespace(operation="selection", binary=str(self.binary), module=str(self.kernel))
        with patch.object(self.module, "ROOT", self.root), patch.object(self.module, "_gpu_lock", nullcontext), \
             patch.dict(os.environ, self.env), patch("sys.stdout", output), self.assertRaises(FileNotFoundError):
            self.module.collect(args)
        artifacts, measurements = repo_collect_check_records([output.getvalue()])
        self.assertTrue(measurements)
        self.assertTrue(any(row["repo_role"] == "raw-result" for row in artifacts))


if __name__ == "__main__":
    unittest.main()

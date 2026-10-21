"""Synthetic raw-artifact fixtures exercise rejection, never hardware performance."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from agent.repo_engine.repo_measurements import (
    RepoMeasurementError, repo_artifact_record, repo_policy_digest, repo_validate_measurements, repo_configuration_order, repo_file_digest,
)


def repo_create_selection_fixture(root):
    capsule = root / "agent/agent_tmp/serving-baseline/fixture"
    files = {"client": capsule / "client/llama-cli", "client-library": capsule / "client/libllama.so",
             "tokens": capsule / "tokens.txt", "backend": root / "tmp/backend.so",
             "selection-driver": root / "tmp/selection", "model": root / "tmp/model.gguf"}
    for role, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(map(str, range(512))) if role == "tokens" else "synthetic " + role)
    manifest = {"repo_format": 2, "repo_weights_mode": "w4", "repo_directory": str(capsule.relative_to(root)),
                "repo_tokens_path": str(files["tokens"].relative_to(root)),
                "repo_input_identity": {"repo_client_digest": repo_file_digest(files["client"]),
                    "repo_tokens_digest": repo_file_digest(files["tokens"]), "repo_model_digests": [repo_file_digest(files["model"])]},
                "repo_client_files": {files[role].name: repo_file_digest(files[role]) for role in ("client", "client-library")}}
    files["baseline-manifest"] = capsule / "repo-baseline.json"
    files["baseline-manifest"].write_text(json.dumps(manifest))
    (capsule.parent / "repo-baseline.json").write_text(json.dumps(manifest))
    return files


class RepoBandwidthMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        source = Path(__file__).resolve().parents[3] / "agent/repo_project/repo-risk-profiles.json"
        self.policy = next(p for p in json.loads(source.read_text())["repo_acceptance_policies"]
                           if p["repo_check_id"] == "memory-bandwidth")
        path = self.root / "agent/repo_project/repo-risk-profiles.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding = {"repo_check_id": "memory-bandwidth", "repo_run_id": "fixture-run",
                        "repo_head_revision": "fixture-head", "repo_environment_digest": "fixture-environment",
                        "repo_policy_digest": repo_policy_digest(self.policy)}
        self.artifacts = []
        self.counter = 0
        inputs = {}
        for role in self.policy["repo_required_roles"]:
            path = self.root / "tmp/build/release" / role
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic build artifact: " + role)
            inputs[role] = self.artifact(path, role, role)
        self.observations = {
            "read-oracle": [{"repo_case": case, "repo_reference": [123, 456],
                             "repo_actual": [123, 456] if case == "legal" else [122, 456]}
                            for case in self.policy["repo_required_oracle_cases"]],
            "memory-matrix": [], "configuration-selection": [],
        }
        self.selection_files = repo_create_selection_fixture(self.root)
        selected_inputs = {role: self.artifact(path, role, "selection-" + role) for role, path in self.selection_files.items()}
        self.observations["configuration-inputs"] = {
            "repo_client": selected_inputs["client"], "repo_backend": selected_inputs["backend"],
            "repo_driver": selected_inputs["selection-driver"], "repo_tokens": selected_inputs["tokens"],
            "repo_models": [selected_inputs["model"]], "repo_client_libraries": [selected_inputs["client-library"]],
            "repo_baseline_manifest": selected_inputs["baseline-manifest"]}
        path = self.root / "oracle.log"
        path.write_text(json.dumps({"repo_read_oracle": self.observations["read-oracle"]}) + "\nMF_REPO_EXECUTION " + json.dumps(self.execution([str(self.root / "tmp/build/release" / role) for role in ("benchmark", "kernel")] + ["oracle"])) + "\n")
        self.artifact(path, "bandwidth-log", "oracle-log")
        for row in self.observations["read-oracle"]:
            row["repo_execution_artifact_id"] = "oracle-log"
        configurations = [("cpu", "host", "read", size) for size in self.policy["repo_cpu_read_sizes"]]
        configurations += [("gpu", pool, operation, size) for pool in ("shared-host", "coarse")
                           for operation in ("read", "write", "copy", "triad")
                           for size in self.policy["repo_gpu_buffer_sizes"]]
        for device, pool, operation, size in configurations:
            factor = {"read": 1, "write": 1, "copy": 2, "triad": 3}[operation]
            case = f"{device}:{pool}:{operation}:{size}"
            self.observations["memory-matrix"].append({
                "repo_device": device, "repo_pool": pool, "repo_actual_pool": pool,
                "repo_operation": operation, "repo_buffer_bytes": size, "repo_repeat_count": 1,
                "repo_resident_bytes": size * factor, "repo_transferred_bytes": size * factor,
                "repo_metric": "logical-bandwidth", "repo_workgroups": 24, "repo_workgroup_size": 256,
                "repo_actual": [123, 456], "repo_reference": [123, 456],
                "repo_samples": self.samples(repo_case_id=case),
            })
        for workload in self.policy["repo_required_selection_workloads"]:
            discovery, confirmation = {}, {}
            for configuration in ("ubatch-64", "ubatch-128"):
                identity = {"repo_configuration_id": configuration, "repo_workload_id": workload}
                discovery[configuration] = self.samples(duration=900 if configuration == "ubatch-128" else 1100, repo_phase="search", **identity)
                confirmation[configuration] = self.samples(duration=1005 if configuration == "ubatch-128" else 1000, repo_phase="confirmation", **identity)
            self.observations["configuration-selection"].append({
                "repo_workload_id": workload,
                "repo_search": discovery, "repo_confirmation": confirmation, "repo_selected_id": "ubatch-128",
            })
        self.raw = {**self.binding, "repo_inputs": inputs, "repo_observations": self.observations}
        self.raw_path = self.root / "raw.json"
        self.measurement = {**self.binding, "repo_raw_artifact_id": "raw"}

    def artifact(self, path, role, identity):
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != identity]
        self.artifacts.append(repo_artifact_record(self.root, path, role, identity,
                                                   check_id="memory-bandwidth", run_id="fixture-run"))
        return identity

    def execution(self, command):
        self.execution_counter = getattr(self, "execution_counter", 0) + 1
        return {**self.binding, "repo_command": command, "repo_elapsed_ns": 1000000,
            "repo_started_ns": self.execution_counter,
            "repo_weights_mode": "w4", "repo_backend_digest": repo_file_digest(self.selection_files["backend"]),
            "repo_exit_code": 0, "repo_timeout": False, "repo_gpu_reset": False,
            "repo_gpu_health": {"repo_device": "/dev/dri/renderD128", "repo_device_number": 123,
                "repo_context_id": 1, "repo_reset_flags_before": 0, "repo_reset_flags_after": 0,
                "repo_process_group": 42, "repo_observed_pids": [42], "repo_remaining_pids": [],
                "repo_pid_scope": "procfs", "repo_kfd_pid_scope": "kernel-sysfs", "repo_kfd_pids_before": [90001], "repo_observed_kfd_pids": [90002], "repo_kfd_remaining_pids": [], "repo_unexpected_children": False}}

    def samples(self, duration=1000, **identity):
        result = []
        phase = identity.get("repo_phase")
        count = self.policy["repo_" + phase + "_samples"] if phase else self.policy["repo_min_bandwidth_samples"]
        command = []
        if phase:
            microbatch = int(identity["repo_configuration_id"].split("-")[1])
            command = [str(self.selection_files[role]) for role in ("selection-driver", "model", "tokens")]
            command += [identity["repo_workload_id"], str(microbatch), "256", identity["repo_configuration_id"]]
        if not phase:
            device, pool, operation, size = identity.get("repo_case_id", "cpu:host:read:16384").split(":")
            command = [str(self.root / "tmp/build/release" / role) for role in ("benchmark", "kernel")]
            command += ["sample", device, pool, operation, size, str(count), "24"]
        execution = self.execution(command)
        matrix_log = self.root / f"matrix-{self.counter}.log"
        matrix_id = f"matrix-{self.counter}"
        matrix_values = []
        for round_id in range(count):
            self.counter += 1
            sample_id = f"sample-{self.counter}"
            path = self.root / (sample_id + ".json")
            value = {"repo_elapsed_ns": duration, "repo_transfer_ns": 10, "repo_submit_to_fence_ns": 800}
            if phase:
                execution = self.execution(command)
                execution.update(repo_round_id=str(round_id), repo_order=str(repo_configuration_order(["ubatch-64", "ubatch-128"], round_id).index(identity["repo_configuration_id"])),
                                 repo_phase=phase, repo_configuration_id=identity["repo_configuration_id"], repo_workload_id=identity["repo_workload_id"])
                value.update(repo_configuration_id=identity["repo_configuration_id"], repo_workload_id=identity["repo_workload_id"])
                value.update(repo_microbatch=microbatch, repo_workload_tokens=512 if identity["repo_workload_id"] == "client-prefill" else 256,
                             repo_timing_scope="metaflux-buffer-copy-and-synchronous-queue")
            else:
                value.update(repo_actual=[123, 456], repo_reference=[123, 456], repo_actual_pool=pool)
            source_path = self.root / (sample_id + ".log") if phase else matrix_log
            source_id = sample_id + "-source" if phase else matrix_id
            if phase:
                source_path.write_text("MF_REPO_SELECTION " + json.dumps(value) + "\nMF_REPO_EXECUTION " + json.dumps(execution) + "\n")
                self.artifact(source_path, "bandwidth-log", source_id)
            else:
                matrix_values.append(value)
            path.write_text(json.dumps({**execution, **value, **identity, "repo_sample_id": sample_id,
                "repo_execution_artifact_id": source_id, "repo_output_index": 0 if phase else round_id,
                "repo_process_elapsed_ns": execution["repo_elapsed_ns"],
                "repo_round_id": round_id, "repo_order": repo_configuration_order(["ubatch-64", "ubatch-128"], round_id).index(identity["repo_configuration_id"]) if phase else 0,
            }))
            result.append(self.artifact(path, "sample-log", sample_id))
        if not phase:
            matrix_log.write_text("\n".join(json.dumps(v) for v in matrix_values) + "\nMF_REPO_EXECUTION " + json.dumps(execution) + "\n")
            self.artifact(matrix_log, "bandwidth-log", matrix_id)
        return result

    def change_sample(self, artifact_id, **values):
        record = next(r for r in self.artifacts if r["repo_id"] == artifact_id)
        path = self.root / record["repo_path"]
        document = json.loads(path.read_text())
        document.update(values)
        path.write_text(json.dumps(document))
        self.artifact(path, "sample-log", artifact_id)
        measured = {k: v for k, v in values.items() if k in {"repo_elapsed_ns", "repo_transfer_ns", "repo_submit_to_fence_ns"}}
        if measured:
            source = next(r for r in self.artifacts if r["repo_id"] == document["repo_execution_artifact_id"])
            log = self.root / source["repo_path"]
            lines = log.read_text().splitlines()
            index = document["repo_output_index"]
            prefix = "MF_REPO_SELECTION " if document.get("repo_phase") else ""
            raw = json.loads(lines[index][len(prefix):])
            raw.update(measured)
            lines[index] = prefix + json.dumps(raw)
            log.write_text("\n".join(lines) + "\n")
            self.artifact(log, "bandwidth-log", source["repo_id"])

    def test_original_failure_or_changed_output_is_rejected_after_redigest(self):
        self.validate()
        record = next(r for r in self.artifacts if r["repo_id"] == "matrix-0")
        path = self.root / record["repo_path"]
        saved = path.read_text()
        for field, value in (("repo_exit_code", 1), ("repo_head_revision", "stale")):
            lines = saved.splitlines()
            execution = json.loads(lines[-1].split(" ", 1)[1])
            execution[field] = value
            lines[-1] = "MF_REPO_EXECUTION " + json.dumps(execution)
            path.write_text("\n".join(lines) + "\n")
            self.artifact(path, "bandwidth-log", record["repo_id"])
            with self.subTest(field=field), self.assertRaisesRegex(RepoMeasurementError, "original execution|stale bandwidth execution"):
                self.validate()
        lines = saved.splitlines()
        value = json.loads(lines[0])
        value["repo_elapsed_ns"] = 999999
        lines[0] = json.dumps(value)
        path.write_text("\n".join(lines) + "\n")
        self.artifact(path, "bandwidth-log", record["repo_id"])
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts original output"):
            self.validate()

    def test_every_gpu_sample_is_checked_against_its_original_output(self):
        identity = self.observations["memory-matrix"][-1]["repo_samples"][-1]
        sample_record = next(r for r in self.artifacts if r["repo_id"] == identity)
        sample = json.loads((self.root / sample_record["repo_path"]).read_text())
        original_record = next(r for r in self.artifacts if r["repo_id"] == sample["repo_execution_artifact_id"])
        original = self.root / original_record["repo_path"]
        lines = original.read_text().splitlines()
        value = json.loads(lines[sample["repo_output_index"]])
        value["repo_actual"] = [0, 0]
        lines[sample["repo_output_index"]] = json.dumps(value)
        original.write_text("\n".join(lines) + "\n")
        self.artifact(original, "bandwidth-log", original_record["repo_id"])
        self.change_sample(identity, repo_actual=[0, 0])
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts original output|differs from reference"):
            self.validate()

    def test_frozen_model_tokens_backend_and_driver_command_are_enforced(self):
        for role in ("model", "tokens", "client-library", "backend"):
            path = self.selection_files[role]
            saved = path.read_text()
            path.write_text("changed input")
            self.artifact(path, role, "selection-" + role)
            with self.subTest(role=role), self.assertRaisesRegex(RepoMeasurementError, "identity differs|package differs|backend or W4"):
                self.validate()
            path.write_text(saved)
            self.artifact(path, role, "selection-" + role)
        identity = self.observations["configuration-selection"][0]["repo_search"]["ubatch-64"][0]
        self.change_sample(identity, repo_command=["true"])
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts original execution|configuration command"):
            self.validate()

    def test_aliasing_the_same_log_under_a_new_id_is_rejected(self):
        record = next(r for r in self.artifacts if r["repo_role"] == "bandwidth-log")
        self.artifacts.append(dict(record, repo_id="aliased-source"))
        with self.assertRaisesRegex(RepoMeasurementError, "reused under another"):
            self.validate()

    def test_malformed_sample_returns_a_validation_failure(self):
        identity = self.observations["memory-matrix"][0]["repo_samples"][0]
        record = next(r for r in self.artifacts if r["repo_id"] == identity)
        path = self.root / record["repo_path"]
        path.write_text("[]")
        self.artifact(path, "sample-log", identity)
        with self.assertRaisesRegex(RepoMeasurementError, "sample must be an object"):
            self.validate()

    def validate(self):
        self.raw_path.write_text(json.dumps(self.raw))
        self.artifact(self.raw_path, "raw-result", "raw")
        return repo_validate_measurements(self.root, "memory-bandwidth", self.artifacts, [self.measurement],
                                         expected_head="fixture-head", expected_environment="fixture-environment",
                                         expected_run="fixture-run")

    def test_recomputes_all_samples_and_confirms_selected_configuration(self):
        result = self.validate()
        self.assertEqual(result["repo_bandwidth_case_count"], 78)
        self.assertAlmostEqual(result["repo_selection_ratios"]["client-decode"], 1000 / 1005)
        self.assertGreaterEqual(result["repo_selection_intervals"]["client-decode"]["repo_lower"], 0.99)
        self.assertEqual(result["repo_metric"], "logical-bandwidth")

    def test_fixed_pass_without_raw_observations_is_rejected(self):
        self.raw["repo_observations"] = {"repo_status": "passed"}
        with self.assertRaisesRegex(RepoMeasurementError, "required observation"):
            self.validate()

    def test_oracle_must_detect_paired_corruption_and_accept_legal_control(self):
        for case in ("legal", "paired-bit-flip", "stale-output"):
            row = next(r for r in self.observations["read-oracle"] if r["repo_case"] == case)
            saved = copy.deepcopy(row)
            row["repo_actual"] = [122, 456] if case == "legal" else row["repo_reference"]
            with self.subTest(case=case), self.assertRaisesRegex(RepoMeasurementError, "oracle missed|contradicts original"):
                self.validate()
            row.update(saved)

    def test_missing_oracle_or_matrix_cases_are_rejected(self):
        for kind in ("read-oracle", "memory-matrix", "configuration-selection"):
            rows = self.observations[kind]
            removed = rows.pop()
            with self.subTest(kind=kind), self.assertRaisesRegex(RepoMeasurementError, "incomplete"):
                self.validate()
            rows.append(removed)

    def test_wrong_placement_byte_count_or_reference_is_rejected(self):
        row = self.observations["memory-matrix"][-1]
        for field, value, message in (("repo_actual_pool", "shared-host", "fell back"),
                                      ("repo_transferred_bytes", 1, "byte count"),
                                      ("repo_resident_bytes", 1, "residency"),
                                      ("repo_actual", [0, 0], "differs from reference"),
                                      ("repo_metric", "physical-dram", "unsupported physical")):
            saved = row[field]
            row[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(RepoMeasurementError, message):
                self.validate()
            row[field] = saved

    def test_faults_skip_nonfinite_latency_and_stale_samples_are_rejected(self):
        sample_id = self.observations["memory-matrix"][0]["repo_samples"][0]
        for values, message in (({"repo_exit_code": 77}, "attempt failed"),
                                ({"repo_timeout": True}, "attempt failed"),
                                ({"repo_gpu_reset": True}, "attempt failed"),
                                ({"repo_elapsed_ns": 0}, "positive number"),
                                ({"repo_elapsed_ns": float("nan")}, "finite number"),
                                ({"repo_elapsed_ns": float("inf")}, "finite number"),
                                ({"repo_environment_digest": "stale"}, "stale bandwidth")):
            record = next(r for r in self.artifacts if r["repo_id"] == sample_id)
            saved = json.loads((self.root / record["repo_path"]).read_text())
            self.change_sample(sample_id, **values)
            with self.subTest(values=values), self.assertRaisesRegex(RepoMeasurementError, message):
                self.validate()
            self.change_sample(sample_id, **saved)

    def test_missing_reused_and_digest_mismatched_logs_are_rejected(self):
        row = self.observations["memory-matrix"][0]
        saved = row["repo_samples"][:]
        row["repo_samples"] = saved[:-1]
        with self.assertRaisesRegex(RepoMeasurementError, "10 complete"):
            self.validate()
        row["repo_samples"] = [saved[0]] * self.policy["repo_min_bandwidth_samples"]
        with self.assertRaisesRegex(RepoMeasurementError, "reused"):
            self.validate()
        row["repo_samples"] = saved
        record = next(r for r in self.artifacts if r["repo_id"] == saved[0])
        (self.root / record["repo_path"]).write_text("changed")
        with self.assertRaisesRegex(RepoMeasurementError, "digest mismatch"):
            self.validate()

    def test_selection_uses_fresh_confirmation_and_includes_transfer_cost(self):
        row = self.observations["configuration-selection"][0]
        saved = row["repo_confirmation"]["ubatch-128"]
        row["repo_confirmation"]["ubatch-128"] = row["repo_search"]["ubatch-128"] * 2
        with self.assertRaisesRegex(RepoMeasurementError, "reused"):
            self.validate()
        row["repo_confirmation"]["ubatch-128"] = saved
        for sample_id in saved:
            self.change_sample(sample_id, repo_elapsed_ns=1100)
        with self.assertRaisesRegex(RepoMeasurementError, "policy minimum 0.99"):
            self.validate()
        for sample_id in saved:
            self.change_sample(sample_id, repo_elapsed_ns=1005)
        self.change_sample(saved[0], repo_transfer_ns=1000)
        with self.assertRaisesRegex(RepoMeasurementError, "excludes transfer"):
            self.validate()

    def test_hidden_retry_logs_are_rejected(self):
        hidden = self.samples()
        self.change_sample(hidden[0], repo_exit_code=1, repo_gpu_reset=True)
        with self.assertRaisesRegex(RepoMeasurementError, "omitted from acceptance"):
            self.validate()

    def test_partial_confirmation_and_wrong_round_order_are_rejected(self):
        row = self.observations["configuration-selection"][0]
        saved = row["repo_confirmation"]["ubatch-128"][:]
        row["repo_confirmation"]["ubatch-128"] = saved[:10]
        with self.assertRaisesRegex(RepoMeasurementError, "20 complete"):
            self.validate()
        row["repo_confirmation"]["ubatch-128"] = saved
        self.change_sample(saved[0], repo_round_id=3)
        with self.assertRaisesRegex(RepoMeasurementError, "complete ordered"):
            self.validate()

    def test_confirmation_point_estimate_passes_but_uncertain_interval_blocks(self):
        row = self.observations["configuration-selection"][0]
        samples = row["repo_confirmation"]["ubatch-128"]
        for i, sample_id in enumerate(samples):
            self.change_sample(sample_id, repo_elapsed_ns=980 if i < 10 else 1030)
        with self.assertRaisesRegex(RepoMeasurementError, "measurement evidence is insufficient"):
            self.validate()

    def test_claimed_results_and_incomplete_confirmation_are_rejected(self):
        self.measurement["repo_claimed_results"] = {"repo_bandwidth_case_count": 999}
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts"):
            self.validate()
        self.measurement.pop("repo_claimed_results")
        self.observations["configuration-selection"][0]["repo_confirmation"].pop("ubatch-64")
        with self.assertRaisesRegex(RepoMeasurementError, "independent confirmation"):
            self.validate()

    def test_cache_claims_require_real_run_bound_counters(self):
        row = self.observations["memory-matrix"][-1]
        row["repo_cache_attribution"] = "l2-hit"
        plain = self.root / "counter-plain.txt"
        plain.write_text("mostly resident in L2 (plain text)")
        self.artifact(plain, "hardware-counter", "counter-plain")
        with self.assertRaisesRegex(RepoMeasurementError, "not parseable counter data"):
            self.validate()
        valid = self.root / "counter-valid.json"
        valid.write_text(json.dumps({**self.binding, "repo_device": "cpu", "repo_source": "fixture-profiler",
                                     "repo_workload_id": "memory-matrix", "repo_phase": "stream",
                                     "repo_counters": {"L2_HITS": 10.0}}))
        self.artifact(valid, "hardware-counter", "counter-valid")
        with self.assertRaisesRegex(RepoMeasurementError, "not parseable counter data"):
            self.validate()
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != "counter-plain"]
        with self.assertRaisesRegex(RepoMeasurementError, "does not cover the claimed GPU device"):
            self.validate()
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != "counter-valid"]
        with self.assertRaisesRegex(RepoMeasurementError, "cache attribution claimed without hardware counter artifacts"):
            self.validate()


if __name__ == "__main__":
    unittest.main()

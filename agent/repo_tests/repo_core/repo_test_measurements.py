"""Raw serving fixtures test budgets and replay, not hardware performance."""
from __future__ import annotations

import copy
from contextlib import closing
import importlib.util
import json
import math
import re
import shutil
import sqlite3
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_baseline import repo_accept_serving_baseline, repo_inherit_serving_baseline
from agent.repo_engine.repo_measurements import (
    RepoMeasurementError, _compute_output_values, _percentile, repo_artifact_record,
    repo_command_digest, repo_configuration_order, repo_file_digest, repo_policy_digest,
    repo_validate_measurements
)


def _health():
    return {"repo_device": "/dev/dri/renderD128", "repo_device_number": 123,
            "repo_context_id": 1, "repo_reset_flags_before": 0, "repo_reset_flags_after": 0,
            "repo_process_group": 42, "repo_observed_pids": [42, 43], "repo_remaining_pids": [],
            "repo_pid_scope": "procfs", "repo_kfd_pid_scope": "kernel-sysfs", "repo_kfd_pids_before": [90001], "repo_observed_kfd_pids": [90002], "repo_kfd_remaining_pids": [], "repo_unexpected_children": False}


class RepoServingMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "--allow-empty", "-qm", "fixture"], cwd=self.root, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        source = Path(__file__).resolve().parents[3]
        self.policy = next(p for p in json.loads((source / "agent/repo_project/repo-risk-profiles.json").read_text())["repo_acceptance_policies"]
                           if p["repo_check_id"] == "serving-baseline")
        self.policy["repo_required_kinds"] = ["quality", "performance"]
        self.policy_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding = {"repo_check_id": "serving-baseline", "repo_run_id": "fixture-run",
                        "repo_head_revision": head, "repo_environment_digest": "fixture-environment",
                        "repo_policy_digest": repo_policy_digest(self.policy)}
        self.artifacts = []
        self.inputs = {}
        for role in self.policy["repo_required_roles"]:
            path = self.root / "tmp" / role
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(" ".join(str(i) for i in range(17 * 512)) if role == "tokens" else "fixture " + role)
            self.inputs[role] = self.artifact(path, role, role)
        self.capsule = self.root / "agent/agent_tmp/serving-baseline/fixture-run"
        self.capsule.mkdir(parents=True)
        backend = self.capsule / "libggml-metaflux.so"
        backend.write_text("fixture backend")
        self.artifact(backend, "baseline-backend", "baseline-backend")
        identity = {"repo_" + role + "_digest": self.record(role)["repo_digest"] for role in ("client", "corpus", "tokens")}
        identity["repo_model_digests"] = [self.record("model")["repo_digest"]]
        self.manifest = {"repo_format": 2, "repo_weights_mode": "w4", "repo_source_head": head,
                         "repo_directory": str(self.capsule.relative_to(self.root)), "repo_input_identity": identity,
                         "repo_backend_digest": self.record("baseline-backend")["repo_digest"],
                         "repo_client_files": {"client": self.record("client")["repo_digest"]},
                         "repo_workload": ["<client>", "-m", "<model>", "-n", "256", "--ignore-eos"]}
        self.manifest_path = self.capsule / "repo-baseline.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        (self.capsule.parent / "repo-baseline.json").write_text(json.dumps(self.manifest))
        self.artifact(self.manifest_path, "baseline-manifest", "baseline-manifest")
        token_ids = list(range(17 * 512))
        tokens = [token_ids[start + i + 1] for start in range(0, len(token_ids) - 511, 512) for i in range(511)]
        for name in ("reference", "candidate"):
            path = self.root / (name + ".json")
            path.write_text(json.dumps({"repo_nll": [3.0] * len(tokens), "repo_predicted_tokens": tokens}))
            self.artifact(path, "quality-" + name, name)
        self.manifest["repo_reference_digest"] = self.record("reference")["repo_digest"]
        self.manifest_path.write_text(json.dumps(self.manifest))
        (self.capsule.parent / "repo-baseline.json").write_text(json.dumps(self.manifest))
        self.artifact(self.manifest_path, "baseline-manifest", "baseline-manifest")
        self.perf = {"repo_pairs": [], "repo_warmup_logs": [], "repo_baseline_backend": "baseline-backend",
                     "repo_baseline_manifest": "baseline-manifest", "repo_argv": ["fixture-llama", "-m", "fixture-model", "-n", "256", "--ignore-eos"],
                     "repo_model_artifacts": ["model"]}
        for round_id in range(-1, self.policy["repo_min_performance_pairs"]):
            order = ["baseline", "candidate"] if round_id == -1 or round_id % 2 == 0 else ["candidate", "baseline"]
            pair = {"repo_round_id": round_id, "repo_execution_order": order}
            for position, role in enumerate(order):
                identity = role + "-" + str(round_id)
                execution = {**self.binding, "repo_command": self.perf["repo_argv"], "repo_exit_code": 0,
                             "repo_timeout": False, "repo_gpu_reset": False, "repo_elapsed_ns": 10000000000,
                             "repo_weights_mode": "w4", "repo_backend_digest": self.record("backend")["repo_digest"],
                             "repo_gpu_health": _health(),
                             "repo_round_id": str(round_id), "repo_order": str(position)}
                path = self.root / (identity + ".log")
                path.write_text("Generation: 999.9\nMF_REPO_TIMING " + json.dumps({"repo_generated_tokens": 256, "repo_decode_elapsed_ms": 25600.0})
                                + "\nMF_REPO_EXECUTION " + json.dumps(execution) + "\n")
                self.artifact(path, "performance-log", identity)
                if round_id == -1:
                    self.perf["repo_warmup_logs"].append(identity)
                else:
                    pair["repo_" + role + "_log"] = identity
            if round_id >= 0:
                self.perf["repo_pairs"].append(pair)
        self.raw = {**self.binding, "repo_inputs": self.inputs, "repo_observations": {
                    "quality": {"repo_reference_artifact": "reference", "repo_candidate_artifact": "candidate"}, "performance": self.perf}}
        self.raw_path = self.root / "raw.json"
        self.measurement = {**self.binding, "repo_raw_artifact_id": "raw"}

    def record(self, identity):
        return next(r for r in self.artifacts if r["repo_id"] == identity)

    def artifact(self, path, role, identity):
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != identity]
        self.artifacts.append(repo_artifact_record(self.root, path, role, identity, check_id=self.binding["repo_check_id"], run_id="fixture-run"))
        return identity

    def change_log(self, identity, *, rate=None, **diagnostics):
        record = self.record(identity)
        path = self.root / record["repo_path"]
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("MF_REPO_TIMING ") and rate is not None:
                lines[i] = "MF_REPO_TIMING " + json.dumps({"repo_generated_tokens": 256, "repo_decode_elapsed_ms": 256000 / rate})
            if line.startswith("MF_REPO_EXECUTION "):
                document = json.loads(line[len("MF_REPO_EXECUTION "):])
                document.update(diagnostics)
                lines[i] = "MF_REPO_EXECUTION " + json.dumps(document)
        path.write_text("\n".join(lines) + "\n")
        self.artifact(path, record["repo_role"], identity)

    def validate(self):
        self.raw_path.write_text(json.dumps(self.raw))
        self.artifact(self.raw_path, "raw-result", "raw")
        return repo_validate_measurements(self.root, self.binding["repo_check_id"], self.artifacts, [self.measurement], expected_head=self.binding["repo_head_revision"])

    def test_high_precision_counts_drive_the_ratio_and_interval(self):
        for pair in self.perf["repo_pairs"]:
            self.change_log(pair["repo_candidate_log"], rate=9.91)
        result = self.validate()
        self.assertAlmostEqual(result["repo_throughput_ratio"], 0.991)
        self.assertAlmostEqual(result["repo_throughput_interval"]["repo_lower"], 0.991)
        self.assertEqual(result, self.validate())
        for pair in self.perf["repo_pairs"]:
            self.change_log(pair["repo_candidate_log"], rate=9.89)
        with self.assertRaisesRegex(RepoMeasurementError, "policy minimum 0.99"):
            self.validate()

    def test_input_and_scored_tokens_are_reported_separately(self):
        result = self.validate()
        self.assertEqual(result["repo_input_token_count"], 8704)
        self.assertEqual(result["repo_scored_token_count"], 8687)
        self.assertEqual(result["repo_reference_mean_nll"], 3.0)

    def _route_measurement(self, *, named=False):
        from agent.repo_engine.repo_route import repo_summarize_route
        from agent.repo_tests.repo_core.repo_test_route import _quality, _trace
        self.policy["repo_required_kinds"].append("route")
        self.policy["repo_require_named_route_trace"] = named
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding["repo_policy_digest"] = repo_policy_digest(self.policy)
        self.raw.update(self.binding)
        self.measurement.update(self.binding)
        line = _trace(40) + _trace(1) if named else "MF_ROUTE_DISPATCH w4=1 m=1 n=128 k=256\n"
        quality_path = self.root / "quality.log"
        quality_path.write_text(_quality() if named else line.replace("m=1", "m=128"))
        self.artifact(quality_path, "quality-log", "quality-log")
        candidates = []
        for record in list(self.artifacts):
            if record["repo_role"] == "performance-log":
                self.change_log(record["repo_id"], **self.binding)
                if record["repo_id"].startswith("candidate-"):
                    path = self.root / record["repo_path"]
                    path.write_text(path.read_text() + line)
                    candidates.append(path.read_text())
                    self.artifact(path, "performance-log", record["repo_id"])
        route = repo_summarize_route([quality_path.read_text()], candidates, model_layers=2 if named else None, require_named=named)
        if named:
            candidate = self.root / self.record("candidate")["repo_path"]
            document = json.loads(candidate.read_text())
            document.update(repo_model_layers=2, repo_route={key: route["repo_quality"][key]
                            for key in ("repo_target_ops", "repo_w4_dispatches", "repo_fallbacks", "repo_cpu_retained_ops")})
            candidate.write_text(json.dumps(document))
            self.artifact(candidate, "quality-candidate", "candidate")
        route_path = self.root / "route.json"
        route_path.write_text(json.dumps(route))
        self.artifact(route_path, "route-log", "route")
        self.raw["repo_observations"]["route"] = {key: route[key] for key in ("repo_target_ops", "repo_w4_dispatches", "repo_fallbacks")}
        self.raw["repo_observations"]["route"]["repo_route_artifact"] = "route"
        return route, route_path

    def test_route_summary_is_replayed_from_quality_and_generation_logs(self):
        route, route_path = self._route_measurement()
        self.assertEqual(self.validate()["repo_route"]["repo_inference"]["repo_w4_dispatches"], 21)
        route["repo_inference"]["repo_prefill_dispatches"] = 22
        route_path.write_text(json.dumps(route))
        self.artifact(route_path, "route-log", "route")
        with self.assertRaisesRegex(RepoMeasurementError, "scoped route artifact"):
            self.validate()

    def test_named_route_requires_coverage_and_independent_quality_audit(self):
        self._route_measurement(named=True)
        self.assertTrue(self.validate()["repo_route"]["repo_layer_coverage"]["repo_verified"])
        candidate = self.root / self.record("candidate")["repo_path"]
        document = json.loads(candidate.read_text())
        document["repo_route"] = {}
        candidate.write_text(json.dumps(document))
        self.artifact(candidate, "quality-candidate", "candidate")
        with self.assertRaisesRegex(RepoMeasurementError, "independent quality audit"):
            self.validate()
        document["repo_route"] = {"repo_target_ops": 7, "repo_w4_dispatches": 7, "repo_fallbacks": 0, "repo_cpu_retained_ops": 7}
        candidate.write_text(json.dumps(document))
        self.artifact(candidate, "quality-candidate", "candidate")
        with self.assertRaisesRegex(RepoMeasurementError, "CPU retention audit"):
            self.validate()

    def test_point_estimate_without_confident_nonregression_is_rejected(self):
        for i, pair in enumerate(self.perf["repo_pairs"]):
            self.change_log(pair["repo_candidate_log"], rate=9.8 if i < 10 else 10.2)
        with self.assertRaisesRegex(RepoMeasurementError, "measurement evidence is insufficient"):
            self.validate()

    def test_quality_budget_and_nonfinite_results(self):
        record = self.record("candidate")
        path = self.root / record["repo_path"]
        document = json.loads(path.read_text())
        for ratio, accepted in ((1.009, True), (1.011, False)):
            document["repo_nll"] = [3 + math.log(ratio)] * len(document["repo_nll"])
            path.write_text(json.dumps(document))
            self.artifact(path, "quality-candidate", "candidate")
            if accepted:
                self.assertAlmostEqual(self.validate()["repo_quality_ratio"], ratio)
            else:
                with self.assertRaisesRegex(RepoMeasurementError, "maximum 1.01"):
                    self.validate()
        for value in (float("nan"), float("inf")):
            document["repo_nll"][0] = value
            path.write_text(json.dumps(document))
            self.artifact(path, "quality-candidate", "candidate")
            with self.assertRaisesRegex(RepoMeasurementError, "finite number"):
                self.validate()

    def test_partial_reused_wrong_order_and_hidden_samples_are_rejected(self):
        saved = copy.deepcopy(self.perf["repo_pairs"])
        self.perf["repo_pairs"] = saved[:10]
        with self.assertRaisesRegex(RepoMeasurementError, "20 complete"):
            self.validate()
        self.perf["repo_pairs"] = copy.deepcopy(saved)
        self.perf["repo_pairs"][1]["repo_execution_order"] = ["baseline", "candidate"]
        with self.assertRaisesRegex(RepoMeasurementError, "alternating complete"):
            self.validate()
        self.perf["repo_pairs"] = copy.deepcopy(saved)
        self.perf["repo_pairs"][1]["repo_candidate_log"] = self.perf["repo_pairs"][0]["repo_candidate_log"]
        with self.assertRaisesRegex(RepoMeasurementError, "reuse"):
            self.validate()
        self.perf["repo_pairs"] = saved
        hidden = self.root / "failed-retry.log"
        hidden.write_text("failed")
        self.artifact(hidden, "performance-log", "hidden")
        with self.assertRaisesRegex(RepoMeasurementError, "omitted"):
            self.validate()

    def test_faults_stale_binding_and_changed_quantization_are_rejected(self):
        for changes in ({"repo_exit_code": 1}, {"repo_timeout": True}, {"repo_gpu_reset": True},
                        {"repo_weights_mode": "w8"}, {"repo_backend_digest": "wrong"}, {"repo_head_revision": "old"}):
            path = self.root / self.record("candidate-0")["repo_path"]
            saved = path.read_text()
            self.change_log("candidate-0", **changes)
            with self.subTest(changes=changes), self.assertRaises(RepoMeasurementError):
                self.validate()
            path.write_text(saved)
            self.artifact(path, "performance-log", "candidate-0")

    def test_rounded_display_and_mutated_inputs_do_not_pass(self):
        path = self.root / self.record("candidate-0")["repo_path"]
        saved = path.read_text()
        path.write_text("\n".join(line for line in saved.splitlines() if not line.startswith("MF_REPO_TIMING")))
        self.artifact(path, "performance-log", "candidate-0")
        with self.assertRaisesRegex(RepoMeasurementError, "high-precision"):
            self.validate()
        path.write_text(saved)
        self.artifact(path, "performance-log", "candidate-0")
        for role in ("model", "client", "corpus", "tokens"):
            path = self.root / self.record(role)["repo_path"]
            original = path.read_text()
            path.write_text("changed")
            self.artifact(path, role, role)
            with self.subTest(role=role), self.assertRaises(RepoMeasurementError):
                self.validate()
            path.write_text(original)
            self.artifact(path, role, role)

    def test_driver_reset_and_unreleased_kfd_process_are_rejected(self):
        for field, value in (("repo_reset_flags_after", 1), ("repo_kfd_remaining_pids", [43]),
                             ("repo_remaining_pids", [43]), ("repo_unexpected_children", True)):
            health = _health()
            health[field] = value
            self.change_log("candidate-0", repo_gpu_health=health)
            with self.subTest(field=field), self.assertRaisesRegex(RepoMeasurementError, "driver observed|teardown"):
                self.validate()
        self.change_log("candidate-0", repo_gpu_health=None)
        with self.assertRaisesRegex(RepoMeasurementError, "observations are missing"):
            self.validate()

    def test_baseline_capsule_freezes_raw_results_and_replays_current_policy(self):
        self.validate()
        repo_accept_serving_baseline(self.root, self.artifacts, [self.measurement], "fixture-run")
        # Rebuilding the original mutable backend/log paths must not poison the
        # accepted capsule, but changing a frozen artifact must fail replay.
        (self.root / self.record("backend")["repo_path"]).write_text("rebuilt")
        repo_inherit_serving_baseline(self.root)
        receipt = json.loads((self.capsule / "repo-baseline-acceptance.json").read_text())
        artifact = next(r for r in receipt["repo_artifacts"] if r["repo_role"] == "performance-log")
        (self.root / artifact["repo_path"]).write_text("modified")
        with self.assertRaisesRegex(RepoMeasurementError, "digest mismatch"):
            repo_inherit_serving_baseline(self.root)

    def test_downstream_requires_and_replays_accepted_w4_raw_bundle(self):
        self.validate()
        repo_accept_serving_baseline(self.root, self.artifacts, [self.measurement], "fixture-run")
        baseline_policy = copy.deepcopy(self.policy)
        self.policy["repo_check_id"] = "w4a16-route"
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [baseline_policy, self.policy]}))
        self.binding.update(repo_check_id="w4a16-route", repo_policy_digest=repo_policy_digest(self.policy))
        self.raw.update(self.binding)
        self.measurement.update(self.binding)
        for record in self.artifacts:
            record["repo_check_id"] = "w4a16-route"
        for identity in [r["repo_id"] for r in self.artifacts if r["repo_role"] == "performance-log"]:
            self.change_log(identity, **self.binding)
            self.record(identity)["repo_check_id"] = "w4a16-route"
        with self.assertRaisesRegex(RepoMeasurementError, "independently verified acceptance"):
            self.validate()
        receipt = self.capsule / "repo-baseline-acceptance.json"
        self.artifact(receipt, "baseline-acceptance", "baseline-acceptance")
        self.record("baseline-acceptance")["repo_check_id"] = "w4a16-route"
        self.perf["repo_baseline_acceptance"] = "baseline-acceptance"
        self.assertEqual(self.validate()["repo_throughput_ratio"], 1.0)
        baseline_policy["repo_contract_version"] += 1
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [baseline_policy, self.policy]}))
        with self.assertRaisesRegex(RepoMeasurementError, "old contract"):
            self.validate()

    def test_boundary_production_lds_validation(self):
        self.policy["repo_required_kinds"] = ["quality", "performance", "boundary"]
        self.policy["repo_require_production_lds_regression"] = True
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding["repo_policy_digest"] = repo_policy_digest(self.policy)
        self.raw.update(self.binding)
        self.measurement.update(self.binding)
        for identity in [r["repo_id"] for r in self.artifacts if r["repo_role"] == "performance-log"]:
            self.change_log(identity, **self.binding)


        base_boundary = [
            {"repo_case": "unaligned-k", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "bad k", "repo_actual_reason": "bad k"},
            {"repo_case": "unaligned-n", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "bad n", "repo_actual_reason": "bad n"},
            {"repo_case": "batch-3d", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "batch", "repo_actual_reason": "batch"},
            {"repo_case": "batch-4d", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "batch", "repo_actual_reason": "batch"},
            {"repo_case": "activation-type", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "type", "repo_actual_reason": "type"},
            {"repo_case": "activation-stride", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "stride", "repo_actual_reason": "stride"},
            {"repo_case": "output-stride", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "stride", "repo_actual_reason": "stride"},
            {"repo_case": "zero-rows", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "zero", "repo_actual_reason": "zero"},
        ]

        # 1. Missing production-lds-zero case when required
        self.raw["repo_observations"]["boundary"] = copy.deepcopy(base_boundary)
        with self.assertRaisesRegex(RepoMeasurementError, "boundary coverage is incomplete"):
            self.validate()

        # 2. Failed legal control (repo_control_accepted = False)
        lds_row = {"repo_case": "production-lds-zero", "repo_control_accepted": False, "repo_rejected": True, "repo_expected_reason": "zero-lds", "repo_actual_reason": "zero-lds"}
        self.raw["repo_observations"]["boundary"] = base_boundary + [lds_row]
        with self.assertRaisesRegex(RepoMeasurementError, "boundary test lacks an accepted legal control"):
            self.validate()

        # 3. Fabricated assertion / did not reject (repo_rejected = False)
        lds_row = {"repo_case": "production-lds-zero", "repo_control_accepted": True, "repo_rejected": False, "repo_expected_reason": "zero-lds", "repo_actual_reason": "zero-lds"}
        self.raw["repo_observations"]["boundary"] = base_boundary + [lds_row]
        with self.assertRaisesRegex(RepoMeasurementError, "boundary test lacks an accepted legal control"):
            self.validate()

        # 4. Wrong rejection branch (repo_expected_reason != repo_actual_reason)
        lds_row = {"repo_case": "production-lds-zero", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "zero-lds", "repo_actual_reason": "unaligned-k"}
        self.raw["repo_observations"]["boundary"] = base_boundary + [lds_row]
        with self.assertRaisesRegex(RepoMeasurementError, "boundary rejection hit the wrong branch"):
            self.validate()

        # 4b. Both reasons equal but wrong branch for production-lds-zero (e.g. unaligned-k)
        lds_row = {"repo_case": "production-lds-zero", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "unaligned-k", "repo_actual_reason": "unaligned-k"}
        self.raw["repo_observations"]["boundary"] = base_boundary + [lds_row]
        with self.assertRaisesRegex(RepoMeasurementError, "boundary rejection hit the wrong branch"):
            self.validate()

        # 5. Missing or empty expected reason
        lds_row = {"repo_case": "production-lds-zero", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "", "repo_actual_reason": ""}
        self.raw["repo_observations"]["boundary"] = base_boundary + [lds_row]
        with self.assertRaisesRegex(RepoMeasurementError, "boundary rejection hit the wrong branch"):
            self.validate()

        # 6. Valid production-lds-zero passes validation
        lds_row = {"repo_case": "production-lds-zero", "repo_control_accepted": True, "repo_rejected": True, "repo_expected_reason": "zero-lds", "repo_actual_reason": "zero-lds"}
        self.raw["repo_observations"]["boundary"] = base_boundary + [lds_row]
        self.assertIsNotNone(self.validate())

    def test_inherited_baseline_survives_source_worktree_cleanup(self):

        self.validate()
        repo_accept_serving_baseline(self.root, self.artifacts, [self.measurement], "fixture-run")
        consumer = self.root / "consumer"
        subprocess.run(["git", "clone", "--quiet", str(self.root), str(consumer)], check=True, capture_output=True)
        policy = consumer / "agent/repo_project/repo-risk-profiles.json"
        policy.parent.mkdir(parents=True)
        shutil.copyfile(self.policy_path, policy)
        repo_inherit_serving_baseline(consumer, repo_source_root=self.root)
        shutil.rmtree(self.capsule)
        repo_inherit_serving_baseline(consumer)

    def test_new_consumer_uses_accepted_owner_capsule_after_worktree_cleanup(self):
        self.validate()
        repo_accept_serving_baseline(self.root, self.artifacts, [self.measurement], "fixture-run")
        consumer = self.root / "consumer"
        subprocess.run(["git", "clone", "--quiet", str(self.root), str(consumer)], check=True, capture_output=True)
        policy = consumer / "agent/repo_project/repo-risk-profiles.json"
        policy.parent.mkdir(parents=True)
        shutil.copyfile(self.policy_path, policy)
        context = consumer / "agent/agent_tmp/harness/repo-scheduler.json"
        context.parent.mkdir(parents=True)
        context.write_text(json.dumps({"repo_scheduler_root": str(self.root)}))
        database = self.root / "agent/agent_tmp/harness/metaflux-agent-scheduler.sqlite"
        database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("CREATE TABLE repo_attempts (repo_workspace_path TEXT, repo_commit TEXT, repo_task_id TEXT, "
                               "repo_status TEXT, repo_acceptance_passed INT, repo_candidate_status TEXT, repo_updated_at INT)")
            connection.execute("INSERT INTO repo_attempts VALUES (?, ?, 'task-serving-baseline', 'completed', 1, 'accepted', 1)",
                               (str(self.root / "removed-worktree"), self.binding["repo_head_revision"]))
            connection.commit()
        repo_inherit_serving_baseline(consumer)
        self.assertTrue((consumer / self.manifest["repo_directory"] / "repo-baseline-acceptance.json").is_file())
        for role in ("model", "corpus"):
            self.assertEqual((consumer / self.record(role)["repo_path"]).read_bytes(), (self.root / self.record(role)["repo_path"]).read_bytes())
        original = (self.root / self.record("model")["repo_path"]).read_bytes()
        (consumer / self.record("model")["repo_path"]).write_text("changed consumer model")
        self.assertEqual((self.root / self.record("model")["repo_path"]).read_bytes(), original)
        with self.assertRaisesRegex(RepoMeasurementError, "digest mismatch"):
            repo_inherit_serving_baseline(consumer)

    def test_short_or_unequal_decode_counts_do_not_pass(self):
        path = self.root / self.record("candidate-0")["repo_path"]
        original = path.read_text()
        for count in (1, 255, 257):
            text = re.sub(r'^MF_REPO_TIMING .*$', 'MF_REPO_TIMING ' + json.dumps({
                "repo_generated_tokens": count, "repo_decode_elapsed_ms": count * 100.0}), original, flags=re.MULTILINE)
            path.write_text(text)
            self.artifact(path, "performance-log", "candidate-0")
            with self.subTest(count=count), self.assertRaisesRegex(RepoMeasurementError, "incomplete steady decode"):
                self.validate()
        path.write_text(original)
        self.artifact(path, "performance-log", "candidate-0")
        self.perf["repo_argv"].remove("--ignore-eos")
        with self.assertRaisesRegex(RepoMeasurementError, "EOS disabled"):
            self.validate()

    def test_all_final_decode_samples_must_exceed_fifty(self):
        self.policy["repo_min_decode_rate"] = 50.0
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding["repo_policy_digest"] = repo_policy_digest(self.policy)
        self.raw.update(self.binding)
        self.measurement.update(self.binding)
        for record in list(self.artifacts):
            if record["repo_role"] == "performance-log":
                self.change_log(record["repo_id"], rate=50.1, **self.binding)
        self.validate()
        self.change_log("candidate-19", rate=50.0)
        with self.assertRaisesRegex(RepoMeasurementError, "every sustained decode sample"):
            self.validate()

    def test_workload_change_is_rejected_even_when_both_backends_match(self):
        self.perf["repo_argv"].extend(["--temp", "0.5"])
        for record in list(self.artifacts):
            if record["repo_role"] == "performance-log":
                self.change_log(record["repo_id"], repo_command=self.perf["repo_argv"])
        with self.assertRaisesRegex(RepoMeasurementError, "workload differs from the fixed W4 baseline"):
            self.validate()

    def test_cpu_reference_replacement_cannot_mask_quality_regression(self):
        record = self.record("reference")
        path = self.root / record["repo_path"]
        document = json.loads(path.read_text())
        document["repo_nll"] = [4.0] * len(document["repo_nll"])
        path.write_text(json.dumps(document))
        self.artifact(path, "quality-reference", "reference")
        with self.assertRaisesRegex(RepoMeasurementError, "fixed CPU quality reference changed"):
            self.validate()


class RepoServingSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3]
        adapter = root / ("adapters/ggml" if (root / "adapters/ggml/tests/serving_acceptance.py").is_file() else "plugins/compat/llama_cpp")
        def module(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            return loaded
        cls.sampler = module("serving_sampler", adapter / "tests/serving_acceptance.py")
        cls.materializer = module("client_materializer", adapter / "materialize_client_headers.py")

    def test_first_failure_is_retained_and_never_retried_or_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.log"
            with patch.object(self.sampler, "execute", return_value=(1, False, _health())) as run:
                with self.assertRaisesRegex(ValueError, "command failed"):
                    self.sampler._run(["fixture"], path)
                self.assertEqual(run.call_count, 1)
            original = path.read_text()
            self.assertIn('"repo_exit_code": 1', original)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                self.sampler._run(["fixture"], path)
            self.assertEqual(path.read_text(), original)

    def test_timeout_retains_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.log"
            with patch.object(self.sampler, "execute", return_value=(-9, True, _health())):
                with self.assertRaisesRegex(ValueError, "timeout=True"):
                    self.sampler._run(["fixture"], path)
            self.assertIn('"repo_timeout": true', path.read_text())

    def test_telemetry_exposes_counts_and_duration_without_rewriting_math(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "tools/cli"
            target.mkdir(parents=True)
            header = target / "cli-context.h"
            source = target / "cli-context.cpp"
            header.write_text("struct cli_timings {\n    double predicted_per_second = 0.0;\n};\n")
            source.write_text('#include <algorithm>\n            timings.predicted_per_second = t.value("predicted_per_second", 0.0);\n        if (params.show_timings) {\n')
            self.materializer._instrument_acceptance(root)
            self.assertIn('t.value("predicted_n", 0)', source.read_text())
            self.assertIn('t.value("predicted_ms", 0.0)', source.read_text())
            self.assertIn("MF_REPO_TIMING", source.read_text())
            self.assertIn("raw.dump()", source.read_text())

    def test_gpu_reset_on_separate_stderr_fails_immediately(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.log"
            error_path = path.with_suffix(".stderr")
            def execute(*args, **kwargs):
                kwargs["stderr"].write("GPU reset during execution\n")
                return 0, False, _health()
            with patch.object(self.sampler, "execute", side_effect=execute) as run:
                with self.assertRaisesRegex(ValueError, "gpu_reset=True"):
                    self.sampler._run(["fixture"], path, stderr_output=error_path)
                self.assertEqual(run.call_count, 1)
            self.assertIn('"repo_gpu_reset": true', path.read_text())
            self.assertIn("GPU reset", error_path.read_text())


class RepoKfdDriverRepairMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "--allow-empty", "-qm", "fixture"], cwd=self.root, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        self.policy = {
            "repo_check_id": "kfd-driver-repair",
            "repo_contract_version": 1,
            "repo_required_roles": ["backend"],
            "repo_required_presets": ["dev", "release"],
            "repo_required_tests": ["metaflux.kfd-driver-repair.native"],
            "repo_required_kinds": ["kfd-driver-repair"],
        }
        self.policy_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding = {
            "repo_check_id": "kfd-driver-repair",
            "repo_preset": "dev",
            "repo_run_id": "kfd-run-1",
            "repo_head_revision": head,
            "repo_environment_digest": "fixture-environment",
            "repo_policy_digest": repo_policy_digest(self.policy),
        }
        backend_file = self.root / "tmp/build/dev/libggml-metaflux.so"
        backend_file.parent.mkdir(parents=True, exist_ok=True)
        backend_file.write_text("backend binary")
        self.backend_artifact = repo_artifact_record(self.root, backend_file, "backend", "kfd-repair-backend",
                                                     check_id="kfd-driver-repair", run_id="kfd-run-1")
        self.valid_observation = {
            "repo_status": "passed",
            "repo_ring_wrap_dispatches": 1200,
            "repo_concurrent_dispatches": 1000,
            "repo_kernarg_wrap_dispatches": 1200,
            "repo_prefill_rounds": 20,
            "repo_wedged_recovery": True,
            "repo_aql_queue_capacity": 1024,
            "repo_signal_pool_capacity": 256,
            "repo_kernarg_allocated_bytes": 4915200,
            "repo_kernarg_wrap_events": 2,
            "repo_completed_dispatches": 1200,
        }

    def _validate(self, obs):
        measurements_doc = {
            **self.binding,
            "repo_inputs": {"backend": "kfd-repair-backend"},
            "repo_observations": {"kfd-driver-repair": obs} if obs is not None else {},
        }
        raw_path = self.root / "measurements.json"
        raw_path.write_text(json.dumps(measurements_doc))
        raw_artifact = repo_artifact_record(self.root, raw_path, "raw-result", "kfd-repair-raw-result",
                                            check_id="kfd-driver-repair", run_id="kfd-run-1")
        artifacts = [self.backend_artifact, raw_artifact]
        measurements = [{
            **self.binding,
            "repo_raw_artifact_id": "kfd-repair-raw-result",
        }]
        return repo_validate_measurements(
            self.root, "kfd-driver-repair", artifacts, measurements,
            expected_head=self.binding["repo_head_revision"],
            expected_environment=self.binding["repo_environment_digest"],
            expected_run=self.binding["repo_run_id"],
            expected_preset="dev",
        )

    def test_valid_kfd_measurement_passes(self):
        computed = self._validate(self.valid_observation)
        self.assertEqual(computed.get("repo_kfd_status"), "passed")
        self.assertEqual(computed.get("repo_ring_wrap_dispatches"), 1200)

    def test_missing_observation_rejected(self):
        with self.assertRaisesRegex(RepoMeasurementError, "required observation kinds missing"):
            self._validate(None)

    def test_empty_observation_rejected(self):
        with self.assertRaisesRegex(RepoMeasurementError, "non-empty object"):
            self._validate({})

    def test_failed_status_rejected(self):
        obs = dict(self.valid_observation, repo_status="failed")
        with self.assertRaisesRegex(RepoMeasurementError, "observation failed"):
            self._validate(obs)

    def test_zero_dispatches_rejected(self):
        obs = dict(self.valid_observation, repo_ring_wrap_dispatches=0)
        with self.assertRaisesRegex(RepoMeasurementError, "positive integer"):
            self._validate(obs)

    def test_ring_wrap_below_threshold_rejected(self):
        for count in (1, 499):
            obs = dict(self.valid_observation, repo_ring_wrap_dispatches=count)
            with self.assertRaisesRegex(RepoMeasurementError, "at least 500 ring wrap dispatches"):
                self._validate(obs)

    def test_concurrent_below_threshold_rejected(self):
        for count in (1, 499):
            obs = dict(self.valid_observation, repo_concurrent_dispatches=count)
            with self.assertRaisesRegex(RepoMeasurementError, "at least 500 concurrent dispatches"):
                self._validate(obs)

    def test_kernarg_wrap_below_threshold_rejected(self):
        for count in (1, 999):
            obs = dict(self.valid_observation, repo_kernarg_wrap_dispatches=count)
            with self.assertRaisesRegex(RepoMeasurementError, "at least 1000 kernarg wrap dispatches"):
                self._validate(obs)

    def test_insufficient_prefill_rounds_rejected(self):
        for count in (1, 10, 19):
            obs = dict(self.valid_observation, repo_prefill_rounds=count)
            with self.assertRaisesRegex(RepoMeasurementError, "at least 20 prefill rounds"):
                self._validate(obs)

    def test_wedged_recovery_false_rejected(self):
        obs = dict(self.valid_observation, repo_wedged_recovery=False)
        with self.assertRaisesRegex(RepoMeasurementError, "wedged queue recovery"):
            self._validate(obs)

    def test_aql_queue_capacity_below_threshold_rejected(self):
        for count in (1, 63):
            obs = dict(self.valid_observation, repo_aql_queue_capacity=count)
            with self.assertRaisesRegex(RepoMeasurementError, "valid AQL queue capacity >= 64"):
                self._validate(obs)

    def test_signal_pool_capacity_below_threshold_rejected(self):
        for count in (1, 63):
            obs = dict(self.valid_observation, repo_signal_pool_capacity=count)
            with self.assertRaisesRegex(RepoMeasurementError, "valid signal pool capacity >= 64"):
                self._validate(obs)

    def test_kernarg_allocated_bytes_below_4mb_rejected(self):
        for count in (1, 9600, 4 * 1024 * 1024 - 1):
            obs = dict(self.valid_observation, repo_kernarg_allocated_bytes=count)
            with self.assertRaisesRegex(RepoMeasurementError, "kernarg allocated bytes to exceed 4MB ring"):
                self._validate(obs)

    def test_kernarg_wrap_events_zero_rejected(self):
        obs = dict(self.valid_observation, repo_kernarg_wrap_events=0)
        with self.assertRaisesRegex(RepoMeasurementError, "expected a positive integer"):
            self._validate(obs)

    def test_completed_dispatches_below_threshold_rejected(self):
        for count in (1, 999):
            obs = dict(self.valid_observation, repo_completed_dispatches=count)
            with self.assertRaisesRegex(RepoMeasurementError, "at least 1000 completed dispatches"):
                self._validate(obs)

    def test_missing_wrap_events_rejected(self):
        obs = dict(self.valid_observation)
        del obs["repo_kernarg_wrap_events"]
        with self.assertRaisesRegex(RepoMeasurementError, "kernarg wrap events"):
            self._validate(obs)

    def test_ring_wrap_does_not_exceed_aql_queue_capacity_rejected(self):
        obs = dict(self.valid_observation, repo_ring_wrap_dispatches=500, repo_aql_queue_capacity=1024)
        with self.assertRaisesRegex(RepoMeasurementError, "must exceed AQL queue capacity"):
            self._validate(obs)

    def test_ring_wrap_does_not_exceed_signal_pool_capacity_rejected(self):
        obs = dict(self.valid_observation, repo_ring_wrap_dispatches=1200, repo_signal_pool_capacity=2048)
        with self.assertRaisesRegex(RepoMeasurementError, "must exceed signal pool capacity"):
            self._validate(obs)

    def test_decimal_dispatches_or_capacity_rejected(self):
        for field in ("repo_ring_wrap_dispatches", "repo_concurrent_dispatches",
                      "repo_kernarg_wrap_dispatches", "repo_completed_dispatches",
                      "repo_aql_queue_capacity", "repo_signal_pool_capacity",
                      "repo_kernarg_wrap_events"):
            val = 1200.5 if "dispatches" in field else 64.5
            obs = dict(self.valid_observation, **{field: val})
            with self.subTest(field=field), self.assertRaisesRegex(RepoMeasurementError, "expected an integer"):
                self._validate(obs)

    def test_zero_capacity_rejected(self):
        obs_aql = dict(self.valid_observation, repo_aql_queue_capacity=0)
        with self.assertRaisesRegex(RepoMeasurementError, "expected a positive integer"):
            self._validate(obs_aql)
        obs_sig = dict(self.valid_observation, repo_signal_pool_capacity=0)
        with self.assertRaisesRegex(RepoMeasurementError, "expected a positive integer"):
            self._validate(obs_sig)

    def _create_dual_run(self, *, dev_run_id="kfd-run-dev", rel_run_id="kfd-run-rel",
                         dev_preset="dev", rel_preset="release",
                         dev_meas_preset=None, rel_meas_preset=None,
                         dev_backend_path=None, rel_backend_path=None,
                         dev_head=None, rel_head=None,
                         dev_env=None, rel_env=None,
                         omit_dev=False, omit_rel=False):
        backend_dev = self.root / (dev_backend_path or "tmp/build/dev/adapters/ggml/libggml-metaflux.so")
        backend_dev.parent.mkdir(parents=True, exist_ok=True)
        backend_dev.write_text("backend binary dev")
        backend_rel = self.root / (rel_backend_path or "tmp/build/release/adapters/ggml/libggml-metaflux.so")
        backend_rel.parent.mkdir(parents=True, exist_ok=True)
        backend_rel.write_text("backend binary release")

        art_backend_dev = repo_artifact_record(self.root, backend_dev, "backend", "kfd-repair-backend-dev",
                                               check_id="kfd-driver-repair", run_id=dev_run_id)
        art_backend_rel = repo_artifact_record(self.root, backend_rel, "backend", "kfd-repair-backend-rel",
                                               check_id="kfd-driver-repair", run_id=rel_run_id)

        raw_dev_path = self.root / "measurements-dev.json"
        raw_dev_path.write_text(json.dumps({
            **self.binding, "repo_run_id": dev_run_id, "repo_preset": dev_preset,
            "repo_head_revision": dev_head or self.binding["repo_head_revision"],
            "repo_environment_digest": dev_env or self.binding["repo_environment_digest"],
            "repo_inputs": {"backend": "kfd-repair-backend-dev"},
            "repo_observations": {"kfd-driver-repair": self.valid_observation},
        }))
        art_raw_dev = repo_artifact_record(self.root, raw_dev_path, "raw-result", "kfd-repair-raw-dev",
                                           check_id="kfd-driver-repair", run_id=dev_run_id)

        raw_rel_path = self.root / "measurements-rel.json"
        raw_rel_path.write_text(json.dumps({
            **self.binding, "repo_run_id": rel_run_id, "repo_preset": rel_preset,
            "repo_head_revision": rel_head or self.binding["repo_head_revision"],
            "repo_environment_digest": rel_env or self.binding["repo_environment_digest"],
            "repo_inputs": {"backend": "kfd-repair-backend-rel"},
            "repo_observations": {"kfd-driver-repair": self.valid_observation},
        }))
        art_raw_rel = repo_artifact_record(self.root, raw_rel_path, "raw-result", "kfd-repair-raw-rel",
                                           check_id="kfd-driver-repair", run_id=rel_run_id)

        artifacts = []
        measurements = []
        if not omit_dev:
            artifacts.extend([art_backend_dev, art_raw_dev])
            measurements.append({
                **self.binding, "repo_run_id": dev_run_id,
                "repo_preset": dev_meas_preset if dev_meas_preset is not None else dev_preset,
                "repo_head_revision": dev_head or self.binding["repo_head_revision"],
                "repo_environment_digest": dev_env or self.binding["repo_environment_digest"],
                "repo_raw_artifact_id": "kfd-repair-raw-dev",
            })
        if not omit_rel:
            artifacts.extend([art_backend_rel, art_raw_rel])
            measurements.append({
                **self.binding, "repo_run_id": rel_run_id,
                "repo_preset": rel_meas_preset if rel_meas_preset is not None else rel_preset,
                "repo_head_revision": rel_head or self.binding["repo_head_revision"],
                "repo_environment_digest": rel_env or self.binding["repo_environment_digest"],
                "repo_raw_artifact_id": "kfd-repair-raw-rel",
            })
        return artifacts, measurements

    def test_dual_run_dev_and_release_coexistence(self):
        artifacts, measurements = self._create_dual_run()
        result = repo_validate_measurements(
            self.root, "kfd-driver-repair", artifacts, measurements,
            expected_head=self.binding["repo_head_revision"],
        )
        self.assertEqual(result.get("repo_kfd_status"), "passed")

    def test_missing_dev_preset_rejected(self):
        artifacts, measurements = self._create_dual_run(omit_dev=True)
        with self.assertRaisesRegex(RepoMeasurementError, "missing required presets"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
            )

    def test_missing_release_preset_rejected(self):
        artifacts, measurements = self._create_dual_run(omit_rel=True)
        with self.assertRaisesRegex(RepoMeasurementError, "missing required presets"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
            )

    def test_shared_run_id_across_presets_rejected(self):
        artifacts, measurements = self._create_dual_run(rel_run_id="kfd-run-dev")
        with self.assertRaisesRegex(RepoMeasurementError, "conflicting presets|duplicate run for preset|must use distinct run IDs"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
            )

    def test_cross_preset_artifact_path_rejected(self):
        artifacts, measurements = self._create_dual_run(
            rel_backend_path="tmp/build/dev/adapters/ggml/libggml-metaflux.so"
        )
        with self.assertRaisesRegex(RepoMeasurementError, "does not match preset"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
            )

    def test_tampered_preset_in_measurement_rejected(self):
        artifacts, measurements = self._create_dual_run(dev_meas_preset="release")
        with self.assertRaisesRegex(RepoMeasurementError, "measurement preset differs from raw result"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
            )

    def test_mismatched_head_revision_rejected(self):
        artifacts, measurements = self._create_dual_run(rel_head="invalid-head-sha")
        with self.assertRaisesRegex(RepoMeasurementError, "stale measurement binding: repo_head_revision"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
            )

    def test_mismatched_environment_digest_rejected(self):
        artifacts, measurements = self._create_dual_run(rel_env="invalid-env-digest")
        with self.assertRaisesRegex(RepoMeasurementError, "stale measurement binding: repo_environment_digest"):
            repo_validate_measurements(
                self.root, "kfd-driver-repair", artifacts, measurements,
                expected_head=self.binding["repo_head_revision"],
                expected_environment=self.binding["repo_environment_digest"],
            )


class RepoKfdSubmitOverheadMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "--allow-empty", "-qm", "fixture"], cwd=self.root, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        self.policy = {
            "repo_check_id": "kfd-submit-overhead",
            "repo_contract_version": 1,
            "repo_required_roles": ["benchmark"],
            "repo_required_tests": ["metaflux.kfd-submit-overhead.benchmark"],
            "repo_required_kinds": ["kfd-submit-overhead"],
            "repo_required_command": [
                "benchmark/amdgpu_rdna3_kfd_direct/metaflux_kfd_submit_overhead_benchmark",
                "--workload",
                "kfd_submit_overhead_1000",
            ],
            "repo_min_throughput_ratio": 0.99,
            "repo_min_paired_rounds": 20,
        }
        self.policy_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding = {
            "repo_check_id": "kfd-submit-overhead",
            "repo_run_id": "kfd-overhead-run-1",
            "repo_head_revision": head,
            "repo_environment_digest": "fixture-environment",
            "repo_policy_digest": repo_policy_digest(self.policy),
        }
        benchmark_file = self.root / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_kfd_submit_overhead_benchmark"
        benchmark_file.parent.mkdir(parents=True, exist_ok=True)
        benchmark_file.write_text("benchmark binary")
        self.benchmark_artifact = repo_artifact_record(self.root, benchmark_file, "benchmark", "kfd-submit-overhead-benchmark",
                                                      check_id="kfd-submit-overhead", run_id="kfd-overhead-run-1")

        self.artifacts = [self.benchmark_artifact]
        pairs = []
        base_latencies = [900.0 + (k % 200) for k in range(1000)]
        cand_latencies = [890.0 + (k % 200) for k in range(1000)]

        benchmark_cmd = ["benchmark/amdgpu_rdna3_kfd_direct/metaflux_kfd_submit_overhead_benchmark", "--workload", "kfd_submit_overhead_1000"]
        cmd_digest = repo_command_digest(benchmark_cmd)
        self.benchmark_cmd = benchmark_cmd
        self.cmd_digest = cmd_digest

        current_time = 1000000000

        for i in range(20):
            order = ["baseline", "candidate"] if i % 2 == 0 else ["candidate", "baseline"]

            for role in order:
                log_file = self.root / f"logs/sample_{i}_{role}.log"
                log_file.parent.mkdir(parents=True, exist_ok=True)
                sample_elapsed = 1000000 if role == "baseline" else (995000 if i % 2 == 0 else 1002000)
                sample_latencies = list(base_latencies if role == "baseline" else cand_latencies)
                exec_diag = {
                    "repo_exit_code": 0,
                    "repo_timeout": False,
                    "repo_gpu_reset": False,
                    "repo_has_error": False,
                    "repo_run_id": "kfd-overhead-run-1",
                    "repo_sample_id": f"sample-{i}-{role}",
                    "repo_command": benchmark_cmd,
                    "repo_command_digest": cmd_digest,
                    "repo_environment_digest": "fixture-environment",
                    "repo_backend_digest": "fixture-backend-digest",
                    "repo_client_digest": "fixture-client-digest",
                    "repo_kernel_digest": "fixture-kernel-digest",
                    "repo_queue_depth": 1024,
                    "repo_workload": "kfd_submit_overhead_1000",
                    "repo_completion_semantics": "signal_event",
                    "repo_started_ns": current_time,
                    "repo_ended_ns": current_time + sample_elapsed,
                    "repo_submit_elapsed_ns": float(sample_elapsed),
                    "repo_packets_submitted": 1000,
                    "repo_latencies_ns": sample_latencies,
                    "repo_hotpath_allocations": 0,
                    "repo_hotpath_registrations": 0,
                    "repo_hotpath_tensor_copy_bytes": 0,
                    "repo_hotpath_blocking_waits": 0,
                    "repo_hotpath_syscalls": 0,
                    "repo_hotpath_packets_written": 1000,
                    "repo_hotpath_publication_fences": 1000,
                    "repo_hotpath_kernarg_bytes_written": 65536,
                }
                current_time += sample_elapsed + 10000000
                log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(exec_diag)}\n")
                artifact = repo_artifact_record(self.root, log_file, "sample-log", f"kfd-overhead-sample-log-{i}-{role}",
                                                check_id="kfd-submit-overhead", run_id="kfd-overhead-run-1")
                self.artifacts.append(artifact)

            base_sample = {
                "repo_sample_id": f"sample-{i}-baseline",
                "repo_log_artifact_id": f"kfd-overhead-sample-log-{i}-baseline",
                "repo_packets_submitted": 1000,
                "repo_submit_elapsed_ns": 1000000.0,
                "repo_latencies_ns": list(base_latencies),
                "repo_p50_submit_ns": _percentile(base_latencies, 0.50),
                "repo_p95_submit_ns": _percentile(base_latencies, 0.95),
                "repo_p99_submit_ns": _percentile(base_latencies, 0.99),
                "repo_max_submit_ns": max(base_latencies),
                "repo_gpu_elapsed_ns": 1200000.0,
                "repo_hotpath_allocations": 0,
                "repo_hotpath_registrations": 0,
                "repo_hotpath_tensor_copy_bytes": 0,
                "repo_hotpath_blocking_waits": 0,
                "repo_hotpath_syscalls": 0,
                "repo_hotpath_packets_written": 1000,
                "repo_hotpath_publication_fences": 1000,
                "repo_hotpath_kernarg_bytes_written": 65536,
            }
            cand_sample = {
                "repo_sample_id": f"sample-{i}-candidate",
                "repo_log_artifact_id": f"kfd-overhead-sample-log-{i}-candidate",
                "repo_packets_submitted": 1000,
                "repo_submit_elapsed_ns": 995000.0 if i % 2 == 0 else 1002000.0,
                "repo_latencies_ns": list(cand_latencies),
                "repo_p50_submit_ns": _percentile(cand_latencies, 0.50),
                "repo_p95_submit_ns": _percentile(cand_latencies, 0.95),
                "repo_p99_submit_ns": _percentile(cand_latencies, 0.99),
                "repo_max_submit_ns": max(cand_latencies),
                "repo_gpu_elapsed_ns": 1190000.0,
                "repo_hotpath_allocations": 0,
                "repo_hotpath_registrations": 0,
                "repo_hotpath_tensor_copy_bytes": 0,
                "repo_hotpath_blocking_waits": 0,
                "repo_hotpath_syscalls": 0,
                "repo_hotpath_packets_written": 1000,
                "repo_hotpath_publication_fences": 1000,
                "repo_hotpath_kernarg_bytes_written": 65536,
            }

            pairs.append({
                "repo_round_id": i,
                "repo_execution_order": order,
                "repo_baseline_sample": base_sample,
                "repo_candidate_sample": cand_sample,
            })

        self.valid_observation = {
            "repo_status": "passed",
            "repo_hotpath_allocations": 0,
            "repo_hotpath_registrations": 0,
            "repo_hotpath_tensor_copy_bytes": 0,
            "repo_hotpath_blocking_waits": 0,
            "repo_hotpath_syscalls": 0,
            "repo_hotpath_packets_written": 20000,
            "repo_hotpath_kernarg_bytes_written": 1310720,
            "repo_hotpath_publication_fences": 20000,
            "repo_initialization_elapsed_ns": 5000000.0,
            "repo_device_completion_elapsed_ns": 24000000.0,
            "repo_teardown_elapsed_ns": 2000000.0,
            "repo_initialization_source": "timer:init_ns",
            "repo_device_completion_source": "timer:comp_ns",
            "repo_teardown_source": "timer:teardown_ns",
            "repo_lifecycle_sources": {
                "init": "timer:init_ns",
                "completion": "timer:comp_ns",
                "teardown": "timer:teardown_ns",
            },
            "repo_capacity_backpressure_events": 0,
            "repo_cold_registrations": 1,
            "repo_client_bridge_verified": True,
            "repo_daemon_caller_verified": True,
            "repo_native_direct_verified": True,
            "repo_producer_consumer_verified": True,
            "repo_warmup_round": {
                "repo_baseline_submit_elapsed_ns": 1200000.0,
                "repo_candidate_submit_elapsed_ns": 1180000.0,
            },
            "repo_pairs": pairs,
        }

    def _validate(self, obs, artifacts=None):
        measurements_doc = {
            **self.binding,
            "repo_inputs": {"benchmark": "kfd-submit-overhead-benchmark"},
            "repo_observations": {"kfd-submit-overhead": obs} if obs is not None else {},
        }
        raw_path = self.root / "measurements.json"
        raw_path.write_text(json.dumps(measurements_doc))
        raw_artifact = repo_artifact_record(self.root, raw_path, "raw-result", "kfd-overhead-raw-result",
                                            check_id="kfd-submit-overhead", run_id="kfd-overhead-run-1")
        all_artifacts = list(self.artifacts) if artifacts is None else list(artifacts)
        all_artifacts.append(raw_artifact)
        measurements = [{
            **self.binding,
            "repo_raw_artifact_id": "kfd-overhead-raw-result",
        }]
        return repo_validate_measurements(
            self.root, "kfd-submit-overhead", all_artifacts, measurements,
            expected_head=self.binding["repo_head_revision"],
            expected_environment=self.binding["repo_environment_digest"],
            expected_run=self.binding["repo_run_id"],
        )

    def test_valid_kfd_submit_overhead_passes(self):
        computed = self._validate(self.valid_observation)
        self.assertEqual(computed.get("repo_kfd_submit_overhead_status"), "passed")
        self.assertEqual(computed.get("repo_hotpath_allocations"), 0)
        self.assertEqual(computed.get("repo_hotpath_registrations"), 0)
        self.assertEqual(computed.get("repo_hotpath_tensor_copy_bytes"), 0)
        self.assertEqual(computed.get("repo_hotpath_blocking_waits"), 0)
        self.assertEqual(computed.get("repo_hotpath_syscalls"), 0)
        self.assertEqual(computed.get("repo_hotpath_packets_written"), 20000)
        self.assertEqual(computed.get("repo_hotpath_publication_fences"), 20000)
        self.assertEqual(computed.get("repo_hotpath_kernarg_bytes_written"), 1310720)
        self.assertGreaterEqual(computed.get("repo_throughput_ratio"), 0.99)
        self.assertGreaterEqual(computed.get("repo_bootstrap_p95_lower"), 0.99)

    def test_candidate_observation_elapsed_reduced_rejected(self):
        """Negative test 1: Raw log unchanged, candidate observation elapsed reduced 100x to inflate throughput."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_submit_elapsed_ns"] /= 100.0
        with self.assertRaisesRegex(RepoMeasurementError, "observation elapsed .* contradicts raw log"):
            self._validate(obs)

    def test_candidate_observation_latencies_forged_rejected(self):
        """Negative test 2: Raw log unchanged, forged candidate observation latency array."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_latencies_ns"][0] += 50.0
        with self.assertRaisesRegex(RepoMeasurementError, "observation latency at 0 .* contradicts raw log"):
            self._validate(obs)

    def test_command_or_command_digest_tampered_rejected(self):
        """Negative test 3: Single sample command digest tampered or different command used."""
        # 3a. Declared digest tampered (does not match recomputed from command)
        log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()
        tampered_diag_text = orig_text.replace(self.cmd_digest, "0" * 64)
        log_file.write_text(tampered_diag_text)
        bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts recomputed"):
            self._validate(self.valid_observation, artifacts=bad_artifacts)
        log_file.write_text(orig_text)

        # 3b. Different command used across samples (even if digest matches its own command)
        diff_cmd = ["benchmark/amdgpu_rdna3_kfd_direct/metaflux_kfd_submit_overhead_benchmark", "--workload", "different"]
        diff_digest = repo_command_digest(diff_cmd)
        log_id1 = self.valid_observation["repo_pairs"][1]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file1 = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id1)["repo_path"]
        orig_text1 = log_file1.read_text()
        diff_text = orig_text1.replace(self.cmd_digest, diff_digest).replace("kfd_submit_overhead_1000", "different")
        log_file1.write_text(diff_text)
        bad_artifacts1 = [a if a["repo_id"] != log_id1 else repo_artifact_record(
            self.root, log_file1, a["repo_role"], log_id1, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts policy repo_required_command"):
            self._validate(self.valid_observation, artifacts=bad_artifacts1)
        log_file1.write_text(orig_text1)

    def test_fake_benchmark_command_rejected(self):
        """Negative test: all logs changed to fake benchmark command not existing in workspace."""
        fake_cmd = ["benchmark/nonexistent/fake_benchmark", "--workload", "kfd_submit_overhead_1000"]
        fake_digest = repo_command_digest(fake_cmd)
        bad_artifacts = []
        for a in self.artifacts:
            if a["repo_role"] != "sample-log":
                bad_artifacts.append(a)
                continue
            log_file = self.root / a["repo_path"]
            orig_text = log_file.read_text()
            diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
            diag["repo_command"] = fake_cmd
            diag["repo_command_digest"] = fake_digest
            log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
            bad_artifacts.append(repo_artifact_record(
                self.root, log_file, a["repo_role"], a["repo_id"], check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
            ))
        old_cmd = self.policy["repo_required_command"]
        self.policy["repo_required_command"] = fake_cmd
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding["repo_policy_digest"] = repo_policy_digest(self.policy)
        try:
            with self.assertRaisesRegex(RepoMeasurementError, "benchmark command path not found in workspace"):
                self._validate(self.valid_observation, artifacts=bad_artifacts)
        finally:
            self.policy["repo_required_command"] = old_cmd
            self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
            self.binding["repo_policy_digest"] = repo_policy_digest(self.policy)
            for a in self.artifacts:
                if a["repo_role"] != "sample-log":
                    continue
                log_file = self.root / a["repo_path"]
                orig_text = log_file.read_text()
                diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
                diag["repo_command"] = old_cmd
                diag["repo_command_digest"] = self.cmd_digest
                log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")

    def test_missing_repo_command_rejected(self):
        """Negative test 4: Raw log missing actual repo_command."""
        log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        del diag["repo_command"]
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "lacks actual repo_command"):
            self._validate(self.valid_observation, artifacts=bad_artifacts)
        log_file.write_text(orig_text)

    def test_raw_log_elapsed_mismatch_with_observation_rejected(self):
        """Negative test 5: Raw log submit elapsed ns contradicts observation elapsed or duration."""
        # 5a. Raw log submit elapsed contradicts started/ended duration (with repo_elapsed_ns bypass attempt)
        log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag["repo_submit_elapsed_ns"] = 500000.0  # contradicts duration (995000.0)
        diag["repo_elapsed_ns"] = 500000.0  # bypass attempt
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "submit elapsed ns contradicts started/ended duration"):
            self._validate(self.valid_observation, artifacts=bad_artifacts)
        log_file.write_text(orig_text)

        # 5b. Raw log elapsed internally consistent, but observation elapsed differs
        diag2 = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag2["repo_ended_ns"] = diag2["repo_started_ns"] + 500000
        diag2["repo_submit_elapsed_ns"] = 500000.0
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag2)}\n")
        bad_artifacts2 = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "observation elapsed .* contradicts raw log"):
            self._validate(self.valid_observation, artifacts=bad_artifacts2)
        log_file.write_text(orig_text)

    def test_raw_log_latency_count_mismatches_packets_rejected(self):
        """Negative test 6: Raw log latency count differs from packets submitted."""
        log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag["repo_latencies_ns"] = diag["repo_latencies_ns"][:999]  # 999 instead of 1000
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "latency count .* differs from packets"):
            self._validate(self.valid_observation, artifacts=bad_artifacts)
        log_file.write_text(orig_text)

    def test_raw_log_quantiles_mismatch_observation_declared_rejected(self):
        """Negative test 7: Raw log recomputed quantiles contradict observation declared quantiles."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_p50_submit_ns"] += 1.0
        with self.assertRaisesRegex(RepoMeasurementError, "declared p50 .* contradicts recomputed"):
            self._validate(obs)

        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_p95_submit_ns"] += 1.0
        with self.assertRaisesRegex(RepoMeasurementError, "declared p95 .* contradicts recomputed"):
            self._validate(obs)

    def test_sample_id_run_id_artifact_digest_mismatch_rejected(self):
        """Negative test 8: Raw log sample ID, run ID, or artifact digest mismatch/tampered."""
        log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()

        # 8a. Sample ID mismatch
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag["repo_sample_id"] = "tampered-sample-id"
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts1 = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "execution sample ID .* mismatch with observation"):
            self._validate(self.valid_observation, artifacts=bad_artifacts1)
        log_file.write_text(orig_text)

        # 8b. Run ID mismatch
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag["repo_run_id"] = "different-run-id"
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts2 = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "execution run ID .* mismatch with binding"):
            self._validate(self.valid_observation, artifacts=bad_artifacts2)
        log_file.write_text(orig_text)

        # 8c. Artifact digest mismatch (file modified on disk without updating artifact record)
        log_file.write_text(orig_text + "appended tampered bytes\n")
        with self.assertRaisesRegex(RepoMeasurementError, "artifact digest mismatch"):
            self._validate(self.valid_observation)
        log_file.write_text(orig_text)

    def test_candidate_elapsed_inflated_rejected(self):
        """Candidate elapsed multiplied by 100 while reported throughput is untouched."""
        obs = copy.deepcopy(self.valid_observation)
        bad_artifacts = list(self.artifacts)
        t = 1000000000
        for pair in obs["repo_pairs"]:
            pair["repo_candidate_sample"]["repo_submit_elapsed_ns"] *= 100
            pair["repo_candidate_sample"]["repo_submit_throughput"] = 2000000.0  # fabricated throughput ignored
            for role in pair["repo_execution_order"]:
                sample = pair[f"repo_{role}_sample"]
                log_id = sample["repo_log_artifact_id"]
                log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
                orig_text = log_file.read_text()
                diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
                elapsed = int(sample["repo_submit_elapsed_ns"])
                diag["repo_started_ns"] = t
                diag["repo_ended_ns"] = t + elapsed
                diag["repo_submit_elapsed_ns"] = sample["repo_submit_elapsed_ns"]
                t += elapsed + 10000
                log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
                bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
                    self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
                ) for a in bad_artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "below policy minimum"):
            self._validate(obs, artifacts=bad_artifacts)

    def test_candidate_baseline_packet_mismatch_rejected(self):
        """Candidate 1 packet vs baseline 1000 packets."""
        obs = copy.deepcopy(self.valid_observation)
        cand = obs["repo_pairs"][0]["repo_candidate_sample"]
        cand["repo_packets_submitted"] = 1
        cand["repo_latencies_ns"] = [1000.0]
        cand["repo_hotpath_packets_written"] = 1
        cand["repo_p50_submit_ns"] = 1000.0
        cand["repo_p95_submit_ns"] = 1000.0
        cand["repo_p99_submit_ns"] = 1000.0
        cand["repo_max_submit_ns"] = 1000.0
        log_id = cand["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag["repo_packets_submitted"] = 1
        diag["repo_latencies_ns"] = [1000.0]
        diag["repo_hotpath_packets_written"] = 1
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "differs from baseline"):
            self._validate(obs, artifacts=bad_artifacts)
        log_file.write_text(orig_text)

    def test_p50_exceeds_max_rejected(self):
        """Declared p50 > max."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_p50_submit_ns"] = 2000.0
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_max_submit_ns"] = 1000.0
        with self.assertRaisesRegex(RepoMeasurementError, "declared p50 exceeds max"):
            self._validate(obs)

    def test_missing_or_empty_latencies_rejected(self):
        """Missing or empty repo_latencies_ns in raw log or observation."""
        log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
        orig_text = log_file.read_text()
        diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
        diag["repo_latencies_ns"] = []
        log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
        bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
            self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
        ) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "missing or empty repo_latencies_ns"):
            self._validate(self.valid_observation, artifacts=bad_artifacts)
        log_file.write_text(orig_text)

        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_latencies_ns"] = []
        with self.assertRaisesRegex(RepoMeasurementError, "observation latencies count .* contradicts raw log"):
            self._validate(obs)

    def test_duplicate_sample_id_rejected(self):
        """Duplicate sample ID."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][1]["repo_candidate_sample"]["repo_sample_id"] = obs["repo_pairs"][0]["repo_candidate_sample"]["repo_sample_id"]
        with self.assertRaisesRegex(RepoMeasurementError, "duplicate sample ID"):
            self._validate(obs)

    def test_reused_log_artifact_id_rejected(self):
        """Baseline and candidate sharing same log artifact ID."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"] = obs["repo_pairs"][0]["repo_baseline_sample"]["repo_log_artifact_id"]
        with self.assertRaisesRegex(RepoMeasurementError, "duplicate or reused log artifact ID"):
            self._validate(obs)

    def test_inconsistent_environment_and_metadata_rejected(self):
        """Workload, kernel, queue depth, completion semantics, environment mismatch."""
        obs = copy.deepcopy(self.valid_observation)
        log_id = obs["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_rec = next(a for a in self.artifacts if a["repo_id"] == log_id)
        log_file = self.root / log_rec["repo_path"]
        orig_text = log_file.read_text()

        # 1. Environment digest mismatch
        log_file.write_text(orig_text.replace("fixture-environment", "altered-environment"))
        bad_artifacts1 = [a if a["repo_id"] != log_id else repo_artifact_record(self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "environment digest mismatch"):
            self._validate(obs, artifacts=bad_artifacts1)
        log_file.write_text(orig_text)

        # 2. Kernel digest mismatch across logs
        log_id1 = obs["repo_pairs"][1]["repo_candidate_sample"]["repo_log_artifact_id"]
        log_file1 = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id1)["repo_path"]
        orig_text1 = log_file1.read_text()
        log_file1.write_text(orig_text1.replace("fixture-kernel-digest", "altered-kernel-digest"))
        bad_artifacts2 = [a if a["repo_id"] != log_id1 else repo_artifact_record(self.root, log_file1, a["repo_role"], log_id1, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "inconsistent repo_kernel_digest"):
            self._validate(obs, artifacts=bad_artifacts2)
        log_file1.write_text(orig_text1)

        # 3. Queue depth mismatch across logs
        log_file1.write_text(orig_text1.replace('"repo_queue_depth": 1024', '"repo_queue_depth": 512'))
        bad_artifacts3 = [a if a["repo_id"] != log_id1 else repo_artifact_record(self.root, log_file1, a["repo_role"], log_id1, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "inconsistent queue depth"):
            self._validate(obs, artifacts=bad_artifacts3)
        log_file1.write_text(orig_text1)

        # 4. Workload mismatch across logs
        log_file1.write_text(orig_text1.replace('"repo_workload": "kfd_submit_overhead_1000"', '"repo_workload": "altered_workload"'))
        bad_artifacts4 = [a if a["repo_id"] != log_id1 else repo_artifact_record(self.root, log_file1, a["repo_role"], log_id1, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "inconsistent workload"):
            self._validate(obs, artifacts=bad_artifacts4)
        log_file1.write_text(orig_text1)

        # 5. Completion semantics mismatch across logs
        log_file1.write_text(orig_text1.replace("signal_event", "polling"))
        bad_artifacts5 = [a if a["repo_id"] != log_id1 else repo_artifact_record(self.root, log_file1, a["repo_role"], log_id1, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]) for a in self.artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "inconsistent completion semantics"):
            self._validate(obs, artifacts=bad_artifacts5)
        log_file1.write_text(orig_text1)

    def test_top_level_zero_counters_inconsistent_rejected(self):
        """Top-level and sample-level zero counters must be 0 and consistent with raw logs."""
        for field in ("repo_hotpath_allocations", "repo_hotpath_registrations",
                      "repo_hotpath_tensor_copy_bytes", "repo_hotpath_blocking_waits",
                      "repo_hotpath_syscalls"):
            obs = dict(self.valid_observation, **{field: 1})
            with self.subTest(top_level=field), self.assertRaisesRegex(RepoMeasurementError, "must be 0"):
                self._validate(obs)

            # Observation has 1, raw log has 0 -> observation contradicts raw log
            obs_sample = copy.deepcopy(self.valid_observation)
            obs_sample["repo_pairs"][0]["repo_candidate_sample"][field] = 1
            with self.subTest(sample_level_contradiction=field), self.assertRaisesRegex(RepoMeasurementError, "contradicts raw log"):
                self._validate(obs_sample)

            # Raw log has 1, observation has 1 -> raw log must be 0
            log_id = self.valid_observation["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"]
            log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
            orig_text = log_file.read_text()
            diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
            diag[field] = 1
            log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
            bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
                self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
            ) for a in self.artifacts]
            with self.subTest(raw_log_non_zero=field), self.assertRaisesRegex(RepoMeasurementError, "must be 0"):
                self._validate(obs_sample, artifacts=bad_artifacts)
            log_file.write_text(orig_text)

    def test_hotpath_sums_inconsistent_with_top_level_rejected(self):
        """Candidate sum of packets, fences, kernarg inconsistent with top level."""
        obs = dict(self.valid_observation, repo_hotpath_packets_written=25000)
        with self.assertRaisesRegex(RepoMeasurementError, "sum of candidate packets .* differs from top-level"):
            self._validate(obs)
        obs = dict(self.valid_observation, repo_hotpath_publication_fences=25000)
        with self.assertRaisesRegex(RepoMeasurementError, "sum of candidate publication fences .* differs from top-level"):
            self._validate(obs)
        obs = dict(self.valid_observation, repo_hotpath_kernarg_bytes_written=2000000)
        with self.assertRaisesRegex(RepoMeasurementError, "sum of candidate kernarg bytes .* differs from top-level"):
            self._validate(obs)

    def test_candidate_fence_observation_and_raw_log_contradiction_rejected(self):
        """Negative test: candidate fence=1 per round, top=20, but raw log=1000."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_hotpath_publication_fences"] = 20
        for pair in obs["repo_pairs"]:
            pair["repo_candidate_sample"]["repo_hotpath_publication_fences"] = 1
        # Case 1: observation has 1 per round, raw log has 1000 -> observation contradicts raw log
        with self.assertRaisesRegex(RepoMeasurementError, "observation publication fences .* contradicts raw log"):
            self._validate(obs)

        # Case 2: observation matches raw log (1000 per round), but top-level sum is 20 -> sum differs from top-level
        obs2 = copy.deepcopy(self.valid_observation)
        obs2["repo_hotpath_publication_fences"] = 20
        with self.assertRaisesRegex(RepoMeasurementError, "sum of candidate publication fences .* differs from top-level"):
            self._validate(obs2)

    def test_kernarg_contradiction_with_raw_log_or_top_level_rejected(self):
        """Negative test: kernarg bytes contradicts raw log or top level."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_hotpath_kernarg_bytes_written"] = 1000
        with self.assertRaisesRegex(RepoMeasurementError, "observation kernarg bytes .* contradicts raw log"):
            self._validate(obs)

        obs2 = dict(self.valid_observation, repo_hotpath_kernarg_bytes_written=2000000)
        with self.assertRaisesRegex(RepoMeasurementError, "sum of candidate kernarg bytes .* differs from top-level"):
            self._validate(obs2)

    def test_missing_raw_log_artifact_rejected(self):
        """Summary without raw log artifact."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_log_artifact_id"] = "non-existent-log-artifact"
        with self.assertRaisesRegex(RepoMeasurementError, "not found in artifacts"):
            self._validate(obs)

    def test_non_finite_latency_elapsed_packets_rejected(self):
        """Non-finite latency, elapsed, or packets."""
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_latencies_ns"][0] = float("nan")
        with self.assertRaisesRegex(RepoMeasurementError, "expected a finite number"):
            self._validate(obs)
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_latencies_ns"][0] = float("inf")
        with self.assertRaisesRegex(RepoMeasurementError, "expected a finite number"):
            self._validate(obs)
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_submit_elapsed_ns"] = float("nan")
        with self.assertRaisesRegex(RepoMeasurementError, "expected a finite number"):
            self._validate(obs)
        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_packets_submitted"] = 0.5
        with self.assertRaisesRegex(RepoMeasurementError, "expected an integer"):
            self._validate(obs)

    def test_paired_rounds_lifecycle_and_workload_acceptance(self):
        """20 rounds alternating, bootstrap interval, non-zero workload verification."""
        computed = self._validate(self.valid_observation)
        self.assertEqual(computed.get("repo_kfd_submit_overhead_status"), "passed")
        self.assertGreaterEqual(computed.get("repo_throughput_ratio"), 0.99)
        self.assertGreaterEqual(computed.get("repo_bootstrap_p95_lower"), 0.99)

        obs = dict(self.valid_observation, repo_pairs=self.valid_observation["repo_pairs"][:19])
        with self.assertRaisesRegex(RepoMeasurementError, "requires at least 20 complete paired rounds"):
            self._validate(obs)

        broken_pairs = copy.deepcopy(self.valid_observation["repo_pairs"])
        broken_pairs[1]["repo_execution_order"] = ["baseline", "candidate"]
        obs = dict(self.valid_observation, repo_pairs=broken_pairs)
        with self.assertRaisesRegex(RepoMeasurementError, "order must alternate"):
            self._validate(obs)

        obs = copy.deepcopy(self.valid_observation)
        obs["repo_pairs"][0]["repo_candidate_sample"]["repo_packets_submitted"] = 0
        with self.assertRaisesRegex(RepoMeasurementError, "expected a positive integer"):
            self._validate(obs)

        low_obs = copy.deepcopy(self.valid_observation)
        bad_artifacts = list(self.artifacts)
        for pair in low_obs["repo_pairs"]:
            pair["repo_candidate_sample"]["repo_submit_elapsed_ns"] = pair["repo_baseline_sample"]["repo_submit_elapsed_ns"] * 1.15
            log_id = pair["repo_candidate_sample"]["repo_log_artifact_id"]
            log_file = self.root / next(a for a in self.artifacts if a["repo_id"] == log_id)["repo_path"]
            orig_text = log_file.read_text()
            diag = json.loads(orig_text.split("MF_REPO_EXECUTION ")[1].strip())
            diag["repo_ended_ns"] = diag["repo_started_ns"] + int(pair["repo_candidate_sample"]["repo_submit_elapsed_ns"])
            diag["repo_submit_elapsed_ns"] = pair["repo_candidate_sample"]["repo_submit_elapsed_ns"]
            log_file.write_text(f"benchmark execution\nMF_REPO_EXECUTION {json.dumps(diag)}\n")
            bad_artifacts = [a if a["repo_id"] != log_id else repo_artifact_record(
                self.root, log_file, a["repo_role"], log_id, check_id="kfd-submit-overhead", run_id=a["repo_run_id"]
            ) for a in bad_artifacts]
        with self.assertRaisesRegex(RepoMeasurementError, "below policy minimum"):
            self._validate(low_obs, artifacts=bad_artifacts)

    def test_missing_observation_rejected(self):
        with self.assertRaisesRegex(RepoMeasurementError, "required observation kinds missing"):
            self._validate(None)

    def test_empty_observation_rejected(self):
        with self.assertRaisesRegex(RepoMeasurementError, "non-empty object"):
            self._validate({})

    def test_failed_status_rejected(self):
        obs = dict(self.valid_observation, repo_status="failed")
        with self.assertRaisesRegex(RepoMeasurementError, "observation failed"):
            self._validate(obs)

    def test_lifecycle_cost_source_missing_rejected(self):
        for cost in ("repo_initialization_source", "repo_device_completion_source", "repo_teardown_source"):
            obs = dict(self.valid_observation)
            obs.pop(cost)
            obs["repo_lifecycle_sources"] = {}
            with self.subTest(cost=cost), self.assertRaisesRegex(RepoMeasurementError, "cost measurement source must be declared"):
                self._validate(obs)

    def test_unverified_routes_rejected(self):
        for route in ("repo_client_bridge_verified", "repo_daemon_caller_verified",
                      "repo_native_direct_verified", "repo_producer_consumer_verified"):
            obs = dict(self.valid_observation, **{route: False})
            with self.subTest(route=route), self.assertRaisesRegex(RepoMeasurementError, "must be verified"):
                self._validate(obs)


class RepoPerformanceContractsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "--allow-empty", "-qm", "fixture"], cwd=self.root, check=True)
        self.head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        source = Path(__file__).resolve().parents[3]
        self.policy = next(p for p in json.loads((source / "agent/repo_project/repo-risk-profiles.json").read_text())["repo_acceptance_policies"]
                           if p["repo_check_id"] == "compute-throughput")
        self.policy_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding = {"repo_check_id": "compute-throughput", "repo_run_id": "contract-run",
                        "repo_head_revision": self.head, "repo_environment_digest": "contract-env",
                        "repo_policy_digest": repo_policy_digest(self.policy)}
        self.artifacts = []

    def artifact(self, path, role, identity):
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != identity]
        self.artifacts.append(repo_artifact_record(self.root, path, role, identity,
                                                   check_id="compute-throughput", run_id="contract-run"))
        return identity

    def test_compute_throughput_policy_exists_and_valid(self):
        source = Path(__file__).resolve().parents[3]
        policy = next(p for p in json.loads((source / "agent/repo_project/repo-risk-profiles.json").read_text())["repo_acceptance_policies"]
                      if p["repo_check_id"] == "compute-throughput")
        self.assertEqual(policy["repo_contract_version"], 2)
        self.assertTrue(policy["repo_require_contention"])
        self.assertEqual(policy["repo_min_throughput_ratio"], 0.99)
        self.assertEqual(policy["repo_max_selection_gap"], 0.01)
        self.assertEqual(policy["repo_search_samples"], 10)
        self.assertEqual(policy["repo_confirmation_samples"], 20)
        self.assertEqual(policy["repo_min_performance_pairs"], 20)
        self.assertEqual(policy["repo_min_quality_tokens"], 8192)
        self.assertEqual(policy["repo_max_quality_ratio"], 1.01)
        self.assertIn("benchmark", policy["repo_required_roles"])
        self.assertIn("backend", policy["repo_required_roles"])
        self.assertIn("kernel-throughput", policy["repo_required_kinds"])
        self.assertIn("configuration-selection", policy["repo_required_kinds"])

    def test_threshold_0991_accepted_0989_rejected(self):
        from agent.repo_engine.repo_measurements import _accept_ratio
        valid_interval = {"repo_lower": 0.991, "repo_upper": 0.998}
        _accept_ratio(0.991, valid_interval, 0.99, "throughput threshold test")

        with self.assertRaisesRegex(RepoMeasurementError, "is below policy minimum 0.99"):
            low_interval = {"repo_lower": 0.989, "repo_upper": 0.995}
            _accept_ratio(0.989, low_interval, 0.99, "throughput threshold test")

    def test_confidence_interval_crossing_099_rejected(self):
        from agent.repo_engine.repo_measurements import _accept_ratio
        crossing_interval = {"repo_lower": 0.988, "repo_upper": 1.002}
        with self.assertRaisesRegex(RepoMeasurementError, "crosses policy minimum 0.99"):
            _accept_ratio(0.995, crossing_interval, 0.99, "bootstrap crossing test")

    def test_cache_attribution_without_counters_rejected(self):
        from agent.repo_engine.repo_measurements import _validate_compute_throughput
        records = {}
        paths = {}
        kinds = {
            "kernel-throughput": {
                "repo_cache_attribution": "l2-hit",
                "repo_phases": {"prefill": {"repo_tokens": 512, "repo_phase_latency_ns": 1000000}},
            }
        }
        with self.assertRaisesRegex(RepoMeasurementError, "cache attribution claimed without hardware counter artifacts"):
            _validate_compute_throughput(kinds, self.policy, records, paths, self.binding)

        kinds_exclusive = {
            "kernel-throughput": {
                "repo_exclusive_cache": True,
                "repo_phases": {"prefill": {"repo_tokens": 512, "repo_phase_latency_ns": 1000000}},
            }
        }
        with self.assertRaisesRegex(RepoMeasurementError, "cache attribution claimed without hardware counter artifacts"):
            _validate_compute_throughput(kinds_exclusive, self.policy, records, paths, self.binding)

    def test_contention_omission_rejected(self):
        from agent.repo_engine.repo_measurements import _validate_compute_throughput
        records = {}
        paths = {}
        kinds_omitted = {
            "kernel-throughput": {
                "repo_contention_omitted": True,
                "repo_phases": {"prefill": {"repo_tokens": 512, "repo_phase_latency_ns": 1000000}},
            }
        }
        with self.assertRaisesRegex(RepoMeasurementError, "CPU/GPU contention observation is omitted"):
            _validate_compute_throughput(kinds_omitted, self.policy, records, paths, self.binding)

        kinds_missing = {
            "kernel-throughput": {
                "repo_cpu_assistance": True,
                "repo_phases": {"prefill": {"repo_tokens": 512, "repo_phase_latency_ns": 1000000}},
            }
        }
        with self.assertRaisesRegex(RepoMeasurementError, "CPU/GPU contention observation is omitted"):
            _validate_compute_throughput(kinds_missing, self.policy, records, paths, self.binding)

    def test_fixed_pass_and_nan_rejected(self):
        from agent.repo_engine.repo_measurements import _validate_compute_throughput
        records = {}
        paths = {}
        kinds_fixed = {
            "kernel-throughput": {
                "repo_status": "passed",
            }
        }
        with self.assertRaisesRegex(RepoMeasurementError, "fixed PASS assertion is not measurement evidence"):
            _validate_compute_throughput(kinds_fixed, self.policy, records, paths, self.binding)

        kinds_nan = {
            "kernel-throughput": {
                "repo_phases": {"prefill": {"repo_tokens": 512, "repo_phase_latency_ns": float("nan")}},
            }
        }
        with self.assertRaisesRegex(RepoMeasurementError, "expected a finite number"):
            _validate_compute_throughput(kinds_nan, self.policy, records, paths, self.binding)

    def test_stale_evidence_rejected(self):
        from agent.repo_engine.repo_measurements import _validate_single_run
        raw_path = self.root / "raw.json"
        raw_doc = {
            **self.binding,
            "repo_inputs": {},
            "repo_observations": {},
        }
        raw_path.write_text(json.dumps(raw_doc))
        raw_id = self.artifact(raw_path, "raw-result", "raw-id")
        records = {r["repo_id"]: r for r in self.artifacts}
        paths = {raw_id: raw_path}

        stale_meas = {**self.binding, "repo_raw_artifact_id": raw_id, "repo_run_id": "old-run"}
        with self.assertRaisesRegex(RepoMeasurementError, "raw measurement binding differs: repo_run_id"):
            _validate_single_run(self.root, "compute-throughput", self.policy, "contract-run",
                                 [stale_meas], records, paths, self.head, "contract-env", self.root)

        stale_meas = {**self.binding, "repo_raw_artifact_id": raw_id}
        with self.assertRaisesRegex(RepoMeasurementError, "stale measurement binding: repo_head_revision"):
            _validate_single_run(self.root, "compute-throughput", self.policy, "contract-run",
                                 [stale_meas], records, paths, "different-head", "contract-env", self.root)

        with self.assertRaisesRegex(RepoMeasurementError, "stale measurement binding: repo_environment_digest"):
            _validate_single_run(self.root, "compute-throughput", self.policy, "contract-run",
                                 [stale_meas], records, paths, self.head, "different-env", self.root)

    def test_wrong_backend_rejected(self):
        from agent.repo_engine.repo_measurements import _validate_single_run
        raw_path = self.root / "raw.json"
        raw_doc = {
            **self.binding,
            "repo_inputs": {role: role for role in self.policy["repo_required_roles"]},
            "repo_observations": {},
        }
        raw_path.write_text(json.dumps(raw_doc))
        raw_id = self.artifact(raw_path, "raw-result", "raw-id")
        measurement = {**self.binding, "repo_raw_artifact_id": raw_id}
        records = {r["repo_id"]: r for r in self.artifacts}
        paths = {raw_id: raw_path}
        with self.assertRaisesRegex(RepoMeasurementError, "required input artifact missing: backend"):
            _validate_single_run(self.root, "compute-throughput", self.policy, "contract-run",
                                 [measurement], records, paths, self.head, "contract-env", self.root)

    def test_dependency_and_readiness_rules(self):
        from agent.repo_engine.repo_plan import load_repo_plan, repo_plan_view
        plan = load_repo_plan(Path(__file__).resolve().parents[3])
        view = repo_plan_view(plan)
        tasks = {t["repo_id"]: t for t in view["repo_tasks"]}

        # Final qualification stays unclaimable until compute-parent integration passes
        qualification = tasks["task-serving-qualification"]
        self.assertFalse(qualification["repo_claimable"])
        self.assertIn("task-compute-maximize", qualification["repo_depends_on"])
        if qualification.get("repo_retained"):
            self.assertEqual(qualification["repo_waiting_on"], [])
            self.assertNotIn(qualification["repo_id"], view["repo_ready_tasks"])
        else:
            self.assertIn("task-compute-maximize", qualification["repo_waiting_on"])

        # Default adapter workers stay eligible without invented mandatory capability tags
        for t in plan["repo_tasks"]:
            if t["repo_id"] in {"task-performance-contracts", "task-bandwidth-maximize", "task-compute-kernels"}:
                self.assertEqual(t.get("repo_required_capabilities", []), [], f"{t['repo_id']} has invented capability tags")

        # Ready tasks in repo_plan_view must be sorted by priority descending
        ready_tasks = view["repo_ready_tasks"]
        priorities = [tasks[tid]["repo_priority"] for tid in ready_tasks]
        self.assertEqual(priorities, sorted(priorities, reverse=True))


class RepoComputeThroughputAcceptanceTests(unittest.TestCase):
    """Complete compute-throughput acceptance runs through the shared public entry."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "--allow-empty", "-qm", "fixture"], cwd=self.root, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        source = Path(__file__).resolve().parents[3]
        profiles = json.loads((source / "agent/repo_project/repo-risk-profiles.json").read_text())
        self.serving_policy = copy.deepcopy(next(p for p in profiles["repo_acceptance_policies"]
                                                 if p["repo_check_id"] == "serving-baseline"))
        self.serving_policy["repo_required_kinds"] = ["quality", "performance"]
        self.policy = copy.deepcopy(next(p for p in profiles["repo_acceptance_policies"]
                                         if p["repo_check_id"] == "compute-throughput"))
        self.policy_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.serving_policy, self.policy]}))
        self.binding = {"repo_check_id": "serving-baseline", "repo_run_id": "fixture-run",
                        "repo_head_revision": head, "repo_environment_digest": "fixture-environment",
                        "repo_policy_digest": repo_policy_digest(self.serving_policy)}
        self.artifacts = []
        self.counter = 0
        self.inputs = {}
        for role in ("backend", "client", "model", "corpus", "tokens"):
            path = self.root / "tmp" / role
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(" ".join(str(i) for i in range(17 * 512)) if role == "tokens" else "fixture " + role)
            self.inputs[role] = self.artifact(path, role, role)
        library = self.root / "tmp/libllama.so"
        library.write_text("fixture client library")
        self.artifact(library, "client-library", "libllama")
        self.capsule = self.root / "agent/agent_tmp/serving-baseline/fixture-run"
        self.capsule.mkdir(parents=True)
        backend_file = self.capsule / "libggml-metaflux.so"
        backend_file.write_text("fixture backend")
        self.artifact(backend_file, "baseline-backend", "baseline-backend")
        identity = {"repo_" + role + "_digest": self.record(role)["repo_digest"] for role in ("client", "corpus", "tokens")}
        identity["repo_model_digests"] = [self.record("model")["repo_digest"]]
        self.manifest = {"repo_format": 2, "repo_weights_mode": "w4", "repo_source_head": head,
                         "repo_directory": str(self.capsule.relative_to(self.root)), "repo_input_identity": identity,
                         "repo_backend_digest": self.record("baseline-backend")["repo_digest"],
                         "repo_client_files": {"client": self.record("client")["repo_digest"],
                                               "libllama.so": self.record("libllama")["repo_digest"]},
                         "repo_workload": ["<client>", "-m", "<model>", "-n", "256", "--ignore-eos"]}
        self.manifest_path = self.capsule / "repo-baseline.json"
        token_ids = list(range(17 * 512))
        tokens = [token_ids[start + i + 1] for start in range(0, len(token_ids) - 511, 512) for i in range(511)]
        for name in ("reference", "candidate"):
            path = self.root / (name + ".json")
            path.write_text(json.dumps({"repo_nll": [3.0] * len(tokens), "repo_predicted_tokens": tokens}))
            self.artifact(path, "quality-" + name, name)
        self.manifest["repo_reference_digest"] = self.record("reference")["repo_digest"]
        self.manifest_path.write_text(json.dumps(self.manifest))
        (self.capsule.parent / "repo-baseline.json").write_text(json.dumps(self.manifest))
        self.artifact(self.manifest_path, "baseline-manifest", "baseline-manifest")
        self.perf = {"repo_pairs": [], "repo_warmup_logs": [], "repo_baseline_backend": "baseline-backend",
                     "repo_baseline_manifest": "baseline-manifest", "repo_baseline_acceptance": "baseline-acceptance",
                     "repo_argv": ["fixture-llama", "-m", "fixture-model", "-n", "256", "--ignore-eos"],
                     "repo_model_artifacts": ["model"]}
        for round_id in range(-1, self.policy["repo_min_performance_pairs"]):
            order = ["baseline", "candidate"] if round_id == -1 or round_id % 2 == 0 else ["candidate", "baseline"]
            pair = {"repo_round_id": round_id, "repo_execution_order": order}
            for position, role in enumerate(order):
                ident = role + "-" + str(round_id)
                execution = {**self.binding, "repo_command": self.perf["repo_argv"], "repo_exit_code": 0,
                             "repo_timeout": False, "repo_gpu_reset": False, "repo_elapsed_ns": 10000000000,
                             "repo_weights_mode": "w4", "repo_backend_digest": self.record("backend")["repo_digest"],
                             "repo_gpu_health": _health(), "repo_round_id": str(round_id), "repo_order": str(position)}
                path = self.root / (ident + ".log")
                path.write_text("Generation: 999.9\nMF_REPO_TIMING " + json.dumps({"repo_generated_tokens": 256, "repo_decode_elapsed_ms": 25600.0})
                                + "\nMF_REPO_EXECUTION " + json.dumps(execution) + "\n")
                self.artifact(path, "performance-log", ident)
                if round_id == -1:
                    self.perf["repo_warmup_logs"].append(ident)
                else:
                    pair["repo_" + role + "_log"] = ident
            if round_id >= 0:
                self.perf["repo_pairs"].append(pair)
        self.raw = {**self.binding, "repo_inputs": self.inputs, "repo_observations": {
            "quality": {"repo_reference_artifact": "reference", "repo_candidate_artifact": "candidate"},
            "performance": self.perf}}
        self.raw_path = self.root / "raw.json"
        self.measurement = {**self.binding, "repo_raw_artifact_id": "raw"}
        # Accept the serving baseline once; the compute contract then inherits
        # exactly this fixed client/model/token evidence.
        self._validate()
        repo_accept_serving_baseline(self.root, self.artifacts, [self.measurement], "fixture-run")
        self.artifact(self.capsule / "repo-baseline-acceptance.json", "baseline-acceptance", "baseline-acceptance")
        self._flip_to_compute()

    def record(self, identity):
        return next(r for r in self.artifacts if r["repo_id"] == identity)

    def artifact(self, path, role, identity):
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != identity]
        self.artifacts.append(repo_artifact_record(self.root, path, role, identity,
                                                   check_id=self.binding["repo_check_id"], run_id="fixture-run"))
        return identity

    def change_log(self, identity, **diagnostics):
        record = self.record(identity)
        path = self.root / record["repo_path"]
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("MF_REPO_EXECUTION "):
                document = json.loads(line[len("MF_REPO_EXECUTION "):])
                document.update(diagnostics)
                lines[i] = "MF_REPO_EXECUTION " + json.dumps(document)
        path.write_text("\n".join(lines) + "\n")
        self.artifact(path, record["repo_role"], identity)

    def change_sample(self, artifact_id, **values):
        record = self.record(artifact_id)
        path = self.root / record["repo_path"]
        document = json.loads(path.read_text())
        document.update(values)
        path.write_text(json.dumps(document))
        self.artifact(path, record["repo_role"], artifact_id)

    def _compute_log(self, identity, workload, phase, concurrency, tokens, latency, elapsed, *, ubatch=128, rows=None):
        self.counter += 1
        command = [str(self.root / "tmp/selection-driver"), str(self.root / "tmp/model"),
                   str(self.root / "tmp/tokens"), workload, str(ubatch), "256", f"ubatch-{ubatch}"]
        row = {"repo_elapsed_ns": latency, "repo_transfer_ns": 10, "repo_submit_to_fence_ns": 800,
               "repo_configuration_id": f"ubatch-{ubatch}", "repo_workload_id": workload,
               "repo_microbatch": ubatch, "repo_workload_tokens": tokens,
               "repo_timing_scope": "metaflux-buffer-copy-and-synchronous-queue"}
        execution = {**self.binding, "repo_command": command, "repo_exit_code": 0,
                     "repo_timeout": False, "repo_gpu_reset": False, "repo_elapsed_ns": elapsed,
                     "repo_started_ns": 3000000 + self.counter, "repo_workload": workload,
                     "repo_phase": phase, "repo_concurrency": concurrency,
                     "repo_backend_digest": self.record("backend")["repo_digest"],
                     "repo_gpu_health": _health()}
        path = self.root / (identity + ".log")
        body = "".join("MF_REPO_SELECTION " + json.dumps(item) + "\n" for item in ([row] if rows is None else rows))
        path.write_text(body + "MF_REPO_EXECUTION " + json.dumps(execution) + "\n")
        return self.artifact(path, "compute-log", identity)

    def _selection_invocation(self, workload, ubatch=128):
        return [str(self.root / "tmp/selection-driver"), str(self.root / "tmp/model"),
                str(self.root / "tmp/tokens"), workload, str(ubatch), "256", f"ubatch-{ubatch}"]

    def rewrite_compute_rows(self, identity, mutate):
        record = self.record(identity)
        path = self.root / record["repo_path"]
        lines = path.read_text().splitlines()
        rows = _compute_output_values(lines, identity)
        execution_line = next(line for line in lines if line.startswith("MF_REPO_EXECUTION "))
        mutate(rows)
        path.write_text("".join("MF_REPO_SELECTION " + json.dumps(row) + "\n" for row in rows) + execution_line + "\n")
        self.artifact(path, record["repo_role"], identity)

    def _selection_samples(self, workload, configuration, phase, duration):
        count = self.policy["repo_" + phase + "_samples"]
        microbatch = int(configuration.split("-")[1])
        command = [str(self.root / "tmp/selection-driver"), str(self.root / "tmp/model"),
                   str(self.root / "tmp/tokens"), workload, str(microbatch),
                   str(self.policy["repo_selection_decode_tokens"]), configuration]
        tokens = self.policy["repo_selection_prefill_tokens"] if workload == "client-prefill" else self.policy["repo_selection_decode_tokens"]
        result = []
        for round_id in range(count):
            self.counter += 1
            sample_id = f"sel-{self.counter}"
            order = repo_configuration_order(("ubatch-64", "ubatch-128"), round_id).index(configuration)
            execution = {**self.binding, "repo_command": command, "repo_elapsed_ns": 1000000,
                         "repo_started_ns": 4000000 + self.counter, "repo_weights_mode": "w4",
                         "repo_backend_digest": self.record("backend")["repo_digest"], "repo_exit_code": 0,
                         "repo_timeout": False, "repo_gpu_reset": False, "repo_gpu_health": _health(),
                         "repo_phase": phase, "repo_round_id": str(round_id), "repo_order": str(order),
                         "repo_configuration_id": configuration, "repo_workload_id": workload}
            value = {"repo_elapsed_ns": duration, "repo_transfer_ns": 10, "repo_submit_to_fence_ns": 800,
                     "repo_configuration_id": configuration, "repo_workload_id": workload,
                     "repo_microbatch": microbatch, "repo_workload_tokens": tokens,
                     "repo_timing_scope": "metaflux-buffer-copy-and-synchronous-queue"}
            source_id = sample_id + "-source"
            (self.root / (source_id + ".log")).write_text(
                "MF_REPO_SELECTION " + json.dumps(value) + "\nMF_REPO_EXECUTION " + json.dumps(execution) + "\n")
            self.artifact(self.root / (source_id + ".log"), "bandwidth-log", source_id)
            sample_path = self.root / (sample_id + ".json")
            sample_path.write_text(json.dumps({**execution, **value, "repo_sample_id": sample_id,
                                               "repo_execution_artifact_id": source_id, "repo_output_index": 0,
                                               "repo_process_elapsed_ns": execution["repo_elapsed_ns"],
                                               "repo_round_id": round_id, "repo_order": order}))
            result.append(self.artifact(sample_path, "sample-log", sample_id))
        return result

    def _flip_to_compute(self):
        self.binding.update(repo_check_id="compute-throughput",
                            repo_policy_digest=repo_policy_digest(self.policy))
        self.raw.update(self.binding)
        self.measurement.update(self.binding)
        for record in self.artifacts:
            record["repo_check_id"] = "compute-throughput"
        for record in [r for r in self.artifacts if r["repo_role"] == "performance-log"]:
            self.change_log(record["repo_id"], **self.binding)
        benchmark = self.root / "tmp/build/release/gemm-benchmark"
        benchmark.parent.mkdir(parents=True, exist_ok=True)
        benchmark.write_text("fixture benchmark")
        self.inputs["benchmark"] = self.artifact(benchmark, "benchmark", "benchmark")
        quality_log = self.root / "quality-execution.log"
        quality_log.write_text("MF_REPO_EXECUTION " + json.dumps({
            **self.binding, "repo_command": ["fixture-llama", "--quality"], "repo_exit_code": 0,
            "repo_timeout": False, "repo_gpu_reset": False, "repo_elapsed_ns": 5000000,
            "repo_weights_mode": "w4", "repo_backend_digest": self.record("backend")["repo_digest"],
            "repo_gpu_health": _health()}) + "\n")
        self.artifact(quality_log, "quality-log", "quality-log")
        probe = self.root / "lock-probe.json"
        probe.write_text(json.dumps({"repo_exit_code": 17, "repo_owner_exit_code": 23, "repo_reacquired": True}))
        self.artifact(probe, "lock-probe", "lock-probe")
        driver = self.root / "tmp/selection-driver"
        driver.write_text("fixture selection driver")
        self.artifact(driver, "selection-driver", "selection-driver")
        selection_manifest = self.root / "tmp/selection-baseline.json"
        selection_manifest.write_text(json.dumps({
            "repo_format": 2, "repo_weights_mode": "w4",
            "repo_input_identity": {"repo_client_digest": self.record("client")["repo_digest"],
                                    "repo_tokens_digest": self.record("tokens")["repo_digest"],
                                    "repo_model_digests": [self.record("model")["repo_digest"]]},
            "repo_client_files": {"client": self.record("client")["repo_digest"],
                                  "libllama.so": self.record("libllama")["repo_digest"]}}))
        self.artifact(selection_manifest, "baseline-manifest", "selection-baseline-manifest")
        self.config_inputs = {"repo_client": "client", "repo_backend": "backend",
                              "repo_driver": "selection-driver", "repo_tokens": "tokens",
                              "repo_models": ["model"], "repo_client_libraries": ["libllama"],
                              "repo_baseline_manifest": "selection-baseline-manifest"}
        self.selection_rows = []
        for workload in self.policy["repo_required_selection_workloads"]:
            search, confirmation = {}, {}
            for configuration in ("ubatch-64", "ubatch-128"):
                search[configuration] = self._selection_samples(workload, configuration, "search",
                                                                900 if configuration == "ubatch-128" else 1100)
                confirmation[configuration] = self._selection_samples(workload, configuration, "confirmation",
                                                                       1005 if configuration == "ubatch-128" else 1000)
            self.selection_rows.append({"repo_workload_id": workload, "repo_search": search,
                                        "repo_confirmation": confirmation, "repo_selected_id": "ubatch-128"})
        # Independent replay executions: one serving_selection run per phase and
        # per contention side, each emitting one MF_REPO_SELECTION record.
        self._compute_log("prefill-log", "client-prefill", "prefill", 1, 512, 43400000.0, 200000000)
        self._compute_log("decode-log", "client-decode", "decode", 1, 256, 135700000.0, 200000000)
        self._compute_log("solo-log", "client-decode", "decode", 1, 256, 1000000.0, 2000000)
        self._compute_log("concurrent-log", "client-decode", "decode", 4, 256, 1250000.0, 2500000)
        self.kt = {"repo_phases": {
                       "prefill": {"repo_tokens": 512, "repo_phase_latency_ns": 43400000.0,
                                   "repo_workload_id": "client-prefill",
                                   "repo_execution_artifact_id": "prefill-log", "repo_output_index": 0},
                       "decode": {"repo_tokens": 256, "repo_phase_latency_ns": 135700000.0,
                                  "repo_workload_id": "client-decode",
                                  "repo_execution_artifact_id": "decode-log", "repo_output_index": 0}},
                   "repo_contention": {"repo_solo_execution": "solo-log",
                                       "repo_concurrent_execution": "concurrent-log", "repo_impact": 1.25}}
        teardown_logs = list(self.perf["repo_warmup_logs"])
        for pair in self.perf["repo_pairs"]:
            teardown_logs += [pair["repo_baseline_log"], pair["repo_candidate_log"]]
        teardown_logs.append("quality-log")
        self.raw.update(repo_inputs=self.inputs, repo_observations={
            "quality": {"repo_reference_artifact": "reference", "repo_candidate_artifact": "candidate"},
            "performance": self.perf,
            "kernel-throughput": self.kt,
            "configuration-selection": self.selection_rows,
            "configuration-inputs": self.config_inputs,
            "teardown": {"repo_lock_probe": "lock-probe", "repo_execution_logs": teardown_logs}})

    def _validate(self):
        self.raw_path.write_text(json.dumps(self.raw))
        self.artifact(self.raw_path, "raw-result", "raw")
        return repo_validate_measurements(self.root, self.binding["repo_check_id"], self.artifacts,
                                          [self.measurement], expected_head=self.binding["repo_head_revision"],
                                          expected_environment=self.binding["repo_environment_digest"])

    def test_complete_bundle_recomputes_every_result(self):
        result = self._validate()
        self.assertEqual(result["repo_metric"], "compute-throughput")
        self.assertAlmostEqual(result["repo_useful_throughputs"]["prefill"], 512e9 / 43400000.0, places=3)
        self.assertAlmostEqual(result["repo_useful_throughputs"]["decode"], 256e9 / 135700000.0, places=3)
        self.assertEqual(result["repo_selected_configurations"],
                         {"client-prefill": "ubatch-128", "client-decode": "ubatch-128"})
        self.assertAlmostEqual(result["repo_selection_ratios"]["client-prefill"], 1000 / 1005, places=6)
        self.assertGreaterEqual(result["repo_selection_intervals"]["client-decode"]["repo_lower"], 0.99)
        self.assertEqual(result["repo_throughput_ratio"], 1.0)
        self.assertEqual(result["repo_quality_ratio"], 1.0)

    def test_empty_or_missing_configuration_evidence_is_rejected(self):
        observations = self.raw["repo_observations"]
        saved_rows = observations["configuration-selection"]
        observations["configuration-selection"] = []
        with self.assertRaisesRegex(RepoMeasurementError, "non-empty array"):
            self._validate()
        observations["configuration-selection"] = saved_rows
        saved_inputs = dict(observations["configuration-inputs"])
        observations["configuration-inputs"] = {}
        with self.assertRaisesRegex(RepoMeasurementError, "non-empty object"):
            self._validate()
        observations["configuration-inputs"] = dict(saved_inputs)
        observations["configuration-inputs"].pop("repo_driver")
        with self.assertRaisesRegex(RepoMeasurementError, "configuration input artifact missing"):
            self._validate()
        observations["configuration-inputs"] = saved_inputs
        observations["configuration-selection"] = [row for row in saved_rows if row["repo_workload_id"] == "client-prefill"]
        with self.assertRaisesRegex(RepoMeasurementError, "prefill/decode confirmation is incomplete"):
            self._validate()
        observations["configuration-selection"] = saved_rows

    def test_short_search_confirmation_reuse_and_wrong_rounds_are_rejected(self):
        row = self.raw["repo_observations"]["configuration-selection"][0]
        saved_search = row["repo_search"]["ubatch-64"][:]
        row["repo_search"]["ubatch-64"] = saved_search[:9]
        with self.assertRaisesRegex(RepoMeasurementError, "10 complete"):
            self._validate()
        row["repo_search"]["ubatch-64"] = saved_search
        saved_confirmation = row["repo_confirmation"]["ubatch-64"][:]
        row["repo_confirmation"]["ubatch-64"] = saved_confirmation[:19]
        with self.assertRaisesRegex(RepoMeasurementError, "20 complete"):
            self._validate()
        row["repo_confirmation"]["ubatch-64"] = saved_confirmation
        self.change_sample(saved_confirmation[0], repo_order=1)
        with self.assertRaisesRegex(RepoMeasurementError, "complete ordered"):
            self._validate()
        self.change_sample(saved_confirmation[0], repo_order=0)
        row["repo_confirmation"]["ubatch-64"][1] = saved_confirmation[0]
        with self.assertRaisesRegex(RepoMeasurementError, "reused"):
            self._validate()
        row["repo_confirmation"]["ubatch-64"] = saved_confirmation

    def test_hidden_sample_and_compute_logs_are_rejected(self):
        self._compute_log("orphan-log", "client-decode", "decode", 1, 256, 100.0, 1000)
        with self.assertRaisesRegex(RepoMeasurementError, "compute execution logs were omitted"):
            self._validate()
        self._selection_samples("client-prefill", "ubatch-64", "search", 900)
        with self.assertRaisesRegex(RepoMeasurementError, "sample logs were omitted"):
            self._validate()

    def test_compute_execution_provenance_is_enforced(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_phases"])
        llama_cli_shape = [str(self.root / "tmp/client"), "-m", str(self.root / "tmp/model"),
                           "-f", str(self.root / "tmp/tokens"), "-n", "256"]
        self.change_log("prefill-log", repo_command=llama_cli_shape)
        with self.assertRaisesRegex(RepoMeasurementError, "not the bound fixed-token replay executor"):
            self._validate()
        self.change_log("prefill-log", repo_command=self._selection_invocation("client-prefill"))
        self.change_log("prefill-log", repo_backend_digest="deadbeef")
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts the bound backend artifact"):
            self._validate()
        self.change_log("prefill-log", repo_backend_digest=self.record("backend")["repo_digest"])
        kt["repo_phases"]["prefill"]["repo_workload_id"] = "client-decode"
        with self.assertRaisesRegex(RepoMeasurementError, "declared workload differs from its original execution output"):
            self._validate()
        kt["repo_phases"] = copy.deepcopy(saved)
        self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].update(repo_configuration_id="ubatch-64"))
        with self.assertRaisesRegex(RepoMeasurementError, "configuration differs from its invocation"):
            self._validate()
        self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].update(repo_configuration_id="ubatch-128"))
        kt["repo_phases"] = saved

    def test_contention_must_run_a_declared_workload(self):
        def invocation(workload):
            return [str(self.root / "tmp/selection-driver"), str(self.root / "tmp/model"),
                    str(self.root / "tmp/tokens"), workload, "128", "256", "ubatch-128"]
        for workload in ("unrelated-workload", "client-decode"):
            for identity in ("solo-log", "concurrent-log"):
                self.change_log(identity, repo_workload=workload, repo_command=invocation(workload))
                self.rewrite_compute_rows(identity, lambda rows, w=workload: rows[0].update(repo_workload_id=w))
            if workload == "unrelated-workload":
                with self.assertRaisesRegex(RepoMeasurementError, "outside the contract's declared workloads"):
                    self._validate()

    def test_process_window_must_cover_phase_and_contention_latencies(self):
        self.change_log("prefill-log", repo_elapsed_ns=1000000)
        with self.assertRaisesRegex(RepoMeasurementError, "latency exceeds its original execution window"):
            self._validate()
        self.change_log("prefill-log", repo_elapsed_ns=200000000)
        self.change_log("solo-log", repo_elapsed_ns=500000)
        with self.assertRaisesRegex(RepoMeasurementError, "latency exceeds its original execution window"):
            self._validate()
        self.change_log("solo-log", repo_elapsed_ns=2000000)

    def test_unreferenced_skipped_and_malformed_measurements_are_rejected(self):
        slow_row = {"repo_elapsed_ns": 150000000.0, "repo_transfer_ns": 10, "repo_submit_to_fence_ns": 800,
                    "repo_configuration_id": "ubatch-128", "repo_workload_id": "client-decode",
                    "repo_microbatch": 128, "repo_workload_tokens": 256,
                    "repo_timing_scope": "metaflux-buffer-copy-and-synchronous-queue"}
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_phases"])
        self.rewrite_compute_rows("decode-log", lambda rows: rows.append(dict(slow_row)))
        with self.assertRaisesRegex(RepoMeasurementError, "unreferenced or duplicated measurement outputs"):
            self._validate()
        # Pointing the declaration at the appended row only skips the real
        # measurement; the skipped row stays unreferenced.
        kt["repo_phases"]["decode"]["repo_output_index"] = 1
        kt["repo_phases"]["decode"].update(repo_tokens=256, repo_phase_latency_ns=150000000.0)
        with self.assertRaisesRegex(RepoMeasurementError, "unreferenced or duplicated measurement outputs"):
            self._validate()
        self.rewrite_compute_rows("decode-log", lambda rows: rows.pop())
        kt["repo_phases"] = copy.deepcopy(saved)
        kt["repo_phases"]["decode"]["repo_output_index"] = 5
        with self.assertRaisesRegex(RepoMeasurementError, "original output is missing"):
            self._validate()
        kt["repo_phases"] = copy.deepcopy(saved)
        record = self.record("decode-log")
        path = self.root / record["repo_path"]
        path.write_text(path.read_text() + "MF_REPO_SELECTION {broken\n")
        self.artifact(path, "compute-log", "decode-log")
        with self.assertRaisesRegex(RepoMeasurementError, "malformed compute measurement row"):
            self._validate()

    def test_replay_invocation_is_bound_to_real_parameters_and_inputs(self):
        def invocation(model=None, tokens=None, workload="client-decode", ubatch="128",
                       decode="256", configuration=None):
            return [str(self.root / "tmp/selection-driver"),
                    model or str(self.root / "tmp/model"),
                    tokens or str(self.root / "tmp/tokens"),
                    workload, ubatch, decode, configuration or f"ubatch-{ubatch}"]
        # Wrong arity (a dropped parameter) is rejected.
        self.change_log("solo-log", repo_command=invocation()[:6])
        with self.assertRaisesRegex(RepoMeasurementError, "requires exactly MODEL TOKENS WORKLOAD UBATCH DECODE_TOKENS CONFIGURATION"):
            self._validate()
        # A llama-cli shaped command is not the replay executor.
        self.change_log("solo-log", repo_command=[str(self.root / "tmp/client"), "-m", str(self.root / "tmp/model"),
                                                  "-f", str(self.root / "tmp/tokens"), "-n", "256"])
        with self.assertRaisesRegex(RepoMeasurementError, "not the bound fixed-token replay executor"):
            self._validate()
        # A corpus prefix, a single-character prompt and a foreign file cannot
        # impersonate the bound token sequence.
        for tokens_argument in ("fixture corpus", "x", str(self.root / "tmp/corpus"),
                                str(self.root / "tmp/foreign-tokens.txt")):
            if tokens_argument.endswith("foreign-tokens.txt"):
                foreign = self.root / "tmp/foreign-tokens.txt"
                foreign.write_text("1 2 3")
            self.change_log("solo-log", repo_command=invocation(tokens=tokens_argument))
            with self.assertRaisesRegex(RepoMeasurementError, "TOKENS input is not the bound token-sequence artifact"):
                self._validate()
        # A replaced model artifact is rejected.
        other_model = self.root / "tmp/other-model.gguf"
        other_model.write_text("another model")
        self.change_log("solo-log", repo_command=invocation(model=str(other_model)))
        with self.assertRaisesRegex(RepoMeasurementError, "MODEL input is not the bound model artifact"):
            self._validate()
        # The WORKLOAD parameter must match the measured workload.
        self.change_log("solo-log", repo_command=invocation(workload="client-prefill"))
        with self.assertRaisesRegex(RepoMeasurementError, "WORKLOAD parameter contradicts the measured workload"):
            self._validate()
        # UBATCH, DECODE_TOKENS and CONFIGURATION follow the fixed replay contract.
        self.change_log("solo-log", repo_command=invocation(ubatch="256"))
        with self.assertRaisesRegex(RepoMeasurementError, "UBATCH parameter is outside the bounded microbatch sweep"):
            self._validate()
        self.change_log("solo-log", repo_command=invocation(decode="128"))
        with self.assertRaisesRegex(RepoMeasurementError, "DECODE_TOKENS parameter differs from the fixed workload"):
            self._validate()
        self.change_log("solo-log", repo_command=invocation(configuration="ubatch-64"))
        with self.assertRaisesRegex(RepoMeasurementError, "CONFIGURATION parameter contradicts its microbatch"):
            self._validate()
        self.change_log("solo-log", repo_command=self._selection_invocation("client-decode"))
        # A corrupted pinned token file cannot pass anywhere in the bundle.
        record = self.record("tokens")
        tokens_path = self.root / record["repo_path"]
        saved_tokens = tokens_path.read_text()
        tokens_path.write_text("not token ids")
        self.artifact(tokens_path, "tokens", "tokens")
        with self.assertRaisesRegex(RepoMeasurementError, "malformed"):
            self._validate()
        tokens_path.write_text(saved_tokens)
        self.artifact(tokens_path, "tokens", "tokens")

    def test_prefill_contention_binds_fixed_input_and_survives(self):
        saved_contention = copy.deepcopy(self.raw["repo_observations"]["kernel-throughput"]["repo_contention"])
        saved_artifacts = [record for record in self.artifacts
                           if record["repo_id"] in ("solo-log", "concurrent-log")]
        self.artifacts[:] = [record for record in self.artifacts
                             if record["repo_id"] not in ("solo-log", "concurrent-log")]
        # A legal prefill contention pair on the real replay path.
        self._compute_log("solo-prefill-log", "client-prefill", "prefill", 1, 512, 2000000.0, 3000000)
        self._compute_log("concurrent-prefill-log", "client-prefill", "prefill", 4, 512, 2500000.0, 3500000)
        self.raw["repo_observations"]["kernel-throughput"]["repo_contention"] = {
            "repo_solo_execution": "solo-prefill-log",
            "repo_concurrent_execution": "concurrent-prefill-log",
            "repo_impact": 2500000.0 / 2000000.0}
        self._validate()
        # A tampered prefill input (wrong input role) on the solo side is rejected.
        tampered = self._selection_invocation("client-prefill")
        tampered[2] = str(self.root / "tmp/corpus")
        self.change_log("solo-prefill-log", repo_command=tampered)
        with self.assertRaisesRegex(RepoMeasurementError, "TOKENS input is not the bound token-sequence artifact"):
            self._validate()
        self.raw["repo_observations"]["kernel-throughput"]["repo_contention"] = saved_contention
        self.artifacts.extend(saved_artifacts)

    def test_phase_input_scale_is_bound_to_the_fixed_workloads(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_phases"])
        kt["repo_phases"]["prefill"].update(repo_tokens=511)
        self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].update(repo_workload_tokens=511))
        with self.assertRaisesRegex(RepoMeasurementError, "input scale differs from the fixed client-prefill workload"):
            self._validate()
        self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].update(repo_workload_tokens=512))
        kt["repo_phases"] = copy.deepcopy(saved)
        kt["repo_phases"]["decode"].update(repo_tokens=255)
        self.rewrite_compute_rows("decode-log", lambda rows: rows[0].update(repo_workload_tokens=255))
        with self.assertRaisesRegex(RepoMeasurementError, "input scale differs from the fixed client-decode workload"):
            self._validate()
        self.rewrite_compute_rows("decode-log", lambda rows: rows[0].update(repo_workload_tokens=256))
        kt["repo_phases"] = saved
        result = self._validate()
        self.assertAlmostEqual(result["repo_useful_throughputs"]["prefill"], 512e9 / 43400000.0, places=3)
        self.assertAlmostEqual(result["repo_useful_throughputs"]["decode"], 256e9 / 135700000.0, places=3)

    def test_measurement_rows_survive_field_order_and_whitespace(self):
        record = self.record("prefill-log")
        path = self.root / record["repo_path"]
        original = path.read_text()
        execution_line = next(line for line in original.splitlines() if line.startswith("MF_REPO_EXECUTION "))
        reordered = 'MF_REPO_SELECTION {"repo_workload_tokens": 512, "repo_elapsed_ns": 43400000.0, "repo_workload_id": "client-prefill", "repo_microbatch": 128, "repo_configuration_id": "ubatch-128", "repo_timing_scope": "metaflux-buffer-copy-and-synchronous-queue", "repo_transfer_ns": 10, "repo_submit_to_fence_ns": 800}'
        indented = '   MF_REPO_SELECTION {"repo_timing_scope": "metaflux-buffer-copy-and-synchronous-queue", "repo_submit_to_fence_ns": 800, "repo_transfer_ns": 10, "repo_configuration_id": "ubatch-128", "repo_microbatch": 128, "repo_workload_id": "client-prefill", "repo_elapsed_ns": 43400000.0, "repo_workload_tokens": 512}'
        path.write_text(reordered + "\n" + indented + "\n" + '{"level": "info"}\n' + execution_line + "\n")
        self.artifact(path, "compute-log", "prefill-log")
        with self.assertRaisesRegex(RepoMeasurementError, "unreferenced or duplicated measurement outputs"):
            self._validate()
        path.write_text(reordered + "\n" + '{"level": "info"}\n' + execution_line + "\n")
        self.artifact(path, "compute-log", "prefill-log")
        result = self._validate()
        self.assertAlmostEqual(result["repo_useful_throughputs"]["prefill"], 512e9 / 43400000.0, places=3)
        path.write_text(original)
        self.artifact(path, "compute-log", "prefill-log")

    def test_timing_components_must_be_self_consistent(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_phases"])

        def set_prefill_row(elapsed, transfer, fence):
            # The observation and the raw row move together; only the raw
            # component constraint can reject the contradiction.
            self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].update(
                repo_elapsed_ns=elapsed, repo_transfer_ns=transfer, repo_submit_to_fence_ns=fence))
            kt["repo_phases"]["prefill"].update(repo_phase_latency_ns=elapsed)

        set_prefill_row(1.0, 10.0, 800.0)
        with self.assertRaisesRegex(RepoMeasurementError, "below its transfer and submit-to-fence components"):
            self._validate()
        set_prefill_row(500.0, 10.0, 800.0)
        with self.assertRaisesRegex(RepoMeasurementError, "below its transfer and submit-to-fence components"):
            self._validate()
        set_prefill_row(810.0, 10.0, 800.0)
        self._validate()
        set_prefill_row(1000.0, 0.0, 800.0)
        self._validate()
        self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].pop("repo_transfer_ns"))
        kt["repo_phases"]["prefill"].update(repo_phase_latency_ns=1000.0)
        with self.assertRaisesRegex(RepoMeasurementError, "finite number"):
            self._validate()
        set_prefill_row(1000.0, -1.0, 800.0)
        with self.assertRaisesRegex(RepoMeasurementError, "must be non-negative"):
            self._validate()
        set_prefill_row(1000.0, 10.0, 0.0)
        with self.assertRaisesRegex(RepoMeasurementError, "expected a positive number"):
            self._validate()
        for bad in (float("nan"), float("inf")):
            set_prefill_row(1000.0, bad, 800.0)
            with self.assertRaisesRegex(RepoMeasurementError, "finite number"):
                self._validate()
        self.rewrite_compute_rows("prefill-log", lambda rows: rows[0].update(
            repo_elapsed_ns=43400000.0, repo_transfer_ns=10.0, repo_submit_to_fence_ns=800.0))
        kt["repo_phases"] = saved

        def set_solo_row(elapsed, transfer, fence):
            self.rewrite_compute_rows("solo-log", lambda rows: rows[0].update(
                repo_elapsed_ns=elapsed, repo_transfer_ns=transfer, repo_submit_to_fence_ns=fence))

        set_solo_row(1.0, 10.0, 800.0)
        with self.assertRaisesRegex(RepoMeasurementError, "below its transfer and submit-to-fence components"):
            self._validate()
        # Zero copy time stays legal on the contention side with the elapsed
        # total (and therefore the recomputed impact) unchanged.
        set_solo_row(1000000.0, 0.0, 800.0)
        self._validate()
        set_solo_row(1000000.0, 10.0, 800.0)

    def test_cross_observation_duplicate_reference_is_rejected(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_phases"])
        kt["repo_phases"]["decode"].update(repo_execution_artifact_id="solo-log", repo_output_index=0,
                                           repo_tokens=256, repo_phase_latency_ns=1000000.0)
        with self.assertRaisesRegex(RepoMeasurementError, "reuses an already consumed measurement output"):
            self._validate()
        kt["repo_phases"] = saved

    def test_phase_evidence_must_come_from_original_executions(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_phases"])
        kt["repo_phases"]["decode"]["repo_phase_latency_ns"] = 135700001.0
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts its original execution output"):
            self._validate()
        kt["repo_phases"] = copy.deepcopy(saved)
        kt["repo_phases"]["decode"]["repo_execution_artifact_id"] = "prefill-log"
        with self.assertRaisesRegex(RepoMeasurementError, "reuses another phase's original output"):
            self._validate()
        kt["repo_phases"] = copy.deepcopy(saved)
        kt["repo_phases"]["decode"].pop("repo_execution_artifact_id")
        with self.assertRaisesRegex(RepoMeasurementError, "lacks an original execution artifact"):
            self._validate()
        kt["repo_phases"] = saved

    def test_contention_gaps_are_rejected(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        saved = copy.deepcopy(kt["repo_contention"])
        kt.pop("repo_contention")
        with self.assertRaisesRegex(RepoMeasurementError, "contention observation is omitted"):
            self._validate()
        kt["repo_contention"] = {}
        kt["repo_cpu_assistance"] = True
        with self.assertRaisesRegex(RepoMeasurementError, "is empty or not an object"):
            self._validate()
        kt.pop("repo_cpu_assistance")
        kt["repo_contention"] = copy.deepcopy(saved)
        kt["repo_contention"]["repo_impact"] = float("nan")
        with self.assertRaisesRegex(RepoMeasurementError, "finite number"):
            self._validate()
        kt["repo_contention"]["repo_impact"] = 1.5
        with self.assertRaisesRegex(RepoMeasurementError, "contradicts the original executions"):
            self._validate()
        kt["repo_contention"] = copy.deepcopy(saved)
        kt["repo_contention"]["repo_solo_execution"] = "concurrent-log"
        with self.assertRaisesRegex(RepoMeasurementError, "reuses one execution"):
            self._validate()
        kt["repo_contention"] = copy.deepcopy(saved)
        self.change_log("solo-log", repo_concurrency=2)
        with self.assertRaisesRegex(RepoMeasurementError, "not an isolated run"):
            self._validate()
        self.change_log("solo-log", repo_concurrency=1)

    def test_fake_stale_or_unsupported_counters_are_rejected(self):
        kt = self.raw["repo_observations"]["kernel-throughput"]
        plain = self.root / "counter-plain.txt"
        plain.write_text("l2 hit rate 94 percent (plain text)")
        self.artifact(plain, "hardware-counter", "counter-plain")
        kt["repo_cache_attribution"] = "l2-hit"
        with self.assertRaisesRegex(RepoMeasurementError, "not parseable counter data"):
            self._validate()
        valid = self.root / "counter-valid.json"
        valid.write_text(json.dumps({**self.binding, "repo_device": "/dev/dri/renderD128",
                                     "repo_source": "fixture-profiler", "repo_workload_id": "gemm-benchmark",
                                     "repo_phase": "prefill", "repo_counters": {"SQ_WAVES": 1024.0}}))
        self.artifact(valid, "hardware-counter", "counter-valid")
        with self.assertRaisesRegex(RepoMeasurementError, "not parseable counter data"):
            self._validate()
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != "counter-plain"]
        with self.assertRaisesRegex(RepoMeasurementError, "no supported hardware counter basis"):
            self._validate()
        stale = self.root / "counter-stale.json"
        stale.write_text(json.dumps({**self.binding, "repo_run_id": "older-run", "repo_device": "/dev/dri/renderD128",
                                     "repo_source": "fixture-profiler", "repo_workload_id": "gemm-benchmark",
                                     "repo_phase": "prefill", "repo_counters": {"SQ_WAVES": 1.0}}))
        self.artifacts[:] = [r for r in self.artifacts if r["repo_id"] != "counter-valid"]
        self.artifact(stale, "hardware-counter", "counter-stale")
        with self.assertRaisesRegex(RepoMeasurementError, "stale hardware counter artifact"):
            self._validate()

    def test_counter_workload_mismatch_on_selection_sample_is_rejected(self):
        counter = self.root / "counter-other.json"
        counter.write_text(json.dumps({**self.binding, "repo_device": "/dev/dri/renderD128",
                                       "repo_source": "fixture-profiler", "repo_workload_id": "another-workload",
                                       "repo_phase": "search", "repo_counters": {"SQ_WAVES": 1.0}}))
        self.artifact(counter, "counter-log", "counter-other")
        row = self.raw["repo_observations"]["configuration-selection"][0]
        self.change_sample(row["repo_search"]["ubatch-64"][0], repo_cache_attribution="l2-hit")
        with self.assertRaisesRegex(RepoMeasurementError, "covers another workload"):
            self._validate()


if __name__ == "__main__":
    unittest.main()

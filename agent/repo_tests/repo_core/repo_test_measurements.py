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
from agent.repo_engine.repo_measurements import RepoMeasurementError, repo_artifact_record, repo_policy_digest, repo_validate_measurements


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
        def module(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            loaded = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded)
            return loaded
        cls.sampler = module("serving_sampler", root / "plugins/compat/llama_cpp/tests/serving_acceptance.py")
        cls.materializer = module("client_materializer", root / "plugins/compat/llama_cpp/materialize_client_headers.py")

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
            "repo_required_tests": ["metaflux.kfd-driver-repair.native"],
            "repo_required_kinds": ["kfd-driver-repair"],
        }
        self.policy_path = self.root / "agent/repo_project/repo-risk-profiles.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps({"repo_acceptance_policies": [self.policy]}))
        self.binding = {
            "repo_check_id": "kfd-driver-repair",
            "repo_run_id": "kfd-run-1",
            "repo_head_revision": head,
            "repo_environment_digest": "fixture-environment",
            "repo_policy_digest": repo_policy_digest(self.policy),
        }
        backend_file = self.root / "tmp/libggml-metaflux.so"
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


if __name__ == "__main__":
    unittest.main()

"""Real CMake/CTest acceptance binding and failure semantics."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.repo_engine.repo_context import resolve_repo_task_checks
from agent.repo_engine.repo_decompose import RepoPlanPatch, apply_repo_plan_patch
from agent.repo_engine.repo_plan import load_repo_plan
from agent.repo_entry.repo_checkctl import (
    REPO_LAYERED_REQUIRED_TESTS, repo_select_acceptance_tests, run_repo_acceptance_check,
)


class RepoAutomaticCheckTests(unittest.TestCase):
    def test_architecture_requires_numeric_semantics_and_lifetime_regressions(self):
        expected = {
            "execution-sharing": {"metaflux.execution-sharing.modules",
                                  "metaflux.execution-sharing.worker"},
            "compute-routing": {"metaflux.compute-routing.registered",
                                "metaflux.compute-routing.compiler-native",
                                "metaflux.compute-routing.ggml-w4"},
            "architecture-integration": {"metaflux.architecture-integration.runtime-binding",
                                         "metaflux.architecture-integration.compiler-semantics"},
        }
        for check_id, names in expected.items():
            self.assertLessEqual(names, REPO_LAYERED_REQUIRED_TESTS[check_id])

    def test_layered_checks_require_every_route_even_without_labels(self):
        for check_id, required in REPO_LAYERED_REQUIRED_TESTS.items():
            catalog = {"tests": [{"name": name} for name in sorted(required)]}
            self.assertEqual(set(repo_select_acceptance_tests(catalog, check_id)), required)
            catalog["tests"].pop()
            with self.assertRaisesRegex(ValueError, "required architecture tests are missing"):
                repo_select_acceptance_tests(catalog, check_id)

    def test_layered_required_routes_do_not_select_old_performance_contracts(self):
        required = REPO_LAYERED_REQUIRED_TESTS["compute-routing"]
        catalog = {"tests": [{"name": name} for name in sorted(required)] + [
            {"name": "metaflux.memory-bandwidth.confirmation"},
            {"name": "metaflux.compute-routing.extra"},
        ]}
        selected = repo_select_acceptance_tests(catalog, "compute-routing")
        self.assertNotIn("metaflux.memory-bandwidth.confirmation", selected)
        self.assertIn("metaflux.compute-routing.extra", selected)

    def test_project_plan_binds_all_acceptance_ids(self):
        root = Path(__file__).resolve().parents[3]
        for task in load_repo_plan(root)["repo_tasks"]:
            with self.subTest(task=task["repo_id"]):
                checks = resolve_repo_task_checks(task)
                self.assertTrue(checks)
                for condition in task["repo_acceptance"]:
                    self.assertIn(condition[6:], {check.repo_id for check in checks})

    def test_replan_and_risk_change_regenerate_automatic_commands(self):
        parent = {"repo_id": "root", "repo_title": "Root", "repo_task_kind": "coordination", "repo_acceptance": ["check:unit"]}
        plan = {"repo_tasks": [parent], "repo_plan_revision": 1}
        leaf = {"repo_id": "leaf", "repo_parent_task_id": "root", "repo_scope": ["runtime/"],
                "repo_outcome": "verified result", "repo_acceptance": ["check:unit"]}
        apply_repo_plan_patch(plan, RepoPlanPatch("root", (leaf,)))
        task = next(task for task in plan["repo_tasks"] if task["repo_id"] == "leaf")
        self.assertEqual(task["repo_checks"][0]["repo_argv"][-1], "dev")
        task.update(repo_risk="release", repo_acceptance=["check:qualification"])
        checks = resolve_repo_task_checks(task)
        self.assertEqual([check.repo_id for check in checks], ["qualification"])
        self.assertEqual(checks[0].repo_argv[-1], "release")

    def test_profile_selects_existing_cmake_preset(self):
        for values, expected in (({"repo_owner": "provider"}, "provider"),
                                 ({"repo_scope": ["execution/vulkan/"]}, "vulkan"),
                                 ({"repo_shell_profile": "release"}, "release"),
                                 ({"repo_shell_profile": "rocm"}, "dev")):
            with self.subTest(values=values):
                checks = resolve_repo_task_checks({"repo_acceptance": ["check:unit"], **values})
                self.assertEqual(checks[0].repo_argv[-1], expected)

    def test_automatic_rebinding_preserves_declared_timeout(self):
        task = {"repo_risk": "release", "repo_acceptance": ["check:memory-bandwidth"],
                "repo_checks": [{"repo_id": "memory-bandwidth", "repo_timeout_seconds": 15000,
                                 "repo_optional": True,
                                 "repo_argv": ["python3", "-B", "agent/repo_entry/repo_checkctl.py",
                                               "--repo-check-id", "memory-bandwidth", "--repo-preset", "dev"]}]}
        check, = resolve_repo_task_checks(task)
        self.assertEqual(check.repo_timeout_seconds, 15000)
        self.assertEqual(check.repo_argv[-1], "release")
        self.assertFalse(check.repo_optional)

    def test_measured_acceptance_uses_release_independent_of_task_risk(self):
        for check_id in ("serving-baseline", "w4a16-route", "swiglu-fusion", "aql-chain", "serving-qualification", "memory-bandwidth"):
            for risk in ("maintenance", "component", "cross-component", "performance", "release"):
                with self.subTest(check=check_id, risk=risk):
                    task = {"repo_risk": risk, "repo_shell_profile": "rocm", "repo_acceptance": ["check:" + check_id],
                            "repo_checks": [{"repo_id": check_id, "repo_timeout_seconds": 15000,
                                             "repo_argv": ["python3", "-B", "agent/repo_entry/repo_checkctl.py",
                                                           "--repo-check-id", check_id, "--repo-preset", "dev"]}]}
                    check, = resolve_repo_task_checks(task)
                    self.assertEqual(check.repo_argv[-1], "release")
                    self.assertEqual(check.repo_timeout_seconds, 15000)

    def test_baseline_replan_cannot_normalize_back_to_debug(self):
        parent = {"repo_id": "root", "repo_title": "Root", "repo_task_kind": "coordination", "repo_acceptance": ["check:serving-baseline"]}
        plan = {"repo_tasks": [parent], "repo_plan_revision": 1}
        leaf = {"repo_id": "baseline", "repo_parent_task_id": "root", "repo_scope": ["adapters/ggml/"],
                "repo_outcome": "verified W4 baseline", "repo_risk": "cross-component", "repo_shell_profile": "rocm",
                "repo_acceptance": ["check:serving-baseline"]}
        apply_repo_plan_patch(plan, RepoPlanPatch("root", (leaf,)))
        task = next(task for task in plan["repo_tasks"] if task["repo_id"] == "baseline")
        self.assertEqual(task["repo_checks"][0]["repo_argv"][-1], "release")
        apply_repo_plan_patch(plan, RepoPlanPatch("root", repo_update_tasks=({"repo_id": "baseline", "repo_validation_revision": 2},)))
        task = next(task for task in plan["repo_tasks"] if task["repo_id"] == "baseline")
        self.assertEqual(task["repo_checks"][0]["repo_argv"][-1], "release")

    def test_bandwidth_default_covers_full_confirmation(self):
        check, = resolve_repo_task_checks({"repo_acceptance": ["check:memory-bandwidth"]})
        self.assertEqual(check.repo_timeout_seconds, 14400)

    def test_explicit_checks_preserved_and_partial_coverage_filled(self):
        checks = resolve_repo_task_checks({"repo_acceptance": ["check:unit", "check:integration"],
            "repo_checks": [{"repo_id": "unit", "repo_argv": ["python3", "tests/unit.py"], "repo_optional": True}]})
        self.assertEqual([check.repo_id for check in checks], ["unit", "integration"])
        self.assertEqual(checks[0].repo_argv, ("python3", "tests/unit.py"))
        self.assertFalse(checks[0].repo_optional)

    def run_fixture(self, *, name="metaflux.fixture.acceptance", label=None, exit_code=0, skip=False, disabled=False, extra="", metadata=None, check_id="acceptance", policy=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "CMakePresets.json").write_text(json.dumps({"version": 6,
                "configurePresets": [{"name": "dev", "generator": "Ninja", "binaryDir": "${sourceDir}/tmp/build/dev"}],
                "buildPresets": [{"name": "dev", "configurePreset": "dev"}]}))
            properties = []
            if label: properties.append('LABELS "' + label + '"')
            if skip: properties.append("SKIP_RETURN_CODE 77")
            if disabled: properties.append("DISABLED TRUE")
            property_line = 'set_tests_properties(' + name + ' PROPERTIES ' + ' '.join(properties) + ')\n' if properties else ''
            (root / "check.py").write_text(
                ("print(" + repr(json.dumps({"repo_metadata": metadata})) + ")\n" if metadata is not None else "")
                + "raise SystemExit(" + str(exit_code) + ")\n")
            (root / "CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.25)\nproject(Fixture NONE)\nenable_testing()\n'
                + 'add_test(NAME ' + name + ' COMMAND "' + os.sys.executable + '" "' + str(root / "check.py") + '")\n'
                + property_line + extra)
            if policy is not None:
                policy_path = root / "agent/repo_project/repo-risk-profiles.json"
                policy_path.parent.mkdir(parents=True)
                policy_path.write_text(json.dumps({"repo_acceptance_policies": [policy]}))
            if check_id in {"memory-bandwidth", "architecture-integration"}:
                script = root / "adapters/ggml/build.sh"
                script.parent.mkdir(parents=True)
                script.write_text("#!/bin/sh\nexit 0\n")
            fixture_env = {"IN_NIX_SHELL": "pure"}
            if check_id == "architecture-integration":
                context = root / "agent/agent_tmp/harness/repo-scheduler.json"
                context.parent.mkdir(parents=True)
                context.write_text(json.dumps({"repo_flake_revision": "fixture"}))
                fixture_env["METAFLUX_NVIDIA_HEADER_DIR"] = str(root / "headers")
            with patch.dict(os.environ, fixture_env), patch("agent.repo_engine.repo_baseline.repo_inherit_serving_baseline"), \
                 patch("agent.repo_entry.repo_checkctl.require_repo_execution_context"):
                report = run_repo_acceptance_check(root, check_id)
            if report.get("repo_result_path"):
                self.assertTrue(Path(report["repo_result_path"]).is_relative_to(root / "agent/agent_tmp"))
            return report

    def test_architecture_configure_loads_declared_headers_inside_pinned_shell(self):
        with patch.dict(REPO_LAYERED_REQUIRED_TESTS, {"architecture-integration": frozenset({"metaflux.fixture.acceptance"})}), \
             patch("agent.repo_engine.repo_environment.repo_nix_command", side_effect=lambda root, spec, argv: argv) as nix:
            report = self.run_fixture(check_id="architecture-integration")
        self.assertEqual(report["repo_status"], "passed", report)
        nix.assert_called_once()
        self.assertEqual(nix.call_args.args[1].repo_shell_profile, "default")
        configure = report["repo_commands"][1]["repo_argv"]
        self.assertEqual(configure[:3], ["python3", "-B", "-c"])
        self.assertIn('os.environ["METAFLUX_NVIDIA_HEADER_DIR"]', configure[3])
        self.assertFalse(any(arg.startswith("-DMETAFLUX_NVIDIA_HEADER_DIR=") for arg in configure))

    def test_real_matching_tests_run_and_unrelated_failure_is_excluded(self):
        report = self.run_fixture(extra='add_test(NAME unrelated COMMAND "' + os.sys.executable + '" -c "raise SystemExit(1)")\n')
        self.assertEqual(report["repo_status"], "passed", report)
        self.assertEqual(report["repo_selected_tests"], ["metaflux.fixture.acceptance"])
        self.assertTrue(report["repo_result_digest"])

    def test_exact_acceptance_label_binds_other_test_name(self):
        report = self.run_fixture(name="metaflux.fixture.hardware", label="check:acceptance")
        self.assertEqual(report["repo_status"], "passed", report)

    def test_actual_ctest_measurements_are_preserved_only_after_success(self):
        metadata = {"benchmark": {"repo_status": "passed", "repo_decode_tokens_per_second": 55.2},
                    "qualification": {"repo_status": "passed"}}
        report = self.run_fixture(metadata=metadata)
        self.assertEqual(report["repo_status"], "passed", report)
        self.assertEqual(report["repo_metadata"], metadata)
        report = self.run_fixture(metadata=metadata, exit_code=1)
        self.assertEqual(report["repo_status"], "failed")
        self.assertTrue(any(row["repo_role"] == "ctest-log" for row in report["repo_artifacts"]))
        self.assertTrue(any(row["repo_role"] == "command-log" for row in report["repo_artifacts"]))
        self.assertNotIn("repo_metadata", report)

    def test_measurement_output_cannot_replace_execution_identity(self):
        from agent.repo_engine.repo_evidence import repo_collect_check_metadata
        output = json.dumps({"repo_metadata": {
            "repo_commit": "self-reported", "repo_changed_paths": [], "benchmark": {"repo_status": "passed"}
        }})
        self.assertEqual(repo_collect_check_metadata([output]), {"benchmark": {"repo_status": "passed"}})
        self.assertEqual(repo_collect_check_metadata(["ok"]), {})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            repo_collect_check_metadata([
                json.dumps({"repo_metadata": {"benchmark": {"repo_status": "passed"}}}),
                json.dumps({"repo_metadata": {"benchmark": {"repo_status": "failed"}}}),
            ])

    def test_dual_preset_metadata_is_scoped_to_each_check(self):
        from agent.repo_engine.repo_executor import run_repo_checks
        from agent.repo_engine.repo_context import RepoCheckSpec
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for command in (["git", "init", "-q"], ["git", "config", "user.name", "Fixture"],
                            ["git", "config", "user.email", "fixture@example.invalid"],
                            ["git", "commit", "--allow-empty", "-qm", "fixture"]):
                subprocess.run(command, cwd=root, check=True, capture_output=True)
            checks = [RepoCheckSpec(preset, (os.sys.executable, "-c", "print(" + repr(json.dumps({
                "repo_metadata": {"benchmark": {"repo_status": "passed", "repo_elapsed_ns": elapsed}}
            })) + ")")) for preset, elapsed in (("dev", 123), ("release", 456))]
            execution = run_repo_checks(root, {"repo_id": "fixture", "repo_acceptance": ["check:dev", "check:release"]}, checks)
            self.assertTrue(execution.repo_evidence.repo_passed)
            metadata = execution.repo_evidence.repo_metadata["repo_check_metadata"]
            self.assertEqual(metadata["dev"]["benchmark"]["repo_elapsed_ns"], 123)
            self.assertEqual(metadata["release"]["benchmark"]["repo_elapsed_ns"], 456)

    def test_failed_command_does_not_supply_performance_evidence(self):
        from agent.repo_engine.repo_executor import run_repo_checks
        from agent.repo_engine.repo_context import RepoCheckSpec
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for command in (["git", "init", "-q"], ["git", "config", "user.name", "Fixture"],
                            ["git", "config", "user.email", "fixture@example.invalid"],
                            ["git", "commit", "--allow-empty", "-qm", "fixture"]):
                subprocess.run(command, cwd=root, check=True, capture_output=True)
            output = json.dumps({"repo_metadata": {"benchmark": {"repo_status": "passed"}}})
            check = RepoCheckSpec("benchmark", ("python3", "-c", "print(" + repr(output) + "); raise SystemExit(1)"))
            result = run_repo_checks(root, {"repo_id": "fixture", "repo_acceptance": ["check:benchmark"]}, [check])
            self.assertFalse(result.repo_evidence.repo_passed)
            self.assertNotIn("benchmark", result.repo_evidence.repo_metadata)

    def test_conflicting_summary_retains_raw_output_as_failed_evidence(self):
        from agent.repo_engine.repo_executor import run_repo_checks
        from agent.repo_engine.repo_context import RepoCheckSpec
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for command in (["git", "init", "-q"], ["git", "config", "user.name", "Fixture"],
                            ["git", "config", "user.email", "fixture@example.invalid"],
                            ["git", "commit", "--allow-empty", "-qm", "fixture"]):
                subprocess.run(command, cwd=root, check=True, capture_output=True)
            output = "\n".join(json.dumps({"repo_metadata": {"benchmark": {"repo_value": value}}}) for value in (1, 2))
            check = RepoCheckSpec("fixture", (os.sys.executable, "-c", "print(" + repr(output) + ")"))
            result = run_repo_checks(root, {"repo_id": "fixture", "repo_acceptance": ["check:fixture"]}, [check])
            bundle = result.repo_evidence
            self.assertFalse(bundle.repo_passed)
            self.assertIn("conflicting", bundle.repo_metadata["repo_collection_errors"][0])
            saved = json.loads(root.joinpath("agent/agent_tmp/harness/repo-evidence.json").read_text())
            self.assertEqual(saved["repo_results"][0]["repo_stdout"].strip(), output)

    def test_missing_acceptance_does_not_build_or_pass(self):
        report = self.run_fixture(name="metaflux.fixture.unrelated")
        self.assertEqual(report["repo_status"], "failed")
        self.assertIn("No CTest matches", report["repo_blocker"])
        self.assertFalse(any("--build" in command["repo_argv"] for command in report["repo_commands"]))

    def test_failed_skipped_and_disabled_tests_cannot_satisfy_acceptance(self):
        for values in ({"exit_code": 1}, {"exit_code": 77, "skip": True}, {"disabled": True}):
            with self.subTest(values=values):
                report = self.run_fixture(**values)
                self.assertEqual(report["repo_status"], "failed", report)

    def test_leaf_and_parent_integrate_without_manually_supplied_checks(self):
        from agent.repo_engine.repo_plan import save_repo_plan
        from agent.repo_engine.repo_scheduler import RepoScheduler
        from agent.repo_engine.repo_executor import execute_repo_attempt
        from agent.repo_engine.repo_integrator import RepoIntegrator
        from agent.repo_engine.repo_write_boundary import repo_boundary_command

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = Path(__file__).resolve().parents[2]
            for directory in ("repo_entry", "repo_engine"):
                shutil.copytree(source / directory, root / "agent" / directory,
                                ignore=shutil.ignore_patterns("__pycache__"))
            (root / ".gitignore").write_text("agent/agent_tmp/\ntmp/\n")
            (root / "CMakePresets.json").write_text(json.dumps({"version": 6,
                "configurePresets": [{"name": "dev", "generator": "Ninja", "binaryDir": "${sourceDir}/tmp/build/dev"},
                                     {"name": "release", "inherits": "dev", "binaryDir": "${sourceDir}/tmp/build/release"}],
                "buildPresets": [{"name": "dev", "configurePreset": "dev"}, {"name": "release", "configurePreset": "release"}]}))
            (root / "CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.25)\nproject(Fixture NONE)\nenable_testing()\n'
                + 'add_test(NAME metaflux.fixture.leaf COMMAND "' + os.sys.executable + '" -c "from pathlib import Path; assert Path(\'' + str(root / 'result.txt') + '\').read_text() == \'verified\'")\n'
                + 'add_test(NAME metaflux.fixture.parent COMMAND "' + os.sys.executable + '" -c "from pathlib import Path; assert Path(\'' + str(root / 'result.txt') + '\').read_text() == \'verified\'")\n')
            # Tests inspect the current worktree and emit synthetic, captured qualification measurements.
            receipt = "; import json; print(json.dumps({'repo_metadata': {'benchmark': {'repo_status': 'passed', 'repo_fixture': True}, 'qualification': {'repo_status': 'passed', 'repo_fixture': True}}}))"
            cmake = (root / "CMakeLists.txt").read_text().replace(str(root), "${PROJECT_SOURCE_DIR}")
            (root / "CMakeLists.txt").write_text(cmake.replace("verified'", "verified'" + receipt))
            parent = {"repo_id": "parent", "repo_title": "Parent", "repo_task_kind": "coordination",
                      "repo_risk": "release", "repo_scope": ["result.txt"], "repo_acceptance": ["check:parent"]}
            leaf = {"repo_id": "leaf", "repo_title": "Leaf", "repo_task_kind": "execution", "repo_parent_task_id": "parent",
                    "repo_risk": "release", "repo_scope": ["result.txt"], "repo_acceptance": ["check:leaf"]}
            save_repo_plan(root, {"repo_schema_version": 3, "repo_plan_revision": 1, "repo_tasks": [parent, leaf]})
            for command in (["git", "init", "-q"], ["git", "config", "user.name", "Acceptance Fixture"],
                            ["git", "config", "user.email", "checks@example.invalid"], ["git", "add", "."], ["git", "commit", "-qm", "fixture"]):
                subprocess.run(command, cwd=root, check=True, capture_output=True)
            scheduler = RepoScheduler(root)
            from agent.repo_tests.repo_fixtures import repo_fixture_self_check
            repo_fixture_self_check(root)
            scheduler.register(repo_agent_id="builder", repo_adapter="generic", repo_session_id="session", repo_capabilities=[])
            claim = scheduler.claim(repo_agent_id="builder")
            workspace = Path(claim["repo_workspace_path"])
            (workspace / "result.txt").write_text("verified")
            subprocess.run(["git", "add", "result.txt"], cwd=workspace, check=True)
            subprocess.run(["git", "commit", "-qm", "product"], cwd=workspace, check=True)
            def dispatch(root, environment, command, **kwargs):
                return subprocess.run(repo_boundary_command(command, cwd=root), cwd=root, capture_output=True, text=True, **kwargs)
            with patch.dict(os.environ, {"IN_NIX_SHELL": "pure"}), patch("agent.repo_engine.repo_executor.run_repo_in_environment", side_effect=dispatch):
                completed = execute_repo_attempt(scheduler, claim, repo_agent_id="builder", checks=resolve_repo_task_checks(claim["repo_task"]))
                self.assertEqual(completed.repo_status, "delivered", completed.to_dict())
                integrated = RepoIntegrator(scheduler).integrate_parent(repo_parent_task_id="parent")
            self.assertEqual(integrated["repo_status"], "delivered", integrated)
            for task in load_repo_plan(root)["repo_tasks"]:
                self.assertEqual(task["repo_status"], "delivered")

    def test_bandwidth_requires_all_subtests_and_enables_benchmark_targets(self):
        from agent.repo_engine.repo_policy import load_repo_acceptance_policy
        policy = load_repo_acceptance_policy("memory-bandwidth", Path(__file__).resolve().parents[3])
        report = self.run_fixture(name=policy["repo_required_tests"][0], label="check:memory-bandwidth",
                                  check_id="memory-bandwidth", policy=policy)
        self.assertEqual(report["repo_status"], "failed", report)
        self.assertIn("required acceptance tests are missing", report["repo_blocker"])
        configure = next(command["repo_argv"] for command in report["repo_commands"] if command["repo_argv"][0] == "cmake")
        self.assertIn("-DMETAFLUX_BUILD_BENCHMARKS=ON", configure)
        self.assertIn("-DMETAFLUX_BUILD_LLAMA_BACKEND=ON", configure)
        self.assertTrue(any("--client-only" in command["repo_argv"] for command in report["repo_commands"]))

    def test_bandwidth_zero_exit_and_pass_flags_do_not_supply_raw_evidence(self):
        from agent.repo_engine.repo_policy import load_repo_acceptance_policy
        policy = load_repo_acceptance_policy("memory-bandwidth", Path(__file__).resolve().parents[3])
        extra = "".join('add_test(NAME ' + name + ' COMMAND "' + os.sys.executable + '" -c "print(\'passed\')")\n'
                        for name in policy["repo_required_tests"][1:])
        report = self.run_fixture(name=policy["repo_required_tests"][0], label="check:memory-bandwidth",
                                  extra=extra, check_id="memory-bandwidth", policy=policy,
                                  metadata={"benchmark": {"repo_status": "passed"}})
        self.assertEqual(report["repo_status"], "failed", report)
        self.assertEqual(set(report["repo_selected_tests"]), set(policy["repo_required_tests"]))
        self.assertIn("bandwidth input differs", report["repo_blocker"])

    def test_runner_requires_nix(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True), \
             patch("agent.repo_entry.repo_checkctl.require_repo_execution_context"):
            report = run_repo_acceptance_check(Path(temporary), "acceptance")
        self.assertEqual(report["repo_status"], "failed")
        self.assertEqual(report["repo_commands"], [])

    def test_timeout_preserves_partial_outputs_and_digest_bound_logs(self):
        import hashlib
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict("os.environ", {"IN_NIX_SHELL": "pure"}), \
                 patch("agent.repo_entry.repo_checkctl.require_repo_execution_context"), \
                 patch("agent.repo_entry.repo_checkctl.subprocess.run",
                       side_effect=subprocess.TimeoutExpired("cmake", 1, output=b"partial output\n", stderr=b"timeout diagnostic\n")):
                report = run_repo_acceptance_check(root, "fixture")
            self.assertEqual(report["repo_status"], "failed")
            self.assertNotIn("repo_metadata", report)
            self.assertTrue(report["repo_commands"][0]["repo_timeout"])
            self.assertEqual(report["repo_commands"][0]["repo_stdout"], "partial output\n")
            artifacts = report["repo_artifacts"]
            self.assertEqual(len(artifacts), 2)
            for row in artifacts:
                self.assertEqual(hashlib.sha256((root / row["repo_path"]).read_bytes()).hexdigest(), row["repo_digest"])

    def test_run_repo_checks_records_outer_duration(self):
        from agent.repo_engine.repo_context import RepoCheckSpec
        from agent.repo_engine.repo_executor import run_repo_checks
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                            "commit", "--allow-empty", "-qm", "fixture"], cwd=root, check=True)
            task = {"repo_id": "test-task", "repo_shell_profile": "release", "repo_acceptance": []}
            checks = [RepoCheckSpec("test-check", (os.sys.executable, "-c", "import time; time.sleep(0.01)"), 60)]
            result = run_repo_checks(root, task, checks)
            self.assertEqual(len(result.repo_evidence.repo_results), 1)
            check_result = result.repo_evidence.repo_results[0]
            self.assertEqual(check_result.repo_status, "passed")
            self.assertGreater(check_result.repo_duration_ms, 0)

    def test_run_repo_checks_preserves_duration_and_outputs_on_timeout(self):
        from agent.repo_engine.repo_context import RepoCheckSpec
        from agent.repo_engine.repo_executor import run_repo_checks
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                            "commit", "--allow-empty", "-qm", "fixture"], cwd=root, check=True)
            task = {"repo_id": "test-task", "repo_shell_profile": "release", "repo_acceptance": []}
            checks = [RepoCheckSpec("test-check", ("dummy",), 60)]
            orig_run = subprocess.run
            def side_effect(*args, **kwargs):
                cmd = args[0] if args else kwargs.get("args", [])
                if cmd and isinstance(cmd, (list, tuple)) and cmd[0] == "git":
                    return orig_run(*args, **kwargs)
                raise subprocess.TimeoutExpired("dummy", 60, output="timed out stdout", stderr="timed out stderr")
            with patch("subprocess.run", side_effect=side_effect):
                result = run_repo_checks(root, task, checks)
            self.assertEqual(len(result.repo_evidence.repo_results), 1)
            check_result = result.repo_evidence.repo_results[0]
            self.assertEqual(check_result.repo_status, "timeout")
            self.assertEqual(check_result.repo_stdout, "timed out stdout")
            self.assertEqual(check_result.repo_stderr, "timed out stderr")
            self.assertGreater(check_result.repo_duration_ms, 0)

    def test_run_repo_checks_preserves_duration_and_error_on_exception(self):
        from agent.repo_engine.repo_context import RepoCheckSpec
        from agent.repo_engine.repo_executor import run_repo_checks
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                            "commit", "--allow-empty", "-qm", "fixture"], cwd=root, check=True)
            task = {"repo_id": "test-task", "repo_shell_profile": "release", "repo_acceptance": []}
            checks = [RepoCheckSpec("test-check", ("dummy",), 60)]
            orig_run = subprocess.run
            def side_effect(*args, **kwargs):
                cmd = args[0] if args else kwargs.get("args", [])
                if cmd and isinstance(cmd, (list, tuple)) and cmd[0] == "git":
                    return orig_run(*args, **kwargs)
                raise RuntimeError("simulated failure")
            with patch("subprocess.run", side_effect=side_effect):
                result = run_repo_checks(root, task, checks)
            self.assertEqual(len(result.repo_evidence.repo_results), 1)
            check_result = result.repo_evidence.repo_results[0]
            self.assertEqual(check_result.repo_status, "error")
            self.assertIn("simulated failure", check_result.repo_stderr)
            self.assertGreater(check_result.repo_duration_ms, 0)


if __name__ == "__main__":
    unittest.main()

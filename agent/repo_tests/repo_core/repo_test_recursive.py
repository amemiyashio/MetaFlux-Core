"""Project-centric recursive harness behavior."""

from __future__ import annotations

import unittest
import subprocess
import json
from pathlib import Path
import tempfile
from copy import deepcopy
from unittest.mock import patch

from agent.repo_engine.repo_decompose import RepoDecompositionError, RepoPlanPatch, apply_repo_plan_patch, decompose_repo_task, run_repo_decomposer, validate_repo_plan_patch
from agent.repo_engine.repo_environment import RepoEnvironmentError, RepoEnvironmentSpec, repo_nix_command, repo_select_shell_profile, resolve_repo_environment, validate_repo_environment
from agent.repo_engine.repo_lifecycle import repo_transition_task
from agent.repo_engine.repo_plan import RepoPlanError, repo_plan_add_task, repo_plan_view
from agent.repo_entry.repo_agentctl import _cmd_replan, _parser


def task(task_id: str, *, parent: str | None = None, kind: str = "execution", scope: list[str] | None = None, acceptance: list[str] | None = None) -> dict:
    return {
        "repo_id": task_id, "repo_title": task_id, "repo_description": task_id,
        "repo_outcome": task_id, "repo_task_kind": kind, "repo_parent_task_id": parent,
        "repo_candidate_group_id": None, "repo_priority": 0, "repo_depends_on": [],
        "repo_required_capabilities": [], "repo_scope": scope or [],
        "repo_acceptance": acceptance or [], "repo_owner": "project",
        "repo_risk": "component", "repo_shell_profile": None, "repo_status": "ready",
    }


class RecursiveHarnessTests(unittest.TestCase):
    @staticmethod
    def activation_patch(**changes) -> RepoPlanPatch:
        root = task("architecture", kind="coordination", acceptance=["check:new"])
        leaf = task("relocate", parent="architecture", scope=["runtime/"], acceptance=["check:new"])
        values = {"repo_add_tasks": (root, leaf), "repo_activate_root_task_id": "architecture",
                  "repo_plan_context": {"repo_plan_id": "architecture-plan", "repo_initiative": "architecture",
                                        "repo_work_item": "architecture-work"}}
        values.update(changes)
        return RepoPlanPatch("root", **values)

    def test_new_active_root_retains_frozen_contracts_and_reuses_scope(self) -> None:
        root = task("root", kind="coordination", acceptance=["check:old"])
        old = task("old", parent="root", scope=["runtime/"], acceptance=["check:old"])
        root["repo_status"] = old["repo_status"] = "blocked"
        plan = {"repo_plan_revision": 7, "repo_tasks": [root, old]}
        before = repo_plan_view(plan)
        patch = self.activation_patch()
        self.assertEqual(RepoPlanPatch.from_dict(patch.to_dict()), patch)
        apply_repo_plan_patch(plan, patch)
        view = repo_plan_view(plan)
        self.assertEqual(view["repo_ready_tasks"], ["relocate"])
        self.assertEqual(view["repo_decomposition_required"], [])
        self.assertEqual(view["repo_retained_root_task_ids"], ["root"])
        self.assertEqual(plan["repo_plan_id"], "architecture-plan")
        self.assertEqual(plan["repo_plan_revision"], 8)
        for previous in before["repo_tasks"]:
            retained = next(item for item in view["repo_tasks"] if item["repo_id"] == previous["repo_id"])
            self.assertTrue(retained["repo_retained"])
            self.assertEqual({key: value for key, value in retained.items() if key != "repo_retained"},
                             {key: value for key, value in previous.items() if key != "repo_retained"})

    def test_activation_cannot_change_existing_tasks_or_import_retained_results(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination"),
                               task("old", parent="root", scope=["runtime/"], acceptance=["check:old"])]}
        invalid = [self.activation_patch(repo_update_tasks=({"repo_id": "old", "repo_outcome": "changed"},)),
                   self.activation_patch(repo_remove_task_ids=("old",)),
                   self.activation_patch(repo_activate_root_task_id="root")]
        linked = self.activation_patch()
        linked.repo_add_tasks[1]["repo_depends_on"] = ["old"]
        invalid.append(linked)
        for candidate in invalid:
            with self.subTest(candidate=candidate):
                original = deepcopy(plan)
                with self.assertRaises(RepoPlanError):
                    apply_repo_plan_patch(plan, candidate)
                self.assertEqual(plan, original)

    def test_activation_keeps_active_scope_checks_and_retained_tasks_read_only(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination")]}
        valid = self.activation_patch()
        overlap = task("overlap", parent="architecture", scope=["runtime/nested/"], acceptance=["check:new"])
        with self.assertRaisesRegex(RepoPlanError, "overlap"):
            apply_repo_plan_patch(plan, self.activation_patch(repo_add_tasks=(*valid.repo_add_tasks, overlap)))
        apply_repo_plan_patch(plan, valid)
        original = deepcopy(plan)
        with self.assertRaisesRegex(RepoPlanError, "retained tasks are read-only"):
            apply_repo_plan_patch(plan, RepoPlanPatch("root", repo_update_tasks=({"repo_id": "root", "repo_title": "changed"},)))
        self.assertEqual(plan, original)
        with self.assertRaisesRegex(RepoPlanError, "coordination root"):
            repo_plan_view({**plan, "repo_active_root_task_id": "relocate"})

    def test_activation_context_and_new_root_must_be_explicit(self) -> None:
        for value in ({"repo_activate_root_task_id": "architecture"},
                      {"repo_plan_context": {"repo_plan_id": "new"}},
                      {"repo_activate_root_task_id": "architecture", "repo_plan_context": {"repo_tasks": []}}):
            with self.subTest(value=value), self.assertRaises(RepoPlanError):
                RepoPlanPatch.from_dict({"repo_parent_task_id": "root", **value})
        plan = {"repo_tasks": [task("root", kind="coordination")]}
        with self.assertRaises(RepoPlanError):
            apply_repo_plan_patch(plan, RepoPlanPatch("root", self.activation_patch().repo_add_tasks))

    def test_replan_accepts_long_inline_json_and_repository_file(self) -> None:
        document = {"repo_parent_task_id": "root", "repo_reason": "correction " * 100}
        inline = json.dumps(document)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "patch.json"
            path.write_text(inline)
            with patch("agent.repo_entry.repo_agentctl.RepoScheduler") as scheduler:
                scheduler.return_value.replan.return_value = {"repo_status": "replanned"}
                for value in (inline, "patch.json"):
                    result = _cmd_replan(root, _parser().parse_args(["replan", "--repo-patch", value]))
                    self.assertEqual(result["repo_status"], "replanned")
                    self.assertEqual(scheduler.return_value.replan.call_args.args[0].repo_reason, document["repo_reason"])

    def test_plan_view_derives_waiting_without_mutating_the_input(self) -> None:
        plan = {"repo_tasks": [
            {"repo_id": "a", "repo_title": "A"},
            {"repo_id": "b", "repo_title": "B", "repo_depends_on": ["a"]},
        ]}
        original = deepcopy(plan)
        view = repo_plan_view(plan)
        self.assertEqual(view["repo_ready_tasks"], ["a"])
        self.assertEqual(view["repo_planned_tasks"], ["b"])
        by_id = {item["repo_id"]: item for item in view["repo_tasks"]}
        self.assertTrue(by_id["a"]["repo_claimable"])
        self.assertFalse(by_id["b"]["repo_claimable"])
        self.assertEqual(by_id["b"]["repo_status"], "ready")
        self.assertEqual(by_id["b"]["repo_waiting_on"], ["a"])
        self.assertEqual(plan, original)

    def test_recursive_lifecycle_requires_each_parent_integration(self) -> None:
        plan = {"repo_tasks": [
            task("root", kind="coordination"),
            task("parent", parent="root", kind="coordination"),
            task("leaf", parent="parent"),
        ]}
        for status in ("implementing", "checking", "delivered"):
            repo_transition_task(plan, repo_task_id="leaf", repo_status=status)
        statuses = {item["repo_id"]: item["repo_status"] for item in plan["repo_tasks"]}
        self.assertEqual(statuses, {"leaf": "delivered", "parent": "checking", "root": "implementing"})
        repo_transition_task(plan, repo_task_id="parent", repo_status="delivered", repo_reason="integration")
        statuses = {item["repo_id"]: item["repo_status"] for item in plan["repo_tasks"]}
        self.assertEqual(statuses["root"], "checking")
        repo_transition_task(plan, repo_task_id="root", repo_status="delivered", repo_reason="integration")
        revision = plan["repo_plan_revision"]
        repo_transition_task(plan, repo_task_id="leaf", repo_status="delivered")
        self.assertEqual(plan["repo_plan_revision"], revision)
        self.assertTrue(all(item["repo_status"] == "delivered" for item in plan["repo_tasks"]))
        repo_transition_task(plan, repo_task_id="leaf", repo_status="ready", repo_reason="replan")
        self.assertTrue(all(item["repo_status"] == "ready" for item in plan["repo_tasks"]))

    def test_failed_decomposition_recovers_through_the_same_lifecycle(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination", acceptance=["check:a"])]}
        leaf = task("leaf", parent="parent", scope=["runtime/"], acceptance=["check:b"])
        with self.assertRaises(RepoDecompositionError):
            decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[leaf])
        leaf["repo_acceptance"] = ["check:a"]
        patch_result = decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[leaf])
        apply_repo_plan_patch(plan, patch_result)
        self.assertEqual(repo_plan_view(plan)["repo_ready_tasks"], ["leaf"])
        parent = next(item for item in plan["repo_tasks"] if item["repo_id"] == "parent")
        self.assertEqual(parent["repo_status"], "ready")
        self.assertNotIn("repo_decomposition_error", parent)

    def test_profile_selection_and_explicit_override(self) -> None:
        self.assertEqual(repo_select_shell_profile({"repo_scope": ["plugins/backend/rocm/"]}), "rocm")
        self.assertEqual(repo_select_shell_profile({"repo_scope": ["runtime/"], "repo_owner": "runtime"}), "runtime")
        self.assertEqual(repo_select_shell_profile({"repo_risk": "release"}), "release")
        self.assertEqual(repo_select_shell_profile({"repo_shell_profile": "vulkan"}), "vulkan")
        with self.assertRaises(RepoEnvironmentError):
            repo_select_shell_profile({"repo_shell_profile": "host"})

    def test_decomposition_covers_acceptance_and_recomputes_readiness(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination", acceptance=["check:a", "check:b"])]}
        a = task("a", parent="parent", scope=["runtime/"], acceptance=["check:a"])
        b = task("b", parent="parent", scope=["compiler/"], acceptance=["check:b"])
        b["repo_depends_on"] = ["a"]
        patch = decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[a, b])
        apply_repo_plan_patch(plan, patch)
        view = repo_plan_view(plan)
        self.assertEqual(view["repo_ready_tasks"], ["a"])
        self.assertEqual(view["repo_planned_tasks"], ["b"])
        self.assertTrue(all(item["repo_status"] == "ready" for item in view["repo_tasks"]))
        self.assertGreater(plan["repo_plan_revision"], 1)

    def test_parent_scope_includes_nested_children_across_owner_boundaries(self) -> None:
        plan = {"repo_tasks": [
            task("root", kind="coordination", scope=["runtime/"]),
            task("parent", parent="root", kind="coordination", scope=["plugins/compat/llama_cpp/tests/"]),
            task("leaf", parent="parent", scope=["services/metafluxd/src/"]),
        ]}
        original = deepcopy(plan)
        view = repo_plan_view(plan)
        by_id = {item["repo_id"]: item for item in view["repo_tasks"]}
        self.assertIn("services/metafluxd/src/", by_id["parent"]["repo_scope"])
        self.assertIn("services/metafluxd/src/", by_id["root"]["repo_scope"])
        self.assertIn("plugins/compat/llama_cpp/tests/", by_id["root"]["repo_scope"])
        self.assertEqual(by_id["leaf"]["repo_scope"], ["services/metafluxd/src/"])
        self.assertEqual(plan, original)

    def test_empty_coordination_node_requests_decomposition(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination")]}
        view = repo_plan_view(plan)
        self.assertEqual(view["repo_decomposition_required"], ["parent"])

    def test_reverse_order_patch_is_applied_as_one_dependency_graph(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination", acceptance=["check:root"])]}
        upstream = task("upstream", parent="root", scope=["runtime/upstream/"], acceptance=["check:root"])
        downstream = task("downstream", parent="root", scope=["runtime/downstream/"], acceptance=["check:downstream"])
        downstream["repo_depends_on"] = ["upstream"]
        apply_repo_plan_patch(plan, RepoPlanPatch("root", (downstream, upstream)))
        self.assertEqual(repo_plan_view(plan)["repo_ready_tasks"], ["upstream"])

    def test_delete_and_rewire_dependencies_is_one_atomic_patch(self) -> None:
        root = task("root", kind="coordination")
        old = task("old", parent="root", scope=["runtime/old/"], acceptance=["check:old"])
        downstream = task("downstream", parent="root", scope=["runtime/downstream/"], acceptance=["check:downstream"])
        downstream["repo_depends_on"] = ["old"]
        plan = {"repo_tasks": [root, old, downstream]}
        replacement = task("replacement", parent="root", scope=["runtime/new/"], acceptance=["check:new"])
        apply_repo_plan_patch(plan, RepoPlanPatch("root", (replacement,), ({"repo_id": "downstream", "repo_depends_on": ["replacement"]},), ("old",)))
        view = repo_plan_view(plan)
        self.assertEqual(view["repo_ready_tasks"], ["replacement"])
        self.assertNotIn("old", view["repo_chain"])

    def test_incremental_decomposition_uses_existing_acceptance_coverage(self) -> None:
        root = task("root", kind="coordination", acceptance=["check:root"])
        existing = task("existing", parent="root", scope=["runtime/existing/"], acceptance=["check:root"])
        plan = {"repo_tasks": [root, existing]}
        added = task("extra", parent="root", scope=["compiler/"], acceptance=["check:extra"])
        apply_repo_plan_patch(plan, RepoPlanPatch("root", (added,)))
        self.assertEqual(set(repo_plan_view(plan)["repo_ready_tasks"]), {"existing", "extra"})

    def test_parallel_nested_scope_overlap_with_existing_task_is_rejected(self) -> None:
        root = task("root", kind="coordination")
        existing = task("existing", parent="root", scope=["runtime/"], acceptance=["check:existing"])
        plan = {"repo_tasks": [root, existing]}
        added = task("extra", parent="root", scope=["runtime/nested/"], acceptance=["check:extra"])
        with self.assertRaisesRegex(RepoDecompositionError, "overlap"):
            validate_repo_plan_patch(plan, RepoPlanPatch("root", (added,)))

    def test_serial_tasks_can_reuse_a_scope(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination")]}
        upstream = task("upstream", parent="root", scope=["runtime/"], acceptance=["check:upstream"])
        downstream = task("downstream", parent="root", scope=["runtime/"], acceptance=["check:downstream"])
        downstream["repo_depends_on"] = ["upstream"]
        apply_repo_plan_patch(plan, RepoPlanPatch("root", (upstream, downstream)))
        self.assertEqual(repo_plan_view(plan)["repo_ready_tasks"], ["upstream"])

    def test_parent_dependency_delays_its_execution_leaves(self) -> None:
        prerequisite = task("prerequisite")
        root = task("root", kind="coordination")
        root["repo_depends_on"] = ["prerequisite"]
        leaf = task("leaf", parent="root", scope=["runtime/"], acceptance=["check:leaf"])
        plan = {"repo_tasks": [root, leaf, prerequisite]}
        self.assertEqual(repo_plan_view(plan)["repo_ready_tasks"], ["prerequisite"])
        prerequisite["repo_status"] = "delivered"
        self.assertEqual(repo_plan_view(plan)["repo_ready_tasks"], ["leaf"])

    def test_dependency_on_own_parent_is_a_scheduling_cycle(self) -> None:
        root = task("root", kind="coordination")
        leaf = task("leaf", parent="root", scope=["runtime/"], acceptance=["check:leaf"])
        leaf["repo_depends_on"] = ["root"]
        with self.assertRaisesRegex(RepoPlanError, "cycle"):
            repo_plan_view({"repo_tasks": [root, leaf]})

    def test_invalid_patch_does_not_partially_mutate_the_plan(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination")]}
        invalid = task("invalid", parent="root", scope=["runtime/"], acceptance=["check:leaf"])
        invalid["repo_priority"] = "highest"
        original = deepcopy(plan)
        with self.assertRaises(RepoPlanError):
            apply_repo_plan_patch(plan, RepoPlanPatch("root", (invalid,)))
        self.assertEqual(plan, original)

    def test_patch_is_scoped_to_the_requested_subtree(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination"), task("other", kind="coordination")]}
        outside = task("outside", parent="other", scope=["runtime/"], acceptance=["check:outside"])
        with self.assertRaisesRegex(RepoDecompositionError, "outside"):
            validate_repo_plan_patch(plan, RepoPlanPatch("root", (outside,)))

    def test_decomposition_rejects_escaping_scopes_and_unknown_shells(self) -> None:
        for changes in ({"repo_scope": ["../outside/"]}, {"repo_scope": ["/tmp/outside"]},
                        {"repo_shell_profile": "host"}, {"repo_outcome": ""}):
            with self.subTest(changes=changes):
                plan = {"repo_tasks": [task("root", kind="coordination")]}
                leaf = task("leaf", parent="root", scope=["runtime/"], acceptance=["check:leaf"])
                leaf.update(changes)
                with self.assertRaises(RepoDecompositionError):
                    validate_repo_plan_patch(plan, RepoPlanPatch("root", (leaf,)))

    @patch("agent.repo_engine.repo_decompose.resolve_repo_environment")
    @patch("agent.repo_engine.repo_decompose.run_repo_in_environment")
    def test_planner_rejects_malformed_or_empty_output_and_wrong_parent(self, run_planner, resolve_environment) -> None:
        import json
        plan = {"repo_tasks": [task("root", kind="coordination"), task("other", kind="coordination")]}
        outputs = ["not-json", "[]", json.dumps({"repo_parent_task_id": "other"}),
                   json.dumps({"repo_add_tasks": {}}), json.dumps({"repo_add_tasks": [42]}),
                   json.dumps({"repo_remove_task_ids": [[]]}), "{}"]
        original = deepcopy(plan)
        for output in outputs:
            with self.subTest(output=output):
                run_planner.return_value = subprocess.CompletedProcess(["planner"], 0, output, "")
                with self.assertRaises(RepoDecompositionError):
                    run_repo_decomposer(".", plan, repo_parent_task_id="root", repo_command=("planner",))
                self.assertEqual(plan, original)

    @patch("agent.repo_engine.repo_decompose.resolve_repo_environment")
    @patch("agent.repo_engine.repo_decompose.run_repo_in_environment")
    def test_planner_timeout_is_a_reported_decomposition_failure(self, run_planner, resolve_environment) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination")]}
        run_planner.side_effect = subprocess.TimeoutExpired(["planner"], 1)
        with self.assertRaisesRegex(RepoDecompositionError, "timed out"):
            run_repo_decomposer(".", plan, repo_parent_task_id="root", repo_command=("planner",), repo_timeout=1)

    def test_multilevel_decomposition_allows_parent_scope_to_cover_its_children(self) -> None:
        plan = {"repo_tasks": [task("root", kind="coordination", acceptance=["check:integrated"])]}
        parent = task("parent", parent="root", kind="coordination", scope=["runtime/left/", "runtime/right/"], acceptance=["check:integrated"])
        left = task("left", parent="parent", scope=["runtime/left/"], acceptance=["check:left"])
        right = task("right", parent="parent", scope=["runtime/right/"], acceptance=["check:right"])
        result = decompose_repo_task(plan, repo_parent_task_id="root", repo_tasks=[parent, left, right])
        apply_repo_plan_patch(plan, result)
        self.assertEqual(set(repo_plan_view(plan)["repo_ready_tasks"]), {"left", "right"})

    @patch("agent.repo_engine.repo_decompose.resolve_repo_environment")
    @patch("agent.repo_engine.repo_decompose.run_repo_in_environment")
    def test_planner_output_is_validated_before_becoming_a_patch(self, run_planner, resolve_environment) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination", acceptance=["check:unit"])]}
        run_planner.return_value = subprocess.CompletedProcess(
            ["planner"], 0,
            '{"repo_parent_task_id":"parent","repo_add_tasks":[{"repo_id":"leaf","repo_title":"Leaf","repo_parent_task_id":"parent","repo_task_kind":"execution","repo_scope":["runtime/"],"repo_outcome":"checked leaf","repo_acceptance":["check:unit"]}]}',
            "",
        )
        patch_result = run_repo_decomposer(
            ".",
            plan,
            repo_parent_task_id="parent",
            repo_command=("planner",),
            repo_goal={"repo_objective": "goal"},
        )
        self.assertEqual(patch_result.repo_parent_task_id, "parent")
        self.assertEqual(patch_result.repo_add_tasks[0]["repo_id"], "leaf")
        self.assertEqual(run_planner.call_args.kwargs["input_text"].find('"repo_objective": "goal"') >= 0, True)

    def test_decomposition_rejects_missing_coverage_and_scope_conflict(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination", acceptance=["check:a"])]}
        leaf = task("a", parent="parent", scope=["runtime/"], acceptance=["check:b"])
        with self.assertRaisesRegex(RepoDecompositionError, "cover"):
            decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[leaf])
        self.assertEqual(plan["repo_tasks"][0]["repo_status"], "blocked")
        plan = {"repo_tasks": [task("parent", kind="coordination", acceptance=["check:a"])]}
        leaf["repo_acceptance"] = ["check:a"]
        other = task("b", parent="parent", scope=["runtime/"], acceptance=["check:a"])
        with self.assertRaisesRegex(RepoDecompositionError, "overlap"):
            decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[leaf, other])

    def test_decomposition_rejects_empty_leaf_and_cycles(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination")]}
        leaf = task("a", parent="parent")
        with self.assertRaisesRegex(RepoDecompositionError, "lacks"):
            decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[leaf])
        leaf["repo_scope"] = ["runtime/"]
        leaf["repo_acceptance"] = ["check:a"]
        leaf["repo_depends_on"] = ["a"]
        with self.assertRaises(Exception):
            decompose_repo_task(plan, repo_parent_task_id="parent", repo_tasks=[leaf])

    def test_leaf_carries_executable_check_contract(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination")]}
        repo_plan_add_task(
            plan,
            repo_task_id="leaf",
            repo_title="Executable leaf",
            repo_parent_task_id="parent",
            repo_scope=["runtime/"],
            repo_outcome="checked leaf",
            repo_acceptance=["check:unit"],
            repo_checks=[{"repo_id": "unit", "repo_argv": ["python3", "-c", "print(1)"]}],
        )
        view = repo_plan_view(plan)
        leaf = next(item for item in view["repo_tasks"] if item["repo_id"] == "leaf")
        self.assertEqual(leaf["repo_checks"][0]["repo_id"], "unit")
        self.assertEqual(leaf["repo_checks"][0]["repo_argv"], ["python3", "-c", "print(1)"])


class EnvironmentBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Environment Test"], cwd=self.root, check=True)
        (self.root / "flake.nix").write_text("{ outputs = inputs: {}; }\n")
        (self.root / "shell.nix").write_text("{}\n")
        (self.root / "flake.lock").write_text("{}\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "Nix fixture"], cwd=self.root, check=True)
        self.environment = resolve_repo_environment(self.root, {})

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_product_commits_preserve_environment_and_command_pins_revision(self) -> None:
        (self.root / "product.txt").write_text("implementation\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "product"], cwd=self.root, check=True)
        validate_repo_environment(self.root, self.environment)
        self.assertEqual(resolve_repo_environment(self.root, {}).repo_environment_digest, self.environment.repo_environment_digest)
        command = repo_nix_command(self.root, self.environment, ["python3", "-c", "pass"])
        self.assertIn("?rev=" + self.environment.repo_flake_revision + "#default", command[2])

    def test_planner_receives_repository_paths_and_owner_guidance(self) -> None:
        import json
        project = self.root / "agent/repo_project"
        (project / "repo_owners").mkdir(parents=True)
        (project / "repo-profile.json").write_text(json.dumps({"repo_source_roots": {"services": "services/"}}))
        (project / "repo_owners/repo-runtime.json").write_text(json.dumps({
            "repo_id": "runtime", "repo_source_roots": ["runtime/", "services/metafluxd/"]}))
        source = self.root / "services/metafluxd/src/route.cpp"
        source.parent.mkdir(parents=True)
        source.write_text("// actual serving route")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        plan = {"repo_tasks": [task("root", kind="coordination")]}
        patch_document = {"repo_add_tasks": [task("leaf", parent="root",
            scope=["services/metafluxd/src/"], acceptance=["check:route"])]}
        with patch("agent.repo_engine.repo_decompose.run_repo_in_environment",
                   return_value=subprocess.CompletedProcess(["planner"], 0, json.dumps(patch_document), "")) as runner:
            run_repo_decomposer(self.root, plan, repo_parent_task_id="root", repo_command=("planner",))
        request = json.loads(runner.call_args.kwargs["input_text"])
        context = request["repo_project_context"]
        self.assertIn("services/metafluxd/src/route.cpp", context["repo_source_paths"])
        self.assertFalse(any(path.startswith("agent/") for path in context["repo_source_paths"]))
        self.assertEqual(context["repo_owners"][0]["repo_source_roots"], ["runtime/", "services/metafluxd/"])

    def test_changed_nix_inputs_and_forged_profiles_are_rejected(self) -> None:
        for filename in ("flake.nix", "flake.lock", "shell.nix", "new.nix"):
            with self.subTest(filename=filename):
                path = self.root / filename
                original = path.read_bytes() if path.exists() else None
                path.write_text("changed environment\n")
                with self.assertRaises(RepoEnvironmentError):
                    validate_repo_environment(self.root, self.environment)
                if original is None:
                    path.unlink()
                else:
                    path.write_bytes(original)
        forged = RepoEnvironmentSpec("rocm", self.environment.repo_flake_revision, self.environment.repo_environment_digest)
        with self.assertRaises(RepoEnvironmentError):
            validate_repo_environment(self.root, forged)


if __name__ == "__main__":
    unittest.main()

"""Project-centric recursive harness behavior."""

from __future__ import annotations

import unittest
import subprocess
from unittest.mock import patch

from agent.repo_engine.repo_decompose import RepoDecompositionError, apply_repo_plan_patch, decompose_repo_task, run_repo_decomposer
from agent.repo_engine.repo_environment import RepoEnvironmentError, repo_select_shell_profile
from agent.repo_engine.repo_plan import repo_plan_add_task, repo_plan_view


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

    def test_empty_coordination_node_requests_decomposition(self) -> None:
        plan = {"repo_tasks": [task("parent", kind="coordination")]}
        view = repo_plan_view(plan)
        self.assertEqual(view["repo_decomposition_required"], ["parent"])

    @patch("agent.repo_engine.repo_decompose.run_repo_in_environment")
    def test_planner_output_is_validated_before_becoming_a_patch(self, run_planner) -> None:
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


if __name__ == "__main__":
    unittest.main()

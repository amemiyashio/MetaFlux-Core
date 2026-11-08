"""Tests for executable plan CRUD and dependency-chain recomputation."""

from __future__ import annotations

import copy
from agent.repo_engine.repo_lifecycle import repo_transition_task
from pathlib import Path
import unittest

from agent.repo_engine.repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_remove_task,
    repo_plan_update_task,
    repo_plan_view,
)


class RepoPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = load_repo_plan(Path(__file__).resolve().parents[3])
        # This regression owns the retained serving contract. Supplemental
        # documentation and later objectives have independent scheduling tests.
        self.serving_retained = self.plan.get("repo_active_root_task_id") not in {None, "goal-serving"}
        serving_ids = {
            "goal-serving", "task-kfd-driver-repair", "task-aql-chain", "task-serving-baseline",
            "task-w4a16-route", "task-performance-contracts", "task-bandwidth-maximize",
            "task-driver-decode", "task-driver-coherence", "task-driver-replay", "task-driver-residency",
            "task-compute-maximize", "task-compute-kernels", "task-swiglu-fusion", "task-serving-qualification",
        }
        self.plan["repo_tasks"] = [task for task in self.plan["repo_tasks"] if task["repo_id"] in serving_ids]
        self.plan.pop("repo_active_root_task_id", None)
        # Exercise graph behavior independently of live product advancement.
        for task in self.plan["repo_tasks"]:
            task["repo_status"] = "ready"

    def test_current_plan_unlocks_leaves_then_requires_parent_integration(self) -> None:
        tasks = {item["repo_id"]: item for item in self.plan["repo_tasks"]}
        sequence = [
            "task-kfd-driver-repair",
            "task-aql-chain",
            "task-serving-baseline",
            "task-w4a16-route",
            "task-performance-contracts",
            "task-bandwidth-maximize",
            "task-driver-coherence",
            "task-driver-replay",
            "task-driver-residency",
        ]
        for task_id in sequence:
            with self.subTest(task_id=task_id):
                self.assertEqual(repo_plan_view(self.plan)["repo_ready_tasks"], [task_id])
                tasks[task_id]["repo_status"] = "delivered"
        # Driver children still require their parent's checked integration.
        self.assertEqual(repo_plan_view(self.plan)["repo_ready_tasks"], [])
        tasks["task-driver-decode"]["repo_status"] = "delivered"
        for task_id in ("task-compute-kernels", "task-swiglu-fusion"):
            with self.subTest(task_id=task_id):
                self.assertEqual(repo_plan_view(self.plan)["repo_ready_tasks"], [task_id])
                tasks[task_id]["repo_status"] = "delivered"
        # Child completion does not discharge the compute parent's integration.
        self.assertEqual(repo_plan_view(self.plan)["repo_ready_tasks"], [])
        tasks["task-compute-maximize"]["repo_status"] = "delivered"
        self.assertEqual(repo_plan_view(self.plan)["repo_ready_tasks"], ["task-serving-qualification"])
        self.assertEqual(tasks["goal-serving"]["repo_status"], "ready")

    def test_product_plan_uses_actual_client_route_and_replays_as_valid_patch(self) -> None:
        from agent.repo_engine.repo_decompose import RepoPlanPatch, validate_repo_plan_patch
        tasks = {item["repo_id"]: item for item in self.plan["repo_tasks"]}
        self.assertIn("plugins/compat/llama_cpp/src/", tasks["task-w4a16-route"]["repo_scope"])
        self.assertNotIn("runtime/", tasks["task-w4a16-route"]["repo_scope"])
        self.assertEqual(tasks["task-w4a16-route"]["repo_depends_on"], ["task-serving-baseline"])
        bandwidth = tasks["task-bandwidth-maximize"]
        self.assertEqual(bandwidth["repo_depends_on"], ["task-w4a16-route", "task-performance-contracts"])
        self.assertEqual(tasks["task-performance-contracts"]["repo_depends_on"], ["task-w4a16-route"])
        self.assertEqual(tasks["task-compute-maximize"]["repo_task_kind"], "coordination")
        self.assertEqual(tasks["task-compute-maximize"]["repo_depends_on"], ["task-driver-decode"])
        self.assertEqual(tasks["task-driver-decode"]["repo_depends_on"], ["task-bandwidth-maximize"])
        self.assertEqual(tasks["task-driver-decode"]["repo_task_kind"], "coordination")
        for task_id, dependencies in (
            ("task-driver-coherence", []),
            ("task-driver-replay", ["task-driver-coherence"]),
            ("task-driver-residency", ["task-driver-replay"]),
        ):
            self.assertEqual(tasks[task_id]["repo_parent_task_id"], "task-driver-decode")
            self.assertEqual(tasks[task_id]["repo_depends_on"], dependencies)
        self.assertEqual(tasks["task-compute-kernels"]["repo_parent_task_id"], "task-compute-maximize")
        self.assertEqual(tasks["task-swiglu-fusion"]["repo_parent_task_id"], "task-compute-maximize")
        self.assertEqual(tasks["task-swiglu-fusion"]["repo_depends_on"], ["task-compute-kernels"])
        self.assertEqual(tasks["task-serving-qualification"]["repo_depends_on"], ["task-compute-maximize"])
        self.assertLess(bandwidth["repo_priority"], tasks["task-serving-baseline"]["repo_priority"])
        self.assertEqual(bandwidth["repo_shell_profile"], "rocm")
        self.assertEqual(bandwidth["repo_acceptance"],
                         ["check:serving-baseline", "check:memory-bandwidth", "check:w4a16-route"])
        self.assertIn("check:memory-bandwidth", tasks["task-serving-qualification"]["repo_acceptance"])
        # W4 unlocks the contract task; tuning remains gated by its delivery.
        progressed = copy.deepcopy(self.plan)
        progressed_tasks = {item["repo_id"]: item for item in progressed["repo_tasks"]}
        progressed_tasks["task-w4a16-route"]["repo_status"] = "delivered"
        self.assertEqual(set(repo_plan_view(progressed)["repo_ready_tasks"]),
                         {"task-kfd-driver-repair", "task-performance-contracts"})
        progressed_tasks["task-performance-contracts"]["repo_status"] = "delivered"
        self.assertEqual(set(repo_plan_view(progressed)["repo_ready_tasks"]),
                         {"task-kfd-driver-repair", "task-bandwidth-maximize"})
        self.assertIn("task-driver-decode", next(item for item in repo_plan_view(self.plan)["repo_tasks"]
                      if item["repo_id"] == "task-compute-kernels")["repo_waiting_on"])
        for task_id in ("task-bandwidth-maximize", "task-compute-kernels", "task-swiglu-fusion"):
            self.assertFalse(any(path.startswith("agent/") for path in tasks[task_id]["repo_scope"]))
        self.assertEqual(tasks["task-serving-baseline"]["repo_priority"], 100)
        root = Path(__file__).resolve().parents[3]
        queue_paths = tasks["task-aql-chain"]["repo_scope"]
        self.assertIn("services/metafluxd/src/amdgpu_rdna3_kfd_direct_execution.cpp", queue_paths)
        for item in tasks.values():
            for path in item["repo_scope"]:
                # New product paths can exist only on an unintegrated task branch.
                # Their owning repository root must already exist on main.
                if not self.serving_retained:
                    self.assertTrue((root / Path(path).parts[0]).exists(), path)
        for item in tasks.values():
            self.assertTrue(set(item["repo_scope"]) <= set(tasks["goal-serving"]["repo_scope"]))
        # Exercise normal replan checks: shared files need ordering, not waived conflicts.
        validate_repo_plan_patch(self.plan, RepoPlanPatch("goal-serving", repo_update_tasks=tuple(
            {"repo_id": item["repo_id"], "repo_scope": item["repo_scope"]}
            for item in tasks.values()
        )))

    def test_loaded_plan_rejects_escaping_scope(self) -> None:
        plan = copy.deepcopy(self.plan)
        plan["repo_tasks"][1]["repo_scope"] = ["../outside/"]
        with self.assertRaisesRegex(RepoPlanError, "invalid repo_scope"):
            repo_plan_view(plan)

    def test_add_update_and_remove_recompute_plan(self) -> None:
        plan = copy.deepcopy(self.plan)
        repo_plan_add_task(plan, repo_task_id="task-extra", repo_title="Extra task", repo_depends_on=["task-serving-qualification"])
        self.assertEqual(repo_plan_view(plan)["repo_chain"][-1], "task-extra")
        repo_plan_update_task(plan, repo_task_id="task-extra", repo_title="Updated extra task", repo_depends_on=[])
        self.assertEqual(repo_plan_view(plan)["repo_ready_tasks"][-1], "task-extra")
        with self.assertRaisesRegex(RepoPlanError, "has dependents"):
            repo_plan_remove_task(plan, repo_task_id="task-aql-chain")
        repo_plan_remove_task(plan, repo_task_id="task-aql-chain", repo_detach_dependents=True)
        self.assertNotIn("task-aql-chain", repo_plan_view(plan)["repo_chain"])

    def test_invalid_dependency_is_rejected(self) -> None:
        plan = copy.deepcopy(self.plan)
        with self.assertRaisesRegex(RepoPlanError, "dependency cycle"):
            repo_plan_update_task(plan, repo_task_id="task-w4a16-route", repo_depends_on=["task-serving-qualification"])

    def test_plan_status_changes_follow_the_runtime_lifecycle(self) -> None:
        plan = copy.deepcopy(self.plan)
        repo_transition_task(plan, repo_task_id="task-serving-baseline", repo_status="implementing")
        task = next(item for item in repo_plan_view(plan)["repo_tasks"] if item["repo_id"] == "task-serving-baseline")
        self.assertEqual(task["repo_status"], "implementing")
        repo_transition_task(plan, repo_task_id="task-serving-baseline", repo_status="checking")
        repo_transition_task(plan, repo_task_id="task-serving-baseline", repo_status="delivered")
        view = repo_plan_view(plan)
        task = next(item for item in view["repo_tasks"] if item["repo_id"] == "task-serving-baseline")
        self.assertEqual(task["repo_status"], "delivered")
        self.assertEqual(view["repo_ready_tasks"], ["task-kfd-driver-repair", "task-w4a16-route"])
        with self.assertRaisesRegex(RepoPlanError, "unknown repo plan status"):
            repo_transition_task(plan, repo_task_id="task-serving-baseline", repo_status="completed")

    def test_parent_must_be_coordination_and_structure_freezes_after_start(self) -> None:
        plan = copy.deepcopy(self.plan)
        with self.assertRaisesRegex(RepoPlanError, "parent must be a coordination task"):
            repo_plan_add_task(plan, repo_task_id="child-invalid", repo_title="Invalid", repo_parent_task_id="task-w4a16-route")
        plan = copy.deepcopy(self.plan)
        repo_transition_task(plan, repo_task_id="task-w4a16-route", repo_status="implementing")
        with self.assertRaisesRegex(RepoPlanError, "cannot change task structure"):
            repo_plan_update_task(plan, repo_task_id="task-w4a16-route", repo_task_kind="coordination")

    def test_candidate_group_cannot_span_parents(self) -> None:
        plan = copy.deepcopy(self.plan)
        repo_plan_add_task(plan, repo_task_id="parent-a", repo_title="Parent A", repo_task_kind="coordination")
        repo_plan_add_task(plan, repo_task_id="parent-b", repo_title="Parent B", repo_task_kind="coordination")
        repo_plan_add_task(plan, repo_task_id="candidate-a", repo_title="Candidate A", repo_parent_task_id="parent-a", repo_candidate_group_id="group-x", repo_scope=["runtime/"], repo_outcome="candidate A", repo_acceptance=["check:a"])
        with self.assertRaisesRegex(RepoPlanError, "spans multiple parents"):
            repo_plan_add_task(plan, repo_task_id="candidate-b", repo_title="Candidate B", repo_parent_task_id="parent-b", repo_candidate_group_id="group-x", repo_scope=["runtime/"], repo_outcome="candidate B", repo_acceptance=["check:b"])


if __name__ == "__main__":
    unittest.main()

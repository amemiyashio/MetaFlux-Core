"""Tests for executable plan CRUD and dependency-chain recomputation."""

from __future__ import annotations

import copy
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

    def test_current_plan_has_stable_chain_and_ready_roots(self) -> None:
        view = repo_plan_view(self.plan)
        self.assertEqual(view["repo_chain"], [
            "task-w4a16-route",
            "task-swiglu-fusion",
            "task-aql-chain",
            "task-serving-qualification",
        ])
        self.assertEqual(view["repo_ready_tasks"], ["task-w4a16-route", "task-swiglu-fusion"])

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


if __name__ == "__main__":
    unittest.main()

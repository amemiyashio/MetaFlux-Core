#!/usr/bin/env python3
"""Focused repo_checks for the rebuilt project profile and workflow contracts."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "repo_project"
WORKFLOWS = ROOT / "repo_workflows"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain an object")
    return value


class ProjectContractTests(unittest.TestCase):
    def test_goal_separates_release_initiative_work_item_and_execution(self) -> None:
        goal = read_json(ROOT / "repo-goal.json")
        goal_schema = read_json(ROOT / "repo_schemas" / "repo-goal.schema.json")
        self.assertEqual(goal_schema["properties"]["repo_schema_version"]["const"], 5)
        self.assertEqual(set(goal_schema["required"]), {
            "repo_schema_version",
            "repo_objective",
            "repo_release",
            "repo_initiative",
            "repo_work_items",
            "repo_execution",
        })
        self.assertEqual(goal["repo_schema_version"], 5)
        release = goal["repo_release"]
        self.assertEqual(release["repo_milestone"], "milestone-0.1.8.0")
        self.assertEqual(release["repo_status"], "deferred")
        initiative = goal["repo_initiative"]
        self.assertEqual(initiative["repo_status"], "planned")
        work_items = goal["repo_work_items"]
        self.assertEqual(len(work_items), 1)
        work_item = work_items[0]
        self.assertEqual(work_item["repo_initiative"], initiative["repo_id"])
        self.assertEqual(work_item["repo_status"], "planned")
        self.assertEqual(work_item["repo_progress"], {
            "repo_iterations_completed": 0,
            "repo_iterations_total": 1,
            "repo_acceptance_completed": 0,
            "repo_acceptance_total": 3,
        })
        execution = goal["repo_execution"]
        self.assertIsNone(execution["repo_active_task"])
        self.assertEqual(execution["repo_next_action"], "start-task")

    def test_executable_plan_has_schema_and_goal_identity(self) -> None:
        plan = read_json(PROJECT / "repo-plan.json")
        schema = read_json(ROOT / "repo_schemas" / "repo-plan.schema.json")
        self.assertEqual(plan["repo_schema_version"], schema["properties"]["repo_schema_version"]["const"])
        self.assertEqual(plan["repo_initiative"], "initiative-high-throughput-serving")
        self.assertEqual(plan["repo_work_item"], "work-item-high-throughput-serving-0001")
        self.assertEqual(len(plan["repo_tasks"]), 4)

    def test_profile_points_to_single_goal_and_public_flow(self) -> None:
        profile = read_json(PROJECT / "repo-profile.json")
        self.assertEqual(profile["repo_authority"]["repo_objective"], "../repo-goal.json")
        self.assertEqual(profile["repo_default_flow"], ["orient", "implement", "verify", "challenge", "deliver"])
        self.assertEqual(profile["repo_repair_flow"], ["repair", "implement"])
        self.assertEqual(profile["repo_recovery_flow"], ["recover", "implement"])
        self.assertTrue(profile["repo_rules"]["repo_one_next_action"])

    def test_risk_profiles_reference_only_declared_workflows(self) -> None:
        profiles = read_json(PROJECT / "repo-risk-profiles.json")["repo_profiles"]
        declared = {path.name.removeprefix("repo_") for path in WORKFLOWS.iterdir() if path.is_dir()}
        self.assertEqual({"orient", "implement", "verify", "challenge", "deliver", "repair", "recover"}, declared)
        for profile in profiles.values():
            self.assertIn("repo_required_checks", profile)
            self.assertIn("repo_challenge", profile)
            self.assertIn("repo_delivery_evidence", profile)

    def test_owner_cards_have_scope_and_evidence(self) -> None:
        cards = sorted((PROJECT / "repo_owners").glob("*.json"))
        self.assertGreaterEqual(len(cards), 6)
        for path in cards:
            card = read_json(path)
            self.assertEqual(card["repo_id"], path.stem.removeprefix("repo-"))
            self.assertTrue(card["repo_source_roots"])
            self.assertTrue(card["repo_required_checks"])
            self.assertTrue(card["repo_evidence"])

    def test_removed_lifecycle_vocabulary_stays_out_of_contracts(self) -> None:
        legacy = re.compile(r"\b(?:prepared|reviewed|verified|waiting[-_ ]for[-_ ]context)\b", re.IGNORECASE)
        paths = [
            ROOT / "repo-manifest.json",
            PROJECT / "repo-profile.json",
            ROOT / "repo_schemas" / "repo-state.schema.json",
            ROOT / "repo_adapters" / "repo-contract.json",
            *sorted((ROOT / "repo_workflows").glob("*/repo-contract.json")),
        ]
        for path in paths:
            self.assertIsNone(legacy.search(path.read_text(encoding="utf-8")), path)


class WorkflowContractTests(unittest.TestCase):
    def test_each_workflow_has_one_purpose_and_one_next_action_per_outcome(self) -> None:
        expected = {"orient", "implement", "verify", "challenge", "deliver", "repair", "recover"}
        for workflow_id in expected:
            contract = read_json(WORKFLOWS / f"repo_{workflow_id}" / "repo-contract.json")
            self.assertEqual(contract["repo_id"], workflow_id)
            self.assertTrue(contract["repo_purpose"])
            outcomes = [value for key, value in contract.items() if key in {"repo_next", "repo_pass", "repo_repair", "repo_blocked", "repo_resume"}]
            self.assertTrue(outcomes, workflow_id)
            for outcome in outcomes:
                self.assertIsInstance(outcome["repo_next_action"], str)
                self.assertTrue(outcome["repo_next_action"])

    def test_public_workflow_order_is_unambiguous(self) -> None:
        expected_actions = {
            "orient": "start-implementation",
            "implement": "run-declared-checks",
            "verify": "run-quality-challenge",
            "challenge": "create-delivery",
        }
        for current, expected_action in expected_actions.items():
            contract = read_json(WORKFLOWS / f"repo_{current}" / "repo-contract.json")
            next_actions = [value["repo_next_action"] for key, value in contract.items() if key in {"repo_next", "repo_pass"}]
            self.assertTrue(next_actions, current)
            self.assertIn(expected_action, next_actions)


if __name__ == "__main__":
    unittest.main()

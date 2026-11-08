#!/usr/bin/env python3
"""Focused repo_checks for the rebuilt project profile and workflow contracts."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "repo_project"
from agent.repo_entry.repo_agentctl import _parser
from agent.repo_engine.repo_lifecycle import REPO_LIFECYCLE_STATUSES


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain an object")
    return value


class ProjectContractTests(unittest.TestCase):
    def test_goal_contains_product_release_initiative_and_work_item(self) -> None:
        goal = read_json(ROOT / "repo-goal.json")
        goal_schema = read_json(ROOT / "repo_schemas" / "repo-goal.schema.json")
        self.assertEqual(goal_schema["properties"]["repo_schema_version"]["const"], 6)
        self.assertEqual(set(goal_schema["required"]), {
            "repo_schema_version",
            "repo_objective",
            "repo_release",
            "repo_initiative",
            "repo_work_items",
        })
        self.assertEqual(goal["repo_schema_version"], 6)
        release = goal["repo_release"]
        self.assertEqual(release["repo_milestone"], "milestone-0.1.8.0")
        self.assertEqual(release["repo_status"], "deferred")
        initiative = goal["repo_initiative"]
        work_items = goal["repo_work_items"]
        from jsonschema import Draft202012Validator
        Draft202012Validator(goal_schema).validate(goal)
        active_items = {item["repo_id"]: item for item in work_items
                        if item["repo_id"] in initiative["repo_work_items"]}
        self.assertEqual(set(active_items), set(initiative["repo_work_items"]))
        for work_item in active_items.values():
            self.assertEqual(work_item["repo_initiative"], initiative["repo_id"])
        for work_item in work_items:
            self.assertNotIn("repo_progress", work_item)
        self.assertNotIn("repo_execution", goal)

    def test_executable_plan_has_schema_and_goal_identity(self) -> None:
        plan = read_json(PROJECT / "repo-plan.json")
        schema = read_json(ROOT / "repo_schemas" / "repo-plan.schema.json")
        self.assertEqual(plan["repo_schema_version"], schema["properties"]["repo_schema_version"]["const"])
        goal = read_json(ROOT / "repo-goal.json")
        self.assertEqual(plan["repo_initiative"], goal["repo_initiative"]["repo_id"])
        self.assertIn(plan["repo_work_item"], goal["repo_initiative"]["repo_work_items"])
        from jsonschema import Draft202012Validator
        from agent.repo_engine.repo_plan import repo_plan_view
        Draft202012Validator(schema).validate(plan)
        view = repo_plan_view(plan)
        execution_ids = {task["repo_id"] for task in plan["repo_tasks"] if task["repo_task_kind"] == "execution"}
        self.assertTrue(execution_ids)
        self.assertLessEqual(set(view["repo_ready_tasks"]), execution_ids)
        self.assertEqual(len(view["repo_chain"]), len({item["repo_id"] for item in plan["repo_tasks"]}))

    def test_profile_points_to_single_goal_and_public_flow(self) -> None:
        profile = read_json(PROJECT / "repo-profile.json")
        self.assertEqual(profile["repo_authority"]["repo_objective"], "../repo-goal.json")
        self.assertTrue(profile["repo_rules"]["repo_one_next_action"])

    def test_risk_profiles_declare_challenge_and_verification_guidance(self) -> None:
        profiles = read_json(PROJECT / "repo-risk-profiles.json")["repo_profiles"]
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
            ROOT / "repo_adapters" / "repo-contract.json",
        ]
        for path in paths:
            self.assertIsNone(legacy.search(path.read_text(encoding="utf-8")), path)


class OperationContractTests(unittest.TestCase):
    def test_public_operations_and_lifecycle_have_one_executable_definition(self) -> None:
        commands = next(action.choices for action in _parser()._actions if action.dest == "command")
        self.assertEqual(set(commands), {"inspect", "self-check", "review", "run", "handoff", "settle", "replan", "deliver"})
        self.assertEqual(REPO_LIFECYCLE_STATUSES, {"ready", "implementing", "checking", "blocked", "delivered"})


if __name__ == "__main__":
    unittest.main()

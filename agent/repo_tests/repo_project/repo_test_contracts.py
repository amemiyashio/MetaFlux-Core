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
        self.assertEqual(execution["repo_next_action"], "run")

    def test_executable_plan_has_schema_and_goal_identity(self) -> None:
        plan = read_json(PROJECT / "repo-plan.json")
        schema = read_json(ROOT / "repo_schemas" / "repo-plan.schema.json")
        self.assertEqual(plan["repo_schema_version"], schema["properties"]["repo_schema_version"]["const"])
        self.assertEqual(plan["repo_initiative"], "initiative-high-throughput-serving")
        self.assertEqual(plan["repo_work_item"], "work-item-high-throughput-serving-0001")
        self.assertEqual(len(plan["repo_tasks"]), 5)

    def test_profile_points_to_single_goal_and_public_flow(self) -> None:
        profile = read_json(PROJECT / "repo-profile.json")
        self.assertEqual(profile["repo_authority"]["repo_objective"], "../repo-goal.json")
        self.assertEqual(profile["repo_default_flow"], ["inspect", "run", "settle", "deliver"])
        self.assertTrue(profile["repo_rules"]["repo_one_next_action"])

    def test_risk_profiles_reference_the_single_operation_contract(self) -> None:
        profiles = read_json(PROJECT / "repo-risk-profiles.json")["repo_profiles"]
        operations = read_json(WORKFLOWS / "repo-operations.json")
        self.assertEqual(operations["repo_public_operations"], ["inspect", "run", "handoff", "settle", "replan", "deliver"])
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
            WORKFLOWS / "repo-operations.json",
        ]
        for path in paths:
            self.assertIsNone(legacy.search(path.read_text(encoding="utf-8")), path)


class WorkflowContractTests(unittest.TestCase):
    def test_single_operation_contract_is_complete(self) -> None:
        contract = read_json(WORKFLOWS / "repo-operations.json")
        self.assertEqual(contract["repo_id"], "operations")
        self.assertEqual(contract["repo_public_operations"], ["inspect", "run", "handoff", "settle", "replan", "deliver"])
        self.assertEqual(contract["repo_lifecycle"], ["ready", "implementing", "checking", "blocked", "delivered"])
        self.assertTrue(contract["repo_rules"])


if __name__ == "__main__":
    unittest.main()

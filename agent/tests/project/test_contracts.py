#!/usr/bin/env python3
"""Focused checks for the rebuilt project profile and workflow contracts."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "project"
WORKFLOWS = ROOT / "workflows"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain an object")
    return value


class ProjectContractTests(unittest.TestCase):
    def test_profile_points_to_single_goal_and_public_flow(self) -> None:
        profile = read_json(PROJECT / "profile.json")
        self.assertEqual(profile["authority"]["objective"], "../goal.json")
        self.assertEqual(profile["default_flow"], ["orient", "implement", "verify", "challenge", "deliver"])
        self.assertEqual(profile["repair_flow"], ["repair", "implement"])
        self.assertEqual(profile["recovery_flow"], ["recover", "implement"])
        self.assertTrue(profile["rules"]["one_next_action"])

    def test_risk_profiles_reference_only_declared_workflows(self) -> None:
        profiles = read_json(PROJECT / "risk-profiles.json")["profiles"]
        declared = {path.name for path in WORKFLOWS.iterdir() if path.is_dir()}
        self.assertEqual({"orient", "implement", "verify", "challenge", "deliver", "repair", "recover"}, declared)
        for profile in profiles.values():
            self.assertIn("required_checks", profile)
            self.assertIn("challenge", profile)
            self.assertIn("delivery_evidence", profile)

    def test_owner_cards_have_scope_and_evidence(self) -> None:
        cards = sorted((PROJECT / "owners").glob("*.json"))
        self.assertGreaterEqual(len(cards), 6)
        for path in cards:
            card = read_json(path)
            self.assertEqual(card["id"], path.stem)
            self.assertTrue(card["source_roots"])
            self.assertTrue(card["required_checks"])
            self.assertTrue(card["evidence"])

    def test_removed_lifecycle_vocabulary_stays_out_of_contracts(self) -> None:
        legacy = re.compile(r"\b(?:prepared|reviewed|verified|waiting[-_ ]for[-_ ]context)\b", re.IGNORECASE)
        paths = [
            ROOT / "manifest.json",
            PROJECT / "profile.json",
            ROOT / "schemas" / "state.schema.json",
            ROOT / "adapters" / "contract.json",
            *sorted((ROOT / "workflows").glob("*/contract.json")),
        ]
        for path in paths:
            self.assertIsNone(legacy.search(path.read_text(encoding="utf-8")), path)


class WorkflowContractTests(unittest.TestCase):
    def test_each_workflow_has_one_purpose_and_one_next_action_per_outcome(self) -> None:
        expected = {"orient", "implement", "verify", "challenge", "deliver", "repair", "recover"}
        for workflow_id in expected:
            contract = read_json(WORKFLOWS / workflow_id / "contract.json")
            self.assertEqual(contract["id"], workflow_id)
            self.assertTrue(contract["purpose"])
            outcomes = [value for key, value in contract.items() if key in {"next", "pass", "repair", "blocked", "resume"}]
            self.assertTrue(outcomes, workflow_id)
            for outcome in outcomes:
                self.assertIsInstance(outcome["next_action"], str)
                self.assertTrue(outcome["next_action"])

    def test_public_workflow_order_is_unambiguous(self) -> None:
        expected_actions = {
            "orient": "start-implementation",
            "implement": "run-declared-checks",
            "verify": "run-quality-challenge",
            "challenge": "create-delivery",
        }
        for current, expected_action in expected_actions.items():
            contract = read_json(WORKFLOWS / current / "contract.json")
            next_actions = [value["next_action"] for key, value in contract.items() if key in {"next", "pass"}]
            self.assertTrue(next_actions, current)
            self.assertIn(expected_action, next_actions)


if __name__ == "__main__":
    unittest.main()

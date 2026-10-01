#!/usr/bin/env python3
"""Conformance checks for host adapters."""

from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ROOT / "adapters"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain an object")
    return value


class AdapterContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = read_json(ADAPTERS / "contract.json")
        cls.adapters = [
            read_json(path / "adapter.json")
            for path in sorted(ADAPTERS.iterdir())
            if path.is_dir()
        ]

    def test_host_adapters_cover_the_same_normalized_events(self) -> None:
        expected = set(self.contract["normalized_events"])
        self.assertEqual({"generic", "codex", "claude", "zcode"}, {item["id"] for item in self.adapters})
        for adapter in self.adapters:
            self.assertEqual(set(adapter["events"]), expected, adapter["id"])
            self.assertEqual(adapter["protocol_version"], self.contract["protocol_version"])

    def test_lifecycle_contract_has_one_action_for_each_event(self) -> None:
        events = set(self.contract["normalized_events"])
        self.assertEqual(set(self.contract["lifecycle"]), events)
        for event, mapping in self.contract["lifecycle"].items():
            self.assertTrue(mapping["action"], event)
            self.assertEqual(mapping["next_action_field"], "next_action")

    def test_adapters_only_map_transport_fields(self) -> None:
        forbidden = {"owner_policy", "risk_policy", "acceptance_state", "goal_update"}
        for adapter in self.adapters:
            self.assertTrue(set(adapter["input_mapping"]).issubset({"event", "payload", "request_id"}))
            self.assertTrue(set(adapter["output_mapping"]).issubset({"status", "next_action", "payload", "diagnostics"}))
            self.assertTrue(forbidden.isdisjoint(adapter))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Conformance checks for host adapters."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator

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
            if path.is_dir() and (path / "adapter.json").is_file()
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

    def test_adapter_documents_match_the_declared_schema_shape(self) -> None:
        schema = read_json(ROOT / "schemas" / "adapter.schema.json")
        properties = set(schema["properties"])
        required = set(schema["required"])
        for adapter in self.adapters:
            self.assertTrue(required.issubset(adapter), adapter["id"])
            self.assertTrue(set(adapter).issubset(properties), adapter["id"])
            self.assertEqual(set(adapter["input_mapping"]), {"event", "payload", "request_id"})
            self.assertEqual(set(adapter["output_mapping"]), {"status", "next_action", "payload", "diagnostics"})

    def test_tracked_host_hooks_select_the_declared_adapter(self) -> None:
        hooks = {
            ".codex/hooks.json": "codex",
            ".claude/settings.json": "claude",
        }
        for relative, adapter_id in hooks.items():
            text = (ROOT.parent / relative).read_text(encoding="utf-8")
            self.assertIn(f"AGENT_HARNESS_ADAPTER={adapter_id}", text, relative)

    def test_adapter_documents_satisfy_semantic_schema(self) -> None:
        schema = read_json(ROOT / "schemas" / "adapter.schema.json")
        validator = Draft202012Validator(schema)
        for adapter in self.adapters:
            errors = list(validator.iter_errors(adapter))
            self.assertEqual([], errors, adapter["id"])


if __name__ == "__main__":
    unittest.main()

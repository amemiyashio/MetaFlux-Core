#!/usr/bin/env python3
"""Focused tests for the new harness core."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.engine.context import CheckSpec, ContextError, TaskContext, context_from_dict
from agent.engine.diagnostics import Finding, next_action
from agent.engine.evidence import CheckResult, aggregate_evidence, evidence_from_dict
from agent.engine.git_guard import within_scope
from agent.engine.state import WorkState, initial_state
from agent.engine.transitions import TransitionError, transition


class ContextTests(unittest.TestCase):
    def test_context_round_trip_and_scope_rejects_escape(self) -> None:
        context = TaskContext(
            objective="Add a focused runtime check",
            success_conditions=("The focused check passes",),
            scope=("runtime/",),
            owner="runtime",
            checks=(CheckSpec("unit", ("python", "-c", "pass")),),
        )
        self.assertEqual(context_from_dict(context.to_dict()), context)
        with self.assertRaises(ContextError):
            context_from_dict({"objective": "x", "success_conditions": ["pass"], "scope": ["../outside"]})
        with self.assertRaises(ContextError):
            context_from_dict({
                "objective": "x",
                "success_conditions": ["pass"],
                "scope": ["runtime/"],
                "checks": [{"id": "unit", "argv": ["python3", "-c", "pass"]}],
                "metadata": [],
            })


class TransitionTests(unittest.TestCase):
    def test_valid_path_is_explicit(self) -> None:
        state = initial_state(objective="x", scope=(), owner="project", task_id="task-1")
        self.assertEqual(state.status, "ready")
        transition(state, "start")
        self.assertEqual((state.status, state.next_action), ("implementing", "run-checks"))
        transition(state, "begin-check")
        self.assertEqual((state.status, state.next_action), ("checking", "challenge"))
        transition(state, "challenge-pass")
        self.assertEqual((state.status, state.next_action), ("checking", "deliver"))
        transition(state, "deliver")
        self.assertEqual((state.status, state.next_action), ("delivered", "done"))

    def test_invalid_transitions_are_rejected(self) -> None:
        state = initial_state(objective="x", scope=(), owner="project", task_id="task-1")
        with self.assertRaises(TransitionError):
            transition(state, "deliver")
        transition(state, "start")
        with self.assertRaises(TransitionError):
            transition(state, "deliver")

    def test_blocking_finding_requires_repair(self) -> None:
        state = WorkState("checking", "x", (), "project", "task-1", challenge_complete=False)
        state.findings = [Finding(
            "F-1",
            "blocking",
            "correctness",
            "broken",
            evidence=("evidence.results[unit]",),
            remediation="Fix the failing unit check.",
        )]
        with self.assertRaises(TransitionError):
            transition(state, "deliver")
        transition(state, "challenge-fail")
        self.assertEqual((state.status, state.next_action), ("repair-required", "repair-findings"))

    def test_next_action_is_one_deterministic_string(self) -> None:
        actions = [next_action(status) for status in ("ready", "implementing", "checking", "repair-required", "blocked", "delivered")]
        self.assertTrue(all(isinstance(action, str) and action for action in actions))
        self.assertEqual(next_action("checking", challenge_complete=True), "deliver")

    def test_state_rejects_removed_embedded_evidence_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "current canonical field set"):
            WorkState.from_dict({
                "status": "ready",
                "objective": "x",
                "scope": [],
                "owner": "project",
                "task_id": "task-1",
                "findings": [],
                "evidence": [],
            })
        with self.assertRaisesRegex(ValueError, "current canonical field set"):
            WorkState.from_dict({
                "status": "ready",
                "objective": "x",
                "scope": [],
                "owner": "project",
                "task_id": "task-1",
                "next_action": "start-implementation",
                "blockers": [],
                "finding_ids": [],
                "evidence_digest": None,
                "base_revision": None,
                "head_revision": None,
                "challenge_complete": False,
                "legacy": True,
            })

    def test_repository_root_scope_contains_all_paths(self) -> None:
        self.assertTrue(within_scope(["agent/entry/agentctl.py", "docs/architecture/agent-execution.md"], (".",)))


class EvidenceTests(unittest.TestCase):
    def test_aggregation_is_deterministic_and_tracks_failure(self) -> None:
        result = CheckResult("unit", ("python", "-c", "pass"), "passed", 0)
        first = aggregate_evidence([result]).to_dict()
        second = aggregate_evidence([result]).to_dict()
        self.assertEqual(first["digest"], second["digest"])
        self.assertTrue(first["passed"])
        failed = aggregate_evidence([CheckResult("bad", ("false",), "failed", 1)])
        self.assertTrue(failed.failed)
        self.assertFalse(failed.passed)

    def test_non_optional_skip_is_not_a_pass(self) -> None:
        skipped = aggregate_evidence([CheckResult("skip", ("tool",), "skipped", optional=False)])
        self.assertFalse(skipped.passed)

    def test_metadata_is_part_of_digest_and_tampering_is_rejected(self) -> None:
        result = CheckResult("unit", ("python", "-c", "pass"), "passed", 0)
        original = aggregate_evidence([result], base_revision="base", head_revision="head", content_digest="tree")
        enriched = original.with_metadata({"hardware": {"status": "passed"}})
        self.assertNotEqual(original.digest, enriched.digest)
        document = enriched.to_dict()
        self.assertEqual(evidence_from_dict(document).digest, document["digest"])
        document["metadata"]["hardware"]["status"] = "failed"
        with self.assertRaises(ValueError):
            evidence_from_dict(document)

    def test_malformed_evidence_root_is_rejected_as_a_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "JSON object"):
            evidence_from_dict([])

    def test_persisted_evidence_requires_a_digest(self) -> None:
        result = CheckResult("unit", ("python", "-c", "pass"), "passed", 0)
        document = aggregate_evidence([result]).to_dict()
        del document["digest"]
        with self.assertRaisesRegex(ValueError, "requires a digest"):
            evidence_from_dict(document)

    def test_persisted_evidence_rejects_derived_flag_and_result_tampering(self) -> None:
        document = aggregate_evidence([CheckResult("unit", ("python3", "-c", "pass"), "passed", 0)]).to_dict()
        document["passed"] = False
        with self.assertRaisesRegex(ValueError, "passed flag"):
            evidence_from_dict(document)
        document = aggregate_evidence([CheckResult("unit", ("python3", "-c", "pass"), "passed", 0)]).to_dict()
        document["results"][0]["extra"] = "tampered"
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            evidence_from_dict(document)


class FindingPresentationTests(unittest.TestCase):
    def test_display_group_is_derived_from_severity(self) -> None:
        self.assertEqual(Finding("info", "info", "process", "note", evidence=("note",)).display_group, "light")
        self.assertEqual(Finding("warning", "warning", "process", "note", evidence=("note",)).display_group, "medium")
        self.assertEqual(Finding("block", "blocking", "process", "note", evidence=("x",), remediation="fix").display_group, "dark")

    def test_persisted_finding_rejects_display_group_tampering_and_unknown_fields(self) -> None:
        document = Finding("warning", "warning", "process", "note", evidence=("note",)).to_dict()
        document["display_group"] = "dark"
        with self.assertRaises(ValueError):
            Finding.from_dict(document)
        document = Finding("warning", "warning", "process", "note", evidence=("note",)).to_dict()
        document["extra"] = "tampered"
        with self.assertRaises(ValueError):
            Finding.from_dict(document)


class SchemaTests(unittest.TestCase):
    def test_all_schemas_are_valid_json(self) -> None:
        schema_root = Path(__file__).resolve().parents[2] / "schemas"
        for path in schema_root.glob("*.schema.json"):
            with self.subTest(path=path.name):
                document = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(document["type"], "object")


if __name__ == "__main__":
    unittest.main()

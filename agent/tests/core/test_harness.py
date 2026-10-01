#!/usr/bin/env python3
"""Focused tests for the new harness core."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.engine.context import CheckSpec, ContextError, TaskContext, context_from_dict
from agent.engine.diagnostics import Finding, next_action
from agent.engine.evidence import CheckResult, aggregate_evidence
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


class SchemaTests(unittest.TestCase):
    def test_all_schemas_are_valid_json(self) -> None:
        schema_root = Path(__file__).resolve().parents[2] / "schemas"
        for path in schema_root.glob("*.schema.json"):
            with self.subTest(path=path.name):
                document = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(document["type"], "object")


if __name__ == "__main__":
    unittest.main()

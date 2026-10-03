#!/usr/bin/env python3
"""Focused tests for the new harness core."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.repo_engine.repo_context import RepoCheckSpec, RepoContextError, RepoTaskContext, repo_context_from_dict
from agent.repo_engine.repo_diagnostics import RepoFinding, repo_next_action
from agent.repo_engine.repo_evidence import RepoCheckResult, aggregate_repo_evidence, repo_evidence_from_dict
from agent.repo_engine.repo_git_guard import repo_within_scope
from agent.repo_engine.repo_state import RepoWorkState, initial_repo_state
from agent.repo_engine.repo_transitions import RepoTransitionError, repo_transition


class ContextTests(unittest.TestCase):
    def test_context_round_trip_and_scope_rejects_escape(self) -> None:
        context = RepoTaskContext(
            repo_objective="Add a focused runtime check",
            repo_success_conditions=("The focused check passes",),
            repo_scope=("runtime/",),
            repo_owner="runtime",
            repo_checks=(RepoCheckSpec("unit", ("python", "-c", "pass")),),
        )
        self.assertEqual(repo_context_from_dict(context.to_dict()), context)
        with self.assertRaises(RepoContextError):
            repo_context_from_dict({"repo_objective": "x", "repo_success_conditions": ["pass"], "repo_scope": ["../outside"]})
        with self.assertRaises(RepoContextError):
            repo_context_from_dict({
                "repo_objective": "x",
                "repo_success_conditions": ["pass"],
                "repo_scope": ["runtime/"],
                "repo_checks": [{"repo_id": "unit", "repo_argv": ["python3", "-c", "pass"]}],
                "repo_metadata": [],
            })


class TransitionTests(unittest.TestCase):
    def test_valid_path_is_explicit(self) -> None:
        state = initial_repo_state(repo_objective="x", repo_scope=(), repo_owner="project", repo_task_id="task-1")
        self.assertEqual(state.repo_status, "ready")
        repo_transition(state, "start")
        self.assertEqual((state.repo_status, state.repo_next_action), ("implementing", "run-repo_checks"))
        repo_transition(state, "begin-check")
        self.assertEqual((state.repo_status, state.repo_next_action), ("checking", "challenge"))
        repo_transition(state, "challenge-pass")
        self.assertEqual((state.repo_status, state.repo_next_action), ("checking", "deliver"))
        repo_transition(state, "deliver")
        self.assertEqual((state.repo_status, state.repo_next_action), ("delivered", "done"))

    def test_invalid_transitions_are_rejected(self) -> None:
        state = initial_repo_state(repo_objective="x", repo_scope=(), repo_owner="project", repo_task_id="task-1")
        with self.assertRaises(RepoTransitionError):
            repo_transition(state, "deliver")
        repo_transition(state, "start")
        with self.assertRaises(RepoTransitionError):
            repo_transition(state, "deliver")

    def test_blocking_finding_requires_repair(self) -> None:
        state = RepoWorkState("checking", "x", (), "project", "task-1", repo_challenge_complete=False)
        state.repo_findings = [RepoFinding(
            "F-1",
            "blocking",
            "correctness",
            "broken",
            repo_evidence=("repo_evidence.repo_results[unit]",),
            repo_remediation="Fix the failing unit check.",
        )]
        with self.assertRaises(RepoTransitionError):
            repo_transition(state, "deliver")
        repo_transition(state, "challenge-fail")
        self.assertEqual((state.repo_status, state.repo_next_action), ("repair-required", "repair-findings"))

    def test_next_action_is_one_deterministic_string(self) -> None:
        actions = [repo_next_action(repo_status) for repo_status in ("ready", "implementing", "checking", "repair-required", "blocked", "delivered")]
        self.assertTrue(all(isinstance(action, str) and action for action in actions))
        self.assertEqual(repo_next_action("checking", repo_challenge_complete=True), "deliver")

    def test_state_rejects_removed_embedded_evidence_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "current canonical field set"):
            RepoWorkState.from_dict({
                "repo_status": "ready",
                "repo_objective": "x",
                "repo_scope": [],
                "repo_owner": "project",
                "repo_task_id": "task-1",
                "findings": [],
                "repo_evidence": [],
            })
        with self.assertRaisesRegex(ValueError, "current canonical field set"):
            RepoWorkState.from_dict({
                "repo_status": "ready",
                "repo_objective": "x",
                "repo_scope": [],
                "repo_owner": "project",
                "repo_task_id": "task-1",
                "repo_next_action": "start-implementation",
                "repo_blockers": [],
                "repo_finding_ids": [],
                "repo_evidence_digest": None,
                "repo_base_revision": None,
                "repo_head_revision": None,
                "repo_challenge_complete": False,
                "legacy": True,
            })

    def test_repository_root_scope_contains_all_paths(self) -> None:
        self.assertTrue(repo_within_scope(["agent/repo_entry/repo_agentctl.py", "docs/architecture/agent-execution.md"], (".",)))


class EvidenceTests(unittest.TestCase):
    def test_aggregation_is_deterministic_and_tracks_failure(self) -> None:
        result = RepoCheckResult("unit", ("python", "-c", "pass"), "passed", 0)
        first = aggregate_repo_evidence([result]).to_dict()
        second = aggregate_repo_evidence([result]).to_dict()
        self.assertEqual(first["repo_digest"], second["repo_digest"])
        self.assertTrue(first["repo_passed"])
        repo_failed = aggregate_repo_evidence([RepoCheckResult("bad", ("false",), "failed", 1)])
        self.assertTrue(repo_failed.repo_failed)
        self.assertFalse(repo_failed.repo_passed)

    def test_non_optional_skip_is_not_a_pass(self) -> None:
        skipped = aggregate_repo_evidence([RepoCheckResult("skip", ("tool",), "skipped", repo_optional=False)])
        self.assertFalse(skipped.repo_passed)

    def test_metadata_is_part_of_digest_and_tampering_is_rejected(self) -> None:
        result = RepoCheckResult("unit", ("python", "-c", "pass"), "passed", 0)
        original = aggregate_repo_evidence([result], repo_base_revision="base", repo_head_revision="head", repo_content_digest="tree")
        enriched = original.with_metadata({"hardware": {"repo_status": "passed"}})
        self.assertNotEqual(original.repo_digest, enriched.repo_digest)
        document = enriched.to_dict()
        self.assertEqual(repo_evidence_from_dict(document).repo_digest, document["repo_digest"])
        document["repo_metadata"]["hardware"]["repo_status"] = "failed"
        with self.assertRaises(ValueError):
            repo_evidence_from_dict(document)

    def test_malformed_evidence_root_is_rejected_as_a_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "JSON object"):
            repo_evidence_from_dict([])

    def test_persisted_evidence_requires_a_digest(self) -> None:
        result = RepoCheckResult("unit", ("python", "-c", "pass"), "passed", 0)
        document = aggregate_repo_evidence([result]).to_dict()
        del document["repo_digest"]
        with self.assertRaisesRegex(ValueError, "requires a repo_digest"):
            repo_evidence_from_dict(document)

    def test_persisted_evidence_rejects_derived_flag_and_result_tampering(self) -> None:
        document = aggregate_repo_evidence([RepoCheckResult("unit", ("python3", "-c", "pass"), "passed", 0)]).to_dict()
        document["repo_passed"] = False
        with self.assertRaisesRegex(ValueError, "repo_passed flag"):
            repo_evidence_from_dict(document)
        document = aggregate_repo_evidence([RepoCheckResult("unit", ("python3", "-c", "pass"), "passed", 0)]).to_dict()
        document["repo_results"][0]["extra"] = "tampered"
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            repo_evidence_from_dict(document)


class FindingPresentationTests(unittest.TestCase):
    def test_display_group_is_derived_from_severity(self) -> None:
        self.assertEqual(RepoFinding("info", "info", "process", "note", repo_evidence=("note",)).repo_display_group, "light")
        self.assertEqual(RepoFinding("warning", "warning", "process", "note", repo_evidence=("note",)).repo_display_group, "medium")
        self.assertEqual(RepoFinding("block", "blocking", "process", "note", repo_evidence=("x",), repo_remediation="fix").repo_display_group, "dark")

    def test_persisted_finding_rejects_display_group_tampering_and_unknown_fields(self) -> None:
        document = RepoFinding("warning", "warning", "process", "note", repo_evidence=("note",)).to_dict()
        document["repo_display_group"] = "dark"
        with self.assertRaises(ValueError):
            RepoFinding.from_dict(document)
        document = RepoFinding("warning", "warning", "process", "note", repo_evidence=("note",)).to_dict()
        document["extra"] = "tampered"
        with self.assertRaises(ValueError):
            RepoFinding.from_dict(document)


class SchemaTests(unittest.TestCase):
    def test_all_schemas_are_valid_json(self) -> None:
        schema_root = Path(__file__).resolve().parents[2] / "repo_schemas"
        for path in schema_root.glob("*.schema.json"):
            with self.subTest(path=path.name):
                document = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(document["type"], "object")


if __name__ == "__main__":
    unittest.main()

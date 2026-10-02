#!/usr/bin/env python3
"""Tests for the challenge runner and Roast finding producer."""

from __future__ import annotations

import unittest

from agent.engine.challenge import (
    roast_enabled,
    run_challenge,
    run_roast,
    select_checkers,
)
from agent.engine.context import CheckSpec, TaskContext
from agent.engine.diagnostics import Finding
from agent.engine.evidence import CheckResult, aggregate_evidence


def context(*, risk: str = "component", scope: tuple[str, ...] = ("runtime/",)) -> TaskContext:
    return TaskContext(
        objective="exercise challenge",
        success_conditions=("challenge evidence is complete",),
        scope=scope,
        owner="runtime",
        risk=risk,
        checks=(CheckSpec("focused", ("python3", "-c", "pass")),),
    )


def evidence(*, status: str = "passed", metadata: dict | None = None, identity: bool = True):
    return aggregate_evidence(
        (CheckResult("focused", ("python3", "-c", "pass"), status, returncode=0 if status == "passed" else 1),),
        base_revision="base" if identity else None,
        head_revision="head" if identity else None,
        content_digest="digest" if identity else None,
        metadata=metadata,
    )


class RiskSelectionTests(unittest.TestCase):
    def test_maintenance_skips_roast(self) -> None:
        self.assertFalse(roast_enabled("maintenance"))
        self.assertNotIn("roast", select_checkers("maintenance"))
        self.assertIn("roast", select_checkers("performance"))
        self.assertIn("roast", select_checkers("release"))

    def test_loaded_profile_cannot_enable_roast_for_component(self) -> None:
        profile = {"id": "component", "challenge": ["correctness", "roast"]}
        self.assertEqual(select_checkers(profile), ("correctness",))


class EvidenceAndDecisionTests(unittest.TestCase):
    def test_missing_evidence_is_blocked(self) -> None:
        result = run_challenge(context(), changed_paths=("runtime/foo.cpp",), evidence=None)
        self.assertEqual(result.decision, "blocked")
        finding = next(item for item in result.findings if item.id == "MF-EVIDENCE-001")
        self.assertTrue(finding.evidence)
        self.assertTrue(finding.remediation)

    def test_failed_check_requires_repair(self) -> None:
        result = run_challenge(
            context(),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(status="failed"),
        )
        self.assertEqual(result.decision, "repair")
        self.assertTrue(any(item.category == "correctness" for item in result.blocking))

    def test_missing_identity_is_blocked(self) -> None:
        result = run_challenge(
            context(),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(identity=False),
        )
        self.assertEqual(result.decision, "blocked")
        self.assertTrue(any(item.id == "MF-EVIDENCE-002" for item in result.blocking))

    def test_complete_component_evidence_passes(self) -> None:
        result = run_challenge(
            context(),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(),
        )
        self.assertEqual(result.decision, "pass")
        self.assertFalse(result.blocking)

    def test_invalid_blocking_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Finding("external", "blocking", "correctness", "missing evidence")


class BoundaryAndRoastTests(unittest.TestCase):
    def test_boundary_finding_has_scope_reference_and_remediation(self) -> None:
        result = run_challenge(
            context(scope=("runtime/",)),
            changed_paths=("compiler/ir.cpp",),
            evidence=evidence(),
        )
        self.assertEqual(result.decision, "repair")
        finding = next(item for item in result.blocking if item.category == "boundary")
        self.assertIn("changed_paths", finding.evidence[0])
        self.assertTrue(finding.remediation)

    def test_roast_reads_added_diff_and_emits_unified_finding(self) -> None:
        diff = "@@ -1,0 +1,2 @@\n+TODO: remove this temporary path\n+print('debug')\n"
        findings = run_roast(changed_paths=("runtime/foo.cpp",), diff=diff)
        self.assertEqual({item.id for item in findings}, {"MF-ROAST-UNFINISHED-MARKER", "MF-ROAST-DEBUG-OUTPUT"})
        for finding in findings:
            self.assertEqual(finding.status, "open")
            self.assertTrue(finding.evidence)

    def test_roast_reads_benchmark_and_hardware_metadata(self) -> None:
        findings = run_roast(
            changed_paths=("runtime/foo.cpp",),
            metadata={
                "benchmark": {"regression": True},
                "hardware": {"status": "failed"},
            },
        )
        self.assertEqual(
            {item.id for item in findings},
            {"MF-ROAST-BENCHMARK-REGRESSION", "MF-ROAST-HARDWARE-EVIDENCE"},
        )
        self.assertTrue(all(item.evidence and item.remediation for item in findings))

    def test_performance_requires_benchmark_metadata(self) -> None:
        result = run_challenge(
            context(risk="performance"),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(),
        )
        self.assertEqual(result.decision, "blocked")
        self.assertTrue(any(item.id == "MF-PERFORMANCE-001" for item in result.blocking))

    def test_performance_benchmark_regression_requires_repair(self) -> None:
        result = run_challenge(
            context(risk="performance"),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(metadata={"benchmark": {"status": "passed", "regression": True}}),
        )
        self.assertEqual(result.decision, "repair")
        self.assertTrue(any(item.category == "performance" for item in result.blocking))

    def test_release_requires_qualification_evidence(self) -> None:
        result = run_challenge(
            context(risk="release"),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(metadata={"benchmark": {"status": "passed", "regression": False}}),
        )
        self.assertEqual(result.decision, "blocked")
        self.assertTrue(any(item.id == "MF-RELEASE-QUALIFICATION-001" for item in result.blocking))

    def test_release_accepts_passing_qualification_evidence(self) -> None:
        result = run_challenge(
            context(risk="release"),
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(metadata={
                "benchmark": {"status": "passed", "regression": False},
                "qualification": {"status": "passed"},
            }),
        )
        self.assertEqual(result.decision, "pass")

    def test_release_profile_requires_qualification_before_context_is_rerouted(self) -> None:
        result = run_challenge(
            context(risk="component"),
            risk_profile={
                "id": "release",
                "challenge": ["correctness", "evidence"],
            },
            changed_paths=("runtime/foo.cpp",),
            evidence=evidence(),
        )
        self.assertEqual(result.decision, "blocked")
        self.assertTrue(any(item.id == "MF-RELEASE-QUALIFICATION-001" for item in result.blocking))


if __name__ == "__main__":
    unittest.main()

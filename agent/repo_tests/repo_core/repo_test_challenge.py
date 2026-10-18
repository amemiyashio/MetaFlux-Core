#!/usr/bin/env python3
"""Tests for the challenge runner and roast finding producer."""

from __future__ import annotations

import unittest

from agent.repo_engine.repo_challenge import (
    repo_roast_enabled,
    run_repo_challenge,
    run_repo_roast,
    select_repo_checkers,
)
from agent.repo_engine.repo_context import RepoCheckSpec, RepoTaskContext
from agent.repo_engine.repo_diagnostics import RepoFinding
from agent.repo_engine.repo_evidence import RepoCheckResult, aggregate_repo_evidence


def context(*, repo_risk: str = "component", repo_scope: tuple[str, ...] = ("runtime/",)) -> RepoTaskContext:
    return RepoTaskContext(
        repo_objective="exercise challenge",
        repo_success_conditions=("challenge repo_evidence is complete",),
        repo_scope=repo_scope,
        repo_owner="runtime",
        repo_risk=repo_risk,
        repo_checks=(RepoCheckSpec("focused", ("python3", "-c", "pass")),),
    )


def repo_evidence(*, repo_status: str = "passed", repo_metadata: dict | None = None, identity: bool = True):
    metadata = dict(repo_metadata or {})
    sections = {key: metadata.pop(key) for key in ("benchmark", "hardware", "qualification") if key in metadata}
    if sections:
        metadata["repo_check_metadata"] = {"focused": sections}
    return aggregate_repo_evidence(
        (RepoCheckResult("focused", ("python3", "-c", "pass"), repo_status, repo_returncode=0 if repo_status == "passed" else 1),),
        repo_base_revision="base" if identity else None,
        repo_head_revision="head" if identity else None,
        repo_content_digest="repo_digest" if identity else None,
        repo_metadata=metadata,
    )


class RiskSelectionTests(unittest.TestCase):
    def test_maintenance_skips_roast(self) -> None:
        self.assertFalse(repo_roast_enabled("maintenance"))
        self.assertNotIn("roast", select_repo_checkers("maintenance"))
        self.assertIn("roast", select_repo_checkers("performance"))
        self.assertIn("roast", select_repo_checkers("release"))

    def test_loaded_profile_cannot_enable_roast_for_component(self) -> None:
        profile = {"repo_id": "component", "repo_challenge": ["correctness", "roast"]}
        self.assertEqual(select_repo_checkers(profile), ("correctness",))


class EvidenceAndDecisionTests(unittest.TestCase):
    def test_missing_evidence_is_blocked(self) -> None:
        result = run_repo_challenge(context(), repo_changed_paths=("runtime/foo.cpp",), repo_evidence=None)
        self.assertEqual(result.repo_decision, "blocked")
        finding = next(item for item in result.repo_findings if item.repo_id == "MF-EVIDENCE-001")
        self.assertTrue(finding.repo_evidence)
        self.assertTrue(finding.repo_remediation)

    def test_failed_check_requires_repair(self) -> None:
        result = run_repo_challenge(
            context(),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(repo_status="failed"),
        )
        self.assertEqual(result.repo_decision, "repair")
        self.assertTrue(any(item.repo_category == "correctness" for item in result.repo_blocking))

    def test_missing_identity_is_blocked(self) -> None:
        result = run_repo_challenge(
            context(),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(identity=False),
        )
        self.assertEqual(result.repo_decision, "blocked")
        self.assertTrue(any(item.repo_id == "MF-EVIDENCE-002" for item in result.repo_blocking))

    def test_complete_component_evidence_passes(self) -> None:
        result = run_repo_challenge(
            context(),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(),
        )
        self.assertEqual(result.repo_decision, "pass")
        self.assertFalse(result.repo_blocking)

    def test_invalid_blocking_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RepoFinding("external", "blocking", "correctness", "missing repo_evidence")


class BoundaryAndRoastTests(unittest.TestCase):
    def test_boundary_finding_has_scope_reference_and_remediation(self) -> None:
        result = run_repo_challenge(
            context(repo_scope=("runtime/",)),
            repo_changed_paths=("compiler/ir.cpp",),
            repo_evidence=repo_evidence(),
        )
        self.assertEqual(result.repo_decision, "repair")
        finding = next(item for item in result.repo_blocking if item.repo_category == "boundary")
        self.assertIn("repo_changed_paths", finding.repo_evidence[0])
        self.assertTrue(finding.repo_remediation)

    def test_roast_reads_added_diff_and_emits_unified_finding(self) -> None:
        diff = "@@ -1,0 +1,2 @@\n+TODO: remove this temporary path\n+print('debug')\n"
        findings = run_repo_roast(repo_changed_paths=("runtime/foo.cpp",), repo_diff=diff)
        self.assertEqual({item.repo_id for item in findings}, {"MF-ROAST-UNFINISHED-MARKER", "MF-ROAST-DEBUG-OUTPUT"})
        for finding in findings:
            self.assertEqual(finding.repo_status, "open")
            self.assertTrue(finding.repo_evidence)

    def test_roast_reads_benchmark_and_hardware_metadata(self) -> None:
        findings = run_repo_roast(
            repo_changed_paths=("runtime/foo.cpp",),
            repo_metadata={"repo_check_metadata": {"focused": {
                "benchmark": {"repo_regression": True},
                "hardware": {"repo_status": "failed"},
            }}},
        )
        self.assertEqual(
            {item.repo_id for item in findings},
            {"MF-ROAST-BENCHMARK-REGRESSION", "MF-ROAST-HARDWARE-EVIDENCE"},
        )
        self.assertTrue(all(item.repo_evidence and item.repo_remediation for item in findings))

    def test_performance_requires_benchmark_metadata(self) -> None:
        result = run_repo_challenge(
            context(repo_risk="performance"),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(),
        )
        self.assertEqual(result.repo_decision, "blocked")
        self.assertTrue(any(item.repo_id == "MF-PERFORMANCE-001" for item in result.repo_blocking))

    def test_performance_benchmark_regression_requires_repair(self) -> None:
        result = run_repo_challenge(
            context(repo_risk="performance"),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(repo_metadata={"benchmark": {"repo_status": "passed", "repo_regression": True}}),
        )
        self.assertEqual(result.repo_decision, "repair")
        self.assertTrue(any(item.repo_category == "performance" for item in result.repo_blocking))

    def test_release_requires_qualification_evidence(self) -> None:
        result = run_repo_challenge(
            context(repo_risk="release"),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(repo_metadata={"benchmark": {"repo_status": "passed", "repo_regression": False}}),
        )
        self.assertEqual(result.repo_decision, "blocked")
        self.assertTrue(any(item.repo_id == "MF-RELEASE-QUALIFICATION-001" for item in result.repo_blocking))

    def test_release_accepts_passing_qualification_evidence(self) -> None:
        result = run_repo_challenge(
            context(repo_risk="release"),
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(repo_metadata={
                "benchmark": {"repo_status": "passed", "repo_regression": False},
                "qualification": {"repo_status": "passed"},
            }),
        )
        self.assertEqual(result.repo_decision, "pass")

    def test_release_profile_requires_qualification_before_context_is_rerouted(self) -> None:
        result = run_repo_challenge(
            context(repo_risk="component"),
            repo_risk_profile={
                "repo_id": "release",
                "repo_challenge": ["correctness", "evidence"],
            },
            repo_changed_paths=("runtime/foo.cpp",),
            repo_evidence=repo_evidence(),
        )
        self.assertEqual(result.repo_decision, "blocked")
        self.assertTrue(any(item.repo_id == "MF-RELEASE-QUALIFICATION-001" for item in result.repo_blocking))


if __name__ == "__main__":
    unittest.main()

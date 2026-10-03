#!/usr/bin/env python3
"""Tests for project policy routing and repo_evidence binding."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from agent.repo_engine.repo_context import RepoCheckSpec, RepoTaskContext
from agent.repo_engine.repo_delivery import RepoDeliveryError, RepoDeliveryIdentity
from agent.repo_engine.repo_evidence import (
    RepoCheckResult,
    aggregate_repo_evidence,
    bind_repo_success_conditions,
    bind_repo_success_conditions_to_evidence,
    compute_repo_toolchain_digest,
    repo_success_conditions_satisfied,
)
from agent.repo_engine.repo_git_guard import repo_changed_paths, commit_repo_paths, validate_repo_scope
from agent.repo_engine.repo_locks import RepoFileLock
from agent.repo_engine.repo_policy import load_repo_project_policy, route_repo_task_context


REPO_ROOT = Path(__file__).resolve().parents[3]


class PolicyRoutingTests(unittest.TestCase):
    def test_scope_selects_owner_and_owner_checks(self) -> None:
        policy = load_repo_project_policy(REPO_ROOT)
        decision = policy.route(repo_scope=("runtime/session.py",), repo_objective="fix session lifetime")
        self.assertEqual(decision.repo_owner, "runtime")
        self.assertEqual(decision.repo_risk, "component")
        self.assertIn("focused runtime tests", decision.repo_required_checks)
        self.assertIn("focused", decision.repo_required_checks)

    def test_cross_boundary_and_hardware_scope_escalate_risk(self) -> None:
        policy = load_repo_project_policy(REPO_ROOT)
        decision = policy.route(
            repo_scope=("runtime/session.py", "transports/vfio.py"),
            repo_objective="validate hardware transport behavior",
        )
        self.assertIn("runtime", decision.repo_owner)
        self.assertIn("transport", decision.repo_owner)
        self.assertIn("lifecycle", decision.repo_owner)
        self.assertEqual(decision.repo_risk, "performance")
        self.assertIn("benchmark", decision.repo_required_checks)

    def test_explicit_check_is_supplemental(self) -> None:
        context = RepoTaskContext(
            repo_objective="run a focused check",
            repo_success_conditions=("check:unit",),
            repo_scope=("runtime/session.py",),
            repo_checks=(RepoCheckSpec("unit", ("python3", "-c", "pass")),),
        )
        routed = route_repo_task_context(context, REPO_ROOT)
        policy_metadata = routed.repo_metadata["policy"]
        self.assertEqual(routed.repo_owner, "runtime")
        self.assertIn("unit", policy_metadata["repo_selected_checks"])
        self.assertIn("focused runtime tests", policy_metadata["repo_selected_checks"])


class EvidenceBindingTests(unittest.TestCase):
    def test_toolchain_digest_is_automatically_recorded(self) -> None:
        result = RepoCheckResult("unit", ("python3", "-c", "pass"), "passed", 0)
        first = aggregate_repo_evidence([result])
        second = aggregate_repo_evidence([result])
        self.assertTrue(first.repo_toolchain_digest)
        self.assertEqual(first.repo_toolchain_digest, second.repo_toolchain_digest)
        self.assertEqual(first.repo_toolchain_digest, compute_repo_toolchain_digest([result]))

    def test_success_condition_binds_to_check_result(self) -> None:
        result = RepoCheckResult("unit", ("python3", "-c", "pass"), "passed", 0)
        evaluations = bind_repo_success_conditions(("check:unit", "check:unit:passed"), (result,))
        self.assertTrue(all(item.repo_satisfied for item in evaluations))
        self.assertTrue(repo_success_conditions_satisfied(("check:unit",), (result,)))
        bound = bind_repo_success_conditions_to_evidence(aggregate_repo_evidence([result]), ("check:unit",))
        self.assertTrue(bound.repo_passed)

    def test_unbound_condition_is_not_evidence(self) -> None:
        result = RepoCheckResult("unit", ("python3", "-c", "pass"), "passed", 0)
        bound = bind_repo_success_conditions_to_evidence(aggregate_repo_evidence([result]), ("The focused check passes",))
        self.assertFalse(bound.repo_passed)
        self.assertFalse(bound.repo_metadata["repo_success_conditions_satisfied"])


class DeliveryAndLockTests(unittest.TestCase):
    def test_delivery_identity_round_trip_and_digest_binding(self) -> None:
        delivery = RepoDeliveryIdentity(
            repo_task_id="task-1",
            repo_objective="deliver change",
            repo_base_revision="base",
            repo_head_revision="head",
            repo_content_digest="content",
            repo_evidence_digest="evidence",
            repo_changed_paths=("runtime/session.py",),
            repo_publication="commit",
            repo_commit="head",
        )
        encoded = delivery.to_dict()
        self.assertEqual(RepoDeliveryIdentity.from_dict(encoded), delivery)
        encoded["repo_content_digest"] = "changed"
        with self.assertRaises(RepoDeliveryError):
            RepoDeliveryIdentity.from_dict(encoded)

    def test_file_lock_is_reusable_after_release(self) -> None:
        with self.subTest("temporary lock"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "task.lock"
                with RepoFileLock(path, repo_timeout_seconds=0.1) as lock:
                    self.assertTrue(lock.locked)
                self.assertFalse(lock.locked)
                with RepoFileLock(path, repo_timeout_seconds=0.1) as lock:
                    self.assertTrue(lock.locked)

    def test_git_guard_commits_only_observed_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "harness@example.invalid"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Harness Test"], cwd=root, check=True)
            (root / "README").write_text("seed\n", encoding="utf-8")
            subprocess.run(["git", "add", "README"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
            (root / "src").mkdir()
            (root / "src" / "value.txt").write_text("ok\n", encoding="utf-8")
            paths = repo_changed_paths(root)
            self.assertEqual(paths, ["src/value.txt"])
            self.assertEqual(validate_repo_scope(root, ("src/",)), paths)
            before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            after = commit_repo_paths(root, paths, message="agent: deliver task-1")
            self.assertNotEqual(after, before)
            self.assertEqual(repo_changed_paths(root), [])


if __name__ == "__main__":
    unittest.main()

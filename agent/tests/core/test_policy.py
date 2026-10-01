#!/usr/bin/env python3
"""Tests for project policy routing and evidence binding."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from agent.engine.context import CheckSpec, TaskContext
from agent.engine.delivery import DeliveryError, DeliveryIdentity
from agent.engine.evidence import (
    CheckResult,
    aggregate_evidence,
    bind_success_conditions,
    bind_success_conditions_to_evidence,
    compute_toolchain_digest,
    success_conditions_satisfied,
)
from agent.engine.git_guard import changed_paths, commit_paths, validate_scope
from agent.engine.locks import FileLock
from agent.engine.policy import load_project_policy, route_task_context


REPO_ROOT = Path(__file__).resolve().parents[3]


class PolicyRoutingTests(unittest.TestCase):
    def test_scope_selects_owner_and_owner_checks(self) -> None:
        policy = load_project_policy(REPO_ROOT)
        decision = policy.route(scope=("runtime/session.py",), objective="fix session lifetime")
        self.assertEqual(decision.owner, "runtime")
        self.assertEqual(decision.risk, "component")
        self.assertIn("focused runtime tests", decision.required_checks)
        self.assertIn("focused", decision.required_checks)

    def test_cross_boundary_and_hardware_scope_escalate_risk(self) -> None:
        policy = load_project_policy(REPO_ROOT)
        decision = policy.route(
            scope=("runtime/session.py", "transports/vfio.py"),
            objective="validate hardware transport behavior",
        )
        self.assertIn("runtime", decision.owner)
        self.assertIn("transport", decision.owner)
        self.assertIn("lifecycle", decision.owner)
        self.assertEqual(decision.risk, "performance")
        self.assertIn("benchmark", decision.required_checks)

    def test_explicit_check_is_supplemental(self) -> None:
        context = TaskContext(
            objective="run a focused check",
            success_conditions=("check:unit",),
            scope=("runtime/session.py",),
            checks=(CheckSpec("unit", ("python3", "-c", "pass")),),
        )
        routed = route_task_context(context, REPO_ROOT)
        policy_metadata = routed.metadata["policy"]
        self.assertEqual(routed.owner, "runtime")
        self.assertIn("unit", policy_metadata["selected_checks"])
        self.assertIn("focused runtime tests", policy_metadata["selected_checks"])


class EvidenceBindingTests(unittest.TestCase):
    def test_toolchain_digest_is_automatically_recorded(self) -> None:
        result = CheckResult("unit", ("python3", "-c", "pass"), "passed", 0)
        first = aggregate_evidence([result])
        second = aggregate_evidence([result])
        self.assertTrue(first.toolchain_digest)
        self.assertEqual(first.toolchain_digest, second.toolchain_digest)
        self.assertEqual(first.toolchain_digest, compute_toolchain_digest([result]))

    def test_success_condition_binds_to_check_result(self) -> None:
        result = CheckResult("unit", ("python3", "-c", "pass"), "passed", 0)
        evaluations = bind_success_conditions(("check:unit", "check:unit:passed"), (result,))
        self.assertTrue(all(item.satisfied for item in evaluations))
        self.assertTrue(success_conditions_satisfied(("check:unit",), (result,)))
        bound = bind_success_conditions_to_evidence(aggregate_evidence([result]), ("check:unit",))
        self.assertTrue(bound.passed)

    def test_unbound_condition_is_not_evidence(self) -> None:
        result = CheckResult("unit", ("python3", "-c", "pass"), "passed", 0)
        bound = bind_success_conditions_to_evidence(aggregate_evidence([result]), ("The focused check passes",))
        self.assertFalse(bound.passed)
        self.assertFalse(bound.metadata["success_conditions_satisfied"])


class DeliveryAndLockTests(unittest.TestCase):
    def test_delivery_identity_round_trip_and_digest_binding(self) -> None:
        delivery = DeliveryIdentity(
            task_id="task-1",
            objective="deliver change",
            base_revision="base",
            head_revision="head",
            content_digest="content",
            evidence_digest="evidence",
            changed_paths=("runtime/session.py",),
            publication="commit",
            commit="head",
        )
        encoded = delivery.to_dict()
        self.assertEqual(DeliveryIdentity.from_dict(encoded), delivery)
        encoded["content_digest"] = "changed"
        with self.assertRaises(DeliveryError):
            DeliveryIdentity.from_dict(encoded)

    def test_file_lock_is_reusable_after_release(self) -> None:
        with self.subTest("temporary lock"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "task.lock"
                with FileLock(path, timeout_seconds=0.1) as lock:
                    self.assertTrue(lock.locked)
                self.assertFalse(lock.locked)
                with FileLock(path, timeout_seconds=0.1) as lock:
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
            paths = changed_paths(root)
            self.assertEqual(paths, ["src/value.txt"])
            self.assertEqual(validate_scope(root, ("src/",)), paths)
            before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            after = commit_paths(root, paths, message="agent: deliver task-1")
            self.assertNotEqual(after, before)
            self.assertEqual(changed_paths(root), [])


if __name__ == "__main__":
    unittest.main()

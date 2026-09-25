#!/usr/bin/env python3
"""Exercise actual rule emission, version invalidation, and workflow boundaries."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "agent/lib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "agent/skills/main/scripts"))
import main as controller
import rule_loading as rules
import stage_rules
import test_workflow_state as fixture
import workflow_state as ws


class RuleLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="metaflux-rule-loading-", ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repository"
        self.base = fixture.fixture(self.root)

    def load(self, kind="maintenance", **kwargs):
        self.output = io.StringIO()
        state = ws.read_json(ws.local_path(self.root, "state.json")) if ws.local_path(self.root, "state.json").exists() else {}
        kwargs.setdefault("action", "review" if state.get("stage") in {"reviewed", "verified"} else "implement")
        return rules.load(self.root, kind, self.base, output=self.output, **kwargs)

    def test_begin_registers_modules_and_a_missing_certificate_still_blocks(self):
        before = ws.snapshot(self.root)
        with contextlib.redirect_stdout(io.StringIO()) as delivered:
            controller.begin(self.root, fixture.request(self.root))
        certificate = self.load()
        for name, value in certificate["files"].items():
            self.assertIn("module " + " ".join(value), delivered.getvalue())
            self.assertIn(name, delivered.getvalue())
        self.assertEqual(ws.snapshot(self.root), before)
        # Declaring the request delivers its modules, but the gate itself stays:
        # a cleared certificate blocks the next transition until it is reloaded.
        ws.local_path(self.root, "rules.json").unlink()
        with self.assertRaisesRegex(ws.WorkflowError, "Load rule bodies"):
            controller.step(self.root, "review", {"summary": "Reviewed after a cleared certificate"})
        self.load(action="review")
        self.assertEqual(controller.step(self.root, "review",
                                         {"summary": "Reviewed with the delivered certificate"})["stage"], "reviewed")

    def test_repeated_emission_identifies_unchanged_modules(self):
        with contextlib.redirect_stdout(io.StringIO()):
            controller.begin(self.root, fixture.request(self.root))
        # Two different actions in full-body mode: the second identifies the
        # modules the first already delivered instead of repeating them.
        first = self.load(action="implement", bodies=True)
        for name in first["files"]:
            self.assertIn((self.root / name).read_text(), self.output.getvalue())
        delivered = set(first["files"])
        second = self.load(action="review", bodies=True)
        emitted = self.output.getvalue()
        self.assertIn("already delivered at this version", emitted)
        for name in delivered:
            self.assertNotIn((self.root / name).read_text(), emitted)
        for name in set(second["files"]) - delivered:
            self.assertIn((self.root / name).read_text(), emitted)

    def test_changed_module_is_emitted_in_full_again(self):
        task = fixture.request(self.root)
        task["allowed_paths"].append("AGENTS.md")
        with contextlib.redirect_stdout(io.StringIO()):
            controller.begin(self.root, task)
        path = self.root / "AGENTS.md"
        path.write_text(path.read_text() + "In-scope rule update.\n")
        certificate = self.load(action="implement", bodies=True)
        self.assertEqual(certificate["action"], "implement")
        self.assertIn("In-scope rule update.", self.output.getvalue())

    def test_full_delivery_and_a_cleared_ledger_restore_complete_bodies(self):
        with contextlib.redirect_stdout(io.StringIO()):
            controller.begin(self.root, fixture.request(self.root))
        forced = self.load(action="implement", full=True, bodies=True)
        for name in forced["files"]:
            self.assertIn((self.root / name).read_text(), self.output.getvalue())
        controller.clear_rule_state(self.root)
        self.assertFalse(ws.local_path(self.root, rules.LEDGER).exists())
        restored = self.load(action="implement", bodies=True)
        for name in restored["files"]:
            self.assertIn((self.root / name).read_text(), self.output.getvalue())

    def test_stage_modules_enforce_reading_without_discarding_passed_evidence(self):
        controller.begin(self.root, fixture.request(self.root))
        certificate = self.load()
        self.assertIn("main", certificate["skills"])
        self.assertNotIn("review", certificate["skills"])
        card = controller.inspect(self.root)["action_card"]
        self.assertEqual(card["action"], "implement")
        # begin delivered the implementation modules, so the edit boundary is
        # already covered; the next stage still has to bring its own modules.
        self.assertTrue(card["rules_current"])
        fixture.load_operation_rules(self.root, action="implement")
        self.assertTrue(controller.inspect(self.root)["action_card"]["rules_current"])
        (self.root / "product.txt").write_text("implemented behavior\\n")
        with self.assertRaisesRegex(ws.WorkflowError, "current action modules"):
            controller.step(self.root, "review", {"summary": "Must load review first"})
        with contextlib.redirect_stdout(io.StringIO()):
            selected = controller.load_rules(self.root, action="review")
        # Review rules replace the implementation certificate in the single slot,
        # so the card reports the review action it now holds rather than advising
        # a reload that would displace what step review needs.
        self.assertEqual(selected["action_card"]["action"], "review")
        self.assertTrue(selected["action_card"]["rules_current"])
        self.assertIsNone(selected["action_card"]["next_command"])
        self.assertIn("review", selected["action_card"]["next_action"])
        self.assertEqual(controller.inspect(self.root)["action_card"]["action"], "review")
        controller.step(self.root, "review", {"summary": "Review implemented behavior and check plan"})
        # Explicit verification reload keeps the immutable parent's review.
        fixture.load_operation_rules(self.root, action="verify")
        controller.step(self.root, "verify", {})
        state = ws.read_json(ws.local_path(self.root, "state.json"))
        evidence = state["receipt"]
        self.assertEqual(evidence["review"]["rules"]["action"], "review")
        self.assertEqual(evidence["verification_rules"]["action"], "verify")
        self.assertEqual(evidence["schema_version"], 3)
        with self.assertRaisesRegex(ws.WorkflowError, "current action modules"):
            controller.require_rules(self.root, state, action="deliver")
        fixture.load_operation_rules(self.root, action="deliver")
        controller.require_rules(self.root, state, action="deliver")
        ws.validate_receipt(self.root, evidence, kind="maintenance")
        self.assertEqual(ws.read_json(ws.local_path(self.root, "state.json"))["receipt"], evidence)
        # A stage switch must not turn a historical certificate into mutable evidence.
        altered = json.loads(json.dumps(evidence))
        altered["verification_rules"]["action"] = "deliver"
        altered["verification_rules"]["digest"] = ws.digest({k: v for k, v in altered["verification_rules"].items() if k != "digest"})
        altered["digest"] = ws.digest({k: v for k, v in altered.items() if k != "digest"})
        with self.assertRaises(ws.WorkflowError):
            ws.validate_receipt(self.root, altered, kind="maintenance")
        repaired = controller.step(self.root, "repair", {})
        self.assertEqual(repaired["action_card"]["action"], "implement")
        self.assertFalse(repaired["action_card"]["rules_current"])

    def test_settled_stage_holds_no_rule_action(self):
        # A settled operation loads no modules: its next move is its recorded context.
        self.assertIsNone(stage_rules.action_for("maintenance", {"stage": "waiting-for-context"}))
        self.assertNotIn("handoff", stage_rules.ACTIONS)
        self.assertNotIn("handoff", stage_rules.DONE)

    def test_boolean_marker_is_not_rule_evidence(self):
        controller.begin(self.root, fixture.request(self.root))
        ws.atomic_json(ws.local_path(self.root, "rules.json"), {"loaded": True})
        with self.assertRaises(ws.WorkflowError):
            controller.step(self.root, "review", {"summary": "Reviewed with a boolean marker"})

    def test_changed_rule_requires_reload_and_fresh_review(self):
        task = fixture.request(self.root)
        task["allowed_paths"].append("AGENTS.md")
        controller.begin(self.root, task)
        fixture.prepare(self.root)
        controller.step(self.root, "review", {"summary": "Initial parent review"})
        path = self.root / "AGENTS.md"
        path.write_text(path.read_text() + "\nUpdated fixture rule.\n")
        with self.assertRaisesRegex(ws.WorkflowError, "rule version changed"):
            controller.step(self.root, "verify", {})
        self.load()
        with self.assertRaises(ws.WorkflowError):
            controller.step(self.root, "verify", {})
        controller.step(self.root, "review", {"summary": "Reviewed changed fixture rule"})
        self.assertEqual(controller.step(self.root, "verify", {})["stage"], "verified")

    def test_in_scope_rule_drift_tolerated_only_before_review(self):
        task = fixture.request(self.root)
        task["allowed_paths"].append("AGENTS.md")
        controller.begin(self.root, task)
        fixture.prepare(self.root)
        fixture.load_operation_rules(self.root, action="implement")
        agents = self.root / "AGENTS.md"
        agents.write_text(agents.read_text() + "\nGoverned implementation drift.\n")
        certificate = rules.current(self.root, kind="maintenance", action="implement")
        self.assertIn("AGENTS.md", certificate["tolerated"])
        with contextlib.redirect_stdout(io.StringIO()):
            controller.load_rules(self.root, action="review")
        self.assertNotIn("AGENTS.md", rules.current(self.root, kind="maintenance", action="review")["tolerated"])
        agents.write_text(agents.read_text() + "\nPost-review drift.\n")
        with self.assertRaisesRegex(ws.WorkflowError, "rule version changed"):
            rules.current(self.root, kind="maintenance", action="review")

    def test_out_of_scope_rule_drift_still_demands_reload(self):
        self.load()
        agents = self.root / "AGENTS.md"
        agents.write_text(agents.read_text() + "\nUnscoped rule drift.\n")
        with self.assertRaisesRegex(ws.WorkflowError, "rule version changed"):
            rules.current(self.root)

    def test_a_repeated_load_registers_versions_without_reprinting_bodies(self):
        with contextlib.redirect_stdout(io.StringIO()) as delivered:
            controller.begin(self.root, fixture.request(self.root))
        first = self.load()
        for name, value in first["files"].items():
            self.assertIn("module " + " ".join(value), self.output.getvalue())
        second = self.load()
        for name in second["files"]:
            self.assertIn(name, self.output.getvalue())
            self.assertNotIn((self.root / name).read_text(), self.output.getvalue())

    def test_mode_change_invalidates_loaded_rule(self):
        self.load()
        (self.root / "AGENTS.md").chmod(0o755)
        with self.assertRaisesRegex(ws.WorkflowError, "rule version changed"):
            rules.current(self.root)

    def test_immediate_edit_is_the_work_and_scope_still_bounds_it(self):
        # Declaring the request is the edit boundary: an immediate write is the
        # work itself and stays. An undeclared companion is what gets refused,
        # at the next transition, by the declared scope.
        controller.begin(self.root, fixture.request(self.root))
        path = self.root / "product.txt"
        path.write_text("immediate write\n")
        self.assertEqual(path.read_text(), "immediate write\n")
        (self.root / "outside.txt").write_text("undiscovered companion\n")
        self.load(action="review")
        with self.assertRaisesRegex(ws.WorkflowError, "outside the declared file scope"):
            controller.step(self.root, "review", {"summary": "Review with an undeclared companion"})
        outside = self.root / "outside.txt"
        outside.unlink()

    def test_existing_user_edit_at_begin_is_preserved(self):
        path = self.root / "product.txt"
        path.write_text("existing user edit\n")
        controller.begin(self.root, fixture.request(self.root))
        fixture.prepare(self.root)
        self.assertEqual(path.read_text(), "existing user edit\n")

    def test_new_request_at_same_head_needs_its_own_load(self):
        controller.begin(self.root, fixture.request(self.root))
        stale = rules.current(self.root, kind="maintenance", action="implement")
        ws.local_path(self.root, "state.json").unlink()
        task = fixture.request(self.root)
        task["objective"] = "A different bounded request"
        controller.begin(self.root, task)
        # A certificate from the previous operation must not authorize this one,
        # however it reached the loaded-rule slot.
        ws.atomic_json(ws.local_path(self.root, "rules.json"), stale)
        with self.assertRaisesRegex(ws.WorkflowError, "another operation"):
            controller.require_rules(self.root, ws.read_json(ws.local_path(self.root, "state.json")))
        fixture.prepare(self.root)

    def test_domain_selection_uses_actual_repository_owners(self):
        cases = {
            "plugins/compat/cuda/compiler/ptx/src/parser.cpp": "ptx-simt-semantics",
            "compiler/core/src/kernel_ir.cpp": "ptx-simt-semantics",
            "transports/vfio-user/": "gpu-virtualization-vfio-user",
            "transports/cdev/": "linux-device-driver-uapi",
            "runtime/core/src/lifecycle.cpp": "device-lifecycle-resilience",
            "flake.lock": "manage-toolchain",
            "plugins/backend/gpu/src/gpu_passthrough.cpp": "cuda-driver-abi-compatibility",
            "transports/memfd/worker/src/memfd_worker.cpp": "daemon-execution-runtime",
            "tests/kernel/kunit/mf_cdev_generation_test.c": "linux-device-driver-uapi",
            "tests/transport/test-vfio-user-profile.py": "gpu-virtualization-vfio-user",
            "tests/performance/cpu_fma_throughput.c": "cpu-backend-performance",
            "packaging/deb/control": "process-activation",
        }
        for path, skill in cases.items():
            with self.subTest(path=path):
                self.assertIn(skill, rules.required(fixture.SOURCE_ROOT, "iteration", [path]))
        self.assertEqual(rules.required(fixture.SOURCE_ROOT, "maintenance", ["tools/check-agent-state.py"]), ["main"])
        # Workflow-owned meta content deliberately selects no domain specialist.
        self.assertEqual(rules.required(fixture.SOURCE_ROOT, "epoch", ["agent/lib/stage_rules.py"]), ["main", "epoch"])

    def test_exact_new_and_removed_skill_paths_keep_a_usable_workflow(self):
        old = self.root / "agent/skills/retired/SKILL.md"
        old.parent.mkdir()
        old.write_text("Retired fixture rule.\n")
        ws.git(self.root, "add", str(old.relative_to(self.root)))
        ws.git(self.root, "commit", "-qm", "fixture old skill")
        self.base = ws.oid(self.root)
        task = fixture.request(self.root)
        task["allowed_paths"] = ["agent/skills/new-skill/", "agent/skills/retired/"]
        controller.begin(self.root, task)
        fixture.prepare(self.root)
        new = self.root / "agent/skills/new-skill/SKILL.md"
        new.parent.mkdir()
        new.write_text("New fixture rule.\n")
        old.unlink()
        fixture.load_operation_rules(self.root)
        controller.step(self.root, "review", {"summary": "Reviewed package creation and removal"})
        self.assertEqual(controller.step(self.root, "verify", {})["stage"], "verified")

    def test_specialist_selection_follows_execution_owners(self):
        cases = (
            ("tests/compatibility/run_pytorch_cuda_cpu_frontier.py", "pytorch-cuda-profile",
             {"cuda-driver-abi-compatibility", "compiler-worker-isolation"}),
            ("plugins/compat/cuda/libraries/cublas/src/provider.c", "cublas-compatibility",
             {"cuda-driver-abi-compatibility", "cpu-backend-performance"}),
            ("services/metafluxd/src/compiler_worker_client.cpp", "compiler-worker-isolation",
             {"runtime-contracts-registry", "daemon-execution-runtime", "mlir-compiler-engineering"}),
            ("compiler/core/src/artifact_cache.cpp", "compiler-artifact-cache",
             {"mlir-compiler-engineering", "ptx-simt-semantics"}),
            ("services/metafluxd/src/server.cpp", "daemon-execution-runtime",
             {"compiler-worker-isolation", "runtime-contracts-registry"}),
            ("plugins/compat/cuda/passthrough/src/passthrough.c", "process-activation",
             {"cuda-driver-abi-compatibility", "nvml-telemetry-compatibility"}),
        )
        for path, owner, unrelated in cases:
            with self.subTest(path=path):
                selected = set(rules.required(fixture.SOURCE_ROOT, "iteration", [path], action="implement"))
                self.assertIn(owner, selected)
                self.assertTrue(selected.isdisjoint(unrelated), selected)
                # Semantic crossings still add their explicitly requested owner.
                composed = rules.required(fixture.SOURCE_ROOT, "iteration", [path],
                                          ["runtime-contracts-registry"], action="review")
                self.assertIn(owner, composed)
                self.assertIn("runtime-contracts-registry", composed)
                self.assertIn("review", composed)
                self.assertNotIn(owner, rules.required(fixture.SOURCE_ROOT, "iteration", [path],
                                                       action="publish"))

    def test_wrong_workflow_and_missing_scope_rules_rejected(self):
        controller.begin(self.root, fixture.request(self.root, "iteration"))
        self.load()
        with self.assertRaisesRegex(ws.WorkflowError, "another workflow"):
            controller.step(self.root, "review", {"summary": "Review under another workflow's rules"})
        self.load("iteration")
        self.load("iteration")
        path = self.root / "plugins/compat/cuda/abi/unloaded.cpp"
        path.parent.mkdir(parents=True)
        path.write_text("// changed domain without loading its skill\n")
        with self.assertRaisesRegex(ws.WorkflowError, "additional skill bodies"):
            rules.current(self.root, kind="iteration")

    def test_candidate_validates_its_rule_versions_not_current_checkout(self):
        (self.root / "product.txt").write_text("candidate result\n")
        evidence = fixture.receipt(self.root, "iteration", self.base)
        ws.git(self.root, "add", "product.txt")
        ws.git(self.root, "commit", "-qm", "fixture candidate")
        tip = ws.oid(self.root)
        path = self.root / "AGENTS.md"
        path.write_text(path.read_text() + "\nNew integration rule.\n")
        ws.validate_receipt(self.root, evidence, kind="iteration", revision=tip)
        with self.assertRaises(ws.WorkflowError):
            ws.validate_receipt(self.root, evidence, kind="iteration")

    def test_output_failure_and_missing_file_leave_no_receipt(self):
        class FailedOutput(io.StringIO):
            def flush(self):
                raise OSError("fixture output failed")
        with self.assertRaises(OSError):
            rules.load(self.root, "maintenance", self.base, output=FailedOutput())
        self.assertFalse(ws.local_path(self.root, "rules.json").exists())
        (self.root / "agent/skills/review/SKILL.md").unlink()
        with self.assertRaises(ws.WorkflowError):
            self.load(action="review")
        self.assertFalse(ws.local_path(self.root, "rules.json").exists())

    def test_rule_symlink_is_rejected(self):
        path = self.root / "AGENTS.md"
        external = Path(self.temp.name) / "external.md"
        external.write_text(path.read_text())
        path.unlink()
        path.symlink_to(external)
        with self.assertRaisesRegex(ws.WorkflowError, "regular file"):
            self.load()

    def test_resume_invalidates_precommit_loading(self):
        controller.begin(self.root, fixture.request(self.root))
        fixture.prepare(self.root)
        controller.recover(self.root)
        with self.assertRaisesRegex(ws.WorkflowError, "Load rule bodies"):
            controller.step(self.root, "review", {"summary": "Resumed review"})
        self.load(action="review")
        controller.step(self.root, "review", {"summary": "Reviewed after reloading rules"})

    def test_inline_bootstrap_creates_no_request_file(self):
        result = subprocess.run([sys.executable, "-B", str(Path(controller.__file__)), "--root", str(self.root),
                                 "begin", "--request-json", json.dumps(fixture.request(self.root))],
                                env=ws.environment(self.root), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        # begin writes the delivered modules before its action card, exactly as
        # load-rules does; the card is the final output line.
        self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1])["stage"], "prepared")
        created = sorted(p.name for p in (self.root / "agent/tmp/main").iterdir())
        self.assertIn("state.json", created)
        self.assertFalse([name for name in created if name.startswith("request")],
                         "inline bootstrap must not write a request file")


if __name__ == "__main__":
    unittest.main()

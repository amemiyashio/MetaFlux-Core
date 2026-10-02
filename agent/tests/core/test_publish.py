#!/usr/bin/env python3
"""Tests for the canonical Git and host publication boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent.engine.delivery import DeliveryIdentity
from agent.engine.publish import PublishError, PublishTransport, invoke_transport, load_transport, verify_receipt


def candidate() -> DeliveryIdentity:
    return DeliveryIdentity(
        task_id="task-publish",
        objective="publish an exact checked tree",
        base_revision="base-revision",
        head_revision="head-revision",
        content_digest="content-digest",
        evidence_digest="evidence-digest",
        changed_paths=("src/value.txt",),
        publication="publish",
        commit="head-revision",
        artifact={"artifact_type": "canonical-publish-request", "transport_id": "fixture"},
    )


class PublishBoundaryTests(unittest.TestCase):
    def test_default_transport_uses_configured_git_remote(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            remote = root / "remote.git"
            work = root / "work"
            subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
            work.mkdir()
            subprocess.run(["git", "init", "-q", str(work)], check=True)
            subprocess.run(["git", "config", "user.email", "harness@example.invalid"], cwd=work, check=True)
            subprocess.run(["git", "config", "user.name", "Harness Test"], cwd=work, check=True)
            (work / "value.txt").write_text("publish\n", encoding="utf-8")
            subprocess.run(["git", "add", "value.txt"], cwd=work, check=True)
            subprocess.run(["git", "commit", "-qm", "fixture"], cwd=work, check=True)
            subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=work, check=True)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip()
            branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=work, text=True).strip()
            value = replace(candidate(), commit=commit, head_revision=commit)

            transport = load_transport(work)
            self.assertEqual((transport.kind, transport.remote, transport.branch), ("git", "origin", branch))
            receipt = invoke_transport(work, value, transport)
            artifact = verify_receipt(value, transport, receipt)
            self.assertEqual(artifact["artifact_type"], "canonical-publish")
            self.assertEqual(artifact["receipt"]["artifact"]["artifact_type"], "git-publish")
            self.assertEqual(artifact["receipt"]["artifact"]["branch"], branch)

    def test_recorded_transport_round_trip_binds_request_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transport = PublishTransport("fixture", "recorded", record_path="agent/tmp/publish-request.json")
            value = candidate()
            receipt = invoke_transport(root, value, transport)
            artifact = verify_receipt(value, transport, receipt)
            self.assertEqual(artifact["artifact_type"], "canonical-publish")
            self.assertEqual(artifact["request_id"], value.identity_digest)
            self.assertTrue((root / "agent/tmp/publish-request.json").exists())
            request = json.loads((root / "agent/tmp/publish-request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["delivery"]["identity_digest"], value.identity_digest)

    def test_receipt_mismatch_is_rejected(self) -> None:
        value = candidate()
        transport = PublishTransport("fixture", "recorded")
        receipt = dict(invoke_transport(Path.cwd(), value, transport))
        receipt["commit"] = "different-commit"
        with self.assertRaisesRegex(PublishError, "commit"):
            verify_receipt(value, transport, receipt)

    def test_argv_transport_receives_json_without_shell(self) -> None:
        script = (
            "import json,sys; d=json.load(sys.stdin)['delivery']; "
            "print(json.dumps({'protocol':'metaflux.canonical-publish/v1',"
            "'transport_id':'argv-fixture','status':'published',"
            "'request_id':d['identity_digest'],'task_id':d['task_id'],"
            "'commit':d['commit'],'head_revision':d['head_revision'],"
            "'content_digest':d['content_digest'],"
            "'evidence_digest':d['evidence_digest'],"
            "'changed_paths':d['changed_paths']}))"
        )
        transport = PublishTransport("argv-fixture", "argv", (sys.executable, "-c", script))
        value = candidate()
        receipt = invoke_transport(Path.cwd(), value, transport)
        self.assertEqual(verify_receipt(value, transport, receipt)["transport_id"], "argv-fixture")

    def test_transport_config_requires_argv_and_stays_explicit(self) -> None:
        with self.assertRaisesRegex(PublishError, "argv"):
            PublishTransport.from_mapping({"id": "fixture", "kind": "argv"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "transport.json"
            config.write_text(json.dumps({"id": "fixture", "kind": "recorded"}), encoding="utf-8")
            loaded = load_transport(root, {"publish_transport": "transport.json"})
            self.assertEqual((loaded.transport_id, loaded.kind), ("fixture", "recorded"))


if __name__ == "__main__":
    unittest.main()

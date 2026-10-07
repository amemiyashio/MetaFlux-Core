#!/usr/bin/env python3
"""Tests for the canonical Git and host repo_publication boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent.repo_engine.repo_delivery import RepoDeliveryIdentity
from agent.repo_engine.repo_publish import RepoPublishError, RepoPublishTransport, invoke_repo_transport, load_repo_transport, verify_repo_receipt


def candidate() -> RepoDeliveryIdentity:
    return RepoDeliveryIdentity(
        repo_task_id="task-publish",
        repo_objective="publish an exact checked tree",
        repo_base_revision="base-revision",
        repo_head_revision="head-revision",
        repo_content_digest="content-repo_digest",
        repo_evidence_digest="repo_evidence-repo_digest",
        repo_changed_paths=("src/value.txt",),
        repo_publication="publish",
        repo_commit="head-revision",
        repo_artifact={"repo_artifact_type": "canonical-publish-request", "repo_transport_id": "fixture"},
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
            value = replace(candidate(), repo_commit=commit, repo_head_revision=commit)

            transport = load_repo_transport(work)
            self.assertEqual((transport.repo_kind, transport.repo_remote, transport.repo_branch), ("git", "origin", branch))
            receipt = invoke_repo_transport(work, value, transport)
            repo_artifact = verify_repo_receipt(value, transport, receipt)
            self.assertEqual(repo_artifact["repo_artifact_type"], "canonical-publish")
            self.assertEqual(repo_artifact["receipt"]["repo_artifact"]["repo_artifact_type"], "git-publish")
            self.assertEqual(repo_artifact["receipt"]["repo_artifact"]["repo_branch"], branch)

    def test_recorded_transport_round_trip_binds_request_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transport = RepoPublishTransport("fixture", "recorded", repo_record_path="agent/agent_tmp/publish-request.json")
            value = candidate()
            receipt = invoke_repo_transport(root, value, transport)
            repo_artifact = verify_repo_receipt(value, transport, receipt)
            self.assertEqual(repo_artifact["repo_artifact_type"], "canonical-publish")
            self.assertEqual(repo_artifact["repo_request_id"], value.repo_identity_digest)
            self.assertTrue((root / "agent/agent_tmp/publish-request.json").exists())
            request = json.loads((root / "agent/agent_tmp/publish-request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["repo_delivery"]["repo_identity_digest"], value.repo_identity_digest)

    def test_receipt_mismatch_is_rejected(self) -> None:
        value = candidate()
        transport = RepoPublishTransport("fixture", "recorded")
        receipt = dict(invoke_repo_transport(Path.cwd(), value, transport))
        receipt["repo_commit"] = "different-commit"
        with self.assertRaisesRegex(RepoPublishError, "commit"):
            verify_repo_receipt(value, transport, receipt)

    def test_argv_transport_receives_json_without_shell(self) -> None:
        script = (
            "import json,sys; d=json.load(sys.stdin)['repo_delivery']; "
            "print(json.dumps({'protocol':'metaflux.canonical-publish/v1',"
            "'repo_transport_id':'repo_argv-fixture','repo_status':'published',"
            "'repo_request_id':d['repo_identity_digest'],'repo_task_id':d['repo_task_id'],"
            "'repo_commit':d['repo_commit'],'repo_head_revision':d['repo_head_revision'],"
            "'repo_content_digest':d['repo_content_digest'],"
            "'repo_evidence_digest':d['repo_evidence_digest'],"
            "'repo_changed_paths':d['repo_changed_paths']}))"
        )
        transport = RepoPublishTransport("repo_argv-fixture", "argv", (sys.executable, "-c", script))
        value = candidate()
        receipt = invoke_repo_transport(Path.cwd(), value, transport)
        self.assertEqual(verify_repo_receipt(value, transport, receipt)["repo_transport_id"], "repo_argv-fixture")

    def test_transport_config_requires_argv_and_stays_explicit(self) -> None:
        with self.assertRaisesRegex(RepoPublishError, "argv"):
            RepoPublishTransport.from_mapping({"repo_id": "fixture", "repo_kind": "argv"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "transport.json"
            config.write_text(json.dumps({"repo_id": "fixture", "repo_kind": "recorded"}), encoding="utf-8")
            loaded = load_repo_transport(root, {"repo_publish_transport": "transport.json"})
            self.assertEqual((loaded.repo_transport_id, loaded.repo_kind), ("fixture", "recorded"))


if __name__ == "__main__":
    unittest.main()

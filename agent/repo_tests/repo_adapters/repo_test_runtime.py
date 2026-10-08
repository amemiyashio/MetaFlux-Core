#!/usr/bin/env python3
"""Contract tests for host adapter normalization into the public harness flow."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from agent.repo_tests.repo_fixtures import repo_fixture_plan, repo_fixture_self_check

from agent.repo_adapters.repo_runtime import RepoAdapterRuntime, run_repo_stream

ROOT = Path(__file__).resolve().parents[2]


class AdapterRuntimeIntegrationTests(unittest.TestCase):
    def make_root(self) -> tempfile.TemporaryDirectory[str]:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        shutil.copytree(ROOT / "repo_project", root / "agent" / "repo_project")
        repo_fixture_plan(root)
        (root / "agent" / "repo-goal.json").write_text(
            json.dumps({"repo_objective": "exercise adapter runtime"}) + "\n", encoding="utf-8"
        )
        (root / ".gitignore").write_text("agent/agent_tmp/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "adapter@example.invalid"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "Adapter Fixture"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
        repo_fixture_self_check(root)
        return temporary

    def test_all_adapters_forward_session_start_to_inspect(self) -> None:
        for adapter in ("generic", "codex", "claude", "zcode", "deepseek-harness"):
            temporary = self.make_root()
            try:
                response = RepoAdapterRuntime(adapter, temporary.name).handle(
                    {"event": "session-start", "request_id": f"session-{adapter}"}
                )
                self.assertEqual(response["adapter"], adapter)
                self.assertEqual(response["event"], "session-start")
                self.assertEqual(response["status"], "ready")
                self.assertEqual(response["next_action"], "run")
            finally:
                temporary.cleanup()

    def test_task_request_maps_to_public_run(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("deepseek-harness", temporary.name)
            normalized = runtime.normalize({
                "event": "task-request",
                "request_id": "run-1",
                "payload": {"task_id": "task-w4a16-route", "repo_agent_id": "agent-deepseek"},
            })
            self.assertEqual(runtime._event_args(normalized), [
                "run", "--repo-adapter", "deepseek-harness", "--repo-session-id", "run-1",
                "--repo-task-id", "task-w4a16-route", "--repo-agent-id", "agent-deepseek",
            ])
        finally:
            temporary.cleanup()

    def test_removed_tool_command_is_rejected(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("generic", temporary.name)
            normalized = runtime.normalize({
                "event": "tool-call", "request_id": "tool-1", "payload": {"command": "start"}
            })
            with self.assertRaisesRegex(ValueError, "removed project operation"):
                runtime._event_args(normalized)
        finally:
            temporary.cleanup()

    def test_project_control_events_map_to_unified_commands(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("deepseek-harness", temporary.name)
            handoff = runtime.normalize({
                "event": "handoff-request", "request_id": "handoff-1",
                "payload": {"repo_agent_id": "agent-a", "repo_lease_id": "lease-1", "reason": "interrupted"},
            })
            self.assertEqual(runtime._event_args(handoff), [
                "handoff", "--repo-agent-id", "agent-a", "--repo-lease-id", "lease-1",
                "--repo-reason", "interrupted",
            ])
            settle = runtime.normalize({
                "event": "settle-request", "request_id": "settle-1",
                "payload": {"repo_candidate_group_id": "group-a", "repo_winner_task_id": "task-a", "repo_check": ["python3 -c pass"]},
            })
            self.assertEqual(runtime._event_args(settle), [
                "settle", "--repo-candidate-group-id", "group-a", "--repo-winner-task-id", "task-a",
                "--repo-check", "python3 -c pass",
            ])
        finally:
            temporary.cleanup()

    def test_jsonl_stream_and_process_entrypoint(self) -> None:
        temporary = self.make_root()
        try:
            output = io.StringIO()
            run_repo_stream(RepoAdapterRuntime("generic", temporary.name), io.StringIO(""), output)
            self.assertEqual(json.loads(output.getvalue())["event"], "session-start")
            completed = subprocess.run(
                ["python3", "-B", str(ROOT / "repo_entry" / "repo_adapterctl.py"), "--adapter", "deepseek-harness", "--root", temporary.name],
                input='{"event":"session-start","request_id":"cli-1"}\n',
                capture_output=True,
                text=True,
                cwd=ROOT.parent,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["adapter"], "deepseek-harness")
        finally:
            temporary.cleanup()

    def test_all_adapter_jsonl_streams_claim_and_handoff(self) -> None:
        for adapter in ("generic", "codex", "claude", "zcode", "deepseek-harness"):
            with self.subTest(adapter=adapter):
                temporary = self.make_root()
                try:
                    runtime = RepoAdapterRuntime(adapter, temporary.name)
                    output = io.StringIO()
                    request = {"event": "run-request", "request_id": "claim-1", "payload": {
                        "repo_agent_id": "worker", "repo_task_id": "task-w4a16-route",
                    }}
                    run_repo_stream(runtime, io.StringIO(json.dumps(request) + "\n"), output)
                    claimed = json.loads(output.getvalue())
                    self.assertEqual(claimed["event"], "run-request")
                    self.assertEqual(claimed["status"], "implementing")
                    lease_id = claimed["payload"]["repo_scheduler"]["repo_lease_id"]
                    output = io.StringIO()
                    request = {"event": "interrupted", "request_id": "handoff-1", "payload": {
                        "repo_agent_id": "worker", "repo_lease_id": lease_id, "reason": "switch worker",
                    }}
                    run_repo_stream(runtime, io.StringIO(json.dumps(request) + "\n"), output)
                    handed = json.loads(output.getvalue())
                    self.assertEqual(handed["event"], "interrupted")
                    self.assertEqual(handed["status"], "ready")
                    self.assertEqual(handed["next_action"], "run")
                    self.assertTrue(Path(handed["payload"]["repo_scheduler"]["repo_workspace_path"]).is_dir())
                finally:
                    temporary.cleanup()

    def test_host_aliases_use_the_same_project_action_arguments(self) -> None:
        runtime = RepoAdapterRuntime("generic")
        checks = {"repo_parent_task_id": "parent", "repo_checks": ["python3 -c pass"], "evidence_bundle": {}}
        challenge = runtime.normalize({"event": "challenge-request", "payload": checks})
        settle = runtime.normalize({"event": "settle-request", "payload": checks})
        self.assertEqual(runtime._event_args(challenge), runtime._event_args(settle))
        run_payload = {"repo_agent_id": "worker", "repo_lease_id": "lease-1", "repo_execute": True}
        run_args = [runtime._event_args(runtime.normalize({"event": event, "payload": run_payload}))
                    for event in ("task-request", "repair-request", "run-request")]
        self.assertTrue(all(value == run_args[0] for value in run_args))
        delivery = runtime.normalize({"event": "delivery-request", "payload": {
            "evidence_bundle": {}, "repo_parent_task_id": "parent", "repo_publication": "publish",
            "repo_publish_transport": "transport.json",
        }})
        self.assertEqual(runtime._event_args(delivery), ["deliver", "--repo-parent-task-id", "parent",
                         "--repo-publication", "publish", "--publish-transport", "transport.json"])

    def test_adapter_preserves_project_blocker_diagnostics(self) -> None:
        runtime = RepoAdapterRuntime("generic")
        self.assertEqual(runtime._diagnostics(2, {"repo_blockers": ["acceptance missing"]}, ""), ["acceptance missing"])


if __name__ == "__main__":
    unittest.main()

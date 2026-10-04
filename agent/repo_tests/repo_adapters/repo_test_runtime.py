#!/usr/bin/env python3
"""Integration fixtures for the runtime adapter bridge."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from agent.repo_adapters.repo_runtime import RepoAdapterRuntime, run_repo_stream


ROOT = Path(__file__).resolve().parents[2]


class AdapterRuntimeIntegrationTests(unittest.TestCase):
    def make_root(self) -> tempfile.TemporaryDirectory[str]:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        source_project = ROOT / "repo_project"
        shutil.copytree(source_project, root / "agent" / "repo_project")
        (root / "agent" / "repo-goal.json").write_text(
            json.dumps({"repo_objective": "exercise adapter runtime"}) + "\n", encoding="utf-8"
        )
        (root / ".gitignore").write_text("agent/repo_tmp/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "adapter@example.invalid"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "Adapter Fixture"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
        return temporary

    @staticmethod
    def host_event(repo_adapter: str, repo_event: str, payload: dict, repo_request_id: str) -> dict:
        if repo_adapter in {"generic", "deepseek-harness"}:
            return {"event": repo_event, "payload": payload, "request_id": repo_request_id}
        if repo_adapter == "codex":
            return {
                "conversation_event": repo_event,
                "message_or_tool_payload": payload,
                "turn_id": repo_request_id,
            }
        return {"hook_event": repo_event, "hook_payload": payload, "session_id": repo_request_id}

    def test_all_adapters_forward_the_same_lifecycle_fixture(self) -> None:
        statuses: dict[str, list[tuple[str, str]]] = {}
        for adapter in ("generic", "codex", "claude", "zcode", "deepseek-harness"):
            temporary = self.make_root()
            try:
                runtime = RepoAdapterRuntime(adapter, temporary.name)
                sequence = [
                    ("session-start", {}, "session"),
                    (
                        "task-request",
                        {
                            "objective": "exercise adapter runtime",
                            "scope": ["src/"],
                            "owner": "project",
                            "risk": "component",
                            "publication": "local",
                            "task_id": "adapter-fixture",
                            "checks": ['unit:python3 -c "print(\'ok\')"'],
                            "success_conditions": ["check:unit"],
                            "replace": True,
                        },
                        "task",
                    ),
                    ("resume", {}, "resume"),
                    ("compact", {}, "compact"),
                    ("subagent-start", {}, "subagent"),
                    ("tool-call", {"command_or_tool": "next", "command": "next"}, "next"),
                    ("tool-result", {"exit_status": 0, "output": "ok", "command": "check"}, "check"),
                    ("challenge-request", {"evidence_bundle": {}, "metadata": {}}, "challenge"),
                    ("delivery-request", {"evidence_bundle": {}, "challenge_summary": {}}, "repo_delivery"),
                ]
                observed: list[tuple[str, str]] = []
                for event, payload, request_id in sequence:
                    response = runtime.handle(self.host_event(adapter, event, payload, request_id))
                    self.assertEqual(response["adapter"], adapter)
                    self.assertEqual(response["request_id"], request_id)
                    self.assertEqual(response["event"], event)
                    self.assertIn("next_action", response)
                    self.assertIsInstance(response["diagnostics"], list)
                    observed.append((response["status"], response["next_action"]))
                statuses[adapter] = observed
                self.assertEqual(observed[-1], ("delivered", "done"))
            finally:
                temporary.cleanup()
        expected = statuses["generic"]
        for adapter, observed in statuses.items():
            self.assertEqual(observed, expected, adapter)

    def test_interruption_and_invalid_input_are_structured(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("generic", temporary.name)
            response = runtime.handle({"event": "error", "payload": {"reason": "fixture failure"}, "request_id": "err-1"})
            self.assertEqual(response["status"], "blocked")
            self.assertEqual(response["next_action"], "resolve-blockers")
            self.assertTrue(response["diagnostics"])

            output = io.StringIO()
            run_repo_stream(runtime, io.StringIO("{bad json}\n"), output)
            document = json.loads(output.getvalue())
            self.assertEqual(document["event"], "error")
            self.assertEqual(document["status"], "blocked")
            self.assertEqual(document["request_id"], "line-1")
        finally:
            temporary.cleanup()

    def test_empty_stream_is_a_session_start(self) -> None:
        temporary = self.make_root()
        try:
            output = io.StringIO()
            run_repo_stream(RepoAdapterRuntime("generic", temporary.name), io.StringIO(""), output)
            document = json.loads(output.getvalue())
            self.assertEqual(document["event"], "session-start")
            self.assertEqual(document["request_id"], "session-start")
            self.assertEqual(document["status"], "ready")
        finally:
            temporary.cleanup()

    def test_adapterctl_process_entrypoint_emits_jsonl_for_each_adapter(self) -> None:
        entrypoint = ROOT / "repo_entry" / "repo_adapterctl.py"
        for adapter in ("generic", "codex", "claude", "zcode", "deepseek-harness"):
            temporary = self.make_root()
            try:
                completed = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "repo_entry" / "repo_adapterctl.py"), "--adapter", adapter, "--root", temporary.name],
                    input=json.dumps({"event": "session-start", "request_id": f"cli-{adapter}"}) + "\n",
                    capture_output=True,
                    text=True,
                    cwd=ROOT.parent,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                document = json.loads(completed.stdout)
                self.assertEqual(document["adapter"], adapter)
                self.assertEqual(document["event"], "session-start")
                self.assertEqual(document["status"], "ready")
            finally:
                temporary.cleanup()

    def test_host_event_aliases_cover_compact_and_tool_shapes(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("claude", temporary.name)
            compact = runtime.handle({"hook_event": "PostCompact", "session_id": "compact-1"})
            self.assertEqual(compact["event"], "compact")
            self.assertEqual(compact["request_id"], "compact-1")
            tool = runtime.handle({
                "hook_event": "ToolCall",
                "hook_payload": {"command_or_tool": "next"},
                "session_id": "tool-1",
            })
            self.assertEqual(tool["event"], "tool-call")
            self.assertEqual(tool["request_id"], "tool-1")
        finally:
            temporary.cleanup()

    def test_repair_event_reopens_a_repair_required_task(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("generic", temporary.name)
            task = runtime.handle({
                "event": "task-request",
                "request_id": "task-1",
                "payload": {
                    "objective": "exercise repair event",
                    "scope": ["src/"],
                    "checks": ['bad:python3 -c "raise SystemExit(3)"'],
                    "success_conditions": ["check:bad"],
                    "replace": True,
                },
            })
            self.assertEqual(task["status"], "ready")
            self.assertEqual(runtime.handle({
                "event": "tool-call",
                "request_id": "next-1",
                "payload": {"command": "next"},
            })["status"], "implementing")
            failed = runtime.handle({
                "event": "tool-result",
                "request_id": "check-1",
                "payload": {"command": "check", "exit_status": 3},
            })
            self.assertEqual(failed["status"], "checking")
            repaired = runtime.handle({
                "event": "repair-request",
                "request_id": "repair-1",
                "payload": {"reason": "fix fixture"},
            })
            self.assertEqual(repaired["event"], "repair-request")
            self.assertEqual(repaired["status"], "checking")
        finally:
            temporary.cleanup()

    def test_task_event_forwards_publish_transport_path(self) -> None:
        temporary = self.make_root()
        try:
            runtime = RepoAdapterRuntime("generic", temporary.name)
            response = runtime.handle({
                "event": "task-request",
                "request_id": "publish-task",
                "payload": {
                    "objective": "exercise publish transport",
                    "scope": ["src/"],
                    "success_conditions": ["check:unit"],
                    "checks": ['unit:python3 -c "print(\'ok\')"'],
                    "publication": "publish",
                    "publish_transport": "agent/repo_tmp/publish.json",
                    "replace": True,
                },
            })
            self.assertEqual(response["status"], "ready")
            run = json.loads((Path(temporary.name) / "agent" / "repo_tmp" / "harness" / "repo-run.json").read_text(encoding="utf-8"))
            self.assertEqual(run["repo_context"]["repo_metadata"]["repo_publish_transport"], "agent/repo_tmp/publish.json")
        finally:
            temporary.cleanup()

    def test_all_adapters_can_register_scheduler_agent(self) -> None:
        for adapter in ("generic", "codex", "claude", "zcode", "deepseek-harness"):
            temporary = self.make_root()
            try:
                runtime = RepoAdapterRuntime(adapter, temporary.name)
                response = runtime.handle(self.host_event(adapter, "tool-call", {
                    "command": "scheduler",
                    "scheduler_command": "register",
                    "repo_agent_id": f"agent-{adapter}",
                    "repo_adapter": adapter,
                    "repo_session_id": f"session-{adapter}",
                    "repo_capabilities": ["python"],
                }, f"register-{adapter}"))
                self.assertEqual(response["status"], "registered")
                self.assertEqual(response["payload"]["repo_scheduler_status"], "register")
            finally:
                temporary.cleanup()


if __name__ == "__main__":
    unittest.main()

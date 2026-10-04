"""Runtime bridge for host Agent lifecycle events.

The bridge owns transport translation only.  It normalizes host payloads and
forwards the lifecycle operation to :mod:`agent.repo_entry.repo_agentctl`; project
policy, evidence validation, and delivery remain in the single CLI.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
import shlex
from typing import Any, Iterable, Mapping, TextIO


REPO_ADAPTER_ROOT = Path(__file__).resolve()
REPO_EVENTS = frozenset(
    {
        "session-start",
        "task-request",
        "tool-call",
        "tool-result",
        "resume",
        "compact",
        "subagent-start",
        "challenge-request",
        "delivery-request",
        "run-request",
        "handoff-request",
        "settle-request",
        "replan-request",
        "repair-request",
        "interrupted",
        "error",
    }
)

REPO_EVENT_ALIASES = {
    "session_start": "session-start",
    "session-start": "session-start",
    "sessionstart": "session-start",
    "startup": "session-start",
    "start": "session-start",
    "task": "task-request",
    "task_request": "task-request",
    "task-request": "task-request",
    "user-task": "task-request",
    "user_task": "task-request",
    "tool_call": "tool-call",
    "tool-call": "tool-call",
    "toolcall": "tool-call",
    "tool": "tool-call",
    "tool_result": "tool-result",
    "tool-result": "tool-result",
    "toolresult": "tool-result",
    "result": "tool-result",
    "resume": "resume",
    "compact": "compact",
    "post-compact": "compact",
    "post_compact": "compact",
    "postcompact": "compact",
    "subagent_start": "subagent-start",
    "subagent-start": "subagent-start",
    "subagentstart": "subagent-start",
    "subagent": "subagent-start",
    "challenge": "challenge-request",
    "challenge_request": "challenge-request",
    "challenge-request": "challenge-request",
    "challengerequest": "challenge-request",
    "delivery": "delivery-request",
    "deliver": "delivery-request",
    "delivery_request": "delivery-request",
    "delivery-request": "delivery-request",
    "deliveryrequest": "delivery-request",
    "run": "run-request",
    "run_request": "run-request",
    "run-request": "run-request",
    "handoff": "handoff-request",
    "handoff_request": "handoff-request",
    "handoff-request": "handoff-request",
    "settle": "settle-request",
    "settle_request": "settle-request",
    "settle-request": "settle-request",
    "replan": "replan-request",
    "replan_request": "replan-request",
    "replan-request": "replan-request",
    "repair": "repair-request",
    "repair_request": "repair-request",
    "repair-request": "repair-request",
    "repairrequest": "repair-request",
    "interrupted": "interrupted",
    "interrupt": "interrupted",
    "error": "error",
}

REPO_INSPECT_EVENTS = frozenset({"session-start", "resume", "compact", "subagent-start"})
REPO_ALLOWED_EVENT_COMMANDS = frozenset({"inspect", "next", "check", "repair", "scheduler", "run", "handoff", "settle", "replan"})
REPO_VALID_RISKS = frozenset({"maintenance", "component", "cross-component", "performance", "release"})
REPO_VALID_PUBLICATIONS = frozenset({"local", "commit", "publish"})


class RepoAdapterRuntimeError(ValueError):
    """Invalid transport input or adapter declaration."""


@dataclass(frozen=True)
class RepoNormalizedEvent:
    """One host event after transport-specific field extraction."""

    repo_adapter: str
    repo_request_id: str
    repo_event: str
    repo_payload: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RepoAdapterRuntimeError(f"invalid adapter declaration {path}: {error}") from error
    if not isinstance(document, dict):
        raise RepoAdapterRuntimeError(f"adapter declaration {path} must contain an object")
    return document


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    return {"value": value}


def _first_value(document: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key and key in document and document[key] is not None:
            return document[key]
    return None


def _normalize_event(value: Any) -> str:
    if isinstance(value, Mapping):
        value = _first_value(value, "type", "name", "event", "kind")
    if not isinstance(value, str):
        raise RepoAdapterRuntimeError("event must be a string")
    normalized = REPO_EVENT_ALIASES.get(value.strip().lower().replace(" ", "-"))
    if normalized is None or normalized not in REPO_EVENTS:
        raise RepoAdapterRuntimeError(f"unsupported normalized event: {value}")
    return normalized


def _string_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        return [str(item) for item in value]
    return [str(value)]


class RepoAdapterRuntime:
    """Normalize and dispatch lifecycle events for one declared host adapter."""

    def __init__(self, repo_adapter: str = "generic", root: str | Path | None = None) -> None:
        if repo_adapter not in {"generic", "codex", "claude", "zcode", "deepseek-harness"}:
            raise RepoAdapterRuntimeError(f"unknown adapter: {repo_adapter}")
        self.repo_adapter = repo_adapter
        self.root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        self.declaration = _read_json(Path(__file__).resolve().parent / repo_adapter / "repo-adapter.json")
        self.mapping = self.declaration.get("repo_input_mapping", {})
        if not isinstance(self.mapping, Mapping):
            raise RepoAdapterRuntimeError(f"adapter {repo_adapter} has no input mapping")

    def normalize(self, raw: Mapping[str, Any]) -> RepoNormalizedEvent:
        if not isinstance(raw, Mapping):
            raise RepoAdapterRuntimeError("event input must be a JSON object")
        event_value = _first_value(
            raw,
            str(self.mapping.get("repo_event", "")),
            "event",
            "hook_event",
            "conversation_event",
            "type",
            "name",
        )
        # An empty hook invocation means session start.  This keeps the host
        # lifecycle hook useful when the host sends no payload on startup.
        if event_value is None:
            event_value = "session-start"
        event = _normalize_event(event_value)
        payload_key = str(self.mapping.get("repo_payload", ""))
        payload_value = _first_value(
            raw,
            payload_key,
            "payload",
            "hook_payload",
            "message_or_tool_payload",
            "message",
            "data",
        )
        payload = _as_mapping(payload_value)
        request_key = str(self.mapping.get("repo_request_id", ""))
        request_value = _first_value(raw, request_key, "request_id", "session_id", "turn_id", "id")
        request_id = str(request_value) if request_value is not None else "event-unknown"
        self._validate_required(event, payload)
        return RepoNormalizedEvent(self.repo_adapter, request_id, event, payload)

    @staticmethod
    def _validate_required(repo_event: str, payload: Mapping[str, Any]) -> None:
        requirements: dict[str, tuple[tuple[str, ...], str]] = {
            "task-request": (("objective",), "objective"),
            "tool-call": (("command_or_tool", "command", "tool"), "command_or_tool"),
            "tool-result": (("exit_status", "exit_code", "status"), "exit_status"),
            "challenge-request": (("evidence_bundle", "evidence", "metadata"), "evidence_bundle"),
            "delivery-request": (("evidence_bundle", "evidence", "challenge_summary"), "evidence_bundle"),
            "interrupted": (("reason", "message"), "reason"),
            "error": (("reason", "message", "error"), "reason"),
        }
        if repo_event not in requirements:
            return
        aliases, label = requirements[repo_event]
        if not any(key in payload for key in aliases):
            raise RepoAdapterRuntimeError(f"{repo_event} requires payload.{label}")

    def _start_args(self, payload: Mapping[str, Any]) -> list[str]:
        objective = payload.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise RepoAdapterRuntimeError("task-request requires a non-empty payload.objective")
        args = ["start", "--repo-objective", objective]
        for field, flag in (("scope", "--repo-scope"), ("success_conditions", "--success-condition"), ("checks", "--check"), ("checkers", "--checker")):
            for value in _string_values(payload.get(field)):
                args.extend((flag, value))
        owner = payload.get("owner")
        if isinstance(owner, str) and owner.strip():
            args.extend(("--repo-owner", owner))
        risk = payload.get("risk")
        if risk in REPO_VALID_RISKS:
            args.extend(("--repo-risk", str(risk)))
        shell_profile = payload.get("repo_shell_profile", payload.get("shell_profile"))
        if isinstance(shell_profile, str) and shell_profile.strip():
            args.extend(("--repo-shell-profile", shell_profile.strip()))
        publication = payload.get("publication")
        if publication in REPO_VALID_PUBLICATIONS:
            args.extend(("--repo-publication", str(publication)))
        task_id = payload.get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            args.extend(("--repo-task-id", task_id))
        publish_transport = payload.get("publish_transport")
        if isinstance(publish_transport, str) and publish_transport.strip():
            args.extend(("--publish-transport", publish_transport))
        if payload.get("replace") is True:
            args.append("--replace")
        return args

    def _event_args(self, event: RepoNormalizedEvent) -> list[str]:
        payload = event.repo_payload
        if event.repo_event in REPO_INSPECT_EVENTS:
            return ["inspect"]
        if event.repo_event == "task-request":
            return self._start_args(payload)
        if event.repo_event in {"tool-call", "tool-result"}:
            requested = _first_value(payload, "harness_command", "agentctl_command", "command")
            if isinstance(requested, str) and requested.startswith("scheduler "):
                return shlex.split(requested)
            if requested == "scheduler":
                scheduler_command = payload.get("scheduler_command")
                if not isinstance(scheduler_command, str) or not scheduler_command.strip():
                    return ["scheduler", "inspect"]
                args = ["scheduler", scheduler_command]
                for key, flag in (
                    ("repo_agent_id", "--repo-agent-id"),
                    ("repo_adapter", "--repo-adapter"),
                    ("repo_session_id", "--repo-session-id"),
                    ("repo_lease_id", "--repo-lease-id"),
                    ("repo_task_id", "--repo-task-id"),
                    ("repo_parent_task_id", "--repo-parent-task-id"),
                    ("repo_candidate_group_id", "--repo-candidate-group-id"),
                    ("repo_reason", "--repo-reason"),
                    ("repo_phase", "--repo-phase"),
                    ("repo_next_action", "--repo-next-action"),
                    ("repo_commit", "--repo-commit"),
                    ("repo_evidence_digest", "--repo-evidence-digest"),
                    ("repo_snapshot", "--repo-snapshot"),
                    ("repo_title", "--repo-title"),
                    ("repo_description", "--repo-description"),
                    ("repo_owner", "--repo-owner"),
                    ("repo_risk", "--repo-risk"),
                    ("repo_shell_profile", "--repo-shell-profile"),
                ):
                    value = payload.get(key)
                    if value is not None:
                        args.extend((flag, json.dumps(value, sort_keys=True) if isinstance(value, Mapping) else str(value)))
                for value in _string_values(payload.get("repo_capabilities")):
                    args.extend(("--repo-capability", value))
                for value in _string_values(payload.get("repo_required_capabilities")):
                    args.extend(("--repo-required-capability", value))
                for value in _string_values(payload.get("repo_acceptance")):
                    args.extend(("--repo-acceptance", value))
                for value in _string_values(payload.get("repo_depends_on")):
                    args.extend(("--repo-depends-on", value))
                for value in _string_values(payload.get("repo_scope")):
                    args.extend(("--repo-scope", value))
                if payload.get("repo_acceptance_passed") is True:
                    args.append("--repo-acceptance-passed")
                if payload.get("repo_acceptance_passed") is False:
                    args.append("--repo-acceptance-failed")
                return args
            if requested in REPO_ALLOWED_EVENT_COMMANDS:
                return [str(requested)]
            return ["inspect"]
        if event.repo_event == "challenge-request":
            args = ["challenge"]
            for value in _string_values(payload.get("checkers", payload.get("checker"))):
                args.extend(("--checker", value))
            metadata = payload.get("metadata")
            if isinstance(metadata, Mapping):
                args.extend(("--repo-metadata", json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"))))
            for finding in payload.get("findings", []):
                if isinstance(finding, Mapping):
                    args.extend(("--finding", json.dumps(dict(finding), sort_keys=True, separators=(",", ":"))))
            return args
        if event.repo_event == "delivery-request":
            return ["deliver"]
        if event.repo_event == "run-request":
            return ["run"]
        if event.repo_event == "handoff-request":
            args = ["handoff"]
            for key, flag in (("repo_agent_id", "--repo-agent-id"), ("repo_lease_id", "--repo-lease-id"), ("reason", "--repo-reason")):
                value = payload.get(key)
                if value is not None:
                    args.extend((flag, str(value)))
            return args
        if event.repo_event == "settle-request":
            args = ["settle"]
            for key, flag in (("repo_candidate_group_id", "--repo-candidate-group-id"), ("repo_parent_task_id", "--repo-parent-task-id"), ("repo_winner_task_id", "--repo-winner-task-id")):
                value = payload.get(key)
                if value is not None:
                    args.extend((flag, str(value)))
            for value in _string_values(payload.get("repo_check")):
                args.extend(("--repo-check", value))
            return args
        if event.repo_event == "replan-request":
            patch = payload.get("repo_patch") or payload.get("patch")
            if patch is None:
                raise RepoAdapterRuntimeError("replan-request requires payload.repo_patch")
            return ["replan", "--repo-patch", json.dumps(patch, sort_keys=True) if isinstance(patch, Mapping) else str(patch)]
        if event.repo_event == "repair-request":
            args = ["repair"]
            reason = _first_value(payload, "reason", "message")
            if reason is not None:
                args.extend(("--reason", str(reason)))
            return args
        if event.repo_event in {"interrupted", "error"}:
            reason = _first_value(payload, "reason", "message", "error")
            args = ["recover", "--reason", str(reason)]
            if payload.get("keep_blocked") is True:
                args.append("--keep-blocked")
            return args
        raise RepoAdapterRuntimeError(f"no command mapping for {event.repo_event}")

    def _invoke(self, args: list[str]) -> tuple[int, dict[str, Any], str]:
        from agent.repo_entry.repo_agentctl import repo_main

        output = io.StringIO()
        errors = io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = repo_main(["--json", "--root", str(self.root), *args])
        raw = output.getvalue().strip()
        try:
            result = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            result = {}
        if not isinstance(result, dict):
            result = {}
        return code, result, errors.getvalue().strip()

    def _ensure_plan_task(self, payload: Mapping[str, Any]) -> None:
        """Materialize an external task request in the canonical plan before start."""

        task_id = payload.get("task_id")
        objective = payload.get("objective")
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(objective, str) or not objective.strip():
            return
        from agent.repo_engine.repo_plan import load_repo_plan, repo_plan_view

        plan = load_repo_plan(self.root)
        if any(task.get("repo_id") == task_id for task in repo_plan_view(plan)["repo_tasks"]):
            return
        code, result, stderr = self._invoke(
            [
                "plan",
                "add",
                "--repo-task-id",
                task_id,
                "--repo-title",
                objective,
            ]
        )
        if code:
            detail = result.get("repo_blockers") or [stderr or "plan task creation failed"]
            raise RepoAdapterRuntimeError(str(detail[0]))

    @staticmethod
    def _diagnostics(code: int, result: Mapping[str, Any], stderr: str) -> list[str]:
        values: list[str] = []
        for key in ("blockers", "diagnostics"):
            value = result.get(key, [])
            if isinstance(value, list):
                values.extend(str(item) for item in value)
            elif value:
                values.append(str(value))
        if stderr:
            values.append(stderr)
        if code != 0 and not values:
            values.append("agentctl returned a non-zero status")
        return list(dict.fromkeys(values))

    def handle(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        try:
            event = self.normalize(raw)
            if event.repo_event == "task-request":
                self._ensure_plan_task(event.repo_payload)
            code, result, stderr = self._invoke(self._event_args(event))
            status = str(result.get("repo_status", "blocked" if code else "ready"))
            next_value = result.get("repo_next_action")
            next_value = str(next_value) if next_value else ("done" if status == "delivered" else "resolve-blockers")
            return {
                "protocol_version": str(self.declaration.get("repo_protocol_version", "1")),
                "adapter": self.repo_adapter,
                "request_id": event.repo_request_id,
                "event": event.repo_event,
                "status": status,
                "next_action": next_value,
                "payload": result,
                "diagnostics": self._diagnostics(code, result, stderr),
            }
        except (RepoAdapterRuntimeError, OSError, ValueError, TypeError, KeyError) as error:
            request_value = _first_value(raw, "request_id", "session_id", "turn_id", "id") if isinstance(raw, Mapping) else None
            return {
                "protocol_version": str(self.declaration.get("repo_protocol_version", "1")),
                "adapter": self.repo_adapter,
                "request_id": str(request_value) if request_value is not None else "event-unknown",
                "event": "error",
                "status": "blocked",
                "next_action": "resolve-blockers",
                "payload": {},
                "diagnostics": [str(error)],
            }


def run_repo_stream(runtime: RepoAdapterRuntime, stream: TextIO, output: TextIO) -> int:
    """Process JSONL input and emit one compact normalized response per event."""

    saw_input = False
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        saw_input = True
        try:
            document = json.loads(line)
        except json.JSONDecodeError as error:
            response = {
                "protocol_version": str(runtime.declaration.get("repo_protocol_version", "1")),
                "adapter": runtime.repo_adapter,
                "request_id": f"line-{line_number}",
                "event": "error",
                "status": "blocked",
                "next_action": "resolve-blockers",
                "payload": {},
                "diagnostics": [f"invalid JSON input: {error.msg}"],
            }
            output.write(json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n")
            continue
        documents = document if isinstance(document, list) else [document]
        for item in documents:
            response = runtime.handle(item)
            output.write(json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n")
        output.flush()
    if not saw_input:
        response = runtime.handle({"event": "session-start", "request_id": "session-start"})
        output.write(json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n")
        output.flush()
    return 0

"""Runtime bridge for host Agent lifecycle events.

The bridge owns transport translation only.  It normalizes host payloads and
forwards the lifecycle operation to :mod:`agent.entry.agentctl`; project
policy, evidence validation, and delivery remain in the single CLI.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO


ADAPTER_ROOT = Path(__file__).resolve()
EVENTS = frozenset(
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
        "repair-request",
        "interrupted",
        "error",
    }
)

EVENT_ALIASES = {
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
    "repair": "repair-request",
    "repair_request": "repair-request",
    "repair-request": "repair-request",
    "repairrequest": "repair-request",
    "interrupted": "interrupted",
    "interrupt": "interrupted",
    "error": "error",
}

INSPECT_EVENTS = frozenset({"session-start", "resume", "compact", "subagent-start"})
ALLOWED_EVENT_COMMANDS = frozenset({"inspect", "next", "check", "repair"})
VALID_RISKS = frozenset({"maintenance", "component", "cross-component", "performance", "release"})
VALID_PUBLICATIONS = frozenset({"local", "commit", "publish"})


class AdapterRuntimeError(ValueError):
    """Invalid transport input or adapter declaration."""


@dataclass(frozen=True)
class NormalizedEvent:
    """One host event after transport-specific field extraction."""

    adapter: str
    request_id: str
    event: str
    payload: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AdapterRuntimeError(f"invalid adapter declaration {path}: {error}") from error
    if not isinstance(document, dict):
        raise AdapterRuntimeError(f"adapter declaration {path} must contain an object")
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
        raise AdapterRuntimeError("event must be a string")
    normalized = EVENT_ALIASES.get(value.strip().lower().replace(" ", "-"))
    if normalized is None or normalized not in EVENTS:
        raise AdapterRuntimeError(f"unsupported normalized event: {value}")
    return normalized


def _string_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        return [str(item) for item in value]
    return [str(value)]


class AdapterRuntime:
    """Normalize and dispatch lifecycle events for one declared host adapter."""

    def __init__(self, adapter: str = "generic", root: str | Path | None = None) -> None:
        if adapter not in {"generic", "codex", "claude", "zcode"}:
            raise AdapterRuntimeError(f"unknown adapter: {adapter}")
        self.adapter = adapter
        self.root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        self.declaration = _read_json(Path(__file__).resolve().parent / adapter / "adapter.json")
        self.mapping = self.declaration.get("input_mapping", {})
        if not isinstance(self.mapping, Mapping):
            raise AdapterRuntimeError(f"adapter {adapter} has no input mapping")

    def normalize(self, raw: Mapping[str, Any]) -> NormalizedEvent:
        if not isinstance(raw, Mapping):
            raise AdapterRuntimeError("event input must be a JSON object")
        event_value = _first_value(
            raw,
            str(self.mapping.get("event", "")),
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
        payload_key = str(self.mapping.get("payload", ""))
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
        request_key = str(self.mapping.get("request_id", ""))
        request_value = _first_value(raw, request_key, "request_id", "session_id", "turn_id", "id")
        request_id = str(request_value) if request_value is not None else "event-unknown"
        self._validate_required(event, payload)
        return NormalizedEvent(self.adapter, request_id, event, payload)

    @staticmethod
    def _validate_required(event: str, payload: Mapping[str, Any]) -> None:
        requirements: dict[str, tuple[tuple[str, ...], str]] = {
            "task-request": (("objective",), "objective"),
            "tool-call": (("command_or_tool", "command", "tool"), "command_or_tool"),
            "tool-result": (("exit_status", "exit_code", "status"), "exit_status"),
            "challenge-request": (("evidence_bundle", "evidence", "metadata"), "evidence_bundle"),
            "delivery-request": (("evidence_bundle", "evidence", "challenge_summary"), "evidence_bundle"),
            "interrupted": (("reason", "message"), "reason"),
            "error": (("reason", "message", "error"), "reason"),
        }
        if event not in requirements:
            return
        aliases, label = requirements[event]
        if not any(key in payload for key in aliases):
            raise AdapterRuntimeError(f"{event} requires payload.{label}")

    def _start_args(self, payload: Mapping[str, Any]) -> list[str]:
        objective = payload.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise AdapterRuntimeError("task-request requires a non-empty payload.objective")
        args = ["start", "--objective", objective]
        for field, flag in (("scope", "--scope"), ("success_conditions", "--success-condition"), ("checks", "--check"), ("checkers", "--checker")):
            for value in _string_values(payload.get(field)):
                args.extend((flag, value))
        owner = payload.get("owner")
        if isinstance(owner, str) and owner.strip():
            args.extend(("--owner", owner))
        risk = payload.get("risk")
        if risk in VALID_RISKS:
            args.extend(("--risk", str(risk)))
        publication = payload.get("publication")
        if publication in VALID_PUBLICATIONS:
            args.extend(("--publication", str(publication)))
        task_id = payload.get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            args.extend(("--task-id", task_id))
        publish_transport = payload.get("publish_transport")
        if isinstance(publish_transport, str) and publish_transport.strip():
            args.extend(("--publish-transport", publish_transport))
        if payload.get("replace") is True:
            args.append("--replace")
        return args

    def _event_args(self, event: NormalizedEvent) -> list[str]:
        payload = event.payload
        if event.event in INSPECT_EVENTS:
            return ["inspect"]
        if event.event == "task-request":
            return self._start_args(payload)
        if event.event in {"tool-call", "tool-result"}:
            requested = _first_value(payload, "harness_command", "agentctl_command", "command")
            if requested in ALLOWED_EVENT_COMMANDS:
                return [str(requested)]
            return ["inspect"]
        if event.event == "challenge-request":
            args = ["challenge"]
            for value in _string_values(payload.get("checkers", payload.get("checker"))):
                args.extend(("--checker", value))
            metadata = payload.get("metadata")
            if isinstance(metadata, Mapping):
                args.extend(("--metadata", json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"))))
            for finding in payload.get("findings", []):
                if isinstance(finding, Mapping):
                    args.extend(("--finding", json.dumps(dict(finding), sort_keys=True, separators=(",", ":"))))
            return args
        if event.event == "delivery-request":
            return ["deliver"]
        if event.event == "repair-request":
            args = ["repair"]
            reason = _first_value(payload, "reason", "message")
            if reason is not None:
                args.extend(("--reason", str(reason)))
            return args
        if event.event in {"interrupted", "error"}:
            reason = _first_value(payload, "reason", "message", "error")
            args = ["recover", "--reason", str(reason)]
            if payload.get("keep_blocked") is True:
                args.append("--keep-blocked")
            return args
        raise AdapterRuntimeError(f"no command mapping for {event.event}")

    def _invoke(self, args: list[str]) -> tuple[int, dict[str, Any], str]:
        from agent.entry.agentctl import main

        output = io.StringIO()
        errors = io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(["--json", "--root", str(self.root), *args])
        raw = output.getvalue().strip()
        try:
            result = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            result = {}
        if not isinstance(result, dict):
            result = {}
        return code, result, errors.getvalue().strip()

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
            code, result, stderr = self._invoke(self._event_args(event))
            status = str(result.get("status", "blocked" if code else "ready"))
            next_value = result.get("next_action")
            next_action = str(next_value) if next_value else ("done" if status == "delivered" else "resolve-blockers")
            return {
                "protocol_version": str(self.declaration.get("protocol_version", "1")),
                "adapter": self.adapter,
                "request_id": event.request_id,
                "event": event.event,
                "status": status,
                "next_action": next_action,
                "payload": result,
                "diagnostics": self._diagnostics(code, result, stderr),
            }
        except (AdapterRuntimeError, OSError, ValueError, TypeError, KeyError) as error:
            request_value = _first_value(raw, "request_id", "session_id", "turn_id", "id") if isinstance(raw, Mapping) else None
            return {
                "protocol_version": str(self.declaration.get("protocol_version", "1")),
                "adapter": self.adapter,
                "request_id": str(request_value) if request_value is not None else "event-unknown",
                "event": "error",
                "status": "blocked",
                "next_action": "resolve-blockers",
                "payload": {},
                "diagnostics": [str(error)],
            }


def run_stream(runtime: AdapterRuntime, stream: TextIO, output: TextIO) -> int:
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
                "protocol_version": str(runtime.declaration.get("protocol_version", "1")),
                "adapter": runtime.adapter,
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

#!/usr/bin/env python3
"""Small command line interface for the MetaFlux project harness."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    _repository = Path(__file__).resolve().parents[2]
    if str(_repository) not in sys.path:
        sys.path.insert(0, str(_repository))

from agent.engine.context import CheckSpec, ContextError, TaskContext, context_from_dict
from agent.engine.diagnostics import Finding, blocking_findings, next_action
from agent.engine.evidence import EvidenceBundle, aggregate_evidence, evidence_from_dict, run_check
from agent.engine.git_guard import GitGuardError, head, snapshot, validate_scope
from agent.engine.state import WorkState, initial_state, load_state, save_state
from agent.engine.transitions import TransitionError, transition


class HarnessError(RuntimeError):
    """Expected command failure with a concise user-facing message."""


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]


def _paths(root: Path) -> dict[str, Path]:
    directory = root / "agent" / "tmp" / "harness"
    return {
        "directory": directory,
        "task": directory / "task.json",
        "state": directory / "state.json",
        "evidence": directory / "evidence.json",
        "findings": directory / "findings.json",
        "delivery": directory / "delivery.json",
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _goal_objective(root: Path) -> str:
    goal = _read_json(root / "agent" / "goal.json", {}) or {}
    objective = goal.get("objective", "")
    return objective if isinstance(objective, str) else ""


def _load_context(root: Path) -> TaskContext:
    paths = _paths(root)
    if not paths["task"].exists():
        raise HarnessError("no active task; run start first")
    try:
        return context_from_dict(_read_json(paths["task"], {}))
    except (ContextError, TypeError, KeyError, ValueError) as error:
        raise HarnessError(f"invalid task context: {error}") from error


def _load_work_state(root: Path) -> WorkState:
    path = _paths(root)["state"]
    if not path.exists():
        raise HarnessError("no active task; run start first")
    try:
        return load_state(path)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise HarnessError(f"invalid work state: {error}") from error


def _emit(document: dict[str, Any], json_mode: bool) -> None:
    if json_mode:
        print(json.dumps(document, indent=2, sort_keys=True))
        return
    print(f"status: {document.get('status', 'unknown')}")
    if document.get("next_action"):
        print(f"next: {document['next_action']}")
    if document.get("message"):
        print(document["message"])
    for item in document.get("blockers", []):
        print(f"blocker: {item}")
    for finding in document.get("findings", []):
        print(f"finding: {finding.get('severity', 'unknown')} {finding.get('id', '')}: {finding.get('claim', '')}")


def _document(state: WorkState, **extra: Any) -> dict[str, Any]:
    result = state.to_dict()
    result.update(extra)
    result["next_action"] = next_action(state.status, state.findings, state.blockers, state.challenge_complete)
    return result


def _parse_check(value: str, index: int) -> CheckSpec:
    value = value.strip()
    if value.startswith("{"):
        try:
            document = json.loads(value)
        except json.JSONDecodeError as error:
            raise HarnessError(f"invalid check JSON: {error}") from error
        if "id" not in document:
            document["id"] = f"check-{index}"
        try:
            return CheckSpec.from_dict(document, index)
        except ContextError as error:
            raise HarnessError(str(error)) from error
    if ":" in value:
        check_id, command = value.split(":", 1)
        check_id = check_id.strip()
    else:
        check_id, command = f"check-{index}", value
    argv = shlex.split(command)
    if not argv:
        raise HarnessError("check command must not be empty")
    return CheckSpec(check_id, tuple(argv))


def _cmd_inspect(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    if not paths["state"].exists():
        return {
            "status": "ready",
            "next_action": "start-task",
            "objective": _goal_objective(root),
            "scope": [],
            "owner": "project",
            "blockers": [],
            "findings": [],
            "message": "No active task.",
        }
    state = _load_work_state(root)
    return _document(state)


def _cmd_start(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    if paths["state"].exists() and not args.replace:
        raise HarnessError("an active task already exists; use --replace to start a new task")
    checks = tuple(_parse_check(value, index + 1) for index, value in enumerate(args.check))
    context = TaskContext(
        objective=args.objective or _goal_objective(root),
        success_conditions=tuple(args.success_condition),
        scope=tuple(args.scope),
        owner=args.owner,
        risk=args.risk,
        checks=checks,
        publication=args.publication,
        task_id=args.task_id,
    )
    try:
        context = context_from_dict(context.to_dict())
    except ContextError as error:
        raise HarnessError(str(error)) from error
    state = initial_state(objective=context.objective, scope=context.scope, owner=context.owner, task_id=context.task_id)
    try:
        state.base_revision = head(root)
    except GitGuardError:
        state.base_revision = None
    _write_json(paths["task"], context.to_dict())
    save_state(paths["state"], state)
    return _document(state, message="Task context created.", base_revision=state.base_revision)


def _cmd_next(root: Path) -> dict[str, Any]:
    state = _load_work_state(root)
    if state.status == "ready":
        try:
            transition(state, "start")
        except TransitionError as error:
            raise HarnessError(str(error)) from error
        save_state(_paths(root)["state"], state)
        return _document(state, message="Implementation started.")
    return _document(state)


def _cmd_check(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.status != "implementing":
        raise HarnessError(f"checks require implementing state, found {state.status}")
    transition(state, "begin-check")
    results = tuple(run_check(check, cwd=str(root)) for check in context.checks)
    try:
        snapshot_data = snapshot(root)
    except GitGuardError:
        snapshot_data = {}
    bundle = aggregate_evidence(
        results,
        base_revision=state.base_revision,
        head_revision=snapshot_data.get("head_revision"),
        content_digest=snapshot_data.get("content_digest"),
        metadata={"changed_paths": snapshot_data.get("changed_paths", [])},
    )
    _write_json(paths["evidence"], bundle.to_dict())
    state.evidence = [result.to_dict() for result in bundle.results]
    state.head_revision = bundle.head_revision
    save_state(paths["state"], state)
    return _document(state, evidence=bundle.to_dict(), message="Checks executed.")


def _load_cli_findings(values: Iterable[str]) -> list[Finding]:
    findings: list[Finding] = []
    for value in values:
        path = Path(value)
        raw = _read_json(path) if path.exists() else json.loads(value)
        documents = raw if isinstance(raw, list) else [raw]
        findings.extend(Finding.from_dict(document) for document in documents)
    ids = [finding.id for finding in findings]
    if len(ids) != len(set(ids)):
        raise HarnessError("finding ids must be unique")
    return findings


def _cmd_challenge(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    state = _load_work_state(root)
    if state.status != "checking":
        raise HarnessError(f"challenge requires checking state, found {state.status}")
    findings = _load_cli_findings(args.finding)
    evidence = evidence_from_dict(_read_json(paths["evidence"], {})) if paths["evidence"].exists() else None
    if evidence is None or not evidence.results:
        findings.append(Finding("MF-EVIDENCE-001", "blocking", "evidence", "No executable check evidence was recorded.", remediation="Run at least one focused check."))
    elif not evidence.passed:
        for result in evidence.results:
            if result.status != "passed" and not (result.status == "skipped" and result.optional):
                findings.append(Finding(
                    f"MF-CHECK-{result.id}",
                    "blocking",
                    "correctness",
                    f"Check {result.id} did not pass ({result.status}).",
                    evidence=(f"evidence.results[{result.id}]",),
                    remediation="Fix the reported check failure and run checks again.",
                ))
    state.findings = findings
    _write_json(paths["findings"], [finding.to_dict() for finding in findings])
    if blocking_findings(findings):
        transition(state, "challenge-fail")
    else:
        transition(state, "challenge-pass")
    save_state(paths["state"], state)
    return _document(state, findings=[finding.to_dict() for finding in findings], message="Challenge completed.")


def _cmd_deliver(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.status != "checking":
        raise HarnessError(f"delivery requires checking state, found {state.status}")
    try:
        changed = validate_scope(root, context.scope)
        snapshot_data = snapshot(root)
        evidence = evidence_from_dict(_read_json(paths["evidence"], {})) if paths["evidence"].exists() else None
        if evidence is None or not evidence.results or not evidence.passed:
            raise GitGuardError("delivery requires a passing evidence bundle")
        if evidence.base_revision != state.base_revision:
            raise GitGuardError("evidence base revision does not match the task base")
        if evidence.head_revision != snapshot_data.get("head_revision"):
            raise GitGuardError("evidence HEAD is stale; run checks again")
        if evidence.content_digest != snapshot_data.get("content_digest"):
            raise GitGuardError("evidence content digest is stale; run checks again")
        transition(state, "deliver")
    except (GitGuardError, TransitionError) as error:
        raise HarnessError(str(error)) from error
    delivery = {
        "task_id": context.task_id,
        "objective": context.objective,
        "base_revision": state.base_revision,
        "head_revision": snapshot_data["head_revision"],
        "content_digest": snapshot_data["content_digest"],
        "changed_paths": changed,
        "publication": context.publication,
        "status": "delivered",
    }
    _write_json(paths["delivery"], delivery)
    state.head_revision = str(snapshot_data["head_revision"])
    save_state(paths["state"], state)
    return _document(state, delivery=delivery, message="Delivery recorded; no commit was created by the harness.")


def _cmd_recover(root: Path) -> dict[str, Any]:
    state = _load_work_state(root)
    if state.status not in {"blocked", "repair-required"}:
        raise HarnessError(f"recovery requires blocked or repair-required state, found {state.status}")
    transition(state, "recover")
    save_state(_paths(root)["state"], state)
    return _document(state, message="Task reopened for implementation.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentctl", description="MetaFlux project harness")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    parser.add_argument("--json", action="store_true", dest="json_mode", help="emit machine-readable JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect", help="show the active task and next action")
    start = subparsers.add_parser("start", help="create a task context")
    start.add_argument("--objective")
    start.add_argument("--success-condition", action="append", default=[])
    start.add_argument("--scope", action="append", default=[])
    start.add_argument("--owner", default="project")
    start.add_argument("--risk", choices=["maintenance", "component", "cross-component", "performance", "release"], default="component")
    start.add_argument("--publication", choices=["local", "commit", "publish"], default="local")
    start.add_argument("--task-id", default="task-0001")
    start.add_argument("--check", action="append", default=[], help="ID:command or JSON check object; repeatable")
    start.add_argument("--replace", action="store_true")
    subparsers.add_parser("next", help="advance the next safe task boundary")
    subparsers.add_parser("check", help="run the task checks")
    challenge = subparsers.add_parser("challenge", help="evaluate evidence and findings")
    challenge.add_argument("--finding", action="append", default=[], help="finding JSON or path to a finding JSON file")
    subparsers.add_parser("deliver", help="record a guarded delivery")
    subparsers.add_parser("recover", help="reopen a blocked task")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    root = _root(args)
    commands = {
        "inspect": lambda: _cmd_inspect(root),
        "start": lambda: _cmd_start(root, args),
        "next": lambda: _cmd_next(root),
        "check": lambda: _cmd_check(root),
        "challenge": lambda: _cmd_challenge(root, args),
        "deliver": lambda: _cmd_deliver(root),
        "recover": lambda: _cmd_recover(root),
    }
    try:
        document = commands[args.command]()
    except (HarnessError, OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"status": "blocked", "next_action": "resolve-blockers", "blockers": [str(error)], "findings": []}, args.json_mode)
        return 2
    _emit(document, args.json_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

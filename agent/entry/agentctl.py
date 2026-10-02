#!/usr/bin/env python3
"""Single command entrypoint for the MetaFlux project harness."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__ in {None, ""}:
    _repository = Path(__file__).resolve().parents[2]
    if str(_repository) not in sys.path:
        sys.path.insert(0, str(_repository))

from agent.engine.context import CheckSpec, ContextError, TaskContext, context_from_dict
from agent.engine.challenge import run_challenge as _run_challenge_api
from agent.engine.diagnostics import Finding, blocking_findings, findings_digest, next_action
from agent.engine.delivery import Delivery, DeliveryError
from agent.engine.evidence import (
    EvidenceBundle,
    aggregate_evidence,
    bind_success_conditions_to_evidence,
    evidence_from_dict,
    run_check,
)
from agent.engine.git_guard import GitGuardError, commit_paths, head, snapshot, validate_scope
from agent.engine.locks import LockError, task_lock
from agent.engine.policy import PolicyError, route_task_context
from agent.engine.publish import PublishError, invoke_transport, load_transport, verify_receipt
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
        "diagnostics": directory / "diagnostics.json",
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
    path = _paths(root)["task"]
    if not path.exists():
        raise HarnessError("no active task; run start first")
    try:
        return context_from_dict(_read_json(path, {}))
    except (ContextError, TypeError, KeyError, ValueError) as error:
        raise HarnessError(f"invalid task context: {error}") from error


def _load_work_state(root: Path) -> WorkState:
    path = _paths(root)["state"]
    if not path.exists():
        raise HarnessError("no active task; run start first")
    try:
        state = load_state(path)
        # Findings are owned by findings.json.  Hydrate them only for the
        # in-memory transition checks; the state document stores their IDs.
        findings_path = _paths(root)["findings"]
        raw_findings = _read_json(findings_path, None)
        if state.finding_ids and not isinstance(raw_findings, list):
            raise HarnessError("persisted findings are missing for the task state")
        if raw_findings is not None and not isinstance(raw_findings, list):
            raise HarnessError("persisted findings must be a JSON array")
        if isinstance(raw_findings, list):
            loaded = [Finding.from_dict(item) for item in raw_findings]
            loaded_ids = tuple(item.id for item in loaded)
            if loaded_ids != state.finding_ids:
                raise HarnessError("persisted findings do not match the task state")
            loaded_digest = findings_digest(loaded)
            if state.findings_digest != loaded_digest:
                raise HarnessError("persisted findings digest does not match the task state")
            state.findings = loaded
            state.finding_ids = loaded_ids
            state.findings_digest = loaded_digest
            state.next_action = next_action(state.status, state.findings, state.blockers, state.challenge_complete)
        elif state.findings_digest is not None:
            raise HarnessError("persisted findings are missing for the task state")
        return state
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
    # Findings remain canonical in findings.json; responses expand them for
    # agents so inspect/next still expose the actionable remediation directly.
    result["findings"] = [finding.to_dict() for finding in state.findings]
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


def _load_risk_profile(root: Path, risk: str) -> dict[str, Any]:
    document = _read_json(root / "agent" / "project" / "risk-profiles.json", {}) or {}
    profiles = document.get("profiles", {})
    profile = profiles.get(risk, {}) if isinstance(profiles, Mapping) else {}
    result = dict(profile) if isinstance(profile, Mapping) else {}
    result.setdefault("id", risk)
    return result


def _route(root: Path, context: TaskContext) -> tuple[TaskContext, dict[str, Any]]:
    try:
        routed = route_task_context(context, root)
    except (ContextError, PolicyError) as error:
        raise HarnessError(f"task routing failed: {error}") from error
    # The policy router escalates from its component default.  An explicit
    # maintenance request with no stronger signal should retain the focused
    # profile instead of becoming a component challenge.
    if context.risk == "maintenance" and routed.risk == "component":
        metadata = dict(routed.metadata)
        policy_metadata = dict(metadata.get("policy", {})) if isinstance(metadata.get("policy"), Mapping) else {}
        policy_metadata.update({"risk": "maintenance", "risk_profile": "maintenance"})
        metadata["policy"] = policy_metadata
        routed = replace(routed, risk="maintenance", metadata=metadata)
    return routed, _load_risk_profile(root, routed.risk)


def _selected_checkers(context: TaskContext, profile: Mapping[str, Any], requested: Iterable[str]) -> list[str]:
    values = [item.strip() for item in requested if item.strip()]
    if values:
        invalid = [item for item in values if item not in {"correctness", "boundary", "architecture", "performance", "evidence", "roast"}]
        if invalid:
            raise HarnessError("unknown challenge checker: " + ", ".join(invalid))
        selected = list(dict.fromkeys(values))
        if context.risk not in {"performance", "release"}:
            selected = [item for item in selected if item != "roast"]
        elif "roast" not in selected:
            selected.append("roast")
        return selected if "evidence" in selected else [*selected, "evidence"]
    metadata = context.metadata.get("selected_checkers", []) if isinstance(context.metadata, Mapping) else []
    if isinstance(metadata, list) and metadata:
        selected = list(dict.fromkeys(str(item) for item in metadata))
        return selected if "evidence" in selected else [*selected, "evidence"]
    configured = profile.get("challenge", [])
    if isinstance(configured, list):
        # An explicitly empty profile is the intentional lightweight path for
        # maintenance.  Do not turn it into the component challenge by
        # applying a generic fallback.
        selected = list(dict.fromkeys(str(item) for item in configured))
    else:
        selected = ["correctness"]
    if not selected and context.risk == "maintenance":
        return []
    return selected if "evidence" in selected else [*selected, "evidence"]


def _git_diff(root: Path) -> str:
    result = subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=root, capture_output=True, text=True, check=False)
    diff = result.stdout
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    additions: list[str] = []
    for name in (item for item in untracked.split("\0") if item):
        if name == "agent/tmp/harness" or name.startswith("agent/tmp/harness/"):
            continue
        path = root / name
        if not path.is_file():
            continue
        additions.append(f"+++ b/{name}\n")
        additions.extend(f"+{line}\n" for line in path.read_text(encoding="utf-8", errors="replace").splitlines())
    return diff + "".join(additions)


def _evidence_current(root: Path, state: WorkState, evidence: EvidenceBundle | None) -> tuple[bool, str]:
    if evidence is None or not evidence.results:
        return False, "no executable evidence was recorded"
    if not evidence.passed:
        return False, "required check evidence contains a failure"
    try:
        current = snapshot(root)
    except GitGuardError as error:
        return False, str(error)
    if evidence.base_revision != state.base_revision:
        return False, "evidence base revision does not match the task base"
    if evidence.head_revision != current.get("head_revision"):
        return False, "evidence HEAD is stale; run checks again"
    if evidence.content_digest != current.get("content_digest"):
        return False, "evidence content digest is stale; run checks again"
    if state.evidence_digest and evidence.digest != state.evidence_digest:
        return False, "state evidence digest does not match the canonical evidence"
    return True, ""


def _check_findings(evidence: EvidenceBundle | None) -> list[Finding]:
    if evidence is None or not evidence.results:
        return [Finding(
            "MF-EVIDENCE-001",
            "blocking",
            "evidence",
            "No executable check evidence was recorded.",
            evidence=("evidence.results",),
            remediation="Run at least one focused check.",
        )]
    findings = [
        Finding(
            f"MF-CHECK-{result.id}",
            "blocking",
            "correctness",
            f"Check {result.id} did not pass ({result.status}).",
            evidence=(f"evidence.results[{result.id}]",),
            remediation="Fix the reported check failure and run checks again.",
        )
        for result in evidence.results
        if result.status not in {"passed"} and not (result.status == "skipped" and result.optional)
    ]
    conditions = evidence.metadata.get("success_conditions", [])
    if isinstance(conditions, list):
        for index, item in enumerate(conditions):
            if not isinstance(item, Mapping) or item.get("satisfied") is True:
                continue
            findings.append(
                Finding(
                    f"MF-SUCCESS-{index + 1:03d}",
                    "blocking",
                    "evidence",
                    str(item.get("reason") or "A declared success condition was not satisfied."),
                    evidence=(f"evidence.metadata.success_conditions[{index}]",),
                    remediation="Use a concrete check:<id> success condition, fix the result, and rerun checks.",
                )
            )
    return findings


def _normalise_api_findings(value: Any) -> list[Finding]:
    if isinstance(value, Mapping):
        value = value.get("findings", [])
    elif hasattr(value, "findings"):
        value = getattr(value, "findings")
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        return []
    result: list[Finding] = []
    for item in value:
        if isinstance(item, Finding):
            result.append(item)
        elif isinstance(item, Mapping):
            result.append(Finding.from_dict(item))
    return result


def _run_builtin_challenge(
    root: Path,
    context: TaskContext,
    state: WorkState,
    evidence: EvidenceBundle | None,
    checkers: list[str],
    findings: list[Finding],
    profile: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> tuple[list[Finding], str | None]:
    current = list(findings)
    api_decision: str | None = None
    fresh, reason = _evidence_current(root, state, evidence)
    if "evidence" in checkers and not fresh:
        current.append(Finding("MF-EVIDENCE-STALE", "blocking", "evidence", reason, evidence=("evidence.content_digest",), remediation="Run checks again on the current tree."))
    # Success conditions are part of evidence binding, but they are not a
    # checker in the project challenge API. Surface an unsatisfied binding as
    # a normal blocking finding before passing the common finding set through.
    if evidence is not None:
        for index, item in enumerate(evidence.metadata.get("success_conditions", [])):
            if isinstance(item, Mapping) and item.get("satisfied") is not True:
                current.append(Finding(
                    f"MF-SUCCESS-{index + 1:03d}",
                    "blocking",
                    "evidence",
                    str(item.get("reason") or "A declared success condition was not satisfied."),
                    evidence=(f"evidence.metadata.success_conditions[{index}]",),
                    remediation="Use a concrete check:<id> success condition, fix the result, and rerun checks.",
                ))
    try:
        result = _run_challenge_api(
            context,
            changed_paths=snapshot(root).get("changed_paths", []),
            evidence=evidence,
            risk_profile=profile,
            diff=_git_diff(root),
            metadata=metadata,
            findings=current,
        )
    except (TypeError, ValueError, KeyError, GitGuardError) as error:
        raise HarnessError(f"challenge failed: {error}") from error
    api_decision = getattr(result, "decision", None)
    current = _normalise_api_findings(result)
    unique: dict[str, Finding] = {}
    for finding in current:
        unique[finding.id] = finding
    return list(unique.values()), api_decision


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
    return _document(_load_work_state(root))


def _cmd_start(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    if paths["state"].exists() and not args.replace:
        raise HarnessError("an active task already exists; use --replace to start a new task")
    objective = args.objective or _goal_objective(root)
    success_conditions = tuple(args.success_condition)
    checks = tuple(_parse_check(value, index + 1) for index, value in enumerate(args.check))
    preliminary = TaskContext(
        objective=objective,
        success_conditions=success_conditions,
        scope=tuple(args.scope),
        owner=args.owner,
        risk=args.risk,
        checks=checks,
        publication=args.publication,
        task_id=args.task_id,
    )
    routed, profile = _route(root, preliminary)
    metadata = dict(routed.metadata)
    metadata["selected_checkers"] = _selected_checkers(routed, profile, args.checker)
    if args.publish_transport:
        metadata["publish_transport"] = args.publish_transport
    context = replace(routed, metadata=metadata)
    owner = context.owner
    try:
        context = context_from_dict(context.to_dict())
    except ContextError as error:
        raise HarnessError(str(error)) from error
    state = initial_state(objective=context.objective, scope=context.scope, owner=context.owner, task_id=context.task_id)
    try:
        state.base_revision = head(root)
    except GitGuardError:
        state.base_revision = None
    if args.replace:
        for key in ("evidence", "findings", "delivery", "diagnostics"):
            paths[key].unlink(missing_ok=True)
    _write_json(paths["task"], context.to_dict())
    save_state(paths["state"], state)
    return _document(state, message="Task context created.", base_revision=state.base_revision, owner=owner, checkers=metadata["selected_checkers"])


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
    # Persist the checking boundary before a long-running command starts so an
    # interrupted process can be recovered instead of appearing idle.
    save_state(paths["state"], state)
    results = tuple(run_check(check, cwd=str(root)) for check in context.checks)
    try:
        snapshot_data = snapshot(root)
    except GitGuardError as error:
        transition(state, "block", blockers=[str(error)])
        save_state(paths["state"], state)
        raise HarnessError(str(error)) from error
    bundle = aggregate_evidence(
        results,
        base_revision=state.base_revision,
        head_revision=snapshot_data.get("head_revision"),
        content_digest=snapshot_data.get("content_digest"),
        metadata={"changed_paths": snapshot_data.get("changed_paths", [])},
        cwd=str(root),
    )
    bundle = bind_success_conditions_to_evidence(bundle, context.success_conditions)
    evidence_document = bundle.to_dict()
    _write_json(paths["evidence"], evidence_document)
    state.evidence_digest = evidence_document["digest"]
    state.head_revision = bundle.head_revision
    state.findings = _check_findings(bundle)
    state.finding_ids = tuple(item.id for item in state.findings)
    state.findings_digest = findings_digest(state.findings)
    _write_json(paths["findings"], [finding.to_dict() for finding in state.findings])
    if state.findings:
        transition(state, "challenge-fail")
    save_state(paths["state"], state)
    return _document(state, evidence=bundle.to_dict(), findings=[item.to_dict() for item in state.findings], message="Checks executed.")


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


def _load_cli_metadata(values: Iterable[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for value in values:
        path = Path(value)
        raw = _read_json(path) if path.exists() else json.loads(value)
        if not isinstance(raw, Mapping):
            raise HarnessError("challenge metadata must be a JSON object or a JSON object file")
        metadata.update(raw)
    return metadata


def _cmd_challenge(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.status != "checking":
        raise HarnessError(f"challenge requires checking state, found {state.status}")
    evidence = evidence_from_dict(_read_json(paths["evidence"], {})) if paths["evidence"].exists() else None
    profile = _load_risk_profile(root, context.risk)
    checkers = _selected_checkers(context, profile, args.checker)
    metadata = _load_cli_metadata(args.metadata)
    if evidence is not None and metadata:
        # Challenge metadata is part of the evidence record.  Persist before
        # running the challenge so the findings and delivery bind to the same
        # digest that a later process will read.
        evidence = evidence.with_metadata(metadata)
        evidence_document = evidence.to_dict()
        _write_json(paths["evidence"], evidence_document)
        state.evidence_digest = evidence_document["digest"]
    api_profile = dict(profile)
    api_profile["id"] = context.risk
    api_profile["challenge"] = checkers
    findings, api_decision = _run_builtin_challenge(
        root, context, state, evidence, checkers, _load_cli_findings(args.finding), api_profile, metadata
    )
    state.findings = findings
    state.finding_ids = tuple(item.id for item in findings)
    state.findings_digest = findings_digest(findings)
    _write_json(paths["findings"], [finding.to_dict() for finding in findings])
    if api_decision == "blocked":
        blockers = [finding.claim for finding in blocking_findings(findings)]
        transition(state, "block", blockers=blockers[:4] or ["challenge requires missing external evidence or input"])
        decision = "blocked"
    elif blocking_findings(findings):
        transition(state, "challenge-fail")
        decision = "repair"
    else:
        transition(state, "challenge-pass")
        decision = "pass"
    save_state(paths["state"], state)
    return _document(
        state,
        checkers=checkers,
        decision=decision,
        challenge_metadata=metadata,
        findings=[finding.to_dict() for finding in findings],
        message="Challenge completed.",
    )


def _block_delivery(root: Path, state: WorkState, reason: str) -> None:
    try:
        if state.status != "blocked":
            transition(state, "block", blockers=[reason])
        else:
            state.blockers = [reason]
    except TransitionError:
        state.status = "blocked"
        state.blockers = [reason]
        state.challenge_complete = False
        state.next_action = next_action(state.status, state.findings, state.blockers, state.challenge_complete)
    save_state(_paths(root)["state"], state)


def _cmd_deliver(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.status != "checking":
        raise HarnessError(f"delivery requires checking state, found {state.status}")
    transport = None
    if context.publication == "publish":
        try:
            transport = load_transport(root, context.metadata)
        except PublishError as error:
            _block_delivery(root, state, str(error))
            raise HarnessError(str(error)) from error
    try:
        changed = validate_scope(root, context.scope)
        snapshot_data = snapshot(root)
        evidence = evidence_from_dict(_read_json(paths["evidence"], {})) if paths["evidence"].exists() else None
        fresh, reason = _evidence_current(root, state, evidence)
        if not fresh:
            raise GitGuardError(reason)
        recorded_findings = _read_json(paths["findings"], None)
        if not isinstance(recorded_findings, list):
            raise GitGuardError("challenge findings are missing; run challenge again")
        recorded_ids = [item.get("id") for item in recorded_findings if isinstance(item, Mapping)]
        state_ids = [finding.id for finding in state.findings]
        if recorded_ids != state_ids:
            raise GitGuardError("challenge findings do not match the current task state")
        if blocking_findings(state.findings):
            raise GitGuardError("blocking findings remain; run challenge after repair")
    except (GitGuardError, TransitionError) as error:
        _block_delivery(root, state, str(error))
        raise HarnessError(str(error)) from error
    try:
        commit = None
        head_revision = str(snapshot_data["head_revision"])
        artifact_payload: Mapping[str, Any] | None = None
        if context.publication in {"commit", "publish"}:
            commit = commit_paths(root, changed, message=f"agent: deliver {context.task_id}")
            head_revision = commit
            remaining = validate_scope(root, context.scope)
            if remaining:
                raise GitGuardError("commit left uncommitted changes: " + ", ".join(remaining))
        if context.publication == "local":
            artifact_payload = {
                "artifact_type": "local-delivery",
                "path": str(paths["delivery"].relative_to(root)),
            }
        elif context.publication == "publish":
            if transport is None or commit is None:
                raise PublishError("publish transport and commit are required")
            candidate = Delivery(
                task_id=context.task_id,
                objective=context.objective,
                base_revision=state.base_revision,
                head_revision=head_revision,
                content_digest=str(snapshot_data["content_digest"]),
                evidence_digest=evidence.to_dict()["digest"] if evidence is not None else "",
                changed_paths=tuple(changed),
                publication="publish",
                status="delivered",
                toolchain_digest=evidence.toolchain_digest if evidence is not None else None,
                commit=commit,
                artifact={
                    "artifact_type": "canonical-publish-request",
                    "transport_id": transport.transport_id,
                },
            )
            receipt = invoke_transport(root, candidate, transport)
            artifact_payload = verify_receipt(candidate, transport, receipt)
        delivery = Delivery(
            task_id=context.task_id,
            objective=context.objective,
            base_revision=state.base_revision,
            head_revision=head_revision,
            content_digest=str(snapshot_data["content_digest"]),
            evidence_digest=evidence.to_dict()["digest"] if evidence is not None else "",
            changed_paths=tuple(changed),
            publication=context.publication,
            status="delivered",
            toolchain_digest=evidence.toolchain_digest if evidence is not None else None,
            commit=commit,
            artifact=artifact_payload,
        )
        transition(state, "deliver")
        _write_json(paths["delivery"], delivery.to_dict())
        state.head_revision = head_revision
        save_state(paths["state"], state)
    except (GitGuardError, DeliveryError, PublishError, TransitionError) as error:
        _block_delivery(root, state, str(error))
        raise HarnessError(str(error)) from error
    return _document(state, delivery=delivery.to_dict(), message="Delivery identity recorded.")


def _cmd_recover(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    state = _load_work_state(root)
    if state.status not in {"blocked", "repair-required", "checking"}:
        raise HarnessError(f"recovery requires blocked, repair-required, or checking state, found {state.status}")
    raw_evidence = _read_json(paths["evidence"], None)
    raw_findings = _read_json(paths["findings"], None)
    reason = args.reason or "operation interrupted; evidence must be re-established"
    _write_json(paths["diagnostics"], {
        "reason": reason,
        "status_before": state.status,
        "state_before": state.to_dict(),
        "evidence_invalidated": raw_evidence is not None,
        "evidence_before": raw_evidence,
        "findings_before": raw_findings,
    })
    paths["evidence"].unlink(missing_ok=True)
    paths["findings"].unlink(missing_ok=True)
    state.evidence_digest = None
    state.findings = []
    state.finding_ids = ()
    state.findings_digest = None
    state.challenge_complete = False
    if state.status == "checking":
        transition(state, "block", blockers=[reason])
    if args.keep_blocked:
        if state.status != "blocked":
            transition(state, "block", blockers=[reason])
    else:
        transition(state, "recover")
    save_state(paths["state"], state)
    return _document(state, invalidated_evidence=True, message="Diagnostics preserved; evidence invalidated.")


def _cmd_repair(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Resume implementation after a local repair finding.

    ``recover`` preserves diagnostics for interruptions and blocked tasks.
    This shorter command is the normal repair-required path and invalidates
    the old evidence before edits continue.
    """

    paths = _paths(root)
    state = _load_work_state(root)
    if state.status != "repair-required":
        raise HarnessError(f"repair requires repair-required state, found {state.status}")
    paths["evidence"].unlink(missing_ok=True)
    paths["findings"].unlink(missing_ok=True)
    state.evidence_digest = None
    state.findings = []
    state.finding_ids = ()
    state.findings_digest = None
    state.challenge_complete = False
    transition(state, "repair")
    save_state(paths["state"], state)
    message = args.reason or "Repair started; prior evidence invalidated."
    return _document(state, invalidated_evidence=True, message=message)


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
    start.add_argument("--publish-transport", help="JSON transport config path used by publication=publish")
    start.add_argument("--task-id", default="task-0001")
    start.add_argument("--check", action="append", default=[], help="ID:command or JSON check object; repeatable")
    start.add_argument("--checker", action="append", default=[], help="challenge checker; repeatable")
    start.add_argument("--replace", action="store_true")
    subparsers.add_parser("next", help="advance the next task boundary")
    subparsers.add_parser("check", help="run the task checks")
    challenge = subparsers.add_parser("challenge", help="run selected quality checkers")
    challenge.add_argument("--checker", action="append", default=[])
    challenge.add_argument("--finding", action="append", default=[], help="finding JSON or path to a finding JSON file")
    challenge.add_argument("--metadata", action="append", default=[], help="benchmark/hardware JSON or path to a JSON object file")
    subparsers.add_parser("deliver", help="create a guarded delivery identity")
    repair = subparsers.add_parser("repair", help="resume implementation after a repair-required challenge")
    repair.add_argument("--reason", help="short repair note shown in the command result")
    recover = subparsers.add_parser("recover", help="preserve diagnostics and reopen a task")
    recover.add_argument("--reason")
    recover.add_argument("--keep-blocked", action="store_true")
    return parser


def _normalise_args(argv: list[str] | None) -> list[str] | None:
    values = list(sys.argv[1:] if argv is None else argv)
    for option in ("--json",):
        if option in values and values.index(option) > 0:
            values.remove(option)
            values.insert(0, option)
    if "--root" in values and values.index("--root") > 0:
        index = values.index("--root")
        if index + 1 >= len(values):
            return values
        root_value = values[index + 1]
        del values[index : index + 2]
        values[0:0] = ["--root", root_value]
    return values


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(_normalise_args(argv))
    root = _root(args)
    commands = {
        "inspect": lambda: _cmd_inspect(root),
        "start": lambda: _cmd_start(root, args),
        "next": lambda: _cmd_next(root),
        "check": lambda: _cmd_check(root),
        "challenge": lambda: _cmd_challenge(root, args),
        "deliver": lambda: _cmd_deliver(root),
        "repair": lambda: _cmd_repair(root, args),
        "recover": lambda: _cmd_recover(root, args),
    }
    mutating = args.command in {"start", "next", "check", "challenge", "deliver", "repair", "recover"}
    try:
        with task_lock(root) if mutating else nullcontext():
            document = commands[args.command]()
    except (HarnessError, GitGuardError, LockError, OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"status": "blocked", "next_action": "resolve-blockers", "blockers": [str(error)], "findings": []}, args.json_mode)
        return 2
    _emit(document, args.json_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

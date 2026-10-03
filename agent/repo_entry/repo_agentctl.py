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

from agent.repo_engine.repo_context import RepoCheckSpec, RepoContextError, RepoTaskContext, repo_context_from_dict
from agent.repo_engine.repo_challenge import run_repo_challenge as _run_challenge_api
from agent.repo_engine.repo_diagnostics import RepoFinding, repo_blocking_findings, repo_findings_digest, repo_next_action
from agent.repo_engine.repo_delivery import RepoDeliveryIdentity, RepoDeliveryError
from agent.repo_engine.repo_evidence import (
    RepoEvidenceBundle,
    aggregate_repo_evidence,
    bind_repo_success_conditions_to_evidence,
    repo_evidence_from_dict,
    run_repo_check,
)
from agent.repo_engine.repo_git_guard import RepoGitGuardError, commit_repo_paths, repo_head, repo_snapshot, validate_repo_scope
from agent.repo_engine.repo_locks import RepoLockError, repo_task_lock
from agent.repo_engine.repo_policy import RepoPolicyError, route_repo_task_context
from agent.repo_engine.repo_publish import RepoPublishError, invoke_repo_transport, load_repo_transport, verify_repo_receipt
from agent.repo_engine.repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_remove_task,
    repo_plan_update_task,
    repo_plan_view,
    save_repo_plan,
)
from agent.repo_engine.repo_state import RepoWorkState, initial_repo_state, load_repo_state, save_repo_state
from agent.repo_engine.repo_transitions import RepoTransitionError, repo_transition

class RepoHarnessError(RuntimeError):
    """Expected command failure with a concise user-facing message."""


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]


def _paths(root: Path) -> dict[str, Path]:
    directory = root / "agent" / "repo_tmp" / "harness"
    return {
        "directory": directory,
        "task": directory / "repo-task.json",
        "state": directory / "repo-state.json",
        "evidence": directory / "repo-evidence.json",
        "findings": directory / "repo-findings.json",
        "delivery": directory / "repo-delivery.json",
        "diagnostics": directory / "repo-diagnostics.json",
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _goal_objective(root: Path) -> str:
    goal = _read_json(root / "agent" / "repo-goal.json", {}) or {}
    repo_objective = goal.get("repo_objective", "")
    return repo_objective if isinstance(repo_objective, str) else ""


def _goal_plan(root: Path) -> dict[str, Any]:
    goal = _read_json(root / "agent" / "repo-goal.json", {}) or {}
    if not isinstance(goal, Mapping):
        return {}
    work_items = goal.get("repo_work_items")
    work_item = work_items[0] if isinstance(work_items, list) and work_items else {}
    if not isinstance(work_item, Mapping):
        work_item = {}
    progress = work_item.get("repo_progress", {})
    if not isinstance(progress, Mapping):
        progress = {}
    return {
        "repo_release": goal.get("repo_release", {}),
        "repo_initiative": goal.get("repo_initiative", {}),
        "repo_work_item": dict(work_item),
        "repo_progress": dict(progress),
        "repo_execution": goal.get("repo_execution", {}),
    }


def _plan_summary(root: Path) -> dict[str, Any]:
    try:
        return {"repo_plan": repo_plan_view(load_repo_plan(root))}
    except RepoPlanError as error:
        return {"repo_plan": None, "repo_plan_blocker": str(error)}


def _load_context(root: Path) -> RepoTaskContext:
    path = _paths(root)["task"]
    if not path.exists():
        raise RepoHarnessError("no active task; run start first")
    try:
        return repo_context_from_dict(_read_json(path, {}))
    except (RepoContextError, TypeError, KeyError, ValueError) as error:
        raise RepoHarnessError(f"invalid task context: {error}") from error


def _load_work_state(root: Path) -> RepoWorkState:
    path = _paths(root)["state"]
    if not path.exists():
        raise RepoHarnessError("no active task; run start first")
    try:
        state = load_repo_state(path)
        # Findings are owned by findings.json.  Hydrate them only for the
        # in-memory repo_transition repo_checks; the state document stores their IDs.
        findings_path = _paths(root)["findings"]
        raw_findings = _read_json(findings_path, None)
        if state.repo_finding_ids and not isinstance(raw_findings, list):
            raise RepoHarnessError("persisted repo_findings are missing for the task state")
        if raw_findings is not None and not isinstance(raw_findings, list):
            raise RepoHarnessError("persisted repo_findings must be a JSON array")
        if isinstance(raw_findings, list):
            loaded = [RepoFinding.from_dict(item) for item in raw_findings]
            loaded_ids = tuple(item.repo_id for item in loaded)
            if loaded_ids != state.repo_finding_ids:
                raise RepoHarnessError("persisted repo_findings do not match the task state")
            loaded_digest = repo_findings_digest(loaded)
            if state.repo_findings_digest != loaded_digest:
                raise RepoHarnessError("persisted repo_findings repo_digest does not match the task state")
            state.repo_findings = loaded
            state.repo_finding_ids = loaded_ids
            state.repo_findings_digest = loaded_digest
            state.repo_next_action = repo_next_action(state.repo_status, state.repo_findings, state.repo_blockers, state.repo_challenge_complete)
        elif state.repo_findings_digest is not None:
            raise RepoHarnessError("persisted repo_findings are missing for the task state")
        return state
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise RepoHarnessError(f"invalid work state: {error}") from error


def _emit(document: dict[str, Any], json_mode: bool) -> None:
    if json_mode:
        print(json.dumps(document, indent=2, sort_keys=True))
        return
    print(f"repo_status: {document.get('repo_status', 'unknown')}")
    if document.get("repo_next_action"):
        print(f"next: {document['repo_next_action']}")
    if document.get("repo_message"):
        print(document["repo_message"])
    for item in document.get("repo_blockers", []):
        print(f"blocker: {item}")
    for finding in document.get("repo_findings", []):
        print(f"finding: {finding.get('repo_severity', 'unknown')} {finding.get('repo_id', '')}: {finding.get('repo_claim', '')}")


def _document(state: RepoWorkState, **extra: Any) -> dict[str, Any]:
    result = state.to_dict()
    # Findings remain canonical in findings.json; responses expand them for
    # agents so inspect/next still expose the actionable repo_remediation directly.
    result["repo_findings"] = [finding.to_dict() for finding in state.repo_findings]
    result.update(extra)
    result["repo_next_action"] = repo_next_action(state.repo_status, state.repo_findings, state.repo_blockers, state.repo_challenge_complete)
    return result


def _parse_check(value: str, index: int) -> RepoCheckSpec:
    value = value.strip()
    if value.startswith("{"):
        try:
            document = json.loads(value)
        except json.JSONDecodeError as error:
            raise RepoHarnessError(f"invalid check JSON: {error}") from error
        if "repo_id" not in document:
            document["repo_id"] = f"check-{index}"
        try:
            return RepoCheckSpec.from_dict(document, index)
        except RepoContextError as error:
            raise RepoHarnessError(str(error)) from error
    if ":" in value:
        check_id, command = value.split(":", 1)
        check_id = check_id.strip()
    else:
        check_id, command = f"check-{index}", value
    repo_argv = shlex.split(command)
    if not repo_argv:
        raise RepoHarnessError("check command must not be empty")
    return RepoCheckSpec(check_id, tuple(repo_argv))


def _load_risk_profile(root: Path, repo_risk: str) -> dict[str, Any]:
    document = _read_json(root / "agent" / "repo_project" / "repo-risk-profiles.json", {}) or {}
    profiles = document.get("repo_profiles", {})
    profile = profiles.get(repo_risk, {}) if isinstance(profiles, Mapping) else {}
    result = dict(profile) if isinstance(profile, Mapping) else {}
    result.setdefault("repo_id", repo_risk)
    return result


def _route(root: Path, context: RepoTaskContext) -> tuple[RepoTaskContext, dict[str, Any]]:
    try:
        routed = route_repo_task_context(context, root)
    except (RepoContextError, RepoPolicyError) as error:
        raise RepoHarnessError(f"task routing repo_failed: {error}") from error
    # The policy router escalates from its component default.  An explicit
    # maintenance request with no stronger signal should retain the focused
    # profile instead of becoming a component challenge.
    if context.repo_risk == "maintenance" and routed.repo_risk == "component":
        repo_metadata = dict(routed.repo_metadata)
        policy_metadata = dict(repo_metadata.get("policy", {})) if isinstance(repo_metadata.get("policy"), Mapping) else {}
        policy_metadata.update({"repo_risk": "maintenance", "repo_risk_profile": "maintenance"})
        repo_metadata["policy"] = policy_metadata
        routed = replace(routed, repo_risk="maintenance", repo_metadata=repo_metadata)
    return routed, _load_risk_profile(root, routed.repo_risk)


def _selected_checkers(context: RepoTaskContext, profile: Mapping[str, Any], requested: Iterable[str]) -> list[str]:
    values = [item.strip() for item in requested if item.strip()]
    if values:
        invalid = [item for item in values if item not in {"correctness", "boundary", "architecture", "performance", "evidence", "roast"}]
        if invalid:
            raise RepoHarnessError("unknown challenge checker: " + ", ".join(invalid))
        selected = list(dict.fromkeys(values))
        if context.repo_risk not in {"performance", "release"}:
            selected = [item for item in selected if item != "roast"]
        elif "roast" not in selected:
            selected.append("roast")
        return selected if "evidence" in selected else [*selected, "evidence"]
    repo_metadata = context.repo_metadata.get("repo_selected_checkers", []) if isinstance(context.repo_metadata, Mapping) else []
    if isinstance(repo_metadata, list) and repo_metadata:
        selected = list(dict.fromkeys(str(item) for item in repo_metadata))
        return selected if "evidence" in selected else [*selected, "evidence"]
    configured = profile.get("repo_challenge", [])
    if isinstance(configured, list):
        # An explicitly empty profile is the intentional lightweight path for
        # maintenance.  Do not turn it into the component challenge by
        # applying a generic fallback.
        selected = list(dict.fromkeys(str(item) for item in configured))
    else:
        selected = ["correctness"]
    if not selected and context.repo_risk == "maintenance":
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
        if name == "agent/repo_tmp/harness" or name.startswith("agent/repo_tmp/harness/"):
            continue
        path = root / name
        if not path.is_file():
            continue
        additions.append(f"+++ b/{name}\n")
        additions.extend(f"+{line}\n" for line in path.read_text(encoding="utf-8", errors="replace").splitlines())
    return diff + "".join(additions)


def _evidence_current(root: Path, state: RepoWorkState, repo_evidence: RepoEvidenceBundle | None) -> tuple[bool, str]:
    if repo_evidence is None or not repo_evidence.repo_results:
        return False, "no executable repo_evidence was recorded"
    if not repo_evidence.repo_passed:
        return False, "required check repo_evidence contains a failure"
    try:
        current = repo_snapshot(root)
    except RepoGitGuardError as error:
        return False, str(error)
    if repo_evidence.repo_base_revision != state.repo_base_revision:
        return False, "repo_evidence base revision does not match the task base"
    if repo_evidence.repo_head_revision != current.get("repo_head_revision"):
        return False, "repo_evidence HEAD is stale; run repo_checks again"
    if repo_evidence.repo_content_digest != current.get("repo_content_digest"):
        return False, "repo_evidence content repo_digest is stale; run repo_checks again"
    if state.repo_evidence_digest and repo_evidence.repo_digest != state.repo_evidence_digest:
        return False, "state repo_evidence repo_digest does not match the canonical repo_evidence"
    return True, ""


def _check_findings(repo_evidence: RepoEvidenceBundle | None) -> list[RepoFinding]:
    if repo_evidence is None or not repo_evidence.repo_results:
        return [RepoFinding(
            "MF-EVIDENCE-001",
            "blocking",
            "evidence",
            "No executable check repo_evidence was recorded.",
            repo_evidence=("repo_evidence.repo_results",),
            repo_remediation="Run at least one focused check.",
        )]
    findings = [
        RepoFinding(
            f"MF-CHECK-{result.repo_id}",
            "blocking",
            "correctness",
            f"Check {result.repo_id} did not pass ({result.repo_status}).",
            repo_evidence=(f"repo_evidence.repo_results[{result.repo_id}]",),
            repo_remediation="Fix the reported check failure and run repo_checks again.",
        )
        for result in repo_evidence.repo_results
        if result.repo_status not in {"passed"} and not (result.repo_status == "skipped" and result.repo_optional)
    ]
    conditions = repo_evidence.repo_metadata.get("repo_success_conditions", [])
    if isinstance(conditions, list):
        for index, item in enumerate(conditions):
            if not isinstance(item, Mapping) or item.get("repo_satisfied") is True:
                continue
            findings.append(
                RepoFinding(
                    f"MF-SUCCESS-{index + 1:03d}",
                    "blocking",
                    "evidence",
                    str(item.get("repo_reason") or "A declared success condition was not satisfied."),
                    repo_evidence=(f"repo_evidence.repo_metadata.repo_success_conditions[{index}]",),
                    repo_remediation="Use a concrete check:<id> success condition, fix the result, and rerun repo_checks.",
                )
            )
    return findings


def _normalise_api_findings(value: Any) -> list[RepoFinding]:
    if isinstance(value, Mapping):
        value = value.get("repo_findings", [])
    elif hasattr(value, "repo_findings"):
        value = getattr(value, "repo_findings")
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        return []
    result: list[RepoFinding] = []
    for item in value:
        if isinstance(item, RepoFinding):
            result.append(item)
        elif isinstance(item, Mapping):
            result.append(RepoFinding.from_dict(item))
    return result


def _run_builtin_challenge(
    root: Path,
    repo_context: RepoTaskContext,
    state: RepoWorkState,
    repo_evidence: RepoEvidenceBundle | None,
    checkers: list[str],
    findings: list[RepoFinding],
    profile: Mapping[str, Any],
    repo_metadata: Mapping[str, Any],
) -> tuple[list[RepoFinding], str | None]:
    current = list(findings)
    api_decision: str | None = None
    fresh, reason = _evidence_current(root, state, repo_evidence)
    if "evidence" in checkers and not fresh:
        current.append(RepoFinding("MF-EVIDENCE-STALE", "blocking", "evidence", reason, repo_evidence=("repo_evidence.repo_content_digest",), repo_remediation="Run repo_checks again on the current tree."))
    # Success conditions are part of repo_evidence binding, but they are not a
    # checker in the project challenge API. Surface an unsatisfied binding as
    # a normal blocking finding before passing the common finding set through.
    if repo_evidence is not None:
        for index, item in enumerate(repo_evidence.repo_metadata.get("repo_success_conditions", [])):
            if isinstance(item, Mapping) and item.get("repo_satisfied") is not True:
                current.append(RepoFinding(
                    f"MF-SUCCESS-{index + 1:03d}",
                    "blocking",
                    "evidence",
                    str(item.get("repo_reason") or "A declared success condition was not satisfied."),
                    repo_evidence=(f"repo_evidence.repo_metadata.repo_success_conditions[{index}]",),
                    repo_remediation="Use a concrete check:<id> success condition, fix the result, and rerun repo_checks.",
                ))
    try:
        result = _run_challenge_api(
            repo_context,
            repo_changed_paths=repo_snapshot(root).get("repo_changed_paths", []),
            repo_evidence=repo_evidence,
            repo_risk_profile=profile,
            repo_diff=_git_diff(root),
            repo_metadata=repo_metadata,
            repo_findings=current,
        )
    except (TypeError, ValueError, KeyError, RepoGitGuardError) as error:
        raise RepoHarnessError(f"challenge repo_failed: {error}") from error
    api_decision = getattr(result, "repo_decision", None)
    current = _normalise_api_findings(result)
    unique: dict[str, RepoFinding] = {}
    for finding in current:
        unique[finding.repo_id] = finding
    return list(unique.values()), api_decision


def _cmd_inspect(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    if not paths["state"].exists():
        result = {
            "repo_status": "ready",
            "repo_next_action": "start-task",
            "repo_objective": _goal_objective(root),
            "repo_scope": [],
            "repo_owner": "project",
            "repo_blockers": [],
            "repo_findings": [],
            "repo_message": "No active task.",
        }
        result.update(_goal_plan(root))
        result.update(_plan_summary(root))
        return result
    return _document(_load_work_state(root))


def _plan_document(root: Path, message: str, operation: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "repo_status": "ready",
        "repo_next_action": "inspect-plan",
        "repo_plan": repo_plan_view(load_repo_plan(root)),
        "repo_message": message,
    }
    if operation is not None:
        result["repo_plan_operation"] = operation
    return result


def _cmd_plan_inspect(root: Path) -> dict[str, Any]:
    return _plan_document(root, "Current executable plan.")


def _cmd_plan_add(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    plan = load_repo_plan(root)
    repo_plan_add_task(
        plan,
        repo_task_id=args.repo_task_id,
        repo_title=args.repo_title,
        repo_description=args.repo_description or "",
        repo_depends_on=args.repo_depends_on,
        repo_status=args.repo_status,
    )
    save_repo_plan(root, plan)
    return _plan_document(root, f"Added plan task {args.repo_task_id}.", "add")


def _cmd_plan_update(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    plan = load_repo_plan(root)
    changes: dict[str, Any] = {
        "repo_title": args.repo_title,
        "repo_description": args.repo_description,
        "repo_status": args.repo_status,
    }
    if args.clear_depends:
        changes["repo_depends_on"] = []
    elif args.repo_depends_on is not None:
        changes["repo_depends_on"] = args.repo_depends_on
    if not any(value is not None for value in changes.values()):
        raise RepoPlanError("plan update needs at least one field change")
    repo_plan_update_task(plan, repo_task_id=args.repo_task_id, **changes)
    save_repo_plan(root, plan)
    return _plan_document(root, f"Updated plan task {args.repo_task_id}.", "update")


def _cmd_plan_remove(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    plan = load_repo_plan(root)
    repo_plan_remove_task(plan, repo_task_id=args.repo_task_id, repo_detach_dependents=args.detach_dependents)
    save_repo_plan(root, plan)
    return _plan_document(root, f"Removed plan task {args.repo_task_id}.", "remove")


def _cmd_start(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    if paths["state"].exists() and not args.replace:
        raise RepoHarnessError("an active task already exists; use --replace to start a new task")
    repo_objective = args.repo_objective or _goal_objective(root)
    repo_success_conditions = tuple(args.success_condition)
    repo_checks = tuple(_parse_check(value, index + 1) for index, value in enumerate(args.check))
    preliminary = RepoTaskContext(
        repo_objective=repo_objective,
        repo_success_conditions=repo_success_conditions,
        repo_scope=tuple(args.repo_scope),
        repo_owner=args.repo_owner,
        repo_risk=args.repo_risk,
        repo_checks=repo_checks,
        repo_publication=args.repo_publication,
        repo_task_id=args.repo_task_id,
    )
    routed, profile = _route(root, preliminary)
    repo_metadata = dict(routed.repo_metadata)
    repo_metadata["repo_selected_checkers"] = _selected_checkers(routed, profile, args.checker)
    if args.publish_transport:
        repo_metadata["repo_publish_transport"] = args.publish_transport
    context = replace(routed, repo_metadata=repo_metadata)
    repo_owner = context.repo_owner
    try:
        context = repo_context_from_dict(context.to_dict())
    except RepoContextError as error:
        raise RepoHarnessError(str(error)) from error
    state = initial_repo_state(repo_objective=context.repo_objective, repo_scope=context.repo_scope, repo_owner=context.repo_owner, repo_task_id=context.repo_task_id)
    try:
        state.repo_base_revision = repo_head(root)
    except RepoGitGuardError:
        state.repo_base_revision = None
    if args.replace:
        for key in ("evidence", "findings", "delivery", "diagnostics"):
            paths[key].unlink(missing_ok=True)
    _write_json(paths["task"], context.to_dict())
    save_repo_state(paths["state"], state)
    return _document(state, repo_message="Task context created.", repo_base_revision=state.repo_base_revision, repo_owner=repo_owner, repo_checkers=repo_metadata["repo_selected_checkers"])


def _cmd_next(root: Path) -> dict[str, Any]:
    state = _load_work_state(root)
    if state.repo_status == "ready":
        try:
            repo_transition(state, "start")
        except RepoTransitionError as error:
            raise RepoHarnessError(str(error)) from error
        save_repo_state(_paths(root)["state"], state)
        return _document(state, repo_message="Implementation started.")
    return _document(state)


def _cmd_check(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.repo_status != "implementing":
        raise RepoHarnessError(f"repo_checks require implementing state, found {state.repo_status}")
    repo_transition(state, "begin-check")
    # Persist the checking boundary before a long-running command starts so an
    # interrupted process can be recovered instead of appearing idle.
    save_repo_state(paths["state"], state)
    repo_results = tuple(run_repo_check(check, cwd=str(root)) for check in context.repo_checks)
    try:
        snapshot_data = repo_snapshot(root)
    except RepoGitGuardError as error:
        repo_transition(state, "block", repo_blockers=[str(error)])
        save_repo_state(paths["state"], state)
        raise RepoHarnessError(str(error)) from error
    bundle = aggregate_repo_evidence(
        repo_results,
        repo_base_revision=state.repo_base_revision,
        repo_head_revision=snapshot_data.get("repo_head_revision"),
        repo_content_digest=snapshot_data.get("repo_content_digest"),
        repo_metadata={"repo_changed_paths": snapshot_data.get("repo_changed_paths", [])},
        cwd=str(root),
    )
    bundle = bind_repo_success_conditions_to_evidence(bundle, context.repo_success_conditions)
    evidence_document = bundle.to_dict()
    _write_json(paths["evidence"], evidence_document)
    state.repo_evidence_digest = evidence_document["repo_digest"]
    state.repo_head_revision = bundle.repo_head_revision
    state.repo_findings = _check_findings(bundle)
    state.repo_finding_ids = tuple(item.repo_id for item in state.repo_findings)
    state.repo_findings_digest = repo_findings_digest(state.repo_findings)
    _write_json(paths["findings"], [finding.to_dict() for finding in state.repo_findings])
    if state.repo_findings:
        repo_transition(state, "challenge-fail")
    save_repo_state(paths["state"], state)
    return _document(state, repo_evidence=bundle.to_dict(), repo_findings=[item.to_dict() for item in state.repo_findings], repo_message="Checks executed.")


def _load_cli_findings(values: Iterable[str]) -> list[RepoFinding]:
    findings: list[RepoFinding] = []
    for value in values:
        path = Path(value)
        raw = _read_json(path) if path.exists() else json.loads(value)
        documents = raw if isinstance(raw, list) else [raw]
        findings.extend(RepoFinding.from_dict(document) for document in documents)
    ids = [finding.repo_id for finding in findings]
    if len(ids) != len(set(ids)):
        raise RepoHarnessError("finding ids must be unique")
    return findings


def _load_cli_metadata(values: Iterable[str]) -> dict[str, Any]:
    repo_metadata: dict[str, Any] = {}
    for value in values:
        path = Path(value)
        raw = _read_json(path) if path.exists() else json.loads(value)
        if not isinstance(raw, Mapping):
            raise RepoHarnessError("challenge repo_metadata must be a JSON object or a JSON object file")
        repo_metadata.update(raw)
    return repo_metadata


def _cmd_challenge(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.repo_status != "checking":
        raise RepoHarnessError(f"challenge requires checking state, found {state.repo_status}")
    repo_evidence = repo_evidence_from_dict(_read_json(paths["evidence"], {})) if paths["evidence"].exists() else None
    profile = _load_risk_profile(root, context.repo_risk)
    checkers = _selected_checkers(context, profile, args.checker)
    repo_metadata = _load_cli_metadata(args.repo_metadata)
    if repo_evidence is not None and repo_metadata:
        # Challenge repo_metadata is part of the repo_evidence record.  Persist before
        # running the challenge so the findings and delivery bind to the same
        # repo_digest that a later process will read.
        repo_evidence = repo_evidence.with_metadata(repo_metadata)
        evidence_document = repo_evidence.to_dict()
        _write_json(paths["evidence"], evidence_document)
        state.repo_evidence_digest = evidence_document["repo_digest"]
    api_profile = dict(profile)
    api_profile["repo_id"] = context.repo_risk
    api_profile["repo_challenge"] = checkers
    findings, api_decision = _run_builtin_challenge(
        root, context, state, repo_evidence, checkers, _load_cli_findings(args.finding), api_profile, repo_metadata
    )
    state.repo_findings = findings
    state.repo_finding_ids = tuple(item.repo_id for item in findings)
    state.repo_findings_digest = repo_findings_digest(findings)
    _write_json(paths["findings"], [finding.to_dict() for finding in findings])
    if api_decision == "blocked":
        repo_blockers = [finding.repo_claim for finding in repo_blocking_findings(findings)]
        repo_transition(state, "block", repo_blockers=repo_blockers[:4] or ["challenge requires missing external repo_evidence or input"])
        decision = "blocked"
    elif repo_blocking_findings(findings):
        repo_transition(state, "challenge-fail")
        decision = "repair"
    else:
        repo_transition(state, "challenge-pass")
        decision = "pass"
    save_repo_state(paths["state"], state)
    return _document(
        state,
        repo_checkers=checkers,
        repo_decision=decision,
        repo_challenge_metadata=repo_metadata,
        repo_findings=[finding.to_dict() for finding in findings],
        repo_message="Challenge completed.",
    )


def _block_delivery(root: Path, state: RepoWorkState, reason: str) -> None:
    try:
        if state.repo_status != "blocked":
            repo_transition(state, "block", repo_blockers=[reason])
        else:
            state.repo_blockers = [reason]
    except RepoTransitionError:
        state.repo_status = "blocked"
        state.repo_blockers = [reason]
        state.repo_challenge_complete = False
        state.repo_next_action = repo_next_action(state.repo_status, state.repo_findings, state.repo_blockers, state.repo_challenge_complete)
    save_repo_state(_paths(root)["state"], state)


def _cmd_deliver(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.repo_status != "checking":
        raise RepoHarnessError(f"delivery requires checking state, found {state.repo_status}")
    transport = None
    if context.repo_publication == "publish":
        try:
            transport = load_repo_transport(root, context.repo_metadata)
        except RepoPublishError as error:
            _block_delivery(root, state, str(error))
            raise RepoHarnessError(str(error)) from error
    try:
        changed = validate_repo_scope(root, context.repo_scope)
        snapshot_data = repo_snapshot(root)
        repo_evidence = repo_evidence_from_dict(_read_json(paths["evidence"], {})) if paths["evidence"].exists() else None
        fresh, reason = _evidence_current(root, state, repo_evidence)
        if not fresh:
            raise RepoGitGuardError(reason)
        recorded_findings = _read_json(paths["findings"], None)
        if not isinstance(recorded_findings, list):
            raise RepoGitGuardError("challenge findings are missing; run challenge again")
        recorded_ids = [item.get("repo_id") for item in recorded_findings if isinstance(item, Mapping)]
        state_ids = [finding.repo_id for finding in state.repo_findings]
        if recorded_ids != state_ids:
            raise RepoGitGuardError("challenge findings do not match the current task state")
        if repo_blocking_findings(state.repo_findings):
            raise RepoGitGuardError("blocking findings remain; run challenge after repair")
    except (RepoGitGuardError, RepoTransitionError) as error:
        _block_delivery(root, state, str(error))
        raise RepoHarnessError(str(error)) from error
    try:
        commit = None
        repo_head_revision = str(snapshot_data["repo_head_revision"])
        artifact_payload: Mapping[str, Any] | None = None
        if context.repo_publication in {"commit", "publish"}:
            commit = commit_repo_paths(root, changed, message=f"agent: deliver {context.repo_task_id}")
            repo_head_revision = commit
            remaining = validate_repo_scope(root, context.repo_scope)
            if remaining:
                raise RepoGitGuardError("commit left uncommitted changes: " + ", ".join(remaining))
        if context.repo_publication == "local":
            artifact_payload = {
                "repo_artifact_type": "local-delivery",
                "path": str(paths["delivery"].relative_to(root)),
            }
        elif context.repo_publication == "publish":
            if transport is None or commit is None:
                raise RepoPublishError("publish transport and commit are required")
            candidate = RepoDeliveryIdentity(
                repo_task_id=context.repo_task_id,
                repo_objective=context.repo_objective,
                repo_base_revision=state.repo_base_revision,
                repo_head_revision=repo_head_revision,
                repo_content_digest=str(snapshot_data["repo_content_digest"]),
                repo_evidence_digest=repo_evidence.to_dict()["repo_digest"] if repo_evidence is not None else "",
                repo_changed_paths=tuple(changed),
                repo_publication="publish",
                repo_status="delivered",
                repo_toolchain_digest=repo_evidence.repo_toolchain_digest if repo_evidence is not None else None,
                repo_commit=commit,
                repo_artifact={
                    "repo_artifact_type": "canonical-publish-request",
                    "repo_transport_id": transport.repo_transport_id,
                },
            )
            receipt = invoke_repo_transport(root, candidate, transport)
            artifact_payload = verify_repo_receipt(candidate, transport, receipt)
        delivery = RepoDeliveryIdentity(
            repo_task_id=context.repo_task_id,
            repo_objective=context.repo_objective,
            repo_base_revision=state.repo_base_revision,
            repo_head_revision=repo_head_revision,
            repo_content_digest=str(snapshot_data["repo_content_digest"]),
            repo_evidence_digest=repo_evidence.to_dict()["repo_digest"] if repo_evidence is not None else "",
            repo_changed_paths=tuple(changed),
            repo_publication=context.repo_publication,
            repo_status="delivered",
            repo_toolchain_digest=repo_evidence.repo_toolchain_digest if repo_evidence is not None else None,
            repo_commit=commit,
            repo_artifact=artifact_payload,
        )
        repo_transition(state, "deliver")
        _write_json(paths["delivery"], delivery.to_dict())
        state.repo_head_revision = repo_head_revision
        save_repo_state(paths["state"], state)
    except (RepoGitGuardError, RepoDeliveryError, RepoPublishError, RepoTransitionError) as error:
        _block_delivery(root, state, str(error))
        raise RepoHarnessError(str(error)) from error
    return _document(state, repo_delivery=delivery.to_dict(), repo_message="RepoDelivery identity recorded.")


def _cmd_recover(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    state = _load_work_state(root)
    if state.repo_status not in {"blocked", "repair-required", "checking"}:
        raise RepoHarnessError(f"recovery requires blocked, repair-required, or checking state, found {state.repo_status}")
    raw_evidence = _read_json(paths["evidence"], None)
    raw_findings = _read_json(paths["findings"], None)
    reason = args.reason or "operation interrupted; repo_evidence must be re-established"
    _write_json(paths["diagnostics"], {
        "repo_reason": reason,
        "repo_status_before": state.repo_status,
        "repo_state_before": state.to_dict(),
        "repo_evidence_invalidated": raw_evidence is not None,
        "repo_evidence_before": raw_evidence,
        "repo_findings_before": raw_findings,
    })
    paths["evidence"].unlink(missing_ok=True)
    paths["findings"].unlink(missing_ok=True)
    state.repo_evidence_digest = None
    state.repo_findings = []
    state.repo_finding_ids = ()
    state.repo_findings_digest = None
    state.repo_challenge_complete = False
    if state.repo_status == "checking":
        repo_transition(state, "block", repo_blockers=[reason])
    if args.keep_blocked:
        if state.repo_status != "blocked":
            repo_transition(state, "block", repo_blockers=[reason])
    else:
        repo_transition(state, "recover")
    save_repo_state(paths["state"], state)
    return _document(state, repo_invalidated_evidence=True, repo_message="Diagnostics preserved; repo_evidence invalidated.")


def _cmd_repair(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Resume implementation after a local repair finding.

    ``recover`` preserves diagnostics for interruptions and blocked tasks.
    This shorter command is the normal repair-required path and invalidates
    the old repo_evidence before edits continue.
    """

    paths = _paths(root)
    state = _load_work_state(root)
    if state.repo_status != "repair-required":
        raise RepoHarnessError(f"repair requires repair-required state, found {state.repo_status}")
    paths["evidence"].unlink(missing_ok=True)
    paths["findings"].unlink(missing_ok=True)
    state.repo_evidence_digest = None
    state.repo_findings = []
    state.repo_finding_ids = ()
    state.repo_findings_digest = None
    state.repo_challenge_complete = False
    repo_transition(state, "repair")
    save_repo_state(paths["state"], state)
    message = args.reason or "Repair started; prior repo_evidence invalidated."
    return _document(state, repo_invalidated_evidence=True, repo_message=message)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentctl", description="MetaFlux project harness")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    parser.add_argument("--json", action="store_true", dest="json_mode", help="emit machine-readable JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect", help="show the active task and next action")
    start = subparsers.add_parser("start", help="create a task context")
    start.add_argument("--repo-objective", dest="repo_objective")
    start.add_argument("--success-condition", action="append", default=[])
    start.add_argument("--repo-scope", dest="repo_scope", action="append", default=[])
    start.add_argument("--repo-owner", dest="repo_owner", default="project")
    start.add_argument("--repo-risk", dest="repo_risk", choices=["maintenance", "component", "cross-component", "performance", "release"], default="component")
    start.add_argument("--repo-publication", dest="repo_publication", choices=["local", "commit", "publish"], default="local")
    start.add_argument("--publish-transport", help="JSON transport config path used by repo_publication=publish")
    start.add_argument("--repo-task-id", dest="repo_task_id", default="task-0001")
    start.add_argument("--check", action="append", default=[], help="ID:command or JSON check object; repeatable")
    start.add_argument("--checker", action="append", default=[], help="challenge checker; repeatable")
    start.add_argument("--replace", action="store_true")
    subparsers.add_parser("next", help="advance the next task boundary")
    subparsers.add_parser("check", help="run the task repo_checks")
    challenge = subparsers.add_parser("challenge", help="run selected quality checkers")
    challenge.add_argument("--checker", action="append", default=[])
    challenge.add_argument("--finding", action="append", default=[], help="finding JSON or path to a finding JSON file")
    challenge.add_argument("--repo-metadata", dest="repo_metadata", action="append", default=[], help="benchmark/hardware JSON or path to a JSON object file")
    subparsers.add_parser("deliver", help="create a guarded delivery identity")
    repair = subparsers.add_parser("repair", help="resume implementation after a repair-required challenge")
    repair.add_argument("--reason", help="short repair note shown in the command result")
    recover = subparsers.add_parser("recover", help="preserve diagnostics and reopen a task")
    recover.add_argument("--reason")
    recover.add_argument("--keep-blocked", action="store_true")
    plan = subparsers.add_parser("plan", help="inspect or edit the executable task plan")
    plan_commands = plan.add_subparsers(dest="plan_command", required=True)
    plan_commands.add_parser("inspect", help="show the topologically ordered task chain")
    add = plan_commands.add_parser("add", help="add one task to the executable plan")
    add.add_argument("--repo-task-id", required=True)
    add.add_argument("--repo-title", required=True)
    add.add_argument("--repo-description")
    add.add_argument("--repo-depends-on", action="append", default=[])
    add.add_argument("--repo-status", choices=["planned", "active", "completed", "blocked"], default="planned")
    update = plan_commands.add_parser("update", help="update one task and recompute the chain")
    update.add_argument("--repo-task-id", required=True)
    update.add_argument("--repo-title")
    update.add_argument("--repo-description")
    update.add_argument("--repo-status", choices=["planned", "active", "completed", "blocked"])
    dependency = update.add_mutually_exclusive_group()
    dependency.add_argument("--repo-depends-on", action="append")
    dependency.add_argument("--clear-depends", action="store_true")
    remove = plan_commands.add_parser("remove", help="remove one task and recompute the chain")
    remove.add_argument("--repo-task-id", required=True)
    remove.add_argument("--detach-dependents", action="store_true")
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


def repo_main(argv: list[str] | None = None) -> int:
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
        "plan": lambda: {
            "inspect": lambda: _cmd_plan_inspect(root),
            "add": lambda: _cmd_plan_add(root, args),
            "update": lambda: _cmd_plan_update(root, args),
            "remove": lambda: _cmd_plan_remove(root, args),
        }[args.plan_command](),
    }
    mutating = args.command in {"start", "next", "check", "challenge", "deliver", "repair", "recover"} or (
        args.command == "plan" and args.plan_command != "inspect"
    )
    try:
        with repo_task_lock(root) if mutating else nullcontext():
            document = commands[args.command]()
    except (RepoHarnessError, RepoPlanError, RepoGitGuardError, RepoLockError, OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"repo_status": "blocked", "repo_next_action": "resolve-blockers", "repo_blockers": [str(error)], "repo_findings": []}, args.json_mode)
        return 2
    _emit(document, args.json_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(repo_main())

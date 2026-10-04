#!/usr/bin/env python3
"""Single command entrypoint for the MetaFlux project harness."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import os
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
    RepoCheckResult,
    RepoEvidenceBundle,
    aggregate_repo_evidence,
    bind_repo_success_conditions_to_evidence,
    repo_evidence_from_dict,
    run_repo_check,
)
from agent.repo_engine.repo_git_guard import REPO_CONTROL_PATHS, RepoGitGuardError, commit_repo_paths, repo_head, repo_snapshot, validate_repo_scope
from agent.repo_engine.repo_locks import RepoLockError, repo_scheduler_lock, repo_task_lock
from agent.repo_engine.repo_scheduler import RepoScheduler, RepoSchedulerError, repo_scheduler_database_path
from agent.repo_engine.repo_environment import resolve_repo_environment, run_repo_in_environment
from agent.repo_engine.repo_decompose import RepoPlanPatch, apply_repo_plan_patch
from agent.repo_engine.repo_policy import RepoPolicyError, route_repo_task_context
from agent.repo_engine.repo_publish import RepoPublishError, invoke_repo_transport, load_repo_transport, verify_repo_receipt
from agent.repo_engine.repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_add_task,
    repo_plan_remove_task,
    repo_plan_sync_task_status,
    repo_plan_update_task,
    repo_plan_view,
    save_repo_plan,
)
from agent.repo_engine.repo_state import RepoWorkState, initial_repo_state
from agent.repo_engine.repo_transitions import RepoTransitionError, repo_transition

class RepoHarnessError(RuntimeError):
    """Expected command failure with a concise user-facing message."""


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]


def _paths(root: Path) -> dict[str, Path]:
    directory = root / "agent" / "repo_tmp" / "harness"
    return {
        "directory": directory,
        "task": directory / "repo-run.json",
        "state": directory / "repo-run.json",
        "run": directory / "repo-run.json",
        "evidence": directory / "repo-evidence.json",
        "findings": directory / "repo-findings.json",
        "delivery": directory / "repo-delivery.json",
        "diagnostics": directory / "repo-diagnostics.json",
    }


def _load_run_envelope(root: Path) -> dict[str, Any]:
    value = _read_json(_paths(root)["run"], {})
    if not isinstance(value, dict):
        raise RepoHarnessError("repo-run.json must be a JSON object")
    return value


def _save_runtime_context(root: Path, context: RepoTaskContext, state: RepoWorkState) -> None:
    envelope = _load_run_envelope(root) if _paths(root)["run"].exists() else {}
    envelope["repo_context"] = context.to_dict()
    envelope["repo_state"] = state.to_dict()
    envelope.update({
        "repo_task_id": state.repo_task_id,
        "repo_phase": state.repo_status,
        "repo_next_action": state.repo_next_action,
        "repo_evidence_digest": state.repo_evidence_digest,
        "repo_finding_digest": state.repo_findings_digest,
        "repo_base_revision": state.repo_base_revision,
        "repo_current_head": state.repo_head_revision,
    })
    _write_json(_paths(root)["run"], envelope)


def _save_runtime_state(root: Path, state: RepoWorkState) -> None:
    envelope = _load_run_envelope(root)
    envelope["repo_state"] = state.to_dict()
    envelope.update({
        "repo_task_id": state.repo_task_id,
        "repo_phase": state.repo_status,
        "repo_next_action": state.repo_next_action,
        "repo_evidence_digest": state.repo_evidence_digest,
        "repo_finding_digest": state.repo_findings_digest,
        "repo_base_revision": state.repo_base_revision,
        "repo_current_head": state.repo_head_revision,
    })
    _write_json(_paths(root)["run"], envelope)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _persist_run_snapshot(root: Path) -> None:
    """Keep one compact runtime record while state/evidence remain separate."""
    paths = _paths(root)
    if not paths["run"].exists():
        return
    try:
        envelope = _load_run_envelope(root)
        state_document = envelope.get("repo_state", envelope)
        state = RepoWorkState.from_dict(state_document)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return
    scheduler_context = _read_json(paths["directory"] / "repo-scheduler.json", {}) or {}
    values = {
        "repo_task_id": state.repo_task_id,
        "repo_attempt_id": scheduler_context.get("repo_attempt_id"),
        "repo_phase": state.repo_status,
        "repo_next_action": state.repo_next_action,
        "repo_evidence_digest": state.repo_evidence_digest,
        "repo_finding_digest": state.repo_findings_digest,
        "repo_shell_profile": scheduler_context.get("repo_shell_profile"),
        "repo_base_revision": state.repo_base_revision or scheduler_context.get("repo_base_revision"),
        "repo_current_head": state.repo_head_revision,
    }
    envelope = _load_run_envelope(root)
    envelope.update(values)
    _write_json(paths["run"], envelope)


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


def _sync_goal_from_plan(root: Path) -> None:
    """Refresh Goal execution and aggregate progress from the canonical task plan."""

    goal_path = root / "agent" / "repo-goal.json"
    # A scheduler worktree is an execution context.  It may emit runtime
    # evidence, but it never rewrites the product Goal or canonical plan.
    if (_paths(root)["directory"] / "repo-scheduler.json").exists():
        return
    if not goal_path.exists():
        return
    goal = _read_json(goal_path, {})
    if not isinstance(goal, dict):
        return
    try:
        plan = load_repo_plan(root)
        view = repo_plan_view(plan)
    except RepoPlanError:
        return
    tasks = view["repo_tasks"]
    active = next(
        (task for task in tasks if task.get("repo_status") in {"implementing", "checking", "blocked"}),
        None,
    )
    ready = view["repo_ready_tasks"]
    if active is not None:
        active_status = active["repo_status"]
        next_action = repo_next_action(active_status, (), (), active_status == "checking" and False)
        if active_status == "blocked":
            next_action = "resolve-repo-blockers"
        execution = goal.setdefault("repo_execution", {})
        if isinstance(execution, dict):
            execution["repo_active_task"] = active["repo_id"]
            execution["repo_next_action"] = next_action
    else:
        execution = goal.setdefault("repo_execution", {})
        if isinstance(execution, dict):
            execution["repo_active_task"] = None
            execution["repo_next_action"] = "start-task" if ready else ("wait-dependencies" if view.get("repo_planned_tasks") else "done")

    work_item_id = view.get("repo_work_item")
    work_items = goal.get("repo_work_items")
    if isinstance(work_items, list):
        for work_item in work_items:
            if not isinstance(work_item, dict) or work_item.get("repo_id") != work_item_id:
                continue
            product_root = next((task for task in tasks if task.get("repo_task_kind") == "coordination" and task.get("repo_parent_task_id") is None), None)
            statuses = [task.get("repo_status") for task in tasks if task.get("repo_task_kind") == "execution"]
            root_status = product_root.get("repo_status") if product_root else ("delivered" if statuses and all(status == "delivered" for status in statuses) else None)
            if root_status == "delivered":
                work_item["repo_status"] = "completed"
            elif root_status == "blocked" or "blocked" in statuses:
                work_item["repo_status"] = "blocked"
            elif any(status in {"implementing", "checking"} for status in statuses):
                work_item["repo_status"] = "active"
            else:
                work_item["repo_status"] = "ready"
            progress = work_item.get("repo_progress")
            if isinstance(progress, dict):
                progress["repo_iterations_completed"] = 1 if root_status == "delivered" else 0
                progress["repo_iterations_total"] = 1
            break
    initiative = goal.get("repo_initiative")
    if isinstance(initiative, dict):
        work_item = next((item for item in work_items or [] if isinstance(item, dict) and item.get("repo_id") == work_item_id), None)
        if isinstance(work_item, dict):
            initiative["repo_status"] = work_item.get("repo_status", "ready")
    goal_path.write_text(json.dumps(goal, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sync_plan_task_status(root: Path, repo_task_id: str, repo_status: str) -> None:
    plan = load_repo_plan(root)
    repo_plan_sync_task_status(plan, repo_task_id=repo_task_id, repo_status=repo_status)
    scheduler_context = _paths(root)["directory"] / "repo-scheduler.json"
    if scheduler_context.exists():
        context = _read_json(scheduler_context, {})
        if isinstance(context, Mapping) and context.get("repo_scheduler_root") and context.get("repo_lease_id") and context.get("repo_agent_id"):
            scheduler = RepoScheduler(context["repo_scheduler_root"])
            scheduler.sync_lifecycle(
                repo_agent_id=str(context["repo_agent_id"]),
                repo_lease_id=str(context["repo_lease_id"]),
                repo_task_id=repo_task_id,
                repo_status=repo_status,
                repo_commit=repo_head(root),
            )
    else:
        save_repo_plan(root, plan)
    _sync_goal_from_plan(root)
    state_path = _paths(root)["state"]
    if state_path.exists():
        try:
            state = RepoWorkState.from_dict(_load_run_envelope(root).get("repo_state", {}))
            envelope = _load_run_envelope(root)
            envelope.update({
                "repo_task_id": state.repo_task_id,
                "repo_phase": state.repo_status,
                "repo_next_action": state.repo_next_action,
                "repo_evidence_digest": state.repo_evidence_digest,
                "repo_finding_digest": state.repo_findings_digest,
                "repo_base_revision": state.repo_base_revision,
                "repo_current_head": state.repo_head_revision,
            })
            _write_json(_paths(root)["run"], envelope)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass


def _select_ready_plan_task(root: Path, requested_task_id: str | None) -> str:
    plan = load_repo_plan(root)
    view = repo_plan_view(plan)
    if requested_task_id:
        task = next((item for item in view["repo_tasks"] if item.get("repo_id") == requested_task_id), None)
        if task is None:
            raise RepoPlanError(f"unknown repo plan task: {requested_task_id}")
        if task.get("repo_status") != "ready":
            raise RepoPlanError(f"repo plan task {requested_task_id} is not ready: {task.get('repo_status')}")
        return requested_task_id
    if not view["repo_ready_tasks"]:
        raise RepoPlanError("repo plan has no ready task")
    return view["repo_ready_tasks"][0]


def _load_context(root: Path) -> RepoTaskContext:
    path = _paths(root)["run"]
    if not path.exists():
        raise RepoHarnessError("no active task; run start first")
    try:
        envelope = _load_run_envelope(root)
        return repo_context_from_dict(envelope.get("repo_context", {}))
    except (RepoContextError, TypeError, KeyError, ValueError) as error:
        raise RepoHarnessError(f"invalid task context: {error}") from error


def _load_work_state(root: Path) -> RepoWorkState:
    path = _paths(root)["run"]
    if not path.exists():
        raise RepoHarnessError("no active task; run start first")
    try:
        envelope = _load_run_envelope(root)
        state = RepoWorkState.from_dict(envelope.get("repo_state", {}))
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
    result = subprocess.run(
        ["git", "diff", "HEAD", "--binary", "--", ".", *[f":(exclude){path}" for path in REPO_CONTROL_PATHS]],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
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
        if name == "agent/repo_tmp/harness" or name.startswith("agent/repo_tmp/harness/") or name in REPO_CONTROL_PATHS:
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
    plan_view = repo_plan_view(load_repo_plan(root))
    try:
        scheduler_view = RepoScheduler(root).inspect()
    except (RepoSchedulerError, OSError):
        scheduler_view = {"repo_scheduler": "uninitialized"}
    tasks = plan_view["repo_tasks"]
    delivered = [task["repo_id"] for task in tasks if task.get("repo_status") == "delivered"]
    blocked = [task["repo_id"] for task in tasks if task.get("repo_status") == "blocked"]
    active = [task["repo_id"] for task in tasks if task.get("repo_status") in {"implementing", "checking"}]
    ready = list(plan_view.get("repo_ready_tasks", []))
    result = {
        "repo_status": "blocked" if blocked else ("delivered" if tasks and len(delivered) == len(tasks) else "ready"),
        "repo_next_action": "resolve-blockers" if blocked else ("run" if ready else "settle" if active else "wait-dependencies"),
        "repo_objective": _goal_objective(root),
        "repo_project_view": {
            "repo_goal": _goal_objective(root),
            "repo_acceptance_progress": {"repo_delivered_tasks": delivered, "repo_total_tasks": len(tasks)},
            "repo_delivered_blocks": delivered,
            "repo_active_product_tasks": active,
            "repo_blocked_product_tasks": blocked,
            "repo_next_project_action": "resolve-blockers" if blocked else ("run" if ready else "settle" if active else "wait-dependencies"),
        },
        "repo_plan": plan_view,
        "repo_scheduler": scheduler_view,
        "repo_message": "Project view.",
    }
    if paths["run"].exists():
        result["repo_run"] = _read_json(paths["run"], {})
    if paths["state"].exists():
        runtime_document = _document(_load_work_state(root))
        result["repo_task_runtime"] = runtime_document
        result["repo_findings"] = runtime_document.get("repo_findings", [])
    return result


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
        repo_task_kind=args.repo_task_kind,
        repo_parent_task_id=args.repo_parent_task_id,
        repo_candidate_group_id=args.repo_candidate_group_id,
        repo_priority=args.repo_priority,
        repo_required_capabilities=args.repo_required_capability,
        repo_acceptance=args.repo_acceptance,
    )
    save_repo_plan(root, plan)
    _sync_goal_from_plan(root)
    return _plan_document(root, f"Added plan task {args.repo_task_id}.", "add")


def _cmd_plan_update(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    plan = load_repo_plan(root)
    changes: dict[str, Any] = {
        "repo_title": args.repo_title,
        "repo_description": args.repo_description,
    }
    if args.clear_depends:
        changes["repo_depends_on"] = []
    elif args.repo_depends_on is not None:
        changes["repo_depends_on"] = args.repo_depends_on
    for key, value in (
        ("repo_task_kind", args.repo_task_kind),
        ("repo_parent_task_id", args.repo_parent_task_id),
        ("repo_candidate_group_id", args.repo_candidate_group_id),
        ("repo_priority", args.repo_priority),
        ("repo_required_capabilities", args.repo_required_capability),
        ("repo_acceptance", args.repo_acceptance),
    ):
        if value is not None:
            changes[key] = value
    if not any(value is not None for value in changes.values()):
        raise RepoPlanError("plan update needs at least one field change")
    repo_plan_update_task(plan, repo_task_id=args.repo_task_id, **changes)
    save_repo_plan(root, plan)
    _sync_goal_from_plan(root)
    return _plan_document(root, f"Updated plan task {args.repo_task_id}.", "update")


def _cmd_plan_remove(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    plan = load_repo_plan(root)
    repo_plan_remove_task(plan, repo_task_id=args.repo_task_id, repo_detach_dependents=args.detach_dependents)
    save_repo_plan(root, plan)
    _sync_goal_from_plan(root)
    return _plan_document(root, f"Removed plan task {args.repo_task_id}.", "remove")


def _scheduler_json(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    candidate = Path(value)
    try:
        text = candidate.read_text(encoding="utf-8") if candidate.is_file() else value
        parsed = json.loads(text)
    except (OSError, json.JSONDecodeError) as error:
        raise RepoHarnessError(f"invalid scheduler JSON: {error}") from error
    if not isinstance(parsed, Mapping):
        raise RepoHarnessError("scheduler JSON must be an object")
    return dict(parsed)


def _cmd_scheduler(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    scheduler = RepoScheduler(root)
    operation = args.scheduler_command
    if operation == "register":
        result = scheduler.register(repo_agent_id=args.repo_agent_id, repo_adapter=args.repo_adapter, repo_session_id=args.repo_session_id, repo_capabilities=args.repo_capability)
    elif operation == "heartbeat":
        result = scheduler.heartbeat(repo_agent_id=args.repo_agent_id, repo_lease_id=args.repo_lease_id, repo_snapshot=_scheduler_json(args.repo_snapshot) if args.repo_snapshot else None)
    elif operation == "claim":
        result = scheduler.claim(repo_agent_id=args.repo_agent_id, repo_task_id=args.repo_task_id)
    elif operation == "progress":
        result = scheduler.progress(repo_agent_id=args.repo_agent_id, repo_lease_id=args.repo_lease_id, repo_snapshot=_scheduler_json(args.repo_snapshot), repo_phase=args.repo_phase, repo_next_action=args.repo_next_action, repo_commit=args.repo_commit, repo_acceptance_passed=args.repo_acceptance_passed, repo_evidence_digest=args.repo_evidence_digest, repo_evidence_completeness=args.repo_evidence_completeness, repo_blocking_findings=args.repo_blocking_findings)
    elif operation == "handoff":
        result = scheduler.handoff(repo_agent_id=args.repo_agent_id, repo_lease_id=args.repo_lease_id, repo_reason=args.repo_reason)
    elif operation == "release":
        result = scheduler.release(repo_agent_id=args.repo_agent_id, repo_lease_id=args.repo_lease_id, repo_outcome=args.repo_outcome)
    elif operation == "inspect":
        result = scheduler.inspect()
    elif operation == "propose":
        result = scheduler.propose(repo_parent_task_id=args.repo_parent_task_id, repo_candidate_group_id=args.repo_candidate_group_id, repo_title=args.repo_title, repo_description=args.repo_description, repo_depends_on=args.repo_depends_on, repo_priority=args.repo_priority, repo_required_capabilities=args.repo_required_capability, repo_acceptance=args.repo_acceptance, repo_scope=args.repo_scope, repo_owner=args.repo_owner, repo_risk=args.repo_risk, repo_shell_profile=args.repo_shell_profile, repo_task_id=args.repo_task_id, repo_agent_id=args.repo_agent_id)
    elif operation == "accept":
        result = scheduler.accept(repo_candidate_group_id=args.repo_candidate_group_id, repo_winner_task_id=args.repo_winner_task_id)
    elif operation == "settle":
        result = scheduler.settle(repo_candidate_group_id=args.repo_candidate_group_id, repo_winner_task_id=args.repo_winner_task_id, repo_checks=[tuple(shlex.split(value)) for value in args.repo_check])
    elif operation == "reconcile":
        result = scheduler.reconcile()
    elif operation == "cleanup":
        result = scheduler.cleanup(repo_attempt_id=args.repo_attempt_id)
    else:
        raise RepoHarnessError(f"unknown scheduler command: {operation}")
    return {"repo_status": result.get("repo_status", "ready"), "repo_scheduler_status": operation, "repo_next_action": result.get("repo_next_action", "inspect-scheduler"), "repo_scheduler": result}


def _cmd_run(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    scheduler = RepoScheduler(root)
    agent_id = args.repo_agent_id or f"local-{os.getpid()}"
    adapter = args.repo_adapter or "generic"
    session = args.repo_session_id or agent_id
    scheduler.register(repo_agent_id=agent_id, repo_adapter=adapter, repo_session_id=session, repo_capabilities=args.repo_capability)
    claim = scheduler.claim(repo_agent_id=agent_id, repo_task_id=args.repo_task_id)
    return {"repo_status": "implementing", "repo_next_action": "execute-leaf", "repo_project_action": "run", "repo_scheduler": claim}


def _cmd_handoff(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    result = RepoScheduler(root).handoff(repo_agent_id=args.repo_agent_id, repo_lease_id=args.repo_lease_id, repo_reason=args.repo_reason)
    return {"repo_status": result.get("repo_status", "ready"), "repo_next_action": "run" if result.get("repo_status") == "ready" else "resolve-blockers", "repo_project_action": "handoff", "repo_scheduler": result}


def _cmd_settle(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    checks = [tuple(shlex.split(value)) for value in args.repo_check]
    scheduler = RepoScheduler(root)
    if args.repo_parent_task_id:
        result = scheduler.integrate_parent(repo_parent_task_id=args.repo_parent_task_id, repo_checks=checks)
    else:
        if not args.repo_candidate_group_id:
            raise RepoHarnessError("settle requires a candidate group or parent task")
        result = scheduler.settle(repo_candidate_group_id=args.repo_candidate_group_id, repo_winner_task_id=args.repo_winner_task_id, repo_checks=checks)
    return {"repo_status": result.get("repo_status", "checking"), "repo_next_action": "deliver" if result.get("repo_status") == "delivered" else "resolve-blockers", "repo_project_action": "settle", "repo_scheduler": result}


def _cmd_replan(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    raw = _read_json(Path(args.repo_patch), None) if Path(args.repo_patch).is_file() else json.loads(args.repo_patch)
    if not isinstance(raw, Mapping):
        raise RepoHarnessError("repo patch must be a JSON object")
    patch = RepoPlanPatch(
        repo_parent_task_id=str(raw.get("repo_parent_task_id", "")),
        repo_add_tasks=tuple(raw.get("repo_add_tasks", [])),
        repo_update_tasks=tuple(raw.get("repo_update_tasks", [])),
        repo_remove_task_ids=tuple(raw.get("repo_remove_task_ids", [])),
        repo_reason=str(raw.get("repo_reason", "replan")),
    )
    result = RepoScheduler(root).replan(patch)
    return {"repo_status": result.get("repo_status", "ready"), "repo_next_action": result.get("repo_next_action", "inspect"), "repo_project_action": "replan", **result}


def _cmd_start(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    if paths["state"].exists() and not args.replace:
        raise RepoHarnessError("an active task already exists; use --replace to start a new task")
    repo_task_id = _select_ready_plan_task(root, args.repo_task_id)
    plan_task = next(item for item in repo_plan_view(load_repo_plan(root))["repo_tasks"] if item["repo_id"] == repo_task_id)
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
        repo_task_id=repo_task_id,
        repo_outcome=plan_task.get("repo_outcome"),
        repo_shell_profile=args.repo_shell_profile or plan_task.get("repo_shell_profile"),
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
    _save_runtime_context(root, context, state)
    _sync_goal_from_plan(root)
    return _document(state, repo_message="Task context created.", repo_base_revision=state.repo_base_revision, repo_owner=repo_owner, repo_checkers=repo_metadata["repo_selected_checkers"])


def _cmd_next(root: Path) -> dict[str, Any]:
    state = _load_work_state(root)
    if state.repo_status == "ready":
        try:
            repo_transition(state, "start")
        except RepoTransitionError as error:
            raise RepoHarnessError(str(error)) from error
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
        _save_runtime_state(root, state)
        return _document(state, repo_message="Implementation started.")
    return _document(state)


def _cmd_check(root: Path) -> dict[str, Any]:
    paths = _paths(root)
    context = _load_context(root)
    state = _load_work_state(root)
    if state.repo_status not in {"implementing", "checking"}:
        raise RepoHarnessError(f"repo_checks require implementing or checking state, found {state.repo_status}")
    if state.repo_status == "implementing":
        repo_transition(state, "begin-check")
    _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
    # Persist the checking boundary before a long-running command starts so an
    # interrupted process can be recovered instead of appearing idle.
    _save_runtime_state(root, state)
    environment = None
    if (root / "flake.nix").is_file():
        environment = resolve_repo_environment(root, {**context.to_dict(), "repo_id": context.repo_task_id})
    repo_results_list: list[RepoCheckResult] = []
    for check in context.repo_checks:
        if environment is None:
            result = run_repo_check(check, cwd=str(root))
        else:
            completed = run_repo_in_environment(root, environment, check.repo_argv, timeout=check.repo_timeout_seconds)
            result = RepoCheckResult(
                repo_id=check.repo_id, repo_argv=check.repo_argv,
                repo_status="passed" if completed.returncode == 0 else "failed",
                repo_returncode=completed.returncode, repo_stdout=completed.stdout,
                repo_stderr=completed.stderr, repo_optional=check.repo_optional,
            )
        repo_results_list.append(result)
    repo_results = tuple(repo_results_list)
    try:
        snapshot_data = repo_snapshot(root)
    except RepoGitGuardError as error:
        repo_transition(state, "block", repo_blockers=[str(error)])
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
        _save_runtime_state(root, state)
        raise RepoHarnessError(str(error)) from error
    bundle = aggregate_repo_evidence(
        repo_results,
        repo_base_revision=state.repo_base_revision,
        repo_head_revision=snapshot_data.get("repo_head_revision"),
        repo_content_digest=snapshot_data.get("repo_content_digest"),
        repo_metadata={"repo_changed_paths": snapshot_data.get("repo_changed_paths", [])},
        repo_shell_profile=environment.repo_shell_profile if environment else context.repo_shell_profile,
        repo_flake_revision=environment.repo_flake_revision if environment else None,
        repo_environment_digest=environment.repo_environment_digest if environment else None,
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
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
    _save_runtime_state(root, state)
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
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
        decision = "blocked"
    elif repo_blocking_findings(findings):
        repo_transition(state, "challenge-fail")
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
        decision = "repair"
    else:
        repo_transition(state, "challenge-pass")
        decision = "pass"
    _save_runtime_state(root, state)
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
    _sync_plan_task_status(root, state.repo_task_id, "blocked")
    _save_runtime_state(root, state)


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
            delivery_paths = sorted(set(changed))
            commit = commit_repo_paths(root, delivery_paths, message=f"agent: deliver {context.repo_task_id}")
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
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
        _write_json(paths["delivery"], delivery.to_dict())
        state.repo_head_revision = repo_head_revision
        _save_runtime_state(root, state)
    except (RepoGitGuardError, RepoDeliveryError, RepoPublishError, RepoTransitionError) as error:
        _block_delivery(root, state, str(error))
        raise RepoHarnessError(str(error)) from error
    return _document(state, repo_delivery=delivery.to_dict(), repo_message="RepoDelivery identity recorded.")


def _cmd_recover(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    paths = _paths(root)
    state = _load_work_state(root)
    if state.repo_status not in {"blocked", "checking"}:
        raise RepoHarnessError(f"recovery requires blocked or checking state, found {state.repo_status}")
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
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
    if args.keep_blocked:
        if state.repo_status != "blocked":
            repo_transition(state, "block", repo_blockers=[reason])
            _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
    else:
        repo_transition(state, "recover")
        _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
    _save_runtime_state(root, state)
    return _document(state, repo_invalidated_evidence=True, repo_message="Diagnostics preserved; repo_evidence invalidated.")


def _cmd_repair(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Resume implementation after a local repair finding.

    ``recover`` preserves diagnostics for interruptions and blocked tasks.
    This shorter command is the normal checking repair path and invalidates
    the old repo_evidence before edits continue.
    """

    paths = _paths(root)
    state = _load_work_state(root)
    if state.repo_status != "checking" or state.repo_next_action != "repair-findings":
        raise RepoHarnessError(f"repair requires checking state with repair-findings action, found {state.repo_status}/{state.repo_next_action}")
    paths["evidence"].unlink(missing_ok=True)
    paths["findings"].unlink(missing_ok=True)
    state.repo_evidence_digest = None
    state.repo_findings = []
    state.repo_finding_ids = ()
    state.repo_findings_digest = None
    state.repo_challenge_complete = False
    repo_transition(state, "repair")
    _sync_plan_task_status(root, state.repo_task_id, state.repo_status)
    _save_runtime_state(root, state)
    message = args.reason or "Repair started; prior repo_evidence invalidated."
    return _document(state, repo_invalidated_evidence=True, repo_message=message)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentctl", description="MetaFlux project harness")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    parser.add_argument("--json", action="store_true", dest="json_mode", help="emit machine-readable JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect", help="show the active task and next action")
    run = subparsers.add_parser("run", help="claim and prepare the next executable project task")
    run.add_argument("--repo-agent-id")
    run.add_argument("--repo-adapter", choices=("generic", "codex", "claude", "zcode", "deepseek-harness"))
    run.add_argument("--repo-session-id")
    run.add_argument("--repo-task-id")
    run.add_argument("--repo-capability", action="append", default=[])
    handoff_project = subparsers.add_parser("handoff", help="handoff the active project attempt")
    handoff_project.add_argument("--repo-agent-id", required=True)
    handoff_project.add_argument("--repo-lease-id", required=True)
    handoff_project.add_argument("--repo-reason", required=True)
    settle_project = subparsers.add_parser("settle", help="integrate and verify a candidate group")
    settle_project.add_argument("--repo-candidate-group-id")
    settle_project.add_argument("--repo-parent-task-id")
    settle_project.add_argument("--repo-winner-task-id")
    settle_project.add_argument("--repo-check", action="append", default=[])
    replan = subparsers.add_parser("replan", help="apply a validated recursive plan patch")
    replan.add_argument("--repo-patch", required=True, help="JSON patch or path to a JSON patch")
    start = subparsers.add_parser("start", help="create a task context")
    start.add_argument("--repo-objective", dest="repo_objective")
    start.add_argument("--success-condition", action="append", default=[])
    start.add_argument("--repo-scope", dest="repo_scope", action="append", default=[])
    start.add_argument("--repo-owner", dest="repo_owner", default="project")
    start.add_argument("--repo-risk", dest="repo_risk", choices=["maintenance", "component", "cross-component", "performance", "release"], default="component")
    start.add_argument("--repo-shell-profile", dest="repo_shell_profile")
    start.add_argument("--repo-publication", dest="repo_publication", choices=["local", "commit", "publish"], default="local")
    start.add_argument("--publish-transport", help="JSON transport config path used by repo_publication=publish")
    start.add_argument("--repo-task-id", dest="repo_task_id")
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
    repair = subparsers.add_parser("repair", help="resume implementation after a repair finding")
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
    add.add_argument("--repo-task-kind", choices=["coordination", "execution"], default="execution")
    add.add_argument("--repo-parent-task-id")
    add.add_argument("--repo-candidate-group-id")
    add.add_argument("--repo-priority", type=int, default=0)
    add.add_argument("--repo-required-capability", action="append", default=[])
    add.add_argument("--repo-acceptance", action="append", default=[])
    update = plan_commands.add_parser("update", help="update one task and recompute the chain")
    update.add_argument("--repo-task-id", required=True)
    update.add_argument("--repo-title")
    update.add_argument("--repo-description")
    dependency = update.add_mutually_exclusive_group()
    dependency.add_argument("--repo-depends-on", action="append")
    dependency.add_argument("--clear-depends", action="store_true")
    update.add_argument("--repo-task-kind", choices=["coordination", "execution"])
    update.add_argument("--repo-parent-task-id")
    update.add_argument("--repo-candidate-group-id")
    update.add_argument("--repo-priority", type=int)
    update.add_argument("--repo-required-capability", action="append")
    update.add_argument("--repo-acceptance", action="append")
    remove = plan_commands.add_parser("remove", help="remove one task and recompute the chain")
    remove.add_argument("--repo-task-id", required=True)
    remove.add_argument("--detach-dependents", action="store_true")
    scheduler = subparsers.add_parser("scheduler", help="coordinate multiple agents and attempts")
    scheduler_commands = scheduler.add_subparsers(dest="scheduler_command", required=True)
    register = scheduler_commands.add_parser("register")
    register.add_argument("--repo-agent-id", required=True)
    register.add_argument("--repo-adapter", required=True)
    register.add_argument("--repo-session-id", required=True)
    register.add_argument("--repo-capability", action="append", default=[])
    heartbeat = scheduler_commands.add_parser("heartbeat")
    heartbeat.add_argument("--repo-agent-id", required=True)
    heartbeat.add_argument("--repo-lease-id")
    heartbeat.add_argument("--repo-snapshot")
    claim = scheduler_commands.add_parser("claim")
    claim.add_argument("--repo-agent-id", required=True)
    claim.add_argument("--repo-task-id")
    progress = scheduler_commands.add_parser("progress")
    progress.add_argument("--repo-agent-id", required=True)
    progress.add_argument("--repo-lease-id", required=True)
    progress.add_argument("--repo-snapshot")
    progress.add_argument("--repo-phase")
    progress.add_argument("--repo-next-action")
    progress.add_argument("--repo-commit")
    progress.add_argument("--repo-evidence-digest")
    acceptance = progress.add_mutually_exclusive_group()
    acceptance.add_argument("--repo-acceptance-passed", dest="repo_acceptance_passed", action="store_true")
    acceptance.add_argument("--repo-acceptance-failed", dest="repo_acceptance_passed", action="store_false")
    progress.set_defaults(repo_acceptance_passed=None)
    progress.add_argument("--repo-evidence-completeness", type=int, default=0)
    progress.add_argument("--repo-blocking-findings", type=int, default=0)
    handoff = scheduler_commands.add_parser("handoff")
    handoff.add_argument("--repo-agent-id", required=True)
    handoff.add_argument("--repo-lease-id", required=True)
    handoff.add_argument("--repo-reason", required=True)
    release = scheduler_commands.add_parser("release")
    release.add_argument("--repo-agent-id", required=True)
    release.add_argument("--repo-lease-id", required=True)
    release.add_argument("--repo-outcome", choices=["completed", "abandoned", "handoff", "failed", "interrupted"], default="completed")
    scheduler_commands.add_parser("inspect")
    propose = scheduler_commands.add_parser("propose")
    propose.add_argument("--repo-parent-task-id", required=True)
    propose.add_argument("--repo-candidate-group-id")
    propose.add_argument("--repo-task-id")
    propose.add_argument("--repo-title", required=True)
    propose.add_argument("--repo-description", required=True)
    propose.add_argument("--repo-depends-on", action="append", default=[])
    propose.add_argument("--repo-priority", type=int, default=0)
    propose.add_argument("--repo-required-capability", action="append", default=[])
    propose.add_argument("--repo-acceptance", action="append", default=[])
    propose.add_argument("--repo-scope", action="append", default=[])
    propose.add_argument("--repo-owner", default="project")
    propose.add_argument("--repo-risk", choices=["maintenance", "component", "cross-component", "performance", "release"], default="component")
    propose.add_argument("--repo-shell-profile")
    propose.add_argument("--repo-agent-id")
    accept = scheduler_commands.add_parser("accept")
    accept.add_argument("--repo-candidate-group-id", required=True)
    accept.add_argument("--repo-winner-task-id")
    settle_scheduler = scheduler_commands.add_parser("settle")
    settle_scheduler.add_argument("--repo-candidate-group-id", required=True)
    settle_scheduler.add_argument("--repo-winner-task-id")
    settle_scheduler.add_argument("--repo-check", action="append", default=[])
    scheduler_commands.add_parser("reconcile")
    cleanup = scheduler_commands.add_parser("cleanup")
    cleanup.add_argument("--repo-attempt-id", required=True)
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
        "run": lambda: _cmd_run(root, args),
        "handoff": lambda: _cmd_handoff(root, args),
        "settle": lambda: _cmd_settle(root, args),
        "replan": lambda: _cmd_replan(root, args),
        "start": lambda: _cmd_start(root, args),
        "next": lambda: _cmd_next(root),
        "check": lambda: _cmd_check(root),
        "challenge": lambda: _cmd_challenge(root, args),
        "deliver": lambda: _cmd_deliver(root),
        "repair": lambda: _cmd_repair(root, args),
        "recover": lambda: _cmd_recover(root, args),
        "scheduler": lambda: _cmd_scheduler(root, args),
        "plan": lambda: {
            "inspect": lambda: _cmd_plan_inspect(root),
            "add": lambda: _cmd_plan_add(root, args),
            "update": lambda: _cmd_plan_update(root, args),
            "remove": lambda: _cmd_plan_remove(root, args),
        }[args.plan_command](),
    }
    mutating = args.command in {"start", "next", "check", "challenge", "deliver", "repair", "recover", "run", "handoff", "settle", "replan"} or (
        args.command == "plan" and args.plan_command != "inspect"
    ) or (args.command == "scheduler" and args.scheduler_command != "inspect")
    try:
        scheduler_context = (_paths(root)["directory"] / "repo-scheduler.json").exists()
        scheduler_lock = repo_scheduler_lock(repo_scheduler_database_path(root).with_suffix(".lock")) if mutating and args.command not in {"scheduler", "run", "handoff", "settle", "replan"} and not scheduler_context else nullcontext()
        with scheduler_lock:
            with repo_task_lock(root) if mutating and args.command != "scheduler" else nullcontext():
                document = commands[args.command]()
    except (RepoHarnessError, RepoPlanError, RepoSchedulerError, RepoGitGuardError, RepoLockError, OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"repo_status": "blocked", "repo_next_action": "resolve-blockers", "repo_blockers": [str(error)], "repo_findings": []}, args.json_mode)
        return 2
    _persist_run_snapshot(root)
    _emit(document, args.json_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(repo_main())

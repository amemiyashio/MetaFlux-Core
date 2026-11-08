#!/usr/bin/env python3
"""Single command entrypoint for the MetaFlux project harness."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__ in {None, ""}:
    _repository = Path(__file__).resolve().parents[2]
    if str(_repository) not in sys.path:
        sys.path.insert(0, str(_repository))

from agent.repo_engine.repo_admission import RepoAdmissionError, inspect_repo_admission, require_repo_admission, review_repo_self_check
from agent.repo_engine.repo_access import repo_access_path
from agent.repo_engine.repo_context import RepoCheckSpec, RepoContextError, resolve_repo_task_checks
from agent.repo_engine.repo_locks import RepoLockError, repo_task_lock
from agent.repo_engine.repo_environment import RepoEnvironmentError
from agent.repo_engine.repo_write_boundary import repo_prepare_execution, repo_writable_path
from agent.repo_engine.repo_scheduler import RepoScheduler, RepoSchedulerError
from agent.repo_engine.repo_decompose import RepoPlanPatch
from agent.repo_engine.repo_scheduler_plan import repo_scheduler_decompose
from agent.repo_engine.repo_scheduler_support import repo_task_contract_digest
from agent.repo_engine.repo_executor import execute_repo_attempt
from agent.repo_engine.repo_diagnostics import repo_findings_from_dicts
from agent.repo_engine.repo_evidence import repo_evidence_from_dict
from agent.repo_engine.repo_integrator import RepoIntegrator
from agent.repo_engine.repo_project_view import load_repo_goal_objective, repo_accepted_root_tasks
from agent.repo_engine.repo_plan import (
    RepoPlanError,
    load_repo_plan,
    repo_plan_view,
)

class RepoHarnessError(RuntimeError):
    """Expected command failure with a concise user-facing message."""


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return default


def _root(args: argparse.Namespace) -> Path:
    return repo_writable_path(args.root) if args.root else Path(__file__).resolve().parents[2]


def _finding_groups(findings: list[dict], results: list[dict]) -> list[dict]:
    """Project diagnostics by check without replacing their canonical records."""
    statuses = {item["repo_id"]: item["repo_status"] for item in results}
    groups = {item["repo_id"]: {"repo_check_id": item["repo_id"],
              "repo_status": item["repo_status"], "repo_findings": []}
              for item in results if item["repo_status"] != "passed"
              and not (item["repo_status"] == "skipped" and item.get("repo_optional"))}
    for finding in findings:
        check_ids = {match.group(1) for ref in finding.get("repo_evidence", [])
                     if (match := re.fullmatch(r"repo_evidence\.(?:repo_results|repo_measurements)\[([^\]]+)\]", ref))
                     and match.group(1) in statuses}
        for check_id in sorted(check_ids) if check_ids else [None]:
            group = groups.setdefault(check_id, {"repo_check_id": check_id, "repo_status": statuses.get(check_id), "repo_findings": []})
            group["repo_findings"].append(finding)
    return list(groups.values())


def _checked_diagnostics(root: Path, attempt: dict) -> dict:
    summary = {"repo_attempt_id": attempt["repo_attempt_id"],
               "repo_blocking_diagnostic_count": attempt.get("repo_blocking_findings", 0),
               "repo_failed_check_count": None, "repo_finding_groups": [], "repo_findings": [],
               "repo_details_available": False, "repo_findings_available": False}
    path = (Path(attempt["repo_workspace_path"]) / "agent/agent_tmp/harness/repo-evidence.json").resolve()
    if not path.is_relative_to(root.resolve()):
        summary["repo_evidence_path"] = "invalid repository worktree; inspect scheduler diagnostics"
        return summary
    summary["repo_evidence_path"] = str(path.relative_to(root.resolve()))
    try:
        evidence = repo_evidence_from_dict(_read_json(path))
        if evidence.repo_digest != attempt["repo_evidence_digest"]:
            return summary
    except (ValueError, TypeError):
        return summary
    findings_path = path.with_name("repo-findings.json").resolve()
    findings = _read_json(findings_path) if findings_path.is_relative_to(root.resolve()) else None
    valid_findings = True
    try:
        if not isinstance(findings, list):
            raise ValueError("findings must be an array")
        repo_findings_from_dicts(findings)
    except (TypeError, ValueError):
        findings = []
        valid_findings = False
    blocking = sum(item.get("repo_status") == "open" and item.get("repo_severity") in {"blocking", "fatal"} for item in findings)
    # Reused worktrees may already contain a later claim's findings file.
    if not valid_findings or blocking != summary["repo_blocking_diagnostic_count"]:
        findings = []
    else:
        summary["repo_findings_available"] = True
    results = [item.to_dict() for item in evidence.repo_results]
    summary.update(repo_details_available=True, repo_findings=findings,
                   repo_failed_check_count=sum(item["repo_status"] != "passed" and not (item["repo_status"] == "skipped" and item.get("repo_optional")) for item in results),
                   repo_finding_groups=_finding_groups(findings, results))
    return summary


def _print_finding_groups(groups: list[dict]) -> None:
    for group in groups:
        print(f"check: {group['repo_check_id'] or 'unassociated diagnostics'} ({len(group['repo_findings'])} diagnostics)")
        for finding in group["repo_findings"]:
            print(f"  {finding.get('repo_severity', 'unknown')} {finding.get('repo_id', '')}: {finding.get('repo_claim', '')}")



def _emit(document: dict[str, Any], json_mode: bool) -> None:
    findings = document.get("repo_findings", document.get("repo_challenge", {}).get("repo_findings", []))
    if findings:
        results = document.get("repo_execution", {}).get("repo_evidence", {}).get("repo_results", [])
        document = {**document, "repo_finding_groups": _finding_groups(findings, results)}
    if json_mode:
        print(json.dumps(document, indent=2, sort_keys=True))
        return
    print(f"repo_status: {document.get('repo_status', 'unknown')}")
    if document.get("repo_next_action"):
        print(f"next: {document['repo_next_action']}")
    if document.get("repo_next_action_args"):
        print("command: " + shlex.join(document["repo_next_action_args"]))
    if document.get("repo_message"):
        print(document["repo_message"])
    for item in document.get("repo_blockers", []):
        print(f"blocker: {item}")
    _print_finding_groups(document.get("repo_finding_groups", []))
    view = document.get("repo_project_view", {})
    for retained in view.get("repo_retained_roots", []):
        print(f"retained: {retained['repo_id']} ({retained['repo_status']})")
    for summary in view.get("repo_failure_summary", []):
        print(f"history: {summary['repo_task_id']}: {summary['repo_verified_failed_executions']} verified failed executions; "
              f"{summary['repo_infrastructure_interruptions']} infrastructure interruptions; "
              f"{summary['repo_blocking_diagnostic_count']} blocking diagnostics")
        _print_finding_groups(summary["repo_finding_groups"])
    for task_id in view.get("repo_claimable_tasks", []):
        print(f"claimable: {task_id}")
    for task in view.get("repo_waiting_tasks", []):
        print(f"waiting: {task['repo_id']} -> {', '.join(task['repo_waiting_on'])}")



def _cmd_inspect(root: Path, *, detail: bool = False) -> dict[str, Any]:
    scheduler_view = RepoScheduler(root).inspect()
    plan_view = scheduler_view["repo_plan"]
    tasks = [task for task in plan_view["repo_tasks"] if not task.get("repo_retained")]
    retained_roots = [{"repo_id": task["repo_id"], "repo_status": task["repo_status"]}
                      for task in plan_view["repo_tasks"]
                      if task.get("repo_retained") and task.get("repo_parent_task_id") is None]
    roots = [task for task in tasks if not task.get("repo_parent_task_id")]
    delivered = repo_accepted_root_tasks(root, roots)
    blocked = [
        task["repo_id"] for task in tasks
        if task.get("repo_status") == "blocked"
        and (task.get("repo_task_kind") == "coordination" or not task.get("repo_candidate_group_id"))
    ]
    active = [task["repo_id"] for task in tasks if task.get("repo_status") in {"implementing", "checking"}]
    latest_attempts = {}
    latest_checked = {}
    for attempt in scheduler_view["repo_attempts"]:
        task_id = attempt["repo_task_id"]
        latest_attempts.setdefault(task_id, attempt)
        if attempt.get("repo_evidence_digest") and attempt.get("repo_status") in {"failed", "completed"}:
            latest_checked.setdefault((task_id, attempt.get("repo_contract_digest")), attempt)
    blockers = []
    failure_summaries = []
    for task in tasks:
        digest = repo_task_contract_digest(root, task)
        attempt = latest_checked.get((task["repo_id"], digest))
        history = [item for item in scheduler_view["repo_attempts"]
                   if item["repo_task_id"] == task["repo_id"] and item.get("repo_contract_digest") == digest]
        interrupted = sum(item.get("repo_status") == "interrupted" or (
            item.get("repo_status") == "failed" and not item.get("repo_evidence_digest")
            and bool(item.get("repo_interruption_reason"))) for item in history)
        if task.get("repo_candidate_group_id") or task.get("repo_status") == "delivered":
            continue
        if not attempt:
            if interrupted:
                failure_summaries.append({"repo_task_id": task["repo_id"], "repo_attempt_id": None,
                    "repo_verified_failed_executions": 0, "repo_infrastructure_interruptions": interrupted,
                    "repo_blocking_diagnostic_count": 0, "repo_failed_check_count": None,
                    "repo_findings": [], "repo_finding_groups": [], "repo_details_available": False,
                    "repo_findings_available": False})
                blockers.append(f"{task['repo_id']}: {history[0].get('repo_interruption_reason') or 'infrastructure interruption'}; "
                                f"0 verified failed executions; {interrupted} infrastructure interruptions; 0 blocking diagnostics")
            continue
        if attempt.get("repo_acceptance_passed"):
            continue
        summary = {"repo_task_id": task["repo_id"], **_checked_diagnostics(root, attempt),
                   "repo_verified_failed_executions": sum(item.get("repo_status") == "failed" and bool(item.get("repo_evidence_digest")) for item in history),
                   "repo_infrastructure_interruptions": interrupted}
        failure_summaries.append(summary)
        checks = summary["repo_failed_check_count"]
        check_text = f"{checks} failed checks" if checks is not None else "check details unavailable"
        blockers.append(f"{task['repo_id']}: acceptance failed: {check_text}; "
                        f"{summary['repo_blocking_diagnostic_count']} blocking diagnostics; "
                        f"{summary['repo_verified_failed_executions']} verified failed executions; "
                        f"{interrupted} infrastructure interruptions; evidence: {summary['repo_evidence_path']}")
    ready = list(plan_view.get("repo_ready_tasks", []))
    decomposition_required = list(plan_view.get("repo_decomposition_required", []))
    integration_ready = any(task.get("repo_status") == "checking" and task.get("repo_task_kind") == "coordination" for task in tasks)
    awaiting_delivery = any(task.get("repo_status") == "delivered" and task["repo_id"] not in delivered for task in roots)
    if decomposition_required:
        next_action = "replan"
    elif ready:
        next_action = "run"
    elif integration_ready:
        next_action = "settle"
    elif awaiting_delivery:
        next_action = "deliver"
    elif blocked:
        next_action = "inspect"
    elif active:
        next_action = "inspect"
    else:
        next_action = "inspect"
    objective = load_repo_goal_objective(root)
    conditions = [{"repo_task_id": task["repo_id"], "repo_condition": condition, "repo_status": "passed" if task["repo_id"] in delivered else "pending"} for task in roots for condition in task.get("repo_acceptance", [])]
    result = {
        "repo_status": "blocked" if blocked else ("delivered" if roots and len(delivered) == len(roots) else "ready"),
        "repo_next_action": next_action,
        "repo_objective": objective,
        "repo_blockers": blockers,
        "repo_project_view": {
            "repo_goal": objective,
            "repo_active_root_task_id": plan_view.get("repo_active_root_task_id"),
            "repo_retained_roots": retained_roots,
            "repo_acceptance_progress": {"repo_required": len(conditions), "repo_passed": sum(item["repo_status"] == "passed" for item in conditions), "repo_conditions": conditions},
            "repo_delivered_blocks": delivered,
            "repo_active_product_tasks": active,
            "repo_blocked_product_tasks": blocked,
            "repo_claimable_tasks": ready,
            "repo_waiting_tasks": [{"repo_id": task["repo_id"], "repo_waiting_on": task["repo_waiting_on"]}
                                   for task in tasks if task.get("repo_waiting_on")],
            "repo_blockers": blockers,
            "repo_failure_summary": failure_summaries,
            "repo_next_project_action": next_action,
        },
        "repo_message": "Project view.",
    }
    admission = inspect_repo_admission(root)
    result["repo_admission"] = admission
    if admission["repo_gate_status"] != "approved":
        result["repo_next_action"] = admission["repo_next_action"]
        result["repo_project_view"]["repo_next_project_action"] = admission["repo_next_action"]
    if detail:
        result["repo_plan"] = plan_view
        result["repo_scheduler"] = scheduler_view
    action_args = [result["repo_next_action"]]
    if next_action == "run" and ready:
        action_args += ["--repo-task-id", ready[0]]
        selected = next(task for task in tasks if task["repo_id"] == ready[0])
        for capability in selected.get("repo_required_capabilities", []):
            action_args += ["--repo-capability", capability]
        prior = latest_attempts.get(ready[0])
        if prior and prior.get("repo_status") in {"failed", "interrupted"} and not prior.get("repo_baseline_inputs"):
            action_args += ["--repo-refresh-baseline"]
    elif next_action == "replan":
        action_args += ["--repo-parent-task-id", decomposition_required[0]]
        result["repo_message"] = "Decomposition requires --repo-patch or --repo-decompose-command."
    elif next_action == "settle":
        parent = next(task for task in tasks if task["repo_task_kind"] == "coordination" and task["repo_status"] == "checking")
        action_args += ["--repo-parent-task-id", parent["repo_id"]]
    elif next_action == "deliver":
        parent = next(task for task in roots if task["repo_status"] == "delivered" and task["repo_id"] not in delivered)
        action_args += ["--repo-parent-task-id", parent["repo_id"]]
    elif next_action == "inspect" and (blocked or active):
        action_args += ["--detail"]
    if admission["repo_gate_status"] != "approved":
        action_args = [admission["repo_next_action"]]
        if admission["repo_next_action"] == "review":
            action_args += ["--repo-report", admission["repo_report_path"]]
    result["repo_next_action_args"] = action_args
    result["repo_project_view"]["repo_next_action_args"] = action_args
    result["repo_project_view"]["repo_leaf_tasks"] = [
        {"repo_task_id": task["repo_id"], "repo_status": task["repo_status"],
         "repo_validation_revision": task.get("repo_validation_revision"),
         "repo_commit": latest_attempts.get(task["repo_id"], {}).get("repo_commit")}
        for task in tasks if task["repo_task_kind"] == "execution"
    ]
    return result



def _cmd_run(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    scheduler = RepoScheduler(root)
    agent_id = args.repo_agent_id or f"local-{os.getpid()}"
    adapter = args.repo_adapter or "generic"
    session = args.repo_session_id or agent_id
    if args.repo_lease_id:
        if args.repo_refresh_baseline:
            raise RepoHarnessError("handoff the active lease before requesting a baseline refresh")
        claim = scheduler.resume(repo_agent_id=agent_id, repo_lease_id=args.repo_lease_id)
    else:
        scheduler.register(repo_agent_id=agent_id, repo_adapter=adapter, repo_session_id=session, repo_capabilities=args.repo_capability)
        claim = scheduler.claim(repo_agent_id=agent_id, repo_task_id=args.repo_task_id, repo_refresh_baseline=args.repo_refresh_baseline)
    if claim.get("repo_status") == "blocked":
        return {"repo_status": "blocked", "repo_project_action": "run", "repo_scheduler": claim, "repo_blockers": [claim.get("repo_blocker", "failed-execution budget reached")]}
    result: dict[str, Any] = {"repo_status": "implementing", "repo_project_action": "run", "repo_scheduler": claim}
    if not args.repo_execute:
        return result

    def release_invalid_execution(reason: str) -> None:
        # Validation happens after claim because capability matching may select a
        # different ready leaf. Never leave a lease active when execution cannot
        # start; preserve the worktree for the next run or handoff.
        try:
            scheduler.handoff(
                repo_agent_id=agent_id,
                repo_lease_id=claim["repo_lease_id"],
                repo_reason=reason,
            )
        except Exception:
            pass

    try:
        task = dict(claim.get("repo_task", {}))
        if args.repo_check:
            task["repo_checks"] = [_parse_check(item) for item in args.repo_check]
        checks = resolve_repo_task_checks(task)
    except RepoContextError as error:
        release_invalid_execution(f"invalid-checks: {error}")
        raise RepoHarnessError(f"invalid task repo_checks: {error}") from error
    if not checks:
        release_invalid_execution("missing-checks")
        raise RepoHarnessError("run --repo-execute requires executable acceptance checks")
    try:
        attempt = execute_repo_attempt(scheduler, claim, repo_agent_id=agent_id, checks=checks)
    except Exception as error:
        # A runner failure must not strand the lease in implementing. Preserve
        # the worktree and make the attempt available for handoff/retry.
        try:
            scheduler.handoff(
                repo_agent_id=agent_id,
                repo_lease_id=claim["repo_lease_id"],
                repo_reason=f"execution-error: {error}",
            )
        except Exception:
            pass
        raise
    result.update({
        "repo_status": attempt.repo_status,
        **attempt.to_dict(),
    })
    result["repo_scheduler"] = {
        **claim,
        "repo_status": attempt.repo_status,
        "repo_task": {
            **claim.get("repo_task", {}),
            "repo_status": attempt.repo_status,
        },
    }
    return result


def _parse_check(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, str):
        raise RepoHarnessError("repo check must be a JSON object or ID:command string")
    text = value.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise RepoHarnessError("repo check JSON must be an object")
        return parsed
    if text.startswith("check:"):
        namespace, separator, remainder = text.partition(":")
        scoped_id, scoped_separator, command = remainder.partition(":")
        check_id = f"{namespace}:{scoped_id}" if scoped_separator else ""
        separator = scoped_separator
    else:
        check_id, separator, command = text.partition(":")
    if not separator or not check_id.strip() or not command.strip():
        raise RepoHarnessError("repo check must use ID:command or a JSON object")
    argv = tuple(shlex.split(command))
    if not argv:
        raise RepoHarnessError("repo check command must not be empty")
    return {"repo_id": check_id.strip(), "repo_argv": list(argv)}


def _cmd_handoff(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    result = RepoScheduler(root).handoff(repo_agent_id=args.repo_agent_id, repo_lease_id=args.repo_lease_id, repo_reason=args.repo_reason)
    return {"repo_status": result.get("repo_status", "ready"), "repo_project_action": "handoff", "repo_scheduler": result}


def _cmd_settle(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    checks = [tuple(shlex.split(value)) for value in args.repo_check]
    scheduler = RepoScheduler(root)
    integrator = RepoIntegrator(scheduler)
    if args.repo_parent_task_id:
        result = integrator.integrate_parent(repo_parent_task_id=args.repo_parent_task_id, repo_checks=checks)
    else:
        if not args.repo_candidate_group_id:
            raise RepoHarnessError("settle requires a candidate group or parent task")
        result = integrator.settle(repo_candidate_group_id=args.repo_candidate_group_id, repo_winner_task_id=args.repo_winner_task_id, repo_checks=checks)
    return {"repo_status": result.get("repo_status", "checking"), "repo_project_action": "settle", "repo_scheduler": result}


def _cmd_replan(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.repo_decompose_command:
        if not args.repo_parent_task_id:
            raise RepoHarnessError("planner replan requires --repo-parent-task-id")
        goal = _read_json(root / "agent" / "repo-goal.json", {})
        try:
            command = tuple(shlex.split(args.repo_decompose_command))
        except ValueError as error:
            raise RepoHarnessError(f"invalid planner command: {error}") from error
        result = repo_scheduler_decompose(
            RepoScheduler(root),
            repo_parent_task_id=args.repo_parent_task_id,
            repo_command=command,
            repo_goal=goal if isinstance(goal, Mapping) else {},
        )
        return {"repo_project_action": "replan", **result}
    else:
        raw = (json.loads(args.repo_patch) if args.repo_patch.lstrip().startswith("{")
               else _read_json(repo_access_path(root / args.repo_patch), None))
        if not isinstance(raw, Mapping):
            raise RepoHarnessError("repo patch must be a JSON object")
        patch = RepoPlanPatch.from_dict(raw)
    result = RepoScheduler(root).replan(patch)
    return {"repo_status": result.get("repo_status", "ready"), "repo_project_action": "replan", **result}



def _cmd_deliver(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    parent_id = args.repo_parent_task_id
    if not parent_id:
        plan = repo_plan_view(load_repo_plan(root))
        roots = [task for task in plan["repo_tasks"] if task.get("repo_task_kind") == "coordination"
                 and task.get("repo_parent_task_id") is None and not task.get("repo_retained")]
        if len(roots) != 1:
            raise RepoHarnessError("deliver requires --repo-parent-task-id when the plan has multiple root tasks")
        parent_id = roots[0]["repo_id"]
    result = RepoIntegrator(RepoScheduler(root)).deliver_parent(
        repo_parent_task_id=parent_id,
        repo_publication=args.repo_publication,
        repo_publish_transport=args.publish_transport,
    )
    return {"repo_status": result["repo_status"], "repo_project_action": "deliver", **result}


def _cmd_self_check(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    from agent.repo_engine.repo_conformance import run_repo_conformance
    return {"repo_project_action": "self-check", **run_repo_conformance(root, full=args.full)}


def _cmd_review(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    gate = review_repo_self_check(root, repo_report_path=Path(args.repo_report),
                                  repo_decision=args.repo_decision, repo_reviewer=args.repo_reviewer,
                                  repo_paths=tuple(args.repo_path), repo_access=args.repo_access,
                                  repo_reason=args.repo_reason, repo_revoke_paths=tuple(args.repo_revoke_path))
    return {"repo_status": "ready" if gate["repo_gate_status"] == "approved" else "blocked",
            "repo_project_action": "review", "repo_admission": gate}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentctl", description="MetaFlux project harness")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    parser.add_argument("--json", action="store_true", dest="json_mode", help="emit machine-readable JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)
    self_check = subparsers.add_parser("self-check", help="rehearse the harness and stop for human review")
    mode = self_check.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="run the lifecycle rehearsal and Python tests (default)")
    mode.add_argument("--full", action="store_true", help="also run architecture CTest")
    review = subparsers.add_parser("review", help="record an explicit human decision for the current self-check")
    review.add_argument("--repo-report", required=True, help="exact current self-check report path")
    review.add_argument("--repo-decision", required=True, choices=("approve", "reject"))
    review.add_argument("--repo-reviewer", required=True, help="identity of the human making the decision")
    review.add_argument("--repo-path", action="append", default=[], help="explicitly approved external directory")
    review.add_argument("--repo-access", choices=("read", "write"), default="read")
    review.add_argument("--repo-reason", default="", help="purpose of the human directory decision")
    review.add_argument("--repo-revoke-path", action="append", default=[])
    inspect = subparsers.add_parser("inspect", help="show the project summary and next action")
    inspect.add_argument("--detail", action="store_true", help="include scheduler and execution diagnostics")
    run = subparsers.add_parser("run", help="claim and prepare the next executable project task")
    run.add_argument("--repo-agent-id")
    run.add_argument("--repo-adapter", choices=("generic", "codex", "claude", "zcode", "deepseek-harness"))
    run.add_argument("--repo-session-id")
    run.add_argument("--repo-task-id")
    run.add_argument("--repo-lease-id", help="resume an existing claim for this agent")
    run.add_argument("--repo-refresh-baseline", action="store_true", help="explicitly rebuild a handed-off task baseline from current main and verified dependencies")
    run.add_argument("--repo-capability", action="append", default=[])
    run.add_argument("--repo-execute", action="store_true", help="execute the task's Nix-bound repo_checks after claiming it")
    run.add_argument("--repo-check", action="append", default=[], help="override task checks with ID:command or JSON check object")
    handoff_project = subparsers.add_parser("handoff", help="handoff the active project attempt")
    handoff_project.add_argument("--repo-agent-id", required=True)
    handoff_project.add_argument("--repo-lease-id", required=True)
    handoff_project.add_argument("--repo-reason", required=True)
    settle_project = subparsers.add_parser("settle", help="integrate and verify a candidate group")
    settle_project.add_argument("--repo-candidate-group-id")
    settle_project.add_argument("--repo-parent-task-id")
    settle_project.add_argument("--repo-winner-task-id")
    settle_project.add_argument("--repo-check", action="append", default=[])
    replan = subparsers.add_parser("replan", help="apply a validated recursive plan patch or planner output")
    replan_mode = replan.add_mutually_exclusive_group(required=True)
    replan_mode.add_argument("--repo-patch", help="JSON patch or path to a JSON patch")
    replan_mode.add_argument("--repo-decompose-command", help="Nix command that reads the plan JSON on stdin and emits a patch")
    replan.add_argument("--repo-parent-task-id", help="coordination parent for --repo-decompose-command")
    deliver = subparsers.add_parser("deliver", help="publish the settled project integration")
    deliver.add_argument("--repo-parent-task-id")
    deliver.add_argument("--repo-publication", choices=["local", "commit", "publish"], default="local")
    deliver.add_argument("--publish-transport", help="JSON transport config path used by repo_publication=publish")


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
    commands = {
        "self-check": lambda: _cmd_self_check(root, args),
        "review": lambda: _cmd_review(root, args),
        "inspect": lambda: _cmd_inspect(root, detail=args.detail),
        "run": lambda: _cmd_run(root, args),
        "handoff": lambda: _cmd_handoff(root, args),
        "settle": lambda: _cmd_settle(root, args),
        "replan": lambda: _cmd_replan(root, args),
        "deliver": lambda: _cmd_deliver(root, args),
    }
    mutating = args.command != "inspect"
    try:
        root = _root(args)
        if args.command in {"run", "settle", "replan", "deliver"}:
            require_repo_admission(root)
        with repo_task_lock(root) if mutating and args.command == "deliver" else nullcontext():
            document = commands[args.command]()
            if mutating and args.command != "self-check":
                view = _cmd_inspect(root)
                document["repo_next_action"] = view["repo_next_action"]
                document["repo_next_action_args"] = view["repo_next_action_args"]
                document["repo_project_view"] = view["repo_project_view"]
    except RepoAdmissionError as error:
        gate = inspect_repo_admission(root)
        _emit({"repo_status": "blocked", "repo_next_action": gate["repo_next_action"],
               "repo_admission": gate, "repo_blockers": [str(error)], "repo_findings": []}, args.json_mode)
        return 2
    except (RepoHarnessError, RepoPlanError, RepoSchedulerError, RepoEnvironmentError, RepoLockError, OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"repo_status": "blocked", "repo_next_action": "self-check" if args.command == "self-check" else "inspect", "repo_blockers": [str(error)], "repo_findings": []}, args.json_mode)
        return 2
    _emit(document, args.json_mode)
    return 2 if args.command == "self-check" and document["repo_status"] != "passed" else 0


if __name__ == "__main__":
    repo_prepare_execution()
    raise SystemExit(repo_main())

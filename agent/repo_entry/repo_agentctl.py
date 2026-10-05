#!/usr/bin/env python3
"""Single command entrypoint for the MetaFlux project harness."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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

from agent.repo_engine.repo_context import RepoCheckSpec, RepoContextError
from agent.repo_engine.repo_locks import RepoLockError, repo_task_lock
from agent.repo_engine.repo_environment import RepoEnvironmentError
from agent.repo_engine.repo_scheduler import RepoScheduler, RepoSchedulerError
from agent.repo_engine.repo_decompose import RepoPlanPatch, run_repo_decomposer
from agent.repo_engine.repo_executor import execute_repo_attempt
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
    return Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]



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



def _cmd_inspect(root: Path, *, detail: bool = False) -> dict[str, Any]:
    scheduler_view = RepoScheduler(root).inspect()
    plan_view = scheduler_view["repo_plan"]
    tasks = plan_view["repo_tasks"]
    roots = [task for task in tasks if not task.get("repo_parent_task_id")]
    delivered = repo_accepted_root_tasks(root, roots)
    blocked = [
        task["repo_id"] for task in tasks
        if task.get("repo_status") == "blocked"
        and (task.get("repo_task_kind") == "coordination" or not task.get("repo_candidate_group_id"))
    ]
    active = [task["repo_id"] for task in tasks if task.get("repo_status") in {"implementing", "checking"}]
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
        next_action = "handoff"
    elif active:
        next_action = "run"
    else:
        next_action = "inspect"
    objective = load_repo_goal_objective(root)
    conditions = [{"repo_task_id": task["repo_id"], "repo_condition": condition, "repo_status": "passed" if task["repo_id"] in delivered else "pending"} for task in roots for condition in task.get("repo_acceptance", [])]
    result = {
        "repo_status": "blocked" if blocked else ("delivered" if roots and len(delivered) == len(roots) else "ready"),
        "repo_next_action": next_action,
        "repo_objective": objective,
        "repo_project_view": {
            "repo_goal": objective,
            "repo_acceptance_progress": {"repo_required": len(conditions), "repo_passed": sum(item["repo_status"] == "passed" for item in conditions), "repo_conditions": conditions},
            "repo_delivered_blocks": delivered,
            "repo_active_product_tasks": active,
            "repo_blocked_product_tasks": blocked,
            "repo_next_project_action": next_action,
        },
        "repo_plan": plan_view,
        "repo_message": "Project view.",
    }
    if detail:
        result["repo_scheduler"] = scheduler_view
    return result



def _cmd_run(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    scheduler = RepoScheduler(root)
    agent_id = args.repo_agent_id or f"local-{os.getpid()}"
    adapter = args.repo_adapter or "generic"
    session = args.repo_session_id or agent_id
    if args.repo_lease_id:
        claim = scheduler.resume(repo_agent_id=agent_id, repo_lease_id=args.repo_lease_id)
    else:
        scheduler.register(repo_agent_id=agent_id, repo_adapter=adapter, repo_session_id=session, repo_capabilities=args.repo_capability)
        claim = scheduler.claim(repo_agent_id=agent_id, repo_task_id=args.repo_task_id)
    result: dict[str, Any] = {"repo_status": "implementing", "repo_next_action": "run", "repo_project_action": "run", "repo_scheduler": claim}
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

    raw_checks = args.repo_check or claim.get("repo_task", {}).get("repo_checks", [])
    try:
        checks = tuple(
            item if isinstance(item, RepoCheckSpec) else RepoCheckSpec.from_dict(_parse_check(item), index)
            for index, item in enumerate(raw_checks)
        )
    except RepoContextError as error:
        release_invalid_execution(f"invalid-checks: {error}")
        raise RepoHarnessError(f"invalid task repo_checks: {error}") from error
    if not checks:
        release_invalid_execution("missing-checks")
        raise RepoHarnessError("run --repo-execute requires task repo_checks or --repo-check")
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
        "repo_next_action": "settle" if attempt.repo_status == "delivered" else "run",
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
    return {"repo_status": result.get("repo_status", "ready"), "repo_next_action": "run" if result.get("repo_status") == "ready" else "handoff", "repo_project_action": "handoff", "repo_scheduler": result}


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
    return {"repo_status": result.get("repo_status", "checking"), "repo_next_action": "deliver" if result.get("repo_status") == "delivered" else "handoff", "repo_project_action": "settle", "repo_scheduler": result}


def _cmd_replan(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.repo_decompose_command:
        if not args.repo_parent_task_id:
            raise RepoHarnessError("planner replan requires --repo-parent-task-id")
        plan = load_repo_plan(root)
        goal = _read_json(root / "agent" / "repo-goal.json", {})
        try:
            command = tuple(shlex.split(args.repo_decompose_command))
        except ValueError as error:
            raise RepoHarnessError(f"invalid planner command: {error}") from error
        patch = run_repo_decomposer(
            root,
            plan,
            repo_parent_task_id=args.repo_parent_task_id,
            repo_command=command,
            repo_goal=goal if isinstance(goal, Mapping) else {},
        )
    else:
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



def _cmd_deliver(root: Path, args: argparse.Namespace) -> dict[str, Any]:
    parent_id = args.repo_parent_task_id
    if not parent_id:
        plan = repo_plan_view(load_repo_plan(root))
        roots = [task for task in plan["repo_tasks"] if task.get("repo_task_kind") == "coordination" and task.get("repo_parent_task_id") is None]
        if len(roots) != 1:
            raise RepoHarnessError("deliver requires --repo-parent-task-id when the plan has multiple root tasks")
        parent_id = roots[0]["repo_id"]
    result = RepoIntegrator(RepoScheduler(root)).deliver_parent(
        repo_parent_task_id=parent_id,
        repo_publication=args.repo_publication,
        repo_publish_transport=args.publish_transport,
    )
    return {"repo_status": result["repo_status"], "repo_next_action": "inspect", "repo_project_action": "deliver", **result}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentctl", description="MetaFlux project harness")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    parser.add_argument("--json", action="store_true", dest="json_mode", help="emit machine-readable JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect", help="show the project summary and next action")
    inspect.add_argument("--detail", action="store_true", help="include scheduler and execution diagnostics")
    run = subparsers.add_parser("run", help="claim and prepare the next executable project task")
    run.add_argument("--repo-agent-id")
    run.add_argument("--repo-adapter", choices=("generic", "codex", "claude", "zcode", "deepseek-harness"))
    run.add_argument("--repo-session-id")
    run.add_argument("--repo-task-id")
    run.add_argument("--repo-lease-id", help="resume an existing claim for this agent")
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
    root = _root(args)
    commands = {
        "inspect": lambda: _cmd_inspect(root, detail=args.detail),
        "run": lambda: _cmd_run(root, args),
        "handoff": lambda: _cmd_handoff(root, args),
        "settle": lambda: _cmd_settle(root, args),
        "replan": lambda: _cmd_replan(root, args),
        "deliver": lambda: _cmd_deliver(root, args),
    }
    mutating = args.command != "inspect"
    try:
        with repo_task_lock(root) if mutating and args.command == "deliver" else nullcontext():
            document = commands[args.command]()
    except (RepoHarnessError, RepoPlanError, RepoSchedulerError, RepoEnvironmentError, RepoLockError, OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"repo_status": "blocked", "repo_next_action": "handoff", "repo_blockers": [str(error)], "repo_findings": []}, args.json_mode)
        return 2
    _emit(document, args.json_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(repo_main())

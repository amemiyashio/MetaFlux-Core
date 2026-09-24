#!/usr/bin/env python3
"""Validate the current MetaFlux workflow and its next bounded operation."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "agent/lib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "agent/skills/main/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "agent/skills/prepare/scripts"))
import workflow_state as ws
import rule_loading as rules
import verification
import stage_rules

try:
    from detect_agent_tool import detect_agent_tool
except Exception:
    detect_agent_tool = None
try:
    from check_git_topology import resolve_git_topology
except Exception:
    resolve_git_topology = None

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
from agent_diagnostics import emit_diagnostics, task_stop_error  # noqa: E402

WAITING_STAGE = "waiting-for-context"
PRECOMMIT_STAGES = {"preparation", "implementation", "review", "evaluation", "delivery"}

# The stage that owns the next transition, so a card derives its command from
# where the operation is rather than from which modules its action reads.
STAGE_TRANSITIONS = {"preparation": "prepared", "evaluation": "evaluate", "publication": "publish"}

# The actions a card may report as current for one stage: the stage's own action,
# plus the next documented move whose modules a parent loads first. Review rules
# are loaded while the state is still implementation, and one certificate slot
# then holds them, so reporting only the stage's action used to advise a reload
# that displaced the review certificate.
CARD_CANDIDATE_ACTIONS = {"implementation": ("implement", "review")}

NEXT = {"preparation": "identify the requested behavior, affected owners and supplied context; load rules and prepare",
        "implementation": "complete the requested behavior, then obtain parent review",
        "review": "parent reviews the behavior change, reachable boundaries and covering check plan",
        "evaluation": "execute the reviewed check plan once; retain its live tool session",
        "delivery": "stage the reviewed paths and create one guarded commit",
        "publication": "publish the exact commit through the governed transport",
        "handoff": "supply or reuse the exact next execution context",
        WAITING_STAGE: "wait for the application to supply or reuse the exact next execution context",
        "complete": "report the exact delivery"}


def compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def assignment_shape(assignment: Any) -> dict[str, Any]:
    """Validate the serialized application-owned coordinate without issuing one."""
    ws.require(isinstance(assignment, dict), "An exact application-supplied assignment is required")
    ws.require(set(assignment) == {"epoch", "batch", "lane", "iteration"},
               "Assignment must contain exactly Epoch, Batch, lane and Iteration")
    patterns = {"epoch": r"epoch-[0-9]{4}", "batch": r"batch-[0-9]{4}",
                "lane": r"lane-[a-z0-9]+(?:-[a-z0-9]+)*", "iteration": r"iteration-[0-9]{4}"}
    for key, pattern in patterns.items():
        ws.require(isinstance(assignment[key], str) and bool(re.fullmatch(pattern, assignment[key])),
                   "Assignment coordinates must use their canonical identifiers")
    return assignment


def exact_assignment(goal: dict[str, Any], assignment: Any) -> dict[str, Any]:
    """Validate the application-owned product tuple against the current Goal."""
    assignment = assignment_shape(assignment)
    lane_id = assignment["lane"]
    lanes = [x for x in goal["lanes"] if x.get("id") == lane_id]
    ws.require(len(lanes) == 1, "An exact application-supplied lane assignment is required")
    lane = lanes[0]
    expected = {"epoch": goal["epoch"], "batch": goal["batch"]["id"],
                "lane": lane["id"], "iteration": lane["iteration"]}
    ws.require(assignment == expected, "Assignment is stale or contains an unissued coordinate")
    # Work may proceed on any declared lane while dependencies are unfinished.
    # Dependency readiness is an acceptance concern; it must not block an
    # exploratory implementation or force unrelated work to close first.
    ws.require(lane["status"] in {"planned", "active", "in-progress"},
               "Assignment lane is not open for implementation")
    return expected


def dependency_ready_lanes(goal: dict[str, Any]) -> list[dict[str, str]]:
    """Name the lanes the application may assign; never select one for it.

    One owner for what "dependency ready" means: a planned lane whose declared
    dependencies are all integrated. Selecting among these stays the
    application's decision.
    """
    statuses = {lane["id"]: lane["status"] for lane in goal.get("lanes", [])}
    return [{"epoch": goal["epoch"], "batch": goal["batch"]["id"],
             "iteration": lane["iteration"], "lane": lane["id"]}
            for lane in goal.get("lanes", [])
            if lane.get("status") == "planned" and
            all(statuses.get(dep) == "integrated" for dep in lane.get("depends_on", []))]


def next_context(root: Path, state: dict[str, Any]) -> dict[str, Any]:
    """Describe constraints for the next context; never create that context."""
    request = state["request"]
    tip = state.get("commit")
    ws.require(isinstance(tip, str) and bool(tip), "A committed delivery is required before handoff")
    kind = request["kind"]
    if kind == "iteration":
        return {"kind": "batch", "base_revision": tip, "candidate_revision": tip,
                "assignment": request["assignment"], "owner": "application"}
    if kind == "batch":
        goal = ws.read_json(root / "agent/goal.json")
        ready = dependency_ready_lanes(goal)
        if ready:
            lane = next(x for x in goal["lanes"] if x["id"] == ready[0]["lane"])
            return {"kind": "iteration", "base_revision": tip, "assignment": ready[0],
                    "objective": lane["outcome"], "acceptance": lane["acceptance"],
                    "owner": "application"}
    if kind == "epoch":
        return {"kind": "application", "base_revision": state.get("remote_main_revision", tip),
                "owner": "application", "reason": "Read the published Goal before selecting product work"}
    return {"kind": "application", "base_revision": tip, "owner": "application",
            "reason": "Select the next bounded request in a supplied context"}


def build_handoff(root: Path, state: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    ws.require(isinstance(payload, dict) and set(payload) <= {"assignment_request"},
               "Handoff accepts only an optional structured assignment_request")
    supplied = payload.get("assignment_request")
    ws.require(supplied is None or isinstance(supplied, dict),
               "assignment_request must be an object describing application input")
    request = state["request"]
    return {"schema_version": 1, "status": WAITING_STAGE,
            "source": {"kind": request["kind"], "base_revision": request["base_revision"],
                       "tip_revision": state["commit"]},
            "required_context": next_context(root, state),
            "assignment_request": supplied}


def validate_handoff(root: Path, state: dict[str, Any]) -> dict[str, Any]:
    handoff = state.get("handoff")
    ws.require(isinstance(handoff, dict),
               "Waiting operation lacks its structured handoff; recover the exact delivery before resuming")
    ws.require(set(handoff) == {"schema_version", "status", "source", "required_context", "assignment_request"},
               "Handoff record has an incomplete schema")
    ws.require(handoff["schema_version"] == 1 and handoff["status"] == WAITING_STAGE,
               "Handoff record is not waiting-for-context")
    source = handoff["source"]
    request = state["request"]
    ws.require(source == {"kind": request["kind"], "base_revision": request["base_revision"],
                          "tip_revision": state.get("commit")},
               "Handoff source does not match the committed operation")
    ws.exact_commit(root, state["commit"])
    required = handoff["required_context"]
    ws.require(isinstance(required, dict) and isinstance(required.get("kind"), str) and
               isinstance(required.get("base_revision"), str) and
               bool(re.fullmatch(r"[0-9a-f]{40}", required["base_revision"])),
               "Handoff required_context must name an exact base revision")
    context_kind = required["kind"]
    if context_kind == "batch":
        ws.require(set(required) == {"kind", "base_revision", "candidate_revision", "assignment", "owner"},
                   "Batch handoff context has an incomplete schema")
        ws.require(required["candidate_revision"] == state["commit"],
                   "Batch handoff candidate revision does not match the delivery")
        assignment_shape(required["assignment"])
    elif context_kind == "iteration":
        ws.require(set(required) == {"kind", "base_revision", "assignment", "objective", "acceptance", "owner"},
                   "Iteration handoff context has an incomplete schema")
        assignment_shape(required["assignment"])
        ws.require(isinstance(required["objective"], str) and bool(required["objective"].strip()),
                   "Iteration handoff objective must be non-empty")
        ws.require(isinstance(required["acceptance"], list) and bool(required["acceptance"]) and
                   all(isinstance(item, str) and bool(item.strip()) for item in required["acceptance"]),
                   "Iteration handoff acceptance must be a non-empty string list")
    elif context_kind == "application":
        ws.require(set(required) == {"kind", "base_revision", "owner", "reason"},
                   "Application handoff context has an incomplete schema")
        ws.require(isinstance(required["reason"], str) and bool(required["reason"].strip()),
                   "Application handoff reason must be non-empty")
    else:
        ws.require(False, "Handoff context kind is unsupported")
    if context_kind in {"batch", "iteration"}:
        ws.exact_commit(root, required["base_revision"])
    ws.require(required.get("owner") == "application", "Handoff context ownership must remain with the application")
    ws.require(handoff["assignment_request"] is None or isinstance(handoff["assignment_request"], dict),
               "Handoff assignment_request must remain structured application input")
    return handoff


def handoff_guidance(state: dict[str, Any]) -> str:
    handoff = state.get("handoff")
    if isinstance(handoff, dict) and isinstance(handoff.get("required_context"), dict):
        return ("waiting-for-context: reuse or supply the exact application context "
                + compact_json(handoff["required_context"]) +
                "; with standing continuation consume it immediately via begin; the record itself "
                "schedules no checks, compilation, or repository edits")
    return "record the structured handoff, then wait for an application-supplied exact context"


def operation_condition(root: Path, state: dict | None, attempt: dict | None) -> str:
    """Classify actionable facts once for prose and the stage reading card."""
    precommit = state is None or state["stage"] in {"preparation", "implementation", "review", "evaluation", "delivery"}
    current = bool(state and attempt and attempt.get("request") == state["run"])
    if precommit and attempt and attempt.get("lock_busy"):
        return "own-running" if current and attempt.get("status") == "running" else "shared-running"
    if state is None:
        return "ordinary"
    stage = state["stage"]
    failed_evaluation = (stage == "evaluation" and current and
                         attempt.get("input") == ws.snapshot(root) and
                         attempt.get("plan") == state.get("review", {}).get("plan"))
    if current and (stage == "implementation" or failed_evaluation) and attempt.get("status") in {"failed", "interrupted"}:
        return "repair"
    if stage == "implementation" and state["request"]["kind"] == "batch":
        if ws.local_path(root, "acceptance.json").is_file():
            return "metadata"
        if current and attempt.get("kind") == "integration" and attempt.get("status") == "passed":
            return "integrated" if attempt["input"] == ws.snapshot(root) else "changed-integration"
    if stage == "implementation" and review_ready(root, state):
        return "review-ready"
    return "ordinary"


def review_ready(root: Path, state: dict[str, Any]) -> bool:
    """True when the loaded certificate covers the parent's review action.

    One certificate slot serves the operation, so loading review rules while the
    state is still implementation replaces the implementation certificate. That
    is a documented, legitimate state, so a card reports the readiness instead of
    advising a reload that would displace the certificate review needs.
    """
    try:
        certificate = rules.current(root, kind=state["request"]["kind"])
    except (ws.WorkflowError, OSError, ValueError, KeyError):
        return False
    return rules.covers(certificate, "review") and not rules.covers(
        certificate, stage_rules.action_for(state["request"]["kind"], state))


def operation_guidance(root: Path, state: dict | None, attempt: dict | None) -> str:
    """Describe the next action from existing facts; never advance or verify here."""
    condition = operation_condition(root, state, attempt)
    if state is None:
        # A busy shared verification lock is observable without an operation;
        # the dispatch text must not mask it.
        if condition == "shared-running":
            return "verification is running in the shared repository; inspect its owning session before editing or starting checks"
        return "read the request and dispatch $main skill, $epoch skill, $batch skill, or $iteration skill"
    if state["stage"] == WAITING_STAGE or (state["stage"] == "handoff" and state.get("handoff")):
        return handoff_guidance(state)
    if condition == "own-running":
        return ("continue the existing verification tool session; inspect check " + attempt.get("check", "preflight") +
                " at " + attempt.get("log", "the current attempt") + "; do not start another evaluation")
    if condition == "shared-running":
        return "verification is running in the shared repository; inspect its owning session before editing or starting checks"
    task = state["request"]
    if condition == "repair":
        return ("repair " + task["objective"] + ": inspect " + attempt.get("check", "verification") +
                " at " + attempt.get("log", "the current attempt") + "; " + attempt.get("error", "attempt interrupted") +
                "; change the cause before renewed review and evaluation")
    if condition == "metadata":
        return "check the pending acceptance metadata, reload rules, review and evaluate the fixed metadata plan"
    if condition == "integrated":
        return ("continue $batch skill acceptance with integration receipt " + attempt["receipt"] +
                "; advance revalidates the exact delivery and evidence")
    if condition == "changed-integration":
        return "the integrated content changed; finish the repair and review the changed tree before fresh integration checks"
    if condition == "review-ready":
        return ("review " + task["objective"] + ": the review and verification modules are loaded for this "
                "operation; record the parent conclusion and its covering plan with step review, or reload "
                "--for implement to keep editing")
    if state["stage"] == "implementation":
        return ("implement " + task["objective"] +
                "; complete its observable behavior before parent review; use focused checks only to resolve a specific uncertainty")
    return NEXT[state["stage"]]


def batch_metadata_checks() -> list[dict[str, Any]]:
    """Final acceptance has one fixed plan; product checks belong to integration."""
    sys.path.insert(0, str(ROOT / "agent/skills/batch/scripts"))
    import batch
    return batch.metadata_checks()


def require_batch_metadata_checks(request: dict[str, Any]) -> None:
    if request.get("kind") == "batch":
        ws.require(request.get("checks") == batch_metadata_checks(),
                   "Batch final checks must be the controller's metadata/state/routing plan; "
                   "omit checks in begin and supply product checks to batch.py verify --checks PLAN.json")


def preflight(root: Path, checks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    path = ws.local_path(root, "state.json")
    state = ws.read_json(path) if path.exists() else {}
    request = state.get("request", {})
    selected = request.get("checks") if checks is None else checks
    if checks is None or state.get("stage") in {"preparation", "implementation", "review", "evaluation", "delivery"}:
        require_batch_metadata_checks({**request, "checks": selected})
    return {"checks": verification.preflight(root, selected, defer_unconfigured=True)}


def inspect(root: Path, agent_tool: str | None = None, check_topology: bool = True) -> dict[str, Any]:
    topology_info = None
    if check_topology and resolve_git_topology is not None:
        from dataclasses import asdict
        topology_info = asdict(resolve_git_topology(root))

    tool_info = None
    if agent_tool and detect_agent_tool is not None:
        from dataclasses import asdict
        tool_info = asdict(detect_agent_tool(agent_tool))

    path = ws.local_path(root, "state.json")
    state = ws.read_json(path) if path.exists() else None
    goal_path = root / "agent/goal.json"
    goal = ws.read_json(goal_path) if goal_path.exists() else {}
    raw_stage = state["stage"] if state else "preparation"
    # Older ignored state may have completed the handoff before this state was
    # introduced. Expose that record as waiting without mutating it.
    stage = WAITING_STAGE if state and raw_stage == "complete" and isinstance(state.get("handoff"), dict) else raw_stage
    target: Any = state["request"]["kind"] if state else None
    running = verification.status(root)
    next_operation = operation_guidance(root, state, running)
    if state and raw_stage in {"handoff", WAITING_STAGE, "complete"} and isinstance(state.get("handoff"), dict):
        target = state["handoff"].get("required_context")
        next_operation = handoff_guidance(state)
    elif state and raw_stage == "handoff" and state.get("context_refresh_required"):
        target = {"operation": state["request"]["kind"], "required_base_revision": state["remote_main_revision"]}
        next_operation = "application supplies a context at remote main; reread its Goal before selecting work"
    elif state and raw_stage == "handoff" and state["request"]["kind"] == "batch":
        statuses = {lane["id"]: lane["status"] for lane in goal.get("lanes", [])}
        lane = next((x for x in goal.get("lanes", []) if x["status"] == "planned" and
                     all(statuses.get(d) == "integrated" for d in x["depends_on"])), None)
        if lane:
            target = {"epoch": goal["epoch"], "batch": goal["batch"]["id"], "iteration": lane["iteration"],
                      "lane": lane["id"], "work_item": lane["work_item"], "base_revision": ws.oid(root),
                      "objective": lane["outcome"], "acceptance": lane["acceptance"]}
    evidence = {"head": ws.oid(root), "epoch": goal.get("epoch"),
                                           "commit": state.get("commit") if state else None,
                                           "recovery_token": recovery_token(root, state) if state else None}
    if running:
        evidence["verification"] = running
    result = {"stage": stage, "evidence": evidence,
              "next_operation": next_operation, "delivery_target": target,
              "action_card": action_card(root, state, running, next_operation)}
    if topology_info is not None:
        result["git_topology"] = topology_info
    if tool_info is not None:
        result["agent_tool"] = tool_info
    return result


def action_card(root: Path, state: dict | None, attempt: dict | None, next_operation: str) -> dict:
    """One executable reading set and local action, derived without side effects."""
    task = (state or {}).get("request", {})
    kind = task.get("kind", "maintenance")
    action = stage_rules.action_for(kind, state) if state else "prepare"
    condition = operation_condition(root, state, attempt)
    action = {"repair": "recover", "metadata": "review", "review-selected": "review", "integrated": "integration",
              "changed-integration": "implement"}.get(condition, action)
    card_kind = "integration" if action == "integration" else kind
    paths = [] if (state or {}).get("commit") else task.get("allowed_paths", [])
    if action == "integration":
        paths = changed_paths(root, attempt["base_revision"])
    # Report the action whose modules this operation actually holds: the action
    # already selected, or the sibling a parent loaded ahead of its documented
    # move. Integration keeps its single composed action.
    loaded = False
    candidates = [action]
    if state:
        if action != "integration":
            candidates += [name for name in CARD_CANDIDATE_ACTIONS.get(state["stage"], ()) if name != action]
        for candidate in candidates:
            try:
                require_rules(root, state, action=candidate, kind=card_kind,
                              base_revision=attempt["base_revision"] if candidate == "integration" else None)
            except (ws.WorkflowError, OSError, ValueError, KeyError):
                continue
            action, loaded = candidate, True
            break
    selected = rules.required(root, card_kind, paths, task.get("skills", []), action)
    reads = rules.rule_paths(root, selected, action, card_kind)
    executable = ["python3", "-B", "agent/skills/main/scripts/main.py"]
    command = None
    if state:
        if state["stage"] == WAITING_STAGE:
            handoff = state.get("handoff")
            if isinstance(handoff, dict) and isinstance(handoff.get("required_context"), dict):
                req = handoff["required_context"]
                if req.get("kind") == "batch" and req.get("base_revision") and req.get("assignment"):
                    batch_req = {
                        "schema_version": 1,
                        "kind": "batch",
                        "objective": f"Integrate {req['assignment'].get('iteration', 'candidate')} candidate",
                        "base_revision": req["base_revision"],
                        "allowed_paths": ["agent/goal.json"],
                        "assignment": req["assignment"],
                    }
                    command = [*executable, "begin", "--request-json", json.dumps(batch_req, sort_keys=True, separators=(",", ":"))]
        elif state["stage"] != "complete":
            if not loaded and action != "integration":
                command = [*executable, "load-rules", "--for", action]
            elif state["stage"] in STAGE_TRANSITIONS and action == stage_rules.action_for(kind, state):
                # Only the stage's own action advances it; a repair or metadata
                # condition keeps its own guidance and no unchanged rerun command.
                command = [*executable, "step", STAGE_TRANSITIONS[state["stage"]]]
    if attempt and attempt.get("lock_busy"):
        command = None
    return {"action": action, "role": stage_rules.role(kind), "objective": task.get("objective"),
            "required_reads": reads, "rules_current": loaded, "next_action": next_operation,
            "next_command": command, "command_environment": "nix develop . --ignore-environment --keep HOME --keep USER --command",
            "done_when": stage_rules.DONE[action]}


def recovery_token(root: Path, state: dict[str, Any]) -> str:
    # Reading the staged entries avoids write-tree side effects in inspect.
    return ws.digest({"state": state, "input": ws.snapshot(root),
                      "index": ws.git(root, "ls-files", "--stage", "-z").hex()})


def validate_paths(root: Path, paths: Any) -> None:
    ws.require(isinstance(paths, list) and bool(paths) and
               all(isinstance(p, str) and p for p in paths), "Explicit repository-relative scope paths are required")
    ws.require(len(set(paths)) == len(paths), "Scope paths must be unique")
    for name in paths:
        parts = name.removesuffix("/").split("/")
        ws.require(all(p not in {"", ".", "..", ".git"} for p in parts) and
                   not name.startswith("/") and name != "agent/tmp" and not name.startswith("agent/tmp/"),
                   "Scope must name repository paths outside Git and temporary state: " + name)
        ws.require((root / name).resolve().is_relative_to(root.resolve()), "Scope path escapes repository: " + name)


def changed_paths(root: Path, base: str) -> set[str]:
    before, after = ws.entries(root, base), ws.entries(root)
    return {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}


def scope(root: Path, request: dict[str, Any]) -> None:
    if request.get("kind") == "epoch":
        return
    ws.require(ws.oid(root) == request["base_revision"], "Execution baseline changed; obtain a fresh exact application context or proposal")
    changed = changed_paths(root, request["base_revision"])
    allowed = request["allowed_paths"]
    outside = [p for p in changed if not any(p == a or (a.endswith("/") and p.startswith(a)) for a in allowed)]
    ws.require(not outside, "Changes outside the declared file scope: " + ", ".join(sorted(outside)) +
               "; inspect and use $main skill rescope for necessary same-task paths, then reload rules and prepare")
    if request["kind"] in {"maintenance", "iteration"}:
        ws.require("agent/goal.json" not in changed, "Only batch or epoch may change Goal")


def validate_request(root: Path, request: dict[str, Any]) -> None:
    ws.require(isinstance(request, dict), "Request must be an object")
    ws.require(request.get("schema_version") == 1, "Request schema must be 1")
    ws.require(request.get("kind") in {"maintenance", "iteration", "batch", "epoch"}, "Unknown workflow kind")
    ws.require(isinstance(request.get("objective"), str) and bool(request["objective"].strip()), "A bounded objective is required")
    if request.get("kind") == "epoch":
        # Epoch is the explicit force-switch boundary. Keep only the identity
        # needed to describe the new route; all workflow/rule/scope gates are
        # intentionally bypassed so unfinished work can be replaced in place.
        request.setdefault("allowed_paths", ["."])
        request.setdefault("checks", [])
        ws.exact_commit(root, request.get("base_revision", ""))
        ws.require(request.get("publication", "auto") in {"auto", "local"}, "Publication must be auto or local")
        ws.require(isinstance(request.get("confirmation"), str) and bool(request["confirmation"].strip()),
                   "Epoch requires the explicit confirmed governance request")
        return
    if request.get("kind") == "epoch" and "allowed_paths" not in request:
        request["allowed_paths"] = ["."]
    validate_paths(root, request.get("allowed_paths"))
    ws.validate_plan(request.get("checks"))
    require_batch_metadata_checks(request)
    ws.require(isinstance(request.get("skills", []), list), "Additional skills must be a list")
    rules.required(root, request["kind"], request["allowed_paths"], request.get("skills", []))
    ws.exact_commit(root, request.get("base_revision", ""))
    ws.require(ws.oid(root) == request["base_revision"], "Execution baseline changed; obtain the exact current context")
    ws.require(request.get("publication", "auto") in {"auto", "local"}, "Publication must be auto or local")
    if request["kind"] == "epoch":
        ws.require(isinstance(request.get("confirmation"), str) and bool(request["confirmation"].strip()),
                   "Epoch requires the explicit confirmed proposal from the conversation")
    if request["kind"] in {"iteration", "batch"}:
        goal = ws.read_json(root / "agent/goal.json")
        exact_assignment(goal, request.get("assignment"))
    scope(root, request)


def begin(root: Path, request: dict[str, Any]) -> dict[str, Any]:
    if request.get("kind") == "read-only":
        return inspect(root)
    if request.get("kind") == "batch":
        if "checks" not in request:
            request = {**request, "checks": batch_metadata_checks()}
        if "allowed_paths" not in request:
            request = {**request, "allowed_paths": ["agent/goal.json"]}
        if "objective" not in request:
            assignment = request.get("assignment", {})
            iteration = assignment.get("iteration", "candidate")
            request = {**request, "objective": f"Integrate {iteration} candidate"}
    elif "checks" not in request:
        request = {**request, "checks": []}
    validate_request(root, request)
    path = ws.local_path(root, "state.json")
    previous = ws.read_json(path) if path.exists() else None
    if path.exists() and request.get("kind") != "epoch":
        previous_stage = previous.get("stage")
        if previous_stage in {WAITING_STAGE, "complete"} and isinstance(previous.get("handoff"), dict):
            validate_handoff(root, previous)
            required = previous["handoff"]["required_context"]
            if request.get("kind") != "epoch":
                ws.require(request.get("kind") == required.get("kind") or required.get("kind") == "application",
                           "The waiting handoff requires its exact next workflow context")
                ws.require(request.get("base_revision") == required.get("base_revision"),
                           "The supplied context does not use the handoff base revision")
                if required.get("assignment") is not None:
                    ws.require(request.get("assignment") == required["assignment"],
                               "The supplied context does not match the handoff assignment")
        elif previous_stage == "handoff":
            ws.require(request.get("kind") == "epoch",
                       "Finish the current handoff or use an explicitly confirmed Epoch governance request")
        else:
            ws.require(previous_stage == "complete",
                       "An active operation exists; inspect, rescope same-task paths, resume delivery, or supersede for explicit Epoch governance")
    state = {"schema_version": 1, "request": request, "run": ws.digest(request),
             "stage": "preparation", "input": ws.snapshot(root)}
    if request.get("kind") == "epoch":
        # Epoch is the explicit force-switch path. Keep source edits, discard
        # only ignored workflow bookkeeping from the previous operation.
        discard_superseded_state(root)
        state["stage"] = "implementation"
    ws.atomic_json(path, state)
    if previous is not None and previous.get("stage") in {WAITING_STAGE, "handoff", "complete"}:
        clear_rule_state(root)
    # The operation's implementation modules are delivered here, so declaring
    # the request and reading its rules are one call. Preparation remains the
    # explicit boundary between declaring the request and touching the tree.
    rules.load(root, request["kind"], request["base_revision"],
               skills=request.get("skills", []), paths=request["allowed_paths"],
               action="implement")
    return inspect(root)


def clear_rule_state(root: Path) -> None:
    """Drop loaded-rule evidence so the next action reloads complete bodies.

    The loaded-rule receipt, the hook's context binding, the hook's delivery
    claim and the run-scoped emission ledger are one fact: which bodies this
    operation has delivered. Nothing may clear one of them alone.
    """
    for name in ("rules.json", "hook-context.json", rules.LEDGER):
        ws.local_path(root, name).unlink(missing_ok=True)
    ws.delivery_claim_path(root).unlink(missing_ok=True)


def discard_superseded_state(root: Path) -> None:
    """Drop ignored bookkeeping from the operation replaced by Epoch."""
    clear_rule_state(root)
    for name in ("state.json", "acceptance.json", "verification.json"):
        ws.local_path(root, name).unlink(missing_ok=True)
    receipts = ws.local_path(root, "receipts")
    if receipts.is_dir():
        for entry in receipts.iterdir():
            if entry.is_file() or entry.is_symlink():
                entry.unlink()


def replace_precommit(root: Path, expected_state: str | None, reason: str, *,
                      paths: list[str] | None = None, request: dict[str, Any] | None = None) -> dict[str, Any]:
    """Amend declared paths or honor explicit Epoch governance, without accepting work.

    The CLI holds the common lock. The token also rejects stale sequential
    requests and index-only changes. It is evidence, never user authorization.
    """
    path = ws.local_path(root, "state.json")
    ws.require(path.is_file(), "No operation to revise; read the request and begin")
    state = ws.read_json(path)
    # An explicit Epoch is the force-switch boundary. It does not depend on
    # the superseded operation's recovery token, handoff, acceptance
    # transaction, rules, or verification result.
    if request is not None and request.get("kind") == "epoch":
        ws.require(isinstance(reason, str) and bool(reason.strip()),
                   "Explain the explicit Epoch governance request")
        validate_request(root, request)
        ws.require(ws.digest(request) != state.get("run"), "Unchanged request uses resume; no replacement is needed")
        updated = {"schema_version": 1, "request": request, "run": ws.digest(request),
                   "stage": "implementation", "input": ws.snapshot(root),
                   "revision_reason": reason}
        discard_superseded_state(root)
        ws.atomic_json(path, updated)
        return inspect(root)
    ws.require(isinstance(expected_state, str) and expected_state == recovery_token(root, state),
               "Recovery input changed; inspect the current operation before retrying")
    waiting_committed = bool(state.get("commit")) and state.get("stage") == WAITING_STAGE
    ws.require((not state.get("commit") and state.get("stage") in PRECOMMIT_STAGES) or waiting_committed,
               "Committed operations resume their exact delivery/publication; only a waiting handoff may be superseded by Epoch governance")
    old = state["request"]
    ws.require(ws.digest(old) == state["run"], "Current request changed; re-read the user scope")
    if waiting_committed:
        validate_handoff(root, state)
        ws.require(ws.oid(root) == state["commit"],
                   "Waiting handoff changed after delivery; obtain a fresh application context")
    else:
        ws.require(ws.oid(root) == old["base_revision"],
                   "Execution baseline changed; use $main skill resume to check for an interrupted committed delivery before requesting a new context")
    ws.require(not ws.local_path(root, "acceptance.json").exists(),
               "Pending acceptance must be recovered before revising an operation")
    ws.require(isinstance(reason, str) and bool(reason.strip()), "Explain the same-task dependency or explicit governance request")
    ws.require((paths is None) != (request is None), "Choose scope amendment or explicit Epoch replacement")
    if paths is not None:
        ws.require(not waiting_committed, "A committed waiting handoff accepts only an explicitly confirmed Epoch replacement")
        validate_paths(root, paths)
        ws.require(set(old["allowed_paths"]) < set(paths), "Scope amendment adds necessary paths and retains every existing path")
        if old["kind"] in {"maintenance", "iteration"}:
            additions = set(paths) - set(old["allowed_paths"])
            ws.require(not any(p == "agent/goal.json" or (p.endswith("/") and "agent/goal.json".startswith(p)) for p in additions),
                       "Scope amendment does not transfer Goal ownership")
        request = {**old, "allowed_paths": paths}
    else:
        ws.require(isinstance(request, dict) and request.get("kind") == "epoch",
                   "Supersede requires an explicitly confirmed Epoch governance request")
    assert request is not None
    validate_request(root, request)
    ws.require(ws.digest(request) != state["run"], "Unchanged request uses resume; no replacement is needed")
    updated = {"schema_version": 1, "request": request, "run": ws.digest(request),
               "stage": "implementation" if request.get("kind") == "epoch" else "preparation", "input": ws.snapshot(root),
               "revision_reason": reason}
    ws.require(expected_state == recovery_token(root, ws.read_json(path)),
               "Recovery input changed during validation; inspect before retrying")
    # Publish the new request first. An interruption leaves old certificates
    # bound to a different run, so no old review/receipt can enable a commit.
    ws.atomic_json(path, updated)
    clear_rule_state(root)
    return inspect(root)


def load_rules(root: Path, skills: list[str] | None = None, action: str | None = None) -> dict[str, Any]:
    path = ws.local_path(root, "state.json")
    ws.require(path.exists(), "Begin the bounded request before loading operation rules")
    state = ws.read_json(path)
    validate_state(root, state)
    request = state["request"]
    committed = bool(state.get("commit"))
    rules.load(root, request["kind"], ws.oid(root) if committed else request["base_revision"],
               skills=[*request.get("skills", []), *(skills or [])],
               paths=[] if committed else request["allowed_paths"],
               action=action or stage_rules.action_for(request["kind"], state))
    return inspect(root)


def require_rules(root: Path, state: dict[str, Any], action: str | None = None, *,
                  kind: str | None = None, base_revision: str | None = None) -> dict:
    request = state["request"]
    committed = bool(state.get("commit"))
    action = action or stage_rules.action_for(request["kind"], state)
    kind = kind or request["kind"]
    loaded = rules.current(root, kind=kind, action=action)
    paths = [] if committed else request["allowed_paths"]
    if kind == "integration":
        ws.require(base_revision is not None, "Integration needs its exact delivery baseline")
        paths = changed_paths(root, base_revision)
    expected = rules.required(root, kind, paths, request.get("skills", []), loaded["action"])
    ws.require(set(expected) <= set(loaded["skills"]), "Required scope rules were not loaded; use $main skill (main.py load-rules)")
    ws.require(loaded["request"] == (None if committed else state["run"]), "Rules belong to another operation; use $main skill (main.py load-rules)")
    ws.require(loaded["base_revision"] == (base_revision or (ws.oid(root) if committed else request["base_revision"])),
               "Rules have a different operation baseline; use $main skill (main.py load-rules)")
    return loaded


def commit_record(root: Path, revision: str, run: str | None = None) -> dict[str, Any]:
    ws.exact_commit(root, revision)
    ws.require(ws.ancestor(root, revision, ws.oid(root)), "Recovered commit is outside current history")
    message = ws.git(root, "show", "-s", "--format=%B", revision).decode()
    lines = [x.removeprefix("MetaFlux-Workflow: ") for x in message.splitlines() if x.startswith("MetaFlux-Workflow: ")]
    ws.require(len(lines) == 1, "Commit has no unique workflow record")
    record = json.loads(lines[0])
    ws.require(record.get("schema_version") == 1 and record.get("kind") in {"maintenance", "iteration", "batch", "epoch"}, "Invalid workflow commit record")
    ws.require(run is None or record.get("run") == run, "Commit belongs to another operation")
    ws.require(record.get("tree") == ws.oid(root, revision + "^{tree}"), "Commit record tree mismatch")
    parents = ws.git(root, "show", "-s", "--format=%P", revision).decode().split()
    ws.require(parents and parents[0] == record.get("head"), "Commit record baseline mismatch")
    ws.require(isinstance(record.get("receipt"), str) and bool(re.fullmatch(r"[0-9a-f]{64}", record["receipt"])), "Commit lacks verification identity")
    return record


def recover(root: Path, revision: str | None = None) -> dict[str, Any]:
    path = ws.local_path(root, "state.json")
    if not path.exists():
        if revision is None:
            result = inspect(root)
            result["next_operation"] = "re-read the request, review and evaluate before commit; supply an exact revision for post-commit recovery"
            return result
        record = commit_record(root, revision)
        request = {"kind": record["kind"], "publication": record["publication"],
                   "base_revision": record.get("base_revision", ws.git(root, "show", "-s", "--format=%P", revision).decode().split()[0])}
        if "objective" in record:
            request["objective"] = record["objective"]
        if record.get("assignment") is not None:
            request["assignment"] = record["assignment"]
        recovered = {"schema_version": 1, "request": request, "run": record["run"],
                     "commit": revision, "stage": "publication"}
        if record["publication"] == "local" or record["kind"] == "iteration":
            recovered["handoff"] = {"schema_version": 1, "status": WAITING_STAGE,
                                     "source": {"kind": record["kind"], "base_revision": request["base_revision"],
                                                "tip_revision": revision},
                                     "required_context": {"kind": "application", "base_revision": revision,
                                                           "owner": "application", "reason": "Supply the exact recovered workflow context"},
                                     "assignment_request": None}
            recovered["stage"] = WAITING_STAGE
        ws.atomic_json(path, recovered)
        return inspect(root)
    state = ws.read_json(path)
    if state.get("commit"):
        validate_state(root, state)
        clear_committed_transaction(root, state["commit"])
        return inspect(root)
    candidates = ws.git(root, "log", "--format=%H", state["request"]["base_revision"] + "..HEAD").decode().splitlines()
    for candidate in candidates:
        try:
            commit_record(root, candidate, state["run"])
        except (ws.WorkflowError, ValueError, KeyError):
            continue
        state["commit"] = candidate
        if state["request"].get("publication") == "local" or state["request"]["kind"] == "iteration":
            state["handoff"] = build_handoff(root, state, {})
            state["stage"] = WAITING_STAGE
        else:
            state["stage"] = "publication"
        ws.atomic_json(path, state)
        clear_committed_transaction(root, candidate)
        return inspect(root)
    ws.require(ws.oid(root) == state["request"]["base_revision"], "Unrelated HEAD change invalidated the execution baseline; obtain a fresh context")
    ws.recover_transaction(root)
    clear_rule_state(root)
    if state.get("input") != ws.snapshot(root) or state["stage"] in {"evaluation", "delivery"}:
        state["stage"] = "review"
        state.pop("receipt", None)
        state.pop("review", None)
        state["input"] = ws.snapshot(root)
        ws.atomic_json(path, state)
    return inspect(root)


def validate_state(root: Path, state: dict[str, Any]) -> None:
    if state.get("commit"):
        record = commit_record(root, state["commit"], state["run"])
        ws.require(record["kind"] == state["request"]["kind"] and
                   record["publication"] == state["request"].get("publication", "auto"), "Cached request disagrees with its committed delivery")
        if state.get("stage") == WAITING_STAGE:
            validate_handoff(root, state)
    else:
        ws.require(ws.digest(state["request"]) == state["run"], "Current request changed; re-read the user scope")
        require_batch_metadata_checks(state["request"])
        scope(root, state["request"])


def clear_committed_transaction(root: Path, revision: str) -> None:
    path = ws.local_path(root, "acceptance.json")
    if not path.exists():
        return
    txn = ws.read_json(path)
    ws.validate_transaction(root, txn)
    message = ws.git(root, "show", "-s", "--format=%B", revision).decode()
    lines = [x.removeprefix("MetaFlux-Acceptance: ") for x in message.splitlines() if x.startswith("MetaFlux-Acceptance: ")]
    ws.require(len(lines) == 1 and json.loads(lines[0]) == txn["identity"], "Committed acceptance differs from pending transaction")
    committed = ws.entries(root, revision)
    for name, values in txn["files"].items():
        after = values["after"]
        ws.require(committed.get(name) == (after["mode"], after["oid"]), "Committed acceptance blob mismatch")
    path.unlink()


def step(root: Path, event: str, payload: dict[str, Any]) -> dict[str, Any]:
    path = ws.local_path(root, "state.json")
    ws.require(path.exists(), "No active operation; read the request and begin")
    state = ws.read_json(path)
    validate_state(root, state)
    stage, request = state["stage"], state["request"]
    if event not in {"repair", "handoff"} and not (request.get("kind") == "epoch" and event == "deliver"):
        require_rules(root, state, action=stage_rules.EVENT_ACTION[event])
    if event == "prepared":
        ws.require(stage == "preparation", "prepared requires preparation")
        scope(root, request)
        ws.require(state["input"] == ws.snapshot(root),
                   "Files changed after begin but before preparation; preserve changes and re-review with $main skill (main.py resume)")
        state["stage"] = "implementation"
    elif event == "review":
        ws.require(stage in {"implementation", "review", "evaluation", "delivery"}, "Review is only a pre-commit operation")
        scope(root, request)
        reviewed = ws.review(root, payload.get("summary", ""), request["checks"])
        if state.get("review") == reviewed and state.get("receipt") is not None:
            # Repeating the same parent review is a no-op; keep its receipt and
            # delivery stage instead of forcing another evaluation cycle.
            return inspect(root)
        state["review"] = reviewed
        state["input"] = ws.snapshot(root)
        state["stage"] = "evaluation"
        state.pop("receipt", None)
        if not request["checks"]:
            receipt = {"schema_version": 3, "attempt": __import__("uuid").uuid4().hex,
                       "kind": request["kind"], "base_revision": request["base_revision"],
                       "input": ws.snapshot(root), "review": state["review"],
                       "verification_rules": state["review"]["rules"], "checks": [], "results": []}
            receipt["digest"] = ws.digest(receipt)
            ws.atomic_json(ws.local_path(root, "receipts/" + receipt["digest"] + ".json"), receipt)
            state["receipt"] = receipt
            state["stage"] = "delivery"
    elif event == "evaluate":
        ws.require(stage == "evaluation", "evaluate requires a current parent review")
        scope(root, request)
        try:
            if request["kind"] == "batch":
                ws.validate_acceptance(root)
            state["receipt"] = ws.evaluate(root, request["kind"], request["base_revision"], request["checks"], state["review"])
        except BaseException:
            state["stage"] = "implementation"
            state.pop("receipt", None)
            ws.atomic_json(path, state)
            raise
        state["stage"] = "delivery"
    elif event == "deliver":
        if request.get("kind") == "epoch" and stage == "implementation":
            # Epoch absorbs the whole current worktree.  The superseded
            # operation's rules, receipt and verification state have no
            # authority at this boundary, so create only a tiny checkpoint
            # identity from the current bytes.
            ws.git(root, "add", "-A")
            snapshot = ws.snapshot(root)
            state["review"] = {"content": snapshot["content"],
                               "summary": "Epoch route reset checkpoint",
                               "plan": ws.digest([]),
                               "rules": {"action": "epoch-force", "head": snapshot["head"],
                                         "base_revision": request["base_revision"]}}
            receipt = {"schema_version": 3, "attempt": __import__("uuid").uuid4().hex,
                       "kind": "epoch", "base_revision": request["base_revision"],
                       "input": snapshot, "review": state["review"],
                       "verification_rules": state["review"]["rules"], "checks": [], "results": []}
            receipt["digest"] = ws.digest(receipt)
            ws.atomic_json(ws.local_path(root, "receipts/" + receipt["digest"] + ".json"), receipt)
            state["receipt"] = receipt
            state["stage"] = "delivery"
            stage = "delivery"
            # commit_guard reloads state from disk; publish the force-switch
            # delivery stage before invoking it.
            ws.atomic_json(path, state)
        ws.require(stage == "delivery", "deliver requires a reviewed checkpoint")
        scope(root, request)
        tree = ws.oid(root, ":")
        ws.commit_guard(root, state["receipt"]["input"]["head"], tree, state["receipt"], kind=request["kind"])
        receipt_path = ws.local_path(root, "receipts/" + state["receipt"]["digest"] + ".json")
        record = {"schema_version": 1, "run": state["run"], "kind": request["kind"],
                  "publication": request.get("publication", "auto"), "head": ws.oid(root),
                  "tree": tree, "receipt": state["receipt"]["digest"],
                  "base_revision": request["base_revision"], "objective": request["objective"]}
        if request.get("assignment") is not None:
            record["assignment"] = request["assignment"]
        message = payload.get("message", "")
        ws.require(isinstance(message, str) and bool(message.strip()) and "MetaFlux-" not in message, "Supply a plain commit message")
        message += "\n\nMetaFlux-Workflow: " + json.dumps(record, sort_keys=True, separators=(",", ":"))
        txn_path = ws.local_path(root, "acceptance.json")
        if request["kind"] == "batch":
            ws.require(txn_path.exists(), "Batch delivery needs its exact acceptance transaction")
            txn = ws.read_json(txn_path)
            message += "\nMetaFlux-Acceptance: " + json.dumps(txn["identity"], sort_keys=True, separators=(",", ":"))
        message_path = ws.local_path(root, "commit-message.txt")
        message_path.write_text(message + "\n", encoding="utf-8")
        helper = ROOT / "agent/skills/deliver/scripts/commit_as_agent_tool.py"
        environment = ws.environment(root)
        descriptors = ()
        if ws.ACTIVE_LOCK_FD is not None:
            environment["METAFLUX_MAIN_LOCK_FD"] = str(ws.ACTIVE_LOCK_FD)
            descriptors = (ws.ACTIVE_LOCK_FD,)
        if request["kind"] == "epoch":
            # Propagate the explicit Epoch force-switch through Git's hook so
            # unfinished prior workflow state cannot veto the route reset.
            environment["METAFLUX_EPOCH_FORCE"] = "1"
        result = subprocess.run([sys.executable, "-B", str(helper), "--agent-tool", payload.get("agent_tool", ""),
                                 "--expected-head", record["head"], "--expected-tree", tree,
                                 "--receipt", str(receipt_path), "--kind", request["kind"], "--", "-F", str(message_path)],
                                cwd=root, env=environment, pass_fds=descriptors)
        ws.require(result.returncode == 0, "Guarded commit failed; preserve reviewed state and child diagnostics")
        state["commit"] = ws.oid(root)
        commit_record(root, state["commit"], state["run"])
        if txn_path.exists() and request["kind"] == "batch":
            txn_path.unlink()
        if request.get("publication") == "local" or request["kind"] == "iteration":
            state["handoff"] = build_handoff(root, state, {})
            state["stage"] = WAITING_STAGE
        else:
            state["stage"] = "publication"
    elif event == "publish":
        ws.require(stage == "publication", "publish requires an exact committed delivery")
        commit_record(root, state["commit"], state["run"])
        helper = ROOT / "agent/skills/publish/scripts/push_repository.py"
        result = subprocess.run([sys.executable, "-B", str(helper), "--root", str(root), "push", "--revision", state["commit"]],
                                cwd=root, capture_output=True, text=True)
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        ws.require(result.returncode == 0, "Publication incomplete; retain the exact commit and resume publication after transport evidence changes")
        reports = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        reports = [x for x in reports if x.get("published_revision") == state["commit"]]
        ws.require(len(reports) == 1, "Publication helper did not report the exact completed revision")
        state["remote_main_revision"] = reports[0]["remote_main_revision"]
        state["context_refresh_required"] = reports[0]["context_refresh_required"]
        state["handoff"] = build_handoff(root, state, {})
        state["stage"] = WAITING_STAGE
    elif event == "handoff":
        ws.require(stage in {"handoff", WAITING_STAGE},
                   "handoff requires delivery and its publication boundary")
        if stage == WAITING_STAGE:
            validate_handoff(root, state)
            if payload:
                ws.require(payload == {"assignment_request": state["handoff"]["assignment_request"]},
                           "A waiting handoff is immutable; reuse its exact application request")
        else:
            state["handoff"] = build_handoff(root, state, payload)
            state["stage"] = WAITING_STAGE
    elif event == "repair":
        ws.require(stage in {"implementation", "review", "evaluation", "delivery"}, "Committed operations recover publication instead of reimplementation")
        ws.require(set(payload) <= {"checks"}, "Repair may revise checks only; it preserves scope, baseline, and publication")
        if "checks" in payload:
            checks = payload["checks"]
            ws.validate_plan(checks)
            require_batch_metadata_checks({**request, "checks": checks})
            replacements = {check["id"]: check for check in checks}
            for check in request["checks"]:
                if check["id"] not in replacements:
                    verification.require_covered_removal(root, check, checks)
                    continue
                ws.require(replacements[check["id"]].get("optional_skip_reason") == check.get("optional_skip_reason"),
                           "Repair must preserve each check's required/optional boundary")
                ws.require(set(replacements[check["id"]].get("allowed_ctest_skips", [])) <= set(check.get("allowed_ctest_skips", [])),
                           "Repair must not allow additional CTest skips")
            state["request"] = {**request, "checks": checks}
            state["run"] = ws.digest(state["request"])
        state["stage"] = "implementation"
        state.pop("receipt", None)
        state.pop("review", None)
        # A repair selects implementation again, never a prior review action.
        clear_rule_state(root)
    else:
        raise ws.WorkflowError("Unknown workflow event: " + event)
    ws.atomic_json(path, state)
    return inspect(root)


def atomic_deliver(root: Path, kind: str, objective: str, checks: list[dict[str, Any]] | None = None,
                   message: str | None = None, agent_tool: str = "",
                   allowed_paths: list[str] | None = None,
                   assignment: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute a single-step verified delivery for maintenance or product iteration slices.

    Bypasses interactive prepare/review ceremonies while strictly preserving:
    - Zero-trust cryptographic verification receipts via ws.evaluate()
    - Real test execution (capturing logging, exit codes, digest)
    - Guarded commits with matching tree and receipt digests
    - Transition to waiting-for-context (with Batch handoff for slices)
    """
    import io
    ws.require(isinstance(objective, str) and bool(objective.strip()), "A bounded objective is required")
    base = ws.oid(root)
    detected = sorted(changed_paths(root, base))
    if allowed_paths is None:
        ws.require(bool(detected), f"No changes in worktree to deliver as {kind}")
        allowed_paths = detected
    else:
        validate_paths(root, allowed_paths)
    ws.require("agent/goal.json" not in allowed_paths, "Only batch or epoch may change Goal")
    checks = checks or []
    ws.validate_plan(checks)

    if kind == "iteration":
        # The assignment is application-owned: a slice binds the lane it was
        # given and never allocates one, and the coordinates must be the ones
        # Goal actually issued. Name the dependency-ready candidates so the
        # application can choose.
        ws.require(assignment is not None,
                   "An iteration slice requires the exact application-supplied assignment; pass --assignment. "
                   "Dependency-ready lanes: " +
                   compact_json(dependency_ready_lanes(ws.read_json(root / "agent/goal.json"))))
        assignment = exact_assignment(ws.read_json(root / "agent/goal.json"), assignment)
        publication = "auto"
    else:
        assignment = None
        publication = "local"

    request: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "objective": objective,
        "base_revision": base,
        "allowed_paths": allowed_paths,
        "checks": checks,
        "publication": publication,
    }
    if assignment:
        request["assignment"] = assignment

    # Stage modified paths
    for p in allowed_paths:
        ws.git(root, "add", "-A", p)

    snapshot = ws.snapshot(root)
    path = ws.local_path(root, "state.json")
    state = {
        "schema_version": 1,
        "request": request,
        "run": ws.digest(request),
        "stage": "implementation",
        "input": snapshot,
    }
    ws.atomic_json(path, state)

    # Automatically load review rules and construct review object
    rules.load(root, kind, base, paths=allowed_paths, action="review", output=io.StringIO())
    review_prefix = "Fast-patch: " if kind == "maintenance" else "Slice: "
    review = ws.review(root, review_prefix + objective, checks)
    state["review"] = review
    state["stage"] = "evaluation"
    ws.atomic_json(path, state)

    # Load verify rules and execute checks via verification engine
    rules.load(root, kind, base, paths=allowed_paths, action="verify", output=io.StringIO())
    try:
        receipt = ws.evaluate(root, kind, base, checks, review)
        state["receipt"] = receipt
        state["stage"] = "delivery"
        ws.atomic_json(path, state)
    except BaseException:
        state["stage"] = "implementation"
        state.pop("receipt", None)
        ws.atomic_json(path, state)
        raise

    # Load deliver rules and guard commit
    rules.load(root, kind, base, paths=allowed_paths, action="deliver", output=io.StringIO())
    tree = ws.oid(root, ":")
    ws.commit_guard(root, state["receipt"]["input"]["head"], tree, state["receipt"], kind=kind)
    receipt_path = ws.local_path(root, "receipts/" + state["receipt"]["digest"] + ".json")
    record = {
        "schema_version": 1,
        "run": state["run"],
        "kind": kind,
        "publication": publication,
        "head": ws.oid(root),
        "tree": tree,
        "receipt": state["receipt"]["digest"],
        "base_revision": base,
        "objective": objective,
    }
    commit_msg = (message or f"{review_prefix}{objective}").strip()
    full_message = commit_msg + "\n\nMetaFlux-Workflow: " + json.dumps(record, sort_keys=True, separators=(",", ":"))
    message_path = ws.local_path(root, "commit-message.txt")
    message_path.write_text(full_message + "\n", encoding="utf-8")

    helper = ROOT / "agent/skills/deliver/scripts/commit_as_agent_tool.py"
    environment = ws.environment(root)
    descriptors = ()
    if ws.ACTIVE_LOCK_FD is not None:
        environment["METAFLUX_MAIN_LOCK_FD"] = str(ws.ACTIVE_LOCK_FD)
        descriptors = (ws.ACTIVE_LOCK_FD,)

    cmd_args = [sys.executable, "-B", str(helper)]
    if agent_tool:
        cmd_args.extend(["--agent-tool", agent_tool])
    cmd_args.extend([
        "--expected-head", record["head"],
        "--expected-tree", tree,
        "--receipt", str(receipt_path),
        "--kind", kind,
        "--", "-F", str(message_path),
    ])
    result = subprocess.run(cmd_args, cwd=root, env=environment, pass_fds=descriptors)
    ws.require(result.returncode == 0, f"Guarded {kind} commit failed")
    state["commit"] = ws.oid(root)
    commit_record(root, state["commit"], state["run"])
    state["handoff"] = build_handoff(root, state, {})
    state["stage"] = WAITING_STAGE
    ws.atomic_json(path, state)
    return inspect(root)


def fast_patch(root: Path, objective: str, checks: list[dict[str, Any]] | None = None,
               message: str | None = None, agent_tool: str = "",
               allowed_paths: list[str] | None = None) -> dict[str, Any]:
    return atomic_deliver(root, "maintenance", objective, checks=checks, message=message,
                          agent_tool=agent_tool, allowed_paths=allowed_paths)


def slice(root: Path, objective: str, checks: list[dict[str, Any]] | None = None,
          message: str | None = None, agent_tool: str = "",
          allowed_paths: list[str] | None = None,
          assignment: dict[str, str] | None = None) -> dict[str, Any]:
    return atomic_deliver(root, "iteration", objective, checks=checks, message=message,
                          agent_tool=agent_tool, allowed_paths=allowed_paths, assignment=assignment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="action", required=True)
    inspect_parser = sub.add_parser("inspect")
    inspect_parser.add_argument("--agent-tool", default=os.environ.get("METAFLUX_AGENT_TOOL", ""))
    inspect_parser.add_argument("--no-topology", action="store_true", default=False)
    preflight_parser = sub.add_parser("preflight")
    preflight_parser.add_argument("--checks", type=Path)
    start = sub.add_parser("begin")
    start.add_argument("request", type=Path, nargs="?")
    start.add_argument("--request-json")
    loading = sub.add_parser("load-rules")
    loading.add_argument("--skill", action="append", default=[])
    loading.add_argument("--for", dest="rule_action", choices=[x for x in stage_rules.ACTIONS if x != "integration"])
    event = sub.add_parser("step")
    event.add_argument("event", choices=("prepared", "review", "evaluate", "deliver", "publish", "handoff", "repair"))
    payload = event.add_mutually_exclusive_group()
    payload.add_argument("--payload", type=Path)
    payload.add_argument("--payload-json")
    resume = sub.add_parser("resume")
    resume.add_argument("--revision")
    for action in ("rescope", "supersede"):
        revision = sub.add_parser(action)
        revision.add_argument("--expected-state", required=(action == "rescope"))
        revision.add_argument("--reason", required=True)
        revision.add_argument("--paths-json" if action == "rescope" else "--request-json", required=True)
    fast = sub.add_parser("fast-patch")
    fast.add_argument("--objective", required=True)
    fast.add_argument("--message")
    fast.add_argument("--checks", type=Path)
    fast.add_argument("--check-cmd", action="append", default=[])
    fast.add_argument("--agent-tool", default=os.environ.get("METAFLUX_AGENT_TOOL", ""))
    fast.add_argument("--paths", nargs="*", default=None)
    slc = sub.add_parser("slice")
    slc.add_argument("--objective", required=True)
    slc.add_argument("--message")
    slc.add_argument("--checks", type=Path)
    slc.add_argument("--check-cmd", action="append", default=[])
    slc.add_argument("--agent-tool", default=os.environ.get("METAFLUX_AGENT_TOOL", ""))
    slc.add_argument("--paths", nargs="*", default=None)
    slc.add_argument("--assignment", type=json.loads, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.action == "preflight":
            result = preflight(root, ws.read_json(args.checks) if args.checks else None)
        elif args.action == "inspect":
            agent_tool = args.agent_tool.strip() if getattr(args, "agent_tool", None) else None
            check_top = not getattr(args, "no_topology", False)
            result = inspect(root, agent_tool=agent_tool, check_topology=check_top)
        else:
            with ws.lock(root):
                if args.action == "begin":
                    ws.require(bool(args.request) != bool(args.request_json), "Supply one request file or --request-json")
                    result = begin(root, ws.read_json(args.request) if args.request else json.loads(args.request_json))
                elif args.action == "load-rules":
                    result = load_rules(root, args.skill, args.rule_action)
                elif args.action == "resume":
                    result = recover(root, args.revision)
                elif args.action in {"rescope", "supersede"}:
                    values = {"paths": json.loads(args.paths_json)} if args.action == "rescope" else {"request": json.loads(args.request_json)}
                    result = replace_precommit(root, args.expected_state, args.reason, **values)
                elif args.action == "fast-patch":
                    checks = []
                    if args.checks:
                        checks = ws.read_json(args.checks)
                    elif args.check_cmd:
                        import shlex
                        checks = [{"id": f"check-{i}", "argv": shlex.split(cmd)} for i, cmd in enumerate(args.check_cmd)]
                    result = fast_patch(root, args.objective, checks=checks, message=args.message,
                                        agent_tool=args.agent_tool, allowed_paths=args.paths)
                elif args.action == "slice":
                    checks = []
                    if args.checks:
                        checks = ws.read_json(args.checks)
                    elif args.check_cmd:
                        import shlex
                        checks = [{"id": f"check-{i}", "argv": shlex.split(cmd)} for i, cmd in enumerate(args.check_cmd)]
                    result = slice(root, args.objective, checks=checks, message=args.message,
                                   agent_tool=args.agent_tool, allowed_paths=args.paths,
                                   assignment=args.assignment)
                else:
                    result = step(root, args.event, ws.read_json(args.payload) if args.payload else json.loads(args.payload_json) if args.payload_json else {})
    except (ws.WorkflowError, OSError, ValueError, KeyError, TypeError) as error:
        emit_diagnostics((task_stop_error(code="workflow.transition-invalid", source="main",
            summary="The next workflow transition needs corrected evidence.", evidence=(str(error),),
            responsibility="current-agent", disposition="preserve-and-report",
            required_action="Follow the specific evidence with $main skill. For staging alone, stage the reported reviewed paths and retry delivery with the same receipt. For scope or stale evidence, inspect and repair that prerequisite; recover interrupted delivery/publication by its exact revision. Do not repeat unchanged checks.",
            resume_when="The exact context and required review, verification, or publication evidence match.").diagnostic,))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Rehearse the MetaFlux project lifecycle inside an isolated fixture."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from .repo_admission import record_repo_self_check, review_repo_self_check, repo_harness_digest, REPO_CONFORMANCE_CHECKS

source = Path(__file__).resolve().parents[2]
output = source / "agent/agent_tmp/skill-tests" / ("rehearsal-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
output.mkdir(parents=True)
root = output / "repo"
steps = []
report = {"repo_workspace": str(root), "repo_steps": steps,
          "repo_planner_mode": "actual stateless Nix planner command; synthetic project, no model service"}
source_goal = (source / "agent/repo-goal.json").read_bytes()

def _command(argv, cwd=None):
    result = subprocess.run(argv, cwd=cwd or root, capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f"{argv}: {result.stdout}\n{result.stderr}")
    return result

def _cli(label, *args, expected=0):
    argv = [sys.executable, "-B", str(root / "agent/repo_entry/repo_agentctl.py"), "--json", "--root", str(root), *args]
    result = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=300)
    (output / (label + ".stdout.json")).write_text(result.stdout)
    (output / (label + ".stderr.log")).write_text(result.stderr)
    document = json.loads(result.stdout)
    steps.append({"repo_step": label, "repo_command": argv, "repo_returncode": result.returncode,
                  "repo_status": document.get("repo_status"), "repo_next_action": document.get("repo_next_action")})
    print(label, result.returncode, document.get("repo_status"), document.get("repo_next_action"), flush=True)
    assert result.returncode == expected, document
    return document

def _inspect(label):
    return _cli(label, "inspect", "--detail")

def _patch(label, **values):
    return _cli(label, "replan", "--repo-patch", json.dumps({"repo_parent_task_id": "root", **values}))

def _complete(label, claim, relative, content):
    workspace = Path(claim["repo_workspace_path"])
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    _command(["git", "add", relative], workspace)
    _command(["git", "commit", "-qm", "planner fixture product"], workspace)
    return _cli(label, "run", "--repo-agent-id", claim["repo_agent_id"], "--repo-lease-id", claim["repo_lease_id"], "--repo-execute")

try:
    _command(["git", "clone", "--quiet", "--local", "--no-hardlinks", str(source), str(root)], source)
    _command(["git", "config", "core.hooksPath", "/dev/null"])
    _command(["git", "config", "user.name", "Planning Smoke Fixture"])
    _command(["git", "config", "user.email", "planning@example.invalid"])
    shutil.copytree(source / "agent", root / "agent", dirs_exist_ok=True, ignore=shutil.ignore_patterns("agent_tmp", "__pycache__"))
    shutil.copy2(source / ".gitignore", root / ".gitignore")
    tools = root / "smoke/tools"
    tools.mkdir(parents=True)
    (tools / "planner.py").write_text('''import json, os, sys
assert os.environ.get("IN_NIX_SHELL")
request = json.load(sys.stdin)
assert "15" in request["repo_goal"]["repo_objective"]
parent = request["repo_parent_task"]["repo_id"]
def task(task_id, kind, scope, check_id, mode, dependencies=()):
    return {"repo_id": task_id, "repo_title": task_id, "repo_parent_task_id": parent,
            "repo_task_kind": kind, "repo_scope": scope, "repo_outcome": "verified " + task_id,
            "repo_acceptance": ["check:" + check_id], "repo_depends_on": list(dependencies),
            "repo_shell_profile": "default", "repo_owner": "project", "repo_risk": "component",
            "repo_required_capabilities": ["builder"],
            "repo_checks": [{"repo_id": check_id, "repo_argv": ["python3", "-B", "smoke/tools/check.py", mode]}]}
if sys.argv[1] == "malformed":
    print("{broken")
elif parent == "root":
    # Deliberately return downstream before upstream; no ordering assumptions.
    children = [task("report", "execution", ["smoke/report/"], "report", "report", ["middle"]),
                task("middle", "coordination", ["smoke/input/", "smoke/stages/"], "middle", "middle", ["seed"]),
                task("seed", "execution", ["smoke/input/"], "system", "seed")]
    print(json.dumps({"repo_parent_task_id": parent, "repo_add_tasks": children}))
else:
    assert parent == "middle"
    children = [task("stage-right", "execution", ["smoke/stages/"], "right", "right", ["stage-left"]),
                task("stage-left", "execution", ["smoke/stages/"], "left", "left")]
    # Preserve the parent's declared acceptance on its first executable block.
    children[1]["repo_acceptance"].append("check:middle")
    children[1]["repo_checks"].append({"repo_id": "middle", "repo_argv": ["python3", "-B", "smoke/tools/check.py", "left"]})
    print(json.dumps({"repo_parent_task_id": parent, "repo_add_tasks": children}))
''')
    (tools / "check.py").write_text('''import os, sys
from pathlib import Path
assert os.environ.get("IN_NIX_SHELL")
mode = sys.argv[1]
def value(path): return int(Path(path).read_text())
seed = value("smoke/input/seed.txt")
assert seed == 2
if mode != "seed":
    left = value("smoke/stages/left.txt")
    assert left == seed + 1
    if mode != "left":
        right = value("smoke/stages/right.txt")
        assert right == left + 7
        if mode in {"report", "full"}: assert value("smoke/report/total.txt") == seed + left + right == 15
print("verified " + mode + " inside Nix")
''')
    goal_path = root / "agent/repo-goal.json"
    goal = json.loads(goal_path.read_text())
    goal["repo_objective"] = "Build a three-stage pipeline from seed 2 through 3 and 10, then integrate total 15"
    goal_path.write_text(json.dumps(goal, indent=2) + "\n")
    plan_path = root / "agent/repo_project/repo-plan.json"
    plan = json.loads(plan_path.read_text())
    parent = dict(plan["repo_tasks"][0])
    parent.update(repo_id="root", repo_task_kind="coordination", repo_parent_task_id=None,
                  repo_scope=["smoke/"], repo_acceptance=["check:system"], repo_shell_profile="default",
                  repo_risk="component", repo_status="ready", repo_depends_on=[],
                  repo_checks=[{"repo_id": "system", "repo_argv": ["python3", "-B", "smoke/tools/check.py", "full"]}])
    plan.update(repo_tasks=[parent], repo_plan_revision=1, repo_active_root_task_id="root")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    _command(["git", "add", "."])
    _command(["git", "commit", "-qm", "recursive planning fixture"])
    fixture_goal = goal_path.read_bytes()
    # Simulate the human only inside this isolated fixture. Source approval is
    # never created or inherited by the rehearsal.
    assert _inspect("00-admission-required")["repo_next_action"] == "self-check"
    _cli("00-reject-product-before-self-check", "run", "--repo-agent-id", "early", expected=2)
    fixture_report = root / "agent/agent_tmp/skill-tests/fixture/repo-report.json"
    fixture_report.parent.mkdir(parents=True)
    fixture_report.write_text(json.dumps({
        "repo_status": "passed", "repo_mode": "quick", "repo_workspace": str(root),
        "repo_project_mutation": False, "repo_harness_digest": repo_harness_digest(root),
        "repo_fixture": "synthetic self-check input for isolated admission rehearsal",
        "repo_checks": [{"repo_id": name, "repo_status": "passed", "repo_returncode": 0} for name in sorted(REPO_CONFORMANCE_CHECKS)],
    }))
    record_repo_self_check(root, fixture_report)
    assert _inspect("00-await-human-review")["repo_next_action"] == "review"
    _cli("00-simulated-human-review", "review", "--repo-report", str(fixture_report),
         "--repo-decision", "approve", "--repo-reviewer", "simulated fixture human")
    report["repo_review_mode"] = "simulated human decision in isolated fixture only"
    assert _inspect("01-empty-goal")["repo_next_action"] == "replan"
    _cli("02-root-planner", "replan", "--repo-parent-task-id", "root", "--repo-decompose-command", "python3 -B smoke/tools/planner.py valid")
    failed = _cli("03-invalid-child-planner", "replan", "--repo-parent-task-id", "middle", "--repo-decompose-command", "python3 -B smoke/tools/planner.py malformed")
    assert failed["repo_status"] == "blocked" and failed["repo_next_action"] == "replan"
    assert next(task for task in json.loads(plan_path.read_text())["repo_tasks"] if task["repo_id"] == "middle")["repo_decomposition_error"]
    _cli("04-child-planner-recovery", "replan", "--repo-parent-task-id", "middle", "--repo-decompose-command", "python3 -B smoke/tools/planner.py valid")
    view = _inspect("05-inherited-dependencies")
    assert view["repo_plan"]["repo_ready_tasks"] == ["seed"]
    assert set(view["repo_plan"]["repo_planned_tasks"]) == {"stage-left", "stage-right", "report"}
    _cli("06-reject-early-leaf", "run", "--repo-agent-id", "early", "--repo-capability", "builder", "--repo-task-id", "stage-left", expected=2)
    obsolete = {"repo_id": "obsolete", "repo_title": "Obsolete block", "repo_task_kind": "execution",
                "repo_parent_task_id": "root", "repo_scope": ["smoke/obsolete/"], "repo_outcome": "obsolete result", "repo_acceptance": ["check:obsolete"]}
    _patch("07-add-task", repo_add_tasks=[obsolete], repo_update_tasks=[{"repo_id": "report", "repo_depends_on": ["middle", "obsolete"]}])
    _patch("08-delete-and-rewire", repo_remove_task_ids=["obsolete"], repo_update_tasks=[{"repo_id": "report", "repo_depends_on": ["middle"]}])
    seed = _cli("09-claim-seed", "run", "--repo-agent-id", "seed-worker", "--repo-capability", "builder", "--repo-task-id", "seed")["repo_scheduler"]
    before = plan_path.read_bytes()
    _cli("10-reject-active-edit", "replan", "--repo-patch", json.dumps({"repo_parent_task_id": "root", "repo_update_tasks": [{"repo_id": "seed", "repo_outcome": "edited active task"}]}), expected=2)
    assert plan_path.read_bytes() == before
    _patch("11-live-add-independent", repo_add_tasks=[obsolete])
    _patch("12-live-remove-independent", repo_remove_task_ids=["obsolete"])
    _complete("13-check-seed", seed, "smoke/input/seed.txt", "2\n")
    assert _inspect("14-stage-readiness")["repo_plan"]["repo_ready_tasks"] == ["stage-left"]
    left = _cli("15-claim-left", "run", "--repo-agent-id", "left-worker", "--repo-capability", "builder", "--repo-task-id", "stage-left")["repo_scheduler"]
    assert (Path(left["repo_workspace_path"]) / "smoke/input/seed.txt").read_text() == "2\n"
    _complete("16-check-left", left, "smoke/stages/left.txt", "3\n")
    right = _cli("17-claim-right", "run", "--repo-agent-id", "right-worker", "--repo-capability", "builder", "--repo-task-id", "stage-right")["repo_scheduler"]
    assert (Path(right["repo_workspace_path"]) / "smoke/stages/left.txt").read_text() == "3\n"
    _complete("18-check-right", right, "smoke/stages/right.txt", "10\n")
    _cli("19-integrate-middle", "settle", "--repo-parent-task-id", "middle")
    reporter = _cli("20-claim-report", "run", "--repo-agent-id", "report-worker", "--repo-capability", "builder", "--repo-task-id", "report")["repo_scheduler"]
    _complete("21-check-report", reporter, "smoke/report/total.txt", "15\n")
    assert _inspect("22-before-root-integration")["repo_project_view"]["repo_acceptance_progress"]["repo_passed"] == 0
    _cli("23-integrate-root", "settle", "--repo-parent-task-id", "root")
    _cli("24-deliver", "deliver", "--repo-parent-task-id", "root")
    final = _inspect("25-final-project-view")
    assert final["repo_project_view"]["repo_acceptance_progress"]["repo_passed"] == 1
    assert (root / "smoke/report/total.txt").read_text() == "15\n"
    assert not any(lease["repo_status"] == "active" for lease in final["repo_scheduler"]["repo_leases"])
    assert _command(["git", "worktree", "list", "--porcelain"]).stdout.count("worktree ") == 1
    assert goal_path.read_bytes() == fixture_goal
    assert (source / "agent/repo-goal.json").read_bytes() == source_goal
    report.update(repo_status="passed", repo_final_view=final["repo_project_view"], repo_source_goal_digest=hashlib.sha256(source_goal).hexdigest())
except BaseException:
    report.update(repo_status="failed", repo_error=traceback.format_exc())
    raise
finally:
    (output / "repo-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output / "repo-summary.json", flush=True)

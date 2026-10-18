"""Explicit synthetic self-check and human decisions for isolated test fixtures."""

import json
import uuid
from pathlib import Path
from agent.repo_engine.repo_admission import (
    REPO_CONFORMANCE_CHECKS, inspect_repo_admission, repo_harness_digest, record_repo_self_check, review_repo_self_check,
)


def repo_fixture_self_check(root: Path, *, approve: bool = True, status: str = "passed") -> Path:
    report = root / "agent/agent_tmp/skill-tests" / uuid.uuid4().hex / "repo-report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    document = {"repo_status": status, "repo_mode": "quick", "repo_workspace": str(root.resolve()),
                "repo_project_mutation": False, "repo_harness_digest": repo_harness_digest(root),
                "repo_fixture": "synthetic test input; not a qualification result",
                "repo_checks": [{"repo_id": name, "repo_status": status, "repo_returncode": 0 if status == "passed" else 1}
                                for name in sorted(REPO_CONFORMANCE_CHECKS)]}
    report.write_text(json.dumps(document))
    record_repo_self_check(root, report)
    if approve and inspect_repo_admission(root)["repo_gate_status"] == "awaiting-human-review":
        review_repo_self_check(root, repo_report_path=report, repo_decision="approve", repo_reviewer="simulated fixture human")
    return report


def repo_fixture_plan(root: Path) -> None:
    """Keep lifecycle tests independent of the evolving product backlog."""
    from agent.repo_engine.repo_plan import save_repo_plan
    save_repo_plan(root, {
        "repo_schema_version": 3, "repo_plan_id": "plan-fixture",
        "repo_plan_revision": 1, "repo_initiative": "initiative-fixture",
        "repo_work_item": "work-item-fixture",
        "repo_tasks": [
            {"repo_id": "goal-serving", "repo_title": "Synthetic parent",
             "repo_task_kind": "coordination", "repo_acceptance": ["check:integrated"],
             "repo_owner": "project", "repo_risk": "component", "repo_shell_profile": "default"},
            {"repo_id": "task-w4a16-route", "repo_title": "Synthetic execution leaf",
             "repo_parent_task_id": "goal-serving", "repo_task_kind": "execution",
             "repo_scope": ["runtime/"], "repo_outcome": "Checked fixture result",
             "repo_acceptance": ["check:unit"], "repo_owner": "runtime",
             "repo_risk": "component", "repo_shell_profile": "default"},
        ],
    })

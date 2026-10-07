"""Explicit synthetic self-check and human decisions for isolated test fixtures."""

import json
from pathlib import Path
from agent.repo_engine.repo_admission import (
    REPO_CONFORMANCE_CHECKS, repo_harness_digest, record_repo_self_check, review_repo_self_check,
)


def repo_fixture_self_check(root: Path, *, approve: bool = True, status: str = "passed") -> Path:
    report = root / "agent/agent_tmp/skill-tests/fixture/repo-report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    document = {"repo_status": status, "repo_mode": "quick", "repo_workspace": str(root.resolve()),
                "repo_project_mutation": False, "repo_harness_digest": repo_harness_digest(root),
                "repo_fixture": "synthetic test input; not a qualification result",
                "repo_checks": [{"repo_id": name, "repo_status": status, "repo_returncode": 0 if status == "passed" else 1}
                                for name in sorted(REPO_CONFORMANCE_CHECKS)]}
    report.write_text(json.dumps(document))
    record_repo_self_check(root, report)
    if approve:
        review_repo_self_check(root, repo_report_path=report, repo_decision="approve", repo_reviewer="simulated fixture human")
    return report

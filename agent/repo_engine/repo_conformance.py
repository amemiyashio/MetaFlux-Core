#!/usr/bin/env python3
"""Run deterministic MetaFlux Agent Harness conformance checks."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
from typing import Any, Sequence


from .repo_locks import RepoFileLock
from .repo_admission import repo_harness_digest, record_repo_self_check
from .repo_write_boundary import repo_boundary_command, repo_writable_path

def _nix(command: Sequence[str]) -> list[str]:
    return [
        "nix", "develop", ".", "--ignore-environment", "--keep", "HOME", "--keep", "USER",
        "--keep", "TMPDIR", "--keep", "TMP", "--keep", "TEMP", "--keep", "XDG_CACHE_HOME",
        "--command", *command,
    ]


def _run(root: Path, command: Sequence[str], *, timeout: int = 300) -> dict[str, Any]:
    bounded = repo_boundary_command(_nix(command), cwd=root)
    result = subprocess.run(
        bounded,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "repo_command": list(command),
        "repo_returncode": result.returncode,
        "repo_stdout": result.stdout,
        "repo_stdout_digest": hashlib.sha256(result.stdout.encode()).hexdigest(),
        "repo_stderr": result.stderr[-8000:],
    }


def _check(root: Path, report: dict[str, Any], name: str, command: Sequence[str], *, timeout: int = 300) -> bool:
    try:
        result = _run(root, command, timeout=timeout)
        passed = result["repo_returncode"] == 0
        result["repo_stdout"] = result["repo_stdout"][-8000:]
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        result = {"repo_command": list(command), "repo_returncode": 1, "repo_error": str(error)}
        passed = False
    result["repo_id"] = name
    result["repo_status"] = "passed" if passed else "failed"
    report["repo_checks"].append(result)
    return passed


def _inspect(root: Path, report: dict[str, Any]) -> bool:
    result = _run(root, ["python3", "-B", "agent/repo_entry/repo_agentctl.py", "--json", "inspect"])
    try:
        document = json.loads(result["repo_stdout"])
    except json.JSONDecodeError as error:
        document = {"repo_parse_error": str(error)}
    result["repo_id"] = "project-inspect"
    result["repo_document"] = document
    result["repo_status"] = "passed" if result["repo_returncode"] == 0 and document.get("repo_project_view") else "failed"
    report["repo_checks"].append(result)
    return result["repo_status"] == "passed"


def _worktree_check(root: Path, report: dict[str, Any]) -> bool:
    result = _run(root, ["git", "worktree", "list", "--porcelain"])
    paths = []
    for line in result["repo_stdout"].splitlines():
        if line.startswith("worktree "):
            paths.append(str(Path(line.removeprefix("worktree ")).resolve()))
    result["repo_id"] = "worktree-boundary"
    result["repo_worktrees"] = paths
    boundary = root.resolve()
    result["repo_status"] = "passed" if result["repo_returncode"] == 0 and all(Path(path).is_relative_to(boundary) for path in paths) else "failed"
    report["repo_checks"].append(result)
    return result["repo_status"] == "passed"


def _project_snapshot(root: Path) -> dict[str, Any]:
    commands = [
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        ["git", "diff", "--no-ext-diff", "--binary", "HEAD"],
        ["git", "diff", "--no-ext-diff", "--binary", "--cached", "HEAD"],
        ["git", "rev-parse", "HEAD"],
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
    ]
    results = [_run(root, command, timeout=120) for command in commands]
    untracked = {}
    for name in results[-1]["repo_stdout"].split("\0"):
        if name:
            path = root / name
            content = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
            untracked[name] = [path.lstat().st_mode, hashlib.sha256(content).hexdigest()]
    content = {"repo_git_digests": [result["repo_stdout_digest"] for result in results],
               "repo_untracked": untracked}
    return {
        "repo_status": "passed" if all(result["repo_returncode"] == 0 for result in results) else "failed",
        "repo_git_status": results[0]["repo_stdout"],
        "repo_content_digest": hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest(),
    }


def run_repo_conformance(root: Path, *, full: bool = False) -> dict[str, Any]:
    root = repo_writable_path(root).resolve()
    with RepoFileLock(root / "agent/agent_tmp/harness/.self-check.lock", repo_timeout_seconds=0):
        return _run_conformance(root, full=full)


def _run_conformance(root: Path, *, full: bool) -> dict[str, Any]:
    root = repo_writable_path(root).resolve()
    harness_digest = repo_harness_digest(root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    report_dir = repo_writable_path(root / "agent/agent_tmp/skill-tests" / run_id, root=root)
    report_dir.mkdir(parents=True, exist_ok=True)
    record_repo_self_check(root, report_dir / "repo-report.json")
    report: dict[str, Any] = {
        "repo_status": "failed",
        "repo_gate_status": "awaiting-human-review",
        "repo_harness_digest": harness_digest,
        "repo_project_mutation": False,
        "repo_next_action": "review",
        "repo_skill": "repo-agent-conformance",
        "repo_mode": "full" if full else "quick",
        "repo_workspace": str(root),
        "repo_report_path": str(report_dir / "repo-report.json"),
        "repo_checks": [],
    }
    initial_status = _project_snapshot(root)
    report["repo_initial_project_snapshot"] = initial_status

    checks: list[tuple[str, Sequence[str], int]] = [
        ("project-inspect", ("python3", "-B", "agent/repo_entry/repo_agentctl.py", "--json", "inspect"), 120),
        ("compileall", ("python3", "-B", "-m", "compileall", "-q", "-x", "/(agent_tmp|__pycache__)/", "agent"), 180),
        ("python-tests", ("python3", "-B", "-m", "unittest", "discover", "-s", "agent/repo_tests", "-p", "repo_test_*.py"), 600),
        ("recursive-rehearsal", ("python3", "-B", "-m", "agent.repo_engine.repo_rehearsal"), 900),
    ]
    if full:
        checks.extend([
            ("configure-architecture", ("cmake", "--preset", "dev"), 300),
            ("architecture-ctest", ("ctest", "--test-dir", "tmp/build/dev", "-R", "^metaflux\\.architecture\\.", "--output-on-failure", "-j", "2"), 900),
        ])

    inspect_ok = _inspect(root, report)
    worktree_ok = _worktree_check(root, report)
    ok = inspect_ok and worktree_ok
    for name, command, timeout in checks[1:]:  # inspect and worktree were recorded above
        if not _check(root, report, name, command, timeout=timeout):
            ok = False
            if not full:
                break
    final_status = _project_snapshot(root)
    report["repo_final_project_snapshot"] = final_status
    status_known = initial_status["repo_status"] == "passed" and final_status["repo_status"] == "passed"
    report["repo_project_mutation"] = not status_known or initial_status["repo_content_digest"] != final_status["repo_content_digest"]
    mutation_check = {
        "repo_id": "project-mutation",
        "repo_status": "passed" if not report["repo_project_mutation"] else "failed",
        "repo_returncode": 0 if not report["repo_project_mutation"] else 1,
        "repo_initial_digest": initial_status["repo_content_digest"],
        "repo_final_digest": final_status["repo_content_digest"],
    }
    report["repo_checks"].append(mutation_check)
    if report["repo_project_mutation"] or repo_harness_digest(root) != harness_digest:
        ok = False
    report["repo_status"] = "passed" if ok else "failed"
    report["repo_gate_status"] = "awaiting-human-review" if ok else "self-check-required"
    report["repo_next_action"] = "review" if ok else "self-check"
    report_path = report_dir / "repo-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    gate = record_repo_self_check(root, report_path)
    if report["repo_gate_status"] != gate["repo_gate_status"] or report["repo_next_action"] != gate["repo_next_action"]:
        report["repo_gate_status"] = gate["repo_gate_status"]
        report["repo_next_action"] = gate["repo_next_action"]
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        gate = record_repo_self_check(root, report_path)
    report["repo_gate_status"] = gate["repo_gate_status"]
    report["repo_next_action"] = gate["repo_next_action"]
    return report

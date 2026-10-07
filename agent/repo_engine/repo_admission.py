"""One repository lifecycle gate: rehearsal, human review, then product work."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from .repo_locks import RepoFileLock
from .repo_write_boundary import repo_writable_path

REPO_CONFORMANCE_CHECKS = frozenset({
    "project-inspect", "worktree-boundary", "contract-tests", "write-boundary-tests",
    "compileall", "python-tests", "recursive-rehearsal", "project-mutation",
})


class RepoAdmissionError(ValueError):
    """Project work needs a current passed rehearsal and explicit human review."""


def repo_harness_digest(root: Path) -> str:
    """Bind review to harness policy and Nix inputs, excluding product progress."""
    paths = set()
    for directory in ("agent", ".agents/skills/repo-agent-conformance", "nix"):
        for directory_path, directories, files in os.walk(root / directory, followlinks=False):
            directories[:] = [name for name in directories if name not in {"agent_tmp", "__pycache__"}]
            for name in files:
                if name != "repo-plan.json":
                    paths.add(Path(directory_path) / name)
    for name in ("AGENTS.md", "flake.nix", "flake.lock", ".codex/config.toml", ".codex/hooks.json", ".claude/settings.json", "tests/architecture/registration.cmake"):
        if (root / name).exists():
            paths.add(root / name)
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        content = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        digest.update(json.dumps([relative, path.lstat().st_mode, hashlib.sha256(content).hexdigest()]).encode())
    return digest.hexdigest()


def _gate_path(root: Path) -> Path:
    return repo_writable_path(root / "agent/agent_tmp/harness/repo-admission.json", root=root)


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_report(root: Path, report: Mapping[str, Any]) -> None:
    if report.get("repo_mode") not in {"quick", "full"}:
        raise RepoAdmissionError("self-check report has an invalid mode")
    checks = report.get("repo_checks", [])
    if not isinstance(checks, list) or not checks or not all(isinstance(check, dict) for check in checks):
        raise RepoAdmissionError("self-check report has no valid checks")
    required = REPO_CONFORMANCE_CHECKS | ({"configure-architecture", "architecture-ctest"} if report.get("repo_mode") == "full" else set())
    if report.get("repo_status") != "passed" or report.get("repo_project_mutation") is not False:
        raise RepoAdmissionError("self-check failed or changed product files")
    if not required.issubset({check.get("repo_id") for check in checks}) or any(check.get("repo_status") != "passed" or check.get("repo_returncode") != 0 for check in checks):
        raise RepoAdmissionError("self-check report has failed or missing checks")
    if report.get("repo_workspace") != str(root) or report.get("repo_harness_digest") != repo_harness_digest(root):
        raise RepoAdmissionError("self-check workspace or harness inputs have changed")


def record_repo_self_check(root: Path, report_path: Path) -> dict[str, Any]:
    """Called by the conformance runner; a new run always clears prior review."""
    root = root.resolve()
    path = repo_writable_path(report_path, root=root)
    if not path.is_relative_to(root / "agent/agent_tmp/skill-tests"):
        raise RepoAdmissionError("self-check reports belong under agent/agent_tmp/skill-tests")
    gate = {"repo_schema_version": 1, "repo_report_path": str(path),
            "repo_report_digest": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
            "repo_review": None}
    target = _gate_path(root)
    with RepoFileLock(target.with_suffix(".lock")):
        _write(target, gate)
    return inspect_repo_admission(root)


def inspect_repo_admission(root: Path) -> dict[str, Any]:
    root = root.resolve()
    gate = _read(_gate_path(root))
    result = {"repo_gate_status": "self-check-required", "repo_next_action": "self-check",
              "repo_report_path": gate.get("repo_report_path"), "repo_review": gate.get("repo_review")}
    if not gate:
        result["repo_reason"] = "No self-check has been recorded for this workspace."
        return result
    try:
        path = repo_writable_path(gate["repo_report_path"], root=root)
        if not path.is_relative_to(root / "agent/agent_tmp/skill-tests"):
            raise RepoAdmissionError("invalid self-check report location")
        if not path.is_file():
            raise RepoAdmissionError("Self-check has not produced a report yet.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != gate.get("repo_report_digest"):
            raise RepoAdmissionError("self-check report changed after it was recorded")
        _validate_report(root, _read(path))
        review = gate.get("repo_review")
        if review is not None:
            if not isinstance(review, dict) or review.get("repo_decision") != "approve":
                raise RepoAdmissionError("human review rejected this rehearsal")
            result.update(repo_gate_status="approved", repo_next_action="run")
        else:
            result.update(repo_gate_status="awaiting-human-review", repo_next_action="review")
    except (KeyError, OSError, ValueError, TypeError) as error:
        result["repo_reason"] = str(error)
    return result


def review_repo_self_check(root: Path, *, repo_report_path: Path, repo_decision: str, repo_reviewer: str) -> dict[str, Any]:
    """Record a human decision for the exact current report, never claim work."""
    if repo_decision not in {"approve", "reject"} or not repo_reviewer.strip():
        raise RepoAdmissionError("review requires approve/reject and a named human reviewer")
    root = root.resolve()
    target = _gate_path(root)
    with RepoFileLock(target.with_suffix(".lock")):
        current = inspect_repo_admission(root)
        if current["repo_gate_status"] != "awaiting-human-review":
            raise RepoAdmissionError("review requires a current passed self-check awaiting human review")
        path = repo_writable_path(repo_report_path, root=root)
        if str(path) != current["repo_report_path"]:
            raise RepoAdmissionError("review must name the current exact self-check report")
        gate = _read(target)
        gate["repo_review"] = {"repo_decision": repo_decision, "repo_reviewer": repo_reviewer,
                               "repo_reviewed_at": datetime.now(timezone.utc).isoformat()}
        _write(target, gate)
    return inspect_repo_admission(root)


def require_repo_admission(root: Path) -> None:
    gate = inspect_repo_admission(root)
    if gate["repo_gate_status"] != "approved":
        raise RepoAdmissionError(gate.get("repo_reason", "Human review is pending."))

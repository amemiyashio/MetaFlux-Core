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
    "project-inspect", "worktree-boundary",
    "compileall", "python-tests", "recursive-rehearsal", "project-mutation",
})

# Formal acceptance and its existing shared test helpers remain execution inputs.
# Keep this set in step with the reviewed CTest registration and module imports.
REPO_ACCEPTANCE_TEST_FILES = frozenset({
    "agent/repo_tests/repo_core/repo_test_measurements.py",
    "agent/repo_tests/repo_core/repo_test_route.py",
    "tests/architecture/test_module_layout.py",
    "tests/architecture/test_layer_boundaries.py",
    "tests/architecture/worker_lifetime.cpp",
    "runtime/session/tests/providers.cpp",
    "runtime/session/tests/CMakeLists.txt",
    "runtime/assembly/tests/backend_fixture.c",
    "runtime/assembly/tests/plugin_loader.cpp",
    "runtime/assembly/tests/sdk.py",
    "runtime/assembly/tests/CMakeLists.txt",
    "compute/targets/amd/rdna3/worker/tests/worker_access.hpp",
    "runtime/execution/tests/execution_test.c",
    "tests/architecture/compute_semantics.cpp",
    "compiler/core/tests/CMakeLists.txt",
    "tests/architecture/execution_modules.cpp",
    "tests/architecture/registered_compute.cpp",
    "execution/amd/kfd/tests/test_kernel_fixture.hpp",
    "execution/amd/kfd/core/tests/core_test.c",
    "compute/targets/amd/rdna3/dispatch/tests/dispatch_test.c",
    "tools/check-component-graph.py",
    "cmake/MetaFluxComponentGraph.cmake",
})


class RepoAdmissionError(ValueError):
    """Project work needs a current passed rehearsal and explicit human review."""


def repo_harness_digest(root: Path) -> str:
    """Bind review to execution and policy inputs, including acceptance tests."""
    paths = set()
    for directory in ("agent", ".agents/skills/repo-agent-conformance", "nix"):
        for directory_path, directories, files in os.walk(root / directory, followlinks=False):
            directories[:] = [name for name in directories if name not in {"agent_tmp", "__pycache__"}]
            for name in files:
                path = Path(directory_path) / name
                relative = path.relative_to(root).as_posix()
                if relative in {"agent/repo-goal.json", "agent/repo_project/repo-plan.json"}:
                    continue
                if name == "repo-readme.md":
                    continue  # Explanatory READMEs; protocol/constraints/Skill remain reviewed.
                if (relative.startswith("agent/repo_tests/") and name.startswith("repo_test_")
                    and name.endswith(".py") and relative not in REPO_ACCEPTANCE_TEST_FILES):
                    continue  # Development regressions still run in every self-check.
                paths.add(path)
    for name in ("AGENTS.md", "flake.nix", "flake.lock", ".codex/config.toml", ".codex/hooks.json", ".claude/settings.json", ".zcode/config.json", ".githooks/pre-commit", "tests/architecture/registration.cmake"):
        if (root / name).exists():
            paths.add(root / name)
    paths.update(root / name for name in REPO_ACCEPTANCE_TEST_FILES if (root / name).exists())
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
    """Update health; retain only an explicit review of this same content version."""
    root = root.resolve()
    path = repo_writable_path(report_path, root=root)
    if not path.is_relative_to(root / "agent/agent_tmp/skill-tests"):
        raise RepoAdmissionError("self-check reports belong under agent/agent_tmp/skill-tests")
    gate = {"repo_schema_version": 2, "repo_report_path": str(path),
            "repo_report_digest": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
            "repo_review": None}
    target = _gate_path(root)
    with RepoFileLock(target.with_suffix(".lock")):
        previous = _read(target)
        review = previous.get("repo_review")
        if previous.get("repo_schema_version") == 1:
            archive = repo_writable_path(root / "agent/agent_tmp/diagnostics/repo-admission-v1.json", root=root)
            if not archive.exists():
                _write(archive, previous)
        if review is not None:
            try:
                _validate_review(root, review)
                gate["repo_review"] = review
            except (OSError, ValueError, KeyError, TypeError):
                gate["repo_review"] = None
        _write(target, gate)
    return inspect_repo_admission(root)


def _validate_review(root: Path, review: Mapping[str, Any]) -> None:
    if (not isinstance(review, dict) or review.get("repo_decision") != "approve"
        or not isinstance(review.get("repo_reviewer"), str) or not review["repo_reviewer"].strip()
        or not isinstance(review.get("repo_reviewed_at"), str) or not review["repo_reviewed_at"].strip()
        or review.get("repo_harness_digest") != repo_harness_digest(root)):
        raise RepoAdmissionError("human review is absent, rejected, or bound to different harness inputs")
    approved = repo_writable_path(review["repo_report_path"], root=root)
    if not approved.is_relative_to(root / "agent/agent_tmp/skill-tests"):
        raise RepoAdmissionError("approved report is outside the self-check directory")
    if hashlib.sha256(approved.read_bytes()).hexdigest() != review["repo_report_digest"]:
        raise RepoAdmissionError("approved report changed after human review")
    _validate_report(root, _read(approved))
    grants = review.get("repo_path_grants", [])
    if not isinstance(grants, list) or any(
        not isinstance(grant, dict) or not isinstance(grant.get("repo_path"), str)
        or not Path(grant["repo_path"]).is_absolute() or Path(grant["repo_path"]).is_relative_to(root)
        or grant.get("repo_access") not in {"read", "write"}
        or not isinstance(grant.get("repo_reason"), str) or not grant["repo_reason"].strip()
        for grant in grants
    ):
        raise RepoAdmissionError("invalid reviewed path grants")


def inspect_repo_admission(root: Path) -> dict[str, Any]:
    root = root.resolve()
    gate = _read(_gate_path(root))
    result = {"repo_gate_status": "self-check-required", "repo_next_action": "self-check",
              "repo_report_path": gate.get("repo_report_path"), "repo_review": gate.get("repo_review")}
    if not gate:
        result["repo_reason"] = "No self-check has been recorded for this workspace."
        return result
    try:
        if gate.get("repo_schema_version") != 2:
            raise RepoAdmissionError("admission record requires a new self-check after schema migration")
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
            _validate_review(root, review)
            result.update(repo_gate_status="approved", repo_next_action="run")
            result["repo_approved_report_path"] = review["repo_report_path"]
        else:
            result.update(repo_gate_status="awaiting-human-review", repo_next_action="review")
    except (KeyError, OSError, ValueError, TypeError) as error:
        result["repo_reason"] = str(error)
    return result


def review_repo_self_check(root: Path, *, repo_report_path: Path, repo_decision: str, repo_reviewer: str,
                          repo_paths: tuple[str, ...] = (), repo_access: str = "read",
                          repo_reason: str = "", repo_revoke_paths: tuple[str, ...] = ()) -> dict[str, Any]:
    """Record a human decision for the exact current report, never claim work."""
    if repo_decision not in {"approve", "reject"} or not repo_reviewer.strip():
        raise RepoAdmissionError("review requires approve/reject and a named human reviewer")
    root = root.resolve()
    target = _gate_path(root)
    with RepoFileLock(target.with_suffix(".lock")):
        current = inspect_repo_admission(root)
        path_decision = bool(repo_paths or repo_revoke_paths)
        if current["repo_gate_status"] != "awaiting-human-review" and not (
            path_decision and current["repo_gate_status"] == "approved"
        ):
            raise RepoAdmissionError("review requires a current passed self-check awaiting human review")
        path = repo_writable_path(repo_report_path, root=root)
        if str(path) != current["repo_report_path"]:
            raise RepoAdmissionError("review must name the current exact self-check report")
        gate = _read(target)
        grants = list((gate.get("repo_review") or {}).get("repo_path_grants", []))
        if path_decision and (repo_decision != "approve" or repo_access not in {"read", "write"}
                              or not repo_reason.strip()):
            raise RepoAdmissionError("path review requires approve, read/write access and a purpose")
        if any(not Path(name).is_absolute() for name in repo_revoke_paths):
            raise RepoAdmissionError("revoked path must be an absolute directory")
        revoked = {str(Path(name).resolve()) for name in repo_revoke_paths}
        revoked.update(os.path.abspath(name) for name in repo_revoke_paths)
        grants = [grant for grant in grants if grant["repo_path"] not in revoked]
        for name in repo_paths:
            directory = Path(name).resolve(strict=True)
            if not Path(name).is_absolute() or not directory.is_dir() or directory.is_relative_to(root):
                raise RepoAdmissionError("reviewed path must be an absolute existing external directory")
            grants = [grant for grant in grants if grant["repo_path"] != str(directory)]
            grants.append({"repo_path": str(directory), "repo_access": repo_access, "repo_reason": repo_reason.strip()})
        gate["repo_review"] = {"repo_decision": repo_decision, "repo_reviewer": repo_reviewer,
                               "repo_reviewed_at": datetime.now(timezone.utc).isoformat(),
                               "repo_harness_digest": repo_harness_digest(root),
                               "repo_report_path": str(path), "repo_report_digest": gate["repo_report_digest"]}
        if grants and repo_decision == "approve":
            gate["repo_review"]["repo_path_grants"] = grants
        _write(target, gate)
    return inspect_repo_admission(root)


def require_repo_admission(root: Path) -> None:
    gate = inspect_repo_admission(root)
    if gate["repo_gate_status"] != "approved":
        raise RepoAdmissionError(gate.get("repo_reason", "Human review is pending."))

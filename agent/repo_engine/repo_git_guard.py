"""Read-only Git boundary repo_checks used by delivery."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Iterable


class RepoGitGuardError(RuntimeError):
    """Raised when a delivery boundary cannot be established."""


REPO_CONTROL_PATHS = frozenset({"agent/repo-goal.json", "agent/repo_project/repo-plan.json"})


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RepoGitGuardError(result.stderr.strip() or "git command repo_failed")
    return result.stdout


def _git_names(root: Path, *args: str) -> list[str]:
    """Return NUL-delimited Git path output without losing unusual filenames."""

    result = subprocess.run(["git", *args, "-z"], cwd=root, capture_output=True, text=False, check=False)
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise RepoGitGuardError(message or "git command repo_failed")
    return [item.decode("utf-8", errors="surrogateescape") for item in result.stdout.split(b"\0") if item]


def repo_head(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD").strip()


def _repo_status_paths(root: Path) -> list[str]:
    output = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    paths: list[str] = []
    for line in output.splitlines():
        if not line:
            continue
        value = line[3:]
        if " -> " in value:
            old, new = value.split(" -> ", 1)
            paths.extend((old, new))
            continue
        # Harness runtime state lives under an ignored directory and is not a product change.
        if value == "agent/agent_tmp/harness" or value.startswith("agent/agent_tmp/harness/"):
            continue
        paths.append(value)
    return sorted(set(paths))


def repo_changed_paths(root: Path) -> list[str]:
    """Return product paths changed by the task, excluding harness control data."""

    return [path for path in _repo_status_paths(root) if path not in REPO_CONTROL_PATHS]


def repo_control_changed_paths(root: Path) -> list[str]:
    """Return changed canonical plan/Goal paths managed by the harness."""

    return [path for path in _repo_status_paths(root) if path in REPO_CONTROL_PATHS]


def repo_task_changed_paths(root: Path, base_revision: str) -> list[str]:
    """Include committed and uncommitted paths, including worker control edits."""

    committed = _git_names(root, "diff", "--name-only", base_revision, "HEAD")
    return sorted(set(committed + _repo_status_paths(root)))


def repo_within_scope(paths: Iterable[str], repo_scope: Iterable[str]) -> bool:
    scopes = tuple(repo_scope)
    if not scopes:
        return True
    if any(item in {"", ".", "./"} for item in scopes):
        return True
    return all(any(path == item or path.startswith(item.rstrip("/") + "/") for item in scopes) for path in paths)


def repo_snapshot(root: Path) -> dict[str, object]:
    repo_status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    diff = _git(
        root,
        "diff",
        "HEAD",
        "--binary",
        "--",
        ".",
        *[f":(exclude){path}" for path in REPO_CONTROL_PATHS],
    )
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    untracked_payload = bytearray()
    for name in (item for item in untracked.split("\0") if item):
        path = root / name
        if path.is_file():
            encoded_name = name.encode("utf-8")
            untracked_payload.extend(len(encoded_name).to_bytes(4, "big"))
            untracked_payload.extend(encoded_name)
            data = path.read_bytes()
            untracked_payload.extend(len(data).to_bytes(8, "big"))
            untracked_payload.extend(data)
    return {
        "repo_head_revision": repo_head(root),
        "repo_changed_paths": repo_changed_paths(root),
        "repo_content_digest": hashlib.sha256(diff.encode("utf-8") + bytes(untracked_payload)).hexdigest(),
        "clean": not bool(repo_status.strip()),
    }


def validate_repo_scope(root: Path, repo_scope: Iterable[str]) -> list[str]:
    paths = repo_changed_paths(root)
    if not repo_within_scope(paths, repo_scope):
        raise RepoGitGuardError("changed paths exceed the task repo_scope: " + ", ".join(paths))
    return paths


def commit_repo_paths(root: Path, paths: Iterable[str], *, message: str) -> str:
    """Create one commit containing exactly the already observed changed paths.

    The caller performs repo_scope and repo_evidence validation before invoking this
    boundary. Existing staged changes are accepted only when they belong to
    the same observed path set; unrelated staged paths therefore cannot be
    smuggled into a delivery.
    """

    selected = sorted(set(str(path) for path in paths if str(path)))
    if not selected:
        raise RepoGitGuardError("no changed paths are available for a commit")
    observed = set(_repo_status_paths(root))
    missing = sorted(set(selected) - observed)
    if missing:
        raise RepoGitGuardError("commit paths changed after validation: " + ", ".join(missing))
    _git(root, "add", "--all", "--", *selected)
    staged = sorted(set(_git_names(root, "diff", "--cached", "--name-only")))
    if staged != selected:
        raise RepoGitGuardError(
            "staged paths do not match the delivery set: "
            + ", ".join(staged or ["<none>"])
        )
    _git(root, "commit", "--message", message)
    return repo_head(root)

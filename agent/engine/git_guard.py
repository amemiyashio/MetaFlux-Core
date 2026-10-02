"""Read-only Git boundary checks used by delivery."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Iterable


class GitGuardError(RuntimeError):
    """Raised when a delivery boundary cannot be established."""


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode:
        raise GitGuardError(result.stderr.strip() or "git command failed")
    return result.stdout


def _git_names(root: Path, *args: str) -> list[str]:
    """Return NUL-delimited Git path output without losing unusual filenames."""

    result = subprocess.run(["git", *args, "-z"], cwd=root, capture_output=True, text=False, check=False)
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise GitGuardError(message or "git command failed")
    return [item.decode("utf-8", errors="surrogateescape") for item in result.stdout.split(b"\0") if item]


def head(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD").strip()


def changed_paths(root: Path) -> list[str]:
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
        if value == "agent/tmp/harness" or value.startswith("agent/tmp/harness/"):
            continue
        paths.append(value)
    return sorted(set(paths))


def within_scope(paths: Iterable[str], scope: Iterable[str]) -> bool:
    scopes = tuple(scope)
    if not scopes:
        return True
    if any(item in {"", ".", "./"} for item in scopes):
        return True
    return all(any(path == item or path.startswith(item.rstrip("/") + "/") for item in scopes) for path in paths)


def snapshot(root: Path) -> dict[str, object]:
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    diff = _git(root, "diff", "HEAD", "--binary")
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
        "head_revision": head(root),
        "changed_paths": changed_paths(root),
        "content_digest": hashlib.sha256(diff.encode("utf-8") + bytes(untracked_payload)).hexdigest(),
        "clean": not bool(status.strip()),
    }


def validate_scope(root: Path, scope: Iterable[str]) -> list[str]:
    paths = changed_paths(root)
    if not within_scope(paths, scope):
        raise GitGuardError("changed paths exceed the task scope: " + ", ".join(paths))
    return paths


def commit_paths(root: Path, paths: Iterable[str], *, message: str) -> str:
    """Create one commit containing exactly the already observed changed paths.

    The caller performs scope and evidence validation before invoking this
    boundary. Existing staged changes are accepted only when they belong to
    the same observed path set; unrelated staged paths therefore cannot be
    smuggled into a delivery.
    """

    selected = sorted(set(str(path) for path in paths if str(path)))
    if not selected:
        raise GitGuardError("no changed paths are available for a commit")
    observed = set(changed_paths(root))
    missing = sorted(set(selected) - observed)
    if missing:
        raise GitGuardError("commit paths changed after validation: " + ", ".join(missing))
    _git(root, "add", "--all", "--", *selected)
    staged = sorted(set(_git_names(root, "diff", "--cached", "--name-only")))
    if staged != selected:
        raise GitGuardError(
            "staged paths do not match the delivery set: "
            + ", ".join(staged or ["<none>"])
        )
    _git(root, "commit", "--message", message)
    return head(root)

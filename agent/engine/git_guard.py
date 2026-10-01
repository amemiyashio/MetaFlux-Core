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
            value = value.split(" -> ", 1)[1]
        # Harness receipts live under ignored runtime state and are not product changes.
        if value == "agent/tmp/harness" or value.startswith("agent/tmp/harness/"):
            continue
        paths.append(value)
    return sorted(set(paths))


def within_scope(paths: Iterable[str], scope: Iterable[str]) -> bool:
    scopes = tuple(scope)
    if not scopes:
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

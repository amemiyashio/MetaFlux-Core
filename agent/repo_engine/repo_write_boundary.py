"""Repository-only writes, enforced by a read-only outer mount namespace."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Sequence


def _workspace() -> Path:
    source = Path(__file__).resolve().parents[2]
    if (source / ".git").is_file():
        result = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=source, capture_output=True, text=True, check=True)
        common = Path(result.stdout.strip()).resolve(strict=True)
        # Internal worktrees share the containing repository's Git metadata.
        # An external sibling worktree never widens the allowed workspace.
        if common.name != ".git" or not source.is_relative_to(common.parent):
            raise ValueError("worktree is outside its repository workspace")
        return common.parent
    return source


REPO_WORKSPACE = _workspace()


class RepoWriteBoundaryError(ValueError):
    """A write target or execution context escapes the project workspace."""


def repo_writable_path(path: str | Path, *, root: str | Path = REPO_WORKSPACE) -> Path:
    """Resolve existing symlinks before authorizing even a not-yet-created path."""
    boundary = Path(root).resolve(strict=True)
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else boundary / candidate).resolve()
    if not resolved.is_relative_to(boundary):
        raise RepoWriteBoundaryError(f"write outside repository workspace: {path}")
    return resolved


def repo_boundary_command(command: Sequence[str], *, cwd: str | Path = REPO_WORKSPACE) -> list[str]:
    """Keep dependencies readable; grant filesystem writes only inside this repo.

    The private /proc and /dev are namespace-local kernel filesystems, not host
    scratch directories. There is deliberately no writable host /tmp or HOME,
    no optional fallback, and no environment flag that disables this boundary.
    """
    directory = repo_writable_path(cwd)
    if not directory.is_dir():
        raise RepoWriteBoundaryError(f"working directory does not exist: {directory}")
    if not command or not all(isinstance(item, str) and item for item in command):
        raise RepoWriteBoundaryError("expected a non-empty command argv")
    executable = shutil.which("bwrap")
    if executable is None and Path("/usr/bin/bwrap").is_file():
        executable = "/usr/bin/bwrap"
    if executable is None:
        raise RepoWriteBoundaryError("mandatory bubblewrap runtime is missing")
    runtime = repo_writable_path(REPO_WORKSPACE / "agent/agent_tmp")
    temp = repo_writable_path(runtime / "tmp")
    cache = repo_writable_path(runtime / "cache")
    temp.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return [
        executable, "--die-with-parent", "--unshare-user", "--unshare-pid",
        "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL",
        "--ro-bind", "/", "/", "--bind", str(REPO_WORKSPACE), str(REPO_WORKSPACE),
        "--proc", "/proc", "--dev", "/dev",
        "--dev-bind-try", "/dev/kfd", "/dev/kfd",
        "--dev-bind-try", "/dev/dri", "/dev/dri",
        "--chdir", str(directory),
        "--setenv", "TMPDIR", str(temp), "--setenv", "TMP", str(temp),
        "--setenv", "TEMP", str(temp), "--setenv", "XDG_CACHE_HOME", str(cache),
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--", *command,
    ]


def repo_boundary_active() -> bool:
    """Check kernel mount flags rather than trusting a caller-supplied env flag."""
    mounts = {}
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        mount = fields[4].replace("\\040", " ").replace("\\134", "\\")
        mounts[mount] = set(fields[5].split(","))
        path = Path(mount)
        if "rw" in mounts[mount] and not (
            path.is_relative_to(REPO_WORKSPACE)
            or path.is_relative_to("/proc")
            or path.is_relative_to("/dev")
        ):
            return False
    return "ro" in mounts.get("/", set()) and "rw" in mounts.get(str(REPO_WORKSPACE), set())


def repo_guard_entry(command: Sequence[str]) -> None:
    """Re-execute CLI entries inside the mandatory boundary before mutation."""
    if not repo_boundary_active():
        argv = repo_boundary_command(command, cwd=Path.cwd())
        os.execv(argv[0], argv)


__all__ = ["REPO_WORKSPACE", "RepoWriteBoundaryError", "repo_writable_path", "repo_boundary_command", "repo_boundary_active", "repo_guard_entry"]

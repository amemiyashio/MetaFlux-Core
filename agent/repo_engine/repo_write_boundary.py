"""Repository path policy and direct command execution context."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Sequence


def _workspace() -> Path:
    source = Path(__file__).resolve().parents[2]
    if (source / ".git").is_file():
        environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        result = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=source, env=environment, capture_output=True, text=True, check=True)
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


def repo_hook_applies(cwd: str | Path, *, root: str | Path = REPO_WORKSPACE) -> bool:
    """Host hooks apply only inside this workspace and its Git common directory."""
    boundary = Path(root).resolve()
    directory = Path(cwd).resolve()
    if not directory.is_relative_to(boundary) or not directory.is_dir():
        return False
    # Git hooks inherit repository overrides. Discover ownership from the actual
    # directory, not from another repository's GIT_DIR or GIT_WORK_TREE.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        env=environment, capture_output=True, text=True, check=False,
    )
    return result.returncode == 0 and Path(result.stdout.strip()).resolve() == (boundary / ".git").resolve()


def repo_writable_path(path: str | Path, *, root: str | Path = REPO_WORKSPACE) -> Path:
    """Resolve existing symlinks before authorizing even a not-yet-created path."""
    boundary = Path(root).resolve(strict=True)
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else boundary / candidate).resolve()
    if not resolved.is_relative_to(boundary):
        raise RepoWriteBoundaryError(f"write outside repository workspace: {path}")
    return resolved


def _runtime_environment() -> dict[str, str]:
    runtime = repo_writable_path(REPO_WORKSPACE / "agent/agent_tmp")
    temp = repo_writable_path(runtime / "tmp")
    cache = repo_writable_path(runtime / "cache")
    temp.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return {"TMPDIR": str(temp), "TMP": str(temp), "TEMP": str(temp),
            "XDG_CACHE_HOME": str(cache), "PYTHONDONTWRITEBYTECODE": "1"}


def repo_boundary_command(command: Sequence[str], *, cwd: str | Path = REPO_WORKSPACE) -> list[str]:
    """Validate cwd and supply local scratch paths; execute without isolation.

    Native write targets and harness output paths use repo_writable_path.
    Literal command paths use the same preflight as host hooks. Computed paths
    and script-internal accesses remain the executing Agent's rule obligation;
    this launcher does not intercept arbitrary subprocess writes.
    """
    from .repo_access import repo_access_path
    directory = repo_access_path(cwd)
    if not directory.is_dir():
        raise RepoWriteBoundaryError(f"working directory does not exist: {directory}")
    if not command or not all(isinstance(item, str) and item for item in command):
        raise RepoWriteBoundaryError("expected a non-empty command argv")
    from .repo_command_paths import repo_check_command_paths
    repo_check_command_paths(command, cwd=directory)
    executable = shutil.which("env")
    if executable is None:
        raise RepoWriteBoundaryError("command environment utility is missing")
    environment = _runtime_environment()
    return [executable, "--chdir", str(directory), "--",
            *(f"{key}={value}" for key, value in environment.items()), *command]


def repo_prepare_execution() -> None:
    """Validate a direct CLI's cwd and set repository-local scratch paths."""
    from .repo_access import repo_access_path
    repo_access_path(Path.cwd())
    os.environ.update(_runtime_environment())


__all__ = ["REPO_WORKSPACE", "RepoWriteBoundaryError", "repo_hook_applies", "repo_writable_path", "repo_boundary_command", "repo_prepare_execution"]

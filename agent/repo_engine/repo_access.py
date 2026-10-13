"""Project read-only directories and explicit human grants for external access."""
from __future__ import annotations

import json
from pathlib import Path
from .repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError


def _read_only_directories(root: Path) -> tuple[Path, ...]:
    profile = root / "agent/repo_project/repo-profile.json"
    if not profile.exists():
        return ()
    try:
        document = json.loads(profile.read_text())
        directories = document.get("repo_read_only_directories", [])
        if not isinstance(directories, list) or any(
            not isinstance(name, str) or not Path(name).is_absolute()
            or ".." in Path(name).parts for name in directories
        ):
            raise ValueError("expected absolute directory paths")
        # Compare resolved targets against the approved literal directory. A
        # retargeted symlink must not silently expand this read-only scope.
        return tuple(Path(name) for name in directories)
    except (OSError, ValueError, AttributeError) as error:
        raise RepoWriteBoundaryError(f"invalid project read-only directories: {error}") from error


def _grants(root: Path) -> list[dict[str, str]]:
    from .repo_admission import inspect_repo_admission
    admission = inspect_repo_admission(root)
    if admission["repo_gate_status"] != "approved":
        return []
    return admission["repo_review"].get("repo_path_grants", [])


def repo_access_path(path: str | Path, *, repo_access: str = "read") -> Path:
    """Resolve tool paths; write grants include read access, read grants do not."""
    if repo_access not in {"read", "write"}:
        raise RepoWriteBoundaryError("expected read or write access")
    root = REPO_WORKSPACE.resolve(strict=True)
    target = Path(path)
    resolved = (target if target.is_absolute() else root / target).resolve()
    if resolved.is_relative_to(root):
        return resolved
    if repo_access == "read" and any(resolved.is_relative_to(directory) for directory in _read_only_directories(root)):
        return resolved
    for grant in _grants(root):
        # Stored paths are already canonical. Re-resolving them would silently
        # authorize a new location after an approved directory becomes a link.
        if resolved.is_relative_to(Path(grant["repo_path"])) and (repo_access == "read" or grant["repo_access"] == "write"):
            return resolved
    raise RepoWriteBoundaryError(f"external path requires explicit human {repo_access} approval: {resolved}")


def repo_tool_path(path: str | Path, *, repo_access: str = "read") -> Path:
    """File tools must leave admission mutations to self-check and review."""
    resolved = repo_access_path(path, repo_access=repo_access)
    if (repo_access == "write" and resolved.name == "repo-admission.json"
        and resolved.parent.name == "harness"):
        raise RepoWriteBoundaryError("permission records are written only by lifecycle self-check/review")
    return resolved


__all__ = ["repo_access_path", "repo_tool_path"]

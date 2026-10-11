"""Explicit human grants for tool access outside the repository."""
from __future__ import annotations

from pathlib import Path
from .repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError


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

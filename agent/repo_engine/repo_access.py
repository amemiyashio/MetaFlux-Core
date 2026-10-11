"""Explicit human grants for tool access outside the repository."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from .repo_locks import RepoFileLock
from .repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError, repo_writable_path


def _record_path(root: Path) -> Path:
    return repo_writable_path(root / "agent/agent_tmp/harness/repo-access.json", root=root)


def _grants(root: Path) -> list[dict[str, str]]:
    path = _record_path(root)
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text())
        grants = document["repo_grants"]
        if document["repo_workspace"] != str(root) or not isinstance(grants, list):
            raise ValueError("workspace or grants mismatch")
        for grant in grants:
            if (not isinstance(grant, dict) or not Path(grant["repo_path"]).is_absolute()
                    or grant["repo_access"] not in {"read", "write"}
                    or not grant["repo_reviewer"].strip() or not grant["repo_reason"].strip()):
                raise ValueError("invalid path grant")
        return grants
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RepoWriteBoundaryError(f"invalid external access record: {error}") from error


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


def repo_set_path_access(path: str | Path, *, repo_access: str | None,
                         repo_reviewer: str = "", repo_reason: str = "") -> dict:
    """Record an explicit human decision; callers must obtain it before granting."""
    root = REPO_WORKSPACE.resolve(strict=True)
    target = Path(path)
    target = target if target.is_absolute() else root / target
    resolved = target.resolve()
    if repo_access is not None:
        if repo_access not in {"read", "write"} or not repo_reviewer.strip() or not repo_reason.strip():
            raise RepoWriteBoundaryError("approval requires read/write access, a human reviewer and a purpose")
        if resolved.is_relative_to(root) or not resolved.is_dir():
            raise RepoWriteBoundaryError("approval target must be an existing external directory")
    record = _record_path(root)
    with RepoFileLock(record.with_suffix(".lock")):
        remove = {str(resolved), os.path.abspath(target)}
        grants = [grant for grant in _grants(root) if grant["repo_path"] not in remove]
        if repo_access is not None:
            grants.append({"repo_path": str(resolved), "repo_access": repo_access,
                           "repo_reviewer": repo_reviewer.strip(), "repo_reason": repo_reason.strip()})
        document = {"repo_workspace": str(root), "repo_grants": grants}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=record.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(document, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, record)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return document


__all__ = ["repo_access_path", "repo_set_path_access"]

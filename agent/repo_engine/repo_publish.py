"""Canonical repo_publication boundary.

The default transport uses the repository's configured Git push remote and
verifies the published branch.  A host may override it with a small JSON
transport configuration or an repo_argv based process for non-standard repo_publication
systems.  Every transport returns a receipt checked against the exact delivery
candidate before a published delivery identity is written.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any, Mapping

from .repo_delivery import RepoDeliveryIdentity
from .repo_write_boundary import repo_boundary_command, repo_writable_path


class RepoPublishError(RuntimeError):
    """Raised when a canonical repo_publication cannot be configured or verified."""


REPO_PROTOCOL = "metaflux.canonical-publish/v1"
REPO_TRANSPORT_ENV = "METAFLUX_CANONICAL_PUBLISH_TRANSPORT"
REPO_MAX_OUTPUT_BYTES = 1024 * 1024


def _json_digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _relative_path(root: Path, value: str, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise RepoPublishError(f"{field} must be a non-empty path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in PurePosixPath(value.replace("\\", "/")).parts:
        raise RepoPublishError(f"{field} must stay inside the repository")
    return root / candidate


@dataclass(frozen=True)
class RepoPublishTransport:
    """Validated Git or host transport configuration."""

    repo_transport_id: str
    repo_kind: str
    repo_argv: tuple[str, ...] = ()
    repo_timeout_seconds: int = 300
    repo_record_path: str | None = None
    repo_remote: str | None = None
    repo_branch: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RepoPublishTransport":
        if not isinstance(value, Mapping):
            raise RepoPublishError("publish transport configuration must be a JSON object")
        repo_transport_id = value.get("repo_id", value.get("repo_transport_id"))
        if not isinstance(repo_transport_id, str) or not repo_transport_id.strip():
            raise RepoPublishError("publish transport requires a non-empty id")
        kind = value.get("repo_kind", "argv")
        if kind not in {"argv", "recorded", "git"}:
            raise RepoPublishError("publish transport kind must be argv, recorded, or git")
        raw_argv = value.get("repo_argv", [])
        if kind == "argv":
            if not isinstance(raw_argv, (list, tuple)) or not raw_argv:
                raise RepoPublishError("repo_argv publish transport requires a non-empty repo_argv list")
            if not all(isinstance(item, str) and item for item in raw_argv):
                raise RepoPublishError("publish transport repo_argv entries must be non-empty strings")
            repo_argv = tuple(raw_argv)
        else:
            repo_argv = ()
        timeout = value.get("repo_timeout_seconds", 300)
        if isinstance(timeout, bool) or not isinstance(timeout, int) or not 0 < timeout <= 3600:
            raise RepoPublishError("publish transport repo_timeout_seconds must be between 1 and 3600")
        record_path = value.get("repo_record_path")
        if record_path is not None and (not isinstance(record_path, str) or not record_path.strip()):
            raise RepoPublishError("publish transport record_path must be a non-empty string")
        remote = value.get("repo_remote")
        if remote is not None and (
            not isinstance(remote, str) or not remote.strip() or remote.startswith("-") or any(char.isspace() for char in remote)
        ):
            raise RepoPublishError("publish transport remote must be a non-empty Git remote name")
        branch = value.get("repo_branch")
        if branch is not None:
            if not isinstance(branch, str) or not branch.strip():
                raise RepoPublishError("publish transport branch must be a non-empty name")
            branch = branch.removeprefix("refs/heads/")
            if (
                not branch
                or branch.startswith(("-", "/"))
                or branch.endswith(("/", "."))
                or ".." in branch
                or "//" in branch
                or "@{" in branch
                or any(char.isspace() for char in branch)
            ):
                raise RepoPublishError("publish transport branch is not a valid Git branch name")
        if kind == "git" and remote is None:
            remote = "origin"
        return cls(repo_transport_id.strip(), kind, repo_argv, timeout, record_path, remote, branch)


def _load_config_file(root: Path, path_value: str) -> Mapping[str, Any]:
    path = Path(path_value)
    if not path.is_absolute():
        path = _relative_path(root, path_value, "publish transport config")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise RepoPublishError(f"publish transport config cannot be read: {path}") from error
    except json.JSONDecodeError as error:
        raise RepoPublishError(f"publish transport config is not valid JSON: {path}") from error
    if not isinstance(raw, Mapping):
        raise RepoPublishError("publish transport config must contain a JSON object")
    return raw


def _git_output(root: Path, arguments: list[str], repo_timeout_seconds: int = 300) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=repo_timeout_seconds,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RepoPublishError(f"Git repo_publication command repo_failed to execute: {error}") from error
    if result.returncode:
        raise RepoPublishError(f"Git repo_publication command exited with repo_status {result.returncode}")
    return result.stdout


def _default_git_transport(root: Path) -> RepoPublishTransport:
    try:
        _git_output(root, ["remote", "get-url", "--push", "origin"])
        branch = _git_output(root, ["symbolic-ref", "--quiet", "--short", "HEAD"]).strip()
    except RepoPublishError as error:
        raise RepoPublishError(
            "publish transport is not configured and the repository has no usable origin push remote or current branch"
        ) from error
    if not branch:
        raise RepoPublishError("publish transport requires a current branch when using the configured Git remote")
    return RepoPublishTransport("git-origin", "git", repo_remote="origin", repo_branch=branch)


def load_repo_transport(root: Path, repo_metadata: Mapping[str, Any] | None = None) -> RepoPublishTransport:
    """Load an explicit override, or fall back to the repository Git remote."""

    repo_metadata = repo_metadata if isinstance(repo_metadata, Mapping) else {}
    configured = repo_metadata.get("repo_publish_transport")
    if configured is None:
        configured = os.environ.get(REPO_TRANSPORT_ENV)
    if configured is None:
        return _default_git_transport(root)
    if isinstance(configured, Mapping):
        return RepoPublishTransport.from_mapping(configured)
    if not isinstance(configured, str) or not configured.strip():
        raise RepoPublishError("publish transport must be a JSON config path or object")
    return RepoPublishTransport.from_mapping(_load_config_file(root, configured))


def _request(candidate: RepoDeliveryIdentity, transport: RepoPublishTransport) -> dict[str, Any]:
    return {
        "protocol": REPO_PROTOCOL,
        "repo_transport_id": transport.repo_transport_id,
        "repo_delivery": candidate.to_dict(),
    }


def _recorded_receipt(root: Path, candidate: RepoDeliveryIdentity, transport: RepoPublishTransport) -> dict[str, Any]:
    request = _request(candidate, transport)
    receipt: dict[str, Any] = {
        "protocol": REPO_PROTOCOL,
        "repo_transport_id": transport.repo_transport_id,
        "repo_status": "published",
        "repo_request_id": candidate.repo_identity_digest,
        "repo_task_id": candidate.repo_task_id,
        "repo_commit": candidate.repo_commit,
        "repo_head_revision": candidate.repo_head_revision,
        "repo_content_digest": candidate.repo_content_digest,
        "repo_evidence_digest": candidate.repo_evidence_digest,
        "repo_changed_paths": list(candidate.repo_changed_paths),
        "repo_artifact": {"repo_artifact_type": "recorded-publish"},
    }
    if transport.repo_record_path:
        path = _relative_path(root, transport.repo_record_path, "publish transport repo_record_path")
        tmp_root = repo_writable_path(root / "agent" / "agent_tmp", root=root)
        if not path.resolve().is_relative_to(tmp_root):
            raise RepoPublishError("recorded publish transport record_path must stay under agent/agent_tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        receipt["repo_artifact"] = {"repo_artifact_type": "recorded-publish", "repo_request_path": str(path.relative_to(root))}
    return receipt


def _argv_receipt(candidate: RepoDeliveryIdentity, transport: RepoPublishTransport, root: Path) -> Mapping[str, Any]:
    payload = json.dumps(_request(candidate, transport), sort_keys=True, separators=(",", ":"))
    try:
        result = subprocess.run(
            repo_boundary_command(transport.repo_argv, cwd=root),
            cwd=root,
            input=payload,
            capture_output=True,
            text=True,
            timeout=transport.repo_timeout_seconds,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RepoPublishError(f"canonical publish transport repo_failed to execute: {error}") from error
    if result.returncode:
        raise RepoPublishError(f"canonical publish transport exited with repo_status {result.returncode}")
    output = result.stdout.encode("utf-8", errors="replace")
    if len(output) > REPO_MAX_OUTPUT_BYTES:
        raise RepoPublishError("canonical publish transport receipt exceeds 1 MiB")
    try:
        receipt = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RepoPublishError("canonical publish transport returned invalid JSON") from error
    if not isinstance(receipt, Mapping):
        raise RepoPublishError("canonical publish transport receipt must be a JSON object")
    return receipt


def _git_receipt(root: Path, candidate: RepoDeliveryIdentity, transport: RepoPublishTransport) -> Mapping[str, Any]:
    remote = transport.repo_remote or "origin"
    branch = transport.repo_branch
    if not branch:
        branch = _git_output(root, ["symbolic-ref", "--quiet", "--short", "HEAD"], transport.repo_timeout_seconds).strip()
    if not branch:
        raise RepoPublishError("Git repo_publication requires a current branch")
    _git_output(root, ["remote", "get-url", "--push", remote], transport.repo_timeout_seconds)
    refspec = f"HEAD:refs/heads/{branch}"
    _git_output(root, ["push", "--porcelain", remote, refspec], transport.repo_timeout_seconds)
    remote_ref = f"refs/heads/{branch}"
    listing = _git_output(root, ["ls-remote", "--heads", remote, remote_ref], transport.repo_timeout_seconds)
    rows = [line.split() for line in listing.splitlines() if line.split()]
    if len(rows) != 1 or len(rows[0]) < 2 or rows[0][1] != remote_ref:
        raise RepoPublishError("Git repo_publication did not return the expected remote branch")
    remote_commit = rows[0][0]
    if remote_commit != candidate.repo_commit:
        raise RepoPublishError("Git repo_publication remote branch does not point to the delivered commit")
    return {
        "protocol": REPO_PROTOCOL,
        "repo_transport_id": transport.repo_transport_id,
        "repo_status": "published",
        "repo_request_id": candidate.repo_identity_digest,
        "repo_task_id": candidate.repo_task_id,
        "repo_commit": candidate.repo_commit,
        "repo_head_revision": candidate.repo_head_revision,
        "repo_content_digest": candidate.repo_content_digest,
        "repo_evidence_digest": candidate.repo_evidence_digest,
        "repo_changed_paths": list(candidate.repo_changed_paths),
        "repo_artifact": {"repo_artifact_type": "git-publish", "repo_remote": remote, "repo_branch": branch},
    }


def invoke_repo_transport(root: Path, candidate: RepoDeliveryIdentity, transport: RepoPublishTransport) -> Mapping[str, Any]:
    if candidate.repo_publication != "publish":
        raise RepoPublishError("canonical publish requires a publish delivery candidate")
    if transport.repo_kind == "recorded":
        return _recorded_receipt(root, candidate, transport)
    if transport.repo_kind == "git":
        return _git_receipt(root, candidate, transport)
    return _argv_receipt(candidate, transport, root)


def verify_repo_receipt(candidate: RepoDeliveryIdentity, transport: RepoPublishTransport, receipt: Mapping[str, Any]) -> dict[str, Any]:
    if receipt.get("protocol") != REPO_PROTOCOL:
        raise RepoPublishError("canonical publish receipt has an unsupported protocol")
    if receipt.get("repo_transport_id") != transport.repo_transport_id:
        raise RepoPublishError("canonical publish receipt transport id does not match the request")
    if receipt.get("repo_status") != "published":
        raise RepoPublishError("canonical publish receipt is not marked published")
    if receipt.get("repo_request_id") != candidate.repo_identity_digest:
        raise RepoPublishError("canonical publish receipt is not bound to the delivery request")
    for field in ("repo_task_id", "repo_commit", "repo_head_revision", "repo_content_digest", "repo_evidence_digest"):
        if receipt.get(field) != getattr(candidate, field):
            raise RepoPublishError(f"canonical publish receipt field does not match delivery: {field}")
    if receipt.get("repo_changed_paths") != list(candidate.repo_changed_paths):
        raise RepoPublishError("canonical publish receipt repo_changed_paths do not match delivery")
    repo_artifact = receipt.get("repo_artifact")
    if repo_artifact is not None and not isinstance(repo_artifact, Mapping):
        raise RepoPublishError("canonical publish receipt repo_artifact must be a JSON object")
    return {
        "repo_artifact_type": "canonical-publish",
        "repo_transport_id": transport.repo_transport_id,
        "repo_request_id": candidate.repo_identity_digest,
        "repo_receipt_digest": _json_digest(receipt),
        "receipt": dict(receipt),
    }


__all__ = [
    "REPO_PROTOCOL",
    "RepoPublishError",
    "RepoPublishTransport",
    "REPO_TRANSPORT_ENV",
    "invoke_repo_transport",
    "load_repo_transport",
    "verify_repo_receipt",
]

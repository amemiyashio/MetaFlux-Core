"""Canonical publication boundary.

The default transport uses the repository's configured Git push remote and
verifies the published branch.  A host may override it with a small JSON
transport configuration or an argv based process for non-standard publication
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

from .delivery import DeliveryIdentity


class PublishError(RuntimeError):
    """Raised when a canonical publication cannot be configured or verified."""


PROTOCOL = "metaflux.canonical-publish/v1"
TRANSPORT_ENV = "METAFLUX_CANONICAL_PUBLISH_TRANSPORT"
MAX_OUTPUT_BYTES = 1024 * 1024


def _json_digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _relative_path(root: Path, value: str, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise PublishError(f"{field} must be a non-empty path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in PurePosixPath(value.replace("\\", "/")).parts:
        raise PublishError(f"{field} must stay inside the repository")
    return root / candidate


@dataclass(frozen=True)
class PublishTransport:
    """Validated Git or host transport configuration."""

    transport_id: str
    kind: str
    argv: tuple[str, ...] = ()
    timeout_seconds: int = 300
    record_path: str | None = None
    remote: str | None = None
    branch: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PublishTransport":
        if not isinstance(value, Mapping):
            raise PublishError("publish transport configuration must be a JSON object")
        transport_id = value.get("id", value.get("transport_id"))
        if not isinstance(transport_id, str) or not transport_id.strip():
            raise PublishError("publish transport requires a non-empty id")
        kind = value.get("kind", "argv")
        if kind not in {"argv", "recorded", "git"}:
            raise PublishError("publish transport kind must be argv, recorded, or git")
        raw_argv = value.get("argv", [])
        if kind == "argv":
            if not isinstance(raw_argv, (list, tuple)) or not raw_argv:
                raise PublishError("argv publish transport requires a non-empty argv list")
            if not all(isinstance(item, str) and item for item in raw_argv):
                raise PublishError("publish transport argv entries must be non-empty strings")
            argv = tuple(raw_argv)
        else:
            argv = ()
        timeout = value.get("timeout_seconds", 300)
        if isinstance(timeout, bool) or not isinstance(timeout, int) or not 0 < timeout <= 3600:
            raise PublishError("publish transport timeout_seconds must be between 1 and 3600")
        record_path = value.get("record_path")
        if record_path is not None and (not isinstance(record_path, str) or not record_path.strip()):
            raise PublishError("publish transport record_path must be a non-empty string")
        remote = value.get("remote")
        if remote is not None and (
            not isinstance(remote, str) or not remote.strip() or remote.startswith("-") or any(char.isspace() for char in remote)
        ):
            raise PublishError("publish transport remote must be a non-empty Git remote name")
        branch = value.get("branch")
        if branch is not None:
            if not isinstance(branch, str) or not branch.strip():
                raise PublishError("publish transport branch must be a non-empty name")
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
                raise PublishError("publish transport branch is not a valid Git branch name")
        if kind == "git" and remote is None:
            remote = "origin"
        return cls(transport_id.strip(), kind, argv, timeout, record_path, remote, branch)


def _load_config_file(root: Path, path_value: str) -> Mapping[str, Any]:
    path = Path(path_value)
    if not path.is_absolute():
        path = _relative_path(root, path_value, "publish transport config")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise PublishError(f"publish transport config cannot be read: {path}") from error
    except json.JSONDecodeError as error:
        raise PublishError(f"publish transport config is not valid JSON: {path}") from error
    if not isinstance(raw, Mapping):
        raise PublishError("publish transport config must contain a JSON object")
    return raw


def _git_output(root: Path, arguments: list[str], timeout_seconds: int = 300) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PublishError(f"Git publication command failed to execute: {error}") from error
    if result.returncode:
        raise PublishError(f"Git publication command exited with status {result.returncode}")
    return result.stdout


def _default_git_transport(root: Path) -> PublishTransport:
    try:
        _git_output(root, ["remote", "get-url", "--push", "origin"])
        branch = _git_output(root, ["symbolic-ref", "--quiet", "--short", "HEAD"]).strip()
    except PublishError as error:
        raise PublishError(
            "publish transport is not configured and the repository has no usable origin push remote or current branch"
        ) from error
    if not branch:
        raise PublishError("publish transport requires a current branch when using the configured Git remote")
    return PublishTransport("git-origin", "git", remote="origin", branch=branch)


def load_transport(root: Path, metadata: Mapping[str, Any] | None = None) -> PublishTransport:
    """Load an explicit override, or fall back to the repository Git remote."""

    metadata = metadata if isinstance(metadata, Mapping) else {}
    configured = metadata.get("publish_transport")
    if configured is None:
        configured = os.environ.get(TRANSPORT_ENV)
    if configured is None:
        return _default_git_transport(root)
    if isinstance(configured, Mapping):
        return PublishTransport.from_mapping(configured)
    if not isinstance(configured, str) or not configured.strip():
        raise PublishError("publish transport must be a JSON config path or object")
    return PublishTransport.from_mapping(_load_config_file(root, configured))


def _request(candidate: DeliveryIdentity, transport: PublishTransport) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "transport_id": transport.transport_id,
        "delivery": candidate.to_dict(),
    }


def _recorded_receipt(root: Path, candidate: DeliveryIdentity, transport: PublishTransport) -> dict[str, Any]:
    request = _request(candidate, transport)
    receipt: dict[str, Any] = {
        "protocol": PROTOCOL,
        "transport_id": transport.transport_id,
        "status": "published",
        "request_id": candidate.identity_digest,
        "task_id": candidate.task_id,
        "commit": candidate.commit,
        "head_revision": candidate.head_revision,
        "content_digest": candidate.content_digest,
        "evidence_digest": candidate.evidence_digest,
        "changed_paths": list(candidate.changed_paths),
        "artifact": {"artifact_type": "recorded-publish"},
    }
    if transport.record_path:
        path = _relative_path(root, transport.record_path, "publish transport record_path")
        tmp_root = (root / "agent" / "tmp").resolve()
        if not path.resolve().is_relative_to(tmp_root):
            raise PublishError("recorded publish transport record_path must stay under agent/tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        receipt["artifact"] = {"artifact_type": "recorded-publish", "request_path": str(path.relative_to(root))}
    return receipt


def _argv_receipt(candidate: DeliveryIdentity, transport: PublishTransport) -> Mapping[str, Any]:
    payload = json.dumps(_request(candidate, transport), sort_keys=True, separators=(",", ":"))
    try:
        result = subprocess.run(
            list(transport.argv),
            input=payload,
            capture_output=True,
            text=True,
            timeout=transport.timeout_seconds,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PublishError(f"canonical publish transport failed to execute: {error}") from error
    if result.returncode:
        raise PublishError(f"canonical publish transport exited with status {result.returncode}")
    output = result.stdout.encode("utf-8", errors="replace")
    if len(output) > MAX_OUTPUT_BYTES:
        raise PublishError("canonical publish transport receipt exceeds 1 MiB")
    try:
        receipt = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise PublishError("canonical publish transport returned invalid JSON") from error
    if not isinstance(receipt, Mapping):
        raise PublishError("canonical publish transport receipt must be a JSON object")
    return receipt


def _git_receipt(root: Path, candidate: DeliveryIdentity, transport: PublishTransport) -> Mapping[str, Any]:
    remote = transport.remote or "origin"
    branch = transport.branch
    if not branch:
        branch = _git_output(root, ["symbolic-ref", "--quiet", "--short", "HEAD"], transport.timeout_seconds).strip()
    if not branch:
        raise PublishError("Git publication requires a current branch")
    _git_output(root, ["remote", "get-url", "--push", remote], transport.timeout_seconds)
    refspec = f"HEAD:refs/heads/{branch}"
    _git_output(root, ["push", "--porcelain", remote, refspec], transport.timeout_seconds)
    remote_ref = f"refs/heads/{branch}"
    listing = _git_output(root, ["ls-remote", "--heads", remote, remote_ref], transport.timeout_seconds)
    rows = [line.split() for line in listing.splitlines() if line.split()]
    if len(rows) != 1 or len(rows[0]) < 2 or rows[0][1] != remote_ref:
        raise PublishError("Git publication did not return the expected remote branch")
    remote_commit = rows[0][0]
    if remote_commit != candidate.commit:
        raise PublishError("Git publication remote branch does not point to the delivered commit")
    return {
        "protocol": PROTOCOL,
        "transport_id": transport.transport_id,
        "status": "published",
        "request_id": candidate.identity_digest,
        "task_id": candidate.task_id,
        "commit": candidate.commit,
        "head_revision": candidate.head_revision,
        "content_digest": candidate.content_digest,
        "evidence_digest": candidate.evidence_digest,
        "changed_paths": list(candidate.changed_paths),
        "artifact": {"artifact_type": "git-publish", "remote": remote, "branch": branch},
    }


def invoke_transport(root: Path, candidate: DeliveryIdentity, transport: PublishTransport) -> Mapping[str, Any]:
    if candidate.publication != "publish":
        raise PublishError("canonical publish requires a publish delivery candidate")
    if transport.kind == "recorded":
        return _recorded_receipt(root, candidate, transport)
    if transport.kind == "git":
        return _git_receipt(root, candidate, transport)
    return _argv_receipt(candidate, transport)


def verify_receipt(candidate: DeliveryIdentity, transport: PublishTransport, receipt: Mapping[str, Any]) -> dict[str, Any]:
    if receipt.get("protocol") != PROTOCOL:
        raise PublishError("canonical publish receipt has an unsupported protocol")
    if receipt.get("transport_id") != transport.transport_id:
        raise PublishError("canonical publish receipt transport id does not match the request")
    if receipt.get("status") != "published":
        raise PublishError("canonical publish receipt is not marked published")
    if receipt.get("request_id") != candidate.identity_digest:
        raise PublishError("canonical publish receipt is not bound to the delivery request")
    for field in ("task_id", "commit", "head_revision", "content_digest", "evidence_digest"):
        if receipt.get(field) != getattr(candidate, field):
            raise PublishError(f"canonical publish receipt field does not match delivery: {field}")
    if receipt.get("changed_paths") != list(candidate.changed_paths):
        raise PublishError("canonical publish receipt changed_paths do not match delivery")
    artifact = receipt.get("artifact")
    if artifact is not None and not isinstance(artifact, Mapping):
        raise PublishError("canonical publish receipt artifact must be a JSON object")
    return {
        "artifact_type": "canonical-publish",
        "transport_id": transport.transport_id,
        "request_id": candidate.identity_digest,
        "receipt_digest": _json_digest(receipt),
        "receipt": dict(receipt),
    }


__all__ = [
    "PROTOCOL",
    "PublishError",
    "PublishTransport",
    "TRANSPORT_ENV",
    "invoke_transport",
    "load_transport",
    "verify_receipt",
]

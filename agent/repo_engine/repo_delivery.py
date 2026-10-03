"""RepoDelivery identity data model bound to one checked repository tree."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping


class RepoDeliveryError(ValueError):
    """Raised when a delivery identity is incomplete or inconsistent."""


def _digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RepoDeliveryIdentity:
    repo_task_id: str
    repo_objective: str
    repo_base_revision: str | None
    repo_head_revision: str
    repo_content_digest: str
    repo_evidence_digest: str
    repo_changed_paths: tuple[str, ...]
    repo_publication: str = "local"
    repo_status: str = "delivered"
    repo_toolchain_digest: str | None = None
    repo_commit: str | None = None
    repo_artifact: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("repo_task_id", "repo_objective", "repo_head_revision", "repo_content_digest", "repo_evidence_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise RepoDeliveryError(f"{name} must be a non-empty string")
        if self.repo_publication not in {"local", "commit", "publish"}:
            raise RepoDeliveryError("repo_publication must be local, commit, or publish")
        if self.repo_status != "delivered":
            raise RepoDeliveryError("delivery repo_status must be delivered")
        if not isinstance(self.repo_changed_paths, tuple) or len(set(self.repo_changed_paths)) != len(self.repo_changed_paths):
            raise RepoDeliveryError("repo_changed_paths must be a tuple of unique paths")
        if not all(isinstance(path, str) and path.strip() for path in self.repo_changed_paths):
            raise RepoDeliveryError("repo_changed_paths must contain non-empty strings")
        if self.repo_toolchain_digest is not None and not isinstance(self.repo_toolchain_digest, str):
            raise RepoDeliveryError("repo_toolchain_digest must be a string or null")
        if self.repo_commit is not None and not isinstance(self.repo_commit, str):
            raise RepoDeliveryError("repo_commit must be a string or null")
        if self.repo_artifact is not None and not isinstance(self.repo_artifact, Mapping):
            raise RepoDeliveryError("repo_artifact must be an object or null")
        if self.repo_publication == "local" and self.repo_commit is not None:
            raise RepoDeliveryError("local delivery must not contain a commit")
        if self.repo_publication == "commit" and (not isinstance(self.repo_commit, str) or not self.repo_commit.strip()):
            raise RepoDeliveryError("commit repo_publication requires a commit revision")
        if self.repo_publication == "commit" and self.repo_artifact is not None:
            raise RepoDeliveryError("commit repo_publication must use repo_commit_or_artifact.commit")
        if self.repo_publication == "publish":
            if not isinstance(self.repo_commit, str) or not self.repo_commit.strip():
                raise RepoDeliveryError("publish repo_publication requires a commit revision")
            if self.repo_artifact is None or self.repo_artifact.get("repo_artifact_type") not in {
                "canonical-publish-request",
                "canonical-publish",
            }:
                raise RepoDeliveryError("publish repo_publication requires a canonical transport repo_artifact")

    def _identity_body(self) -> dict[str, Any]:
        return {
            "repo_task_id": self.repo_task_id,
            "repo_objective": self.repo_objective,
            "repo_base_revision": self.repo_base_revision,
            "repo_head_revision": self.repo_head_revision,
            "repo_content_digest": self.repo_content_digest,
            "repo_evidence_digest": self.repo_evidence_digest,
            "repo_changed_paths": list(self.repo_changed_paths),
            "repo_publication": self.repo_publication,
            "repo_status": self.repo_status,
            "repo_toolchain_digest": self.repo_toolchain_digest,
            "repo_commit": self.repo_commit,
            "repo_artifact": dict(self.repo_artifact) if self.repo_artifact is not None else None,
        }

    @property
    def repo_identity_digest(self) -> str:
        return _digest(self._identity_body())

    @property
    def repo_delivery_id(self) -> str:
        return self.repo_identity_digest

    def to_dict(self) -> dict[str, Any]:
        value = self._identity_body()
        value["repo_identity_digest"] = self.repo_identity_digest
        value["repo_commit_or_artifact"] = {
            "repo_commit": self.repo_commit,
            "repo_artifact": dict(self.repo_artifact) if self.repo_artifact is not None else None,
        }
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RepoDeliveryIdentity":
        if not isinstance(value, Mapping):
            raise RepoDeliveryError("delivery identity must be an object")
        repo_commit = value.get("repo_commit")
        repo_artifact = value.get("repo_artifact")
        combined = value.get("repo_commit_or_artifact")
        if isinstance(combined, Mapping):
            repo_commit = combined.get("repo_commit", repo_commit)
            repo_artifact = combined.get("repo_artifact", repo_artifact)
        identity = cls(
            repo_task_id=value.get("repo_task_id", ""),
            repo_objective=value.get("repo_objective", ""),
            repo_base_revision=value.get("repo_base_revision"),
            repo_head_revision=value.get("repo_head_revision", ""),
            repo_content_digest=value.get("repo_content_digest", ""),
            repo_evidence_digest=value.get("repo_evidence_digest", ""),
            repo_changed_paths=tuple(value.get("repo_changed_paths", [])),
            repo_publication=value.get("repo_publication", "local"),
            repo_status=value.get("repo_status", "delivered"),
            repo_toolchain_digest=value.get("repo_toolchain_digest"),
            repo_commit=repo_commit,
            repo_artifact=repo_artifact,
        )
        recorded = value.get("repo_identity_digest")
        if recorded is not None and recorded != identity.repo_identity_digest:
            raise RepoDeliveryError("delivery identity repo_digest does not match its contents")
        return identity


__all__ = ["RepoDeliveryError", "RepoDeliveryIdentity"]

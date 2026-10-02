"""Delivery identity data model bound to one checked repository tree."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping


class DeliveryError(ValueError):
    """Raised when a delivery identity is incomplete or inconsistent."""


def _digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DeliveryIdentity:
    task_id: str
    objective: str
    base_revision: str | None
    head_revision: str
    content_digest: str
    evidence_digest: str
    changed_paths: tuple[str, ...]
    publication: str = "local"
    status: str = "delivered"
    toolchain_digest: str | None = None
    commit: str | None = None
    artifact: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("task_id", "objective", "head_revision", "content_digest", "evidence_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DeliveryError(f"{name} must be a non-empty string")
        if self.publication not in {"local", "commit", "publish"}:
            raise DeliveryError("publication must be local, commit, or publish")
        if self.status != "delivered":
            raise DeliveryError("delivery status must be delivered")
        if not isinstance(self.changed_paths, tuple) or len(set(self.changed_paths)) != len(self.changed_paths):
            raise DeliveryError("changed_paths must be a tuple of unique paths")
        if not all(isinstance(path, str) and path.strip() for path in self.changed_paths):
            raise DeliveryError("changed_paths must contain non-empty strings")
        if self.toolchain_digest is not None and not isinstance(self.toolchain_digest, str):
            raise DeliveryError("toolchain_digest must be a string or null")
        if self.commit is not None and not isinstance(self.commit, str):
            raise DeliveryError("commit must be a string or null")
        if self.artifact is not None and not isinstance(self.artifact, Mapping):
            raise DeliveryError("artifact must be an object or null")
        if self.publication == "local" and self.commit is not None:
            raise DeliveryError("local delivery must not contain a commit")
        if self.publication == "commit" and (not isinstance(self.commit, str) or not self.commit.strip()):
            raise DeliveryError("commit publication requires a commit revision")
        if self.publication == "commit" and self.artifact is not None:
            raise DeliveryError("commit publication must use commit_or_artifact.commit")
        if self.publication == "publish":
            if not isinstance(self.commit, str) or not self.commit.strip():
                raise DeliveryError("publish publication requires a commit revision")
            if self.artifact is None or self.artifact.get("artifact_type") not in {
                "canonical-publish-request",
                "canonical-publish",
            }:
                raise DeliveryError("publish publication requires a canonical transport artifact")

    def _identity_body(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "objective": self.objective,
            "base_revision": self.base_revision,
            "head_revision": self.head_revision,
            "content_digest": self.content_digest,
            "evidence_digest": self.evidence_digest,
            "changed_paths": list(self.changed_paths),
            "publication": self.publication,
            "status": self.status,
            "toolchain_digest": self.toolchain_digest,
            "commit": self.commit,
            "artifact": dict(self.artifact) if self.artifact is not None else None,
        }

    @property
    def identity_digest(self) -> str:
        return _digest(self._identity_body())

    @property
    def delivery_id(self) -> str:
        return self.identity_digest

    def to_dict(self) -> dict[str, Any]:
        value = self._identity_body()
        value["identity_digest"] = self.identity_digest
        value["commit_or_artifact"] = {
            "commit": self.commit,
            "artifact": dict(self.artifact) if self.artifact is not None else None,
        }
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DeliveryIdentity":
        if not isinstance(value, Mapping):
            raise DeliveryError("delivery identity must be an object")
        commit = value.get("commit")
        artifact = value.get("artifact")
        combined = value.get("commit_or_artifact")
        if isinstance(combined, Mapping):
            commit = combined.get("commit", commit)
            artifact = combined.get("artifact", artifact)
        identity = cls(
            task_id=value.get("task_id", ""),
            objective=value.get("objective", ""),
            base_revision=value.get("base_revision"),
            head_revision=value.get("head_revision", ""),
            content_digest=value.get("content_digest", ""),
            evidence_digest=value.get("evidence_digest", ""),
            changed_paths=tuple(value.get("changed_paths", [])),
            publication=value.get("publication", "local"),
            status=value.get("status", "delivered"),
            toolchain_digest=value.get("toolchain_digest"),
            commit=commit,
            artifact=artifact,
        )
        recorded = value.get("identity_digest")
        if recorded is not None and recorded != identity.identity_digest:
            raise DeliveryError("delivery identity digest does not match its contents")
        return identity


Delivery = DeliveryIdentity


__all__ = ["Delivery", "DeliveryError", "DeliveryIdentity"]

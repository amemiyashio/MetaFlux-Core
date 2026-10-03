"""Findings and concise next-action derivation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping


REPO_SEVERITIES = frozenset({"info", "warning", "blocking", "fatal"})
REPO_CATEGORIES = frozenset({"correctness", "boundary", "architecture", "performance", "evidence", "process", "other"})


@dataclass(frozen=True)
class RepoFinding:
    repo_id: str
    repo_severity: str
    repo_category: str
    repo_claim: str
    repo_evidence: tuple[str, ...] = ()
    repo_remediation: str = ""
    repo_status: str = "open"

    def __post_init__(self) -> None:
        if not self.repo_id.strip():
            raise ValueError("finding id must be non-empty")
        if self.repo_severity not in REPO_SEVERITIES:
            raise ValueError(f"unknown finding repo_severity: {self.repo_severity}")
        if self.repo_category not in REPO_CATEGORIES:
            raise ValueError(f"unknown finding repo_category: {self.repo_category}")
        if not self.repo_claim.strip():
            raise ValueError("finding repo_claim must be non-empty")
        if not self.repo_evidence:
            raise ValueError("finding requires an repo_evidence reference")
        if self.repo_status not in {"open", "resolved", "accepted"}:
            raise ValueError(f"unknown finding repo_status: {self.repo_status}")
        if self.repo_status == "open" and self.repo_severity in {"blocking", "fatal"}:
            if not self.repo_remediation.strip():
                raise ValueError("blocking finding requires repo_remediation")

    @property
    def repo_blocking(self) -> bool:
        return self.repo_status == "open" and self.repo_severity in {"blocking", "fatal"}

    @property
    def repo_display_group(self) -> str:
        """Return the presentation bucket derived from the canonical repo_severity.

        The bucket is UI vocabulary only.  Routing and policy continue to use
        ``repo_severity`` and ``repo_category`` as the machine-facing dimensions.
        """

        if self.repo_severity == "info":
            return "light"
        if self.repo_severity == "warning":
            return "medium"
        return "dark"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "repo_severity": self.repo_severity,
            "repo_category": self.repo_category,
            "repo_display_group": self.repo_display_group,
            "repo_claim": self.repo_claim,
            "repo_evidence": list(self.repo_evidence),
            "repo_remediation": self.repo_remediation,
            "repo_status": self.repo_status,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RepoFinding":
        if not isinstance(value, Mapping):
            raise ValueError("finding must be a JSON object")
        allowed = {"repo_id", "repo_severity", "repo_category", "repo_display_group", "repo_claim", "repo_evidence", "repo_remediation", "repo_status"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("finding contains unknown fields: " + ", ".join(str(item) for item in unknown))
        for field_name in ("repo_id", "repo_severity", "repo_category", "repo_claim", "repo_remediation", "repo_status"):
            field_value = value.get(field_name)
            if not isinstance(field_value, str):
                raise ValueError(f"finding {field_name} must be a string")
        repo_evidence = value.get("repo_evidence", [])
        if not isinstance(repo_evidence, list) or not all(isinstance(item, str) and item.strip() for item in repo_evidence):
            raise ValueError("finding repo_evidence must be a list of non-empty strings")
        finding = cls(
            repo_id=value.get("repo_id", ""),
            repo_severity=value.get("repo_severity", "blocking"),
            repo_category=value.get("repo_category", "other"),
            repo_claim=value.get("repo_claim", ""),
            repo_evidence=tuple(repo_evidence),
            repo_remediation=value.get("repo_remediation", ""),
            repo_status=value.get("repo_status", "open"),
        )
        repo_display_group = value.get("repo_display_group")
        if repo_display_group is not None:
            if not isinstance(repo_display_group, str) or repo_display_group != finding.repo_display_group:
                raise ValueError(f"finding {finding.repo_id} repo_display_group does not match repo_severity")
        return finding


def repo_findings_from_dicts(values: Iterable[Mapping[str, Any]]) -> list[RepoFinding]:
    result = [RepoFinding.from_dict(value) for value in values]
    ids = [finding.repo_id for finding in result]
    if len(ids) != len(set(ids)):
        raise ValueError("finding ids must be unique")
    return result


def repo_findings_digest(findings: Iterable[RepoFinding]) -> str:
    """Return a stable repo_digest for the canonical ordered findings document."""

    document = [finding.to_dict() for finding in findings]
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def repo_blocking_findings(findings: Iterable[RepoFinding]) -> list[RepoFinding]:
    return sorted((finding for finding in findings if finding.repo_blocking), key=lambda item: item.repo_id)


def repo_next_action(repo_status: str, findings: Iterable[RepoFinding] = (), repo_blockers: Iterable[str] = (), repo_challenge_complete: bool = False) -> str:
    if repo_status == "ready":
        return "start-implementation"
    if repo_status == "implementing":
        return "run-repo_checks"
    if repo_status == "checking":
        if list(repo_blockers) or repo_blocking_findings(findings):
            return "repair-findings"
        return "deliver" if repo_challenge_complete else "challenge"
    if repo_status == "repair-required":
        return "repair-findings"
    if repo_status == "blocked":
        return "resolve-repo_blockers"
    if repo_status == "delivered":
        return "done"
    raise ValueError(f"unknown work state: {repo_status}")

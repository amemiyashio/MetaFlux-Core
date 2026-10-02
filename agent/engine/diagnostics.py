"""Findings and concise next-action derivation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping


SEVERITIES = frozenset({"info", "warning", "blocking", "fatal"})
CATEGORIES = frozenset({"correctness", "boundary", "architecture", "performance", "evidence", "process", "other"})


@dataclass(frozen=True)
class Finding:
    id: str
    severity: str
    category: str
    claim: str
    evidence: tuple[str, ...] = ()
    remediation: str = ""
    status: str = "open"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("finding id must be non-empty")
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown finding severity: {self.severity}")
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown finding category: {self.category}")
        if not self.claim.strip():
            raise ValueError("finding claim must be non-empty")
        if not self.evidence:
            raise ValueError("finding requires an evidence reference")
        if self.status not in {"open", "resolved", "accepted"}:
            raise ValueError(f"unknown finding status: {self.status}")
        if self.status == "open" and self.severity in {"blocking", "fatal"}:
            if not self.remediation.strip():
                raise ValueError("blocking finding requires remediation")

    @property
    def blocking(self) -> bool:
        return self.status == "open" and self.severity in {"blocking", "fatal"}

    @property
    def display_group(self) -> str:
        """Return the presentation bucket derived from the canonical severity.

        The bucket is UI vocabulary only.  Routing and policy continue to use
        ``severity`` and ``category`` as the machine-facing dimensions.
        """

        if self.severity == "info":
            return "light"
        if self.severity == "warning":
            return "medium"
        return "dark"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "category": self.category,
            "display_group": self.display_group,
            "claim": self.claim,
            "evidence": list(self.evidence),
            "remediation": self.remediation,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Finding":
        if not isinstance(value, Mapping):
            raise ValueError("finding must be a JSON object")
        allowed = {"id", "severity", "category", "display_group", "claim", "evidence", "remediation", "status"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("finding contains unknown fields: " + ", ".join(str(item) for item in unknown))
        for field_name in ("id", "severity", "category", "claim", "remediation", "status"):
            field_value = value.get(field_name)
            if not isinstance(field_value, str):
                raise ValueError(f"finding {field_name} must be a string")
        evidence = value.get("evidence", [])
        if not isinstance(evidence, list) or not all(isinstance(item, str) and item.strip() for item in evidence):
            raise ValueError("finding evidence must be a list of non-empty strings")
        finding = cls(
            id=value.get("id", ""),
            severity=value.get("severity", "blocking"),
            category=value.get("category", "other"),
            claim=value.get("claim", ""),
            evidence=tuple(evidence),
            remediation=value.get("remediation", ""),
            status=value.get("status", "open"),
        )
        display_group = value.get("display_group")
        if display_group is not None:
            if not isinstance(display_group, str) or display_group != finding.display_group:
                raise ValueError(f"finding {finding.id} display_group does not match severity")
        return finding


def findings_from_dicts(values: Iterable[Mapping[str, Any]]) -> list[Finding]:
    result = [Finding.from_dict(value) for value in values]
    ids = [finding.id for finding in result]
    if len(ids) != len(set(ids)):
        raise ValueError("finding ids must be unique")
    return result


def findings_digest(findings: Iterable[Finding]) -> str:
    """Return a stable digest for the canonical ordered findings document."""

    document = [finding.to_dict() for finding in findings]
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def blocking_findings(findings: Iterable[Finding]) -> list[Finding]:
    return sorted((finding for finding in findings if finding.blocking), key=lambda item: item.id)


def next_action(status: str, findings: Iterable[Finding] = (), blockers: Iterable[str] = (), challenge_complete: bool = False) -> str:
    if status == "ready":
        return "start-implementation"
    if status == "implementing":
        return "run-checks"
    if status == "checking":
        if list(blockers) or blocking_findings(findings):
            return "repair-findings"
        return "deliver" if challenge_complete else "challenge"
    if status == "repair-required":
        return "repair-findings"
    if status == "blocked":
        return "resolve-blockers"
    if status == "delivered":
        return "done"
    raise ValueError(f"unknown work state: {status}")

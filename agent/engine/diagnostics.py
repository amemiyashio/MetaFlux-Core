"""Findings and concise next-action derivation."""

from __future__ import annotations

from dataclasses import dataclass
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
        if self.status not in {"open", "resolved", "accepted"}:
            raise ValueError(f"unknown finding status: {self.status}")
        if self.status == "open" and self.severity in {"blocking", "fatal"}:
            if not self.evidence:
                raise ValueError("blocking finding requires an evidence reference")
            if not self.remediation.strip():
                raise ValueError("blocking finding requires remediation")

    @property
    def blocking(self) -> bool:
        return self.status == "open" and self.severity in {"blocking", "fatal"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "category": self.category,
            "claim": self.claim,
            "evidence": list(self.evidence),
            "remediation": self.remediation,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Finding":
        evidence = value.get("evidence", [])
        if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
            raise ValueError("finding evidence must be a list of strings")
        return cls(
            id=value.get("id", ""),
            severity=value.get("severity", "blocking"),
            category=value.get("category", "other"),
            claim=value.get("claim", ""),
            evidence=tuple(evidence),
            remediation=value.get("remediation", ""),
            status=value.get("status", "open"),
        )


def findings_from_dicts(values: Iterable[Mapping[str, Any]]) -> list[Finding]:
    result = [Finding.from_dict(value) for value in values]
    ids = [finding.id for finding in result]
    if len(ids) != len(set(ids)):
        raise ValueError("finding ids must be unique")
    return result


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

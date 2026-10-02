"""Quality challenge and Roast finding producers.

The challenge layer is deliberately independent from the lifecycle state
machine.  It consumes a task context, the paths and diff that were checked,
and an evidence bundle, then returns findings plus one decision for the caller
to apply to the existing ``checking`` state.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .context import TaskContext
from .diagnostics import Finding, blocking_findings, findings_from_dicts
from .evidence import EvidenceBundle


CHECKERS = ("correctness", "boundary", "architecture", "performance", "evidence", "roast")
DECISIONS = frozenset({"pass", "repair", "blocked"})

# These defaults mirror the project risk profile.  A caller can pass the
# loaded project profile to ``select_checkers`` when it needs to avoid a second
# source of configuration.
DEFAULT_CHALLENGE_BY_RISK: dict[str, tuple[str, ...]] = {
    "maintenance": (),
    "component": ("correctness", "boundary"),
    "cross-component": ("correctness", "boundary", "architecture", "evidence"),
    "performance": ("correctness", "performance", "evidence", "roast"),
    "release": ("correctness", "boundary", "architecture", "performance", "evidence", "roast"),
}
ROAST_RISKS = frozenset({"performance", "release"})


class ChallengeError(ValueError):
    """Raised when challenge input or a finding violates the contract."""


@dataclass(frozen=True)
class ChallengeInput:
    """Inputs consumed by the challenge checkers.

    ``metadata`` is an optional overlay for evidence producers that keep
    benchmark or hardware records beside, rather than inside, the evidence
    bundle.  Evidence metadata takes precedence over the overlay because it is
    captured at check time.
    """

    context: TaskContext
    changed_paths: tuple[str, ...] = ()
    evidence: EvidenceBundle | None = None
    risk_profile: str | Mapping[str, Any] | None = None
    diff: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class ChallengeResult:
    """Unified challenge output with one actionable decision."""

    findings: tuple[Finding, ...]
    decision: str
    enabled_checkers: tuple[str, ...]
    skipped_checkers: tuple[str, ...]
    summary: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"unknown challenge decision: {self.decision}")
        ids = [finding.id for finding in self.findings]
        if len(ids) != len(set(ids)):
            raise ValueError("challenge finding ids must be unique")
        _validate_findings(self.findings)

    @property
    def blocking(self) -> tuple[Finding, ...]:
        return tuple(blocking_findings(self.findings))

    def to_dict(self) -> dict[str, Any]:
        return {
            "findings": [finding.to_dict() for finding in self.findings],
            "decision": self.decision,
            "enabled_checkers": list(self.enabled_checkers),
            "skipped_checkers": list(self.skipped_checkers),
            "summary": dict(self.summary),
        }


def _profile_id(profile: str | Mapping[str, Any] | None) -> str:
    if profile is None:
        return "component"
    if isinstance(profile, str):
        return profile
    value = profile.get("id") or profile.get("risk")
    if isinstance(value, str) and value:
        return value
    return "component"


def _profile_document(profile: str | Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return one risk profile object from either a profile or profile file."""

    if isinstance(profile, Mapping):
        profiles = profile.get("profiles")
        if isinstance(profiles, Mapping):
            selected = profiles.get(_profile_id(profile))
            if isinstance(selected, Mapping):
                return selected
        return profile
    return {
        "id": _profile_id(profile),
        "challenge": list(DEFAULT_CHALLENGE_BY_RISK.get(_profile_id(profile), ())),
    }


def select_checkers(profile: str | Mapping[str, Any] | None) -> tuple[str, ...]:
    """Select checkers declared by a project risk profile.

    Roast is intentionally gated by the risk id.  A lower-risk profile cannot
    opt into the performance/release Roast path merely by carrying a stale
    ``challenge`` list.
    """

    risk_id = _profile_id(profile)
    document = _profile_document(profile)
    requested = document.get("challenge")
    if not isinstance(requested, (list, tuple)):
        requested = DEFAULT_CHALLENGE_BY_RISK.get(risk_id, ())
    selected = tuple(item for item in requested if isinstance(item, str) and item in CHECKERS)
    if risk_id not in ROAST_RISKS:
        selected = tuple(item for item in selected if item != "roast")
    elif "roast" not in selected:
        selected = (*selected, "roast")
    return tuple(dict.fromkeys(selected))


def skipped_checkers(profile: str | Mapping[str, Any] | None, enabled: Sequence[str]) -> tuple[str, ...]:
    selected = set(enabled)
    return tuple(item for item in CHECKERS if item not in selected)


def roast_enabled(profile: str | Mapping[str, Any] | None) -> bool:
    return "roast" in select_checkers(profile)


def _validate_findings(findings: Iterable[Finding]) -> None:
    for finding in findings:
        if finding.blocking:
            if not finding.evidence:
                raise ChallengeError(f"blocking finding {finding.id} requires an evidence reference")
            if not finding.remediation.strip():
                raise ChallengeError(f"blocking finding {finding.id} requires remediation")


def _finding(
    finding_id: str,
    severity: str,
    category: str,
    claim: str,
    *,
    evidence: Iterable[str],
    remediation: str,
    status: str = "open",
) -> Finding:
    result = Finding(
        id=finding_id,
        severity=severity,
        category=category,
        claim=claim,
        evidence=tuple(evidence),
        remediation=remediation,
        status=status,
    )
    _validate_findings((result,))
    return result


def _metadata(input_data: ChallengeInput) -> dict[str, Any]:
    merged = dict(input_data.metadata)
    if input_data.evidence is not None:
        merged.update(dict(input_data.evidence.metadata))
    return merged


def _section(metadata: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        value = metadata.get(name)
        if value is not None:
            return value
    return None


def _section_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
        return {"items": value}
    return None


def _result_ref(result_id: str) -> str:
    return f"evidence.results[{result_id}]"


def _path_ref(path: str) -> str:
    return f"changed_paths[{path}]"


def _metadata_ref(name: str, suffix: str = "") -> str:
    return f"evidence.metadata.{name}{suffix}"


def _check_evidence(input_data: ChallengeInput, metadata: Mapping[str, Any]) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    blockers: list[str] = []
    evidence = input_data.evidence
    if evidence is None or not evidence.results:
        findings.append(_finding(
            "MF-EVIDENCE-001",
            "blocking",
            "evidence",
            "No executable check evidence was recorded.",
            evidence=("evidence.results",),
            remediation="Run the declared checks and persist their command output before challenging the change.",
        ))
        blockers.append("required check evidence is missing")
        return findings, blockers

    identity = {
        "base_revision": evidence.base_revision,
        "head_revision": evidence.head_revision,
        "content_digest": evidence.content_digest,
    }
    missing = [name for name, value in identity.items() if not isinstance(value, str) or not value]
    if missing:
        references = tuple(f"evidence.{name}" for name in missing)
        findings.append(_finding(
            "MF-EVIDENCE-002",
            "blocking",
            "evidence",
            "Evidence is not bound to the checked repository identity.",
            evidence=references,
            remediation="Record base revision, HEAD revision, and content digest when creating the evidence bundle.",
        ))
        blockers.append("evidence identity is incomplete")

    for result in evidence.results:
        if result.status in {"failed", "error", "timeout"}:
            findings.append(_finding(
                f"MF-CHECK-{result.id}",
                "blocking",
                "correctness",
                f"Check {result.id} did not pass ({result.status}).",
                evidence=(_result_ref(result.id),),
                remediation="Fix the reported check failure and rerun the declared checks.",
            ))
        elif result.status == "skipped" and not result.optional:
            findings.append(_finding(
                f"MF-CHECK-{result.id}",
                "blocking",
                "evidence",
                f"Required check {result.id} was skipped.",
                evidence=(_result_ref(result.id),),
                remediation="Run the required check or explicitly mark it optional in the task context.",
            ))
    return findings, blockers


def _check_correctness(input_data: ChallengeInput) -> list[Finding]:
    if input_data.evidence is None:
        return []
    findings: list[Finding] = []
    for result in input_data.evidence.results:
        if result.status in {"failed", "error", "timeout"}:
            finding_id = f"MF-CORRECTNESS-{result.id}"
            findings.append(_finding(
                finding_id,
                "blocking",
                "correctness",
                f"Check {result.id} reports an unsuccessful result ({result.status}).",
                evidence=(_result_ref(result.id),),
                remediation="Repair the failing behavior and rerun the check with captured output.",
            ))
    return findings


def _scope_contains(path: str, scope: Sequence[str]) -> bool:
    if any(item in {"", ".", "./"} for item in scope):
        return True
    return any(path == item or path.startswith(item.rstrip("/") + "/") for item in scope)


def _check_boundary(input_data: ChallengeInput) -> list[Finding]:
    findings: list[Finding] = []
    scope = tuple(input_data.context.scope)
    for path in input_data.changed_paths:
        normalized = path.replace("\\", "/")
        parsed = PurePosixPath(normalized)
        if parsed.is_absolute() or ".." in parsed.parts:
            findings.append(_finding(
                "MF-BOUNDARY-001",
                "blocking",
                "boundary",
                f"Changed path escapes the repository boundary: {path}.",
                evidence=(_path_ref(path),),
                remediation="Use repository-relative paths and remove the escaping change from the task.",
            ))
        elif scope and not _scope_contains(normalized, scope):
            findings.append(_finding(
                f"MF-BOUNDARY-{len(findings) + 1:03d}",
                "blocking",
                "boundary",
                f"Changed path is outside the declared task scope: {path}.",
                evidence=(_path_ref(path),),
                remediation="Move the change into the declared scope or amend the task context before editing.",
            ))
        elif normalized == "agent/goal.json":
            findings.append(_finding(
                "MF-BOUNDARY-GOAL",
                "blocking",
                "boundary",
                "Worker changes the product Goal authority.",
                evidence=(_path_ref(path),),
                remediation="Keep product acceptance state under the owning goal workflow and remove this path from the change.",
            ))
    return findings


def _check_architecture(metadata: Mapping[str, Any]) -> list[Finding]:
    raw = _section(metadata, "architecture_violations", "architecture_findings")
    if raw is None:
        return []
    values = raw if isinstance(raw, list) else [raw]
    findings: list[Finding] = []
    for index, item in enumerate(values, start=1):
        if isinstance(item, Mapping):
            claim = str(item.get("claim") or item.get("message") or "Architecture constraint is violated.")
            severity = str(item.get("severity") or "blocking")
            reference = str(item.get("evidence") or _metadata_ref("architecture_violations", f"[{index - 1}]"))
            remediation = str(item.get("remediation") or "Move the implementation behind the owning boundary and rerun architecture checks.")
        else:
            claim = str(item)
            severity = "blocking"
            reference = _metadata_ref("architecture_violations", f"[{index - 1}]")
            remediation = "Resolve the architecture violation and rerun the challenge."
        findings.append(_finding(
            f"MF-ARCHITECTURE-{index:03d}",
            severity,
            "architecture",
            claim,
            evidence=(reference,),
            remediation=remediation,
        ))
    return findings


def _check_performance(metadata: Mapping[str, Any]) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    blockers: list[str] = []
    benchmark = _section_mapping(_section(metadata, "benchmark", "benchmark_results"))
    if benchmark is None:
        findings.append(_finding(
            "MF-PERFORMANCE-001",
            "blocking",
            "performance",
            "Performance challenge has no benchmark evidence.",
            evidence=(_metadata_ref("benchmark"),),
            remediation="Run the declared benchmark and record its result and comparison metadata.",
        ))
        blockers.append("benchmark evidence is missing")
        return findings, blockers
    status = benchmark.get("status")
    passed = benchmark.get("passed")
    regression = benchmark.get("regression")
    if status in {"failed", "error", "timeout"} or passed is False or regression is True:
        detail = "regression" if regression is True else f"status {status}" if status else "failed result"
        findings.append(_finding(
            "MF-PERFORMANCE-002",
            "blocking",
            "performance",
            f"Benchmark evidence reports a performance problem ({detail}).",
            evidence=(_metadata_ref("benchmark"),),
            remediation="Investigate the benchmark result, correct the regression, and rerun the benchmark.",
        ))
    return findings, blockers


def _check_release_qualification(metadata: Mapping[str, Any]) -> tuple[list[Finding], list[str]]:
    """Require an explicit release qualification result for release risk."""

    qualification = _section_mapping(_section(metadata, "qualification", "qualification_results"))
    if qualification is None:
        return [
            _finding(
                "MF-RELEASE-QUALIFICATION-001",
                "blocking",
                "evidence",
                "Release challenge has no qualification evidence.",
                evidence=(_metadata_ref("qualification"),),
                remediation="Run the declared release qualification and record its status in challenge metadata.",
            )
        ], ["release qualification evidence is missing"]
    status = qualification.get("status")
    passed = qualification.get("passed")
    if status not in {"passed", "complete"} and passed is not True:
        return [
            _finding(
                "MF-RELEASE-QUALIFICATION-002",
                "blocking",
                "evidence",
                "Release qualification evidence is not marked passed.",
                evidence=(_metadata_ref("qualification"),),
                remediation="Resolve the release qualification failure and capture a fresh passing result.",
            )
        ], []
    return [], []


def _added_diff_lines(diff: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    for index, line in enumerate(diff.splitlines(), start=1):
        if line.startswith("+") and not line.startswith("+++"):
            lines.append((index, line[1:]))
    return lines


_ROAST_PATTERNS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "unfinished-marker",
        r"\b(?:TODO|FIXME|XXX)\b",
        "warning",
        "process",
        "Resolve the unfinished marker or document why it is intentionally retained before delivery.",
    ),
    (
        "swallowed-exception",
        r"except\s*(?:Exception|BaseException)?\s*:\s*(?:pass|\.\.\.)",
        "blocking",
        "correctness",
        "Handle the exception explicitly and add a regression check for the failure path.",
    ),
    (
        "debug-output",
        r"\b(?:print|pprint)\s*\(",
        "warning",
        "process",
        "Remove debug output or route it through the project diagnostic interface.",
    ),
    (
        "forced-failure",
        r"\bassert\s+False\b",
        "blocking",
        "correctness",
        "Replace the forced failure with the intended assertion and add a passing-path check.",
    ),
)


def _check_roast(input_data: ChallengeInput, metadata: Mapping[str, Any]) -> list[Finding]:
    findings: list[Finding] = []
    added_lines = _added_diff_lines(input_data.diff)
    for name, pattern, severity, category, remediation in _ROAST_PATTERNS:
        match = next(((line_number, line) for line_number, line in added_lines if re.search(pattern, line)), None)
        if match is None:
            continue
        line_number, line = match
        findings.append(_finding(
            f"MF-ROAST-{name.upper()}",
            severity,
            category,
            f"Added diff line {line_number} contains a {name.replace('-', ' ')}: {line.strip()}",
            evidence=(f"diff.additions[{line_number}]",),
            remediation=remediation,
        ))

    benchmark = _section_mapping(_section(metadata, "benchmark", "benchmark_results"))
    if benchmark is not None and benchmark.get("regression") is True:
        findings.append(_finding(
            "MF-ROAST-BENCHMARK-REGRESSION",
            "blocking",
            "performance",
            "Roast detected a benchmark regression in the supplied performance metadata.",
            evidence=(_metadata_ref("benchmark", ".regression"),),
            remediation="Compare the regression against the accepted budget, fix the cause, and rerun the benchmark.",
        ))

    hardware = _section_mapping(_section(metadata, "hardware", "hardware_metadata", "hardware_evidence"))
    if hardware is not None:
        status = hardware.get("status")
        available = hardware.get("available")
        if status in {"failed", "error", "timeout"} or available is False:
            findings.append(_finding(
                "MF-ROAST-HARDWARE-EVIDENCE",
                "blocking",
                "performance",
                "Roast detected failed or unavailable hardware evidence.",
                evidence=(_metadata_ref("hardware"),),
                remediation="Resolve the hardware qualification failure and capture a fresh hardware result.",
            ))
    return findings


def run_challenge(
    context: TaskContext,
    *,
    changed_paths: Iterable[str] = (),
    evidence: EvidenceBundle | None = None,
    risk_profile: str | Mapping[str, Any] | None = None,
    diff: str = "",
    metadata: Mapping[str, Any] | None = None,
    findings: Iterable[Finding] = (),
) -> ChallengeResult:
    """Run the selected challenge checkers and return one decision.

    ``blocked`` means required inputs/evidence are missing.  ``repair`` means
    the inputs are present but at least one open blocking finding has a local
    remediation.  ``pass`` means the selected checks completed without an open
    blocking finding.
    """

    profile = risk_profile if risk_profile is not None else context.risk
    enabled = select_checkers(profile)
    request = ChallengeInput(
        context=context,
        changed_paths=tuple(dict.fromkeys(changed_paths)),
        evidence=evidence,
        risk_profile=profile,
        diff=diff,
        metadata=dict(metadata or {}),
        findings=tuple(findings),
    )
    _validate_findings(request.findings)
    result_findings: list[Finding] = list(request.findings)
    merged_metadata = _metadata(request)
    evidence_blockers: list[str] = []

    # Evidence is checked whenever a profile selected the evidence checker, and
    # always as the prerequisite for a challenge.  This keeps component tasks
    # from silently passing an absent bundle while preserving their smaller
    # checker list.
    evidence_findings, blockers = _check_evidence(request, merged_metadata)
    if "evidence" in enabled or evidence_findings:
        result_findings.extend(evidence_findings)
        evidence_blockers.extend(blockers)

    if "correctness" in enabled:
        result_findings.extend(_check_correctness(request))
    if "boundary" in enabled:
        result_findings.extend(_check_boundary(request))
    if "architecture" in enabled:
        result_findings.extend(_check_architecture(merged_metadata))
    if "performance" in enabled:
        performance_findings, blockers = _check_performance(merged_metadata)
        result_findings.extend(performance_findings)
        evidence_blockers.extend(blockers)
    # The selected profile is the policy authority for challenge behavior.
    # Callers may construct a context before routing it, so context.risk can
    # legitimately lag behind an explicitly supplied profile document.
    if _profile_id(profile) == "release":
        qualification_findings, blockers = _check_release_qualification(merged_metadata)
        result_findings.extend(qualification_findings)
        evidence_blockers.extend(blockers)
    if "roast" in enabled:
        result_findings.extend(_check_roast(request, merged_metadata))

    try:
        result_findings = findings_from_dicts(finding.to_dict() for finding in result_findings)
    except ValueError as error:
        raise ChallengeError(str(error)) from error
    _validate_findings(result_findings)

    blocking = blocking_findings(result_findings)
    if evidence_blockers:
        decision = "blocked"
    elif blocking:
        decision = "repair"
    else:
        decision = "pass"
    summary = {
        "decision": decision,
        "changed_paths": list(request.changed_paths),
        "evidence_present": evidence is not None and bool(evidence.results),
        "blocking_findings": len(blocking),
        "required_input_blockers": list(evidence_blockers),
    }
    return ChallengeResult(
        findings=tuple(result_findings),
        decision=decision,
        enabled_checkers=enabled,
        skipped_checkers=skipped_checkers(profile, enabled),
        summary=summary,
    )


def run_roast(
    *,
    changed_paths: Iterable[str] = (),
    diff: str = "",
    evidence: EvidenceBundle | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Finding, ...]:
    """Run only the Roast finding producer for direct plugin use."""

    normalized_paths = tuple(dict.fromkeys(changed_paths))
    context = TaskContext(
        objective="Roast challenge",
        success_conditions=("Roast findings are recorded",),
        scope=normalized_paths,
        risk="performance",
    )
    request = ChallengeInput(
        context=context,
        changed_paths=normalized_paths,
        evidence=evidence,
        risk_profile="performance",
        diff=diff,
        metadata=dict(metadata or {}),
    )
    return tuple(_check_roast(request, _metadata(request)))


def load_risk_profile(path: str, risk: str) -> Mapping[str, Any]:
    """Load one project risk profile without embedding project policy here."""

    from pathlib import Path

    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ChallengeError(f"could not load risk profile: {error}") from error
    profiles = document.get("profiles") if isinstance(document, Mapping) else None
    selected = profiles.get(risk) if isinstance(profiles, Mapping) else None
    if not isinstance(selected, Mapping):
        raise ChallengeError(f"risk profile not found: {risk}")
    return selected


__all__ = [
    "CHECKERS",
    "ChallengeError",
    "ChallengeInput",
    "ChallengeResult",
    "DEFAULT_CHALLENGE_BY_RISK",
    "load_risk_profile",
    "roast_enabled",
    "run_challenge",
    "run_roast",
    "select_checkers",
    "skipped_checkers",
]

"""Quality challenge and roast finding producers.

The challenge layer is deliberately independent from the lifecycle state
machine.  It consumes a task context, the paths and diff that were checked,
and an repo_evidence bundle, then returns findings plus one decision for the caller
to apply to the existing ``checking`` state.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .repo_context import RepoCheckSpec, RepoTaskContext
from .repo_diagnostics import RepoFinding, repo_blocking_findings, repo_findings_from_dicts
from .repo_evidence import RepoEvidenceBundle


REPO_CHECKERS = ("correctness", "boundary", "architecture", "performance", "evidence", "roast")
REPO_DECISIONS = frozenset({"pass", "repair", "blocked"})

# These defaults mirror the project repo_risk profile.  A caller can pass the
# loaded project profile to ``select_repo_checkers`` when it needs to avoid a second
# source of configuration.
REPO_DEFAULT_CHALLENGE_BY_RISK: dict[str, tuple[str, ...]] = {
    "maintenance": (),
    "component": ("correctness", "boundary"),
    "cross-component": ("correctness", "boundary", "architecture", "evidence"),
    "performance": ("correctness", "performance", "evidence", "roast"),
    "release": ("correctness", "boundary", "architecture", "performance", "evidence", "roast"),
}
REPO_ROAST_RISKS = frozenset({"performance", "release"})


class RepoChallengeError(ValueError):
    """Raised when challenge input or a finding violates the contract."""


@dataclass(frozen=True)
class RepoChallengeInput:
    """Inputs consumed by the challenge checkers.

    ``repo_metadata`` is an repo_optional overlay for repo_evidence producers that keep
    benchmark or hardware records beside, rather than inside, the repo_evidence
    bundle.  Evidence repo_metadata takes precedence over the overlay because it is
    captured at check time.
    """

    repo_context: RepoTaskContext
    repo_changed_paths: tuple[str, ...] = ()
    repo_evidence: RepoEvidenceBundle | None = None
    repo_risk_profile: str | Mapping[str, Any] | None = None
    repo_diff: str = ""
    repo_metadata: Mapping[str, Any] = field(default_factory=dict)
    repo_findings: tuple[RepoFinding, ...] = ()


@dataclass(frozen=True)
class RepoChallengeResult:
    """Unified challenge output with one actionable decision."""

    repo_findings: tuple[RepoFinding, ...]
    repo_decision: str
    repo_enabled_checkers: tuple[str, ...]
    repo_skipped_checkers: tuple[str, ...]
    repo_summary: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.repo_decision not in REPO_DECISIONS:
            raise ValueError(f"unknown challenge decision: {self.repo_decision}")
        ids = [finding.repo_id for finding in self.repo_findings]
        if len(ids) != len(set(ids)):
            raise ValueError("challenge finding ids must be unique")
        _validate_findings(self.repo_findings)

    @property
    def repo_blocking(self) -> tuple[RepoFinding, ...]:
        return tuple(repo_blocking_findings(self.repo_findings))

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_findings": [finding.to_dict() for finding in self.repo_findings],
            "repo_decision": self.repo_decision,
            "repo_enabled_checkers": list(self.repo_enabled_checkers),
            "repo_skipped_checkers": list(self.repo_skipped_checkers),
            "repo_summary": dict(self.repo_summary),
        }


def _profile_id(profile: str | Mapping[str, Any] | None) -> str:
    if profile is None:
        return "component"
    if isinstance(profile, str):
        return profile
    value = profile.get("repo_id") or profile.get("repo_risk")
    if isinstance(value, str) and value:
        return value
    return "component"


def _profile_document(profile: str | Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return one repo_risk profile object from either a profile or profile file."""

    if isinstance(profile, Mapping):
        profiles = profile.get("repo_profiles")
        if isinstance(profiles, Mapping):
            selected = profiles.get(_profile_id(profile))
            if isinstance(selected, Mapping):
                return selected
        return profile
    return {
        "repo_id": _profile_id(profile),
        "repo_challenge": list(REPO_DEFAULT_CHALLENGE_BY_RISK.get(_profile_id(profile), ())),
    }


def select_repo_checkers(profile: str | Mapping[str, Any] | None) -> tuple[str, ...]:
    """Select checkers declared by a project repo_risk profile.

    roast is intentionally gated by the repo_risk id.  A lower-repo_risk profile cannot
    opt into the performance/release roast path merely by carrying a stale
    ``challenge`` list.
    """

    risk_id = _profile_id(profile)
    document = _profile_document(profile)
    requested = document.get("repo_challenge")
    if not isinstance(requested, (list, tuple)):
        requested = REPO_DEFAULT_CHALLENGE_BY_RISK.get(risk_id, ())
    selected = tuple(item for item in requested if isinstance(item, str) and item in REPO_CHECKERS)
    if risk_id not in REPO_ROAST_RISKS:
        selected = tuple(item for item in selected if item != "roast")
    elif "roast" not in selected:
        selected = (*selected, "roast")
    return tuple(dict.fromkeys(selected))


def skipped_repo_checkers(profile: str | Mapping[str, Any] | None, enabled: Sequence[str]) -> tuple[str, ...]:
    selected = set(enabled)
    return tuple(item for item in REPO_CHECKERS if item not in selected)


def repo_roast_enabled(profile: str | Mapping[str, Any] | None) -> bool:
    return "roast" in select_repo_checkers(profile)


def _validate_findings(findings: Iterable[RepoFinding]) -> None:
    for finding in findings:
        if finding.repo_blocking:
            if not finding.repo_evidence:
                raise RepoChallengeError(f"blocking finding {finding.repo_id} requires an repo_evidence reference")
            if not finding.repo_remediation.strip():
                raise RepoChallengeError(f"blocking finding {finding.repo_id} requires repo_remediation")


def _finding(
    finding_id: str,
    repo_severity: str,
    repo_category: str,
    repo_claim: str,
    *,
    repo_evidence: Iterable[str],
    repo_remediation: str,
    repo_status: str = "open",
) -> RepoFinding:
    result = RepoFinding(
        repo_id=finding_id,
        repo_severity=repo_severity,
        repo_category=repo_category,
        repo_claim=repo_claim,
        repo_evidence=tuple(repo_evidence),
        repo_remediation=repo_remediation,
        repo_status=repo_status,
    )
    _validate_findings((result,))
    return result


def _metadata(input_data: RepoChallengeInput) -> dict[str, Any]:
    merged = dict(input_data.repo_metadata)
    if input_data.repo_evidence is not None:
        merged.update(dict(input_data.repo_evidence.repo_metadata))
    return merged


def _section(repo_metadata: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        value = repo_metadata.get(name)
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
    return f"repo_evidence.repo_results[{result_id}]"


def _path_ref(path: str) -> str:
    return f"repo_changed_paths[{path}]"


def _metadata_ref(name: str, suffix: str = "") -> str:
    return f"repo_evidence.repo_metadata.{name}{suffix}"


def _check_evidence(input_data: RepoChallengeInput, repo_metadata: Mapping[str, Any]) -> tuple[list[RepoFinding], list[str]]:
    findings: list[RepoFinding] = []
    repo_blockers: list[str] = []
    repo_evidence = input_data.repo_evidence
    if repo_evidence is None or not repo_evidence.repo_results:
        findings.append(_finding(
            "MF-EVIDENCE-001",
            "blocking",
            "evidence",
            "No executable check repo_evidence was recorded.",
            repo_evidence=("repo_evidence.repo_results",),
            repo_remediation="Run the declared repo_checks and persist their command output before challenging the change.",
        ))
        repo_blockers.append("required check repo_evidence is missing")
        return findings, repo_blockers

    identity = {
        "repo_base_revision": repo_evidence.repo_base_revision,
        "repo_head_revision": repo_evidence.repo_head_revision,
        "repo_content_digest": repo_evidence.repo_content_digest,
    }
    missing = [name for name, value in identity.items() if not isinstance(value, str) or not value]
    if missing:
        references = tuple(f"repo_evidence.{name}" for name in missing)
        findings.append(_finding(
            "MF-EVIDENCE-002",
            "blocking",
            "evidence",
            "Evidence is not bound to the checked repository identity.",
            repo_evidence=references,
            repo_remediation="Record base revision, HEAD revision, and content repo_digest when creating the repo_evidence bundle.",
        ))
        repo_blockers.append("repo_evidence identity is incomplete")

    for result in repo_evidence.repo_results:
        if result.repo_status in {"failed", "error", "timeout"}:
            findings.append(_finding(
                f"MF-CHECK-{result.repo_id}",
                "blocking",
                "correctness",
                f"Check {result.repo_id} did not pass ({result.repo_status}).",
                repo_evidence=(_result_ref(result.repo_id),),
                repo_remediation="Fix the reported check failure and rerun the declared repo_checks.",
            ))
        elif result.repo_status == "skipped" and not result.repo_optional:
            findings.append(_finding(
                f"MF-CHECK-{result.repo_id}",
                "blocking",
                "evidence",
                f"Required check {result.repo_id} was skipped.",
                repo_evidence=(_result_ref(result.repo_id),),
                repo_remediation="Run the required check or explicitly mark it repo_optional in the task context.",
            ))
    return findings, repo_blockers


def _check_correctness(input_data: RepoChallengeInput) -> list[RepoFinding]:
    if input_data.repo_evidence is None:
        return []
    findings: list[RepoFinding] = []
    for result in input_data.repo_evidence.repo_results:
        if result.repo_status in {"failed", "error", "timeout"}:
            finding_id = f"MF-CORRECTNESS-{result.repo_id}"
            findings.append(_finding(
                finding_id,
                "blocking",
                "correctness",
                f"Check {result.repo_id} reports an unsuccessful result ({result.repo_status}).",
                repo_evidence=(_result_ref(result.repo_id),),
                repo_remediation="Repair the failing behavior and rerun the check with captured output.",
            ))
    return findings


def _scope_contains(path: str, repo_scope: Sequence[str]) -> bool:
    if any(item in {"", ".", "./"} for item in repo_scope):
        return True
    return any(path == item or path.startswith(item.rstrip("/") + "/") for item in repo_scope)


def _check_boundary(input_data: RepoChallengeInput) -> list[RepoFinding]:
    findings: list[RepoFinding] = []
    repo_scope = tuple(input_data.repo_context.repo_scope)
    for path in input_data.repo_changed_paths:
        normalized = path.replace("\\", "/")
        parsed = PurePosixPath(normalized)
        if parsed.is_absolute() or ".." in parsed.parts:
            findings.append(_finding(
                "MF-BOUNDARY-001",
                "blocking",
                "boundary",
                f"Changed path escapes the repository boundary: {path}.",
                repo_evidence=(_path_ref(path),),
                repo_remediation="Use repository-relative paths and remove the escaping change from the task.",
            ))
        elif repo_scope and not _scope_contains(normalized, repo_scope):
            findings.append(_finding(
                f"MF-BOUNDARY-{len(findings) + 1:03d}",
                "blocking",
                "boundary",
                f"Changed path is outside the declared task repo_scope: {path}.",
                repo_evidence=(_path_ref(path),),
                repo_remediation="Move the change into the declared repo_scope or amend the task context before editing.",
            ))
        elif normalized in {"agent/repo-goal.json", "agent/repo_project/repo-plan.json"}:
            findings.append(_finding(
                "MF-BOUNDARY-GOAL",
                "blocking",
                "boundary",
                "Worker changes the canonical Goal or Plan authority.",
                repo_evidence=(_path_ref(path),),
                repo_remediation="Keep product acceptance state under the owning goal workflow and remove this path from the change.",
            ))
    return findings


def _check_architecture(repo_metadata: Mapping[str, Any]) -> list[RepoFinding]:
    raw = _section(repo_metadata, "architecture_violations", "architecture_findings")
    if raw is None:
        return []
    values = raw if isinstance(raw, list) else [raw]
    findings: list[RepoFinding] = []
    for index, item in enumerate(values, start=1):
        if isinstance(item, Mapping):
            repo_claim = str(item.get("repo_claim") or item.get("repo_message") or "Architecture constraint is violated.")
            repo_severity = str(item.get("repo_severity") or "blocking")
            reference = str(item.get("repo_evidence") or _metadata_ref("architecture_violations", f"[{index - 1}]"))
            repo_remediation = str(item.get("repo_remediation") or "Move the implementation behind the owning boundary and rerun architecture repo_checks.")
        else:
            repo_claim = str(item)
            repo_severity = "blocking"
            reference = _metadata_ref("architecture_violations", f"[{index - 1}]")
            repo_remediation = "Resolve the architecture violation and rerun the challenge."
        findings.append(_finding(
            f"MF-ARCHITECTURE-{index:03d}",
            repo_severity,
            "architecture",
            repo_claim,
            repo_evidence=(reference,),
            repo_remediation=repo_remediation,
        ))
    return findings


def _check_performance(repo_metadata: Mapping[str, Any]) -> tuple[list[RepoFinding], list[str]]:
    findings: list[RepoFinding] = []
    repo_blockers: list[str] = []
    benchmark = _section_mapping(_section(repo_metadata, "benchmark", "benchmark_results"))
    if benchmark is None:
        findings.append(_finding(
            "MF-PERFORMANCE-001",
            "blocking",
            "performance",
            "Performance challenge has no benchmark repo_evidence.",
            repo_evidence=(_metadata_ref("benchmark"),),
            repo_remediation="Run the declared benchmark and record its result and comparison repo_metadata.",
        ))
        repo_blockers.append("benchmark repo_evidence is missing")
        return findings, repo_blockers
    repo_status = benchmark.get("repo_status")
    repo_passed = benchmark.get("repo_passed")
    regression = benchmark.get("repo_regression")
    if repo_status in {"failed", "error", "timeout"} or repo_passed is False or regression is True:
        detail = "regression" if regression is True else f"repo_status {repo_status}" if repo_status else "repo_failed result"
        findings.append(_finding(
            "MF-PERFORMANCE-002",
            "blocking",
            "performance",
            f"Benchmark repo_evidence reports a performance problem ({detail}).",
            repo_evidence=(_metadata_ref("benchmark"),),
            repo_remediation="Investigate the benchmark result, correct the regression, and rerun the benchmark.",
        ))
    return findings, repo_blockers


def _check_release_qualification(repo_metadata: Mapping[str, Any]) -> tuple[list[RepoFinding], list[str]]:
    """Require an explicit release qualification result for release repo_risk."""

    qualification = _section_mapping(_section(repo_metadata, "qualification", "qualification_results"))
    if qualification is None:
        return [
            _finding(
                "MF-RELEASE-QUALIFICATION-001",
                "blocking",
                "evidence",
                "Release challenge has no qualification repo_evidence.",
                repo_evidence=(_metadata_ref("qualification"),),
                repo_remediation="Run the declared release qualification and record its repo_status in challenge repo_metadata.",
            )
        ], ["release qualification repo_evidence is missing"]
    repo_status = qualification.get("repo_status")
    repo_passed = qualification.get("repo_passed")
    if repo_status not in {"passed", "complete"} and repo_passed is not True:
        return [
            _finding(
                "MF-RELEASE-QUALIFICATION-002",
                "blocking",
                "evidence",
                "Release qualification repo_evidence is not marked repo_passed.",
                repo_evidence=(_metadata_ref("qualification"),),
                repo_remediation="Resolve the release qualification failure and capture a fresh passing result.",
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


def _check_roast(input_data: RepoChallengeInput, repo_metadata: Mapping[str, Any]) -> list[RepoFinding]:
    findings: list[RepoFinding] = []
    added_lines = _added_diff_lines(input_data.repo_diff)
    for name, pattern, repo_severity, repo_category, repo_remediation in _ROAST_PATTERNS:
        match = next(((line_number, line) for line_number, line in added_lines if re.search(pattern, line)), None)
        if match is None:
            continue
        line_number, line = match
        findings.append(_finding(
            f"MF-ROAST-{name.upper()}",
            repo_severity,
            repo_category,
            f"Added diff line {line_number} contains a {name.replace('-', ' ')}: {line.strip()}",
            repo_evidence=(f"diff.additions[{line_number}]",),
            repo_remediation=repo_remediation,
        ))

    benchmark = _section_mapping(_section(repo_metadata, "benchmark", "benchmark_results"))
    if benchmark is not None and benchmark.get("repo_regression") is True:
        findings.append(_finding(
            "MF-ROAST-BENCHMARK-REGRESSION",
            "blocking",
            "performance",
            "roast detected a benchmark regression in the supplied performance repo_metadata.",
            repo_evidence=(_metadata_ref("benchmark", ".regression"),),
            repo_remediation="Compare the regression against the accepted budget, fix the cause, and rerun the benchmark.",
        ))

    hardware = _section_mapping(_section(repo_metadata, "hardware", "hardware_metadata", "hardware_evidence"))
    if hardware is not None:
        repo_status = hardware.get("repo_status")
        available = hardware.get("repo_available")
        if repo_status in {"failed", "error", "timeout"} or available is False:
            findings.append(_finding(
                "MF-ROAST-HARDWARE-EVIDENCE",
                "blocking",
                "performance",
            "roast detected repo_failed or unavailable hardware repo_evidence.",
                repo_evidence=(_metadata_ref("hardware"),),
                repo_remediation="Resolve the hardware qualification failure and capture a fresh hardware result.",
            ))
    return findings


def run_repo_challenge(
    repo_context: RepoTaskContext,
    *,
    repo_changed_paths: Iterable[str] = (),
    repo_evidence: RepoEvidenceBundle | None = None,
    repo_risk_profile: str | Mapping[str, Any] | None = None,
    repo_diff: str = "",
    repo_metadata: Mapping[str, Any] | None = None,
    repo_findings: Iterable[RepoFinding] = (),
) -> RepoChallengeResult:
    """Run the selected challenge checkers and return one decision.

    ``blocked`` means required inputs/repo_evidence are missing.  ``repair`` means
    the inputs are present but at least one open blocking finding has a local
    repo_remediation.  ``pass`` means the selected repo_checks completed without an open
    blocking finding.
    """

    profile = repo_risk_profile if repo_risk_profile is not None else repo_context.repo_risk
    enabled = select_repo_checkers(profile)
    request = RepoChallengeInput(
        repo_context=repo_context,
        repo_changed_paths=tuple(dict.fromkeys(repo_changed_paths)),
        repo_evidence=repo_evidence,
        repo_risk_profile=profile,
        repo_diff=repo_diff,
        repo_metadata=dict(repo_metadata or {}),
        repo_findings=tuple(repo_findings),
    )
    _validate_findings(request.repo_findings)
    result_findings: list[RepoFinding] = list(request.repo_findings)
    merged_metadata = _metadata(request)
    evidence_blockers: list[str] = []

    # Evidence is checked whenever a profile selected the repo_evidence checker, and
    # always as the prerequisite for a challenge.  This keeps component tasks
    # from silently passing an absent bundle while preserving their smaller
    # checker list.
    evidence_findings, repo_blockers = _check_evidence(request, merged_metadata)
    if "evidence" in enabled or evidence_findings:
        result_findings.extend(evidence_findings)
        evidence_blockers.extend(repo_blockers)

    if "correctness" in enabled:
        result_findings.extend(_check_correctness(request))
    if "boundary" in enabled:
        result_findings.extend(_check_boundary(request))
    if "architecture" in enabled:
        result_findings.extend(_check_architecture(merged_metadata))
    if "performance" in enabled:
        performance_findings, repo_blockers = _check_performance(merged_metadata)
        result_findings.extend(performance_findings)
        evidence_blockers.extend(repo_blockers)
    # The selected profile is the policy authority for challenge behavior.
    # Callers may construct a context before routing it, so context.repo_risk can
    # legitimately lag behind an explicitly supplied profile document.
    if _profile_id(profile) == "release":
        qualification_findings, repo_blockers = _check_release_qualification(merged_metadata)
        result_findings.extend(qualification_findings)
        evidence_blockers.extend(repo_blockers)
    if "roast" in enabled:
        result_findings.extend(_check_roast(request, merged_metadata))

    try:
        result_findings = repo_findings_from_dicts(finding.to_dict() for finding in result_findings)
    except ValueError as error:
        raise RepoChallengeError(str(error)) from error
    _validate_findings(result_findings)

    blocking = repo_blocking_findings(result_findings)
    if evidence_blockers:
        decision = "blocked"
    elif blocking:
        decision = "repair"
    else:
        decision = "pass"
    summary = {
        "decision": decision,
        "repo_changed_paths": list(request.repo_changed_paths),
        "evidence_present": repo_evidence is not None and bool(repo_evidence.repo_results),
        "repo_blocking_findings": len(blocking),
        "required_input_blockers": list(evidence_blockers),
    }
    return RepoChallengeResult(
        repo_findings=tuple(result_findings),
        repo_decision=decision,
        repo_enabled_checkers=enabled,
        repo_skipped_checkers=skipped_repo_checkers(profile, enabled),
        repo_summary=summary,
    )


def challenge_repo_task(
    task: Mapping[str, Any],
    *,
    repo_checks: Sequence[RepoCheckSpec] = (),
    repo_changed_paths: Iterable[str] = (),
    repo_evidence: RepoEvidenceBundle | None = None,
    repo_diff: str = "",
    repo_metadata: Mapping[str, Any] | None = None,
) -> RepoChallengeResult:
    """Challenge one plan task using the same contract at every boundary."""

    context = RepoTaskContext(
        repo_objective=str(task.get("repo_outcome") or task.get("repo_title") or task.get("repo_id") or "task"),
        repo_success_conditions=tuple(str(item) for item in task.get("repo_acceptance", ())),
        repo_scope=tuple(str(item) for item in task.get("repo_scope", ())) or (".",),
        repo_owner=str(task.get("repo_owner", "project")),
        repo_risk=str(task.get("repo_risk", "component")),
        repo_checks=tuple(repo_checks),
        repo_task_id=str(task.get("repo_id", "task")),
        repo_outcome=str(task.get("repo_outcome") or task.get("repo_title") or "task"),
        repo_shell_profile=task.get("repo_shell_profile"),
        repo_metadata=dict(repo_metadata or {}),
    )
    return run_repo_challenge(
        context,
        repo_changed_paths=repo_changed_paths,
        repo_evidence=repo_evidence,
        repo_risk_profile=str(task.get("repo_risk", "component")),
        repo_diff=repo_diff,
        repo_metadata=repo_metadata,
    )


def run_repo_roast(
    *,
    repo_changed_paths: Iterable[str] = (),
    repo_diff: str = "",
    repo_evidence: RepoEvidenceBundle | None = None,
    repo_metadata: Mapping[str, Any] | None = None,
) -> tuple[RepoFinding, ...]:
    """Run only the roast finding producer for direct plugin use."""

    normalized_paths = tuple(dict.fromkeys(repo_changed_paths))
    context = RepoTaskContext(
        repo_objective="roast challenge",
        repo_success_conditions=("roast findings are recorded",),
        repo_scope=normalized_paths,
        repo_risk="performance",
    )
    request = RepoChallengeInput(
        repo_context=context,
        repo_changed_paths=normalized_paths,
        repo_evidence=repo_evidence,
        repo_risk_profile="performance",
        repo_diff=repo_diff,
        repo_metadata=dict(repo_metadata or {}),
    )
    return tuple(_check_roast(request, _metadata(request)))


def load_repo_risk_profile(path: str, repo_risk: str) -> Mapping[str, Any]:
    """Load one project repo_risk profile without embedding project policy here."""

    from pathlib import Path

    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RepoChallengeError(f"could not load repo_risk profile: {error}") from error
    profiles = document.get("repo_profiles") if isinstance(document, Mapping) else None
    selected = profiles.get(repo_risk) if isinstance(profiles, Mapping) else None
    if not isinstance(selected, Mapping):
        raise RepoChallengeError(f"repo_risk profile not found: {repo_risk}")
    return selected


__all__ = [
    "REPO_CHECKERS",
    "RepoChallengeError",
    "RepoChallengeInput",
    "RepoChallengeResult",
    "REPO_DEFAULT_CHALLENGE_BY_RISK",
    "load_repo_risk_profile",
    "repo_roast_enabled",
    "run_repo_challenge",
    "challenge_repo_task",
    "run_repo_roast",
    "select_repo_checkers",
    "skipped_repo_checkers",
]

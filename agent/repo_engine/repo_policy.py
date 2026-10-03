"""Project policy loading and deterministic task routing.

The generic engine owns the routing algorithm.  The contents of repo_owner cards
and repo_risk profiles remain project data under ``agent/repo_project``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .repo_context import RepoCheckSpec, RepoContextError, RepoTaskContext, validate_repo_context


class RepoPolicyError(ValueError):
    """Raised when project policy data is malformed or cannot route a task."""


REPO_RISK_ORDER = {"maintenance": 0, "component": 1, "cross-component": 2, "performance": 3, "release": 4}
REPO_VALID_RISKS = frozenset(REPO_RISK_ORDER)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RepoPolicyError(f"cannot read project policy {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise RepoPolicyError(f"project policy {path} must contain an object")
    return value


def _path(value: str) -> str:
    normalized = str(value).replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.rstrip("/") or "."


def _matches(scope_path: str, source_root: str) -> bool:
    path = _path(scope_path)
    root = _path(source_root)
    if root == ".":
        return True
    return path == root or path.startswith(root + "/") or root.startswith(path + "/")


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return tuple(result)


@dataclass(frozen=True)
class RepoOwnerCard:
    repo_id: str
    repo_label: str
    repo_source_roots: tuple[str, ...]
    repo_required_checks: tuple[str, ...]
    repo_evidence: tuple[str, ...]
    repo_must_not_own: tuple[str, ...] = ()
    repo_escalate_to: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, source: str = "repo_owner") -> "RepoOwnerCard":
        card_id = value.get("repo_id")
        if not isinstance(card_id, str) or not card_id.strip():
            raise RepoPolicyError(f"{source} requires a non-empty id")

        def strings(key: str, *, required: bool = False) -> tuple[str, ...]:
            raw = value.get(key, [])
            if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
                raise RepoPolicyError(f"{source}.{key} must be a list of non-empty strings")
            if required and not raw:
                raise RepoPolicyError(f"{source}.{key} must not be empty")
            return _unique(item.strip() for item in raw)

        return cls(
            repo_id=card_id.strip(),
            repo_label=str(value.get("repo_label", card_id)).strip() or card_id.strip(),
            repo_source_roots=tuple(_path(item) for item in strings("repo_source_roots", required=True)),
            repo_required_checks=strings("repo_required_checks", required=True),
            repo_evidence=strings("repo_evidence", required=True),
            repo_must_not_own=strings("repo_must_not_own"),
            repo_escalate_to=strings("repo_escalate_to"),
        )


@dataclass(frozen=True)
class RepoRiskProfile:
    repo_id: str
    repo_use_for: tuple[str, ...]
    repo_required_checks: tuple[str, ...]
    repo_challenge: tuple[str, ...]
    repo_delivery_evidence: tuple[str, ...]
    repo_manual_review: bool = False

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, source: str = "repo_risk profile") -> "RepoRiskProfile":
        profile_id = value.get("repo_id")
        if not isinstance(profile_id, str) or profile_id not in REPO_VALID_RISKS:
            raise RepoPolicyError(f"{source} has invalid id")

        def strings(key: str, *, required: bool = False) -> tuple[str, ...]:
            raw = value.get(key, [])
            if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
                raise RepoPolicyError(f"{source}.{key} must be a list of non-empty strings")
            if required and not raw:
                raise RepoPolicyError(f"{source}.{key} must not be empty")
            return _unique(item.strip() for item in raw)

        repo_manual_review = value.get("repo_manual_review", False)
        if not isinstance(repo_manual_review, bool):
            raise RepoPolicyError(f"{source}.repo_manual_review must be boolean")
        return cls(
            repo_id=profile_id,
            repo_use_for=strings("repo_use_for"),
            repo_required_checks=strings("repo_required_checks", required=True),
            repo_challenge=strings("repo_challenge"),
            repo_delivery_evidence=strings("repo_delivery_evidence", required=True),
            repo_manual_review=repo_manual_review,
        )


@dataclass(frozen=True)
class RepoRoutingDecision:
    """The project-specific result of orienting one task."""

    repo_owner: str
    repo_owner_cards: tuple[RepoOwnerCard, ...]
    repo_risk: str
    repo_risk_profile: RepoRiskProfile
    repo_required_checks: tuple[str, ...]
    repo_requested_checks: tuple[str, ...]
    repo_unowned_paths: tuple[str, ...] = ()

    @property
    def repo_owner_ids(self) -> tuple[str, ...]:
        return tuple(card.repo_id for card in self.repo_owner_cards)

    @property
    def repo_selected_checks(self) -> tuple[str, ...]:
        return self.repo_required_checks

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_owner": self.repo_owner,
            "repo_owner_cards": list(self.repo_owner_ids),
            "repo_risk": self.repo_risk,
            "repo_risk_profile": self.repo_risk_profile.repo_id,
            "repo_required_checks": list(self.repo_required_checks),
            "repo_requested_checks": list(self.repo_requested_checks),
            "repo_selected_checks": list(self.repo_selected_checks),
            "repo_unowned_paths": list(self.repo_unowned_paths),
        }


class RepoProjectPolicy:
    """Loaded repo_owner and repo_risk data used by the generic routing algorithm."""

    def __init__(
        self,
        *,
        repo_owners: Sequence[RepoOwnerCard],
        repo_profiles: Mapping[str, RepoRiskProfile],
        repo_selection: Mapping[str, str] | None = None,
        repo_default_risk: str = "component",
    ) -> None:
        self.repo_owners = tuple(repo_owners)
        self.repo_profiles = dict(repo_profiles)
        self.repo_selection = dict(repo_selection or {})
        self.repo_default_risk = repo_default_risk
        if self.repo_default_risk not in self.repo_profiles or self.repo_default_risk not in REPO_VALID_RISKS:
            raise RepoPolicyError(f"unknown default repo_risk profile: {self.repo_default_risk}")

    @classmethod
    def load(cls, root: str | Path) -> "RepoProjectPolicy":
        root_path = Path(root)
        project_dir = root_path / "agent" / "repo_project"
        if (root_path / "repo-risk-profiles.json").is_file():
            project_dir = root_path
        risk_document = _read_json(project_dir / "repo-risk-profiles.json")
        raw_profiles = risk_document.get("repo_profiles")
        if not isinstance(raw_profiles, Mapping):
            raise RepoPolicyError("repo-risk-profiles.json.repo_profiles must be an object")
        profiles = {
            profile_id: RepoRiskProfile.from_dict(value, source=f"repo_risk profile {profile_id}")
            for profile_id, value in raw_profiles.items()
            if isinstance(profile_id, str) and isinstance(value, Mapping)
        }
        if set(profiles) != set(raw_profiles):
            raise RepoPolicyError("repo_risk profile keys must map to objects")
        selection_document = risk_document.get("repo_selection", {})
        if not isinstance(selection_document, Mapping):
            raise RepoPolicyError("repo-risk-profiles.json.repo_selection must be an object")
        repo_default_risk = selection_document.get("repo_default", "component")
        if not isinstance(repo_default_risk, str):
            raise RepoPolicyError("repo-risk-profiles.json.repo_selection.repo_default must be a string")
        raw_escalations = selection_document.get("repo_escalate_for", {})
        if not isinstance(raw_escalations, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in raw_escalations.items()
        ):
            raise RepoPolicyError("repo-risk-profiles.json.repo_selection.repo_escalate_for must map strings to strings")

        owners_dir = project_dir / "repo_owners"
        repo_owners: list[RepoOwnerCard] = []
        for path in sorted(owners_dir.glob("*.json")):
            repo_owners.append(RepoOwnerCard.from_dict(_read_json(path), source=str(path)))
        if not repo_owners:
            raise RepoPolicyError(f"no repo_owner cards found under {owners_dir}")
        return cls(repo_owners=repo_owners, repo_profiles=profiles, repo_selection=raw_escalations, repo_default_risk=repo_default_risk)

    def matching_owners(self, repo_scope: Iterable[str]) -> tuple[RepoOwnerCard, ...]:
        scope_paths = tuple(_path(item) for item in repo_scope)
        if not scope_paths:
            return ()
        return tuple(
            card
            for card in self.repo_owners
            if any(_matches(path, root) for path in scope_paths for root in card.repo_source_roots)
        )

    def _risk_from_signals(self, repo_scope: Iterable[str], repo_objective: str, repo_owner_cards: Sequence[RepoOwnerCard]) -> str:
        combined = " ".join([*(str(item) for item in repo_scope), repo_objective]).lower().replace("_", "-")
        selected = self.repo_default_risk
        if len(repo_owner_cards) > 1:
            selected = max(selected, "cross-component", key=REPO_RISK_ORDER.get)
        # Owner boundaries that are inherently cross-component are escalated
        # even when the repo_objective itself does not contain an explicit keyword.
        if any(card.repo_id in {"contracts", "compatibility", "lifecycle", "transport"} for card in repo_owner_cards):
            selected = max(selected, "cross-component", key=REPO_RISK_ORDER.get)
        for signal, profile_id in self.repo_selection.items():
            if signal.lower().replace("_", "-") in combined:
                if profile_id not in self.repo_profiles:
                    raise RepoPolicyError(f"repo_risk selection {signal} points to unknown profile {profile_id}")
                selected = max(selected, profile_id, key=REPO_RISK_ORDER.get)
        return selected

    def route(
        self,
        *,
        repo_scope: Iterable[str],
        repo_objective: str = "",
        requested_risk: str | None = None,
        repo_requested_checks: Iterable[str | RepoCheckSpec] = (),
    ) -> RepoRoutingDecision:
        if requested_risk is not None and requested_risk not in REPO_VALID_RISKS:
            raise RepoPolicyError(f"unknown requested repo_risk: {requested_risk}")
        cards = self.matching_owners(repo_scope)
        scope_paths = tuple(_path(item) for item in repo_scope)
        unowned = tuple(
            path for path in scope_paths if not any(_matches(path, root) for card in cards for root in card.repo_source_roots)
        )
        selected_risk = self._risk_from_signals(scope_paths, repo_objective, cards)
        if requested_risk is not None:
            selected_risk = max(selected_risk, requested_risk, key=REPO_RISK_ORDER.get)
        profile = self.repo_profiles[selected_risk]
        requested_ids = _unique(
            item.repo_id if isinstance(item, RepoCheckSpec) else str(item).strip() for item in repo_requested_checks
        )
        required = _unique(
            [*profile.repo_required_checks, *(check for card in cards for check in card.repo_required_checks), *requested_ids]
        )
        repo_owner = "+".join(card.repo_id for card in cards) or "project"
        return RepoRoutingDecision(
            repo_owner=repo_owner,
            repo_owner_cards=cards,
            repo_risk=selected_risk,
            repo_risk_profile=profile,
            repo_required_checks=required,
            repo_requested_checks=requested_ids,
            repo_unowned_paths=unowned,
        )


def load_repo_project_policy(root: str | Path) -> RepoProjectPolicy:
    """Load project policy from a repository root or directly from project/."""

    return RepoProjectPolicy.load(root)


def route_repo_task_context(
    context: RepoTaskContext,
    root: str | Path,
    *,
    repo_requested_checks: Iterable[str | RepoCheckSpec] = (),
    strict_ownership: bool = False,
) -> RepoTaskContext:
    """Apply repo_owner/repo_risk/check routing to an immutable task context.

    Required repo_checks are policy identifiers.  Concrete command specs already
    supplied by the caller remain intact and their ids are recorded as
    requested additions in the policy repo_metadata.
    """

    validate_repo_context(context)
    policy = load_repo_project_policy(root)
    decision = policy.route(
        repo_scope=context.repo_scope,
        repo_objective=context.repo_objective,
        requested_risk=context.repo_risk,
        repo_requested_checks=[*context.repo_checks, *tuple(repo_requested_checks)],
    )
    if strict_ownership and decision.repo_unowned_paths:
        raise RepoContextError("repo_scope paths have no project repo_owner: " + ", ".join(decision.repo_unowned_paths))
    repo_metadata = dict(context.repo_metadata)
    repo_metadata["policy"] = decision.to_dict()
    return replace(context, repo_owner=decision.repo_owner, repo_risk=decision.repo_risk, repo_metadata=repo_metadata)


__all__ = [
    "RepoOwnerCard",
    "RepoPolicyError",
    "RepoProjectPolicy",
    "RepoRiskProfile",
    "RepoRoutingDecision",
    "REPO_VALID_RISKS",
    "load_repo_project_policy",
    "route_repo_task_context",
]

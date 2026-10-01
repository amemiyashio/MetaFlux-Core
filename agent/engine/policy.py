"""Project policy loading and deterministic task routing.

The generic engine owns the routing algorithm.  The contents of owner cards
and risk profiles remain project data under ``agent/project``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .context import CheckSpec, ContextError, TaskContext, validate_context


class PolicyError(ValueError):
    """Raised when project policy data is malformed or cannot route a task."""


RISK_ORDER = {"maintenance": 0, "component": 1, "cross-component": 2, "performance": 3, "release": 4}
VALID_RISKS = frozenset(RISK_ORDER)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PolicyError(f"cannot read project policy {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise PolicyError(f"project policy {path} must contain an object")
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
class OwnerCard:
    id: str
    label: str
    source_roots: tuple[str, ...]
    required_checks: tuple[str, ...]
    evidence: tuple[str, ...]
    must_not_own: tuple[str, ...] = ()
    escalate_to: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, source: str = "owner") -> "OwnerCard":
        card_id = value.get("id")
        if not isinstance(card_id, str) or not card_id.strip():
            raise PolicyError(f"{source} requires a non-empty id")

        def strings(key: str, *, required: bool = False) -> tuple[str, ...]:
            raw = value.get(key, [])
            if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
                raise PolicyError(f"{source}.{key} must be a list of non-empty strings")
            if required and not raw:
                raise PolicyError(f"{source}.{key} must not be empty")
            return _unique(item.strip() for item in raw)

        return cls(
            id=card_id.strip(),
            label=str(value.get("label", card_id)).strip() or card_id.strip(),
            source_roots=tuple(_path(item) for item in strings("source_roots", required=True)),
            required_checks=strings("required_checks", required=True),
            evidence=strings("evidence", required=True),
            must_not_own=strings("must_not_own"),
            escalate_to=strings("escalate_to"),
        )


@dataclass(frozen=True)
class RiskProfile:
    id: str
    use_for: tuple[str, ...]
    required_checks: tuple[str, ...]
    challenge: tuple[str, ...]
    delivery_evidence: tuple[str, ...]
    manual_review: bool = False

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, source: str = "risk profile") -> "RiskProfile":
        profile_id = value.get("id")
        if not isinstance(profile_id, str) or profile_id not in VALID_RISKS:
            raise PolicyError(f"{source} has invalid id")

        def strings(key: str, *, required: bool = False) -> tuple[str, ...]:
            raw = value.get(key, [])
            if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
                raise PolicyError(f"{source}.{key} must be a list of non-empty strings")
            if required and not raw:
                raise PolicyError(f"{source}.{key} must not be empty")
            return _unique(item.strip() for item in raw)

        manual_review = value.get("manual_review", False)
        if not isinstance(manual_review, bool):
            raise PolicyError(f"{source}.manual_review must be boolean")
        return cls(
            id=profile_id,
            use_for=strings("use_for"),
            required_checks=strings("required_checks", required=True),
            challenge=strings("challenge"),
            delivery_evidence=strings("delivery_evidence", required=True),
            manual_review=manual_review,
        )


@dataclass(frozen=True)
class RoutingDecision:
    """The project-specific result of orienting one task."""

    owner: str
    owner_cards: tuple[OwnerCard, ...]
    risk: str
    risk_profile: RiskProfile
    required_checks: tuple[str, ...]
    requested_checks: tuple[str, ...]
    unowned_paths: tuple[str, ...] = ()

    @property
    def owner_ids(self) -> tuple[str, ...]:
        return tuple(card.id for card in self.owner_cards)

    @property
    def selected_checks(self) -> tuple[str, ...]:
        return self.required_checks

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "owner_cards": list(self.owner_ids),
            "risk": self.risk,
            "risk_profile": self.risk_profile.id,
            "required_checks": list(self.required_checks),
            "requested_checks": list(self.requested_checks),
            "selected_checks": list(self.selected_checks),
            "unowned_paths": list(self.unowned_paths),
        }


class ProjectPolicy:
    """Loaded owner and risk data used by the generic routing algorithm."""

    def __init__(
        self,
        *,
        owners: Sequence[OwnerCard],
        profiles: Mapping[str, RiskProfile],
        selection: Mapping[str, str] | None = None,
        default_risk: str = "component",
    ) -> None:
        self.owners = tuple(owners)
        self.profiles = dict(profiles)
        self.selection = dict(selection or {})
        self.default_risk = default_risk
        if self.default_risk not in self.profiles or self.default_risk not in VALID_RISKS:
            raise PolicyError(f"unknown default risk profile: {self.default_risk}")

    @classmethod
    def load(cls, root: str | Path) -> "ProjectPolicy":
        root_path = Path(root)
        project_dir = root_path / "agent" / "project"
        if (root_path / "risk-profiles.json").is_file():
            project_dir = root_path
        risk_document = _read_json(project_dir / "risk-profiles.json")
        raw_profiles = risk_document.get("profiles")
        if not isinstance(raw_profiles, Mapping):
            raise PolicyError("risk-profiles.json.profiles must be an object")
        profiles = {
            profile_id: RiskProfile.from_dict(value, source=f"risk profile {profile_id}")
            for profile_id, value in raw_profiles.items()
            if isinstance(profile_id, str) and isinstance(value, Mapping)
        }
        if set(profiles) != set(raw_profiles):
            raise PolicyError("risk profile keys must map to objects")
        selection_document = risk_document.get("selection", {})
        if not isinstance(selection_document, Mapping):
            raise PolicyError("risk-profiles.json.selection must be an object")
        default_risk = selection_document.get("default", "component")
        if not isinstance(default_risk, str):
            raise PolicyError("risk-profiles.json.selection.default must be a string")
        raw_escalations = selection_document.get("escalate_for", {})
        if not isinstance(raw_escalations, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in raw_escalations.items()
        ):
            raise PolicyError("risk-profiles.json.selection.escalate_for must map strings to strings")

        owners_dir = project_dir / "owners"
        owners: list[OwnerCard] = []
        for path in sorted(owners_dir.glob("*.json")):
            owners.append(OwnerCard.from_dict(_read_json(path), source=str(path)))
        if not owners:
            raise PolicyError(f"no owner cards found under {owners_dir}")
        return cls(owners=owners, profiles=profiles, selection=raw_escalations, default_risk=default_risk)

    def matching_owners(self, scope: Iterable[str]) -> tuple[OwnerCard, ...]:
        scope_paths = tuple(_path(item) for item in scope)
        if not scope_paths:
            return ()
        return tuple(
            card
            for card in self.owners
            if any(_matches(path, root) for path in scope_paths for root in card.source_roots)
        )

    def _risk_from_signals(self, scope: Iterable[str], objective: str, owner_cards: Sequence[OwnerCard]) -> str:
        combined = " ".join([*(str(item) for item in scope), objective]).lower().replace("_", "-")
        selected = self.default_risk
        if len(owner_cards) > 1:
            selected = max(selected, "cross-component", key=RISK_ORDER.get)
        # Owner boundaries that are inherently cross-component are escalated
        # even when the objective itself does not contain an explicit keyword.
        if any(card.id in {"contracts", "compatibility", "lifecycle", "transport"} for card in owner_cards):
            selected = max(selected, "cross-component", key=RISK_ORDER.get)
        for signal, profile_id in self.selection.items():
            if signal.lower().replace("_", "-") in combined:
                if profile_id not in self.profiles:
                    raise PolicyError(f"risk selection {signal} points to unknown profile {profile_id}")
                selected = max(selected, profile_id, key=RISK_ORDER.get)
        return selected

    def route(
        self,
        *,
        scope: Iterable[str],
        objective: str = "",
        requested_risk: str | None = None,
        requested_checks: Iterable[str | CheckSpec] = (),
    ) -> RoutingDecision:
        if requested_risk is not None and requested_risk not in VALID_RISKS:
            raise PolicyError(f"unknown requested risk: {requested_risk}")
        cards = self.matching_owners(scope)
        scope_paths = tuple(_path(item) for item in scope)
        unowned = tuple(
            path for path in scope_paths if not any(_matches(path, root) for card in cards for root in card.source_roots)
        )
        selected_risk = self._risk_from_signals(scope_paths, objective, cards)
        if requested_risk is not None:
            selected_risk = max(selected_risk, requested_risk, key=RISK_ORDER.get)
        profile = self.profiles[selected_risk]
        requested_ids = _unique(
            item.id if isinstance(item, CheckSpec) else str(item).strip() for item in requested_checks
        )
        required = _unique(
            [*profile.required_checks, *(check for card in cards for check in card.required_checks), *requested_ids]
        )
        owner = "+".join(card.id for card in cards) or "project"
        return RoutingDecision(
            owner=owner,
            owner_cards=cards,
            risk=selected_risk,
            risk_profile=profile,
            required_checks=required,
            requested_checks=requested_ids,
            unowned_paths=unowned,
        )


def load_project_policy(root: str | Path) -> ProjectPolicy:
    """Load project policy from a repository root or directly from project/."""

    return ProjectPolicy.load(root)


def route_task_context(
    context: TaskContext,
    root: str | Path,
    *,
    requested_checks: Iterable[str | CheckSpec] = (),
    strict_ownership: bool = False,
) -> TaskContext:
    """Apply owner/risk/check routing to an immutable task context.

    Required checks are policy identifiers.  Concrete command specs already
    supplied by the caller remain intact and their ids are recorded as
    requested additions in the policy metadata.
    """

    validate_context(context)
    policy = load_project_policy(root)
    decision = policy.route(
        scope=context.scope,
        objective=context.objective,
        requested_risk=context.risk,
        requested_checks=[*context.checks, *tuple(requested_checks)],
    )
    if strict_ownership and decision.unowned_paths:
        raise ContextError("scope paths have no project owner: " + ", ".join(decision.unowned_paths))
    metadata = dict(context.metadata)
    metadata["policy"] = decision.to_dict()
    return replace(context, owner=decision.owner, risk=decision.risk, metadata=metadata)


resolve_task_context = route_task_context


__all__ = [
    "OwnerCard",
    "PolicyError",
    "ProjectPolicy",
    "RiskProfile",
    "RoutingDecision",
    "VALID_RISKS",
    "load_project_policy",
    "resolve_task_context",
    "route_task_context",
]

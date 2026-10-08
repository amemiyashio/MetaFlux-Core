"""Load executable challenge policy from the project's single risk catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


class RepoPolicyError(ValueError):
    """Project challenge policy is missing or malformed."""


def load_repo_risk_profile(repo_risk: str, root: str | Path | None = None) -> Mapping[str, Any]:
    path = Path(root) / "agent/repo_project/repo-risk-profiles.json" if root else Path(__file__).resolve().parents[1] / "repo_project/repo-risk-profiles.json"
    # Minimal Git fixtures use the same shipped project policy, never a second
    # set of hardcoded checker defaults.
    if root is not None and not path.is_file():
        path = Path(__file__).resolve().parents[1] / "repo_project/repo-risk-profiles.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        profile = document["repo_profiles"][repo_risk]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RepoPolicyError(f"invalid project risk policy {path}: {repo_risk}") from error
    if not isinstance(profile, Mapping) or profile.get("repo_id") != repo_risk:
        raise RepoPolicyError(f"invalid project risk profile: {repo_risk}")
    checkers = profile.get("repo_challenge")
    if not isinstance(checkers, list) or not all(isinstance(item, str) and item for item in checkers):
        raise RepoPolicyError(f"invalid challenge list for risk: {repo_risk}")
    return profile


def load_repo_acceptance_policy(check_id: str, root: str | Path | None = None) -> Mapping[str, Any] | None:
    path = Path(root) / "agent/repo_project/repo-risk-profiles.json" if root else Path(__file__).resolve().parents[1] / "repo_project/repo-risk-profiles.json"
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    policies = document.get("repo_acceptance_policies", [])
    if not isinstance(policies, list):
        return None
    return next((policy for policy in policies
                 if policy.get("repo_check_id") == check_id), None)


__all__ = ["RepoPolicyError", "load_repo_risk_profile", "load_repo_acceptance_policy"]

"""Project-level candidate convergence facade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .repo_scheduler import RepoScheduler


@dataclass(frozen=True)
class RepoIntegrationResult:
    repo_status: str
    repo_candidate_group_id: str
    repo_winner_task_id: str
    repo_parent_task_id: str | None
    repo_integration_path: str | None
    repo_checks: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RepoIntegrationResult":
        return cls(
            str(value.get("repo_status")), str(value.get("repo_candidate_group_id")),
            str(value.get("repo_winner_task_id")), value.get("repo_parent_task_id"),
            value.get("repo_integration_path"), tuple(value.get("repo_integration_checks", ())),
        )


def settle_repo_candidates(
    scheduler: RepoScheduler,
    *,
    repo_candidate_group_id: str,
    repo_winner_task_id: str | None = None,
    repo_checks: Iterable[Sequence[str]] = (),
) -> RepoIntegrationResult:
    return RepoIntegrationResult.from_dict(scheduler.settle(
        repo_candidate_group_id=repo_candidate_group_id,
        repo_winner_task_id=repo_winner_task_id,
        repo_checks=repo_checks,
    ))


__all__ = ["RepoIntegrationResult", "settle_repo_candidates"]

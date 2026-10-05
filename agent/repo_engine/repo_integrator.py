"""Project-level candidate convergence service.

The scheduler owns leases and transactions; this service owns the public
project integration boundary used by the CLI and adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable, Sequence

from .repo_delivery import RepoDeliveryIdentity
from .repo_evidence import repo_evidence_from_dict
from .repo_git_guard import repo_snapshot
from .repo_publish import invoke_repo_transport, load_repo_transport, verify_repo_receipt
from .repo_plan import load_repo_plan, repo_plan_view
from .repo_scheduler import RepoScheduler


@dataclass(frozen=True)
class RepoIntegrationResult:
    repo_status: str
    repo_candidate_group_id: str
    repo_winner_task_id: str
    repo_parent_task_id: str | None
    repo_integration_path: str | None
    repo_checks: tuple[dict[str, Any], ...] = ()
    repo_details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "repo_status": self.repo_status,
            "repo_candidate_group_id": self.repo_candidate_group_id,
            "repo_winner_task_id": self.repo_winner_task_id,
            "repo_parent_task_id": self.repo_parent_task_id,
            "repo_integration_path": self.repo_integration_path,
            "repo_integration_checks": list(self.repo_checks),
        }
        if self.repo_details:
            result.update(self.repo_details)
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RepoIntegrationResult":
        return cls(
            str(value.get("repo_status")), str(value.get("repo_candidate_group_id")),
            str(value.get("repo_winner_task_id")), value.get("repo_parent_task_id"),
            value.get("repo_integration_path"), tuple(value.get("repo_integration_checks", ())), dict(value),
        )


class RepoIntegrator:
    """Project-facing integration API over the execution scheduler."""

    def __init__(self, scheduler: RepoScheduler) -> None:
        self.scheduler = scheduler

    def settle(
        self,
        *,
        repo_candidate_group_id: str,
        repo_winner_task_id: str | None = None,
        repo_checks: Iterable[Sequence[str]] = (),
    ) -> RepoIntegrationResult:
        return settle_repo_candidates(
            self.scheduler,
            repo_candidate_group_id=repo_candidate_group_id,
            repo_winner_task_id=repo_winner_task_id,
            repo_checks=repo_checks,
        )

    def integrate_parent(
        self,
        *,
        repo_parent_task_id: str,
        repo_checks: Iterable[Sequence[str]] = (),
    ) -> dict[str, Any]:
        return integrate_repo_parent(
            self.scheduler,
            repo_parent_task_id=repo_parent_task_id,
            repo_checks=repo_checks,
        )

    def deliver_parent(
        self,
        *,
        repo_parent_task_id: str,
        repo_publication: str = "local",
        repo_publish_transport: str | None = None,
    ) -> dict[str, Any]:
        """Publish the already-integrated parent result from the project root."""

        return deliver_repo_parent(
            self.scheduler,
            repo_parent_task_id=repo_parent_task_id,
            repo_publication=repo_publication,
            repo_publish_transport=repo_publish_transport,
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


def integrate_repo_parent(
    scheduler: RepoScheduler,
    *,
    repo_parent_task_id: str,
    repo_checks: Iterable[Sequence[str]] = (),
) -> dict[str, Any]:
    """Run the parent integration boundary through the integrator service."""

    return scheduler.integrate_parent(repo_parent_task_id=repo_parent_task_id, repo_checks=repo_checks)


def deliver_repo_parent(
    scheduler: RepoScheduler,
    *,
    repo_parent_task_id: str,
    repo_publication: str = "local",
    repo_publish_transport: str | None = None,
) -> dict[str, Any]:
    if repo_publication not in {"local", "commit", "publish"}:
        raise ValueError("repo_publication must be local, commit, or publish")
    plan = load_repo_plan(scheduler.root)
    parent = next((task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == repo_parent_task_id), None)
    if parent is None or parent.get("repo_task_kind") != "coordination":
        raise ValueError("delivery parent must be a coordination task")
    if parent.get("repo_status") != "delivered":
        raise ValueError("parent must be delivered by settle before project delivery")

    events = scheduler.inspect().get("repo_events", [])
    integrated = next(
        (
            event for event in events
            if event.get("repo_event_type") == "parent-integrated"
            and event.get("repo_task_id") == repo_parent_task_id
        ),
        None,
    )
    if integrated is None:
        raise ValueError("parent has no integration record")
    payload = integrated.get("repo_payload", {})
    integration_path = Path(str(payload.get("repo_integration_path", "")))
    integration_branch = str(payload.get("repo_integration_branch", ""))
    if not integration_path.is_dir() or not integration_branch:
        raise ValueError("integration worktree or branch is missing")
    evidence_path = scheduler.root / "agent" / "repo_tmp" / "harness" / f"repo-integration-{repo_parent_task_id}.json"
    if not evidence_path.is_file():
        raise ValueError("integration evidence is missing")
    evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=scheduler.root, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise ValueError("project root must be clean before delivery")
    merge = subprocess.run(["git", "merge", "--ff-only", integration_branch], cwd=scheduler.root, capture_output=True, text=True, check=False)
    if merge.returncode != 0:
        raise ValueError(merge.stderr.strip() or "integrated branch is not a fast-forward from project root")

    snapshot = repo_snapshot(scheduler.root)
    changed = tuple(
        line for line in subprocess.run(
            ["git", "diff", "--name-only", f"{evidence.repo_base_revision}..HEAD"],
            cwd=scheduler.root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines() if line.strip()
    )
    head = str(snapshot["repo_head_revision"])
    artifact: dict[str, Any] | None
    commit = head if repo_publication in {"commit", "publish"} else None
    if repo_publication == "local":
        artifact = {"repo_artifact_type": "local-delivery", "repo_integration_path": str(integration_path)}
    elif repo_publication == "commit":
        artifact = None
    else:
        metadata = {"repo_publish_transport": repo_publish_transport} if repo_publish_transport else None
        transport = load_repo_transport(scheduler.root, metadata)
        candidate = RepoDeliveryIdentity(
            repo_task_id=repo_parent_task_id,
            repo_objective=str(parent.get("repo_outcome") or parent.get("repo_title") or repo_parent_task_id),
            repo_base_revision=evidence.repo_base_revision,
            repo_head_revision=head,
            repo_content_digest=str(snapshot["repo_content_digest"]),
            repo_evidence_digest=evidence.repo_digest,
            repo_changed_paths=changed,
            repo_publication="publish",
            repo_commit=head,
            repo_toolchain_digest=evidence.repo_toolchain_digest,
            repo_artifact={"repo_artifact_type": "canonical-publish-request", "repo_transport_id": transport.repo_transport_id},
        )
        receipt = invoke_repo_transport(scheduler.root, candidate, transport)
        artifact = verify_repo_receipt(candidate, transport, receipt)
    delivery = RepoDeliveryIdentity(
        repo_task_id=repo_parent_task_id,
        repo_objective=str(parent.get("repo_outcome") or parent.get("repo_title") or repo_parent_task_id),
        repo_base_revision=evidence.repo_base_revision,
        repo_head_revision=head,
        repo_content_digest=str(snapshot["repo_content_digest"]),
        repo_evidence_digest=evidence.repo_digest,
        repo_changed_paths=changed,
        repo_publication=repo_publication,
        repo_commit=commit,
        repo_toolchain_digest=evidence.repo_toolchain_digest,
        repo_artifact=artifact,
    )
    delivery_path = scheduler.root / "agent" / "repo_tmp" / "harness" / "repo-delivery.json"
    delivery_path.parent.mkdir(parents=True, exist_ok=True)
    delivery_path.write_text(json.dumps(delivery.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"repo_status": "delivered", "repo_delivery": delivery.to_dict(), "repo_delivery_path": str(delivery_path)}


__all__ = ["RepoIntegrationResult", "RepoIntegrator", "deliver_repo_parent", "integrate_repo_parent", "settle_repo_candidates"]

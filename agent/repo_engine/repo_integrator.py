"""Project-level candidate convergence service.

The scheduler owns leases and transactions; this service owns the public
project integration boundary used by the CLI and adapters.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Iterable, Sequence

from .repo_delivery import RepoDeliveryIdentity
from .repo_evidence import repo_evidence_from_dict
from .repo_git_guard import repo_snapshot
from .repo_publish import invoke_repo_transport, load_repo_transport, verify_repo_receipt
from .repo_plan import load_repo_plan, repo_plan_view
from .repo_integration import _integrate_children, _settle_candidates
from .repo_scheduler import RepoScheduler, RepoSchedulerError
from .repo_scheduler_support import _assert_agent_tmp_path, _integration_record, _prune_empty_worktree_parents, _repo_product_dirty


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
    ) -> dict[str, Any]:
        return _settle_candidates(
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
        return _integrate_children(self.scheduler, repo_parent_task_id, tuple(repo_checks))

    def deliver_parent(
        self,
        *,
        repo_parent_task_id: str,
        repo_publication: str = "local",
        repo_publish_transport: str | None = None,
    ) -> dict[str, Any]:
        """Publish the already-integrated parent result from the project root."""

        scheduler = self.scheduler
        if repo_publication not in {"local", "commit", "publish"}:
            raise ValueError("repo_publication must be local, commit, or publish")
        plan = load_repo_plan(scheduler.root)
        parent = next((task for task in repo_plan_view(plan)["repo_tasks"] if task["repo_id"] == repo_parent_task_id), None)
        if parent is None or parent.get("repo_task_kind") != "coordination":
            raise ValueError("delivery parent must be a coordination task")
        if parent.get("repo_retained"):
            raise ValueError("retained tasks cannot be published")
        if parent.get("repo_status") != "delivered":
            raise ValueError("parent must be delivered by settle before project delivery")

        with scheduler._transaction() as connection:
            payload = _integration_record(connection, repo_parent_task_id)
        integration_path = _assert_agent_tmp_path(scheduler, Path(str(payload.get("repo_integration_path", ""))))
        integration_branch = str(payload.get("repo_integration_branch", ""))
        if not integration_path.is_dir() or not integration_branch:
            raise ValueError("integration worktree or branch is missing")
        evidence_path = scheduler.root / "agent" / "agent_tmp" / "harness" / f"repo-integration-{repo_parent_task_id}.json"
        if not evidence_path.is_file():
            raise ValueError("integration evidence is missing")
        evidence = repo_evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
        dirty = _repo_product_dirty(scheduler.root)
        if dirty:
            raise ValueError("project root has uncommitted product changes: " + ", ".join(dirty))
        integration_snapshot = repo_snapshot(integration_path)
        if (
            not evidence.repo_passed
            or evidence.repo_head_revision != integration_snapshot["repo_head_revision"]
            or evidence.repo_content_digest != integration_snapshot["repo_content_digest"]
        ):
            raise ValueError("integration evidence is stale")
        merge = subprocess.run(["git", "merge", "--ff-only", integration_branch], cwd=scheduler.root, capture_output=True, text=True, check=False)
        if merge.returncode != 0:
            raise ValueError(merge.stderr.strip() or "integrated branch is not a fast-forward from project root")

        if (integration_path / "agent/agent_tmp/serving-baseline/repo-baseline.json").is_file():
            from .repo_baseline import repo_inherit_serving_baseline
            repo_inherit_serving_baseline(scheduler.root, repo_source_root=integration_path)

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
            artifact = {"repo_artifact_type": "local-delivery", "repo_workspace_path": str(scheduler.root), "repo_head_revision": head}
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
        delivery_path = scheduler.root / "agent" / "agent_tmp" / "harness" / "repo-delivery.json"
        delivery_path.parent.mkdir(parents=True, exist_ok=True)
        delivery_path.write_text(json.dumps(delivery.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

        cleanup_errors: list[str] = []
        plan_tasks = repo_plan_view(load_repo_plan(scheduler.root))["repo_tasks"]
        descendants: set[str] = set()
        frontier = [repo_parent_task_id]
        while frontier:
            parent_id = frontier.pop()
            children = [task for task in plan_tasks if task.get("repo_parent_task_id") == parent_id]
            for child in children:
                child_id = str(child["repo_id"])
                if child_id not in descendants:
                    descendants.add(child_id)
                    frontier.append(child_id)
        for attempt in scheduler.inspect().get("repo_attempts", []):
            if attempt.get("repo_task_id") not in descendants:
                continue
            if attempt.get("repo_status") != "completed":
                continue
            try:
                scheduler._cleanup(repo_attempt_id=attempt["repo_attempt_id"])
            except (RepoSchedulerError, OSError, ValueError) as error:
                cleanup_errors.append(f"{attempt['repo_attempt_id']}: {error}")
        # Nested coordination nodes leave their integration worktrees outside the
        # attempt table. Once the root is delivered, those audit worktrees and
        # branches are no longer needed and must be reclaimed as one project.
        with scheduler._transaction() as connection:
            integration_events = [dict(row) for row in connection.execute("SELECT repo_task_id, repo_payload_json FROM repo_events WHERE repo_event_type = 'parent-integrated'")]
        for event in integration_events:
            if event.get("repo_task_id") not in descendants:
                continue
            child_payload = json.loads(event["repo_payload_json"])
            child_path = _assert_agent_tmp_path(scheduler, Path(str(child_payload.get("repo_integration_path", ""))))
            child_branch = str(child_payload.get("repo_integration_branch", ""))
            if child_path.is_dir():
                remove_child = subprocess.run(["git", "worktree", "remove", str(child_path)], cwd=scheduler.root, capture_output=True, text=True, check=False)
                if remove_child.returncode != 0:
                    cleanup_errors.append(f"integration worktree {event.get('repo_task_id')}: {remove_child.stderr.strip() or remove_child.stdout.strip()}")
                else:
                    _prune_empty_worktree_parents(scheduler, child_path, kind="integrations")
            if child_branch:
                subprocess.run(["git", "branch", "-d", child_branch], cwd=scheduler.root, capture_output=True, text=True, check=False)
        remove = subprocess.run(["git", "worktree", "remove", str(integration_path)], cwd=scheduler.root, capture_output=True, text=True, check=False)
        if remove.returncode == 0:
            _prune_empty_worktree_parents(scheduler, integration_path, kind="integrations")
            subprocess.run(["git", "branch", "-d", integration_branch], cwd=scheduler.root, capture_output=True, text=True, check=False)
        else:
            cleanup_errors.append(f"integration worktree: {remove.stderr.strip() or remove.stdout.strip()}")
        result = {"repo_status": "delivered", "repo_delivery": delivery.to_dict(), "repo_delivery_path": str(delivery_path)}
        if cleanup_errors:
            result["repo_cleanup_errors"] = cleanup_errors
        return result


__all__ = ["RepoIntegrator"]

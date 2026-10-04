"""Leaf task execution with Nix-bound evidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .repo_context import RepoCheckSpec
from .repo_environment import RepoEnvironmentSpec, resolve_repo_environment, run_repo_in_environment
from .repo_evidence import RepoCheckResult, RepoEvidenceBundle, aggregate_repo_evidence, bind_repo_success_conditions_to_evidence
from .repo_git_guard import repo_snapshot


@dataclass(frozen=True)
class RepoExecutionResult:
    repo_task_id: str
    repo_environment: RepoEnvironmentSpec
    repo_evidence: RepoEvidenceBundle
    repo_run_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_task_id": self.repo_task_id,
            "repo_environment": self.repo_environment.to_dict(),
            "repo_evidence": self.repo_evidence.to_dict(),
            "repo_run_path": self.repo_run_path,
        }


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def execute_repo_leaf(
    root: str | Path,
    task: Mapping[str, Any],
    checks: Sequence[RepoCheckSpec],
    *,
    success_conditions: Sequence[str] | None = None,
    repo_base_revision: str | None = None,
) -> RepoExecutionResult:
    root_path = Path(root).resolve()
    task_with_profile = dict(task)
    environment = resolve_repo_environment(root_path, task_with_profile)
    before = repo_snapshot(root_path)
    results: list[RepoCheckResult] = []
    for check in checks:
        completed = run_repo_in_environment(root_path, environment, check.repo_argv, timeout=check.repo_timeout_seconds)
        results.append(RepoCheckResult(
            repo_id=check.repo_id, repo_argv=check.repo_argv,
            repo_status="passed" if completed.returncode == 0 else "failed",
            repo_returncode=completed.returncode, repo_stdout=completed.stdout,
            repo_stderr=completed.stderr, repo_optional=check.repo_optional,
        ))
    after = repo_snapshot(root_path)
    bundle = aggregate_repo_evidence(
        results,
        repo_base_revision=repo_base_revision or str(before.get("repo_head_revision")),
        repo_head_revision=str(after.get("repo_head_revision")),
        repo_content_digest=str(after.get("repo_content_digest")),
        repo_metadata={"repo_changed_paths": after.get("repo_changed_paths", [])},
        cwd=root_path,
        repo_shell_profile=environment.repo_shell_profile,
        repo_flake_revision=environment.repo_flake_revision,
        repo_environment_digest=environment.repo_environment_digest,
    )
    bundle = bind_repo_success_conditions_to_evidence(bundle, success_conditions or task.get("repo_acceptance", []))
    evidence_path = root_path / "agent" / "repo_tmp" / "harness" / "repo-evidence.json"
    _write_json(evidence_path, bundle.to_dict())
    run_path = root_path / "agent" / "repo_tmp" / "harness" / "repo-run.json"
    _write_json(run_path, {
        "repo_task_id": task.get("repo_id"), "repo_phase": "checking",
        "repo_next_action": "challenge" if bundle.repo_passed else "repair",
        "repo_evidence_digest": bundle.repo_digest,
        **environment.to_dict(), "repo_base_revision": bundle.repo_base_revision,
        "repo_current_head": bundle.repo_head_revision,
    })
    return RepoExecutionResult(str(task.get("repo_id")), environment, bundle, str(run_path))


__all__ = ["RepoExecutionResult", "execute_repo_leaf"]

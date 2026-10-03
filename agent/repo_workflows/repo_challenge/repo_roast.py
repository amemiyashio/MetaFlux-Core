"""roast challenge plugin facade.

roast produces ordinary challenge findings. It remains a challenge plugin,
with no extra lifecycle state or parallel workflow.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from agent.repo_engine.repo_challenge import repo_roast_enabled, run_repo_roast
from agent.repo_engine.repo_evidence import RepoEvidenceBundle
from agent.repo_engine.repo_diagnostics import RepoFinding

__all__ = ["repo_roast_enabled", "run_repo_roast"]


def repo_findings(
    *,
    repo_changed_paths: Iterable[str] = (),
    repo_diff: str = "",
    repo_evidence: RepoEvidenceBundle | None = None,
    repo_metadata: Mapping[str, Any] | None = None,
) -> tuple[RepoFinding, ...]:
    """Return roast findings using the normalized challenge RepoFinding type."""

    return run_repo_roast(
        repo_changed_paths=repo_changed_paths,
        repo_diff=repo_diff,
        repo_evidence=repo_evidence,
        repo_metadata=repo_metadata,
    )


__all__.append("repo_findings")

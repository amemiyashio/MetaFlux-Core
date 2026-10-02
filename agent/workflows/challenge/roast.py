"""Roast challenge plugin facade.

Roast produces ordinary challenge findings. It remains a challenge plugin,
with no extra lifecycle state or parallel workflow.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from agent.engine.challenge import roast_enabled, run_roast
from agent.engine.evidence import EvidenceBundle
from agent.engine.diagnostics import Finding

__all__ = ["roast_enabled", "run_roast"]


def findings(
    *,
    changed_paths: Iterable[str] = (),
    diff: str = "",
    evidence: EvidenceBundle | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Finding, ...]:
    """Return Roast findings using the normalized challenge Finding type."""

    return run_roast(
        changed_paths=changed_paths,
        diff=diff,
        evidence=evidence,
        metadata=metadata,
    )


__all__.append("findings")

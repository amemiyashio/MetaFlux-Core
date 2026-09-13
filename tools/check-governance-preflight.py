#!/usr/bin/env python3
"""Report the governance obligations a candidate diff must satisfy.

Given a base revision, this read-only report lists, before edits are
attempted: the domain skills rule loading demands for each changed path, the
cross-file consistency anchors a governance change must move together (skill
rosters, trigger evaluations, decision ledgers, checker selftests), and the
boundary checks that revalidate the change at review and delivery.

The report gates nothing, creates no operation, and grants no authority.
Uses only the standard library plus agent/lib ownership data.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Ordered, first-match-per-path obligation anchors. Prefixes ending in "/"
# match subtrees; other entries match exact paths.
OBLIGATION_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("agent/skills/",), (
        "Keep the package registered in agent/skills/README.md and skills/trigger-evals.json",
        "Trigger-eval wording may be pinned: rerun metaflux.architecture.skill-routing and metaflux.architecture.agent-state",
        "A new or retired skill package needs >=3 positive and >=2 near-miss trigger cases",
    )),
    (("agent/lib/", "agent/skills/main/scripts/tool_gate.py"), (
        "Rerun the workflow, rule-loading, tool-gate and verification selftests after semantics changes",
        "Certificate or tolerance semantics changes belong in the parent review summary",
    )),
    (("agent/goal.json",), (
        "Only the batch acceptance transaction or epoch governance may write Goal",
    )),
    (("agent/plan/", "agent/memory/"), (
        "Sync plan decisions with agent/memory/open-decisions.md; check-agent-state cross-checks them by normalized content",
    )),
    (("tools/",), (
        "Run the changed checker's -selftest twin; checkers validate content, not just shape",
    )),
    (("contracts/",), (
        "Schema changes regenerate C/C++ projections: rerun the transport-schema contract tests",
    )),
    (("packaging/",), (
        "Rerun the release packaging selftests and the four-distribution matrix assertions",
    )),
    ((".githooks/", ".codex/"), (
        "Hook changes need adversarial coverage in the tool-gate tests before delivery",
    )),
    (("transports/", "services/", "plugins/", "runtime/", "compiler/", "linux-kernel-drivers/", "cmake/", "nix/"), (
        "Load the mapped domain skills through main.py load-rules before editing",
        "New boundary targets register through the add-component workflow",
    )),
)

WORKFLOW_OWNED = "workflow-owned (main plus the active stage skills)"
# Ownership data comes from this checkout, never from the reported repository:
# the tool must work against bare fixture repositories.
TOOL_ROOT = Path(__file__).resolve().parents[1]


def run_git(root: Path, *arguments: str) -> str:
    result = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"governance preflight: git {' '.join(arguments)} failed:\n{result.stderr}")
    return result.stdout


def changed_paths(root: Path, base: str) -> list[str]:
    names = set(run_git(root, "diff", "--name-only", base).splitlines())
    names.update(run_git(root, "ls-files", "--others", "--exclude-standard").splitlines())
    return sorted(name for name in names if name)


def obligations_for(paths: list[str]) -> dict[str, list[str]]:
    matched: dict[str, list[str]] = {}
    for path in paths:
        for prefixes, obligations in OBLIGATION_RULES:
            if any(path == prefix or (prefix.endswith("/") and path.startswith(prefix)) for prefix in prefixes):
                matched.setdefault(f"{path}", []).extend(obligations)
    return matched


def coverage_for(root: Path, paths: list[str]) -> dict[str, list[str]]:
    sys.path.insert(0, str(TOOL_ROOT / "agent/lib"))
    import rule_loading
    coverage: dict[str, list[str]] = {}
    for path in paths:
        selected = [name for name in rule_loading.selected_skills("maintenance", [path]) if name != "main"]
        coverage[path] = selected if selected else [WORKFLOW_OWNED]
    return coverage


def build_report(root: Path, base: str) -> dict:
    paths = changed_paths(root, base)
    return {
        "schema_version": 1,
        "base": base,
        "paths": [{"path": path, "skills": coverage} for path, coverage in coverage_for(root, paths).items()],
        "obligations": obligations_for(paths),
    }


def print_report(document: dict) -> None:
    print(f"governance preflight: base {document['base']}, {len(document['paths'])} changed path(s)")
    if not document["paths"]:
        print("no changed paths relative to the base revision")
    for row in document["paths"]:
        print(f"  {row['path']} -> {', '.join(row['skills'])}")
    if document["obligations"]:
        print("obligations:")
        for path, obligations in document["obligations"].items():
            for obligation in obligations:
                print(f"  [{path}] {obligation}")
    print("boundaries: review binds the exact rule versions it loaded; "
          "delivery revalidates scope, receipts and the guarded commit")


def selftest() -> None:
    root = TOOL_ROOT
    obligations = obligations_for([
        "agent/skills/new-thing/SKILL.md", "agent/lib/stage_rules.py", "agent/goal.json",
        "tools/check-agent-state.py", "product.txt",
    ])
    assert any("trigger-evals" in item for items in obligations.values() for item in items)
    assert any("selftest" in item for items in obligations.values() for item in items)
    assert any("Goal" in item for items in obligations.values() for item in items)
    assert "product.txt" not in obligations
    coverage = coverage_for(root, [
        "plugins/compat/cuda/compiler/ptx/src/parser.cpp", "agent/lib/stage_rules.py",
    ])
    assert "ptx-simt-semantics" in coverage["plugins/compat/cuda/compiler/ptx/src/parser.cpp"]
    assert coverage["agent/lib/stage_rules.py"] == [WORKFLOW_OWNED]
    json.dumps(obligations)
    print("governance preflight selftest: passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--format", choices=("human", "json"), default="human")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        selftest()
        return 0
    document = build_report(arguments.root.resolve(), arguments.base)
    if arguments.format == "json":
        print(json.dumps(document, indent=1))
    else:
        print_report(document)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

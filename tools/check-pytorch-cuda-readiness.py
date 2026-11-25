#!/usr/bin/env python3
"""Check declared PyTorch CPU coverage and its canonical summary, not execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


CORPUS = Path("tests/compatibility/pytorch_cuda_cpu_frontier_corpus_v1.json")
PROJECT_FACTS = Path(".agent/repo_project/repo-product-facts.md")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def identifiers(rows: object, name: str) -> list[str]:
    require(isinstance(rows, list), f"{name} must be a list")
    result = []
    for row in rows:
        require(isinstance(row, dict), f"{name} row must be an object")
        identifier = row.get("id")
        require(isinstance(identifier, str) and bool(identifier), f"{name} row needs an id")
        result.append(identifier)
    require(len(set(result)) == len(result), f"duplicate {name} identifier")
    return result


def coverage(root: Path, corpus: dict) -> tuple[dict[str, int], list[str]]:
    require(corpus.get("schema_version") == 1, "unsupported corpus schema")
    case_ids = identifiers(corpus.get("cases"), "cases")
    gap_ids = identifiers(corpus.get("gaps"), "gaps")
    for gap in corpus["gaps"]:
        require(gap.get("status") == "frontier-gap" and
                isinstance(gap.get("expected_error"), str) and bool(gap["expected_error"].strip()),
                "classified gaps need frontier-gap status and a non-empty expected_error")
    require(bool(case_ids), "the declared corpus must contain cases")
    require(not set(case_ids) & set(gap_ids), "case and gap identifiers overlap")
    scope = corpus.get("scope")
    require(isinstance(scope, dict), "corpus scope must be an object")
    require(type(scope.get("exit_gate_complete")) is bool, "exit_gate_complete must be boolean")
    subset = scope.get("compiled_subset")
    require(isinstance(subset, list) and all(isinstance(x, str) for x in subset),
            "compiled_subset must be a list of ids")
    require(len(set(subset)) == len(subset), "duplicate compiled_subset identifier")
    marked = [row for row in corpus["cases"] if "compiled" in row]
    require(subset == [row["id"] for row in marked],
            "compiled_subset differs from ordered cases with compiled sources")
    sources: set[str] = set()
    for row in marked:
        compiled = row["compiled"]
        require(isinstance(compiled, dict), "compiled source must be an object")
        declared = compiled.get("ptx")
        declared_list = [declared] if isinstance(declared, str) else declared
        require(isinstance(declared_list, list) and bool(declared_list) and
                all(isinstance(item, str) and bool(item) for item in declared_list),
                "compiled row needs at least one PTX source")
        for source in declared_list:
            path = Path(source)
            require(not path.is_absolute() and ".." not in path.parts,
                    f"compiled source must be repository-relative: {source}")
            resolved = (root / path).resolve()
            require(resolved.is_relative_to(root.resolve()) and resolved.is_file(),
                    f"missing or external compiled source: {source}")
            sources.add(resolved.relative_to(root.resolve()).as_posix())
    remaining = [identifier for identifier in case_ids if identifier not in set(subset)]
    return {
        "Supported cases": len(case_ids),
        "Compiled cases": len(marked),
        "Unique compiled PTX sources": len(sources),
        "Cases outside compiled subset": len(remaining),
        "Classified gaps": len(gap_ids),
    }, remaining


def validate(root: Path) -> dict:
    corpus = json.loads((root / CORPUS).read_text(encoding="utf-8"))
    require(isinstance(corpus, dict), "corpus must be an object")
    counts, remaining = coverage(root, corpus)
    require((root / PROJECT_FACTS).is_file(), f"missing project facts: {PROJECT_FACTS}")
    goal = json.loads((root / ".agent/repo-goal.json").read_text(encoding="utf-8"))
    require(isinstance(goal, dict) and isinstance(goal.get("repo_objective"), str) and goal["repo_objective"].strip(),
            "repo-goal must be an object with a non-empty repo_objective")
    declared_complete = corpus["scope"]["exit_gate_complete"]
    require(corpus.get("status") in {"frontier-not-frozen", "frozen"}, "unknown corpus status")
    if declared_complete:
        require(corpus["status"] == "frozen" and not remaining,
                "CPU completion requires a frozen corpus with every accepted case compiled")
    return {"status": "consistent-declarations", "counts": counts,
            "remaining_case_ids": remaining, "execution_verified": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    args = parser.parse_args()
    try:
        result = validate(args.root.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"PyTorch readiness: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

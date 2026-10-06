#!/usr/bin/env python3
"""JSONL host adapter entrypoint for the MetaFlux harness."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    repository = Path(__file__).resolve().parents[2]
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))

from agent.repo_adapters.repo_runtime import RepoAdapterRuntime, RepoAdapterRuntimeError, run_repo_stream
from agent.repo_engine.repo_write_boundary import repo_guard_entry, repo_writable_path


def repo_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adapterctl", description="MetaFlux host adapter JSONL bridge")
    parser.add_argument("--adapter", choices=("generic", "codex", "claude", "zcode", "deepseek-harness"), default="generic")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    args = parser.parse_args(argv)
    try:
        root = repo_writable_path(args.root) if args.root else None
        runtime = RepoAdapterRuntime(args.adapter, root)
    except (RepoAdapterRuntimeError, ValueError) as error:
        parser.error(str(error))
    return run_repo_stream(runtime, sys.stdin, sys.stdout)


if __name__ == "__main__":
    repo_guard_entry([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(repo_main())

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

from agent.adapters.runtime import AdapterRuntime, AdapterRuntimeError, run_stream


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adapterctl", description="MetaFlux host adapter JSONL bridge")
    parser.add_argument("--adapter", choices=("generic", "codex", "claude", "zcode"), default="generic")
    parser.add_argument("--root", help="repository root (defaults to the current project)")
    args = parser.parse_args(argv)
    try:
        runtime = AdapterRuntime(args.adapter, args.root)
    except AdapterRuntimeError as error:
        parser.error(str(error))
    return run_stream(runtime, sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())

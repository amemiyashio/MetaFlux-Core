#!/usr/bin/env python3
"""Execute the CTest tests bound to one project acceptance ID."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.repo_engine.repo_evidence import repo_collect_check_metadata
from agent.repo_engine.repo_write_boundary import repo_boundary_command, repo_guard_entry, repo_writable_path


def run_repo_acceptance_check(root: Path, check_id: str, preset: str = "dev") -> dict:
    root = repo_writable_path(root)
    report = {"repo_id": check_id, "repo_status": "failed", "repo_commands": [], "repo_selected_tests": []}

    def command(argv):
        completed = subprocess.run(repo_boundary_command(argv, cwd=root), cwd=root,
                                   capture_output=True, text=True, timeout=1500)
        report["repo_commands"].append({"repo_argv": argv, "repo_returncode": completed.returncode,
                                        "repo_stdout": completed.stdout, "repo_stderr": completed.stderr})
        if completed.returncode:
            raise ValueError("acceptance command failed: " + " ".join(argv))
        return completed.stdout

    try:
        if not os.environ.get("IN_NIX_SHELL"):
            raise ValueError("acceptance checks require the task's Nix environment")
        if not check_id or preset not in {"dev", "release", "provider", "vulkan"}:
            raise ValueError("invalid acceptance check ID or CMake preset")
        command(["cmake", "--preset", preset])
        build = repo_writable_path(root / "tmp/build" / preset, root=root)
        catalog = json.loads(command(["ctest", "--test-dir", str(build), "--show-only=json-v1"]))
        pattern = re.compile(r"(^|\.)" + re.escape(check_id) + r"($|\.)")
        selected = []
        for test in catalog.get("tests", []):
            labels = next((prop["value"] for prop in test.get("properties", []) if prop["name"] == "LABELS"), [])
            if pattern.search(test["name"]) or "check:" + check_id in labels:
                selected.append(test["name"])
        report["repo_selected_tests"] = selected
        if not selected:
            raise ValueError(f"No CTest matches check:{check_id}. Implement and register a focused test with LABELS 'check:{check_id}' or a '.{check_id}' name segment.")
        command(["cmake", "--build", "--preset", preset, "--parallel", "2"])
        directory = repo_writable_path(root / "agent/agent_tmp/acceptance", root=root)
        directory.mkdir(parents=True, exist_ok=True)
        junit = repo_writable_path(directory / (uuid.uuid4().hex + ".xml"), root=root)
        report["repo_result_path"] = str(junit)
        selector = "^(" + "|".join(re.escape(name) for name in selected) + ")$"
        command(["ctest", "--test-dir", str(build), "--tests-regex", selector,
                 "--output-on-failure", "--no-tests=error", "--output-junit", str(junit)])
        cases = list(ET.parse(junit).getroot().iter("testcase"))
        if sorted(case.get("name") for case in cases) != sorted(selected):
            raise ValueError("CTest did not produce a result for every selected acceptance test")
        if any(case.find("skipped") is not None or case.find("failure") is not None or case.find("error") is not None
               or case.get("status", "run") not in {"run", "passed"} for case in cases):
            raise ValueError("acceptance tests were skipped, disabled or failed")
        report["repo_metadata"] = repo_collect_check_metadata(
            output.text or "" for case in cases for output in case.findall("system-out"))
        report["repo_result_digest"] = hashlib.sha256(junit.read_bytes()).hexdigest()
        report["repo_status"] = "passed"
    except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError, KeyError, TypeError) as error:
        report["repo_blocker"] = str(error)
    return report


def repo_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-check-id", required=True)
    parser.add_argument("--repo-preset", choices=("dev", "release", "provider", "vulkan"), default="dev")
    args = parser.parse_args()
    report = run_repo_acceptance_check(Path.cwd(), args.repo_check_id, args.repo_preset)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["repo_status"] == "passed" else 2


if __name__ == "__main__":
    repo_guard_entry([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(repo_main())

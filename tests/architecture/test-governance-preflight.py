#!/usr/bin/env python3
"""Behavioral tests for the governance preflight report tool."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "tools" / "check-governance-preflight.py"


def run(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    local_vars = subprocess.run(["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True)
    for variable in local_vars.stdout.splitlines():
        environment.pop(variable, None)
    return subprocess.run([sys.executable, "-B", str(TOOL), *arguments],
                          cwd=root, env=environment, capture_output=True, text=True)


def main() -> int:
    selftest = subprocess.run([sys.executable, "-B", str(TOOL), "--selftest"], capture_output=True, text=True)
    assert selftest.returncode == 0, selftest.stderr
    assert "passed" in selftest.stdout

    with tempfile.TemporaryDirectory(prefix="metaflux-preflight-") as temp:
        repository = Path(temp) / "repo"
        repository.mkdir()

        def git(*arguments: str) -> str:
            result = subprocess.run(["git", *arguments], cwd=repository, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            return result.stdout

        git("init", "-q", "-b", "main")
        (repository / "product.txt").write_text("base\n", encoding="utf-8")
        git("add", ".")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
        base = git("rev-parse", "HEAD").strip()

        skill = repository / "agent/skills/new-thing/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("New fixture skill.\n", encoding="utf-8")
        (repository / "product.txt").write_text("changed\n", encoding="utf-8")

        report = run(repository, str(repository), "--base", base, "--format", "json")
        assert report.returncode == 0, report.stderr
        document = json.loads(report.stdout)
        rows = {row["path"]: row for row in document["paths"]}
        assert rows["product.txt"]["skills"] == ["workflow-owned (main plus the active stage skills)"]
        assert rows["agent/skills/new-thing/SKILL.md"]["skills"] == ["workflow-owned (main plus the active stage skills)"]
        joined = " ".join(item for values in document["obligations"].values() for item in values)
        assert "trigger-evals" in joined
        assert "skill-routing" in joined

        human = run(repository, str(repository), "--base", base)
        assert human.returncode == 0, human.stderr
        assert "governance preflight: base" in human.stdout
        assert "obligations:" in human.stdout

    print("governance preflight tests: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

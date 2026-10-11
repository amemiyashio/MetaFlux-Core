#!/usr/bin/env python3
"""PreToolUse path policy and direct repository command launcher."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError, repo_boundary_command
from agent.repo_engine.repo_access import repo_access_path, repo_set_path_access


def repo_check_tool(document: dict) -> dict:
    if document.get("hook_event_name") != "PreToolUse":
        raise RepoWriteBoundaryError("expected PreToolUse hook input")
    cwd = repo_access_path(document.get("cwd") or REPO_WORKSPACE)
    tool = document.get("tool_name")
    payload = document.get("tool_input")
    if not isinstance(payload, dict):
        raise RepoWriteBoundaryError("expected structured tool input")
    output = {"hookEventName": "PreToolUse", "permissionDecision": "allow"}
    if tool in {"Bash", "exec_command", "shell_command"}:
        command = payload.get("command", payload.get("cmd"))
        if not isinstance(command, str) or not command.strip():
            raise RepoWriteBoundaryError("shell command is missing")
        cwd = repo_access_path(cwd / (payload.get("workdir") or "."))
        # Preserve the script as one argv element, with an explicit validated
        # working directory and repository-local temporary/cache environment.
        launcher = shlex.join([
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--cwd", str(cwd), "--shell", command,
        ])
        output["updatedInput"] = {**payload, "command": launcher}
        if "cmd" in payload:
            output["updatedInput"]["cmd"] = launcher
    elif tool == "apply_patch":
        patch = payload.get("command", payload.get("patch"))
        if not isinstance(patch, str):
            raise RepoWriteBoundaryError("patch input is missing")
        targets = []
        for line in patch.splitlines():
            for prefix in ("*** Add File: ", "*** Update File: ", "*** Delete File: ", "*** Move to: "):
                if line.startswith(prefix):
                    targets.append(line[len(prefix):])
        if not targets:
            raise RepoWriteBoundaryError("patch has no verifiable file targets")
        for target in targets:
            repo_access_path(cwd / target, repo_access="write")
    elif tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        target = payload.get("file_path", payload.get("notebook_path"))
        if not isinstance(target, str) or not target:
            raise RepoWriteBoundaryError("write tool has no file target")
        repo_access_path(cwd / target, repo_access="write")
    elif tool in {"Read", "Glob", "Grep"}:
        target = payload.get("file_path", payload.get("path"))
        if tool == "Read" and (not isinstance(target, str) or not target):
            raise RepoWriteBoundaryError("read tool has no file target")
        repo_access_path(cwd / (target or "."))
        if tool == "Glob" and isinstance(payload.get("pattern"), str):
            repo_access_path(cwd / payload["pattern"])
    elif tool in {"WebSearch", "WebFetch", "update_plan"}:
        pass
    else:
        raise RepoWriteBoundaryError(f"unclassified tool {tool!r}; use the checked repository command launcher")
    return {"hookSpecificOutput": output}


def repo_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repository path policy and direct command launcher")
    parser.add_argument("--cwd", default=str(REPO_WORKSPACE))
    parser.add_argument("--shell")
    access = parser.add_mutually_exclusive_group()
    access.add_argument("--repo-approve-path")
    access.add_argument("--repo-revoke-path")
    parser.add_argument("--repo-access", choices=("read", "write"), default="read")
    parser.add_argument("--repo-reviewer", default="")
    parser.add_argument("--repo-reason", default="")
    parser.add_argument("--repo-read-path", action="append", default=[])
    parser.add_argument("--repo-write-path", action="append", default=[])
    parser.add_argument("repo_command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.repo_approve_path or args.repo_revoke_path:
            if args.shell is not None or args.repo_command:
                raise RepoWriteBoundaryError("access decisions cannot be combined with command execution")
            result = repo_set_path_access(args.repo_approve_path or args.repo_revoke_path,
                repo_access=args.repo_access if args.repo_approve_path else None,
                repo_reviewer=args.repo_reviewer, repo_reason=args.repo_reason)
            print(json.dumps(result))
            return 0
        if args.shell is not None or args.repo_command:
            command = ["/bin/bash", "--noprofile", "--norc", "-c", args.shell] if args.shell is not None else args.repo_command
            if command[0] == "--":
                command = command[1:]
            for target in args.repo_read_path:
                repo_access_path(Path(args.cwd) / target)
            for target in args.repo_write_path:
                repo_access_path(Path(args.cwd) / target, repo_access="write")
            bounded = repo_boundary_command(command, cwd=args.cwd)
            os.execv(bounded[0], bounded)
        document = json.load(sys.stdin)
        if not isinstance(document, dict):
            raise RepoWriteBoundaryError("hook input must be an object")
        print(json.dumps(repo_check_tool(document)))
        return 0
    except (OSError, ValueError, TypeError) as error:
        reason = f"repository path policy: {error}"
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}}))
        print(reason, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(repo_main())

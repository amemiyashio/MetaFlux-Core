#!/usr/bin/env python3
"""PreToolUse path policy and direct repository command launcher."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.repo_engine.repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError, repo_boundary_command, repo_hook_applies
from agent.repo_engine.repo_access import repo_access_path, repo_tool_path
from agent.repo_engine.repo_command_paths import repo_check_command_paths


def _repo_command_context(cwd: Path) -> dict | None:
    # Resolve the actual worktree even when a development command starts below
    # its root. A copied context elsewhere does not name the recorded workspace.
    workspace = next((path for path in (cwd, *cwd.parents) if (path / ".git").exists()), None)
    if workspace is None or not (workspace / "agent/agent_tmp/harness/repo-scheduler.json").is_file():
        return None
    from agent.repo_engine.repo_execution_context import require_repo_execution_context
    try:
        context = require_repo_execution_context(workspace)
    except (OSError, ValueError):
        return None
    return context if all(context.get(key) for key in ("repo_agent_id", "repo_lease_id", "repo_attempt_id")) else None


def _repo_wait_command(command: list[str]) -> int:
    # A leased command needs a waiting process to keep the existing heartbeat
    # context alive. Inherit all stdio; isolate its process group so forwarding a
    # terminal or host signal reaches descendants once, rather than twice.
    child = None
    pending = []

    def forward(number, frame):
        if child is None:
            pending.append(number)
        else:
            try:
                os.killpg(child.pid, number)
            except ProcessLookupError:
                pass

    previous = {number: signal.getsignal(number) for number in
                (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)}
    for number, handler in previous.items():
        if handler != signal.SIG_IGN:
            signal.signal(number, forward)
    try:
        with subprocess.Popen(command, start_new_session=True, restore_signals=False) as child:
            for number in pending:
                forward(number, None)
            return child.wait()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _repo_launch_command(command: list[str], cwd: Path) -> int:
    context = _repo_command_context(cwd)
    if context is None:
        os.execv(command[0], command)
    from agent.repo_engine.repo_executor import _maintain_lease
    from agent.repo_engine.repo_scheduler import RepoScheduler
    try:
        lease = _maintain_lease(RepoScheduler(context["repo_scheduler_root"]),
                                context["repo_agent_id"], context["repo_lease_id"])
        lease.__enter__()
    except Exception as error:
        print(f"repository lease renewal: {error}", file=sys.stderr)
        os.execv(command[0], command)
    try:
        returncode = _repo_wait_command(command)
    finally:
        try:
            lease.__exit__(*sys.exc_info())
        except Exception as error:
            # Renewal failure is diagnostic, never a replacement for the
            # command's actual exit status or terminating signal.
            print(f"repository lease renewal: {error}", file=sys.stderr)
    if returncode < 0:
        number = -returncode
        if number not in {signal.SIGKILL, signal.SIGSTOP}:
            signal.signal(number, signal.SIG_DFL)
        os.kill(os.getpid(), number)
    return returncode


def repo_check_tool(document: dict) -> dict:
    if document.get("hook_event_name") != "PreToolUse":
        raise RepoWriteBoundaryError("expected PreToolUse hook input")
    cwd = Path(document.get("cwd") or Path.cwd()).resolve()
    if not repo_hook_applies(cwd):
        return {}
    cwd = repo_access_path(cwd)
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
        repo_check_command_paths(command, cwd=cwd)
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
            repo_tool_path(cwd / target, repo_access="write")
    elif tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        target = payload.get("file_path", payload.get("notebook_path"))
        if not isinstance(target, str) or not target:
            raise RepoWriteBoundaryError("write tool has no file target")
        repo_tool_path(cwd / target, repo_access="write")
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
    parser.add_argument("--cwd", default=str(Path.cwd()))
    parser.add_argument("--shell")
    parser.add_argument("--repo-lifecycle", action="store_true", help="dispatch an in-project host lifecycle event")
    parser.add_argument("--repo-read-path", action="append", default=[])
    parser.add_argument("--repo-write-path", action="append", default=[])
    parser.add_argument("repo_command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.shell is not None or args.repo_command:
            cwd = Path(args.cwd).resolve()
            command = ["/bin/bash", "--noprofile", "--norc", "-c", args.shell] if args.shell is not None else args.repo_command
            if command[0] == "--":
                command = command[1:]
            for target in args.repo_read_path:
                repo_access_path(cwd / target)
            for target in args.repo_write_path:
                repo_tool_path(cwd / target, repo_access="write")
            bounded = repo_boundary_command(command, cwd=cwd)
            return _repo_launch_command(bounded, cwd)
        raw = sys.stdin.read()
        document = json.loads(raw) if raw.strip() else {}
        if not isinstance(document, dict):
            raise RepoWriteBoundaryError("hook input must be an object")
        if not repo_hook_applies(document.get("cwd") or Path.cwd()):
            return 0
        if args.repo_lifecycle:
            command = [
                "nix", "develop", ".", "--ignore-environment", "--keep", "HOME", "--keep", "USER",
                "--keep", "TMPDIR", "--keep", "TMP", "--keep", "TEMP", "--keep", "XDG_CACHE_HOME",
                "--command", "python3", "-B", "agent/repo_entry/repo_adapterctl.py",
                "--adapter", os.environ.get("AGENT_HARNESS_ADAPTER", "generic"), "--root", str(REPO_WORKSPACE),
            ]
            return subprocess.run(repo_boundary_command(command, cwd=REPO_WORKSPACE), input=raw, text=True, check=False).returncode
        result = repo_check_tool(document)
        if result:
            print(json.dumps(result))
        return 0
    except (OSError, ValueError, TypeError) as error:
        reason = f"repository path policy: {error}"
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}}))
        print(reason, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(repo_main())

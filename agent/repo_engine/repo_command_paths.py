"""Preflight literal command paths; host execution remains direct.

This checks paths visible in command input, including quoted inline source. It
is not a syscall interceptor: dynamically generated paths and script contents
remain the invoking Agent's responsibility under the repository rules.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
from typing import Sequence

from .repo_access import repo_access_path, repo_tool_path
from .repo_write_boundary import REPO_WORKSPACE, RepoWriteBoundaryError


_READ_COMMANDS = {"cat", "head", "tail", "ls", "stat", "rg", "grep", "find", "du", "wc", "sha256sum", "test", "[", "readlink"}
_WRITE_OPTIONS = {"-exec", "-execdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls", "--pre"}
# A slash following a glob wildcard is part of a relative pattern such as
# ``*/repo-report.json`` rather than an absolute filesystem path.
_LITERAL_PATH = re.compile(r"(?<![\w:/*?])(?:/(?!/)|\.{1,2}/|~/|[\w.-]+/)[^\s\"'`;,(){}<>|&]+")


def _executable_positions(tokens: list[str]) -> list[int]:
    """Recognize the env/Nix/helper wrappers used by the repository runner."""
    positions = [0]
    while positions[-1] < len(tokens):
        position = positions[-1]
        name = Path(tokens[position]).name
        if name == "env" and "--" in tokens[position + 1:]:
            position = tokens.index("--", position + 1) + 1
            while position < len(tokens) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[position]):
                position += 1
        elif name == "nix" and tokens[position + 1:position + 2] == ["develop"] and "--command" in tokens[position + 2:]:
            position = tokens.index("--command", position + 2) + 1
        elif name == "sudo":
            position += 1
            if position < len(tokens) and tokens[position] in {"--non-interactive", "-n"}:
                position += 1
            if position < len(tokens) and tokens[position].startswith("-"):
                break
        else:
            break
        if position >= len(tokens):
            break
        positions.append(position)
    return positions


def repo_check_command_paths(command: str | Sequence[str], *, cwd: Path) -> None:
    """Reject unapproved literal file paths before launching a shell or argv."""
    if not isinstance(command, str) and command and Path(command[0]).name in {"bash", "sh", "zsh"} and "-c" in command:
        position = command.index("-c")
        if position + 1 < len(command):
            command = command[position + 1]
    shell = isinstance(command, str)
    try:
        tokens = shlex.split(command) if shell else list(command)
    except ValueError as error:
        raise RepoWriteBoundaryError(f"invalid shell input: {error}") from error
    directory = repo_access_path(cwd)
    if not tokens:
        raise RepoWriteBoundaryError("empty command")
    executable_positions = _executable_positions(tokens)
    executable = tokens[executable_positions[-1]]
    review = any((directory / token).resolve().is_relative_to(REPO_WORKSPACE)
        and (directory / token).is_file()
        and Path(token).parts[-3:] == ("agent", "repo_entry", "repo_agentctl.py") and (
        tokens[index + 1:index + 2] == ["review"] or tokens[index + 1:index + 3] == ["--json", "review"]
    ) for index, token in enumerate(tokens))
    readonly = Path(executable).name in _READ_COMMANDS and not any(
        token in {">", ">>"} or token.split("=", 1)[0] in _WRITE_OPTIONS for token in tokens
    ) and (not shell or not re.search(r"[;|&>\n]", command))
    if not readonly and not directory.is_relative_to(REPO_WORKSPACE):
        repo_access_path(directory, repo_access="write")
    for index, token in enumerate(tokens):
        if review and ((index and tokens[index - 1] in {"--repo-path", "--repo-revoke-path"})
                       or token.startswith(("--repo-path=", "--repo-revoke-path="))):
            continue  # The exact report's human review records the decision.
        if index in executable_positions and Path(token).is_absolute() and shutil.which(token) == token:
            continue  # Executable loading is part of the host/Nix environment.
        if re.fullmatch(r"[\w+.-]+://[^\s\"']+", token) and not token.startswith(("file:", "git+file:")):
            continue  # Remote URLs are handled by transport policy.
        if token.startswith(("file://", "git+file://")):
            token = token.split("://", 1)[1].split("?", 1)[0].split("#", 1)[0]
        token = os.path.expandvars(os.path.expanduser(token))
        if not token.startswith("-") and (directory / token).exists():
            repo_tool_path(directory / token, repo_access="read" if readonly else "write")
        for match in _LITERAL_PATH.finditer(token):
            value = match.group()
            # Expand known environment paths before applying resolved-path rules.
            value = os.path.expanduser(os.path.expandvars(value))
            repo_tool_path(directory / value, repo_access="read" if readonly else "write")


__all__ = ["repo_check_command_paths"]

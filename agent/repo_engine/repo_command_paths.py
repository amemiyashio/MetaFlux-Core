"""Preflight literal command paths; host execution remains direct.

This checks paths visible in command input, including quoted inline source. It
is not a syscall interceptor: dynamically generated paths and script contents
remain the invoking Agent's responsibility under the repository rules.
"""
from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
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


def _hook_arguments(tokens: list[str], position: int, directory: Path):
    """Decode only the actual entry in a checkout of this Git repository."""
    if not re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(tokens[position]).name):
        return None
    script = position + 1
    while script < len(tokens) and tokens[script] == "-B":
        script += 1
    if script < len(tokens) and tokens[script] == "--":
        script += 1
    if script >= len(tokens):
        return None
    path = (directory / tokens[script]).resolve()
    if (not path.is_relative_to(REPO_WORKSPACE) or path.parts[-3:] != ("agent", "repo_entry", "repo_write_hook.py")
            or not path.is_file()):
        return None
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--show-toplevel", "--git-common-dir"],
        cwd=path.parents[2], env=environment, capture_output=True, text=True, check=False)
    roots = result.stdout.splitlines()
    if (result.returncode or len(roots) != 2 or Path(roots[0]).resolve() != path.parents[2]
            or Path(roots[1]).resolve() != (REPO_WORKSPACE / ".git").resolve()):
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--cwd", default=str(directory))
    parser.add_argument("--shell")
    parser.add_argument("--repo-lifecycle", action="store_true")
    parser.add_argument("--repo-read-path", action="append", default=[])
    parser.add_argument("--repo-write-path", action="append", default=[])
    parser.add_argument("repo_command", nargs=argparse.REMAINDER)
    try:
        args, unknown = parser.parse_known_args(tokens[script + 1:])
    except argparse.ArgumentError as error:
        raise RepoWriteBoundaryError(f"invalid repository wrapper: {error}") from error
    if unknown:
        if unknown == ["--help"]:
            return None
        raise RepoWriteBoundaryError("unsupported repository wrapper arguments: " + " ".join(unknown))
    command = args.shell if args.shell is not None else args.repo_command
    if not isinstance(command, str) and command[:1] == ["--"]:
        command = command[1:]
    if not command:
        return None
    return script, args, command


def _literal_paths(tokens: list[str], *, directory: Path, readonly: bool,
                   executable_positions: list[int], review: bool = False) -> None:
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
        if not token.startswith("-"):
            try:
                exists = (directory / token).exists()
            except OSError as error:
                if error.errno != errno.ENAMETOOLONG:
                    raise
                exists = False  # Ordinary arguments can exceed a filename limit.
            if exists:
                repo_tool_path(directory / token, repo_access="read" if readonly else "write")
        for match in _LITERAL_PATH.finditer(token):
            value = os.path.expanduser(os.path.expandvars(match.group()))
            repo_tool_path(directory / value, repo_access="read" if readonly else "write")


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
    # Shell operators outside quoted arguments retain the original conservative
    # write classification. A quoted --shell payload is checked recursively.
    simple = not re.search(r"`|\$\(", command) if shell else True
    if shell:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";|&<>\n")
        lexer.commenters = ""  # A Nix flake selector such as .#rocm is an argument.
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        simple = simple and not any(token and all(char in ";|&<>\n" for char in token) for token in lexer)
    wrapper_directory = directory
    for position in executable_positions[:-1]:
        if Path(tokens[position]).name == "env":
            options = tokens[position + 1:tokens.index("--", position + 1)]
            if options:
                if len(options) == 2 and options[0] == "--chdir" and Path(options[1]).is_absolute():
                    wrapper_directory = repo_access_path(options[1])
                else:
                    simple = False
    wrapper = _hook_arguments(tokens, executable_positions[-1], wrapper_directory) if simple else None
    if wrapper is not None:
        script, args, inner = wrapper
        _literal_paths(tokens[:script + 1], directory=wrapper_directory, readonly=True,
                       executable_positions=executable_positions)
        target = repo_access_path(wrapper_directory / args.cwd)
        if not target.is_dir():
            raise RepoWriteBoundaryError(f"working directory does not exist: {target}")
        for path in args.repo_read_path:
            repo_access_path(target / path)
        for path in args.repo_write_path:
            repo_tool_path(target / path, repo_access="write")
        repo_check_command_paths(inner, cwd=target)
        return
    executable = tokens[executable_positions[-1]]
    review = any(Path(token).parts[-3:] == ("agent", "repo_entry", "repo_agentctl.py")
        and (directory / token).resolve().is_relative_to(REPO_WORKSPACE)
        and (directory / token).is_file()
        and (
        tokens[index + 1:index + 2] == ["review"] or tokens[index + 1:index + 3] == ["--json", "review"]
    ) for index, token in enumerate(tokens))
    readonly = Path(executable).name in _READ_COMMANDS and not any(
        token in {">", ">>"} or token.split("=", 1)[0] in _WRITE_OPTIONS for token in tokens
    ) and (not shell or not re.search(r"[;|&>\n`]|\$\(", command))
    if not readonly and not directory.is_relative_to(REPO_WORKSPACE):
        repo_access_path(directory, repo_access="write")
    _literal_paths(tokens, directory=directory, readonly=readonly,
                   executable_positions=executable_positions, review=review)


__all__ = ["repo_check_command_paths"]

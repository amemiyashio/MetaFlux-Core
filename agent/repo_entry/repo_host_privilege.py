#!/usr/bin/env python3
"""Run the repository's small, allowlisted host helper interface.

Benchmark and driver qualification tools call this internal entry from their
current task lease or parent integration. It uses the host's existing helper
allowlist and sudo permissions without creating another lifecycle stage.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(REPO_ROOT))

from agent.repo_engine.repo_write_boundary import repo_boundary_command, repo_prepare_execution
REPO_SUDO = "/usr/bin/sudo"
REPO_PACMAN_HELPER = "/usr/local/libexec/metaflux-pacman-install"
REPO_DRIVER_HELPER = "/usr/local/libexec/metaflux-driver-debug"
REPO_PACKAGE_RE = re.compile(r"^[a-z0-9][a-z0-9@._+-]{0,127}$")
REPO_SCLK_RE = re.compile(r"^[0-9]{1,2}$")
REPO_DPM_LEVELS = {"auto", "high", "low", "manual", "profile_peak", "profile_standard"}
REPO_DRIVER_ARITY = {
    "check": 0,
    "load": 1,
    "reload": 1,
    "unload": 0,
    "logs": 0,
    "live": 1,
    "dpm-get": 0,
    "dpm-set": 1,
    "dpm-sclk-set": 1,
    "prev-boot-logs": 0,
    "gpu-recover": 0,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check")
    package = subparsers.add_parser("package")
    package.add_argument("packages", nargs="+")
    driver = subparsers.add_parser("driver")
    driver.add_argument("action", choices=tuple(REPO_DRIVER_ARITY))
    driver.add_argument("arguments", nargs="*")
    return parser


def _artifact(value: str, expected_name: str, executable: bool = False) -> str:
    candidate = Path(value)
    if not candidate.is_absolute():
        raise ValueError("artifact path must be absolute")
    resolved = candidate.resolve(strict=True)
    resolved.relative_to(REPO_ROOT.resolve(strict=True))
    if resolved.name != expected_name or not resolved.is_file():
        raise ValueError(f"artifact must be {expected_name}")
    if executable and not resolved.stat().st_mode & 0o111:
        raise ValueError("live artifact must be executable")
    return str(resolved)


def _driver(action: str, arguments: list[str]) -> tuple[str, ...]:
    expected = REPO_DRIVER_ARITY[action]
    if len(arguments) != expected:
        raise ValueError(f"driver {action} expects {expected} argument(s)")
    validated: list[str] = []
    if action in {"load", "reload"}:
        validated.append(_artifact(arguments[0], "metaflux_core.ko"))
    elif action == "live":
        validated.append(_artifact(arguments[0], "metaflux_transport_cdev_live_qualification", True))
    elif action == "dpm-set":
        if arguments[0] not in REPO_DPM_LEVELS:
            raise ValueError(f"invalid DPM level: {arguments[0]}")
        validated.append(arguments[0])
    elif action == "dpm-sclk-set":
        if REPO_SCLK_RE.fullmatch(arguments[0]) is None:
            raise ValueError("DPM sclk index must be numeric")
        validated.append(arguments[0])
    return (REPO_SUDO, "--non-interactive", REPO_DRIVER_HELPER, action, *validated)


def _commands(parsed: argparse.Namespace) -> tuple[tuple[str, ...], ...]:
    if parsed.command == "check":
        return (
            (REPO_SUDO, "--non-interactive", REPO_PACMAN_HELPER, "--check"),
            _driver("check", []),
        )
    if parsed.command == "package":
        if any(REPO_PACKAGE_RE.fullmatch(package) is None for package in parsed.packages):
            raise ValueError("package names must match the repository allowlist")
        return ((REPO_SUDO, "--non-interactive", REPO_PACMAN_HELPER, *parsed.packages),)
    return (_driver(parsed.action, parsed.arguments),)


def repo_main(argv: list[str] | None = None) -> int:
    parsed = _parser().parse_args(argv)
    try:
        from agent.repo_engine.repo_execution_context import require_repo_execution_context
        require_repo_execution_context(Path.cwd())
        # System mutations remain distinct from ordinary repository execution.
        # The explicit helper permission belongs to the host's sudo policy.
        if not os.environ.get("IN_NIX_SHELL"):
            raise ValueError("host helper requires the task's Nix environment")
        commands = _commands(parsed)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"host helper rejected request: {error}", file=sys.stderr)
        return 2
    for command in commands:
        # Every executable and argument above has been checked against the
        # dedicated helper contract; host sudo policy governs these operations.
        result = subprocess.run(repo_boundary_command(command), check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    repo_prepare_execution()
    raise SystemExit(repo_main())

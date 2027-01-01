"""Shared core utilities, safety guards, subprocess runner, and JSON envelope."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Iterator, Sequence

SCHEMA_VERSION = 1

BUILD_PROFILES: dict[str, str] = {
    "wc": "tmp/build/vulkan-worker-check",
    "vu": "tmp/build/vulkan-uni",
    "provider": "tmp/build/provider",
    "dev": "tmp/build/dev",
    "release": "tmp/build/release",
    "generic-release": "tmp/build/generic-release",
}

PROTECTED_BUILDS: frozenset[str] = frozenset({
    "dev",
    "generic-release",
    "release",
    "vulkan",
    "vulkan-uni",
    "vulkan-worker-check",
})

DEFAULT_KEEP_ENV: tuple[str, ...] = (
    "HOME",
    "USER",
    "TMPDIR",
    "TMP",
    "TEMP",
    "XDG_CACHE_HOME",
)


class CliError(Exception):
    """Structured CLI error carrying an explicit exit code and JSON details."""

    def __init__(
        self,
        message: str,
        exit_code: int = 1,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = int(exit_code)
        self.details: dict[str, Any] = dict(details) if details is not None else {}


@dataclass
class CommandResult:
    """Structured outcome of a subprocess invocation (or dry-run)."""

    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    dry_run: bool = False


def repo_root() -> Path:
    """Locate the MetaFlux-Core repository root containing CMakeLists.txt and .agent."""
    current = Path(__file__).resolve()
    for candidate in (current.parent, *current.parents):
        if (candidate / "CMakeLists.txt").is_file() and (candidate / ".agent").is_dir():
            return candidate
    raise CliError(
        "could not locate MetaFlux-Core repository root (CMakeLists.txt + .agent)",
        exit_code=3,
    )


def safe_subpath(
    root: Path,
    target: str | Path,
    *,
    allow_root: bool = False,
) -> Path:
    """Resolve target (including symlinks) and enforce containment within root."""
    raw = str(target)
    if not raw or "\x00" in raw:
        raise CliError(
            "invalid empty or NUL-containing path",
            exit_code=2,
            details={"root": str(root), "target": raw},
        )
    root_resolved = Path(root).resolve()
    target_path = Path(raw)
    joined = target_path if target_path.is_absolute() else (root_resolved / target_path)
    resolved = joined.resolve(strict=False)
    if resolved == root_resolved:
        if allow_root:
            return resolved
        raise CliError(
            f"path resolves to protected root directory: {resolved}",
            exit_code=2,
            details={"root": str(root_resolved), "target": raw},
        )
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise CliError(
            f"path escapes allowed root {root_resolved}: {raw} -> {resolved}",
            exit_code=2,
            details={"root": str(root_resolved), "target": raw, "resolved": str(resolved)},
        ) from exc
    return resolved


def build_dir(profile: str, *, root: Path | None = None) -> Path:
    """Resolve a known build profile or safe tmp/build/<profile> path."""
    base = root if root is not None else repo_root()
    if profile in BUILD_PROFILES:
        return safe_subpath(base, BUILD_PROFILES[profile])
    if (
        not profile
        or "\x00" in profile
        or "/" in profile
        or "\\" in profile
        or profile in {".", ".."}
        or ".." in profile.split(os.sep)
    ):
        raise CliError(
            f"invalid build profile name: {profile!r}",
            exit_code=2,
            details={"profile": profile},
        )
    return safe_subpath(base / "tmp" / "build", profile)


def nix_wrap(
    argv: Sequence[str],
    *,
    shell: str = "default",
    keep_env: Sequence[str] = DEFAULT_KEEP_ENV,
    ignore_env: bool = True,
) -> list[str]:
    """Wrap a command in a pinned MetaFlux Nix devShell."""
    flake_ref = "." if shell == "default" else f".#{shell}"
    wrapped = ["nix", "develop", flake_ref]
    if ignore_env:
        wrapped.append("--ignore-environment")
        for name in keep_env:
            wrapped.extend(["--keep", name])
    wrapped.append("--command")
    wrapped.extend(str(part) for part in argv)
    return wrapped


def env_wrap(argv: Sequence[str], extra_env: dict[str, str]) -> list[str]:
    """Prefix argv with `env KEY=VAL ...` so variables survive nix --ignore-environment."""
    if not extra_env:
        return [str(part) for part in argv]
    prefix = ["env", *(f"{k}={v}" for k, v in extra_env.items())]
    return [*prefix, *(str(part) for part in argv)]


def run_cmd(
    argv: Sequence[str],
    *,
    dry_run: bool = False,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    capture: bool = False,
    check: bool = False,
    verbose: bool = False,
) -> CommandResult:
    """Execute a subprocess with dry-run support, signal forwarding, and timing."""
    cmd = [str(part) for part in argv]
    if not cmd:
        raise CliError("cannot execute empty command", exit_code=2)

    if dry_run:
        if verbose:
            sys.stderr.write(f"[dry-run] {shlex.join(cmd)}\n")
            sys.stderr.flush()
        return CommandResult(
            argv=cmd,
            returncode=0,
            stdout="",
            stderr="",
            duration_ms=0,
            dry_run=True,
        )

    if verbose:
        sys.stderr.write(f"+ {shlex.join(cmd)}\n")
        sys.stderr.flush()

    started = time.monotonic()
    try:
        if capture:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=cwd,
                    env=env,
                    timeout=timeout,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                rc = proc.returncode
                stdout = proc.stdout
                stderr = proc.stderr
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                stderr = f"{stderr}\ncommand timed out after {timeout}s".lstrip()
                rc = 124
        else:
            stdout = ""
            stderr = ""
            child = subprocess.Popen(cmd, cwd=cwd, env=env)
            is_main = threading.current_thread() is threading.main_thread()
            prev_handlers: dict[int, Any] = {}

            def _forward(signum: int, _frame: Any) -> None:
                try:
                    if child.poll() is None:
                        child.send_signal(signum)
                except OSError:
                    pass

            if is_main:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _forward)
            try:
                rc = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                rc = 124
                stderr = f"command timed out after {timeout}s"
            finally:
                for sig, prev in prev_handlers.items():
                    signal.signal(sig, prev)
    except FileNotFoundError as exc:
        raise CliError(
            f"executable not found: {cmd[0]}",
            exit_code=3,
            details={"argv": cmd, "executable": cmd[0]},
        ) from exc

    duration_ms = int((time.monotonic() - started) * 1000)
    result = CommandResult(
        argv=cmd,
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration_ms,
        dry_run=False,
    )
    if check and rc != 0:
        raise CliError(
            f"command failed with exit code {rc}: {shlex.join(cmd)}",
            exit_code=1,
            details={
                "argv": cmd,
                "returncode": rc,
                "duration_ms": duration_ms,
                "stdout": stdout[-4000:] if stdout else "",
                "stderr": stderr[-4000:] if stderr else "",
            },
        )
    return result


@contextmanager
def gpu_lock(path: Path | None = None) -> Iterator[Path]:
    """Acquire an exclusive advisory flock guarding live GPU execution."""
    lock_path = Path(path) if path is not None else (repo_root() / "tmp" / "build" / ".gpu.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def add_common_flags(parser: argparse.ArgumentParser) -> None:
    """Attach shared global flags using SUPPRESS so pre/post-subcommand placement works."""
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON envelope on stdout.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Report planned actions without executing mutating commands.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print executed commands and diagnostics to stderr.",
    )
    parser.add_argument(
        "--nix",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Execute commands inside the pinned Nix devShell.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Disable ANSI colors in human-readable output.",
    )


def opt(args: argparse.Namespace, name: str, default: Any = False) -> Any:
    """Read an optional flag from an argparse.Namespace that may use SUPPRESS."""
    return getattr(args, name, default)


def make_envelope(
    command: str,
    ok: bool,
    exit_code: int,
    duration_ms: int,
    data: dict[str, Any] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    """Build a versioned JSON response envelope."""
    return {
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "ok": bool(ok),
        "exit_code": int(exit_code),
        "duration_ms": int(duration_ms),
        "data": data if data is not None else {},
        "errors": list(errors) if errors is not None else [],
    }


def emit_json(envelope: dict[str, Any]) -> None:
    """Write a formatted JSON envelope to stdout and flush."""
    sys.stdout.write(json.dumps(envelope, indent=2, sort_keys=False) + "\n")
    sys.stdout.flush()


def format_kv_lines(data: dict[str, Any]) -> str:
    """Produce concise human-readable fallback output when a handler omits summary."""
    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            lines.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)

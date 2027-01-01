"""Runtime control subcommands: daemon lifecycle, NVMe diagnostics, and launcher."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any

from mfctl.core import (
    CliError,
    add_common_flags,
    build_dir,
    nix_wrap,
    opt,
    repo_root,
    run_cmd,
    safe_subpath,
)

DAEMON_BUILD_CHOICES = ("wc", "vu", "dev")
DAEMON_SERVICES = {
    "metafluxd": "services/metafluxd/metafluxd",
    "kvd": "services/metaflux-kvd/metaflux-kvd",
}
NVME_BUILD_DIRS = ("vulkan-worker-check", "vulkan-uni", "provider", "dev")
NVME_BIN_NAMES = ("metaflux-nvme-ctl", "metaflux_nvme_ctl")


def _run_dir() -> Path:
    return safe_subpath(repo_root(), ".agent/agent_tmp/run")


def _pid_file(service: str) -> Path:
    return safe_subpath(_run_dir(), f"{service}.pid")


def _log_file(service: str) -> Path:
    return safe_subpath(_run_dir(), f"{service}.log")


def _default_socket_path() -> Path:
    env_sock = os.environ.get("METAFLUX_SOCKET")
    if env_sock:
        return Path(env_sock)
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg) / "metafluxd.sock"
    return Path(f"/run/user/{os.geteuid()}/metafluxd.sock")


def _resolve_socket_path(raw: str | None) -> Path:
    if raw:
        return Path(raw)
    return _default_socket_path()


def _daemon_binary(service: str, profile: str) -> Path:
    rel = DAEMON_SERVICES[service]
    return safe_subpath(build_dir(profile), rel)


def _read_pid(pid_path: Path) -> int | None:
    if not pid_path.is_file():
        return None
    try:
        raw = pid_path.read_text(encoding="ascii").strip()
        pid = int(raw)
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def _proc_state(pid: int) -> str | None:
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("State:"):
                parts = line.split(None, 2)
                return parts[1] if len(parts) >= 2 else parts[0]
    except OSError:
        return None
    return None


def _is_pid_alive(pid: int | None) -> tuple[bool, str | None]:
    if pid is None or pid <= 0:
        return False, None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, None
    except PermissionError:
        return True, "unknown"
    state = _proc_state(pid)
    if state == "Z":
        return False, "Z"
    return True, state


def _probe_unix_socket(socket_path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(socket_path),
        "exists": socket_path.exists(),
        "accessible": False,
        "connectable": False,
        "connected_type": None,
        "attempts": [],
        "error": None,
    }
    if not result["exists"]:
        result["error"] = "socket file does not exist"
        return result
    if not os.access(socket_path, os.R_OK | os.W_OK):
        result["error"] = "socket file permission denied"
        return result
    result["accessible"] = True

    last_error: str | None = None
    for type_name, sock_type in (
        ("SOCK_SEQPACKET", socket.SOCK_SEQPACKET),
        ("SOCK_STREAM", socket.SOCK_STREAM),
    ):
        attempt: dict[str, Any] = {"type": type_name, "connectable": False, "error": None}
        try:
            with socket.socket(socket.AF_UNIX, sock_type) as client:
                client.settimeout(0.5)
                client.connect(str(socket_path))
                attempt["connectable"] = True
                result["attempts"].append(attempt)
                result["connectable"] = True
                result["connected_type"] = type_name
                result["error"] = None
                return result
        except OSError as exc:
            attempt["error"] = str(exc)
            last_error = f"{type_name}: {exc}"
            result["attempts"].append(attempt)
    result["error"] = last_error
    return result


def _read_tail_lines(path: Path, tail: int) -> list[str]:
    if tail <= 0 or not path.is_file():
        return []
    buf: deque[str] = deque(maxlen=tail)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            buf.append(line.rstrip("\r\n"))
    return list(buf)


def _locate_nvme_ctl() -> Path | None:
    root = repo_root()
    for rel_dir in NVME_BUILD_DIRS:
        base = root / "tmp" / "build" / rel_dir / "storage" / "blockio"
        for name in NVME_BIN_NAMES:
            candidate = base / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    for name in NVME_BIN_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _build_daemon_argv(service: str, binary: Path, socket_arg: str | None) -> tuple[list[str], Path | None]:
    if service == "kvd":
        if socket_arg:
            raise CliError(
                "metaflux-kvd does not accept --socket (it serves HTTP prefix caching)",
                exit_code=2,
            )
        return [str(binary), "--serve"], None
    sock = _resolve_socket_path(socket_arg)
    argv = [str(binary)]
    if socket_arg:
        argv.extend(["--socket", str(sock)])
    return argv, sock


def _handle_daemon(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    action: str = args.action
    service: str = args.service
    profile: str = args.build
    dry_run = bool(opt(args, "dry_run", False))
    use_nix = bool(opt(args, "nix", False))
    verbose = bool(opt(args, "verbose", False))

    pid_path = _pid_file(service)
    log_path = _log_file(service)

    if action == "logs":
        tail = int(args.tail)
        if tail < 0:
            raise CliError("--tail must be non-negative", exit_code=2)
        exists = log_path.is_file()
        lines = _read_tail_lines(log_path, tail) if exists else []
        return {
            "action": "logs",
            "service": service,
            "log_file": str(log_path),
            "exists": exists,
            "tail": tail,
            "line_count": len(lines),
            "lines": lines,
        }

    if action == "status":
        pid = _read_pid(pid_path)
        alive, state = _is_pid_alive(pid)
        if service == "kvd":
            sock_info: dict[str, Any] | None = None
        else:
            sock_info = _probe_unix_socket(_resolve_socket_path(args.socket))
        return {
            "action": "status",
            "service": service,
            "running": alive,
            "pid": pid,
            "process_state": state,
            "pid_file": str(pid_path),
            "log_file": str(log_path),
            "log_exists": log_path.is_file(),
            "socket": sock_info,
        }

    if action == "stop":
        timeout = float(args.timeout)
        if timeout <= 0:
            raise CliError("--timeout must be positive", exit_code=2)
        pid = _read_pid(pid_path)
        alive, state = _is_pid_alive(pid)
        if not alive:
            if not dry_run and pid_path.exists():
                pid_path.unlink(missing_ok=True)
            return {
                "action": "stop",
                "service": service,
                "status": "not_running",
                "dry_run": dry_run,
                "stale_pid": pid,
                "process_state": state,
                "pid_file": str(pid_path),
            }
        assert pid is not None
        if dry_run:
            return {
                "action": "stop",
                "service": service,
                "status": "dry_run",
                "dry_run": True,
                "pid": pid,
                "signal": "SIGTERM",
                "timeout_sec": timeout,
                "force": bool(args.force),
                "pid_file": str(pid_path),
            }
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pid_path.unlink(missing_ok=True)
            return {
                "action": "stop",
                "service": service,
                "status": "stopped",
                "pid": pid,
                "signal": "SIGTERM",
                "pid_file": str(pid_path),
            }
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            still_alive, _ = _is_pid_alive(pid)
            if not still_alive:
                pid_path.unlink(missing_ok=True)
                return {
                    "action": "stop",
                    "service": service,
                    "status": "stopped",
                    "pid": pid,
                    "signal": "SIGTERM",
                    "pid_file": str(pid_path),
                }
            time.sleep(0.1)

        if not args.force:
            return (
                1,
                {
                    "action": "stop",
                    "service": service,
                    "status": "timeout",
                    "pid": pid,
                    "signal": "SIGTERM",
                    "forced": False,
                    "timeout_sec": timeout,
                    "pid_file": str(pid_path),
                    "message": "process did not exit before timeout; pass --force to send SIGKILL",
                },
            )

        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pid_path.unlink(missing_ok=True)
            return {
                "action": "stop",
                "service": service,
                "status": "stopped",
                "pid": pid,
                "signal": "SIGTERM",
                "pid_file": str(pid_path),
            }
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            still_alive, _ = _is_pid_alive(pid)
            if not still_alive:
                pid_path.unlink(missing_ok=True)
                return {
                    "action": "stop",
                    "service": service,
                    "status": "killed",
                    "pid": pid,
                    "signal": "SIGKILL",
                    "forced": True,
                    "pid_file": str(pid_path),
                }
            time.sleep(0.1)
        return (
            1,
            {
                "action": "stop",
                "service": service,
                "status": "timeout",
                "pid": pid,
                "signal": "SIGKILL",
                "forced": True,
                "pid_file": str(pid_path),
                "message": "process remained alive after SIGKILL",
            },
        )

    # action == "start"
    binary = _daemon_binary(service, profile)
    argv, sock_path = _build_daemon_argv(service, binary, args.socket)
    if use_nix:
        argv = nix_wrap(argv, shell="default")
    existing_pid = _read_pid(pid_path)
    already_running, existing_state = _is_pid_alive(existing_pid)

    if dry_run:
        return {
            "action": "start",
            "service": service,
            "build": profile,
            "dry_run": True,
            "foreground": bool(args.foreground),
            "binary": str(binary),
            "binary_exists": binary.is_file(),
            "already_running": already_running,
            "existing_pid": existing_pid if already_running else None,
            "command": argv,
            "socket": str(sock_path) if sock_path is not None else None,
            "pid_file": str(pid_path),
            "log_file": str(log_path),
        }

    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise CliError(
            f"daemon binary not found or not executable: {binary}",
            exit_code=1,
            details={"service": service, "build": profile, "binary": str(binary)},
        )

    if already_running:
        return {
            "action": "start",
            "service": service,
            "status": "already_running",
            "pid": existing_pid,
            "process_state": existing_state,
            "socket": str(sock_path) if sock_path is not None else None,
            "pid_file": str(pid_path),
            "log_file": str(log_path),
        }

    root = repo_root()
    if args.foreground:
        res = run_cmd(argv, cwd=root, capture=False, check=False, verbose=verbose)
        return (
            res.returncode,
            {
                "action": "start",
                "service": service,
                "status": "exited",
                "foreground": True,
                "returncode": res.returncode,
                "command": argv,
                "socket": str(sock_path) if sock_path is not None else None,
            },
        )

    run_dir = _run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    if sock_path is not None and args.socket:
        sock_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            argv,
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    pid_path.write_text(f"{proc.pid}\n", encoding="ascii")
    time.sleep(0.15)
    early_rc = proc.poll()
    if early_rc is not None:
        pid_path.unlink(missing_ok=True)
        return (
            1,
            {
                "action": "start",
                "service": service,
                "status": "failed_to_start",
                "pid": proc.pid,
                "returncode": early_rc,
                "command": argv,
                "log_file": str(log_path),
                "log_tail": _read_tail_lines(log_path, 20),
            },
        )
    return {
        "action": "start",
        "service": service,
        "status": "started",
        "pid": proc.pid,
        "command": argv,
        "socket": str(sock_path) if sock_path is not None else None,
        "pid_file": str(pid_path),
        "log_file": str(log_path),
    }


def _handle_nvme(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    action: str = args.action
    dry_run = bool(opt(args, "dry_run", False))
    use_json = bool(opt(args, "json", False))
    use_nix = bool(opt(args, "nix", False))
    verbose = bool(opt(args, "verbose", False))

    if action == "fstrim-status":
        argv = ["systemctl", "status", "--no-pager", "fstrim.timer"]
        res = run_cmd(argv, dry_run=dry_run, capture=True, check=False, verbose=verbose)
        return (
            0 if dry_run else res.returncode,
            {
                "action": "fstrim-status",
                "dry_run": dry_run,
                "command": argv,
                "returncode": res.returncode,
                "stdout": res.stdout,
                "stderr": res.stderr,
            },
        )

    ctl_path = _locate_nvme_ctl()
    if ctl_path is None:
        if not dry_run:
            raise CliError(
                "metaflux-nvme-ctl binary not found in tmp/build/{vulkan-worker-check,vulkan-uni,provider,dev}/storage/blockio/ or PATH",
                exit_code=1,
            )
        ctl_token = "metaflux-nvme-ctl"
        binary_found = False
    else:
        ctl_token = str(ctl_path)
        binary_found = True

    argv: list[str] = [ctl_token, action]
    if args.dir:
        argv.extend(["--dir", str(args.dir)])
    if args.cache_dir:
        argv.extend(["--cache-dir", str(args.cache_dir)])
    if args.quick:
        argv.append("--quick")
    if args.save:
        argv.append("--save")
    if args.recalibrate:
        argv.append("--recalibrate")
    if use_json:
        argv.append("--json")
    if use_nix:
        argv = nix_wrap(argv, shell="default")

    res = run_cmd(
        argv,
        dry_run=dry_run,
        cwd=repo_root(),
        capture=use_json,
        check=False,
        verbose=verbose,
    )
    payload: dict[str, Any] = {
        "action": action,
        "binary": ctl_token,
        "binary_found": binary_found,
        "dry_run": dry_run,
        "command": argv,
        "returncode": res.returncode,
    }
    if use_json and not dry_run:
        stdout_text = (res.stdout or "").strip()
        if stdout_text:
            try:
                payload["report"] = json.loads(stdout_text)
            except json.JSONDecodeError:
                payload["stdout"] = res.stdout
        if res.stderr:
            payload["stderr"] = res.stderr
    return (0 if dry_run else res.returncode, payload)


def _handle_run(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    dry_run = bool(opt(args, "dry_run", False))
    use_json = bool(opt(args, "json", False))
    use_nix = bool(opt(args, "nix", False))
    verbose = bool(opt(args, "verbose", False))

    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not args.check_only and not cmd:
        raise CliError("metaflux run requires -- <cmd...> or --check-only", exit_code=2)

    launcher = safe_subpath(repo_root(), "packaging/launcher/metaflux-run")
    if not launcher.is_file():
        raise CliError(f"launcher script not found: {launcher}", exit_code=1)

    argv = ["python3" if use_nix else sys.executable, "-B", str(launcher)]
    if args.device:
        argv.extend(["--device", args.device])
    if args.socket:
        argv.extend(["--socket", str(args.socket)])
    if args.provider_dir:
        argv.extend(["--provider-dir", str(args.provider_dir)])
    if args.strict_socket:
        argv.append("--strict-socket")
    if args.check_only:
        argv.append("--check-only")
    if cmd:
        argv.extend(["--", *cmd])
    if use_nix:
        argv = nix_wrap(argv, shell="default")

    res = run_cmd(
        argv,
        dry_run=dry_run,
        cwd=repo_root(),
        capture=use_json,
        check=False,
        verbose=verbose,
    )
    payload: dict[str, Any] = {
        "action": "run",
        "launcher": str(launcher),
        "device": args.device,
        "check_only": bool(args.check_only),
        "dry_run": dry_run,
        "command": argv,
        "returncode": res.returncode,
    }
    if use_json and not dry_run:
        payload["stdout"] = res.stdout
        payload["stderr"] = res.stderr
    return (0 if dry_run else res.returncode, payload)


def register(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register runtime control subcommands (daemon, nvme, run)."""
    daemon_p = subparsers.add_parser(
        "daemon",
        help="Manage local metafluxd / metaflux-kvd daemon lifecycle",
    )
    daemon_p.add_argument("action", choices=("start", "stop", "status", "logs"))
    daemon_p.add_argument(
        "service",
        nargs="?",
        choices=tuple(DAEMON_SERVICES.keys()),
        default="metafluxd",
    )
    daemon_p.add_argument("--socket", help="Path to metafluxd UNIX socket")
    daemon_p.add_argument(
        "--build",
        choices=DAEMON_BUILD_CHOICES,
        default="wc",
        help="Build profile containing daemon binary (default: wc)",
    )
    daemon_p.add_argument("--foreground", action="store_true", help="Run daemon in foreground")
    daemon_p.add_argument("--tail", type=int, default=50, help="Lines to return for logs (default: 50)")
    daemon_p.add_argument("--timeout", type=float, default=10.0, help="SIGTERM wait timeout in seconds")
    daemon_p.add_argument("--force", action="store_true", help="Allow SIGKILL if SIGTERM times out")
    add_common_flags(daemon_p)
    daemon_p.set_defaults(handler=_handle_daemon)

    nvme_p = subparsers.add_parser(
        "nvme",
        help="Inspect and calibrate NVMe blockio storage tier",
    )
    nvme_p.add_argument("action", choices=("probe", "self-check", "show-config", "fstrim-status"))
    nvme_p.add_argument("--dir", help="Storage directory to inspect/calibrate")
    nvme_p.add_argument("--cache-dir", help="Directory for nvme-profile JSON cache")
    nvme_p.add_argument("--quick", action="store_true", help="Fast calibration sweep")
    nvme_p.add_argument("--save", action="store_true", help="Persist calibrated config to cache")
    nvme_p.add_argument("--recalibrate", action="store_true", help="Ignore cache and recalibrate")
    add_common_flags(nvme_p)
    nvme_p.set_defaults(handler=_handle_nvme)

    run_p = subparsers.add_parser(
        "run",
        help="Supervise a command through packaging/launcher/metaflux-run",
    )
    run_p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    run_p.add_argument("--socket", help="Path to metafluxd daemon socket")
    run_p.add_argument("--provider-dir", help="Directory containing MetaFlux driver shims")
    run_p.add_argument("--strict-socket", action="store_true", help="Fail if daemon socket is unreachable")
    run_p.add_argument("--check-only", action="store_true", help="Run preflight checks only")
    add_common_flags(run_p)
    run_p.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after --")
    run_p.set_defaults(handler=_handle_run)

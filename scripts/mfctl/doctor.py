"""Environment diagnostics, reproducible shell helper, and repository status."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import shlex
import shutil
from typing import Any

from .core import (
    BUILD_PROFILES,
    add_common_flags,
    build_dir,
    nix_wrap,
    opt,
    repo_root,
    run_cmd,
)
from .verify import (
    find_forbidden_undefined_symbols,
    parse_dt_needed,
)

ENV_TOOLS: tuple[str, ...] = ("nix", "cmake", "ctest", "ninja", "clang", "readelf")
DAEMON_NAMES: frozenset[str] = frozenset({"metafluxd", "metaflux-kvd"})


def _probe_devices() -> dict[str, Any]:
    kfd_path = Path("/dev/kfd")
    render_nodes = sorted(glob.glob("/dev/dri/renderD*"))
    nvme_blocks = sorted(Path(p).name for p in glob.glob("/sys/block/nvme*"))
    return {
        "kfd": {
            "path": str(kfd_path),
            "exists": kfd_path.exists(),
            "rw": os.access(kfd_path, os.R_OK | os.W_OK) if kfd_path.exists() else False,
        },
        "render_nodes": [
            {"path": node, "rw": os.access(node, os.R_OK | os.W_OK)}
            for node in render_nodes
        ],
        "nvme_devices": nvme_blocks,
    }


def _probe_vulkan() -> dict[str, Any]:
    env_keys = (
        "VULKAN_SDK",
        "VULKAN_RUNTIME",
        "VK_LAYER_PATH",
        "VK_INSTANCE_LAYERS",
        "VK_ICD_FILENAMES",
    )
    return {
        "env": {key: os.environ.get(key) for key in env_keys},
        "vulkaninfo": shutil.which("vulkaninfo"),
        "nix": shutil.which("nix"),
    }


def _probe_disk(root: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(root)
    gib = 1024 ** 3
    used_pct = round((usage.used / usage.total) * 100.0, 2) if usage.total else 0.0
    return {
        "path": str(root),
        "free_gib": round(usage.free / gib, 2),
        "total_gib": round(usage.total / gib, 2),
        "used_pct": used_pct,
    }


def _probe_git_identity(root: Path, *, verbose: bool = False) -> dict[str, Any]:
    if shutil.which("git") is None:
        return {"available": False, "user_name": None, "user_email": None, "dirty_count": None}
    name_res = run_cmd(["git", "config", "--get", "user.name"], cwd=root, capture=True, verbose=verbose)
    email_res = run_cmd(["git", "config", "--get", "user.email"], cwd=root, capture=True, verbose=verbose)
    status_res = run_cmd(["git", "status", "--porcelain"], cwd=root, capture=True, verbose=verbose)
    dirty_lines = [line for line in status_res.stdout.splitlines() if line.strip()]
    return {
        "available": True,
        "user_name": name_res.stdout.strip() if name_res.returncode == 0 else None,
        "user_email": email_res.stdout.strip() if email_res.returncode == 0 else None,
        "dirty_count": len(dirty_lines) if status_res.returncode == 0 else None,
    }


def _probe_binary_hygiene(
    root: Path,
    profile: str,
    *,
    verbose: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    bdir = build_dir(profile, root=root)
    libcuda = bdir / "adapters" / "cuda" / "driver" / "libcuda.so.1.0.0"
    if not libcuda.is_file():
        fallback = build_dir("provider", root=root) / "adapters" / "cuda" / "driver" / "libcuda.so.1.0.0"
        if fallback.is_file():
            libcuda = fallback

    metafluxd = bdir / "services" / "metafluxd" / "metafluxd"
    if not metafluxd.is_file():
        fallback_d = build_dir("wc", root=root) / "services" / "metafluxd" / "metafluxd"
        if fallback_d.is_file():
            metafluxd = fallback_d

    c_env = {**os.environ, "LC_ALL": "C"}

    libcuda_info: dict[str, Any] = {"path": str(libcuda), "present": libcuda.is_file()}
    if libcuda.is_file():
        if shutil.which("readelf") is None:
            libcuda_info["status"] = "skip"
            libcuda_info["reason"] = "readelf not found"
        else:
            res = run_cmd(["readelf", "-d", str(libcuda)], env=c_env, capture=True, verbose=verbose)
            if res.returncode == 0:
                needed = parse_dt_needed(res.stdout)
                ok = needed == ["libc.so.6"]
                libcuda_info.update({"status": "ok" if ok else "fail", "dt_needed": needed})
                if not ok:
                    errors.append(f"libcuda DT_NEEDED mismatch: {needed}")
            else:
                libcuda_info.update({"status": "fail", "error": res.stderr.strip()})
                errors.append(f"readelf failed on {libcuda}")
    else:
        libcuda_info["status"] = "missing"

    daemon_info: dict[str, Any] = {"path": str(metafluxd), "present": metafluxd.is_file()}
    if metafluxd.is_file():
        if shutil.which("nm") is None:
            daemon_info["status"] = "skip"
            daemon_info["reason"] = "nm not found"
        else:
            res = run_cmd(["nm", "-u", str(metafluxd)], env=c_env, capture=True, verbose=verbose)
            if res.returncode == 0:
                forbidden = find_forbidden_undefined_symbols(res.stdout)
                ok = not forbidden
                daemon_info.update({
                    "status": "ok" if ok else "fail",
                    "forbidden_undefined_symbols": forbidden,
                })
                if not ok:
                    errors.append(f"metafluxd static GPU symbols found: {forbidden}")
            else:
                daemon_info.update({"status": "fail", "error": res.stderr.strip()})
                errors.append(f"nm failed on {metafluxd}")
    else:
        daemon_info["status"] = "missing"

    return {"libcuda": libcuda_info, "metafluxd": daemon_info}, errors


def _probe_admission(
    root: Path,
    *,
    quick: bool,
    dry_run: bool,
    verbose: bool,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    admission_path = root / ".agent" / "agent_tmp" / "harness" / "repo-admission.json"
    if quick or dry_run:
        if not admission_path.is_file():
            return {"mode": "quick", "path": str(admission_path), "status": "missing"}, errors
        try:
            doc = json.loads(admission_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"failed to read admission record: {exc}")
            return {"mode": "quick", "path": str(admission_path), "status": "error", "error": str(exc)}, errors
        review = doc.get("repo_review") if isinstance(doc, dict) else None
        decision = review.get("repo_decision") if isinstance(review, dict) else None
        ok = decision == "approve"
        if decision and not ok:
            errors.append(f"harness admission decision is {decision!r}")
        return {
            "mode": "quick",
            "path": str(admission_path),
            "status": "approved" if ok else (decision or "unreviewed"),
            "reviewer": review.get("repo_reviewer") if isinstance(review, dict) else None,
            "reviewed_at": review.get("repo_reviewed_at") if isinstance(review, dict) else None,
            "harness_digest": review.get("repo_harness_digest") if isinstance(review, dict) else None,
        }, errors

    if shutil.which("nix") is None:
        return {"mode": "inspect", "status": "skip", "reason": "nix not found"}, errors
    cmd = nix_wrap(["python3", "-B", ".agent/repo_entry/repo_agentctl.py", "--json", "inspect"])
    res = run_cmd(cmd, cwd=root, capture=True, timeout=60, verbose=verbose)
    if res.returncode != 0:
        return {
            "mode": "inspect",
            "status": "error",
            "returncode": res.returncode,
            "stderr": res.stderr.strip()[-500:],
        }, errors
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError:
        return {"mode": "inspect", "status": "unparseable", "stdout_tail": res.stdout[-500:]}, errors
    admission = parsed.get("repo_admission") if isinstance(parsed, dict) else None
    return {
        "mode": "inspect",
        "status": admission.get("repo_state") if isinstance(admission, dict) else "unknown",
        "next_action": parsed.get("repo_next_action") if isinstance(parsed, dict) else None,
    }, errors


def cmd_doctor(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Run hardware, toolchain, ELF hygiene, Git identity, and admission checks."""
    root = repo_root()
    quick = bool(opt(args, "quick", False))
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))
    profile = str(opt(args, "build_profile", "wc"))

    errors: list[str] = []
    devices = _probe_devices()
    vulkan = _probe_vulkan()
    disk = _probe_disk(root)
    elf_hygiene, elf_errors = _probe_binary_hygiene(root, profile, verbose=verbose)
    errors.extend(elf_errors)
    git_identity = _probe_git_identity(root, verbose=verbose)
    admission, adm_errors = _probe_admission(root, quick=quick, dry_run=dry_run, verbose=verbose)
    errors.extend(adm_errors)

    summary_parts = [
        f"profile={profile}",
        f"kfd={'ok' if devices['kfd']['rw'] else ('exists' if devices['kfd']['exists'] else 'missing')}",
        f"render={len(devices['render_nodes'])}",
        f"nvme={len(devices['nvme_devices'])}",
        f"free={disk['free_gib']}GiB",
        f"libcuda={elf_hygiene['libcuda']['status']}",
        f"metafluxd={elf_hygiene['metafluxd']['status']}",
        f"admission={admission['status']}",
    ]
    data: dict[str, Any] = {
        "build_profile": profile,
        "quick": quick,
        "devices": devices,
        "vulkan": vulkan,
        "disk": disk,
        "elf_hygiene": elf_hygiene,
        "git": git_identity,
        "admission": admission,
        "errors": errors,
        "summary": "doctor: " + " ".join(summary_parts),
    }
    return (1 if errors else 0), data


def cmd_env(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Print the pinned nix develop command and probe host toolchain binaries."""
    shell = str(opt(args, "shell", "default"))
    wrapped = nix_wrap(["bash"], shell=shell)
    available: dict[str, str | None] = {tool: shutil.which(tool) for tool in ENV_TOOLS}
    missing = [tool for tool, path in available.items() if path is None]
    command_str = shlex.join(wrapped)
    data: dict[str, Any] = {
        "shell": shell,
        "command": command_str,
        "argv": wrapped,
        "tools": available,
        "missing_tools": missing,
        "summary": f"shell={shell}\n{command_str}\nmissing={','.join(missing) if missing else 'none'}",
    }
    return 0, data


def _scan_daemons(proc_root: Path = Path("/proc")) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if not proc_root.is_dir():
        return found
    for entry in sorted(proc_root.iterdir()):
        if not entry.name.isdigit():
            continue
        cmdline_path = entry / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        if not parts:
            continue
        exe_name = Path(parts[0]).name
        if exe_name in DAEMON_NAMES:
            found.append({
                "pid": int(entry.name),
                "name": exe_name,
                "cmdline": " ".join(parts),
            })
    return found


def _latest_soak_report(root: Path) -> dict[str, Any] | None:
    soak_dir = root / ".agent" / "agent_tmp" / "soak"
    if not soak_dir.is_dir():
        return None
    candidates = [p for p in soak_dir.glob("*.json") if p.is_file()]
    if not candidates:
        return None
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    info: dict[str, Any] = {
        "path": str(latest),
        "mtime": latest.stat().st_mtime,
    }
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            info["keys"] = sorted(payload.keys())
            for key in ("ok", "status", "summary", "alerts", "iterations"):
                if key in payload:
                    info[key] = payload[key]
    except (OSError, json.JSONDecodeError) as exc:
        info["error"] = str(exc)
    return info


def _probe_git_status(root: Path, *, verbose: bool = False) -> dict[str, Any]:
    if shutil.which("git") is None:
        return {"available": False}
    branch_res = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture=True, verbose=verbose)
    head_res = run_cmd(["git", "log", "-1", "--format=%h %s"], cwd=root, capture=True, verbose=verbose)
    status_res = run_cmd(["git", "status", "--porcelain"], cwd=root, capture=True, verbose=verbose)
    ahead = behind = None
    upstream = None
    up_res = run_cmd(
        ["git", "rev-parse", "--abbrev-ref", "@{u}"],
        cwd=root,
        capture=True,
        verbose=verbose,
    )
    if up_res.returncode == 0:
        upstream = up_res.stdout.strip()
        lr_res = run_cmd(
            ["git", "rev-list", "--left-right", "--count", f"{upstream}...HEAD"],
            cwd=root,
            capture=True,
            verbose=verbose,
        )
        if lr_res.returncode == 0:
            tokens = lr_res.stdout.strip().split()
            if len(tokens) == 2:
                behind, ahead = int(tokens[0]), int(tokens[1])
    dirty = len([line for line in status_res.stdout.splitlines() if line.strip()])
    return {
        "available": branch_res.returncode == 0,
        "branch": branch_res.stdout.strip() if branch_res.returncode == 0 else None,
        "head": head_res.stdout.strip() if head_res.returncode == 0 else None,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "dirty_count": dirty if status_res.returncode == 0 else None,
    }


def _probe_builds(root: Path) -> dict[str, Any]:
    builds: dict[str, Any] = {}
    for profile in ("wc", "vu", "provider"):
        bdir = root / BUILD_PROFILES[profile]
        builds[profile] = {
            "path": str(bdir),
            "exists": bdir.is_dir(),
            "configured": (bdir / "CMakeCache.txt").is_file(),
            "component_graph": (bdir / "metaflux-component-graph.json").is_file(),
            "libcuda": (bdir / "adapters" / "cuda" / "driver" / "libcuda.so.1.0.0").is_file(),
            "metafluxd": (bdir / "services" / "metafluxd" / "metafluxd").is_file(),
            "metaflux_kvd": (bdir / "services" / "metaflux-kvd" / "metaflux-kvd").is_file(),
        }
    return builds


def cmd_status(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Aggregate Git state, build trees, running daemons, and latest soak report."""
    root = repo_root()
    verbose = bool(opt(args, "verbose", False))
    git_info = _probe_git_status(root, verbose=verbose)
    builds = _probe_builds(root)
    daemons = _scan_daemons()
    latest_soak = _latest_soak_report(root)
    present_builds = [k for k, v in builds.items() if v["exists"]]
    summary = (
        f"status: branch={git_info.get('branch') or '?'} "
        f"dirty={git_info.get('dirty_count')} "
        f"builds={','.join(present_builds) or 'none'} "
        f"daemons={len(daemons)} "
        f"soak={'yes' if latest_soak else 'none'}"
    )
    return 0, {
        "git": git_info,
        "builds": builds,
        "daemons": daemons,
        "latest_soak": latest_soak,
        "summary": summary,
    }


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register doctor, env, and status subcommands."""
    p_doc = subparsers.add_parser("doctor", help="Probe host devices, tools, ELF hygiene, and admission.")
    add_common_flags(p_doc)
    p_doc.add_argument("--quick", action="store_true", help="Read cached admission JSON without invoking Nix.")
    p_doc.add_argument(
        "--build-profile",
        choices=("wc", "vu", "provider"),
        default="wc",
        help="Build profile to inspect for ELF hygiene (default: wc).",
    )
    p_doc.set_defaults(handler=cmd_doctor, command_name="doctor")

    p_env = subparsers.add_parser("env", help="Print pinned Nix shell command and check host tools.")
    add_common_flags(p_env)
    p_env.add_argument(
        "--shell",
        choices=("default", "vulkan-runtime", "pytorch-baseline"),
        default="default",
        help="Target Nix devShell name (default: default).",
    )
    p_env.set_defaults(handler=cmd_env, command_name="env")

    p_status = subparsers.add_parser("status", help="Show Git sync, build trees, daemons, and latest soak report.")
    add_common_flags(p_status)
    p_status.set_defaults(handler=cmd_status, command_name="status")

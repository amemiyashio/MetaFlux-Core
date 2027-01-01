"""CMake build orchestration and protected tmp/build cleanup."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

from .core import (
    BUILD_PROFILES,
    PROTECTED_BUILDS,
    CliError,
    add_common_flags,
    build_dir,
    nix_wrap,
    opt,
    repo_root,
    run_cmd,
    safe_subpath,
)

DEFAULT_ALL_PROFILES: tuple[str, ...] = ("wc", "vu", "provider")


def load_presets(root: Path) -> set[str]:
    """Load non-hidden configure/build preset names from CMakePresets.json."""
    presets_file = root / "CMakePresets.json"
    if not presets_file.is_file():
        return set()
    try:
        doc = json.loads(presets_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CliError(f"failed to parse CMakePresets.json: {exc}", exit_code=1) from exc
    names: set[str] = set()
    for section in ("configurePresets", "buildPresets"):
        for item in doc.get(section, []):
            if isinstance(item, dict) and not item.get("hidden", False):
                name = item.get("name")
                if isinstance(name, str) and name:
                    names.add(name)
    return names


def _shell_for_profile(profile: str) -> str:
    if profile in {"wc", "vu", "vulkan"}:
        return "vulkan"
    if profile == "provider":
        return "provider"
    return "default"


def cmd_build(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Build all core profiles, a single profile, or a CMakePresets.json preset."""
    root = repo_root()
    profile = str(opt(args, "profile", "all"))
    jobs = opt(args, "jobs", None)
    if jobs is None:
        jobs = min(8, os.cpu_count() or 4)
    if jobs < 1:
        raise CliError("--jobs must be >= 1", exit_code=2, details={"jobs": jobs})

    target = opt(args, "target", None)
    do_configure = bool(opt(args, "configure", False))
    use_nix = bool(opt(args, "nix", False))
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))

    presets = load_presets(root)
    if profile == "all":
        profiles = list(DEFAULT_ALL_PROFILES)
    elif profile in BUILD_PROFILES or profile in presets:
        profiles = [profile]
    else:
        raise CliError(
            f"unknown build profile or preset: {profile}",
            exit_code=2,
            details={
                "profile": profile,
                "known_profiles": sorted(BUILD_PROFILES),
                "presets": sorted(presets),
            },
        )

    steps: list[dict[str, Any]] = []
    overall_rc = 0
    for prof in profiles:
        bdir = build_dir(prof, root=root)
        shell = _shell_for_profile(prof)
        if do_configure:
            if prof in presets:
                cfg_cmd = ["cmake", "--preset", prof]
            elif (bdir / "CMakeCache.txt").is_file() or dry_run:
                cfg_cmd = ["cmake", "-B", str(bdir)]
            else:
                raise CliError(
                    f"profile {prof!r} has no CMake preset and is not yet configured at {bdir}",
                    exit_code=2,
                    details={"profile": prof, "build_dir": str(bdir)},
                )
            if use_nix:
                cfg_cmd = nix_wrap(cfg_cmd, shell=shell)
            res = run_cmd(cfg_cmd, cwd=root, dry_run=dry_run, verbose=verbose)
            steps.append({
                "profile": prof,
                "phase": "configure",
                "argv": res.argv,
                "returncode": res.returncode,
                "duration_ms": res.duration_ms,
                "dry_run": res.dry_run,
            })
            if res.returncode != 0:
                overall_rc = res.returncode
                break

        bld_cmd = ["cmake", "--build", str(bdir), "--parallel", str(jobs)]
        if target:
            bld_cmd.extend(["--target", str(target)])
        if use_nix:
            bld_cmd = nix_wrap(bld_cmd, shell=shell)
        res = run_cmd(bld_cmd, cwd=root, dry_run=dry_run, verbose=verbose)
        steps.append({
            "profile": prof,
            "phase": "build",
            "argv": res.argv,
            "returncode": res.returncode,
            "duration_ms": res.duration_ms,
            "dry_run": res.dry_run,
        })
        if res.returncode != 0:
            overall_rc = res.returncode
            break

    status = "dry-run" if dry_run else ("ok" if overall_rc == 0 else "fail")
    return overall_rc, {
        "profiles": profiles,
        "jobs": jobs,
        "target": target,
        "configure": do_configure,
        "nix": use_nix,
        "steps": steps,
        "summary": f"build ({status}): profiles={','.join(profiles)} jobs={jobs} steps={len(steps)}",
    }


def _validate_clean_target(root: Path, target: str) -> Path:
    if (
        not target
        or "\x00" in target
        or "/" in target
        or "\\" in target
        or target in {".", ".."}
        or ".." in target
        or target.startswith(".")
    ):
        raise CliError(
            f"clean target must be a single safe directory name under tmp/build/: {target!r}",
            exit_code=2,
            details={"target": target},
        )
    if target in PROTECTED_BUILDS:
        raise CliError(
            f"refusing to clean protected build directory: {target!r}",
            exit_code=2,
            details={"target": target, "protected": sorted(PROTECTED_BUILDS)},
        )
    build_root = root / "tmp" / "build"
    raw_path = build_root / target
    if raw_path.is_symlink():
        raise CliError(
            f"refusing to clean symlink target: {raw_path}",
            exit_code=2,
            details={"target": target, "path": str(raw_path)},
        )
    resolved = safe_subpath(build_root, target, allow_root=False)
    if resolved.parent != build_root.resolve():
        raise CliError(
            f"clean target must be a direct child of {build_root}: {resolved}",
            exit_code=2,
            details={"target": target, "resolved": str(resolved)},
        )
    if not resolved.exists():
        raise CliError(
            f"build directory does not exist: {resolved}",
            exit_code=3,
            details={"target": target, "path": str(resolved)},
        )
    if not resolved.is_dir():
        raise CliError(
            f"clean target is not a directory: {resolved}",
            exit_code=2,
            details={"target": target, "path": str(resolved)},
        )
    return resolved


def cmd_clean(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Safely remove an unprotected tmp/build/<target> directory (dry-run by default)."""
    root = repo_root()
    target = str(opt(args, "target", ""))
    apply = bool(opt(args, "apply", False))
    dry_run = bool(opt(args, "dry_run", False))
    resolved = _validate_clean_target(root, target)

    if not apply or dry_run:
        return 0, {
            "target": target,
            "path": str(resolved),
            "applied": False,
            "dry_run": True,
            "summary": f"dry-run: would remove {resolved} (pass --apply to delete)",
        }

    shutil.rmtree(resolved)
    return 0, {
        "target": target,
        "path": str(resolved),
        "applied": True,
        "dry_run": False,
        "summary": f"removed {resolved}",
    }


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register build and clean subcommands."""
    p_build = subparsers.add_parser("build", help="Build wc/vu/provider profiles or a CMake preset.")
    add_common_flags(p_build)
    p_build.add_argument(
        "profile",
        nargs="?",
        default="all",
        help="Build target: all, wc, vu, provider, or preset from CMakePresets.json.",
    )
    p_build.add_argument("--jobs", type=int, default=None, help="Parallel build jobs (default: min(8, cpus)).")
    p_build.add_argument("--target", default=None, help="Optional CMake target name.")
    p_build.add_argument("--configure", action="store_true", help="Run cmake configure before building.")
    p_build.set_defaults(handler=cmd_build, command_name="build")

    p_clean = subparsers.add_parser("clean", help="Remove an unprotected tmp/build/<target> directory.")
    add_common_flags(p_clean)
    p_clean.add_argument("target", help="Single directory name under tmp/build/.")
    p_clean.add_argument("--apply", action="store_true", help="Actually delete the target directory.")
    p_clean.set_defaults(handler=cmd_clean, command_name="clean")

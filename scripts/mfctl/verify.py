"""Test suites, component-graph validation, Vulkan syncval, and ELF/symbol/Git audits."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

from .core import (
    CliError,
    add_common_flags,
    build_dir,
    env_wrap,
    gpu_lock,
    nix_wrap,
    opt,
    repo_root,
    run_cmd,
)

PROVIDER_REGEX = r"provider\.cuda|blockio|kvstore|component-graph|module-layout\.provider"
VU_REGEX = (
    r"blockio|kvstore|tiering|vulkan-lowering|vulkan-target-preflight|"
    r"vulkan-spirv-validation|daemon-nvme-tier|component-graph|"
    r"session-vulkan-uni-exec|module-layout\.vulkan"
)
WC_REGEX = (
    r"daemon-cross-process-vulkan|daemon-spirv-disk-cache|"
    r"daemon-nvme-tier|component-graph|vulkan-worker-nvme-ooc"
)
PYTORCH_DEFAULT_REGEX = r"pytorch-cuda"
SYNCVAL_CORE_REGEX = r"daemon-cross-process-vulkan|vulkan-worker-nvme-ooc"
SYNCVAL_PYTORCH_DEFAULT_REGEX = r"pytorch-cuda-conv2d"

SYNCVAL_ENV: dict[str, str] = {
    "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
    "VK_KHRONOS_VALIDATION_VALIDATE_SYNC": "true",
    "VK_KHRONOS_VALIDATION_SYNCVAL_SUBMIT_TIME_VALIDATION": "true",
    "VK_KHRONOS_VALIDATION_DEBUG_ACTION": "VK_DBG_LAYER_ACTION_LOG_MSG",
    "VK_KHRONOS_VALIDATION_REPORT_FLAGS": "error,warn",
}

TRAILER_RE = re.compile(
    r"^(co-authored-by|signed-off-by|reviewed-by|generated-by):\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
NEEDED_RE = re.compile(r"\(NEEDED\)\s+.*\[([^\]]+)\]")
VUID_RE = re.compile(r"\bVUID-[A-Za-z0-9_.:-]*[A-Za-z0-9_]")
SYNC_HAZARD_RE = re.compile(r"\bSYNC-HAZARD(?:-[A-Za-z0-9_]+)*")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_dt_needed(readelf_output: str) -> list[str]:
    """Extract DT_NEEDED library names from readelf -d output (locale-independent)."""
    return NEEDED_RE.findall(readelf_output)


def find_forbidden_undefined_symbols(
    nm_output: str,
    forbidden: tuple[str, ...] = ("vkCreateInstance", "hsa_init"),
) -> list[str]:
    """Return sorted forbidden symbol names appearing as undefined imports in nm -u output."""
    forbidden_set = set(forbidden)
    found: set[str] = set()
    for line in nm_output.splitlines():
        tokens = line.strip().split()
        if not tokens:
            continue
        # Handle both `U sym` and `000... U sym` forms.
        sym = tokens[-1]
        base = sym.split("@", 1)[0]
        if base in forbidden_set:
            found.add(base)
    return sorted(found)


def parse_symbols_def(text: str, macro: str) -> dict[str, Any]:
    """Count IMPLEMENTED, TYPED_STUB, and other statuses in a symbols.def macro table."""
    pattern = re.compile(
        rf"\b{re.escape(macro)}\(\s*([A-Za-z0-9_]+)\s*,\s*[^,]+?,\s*([A-Z0-9_]+)\s*,"
    )
    implemented: list[str] = []
    typed_stub: list[str] = []
    other: dict[str, str] = {}
    for match in pattern.finditer(text):
        name, status = match.group(1), match.group(2)
        if status == "IMPLEMENTED":
            implemented.append(name)
        elif status == "TYPED_STUB":
            typed_stub.append(name)
        else:
            other[name] = status
    return {
        "macro": macro,
        "total": len(implemented) + len(typed_stub) + len(other),
        "implemented": len(implemented),
        "typed_stub": len(typed_stub),
        "other": len(other),
        "other_entries": other,
    }


def parse_git_log_audit(raw_log: str) -> dict[str, Any]:
    """Parse NUL/RS-delimited git log output into unique authors, committers, and trailers."""
    authors: set[str] = set()
    committers: set[str] = set()
    trailers: list[dict[str, str]] = []
    commit_count = 0
    for record in raw_log.split("\x1e"):
        record = record.strip("\r\n")
        if not record:
            continue
        fields = record.split("\x00", 5)
        if len(fields) < 6:
            continue
        sha, a_name, a_email, c_name, c_email, body = fields
        commit_count += 1
        authors.add(f"{a_name} <{a_email}>")
        committers.add(f"{c_name} <{c_email}>")
        for match in TRAILER_RE.finditer(body):
            trailers.append({
                "commit": sha[:12],
                "key": match.group(1),
                "value": match.group(2).strip(),
            })
    return {
        "commit_count": commit_count,
        "unique_authors": sorted(authors),
        "unique_committers": sorted(committers),
        "trailer_count": len(trailers),
        "trailers": trailers,
    }


def parse_syncval_output(text: str) -> dict[str, Any]:
    """Count Vulkan validation VUID and SYNC-HAZARD occurrences in test output."""
    vuids = VUID_RE.findall(text)
    hazards = SYNC_HAZARD_RE.findall(text)
    vuid_counts = dict(sorted(Counter(vuids).items()))
    hazard_counts = dict(sorted(Counter(hazards).items()))
    return {
        "vuid_count": len(vuids),
        "unique_vuids": sorted(vuid_counts),
        "vuid_counts": vuid_counts,
        "sync_hazard_count": len(hazards),
        "unique_sync_hazards": sorted(hazard_counts),
        "sync_hazard_counts": hazard_counts,
    }


def _build_test_command(
    suite: str,
    root: Path,
    *,
    filter_re: str | None,
    use_nix: bool,
) -> tuple[list[str], bool, bool]:
    """Return (argv, needs_gpu_lock, save_log)."""
    if suite == "cli":
        py_bin = "python3" if use_nix else sys.executable
        cmd = [py_bin, "-B", "-m", "unittest", "discover", "-s", "scripts/tests", "-v"]
        return (nix_wrap(cmd) if use_nix else cmd), False, False

    if suite == "provider":
        regex = filter_re or PROVIDER_REGEX
        cmd = [
            "ctest", "--test-dir", str(build_dir("provider", root=root)),
            "-R", regex, "--output-on-failure",
        ]
        return (nix_wrap(cmd, shell="default") if use_nix else cmd), False, False

    if suite == "vu":
        regex = filter_re or VU_REGEX
        cmd = env_wrap(
            [
                "ctest", "--test-dir", str(build_dir("vu", root=root)),
                "-R", regex, "--output-on-failure",
            ],
            {"METAFLUX_REQUIRE_LIVE_VULKAN_GPU": "1"},
        )
        return nix_wrap(cmd, shell="vulkan-runtime"), True, False

    if suite == "wc":
        regex = filter_re or WC_REGEX
        cmd = env_wrap(
            [
                "ctest", "--test-dir", str(build_dir("wc", root=root)),
                "-R", regex, "--output-on-failure",
            ],
            {"METAFLUX_REQUIRE_LIVE_VULKAN_GPU": "1"},
        )
        return nix_wrap(cmd, shell="vulkan-runtime"), True, False

    if suite in {"pytorch", "pytorch-one"}:
        if suite == "pytorch-one" and not filter_re:
            raise CliError(
                "pytorch-one requires --filter REGEX to select a test",
                exit_code=2,
            )
        regex = filter_re or PYTORCH_DEFAULT_REGEX
        inner = nix_wrap(
            env_wrap(
                [
                    "ctest", "--test-dir", str(build_dir("wc", root=root)),
                    "-L", "vulkan", "-R", regex, "-V", "--output-on-failure",
                ],
                {"METAFLUX_REQUIRE_LIVE_VULKAN_GPU": "1"},
            ),
            shell="pytorch-baseline",
            ignore_env=False,
        )
        return nix_wrap(inner, shell="vulkan-runtime"), True, True

    raise CliError(f"unknown test suite: {suite}", exit_code=2)


def _save_verify_log(root: Path, name: str, stdout: str, stderr: str) -> Path:
    log_dir = root / ".agent" / "agent_tmp" / "verify"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}-{_timestamp()}.log"
    content = stdout
    if stderr:
        content = f"{content}\n--- stderr ---\n{stderr}" if content else stderr
    log_path.write_text(content, encoding="utf-8")
    return log_path


def cmd_test(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Run CLI, provider, VU, WC, PyTorch, or all verification suites."""
    root = repo_root()
    suite = str(opt(args, "suite", "cli"))
    filter_re = opt(args, "filter", None)
    use_nix = bool(opt(args, "nix", False))
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))
    as_json = bool(opt(args, "json", False))

    suites = ["cli", "provider", "vu", "wc", "pytorch"] if suite == "all" else [suite]
    results: list[dict[str, Any]] = []
    overall_rc = 0
    for item in suites:
        cmd, needs_lock, save_log = _build_test_command(
            item,
            root,
            filter_re=filter_re if suite != "all" else None,
            use_nix=use_nix,
        )
        lock_ctx = nullcontext() if dry_run or not needs_lock else gpu_lock(root / "tmp" / "build" / ".gpu.lock")
        capture = as_json or save_log
        with lock_ctx:
            res = run_cmd(cmd, cwd=root, dry_run=dry_run, capture=capture, verbose=verbose)
        entry: dict[str, Any] = {
            "suite": item,
            "argv": res.argv,
            "returncode": res.returncode,
            "duration_ms": res.duration_ms,
            "dry_run": res.dry_run,
        }
        if save_log and not dry_run:
            log_path = _save_verify_log(root, item, res.stdout, res.stderr)
            entry["log_path"] = str(log_path)
            if not as_json:
                if res.stdout:
                    sys.stdout.write(res.stdout)
                if res.stderr:
                    sys.stderr.write(res.stderr)
        results.append(entry)
        if res.returncode != 0 and overall_rc == 0:
            overall_rc = res.returncode
            if suite == "all":
                break

    mode = "dry-run" if dry_run else ("ok" if overall_rc == 0 else "fail")
    return overall_rc, {
        "suite": suite,
        "results": results,
        "summary": f"test {suite} ({mode}): {len(results)} suite(s) rc={overall_rc}",
    }


def cmd_graph(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Validate metaflux-component-graph.json and optionally module layout."""
    root = repo_root()
    profile = str(opt(args, "profile", "all"))
    check_layout = bool(opt(args, "layout", False))
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))
    as_json = bool(opt(args, "json", False))

    profiles = ["wc", "vu", "provider"] if profile == "all" else [profile]
    checks: list[dict[str, Any]] = []
    overall_rc = 0
    checker = root / "tools" / "check-component-graph.py"
    layout_script = root / "tests" / "architecture" / "test_module_layout.py"

    for prof in profiles:
        bdir = build_dir(prof, root=root)
        graph_json = bdir / "metaflux-component-graph.json"
        if not dry_run and not graph_json.is_file():
            raise CliError(
                f"component graph JSON not found: {graph_json}",
                exit_code=3,
                details={"profile": prof, "path": str(graph_json)},
            )
        cmd = [sys.executable, "-B", str(checker), str(graph_json)]
        res = run_cmd(cmd, cwd=root, dry_run=dry_run, capture=as_json, verbose=verbose)
        checks.append({
            "profile": prof,
            "check": "component-graph",
            "argv": res.argv,
            "returncode": res.returncode,
            "duration_ms": res.duration_ms,
            "dry_run": res.dry_run,
        })
        if res.returncode != 0 and overall_rc == 0:
            overall_rc = res.returncode

        if check_layout:
            lcmd = [sys.executable, "-B", str(layout_script), "graph", "--build", str(bdir)]
            lres = run_cmd(lcmd, cwd=root, dry_run=dry_run, capture=as_json, verbose=verbose)
            checks.append({
                "profile": prof,
                "check": "module-layout",
                "argv": lres.argv,
                "returncode": lres.returncode,
                "duration_ms": lres.duration_ms,
                "dry_run": lres.dry_run,
            })
            if lres.returncode != 0 and overall_rc == 0:
                overall_rc = lres.returncode

    mode = "dry-run" if dry_run else ("ok" if overall_rc == 0 else "fail")
    return overall_rc, {
        "profiles": profiles,
        "layout": check_layout,
        "checks": checks,
        "summary": f"graph ({mode}): profiles={','.join(profiles)} checks={len(checks)} rc={overall_rc}",
    }


def cmd_syncval(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Run Vulkan synchronization validation and report VUID and SYNC-HAZARD counts."""
    root = repo_root()
    mode = str(opt(args, "mode", "core"))
    filter_re = opt(args, "filter", None)
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))
    as_json = bool(opt(args, "json", False))

    bdir = build_dir("wc", root=root)
    full_env = {**SYNCVAL_ENV, "METAFLUX_REQUIRE_LIVE_VULKAN_GPU": "1"}
    if mode == "core":
        regex = filter_re or SYNCVAL_CORE_REGEX
        cmd = nix_wrap(
            env_wrap(["ctest", "--test-dir", str(bdir), "-R", regex, "-V", "--output-on-failure"], full_env),
            shell="vulkan-runtime",
        )
    elif mode == "pytorch":
        regex = filter_re or SYNCVAL_PYTORCH_DEFAULT_REGEX
        inner = nix_wrap(
            env_wrap(
                ["ctest", "--test-dir", str(bdir), "-L", "vulkan", "-R", regex, "-V", "--output-on-failure"],
                full_env,
            ),
            shell="pytorch-baseline",
            ignore_env=False,
        )
        cmd = nix_wrap(inner, shell="vulkan-runtime")
    else:
        raise CliError(f"unknown syncval mode: {mode}", exit_code=2)

    lock_ctx = nullcontext() if dry_run else gpu_lock(root / "tmp" / "build" / ".gpu.lock")
    with lock_ctx:
        res = run_cmd(cmd, cwd=root, dry_run=dry_run, capture=True, verbose=verbose)

    combined = f"{res.stdout}\n{res.stderr}" if not dry_run else ""
    parsed = parse_syncval_output(combined)
    log_path: str | None = None
    if not dry_run:
        log_path = str(_save_verify_log(root, f"syncval-{mode}", res.stdout, res.stderr))
        if not as_json:
            if res.stdout:
                sys.stdout.write(res.stdout)
            if res.stderr:
                sys.stderr.write(res.stderr)

    rc = 0 if dry_run else (
        res.returncode if res.returncode != 0 else (
            1 if (parsed["vuid_count"] > 0 or parsed["sync_hazard_count"] > 0) else 0
        )
    )
    status = "dry-run" if dry_run else ("ok" if rc == 0 else "fail")
    return rc, {
        "mode": mode,
        "env": SYNCVAL_ENV,
        "argv": res.argv,
        "returncode": res.returncode,
        "duration_ms": res.duration_ms,
        "dry_run": res.dry_run,
        "log_path": log_path,
        **parsed,
        "summary": (
            f"syncval {mode} ({status}): VUID={parsed['vuid_count']} "
            f"SYNC-HAZARD={parsed['sync_hazard_count']} rc={rc}"
        ),
    }


def _audit_elf(root: Path, *, verbose: bool) -> tuple[bool, dict[str, Any]]:
    c_env = {**os.environ, "LC_ALL": "C"}
    ok = True
    libcuda_candidates = [
        build_dir("provider", root=root) / "adapters" / "cuda" / "driver" / "libcuda.so.1.0.0",
        build_dir("wc", root=root) / "adapters" / "cuda" / "driver" / "libcuda.so.1.0.0",
    ]
    libcuda_path = next((p for p in libcuda_candidates if p.is_file()), libcuda_candidates[0])
    libcuda_result: dict[str, Any] = {"path": str(libcuda_path), "present": libcuda_path.is_file()}
    if not libcuda_path.is_file():
        ok = False
        libcuda_result["ok"] = False
        libcuda_result["error"] = "binary not found"
    elif shutil.which("readelf") is None:
        raise CliError("readelf not found in PATH", exit_code=3)
    else:
        res = run_cmd(["readelf", "-d", str(libcuda_path)], env=c_env, capture=True, verbose=verbose)
        needed = parse_dt_needed(res.stdout) if res.returncode == 0 else []
        passed = res.returncode == 0 and needed == ["libc.so.6"]
        ok = ok and passed
        libcuda_result.update({"ok": passed, "dt_needed": needed, "expected": ["libc.so.6"]})

    daemon_candidates = [
        build_dir("wc", root=root) / "services" / "metafluxd" / "metafluxd",
        build_dir("vu", root=root) / "services" / "metafluxd" / "metafluxd",
    ]
    daemon_path = next((p for p in daemon_candidates if p.is_file()), daemon_candidates[0])
    daemon_result: dict[str, Any] = {"path": str(daemon_path), "present": daemon_path.is_file()}
    if not daemon_path.is_file():
        ok = False
        daemon_result["ok"] = False
        daemon_result["error"] = "binary not found"
    elif shutil.which("nm") is None:
        raise CliError("nm not found in PATH", exit_code=3)
    else:
        res = run_cmd(["nm", "-u", str(daemon_path)], env=c_env, capture=True, verbose=verbose)
        forbidden = find_forbidden_undefined_symbols(res.stdout) if res.returncode == 0 else []
        passed = res.returncode == 0 and not forbidden
        ok = ok and passed
        daemon_result.update({"ok": passed, "forbidden_undefined_symbols": forbidden})

    return ok, {"ok": ok, "libcuda": libcuda_result, "metafluxd": daemon_result}


def _audit_symbols(root: Path) -> tuple[bool, dict[str, Any]]:
    tables = (
        ("cuda_driver", root / "adapters" / "cuda" / "driver" / "symbols.def", "MF_CUDA_SYMBOL"),
        ("nvml", root / "adapters" / "cuda" / "nvml" / "symbols.def", "MF_NVML_SYMBOL"),
    )
    out: dict[str, Any] = {}
    ok = True
    for key, path, macro in tables:
        if not path.is_file():
            ok = False
            out[key] = {"path": str(path), "ok": False, "error": "symbols.def not found"}
            continue
        parsed = parse_symbols_def(path.read_text(encoding="utf-8"), macro)
        parsed["path"] = str(path)
        parsed["ok"] = parsed["total"] > 0
        ok = ok and parsed["ok"]
        out[key] = parsed
    return ok, {"ok": ok, "tables": out}


def _audit_contributors(root: Path, *, verbose: bool) -> tuple[bool, dict[str, Any]]:
    if shutil.which("git") is None:
        raise CliError("git not found in PATH", exit_code=3)
    res = run_cmd(
        ["git", "log", "main", "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x1e"],
        cwd=root,
        capture=True,
        verbose=verbose,
    )
    if res.returncode != 0:
        return False, {"ok": False, "error": res.stderr.strip()}
    parsed = parse_git_log_audit(res.stdout)
    parsed["ok"] = True
    return True, parsed


def cmd_audit(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Audit ELF dependencies/imports, CUDA/NVML symbol tables, and Git contributors."""
    root = repo_root()
    target = str(opt(args, "target", "all"))
    verbose = bool(opt(args, "verbose", False))
    sections: dict[str, Any] = {}
    ok = True
    summary_bits: list[str] = []

    if target in {"elf", "all"}:
        elf_ok, elf_data = _audit_elf(root, verbose=verbose)
        sections["elf"] = elf_data
        ok = ok and elf_ok
        summary_bits.append(f"elf={'ok' if elf_ok else 'fail'}")

    if target in {"symbols", "all"}:
        sym_ok, sym_data = _audit_symbols(root)
        sections["symbols"] = sym_data
        ok = ok and sym_ok
        drv = sym_data["tables"].get("cuda_driver", {})
        nvml = sym_data["tables"].get("nvml", {})
        summary_bits.append(
            f"cuda={drv.get('implemented', 0)}/{drv.get('typed_stub', 0)} "
            f"nvml={nvml.get('implemented', 0)}/{nvml.get('typed_stub', 0)}"
        )

    if target in {"contributors", "all"}:
        c_ok, c_data = _audit_contributors(root, verbose=verbose)
        sections["contributors"] = c_data
        ok = ok and c_ok
        summary_bits.append(
            f"authors={len(c_data.get('unique_authors', []))} "
            f"trailers={c_data.get('trailer_count', 0)}"
        )

    return (0 if ok else 1), {
        "target": target,
        **sections,
        "summary": "audit: " + " ".join(summary_bits),
    }


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register test, graph, syncval, and audit subcommands."""
    p_test = subparsers.add_parser("test", help="Run CLI, provider, VU, WC, PyTorch, or all test suites.")
    add_common_flags(p_test)
    p_test.add_argument(
        "suite",
        choices=("cli", "provider", "vu", "wc", "pytorch", "pytorch-one", "all"),
        help="Verification suite name.",
    )
    p_test.add_argument("--filter", default=None, help="Override CTest -R regex filter.")
    p_test.set_defaults(handler=cmd_test, command_name="test")

    p_graph = subparsers.add_parser("graph", help="Validate component dependency graph JSON.")
    add_common_flags(p_graph)
    p_graph.add_argument(
        "profile",
        nargs="?",
        default="all",
        choices=("all", "wc", "vu", "provider"),
        help="Build profile graph to validate (default: all).",
    )
    p_graph.add_argument("--layout", action="store_true", help="Also run test_module_layout.py graph.")
    p_graph.set_defaults(handler=cmd_graph, command_name="graph")

    p_sync = subparsers.add_parser("syncval", help="Run Vulkan synchronization validation.")
    add_common_flags(p_sync)
    p_sync.add_argument(
        "mode",
        choices=("core", "pytorch"),
        help="Syncval target: core (#99 + #166) or pytorch.",
    )
    p_sync.add_argument("--filter", default=None, help="Override CTest -R regex filter.")
    p_sync.set_defaults(handler=cmd_syncval, command_name="syncval")

    p_audit = subparsers.add_parser("audit", help="Audit ELF hygiene, symbol tables, and Git contributors.")
    add_common_flags(p_audit)
    p_audit.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=("elf", "symbols", "contributors", "all"),
        help="Audit target (default: all).",
    )
    p_audit.set_defaults(handler=cmd_audit, command_name="audit")

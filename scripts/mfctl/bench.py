"""Benchmarking, metric parsing, comparison, and soak testing subcommands."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

from mfctl.core import (
    CliError,
    add_common_flags,
    build_dir,
    gpu_lock,
    nix_wrap,
    opt,
    repo_root,
    safe_subpath,
)

BENCH_SUITES: dict[str, str] = {
    "215": r"pytorch-cuda-nvme-tier\.vulkan",
    "217": r"pytorch-cuda-general-compute\.vulkan",
    "conv2d": r"pytorch-cuda-conv2d\.vulkan",
    "vision": r"pytorch-cuda-vision-cnn\.vulkan",
    "all19": r"pytorch-cuda-",
}

_NUM_PAT = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"

_SCALAR_KEYS = (
    "sweep1_ms",
    "sweep2_ms",
    "sweep2_weight_gb_s",
    "sweep2_tflops",
    "load_ms",
    "load_gb_s",
    "pass2_ms",
    "weight_gb_s",
    "tflops",
    "l3_loads",
    "l3_spills",
    "l3_prefetch_hits",
    "l3_prefetch_enqueued",
    "l3_prefetch_cancels",
    "async_spill_reclaims",
    "zero_elided_writes",
    "zero_elided_reads",
    "loaded_modules",
    "vulkan_dispatches",
    "cpu_fallbacks",
    "dw_bn_relu_maxpool_fp16_ms",
    "dw_bn_relu_maxpool_fp32_ms",
    "max_err",
)

_INT_KEYS = frozenset(
    {
        "l3_loads",
        "l3_spills",
        "l3_prefetch_hits",
        "l3_prefetch_enqueued",
        "l3_prefetch_cancels",
        "async_spill_reclaims",
        "zero_elided_writes",
        "zero_elided_reads",
        "loaded_modules",
        "vulkan_dispatches",
        "cpu_fallbacks",
    }
)

_ADAMW_RE = re.compile(rf'(?<![A-Za-z0-9_-])["\']?(oversub_adamw_[A-Za-z0-9_]+_ms)["\']?\s*[=:]\s*{_NUM_PAT}')
_KEY_REGEXES = {
    key: re.compile(
        rf'(?<![A-Za-z0-9_-])["\']?{re.escape(key).replace("_", "[-_]") if key == "loaded_modules" else re.escape(key)}["\']?\s*[=:]\s*{_NUM_PAT}'
    )
    for key in _SCALAR_KEYS
}


def _to_number(raw: Any, *, prefer_int: bool = False) -> int | float | None:
    if isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    if prefer_int and val.is_integer():
        return int(val)
    return val


def _extract_from_json_obj(obj: Any, out: dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        return
    for key in _SCALAR_KEYS:
        if key in obj:
            num = _to_number(obj[key], prefer_int=key in _INT_KEYS)
            if num is not None:
                if key == "max_err" and key in out:
                    out[key] = max(out[key], num)
                else:
                    out[key] = num

    for key, value in obj.items():
        if key.startswith("oversub_adamw_") and isinstance(value, dict):
            foreach_ms = _to_number(value.get("foreach_total_ms"))
            fused_ms = _to_number(value.get("fused_total_ms"))
            if foreach_ms is not None:
                out[f"{key}_foreach_ms"] = foreach_ms
            if fused_ms is not None:
                out[f"{key}_fused_ms"] = fused_ms
        elif key.startswith("oversub_adamw_") and key.endswith("_ms"):
            num = _to_number(value)
            if num is not None:
                out[key] = num
        elif key in (
            "oversubscribed_nvme_3tier",
            "oversub_inference_80gib",
            "vision_cnn_bench",
            "daemon_nvme_tier",
        ) and isinstance(value, dict):
            _extract_from_json_obj(value, out)
            if key == "oversubscribed_nvme_3tier":
                for err_key in ("sweep1_max_err", "sweep2_max_err"):
                    err_val = _to_number(value.get(err_key))
                    if err_val is not None:
                        out["max_err"] = max(out["max_err"], err_val) if "max_err" in out else err_val


def parse_bench_metrics(text: str) -> dict[str, Any]:
    """Parse structured benchmark metrics from CTest logs, JSON payloads, or daemon stderr."""
    metrics: dict[str, Any] = {}

    # 1. Regex pass catches key=value / key: value / inline JSON fragments.
    for key, pattern in _KEY_REGEXES.items():
        for match in pattern.finditer(text):
            num = _to_number(match.group(1), prefer_int=key in _INT_KEYS)
            if num is None:
                continue
            if key == "max_err" and key in metrics:
                metrics[key] = max(metrics[key], num)
            else:
                metrics[key] = num

    for match in _ADAMW_RE.finditer(text):
        num = _to_number(match.group(2))
        if num is not None:
            metrics[match.group(1)] = num

    # 2. Structured JSON object pass overrides regex matches with canonical schema fields.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"(?m)^[ \t]*\{", text):
        start = match.end() - 1
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        _extract_from_json_obj(obj, metrics)

    return metrics


def compare_metrics(current: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute numeric deltas and percent changes between current and baseline metrics."""
    rows: list[dict[str, Any]] = []
    for key in sorted(set(current.keys()) & set(baseline.keys())):
        cur = _to_number(current[key])
        base = _to_number(baseline[key])
        if cur is None or base is None:
            continue
        delta = cur - base
        pct = round((delta / base) * 100.0, 3) if base != 0.0 else None
        rows.append(
            {
                "metric": key,
                "current": current[key],
                "baseline": baseline[key],
                "delta": round(delta, 6),
                "pct_change": pct,
            }
        )
    return rows


def percentile(values: list[float], p: float) -> float:
    """Return the linear-interpolated percentile p (0..100) for values."""
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"percentile p must be in [0, 100]; got {p}")
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def summarize_soak_samples(
    samples: list[dict[str, Any]],
    *,
    max_rss_growth_mb: float = 128.0,
    max_latency_ratio: float = 1.35,
) -> dict[str, Any]:
    """Summarize soak iteration telemetry and flag failure, RSS leak, or tail-latency alerts."""
    count = len(samples)
    ok_count = sum(1 for s in samples if bool(s.get("ok", False)))
    fail_count = count - ok_count

    elapsed_vals: list[float] = []
    rss_vals: list[float] = []
    fd_vals: list[int] = []
    temp_vals: list[float] = []

    for sample in samples:
        ev = _to_number(sample.get("elapsed_ms"))
        if ev is not None:
            elapsed_vals.append(float(ev))
        rv = _to_number(sample.get("rss_kb"))
        if rv is not None:
            rss_vals.append(float(rv))
        fv = _to_number(sample.get("fd_count"), prefer_int=True)
        if fv is not None:
            fd_vals.append(int(fv))
        tv = _to_number(sample.get("temp_c"))
        if tv is not None:
            temp_vals.append(float(tv))

    p50 = round(percentile(elapsed_vals, 50.0), 3) if elapsed_vals else 0.0
    p95 = round(percentile(elapsed_vals, 95.0), 3) if elapsed_vals else 0.0
    p99 = round(percentile(elapsed_vals, 99.0), 3) if elapsed_vals else 0.0
    latency_ratio = round(p99 / p50, 4) if p50 > 0.0 else None

    rss_start_kb = round(rss_vals[0], 1) if rss_vals else None
    rss_end_kb = round(rss_vals[-1], 1) if rss_vals else None
    rss_growth_mb = (
        round((rss_vals[-1] - rss_vals[0]) / 1024.0, 3) if len(rss_vals) >= 2 else 0.0
    )
    fd_max = max(fd_vals) if fd_vals else None
    max_temp_c = round(max(temp_vals), 2) if temp_vals else None

    alerts: list[str] = []
    if fail_count > 0:
        alerts.append(f"{fail_count}/{count} soak iteration(s) failed")
    if rss_growth_mb > max_rss_growth_mb:
        alerts.append(
            f"RSS growth {rss_growth_mb:.2f} MiB exceeds threshold {max_rss_growth_mb:.2f} MiB"
        )
    if latency_ratio is not None and latency_ratio > max_latency_ratio:
        alerts.append(
            f"latency ratio p99/p50={latency_ratio:.3f} exceeds threshold {max_latency_ratio:.3f}"
        )

    return {
        "count": count,
        "ok_count": ok_count,
        "fail_count": fail_count,
        "elapsed_ms_p50": p50,
        "elapsed_ms_p95": p95,
        "elapsed_ms_p99": p99,
        "latency_ratio_p99_p50": latency_ratio,
        "rss_start_kb": rss_start_kb,
        "rss_end_kb": rss_end_kb,
        "rss_growth_mb": rss_growth_mb,
        "fd_max": fd_max,
        "max_temp_c": max_temp_c,
        "alerts": alerts,
        "healthy": len(alerts) == 0,
    }


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _nested_pytorch_ctest_cmd(bdir: Path, regex: str) -> list[str]:
    ctest_cmd = [
        "ctest",
        "--test-dir",
        str(bdir),
        "-L",
        "vulkan",
        "-R",
        regex,
        "--output-on-failure",
    ]
    inner = nix_wrap(ctest_cmd, shell="pytorch-baseline", ignore_env=False)
    return nix_wrap(inner, shell="vulkan-runtime")


def _read_proc_rss_and_fds(pid: int | str) -> tuple[int | None, int | None]:
    rss_kb: int | None = None
    fd_count: int | None = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    rss_kb = int(parts[1])
                break
    except OSError:
        rss_kb = None
    try:
        fd_count = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        fd_count = None
    return rss_kb, fd_count


def _read_hwmon_max_temp_c() -> float | None:
    temps: list[float] = []
    for path in glob.glob("/sys/class/hwmon/hwmon*/temp1_input"):
        try:
            raw = Path(path).read_text(encoding="ascii").strip()
            val = float(raw) / 1000.0
            if math.isfinite(val):
                temps.append(val)
        except (OSError, ValueError):
            continue
    return round(max(temps), 2) if temps else None


def _locate_nvme_ctl_for_soak() -> str | None:
    root = repo_root()
    for rel_dir in ("vulkan-worker-check", "vulkan-uni", "provider", "dev"):
        for name in ("metaflux-nvme-ctl", "metaflux_nvme_ctl"):
            candidate = root / "tmp" / "build" / rel_dir / "storage" / "blockio" / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    for name in ("metaflux-nvme-ctl", "metaflux_nvme_ctl"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _soak_workload_commands(workload: str, bdir: Path) -> list[tuple[str, list[str]]]:
    root = repo_root()
    nvme_ctl = _locate_nvme_ctl_for_soak() or "metaflux-nvme-ctl"
    daemon_bin = bdir / "services" / "metafluxd" / "metafluxd"
    commands = {
        "nvme": [
            ("nvme", [nvme_ctl, "self-check", "--quick", "--dir", str(root / "tmp"), "--json"])
        ],
        "daemon": [("daemon", [str(daemon_bin), "--nvme-check", "--json"])],
        "pytorch": [
            ("pytorch", _nested_pytorch_ctest_cmd(bdir, BENCH_SUITES["215"]))
        ],
    }
    if workload == "mixed":
        return [
            *commands["nvme"],
            *commands["daemon"],
            *commands["pytorch"],
        ]
    return commands[workload]


def _load_baseline_metrics(compare_path: Path) -> dict[str, Any]:
    if not compare_path.is_file():
        raise CliError(f"compare baseline file not found: {compare_path}", exit_code=2)
    try:
        raw = json.loads(compare_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CliError(f"failed to parse compare JSON {compare_path}: {exc}", exit_code=2) from exc
    if not isinstance(raw, dict):
        raise CliError(f"compare baseline must be a JSON object: {compare_path}", exit_code=2)
    nested = raw.get("metrics")
    if isinstance(nested, dict):
        return nested
    return raw


def _handle_bench(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    suite: str = args.suite
    regex = BENCH_SUITES[suite]
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))
    bdir = Path(args.build_dir) if args.build_dir else build_dir("wc")
    cmd = _nested_pytorch_ctest_cmd(bdir, regex)

    bench_dir = safe_subpath(repo_root(), ".agent/agent_tmp/bench")
    log_path = safe_subpath(bench_dir, f"{suite}-{_utc_stamp()}.log")
    out_path = Path(args.out) if args.out else None
    compare_path = Path(args.compare) if args.compare else None

    if dry_run:
        return {
            "action": "bench",
            "suite": suite,
            "regex": regex,
            "build_dir": str(bdir),
            "dry_run": True,
            "command": cmd,
            "log_path": str(log_path),
            "out_path": str(out_path) if out_path else None,
            "compare_path": str(compare_path) if compare_path else None,
        }

    if not bdir.is_dir():
        raise CliError(f"build directory not found: {bdir}", exit_code=1)

    baseline = _load_baseline_metrics(compare_path) if compare_path is not None else None
    bench_dir.mkdir(parents=True, exist_ok=True)
    if verbose:
        sys.stderr.write(f"+ {shlex.join(cmd)}\n")
        sys.stderr.flush()

    start = time.monotonic()
    with gpu_lock():
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=args.timeout,
            check=False,
        )
    elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
    output_text = proc.stdout or ""
    log_path.write_text(output_text, encoding="utf-8")

    metrics = parse_bench_metrics(output_text)
    result: dict[str, Any] = {
        "action": "bench",
        "suite": suite,
        "regex": regex,
        "build_dir": str(bdir),
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "log_path": str(log_path),
        "metrics": metrics,
    }
    if baseline is not None:
        result["compare_path"] = str(compare_path)
        result["comparison"] = compare_metrics(metrics, baseline)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        result["out_path"] = str(out_path)

    return (proc.returncode, result)


def _run_soak_iteration(cmd: list[str], *, cwd: Path) -> tuple[int, float, int | None, int | None, int | None, int | None]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    child_rss_peak: int | None = None
    child_fd_peak: int | None = None
    while True:
        crss, cfd = _read_proc_rss_and_fds(proc.pid)
        if crss is not None:
            child_rss_peak = max(child_rss_peak, crss) if child_rss_peak is not None else crss
        if cfd is not None:
            child_fd_peak = max(child_fd_peak, cfd) if child_fd_peak is not None else cfd
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
    self_rss, self_fd = _read_proc_rss_and_fds("self")
    return proc.returncode, elapsed_ms, self_rss, self_fd, child_rss_peak, child_fd_peak


def _handle_soak(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    duration = float(args.duration)
    interval = float(args.interval)
    max_iters: int | None = args.max_iters
    max_rss_growth_mb = float(args.max_rss_growth_mb)
    max_latency_ratio = float(args.max_latency_ratio)
    workload: str = args.workload
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))

    if duration < 0:
        raise CliError("--duration must be non-negative", exit_code=2)
    if interval < 0:
        raise CliError("--interval must be non-negative", exit_code=2)
    if max_iters is not None and max_iters < 1:
        raise CliError("--max-iters must be >= 1", exit_code=2)
    if max_rss_growth_mb <= 0:
        raise CliError("--max-rss-growth-mb must be positive", exit_code=2)
    if max_latency_ratio < 1.0:
        raise CliError("--max-latency-ratio must be >= 1.0", exit_code=2)

    bdir = build_dir("wc")
    workload_cmds = _soak_workload_commands(workload, bdir)
    soak_dir = safe_subpath(repo_root(), ".agent/agent_tmp/soak")
    out_path = Path(args.out) if args.out else safe_subpath(soak_dir, f"{_utc_stamp()}.json")

    if dry_run:
        return {
            "action": "soak",
            "dry_run": True,
            "workload": workload,
            "duration_sec": duration,
            "interval_sec": interval,
            "max_iters": max_iters,
            "max_rss_growth_mb": max_rss_growth_mb,
            "max_latency_ratio": max_latency_ratio,
            "out_path": str(out_path),
            "commands": [{"label": lbl, "argv": argv} for lbl, argv in workload_cmds],
        }

    # Validate required non-Nix binaries before entering the soak loop.
    for lbl, argv in workload_cmds:
        if lbl in ("nvme", "daemon"):
            exe = Path(argv[0])
            if not exe.is_file() or not os.access(exe, os.X_OK):
                raise CliError(f"soak workload '{lbl}' binary not found or not executable: {exe}", exit_code=1)

    root = repo_root()
    samples: list[dict[str, Any]] = []
    needs_gpu = workload in ("pytorch", "mixed")
    start = time.monotonic()
    deadline = start + duration
    idx = 0

    def _run_loop() -> None:
        nonlocal idx
        while True:
            if max_iters is not None and idx >= max_iters:
                break
            if idx > 0 and time.monotonic() >= deadline:
                break
            label, argv = workload_cmds[idx % len(workload_cmds)]
            if verbose:
                sys.stderr.write(f"[soak iter={idx} workload={label}] + {shlex.join(argv)}\n")
                sys.stderr.flush()
            rc, elapsed_ms, self_rss, self_fd, child_rss, child_fd = _run_soak_iteration(
                argv, cwd=root
            )
            fd_values = [v for v in (self_fd, child_fd) if v is not None]
            samples.append(
                {
                    "iter": idx,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "workload": label,
                    "returncode": rc,
                    "ok": rc == 0,
                    "elapsed_ms": elapsed_ms,
                    "rss_kb": self_rss,
                    "child_rss_kb": child_rss,
                    "self_fd_count": self_fd,
                    "child_fd_max": child_fd,
                    "fd_count": max(fd_values) if fd_values else None,
                    "temp_c": _read_hwmon_max_temp_c(),
                }
            )
            idx += 1
            if max_iters is not None and idx >= max_iters:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if interval > 0:
                time.sleep(min(interval, remaining))

    if needs_gpu:
        with gpu_lock():
            _run_loop()
    else:
        _run_loop()

    summary = summarize_soak_samples(
        samples,
        max_rss_growth_mb=max_rss_growth_mb,
        max_latency_ratio=max_latency_ratio,
    )
    report: dict[str, Any] = {
        "action": "soak",
        "workload": workload,
        "duration_sec": duration,
        "interval_sec": interval,
        "max_iters": max_iters,
        "max_rss_growth_mb": max_rss_growth_mb,
        "max_latency_ratio": max_latency_ratio,
        "out_path": str(out_path),
        "summary": summary,
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return (0 if summary["healthy"] else 1, report)


def register(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register benchmark and soak subcommands."""
    bench_p = subparsers.add_parser(
        "bench",
        help="Run PyTorch Vulkan benchmark suites via CTest inside nested Nix shells",
    )
    bench_p.add_argument("suite", choices=tuple(BENCH_SUITES.keys()))
    bench_p.add_argument("--out", help="Write structured benchmark JSON report to PATH")
    bench_p.add_argument("--compare", help="Compare parsed metrics against baseline JSON")
    bench_p.add_argument("--build-dir", help="Override CTest build dir (default: wc profile)")
    bench_p.add_argument("--timeout", type=float, default=None, help="CTest timeout in seconds")
    add_common_flags(bench_p)
    bench_p.set_defaults(handler=_handle_bench)

    soak_p = subparsers.add_parser(
        "soak",
        help="Run repeated workload stability soak with RSS, FD, latency, and thermal telemetry",
    )
    soak_p.add_argument("--duration", type=float, default=60.0, help="Soak duration in seconds")
    soak_p.add_argument(
        "--workload",
        choices=("mixed", "nvme", "pytorch", "daemon"),
        default="nvme",
    )
    soak_p.add_argument("--interval", type=float, default=2.0, help="Sleep interval between iterations")
    soak_p.add_argument("--max-iters", type=int, default=None, help="Optional maximum iteration count")
    soak_p.add_argument("--out", help="Summary JSON path (default: .agent/agent_tmp/soak/<UTC>.json)")
    soak_p.add_argument("--max-rss-growth-mb", type=float, default=128.0)
    soak_p.add_argument("--max-latency-ratio", type=float, default=1.35)
    add_common_flags(soak_p)
    soak_p.set_defaults(handler=_handle_soak)

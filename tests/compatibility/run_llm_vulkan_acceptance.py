#!/usr/bin/env python3
"""Repeatable physical-device acceptance entry for the LLM operator corpus.

This is the ``llm-vulkan-acceptance`` Exit Gate check of work-item-0.2.0.4.
It runs the ten new LLM operator frontier corpus rows (SDPA, RoPE, LayerNorm,
and RMSNorm across f32/f16/bf16) through the pinned stock-PyTorch CUDA client
against the daemon's Vulkan execution route on the physical AMD RADV device,
and passes only when every row completes bit-exactly with zero CPU fallback:
every daemon launch must be recorded with ``executor == "vulkan-execution"``.

The script bootstraps itself into the pinned baseline torch environment
(``nix develop .#pytorch-baseline``) when it is not already running under it,
resolves the Nix-provisioned RADV ICD through ``.#vulkan-runtime``
(decision-0041) into ``VK_DRIVER_FILES``, and then invokes the frontier runner
once per case with ``METAFLUX_VULKAN_EXECUTION=1``. Any non-zero runner exit,
a drift from ``"result":"complete"``, or missing Vulkan executor evidence
fails the gate with a non-zero exit so the check can be repeated verbatim
from a fixed argv.
"""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version as distribution_version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("run_pytorch_cuda_cpu_frontier.py")
REEXEC_MARKER = "MF_ACCEPTANCE_REEXEC"
PINNED_TORCH_VERSION = "2.11.0+cu126"
DEFAULT_DAEMON = Path("tmp/build/vulkan/services/metafluxd/metafluxd")
DEFAULT_PROVIDER_DIR = Path("tmp/build/vulkan/plugins/compat/cuda/abi/driver")
DEFAULT_CUBLAS_PROVIDER = Path(
    "tmp/build/vulkan/plugins/compat/cuda/libraries/cublas/libmetaflux-cublas-provider.so.1"
)
DEFAULT_CASES = (
    "sdpa-f32",
    "sdpa-bf16",
    "sdpa-f16",
    "rope-f32",
    "rope-bf16",
    "rope-f16",
    "layernorm-f16",
    "layernorm-bf16",
    "rmsnorm-f16",
    "rmsnorm-bf16",
)
PER_CASE_TIMEOUT_SECONDS = 900
TAIL_LINES = 30
TAIL_LINE_WIDTH = 4000


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--daemon",
        type=Path,
        default=DEFAULT_DAEMON,
        help="metafluxd binary built with METAFLUX_DAEMON_VULKAN_EXECUTION=ON "
        f"(default: {DEFAULT_DAEMON}, relative to the repository root)",
    )
    parser.add_argument(
        "--provider-dir",
        type=Path,
        default=DEFAULT_PROVIDER_DIR,
        help="directory holding the CUDA driver ABI provider libcuda.so.1 "
        f"(default: {DEFAULT_PROVIDER_DIR}, relative to the repository root)",
    )
    parser.add_argument(
        "--cublas-provider",
        type=Path,
        default=DEFAULT_CUBLAS_PROVIDER,
        help="cuBLAS provider shared object preloaded into the client "
        f"(default: {DEFAULT_CUBLAS_PROVIDER}, relative to the repository root)",
    )
    parser.add_argument(
        "--cases",
        default=",".join(DEFAULT_CASES),
        help="comma-separated frontier corpus case ids "
        f"(default: {','.join(DEFAULT_CASES)})",
    )
    return parser.parse_args()


def pinned_baseline_active() -> bool:
    """True when this process already runs under the pinned baseline torch.

    The re-exec marker guards against recursion when the develop shell cannot
    be provisioned; the version probe lets the fixed-argv invocation run
    directly inside an already-active ``.#pytorch-baseline`` shell without a
    second develop round trip."""
    if os.environ.get(REEXEC_MARKER) == "1":
        return True
    try:
        return distribution_version("torch") == PINNED_TORCH_VERSION
    except PackageNotFoundError:
        return False


def reexec_into_pinned_baseline() -> None:
    os.environ[REEXEC_MARKER] = "1"
    os.execvp(
        "nix",
        [
            "nix",
            "develop",
            f"{ROOT}#pytorch-baseline",
            "--ignore-environment",
            "--keep",
            "HOME",
            "--keep",
            "USER",
            "--command",
            "python3",
            "-B",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ],
    )


def repository_path(value: Path) -> Path:
    return value if value.is_absolute() else ROOT / value


def selected_cases(value: str) -> list[str]:
    cases = [entry.strip() for entry in value.split(",") if entry.strip()]
    if not cases:
        raise ValueError("--cases selected no frontier corpus case")
    return cases


def require_artifacts(daemon: Path, provider_dir: Path, cublas_provider: Path) -> None:
    if not daemon.is_file() or not os.access(daemon, os.X_OK):
        raise RuntimeError(f"daemon is not an executable file: {daemon}")
    if not (provider_dir / "libcuda.so.1").is_file():
        raise RuntimeError(f"provider directory has no libcuda.so.1: {provider_dir}")
    if not cublas_provider.is_file():
        raise RuntimeError(f"cuBLAS provider is not a file: {cublas_provider}")
    if not RUNNER.is_file():
        raise RuntimeError(f"frontier runner is missing: {RUNNER}")


def radv_icd_path() -> Path:
    """Resolve the Nix-provisioned RADV ICD (decision-0041) for physical-device
    enumeration, keeping the host's ambient ICD set out of the acceptance."""
    process = subprocess.run(
        ["nix", "build", ".#vulkan-runtime", "--no-link", "--print-out-paths"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            "nix build .#vulkan-runtime failed "
            f"({process.returncode}):\n{process.stdout}\n{process.stderr}"
        )
    lines = [line.strip() for line in process.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("nix build .#vulkan-runtime printed no output path")
    icd = Path(lines[-1]) / "share" / "vulkan" / "icd.d" / "radeon_icd.x86_64.json"
    if not icd.is_file():
        raise RuntimeError(f"vulkan-runtime output has no RADV ICD: {icd}")
    return icd


def tail(text: str) -> str:
    lines = text.splitlines() if text else [""]
    return "\n".join(
        line if len(line) <= TAIL_LINE_WIDTH else line[:TAIL_LINE_WIDTH] + " ... [truncated]"
        for line in lines[-TAIL_LINES:]
    )


def probe_device_name(base_environment: dict[str, str]) -> str | None:
    """Best-effort physical adapter name through a ``vulkaninfo`` already on
    PATH; informational only, never gates the acceptance."""
    vulkaninfo = shutil.which("vulkaninfo")
    if vulkaninfo is None:
        return None
    try:
        probe = subprocess.run(
            [vulkaninfo, "--summary"],
            env=base_environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        match = re.search(r"^deviceName\s*=\s*(.+)$", probe.stdout, re.MULTILINE)
        return match.group(1).strip() if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def run_case(
    case_id: str,
    daemon: Path,
    provider_dir: Path,
    cublas_provider: Path,
    base_environment: dict[str, str],
) -> tuple[bool, str, dict[str, Any]]:
    """Run one corpus row through the frontier runner under the Vulkan route.

    Returns (passed, reason, evidence) where evidence carries the zero-fallback
    launch count on success."""
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNNER),
            "--case",
            case_id,
            "--daemon",
            str(daemon),
            "--provider-dir",
            str(provider_dir),
            "--cublas-provider",
            str(cublas_provider),
            "--execution-mode",
            "interpreter",
        ],
        cwd=ROOT,
        env=base_environment,
        capture_output=True,
        text=True,
        timeout=PER_CASE_TIMEOUT_SECONDS,
        check=False,
    )
    if process.returncode != 0:
        return (
            False,
            f"runner exited with {process.returncode}\n"
            f"runner stdout tail:\n{tail(process.stdout)}\n"
            f"runner stderr tail:\n{tail(process.stderr)}",
            {},
        )
    try:
        payload = json.loads(process.stdout)
    except json.JSONDecodeError as error:
        return (
            False,
            f"runner did not emit valid JSON ({error})\n"
            f"runner stdout tail:\n{tail(process.stdout)}\n"
            f"runner stderr tail:\n{tail(process.stderr)}",
            {},
        )
    if payload.get("result") != "complete":
        return (
            False,
            f"runner result drifted: {payload.get('result')!r} "
            f"(error: {payload.get('error')!r})\n"
            f"runner stderr tail:\n{tail(process.stderr)}",
            {},
        )
    case_payload = payload.get("cases", {}).get(case_id)
    if not isinstance(case_payload, dict):
        return False, f"runner payload has no cases[{case_id!r}] entry", {}
    executions = case_payload.get("daemon_executions")
    if not isinstance(executions, list) or not executions:
        return (
            False,
            "runner payload carries no daemon launch evidence "
            f"(zero-fallback proof is missing): {case_payload!r}",
            {},
        )
    executors = {row.get("executor") for row in executions}
    if executors != {"vulkan-execution"}:
        return (
            False,
            f"CPU fallback detected for {case_id}: daemon executors {sorted(map(str, executors))}",
            {},
        )
    return True, "complete on the Vulkan route", {"launches": len(executions)}


def main() -> int:
    if not pinned_baseline_active():
        reexec_into_pinned_baseline()
    parsed = arguments()
    print("llm-vulkan-acceptance: work-item-0.2.0.4 physical-device Exit Gate check")
    print(f"  torch: {distribution_version('torch')} (pinned baseline)")
    try:
        daemon = repository_path(parsed.daemon)
        provider_dir = repository_path(parsed.provider_dir)
        cublas_provider = repository_path(parsed.cublas_provider)
        cases = selected_cases(parsed.cases)
        require_artifacts(daemon, provider_dir, cublas_provider)
        icd = radv_icd_path()
        environment = os.environ.copy()
        environment["METAFLUX_VULKAN_EXECUTION"] = "1"
        environment["VK_DRIVER_FILES"] = str(icd)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"llm-vulkan-acceptance: FAIL: {error}")
        return 1
    print(f"  daemon: {daemon}")
    print(f"  icd:    {icd}")
    device = probe_device_name(environment)
    print(f"  device: {device if device else 'not probed (vulkaninfo unavailable)'}")
    results: dict[str, tuple[bool, str, dict[str, Any]]] = {}
    for case_id in cases:
        try:
            results[case_id] = run_case(
                case_id, daemon, provider_dir, cublas_provider, environment
            )
        except (OSError, subprocess.SubprocessError) as error:
            results[case_id] = (False, f"runner invocation failed: {error}", {})
    identifier_width = max(len(case_id) for case_id in cases)
    failures = 0
    print(
        f"  result  {'case'.ljust(identifier_width)}  "
        f"{'launches'.rjust(8)}  {'executor'.ljust(17)}  outcome"
    )
    for case_id in cases:
        passed, reason, evidence = results[case_id]
        if passed:
            print(
                f"  PASS    {case_id.ljust(identifier_width)}  "
                f"{str(evidence.get('launches', 0)).rjust(8)}  "
                f"{'vulkan-execution'.ljust(17)}  {reason}"
            )
        else:
            failures += 1
            print(
                f"  FAIL    {case_id.ljust(identifier_width)}  "
                f"{'-'.rjust(8)}  {'-'.ljust(17)}  {reason}"
            )
    passed_count = len(cases) - failures
    if failures:
        print(f"llm-vulkan-acceptance: FAIL ({passed_count}/{len(cases)} cases passed)")
        return 1
    print(
        f"llm-vulkan-acceptance: PASS ({passed_count}/{len(cases)} cases, "
        "zero CPU fallback on the physical RADV Vulkan route)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

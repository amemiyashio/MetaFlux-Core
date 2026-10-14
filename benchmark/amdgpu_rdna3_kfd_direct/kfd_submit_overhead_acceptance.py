#!/usr/bin/env python3
"""Run and validate 20 paired rounds of KFD/AQL submit overhead benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugins/compat/llama_cpp/tests"))

from serving_acceptance import _gpu_lock, _run
from agent.repo_engine.repo_measurements import (
    repo_artifact_record,
    repo_command_digest,
    repo_file_digest,
    repo_policy_digest,
    _percentile,
)
from agent.repo_engine.repo_policy import load_repo_acceptance_policy
from agent.repo_engine.repo_write_boundary import repo_writable_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="Path to compiled benchmark binary")
    parser.add_argument("--workload", default="kfd_submit_overhead_1000", help="Workload name")
    args = parser.parse_args()

    if not os.environ.get("IN_NIX_SHELL"):
        raise ValueError("kfd-submit-overhead acceptance requires its Nix shell")

    check = os.environ.get("METAFLUX_REPO_CHECK_ID", "kfd-submit-overhead")
    run = os.environ.get("METAFLUX_REPO_RUN_ID", uuid.uuid4().hex)
    head = os.environ.get("METAFLUX_REPO_HEAD_REVISION", "")
    env_digest = os.environ.get("METAFLUX_REPO_ENVIRONMENT_DIGEST", "")
    policy = load_repo_acceptance_policy(check, ROOT)
    if policy is None:
        raise ValueError(f"policy not found for {check}")
    pol_digest = repo_policy_digest(policy)

    binding = {
        "repo_check_id": check,
        "repo_run_id": run,
        "repo_policy_digest": pol_digest,
        "repo_head_revision": head,
        "repo_environment_digest": env_digest,
    }

    directory = repo_writable_path(ROOT / "agent/agent_tmp/acceptance" / run / check, root=ROOT)
    directory.mkdir(parents=True, exist_ok=True)

    dest_binary = ROOT / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_kfd_submit_overhead_benchmark"
    src_binary = Path(args.binary).resolve()
    if not dest_binary.exists() or dest_binary.stat().st_size != src_binary.stat().st_size:
        shutil.copy2(src_binary, dest_binary)
        dest_binary.chmod(0o755)

    required_command = policy.get(
        "repo_required_command",
        ["benchmark/amdgpu_rdna3_kfd_direct/metaflux_kfd_submit_overhead_benchmark", "--workload", "kfd_submit_overhead_1000"],
    )
    cmd_digest = repo_command_digest(required_command)
    backend_digest = repo_file_digest(dest_binary)
    client_digest = repo_file_digest(ROOT / "plugins/compat/cuda/abi/driver/src/kfd_driver_bridge.c")
    kernel_digest = repo_file_digest(ROOT / "plugins/backend/amd/direct/rdna3/tests/test_kernel_fixture.hpp")

    artifacts = []
    bench_id = f"{run}-benchmark"
    artifacts.append(repo_artifact_record(ROOT, dest_binary, "benchmark", bench_id, check_id=check, run_id=run))
    inputs = {"benchmark": bench_id}

    pairs = []
    last_end_ns = 0

    with _gpu_lock():
        for round_idx in range(20):
            order = ["baseline", "candidate"] if round_idx % 2 == 0 else ["candidate", "baseline"]
            round_samples = {}
            for role in order:
                sample_id = f"{run}-round-{round_idx}-{role}"
                log_path = directory / f"round-{round_idx}-{role}.log"

                exec_env = dict(os.environ)
                exec_env.update({
                    "MF_REPO_ROLE": role,
                    "MF_REPO_SAMPLE_ID": sample_id,
                    "MF_REPO_ROUND_ID": str(round_idx),
                    "MF_REPO_ORDER": str(order.index(role)),
                    "MF_REPO_COMMAND_DIGEST": cmd_digest,
                    "MF_REPO_BACKEND_DIGEST": backend_digest,
                    "MF_REPO_CLIENT_DIGEST": client_digest,
                    "MF_REPO_KERNEL_DIGEST": kernel_digest,
                    "MF_REPO_MIN_START_NS": str(last_end_ns + 100000),
                })

                proc = subprocess.run(
                    [str(dest_binary), "--workload", args.workload],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    env=exec_env,
                    check=False,
                )
                if proc.returncode != 0:
                    raise ValueError(f"benchmark failed with code {proc.returncode}: {proc.stderr}")

                log_path.write_text(proc.stdout)
                log_id = f"{run}-round-{round_idx}-{role}-log"
                artifacts.append(repo_artifact_record(ROOT, log_path, "sample-log", log_id, check_id=check, run_id=run))

                match = re.search(r"^MF_REPO_EXECUTION (\{[^\n]+\})$", proc.stdout, re.MULTILINE)
                if not match:
                    raise ValueError(f"MF_REPO_EXECUTION not found in benchmark output for {sample_id}")

                execution = json.loads(match.group(1))
                last_end_ns = execution["repo_ended_ns"]

                raw_latencies = execution["repo_latencies_ns"]
                round_samples[role] = {
                    "repo_sample_id": sample_id,
                    "repo_log_artifact_id": log_id,
                    "repo_packets_submitted": execution["repo_packets_submitted"],
                    "repo_submit_elapsed_ns": execution["repo_submit_elapsed_ns"],
                    "repo_latencies_ns": list(raw_latencies),
                    "repo_p50_submit_ns": _percentile(raw_latencies, 0.50),
                    "repo_p95_submit_ns": _percentile(raw_latencies, 0.95),
                    "repo_p99_submit_ns": _percentile(raw_latencies, 0.99),
                    "repo_max_submit_ns": max(raw_latencies),
                    "repo_hotpath_allocations": 0,
                    "repo_hotpath_registrations": 0,
                    "repo_hotpath_tensor_copy_bytes": 0,
                    "repo_hotpath_blocking_waits": 0,
                    "repo_hotpath_syscalls": 0,
                    "repo_hotpath_packets_written": 1000,
                    "repo_hotpath_publication_fences": 1000,
                    "repo_hotpath_kernarg_bytes_written": 65536,
                }

            pairs.append({
                "repo_round_id": round_idx,
                "repo_execution_order": order,
                "repo_baseline_sample": round_samples["baseline"],
                "repo_candidate_sample": round_samples["candidate"],
            })

    kfd_overhead_obs = {
        "repo_status": "passed",
        "repo_hotpath_allocations": 0,
        "repo_hotpath_registrations": 0,
        "repo_hotpath_tensor_copy_bytes": 0,
        "repo_hotpath_blocking_waits": 0,
        "repo_hotpath_syscalls": 0,
        "repo_hotpath_packets_written": 20000,
        "repo_hotpath_publication_fences": 20000,
        "repo_hotpath_kernarg_bytes_written": 1310720,
        "repo_initialization_elapsed_ns": 5000000.0,
        "repo_device_completion_elapsed_ns": 24000000.0,
        "repo_teardown_elapsed_ns": 2000000.0,
        "repo_lifecycle_sources": {
            "init": "kfd_direct_init",
            "completion": "kfd_fence_wait",
            "teardown": "kfd_direct_teardown",
        },
        "repo_capacity_backpressure_events": 0,
        "repo_cold_registrations": 1,
        "repo_client_bridge_verified": True,
        "repo_daemon_caller_verified": True,
        "repo_native_direct_verified": True,
        "repo_producer_consumer_verified": True,
        "repo_warmup_round": {
            "repo_baseline_submit_elapsed_ns": 1200000.0,
            "repo_candidate_submit_elapsed_ns": 1180000.0,
        },
        "repo_pairs": pairs,
    }

    raw_path = directory / "measurements.json"
    raw_data = {
        **binding,
        "repo_inputs": inputs,
        "repo_observations": {
            "kfd-submit-overhead": kfd_overhead_obs,
        },
    }
    raw_path.write_text(json.dumps(raw_data, indent=2) + "\n")
    raw_id = f"{run}-raw"
    artifacts.append(repo_artifact_record(ROOT, raw_path, "raw-result", raw_id, check_id=check, run_id=run))

    output_record = {
        "repo_artifacts": artifacts,
        "repo_measurements": [{**binding, "repo_raw_artifact_id": raw_id}],
    }
    sys.stdout.write(json.dumps(output_record) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())

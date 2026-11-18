"""Recompute the Qwen serving and hardware timing comparison from retained runs."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def summarize_slots(current, slots, rows, previous_rows):
    if len(rows) != len(previous_rows) or not all(row["exact"] == int(slots) for row in rows):
        raise ValueError(f"{current}: unmatched repetitions or outputs at {slots} slots")
    capture = current / "parallel" / slots / "requests"
    resident = read(capture / "resident-result.json")
    groups = [g for g in resident["groups"] if not g["warmup"]]
    if resident["status"] != "passed" or resident["server_returncode"] != 0 or len(groups) != len(rows):
        raise ValueError(f"{capture}: incomplete serving run")
    samples = [json.loads(line) for line in (capture / "resident-telemetry.jsonl").read_text().splitlines()]
    cores = []
    for group in groups:
        window = [s for s in samples if group["started"] <= s["monotonic"] <= group["ended"]]
        first, last = window[0], window[-1]
        cpu_ticks = last["process_cpu_ticks"] - first["process_cpu_ticks"]
        elapsed = last["monotonic"] - first["monotonic"]
        cores.append(cpu_ticks / (first["clock_ticks"] * elapsed))
    rates = [row["aggregate"] for row in rows]
    previous_tps = mean(r["aggregate"] for r in previous_rows)
    return dict(
        tps=mean(rates), tps_runs=rates, previous_tps=previous_tps,
        change_pct=100 * (mean(rates) / previous_tps - 1),
        total_exact=sum(r["exact"] for r in rows),
        mean_request_decode_tps=mean(r["decode_per_request"] for r in rows),
        median_ttft_s=median(r["first_content_seconds"] for g in groups for r in g["requests"]),
        mean_gpu_busy_pct=mean(r["gpu_busy"] for r in rows), mean_server_cpu_cores=mean(cores),
        mean_joules_per_token=mean(r["energy"] for r in rows),
    )


def compare(run):
    bench = run.parent
    summary = {}
    for mode, current, previous in (
        ("serving", run / "serving", bench / "20261118-qwen-history-width/history-load"),
        ("profiling", run, bench / "20261118-gfx1103-hwdiag"),
    ):
        new, old = [read(path / "parallel/result.json") for path in (current, previous)]
        if any(new[k] != old[k] for k in ("module", "server", "worker")):
            raise ValueError(f"{mode}: module, server or workload hash differs")
        summary[mode] = {
            slots: summarize_slots(current, slots, new["rows"][slots], old["rows"][slots])
            for slots in ("8", "16")
        }
        if mode == "profiling":
            timed, prior = [read(path / "hardware-summary.json") for path in (current, previous)]
            for slots, result in summary[mode].items():
                hw = timed[slots]
                result.update(
                    coverage_pct=hw["coverage_pct"], previous_coverage_pct=prior[slots]["coverage_pct"],
                    timestamp_errors=hw["timestamp_errors"], top_kernels=hw["kernels"][:3],
                    dram_bytes_available=hw["dram_bytes_available"],
                )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="replay directory alongside the retained baselines")
    parser.add_argument("--verify", action="store_true", help="check the result against the saved comparison.json")
    args = parser.parse_args()
    result = compare(args.run)
    if args.verify:
        if result != read(args.run / "comparison.json"):
            raise SystemExit("Recomputed comparison differs from comparison.json")
        print("Verified both serving and profiling results at 8 and 16 slots.")
    else:
        print(json.dumps(result, indent=2))

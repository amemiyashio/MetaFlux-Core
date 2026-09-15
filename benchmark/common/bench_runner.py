#!/usr/bin/env python3
"""Run a benchmark executable, capture samples/metadata, and emit CSV/JSON summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="+", help="Benchmark executable and arguments")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/bench"),
                        help="Directory where raw-samples.csv and summary.json will be written")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Optional prior summary.json to compare against")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        args.command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    samples: list[dict[str, Any]] = []
    metadata: dict[str, str] = {}
    metric_values: dict[str, list[int]] = {}

    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if parts[0] == "METAFLUX_SAMPLE" and len(parts) >= 5:
            metric = parts[1]
            sample_idx = int(parts[2])
            val = int(parts[3])
            unit = parts[4]
            samples.append({
                "metric": metric,
                "index": sample_idx,
                "value": val,
                "unit": unit,
            })
            metric_values.setdefault(metric, []).append(val)
        elif parts[0] == "METAFLUX_METADATA" and len(parts) >= 3:
            metadata[parts[1]] = parts[2]

    proc.wait()
    if proc.stderr:
        err = proc.stderr.read()
        if err:
            sys.stderr.write(err)

    if proc.returncode != 0:
        return proc.returncode

    # Write raw-samples.csv
    csv_path = output_dir / "raw-samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "index", "value", "unit"])
        writer.writeheader()
        writer.writerows(samples)

    # Compute summary
    summary: dict[str, Any] = {
        "metadata": metadata,
        "metrics": {},
    }
    for metric, vals in metric_values.items():
        if not vals:
            continue
        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        summary["metrics"][metric] = {
            "count": n,
            "min": vals_sorted[0],
            "max": vals_sorted[-1],
            "mean": float(statistics.mean(vals)),
            "p50": vals_sorted[int(n * 0.50)],
            "p95": vals_sorted[min(int(n * 0.95), n - 1)],
            "p99": vals_sorted[min(int(n * 0.99), n - 1)],
        }

    json_path = output_dir / "summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Unit tests for the unified CPU+GPU Power Telemetry system."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add benchmark/common to sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmark/common"))

from power_telemetry import (
    WorkloadTarget,
    PowerTelemetryReport,
    PowerTelemetryMonitor,
    power_telemetry_session,
)


def test_workload_targets():
  assert WorkloadTarget.GPU_ONLY.value == "GPU-Only"
  assert WorkloadTarget.CPU_ONLY.value == "CPU-Only"
  assert WorkloadTarget.COLLABORATIVE.value == "CPU+GPU Collaborative"
  print("[PASS] test_workload_targets")


def test_report_calculations():
  samples = [
      (0.0, 30.0),
      (0.1, 40.0),
      (0.2, 50.0),
  ]
  report = PowerTelemetryReport(
      workload_target=WorkloadTarget.COLLABORATIVE,
      sensor_path="/test/sensor",
      sensor_label="Test PPT",
      samples=samples,
      duration_sec=0.2,
      start_temp_c=45.0,
      end_temp_c=50.0,
  )

  assert report.sample_count == 3
  assert abs(report.avg_watts - 40.0) < 1e-4
  assert report.min_watts == 30.0
  assert report.max_watts == 50.0
  # Trapezoidal: 0.5 * (30+40)*0.1 + 0.5 * (40+50)*0.1 = 3.5 + 4.5 = 8.0 Joules
  assert abs(report.energy_joules - 8.0) < 1e-4

  # Test GFLOPs/W calculation:
  # 800 GFLOPs in 0.2s = 4.0 TFLOP/s. 4000 GFLOP/s / 40 W = 100 GFLOP/s/W
  eff = report.gflops_per_watt(800.0 * 1e9)
  assert abs(eff - 100.0) < 1e-4

  banner = report.format_banner(total_flops=800.0 * 1e9)
  assert "Power & Energy Telemetry [CPU+GPU Collaborative]" in banner
  assert "40.00 W" in banner
  assert "8.00 Joules" in banner
  print("[PASS] test_report_calculations")


def test_monitor_sampling():
  monitor = PowerTelemetryMonitor(workload_target=WorkloadTarget.CPU_ONLY, sample_interval_sec=0.02)
  monitor.start()
  time.sleep(0.1)
  report = monitor.stop()

  assert report.workload_target == WorkloadTarget.CPU_ONLY
  assert report.duration_sec >= 0.08
  if report.sensor_path:
    assert report.sample_count > 0
    assert report.avg_watts > 0.0
  banner = report.format_banner()
  assert "Power & Energy Telemetry [CPU-Only]" in banner
  print("[PASS] test_monitor_sampling")


def test_instantaneous_read():
  power_w, source = PowerTelemetryMonitor.read_instantaneous_power()
  if power_w is not None:
    assert power_w >= 0.0
    print(f"[PASS] test_instantaneous_read: {power_w:.2f} W ({source})")
  else:
    print(f"[PASS] test_instantaneous_read: (sensor not accessible on this platform: {source})")


def main() -> int:
  test_workload_targets()
  test_report_calculations()
  test_monitor_sampling()
  test_instantaneous_read()
  print("All power telemetry unit tests passed.")
  return 0


if __name__ == "__main__":
  sys.exit(main())

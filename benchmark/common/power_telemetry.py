#!/usr/bin/env python3
"""Unified CPU + GPU Package Power Telemetry for MetaFlux Benchmark Suite.

Supports monitoring power dissipation across CPU, GPU, and collaborative workloads
by sampling hardware Package Power Tracking (PPT) sysfs sensors in real time.
"""

from __future__ import annotations

import contextlib
from enum import Enum
import glob
import os
from pathlib import Path
import threading
import time
from typing import Generator, List, Optional, Tuple


class WorkloadTarget(Enum):
  GPU_ONLY = "GPU-Only"
  CPU_ONLY = "CPU-Only"
  COLLABORATIVE = "CPU+GPU Collaborative"


class PowerTelemetryReport:
  """Aggregated power and energy metrics over an execution window."""

  def __init__(
      self,
      workload_target: WorkloadTarget,
      sensor_path: str,
      sensor_label: str,
      samples: List[Tuple[float, float]],  # (timestamp_sec, power_watts)
      duration_sec: float,
      start_temp_c: Optional[float] = None,
      end_temp_c: Optional[float] = None,
  ) -> None:
    self.workload_target = workload_target
    self.sensor_path = sensor_path
    self.sensor_label = sensor_label
    self.samples = samples
    self.duration_sec = duration_sec
    self.start_temp_c = start_temp_c
    self.end_temp_c = end_temp_c

    if samples:
      powers = [p for _, p in samples]
      self.sample_count = len(powers)
      self.avg_watts = sum(powers) / len(powers)
      self.min_watts = min(powers)
      self.max_watts = max(powers)

      # Trapezoidal numerical integration for total energy: Joules = integral(P(t) dt)
      if len(samples) >= 2:
        joules = 0.0
        for i in range(len(samples) - 1):
          t0, p0 = samples[i]
          t1, p1 = samples[i + 1]
          dt = max(0.0, t1 - t0)
          joules += 0.5 * (p0 + p1) * dt
        self.energy_joules = joules
      else:
        self.energy_joules = self.avg_watts * duration_sec
    else:
      self.sample_count = 0
      self.avg_watts = 0.0
      self.min_watts = 0.0
      self.max_watts = 0.0
      self.energy_joules = 0.0

  def gflops_per_watt(self, total_flops: float) -> float:
    """Compute sustained computational efficiency in GFLOP/s per Watt."""
    if self.avg_watts <= 0.0 or self.duration_sec <= 0.0:
      return 0.0
    sustained_tflops = (total_flops / self.duration_sec) / 1e12
    # (TFLOP/s * 1000) / Watts = GFLOP/s / Watt
    return (sustained_tflops * 1000.0) / self.avg_watts

  def format_banner(
      self,
      total_flops: float = 0.0,
      total_bytes: float = 0.0,
  ) -> str:
    """Render a clean summary card for benchmark reports."""
    lines = [
        "-" * 68,
        f"  Power & Energy Telemetry [{self.workload_target.value}]",
        f"  Sensor Source      : {self.sensor_label} ({self.sensor_path or 'none'})",
        f"  Samples Captured   : {self.sample_count} (duration: {self.duration_sec * 1000.0:.1f} ms)",
        f"  Average Power (p50): {self.avg_watts:.2f} W",
        f"  Peak Power Range   : Min: {self.min_watts:.2f} W | Max: {self.max_watts:.2f} W",
        f"  Energy Consumed    : {self.energy_joules:.2f} Joules",
    ]

    if self.start_temp_c is not None and self.end_temp_c is not None:
      lines.append(f"  Die Temperature    : {self.start_temp_c:.1f} °C -> {self.end_temp_c:.1f} °C")

    if total_flops > 0.0 and self.avg_watts > 0.0:
      eff = self.gflops_per_watt(total_flops)
      lines.append(f"  Compute Efficiency : \033[1;32m{eff:.1f} GFLOP/s per Watt\033[0m")

    if total_bytes > 0.0 and self.avg_watts > 0.0 and self.duration_sec > 0.0:
      bw_gb_s = (total_bytes / self.duration_sec) / 1e9
      bw_eff = bw_gb_s / self.avg_watts
      lines.append(f"  Bandwidth Efficiency: {bw_eff * 1000.0:.2f} (MB/s) per Watt")

    lines.append("-" * 68)
    return "\n".join(lines)


class PowerTelemetryMonitor:
  """Background daemon thread to sample hardware power telemetry during benchmark runs."""

  def __init__(
      self,
      workload_target: WorkloadTarget = WorkloadTarget.GPU_ONLY,
      sample_interval_sec: float = 0.04,
  ) -> None:
    self.workload_target = workload_target
    self.sample_interval_sec = sample_interval_sec
    self.sensor_path, self.sensor_label = self._discover_sensor()
    self.temp_path = self._discover_temp_sensor()

    self._stop_event = threading.Event()
    self._thread: Optional[threading.Thread] = None
    self._samples: List[Tuple[float, float]] = []
    self._start_time: float = 0.0
    self._end_time: float = 0.0
    self._start_temp: Optional[float] = None
    self._end_temp: Optional[float] = None

  @classmethod
  def _discover_sensor(cls) -> Tuple[Optional[str], str]:
    """Find the primary Package Power Tracking (PPT) or APU power sensor."""
    # 1. Primary DRM hwmon PPT (APU package power: CPU cores + GPU + Memory Controllers)
    for p in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*")):
      input_node = os.path.join(p, "power1_input")
      label_node = os.path.join(p, "power1_label")
      if os.path.exists(input_node) and os.access(input_node, os.R_OK):
        label = "APU Package Power (PPT)"
        if os.path.exists(label_node):
          try:
            with open(label_node, "r", encoding="utf-8") as f:
              lbl = f.read().strip()
              if lbl:
                label = f"APU Package Power ({lbl})"
          except Exception:
            pass
        return input_node, label

    # 2. General hwmon power sensors
    for p in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
      name_node = os.path.join(p, "name")
      input_node = os.path.join(p, "power1_input")
      if os.path.exists(input_node) and os.access(input_node, os.R_OK):
        name = "hwmon"
        if os.path.exists(name_node):
          try:
            with open(name_node, "r", encoding="utf-8") as f:
              name = f.read().strip()
          except Exception:
            pass
        return input_node, f"hwmon ({name})"

    return None, "Unavailable"

  @classmethod
  def _discover_temp_sensor(cls) -> Optional[str]:
    """Find the GPU/APU die temperature sensor."""
    for p in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*")):
      temp_node = os.path.join(p, "temp1_input")
      if os.path.exists(temp_node) and os.access(temp_node, os.R_OK):
        return temp_node
    for p in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
      temp_node = os.path.join(p, "temp1_input")
      if os.path.exists(temp_node) and os.access(temp_node, os.R_OK):
        return temp_node
    return None

  def _read_power_watts(self) -> Optional[float]:
    if not self.sensor_path:
      return None
    try:
      with open(self.sensor_path, "r", encoding="utf-8") as f:
        val_uw = int(f.read().strip())
        return val_uw / 1e6
    except Exception:
      return None

  def _read_temp_c(self) -> Optional[float]:
    if not self.temp_path:
      return None
    try:
      with open(self.temp_path, "r", encoding="utf-8") as f:
        val_mc = int(f.read().strip())
        return val_mc / 1000.0
    except Exception:
      return None

  @classmethod
  def read_instantaneous_power(cls) -> Tuple[Optional[float], str]:
    """Sample instantaneous power once for status displays."""
    sensor_path, sensor_label = cls._discover_sensor()
    if not sensor_path:
      return None, "No sensor accessible"
    try:
      with open(sensor_path, "r", encoding="utf-8") as f:
        val = int(f.read().strip()) / 1e6
        return val, sensor_label
    except Exception as e:
      return None, str(e)

  def _sample_loop(self) -> None:
    while not self._stop_event.is_set():
      t = time.perf_counter()
      p = self._read_power_watts()
      if p is not None:
        self._samples.append((t, p))
      self._stop_event.wait(timeout=self.sample_interval_sec)

  def start(self) -> None:
    """Start background power sampling thread."""
    self._samples.clear()
    self._stop_event.clear()
    self._start_temp = self._read_temp_c()
    self._start_time = time.perf_counter()

    # Capture initial point synchronously
    p0 = self._read_power_watts()
    if p0 is not None:
      self._samples.append((self._start_time, p0))

    self._thread = threading.Thread(target=self._sample_loop, daemon=True)
    self._thread.start()

  def stop(self) -> PowerTelemetryReport:
    """Stop background sampling and build report."""
    self._stop_event.set()
    if self._thread and self._thread.is_alive():
      self._thread.join(timeout=1.0)
    self._end_time = time.perf_counter()

    # Capture final point
    p_end = self._read_power_watts()
    if p_end is not None:
      self._samples.append((self._end_time, p_end))
    self._end_temp = self._read_temp_c()

    duration = max(1e-6, self._end_time - self._start_time)
    return PowerTelemetryReport(
        workload_target=self.workload_target,
        sensor_path=self.sensor_path or "",
        sensor_label=self.sensor_label,
        samples=self._samples,
        duration_sec=duration,
        start_temp_c=self._start_temp,
        end_temp_c=self._end_temp,
    )

  def __enter__(self) -> PowerTelemetryMonitor:
    self.start()
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    pass


@contextlib.contextmanager
def power_telemetry_session(
    workload_target: WorkloadTarget = WorkloadTarget.GPU_ONLY,
    enabled: bool = True,
) -> Generator[Optional[PowerTelemetryMonitor], None, None]:
  """Convenience context manager for wrapping benchmark executions."""
  if not enabled:
    yield None
    return

  monitor = PowerTelemetryMonitor(workload_target=workload_target)
  monitor.start()
  try:
    yield monitor
  finally:
    pass

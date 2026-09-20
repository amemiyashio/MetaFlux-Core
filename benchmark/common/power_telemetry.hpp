#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace metaflux::benchmark {

enum class WorkloadTarget {
  GpuOnly,
  CpuOnly,
  Collaborative
};

inline const char* workload_target_to_string(WorkloadTarget target) {
  switch (target) {
    case WorkloadTarget::GpuOnly: return "GPU-Only";
    case WorkloadTarget::CpuOnly: return "CPU-Only";
    case WorkloadTarget::Collaborative: return "CPU+GPU Collaborative";
  }
  return "Unknown";
}

struct PowerTelemetryReport {
  bool available{false};
  WorkloadTarget target{WorkloadTarget::GpuOnly};
  std::string sensor_path;
  std::string sensor_label;
  size_t sample_count{0};
  double duration_sec{0.0};
  double avg_watts{0.0};
  double min_watts{0.0};
  double max_watts{0.0};
  double energy_joules{0.0};

  double gflops_per_watt(double total_flops) const {
    if (avg_watts <= 0.0 || duration_sec <= 0.0) return 0.0;
    double sustained_tflops = (total_flops / duration_sec) / 1e12;
    return (sustained_tflops * 1000.0) / avg_watts;
  }

  void print_summary(const char* title = nullptr, double total_flops = 0.0) const {
    if (!available || sample_count == 0) {
      return;
    }
    std::printf("-----------------------------------------------------------------\n");
    std::printf("  Power & Energy Telemetry [%s%s%s]\n",
                workload_target_to_string(target),
                title ? " - " : "",
                title ? title : "");
    std::printf("  Sensor Source      : %s (%s)\n", sensor_label.c_str(), sensor_path.c_str());
    std::printf("  Samples Captured   : %zu (duration: %.1f ms)\n",
                sample_count, duration_sec * 1000.0);
    std::printf("  Average Power (p50): \033[1;33m%.2f W\033[0m\n", avg_watts);
    std::printf("  Peak Power Range   : Min: %.2f W | Max: %.2f W\n", min_watts, max_watts);
    std::printf("  Energy Consumed    : %.2f Joules\n", energy_joules);
    if (total_flops > 0.0 && avg_watts > 0.0) {
      std::printf("  Compute Efficiency : \033[1;32m%.1f GFLOP/s per Watt\033[0m\n",
                  gflops_per_watt(total_flops));
    }
    std::printf("-----------------------------------------------------------------\n");
  }
};

class PowerTelemetryScope {
 public:
  explicit PowerTelemetryScope(
      WorkloadTarget target = WorkloadTarget::GpuOnly,
      uint32_t interval_ms = 40)
      : target_(target), interval_ms_(interval_ms) {
    discover_sensor();
    if (available_) {
      start();
    }
  }

  ~PowerTelemetryScope() {
    stop();
  }

  PowerTelemetryScope(const PowerTelemetryScope&) = delete;
  PowerTelemetryScope& operator=(const PowerTelemetryScope&) = delete;

  PowerTelemetryReport stop() {
    if (!running_.exchange(false)) {
      return report_;
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    end_time_ = std::chrono::steady_clock::now();

    // Read final sample
    double final_p = read_power_watts();
    if (final_p > 0.0) {
      samples_.push_back(final_p);
    }

    report_.available = available_;
    report_.target = target_;
    report_.sensor_path = sensor_path_;
    report_.sensor_label = sensor_label_;
    report_.duration_sec = std::chrono::duration<double>(end_time_ - start_time_).count();
    report_.sample_count = samples_.size();

    if (!samples_.empty()) {
      double sum = 0.0;
      double min_w = samples_[0];
      double max_w = samples_[0];
      for (double w : samples_) {
        sum += w;
        if (w < min_w) min_w = w;
        if (w > max_w) max_w = w;
      }
      report_.avg_watts = sum / static_cast<double>(samples_.size());
      report_.min_watts = min_w;
      report_.max_watts = max_w;
      report_.energy_joules = report_.avg_watts * report_.duration_sec;
    }

    return report_;
  }

  bool is_available() const { return available_; }

 private:
  void discover_sensor() {
    // 1. AMD APU DRM hwmon Package Power Tracking (PPT)
    for (int card = 1; card >= 0; --card) {
      for (int h = 0; h < 10; ++h) {
        std::string dir = "/sys/class/drm/card" + std::to_string(card) + "/device/hwmon/hwmon" + std::to_string(h);
        std::string input = dir + "/power1_input";
        if (std::filesystem::exists(input)) {
          sensor_path_ = input;
          sensor_label_ = "APU Package Power (PPT)";
          std::string label_file = dir + "/power1_label";
          std::ifstream lf(label_file);
          if (lf.is_open()) {
            std::string tag;
            if (lf >> tag) {
              sensor_label_ = "APU Package Power (" + tag + ")";
            }
          }
          available_ = true;
          return;
        }
      }
    }

    // 2. Generic hwmon
    for (int h = 0; h < 16; ++h) {
      std::string dir = "/sys/class/hwmon/hwmon" + std::to_string(h);
      std::string input = dir + "/power1_input";
      if (std::filesystem::exists(input)) {
        sensor_path_ = input;
        sensor_label_ = "hwmon" + std::to_string(h);
        available_ = true;
        return;
      }
    }
  }

  double read_power_watts() const {
    if (!available_ || sensor_path_.empty()) return -1.0;
    std::ifstream f(sensor_path_);
    if (!f.is_open()) return -1.0;
    uint64_t val_uw = 0;
    if (f >> val_uw) {
      return static_cast<double>(val_uw) / 1e6;
    }
    return -1.0;
  }

  void start() {
    start_time_ = std::chrono::steady_clock::now();
    running_.store(true);
    double initial_p = read_power_watts();
    if (initial_p > 0.0) {
      samples_.push_back(initial_p);
    }
    worker_ = std::thread([this]() {
      while (running_.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
        if (!running_.load()) break;
        double p = read_power_watts();
        if (p > 0.0) {
          samples_.push_back(p);
        }
      }
    });
  }

  WorkloadTarget target_{WorkloadTarget::GpuOnly};
  uint32_t interval_ms_{40};
  bool available_{false};
  std::string sensor_path_;
  std::string sensor_label_;
  std::atomic<bool> running_{false};
  std::thread worker_;
  std::chrono::steady_clock::time_point start_time_;
  std::chrono::steady_clock::time_point end_time_;
  std::vector<double> samples_;
  PowerTelemetryReport report_;
};

} // namespace metaflux::benchmark

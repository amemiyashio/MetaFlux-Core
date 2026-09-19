#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

/**
 * Standardized Non-Thrashing DPM Guard for MetaFlux AMDGPU Benchmarks.
 *
 * Invariants:
 * 1. Checks current sysfs power level before writing; if already in target state
 *    (e.g. profile_peak), DOES NOT invoke host-privilege helper or write sysfs.
 * 2. If MF_DPM_NO_TOGGLE or MF_DPM_PRESERVE is set in the environment, never
 *    toggles DPM state, allowing the session runner to maintain locked clocks.
 * 3. Only restores "auto" upon destruction if this instance actively changed
 *    the state from "auto" to "profile_peak". If profile_peak was already active,
 *    it leaves it active to avoid repeated driver power-state thrashing.
 */
class StandardDpmGuard {
 public:
  explicit StandardDpmGuard(std::filesystem::path repo_root = {})
      : root_(std::move(repo_root)) {
    if (root_.empty()) {
      root_ = find_repo_root(std::filesystem::current_path());
    }
    const char* env_no_toggle = std::getenv("MF_DPM_NO_TOGGLE");
    const char* env_preserve = std::getenv("MF_DPM_PRESERVE");
    no_toggle_ = (env_no_toggle != nullptr || env_preserve != nullptr);
  }

  ~StandardDpmGuard() {
    if (!no_toggle_ && did_change_) {
      invoke("auto");
    }
  }

  // Non-copyable, non-movable RAII guard
  StandardDpmGuard(const StandardDpmGuard&) = delete;
  StandardDpmGuard& operator=(const StandardDpmGuard&) = delete;

  static std::string read_current_dpm_level() {
    // Check card1 first (typical for dGPU/APU primary in this system), then card0
    for (const char* path : {
             "/sys/class/drm/card1/device/power_dpm_force_performance_level",
             "/sys/class/drm/card0/device/power_dpm_force_performance_level"}) {
      std::ifstream f(path);
      if (f.is_open()) {
        std::string level;
        if (f >> level) return level;
      }
    }
    return "";
  }

  bool lock_peak() {
    if (no_toggle_) {
      return true;
    }
    const std::string current = read_current_dpm_level();
    if (current == "profile_peak") {
      // Already peak: do not trigger driver SMU state transitions
      did_change_ = false;
      return true;
    }

    if (root_.empty()) {
      std::fprintf(stderr,
                   "[DpmGuard] WARNING: repository root not found; DPM profile left unlocked.\n");
      return false;
    }

    const bool ok = invoke("profile_peak");
    if (ok) {
      did_change_ = true;
      // Brief settle time for SMU frequency ramp-up
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    } else {
      std::fprintf(stderr,
                   "[DpmGuard] WARNING: DPM profile_peak lock failed; running in default power mode.\n");
    }
    return ok;
  }

  static std::filesystem::path find_repo_root(const std::filesystem::path& start) {
    const std::filesystem::path relative =
        "agent/skills/manage-host-privilege/scripts/host_privilege.py";
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::absolute(start, ec);
    if (ec) return {};
    for (int i = 0; i < 12; ++i) {
      if (std::filesystem::exists(dir / relative, ec)) return dir;
      if (!dir.has_parent_path() || dir.parent_path() == dir) break;
      dir = dir.parent_path();
    }
    return {};
  }

 private:
  bool invoke(const char* profile) const {
    if (root_.empty()) return false;
    const std::string script =
        ("'" + root_.string() +
         "/agent/skills/manage-host-privilege/scripts/host_privilege.py' driver dpm-set ")
            .append(profile);
    const std::string cmd = "python3 -B " + script + " >/dev/null 2>&1";
    return std::system(cmd.c_str()) == 0;
  }

  std::filesystem::path root_;
  bool no_toggle_{false};
  bool did_change_{false};
};

}  // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

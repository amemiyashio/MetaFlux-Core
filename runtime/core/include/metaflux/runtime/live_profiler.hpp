#ifndef METAFLUX_RUNTIME_LIVE_PROFILER_HPP
#define METAFLUX_RUNTIME_LIVE_PROFILER_HPP

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace metaflux::runtime {

struct ProfileTraceSpan {
  std::string name;
  std::string category;
  std::uint64_t ts_us = 0U;
  std::uint64_t dur_us = 0U;
  std::uint32_t pid = 0U;
  std::uint32_t tid = 0U;
};

struct LiveProfileRequest {
  std::uint32_t capture_steps = 1U;
  std::filesystem::path output_json_path;
  std::chrono::milliseconds pickup_timeout{500};
  std::chrono::milliseconds completion_timeout{5000};
};

enum class LiveProfileResult : std::uint32_t {
  Completed,
  Busy,
  PickupTimedOut,
  CompletionTimedOut,
  ExportFailed,
  InvalidArgument,
};

// Single-Slot Lock-Free Out-of-Band Live Profiler (DeepInfer Architecture):
//   - Hot-path check (`is_active_or_armed()`) is a single relaxed atomic load (<1 ns when Idle).
//   - Atomic state machine: Idle(0) -> Armed(1) -> Active(2) -> Exporting(3) -> Idle(0).
//   - CAS timeout-vs-pickup cancellation guarantees ZERO zombie captures when a caller times out
//     racing with an inference step picking up the slot.
//   - Chrome/Perfetto JSON serialization runs on an offloaded background export thread so the
//     inference loop performs zero filesystem I/O.
class LiveProfileController {
public:
  enum class SlotState : std::uint32_t {
    Idle = 0U,
    Armed = 1U,
    Active = 2U,
    Exporting = 3U,
  };

  LiveProfileController();
  ~LiveProfileController();

  LiveProfileController(const LiveProfileController&) = delete;
  LiveProfileController& operator=(const LiveProfileController&) = delete;

  // Out-of-band control-plane entry point (e.g. HTTP/IPC handler):
  // Arms the single slot, waits for engine pickup (cancelling via CAS on timeout), and waits
  // for offloaded Chrome/Perfetto JSON export to finish.
  [[nodiscard]] LiveProfileResult request_capture(const LiveProfileRequest& req);

  // Hot-path inference loop hooks (lock-free when Idle!):
  [[nodiscard]] bool is_armed_or_active() const noexcept {
    const std::uint32_t st = state_.load(std::memory_order_relaxed);
    return st == static_cast<std::uint32_t>(SlotState::Armed) ||
           st == static_cast<std::uint32_t>(SlotState::Active);
  }

  // Returns true if profiling is active for this step.
  [[nodiscard]] bool on_step_begin(std::uint64_t step_id) noexcept;
  void record_span(std::string_view name, std::string_view category, std::uint64_t ts_us,
                   std::uint64_t dur_us, std::uint32_t pid = 0U, std::uint32_t tid = 0U);
  void on_step_end() noexcept;

  [[nodiscard]] SlotState state() const noexcept {
    return static_cast<SlotState>(state_.load(std::memory_order_acquire));
  }
  [[nodiscard]] std::uint64_t completed_captures() const noexcept {
    return completed_captures_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t cancelled_pickups() const noexcept {
    return cancelled_pickups_.load(std::memory_order_relaxed);
  }

private:
  void export_worker_loop();
  static bool write_chrome_trace_json(const std::filesystem::path& path,
                                      const std::vector<ProfileTraceSpan>& spans);

  std::atomic<std::uint32_t> state_{static_cast<std::uint32_t>(SlotState::Idle)};
  std::atomic<std::uint64_t> generation_{0U};
  std::atomic<std::uint64_t> completed_captures_{0U};
  std::atomic<std::uint64_t> cancelled_pickups_{0U};

  // Armed/Active slot configuration (written before Idle->Armed release, read after Armed->Active)
  std::uint32_t target_steps_ = 0U;
  std::uint32_t steps_captured_ = 0U;
  std::filesystem::path output_path_;
  std::vector<ProfileTraceSpan> active_spans_;

  // Offloaded JSON export queue (only touched on capture completion, NEVER on normal steps!)
  std::mutex export_mu_;
  std::condition_variable export_cv_;
  std::condition_variable done_cv_;
  bool stop_worker_ = false;
  bool export_pending_ = false;
  std::uint64_t export_gen_ = 0U;
  std::filesystem::path export_path_;
  std::vector<ProfileTraceSpan> export_spans_;
  std::uint64_t last_done_gen_ = 0U;
  bool last_export_ok_ = false;
  std::thread export_thread_;
};

} // namespace metaflux::runtime

#endif

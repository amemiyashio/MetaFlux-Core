#include "metaflux/runtime/live_profiler.hpp"

#include <cstdio>
#include <fstream>
#include <utility>

namespace metaflux::runtime {

namespace {

std::string escape_json(std::string_view in) {
  std::string out;
  out.reserve(in.size() + 8U);
  for (char c : in) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      out.push_back(c);
      break;
    }
  }
  return out;
}

} // namespace

LiveProfileController::LiveProfileController()
    : export_thread_(&LiveProfileController::export_worker_loop, this) {}

LiveProfileController::~LiveProfileController() {
  {
    std::scoped_lock lock(export_mu_);
    stop_worker_ = true;
  }
  export_cv_.notify_all();
  if (export_thread_.joinable()) {
    export_thread_.join();
  }
}

LiveProfileResult LiveProfileController::request_capture(const LiveProfileRequest& req) {
  if (req.capture_steps == 0U || req.output_json_path.empty()) {
    return LiveProfileResult::InvalidArgument;
  }

  // Acquire control-plane serialization for arming; hot path never locks this mutex.
  std::uint32_t expected = static_cast<std::uint32_t>(SlotState::Idle);
  if (!state_.compare_exchange_strong(expected, static_cast<std::uint32_t>(SlotState::Exporting),
                                      std::memory_order_acq_rel, std::memory_order_acquire)) {
    return LiveProfileResult::Busy;
  }

  // Populate slot metadata while holding exclusive transition state, then publish Armed.
  const std::uint64_t my_gen = generation_.fetch_add(1U, std::memory_order_relaxed) + 1U;
  target_steps_ = req.capture_steps;
  steps_captured_ = 0U;
  output_path_ = req.output_json_path;
  active_spans_.clear();
  active_spans_.reserve(static_cast<std::size_t>(req.capture_steps) * 16U);

  state_.store(static_cast<std::uint32_t>(SlotState::Armed), std::memory_order_release);

  // Wait for engine pickup up to pickup_timeout; if it expires, race safely with CAS Armed->Idle!
  const auto pickup_deadline = std::chrono::steady_clock::now() + req.pickup_timeout;
  while (state_.load(std::memory_order_acquire) == static_cast<std::uint32_t>(SlotState::Armed)) {
    if (std::chrono::steady_clock::now() >= pickup_deadline) {
      std::uint32_t armed = static_cast<std::uint32_t>(SlotState::Armed);
      if (state_.compare_exchange_strong(armed, static_cast<std::uint32_t>(SlotState::Idle),
                                         std::memory_order_acq_rel, std::memory_order_acquire)) {
        // Won cancellation race cleanly: zero zombie capture!
        cancelled_pickups_.fetch_add(1U, std::memory_order_relaxed);
        return LiveProfileResult::PickupTimedOut;
      }
      // Engine won the Armed -> Active CAS simultaneously; fall through and wait for completion!
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // Wait for offloaded background JSON export of `my_gen` to complete.
  std::unique_lock lock(export_mu_);
  const bool finished = done_cv_.wait_for(lock, req.completion_timeout,
                                          [&]() { return last_done_gen_ >= my_gen; });
  if (!finished) {
    return LiveProfileResult::CompletionTimedOut;
  }
  return last_export_ok_ ? LiveProfileResult::Completed : LiveProfileResult::ExportFailed;
}

bool LiveProfileController::on_step_begin(std::uint64_t step_id) noexcept {
  const std::uint32_t st = state_.load(std::memory_order_relaxed);
  if (st == static_cast<std::uint32_t>(SlotState::Idle) ||
      st == static_cast<std::uint32_t>(SlotState::Exporting)) {
    return false;
  }
  if (st == static_cast<std::uint32_t>(SlotState::Armed)) {
    std::uint32_t armed = static_cast<std::uint32_t>(SlotState::Armed);
    if (!state_.compare_exchange_strong(armed, static_cast<std::uint32_t>(SlotState::Active),
                                        std::memory_order_acq_rel, std::memory_order_acquire)) {
      return false; // Caller cancelled via timeout CAS just before pickup.
    }
  }
  (void)step_id;
  return state_.load(std::memory_order_acquire) == static_cast<std::uint32_t>(SlotState::Active);
}

void LiveProfileController::record_span(std::string_view name, std::string_view category,
                                        std::uint64_t ts_us, std::uint64_t dur_us,
                                        std::uint32_t pid, std::uint32_t tid) {
  if (state_.load(std::memory_order_relaxed) != static_cast<std::uint32_t>(SlotState::Active)) {
    return;
  }
  active_spans_.push_back(ProfileTraceSpan{
      .name = std::string(name),
      .category = std::string(category),
      .ts_us = ts_us,
      .dur_us = dur_us,
      .pid = pid,
      .tid = tid,
  });
}

void LiveProfileController::on_step_end() noexcept {
  if (state_.load(std::memory_order_relaxed) != static_cast<std::uint32_t>(SlotState::Active)) {
    return;
  }
  ++steps_captured_;
  if (steps_captured_ < target_steps_) {
    return;
  }

  // Hand off immutable trace buffer to background exporter and transition Active -> Exporting.
  state_.store(static_cast<std::uint32_t>(SlotState::Exporting), std::memory_order_release);
  {
    std::scoped_lock lock(export_mu_);
    export_gen_ = generation_.load(std::memory_order_relaxed);
    export_path_ = std::move(output_path_);
    export_spans_ = std::move(active_spans_);
    active_spans_.clear();
    export_pending_ = true;
  }
  export_cv_.notify_one();
}

void LiveProfileController::export_worker_loop() {
  for (;;) {
    std::uint64_t gen = 0U;
    std::filesystem::path path;
    std::vector<ProfileTraceSpan> spans;
    {
      std::unique_lock lock(export_mu_);
      export_cv_.wait(lock, [&]() { return stop_worker_ || export_pending_; });
      if (stop_worker_ && !export_pending_) {
        break;
      }
      gen = export_gen_;
      path = std::move(export_path_);
      spans = std::move(export_spans_);
      export_pending_ = false;
    }

    const bool ok = write_chrome_trace_json(path, spans);
    if (ok) {
      completed_captures_.fetch_add(1U, std::memory_order_relaxed);
    }

    {
      std::scoped_lock lock(export_mu_);
      last_done_gen_ = gen;
      last_export_ok_ = ok;
    }
    state_.store(static_cast<std::uint32_t>(SlotState::Idle), std::memory_order_release);
    done_cv_.notify_all();
  }
}

bool LiveProfileController::write_chrome_trace_json(const std::filesystem::path& path,
                                                    const std::vector<ProfileTraceSpan>& spans) {
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  const auto tmp_path = path.string() + ".tmp";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      return false;
    }
    out << "{\"traceEvents\":[";
    for (std::size_t i = 0U; i < spans.size(); ++i) {
      if (i > 0U) {
        out << ',';
      }
      const auto& s = spans[i];
      out << "{\"name\":\"" << escape_json(s.name) << "\",\"cat\":\"" << escape_json(s.category)
          << "\",\"ph\":\"X\",\"ts\":" << s.ts_us << ",\"dur\":" << s.dur_us << ",\"pid\":" << s.pid
          << ",\"tid\":" << s.tid << '}';
    }
    out << "]}\n";
    out.flush();
    if (!out.good()) {
      return false;
    }
  }
  std::filesystem::rename(tmp_path, path, ec);
  if (ec) {
    std::error_code ignored;
    std::filesystem::remove(tmp_path, ignored);
    return false;
  }
  return true;
}

} // namespace metaflux::runtime

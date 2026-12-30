#include "server_internal.hpp"

#include <sys/uio.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace metaflux::service::detail {

volatile std::sig_atomic_t shutdown_requested = 0;

[[nodiscard]] std::uint64_t monotonic_time_ns() noexcept {
  struct timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0) {
    return UINT64_C(0);
  }
  return static_cast<std::uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

[[nodiscard]] std::uint64_t monotonic_time_ns_coarse() noexcept {
  struct timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC_COARSE, &ts) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0) {
    return UINT64_C(0);
  }
  return static_cast<std::uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

void signal_handler(int signal_number) {
  if (signal_number == SIGINT || signal_number == SIGTERM) {
    shutdown_requested = 1;
  }
}

[[nodiscard]] bool is_peer_memory_descriptor(int fd, pid_t peer_pid) noexcept {
  std::array<char, 64> path{};
  struct stat descriptor_attributes{};
  struct stat path_attributes{};
  struct statfs filesystem_attributes{};
  const int length =
      std::snprintf(path.data(), path.size(), "/proc/%ld/mem", static_cast<long>(peer_pid));
  const int descriptor_flags = fcntl(fd, F_GETFL);
  return fd >= 0 && peer_pid > 0 && length > 0 && static_cast<std::size_t>(length) < path.size() &&
         descriptor_flags >= 0 && (descriptor_flags & O_ACCMODE) == O_RDWR &&
         fstat(fd, &descriptor_attributes) == 0 && stat(path.data(), &path_attributes) == 0 &&
         fstatfs(fd, &filesystem_attributes) == 0 &&
         filesystem_attributes.f_type == PROC_SUPER_MAGIC &&
         descriptor_attributes.st_dev == path_attributes.st_dev &&
         descriptor_attributes.st_ino == path_attributes.st_ino;
}

[[nodiscard]] mf_shared_status_v1 copy_peer_memory(int fd, std::uint64_t address,
                                                   std::uint8_t* bytes, std::uint64_t byte_count,
                                                   bool read_from_peer) noexcept {
  const auto maximum_offset = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  const auto maximum_transfer = static_cast<std::uint64_t>(std::numeric_limits<ssize_t>::max());
  std::uint64_t completed = 0U;
  if (fd < 0 || address == 0U || bytes == nullptr || byte_count == 0U || address > maximum_offset ||
      byte_count > maximum_offset - address) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  while (completed < byte_count) {
    const auto transfer_size =
        static_cast<std::size_t>(std::min(byte_count - completed, maximum_transfer));
    const auto offset = static_cast<off_t>(address + completed);
    ssize_t transferred = -1;
    do {
      transferred =
          read_from_peer
              ? pread(fd, bytes + static_cast<std::size_t>(completed), transfer_size, offset)
              : pwrite(fd, bytes + static_cast<std::size_t>(completed), transfer_size, offset);
    } while (transferred < 0 && errno == EINTR);
    if (transferred <= 0) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    completed += static_cast<std::uint64_t>(transferred);
  }
  return MF_SHARED_SUCCESS;
}

namespace {

[[nodiscard]] bool copy_peer_vm_range(pid_t peer_pid, std::uint64_t address, std::uint8_t* bytes,
                                      std::uint64_t byte_count, bool read_from_peer,
                                      std::uint64_t& out_completed, int& out_errno) noexcept {
  out_completed = 0U;
  out_errno = 0;
  while (out_completed < byte_count) {
    const std::size_t chunk = static_cast<std::size_t>(
        std::min<std::uint64_t>(byte_count - out_completed, UINT64_C(1) << 30U));
    iovec local_iov{};
    local_iov.iov_base = bytes + static_cast<std::size_t>(out_completed);
    local_iov.iov_len = chunk;
    iovec remote_iov{};
    remote_iov.iov_base =
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(address + out_completed));
    remote_iov.iov_len = chunk;
    ssize_t transferred = -1;
    do {
      transferred = read_from_peer
                        ? process_vm_readv(peer_pid, &local_iov, 1UL, &remote_iov, 1UL, 0UL)
                        : process_vm_writev(peer_pid, &local_iov, 1UL, &remote_iov, 1UL, 0UL);
    } while (transferred < 0 && errno == EINTR);
    if (transferred > 0) {
      out_completed += static_cast<std::uint64_t>(transferred);
      continue;
    }
    out_errno = (transferred < 0) ? errno : 0;
    return false;
  }
  return true;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
[[nodiscard]] bool cpu_supports_avx512bw() noexcept {
  static const bool supported =
      __builtin_cpu_supports("avx512f") != 0 && __builtin_cpu_supports("avx512bw") != 0;
  return supported;
}

[[nodiscard]] bool cpu_supports_avx2_nt() noexcept {
  static const bool supported = __builtin_cpu_supports("avx2") != 0;
  return supported;
}

__attribute__((target("avx512f,avx512bw"))) bool is_range_all_zero_avx512(
    const std::uint8_t* p, std::size_t bytes, std::atomic<bool>* abort_flag) noexcept {
  std::size_t i = 0U;
  std::size_t check_countdown = 256U; /* 64 KiB between abort polls */
  while (i + 256U <= bytes) {
    if (abort_flag != nullptr && --check_countdown == 0U) {
      check_countdown = 256U;
      if (abort_flag->load(std::memory_order_relaxed)) {
        return false;
      }
    }
    const __m512i v0 = _mm512_loadu_si512(p + i);
    const __m512i v1 = _mm512_loadu_si512(p + i + 64U);
    const __m512i v2 = _mm512_loadu_si512(p + i + 128U);
    const __m512i v3 = _mm512_loadu_si512(p + i + 192U);
    const __m512i o = _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3));
    if (_mm512_test_epi64_mask(o, o) != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 256U;
  }
  while (i + 64U <= bytes) {
    const __m512i v = _mm512_loadu_si512(p + i);
    if (_mm512_test_epi64_mask(v, v) != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 64U;
  }
  while (i + 8U <= bytes) {
    std::uint64_t w = 0U;
    std::memcpy(&w, p + i, 8U);
    if (w != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 8U;
  }
  while (i < bytes) {
    if (p[i] != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    ++i;
  }
  return true;
}

__attribute__((target("avx2"))) bool is_range_all_zero_avx2(
    const std::uint8_t* p, std::size_t bytes, std::atomic<bool>* abort_flag) noexcept {
  std::size_t i = 0U;
  std::size_t check_countdown = 512U; /* 64 KiB between abort polls */
  while (i + 128U <= bytes) {
    if (abort_flag != nullptr && --check_countdown == 0U) {
      check_countdown = 512U;
      if (abort_flag->load(std::memory_order_relaxed)) {
        return false;
      }
    }
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 32U));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 64U));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 96U));
    const __m256i o = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
    if (!_mm256_testz_si256(o, o)) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 128U;
  }
  while (i + 32U <= bytes) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    if (!_mm256_testz_si256(v, v)) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 32U;
  }
  while (i + 8U <= bytes) {
    std::uint64_t w = 0U;
    std::memcpy(&w, p + i, 8U);
    if (w != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 8U;
  }
  while (i < bytes) {
    if (p[i] != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    ++i;
  }
  return true;
}
#endif

[[nodiscard]] bool is_range_all_zero(const std::uint8_t* p, std::size_t bytes,
                                     std::atomic<bool>* abort_flag) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (cpu_supports_avx512bw()) {
    return is_range_all_zero_avx512(p, bytes, abort_flag);
  }
  if (cpu_supports_avx2_nt()) {
    return is_range_all_zero_avx2(p, bytes, abort_flag);
  }
#endif
  std::size_t i = 0U;
  std::size_t check_countdown = 2048U; /* 64 KiB between abort polls */
  while (i + 32U <= bytes) {
    if (abort_flag != nullptr && --check_countdown == 0U) {
      check_countdown = 2048U;
      if (abort_flag->load(std::memory_order_relaxed)) {
        return false;
      }
    }
    std::uint64_t w0 = 0U;
    std::uint64_t w1 = 0U;
    std::uint64_t w2 = 0U;
    std::uint64_t w3 = 0U;
    std::memcpy(&w0, p + i, 8U);
    std::memcpy(&w1, p + i + 8U, 8U);
    std::memcpy(&w2, p + i + 16U, 8U);
    std::memcpy(&w3, p + i + 24U, 8U);
    if ((w0 | w1 | w2 | w3) != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 32U;
  }
  while (i + 8U <= bytes) {
    std::uint64_t w = 0U;
    std::memcpy(&w, p + i, 8U);
    if (w != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    i += 8U;
  }
  while (i < bytes) {
    if (p[i] != 0U) {
      if (abort_flag != nullptr) {
        abort_flag->store(true, std::memory_order_relaxed);
      }
      return false;
    }
    ++i;
  }
  return true;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"))) void copy_avx512_nt(std::uint8_t* dst,
                                                       const std::uint8_t* src,
                                                       std::size_t bytes) noexcept {
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  const std::size_t head = (64U - (addr & static_cast<std::uintptr_t>(63U))) & 63U;
  if (head >= bytes) {
    std::memcpy(dst, src, bytes);
    return;
  }
  if (head > 0U) {
    std::memcpy(dst, src, head);
    dst += head;
    src += head;
    bytes -= head;
  }
  std::size_t i = 0U;
  for (; i + 256U <= bytes; i += 256U) {
    const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
    const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64U));
    const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128U));
    const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192U));
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64U), v1);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128U), v2);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192U), v3);
  }
  for (; i + 64U <= bytes; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
  }
  if (i < bytes) {
    std::memcpy(dst + i, src + i, bytes - i);
  }
  _mm_sfence();
}

__attribute__((target("avx2"))) void copy_avx2_nt(std::uint8_t* dst, const std::uint8_t* src,
                                                   std::size_t bytes) noexcept {
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  const std::size_t head = (32U - (addr & static_cast<std::uintptr_t>(31U))) & 31U;
  if (head >= bytes) {
    std::memcpy(dst, src, bytes);
    return;
  }
  if (head > 0U) {
    std::memcpy(dst, src, head);
    dst += head;
    src += head;
    bytes -= head;
  }
  std::size_t i = 0U;
  for (; i + 128U <= bytes; i += 128U) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32U));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64U));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96U));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32U), v1);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64U), v2);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96U), v3);
  }
  for (; i + 32U <= bytes; i += 32U) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
  }
  if (i < bytes) {
    std::memcpy(dst + i, src + i, bytes - i);
  }
  _mm_sfence();
}

void copy_nt_range(std::uint8_t* dst, const std::uint8_t* src, std::size_t bytes) noexcept {
  if (cpu_supports_avx512bw()) {
    copy_avx512_nt(dst, src, bytes);
    return;
  }
  if (cpu_supports_avx2_nt()) {
    copy_avx2_nt(dst, src, bytes);
    return;
  }
  std::memcpy(dst, src, bytes);
}

__attribute__((target("avx512f"))) void zero_avx512_nt(std::uint8_t* dst,
                                                       std::size_t bytes) noexcept {
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  const std::size_t head = (64U - (addr & static_cast<std::uintptr_t>(63U))) & 63U;
  if (head >= bytes) {
    std::memset(dst, 0, bytes);
    return;
  }
  if (head > 0U) {
    std::memset(dst, 0, head);
    dst += head;
    bytes -= head;
  }
  const __m512i z = _mm512_setzero_si512();
  std::size_t i = 0U;
  for (; i + 256U <= bytes; i += 256U) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), z);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64U), z);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128U), z);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192U), z);
  }
  for (; i + 64U <= bytes; i += 64U) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), z);
  }
  if (i < bytes) {
    std::memset(dst + i, 0, bytes - i);
  }
  _mm_sfence();
}

__attribute__((target("avx2"))) void zero_avx2_nt(std::uint8_t* dst, std::size_t bytes) noexcept {
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  const std::size_t head = (32U - (addr & static_cast<std::uintptr_t>(31U))) & 31U;
  if (head >= bytes) {
    std::memset(dst, 0, bytes);
    return;
  }
  if (head > 0U) {
    std::memset(dst, 0, head);
    dst += head;
    bytes -= head;
  }
  const __m256i z = _mm256_setzero_si256();
  std::size_t i = 0U;
  for (; i + 128U <= bytes; i += 128U) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32U), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64U), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96U), z);
  }
  for (; i + 32U <= bytes; i += 32U) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
  }
  if (i < bytes) {
    std::memset(dst + i, 0, bytes - i);
  }
  _mm_sfence();
}

void zero_nt_range(std::uint8_t* dst, std::size_t bytes) noexcept {
  if (cpu_supports_avx512bw()) {
    zero_avx512_nt(dst, bytes);
    return;
  }
  if (cpu_supports_avx2_nt()) {
    zero_avx2_nt(dst, bytes);
    return;
  }
  std::memset(dst, 0, bytes);
}
#endif

[[nodiscard]] mf_shared_status_v1 run_stripe_task(PeerCopyPool::StripeTask& task) noexcept {
  if (task.is_local_zero_check) {
    if (task.local_src == nullptr) {
      task.stripe_all_zero = false;
      return MF_SHARED_INVALID_ARGUMENT;
    }
    task.stripe_all_zero =
        is_range_all_zero(task.local_src, static_cast<std::size_t>(task.byte_count),
                          task.zero_check_abort);
    return MF_SHARED_SUCCESS;
  }
  if (task.is_local_zero) {
    if (task.bytes == nullptr) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (task.byte_count > 0U) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      if (task.use_nt_copy) {
        zero_nt_range(task.bytes, static_cast<std::size_t>(task.byte_count));
        return MF_SHARED_SUCCESS;
      }
#endif
      std::memset(task.bytes, 0, static_cast<std::size_t>(task.byte_count));
    }
    return MF_SHARED_SUCCESS;
  }
  if (task.is_local_copy) {
    if (task.bytes == nullptr || task.local_src == nullptr) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (task.byte_count > 0U) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      if (task.use_nt_copy) {
        copy_nt_range(task.bytes, task.local_src, static_cast<std::size_t>(task.byte_count));
        return MF_SHARED_SUCCESS;
      }
#endif
      std::memcpy(task.bytes, task.local_src, static_cast<std::size_t>(task.byte_count));
    }
    return MF_SHARED_SUCCESS;
  }
  if (task.use_process_vm) {
    std::uint64_t completed = 0U;
    int err = 0;
    if (copy_peer_vm_range(task.peer_pid, task.address, task.bytes, task.byte_count,
                           task.read_from_peer, completed, err)) {
      return MF_SHARED_SUCCESS;
    }
    if (err == EFAULT) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (task.fd >= 0) {
      return copy_peer_memory(task.fd, task.address + completed,
                              task.bytes + static_cast<std::size_t>(completed),
                              task.byte_count - completed, task.read_from_peer);
    }
    return MF_SHARED_INVALID_ARGUMENT;
  }
  return copy_peer_memory(task.fd, task.address, task.bytes, task.byte_count, task.read_from_peer);
}

} // namespace

bool PeerCopyPool::ensure_started() noexcept {
  if (started_) {
    return true;
  }
  stop_ = false;
  try {
    for (std::size_t w = 0U; w < kWorkerCount; ++w) {
      workers_[w] = std::thread([this, w]() { worker_loop(w); });
    }
    started_ = true;
    return true;
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_worker_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) {
        t.join();
      }
    }
    started_ = false;
    stop_ = false;
    return false;
  }
}

void PeerCopyPool::shutdown() noexcept {
  bool any_joinable = false;
  for (const auto& t : workers_) {
    if (t.joinable()) {
      any_joinable = true;
      break;
    }
  }
  if (any_joinable) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_worker_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) {
        t.join();
      }
    }
  }
  started_ = false;
  stop_ = false;
  current_tasks_ = nullptr;
  active_workers_ = 0U;
  remaining_workers_.store(0U, std::memory_order_release);
}

void PeerCopyPool::worker_loop(std::size_t worker_idx) noexcept {
  std::uint64_t seen_gen = 0U;
  for (;;) {
    StripeTask* task = nullptr;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_worker_.wait(lock, [&]() {
        return stop_ || (batch_gen_ != seen_gen && worker_idx < active_workers_);
      });
      if (stop_) {
        return;
      }
      seen_gen = batch_gen_;
      task = &current_tasks_[worker_idx + 1U];
    }
    task->status = run_stripe_task(*task);
    if (remaining_workers_.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
      std::lock_guard<std::mutex> lock(mu_);
      cv_done_.notify_one();
    }
  }
}

mf_shared_status_v1 PeerCopyPool::execute(std::span<StripeTask> tasks) noexcept {
  if (tasks.empty()) {
    return MF_SHARED_SUCCESS;
  }
  if (tasks.size() == 1U || tasks.size() > kTotalStripes || !ensure_started()) {
    for (StripeTask& task : tasks) {
      task.status = run_stripe_task(task);
      if (task.status != MF_SHARED_SUCCESS) {
        return task.status;
      }
    }
    return MF_SHARED_SUCCESS;
  }

  const std::size_t worker_tasks = tasks.size() - 1U;
  {
    std::lock_guard<std::mutex> lock(mu_);
    current_tasks_ = tasks.data();
    active_workers_ = worker_tasks;
    remaining_workers_.store(worker_tasks, std::memory_order_release);
    ++batch_gen_;
  }
  cv_worker_.notify_all();

  tasks[0].status = run_stripe_task(tasks[0]);

  if (remaining_workers_.load(std::memory_order_acquire) != 0U) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [&]() {
      return remaining_workers_.load(std::memory_order_acquire) == 0U;
    });
    current_tasks_ = nullptr;
    active_workers_ = 0U;
  }

  for (const StripeTask& task : tasks) {
    if (task.status != MF_SHARED_SUCCESS) {
      return task.status;
    }
  }
  return MF_SHARED_SUCCESS;
}

void PeerCopyPool::copy_local(void* dst, const void* src, std::size_t byte_count,
                              std::size_t max_stripes) noexcept {
  if (dst == nullptr || src == nullptr || byte_count == 0U) {
    return;
  }
  constexpr std::size_t kParallelLocalMinBytes = 2U * 1024U * 1024U;
  constexpr std::size_t kStripeAlign = 4096U;
  const std::size_t num_stripes = std::clamp<std::size_t>(max_stripes, std::size_t{1U}, kTotalStripes);
  auto* dst_u8 = static_cast<std::uint8_t*>(dst);
  const auto* src_u8 = static_cast<const std::uint8_t*>(src);
  constexpr std::size_t kNtCopyMinBytes = 16U * 1024U * 1024U;
  bool use_nt_copy = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (byte_count >= kNtCopyMinBytes && (cpu_supports_avx512bw() || cpu_supports_avx2_nt())) {
    const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst_u8);
    const auto src_addr = reinterpret_cast<std::uintptr_t>(src_u8);
    const bool disjoint = (dst_addr >= src_addr) ? ((dst_addr - src_addr) >= byte_count)
                                                 : ((src_addr - dst_addr) >= byte_count);
    use_nt_copy = disjoint;
  }
#endif
  if (num_stripes == 1U || byte_count < kParallelLocalMinBytes) {
    StripeTask single{
        .fd = -1,
        .peer_pid = 0,
        .address = 0U,
        .bytes = dst_u8,
        .local_src = src_u8,
        .byte_count = static_cast<std::uint64_t>(byte_count),
        .read_from_peer = false,
        .use_process_vm = false,
        .is_local_copy = true,
        .is_local_zero = false,
        .use_nt_copy = use_nt_copy,
        .status = MF_SHARED_SUCCESS,
    };
    (void)run_stripe_task(single);
    return;
  }
  const std::size_t raw_stripe = byte_count / num_stripes;
  const std::size_t aligned_stripe = (raw_stripe / kStripeAlign) * kStripeAlign;
  if (aligned_stripe == 0U) {
    std::memcpy(dst, src, byte_count);
    return;
  }
  std::array<StripeTask, kTotalStripes> tasks{};
  std::size_t off = 0U;
  for (std::size_t i = 0U; i < num_stripes; ++i) {
    const std::size_t len = (i + 1U == num_stripes) ? (byte_count - off) : aligned_stripe;
    tasks[i] = StripeTask{
        .fd = -1,
        .peer_pid = 0,
        .address = 0U,
        .bytes = dst_u8 + off,
        .local_src = src_u8 + off,
        .byte_count = static_cast<std::uint64_t>(len),
        .read_from_peer = false,
        .use_process_vm = false,
        .is_local_copy = true,
        .is_local_zero = false,
        .use_nt_copy = use_nt_copy,
        .status = MF_SHARED_SUCCESS,
    };
    off += len;
  }
  (void)execute(std::span<StripeTask>(tasks.data(), num_stripes));
}

void PeerCopyPool::zero_local(void* dst, std::size_t byte_count) noexcept {
  if (dst == nullptr || byte_count == 0U) {
    return;
  }
  constexpr std::size_t kNtZeroMinBytes = 2U * 1024U * 1024U;
  constexpr std::size_t kParallelZeroMinBytes = 8U * 1024U * 1024U;
  constexpr std::size_t kZeroStripes = 4U;
  constexpr std::size_t kStripeAlign = 4096U;
  auto* dst_u8 = static_cast<std::uint8_t*>(dst);
  if (byte_count < kNtZeroMinBytes) {
    std::memset(dst_u8, 0, byte_count);
    return;
  }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const bool use_nt = cpu_supports_avx512bw() || cpu_supports_avx2_nt();
#else
  const bool use_nt = false;
#endif
  if (byte_count < kParallelZeroMinBytes) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (use_nt) {
      zero_nt_range(dst_u8, byte_count);
      return;
    }
#endif
    std::memset(dst_u8, 0, byte_count);
    return;
  }
  const std::size_t stripes = use_nt ? kZeroStripes : kTotalStripes;
  const std::size_t raw_stripe = byte_count / stripes;
  const std::size_t aligned_stripe = (raw_stripe / kStripeAlign) * kStripeAlign;
  if (aligned_stripe == 0U) {
    std::memset(dst_u8, 0, byte_count);
    return;
  }
  std::array<StripeTask, kTotalStripes> tasks{};
  std::size_t off = 0U;
  for (std::size_t i = 0U; i < stripes; ++i) {
    const std::size_t len = (i + 1U == stripes) ? (byte_count - off) : aligned_stripe;
    tasks[i] = StripeTask{
        .fd = -1,
        .peer_pid = 0,
        .address = 0U,
        .bytes = dst_u8 + off,
        .local_src = nullptr,
        .byte_count = static_cast<std::uint64_t>(len),
        .read_from_peer = false,
        .use_process_vm = false,
        .is_local_copy = false,
        .is_local_zero = true,
        .use_nt_copy = use_nt,
        .status = MF_SHARED_SUCCESS,
    };
    off += len;
  }
  (void)execute(std::span<StripeTask>(tasks.data(), stripes));
}

bool PeerCopyPool::is_all_zero(const void* src, std::size_t byte_count) noexcept {
  if (src == nullptr || byte_count == 0U) {
    return false;
  }
  const auto* p = static_cast<const std::uint8_t*>(src);
  // <5 ns early-exit probe on head, midpoint, and tail 64-bit words for non-zero tensors.
  if (byte_count >= sizeof(std::uint64_t)) {
    std::uint64_t w = 0U;
    std::memcpy(&w, p, sizeof(w));
    if (w != 0U) {
      return false;
    }
    std::memcpy(&w, p + (byte_count - sizeof(w)), sizeof(w));
    if (w != 0U) {
      return false;
    }
    if (byte_count >= sizeof(std::uint64_t) * 3U) {
      std::memcpy(&w, p + (byte_count / 2U), sizeof(w));
      if (w != 0U) {
        return false;
      }
    }
  }
  // Single-thread AVX-512/AVX2 saturates DDR5-5600 (~52 GB/s vs 38 GB/s 8T scalar) with zero
  // PeerCopyPool wakeups and zero CPU contention against NvmeSpiller's 6 compressor threads.
  return is_range_all_zero(p, byte_count, nullptr);
}

[[nodiscard]] mf_shared_status_v1 copy_peer_memory_fast(
    int fd, pid_t peer_pid, std::uint64_t address, std::uint8_t* bytes, std::uint64_t byte_count,
    bool read_from_peer, std::atomic<int>& peer_vm_io_state, PeerCopyPool& copy_pool) noexcept {
  const auto maximum_offset = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  if (fd < 0 || address == 0U || bytes == nullptr || byte_count == 0U ||
      address > maximum_offset || byte_count > maximum_offset - address) {
    return MF_SHARED_INVALID_ARGUMENT;
  }

  constexpr std::uint64_t kProcessVmMinBytes = UINT64_C(64) * UINT64_C(1024);
  constexpr std::uint64_t kParallelStripeMinBytes = UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024);
  constexpr std::uint64_t kEightStripeMinBytes = UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024);
  constexpr std::uint64_t kPageBytes = UINT64_C(4096);
  constexpr std::size_t kPreadFallbackStripes = 4U;

  const std::uint64_t orig_byte_count = byte_count;
  int vm_state = peer_vm_io_state.load(std::memory_order_acquire);

  // Tier 1 probe: on first call >= 64 KiB, probe process_vm_readv/writev with a small
  // page-aligned prefix (or full transfer if < 2 MiB) to latch 1 (supported) or -1 (fallback).
  if (vm_state == 0 && byte_count >= kProcessVmMinBytes && peer_pid > 0) {
    std::uint64_t probe_bytes = byte_count;
    if (byte_count >= kParallelStripeMinBytes) {
      const std::uint64_t misalign = address & (kPageBytes - UINT64_C(1));
      probe_bytes = (misalign == 0U) ? kProcessVmMinBytes : (kProcessVmMinBytes - misalign);
    }
    std::uint64_t completed = 0U;
    int err = 0;
    if (copy_peer_vm_range(peer_pid, address, bytes, probe_bytes, read_from_peer, completed, err)) {
      peer_vm_io_state.store(1, std::memory_order_release);
      vm_state = 1;
      address += completed;
      bytes += static_cast<std::size_t>(completed);
      byte_count -= completed;
      if (byte_count == 0U) {
        return MF_SHARED_SUCCESS;
      }
    } else {
      if (err == EPERM || err == ENOSYS) {
        peer_vm_io_state.store(-1, std::memory_order_release);
        vm_state = -1;
      } else if (err == EFAULT) {
        return MF_SHARED_INVALID_ARGUMENT;
      } else {
        vm_state = -1;
      }
      if (completed > 0U) {
        address += completed;
        bytes += static_cast<std::size_t>(completed);
        byte_count -= completed;
        if (byte_count == 0U) {
          return MF_SHARED_SUCCESS;
        }
      }
    }
  }

  // Tier 1: Direct cross-process VM copy via process_vm_readv / process_vm_writev.
  // For >= 2 MiB, stripe across PeerCopyPool (8 stripes >= 8 MiB, 4 stripes 2-8 MiB).
  if (vm_state == 1 && peer_pid > 0) {
    if (orig_byte_count >= kParallelStripeMinBytes &&
        byte_count >= UINT64_C(1024) * UINT64_C(1024)) {
      const std::size_t stripe_count =
          (orig_byte_count >= kEightStripeMinBytes) ? PeerCopyPool::kTotalStripes
                                                    : std::size_t{4U};
      const std::uint64_t raw_stripe =
          byte_count / static_cast<std::uint64_t>(stripe_count);
      const std::uint64_t aligned_stripe = (raw_stripe / kPageBytes) * kPageBytes;
      const std::uint64_t misalignment = address & (kPageBytes - UINT64_C(1));
      const std::uint64_t first_stripe =
          (aligned_stripe > misalignment) ? (aligned_stripe - misalignment) : aligned_stripe;
      std::array<PeerCopyPool::StripeTask, PeerCopyPool::kTotalStripes> tasks{};
      std::uint64_t off = 0U;
      for (std::size_t i = 0U; i < stripe_count; ++i) {
        const std::uint64_t len = (i == 0U)
                                      ? first_stripe
                                      : ((i + 1U == stripe_count) ? (byte_count - off)
                                                                  : aligned_stripe);
        tasks[i] = PeerCopyPool::StripeTask{
            .fd = fd,
            .peer_pid = peer_pid,
            .address = address + off,
            .bytes = bytes + static_cast<std::size_t>(off),
            .local_src = nullptr,
            .byte_count = len,
            .read_from_peer = read_from_peer,
            .use_process_vm = true,
            .is_local_copy = false,
            .is_local_zero = false,
            .status = MF_SHARED_SUCCESS,
        };
        off += len;
      }
      return copy_pool.execute(std::span<PeerCopyPool::StripeTask>(tasks.data(), stripe_count));
    }
    if (byte_count >= kProcessVmMinBytes) {
      std::uint64_t completed = 0U;
      int err = 0;
      if (copy_peer_vm_range(peer_pid, address, bytes, byte_count, read_from_peer, completed,
                             err)) {
        return MF_SHARED_SUCCESS;
      }
      if (err == EPERM || err == ENOSYS) {
        peer_vm_io_state.store(-1, std::memory_order_release);
      } else if (err == EFAULT) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      if (completed > 0U) {
        address += completed;
        bytes += static_cast<std::size_t>(completed);
        byte_count -= completed;
        if (byte_count == 0U) {
          return MF_SHARED_SUCCESS;
        }
      }
    }
  }

  // Tier 2: 4-stripe page-aligned parallel pread / pwrite (>= 2 MiB) via PeerCopyPool
  // (capped at 4 stripes to avoid /proc/<pid>/mem mmap_lock contention).
  if (byte_count >= kParallelStripeMinBytes) {
    const std::uint64_t raw_stripe =
        byte_count / static_cast<std::uint64_t>(kPreadFallbackStripes);
    const std::uint64_t aligned_stripe = (raw_stripe / kPageBytes) * kPageBytes;
    const std::uint64_t misalignment = address & (kPageBytes - UINT64_C(1));
    const std::uint64_t first_stripe =
        (aligned_stripe > misalignment) ? (aligned_stripe - misalignment) : aligned_stripe;
    std::array<PeerCopyPool::StripeTask, kPreadFallbackStripes> tasks{};
    std::uint64_t off = 0U;
    for (std::size_t i = 0U; i < kPreadFallbackStripes; ++i) {
      const std::uint64_t len = (i == 0U)
                                    ? first_stripe
                                    : ((i + 1U == kPreadFallbackStripes)
                                           ? (byte_count - off)
                                           : aligned_stripe);
      tasks[i] = PeerCopyPool::StripeTask{
          .fd = fd,
          .peer_pid = 0,
          .address = address + off,
          .bytes = bytes + static_cast<std::size_t>(off),
          .local_src = nullptr,
          .byte_count = len,
          .read_from_peer = read_from_peer,
          .use_process_vm = false,
          .is_local_copy = false,
          .is_local_zero = false,
          .status = MF_SHARED_SUCCESS,
      };
      off += len;
    }
    return copy_pool.execute(tasks);
  }

  // Fallback (< 2 MiB): single-threaded pread / pwrite.
  return copy_peer_memory(fd, address, bytes, byte_count, read_from_peer);
}

[[nodiscard]] PacketStatus receive_packet(int socket_fd, std::uint32_t maximum_descriptors,
                                          ReceivedPacket& out_packet) noexcept {
  union {
    cmsghdr alignment;
    std::array<std::uint8_t, CMSG_SPACE(sizeof(int) * 3U)> bytes;
  } control{};
  iovec vector{};
  msghdr message{};
  ssize_t received = -1;
  std::array<int, 3> raw_descriptors{-1, -1, -1};
  std::uint32_t descriptor_count = 0;

  if (socket_fd < 0 || maximum_descriptors > raw_descriptors.size()) {
    return PacketStatus::kMalformed;
  }
  out_packet = ReceivedPacket{};
  for (;;) {
    control = {};
    message = {};
    vector.iov_base = out_packet.bytes.data();
    vector.iov_len = out_packet.bytes.size();
    message.msg_iov = &vector;
    message.msg_iovlen = 1;
    message.msg_control = control.bytes.data();
    message.msg_controllen = control.bytes.size();
    received = recvmsg(socket_fd, &message, MSG_CMSG_CLOEXEC);
    if (received < 0 && errno == EINTR && shutdown_requested == 0) {
      continue;
    }
    break;
  }
  if (received == 0) {
    return PacketStatus::kEof;
  }
  if (received < 0) {
    return PacketStatus::kSystemError;
  }

  for (cmsghdr* header = CMSG_FIRSTHDR(&message); header != nullptr;
       header = CMSG_NXTHDR(&message, header)) {
    if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
        header->cmsg_len < CMSG_LEN(0)) {
      for (std::uint32_t index = 0; index < descriptor_count; ++index) {
        (void)close(raw_descriptors[index]);
      }
      return PacketStatus::kMalformed;
    }
    const std::size_t payload_size = header->cmsg_len - CMSG_LEN(0);
    if (payload_size % sizeof(int) != 0U ||
        payload_size / sizeof(int) > raw_descriptors.size() - descriptor_count) {
      std::array<int, 3> incoming_descriptors{-1, -1, -1};
      const std::size_t incoming_count =
          std::min(payload_size / sizeof(int), incoming_descriptors.size());
      std::memcpy(incoming_descriptors.data(), CMSG_DATA(header), incoming_count * sizeof(int));
      for (std::size_t index = 0; index < incoming_count; ++index) {
        (void)close(incoming_descriptors[index]);
      }
      for (std::uint32_t index = 0; index < descriptor_count; ++index) {
        (void)close(raw_descriptors[index]);
      }
      return PacketStatus::kMalformed;
    }
    const auto incoming = static_cast<std::uint32_t>(payload_size / sizeof(int));
    std::memcpy(raw_descriptors.data() + descriptor_count, CMSG_DATA(header), payload_size);
    descriptor_count += incoming;
  }
  if ((message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0 ||
      received != static_cast<ssize_t>(out_packet.bytes.size()) ||
      descriptor_count > maximum_descriptors) {
    for (std::uint32_t index = 0; index < descriptor_count; ++index) {
      (void)close(raw_descriptors[index]);
    }
    return PacketStatus::kMalformed;
  }
  for (std::uint32_t index = 0; index < descriptor_count; ++index) {
    out_packet.descriptors[index].reset(raw_descriptors[index]);
  }
  out_packet.descriptor_count = descriptor_count;
  return PacketStatus::kOk;
}

[[nodiscard]] bool send_packet(int socket_fd, std::span<const std::uint8_t> bytes,
                               std::span<const int> descriptors) noexcept {
  union {
    cmsghdr alignment;
    std::array<std::uint8_t, CMSG_SPACE(sizeof(int) * 3U)> bytes;
  } control{};
  iovec vector{};
  msghdr message{};
  ssize_t sent = -1;
  if (socket_fd < 0 || bytes.empty() || descriptors.size() > 3U) {
    return false;
  }
  vector.iov_base = const_cast<std::uint8_t*>(bytes.data());
  vector.iov_len = bytes.size();
  message.msg_iov = &vector;
  message.msg_iovlen = 1;
  if (!descriptors.empty()) {
    auto* header = reinterpret_cast<cmsghdr*>(control.bytes.data());
    message.msg_control = control.bytes.data();
    message.msg_controllen = CMSG_SPACE(sizeof(int) * descriptors.size());
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int) * descriptors.size());
    std::memcpy(CMSG_DATA(header), descriptors.data(), sizeof(int) * descriptors.size());
  }
  do {
    sent = sendmsg(socket_fd, &message, MSG_NOSIGNAL);
  } while (sent < 0 && errno == EINTR && shutdown_requested == 0);
  return sent == static_cast<ssize_t>(bytes.size());
}

mf_shared_status_v1 PayloadMapping::map(UniqueFd fd, std::uint64_t expected_size,
                                        bool writable, bool immutable,
                                        PayloadMapping& out_mapping) noexcept {
  struct stat attributes{};
  if (!fd.valid() || expected_size == 0U || expected_size > kMaximumObjectSize ||
      expected_size > std::numeric_limits<std::size_t>::max() ||
      fstat(fd.get(), &attributes) != 0 || !S_ISREG(attributes.st_mode) ||
      attributes.st_size < 0 || static_cast<std::uint64_t>(attributes.st_size) != expected_size) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const int seals = fcntl(fd.get(), F_GET_SEALS);
  const int required_seals = F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
  if (seals < 0 || (seals & required_seals) != required_seals ||
      (immutable && (seals & F_SEAL_WRITE) == 0) || (writable && (seals & F_SEAL_WRITE) != 0)) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const int protection = writable ? PROT_READ | PROT_WRITE : PROT_READ;
  void* mapping =
      mmap(nullptr, static_cast<std::size_t>(expected_size), protection, MAP_SHARED, fd.get(), 0);
  if (mapping == MAP_FAILED) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  out_mapping.reset();
  out_mapping.fd_ = std::move(fd);
  out_mapping.mapping_ = mapping;
  out_mapping.size_ = expected_size;
  out_mapping.writable_ = writable;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 PayloadMapping::map_inline_immutable(UniqueFd fd, std::uint64_t expected_size,
                                                         PayloadMapping& out_mapping) noexcept {
  struct stat attributes{};
  if (!fd.valid() || expected_size == 0U || expected_size > kMaximumObjectSize ||
      expected_size > std::numeric_limits<std::size_t>::max() ||
      fstat(fd.get(), &attributes) != 0 || !S_ISREG(attributes.st_mode) ||
      attributes.st_size < 0 || static_cast<std::uint64_t>(attributes.st_size) != expected_size) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const int seals = fcntl(fd.get(), F_GET_SEALS);
  constexpr int kRequiredSeals = F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL | F_SEAL_WRITE;
  if (seals < 0 || (seals & kRequiredSeals) != kRequiredSeals) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  constexpr std::align_val_t kInlineAlignment{alignof(mf_argument_block_header_v1)};
  const std::size_t total = static_cast<std::size_t>(expected_size);
  auto* buffer = static_cast<std::uint8_t*>(::operator new(total, kInlineAlignment, std::nothrow));
  if (buffer == nullptr) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  std::size_t offset = 0U;
  while (offset < total) {
    const ssize_t read_count =
        pread(fd.get(), buffer + offset, total - offset, static_cast<off_t>(offset));
    if (read_count < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::operator delete(buffer, total, kInlineAlignment);
      return MF_SHARED_SYSTEM_ERROR;
    }
    if (read_count == 0) {
      ::operator delete(buffer, total, kInlineAlignment);
      return MF_SHARED_INVALID_ARGUMENT;
    }
    offset += static_cast<std::size_t>(read_count);
  }
  out_mapping.reset();
  out_mapping.mapping_ = buffer;
  out_mapping.size_ = expected_size;
  out_mapping.writable_ = false;
  out_mapping.is_inline_ = true;
  return MF_SHARED_SUCCESS;
}

void PayloadMapping::reset() noexcept {
  if (mapping_ != nullptr && size_ <= std::numeric_limits<std::size_t>::max()) {
    if (is_inline_) {
      constexpr std::align_val_t kInlineAlignment{alignof(mf_argument_block_header_v1)};
      ::operator delete(mapping_, static_cast<std::size_t>(size_), kInlineAlignment);
    } else {
      (void)munmap(mapping_, static_cast<std::size_t>(size_));
    }
  }
  mapping_ = nullptr;
  size_ = 0;
  writable_ = false;
  is_inline_ = false;
  fd_.reset();
}

[[nodiscard]] std::optional<std::uint64_t> process_start_time(std::uint32_t pid) noexcept {
  std::array<char, 4096> bytes{};
  std::array<char, 64> path{};
  const int length = std::snprintf(path.data(), path.size(), "/proc/%u/stat", pid);
  if (length <= 0 || static_cast<std::size_t>(length) >= path.size()) {
    return std::nullopt;
  }
  UniqueFd fd(open(path.data(), O_RDONLY | O_CLOEXEC));
  if (!fd.valid()) {
    return std::nullopt;
  }
  ssize_t count = -1;
  do {
    count = read(fd.get(), bytes.data(), bytes.size() - 1U);
  } while (count < 0 && errno == EINTR);
  if (count <= 0) {
    return std::nullopt;
  }
  const std::string_view text(bytes.data(), static_cast<std::size_t>(count));
  const std::size_t close = text.rfind(')');
  if (close == std::string_view::npos || close + 2U >= text.size()) {
    return std::nullopt;
  }
  std::size_t cursor = close + 2U;
  for (std::uint32_t field = 3U; field <= 22U; ++field) {
    const std::size_t end = text.find(' ', cursor);
    const std::size_t token_end = end == std::string_view::npos ? text.size() : end;
    if (token_end <= cursor) {
      return std::nullopt;
    }
    if (field == 22U) {
      std::uint64_t value = 0;
      const char* begin = text.data() + cursor;
      const char* finish = text.data() + token_end;
      const auto [position, error] = std::from_chars(begin, finish, value);
      if (error != std::errc{} || position != finish || value == 0U) {
        return std::nullopt;
      }
      return value;
    }
    if (end == std::string_view::npos) {
      return std::nullopt;
    }
    cursor = end + 1U;
  }
  return std::nullopt;
}

[[nodiscard]] bool process_name(std::uint32_t pid,
                                std::array<std::uint8_t, MF_CLIENT_PROCESS_NAME_SIZE_V1>& out_name,
                                std::uint32_t& out_length) noexcept {
  std::array<char, 4096> target{};
  std::array<char, 64> path{};
  int length = std::snprintf(path.data(), path.size(), "/proc/%u/exe", pid);
  if (length <= 0 || static_cast<std::size_t>(length) >= path.size()) {
    return false;
  }
  ssize_t target_length = readlink(path.data(), target.data(), target.size() - 1U);
  std::string_view name;
  if (target_length > 0) {
    const std::string_view full(target.data(), static_cast<std::size_t>(target_length));
    const std::size_t slash = full.rfind('/');
    name = slash == std::string_view::npos ? full : full.substr(slash + 1U);
  } else {
    length = std::snprintf(path.data(), path.size(), "/proc/%u/comm", pid);
    if (length <= 0 || static_cast<std::size_t>(length) >= path.size()) {
      return false;
    }
    UniqueFd fd(open(path.data(), O_RDONLY | O_CLOEXEC));
    if (!fd.valid()) {
      return false;
    }
    do {
      target_length = read(fd.get(), target.data(), target.size() - 1U);
    } while (target_length < 0 && errno == EINTR);
    if (target_length <= 0) {
      return false;
    }
    name = std::string_view(target.data(), static_cast<std::size_t>(target_length));
    while (!name.empty() && (name.back() == '\n' || name.back() == '\r')) {
      name.remove_suffix(1U);
    }
  }
  if (name.empty()) {
    return false;
  }
  const std::size_t copied =
      std::min(name.size(), static_cast<std::size_t>(MF_CLIENT_PROCESS_NAME_SIZE_V1 - 1U));
  std::fill(out_name.begin(), out_name.end(), UINT8_C(0));
  std::memcpy(out_name.data(), name.data(), copied);
  out_length = static_cast<std::uint32_t>(copied);
  return true;
}

} // namespace metaflux::service::detail

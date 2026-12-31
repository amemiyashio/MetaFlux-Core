#ifndef METAFLUX_SERVICE_SERVER_INTERNAL_HPP
#define METAFLUX_SERVICE_SERVER_INTERNAL_HPP

#include "daemon_limits.h"
#include "execution.hpp"
#include "server.hpp"
#include "server_nvme.hpp"

#include "metaflux/backend/cpu.h"
#include "metaflux/backend/slot_table.hpp"
#include "metaflux/client/fastpath.h"
#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/core.hpp"
#include "metaflux/runtime/lifecycle_dispatch.hpp"
#include "metaflux/runtime/session.hpp"
#include "metaflux/transport/cdev_worker.hpp"
#include "metaflux/uapi/transport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <linux/magic.h>
#include <linux/memfd.h>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <poll.h>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/vfs.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef METAFLUX_DAEMON_CDEV_BACKEND
#define METAFLUX_DAEMON_CDEV_BACKEND 0
#endif

#ifndef METAFLUX_DAEMON_VULKAN_EXECUTION
#define METAFLUX_DAEMON_VULKAN_EXECUTION 0
#endif

#if METAFLUX_DAEMON_VULKAN_EXECUTION
#include "metaflux/backend/vulkan_worker.hpp"
#endif

namespace metaflux::service {
class SharedVulkanRuntime;
} // namespace metaflux::service

namespace metaflux::service::detail {

inline constexpr std::uint32_t kRingCapacity = 256U;
inline constexpr std::uint64_t kIdentityRecordId = 1U;
inline constexpr std::uint64_t kDeviceGeneration = 1U;
inline constexpr std::uint64_t kObjectGeneration = 1U;
inline constexpr std::uint64_t kFirstObjectId = 1024U;
inline constexpr std::uint64_t kMemoryCapacity = MF_DAEMON_MEMORY_CAPACITY_BYTES;
inline constexpr std::uint64_t kMaximumObjectSize = MF_DAEMON_MAXIMUM_OBJECT_SIZE_BYTES;
inline constexpr std::uint64_t kMaximumMappedBytes = MF_DAEMON_MAXIMUM_MAPPED_BYTES;
inline constexpr std::uint64_t kUtilizationWindowNs = 100U * 1000U * 1000U;
inline constexpr std::size_t kMaximumObjects = MF_DAEMON_MAXIMUM_OBJECTS;
inline constexpr std::size_t kMaximumSessions = 64U;
inline constexpr std::size_t kMaximumUidSessions = 16U;
inline constexpr std::uint64_t kMaximumGlobalMappedBytes = MF_DAEMON_MAXIMUM_GLOBAL_MAPPED_BYTES;
inline constexpr std::size_t kMaximumGlobalMappedObjects = MF_DAEMON_MAXIMUM_GLOBAL_MAPPED_OBJECTS;
inline constexpr int kSessionPollMilliseconds = 2;
inline constexpr int kAcceptPollMilliseconds = 25;
inline constexpr std::uint64_t kHandshakeTimeoutNs = 1000U * 1000U * 1000U;
inline constexpr std::uint64_t kPrunedSessionDrainTimeoutNs = 100U * 1000U * 1000U;
inline constexpr std::uint64_t kRuntimeCapabilities =
    MF_CLIENT_CAP_SHARED_DEVICE_V1 | MF_CLIENT_CAP_MEMFD_RING_V1 | MF_CLIENT_CAP_FUTEX_DOORBELL_V1 |
    MF_CLIENT_CAP_TIMELINE_V1 | MF_CLIENT_CAP_TELEMETRY_V1 | MF_CLIENT_CAP_PROCESS_SNAPSHOT_V1 |
    MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1 | MF_CLIENT_CAP_COPY_REGION_V1 |
    MF_CLIENT_CAP_POLICY_SETTERS_V1 | MF_CLIENT_CAP_DIRECT_HOST_COPY_V1 |
    MF_CLIENT_CAP_KERNEL_REQUEST_V1
#if METAFLUX_DAEMON_CDEV_BACKEND
    | MF_CLIENT_CAP_CDEV_BINDING_V1
#endif
    ;

extern volatile std::sig_atomic_t shutdown_requested;

#if METAFLUX_DAEMON_CDEV_BACKEND
[[nodiscard]] inline mf_shared_status_v1 cdev_backend_status(mf_backend_status_v1 status) noexcept {
  switch (status) {
  case MF_BACKEND_SUCCESS:
    return MF_SHARED_SUCCESS;
  case MF_BACKEND_INVALID_ARGUMENT:
    return MF_SHARED_INVALID_ARGUMENT;
  case MF_BACKEND_UNSUPPORTED:
    return MF_SHARED_NOT_SUPPORTED;
  case MF_BACKEND_OUT_OF_MEMORY:
    return MF_SHARED_RESOURCE_EXHAUSTED;
  case MF_BACKEND_DEVICE_LOST:
    return MF_SHARED_DEVICE_LOST;
  case MF_BACKEND_TIMEOUT:
    return MF_SHARED_TIMEOUT;
  case MF_BACKEND_BUSY:
    return MF_SHARED_WOULD_BLOCK;
  default:
    return MF_SHARED_SYSTEM_ERROR;
  }
}

[[nodiscard]] inline mf_shared_status_v1
cdev_retain_reference(const metaflux::transport::cdev::CdevBackendMemoryReference& reference) noexcept {
  if (reference.handle == 0U || reference.retain == nullptr || reference.release == nullptr) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  return reference.retain(reference.context, reference.handle);
}

inline void cdev_release_reference(
    const metaflux::transport::cdev::CdevBackendMemoryReference& reference) noexcept {
  if (reference.handle != 0U && reference.release != nullptr) {
    reference.release(reference.context, reference.handle);
  }
}
#endif

[[nodiscard]] std::uint64_t monotonic_time_ns() noexcept;
[[nodiscard]] std::uint64_t monotonic_time_ns_coarse() noexcept;
void signal_handler(int signal_number);

class UniqueFd final {
public:
  UniqueFd() = default;
  explicit UniqueFd(int fd) noexcept : fd_(fd) {}
  ~UniqueFd() { reset(); }

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;

  UniqueFd(UniqueFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  UniqueFd& operator=(UniqueFd&& other) noexcept {
    if (this != &other) {
      reset(std::exchange(other.fd_, -1));
    }
    return *this;
  }

  [[nodiscard]] int get() const noexcept { return fd_; }
  [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
  [[nodiscard]] int release() noexcept { return std::exchange(fd_, -1); }

  void reset(int replacement = -1) noexcept {
    if (fd_ >= 0) {
      (void)close(fd_);
    }
    fd_ = replacement;
  }

private:
  int fd_ = -1;
};

[[nodiscard]] bool is_peer_memory_descriptor(int fd, pid_t peer_pid) noexcept;
[[nodiscard]] mf_shared_status_v1 copy_peer_memory(int fd, std::uint64_t address,
                                                   std::uint8_t* bytes, std::uint64_t byte_count,
                                                   bool read_from_peer) noexcept;

class PeerCopyPool final {
public:
  static constexpr std::size_t kWorkerCount = 7U;
  static constexpr std::size_t kTotalStripes = kWorkerCount + 1U;

  struct StripeTask final {
    int fd = -1;
    pid_t peer_pid = 0;
    std::uint64_t address = 0U;
    std::uint8_t* bytes = nullptr;
    const std::uint8_t* local_src = nullptr;
    std::uint64_t byte_count = 0U;
    bool read_from_peer = false;
    bool use_process_vm = false;
    bool is_local_copy = false;
    bool is_local_zero = false;
    bool is_local_zero_check = false;
    bool stripe_all_zero = true;
    bool use_nt_copy = false;
    std::atomic<bool>* zero_check_abort = nullptr;
    mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  };

  PeerCopyPool() = default;
  ~PeerCopyPool() { shutdown(); }
  PeerCopyPool(const PeerCopyPool&) = delete;
  PeerCopyPool& operator=(const PeerCopyPool&) = delete;

  [[nodiscard]] mf_shared_status_v1 execute(std::span<StripeTask> tasks) noexcept;
  void copy_local(void* dst, const void* src, std::size_t byte_count,
                  std::size_t max_stripes = kTotalStripes) noexcept;
  void zero_local(void* dst, std::size_t byte_count) noexcept;
  [[nodiscard]] bool is_all_zero(const void* src, std::size_t byte_count) noexcept;
  void shutdown() noexcept;

private:
  [[nodiscard]] bool ensure_started() noexcept;
  void worker_loop(std::size_t worker_idx) noexcept;

  std::mutex mu_;
  std::condition_variable cv_worker_;
  std::condition_variable cv_done_;
  bool started_ = false;
  bool stop_ = false;
  std::uint64_t batch_gen_ = 0U;
  std::size_t active_workers_ = 0U;
  std::atomic<std::size_t> remaining_workers_{0U};
  StripeTask* current_tasks_ = nullptr;
  std::array<std::thread, kWorkerCount> workers_{};
};

[[nodiscard]] mf_shared_status_v1 copy_peer_memory_fast(
    int fd, pid_t peer_pid, std::uint64_t address, std::uint8_t* bytes, std::uint64_t byte_count,
    bool read_from_peer, std::atomic<int>& peer_vm_io_state, PeerCopyPool& copy_pool) noexcept;

enum class PacketStatus { kOk, kEof, kSystemError, kMalformed };

struct ReceivedPacket final {
  std::array<std::uint8_t, MF_CLIENT_PROTOCOL_WIRE_SIZE_V1> bytes{};
  std::array<UniqueFd, 3> descriptors{};
  std::uint32_t descriptor_count = 0;
};

[[nodiscard]] PacketStatus receive_packet(int socket_fd, std::uint32_t maximum_descriptors,
                                          ReceivedPacket& out_packet) noexcept;
[[nodiscard]] bool send_packet(int socket_fd, std::span<const std::uint8_t> bytes,
                               std::span<const int> descriptors) noexcept;

class PayloadMapping final {
public:
  PayloadMapping() = default;
  ~PayloadMapping() { reset(); }
  PayloadMapping(const PayloadMapping&) = delete;
  PayloadMapping& operator=(const PayloadMapping&) = delete;

  PayloadMapping(PayloadMapping&& other) noexcept
      : fd_(std::move(other.fd_)), mapping_(std::exchange(other.mapping_, nullptr)),
        size_(std::exchange(other.size_, 0U)), writable_(other.writable_),
        is_inline_(std::exchange(other.is_inline_, false)) {}

  PayloadMapping& operator=(PayloadMapping&& other) noexcept {
    if (this != &other) {
      reset();
      fd_ = std::move(other.fd_);
      mapping_ = std::exchange(other.mapping_, nullptr);
      size_ = std::exchange(other.size_, 0U);
      writable_ = other.writable_;
      is_inline_ = std::exchange(other.is_inline_, false);
    }
    return *this;
  }

  [[nodiscard]] static mf_shared_status_v1 map(UniqueFd fd, std::uint64_t expected_size,
                                               bool writable, bool immutable,
                                               PayloadMapping& out_mapping) noexcept;
  [[nodiscard]] static mf_shared_status_v1
  map_inline_immutable(UniqueFd fd, std::uint64_t expected_size,
                       PayloadMapping& out_mapping) noexcept;

  [[nodiscard]] int fd() const noexcept { return fd_.get(); }
  [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
  [[nodiscard]] const std::uint8_t* data() const noexcept {
    return static_cast<const std::uint8_t*>(mapping_);
  }
  [[nodiscard]] std::uint8_t* mutable_data() noexcept {
    return writable_ ? static_cast<std::uint8_t*>(mapping_) : nullptr;
  }

  void reset() noexcept;

private:
  UniqueFd fd_;
  void* mapping_ = nullptr;
  std::uint64_t size_ = 0;
  bool writable_ = false;
  bool is_inline_ = false;
};

struct ProcessSnapshotPayload final {
  UniqueFd fd;
  std::uint64_t revision = 0;
  std::uint64_t size = 0;
};

struct ProcessAdmission final {
  std::atomic_bool admitted{true};
  std::atomic<std::uint64_t> tombstone_deadline_ns{0U};
  std::stop_source cancellation;

  [[nodiscard]] bool tombstone() noexcept {
    const std::uint64_t now = monotonic_time_ns_coarse();
    const std::uint64_t deadline =
        now > std::numeric_limits<std::uint64_t>::max() - kPrunedSessionDrainTimeoutNs
            ? std::numeric_limits<std::uint64_t>::max()
            : now + kPrunedSessionDrainTimeoutNs;
    std::uint64_t expected = 0U;
    if (!tombstone_deadline_ns.compare_exchange_strong(expected, deadline,
                                                       std::memory_order_acq_rel)) {
      return false;
    }
    admitted.store(false, std::memory_order_release);
    (void)cancellation.request_stop();
    return true;
  }
};

struct ProcessSessionRecord final {
  std::uint64_t session_id = 0;
  std::uint32_t pid = 0;
  std::uint64_t start_time_ticks = 0;
  std::uint64_t used_memory_bytes = 0;
  std::uint32_t live_contexts = 0;
  std::shared_ptr<ProcessAdmission> admission;
  std::uint32_t name_length = 0;
  std::array<std::uint8_t, MF_CLIENT_PROCESS_NAME_SIZE_V1> name{};
};

[[nodiscard]] std::optional<std::uint64_t> process_start_time(std::uint32_t pid) noexcept;
[[nodiscard]] bool process_name(std::uint32_t pid,
                                std::array<std::uint8_t, MF_CLIENT_PROCESS_NAME_SIZE_V1>& out_name,
                                std::uint32_t& out_length) noexcept;

class RegistryAuthority final {
public:
  ~RegistryAuthority();

  [[nodiscard]] mf_shared_status_v1 initialize(
      mf_registry_view_id_v1 view_id,
      std::uint64_t memory_capacity = kMemoryCapacity) noexcept;
  [[nodiscard]] std::uint64_t memory_capacity() const noexcept { return memory_capacity_; }
  [[nodiscard]] mf_shared_status_v1 adjust_memory(std::uint64_t byte_count, bool allocate) noexcept;
  [[nodiscard]] mf_shared_status_v1 record_work(std::uint64_t start_ns, std::uint64_t end_ns,
                                                bool memory_active) noexcept;
  [[nodiscard]] mf_shared_status_v1 record_work_batch(std::uint64_t count,
                                                      std::uint64_t min_start_ns,
                                                      std::uint64_t end_ns,
                                                      std::uint64_t mem_min_start_ns,
                                                      bool any_memory_active) noexcept;
  [[nodiscard]] mf_shared_status_v1 refresh_telemetry() noexcept;
  [[nodiscard]] mf_shared_status_v1 update_policy(std::uint64_t identity_record_id,
                                                  std::uint64_t policy_mask,
                                                  std::uint64_t policy_value,
                                                  std::uint64_t& out_lifecycle_sequence) noexcept;
  [[nodiscard]] int borrow_fd() const noexcept { return fd_.get(); }
  [[nodiscard]] mf_registry_view_id_v1 view_id() const noexcept { return view_id_; }
  [[nodiscard]] std::uint64_t device_generation() const noexcept;
#if METAFLUX_DAEMON_CDEV_BACKEND
  [[nodiscard]] bool attach_cdev_worker(
      metaflux::transport::cdev::CdevWorker& worker) noexcept;
  [[nodiscard]] bool detach_cdev_worker(
      metaflux::transport::cdev::CdevWorker& worker) noexcept;
  [[nodiscard]] mf_shared_status_v1 report_cdev_loss() noexcept;
#endif

private:
  struct WorkInterval final {
    std::uint64_t start_ns;
    std::uint64_t end_ns;
  };
  struct IntervalWindow final {
    std::deque<WorkInterval> intervals;
    std::uint64_t total_ns = 0U;
  };

  static void insert_interval_locked(IntervalWindow& window, WorkInterval interval);
  static std::uint64_t window_active_time_locked(IntervalWindow& window,
                                                 std::uint64_t window_start,
                                                 std::uint64_t now_ns) noexcept;
  [[nodiscard]] mf_shared_status_v1 publish_locked(std::uint64_t now_ns) noexcept;

  mutable std::mutex mutex_;
  UniqueFd fd_;
  void* mapping_ = nullptr;
  std::uint64_t mapping_size_ = 0;
  mf_registry_view_id_v1 view_id_{};
  runtime::RegistryView view_;
  std::uint64_t memory_capacity_ = kMemoryCapacity;
  std::uint64_t memory_used_ = 0;
  std::uint64_t committed_work_items_ = 0;
  std::uint64_t completed_work_items_ = 0;
  std::uint64_t lifecycle_sequence_ = 1U;
  std::optional<runtime::lifecycle::Coordinator> lifecycle_;
  std::optional<runtime::lifecycle::ProducerIngress> lifecycle_ingress_;
  IntervalWindow compute_intervals_;
  IntervalWindow memory_intervals_;
  bool initialized_ = false;
};

class ResourceAuthority final {
public:
  [[nodiscard]] mf_shared_status_v1 reserve_session(std::uint32_t uid) noexcept;
  void release_session(std::uint32_t uid) noexcept;
  [[nodiscard]] mf_shared_status_v1 reserve_mapping(std::uint32_t uid,
                                                    std::uint64_t byte_count) noexcept;
  void release_mapping(std::uint32_t uid, std::uint64_t byte_count) noexcept;

private:
  struct UidUsage final {
    std::uint32_t uid = 0;
    std::size_t sessions = 0;
    std::uint64_t mapped_bytes = 0;
    std::size_t mapped_objects = 0;
  };

  void erase_empty_locked() {
    std::erase_if(by_uid_, [](const UidUsage& usage) {
      return usage.sessions == 0U && usage.mapped_bytes == 0U && usage.mapped_objects == 0U;
    });
  }

  std::mutex mutex_;
  std::vector<UidUsage> by_uid_;
  std::size_t global_sessions_ = 0;
  std::uint64_t global_mapped_bytes_ = 0;
  std::size_t global_mapped_objects_ = 0;
};

class SessionLease final {
public:
  SessionLease() = default;
  ~SessionLease() { reset(); }

  SessionLease(const SessionLease&) = delete;
  SessionLease& operator=(const SessionLease&) = delete;

  SessionLease(SessionLease&& other) noexcept
      : authority_(std::move(other.authority_)), uid_(std::exchange(other.uid_, 0U)) {}
  SessionLease& operator=(SessionLease&& other) noexcept {
    if (this != &other) {
      reset();
      authority_ = std::move(other.authority_);
      uid_ = std::exchange(other.uid_, 0U);
    }
    return *this;
  }

  [[nodiscard]] static std::optional<SessionLease>
  acquire(std::shared_ptr<ResourceAuthority> authority, std::uint32_t uid) noexcept {
    if (authority == nullptr || authority->reserve_session(uid) != MF_SHARED_SUCCESS) {
      return std::nullopt;
    }
    return SessionLease(std::move(authority), uid);
  }

  [[nodiscard]] bool valid_for(std::uint32_t uid) const noexcept {
    return authority_ != nullptr && uid_ == uid;
  }

private:
  SessionLease(std::shared_ptr<ResourceAuthority> authority, std::uint32_t uid) noexcept
      : authority_(std::move(authority)), uid_(uid) {}

  void reset() noexcept {
    if (authority_ != nullptr) {
      authority_->release_session(uid_);
      authority_.reset();
      uid_ = 0U;
    }
  }

  std::shared_ptr<ResourceAuthority> authority_;
  std::uint32_t uid_ = 0;
};

class ProcessAuthority final {
public:
  explicit ProcessAuthority(std::shared_ptr<RegistryAuthority> registry_authority) noexcept
      : registry_authority_(std::move(registry_authority)) {}

  [[nodiscard]] mf_shared_status_v1
  register_session(std::uint32_t pid, bool live_context_accounting, std::uint64_t& out_session_id,
                   std::shared_ptr<ProcessAdmission>& out_admission) noexcept;
  void unregister_session(std::uint64_t session_id) noexcept;
  [[nodiscard]] mf_shared_status_v1 allocate(std::uint64_t session_id,
                                             std::uint64_t byte_count) noexcept;
  [[nodiscard]] mf_shared_status_v1 release(std::uint64_t session_id,
                                            std::uint64_t byte_count) noexcept;
  [[nodiscard]] mf_shared_status_v1 context_acquire(std::uint64_t session_id) noexcept;
  [[nodiscard]] mf_shared_status_v1 context_release(std::uint64_t session_id) noexcept;
  [[nodiscard]] mf_shared_status_v1 snapshot(ProcessSnapshotPayload& out_payload) noexcept;

private:
  void advance_revision_locked() noexcept {
    if (revision_ != std::numeric_limits<std::uint64_t>::max()) {
      ++revision_;
    }
  }
  void prune_dead_locked() noexcept;

  std::mutex mutex_;
  std::shared_ptr<RegistryAuthority> registry_authority_;
  std::vector<ProcessSessionRecord> sessions_;
  std::uint64_t revision_ = 1U;
  std::uint64_t next_session_id_ = 1U;
};

enum class ObjectKind : std::uint32_t {
  kDeviceMemory = MF_OBJECT_TYPE_DEVICE_MEMORY,
  kHostMemory = MF_OBJECT_TYPE_HOST_MEMORY,
  kArtifact = MF_OBJECT_TYPE_ARTIFACT,
  kArgumentBlock = MF_OBJECT_TYPE_ARGUMENT_BLOCK,
  kModule = MF_OBJECT_TYPE_MODULE,
};

struct ArtifactSourceRange final {
  std::uint64_t offset = 0U;
  std::uint64_t size = 0U;
};

enum class MemoryTier : std::uint8_t {
  kNone = 0U,
  kL1Gpu = 1U,
  kL2ZeroCopy = 2U,
  kL3Nvme = 3U,
};

class AnonymousHostSlab final {
public:
  AnonymousHostSlab() = default;
  ~AnonymousHostSlab() { reset(); }
  AnonymousHostSlab(const AnonymousHostSlab&) = delete;
  AnonymousHostSlab& operator=(const AnonymousHostSlab&) = delete;

  AnonymousHostSlab(AnonymousHostSlab&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        mapped_size_(std::exchange(other.mapped_size_, 0U)),
        huge_aligned_(std::exchange(other.huge_aligned_, false)) {}

  AnonymousHostSlab& operator=(AnonymousHostSlab&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      mapped_size_ = std::exchange(other.mapped_size_, 0U);
      huge_aligned_ = std::exchange(other.huge_aligned_, false);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::uint64_t byte_count, bool huge_align = false) noexcept {
    reset();
    if (byte_count == 0U || byte_count > std::numeric_limits<std::uint64_t>::max() - 4095U) {
      return false;
    }
    const std::uint64_t aligned = (byte_count + UINT64_C(4095)) & ~UINT64_C(4095);
    if (aligned == 0U || aligned > std::numeric_limits<std::size_t>::max()) {
      return false;
    }
#ifdef MADV_HUGEPAGE
    if (huge_align && aligned >= UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024)) {
      constexpr std::size_t kHugeAlign = std::size_t{2U} * 1024U * 1024U;
      if (aligned <= std::numeric_limits<std::size_t>::max() - kHugeAlign) {
        const std::size_t alloc_sz = static_cast<std::size_t>(aligned) + kHugeAlign;
        void* raw = mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
          const auto raw_addr = reinterpret_cast<std::uintptr_t>(raw);
          const auto aligned_addr = (raw_addr + (kHugeAlign - 1U)) & ~(kHugeAlign - 1U);
          const std::size_t lead = static_cast<std::size_t>(aligned_addr - raw_addr);
          const std::size_t trail = kHugeAlign - lead;
          if (lead > 0U) {
            (void)munmap(raw, lead);
          }
          if (trail > 0U) {
            (void)munmap(reinterpret_cast<void*>(aligned_addr + static_cast<std::size_t>(aligned)),
                         trail);
          }
          void* p = reinterpret_cast<void*>(aligned_addr);
          (void)madvise(p, static_cast<std::size_t>(aligned), MADV_HUGEPAGE);
          ptr_ = p;
          mapped_size_ = static_cast<std::size_t>(aligned);
          huge_aligned_ = true;
          return true;
        }
      }
    }
#else
    (void)huge_align;
#endif
    void* p = mmap(nullptr, static_cast<std::size_t>(aligned), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      return false;
    }
    ptr_ = p;
    mapped_size_ = static_cast<std::size_t>(aligned);
    huge_aligned_ = false;
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr && mapped_size_ != 0U) {
      (void)munmap(ptr_, mapped_size_);
    }
    ptr_ = nullptr;
    mapped_size_ = 0U;
    huge_aligned_ = false;
  }

  [[nodiscard]] void* data() const noexcept { return ptr_; }
  [[nodiscard]] std::uint64_t mapped_size() const noexcept {
    return static_cast<std::uint64_t>(mapped_size_);
  }
  [[nodiscard]] bool valid() const noexcept { return ptr_ != nullptr; }
  [[nodiscard]] bool is_huge_aligned() const noexcept { return huge_aligned_; }

private:
  void* ptr_ = nullptr;
  std::size_t mapped_size_ = 0U;
  bool huge_aligned_ = false;
};

// Strictly session-thread-owned pool of recycled 4 KiB-aligned AnonymousHostSlab +
// VK_EXT_external_memory_host DeviceBuffer pairs, bucketed LIFO by slab.mapped_size().
class L2SlabPool final {
public:
  struct Entry final {
    // CRITICAL destruction order: slab MUST be declared BEFORE device_buffer so ~Entry()
    // unregisters VK_EXT_external_memory_host (~DeviceBuffer) strictly BEFORE munmap().
    AnonymousHostSlab slab;
    runtime::DeviceBuffer device_buffer;
    std::uint64_t lru_seq = 0U;

    Entry() = default;
    ~Entry() = default;
    Entry(const Entry&) = delete;
    Entry& operator=(const Entry&) = delete;
    Entry(Entry&&) noexcept = default;
    Entry& operator=(Entry&& other) noexcept {
      if (this != &other) {
        // Unregister VK_EXT_external_memory_host strictly BEFORE munmap() of old slab.
        device_buffer.reset();
        slab = std::move(other.slab);
        device_buffer = std::move(other.device_buffer);
        lru_seq = std::exchange(other.lru_seq, 0U);
      }
      return *this;
    }

    void reset() noexcept {
      device_buffer.reset();
      slab.reset();
      lru_seq = 0U;
    }
  };

  L2SlabPool() = default;
  ~L2SlabPool() { clear(); }
  L2SlabPool(const L2SlabPool&) = delete;
  L2SlabPool& operator=(const L2SlabPool&) = delete;

  void configure(std::uint64_t max_bytes, std::size_t max_entries = 64U,
                 std::uint64_t max_registered_bytes = 0U,
                 std::size_t max_registered_entries = 0U) noexcept;
  [[nodiscard]] bool acquire(std::uint64_t aligned_bytes, Entry& out,
                             bool prefer_registered = true,
                             bool allow_unreg_fallback = true) noexcept;
  [[nodiscard]] bool recycle(Entry&& entry) noexcept;
  void clear() noexcept;

  [[nodiscard]] std::uint64_t cached_bytes() const noexcept {
    return cached_bytes_ + unreg_cached_bytes_;
  }
  [[nodiscard]] std::uint64_t registered_bytes() const noexcept { return cached_bytes_; }
  [[nodiscard]] std::size_t cached_entries() const noexcept {
    return cached_entries_ + unreg_cached_entries_;
  }

private:
  struct UnregEntry final {
    AnonymousHostSlab slab;
    std::uint64_t lru_seq = 0U;
  };

  void trim_registered_to_budget(std::uint64_t incoming_bytes) noexcept;
  void trim_unregistered_to_budget(std::uint64_t incoming_bytes) noexcept;
  [[nodiscard]] bool recycle_unregistered(AnonymousHostSlab&& slab) noexcept;

  std::unordered_map<std::uint64_t, std::vector<Entry>> buckets_;
  std::unordered_map<std::uint64_t, std::vector<UnregEntry>> unreg_buckets_;
  std::uint64_t max_bytes_ = UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024);
  std::size_t max_entries_ = 64U;
  std::uint64_t reg_max_bytes_ = UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024);
  std::size_t reg_max_entries_ = 64U;
  std::uint64_t cached_bytes_ = 0U;
  std::size_t cached_entries_ = 0U;
  std::uint64_t unreg_cached_bytes_ = 0U;
  std::size_t unreg_cached_entries_ = 0U;
  std::uint64_t seq_ = 0U;
};

struct LaunchGroupKey final {
  std::uint32_t prev_anchor = 0U;
  std::uint32_t cur_anchor = 0U;
  std::uint32_t group_sig = 0U;

  [[nodiscard]] bool operator==(const LaunchGroupKey&) const noexcept = default;
};

class NvmeSpiller;

enum class PrefetchState : std::uint8_t {
  kEmpty = 0U,
  kQueued = 1U,
  kLoading = 2U,
  kReady = 3U,
  kFailed = 4U,
};

struct PrefetchSlot final {
  PrefetchState state = PrefetchState::kEmpty;
  std::uint64_t object_id = 0U;
  std::uint32_t object_generation = 0U;
  std::uint32_t nvme_stored_bytes = 0U;
  std::uint64_t logical_bytes = 0U;
  std::uint64_t accounted_bytes = 0U;
  std::uint64_t registered_bytes = 0U;
  std::uint64_t enqueue_seq = 0U;
  bool cancelled = false;
  bool dma_started = false;
  bool from_spiller_comp = false;
  bool comp_precomp_ready = false;
  std::uint32_t comp_src_bytes = 0U;
  const void* comp_src_ptr = nullptr;
  std::size_t spiller_slot_idx = 0U;
  NvmeSpiller* spiller = nullptr;
  LaunchGroupKey pf_group_key{};
  std::atomic<std::uint8_t> demand_wait_state{0U};
  L2SlabPool::Entry entry;
};

// Safe 2-12 slot background lookahead async NVMe prefetcher.
// Thread-safety invariant: worker_ NEVER touches Session::objects_, runtime_session_,
// L2SlabPool, DeviceBuffer::reset(), or AnonymousHostSlab::reset(), and drops mu_
// BEFORE calling NvmeTierSupervisor::get_tensor().
class NvmePrefetcher final {
public:
  enum class ClaimStatus : std::uint8_t {
    kMiss = 0U,
    kReady = 1U,
    kQueued = 2U,
  };

  class DemandReadGuard final {
  public:
    explicit DemandReadGuard(NvmePrefetcher* pf) noexcept : pf_(pf) {
      if (pf_ != nullptr) {
        pf_->demand_wait_active_.fetch_add(1U, std::memory_order_acq_rel);
        pf_->in_flight_reads_.fetch_add(1U, std::memory_order_acq_rel);
        dma_active_ = true;
      }
    }
    DemandReadGuard(const DemandReadGuard&) = delete;
    DemandReadGuard& operator=(const DemandReadGuard&) = delete;
    void release_dma() noexcept {
      if (dma_active_ && pf_ != nullptr) {
        dma_active_ = false;
        pf_->in_flight_reads_.fetch_sub(1U, std::memory_order_acq_rel);
        if (pf_->demand_wait_active_.fetch_sub(1U, std::memory_order_acq_rel) == 1U &&
            pf_->on_demand_wait_zero_ != nullptr) {
          pf_->on_demand_wait_zero_(pf_->on_demand_wait_zero_ctx_);
        }
      }
    }
    ~DemandReadGuard() { release_dma(); }

  private:
    NvmePrefetcher* pf_ = nullptr;
    bool dma_active_ = false;
  };

  static constexpr std::size_t kMaxSlots = 12U;
  static constexpr std::size_t kWorkerCount = 12U;
  static constexpr std::size_t kDefaultMaxDmaReaders = 8U;

  NvmePrefetcher() = default;
  ~NvmePrefetcher() { shutdown(); }
  NvmePrefetcher(const NvmePrefetcher&) = delete;
  NvmePrefetcher& operator=(const NvmePrefetcher&) = delete;

  void start(NvmeTierSupervisor* supervisor, std::uint64_t incarnation, std::uint64_t session_id,
             std::size_t max_slots,
             void (*on_demand_wait_zero)(void*) noexcept = nullptr,
             void* on_demand_wait_zero_ctx = nullptr) noexcept;
  void shutdown() noexcept;

  [[nodiscard]] bool enabled() const noexcept { return running_ && max_slots_ > 0U; }
  [[nodiscard]] std::size_t max_slots() const noexcept { return max_slots_; }
  [[nodiscard]] std::uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
  [[nodiscard]] std::uint64_t registered_bytes() const noexcept { return registered_bytes_; }
  [[nodiscard]] std::size_t active_slot_count() const noexcept {
    return active_slots_.load(std::memory_order_acquire);
  }
  [[nodiscard]] const std::atomic<std::size_t>* active_counter() const noexcept {
    return &active_slots_;
  }
  [[nodiscard]] std::size_t in_flight_read_count() const noexcept {
    return in_flight_reads_.load(std::memory_order_acquire);
  }
  [[nodiscard]] const std::atomic<std::size_t>* in_flight_counter() const noexcept {
    return &in_flight_reads_;
  }
  [[nodiscard]] const std::atomic<std::size_t>* demand_wait_counter() const noexcept {
    return &demand_wait_active_;
  }
  [[nodiscard]] std::uint64_t wait_ns() const noexcept {
    return wait_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t read_ns() const noexcept {
    return read_ns_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] bool has_object(std::uint64_t object_id, std::uint32_t generation) noexcept;
  [[nodiscard]] bool enqueue(std::uint64_t object_id, std::uint32_t generation,
                             std::uint64_t logical_bytes, L2SlabPool::Entry& entry,
                             std::uint32_t hint_stored_bytes = 0U,
                             LaunchGroupKey pf_group_key = {}) noexcept;
  [[nodiscard]] bool enqueue_spiller_comp(std::uint64_t object_id, std::uint32_t generation,
                                          std::uint64_t logical_bytes, L2SlabPool::Entry& entry,
                                          NvmeSpiller* spiller, std::size_t spiller_slot_idx,
                                          const void* comp_ptr, std::uint32_t comp_bytes,
                                          bool precomp_ready,
                                          LaunchGroupKey pf_group_key = {}) noexcept;
  [[nodiscard]] ClaimStatus try_claim(std::uint64_t object_id, std::uint32_t generation,
                                      L2SlabPool::Entry& out_entry,
                                      std::array<L2SlabPool::Entry, kMaxSlots>& out_reclaimed,
                                      std::size_t& out_reclaimed_count,
                                      void (*before_wait)(void*) noexcept = nullptr,
                                      void* before_wait_ctx = nullptr,
                                      bool* out_waited = nullptr) noexcept;
  void reap_failed(std::array<L2SlabPool::Entry, kMaxSlots>& out_reclaimed,
                   std::size_t& out_reclaimed_count) noexcept;
  [[nodiscard]] bool evict_stale_slot(std::span<const std::uint64_t> keep_ids,
                                      L2SlabPool::Entry& out_reclaimed,
                                      std::uint64_t& out_cancels,
                                      std::uint64_t* out_queued_evicts = nullptr,
                                      bool allow_ready_evict = true) noexcept;
  [[nodiscard]] bool evict_one_slot(L2SlabPool::Entry& out_reclaimed,
                                    std::uint64_t& out_cancels,
                                    void (*before_wait)(void*) noexcept = nullptr,
                                    void* before_wait_ctx = nullptr,
                                    std::uint64_t* out_queued_evicts = nullptr) noexcept;
  void invalidate(std::uint64_t object_id, std::uint32_t generation,
                  std::array<L2SlabPool::Entry, kMaxSlots>& out_reclaimed,
                  std::size_t& out_reclaimed_count, std::uint64_t& out_cancels,
                  std::uint64_t* out_queued_evicts = nullptr,
                  std::array<LaunchGroupKey, kMaxSlots>* out_cancelled_keys = nullptr,
                  std::size_t* out_cancelled_key_count = nullptr) noexcept;

private:
  void worker_loop() noexcept;

  NvmeTierSupervisor* supervisor_ = nullptr;
  std::uint64_t incarnation_ = 0U;
  std::uint64_t session_id_ = 0U;
  std::size_t max_slots_ = 0U;
  std::size_t max_active_readers_ = kWorkerCount;
  std::size_t max_dma_readers_ = kDefaultMaxDmaReaders;
  bool running_ = false;
  std::uint64_t reserved_bytes_ = 0U;
  std::uint64_t registered_bytes_ = 0U;
  std::uint64_t next_seq_ = 0U;
  std::atomic<std::size_t> active_slots_{0U};
  std::atomic<std::size_t> in_flight_reads_{0U};
  std::atomic<std::size_t> demand_wait_active_{0U};
  std::atomic<std::uint64_t> wait_ns_{0U};
  std::atomic<std::uint64_t> read_ns_{0U};
  void (*on_demand_wait_zero_)(void*) noexcept = nullptr;
  void* on_demand_wait_zero_ctx_ = nullptr;

  std::mutex dma_mu_;
  std::condition_variable dma_cv_;
  std::size_t dma_active_ = 0U;
  bool dma_stop_ = false;
  std::mutex mu_;
  std::condition_variable cv_worker_;
  std::condition_variable cv_session_;
  std::size_t session_waiters_ = 0U;
  bool stop_ = false;
  std::array<PrefetchSlot, kMaxSlots> slots_{};
  std::array<std::thread, kWorkerCount> workers_{};
};

enum class SpillState : std::uint8_t {
  kEmpty = 0U,
  kCompQueued = 1U,
  kCompressing = 2U,
  kQueued = 3U,
  kWriting = 4U,
  kDone = 5U,
  kFailed = 6U,
};

struct SpillSlot final {
  SpillState state = SpillState::kEmpty;
  std::uint64_t object_id = 0U;
  std::uint32_t object_generation = 0U;
  std::uint32_t stored_bytes = 0U;
  std::uint32_t comp_bytes = 0U;
  std::uint64_t logical_bytes = 0U;
  std::uint64_t accounted_bytes = 0U;
  std::uint64_t registered_bytes = 0U;
  std::uint64_t enqueue_seq = 0U;
  bool borrowed = false;
  bool borrowed_comp = false;
  bool stale_write = false;
  std::uint16_t decompress_pins = 0U;
  bool detached_comp = false;
  bool precomp_ready = false;
  bool precomp_attempted = false;
  std::uint8_t spill_prio = 1U;  // 0=RMW-only state (write first), 1=normal/weights, 2=GPU transient (keep in RAM)
  bool discard_on_done = false;
  bool erase_on_discard = false;
  std::atomic<bool> discard_requested{false};
  const void* raw_src_ptr = nullptr;
  L2SlabPool::Entry entry;
  AnonymousHostSlab comp_slab;
};

struct CompletedSpill final {
  std::uint64_t object_id = 0U;
  std::uint32_t object_generation = 0U;
  std::uint32_t stored_bytes = 0U;
  std::uint32_t comp_bytes = 0U;
  std::uint64_t logical_bytes = 0U;
  bool succeeded = false;
  bool was_borrowed = false;
  bool was_borrowed_comp = false;
  bool was_stale_write = false;
  bool detached_comp = false;
  bool precomp_ready = false;
  L2SlabPool::Entry entry;
  AnonymousHostSlab comp_slab;
};

struct ReclaimedCompData final {
  AnonymousHostSlab comp_slab;
  const void* borrowed_comp_ptr = nullptr;
  std::size_t pinned_slot_idx = ~std::size_t{0};
  std::uint32_t comp_bytes = 0U;
  bool detached_comp = false;
  bool precomp_ready = false;
  bool borrowed_comp = false;
};

// Race-free detached-slab background dirty L2->L3 NVMe spiller.
// Thread-safety invariant: worker_ NEVER touches Session::objects_, runtime_session_,
// L2SlabPool, DeviceBuffer::reset(), or AnonymousHostSlab::reset(), and drops mu_
// BEFORE calling NvmeTierSupervisor::put_tensor(); zero lock nesting with NvmePrefetcher::mu_.
class NvmeSpiller final {
public:
  static constexpr std::size_t kMaxSlots = 1024U;
  static constexpr std::size_t kSlotHashCap = 2048U;
  static constexpr std::size_t kBitmapWords = (kMaxSlots + 63U) / 64U;
  static constexpr std::int16_t kHashEmpty = -1;
  static_assert((kSlotHashCap & (kSlotHashCap - 1U)) == 0U && kSlotHashCap >= kMaxSlots * 2U);
  static constexpr std::uint64_t kMaxQueuedSpillBytes =
      UINT64_C(2048) * UINT64_C(1024) * UINT64_C(1024);
  [[nodiscard]] static std::uint64_t default_max_queued_spill_bytes() noexcept {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
      const std::uint64_t total_ram =
          static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page_size);
      constexpr std::uint64_t kMiB = UINT64_C(1024) * UINT64_C(1024);
      if (total_ram >= UINT64_C(28) * UINT64_C(1024) * kMiB) {
        return UINT64_C(4096) * kMiB;
      }
      return std::clamp<std::uint64_t>(total_ram / UINT64_C(8), UINT64_C(256) * kMiB,
                                       kMaxQueuedSpillBytes);
    }
    return kMaxQueuedSpillBytes;
  }
  static constexpr std::size_t kDefaultMaxDmaWriters = 6U;
  static constexpr std::size_t kExtraPrecompWorkers = 3U;
  static constexpr std::size_t kWorkerCount = kDefaultMaxDmaWriters + kExtraPrecompWorkers;
  static constexpr std::size_t kCompWorkerCount = 6U;

  NvmeSpiller() noexcept {
    slot_hash_.fill(kHashEmpty);
    empty_bitmap_.fill(~UINT64_C(0));
  }
  ~NvmeSpiller() { shutdown(); }
  NvmeSpiller(const NvmeSpiller&) = delete;
  NvmeSpiller& operator=(const NvmeSpiller&) = delete;

  void start(NvmeTierSupervisor* supervisor, std::uint64_t incarnation, std::uint64_t session_id,
             std::size_t max_slots = kMaxSlots,
             const std::atomic<std::uint64_t>* last_read_ns = nullptr,
             const std::atomic<std::size_t>* prefetch_in_flight = nullptr,
             const std::atomic<std::size_t>* demand_read_waiter = nullptr,
             bool allow_read_deferral = false) noexcept;
  void wake_workers() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu_);
    }
    cv_worker_.notify_all();
    {
      std::lock_guard<std::mutex> rlock(reserve_mu_);
    }
    reserve_cv_.notify_all();
  }
  void notify_demand_wait_released() noexcept {
    {
      std::lock_guard<std::mutex> rlock(reserve_mu_);
    }
    reserve_cv_.notify_all();
  }
  void stop_worker() noexcept;
  void clear_remaining_slots() noexcept;
  void shutdown() noexcept {
    stop_worker();
    clear_remaining_slots();
  }

  [[nodiscard]] bool enabled() const noexcept { return running_ && max_slots_ > 0U; }
  [[nodiscard]] std::size_t max_slots() const noexcept { return max_slots_; }
  [[nodiscard]] std::size_t active_slot_count() const noexcept {
    return active_slots_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t completed_slot_count() const noexcept {
    return completed_slots_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t detached_entry_count() const noexcept {
    return detached_entry_count_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t comp_in_flight_count() const noexcept {
    return comp_in_flight_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t active_bytes() const noexcept {
    return active_bytes_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t registered_bytes() const noexcept {
    return registered_bytes_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t max_queued_spill_bytes() const noexcept {
    return max_queued_spill_bytes_;
  }
  [[nodiscard]] std::uint64_t wait_ns() const noexcept {
    return wait_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t write_ns() const noexcept {
    return write_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t spill_waiter_count() const noexcept {
    return spill_waiter_active_.load(std::memory_order_acquire);
  }
  [[nodiscard]] const std::atomic<std::size_t>* spill_waiter_counter() const noexcept {
    return &spill_waiter_active_;
  }
  [[nodiscard]] bool has_free_slot(std::uint64_t next_bytes = 0U) const noexcept {
    const std::size_t active = active_slots_.load(std::memory_order_acquire);
    if (active >= max_slots_) {
      return false;
    }
    if (next_bytes > 0U && active > 0U &&
        active_bytes_.load(std::memory_order_acquire) + next_bytes > max_queued_spill_bytes_) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool enqueue(std::uint64_t object_id, std::uint32_t generation,
                             std::uint64_t logical_bytes, L2SlabPool::Entry& entry,
                             bool keep_device_buffer = false,
                             bool detach_after_compress = false,
                             AnonymousHostSlab* prealloc_comp_slab = nullptr,
                             std::uint8_t spill_prio = 1U) noexcept;
  void reap_detached_entries(std::vector<L2SlabPool::Entry>& out_entries) noexcept;
  [[nodiscard]] bool wait_one_detached_entry(L2SlabPool::Entry& out_entry) noexcept;
  [[nodiscard]] bool enqueue_writeback(std::uint64_t object_id, std::uint32_t generation,
                                       std::uint64_t logical_bytes,
                                       const void* raw_src_ptr) noexcept;
  [[nodiscard]] bool promote_borrowed_to_evict(std::uint64_t object_id, std::uint32_t generation,
                                               L2SlabPool::Entry& entry, bool& out_already_done,
                                               bool& out_wrote_ok,
                                               std::uint32_t* out_stored_bytes = nullptr,
                                               bool keep_device_buffer = false,
                                               AnonymousHostSlab* out_comp_slab = nullptr,
                                               bool* out_stale_drained = nullptr,
                                               void (*before_wait)(void*) noexcept = nullptr,
                                               void* before_wait_ctx = nullptr,
                                               bool allow_wait = true) noexcept;
  void unpin_borrowed_comp(std::size_t slot_idx) noexcept;
  [[nodiscard]] bool can_prefetch_comp(std::uint64_t object_id,
                                       std::uint32_t generation) noexcept;
  [[nodiscard]] bool can_prefetch_queued_comp(std::uint64_t object_id,
                                              std::uint32_t generation) noexcept;
  [[nodiscard]] bool pin_comp_for_prefetch(std::uint64_t object_id, std::uint32_t generation,
                                           const void*& out_comp_ptr,
                                           std::uint32_t& out_comp_bytes,
                                           std::uint64_t& out_logical_bytes,
                                           bool& out_precomp_ready,
                                           std::size_t& out_slot_idx) noexcept;
  [[nodiscard]] bool handle_prefetched_reclaim(std::uint64_t object_id, std::uint32_t generation,
                                               bool for_write, bool& out_still_in_flight,
                                               bool& out_wrote_ok,
                                               std::uint32_t& out_stored_bytes,
                                               AnonymousHostSlab& out_comp_slab) noexcept;
  void reap_completed(std::span<CompletedSpill> out_completed, std::size_t& out_count) noexcept;
  [[nodiscard]] bool wait_one_completed(CompletedSpill& out_completed,
                                        void (*before_wait)(void*) noexcept = nullptr,
                                        void* before_wait_ctx = nullptr,
                                        std::uint64_t wake_if_free_bytes = 0U,
                                        bool* out_woke_free = nullptr) noexcept;
  [[nodiscard]] bool reclaim_object(std::uint64_t object_id, std::uint32_t generation,
                                    L2SlabPool::Entry& out_entry, bool& out_wrote_ok,
                                    bool allow_borrow, bool& out_borrowed,
                                    void (*before_wait)(void*) noexcept = nullptr,
                                    void* before_wait_ctx = nullptr,
                                    std::uint32_t* out_stored_bytes = nullptr,
                                    ReclaimedCompData* out_comp_data = nullptr) noexcept;
  [[nodiscard]] bool wait_borrowed_complete(std::uint64_t object_id, std::uint32_t generation,
                                            bool& out_wrote_ok,
                                            void (*before_wait)(void*) noexcept = nullptr,
                                            void* before_wait_ctx = nullptr,
                                            std::uint32_t* out_stored_bytes = nullptr,
                                            bool* out_still_in_flight = nullptr,
                                            AnonymousHostSlab* out_comp_slab = nullptr) noexcept;
  [[nodiscard]] bool cancel_and_reclaim(std::uint64_t object_id, std::uint32_t generation,
                                        L2SlabPool::Entry& out_entry, bool& out_wrote_ok,
                                        void (*before_wait)(void*) noexcept = nullptr,
                                        void* before_wait_ctx = nullptr,
                                        ReclaimedCompData* out_comp_data = nullptr) noexcept {
    bool borrowed = false;
    return reclaim_object(object_id, generation, out_entry, out_wrote_ok, false, borrowed,
                          before_wait, before_wait_ctx, nullptr, out_comp_data);
  }
  [[nodiscard]] bool has_pending_discards() const noexcept {
    return pending_discards_.load(std::memory_order_acquire) > 0U;
  }
  void drain_pending_discards() noexcept;
  [[nodiscard]] bool cancel_or_discard(std::uint64_t object_id, std::uint32_t generation,
                                       bool already_spilled_on_nvme,
                                       AnonymousHostSlab* borrowed_l2_slab,
                                       L2SlabPool::Entry& out_entry,
                                       AnonymousHostSlab& out_comp_slab, bool& out_wrote_ok,
                                       bool& out_deferred_erase) noexcept;

private:
  void worker_loop() noexcept;
  void comp_worker_loop() noexcept;
  [[nodiscard]] bool ensure_comp_workers_locked() noexcept;
  void release_active_bytes_locked(std::uint64_t bytes) noexcept {
    const std::uint64_t cur = active_bytes_.load(std::memory_order_relaxed);
    active_bytes_.store((cur >= bytes) ? (cur - bytes) : 0U, std::memory_order_release);
  }
  void release_registered_bytes_locked(std::uint64_t bytes) noexcept {
    if (bytes == 0U) {
      return;
    }
    const std::uint64_t cur = registered_bytes_.load(std::memory_order_relaxed);
    registered_bytes_.store((cur >= bytes) ? (cur - bytes) : 0U, std::memory_order_release);
  }

  NvmeTierSupervisor* supervisor_ = nullptr;
  std::uint64_t incarnation_ = 0U;
  std::uint64_t session_id_ = 0U;
  std::size_t max_slots_ = 0U;
  std::size_t max_active_writers_ = kDefaultMaxDmaWriters;
  std::uint64_t max_queued_spill_bytes_ = kMaxQueuedSpillBytes;
  bool running_ = false;
  std::uint64_t next_seq_ = 0U;
  std::atomic<std::size_t> active_slots_{0U};
  std::atomic<std::size_t> completed_slots_{0U};
  std::atomic<std::size_t> detached_entry_count_{0U};
  std::atomic<std::size_t> comp_in_flight_{0U};
  std::atomic<std::size_t> pending_discards_{0U};
  std::atomic<std::uint64_t> active_bytes_{0U};
  std::atomic<std::uint64_t> registered_bytes_{0U};
  std::atomic<std::uint64_t> wait_ns_{0U};
  std::atomic<std::uint64_t> write_ns_{0U};
  std::atomic<std::size_t> spill_waiter_active_{0U};
  const std::atomic<std::uint64_t>* last_read_ns_ = nullptr;
  const std::atomic<std::size_t>* prefetch_in_flight_ = nullptr;
  const std::atomic<std::size_t>* demand_read_waiter_ = nullptr;

  std::mutex mu_;
  std::condition_variable cv_worker_;
  std::condition_variable cv_comp_;
  std::condition_variable cv_session_;
  std::size_t session_waiters_ = 0U;
  std::size_t comp_queued_count_ = 0U;
  std::size_t compressing_count_ = 0U;
  std::size_t queued_count_ = 0U;
  std::size_t writing_count_ = 0U;
  std::uint64_t pending_bytes_ = 0U;
  std::size_t high_water_slot_ = 0U;
  std::mutex reserve_mu_;
  std::condition_variable reserve_cv_;
  std::uint64_t next_dispatch_seq_ = 0U;
  std::uint64_t next_reserve_seq_ = 0U;
  std::size_t dma_active_ = 0U;
  std::atomic<std::size_t> allowed_dma_writers_{kDefaultMaxDmaWriters};
  bool stop_ = false;
  bool comp_workers_started_ = false;
  bool allow_read_deferral_ = false;
  std::array<SpillSlot, kMaxSlots> slots_{};
  std::array<std::int16_t, kSlotHashCap> slot_hash_{};
  std::array<std::uint64_t, kBitmapWords> empty_bitmap_{};
  std::array<std::uint64_t, kBitmapWords> comp_queued_bitmap_{};
  std::array<std::uint64_t, kBitmapWords> queued_bitmap_{};
  std::array<std::uint64_t, kBitmapWords> done_bitmap_{};
  std::vector<L2SlabPool::Entry> detached_entries_;
  std::array<std::thread, kWorkerCount> workers_{};
  std::array<std::thread, kCompWorkerCount> comp_workers_{};

  [[nodiscard]] static constexpr std::size_t hash_slot_key(std::uint64_t object_id,
                                                           std::uint32_t generation) noexcept {
    std::uint64_t h =
        object_id ^ (static_cast<std::uint64_t>(generation) * UINT64_C(0x9E3779B97F4A7C15));
    h ^= h >> 30U;
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27U;
    return static_cast<std::size_t>(h) & (kSlotHashCap - 1U);
  }
  static void set_bitmap_bit(std::array<std::uint64_t, kBitmapWords>& bm,
                             std::size_t idx) noexcept {
    bm[idx >> 6U] |= (UINT64_C(1) << (idx & 63U));
  }
  static void clear_bitmap_bit(std::array<std::uint64_t, kBitmapWords>& bm,
                               std::size_t idx) noexcept {
    bm[idx >> 6U] &= ~(UINT64_C(1) << (idx & 63U));
  }
  [[nodiscard]] std::size_t find_empty_slot_locked() const noexcept {
    for (std::size_t w = 0U; w < kBitmapWords; ++w) {
      const std::uint64_t bits = empty_bitmap_[w];
      if (bits != 0U) {
        const std::size_t idx =
            (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
        return (idx < max_slots_) ? idx : kMaxSlots;
      }
    }
    return kMaxSlots;
  }
  [[nodiscard]] std::size_t slot_hash_find_locked(std::uint64_t object_id,
                                                  std::uint32_t generation) const noexcept {
    constexpr std::size_t mask = kSlotHashCap - 1U;
    std::size_t b = hash_slot_key(object_id, generation);
    for (std::size_t probe = 0U; probe < kSlotHashCap; ++probe) {
      const std::int16_t slot = slot_hash_[b];
      if (slot < 0) {
        return kMaxSlots;
      }
      const auto idx = static_cast<std::size_t>(slot);
      const SpillSlot& s = slots_[idx];
      if (s.state != SpillState::kEmpty && s.object_id == object_id &&
          s.object_generation == generation) {
        return idx;
      }
      b = (b + 1U) & mask;
    }
    return kMaxSlots;
  }
  void slot_hash_insert_locked(std::size_t slot_idx) noexcept {
    constexpr std::size_t mask = kSlotHashCap - 1U;
    const SpillSlot& s = slots_[slot_idx];
    std::size_t b = hash_slot_key(s.object_id, s.object_generation);
    for (std::size_t probe = 0U; probe < kSlotHashCap; ++probe) {
      const std::int16_t cur = slot_hash_[b];
      if (cur < 0) {
        slot_hash_[b] = static_cast<std::int16_t>(slot_idx);
        return;
      }
      if (static_cast<std::size_t>(cur) == slot_idx) {
        return;
      }
      b = (b + 1U) & mask;
    }
  }
  void slot_hash_remove_locked(std::size_t slot_idx) noexcept {
    constexpr std::size_t mask = kSlotHashCap - 1U;
    const SpillSlot& s = slots_[slot_idx];
    std::size_t b = hash_slot_key(s.object_id, s.object_generation);
    std::size_t pos = kSlotHashCap;
    for (std::size_t probe = 0U; probe < kSlotHashCap; ++probe) {
      const std::int16_t cur = slot_hash_[b];
      if (cur < 0) {
        return;
      }
      if (static_cast<std::size_t>(cur) == slot_idx) {
        pos = b;
        break;
      }
      b = (b + 1U) & mask;
    }
    if (pos >= kSlotHashCap) {
      return;
    }
    // Backward-shift deletion: zero tombstones, O(1) expected probe length preserved.
    std::size_t hole = pos;
    std::size_t cur = (hole + 1U) & mask;
    for (;;) {
      const std::int16_t cur_slot = slot_hash_[cur];
      if (cur_slot < 0) {
        slot_hash_[hole] = kHashEmpty;
        return;
      }
      const SpillSlot& cs = slots_[static_cast<std::size_t>(cur_slot)];
      const std::size_t home = hash_slot_key(cs.object_id, cs.object_generation);
      if (((hole - home) & mask) < ((cur - home) & mask)) {
        slot_hash_[hole] = cur_slot;
        hole = cur;
      }
      cur = (cur + 1U) & mask;
    }
  }
  void release_slot_to_empty_locked(std::size_t idx) noexcept {
    slot_hash_remove_locked(idx);
    clear_bitmap_bit(comp_queued_bitmap_, idx);
    clear_bitmap_bit(queued_bitmap_, idx);
    clear_bitmap_bit(done_bitmap_, idx);
    set_bitmap_bit(empty_bitmap_, idx);
    SpillSlot& s = slots_[idx];
    s.state = SpillState::kEmpty;
    s.object_id = 0U;
    s.object_generation = 0U;
    s.stored_bytes = 0U;
    s.comp_bytes = 0U;
    s.logical_bytes = 0U;
    s.accounted_bytes = 0U;
    release_registered_bytes_locked(s.registered_bytes);
    s.registered_bytes = 0U;
    s.enqueue_seq = 0U;
    s.borrowed = false;
    s.borrowed_comp = false;
    s.stale_write = false;
    s.decompress_pins = 0U;
    s.detached_comp = false;
    s.precomp_ready = false;
    s.precomp_attempted = false;
    s.discard_on_done = false;
    s.erase_on_discard = false;
    s.discard_requested.store(false, std::memory_order_relaxed);
    s.raw_src_ptr = nullptr;
    s.comp_slab.reset();
  }
  void shrink_high_water_locked() noexcept {
    while (high_water_slot_ > 0U && slots_[high_water_slot_ - 1U].state == SpillState::kEmpty) {
      --high_water_slot_;
    }
  }
  void release_pending_bytes_locked(std::uint64_t bytes) noexcept {
    pending_bytes_ = (pending_bytes_ >= bytes) ? (pending_bytes_ - bytes) : 0U;
  }
};

// Split 2nd-order + 1st-order context-tagged launch-group Markov predictor
// mapping (prev_anchor, cur_anchor, group_sig) -> up to 6 target object IDs.
// Lazily heap-allocated (0 B heap when NVMe tiering is unused).
class LaunchGroupMarkov final {
public:
  static constexpr std::size_t kMaxTargets = 6U;
  static constexpr std::size_t kWays = 8U;
  static constexpr std::size_t kOrder1Sets = 2048U;
  static constexpr std::size_t kOrder2Sets = 2048U;
  static constexpr std::size_t kOrder1Capacity = kOrder1Sets * kWays;
  static constexpr std::size_t kOrder2Capacity = kOrder2Sets * kWays;

  struct Entry final {
    LaunchGroupKey key{};
    std::uint32_t next_group_sig = 0U;
    std::array<std::uint64_t, kMaxTargets> targets{};
    std::uint32_t lru_tick = 0U;
    std::uint8_t target_count = 0U;
    std::uint8_t order1_mismatches = 0U;
    std::uint8_t order1_matches = 0U;
    bool valid = false;
  };

  struct LookupResult final {
    const Entry* entry = nullptr;
    bool is_order2 = false;
  };

  [[nodiscard]] static constexpr std::uint32_t encode_anchor(std::uint64_t object_id) noexcept {
    if (object_id == 0U) {
      return 0U;
    }
    const std::uint32_t lo = static_cast<std::uint32_t>(object_id);
    const std::uint32_t hi = static_cast<std::uint32_t>(object_id >> 32U);
    const std::uint32_t mixed = lo ^ (hi * UINT32_C(0x9E3779B1));
    return mixed != 0U ? mixed : 1U;
  }

  [[nodiscard]] bool has_order1(std::uint32_t cur_anchor, std::uint32_t group_sig) const noexcept {
    if (cur_anchor == 0U || order1_entries_ == nullptr) {
      return false;
    }
    const LaunchGroupKey key{0U, cur_anchor, group_sig};
    const std::size_t base = set_index(key, kOrder1Sets) * kWays;
    for (std::size_t w = 0U; w < kWays; ++w) {
      const Entry& e = order1_entries_[base + w];
      if (e.valid && e.key == key) {
        return true;
      }
    }
    return false;
  }

  void observe_order1(std::uint32_t cur_anchor, std::uint32_t group_sig,
                      std::span<const std::uint64_t> targets,
                      std::uint32_t next_group_sig) noexcept {
    if (cur_anchor == 0U || targets.empty() || order1_entries_ == nullptr) {
      return;
    }
    const LaunchGroupKey key{0U, cur_anchor, group_sig};
    Entry* hit = find_exact(order1_entries_.get(), kOrder1Sets, key);
    if (hit == nullptr) {
      return;
    }
    const std::size_t count = std::min<std::size_t>(targets.size(), kMaxTargets);
    bool same = (hit->next_group_sig == next_group_sig && hit->target_count == count);
    if (same) {
      for (std::size_t i = 0U; i < count; ++i) {
        if (hit->targets[i] != targets[i]) {
          same = false;
          break;
        }
      }
    }
    if (same) {
      if (hit->order1_mismatches < 2U) {
        hit->order1_mismatches = 0U;
        hit->order1_matches = 0U;
      } else if (++hit->order1_matches >= 2U) {
        hit->order1_mismatches = 0U;
        hit->order1_matches = 0U;
      }
    } else {
      hit->order1_matches = 0U;
      if (hit->order1_mismatches < std::numeric_limits<std::uint8_t>::max()) {
        ++hit->order1_mismatches;
      }
    }
  }

  void record(const LaunchGroupKey& key, std::span<const std::uint64_t> targets,
              std::uint32_t next_group_sig) noexcept {
    if (key.cur_anchor == 0U || targets.empty()) {
      return;
    }
    const bool is_order2 = (key.prev_anchor != 0U);
    Entry* table = is_order2 ? ensure_order2_table() : ensure_order1_table();
    if (table == nullptr) {
      return;
    }
    const std::size_t num_sets = is_order2 ? kOrder2Sets : kOrder1Sets;
    const std::size_t base = set_index(key, num_sets) * kWays;
    const std::uint32_t tick = ++clock_;
    std::size_t victim = base;
    bool found_empty = false;
    bool existing_match = false;
    std::uint32_t oldest = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t w = 0U; w < kWays; ++w) {
      Entry& e = table[base + w];
      if (e.valid && e.key == key) {
        victim = base + w;
        existing_match = true;
        break;
      }
      if (!e.valid) {
        if (!found_empty) {
          found_empty = true;
          victim = base + w;
        }
      } else if (!found_empty && e.lru_tick < oldest) {
        oldest = e.lru_tick;
        victim = base + w;
      }
    }
    Entry& dst = table[victim];
    const std::size_t count = std::min<std::size_t>(targets.size(), kMaxTargets);
    if (!is_order2 && existing_match) {
      bool same = (dst.next_group_sig == next_group_sig && dst.target_count == count);
      if (same) {
        for (std::size_t i = 0U; i < count; ++i) {
          if (dst.targets[i] != targets[i]) {
            same = false;
            break;
          }
        }
      }
      if (same) {
        if (dst.order1_mismatches < 2U || ++dst.order1_matches >= 2U) {
          dst.order1_mismatches = 0U;
          dst.order1_matches = 0U;
        }
      } else {
        dst.order1_matches = 0U;
        if (dst.order1_mismatches < std::numeric_limits<std::uint8_t>::max()) {
          ++dst.order1_mismatches;
        }
      }
    } else {
      dst.order1_mismatches = 0U;
      dst.order1_matches = 0U;
    }
    dst.key = key;
    dst.next_group_sig = next_group_sig;
    for (std::size_t i = 0U; i < count; ++i) {
      dst.targets[i] = targets[i];
    }
    for (std::size_t i = count; i < kMaxTargets; ++i) {
      dst.targets[i] = 0U;
    }
    dst.target_count = static_cast<std::uint8_t>(count);
    dst.lru_tick = tick;
    dst.valid = true;
  }

  [[nodiscard]] LookupResult lookup(std::uint32_t prev_anchor, std::uint32_t cur_anchor,
                                    std::uint32_t group_sig) noexcept {
    if (cur_anchor == 0U) {
      return LookupResult{};
    }
    if (prev_anchor != 0U && order2_entries_ != nullptr) {
      if (Entry* hit = find_exact(order2_entries_.get(), kOrder2Sets,
                                  LaunchGroupKey{prev_anchor, cur_anchor, group_sig});
          hit != nullptr) {
        hit->lru_tick = ++clock_;
        return LookupResult{hit, true};
      }
    }
    if (order1_entries_ != nullptr) {
      if (Entry* hit = find_exact(order1_entries_.get(), kOrder1Sets,
                                  LaunchGroupKey{0U, cur_anchor, group_sig});
          hit != nullptr && hit->order1_mismatches < 2U) {
        hit->lru_tick = ++clock_;
        return LookupResult{hit, false};
      }
    }
    return LookupResult{};
  }

  void prune_target(const LaunchGroupKey& key, std::uint64_t target_id) noexcept {
    if (key.cur_anchor == 0U || target_id == 0U) {
      return;
    }
    auto prune_in = [&](Entry* table, std::size_t num_sets, const LaunchGroupKey& k) noexcept {
      if (table == nullptr) {
        return;
      }
      Entry* hit = find_exact(table, num_sets, k);
      if (hit == nullptr) {
        return;
      }
      std::uint8_t out_n = 0U;
      for (std::uint8_t i = 0U; i < hit->target_count; ++i) {
        if (hit->targets[i] != target_id) {
          hit->targets[out_n++] = hit->targets[i];
        }
      }
      for (std::uint8_t i = out_n; i < kMaxTargets; ++i) {
        hit->targets[i] = 0U;
      }
      hit->target_count = out_n;
      if (out_n == 0U) {
        hit->valid = false;
      }
    };
    if (key.prev_anchor != 0U) {
      prune_in(order2_entries_.get(), kOrder2Sets, key);
    }
    prune_in(order1_entries_.get(), kOrder1Sets,
             LaunchGroupKey{0U, key.cur_anchor, key.group_sig});
  }

  void clear() noexcept {
    order1_entries_.reset();
    order2_entries_.reset();
    clock_ = 0U;
  }

private:
  [[nodiscard]] static std::size_t set_index(const LaunchGroupKey& key,
                                             std::size_t num_sets) noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(key.prev_anchor) * UINT64_C(0x9E3779B97F4A7C15);
    h ^= static_cast<std::uint64_t>(key.cur_anchor) * UINT64_C(0xBF58476D1CE4E5B9);
    h ^= static_cast<std::uint64_t>(key.group_sig) * UINT64_C(0x94D049BB133111EB);
    h ^= h >> 30U;
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27U;
    return static_cast<std::size_t>(h & static_cast<std::uint64_t>(num_sets - 1U));
  }

  [[nodiscard]] Entry* ensure_order1_table() noexcept {
    if (order1_entries_ == nullptr) {
      order1_entries_.reset(new (std::nothrow) Entry[kOrder1Capacity]{});
    }
    return order1_entries_.get();
  }

  [[nodiscard]] Entry* ensure_order2_table() noexcept {
    if (order2_entries_ == nullptr) {
      order2_entries_.reset(new (std::nothrow) Entry[kOrder2Capacity]{});
    }
    return order2_entries_.get();
  }

  [[nodiscard]] static Entry* find_exact(Entry* table, std::size_t num_sets,
                                         const LaunchGroupKey& key) noexcept {
    const std::size_t base = set_index(key, num_sets) * kWays;
    for (std::size_t w = 0U; w < kWays; ++w) {
      Entry& e = table[base + w];
      if (e.valid && e.key == key) {
        return &e;
      }
    }
    return nullptr;
  }

  std::unique_ptr<Entry[]> order1_entries_;
  std::unique_ptr<Entry[]> order2_entries_;
  std::uint32_t clock_ = 0U;
};

struct Object;

struct CachedLaunchPlan final {
  static constexpr std::size_t kMaxPins = 16U;
  static constexpr std::size_t kMaxDirectViews = 16U;
  std::uint64_t mutation_epoch = 0U;
  std::uint64_t module_generation = 0U;
  Object* module = nullptr;
  backend::cpu::LaunchDimensions dimensions{};
  std::uint32_t grid_z = 1U;
  std::uint32_t block_z = 1U;
  std::vector<backend::cpu::Argument> arguments;
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> vk_route;
  std::shared_ptr<backend::vulkan::VulkanKernelModule> vk_module;
  backend::vulkan::VulkanPreparedFastDispatch vk_prepared{};
  std::uint32_t vk_dispatch_threads = 0U;
  std::array<std::uint64_t, kMaxDirectViews> vk_scalar_storage{};
  std::array<backend::vulkan::VulkanLaunchBuffer, kMaxDirectViews> vk_views{};
  std::uint8_t vk_view_count = 0U;
  bool vk_direct_ready = false;
  bool vk_prepared_attempted = false;
#endif
  std::array<Object*, kMaxPins> pin_objects{};
  std::array<Object*, kMaxPins> l1_objects{};
  std::uint16_t l1_write_mask = 0U;
  std::uint8_t pin_count = 0U;
  std::uint8_t l1_count = 0U;
  bool writes_host_memory = false;
  bool all_untiered = false;
  bool l1_fast_eligible = false;
};

struct SmallPinIds final {
  static constexpr std::size_t kInlineCap = 8U;
  std::array<Object*, kInlineCap> inline_ptrs{};
  std::uint8_t inline_count = 0U;
  std::vector<Object*> overflow;

  [[nodiscard]] bool empty() const noexcept { return inline_count == 0U && overflow.empty(); }
  [[nodiscard]] std::size_t size() const noexcept {
    return static_cast<std::size_t>(inline_count) + overflow.size();
  }
  void clear() noexcept {
    inline_count = 0U;
    overflow.clear();
  }
  void push_back(Object* obj) {
    if (__builtin_expect(inline_count < kInlineCap && overflow.empty(), 1)) {
      inline_ptrs[inline_count++] = obj;
      return;
    }
    overflow.push_back(obj);
  }
  template <typename Fn>
  void for_each(Fn&& fn) const noexcept {
    for (std::uint8_t i = 0U; i < inline_count; ++i) {
      fn(inline_ptrs[i]);
    }
    for (Object* obj : overflow) {
      fn(obj);
    }
  }
};

struct Object final {
  std::uint64_t id = 0;
  std::uint64_t generation = 0;
  ObjectKind kind = ObjectKind::kDeviceMemory;
  bool alive = false;
  std::uint32_t access_flags = 0;
  ArtifactSourceRange artifact_source{};
  // Backing host mappings MUST precede device_buffer so ~Object() unregisters
  // VK_EXT_external_memory_host BEFORE munmap().
  PayloadMapping mapped_bytes;
  AnonymousHostSlab l2_host_slab;
  std::vector<std::uint8_t> owned_bytes;
  runtime::DeviceBuffer device_buffer;
  MemoryTier memory_tier = MemoryTier::kNone;
  std::uint64_t logical_byte_size = 0U;
  std::uint32_t tier_pin_count = 0U;
  std::uint32_t tier_touch_count = 0U;
  std::uint32_t nvme_stored_bytes = 0U;
  std::uint64_t tier_lru_tick = 0U;
  std::uint64_t tier_last_touch_tick = 0U;
  std::uint64_t l1_demote_tick = 0U;
  std::uint64_t l3_markov_next_id = 0U;
  std::uint64_t l3_markov_prev_id = 0U;
  std::int16_t l3_confirmed_stride = 0;
  bool nvme_spilled = false;
  bool nvme_dirty = false;
  bool nvme_zero_backed = false;
  bool nvme_lazy_alloc = false;
  bool nvme_spill_in_flight = false;
  bool nvme_spill_stale = false;
  bool nvme_mutated_after_spill = false;
  bool nvme_gpu_transient = false;
  bool nvme_in_place_updated = false;
  bool nvme_seen_readonly_gpu = false;
  bool l3_first_spill_recorded = false;
  bool nvme_discard_suppressed = false;
  bool arg_block_validated = false;
  bool arg_block_has_bda = false;
  std::uint64_t arg_block_bda_offset = 0U;
  std::unique_ptr<CachedLaunchPlan> cached_launch;
  std::uint64_t pin_dedup_epoch = 0U;
  std::shared_ptr<PreparedModule> prepared_module;
  std::unique_ptr<runtime::Kernel> runtime_kernel;
  uint32_t kernel_operation = 0U;
#if METAFLUX_DAEMON_CDEV_BACKEND
  mf_backend_memory_v1 cdev_backend_memory = 0U;
  mf_backend_module_v1 cdev_backend_module = 0U;
#endif

  [[nodiscard]] bool has_device_buffer() const noexcept { return device_buffer.valid(); }
  [[nodiscard]] std::uint64_t byte_size() const noexcept {
    if (logical_byte_size != 0U) {
      return logical_byte_size;
    }
    if (device_buffer.valid()) {
      return device_buffer.byte_count();
    }
    if (l2_host_slab.valid()) {
      return l2_host_slab.mapped_size();
    }
    return mapped_bytes.size() != 0U ? mapped_bytes.size()
                                     : static_cast<std::uint64_t>(owned_bytes.size());
  }
  [[nodiscard]] const std::uint8_t* data() const noexcept {
    if (device_buffer.valid()) {
      return static_cast<const std::uint8_t*>(device_buffer.mapped_ptr());
    }
    if (l2_host_slab.valid()) {
      return static_cast<const std::uint8_t*>(l2_host_slab.data());
    }
    return mapped_bytes.size() != 0U ? mapped_bytes.data() : owned_bytes.data();
  }
  [[nodiscard]] std::uint8_t* mutable_data() noexcept {
    if (device_buffer.valid()) {
      return static_cast<std::uint8_t*>(device_buffer.mapped_ptr());
    }
    if (l2_host_slab.valid()) {
      return static_cast<std::uint8_t*>(l2_host_slab.data());
    }
    return mapped_bytes.size() != 0U ? mapped_bytes.mutable_data() : owned_bytes.data();
  }
};

struct ControlReply final {
  mf_client_control_response_v1 response{};
  int payload_fd = -1;
  UniqueFd owned_payload;
};

struct CopyPathStatistics final {
  std::atomic<std::uint64_t> address_space_registrations{0U};
  std::atomic<std::uint64_t> direct_host_source_operations{0U};
  std::atomic<std::uint64_t> direct_host_source_bytes{0U};
  std::atomic<std::uint64_t> direct_host_destination_operations{0U};
  std::atomic<std::uint64_t> direct_host_destination_bytes{0U};
  std::atomic<std::uint64_t> staged_host_source_operations{0U};
  std::atomic<std::uint64_t> staged_host_source_bytes{0U};
  std::atomic<std::uint64_t> staged_host_destination_operations{0U};
  std::atomic<std::uint64_t> staged_host_destination_bytes{0U};
};

class Session;

class DataPlaneWorker {
public:
  virtual ~DataPlaneWorker() = default;
  [[nodiscard]] virtual mf_shared_status_v1 pump_once() noexcept = 0;
};

class EmbeddedCpuWorker final : public DataPlaneWorker {
public:
  explicit EmbeddedCpuWorker(Session& session) noexcept : session_(session) {}
  [[nodiscard]] mf_shared_status_v1 pump_once() noexcept override;

private:
  Session& session_;
};

#if METAFLUX_DAEMON_CDEV_BACKEND
class CdevDataPlaneWorker final : public DataPlaneWorker {
public:
  explicit CdevDataPlaneWorker(Session& session) noexcept : session_(session) {}
  [[nodiscard]] mf_shared_status_v1 pump_once() noexcept override;

private:
  Session& session_;
};
#endif

[[nodiscard]] mf_shared_status_v1 launch_cpu_artifact(void* owner,
                                                      std::span<const backend::Argument> arguments,
                                                      backend::LaunchDimensions dimensions,
                                                      std::stop_token cancellation);

[[nodiscard]] mf_shared_status_v1 validate_argument_block_v1(
    const std::uint8_t* bytes, std::uint64_t byte_count,
    const mf_bda_table_header_v1** out_bda_header = nullptr,
    const mf_bda_table_entry_v1** out_bda_entries = nullptr) noexcept;

class Session final {
public:
  Session(UniqueFd peer, ucred credentials, std::shared_ptr<CpuExecutionEngine> execution,
          std::shared_ptr<RegistryAuthority> registry_authority,
          std::shared_ptr<ProcessAuthority> process_authority,
          std::shared_ptr<ResourceAuthority> resource_authority,
          std::shared_ptr<CopyPathStatistics> copy_path_statistics, SessionLease session_lease,
          bool observer, NvmeTierSupervisor* nvme_supervisor = nullptr,
          std::shared_ptr<SharedVulkanRuntime> shared_vulkan_runtime = {}) noexcept;
  ~Session();

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] mf_shared_status_v1 initialize() noexcept;
  void serve(const mf_client_negotiation_request_v1& request, std::stop_token stop_token) noexcept;

private:
  friend class EmbeddedCpuWorker;
#if METAFLUX_DAEMON_CDEV_BACKEND
  friend class CdevDataPlaneWorker;
#endif
  [[nodiscard]] Object* find(std::uint64_t id) noexcept;
  [[nodiscard]] mf_shared_status_v1 resolve(std::uint64_t id, std::uint64_t generation,
                                            ObjectKind kind, Object*& out_object) noexcept;
  [[nodiscard]] mf_shared_status_v1 resolve_memory(std::uint64_t id, std::uint64_t generation,
                                                   bool for_write, Object*& out_object) noexcept;
  [[nodiscard]] mf_shared_status_v1 add_owned_object(ObjectKind kind, std::uint64_t byte_count,
                                                     std::uint64_t& out_id,
                                                     std::uint64_t& out_generation) noexcept;
  [[nodiscard]] mf_shared_status_v1 add_mapped_object(ObjectKind kind, std::uint32_t access_flags,
                                                      PayloadMapping mapping,
                                                      ArtifactSourceRange artifact_source,
                                                      std::uint64_t& out_id,
                                                      std::uint64_t& out_generation) noexcept;
  [[nodiscard]] mf_shared_status_v1 add_module(std::unique_ptr<PreparedModule> module,
                                               std::uint64_t& out_id,
                                               std::uint64_t& out_generation) noexcept;
  [[nodiscard]] mf_shared_status_v1 release_object(std::uint64_t id, std::uint64_t generation,
                                                   ObjectKind kind) noexcept;
  [[nodiscard]] bool handle_control_packet(ReceivedPacket packet) noexcept;
  [[nodiscard]] ControlReply control(const mf_client_control_request_v1& request, UniqueFd payload,
                                     bool process_was_admitted) noexcept;
#if METAFLUX_DAEMON_CDEV_BACKEND
  [[nodiscard]] static mf_shared_status_v1
  cdev_object_lookup(void* context, std::uint64_t object_id, std::uint64_t object_generation,
                     std::uint32_t expected_kind, bool for_write,
                     metaflux::transport::cdev::CdevObjectTableView* out) noexcept;
  [[nodiscard]] static mf_shared_status_v1
  cdev_memory_import(void* context, mf_backend_instance_v1 instance,
                     mf_backend_context_v1 backend_context, void* address, std::uint64_t byte_count,
                     metaflux::transport::cdev::CdevBackendMemoryReference* out) noexcept;
  [[nodiscard]] static mf_shared_status_v1
  cdev_launch_resolve(void* context, const mf_ring_descriptor_v1* request,
                      metaflux::transport::cdev::CdevLaunchResolution* out) noexcept;
  [[nodiscard]] static mf_shared_status_v1 cdev_memory_retain(void* context,
                                                              mf_backend_memory_v1 memory) noexcept;
  static void cdev_memory_release(void* context, mf_backend_memory_v1 memory) noexcept;
  [[nodiscard]] static mf_shared_status_v1 cdev_worker_lease_acquire(void* context) noexcept;
  static void cdev_worker_lease_release(void* context) noexcept;
  [[nodiscard]] static bool cdev_worker_rebind(void* context, std::uint64_t generation,
                                                metaflux::transport::cdev::WorkerQueueView* out_view,
                                                metaflux::transport::cdev::CdevBackendBinding* out_backend) noexcept;
  static void cdev_worker_retire(void* context) noexcept;
  [[nodiscard]] mf_shared_status_v1 initialize_cdev_backend() noexcept;
  [[nodiscard]] mf_shared_status_v1 bind_cdev_worker() noexcept;
  [[nodiscard]] mf_shared_status_v1 report_cdev_loss() noexcept;
  [[nodiscard]] mf_shared_status_v1 ensure_cdev_object_memory(
      Object& object, metaflux::transport::cdev::CdevBackendMemoryReference* out) noexcept;
  void release_cdev_payload_memory() noexcept;
  void retire_cdev_object_memory(Object& object) noexcept;
  void retire_cdev_module(Object& object) noexcept;
  void release_all_cdev_memories() noexcept;
  void destroy_cdev_backend() noexcept;
#endif
#if METAFLUX_DAEMON_CDEV_BACKEND
  [[nodiscard]] mf_shared_status_v1 pump_cdev_once() noexcept;
#endif
  static constexpr std::size_t kMaxInFlightGpuLaunches = 512U;
  static constexpr std::uint32_t kMaxUnflushedBdaLaunches = 32U;
  static constexpr std::uint32_t kL2FlushBatchLimit = 3U;
  [[nodiscard]] bool is_pure_ro_l2_streaming(bool launch_writes_host = false) const noexcept;
  [[nodiscard]] std::uint32_t l2_flush_launch_limit(bool pure_ro_128m = false) const noexcept;
  struct PendingGpuLaunch final {
    mf_ring_descriptor_v1 completion{};
    std::uint64_t async_ticket = 0U;
    std::uint64_t work_start_ns = 0U;
    bool memory_active = false;
    bool flushed = false;
    bool writes_host_memory = false;
    SmallPinIds pinned_ids;
  };
  struct TierStats final {
    std::uint64_t l1_hits = 0U;
    std::uint64_t l2_hits = 0U;
    std::uint64_t l3_loads = 0U;
    std::uint64_t l3_spills = 0U;
    std::uint64_t l3_clean_evicts = 0U;
    std::uint64_t l1_promotions = 0U;
    std::uint64_t l2_zc_imports = 0U;
    std::uint64_t host_zc_registrations = 0U;
    std::uint64_t async_launches = 0U;
    std::uint64_t async_flushes = 0U;
    std::uint64_t l2_pool_hits = 0U;
    std::uint64_t l2_pool_misses = 0U;
    std::uint64_t l2_pool_recycles = 0U;
    std::uint64_t l3_prefetch_hits = 0U;
    std::uint64_t l3_prefetch_enqueued = 0U;
    std::uint64_t l3_prefetch_cancels = 0U;
    std::uint64_t l3_prefetch_queued_evicts = 0U;
    std::uint64_t async_spills = 0U;
    std::uint64_t async_spill_reclaims = 0U;
    std::uint64_t zero_sync_evicts = 0U;
    std::uint64_t l3_load_skips = 0U;
    std::uint64_t nvme_zero_elided_writes = 0U;
    std::uint64_t nvme_zero_elided_reads = 0U;
    std::uint64_t evict_wait_ns = 0U;
    std::uint64_t prefetch_wait_ns = 0U;
    std::uint64_t retire_wait_ns = 0U;
    std::uint64_t h2d_copy_ns = 0U;
    std::uint64_t nvme_read_ns = 0U;
    std::uint64_t nvme_write_ns = 0U;
  };
  static constexpr std::size_t kStrideStreamCount = 8U;
  struct StrideStream final {
    std::uint32_t last_idx = 0U;
    std::int64_t stride = 0;
    std::uint32_t streak = 0U;
    std::uint64_t lru = 0U;
    std::uint64_t head_obj_id = 0U;
    std::uint64_t prev_obj_id = 0U;
    std::uint8_t arg_slot = 0U;
    bool for_write = false;
    bool hint_only = false;
    bool valid = false;
  };
  struct DeferredPrefetch final {
    std::uint32_t slot_idx = 0U;
    std::uint64_t object_id = 0U;
    std::uint64_t prev_object_id = 0U;
    std::uint64_t markov_next_hint = 0U;
    std::int64_t stride = 0;
    std::uint32_t streak = 0U;
    std::uint8_t arg_slot = 0U;
    bool allow_markov = true;
    bool valid = false;
  };
  struct UniqueBufRef final {
    Object* object = nullptr;
    bool writable = false;
    bool readable = false;
    bool discard_ok = false;
    bool resolved = false;
    std::uint8_t arg_slot = 0U;
    DeferredPrefetch deferred_prefetch{};
  };
  struct MarkovTargetCand final {
    std::uint64_t id = 0U;
    std::uint64_t logical_bytes = 0U;
    std::uint8_t arg_slot = 0U;
    bool writable = false;
    bool was_l3 = false;
    bool was_spilled = false;
  };
  struct PrefetchCandidate final {
    std::uint64_t id = 0U;
    std::uint32_t generation = 0U;
    std::uint32_t nvme_stored_bytes = 0U;
    std::uint64_t logical_bytes = 0U;
    LaunchGroupKey pf_group_key{};
    bool spill_in_flight = false;
  };
  struct PendingPostLaunchPrefetch final {
    std::array<std::uint64_t, LaunchGroupMarkov::kMaxTargets> cur_targets{};
    std::array<std::uint8_t, LaunchGroupMarkov::kMaxTargets> cur_target_arg_slots{};
    std::size_t cur_target_count = 0U;
    std::uint32_t prev_anchor = 0U;
    std::uint32_t cur_anchor = 0U;
    std::uint32_t group_sig = 0U;
    std::vector<DeferredPrefetch> deferred_refs;
    bool valid = false;
  };
  static constexpr std::size_t kKeepIdsCapacity =
      NvmePrefetcher::kMaxSlots + kStrideStreamCount + LaunchGroupMarkov::kMaxTargets;

  void unpin_launch_objects(const SmallPinIds& ids) noexcept;
  void recycle_pinned_ids(SmallPinIds& ids) noexcept {
    ids.inline_count = 0U;
    if (ids.overflow.capacity() == 0U) {
      return;
    }
    ids.overflow.clear();
    if (scratch_pinned_ids_.overflow.capacity() == 0U) {
      scratch_pinned_ids_.overflow = std::move(ids.overflow);
    } else if (pinned_ids_pool_.size() < kMaxInFlightGpuLaunches) {
      try {
        pinned_ids_pool_.push_back(std::move(ids.overflow));
      } catch (...) {
      }
    }
  }
  void bump_objects_mutation_epoch() noexcept {
    if (++objects_mutation_epoch_ == 0U) {
      objects_mutation_epoch_ = 1U;
    }
  }
  void flush_trace_buffer() noexcept;
  void emit_execution_trace(runtime::BackendKind backend, const std::string& executor_name,
                            const mf_ring_descriptor_v1& command,
                            std::uint32_t kernel_operation) noexcept;
  [[nodiscard]] mf_shared_status_v1 retire_completed_gpu_launches(bool wait_all) noexcept;
  [[nodiscard]] bool retire_oldest_in_flight_launch() noexcept;
  void synchronize_in_flight_launches() noexcept;
  void flush_gpu_batch_if_dirty() noexcept;
  static void flush_gpu_before_nvme_wait(void* ctx) noexcept;
  static void notify_spiller_demand_zero(void* ctx) noexcept;
  [[nodiscard]] bool acquire_l2_entry(std::uint64_t logical_bytes, L2SlabPool::Entry& out,
                                      bool prefer_registered = true,
                                      bool register_now = true) noexcept;
  [[nodiscard]] std::uint64_t live_l2_registered_bytes() const noexcept;
  [[nodiscard]] bool register_l2_slab(AnonymousHostSlab& slab,
                                      runtime::DeviceBuffer& out_buf) noexcept;
  [[nodiscard]] bool ensure_l2_gpu_registered(Object& obj) noexcept;
  [[nodiscard]] bool enqueue_dirty_l2_spill(Object& victim, std::uint64_t sz) noexcept;
  void recycle_l2_entry(L2SlabPool::Entry&& entry) noexcept;
  [[nodiscard]] bool can_keep_spill_registered() const noexcept { return false; }
  void update_l3_stride_detector(Object& cur_obj, std::uint32_t cur_slot_idx, bool for_write,
                                 std::uint8_t arg_slot, bool multi_tensor_launch,
                                 std::int64_t& out_stride, std::uint32_t& out_streak) noexcept;
  void reap_failed_prefetches() noexcept;
  [[nodiscard]] NvmePrefetcher::ClaimStatus try_claim_prefetch(std::uint64_t object_id,
                                                               std::uint32_t generation,
                                                               L2SlabPool::Entry& out) noexcept;
  void collect_ref_prefetch_candidates(
      std::uint32_t cur_slot_idx, std::uint64_t current_object_id, std::int64_t active_stride,
      std::uint32_t active_streak, bool allow_markov, std::size_t max_slots,
      std::size_t active_stream_count, std::span<const std::uint64_t> exclude_ids,
      std::array<PrefetchCandidate, NvmePrefetcher::kMaxSlots>& candidates,
      std::size_t& cand_count, std::array<std::uint64_t, kKeepIdsCapacity>& keep_ids,
      std::size_t& keep_count, std::uint64_t prev_object_id = 0U,
      std::uint32_t prev_anchor = 0U, std::uint64_t markov_next_hint = 0U) noexcept;
  void enqueue_prefetch_candidates(
      std::span<const PrefetchCandidate> candidates, std::span<const std::uint64_t> keep_span,
      std::span<const std::uint64_t> exclude_ids, std::size_t active_stream_count,
      std::size_t max_slots, std::size_t min_keep_in_flight, bool allow_stale_evict = true,
      bool pure_ro_streaming = false) noexcept;
  void maybe_schedule_prefetch(std::uint32_t cur_slot_idx, std::uint64_t current_object_id,
                               std::int64_t active_stride, std::uint32_t active_streak,
                               bool allow_markov = true,
                               std::uint64_t prev_object_id = 0U,
                               std::uint64_t markov_next_hint = 0U) noexcept;
  void run_post_launch_prefetch(bool just_launched_async) noexcept;
  void record_first_spill_markov(Object& victim) noexcept;
  void record_prefetch_cancels(std::uint64_t cancels, bool trigger_cooldown = true) noexcept;
  [[nodiscard]] std::size_t effective_wide_prefetch_cap(std::size_t max_slots,
                                                        bool pure_ro_streaming) const noexcept;
  void invalidate_object_prefetch(std::uint64_t object_id, std::uint32_t generation,
                                  bool trigger_cooldown = true,
                                  bool prune_markov_on_discard = false,
                                  bool* out_had_cancel = nullptr) noexcept;
  void shutdown_prefetcher() noexcept;
  void reap_detached_spill_entries() noexcept;
  void apply_completed_spill(CompletedSpill& cs, bool* out_any_failed = nullptr) noexcept;
  void reap_completed_spills(bool* out_any_failed = nullptr) noexcept;
  [[nodiscard]] bool wait_and_reap_one_spill(bool* out_any_failed = nullptr,
                                             std::uint64_t wake_if_free_bytes = 0U) noexcept;
  void shutdown_spiller() noexcept;
  void evict_l1_to_l2(std::uint64_t needed_bytes, std::uint64_t exclude_id = 0U) noexcept;
  void evict_l2_to_l3(std::uint64_t needed_bytes, std::uint64_t exclude_id = 0U) noexcept;
  void proactive_writeback_cold_dirty_l2(std::span<const std::uint64_t> exclude_ids = {},
                                         bool bulk_cold_load = false) noexcept;
  void track_l1_enter(Object* obj) noexcept;
  void track_l1_exit(Object* obj) noexcept;
  void track_l2_enter(Object* obj) noexcept;
  void track_l2_exit(Object* obj) noexcept;
  [[nodiscard]] mf_shared_status_v1 ensure_object_resident(
      Object& object, bool for_write, bool discard_contents = false,
      DeferredPrefetch* out_deferred_prefetch = nullptr, std::uint8_t arg_slot = 0U,
      bool multi_tensor_launch = false, bool for_gpu_launch = true) noexcept;
  void erase_object_nvme(Object& object) noexcept;
  void account_tier_release(const Object& object) noexcept;

  [[nodiscard]] mf_shared_status_v1 pump_once() noexcept;
  [[nodiscard]] std::uint32_t pump_launch_burst(bool& fatal_error) noexcept;
  [[nodiscard]] std::uint32_t pump_noop_burst(bool& fatal_error) noexcept;
  [[nodiscard]] mf_shared_status_v1 process_command(const mf_ring_descriptor_v1& command,
                                                    std::uint64_t& result_id,
                                                    std::uint64_t& result_generation,
                                                    std::uint64_t& timeline, std::uint64_t& detail,
                                                    bool& memory_active,
                                                    std::uint64_t& async_ticket,
                                                    SmallPinIds& pinned_ids);
  [[nodiscard]] mf_shared_status_v1 process_launch(const mf_ring_descriptor_v1& command,
                                                   bool& memory_active,
                                                   std::uint64_t& out_async_ticket,
                                                   SmallPinIds& out_pinned_ids,
                                                   Object* pre_module = nullptr,
                                                   Object* pre_argument_block = nullptr);
  [[nodiscard]] bool process_admitted() const noexcept {
    return process_registered_ && process_admission_ != nullptr &&
           process_admission_->admitted.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool process_tombstoned() const noexcept {
    return process_registered_ && process_admission_ != nullptr && !process_admitted();
  }
  [[nodiscard]] std::stop_token process_stop_token() const noexcept {
    return cached_stop_token_;
  }
  [[nodiscard]] std::uint64_t tombstone_deadline_ns() const noexcept {
    return process_tombstoned()
               ? process_admission_->tombstone_deadline_ns.load(std::memory_order_relaxed)
               : UINT64_C(0);
  }
  [[nodiscard]] bool tombstone_deadline_expired() const noexcept {
    const std::uint64_t deadline = tombstone_deadline_ns();
    return deadline != UINT64_C(0) && monotonic_time_ns_coarse() >= deadline;
  }
  [[nodiscard]] int tombstone_poll_timeout_ms() const noexcept {
    const std::uint64_t deadline = tombstone_deadline_ns();
    const std::uint64_t now = monotonic_time_ns_coarse();
    if (deadline == UINT64_C(0) || now >= deadline) {
      return 0;
    }
    constexpr std::uint64_t nanoseconds_per_millisecond = UINT64_C(1000000);
    const std::uint64_t remaining = deadline - now;
    const std::uint64_t rounded =
        remaining / nanoseconds_per_millisecond +
        (remaining % nanoseconds_per_millisecond != UINT64_C(0) ? 1U : 0U);
    return static_cast<int>(std::min<std::uint64_t>(rounded, kSessionPollMilliseconds));
  }
  [[nodiscard]] std::uint64_t device_generation() const noexcept {
    return registry_authority_->device_generation();
  }

  UniqueFd peer_;
  ucred credentials_{};
  mf_registry_view_id_v1 view_id_{};
  std::shared_ptr<CpuExecutionEngine> execution_;
  runtime::Session runtime_session_;
  BackendKind backend_kind_ = BackendKind::Cpu;
#if METAFLUX_DAEMON_CDEV_BACKEND
  const mf_backend_api_v1* cdev_backend_api_ = nullptr;
  mf_backend_instance_v1 cdev_backend_instance_ = 0U;
  mf_backend_context_v1 cdev_backend_context_ = 0U;
  mf_backend_queue_v1 cdev_backend_queue_ = 0U;
  metaflux::transport::cdev::CdevWorkerSession cdev_worker_session_;
  metaflux::transport::cdev::CdevObjectTableResolver cdev_resolver_;
  std::unique_ptr<metaflux::transport::cdev::CdevWorker> cdev_worker_;
  mf_backend_memory_v1 cdev_payload_backend_memory_ = 0U;
  bool cdev_lifecycle_attached_ = false;
#endif
  std::shared_ptr<RegistryAuthority> registry_authority_;
  std::shared_ptr<ProcessAuthority> process_authority_;
  std::shared_ptr<ResourceAuthority> resource_authority_;
  std::shared_ptr<CopyPathStatistics> copy_path_statistics_;
  SessionLease session_lease_;
  bool process_registered_ = false;
  bool observer_ = false;
  bool trace_execution_ = false;
  std::string trace_buf_;
  bool terminate_after_response_ = false;
  std::uint64_t negotiated_capabilities_ = 0;
  UniqueFd host_address_space_;
  // Declared strictly AFTER host_address_space_ so reverse destruction joins copy workers
  // before closing the /proc/<pid>/mem descriptor.
  std::atomic<int> peer_vm_io_state_{0};
  PeerCopyPool peer_copy_pool_;
  mf_client_ring_v1 submission_{};
  mf_client_ring_v1 completion_{};
  metaflux::backend::SlotTable<std::unique_ptr<Object>> objects_;
  std::uint64_t device_memory_bytes_ = 0U;
  std::uint64_t mapped_memory_bytes_ = 0U;
  std::vector<backend::cpu::Argument> launch_arguments_;
  struct PatchedTableSlot final {
    std::uint32_t arg_index = 0U;
    Object* table_memory = nullptr;
    std::uint64_t table_slice_offset = 0U;
    std::size_t slice_size = 0U;
    bool writable = false;
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint32_t> patched_offsets;
  };
  std::vector<PatchedTableSlot> patched_tables_;
  std::vector<runtime::BdaTablePatch> launch_bda_patches_;
  std::vector<UniqueBufRef> launch_unique_refs_;
  std::vector<MarkovTargetCand> launch_markov_cands_;
  std::vector<Object*> launch_extra_pin_objects_;
  SmallPinIds scratch_pinned_ids_;
  std::vector<std::vector<Object*>> pinned_ids_pool_;
  std::uint64_t objects_mutation_epoch_ = 1U;
  std::optional<mf_ring_descriptor_v1> pending_completion_;
  std::optional<mf_ring_descriptor_v1> deferred_ring_command_;
  std::deque<PendingGpuLaunch> in_flight_launches_;
  bool gpu_batch_dirty_ = false;
  bool pending_l2_flush_ = false;
  bool last_launch_writes_host_memory_ = false;
  std::uint64_t unflushed_l2_pinned_bytes_ = 0U;
  std::uint32_t unflushed_l2_launches_ = 0U;
  std::uint32_t unflushed_bda_launches_ = 0U;
  std::uint32_t unflushed_async_launches_ = 0U;
  std::uint32_t burst_flushes_since_idle_ = 0U;
  std::uint32_t sync_pingpong_streak_ = 0U;
  bool last_pump_single_sync_ = false;
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> vulkan_route_ref_;
  const std::uint32_t* vulkan_host_fence_ptr_ = nullptr;
  std::uint32_t vulkan_host_fence_hint_slot_ = 0U;
#endif
  bool daemon_async_launch_ = true;
  NvmeTierSupervisor* nvme_supervisor_ = nullptr;
  NvmeTierPolicy nvme_policy_{};
  bool nvme_tier_enabled_ = false;
  std::uint64_t l1_used_bytes_ = 0U;
  std::uint64_t l2_used_bytes_ = 0U;
  std::uint64_t l3_used_bytes_ = 0U;
  std::vector<L2SlabPool::Entry> scratch_detached_entries_;
  std::vector<Object*> l1_resident_objects_;
  std::vector<Object*> l2_resident_objects_;
  std::uint64_t tier_clock_ = 0U;
  std::uint64_t last_l1_promotion_clock_ = 0U;
  std::uint64_t last_nvme_obj_id_ = 0U;
  std::uint64_t last_first_spill_obj_id_ = 0U;
  std::uint32_t consecutive_cold_tier_allocs_ = 0U;
  std::uint32_t consecutive_cold_h2d_copies_ = 0U;
  bool has_large_tiered_objects_ = false;
  std::uint32_t prev_launch_anchor_id_ = 0U;
  std::uint32_t last_launch_anchor_id_ = 0U;
  std::uint32_t last_launch_group_sig_ = 0U;
  std::atomic<std::uint64_t> last_l3_read_ns_{0U};
  TierStats tier_stats_{};
  std::uint64_t pin_dedup_clock_ = 0U;
  std::uint32_t pump_retire_skip_ = 0U;
  std::size_t nvme_prefetch_slots_ = 0U;
  std::uint64_t pf_window_enqueued_ = 0U;
  std::uint64_t pf_window_cancels_ = 0U;
  std::uint64_t pf_wide_cooldown_enqueues_ = 0U;
  std::uint64_t pf_wide_backoff_mult_ = 1U;
  std::uint64_t pf_pure_ro_clean_streak_ = 0U;
  std::uint32_t pf_miss_streak_ = 0U;
  bool nvme_async_spill_enabled_ = false;
  std::array<StrideStream, kStrideStreamCount> stride_streams_{};
  std::uint64_t stride_clock_ = 0U;
  LaunchGroupMarkov launch_group_markov_{};
  PendingPostLaunchPrefetch pending_post_launch_prefetch_{};
  // Declared AFTER runtime_session_ and BEFORE nvme_prefetcher_ / nvme_spiller_ so reverse
  // destruction order stops/joins workers, drops detached buffers, clears pooled slabs, and
  // only then destroys runtime_session_.
  L2SlabPool l2_slab_pool_;
  NvmePrefetcher nvme_prefetcher_;
  NvmeSpiller nvme_spiller_;
  std::optional<ReceivedPacket> deferred_control_;
  std::uint64_t event_timeline_ = 0;
  std::uint64_t process_session_id_ = 0;
  std::shared_ptr<ProcessAdmission> process_admission_;
  std::stop_token cached_stop_token_;
#if METAFLUX_DAEMON_CDEV_BACKEND
  // Persistent object entries outlive resolver calls; temporary imports are
  // reclaimed when their last operation reference is released.
  struct CdevMemoryEntry final {
    bool persistent = false;
    bool retired = false;
    std::uint64_t active_references = 0U;
    metaflux::transport::cdev::CdevRegisteredMemory registered{};
  };
  std::unordered_map<mf_backend_memory_v1, CdevMemoryEntry> cdev_memories_;
#endif
};

} // namespace metaflux::service::detail

#endif

#include "metaflux/runtime/shm_broadcast.hpp"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace metaflux::runtime {
namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline std::uint64_t monotonic_ns() noexcept {
  struct timespec ts{};
  if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0U;
  }
  return static_cast<std::uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

constexpr bool is_power_of_two(std::uint32_t v) noexcept {
  return v >= 2U && (v & (v - 1U)) == 0U;
}

constexpr std::uint32_t align_up_64(std::uint32_t v) noexcept {
  return (v + 63U) & ~63U;
}

struct alignas(64) RingHeader {
  std::uint32_t magic;
  std::uint32_t version;
  std::uint32_t capacity_slots;
  std::uint32_t slot_payload_bytes;
  std::uint32_t slot_stride_bytes;
  std::uint32_t num_consumers;
  std::uint64_t reserved[5];

  alignas(64) std::atomic<std::uint64_t> write_seq;
  alignas(64) std::atomic<std::uint64_t> consumer_read_seq[ShmBroadcastRing::kMaxConsumers];
};

struct alignas(64) SlotHeader {
  std::uint32_t payload_bytes;
  std::uint32_t flags;
  std::uint64_t sequence;
  std::uint64_t reserved[6];
};

static_assert(sizeof(SlotHeader) == 64U);
static_assert((sizeof(RingHeader) % 64U) == 0U);

int create_anonymous_memfd(const char* name) noexcept {
#ifdef SYS_memfd_create
  return static_cast<int>(::syscall(SYS_memfd_create, name, MFD_CLOEXEC));
#else
  (void)name;
  errno = ENOSYS;
  return -1;
#endif
}

std::uint8_t* slot_ptr(void* base, std::uint32_t stride, std::uint64_t seq,
                       std::uint32_t mask) noexcept {
  const std::size_t idx = static_cast<std::size_t>(seq & mask);
  return static_cast<std::uint8_t*>(base) + sizeof(RingHeader) +
         idx * static_cast<std::size_t>(stride);
}

std::uint64_t slowest_consumer_seq(const RingHeader* hdr) noexcept {
  std::uint64_t min_seq = hdr->consumer_read_seq[0].load(std::memory_order_relaxed);
  for (std::uint32_t i = 1U; i < hdr->num_consumers; ++i) {
    const std::uint64_t s = hdr->consumer_read_seq[i].load(std::memory_order_relaxed);
    if (s < min_seq) {
      min_seq = s;
    }
  }
  return min_seq;
}

} // namespace

ShmBroadcastRing::~ShmBroadcastRing() { close(); }

ShmBroadcastRing::ShmBroadcastRing(ShmBroadcastRing&& other) noexcept
    : fd_(other.fd_), mapping_(other.mapping_), mapping_bytes_(other.mapping_bytes_),
      capacity_slots_(other.capacity_slots_), slot_payload_bytes_(other.slot_payload_bytes_),
      slot_stride_bytes_(other.slot_stride_bytes_), num_consumers_(other.num_consumers_),
      consumer_id_(other.consumer_id_), is_producer_(other.is_producer_) {
  other.fd_ = -1;
  other.mapping_ = nullptr;
  other.mapping_bytes_ = 0U;
  other.capacity_slots_ = 0U;
  other.slot_payload_bytes_ = 0U;
  other.slot_stride_bytes_ = 0U;
  other.num_consumers_ = 0U;
  other.consumer_id_ = 0U;
  other.is_producer_ = false;
}

ShmBroadcastRing& ShmBroadcastRing::operator=(ShmBroadcastRing&& other) noexcept {
  if (this != &other) {
    close();
    fd_ = other.fd_;
    mapping_ = other.mapping_;
    mapping_bytes_ = other.mapping_bytes_;
    capacity_slots_ = other.capacity_slots_;
    slot_payload_bytes_ = other.slot_payload_bytes_;
    slot_stride_bytes_ = other.slot_stride_bytes_;
    num_consumers_ = other.num_consumers_;
    consumer_id_ = other.consumer_id_;
    is_producer_ = other.is_producer_;
    other.fd_ = -1;
    other.mapping_ = nullptr;
    other.mapping_bytes_ = 0U;
    other.capacity_slots_ = 0U;
    other.slot_payload_bytes_ = 0U;
    other.slot_stride_bytes_ = 0U;
    other.num_consumers_ = 0U;
    other.consumer_id_ = 0U;
    other.is_producer_ = false;
  }
  return *this;
}

void ShmBroadcastRing::close() noexcept {
  if (mapping_ != nullptr && mapping_bytes_ != 0U) {
    ::munmap(mapping_, mapping_bytes_);
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = -1;
  mapping_ = nullptr;
  mapping_bytes_ = 0U;
  capacity_slots_ = 0U;
  slot_payload_bytes_ = 0U;
  slot_stride_bytes_ = 0U;
  num_consumers_ = 0U;
  consumer_id_ = 0U;
  is_producer_ = false;
}

bool ShmBroadcastRing::create_memfd(const Config& config, std::string* error) {
  close();
  if (!is_power_of_two(config.capacity_slots) || config.slot_payload_bytes == 0U ||
      config.num_consumers == 0U || config.num_consumers > kMaxConsumers) {
    if (error != nullptr) {
      *error = "invalid ShmBroadcastRing configuration";
    }
    return false;
  }
  const std::uint32_t payload_aligned = align_up_64(config.slot_payload_bytes);
  const std::uint32_t stride = static_cast<std::uint32_t>(sizeof(SlotHeader)) + payload_aligned;
  const std::size_t total_bytes =
      sizeof(RingHeader) +
      static_cast<std::size_t>(config.capacity_slots) * static_cast<std::size_t>(stride);

  const int fd = create_anonymous_memfd("metaflux-shm-bcast");
  if (fd < 0) {
    if (error != nullptr) {
      *error = "memfd_create failed";
    }
    return false;
  }
  if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
    ::close(fd);
    if (error != nullptr) {
      *error = "ftruncate failed";
    }
    return false;
  }
  void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    if (error != nullptr) {
      *error = "mmap failed";
    }
    return false;
  }
  std::memset(ptr, 0, sizeof(RingHeader));
  auto* hdr = static_cast<RingHeader*>(ptr);
  hdr->magic = kMagic;
  hdr->version = kVersion;
  hdr->capacity_slots = config.capacity_slots;
  hdr->slot_payload_bytes = payload_aligned;
  hdr->slot_stride_bytes = stride;
  hdr->num_consumers = config.num_consumers;
  hdr->write_seq.store(0U, std::memory_order_relaxed);
  for (std::uint32_t i = 0U; i < kMaxConsumers; ++i) {
    hdr->consumer_read_seq[i].store(0U, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);

  fd_ = fd;
  mapping_ = ptr;
  mapping_bytes_ = total_bytes;
  capacity_slots_ = config.capacity_slots;
  slot_payload_bytes_ = payload_aligned;
  slot_stride_bytes_ = stride;
  num_consumers_ = config.num_consumers;
  consumer_id_ = 0U;
  is_producer_ = true;
  return true;
}

bool ShmBroadcastRing::attach_fd(int fd, std::uint32_t consumer_id, std::string* error) {
  close();
  if (fd < 0) {
    if (error != nullptr) {
      *error = "invalid fd";
    }
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(RingHeader))) {
    if (error != nullptr) {
      *error = "fstat failed or file too small";
    }
    return false;
  }
  const int dup_fd = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
  if (dup_fd < 0) {
    if (error != nullptr) {
      *error = "dup fd failed";
    }
    return false;
  }
  const auto total_bytes = static_cast<std::size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, dup_fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(dup_fd);
    if (error != nullptr) {
      *error = "mmap failed";
    }
    return false;
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  const auto* hdr = static_cast<const RingHeader*>(ptr);
  const std::size_t expected_bytes =
      sizeof(RingHeader) +
      static_cast<std::size_t>(hdr->capacity_slots) * static_cast<std::size_t>(hdr->slot_stride_bytes);
  if (hdr->magic != kMagic || hdr->version != kVersion || !is_power_of_two(hdr->capacity_slots) ||
      hdr->num_consumers == 0U || hdr->num_consumers > kMaxConsumers ||
      consumer_id >= hdr->num_consumers || total_bytes < expected_bytes) {
    ::munmap(ptr, total_bytes);
    ::close(dup_fd);
    if (error != nullptr) {
      *error = "invalid ring header or consumer_id";
    }
    return false;
  }

  fd_ = dup_fd;
  mapping_ = ptr;
  mapping_bytes_ = total_bytes;
  capacity_slots_ = hdr->capacity_slots;
  slot_payload_bytes_ = hdr->slot_payload_bytes;
  slot_stride_bytes_ = hdr->slot_stride_bytes;
  num_consumers_ = hdr->num_consumers;
  consumer_id_ = consumer_id;
  is_producer_ = false;
  return true;
}

std::uint64_t ShmBroadcastRing::write_sequence() const noexcept {
  if (mapping_ == nullptr) {
    return 0U;
  }
  return static_cast<const RingHeader*>(mapping_)->write_seq.load(std::memory_order_acquire);
}

bool ShmBroadcastRing::try_publish(std::span<const std::uint8_t> payload, std::uint32_t flags,
                                   std::uint64_t* out_sequence) noexcept {
  if (mapping_ == nullptr || payload.size() > slot_payload_bytes_) {
    return false;
  }
  auto* hdr = static_cast<RingHeader*>(mapping_);
  const std::uint64_t wseq = hdr->write_seq.load(std::memory_order_relaxed);
  const std::uint64_t min_rseq = slowest_consumer_seq(hdr);
  if (wseq - min_rseq >= static_cast<std::uint64_t>(capacity_slots_)) {
    return false;
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  std::uint8_t* raw = slot_ptr(mapping_, slot_stride_bytes_, wseq, capacity_slots_ - 1U);
  auto* sh = reinterpret_cast<SlotHeader*>(raw);
  sh->payload_bytes = static_cast<std::uint32_t>(payload.size());
  sh->flags = flags;
  sh->sequence = wseq + 1U;
  if (!payload.empty()) {
    std::memcpy(raw + sizeof(SlotHeader), payload.data(), payload.size());
  }
  hdr->write_seq.store(wseq + 1U, std::memory_order_release);
  if (out_sequence != nullptr) {
    *out_sequence = wseq + 1U;
  }
  return true;
}

bool ShmBroadcastRing::publish(std::span<const std::uint8_t> payload, std::uint64_t timeout_ns,
                               std::uint32_t flags, std::uint64_t* out_sequence) noexcept {
  if (mapping_ == nullptr || payload.size() > slot_payload_bytes_) {
    return false;
  }
  auto* hdr = static_cast<RingHeader*>(mapping_);
  const std::uint64_t wseq = hdr->write_seq.load(std::memory_order_relaxed);
  const std::uint64_t deadline = (timeout_ns > 0U) ? (monotonic_ns() + timeout_ns) : 0U;
  std::uint32_t spins = 0U;
  while (wseq - slowest_consumer_seq(hdr) >= static_cast<std::uint64_t>(capacity_slots_)) {
    if (deadline != 0U && (spins & 63U) == 0U && monotonic_ns() >= deadline) {
      return false;
    }
    cpu_relax();
    ++spins;
    if (spins >= 4096U) {
      ::sched_yield();
      spins = 0U;
    }
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  std::uint8_t* raw = slot_ptr(mapping_, slot_stride_bytes_, wseq, capacity_slots_ - 1U);
  auto* sh = reinterpret_cast<SlotHeader*>(raw);
  sh->payload_bytes = static_cast<std::uint32_t>(payload.size());
  sh->flags = flags;
  sh->sequence = wseq + 1U;
  if (!payload.empty()) {
    std::memcpy(raw + sizeof(SlotHeader), payload.data(), payload.size());
  }
  hdr->write_seq.store(wseq + 1U, std::memory_order_release);
  if (out_sequence != nullptr) {
    *out_sequence = wseq + 1U;
  }
  return true;
}

bool ShmBroadcastRing::try_consume(std::span<std::uint8_t> out_buffer, std::uint32_t& out_bytes,
                                   std::uint32_t* out_flags, std::uint64_t* out_sequence,
                                   std::uint32_t consumer_id) noexcept {
  out_bytes = 0U;
  if (mapping_ == nullptr) {
    return false;
  }
  const std::uint32_t cid = (consumer_id == UINT32_MAX) ? consumer_id_ : consumer_id;
  if (cid >= num_consumers_) {
    return false;
  }
  auto* hdr = static_cast<RingHeader*>(mapping_);
  const std::uint64_t rseq = hdr->consumer_read_seq[cid].load(std::memory_order_relaxed);
  if (hdr->write_seq.load(std::memory_order_relaxed) <= rseq) {
    return false;
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  const std::uint8_t* raw = slot_ptr(mapping_, slot_stride_bytes_, rseq, capacity_slots_ - 1U);
  const auto* sh = reinterpret_cast<const SlotHeader*>(raw);
  if (sh->payload_bytes > out_buffer.size()) {
    return false;
  }
  if (sh->payload_bytes > 0U) {
    std::memcpy(out_buffer.data(), raw + sizeof(SlotHeader), sh->payload_bytes);
  }
  out_bytes = sh->payload_bytes;
  if (out_flags != nullptr) {
    *out_flags = sh->flags;
  }
  if (out_sequence != nullptr) {
    *out_sequence = sh->sequence;
  }
  hdr->consumer_read_seq[cid].store(rseq + 1U, std::memory_order_release);
  return true;
}

bool ShmBroadcastRing::consume(std::span<std::uint8_t> out_buffer, std::uint32_t& out_bytes,
                               std::uint64_t timeout_ns, std::uint32_t* out_flags,
                               std::uint64_t* out_sequence, std::uint32_t consumer_id) noexcept {
  out_bytes = 0U;
  if (mapping_ == nullptr) {
    return false;
  }
  const std::uint32_t cid = (consumer_id == UINT32_MAX) ? consumer_id_ : consumer_id;
  if (cid >= num_consumers_) {
    return false;
  }
  auto* hdr = static_cast<RingHeader*>(mapping_);
  const std::uint64_t rseq = hdr->consumer_read_seq[cid].load(std::memory_order_relaxed);
  const std::uint64_t deadline = (timeout_ns > 0U) ? (monotonic_ns() + timeout_ns) : 0U;
  std::uint32_t spins = 0U;
  while (hdr->write_seq.load(std::memory_order_relaxed) <= rseq) {
    if (deadline != 0U && (spins & 63U) == 0U && monotonic_ns() >= deadline) {
      return false;
    }
    cpu_relax();
    ++spins;
    if (spins >= 4096U) {
      ::sched_yield();
      spins = 0U;
    }
  }
  // DeepInfer-style single trailing acquire fence after relaxed spin succeeds.
  std::atomic_thread_fence(std::memory_order_acquire);
  const std::uint8_t* raw = slot_ptr(mapping_, slot_stride_bytes_, rseq, capacity_slots_ - 1U);
  const auto* sh = reinterpret_cast<const SlotHeader*>(raw);
  if (sh->payload_bytes > out_buffer.size()) {
    return false;
  }
  if (sh->payload_bytes > 0U) {
    std::memcpy(out_buffer.data(), raw + sizeof(SlotHeader), sh->payload_bytes);
  }
  out_bytes = sh->payload_bytes;
  if (out_flags != nullptr) {
    *out_flags = sh->flags;
  }
  if (out_sequence != nullptr) {
    *out_sequence = sh->sequence;
  }
  hdr->consumer_read_seq[cid].store(rseq + 1U, std::memory_order_release);
  return true;
}

} // namespace metaflux::runtime

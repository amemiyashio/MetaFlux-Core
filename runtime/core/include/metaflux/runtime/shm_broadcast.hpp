#ifndef METAFLUX_RUNTIME_SHM_BROADCAST_HPP
#define METAFLUX_RUNTIME_SHM_BROADCAST_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace metaflux::runtime {

// DeepInfer-style lock-free Single-Producer Multi-Consumer (SPMC) shared-memory
// broadcast ring:
//  - Power-of-2 ring capacity backed by memfd_create (zero /dev/shm leak residue)
//    or named POSIX SHM with immediate unlink-on-attach option.
//  - Monotonic 64-bit sequence cursors, relaxed backpressure polling with cpu_relax(),
//    and single trailing memory_order_acquire fence before payload read.
class ShmBroadcastRing final {
public:
  static constexpr std::uint32_t kMaxConsumers = 64U;
  static constexpr std::uint32_t kMagic = UINT32_C(0x4D464243); // "MFBC"
  static constexpr std::uint32_t kVersion = 1U;

  struct Config {
    std::uint32_t capacity_slots = 256U;     // Must be power of 2 >= 2
    std::uint32_t slot_payload_bytes = 4096U; // Rounded up to 64B alignment
    std::uint32_t num_consumers = 1U;        // 1 .. kMaxConsumers
  };

  ShmBroadcastRing() = default;
  ~ShmBroadcastRing();
  ShmBroadcastRing(const ShmBroadcastRing&) = delete;
  ShmBroadcastRing& operator=(const ShmBroadcastRing&) = delete;
  ShmBroadcastRing(ShmBroadcastRing&& other) noexcept;
  ShmBroadcastRing& operator=(ShmBroadcastRing&& other) noexcept;

  // Create an anonymous memfd-backed broadcast ring (producer side).
  [[nodiscard]] bool create_memfd(const Config& config, std::string* error = nullptr);

  // Attach a consumer (or duplicate producer view) to an existing ring FD.
  [[nodiscard]] bool attach_fd(int fd, std::uint32_t consumer_id, std::string* error = nullptr);

  void close() noexcept;

  [[nodiscard]] bool valid() const noexcept { return mapping_ != nullptr && fd_ >= 0; }
  [[nodiscard]] int fd() const noexcept { return fd_; }
  [[nodiscard]] std::uint32_t capacity_slots() const noexcept { return capacity_slots_; }
  [[nodiscard]] std::uint32_t slot_payload_bytes() const noexcept { return slot_payload_bytes_; }
  [[nodiscard]] std::uint32_t num_consumers() const noexcept { return num_consumers_; }
  [[nodiscard]] std::uint64_t write_sequence() const noexcept;

  // Non-blocking publish (returns false if slowest active consumer has not caught up).
  [[nodiscard]] bool try_publish(std::span<const std::uint8_t> payload,
                                 std::uint32_t flags = 0U,
                                 std::uint64_t* out_sequence = nullptr) noexcept;

  // Blocking publish with relaxed spin + cpu_relax() up to timeout_ns (0 = wait forever).
  [[nodiscard]] bool publish(std::span<const std::uint8_t> payload,
                             std::uint64_t timeout_ns = 0U,
                             std::uint32_t flags = 0U,
                             std::uint64_t* out_sequence = nullptr) noexcept;

  // Non-blocking consume for `consumer_id` (uses attached consumer_id_ if UINT32_MAX).
  [[nodiscard]] bool try_consume(std::span<std::uint8_t> out_buffer,
                                 std::uint32_t& out_bytes,
                                 std::uint32_t* out_flags = nullptr,
                                 std::uint64_t* out_sequence = nullptr,
                                 std::uint32_t consumer_id = UINT32_MAX) noexcept;

  // Blocking consume with relaxed spin + cpu_relax() + single trailing acquire fence.
  [[nodiscard]] bool consume(std::span<std::uint8_t> out_buffer,
                             std::uint32_t& out_bytes,
                             std::uint64_t timeout_ns = 0U,
                             std::uint32_t* out_flags = nullptr,
                             std::uint64_t* out_sequence = nullptr,
                             std::uint32_t consumer_id = UINT32_MAX) noexcept;

private:
  int fd_ = -1;
  void* mapping_ = nullptr;
  std::size_t mapping_bytes_ = 0U;
  std::uint32_t capacity_slots_ = 0U;
  std::uint32_t slot_payload_bytes_ = 0U;
  std::uint32_t slot_stride_bytes_ = 0U;
  std::uint32_t num_consumers_ = 0U;
  std::uint32_t consumer_id_ = 0U;
  bool is_producer_ = false;
};

} // namespace metaflux::runtime

#endif

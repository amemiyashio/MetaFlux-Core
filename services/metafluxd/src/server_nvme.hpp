#ifndef METAFLUX_SERVICE_SERVER_NVME_HPP
#define METAFLUX_SERVICE_SERVER_NVME_HPP

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "kvd_engine.hpp"
#include "kvd_http.hpp"

namespace metaflux::service {

struct NvmeTierPolicy {
  std::uint64_t l1_budget_bytes = UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
  std::uint64_t l2_budget_bytes = UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
  std::uint64_t min_tier_bytes = UINT64_C(65536);
};

/* Embedded NVMe KV tiering & optional HTTP prefix-caching proxy supervisor
 * owned by metafluxd. Activates when METAFLUX_NVME_AUTO=1, METAFLUX_NVME_DIR,
 * or METAFLUX_NVME_HTTP_PORT is configured; zero cost when disabled. */
class NvmeTierSupervisor {
 public:
  static constexpr std::uint64_t kTensorChunkBytes = UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024);

  NvmeTierSupervisor();
  ~NvmeTierSupervisor();

  NvmeTierSupervisor(const NvmeTierSupervisor&) = delete;
  NvmeTierSupervisor& operator=(const NvmeTierSupervisor&) = delete;

  /* Returns true if NVMe tiering was enabled and initialized cleanly. */
  bool start_from_environment();
  void stop();

  bool active() const { return active_; }
  bool compress_enabled() const noexcept { return compress_enabled_; }
  uint16_t http_port() const { return http_port_; }
  std::string summary() const;
  NvmeTierPolicy policy() const { return policy_; }
  std::uint64_t virtual_memory_capacity_bytes(std::uint64_t default_capacity) const;

  /* Attempts lossless ephemeral compression of a single <= 32 MiB chunk into a
   * thread-local 4 KiB-aligned O_DIRECT buffer so callers (e.g. NvmeSpiller workers)
   * can compress in parallel BEFORE taking the LBA reservation turn.
   * Returns nullptr when bypassed/incompressible (out_stored_bytes = 0). */
  const void* try_compress_chunk(const void* data, std::uint64_t byte_count,
                                 std::uint32_t& out_stored_bytes) noexcept;
  bool compress_chunk_into(const void* data, std::uint64_t byte_count, void* dst,
                           std::size_t dst_cap, std::uint32_t& out_stored_bytes) noexcept;
  bool decompress_chunk(const void* comp_data, std::uint32_t comp_bytes, void* dst,
                        std::uint64_t logical_bytes, bool allow_parallel = false) noexcept;

  /* Thread-safe 3-tier CUDA tensor spill / restore / erase over io_uring NVMe. */
  struct BatchPutItem final {
    std::uint64_t object_id = 0U;
    std::uint32_t generation = 0U;
    const void* data = nullptr;
    std::uint64_t byte_count = 0U;
    const void* precomp_data = nullptr;
    std::uint32_t precomp_bytes = 0U;
    bool precomp_attempted = false;
    std::uint32_t out_stored_bytes = 0U;
  };
  bool put_tensor(std::uint64_t incarnation, std::uint64_t session_id, std::uint64_t object_id,
                  std::uint32_t generation, const void* data, std::uint64_t byte_count,
                  std::uint32_t* out_stored_bytes = nullptr);
  bool put_tensor_ordered(std::uint64_t incarnation, std::uint64_t session_id,
                          std::uint64_t object_id, std::uint32_t generation, const void* data,
                          std::uint64_t byte_count, mf_kvstore_reserved_fn on_reserved,
                          void* on_reserved_ctx, const void* precomp_data = nullptr,
                          std::uint32_t precomp_bytes = 0U,
                          std::uint32_t* out_stored_bytes = nullptr,
                          bool precomp_attempted = false);
  bool put_tensors_batch(std::uint64_t incarnation, std::uint64_t session_id,
                         BatchPutItem* items, std::size_t count);
  bool get_tensor(std::uint64_t incarnation, std::uint64_t session_id, std::uint64_t object_id,
                  std::uint32_t generation, void* out_data, std::uint64_t byte_count,
                  std::uint64_t out_buffer_cap = 0U, std::uint32_t hint_stored_bytes = 0U,
                  void (*on_dma_done)(void*) noexcept = nullptr,
                  void* on_dma_done_ctx = nullptr);
  void erase_tensor(std::uint64_t incarnation, std::uint64_t session_id, std::uint64_t object_id,
                    std::uint32_t generation, std::uint64_t byte_count);
  void trim_empty_segment() noexcept;

 private:
  struct CodecModeStats;
  struct MultiChunkCodecPool;
  bool decompress_chunk_with_optional_parallel(const void* comp_data, std::uint32_t comp_bytes,
                                               void* dst, std::uint64_t logical_bytes,
                                               bool allow_parallel) noexcept;
  void stop_locked();

  mutable std::mutex lifecycle_mutex_;
  std::unique_ptr<metaflux::kvd::KvDaemonEngine> engine_;
  std::unique_ptr<metaflux::kvd::KvHttpServer> http_server_;
  std::thread http_thread_;
  NvmeTierPolicy policy_{};
  uint16_t http_port_ = 0;
  bool active_ = false;
  bool compress_enabled_ = false;
  bool mode_stats_enabled_ = false;
  bool codec_timing_enabled_ = false;
  std::unique_ptr<CodecModeStats> codec_mode_stats_;
  std::unique_ptr<MultiChunkCodecPool> codec_pool_;
  std::atomic<std::uint64_t> codec_raw_in_bytes_{0U};
  std::atomic<std::uint64_t> codec_stored_out_bytes_{0U};
  std::atomic<std::uint64_t> codec_comp_puts_{0U};
  std::atomic<std::uint64_t> codec_raw_puts_{0U};
  std::atomic<std::uint64_t> codec_comp_gets_{0U};
  std::atomic<std::uint64_t> codec_zero_chunks_{0U};
  std::atomic<std::uint64_t> codec_enc_ns_{0U};
  std::atomic<std::uint64_t> codec_dec_ns_{0U};
};

/* CLI helper for `metafluxd --nvme-check [--json]`. */
int run_nvme_check_cli(bool emit_json);

}  // namespace metaflux::service

#endif

#ifndef METAFLUX_SERVICE_SERVER_NVME_HPP
#define METAFLUX_SERVICE_SERVER_NVME_HPP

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
  NvmeTierSupervisor() = default;
  ~NvmeTierSupervisor();

  NvmeTierSupervisor(const NvmeTierSupervisor&) = delete;
  NvmeTierSupervisor& operator=(const NvmeTierSupervisor&) = delete;

  /* Returns true if NVMe tiering was enabled and initialized cleanly. */
  bool start_from_environment();
  void stop();

  bool active() const { return active_; }
  uint16_t http_port() const { return http_port_; }
  std::string summary() const;
  NvmeTierPolicy policy() const { return policy_; }
  std::uint64_t virtual_memory_capacity_bytes(std::uint64_t default_capacity) const;

  /* Thread-safe 3-tier CUDA tensor spill / restore / erase over io_uring NVMe. */
  bool put_tensor(std::uint64_t incarnation, std::uint64_t session_id, std::uint64_t object_id,
                  std::uint32_t generation, const void* data, std::uint64_t byte_count);
  bool put_tensor_ordered(std::uint64_t incarnation, std::uint64_t session_id,
                          std::uint64_t object_id, std::uint32_t generation, const void* data,
                          std::uint64_t byte_count, mf_kvstore_reserved_fn on_reserved,
                          void* on_reserved_ctx);
  bool get_tensor(std::uint64_t incarnation, std::uint64_t session_id, std::uint64_t object_id,
                  std::uint32_t generation, void* out_data, std::uint64_t byte_count,
                  std::uint64_t out_buffer_cap = 0U);
  void erase_tensor(std::uint64_t incarnation, std::uint64_t session_id, std::uint64_t object_id,
                    std::uint32_t generation, std::uint64_t byte_count);

 private:
  void stop_locked();

  mutable std::mutex lifecycle_mutex_;
  std::unique_ptr<metaflux::kvd::KvDaemonEngine> engine_;
  std::unique_ptr<metaflux::kvd::KvHttpServer> http_server_;
  std::thread http_thread_;
  NvmeTierPolicy policy_{};
  uint16_t http_port_ = 0;
  bool active_ = false;
};

/* CLI helper for `metafluxd --nvme-check [--json]`. */
int run_nvme_check_cli(bool emit_json);

}  // namespace metaflux::service

#endif

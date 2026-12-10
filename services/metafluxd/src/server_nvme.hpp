#ifndef METAFLUX_SERVICE_SERVER_NVME_HPP
#define METAFLUX_SERVICE_SERVER_NVME_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#include "kvd_engine.hpp"
#include "kvd_http.hpp"

namespace metaflux::service {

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

 private:
  std::unique_ptr<metaflux::kvd::KvDaemonEngine> engine_;
  std::unique_ptr<metaflux::kvd::KvHttpServer> http_server_;
  std::thread http_thread_;
  uint16_t http_port_ = 0;
  bool active_ = false;
};

/* CLI helper for `metafluxd --nvme-check [--json]`. */
int run_nvme_check_cli(bool emit_json);

}  // namespace metaflux::service

#endif

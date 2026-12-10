#include "server_nvme.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace metaflux::service {

namespace {

static bool env_nonempty(const char* name, std::string& out) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return false;
  out = v;
  return true;
}

static bool env_is_one(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && std::strcmp(v, "1") == 0;
}

static std::string resolve_default_nvme_dir() {
  std::string dir;
  if (env_nonempty("METAFLUX_NVME_DIR", dir)) return dir;
  if (env_nonempty("XDG_CACHE_HOME", dir)) return dir + "/metaflux/kvstore";
  if (env_nonempty("HOME", dir)) return dir + "/.cache/metaflux/kvstore";
  return "/tmp/metaflux-kvstore";
}

}  // namespace

NvmeTierSupervisor::~NvmeTierSupervisor() { stop(); }

bool NvmeTierSupervisor::start_from_environment() {
  stop();
  std::string dir_env, http_port_env;
  const bool has_dir = env_nonempty("METAFLUX_NVME_DIR", dir_env);
  const bool has_http = env_nonempty("METAFLUX_NVME_HTTP_PORT", http_port_env);
  const bool auto_on = env_is_one("METAFLUX_NVME_AUTO");

  if (!has_dir && !has_http && !auto_on) {
    return false;
  }

  metaflux::kvd::KvDaemonOptions dopts;
  dopts.store_dir = has_dir ? dir_env : resolve_default_nvme_dir();
  (void)env_nonempty("METAFLUX_NVME_CACHE_DIR", dopts.cache_dir);
  dopts.quick_calibrate = true;
  dopts.skip_calibration = (std::getenv("METAFLUX_NVME_CALIBRATE") != nullptr &&
                            std::strcmp(std::getenv("METAFLUX_NVME_CALIBRATE"), "0") == 0);

  engine_ = std::make_unique<metaflux::kvd::KvDaemonEngine>();
  int rc = engine_->initialize(dopts);
  if (rc != MF_KV_OK) {
    std::cerr << "metafluxd: NVMe KV tier disabled (rc=" << rc << ")\n";
    engine_.reset();
    return false;
  }

  active_ = true;
  std::cerr << "metafluxd: " << engine_->summary_line() << '\n';

  if (has_http) {
    metaflux::kvd::KvHttpServerConfig hcfg;
    hcfg.listen_port = static_cast<uint16_t>(std::atoi(http_port_env.c_str()));
    std::string up_port_env;
    if (env_nonempty("METAFLUX_NVME_UPSTREAM_PORT", up_port_env)) {
      hcfg.upstream_port = static_cast<uint16_t>(std::atoi(up_port_env.c_str()));
    }
    if (!env_nonempty("METAFLUX_NVME_SLOT_DIR", hcfg.slot_cache_dir)) {
      hcfg.slot_cache_dir = dopts.store_dir + "/slots";
    }
    (void)env_nonempty("METAFLUX_NVME_MODEL", hcfg.default_model);
    hcfg.async_persist = true;

    http_server_ = std::make_unique<metaflux::kvd::KvHttpServer>(*engine_, hcfg);
    int bound = http_server_->start();
    if (bound > 0) {
      http_port_ = static_cast<uint16_t>(bound);
      http_thread_ = std::thread([this]() { http_server_->serve_forever(); });
      std::cerr << "metafluxd: embedded NVMe KV HTTP proxy listening on "
                << hcfg.listen_host << ":" << http_port_
                << " -> upstream " << hcfg.upstream_host << ":"
                << hcfg.upstream_port << '\n';
    } else {
      std::cerr << "metafluxd: warning: failed to bind embedded NVMe HTTP port "
                << hcfg.listen_port << '\n';
      http_server_.reset();
    }
  }
  return true;
}

void NvmeTierSupervisor::stop() {
  if (http_server_) {
    http_server_->stop();
  }
  if (http_thread_.joinable()) {
    http_thread_.join();
  }
  http_server_.reset();
  http_port_ = 0;

  if (engine_) {
    const mf_kvstore_stats_t st = engine_->stats();
    std::cerr << "metafluxd: nvme-kvstore entries=" << st.entry_count
              << " live-bytes=" << st.live_bytes << " hits=" << st.hit_count
              << " misses=" << st.miss_count << " puts=" << st.put_count
              << '\n';
    engine_->shutdown();
    engine_.reset();
  }
  active_ = false;
}

std::string NvmeTierSupervisor::summary() const {
  return engine_ ? engine_->summary_line() : "NVMe[inactive]";
}

int run_nvme_check_cli(bool emit_json) {
  metaflux::kvd::KvDaemonOptions dopts;
  dopts.store_dir = resolve_default_nvme_dir();
  (void)env_nonempty("METAFLUX_NVME_CACHE_DIR", dopts.cache_dir);
  dopts.quick_calibrate = true;
  dopts.skip_calibration = (std::getenv("METAFLUX_NVME_CALIBRATE") != nullptr &&
                            std::strcmp(std::getenv("METAFLUX_NVME_CALIBRATE"), "0") == 0);

  metaflux::kvd::KvDaemonEngine engine;
  int rc = engine.initialize(dopts);
  if (rc != MF_KV_OK) {
    std::cerr << "metafluxd: --nvme-check failed (rc=" << rc << ")\n";
    return 1;
  }
  if (emit_json) {
    std::cout << engine.report_json() << '\n';
  } else {
    std::cout << "metafluxd: " << engine.summary_line() << '\n';
  }
  engine.shutdown();
  return 0;
}

}  // namespace metaflux::service

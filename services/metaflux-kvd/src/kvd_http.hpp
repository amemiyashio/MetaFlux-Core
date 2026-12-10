#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "kvd_engine.hpp"

namespace metaflux::kvd {

struct KvHttpServerConfig {
  std::string listen_host = "127.0.0.1";
  uint16_t listen_port = 8090;
  std::string upstream_host = "127.0.0.1";
  uint16_t upstream_port = 8080;
  std::string slot_cache_dir; /* shared directory passed to llama-server --slot-save-path */
  std::string default_model = "default";
  uint32_t default_slot_id = 0;
  uint32_t auto_save_min_prompt_tokens = 256;
};

class KvHttpServer {
 public:
  KvHttpServer(KvDaemonEngine& engine, KvHttpServerConfig cfg);
  ~KvHttpServer();

  KvHttpServer(const KvHttpServer&) = delete;
  KvHttpServer& operator=(const KvHttpServer&) = delete;

  /* Bind and listen; returns bound port (> 0) or -1 on error. */
  int start();
  /* Blocking accept loop until stop() is called. */
  void serve_forever();
  /* Stop accept loop and close listening socket. */
  void stop();

  uint16_t bound_port() const { return bound_port_; }

 private:
  void handle_client(int client_fd);
  std::string handle_request(const std::string& method, const std::string& path,
                             const std::string& body, int& out_status,
                             std::string& out_content_type);
  bool http_post_upstream(const std::string& path, const std::string& body,
                          int& out_status, std::string& out_resp_body);

  KvDaemonEngine& engine_;
  KvHttpServerConfig cfg_;
  int listen_fd_ = -1;
  uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
};

}  // namespace metaflux::kvd

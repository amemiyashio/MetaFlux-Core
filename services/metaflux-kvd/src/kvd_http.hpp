#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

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
  bool async_persist = true; /* offload NVMe slot write to background worker */
};

class KvHttpServer {
 public:
  KvHttpServer(KvDaemonEngine& engine, KvHttpServerConfig cfg);
  ~KvHttpServer();

  KvHttpServer(const KvHttpServer&) = delete;
  KvHttpServer& operator=(const KvHttpServer&) = delete;

  /* Bind, start background persist worker, and listen; returns bound port (> 0) or -1. */
  int start();
  /* Blocking accept loop until stop() is called. */
  void serve_forever();
  /* Stop accept loop, drain pending background persist jobs, and close socket. */
  void stop();
  /* Wait until all queued background NVMe persist jobs have completed. */
  void drain_persist_queue();

  uint16_t bound_port() const { return bound_port_; }
  size_t pending_persist_jobs() const;

 private:
  struct PersistJob {
    std::string model;
    std::string prefix_key;
    std::string slot_file_path;
  };

  void persist_worker_loop();
  void enqueue_persist(std::string model, std::string prefix_key,
                       std::string slot_file_path);

  void handle_client(int client_fd);
  bool stream_proxy_upstream(int client_fd, const std::string& path,
                             const std::string& body);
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
  std::atomic<uint64_t> save_seq_{0};

  mutable std::mutex persist_mu_;
  std::condition_variable persist_cv_;
  std::condition_variable persist_done_cv_;
  std::deque<PersistJob> persist_queue_;
  bool persist_stop_ = false;
  bool persist_busy_ = false;
  std::thread persist_thread_;
};

}  // namespace metaflux::kvd

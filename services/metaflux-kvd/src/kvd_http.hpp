#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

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
    int memfd = -1; /* >= 0 => zero-disk memfd owned by worker */
  };

  struct MemfdBucket {
    int fd = -1;
    void* map = nullptr;
    size_t cap = 0;
    std::string symlink_fname;
    bool in_use = false;
  };
  static constexpr size_t kNumMemfdBuckets = 4U;
  static constexpr size_t kRestoreBanks = 4U;
  static constexpr size_t kMaxSlots = 16U;

  struct SlotState {
    bool busy = false;
    uint64_t last_use = 0;
    std::string resident_key;
  };

  struct BurstWaiter {
    int fd = -1;
    char last_byte = '\0';
    bool released = false;
    bool send_ok = false;
  };

  void persist_worker_loop();
  void enqueue_persist(std::string model, std::string prefix_key,
                       std::string slot_file_path, int memfd = -1);

  static size_t memfd_bucket_index(uint32_t payload_bytes);
  static size_t active_restore_banks_for_bucket(size_t bucket_idx);
  size_t acquire_restore_bank(size_t bucket_idx, bool parallel_mode);
  void release_restore_bank(size_t bucket_idx, size_t bank);
  bool ensure_bucket_ready(size_t bucket_idx, size_t bank = 0U);
  void prewarm_restore_bucket_bank(size_t bucket_idx, size_t bank, uint32_t payload_bytes);
  void prewarm_restore_bucket(uint32_t payload_bytes);
  void release_memfd_buckets();
  bool has_memfd_ipc() const;

  void ensure_slots_detected();
  uint64_t acquire_slot(bool has_explicit_slot, uint64_t explicit_slot,
                        const std::string& res_key);
  void release_slot(uint64_t slot_id);
  std::string get_slot_resident_key(uint64_t slot_id);
  void set_slot_resident_key(uint64_t slot_id, const std::string& res_key);

  bool restore_slot_into_upstream(const std::string& model,
                                  const std::string& prefix_key,
                                  uint64_t slot_id, double* out_nvme_ms,
                                  double* out_upstream_ms, bool* out_used_memfd,
                                  bool parallel_mode = false);
  bool restore_slot_parallel_coalesced(const std::string& model,
                                       const std::string& prefix_key,
                                       uint64_t slot_id,
                                       const std::string& res_key,
                                       uint32_t cur_slots,
                                       bool* ingress_token = nullptr,
                                       bool* out_post_restore_token = nullptr);
  static uint32_t burst_coalesce_ms(uint32_t cur_slots = 2U) noexcept;
  void release_ingress_parse_token();
  void release_post_restore_token();
  bool coalesce_and_send_last_byte(int ufd, char last_byte, uint32_t cur_slots,
                                   bool* ingress_token,
                                   bool* post_restore_token);
  bool save_slot_from_upstream(const std::string& model,
                               const std::string& prefix_key, uint64_t slot_id,
                               bool async_mode, double* out_upstream_ms,
                               double* out_nvme_ms, bool* out_used_memfd,
                               bool parallel_mode = false);
  void close_upstream_conn();
  int connect_upstream();

  void handle_client(int client_fd);
  bool stream_proxy_upstream(int client_fd, const std::string& path,
                             const std::string& body, bool* out_http_ok = nullptr,
                             uint32_t coalesce_slots = 1U,
                             bool* ingress_token = nullptr,
                             bool* post_restore_token = nullptr);
  std::string handle_request(const std::string& method, const std::string& path,
                             const std::string& head, const std::string& body,
                             int& out_status, std::string& out_content_type,
                             bool* ingress_token = nullptr);
  bool http_post_upstream(const std::string& path, const std::string& body,
                          int& out_status, std::string& out_resp_body);
  bool http_post_upstream_isolated(const std::string& path,
                                   const std::string& body, int& out_status,
                                   std::string& out_resp_body,
                                   uint32_t coalesce_slots = 1U,
                                   bool* ingress_token = nullptr,
                                   bool* post_restore_token = nullptr);
  bool http_get_upstream(const std::string& path, int& out_status,
                         std::string& out_resp_body);

  KvDaemonEngine& engine_;
  KvHttpServerConfig cfg_;
  int listen_fd_ = -1;
  int upstream_fd_ = -1;
  std::mutex bank_pool_mu_;
  std::condition_variable bank_pool_cv_;
  MemfdBucket memfd_buckets_[kNumMemfdBuckets][kRestoreBanks];
  uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::atomic<bool> memfd_ipc_used_{false};
  std::atomic<uint64_t> save_seq_{0};
  std::atomic<uint64_t> slot_resident_skips_{0};
  std::atomic<uint64_t> last_restore_nvme_us_{0};
  std::atomic<uint64_t> last_restore_upstream_us_{0};
  std::atomic<uint32_t> max_concurrent_slots_{0};
  std::atomic<uint64_t> concurrent_dispatches_{0};

  std::mutex upstream_mu_;
  std::mutex slots_probe_mu_;
  std::mutex slots_mu_;
  std::condition_variable slots_cv_;
  SlotState slot_states_[kMaxSlots];
  uint32_t num_slots_ = 1U;
  bool slots_detected_ = false;
  uint64_t slot_clock_ = 0U;
  uint32_t active_slot_dispatches_ = 0U;

  std::mutex clients_mu_;
  std::condition_variable clients_cv_;
  uint32_t active_clients_ = 0U;

  std::mutex restore_gate_mu_;
  std::condition_variable restore_gate_cv_;
  uint32_t active_restores_ = 0U;
  uint64_t restore_gate_epoch_ = 0U;
  std::vector<bool*> restore_handoffs_;

  std::mutex burst_mu_;
  std::condition_variable burst_cv_;
  uint32_t ingress_parsing_ = 0U;
  uint32_t burst_restores_in_flight_ = 0U;
  uint32_t post_restore_pending_ = 0U;
  uint64_t burst_activity_seq_ = 0U;
  std::vector<BurstWaiter*> burst_waiters_;

  mutable std::mutex persist_mu_;
  std::condition_variable persist_cv_;
  std::condition_variable persist_done_cv_;
  std::deque<PersistJob> persist_queue_;
  bool persist_stop_ = false;
  bool persist_busy_ = false;
  std::thread persist_thread_;
};

}  // namespace metaflux::kvd

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "metaflux/contracts/storage/storage.h"
#include "metaflux/storage/kvstore/kvstore.h"

namespace metaflux::kvd {

struct KvDaemonOptions {
  std::string store_dir;
  std::string cache_dir;
  uint64_t override_disk_quota_bytes = 0;
  uint64_t override_daily_write_budget_bytes = 0;
  uint64_t segment_cap_bytes = 0;
  bool quick_calibrate = true;
  bool skip_calibration = false;
  bool allow_read_only = true;
};

class KvDaemonEngine {
 public:
  KvDaemonEngine() = default;
  ~KvDaemonEngine();

  KvDaemonEngine(const KvDaemonEngine&) = delete;
  KvDaemonEngine& operator=(const KvDaemonEngine&) = delete;

  int initialize(const KvDaemonOptions& opts);
  void shutdown();
  bool is_open() const { return store_ != nullptr; }
  mf_kvstore_t* raw_store() const { return store_; }

  int save_prefix_state(std::string_view model_id, std::string_view prefix_key,
                        const std::vector<uint8_t>& payload,
                        uint16_t namespace_id = MF_KV_NS_KV_PREFIX);

  int restore_prefix_state(std::string_view model_id,
                           std::string_view prefix_key,
                           std::vector<uint8_t>& out_payload,
                           uint16_t namespace_id = MF_KV_NS_KV_PREFIX);

  bool has_prefix_state(std::string_view model_id, std::string_view prefix_key,
                        uint16_t namespace_id = MF_KV_NS_KV_PREFIX) const;

  uint32_t prefix_payload_bytes(std::string_view model_id,
                                std::string_view prefix_key,
                                uint16_t namespace_id = MF_KV_NS_KV_PREFIX) const;

  uint32_t max_entry_bytes() const;

  int save_slot_file(std::string_view model_id, std::string_view prefix_key,
                     const std::string& slot_file_path);

  int restore_slot_file(std::string_view model_id, std::string_view prefix_key,
                        const std::string& slot_file_path);

  int save_slot_fd(std::string_view model_id, std::string_view prefix_key,
                   int src_fd);

  int restore_slot_fd(std::string_view model_id, std::string_view prefix_key,
                      int dst_fd, uint32_t* out_bytes = nullptr);

  int restore_slot_mapped_fd(std::string_view model_id,
                             std::string_view prefix_key, int dst_fd,
                             void** io_map_ptr, size_t* io_map_cap,
                             uint32_t* out_bytes = nullptr);

  int flush();

  mf_kvstore_stats_t stats() const;
  mf_nvme_optimal_config_v1 optimal_config() const;
  mf_nvme_selfcheck_report_v1 selfcheck_report() const;
  std::string summary_line() const;
  std::string report_json() const;

 private:
  static mf_kv_key_v1 build_key(std::string_view model_id,
                                std::string_view prefix_key,
                                uint16_t namespace_id);

  mf_kvstore_t* store_ = nullptr;
};

}  // namespace metaflux::kvd

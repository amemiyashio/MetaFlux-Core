#include "kvd_engine.hpp"

#include <cstring>
#include <fstream>
#include <iterator>

#include "metaflux/storage/blockio/nvme_selfcheck.h"

namespace metaflux::kvd {

namespace {
thread_local bool g_next_init_ephemeral_no_crc = false;
}  // namespace

void set_next_initialize_ephemeral_no_crc(bool enable) noexcept;
void set_next_initialize_ephemeral_no_crc(bool enable) noexcept {
  g_next_init_ephemeral_no_crc = enable;
}

KvDaemonEngine::~KvDaemonEngine() { shutdown(); }

mf_kv_key_v1 KvDaemonEngine::build_key(std::string_view model_id,
                                       std::string_view prefix_key,
                                       uint16_t namespace_id) {
  uint64_t model_hash = mf_kvstore_hash64(model_id.data(), model_id.size());
  return mf_kvstore_make_key(namespace_id, model_hash, prefix_key.data(),
                             prefix_key.size(), 0U, 0U, 1U);
}

int KvDaemonEngine::initialize(const KvDaemonOptions& opts) {
  const bool ephemeral_no_crc = g_next_init_ephemeral_no_crc;
  g_next_init_ephemeral_no_crc = false;
  shutdown();
  if (opts.store_dir.empty()) {
    return MF_KV_ERR_INVALID_ARG;
  }

  mf_kvstore_opts_t c_opts;
  mf_kvstore_opts_init_default(&c_opts, opts.store_dir.c_str());
  if (!opts.cache_dir.empty()) {
    c_opts.cache_dir = opts.cache_dir.c_str();
  }
  c_opts.override_disk_quota_bytes = opts.override_disk_quota_bytes;
  c_opts.override_daily_write_budget_bytes =
      opts.override_daily_write_budget_bytes;
  c_opts.segment_cap_bytes = opts.segment_cap_bytes;
  c_opts.quick_calibrate = opts.quick_calibrate ? 1U : 0U;
  c_opts.skip_calibration = opts.skip_calibration ? 1U : 0U;
  c_opts.allow_read_only = opts.allow_read_only ? 1U : 0U;
  c_opts.auto_flush_index_on_close = ephemeral_no_crc ? 0U : 1U;
  c_opts.ephemeral_no_crc = ephemeral_no_crc ? 1U : 0U;

  return mf_kvstore_open(&c_opts, &store_);
}

void KvDaemonEngine::shutdown() {
  if (store_ != nullptr) {
    mf_kvstore_close(store_);
    store_ = nullptr;
  }
}

int KvDaemonEngine::save_prefix_state(std::string_view model_id,
                                      std::string_view prefix_key,
                                      const std::vector<uint8_t>& payload,
                                      uint16_t namespace_id) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, namespace_id);
  return mf_kvstore_put(store_, &key, payload.data(),
                        static_cast<uint32_t>(payload.size()));
}

int KvDaemonEngine::restore_prefix_state(std::string_view model_id,
                                         std::string_view prefix_key,
                                         std::vector<uint8_t>& out_payload,
                                         uint16_t namespace_id) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, namespace_id);
  uint32_t payload_len = 0;
  if (!mf_kvstore_contains(store_, &key, &payload_len)) {
    return MF_KV_ERR_NOT_FOUND;
  }
  out_payload.resize(payload_len);
  uint32_t actual_len = 0;
  int rc = mf_kvstore_get(store_, &key, out_payload.data(), payload_len,
                          &actual_len);
  if (rc == MF_KV_OK) {
    out_payload.resize(actual_len);
  }
  return rc;
}

bool KvDaemonEngine::has_prefix_state(std::string_view model_id,
                                      std::string_view prefix_key,
                                      uint16_t namespace_id) const {
  if (store_ == nullptr) return false;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, namespace_id);
  return mf_kvstore_contains(store_, &key, nullptr) != 0;
}

uint32_t KvDaemonEngine::prefix_payload_bytes(std::string_view model_id,
                                              std::string_view prefix_key,
                                              uint16_t namespace_id) const {
  if (store_ == nullptr) return 0U;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, namespace_id);
  uint32_t len = 0U;
  if (mf_kvstore_contains(store_, &key, &len) == 0) return 0U;
  return len;
}

uint32_t KvDaemonEngine::max_entry_bytes() const {
  if (store_ == nullptr) return 0U;
  return mf_kvstore_max_entry_bytes(store_);
}

int KvDaemonEngine::save_slot_file(std::string_view model_id,
                                   std::string_view prefix_key,
                                   const std::string& slot_file_path) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, MF_KV_NS_KV_PREFIX);
  int rc = mf_kvstore_put_from_file(store_, &key, slot_file_path.c_str());
  if (rc == MF_KV_OK) {
    rc = flush();
  }
  return rc;
}

int KvDaemonEngine::restore_slot_file(std::string_view model_id,
                                      std::string_view prefix_key,
                                      const std::string& slot_file_path) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, MF_KV_NS_KV_PREFIX);
  return mf_kvstore_get_to_file(store_, &key, slot_file_path.c_str());
}

int KvDaemonEngine::save_slot_fd(std::string_view model_id,
                                 std::string_view prefix_key, int src_fd) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, MF_KV_NS_KV_PREFIX);
  int rc = mf_kvstore_put_from_fd(store_, &key, src_fd);
  if (rc == MF_KV_OK) {
    rc = flush();
  }
  return rc;
}

int KvDaemonEngine::restore_slot_fd(std::string_view model_id,
                                    std::string_view prefix_key, int dst_fd,
                                    uint32_t* out_bytes) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, MF_KV_NS_KV_PREFIX);
  return mf_kvstore_get_to_fd(store_, &key, dst_fd, out_bytes);
}

int KvDaemonEngine::restore_slot_mapped_fd(std::string_view model_id,
                                           std::string_view prefix_key,
                                           int dst_fd, void** io_map_ptr,
                                           size_t* io_map_cap,
                                           uint32_t* out_bytes) {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  mf_kv_key_v1 key = build_key(model_id, prefix_key, MF_KV_NS_KV_PREFIX);
  return mf_kvstore_get_to_mapped_fd(store_, &key, dst_fd, io_map_ptr,
                                     io_map_cap, out_bytes);
}

int KvDaemonEngine::flush() {
  if (store_ == nullptr) return MF_KV_ERR_DISABLED;
  return mf_kvstore_flush_index(store_);
}

mf_kvstore_stats_t KvDaemonEngine::stats() const {
  mf_kvstore_stats_t s;
  std::memset(&s, 0, sizeof(s));
  if (store_ != nullptr) {
    mf_kvstore_get_stats(store_, &s);
  }
  return s;
}

mf_nvme_optimal_config_v1 KvDaemonEngine::optimal_config() const {
  mf_nvme_optimal_config_v1 cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  if (store_ != nullptr) {
    const mf_nvme_optimal_config_v1* ptr = mf_kvstore_get_config(store_);
    if (ptr != nullptr) cfg = *ptr;
  }
  return cfg;
}

mf_nvme_selfcheck_report_v1 KvDaemonEngine::selfcheck_report() const {
  mf_nvme_selfcheck_report_v1 rep;
  std::memset(&rep, 0, sizeof(rep));
  if (store_ != nullptr) {
    const mf_nvme_selfcheck_report_v1* ptr =
        mf_kvstore_get_selfcheck_report(store_);
    if (ptr != nullptr) rep = *ptr;
  }
  return rep;
}

std::string KvDaemonEngine::summary_line() const {
  if (store_ == nullptr) return "NVMe[closed]";
  const mf_nvme_selfcheck_report_v1* rep =
      mf_kvstore_get_selfcheck_report(store_);
  if (rep == nullptr) return "NVMe[uninitialized]";
  char buf[512];
  mf_nvme_format_summary(rep, buf, sizeof(buf));
  return std::string(buf);
}

std::string KvDaemonEngine::report_json() const {
  if (store_ == nullptr) return "{}";
  const mf_nvme_selfcheck_report_v1* rep =
      mf_kvstore_get_selfcheck_report(store_);
  if (rep == nullptr) return "{}";
  char buf[8192];
  mf_nvme_format_report_json(rep, buf, sizeof(buf));
  return std::string(buf);
}

}  // namespace metaflux::kvd

#include "server_nvme.hpp"
#include "metaflux/storage/tiering/codec/nvme_codec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <string>

namespace metaflux::kvd {
void set_next_initialize_ephemeral_no_crc(bool enable) noexcept;
}  // namespace metaflux::kvd

namespace metaflux::service {

namespace nvme_codec = metaflux::storage::tiering::codec;

namespace {

inline constexpr std::uint64_t kNvmeTensorChunkBytes = UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024);

static bool env_nonempty(const char* name, std::string& out) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return false;
  out = v;
  return true;
}

static bool env_u64(const char* name, std::uint64_t& out) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return false;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(v, &end, 10);
  if (end == v || (end != nullptr && *end != '\0')) return false;
  out = static_cast<std::uint64_t>(parsed);
  return true;
}

static mf_kv_key_v1 make_tensor_chunk_key(std::uint64_t incarnation, std::uint64_t session_id,
                                          std::uint64_t object_id, std::uint32_t generation,
                                          std::uint32_t chunk_index) noexcept {
  mf_kv_key_v1 key{};
  key.model_hash = incarnation ^ (session_id * UINT64_C(0x9E3779B97F4A7C15));
  key.prefix_hash = object_id;
  key.layer_id = generation;
  key.chunk_index = chunk_index;
  key.kv_dtype = 0U;
  key.namespace_id = MF_KV_NS_MOE_EXPERT;
  key.reserved = 0U;
  return key;
}

static bool env_is_one(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && std::strcmp(v, "1") == 0;
}

static bool env_is_zero(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && std::strcmp(v, "0") == 0;
}

static std::uint64_t codec_now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

static nvme_codec::CompSlab& thread_local_comp_slab() noexcept {
  thread_local nvme_codec::CompSlab slab;
  return slab;
}

static nvme_codec::CompSlab& thread_local_comp_slab_alt() noexcept {
  thread_local nvme_codec::CompSlab slab;
  return slab;
}

struct LastPrecompInfo {
  const void* ptr = nullptr;
  std::uint32_t stored_bytes = 0U;
  std::uint8_t mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
};

static LastPrecompInfo& thread_local_last_precomp() noexcept {
  thread_local LastPrecompInfo info;
  return info;
}

inline constexpr std::size_t kCodecModeCount =
    static_cast<std::size_t>(nvme_codec::Mode::kU16Se5Rans7) + 1U;

struct CodecModeEntry {
  std::atomic<std::uint64_t> puts{0U};
  std::atomic<std::uint64_t> gets{0U};
  std::atomic<std::uint64_t> raw_bytes{0U};
  std::atomic<std::uint64_t> stored_bytes{0U};
  std::atomic<std::uint64_t> enc_ns{0U};
  std::atomic<std::uint64_t> dec_ns{0U};
  std::atomic<std::uint64_t> reclaim_dec_calls{0U};
  std::atomic<std::uint64_t> reclaim_dec_ns{0U};
};

static std::string resolve_default_nvme_dir() {
  std::string dir;
  if (env_nonempty("METAFLUX_NVME_DIR", dir)) return dir;
  if (env_nonempty("XDG_CACHE_HOME", dir)) return dir + "/metaflux/kvstore";
  if (env_nonempty("HOME", dir)) return dir + "/.cache/metaflux/kvstore";
  return "/tmp/metaflux-kvstore";
}

}  // namespace

struct NvmeTierSupervisor::CodecModeStats {
  std::array<CodecModeEntry, kCodecModeCount> entries{};

  CodecModeEntry& at(std::uint8_t mode_id) noexcept {
    const std::size_t idx =
        (static_cast<std::size_t>(mode_id) < kCodecModeCount)
            ? static_cast<std::size_t>(mode_id)
            : static_cast<std::size_t>(nvme_codec::Mode::kRaw);
    return entries[idx];
  }
};

// Lazily-started lightweight CPU-only codec worker pool for pipelining multi-chunk
// (> 32 MiB) compression with NVMe write DMA and in-place decompression with NVMe read DMA.
// Zero threads and zero extra CompSlabs are created for <= 32 MiB tensors.
struct NvmeTierSupervisor::MultiChunkCodecPool {
  static constexpr std::size_t kWorkerCount = 4U;
  static constexpr std::uint32_t kMaxWriteFanout = 3U;

  struct Job final {
    enum class Kind : std::uint8_t { kCompress = 0U, kDecompress = 1U, kCallback = 2U };
    Kind kind = Kind::kCompress;
    const void* src = nullptr;
    std::uint64_t src_bytes = 0U;
    void* dst = nullptr;
    std::uint64_t dst_bytes = 0U;
    nvme_codec::CompSlab* dst_slab = nullptr;
    void (*callback)(void*) noexcept = nullptr;
    void* callback_ctx = nullptr;
    bool timing = false;
    nvme_codec::CompressResult comp_result{};
    bool decomp_ok = false;
    std::uint64_t elapsed_ns = 0U;
    // 0 = running, 1 = waiter_asleep, 2 = done_no_waiter, 3 = done_signaled
    std::atomic<std::uint32_t> state{0U};
  };

  ~MultiChunkCodecPool() { stop(); }

  bool try_acquire_write_fanout() noexcept {
    std::uint32_t cur = active_write_fanout_.load(std::memory_order_relaxed);
    while (cur < kMaxWriteFanout) {
      if (active_write_fanout_.compare_exchange_weak(cur, cur + 1U, std::memory_order_acq_rel,
                                                     std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  void release_write_fanout() noexcept {
    active_write_fanout_.fetch_sub(1U, std::memory_order_release);
  }

  void stop() noexcept {
    bool any_joinable = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      for (const auto& t : workers_) {
        if (t.joinable()) {
          any_joinable = true;
          break;
        }
      }
    }
    if (any_joinable) {
      cv_.notify_all();
      for (auto& t : workers_) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
    started_.store(false, std::memory_order_release);
  }

  bool submit(Job* job) noexcept {
    if (job == nullptr) {
      return false;
    }
    if (__builtin_expect(!started_.load(std::memory_order_acquire), 0)) {
      if (!ensure_started()) {
        return false;
      }
    }
    job->state.store(0U, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) {
        return false;
      }
      try {
        queue_.push_back(job);
      } catch (...) {
        return false;
      }
    }
    cv_.notify_one();
    return true;
  }

  void wait(Job& job) noexcept {
    if (__builtin_expect(job.state.load(std::memory_order_acquire) >= 2U, 1)) {
      return;
    }
    std::unique_lock<std::mutex> lock(done_mu_);
    std::uint32_t expected = 0U;
    if (job.state.compare_exchange_strong(expected, 1U, std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
      done_cv_.wait(lock, [&job]() { return job.state.load(std::memory_order_acquire) == 3U; });
    }
  }

 private:
  bool ensure_started() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) {
      return false;
    }
    if (started_.load(std::memory_order_relaxed)) {
      return true;
    }
    try {
      for (std::size_t i = 0U; i < kWorkerCount; ++i) {
        workers_[i] = std::thread([this]() { worker_loop(); });
      }
      started_.store(true, std::memory_order_release);
      return true;
    } catch (...) {
      stop_ = true;
      cv_.notify_all();
      for (auto& t : workers_) {
        if (t.joinable()) {
          t.join();
        }
      }
      return false;
    }
  }

  void finish_job(Job* job) noexcept {
    std::uint32_t expected = 0U;
    if (job->state.compare_exchange_strong(expected, 2U, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(done_mu_);
      job->state.store(3U, std::memory_order_release);
    }
    done_cv_.notify_all();
  }

  void worker_loop() noexcept {
    for (;;) {
      Job* job = nullptr;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() { return stop_ || !queue_.empty(); });
        if (queue_.empty()) {
          if (stop_) {
            return;
          }
          continue;
        }
        job = queue_.front();
        queue_.pop_front();
      }
      if (job->kind == Job::Kind::kCallback) {
        if (job->callback != nullptr) {
          job->callback(job->callback_ctx);
        }
        job->elapsed_ns = 0U;
      } else {
        const std::uint64_t t0 = job->timing ? codec_now_ns() : 0U;
        if (job->kind == Job::Kind::kCompress) {
          job->comp_result = nvme_codec::CompressResult{};
          if (job->dst_slab != nullptr &&
              job->dst_slab->ensure(static_cast<std::size_t>(job->src_bytes))) {
            job->comp_result = nvme_codec::compress(job->src, job->src_bytes, job->dst_slab->data(),
                                                    job->dst_slab->capacity(), /*prefer_fast=*/true);
          }
        } else {
          job->decomp_ok = nvme_codec::decompress(job->src, job->src_bytes, job->dst, job->dst_bytes);
        }
        job->elapsed_ns = job->timing ? (codec_now_ns() - t0) : 0U;
      }
      finish_job(job);
    }
  }

  std::atomic<bool> started_{false};
  std::atomic<std::uint32_t> active_write_fanout_{0U};
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::deque<Job*> queue_;
  std::array<std::thread, kWorkerCount> workers_{};
  std::mutex done_mu_;
  std::condition_variable done_cv_;
};

NvmeTierSupervisor::NvmeTierSupervisor() = default;
NvmeTierSupervisor::~NvmeTierSupervisor() { stop(); }

bool NvmeTierSupervisor::start_from_environment() {
  const std::scoped_lock lock(lifecycle_mutex_);
  stop_locked();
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
  /* Pure session-incarnation tensor tiering (!has_http) uses ephemeral keys in
   * MF_KV_NS_MOE_EXPERT that are never persisted across daemon restarts: enable
   * headerless/no-CRC fast-spill mode. Keep full v2 headers + CRC whenever HTTP
   * persistent prefix cache is enabled! */
  metaflux::kvd::set_next_initialize_ephemeral_no_crc(!has_http);
  int rc = engine_->initialize(dopts);
  if (rc != MF_KV_OK) {
    std::cerr << "metafluxd: NVMe KV tier disabled (rc=" << rc << ")\n";
    engine_.reset();
    return false;
  }

  active_ = true;
  codec_raw_in_bytes_.store(0U, std::memory_order_relaxed);
  codec_stored_out_bytes_.store(0U, std::memory_order_relaxed);
  codec_comp_puts_.store(0U, std::memory_order_relaxed);
  codec_raw_puts_.store(0U, std::memory_order_relaxed);
  codec_comp_gets_.store(0U, std::memory_order_relaxed);
  codec_zero_chunks_.store(0U, std::memory_order_relaxed);
  codec_enc_ns_.store(0U, std::memory_order_relaxed);
  codec_dec_ns_.store(0U, std::memory_order_relaxed);
  mode_stats_enabled_ = env_is_one("METAFLUX_NVME_CODEC_MODE_STATS");
  codec_timing_enabled_ = mode_stats_enabled_ || env_is_one("METAFLUX_NVME_CODEC_TIMING");
  if (mode_stats_enabled_) {
    codec_mode_stats_ = std::make_unique<CodecModeStats>();
  } else {
    codec_mode_stats_.reset();
  }
  {
    const mf_nvme_optimal_config_v1 opt = engine_->optimal_config();
    policy_ = NvmeTierPolicy{};
    if (opt.hot_pool_bytes >= UINT64_C(512) * UINT64_C(1024) * UINT64_C(1024)) {
      policy_.l2_budget_bytes = opt.hot_pool_bytes;
      policy_.l1_budget_bytes = std::min<std::uint64_t>(
          UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024),
          opt.hot_pool_bytes / 2U);
    }
    std::uint64_t val = 0U;
    if (env_u64("METAFLUX_NVME_TIER_L1_MIB", val) && val > 0U) {
      policy_.l1_budget_bytes = val * UINT64_C(1024) * UINT64_C(1024);
    }
    if (env_u64("METAFLUX_NVME_TIER_L2_MIB", val) && val > 0U) {
      policy_.l2_budget_bytes = val * UINT64_C(1024) * UINT64_C(1024);
    }
    if (env_u64("METAFLUX_NVME_TIER_MIN_KIB", val) && val > 0U) {
      policy_.min_tier_bytes = val * UINT64_C(1024);
    }
    if (!has_http) {
      if (mf_kvstore_t* store = engine_->raw_store(); store != nullptr) {
        mf_kvstore_stats_t st{};
        mf_kvstore_get_stats(store, &st);
        constexpr std::uint64_t kGiB = UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
        std::uint64_t floor_bytes = 0U;
        if (env_u64("METAFLUX_NVME_REUSE_FLOOR_MIB", val)) {
          floor_bytes = val * UINT64_C(1024) * UINT64_C(1024);
        } else if (st.segment_cap_bytes >= UINT64_C(32) * kGiB) {
          floor_bytes = std::min<std::uint64_t>(UINT64_C(16) * kGiB, st.segment_cap_bytes / 4U);
        }
        mf_kvstore_set_ephemeral_reuse_floor(store, floor_bytes);
      }
    }
  }
  /* Auto-enable lossless codec when L2 >= 64 MiB: under v5 (S22/Cas4/S24 + in-place decode),
   * even 2-slot L2=64 MiB beats raw DMA across load (+6.5%) and read passes (+4% to +44%).
   * Smaller L2 tiers (< 64 MiB) stay raw DMA unless METAFLUX_NVME_COMPRESS=1 is explicit. */
  {
    constexpr std::uint64_t kAutoCompressMinL2Bytes =
        UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024);
    compress_enabled_ = (!has_http && !env_is_zero("METAFLUX_NVME_COMPRESS") &&
                         (env_is_one("METAFLUX_NVME_COMPRESS") ||
                          policy_.l2_budget_bytes >= kAutoCompressMinL2Bytes));
  }
  // Lazy pool: spawns 0 threads and allocates 0 CompSlabs for <= 32 MiB tensors;
  // enables 2-lane multi-chunk NVMe write fan-out for BOTH raw and compressed > 32 MiB puts.
  codec_pool_ = std::make_unique<MultiChunkCodecPool>();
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
  const std::scoped_lock lock(lifecycle_mutex_);
  stop_locked();
}

void NvmeTierSupervisor::stop_locked() {
  if (http_server_) {
    http_server_->stop();
  }
  if (http_thread_.joinable()) {
    http_thread_.join();
  }
  http_server_.reset();
  http_port_ = 0;

  if (codec_pool_) {
    codec_pool_->stop();
    codec_pool_.reset();
  }
  if (engine_) {
    const mf_kvstore_stats_t st = engine_->stats();
    std::cerr << "metafluxd: nvme-kvstore entries=" << st.entry_count
              << " live-bytes=" << st.live_bytes << " hits=" << st.hit_count
              << " misses=" << st.miss_count << " puts=" << st.put_count
              << '\n';
    if (mf_kvstore_t* store = engine_->raw_store(); store != nullptr) {
      mf_kvstore_extent_stats_t est{};
      mf_kvstore_get_extent_stats(store, &est);
      std::cerr << "metafluxd: nvme-kvstore-extents peak_seg=" << est.peak_seg_prealloc_bytes
                << " peak_head=" << est.peak_write_head_bytes
                << " peak_end=" << est.peak_max_extent_end_bytes
                << " peak_live=" << est.peak_live_bytes
                << " written=" << est.bytes_written_total
                << " lba_recycled=" << est.lba_recycled_bytes
                << " reuse_exact=" << est.put_reuse_exact
                << " reuse_shrink=" << est.put_reuse_shrink
                << " reuse_grow=" << est.put_reuse_grow
                << " reuse_free=" << est.put_reuse_free_extent
                << " append=" << est.put_append_new
                << " splits=" << est.free_extent_splits
                << " preallocs=" << est.prealloc_calls
                << " prealloc_bytes=" << est.prealloc_bytes_total
                << " truncs=" << est.truncate_calls
                << " seq_writes=" << est.seq_writes
                << " rand_jumps=" << est.rand_jumps
                << " peak_free_ext=" << est.peak_free_extent_count
                << '\n';
    }
    std::cerr << "metafluxd: nvme-codec enabled=" << (compress_enabled_ ? 1 : 0)
              << " raw_in=" << codec_raw_in_bytes_.load(std::memory_order_relaxed)
              << " stored_out=" << codec_stored_out_bytes_.load(std::memory_order_relaxed)
              << " comp_puts=" << codec_comp_puts_.load(std::memory_order_relaxed)
              << " raw_puts=" << codec_raw_puts_.load(std::memory_order_relaxed)
              << " comp_gets=" << codec_comp_gets_.load(std::memory_order_relaxed)
              << " zero_chunks=" << codec_zero_chunks_.load(std::memory_order_relaxed)
              << " enc_ns=" << codec_enc_ns_.load(std::memory_order_relaxed)
              << " dec_ns=" << codec_dec_ns_.load(std::memory_order_relaxed)
              << '\n';
    if (mode_stats_enabled_ && codec_mode_stats_) {
      std::cerr << "metafluxd: nvme-codec-modes";
      bool any = false;
      for (std::size_t i = 0U; i < kCodecModeCount; ++i) {
        const auto& e = codec_mode_stats_->entries[i];
        const std::uint64_t puts = e.puts.load(std::memory_order_relaxed);
        const std::uint64_t gets = e.gets.load(std::memory_order_relaxed);
        const std::uint64_t raw_b = e.raw_bytes.load(std::memory_order_relaxed);
        const std::uint64_t stored_b = e.stored_bytes.load(std::memory_order_relaxed);
        const std::uint64_t enc_ns = e.enc_ns.load(std::memory_order_relaxed);
        const std::uint64_t dec_ns = e.dec_ns.load(std::memory_order_relaxed);
        if ((puts | gets | raw_b | stored_b | enc_ns | dec_ns) == 0U) {
          continue;
        }
        any = true;
        std::cerr << " m" << i << ":puts=" << puts << ",gets=" << gets
                  << ",raw_bytes=" << raw_b << ",stored_bytes=" << stored_b
                  << ",enc_ns=" << enc_ns << ",dec_ns=" << dec_ns;
      }
      if (!any) {
        std::cerr << " none";
      }
      std::cerr << '\n';
      std::cerr << "metafluxd: nvme-codec-reclaim-modes";
      bool any_rec = false;
      for (std::size_t i = 0U; i < kCodecModeCount; ++i) {
        const auto& e = codec_mode_stats_->entries[i];
        const std::uint64_t rcalls = e.reclaim_dec_calls.load(std::memory_order_relaxed);
        const std::uint64_t rns = e.reclaim_dec_ns.load(std::memory_order_relaxed);
        if ((rcalls | rns) == 0U) {
          continue;
        }
        any_rec = true;
        std::cerr << " m" << i << ":calls=" << rcalls << ",dec_ns=" << rns;
      }
      if (!any_rec) {
        std::cerr << " none";
      }
      std::cerr << '\n';
    }
    engine_->shutdown();
    engine_.reset();
  }
  active_ = false;
  compress_enabled_ = false;
  mode_stats_enabled_ = false;
  codec_timing_enabled_ = false;
  codec_mode_stats_.reset();
}

std::string NvmeTierSupervisor::summary() const {
  const std::scoped_lock lock(lifecycle_mutex_);
  return engine_ ? engine_->summary_line() : "NVMe[inactive]";
}

std::uint64_t NvmeTierSupervisor::virtual_memory_capacity_bytes(
    std::uint64_t default_capacity) const {
  if (!active_ || !engine_) {
    return default_capacity;
  }
  std::uint64_t quota_mib = 0U;
  if (env_u64("METAFLUX_NVME_TIER_QUOTA_MIB", quota_mib) && quota_mib > 0U) {
    return quota_mib * UINT64_C(1024) * UINT64_C(1024);
  }
  const mf_nvme_optimal_config_v1 opt = engine_->optimal_config();
  const mf_kvstore_stats_t st = engine_->stats();
  const std::uint64_t raw_backing =
      (st.segment_cap_bytes > UINT64_C(0))
          ? std::min<std::uint64_t>(st.segment_cap_bytes, st.disk_quota_bytes)
          : opt.disk_quota_bytes;
  const bool ephemeral_no_crc =
      (mf_kvstore_is_ephemeral(engine_->raw_store()) != 0);
  const std::uint64_t header_reserve =
      ephemeral_no_crc ? UINT64_C(0) : (raw_backing / UINT64_C(256));
  const std::uint64_t effective_backing =
      (raw_backing > header_reserve) ? (raw_backing - header_reserve) : UINT64_C(0);
  constexpr std::uint64_t kMaxVirtualCap =
      UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
  const std::uint64_t cold_cap = std::min<std::uint64_t>(effective_backing, kMaxVirtualCap);
  return std::max<std::uint64_t>(default_capacity, cold_cap);
}

const void* NvmeTierSupervisor::try_compress_chunk(const void* data, std::uint64_t byte_count,
                                                   std::uint32_t& out_stored_bytes) noexcept {
  out_stored_bytes = 0U;
  if (!active_ || !compress_enabled_ || data == nullptr ||
      byte_count < nvme_codec::kMinCompressBytes || byte_count > kNvmeTensorChunkBytes) {
    return nullptr;
  }
  nvme_codec::CompSlab& slab = thread_local_comp_slab();
  if (!slab.ensure(static_cast<std::size_t>(byte_count))) {
    return nullptr;
  }
  const bool timing = __builtin_expect(codec_timing_enabled_, 0);
  const std::uint64_t t0 = timing ? codec_now_ns() : 0U;
  const nvme_codec::CompressResult cr =
      nvme_codec::compress(data, byte_count, slab.data(), slab.capacity(), /*prefer_fast=*/true);
  if (timing) {
    const std::uint64_t enc_elapsed = codec_now_ns() - t0;
    codec_enc_ns_.fetch_add(enc_elapsed, std::memory_order_relaxed);
    if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
      codec_mode_stats_->at(static_cast<std::uint8_t>(cr.mode))
          .enc_ns.fetch_add(enc_elapsed, std::memory_order_relaxed);
    }
  }
  if (!cr.compressed || cr.stored_bytes == 0U || cr.stored_bytes >= byte_count ||
      cr.stored_bytes > std::numeric_limits<std::uint32_t>::max()) {
    return nullptr;
  }
  if (cr.zero_chunks > 0U) {
    codec_zero_chunks_.fetch_add(cr.zero_chunks, std::memory_order_relaxed);
  }
  if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
    LastPrecompInfo& last = thread_local_last_precomp();
    last.ptr = slab.data();
    last.stored_bytes = static_cast<std::uint32_t>(cr.stored_bytes);
    last.mode = static_cast<std::uint8_t>(cr.mode);
  }
  out_stored_bytes = static_cast<std::uint32_t>(cr.stored_bytes);
  return slab.data();
}

bool NvmeTierSupervisor::compress_chunk_into(const void* data, std::uint64_t byte_count, void* dst,
                                             std::size_t dst_cap,
                                             std::uint32_t& out_stored_bytes) noexcept {
  out_stored_bytes = 0U;
  if (!active_ || !compress_enabled_ || data == nullptr || dst == nullptr ||
      byte_count < nvme_codec::kMinCompressBytes || byte_count > kNvmeTensorChunkBytes ||
      dst_cap < byte_count) {
    return false;
  }
  const bool timing = __builtin_expect(codec_timing_enabled_, 0);
  const std::uint64_t t0 = timing ? codec_now_ns() : 0U;
  const nvme_codec::CompressResult cr = nvme_codec::compress(
      data, byte_count, static_cast<std::uint8_t*>(dst), dst_cap, /*prefer_fast=*/true);
  if (timing) {
    const std::uint64_t enc_elapsed = codec_now_ns() - t0;
    codec_enc_ns_.fetch_add(enc_elapsed, std::memory_order_relaxed);
    if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
      codec_mode_stats_->at(static_cast<std::uint8_t>(cr.mode))
          .enc_ns.fetch_add(enc_elapsed, std::memory_order_relaxed);
    }
  }
  if (!cr.compressed || cr.stored_bytes == 0U || cr.stored_bytes >= byte_count ||
      cr.stored_bytes > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  if (cr.zero_chunks > 0U) {
    codec_zero_chunks_.fetch_add(cr.zero_chunks, std::memory_order_relaxed);
  }
  out_stored_bytes = static_cast<std::uint32_t>(cr.stored_bytes);
  return true;
}

bool NvmeTierSupervisor::decompress_chunk_with_optional_parallel(
    const void* comp_data, std::uint32_t comp_bytes, void* dst, std::uint64_t logical_bytes,
    bool allow_parallel) noexcept {
  if (allow_parallel && codec_pool_ != nullptr &&
      logical_bytes >= (UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024))) {
    auto run_parallel = [pool = codec_pool_.get()](std::size_t n_shards, std::size_t n_chunks,
                                                   auto&& decode_range) noexcept -> bool {
      using FnT = std::remove_reference_t<decltype(decode_range)>;
      struct ShardCtx final {
        FnT* fn = nullptr;
        std::size_t begin = 0U;
        std::size_t end = 0U;
        bool ok = false;
        static void exec(void* raw) noexcept {
          auto* s = static_cast<ShardCtx*>(raw);
          s->ok = (*s->fn)(s->begin, s->end);
        }
      };
      constexpr std::size_t kMaxShards = 4U;
      const std::size_t shards = std::min<std::size_t>(n_shards, kMaxShards);
      std::array<ShardCtx, kMaxShards> ctxs{};
      std::array<MultiChunkCodecPool::Job, kMaxShards> jobs{};
      std::array<bool, kMaxShards> submitted{};
      for (std::size_t s = 1U; s < shards; ++s) {
        ctxs[s].fn = &decode_range;
        ctxs[s].begin = (n_chunks * s) / shards;
        ctxs[s].end = (n_chunks * (s + 1U)) / shards;
        jobs[s].kind = MultiChunkCodecPool::Job::Kind::kCallback;
        jobs[s].callback = &ShardCtx::exec;
        jobs[s].callback_ctx = &ctxs[s];
        submitted[s] = pool->submit(&jobs[s]);
      }
      bool all_ok = decode_range(0U, n_chunks / shards);
      for (std::size_t s = 1U; s < shards; ++s) {
        if (!submitted[s]) {
          ctxs[s].ok = decode_range(ctxs[s].begin, ctxs[s].end);
        }
      }
      for (std::size_t s = 1U; s < shards; ++s) {
        if (submitted[s]) {
          pool->wait(jobs[s]);
        }
        all_ok = all_ok && ctxs[s].ok;
      }
      return all_ok;
    };
    const int prc = nvme_codec::try_decompress_rans7_parallel(
        comp_data, comp_bytes, dst, logical_bytes, std::size_t{3U}, run_parallel);
    if (prc >= 0) {
      return prc == 1;
    }
    const int sprc = nvme_codec::try_decompress_s224_parallel(
        comp_data, comp_bytes, dst, logical_bytes, std::size_t{3U}, run_parallel);
    if (sprc >= 0) {
      return sprc == 1;
    }
  }
  return nvme_codec::decompress(comp_data, comp_bytes, dst, logical_bytes);
}

bool NvmeTierSupervisor::decompress_chunk(const void* comp_data, std::uint32_t comp_bytes,
                                          void* dst, std::uint64_t logical_bytes,
                                          bool allow_parallel) noexcept {
  if (comp_data == nullptr || comp_bytes == 0U || dst == nullptr || logical_bytes == 0U) {
    return false;
  }
  const bool timing = __builtin_expect(codec_timing_enabled_, 0);
  const std::uint64_t t0 = timing ? codec_now_ns() : 0U;
  const bool ok = decompress_chunk_with_optional_parallel(comp_data, comp_bytes, dst,
                                                          logical_bytes, allow_parallel);
  if (timing) {
    const std::uint64_t elapsed = codec_now_ns() - t0;
    codec_dec_ns_.fetch_add(elapsed, std::memory_order_relaxed);
    if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr &&
                             comp_bytes >= sizeof(nvme_codec::Header),
                         0)) {
      const std::uint8_t hdr_mode =
          static_cast<const std::uint8_t*>(comp_data)[offsetof(nvme_codec::Header, mode)];
      auto& entry = codec_mode_stats_->at(hdr_mode);
      entry.reclaim_dec_calls.fetch_add(1U, std::memory_order_relaxed);
      entry.reclaim_dec_ns.fetch_add(elapsed, std::memory_order_relaxed);
    }
  }
  return ok;
}

bool NvmeTierSupervisor::put_tensor_ordered(std::uint64_t incarnation, std::uint64_t session_id,
                                            std::uint64_t object_id, std::uint32_t generation,
                                            const void* data, std::uint64_t byte_count,
                                            mf_kvstore_reserved_fn on_reserved,
                                            void* on_reserved_ctx, const void* precomp_data,
                                            std::uint32_t precomp_bytes,
                                            std::uint32_t* out_stored_bytes,
                                            bool precomp_attempted) {
  if (out_stored_bytes != nullptr) {
    *out_stored_bytes = 0U;
  }
  if (!active_ || !engine_ || data == nullptr || byte_count == 0U) {
    return false;
  }
  // mf_kvstore internally serializes ring I/O (io_mu) and index updates (mu);
  // server.cpp joins all sessions before nvme_supervisor.stop().
  mf_kvstore_t* store = engine_->raw_store();
  if (store == nullptr) {
    return false;
  }
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  const bool single_chunk = (byte_count <= kNvmeTensorChunkBytes);

  // Parallel 2-lane multi-chunk NVMe write fan-out (> 32 MiB, raw AND compressed):
  //   - Lane 0 (caller) owns even chunks (0, 2, 4, ...) using caller Slab 0 (holds precomp_data).
  //   - Lane 1 (pool worker) owns odd chunks (1, 3, 5, ...) using caller Slab 1 (zero extra
  //     CompSlab RAM; never allocated at all when compress_enabled_ is false!).
  //   - Both CPU compression AND kvstore NVMe write DMA overlap across 2 independent write lanes.
  //   - When on_reserved != nullptr in ephemeral mode, a lightweight Phase-1 reservation token
  //     preserves sequential LBA order across chunks 0..N-1 (~2 us handoff before Phase-2 DMA)
  //     and forwards caller's on_reserved on chunk N-1; partial failure cleanly rolls back all
  //     committed chunks after joining Lane 1.
  if (!single_chunk && codec_pool_ != nullptr && codec_pool_->try_acquire_write_fanout()) {
    const std::uint32_t chunk_count = static_cast<std::uint32_t>(
        (byte_count + kNvmeTensorChunkBytes - 1U) / kNvmeTensorChunkBytes);
    const bool is_ephemeral = (mf_kvstore_is_ephemeral(store) != 0);
    // Always preserve sequential chunk 0..N-1 LBA reservation order in ephemeral mode so
    // multi-chunk tensors land on contiguous LBAs for peak sequential NVMe read-ahead (~2 us handoff).
    const bool ordered_reserve = is_ephemeral;

    std::array<std::uint8_t, 64U> stack_committed{};
    std::vector<std::uint8_t> heap_committed;
    std::uint8_t* committed_flags = stack_committed.data();
    if (chunk_count > stack_committed.size()) {
      heap_committed.assign(chunk_count, 0U);
      committed_flags = heap_committed.data();
    }

    struct LaneTelemetry final {
      std::uint64_t raw_in = 0U;
      std::uint64_t stored_out = 0U;
      std::uint64_t comp_puts = 0U;
      std::uint64_t raw_puts = 0U;
      std::uint64_t zero_chunks = 0U;
      std::uint64_t enc_ns = 0U;
      std::array<std::uint64_t, kCodecModeCount> mode_puts{};
      std::array<std::uint64_t, kCodecModeCount> mode_raw{};
      std::array<std::uint64_t, kCodecModeCount> mode_stored{};
      std::array<std::uint64_t, kCodecModeCount> mode_enc_ns{};
    };

    struct FanoutCtx final {
      NvmeTierSupervisor* sup = nullptr;
      mf_kvstore_t* store = nullptr;
      const std::uint8_t* bytes = nullptr;
      std::uint64_t byte_count = 0U;
      std::uint64_t incarnation = 0U;
      std::uint64_t session_id = 0U;
      std::uint64_t object_id = 0U;
      std::uint32_t generation = 0U;
      std::uint32_t chunk_count = 0U;
      bool ordered_reserve = false;
      bool compress_enabled = false;
      bool timing = false;
      bool mode_stats = false;
      const void* precomp_data = nullptr;
      std::uint32_t precomp_bytes = 0U;
      bool precomp_attempted = false;
      mf_kvstore_reserved_fn caller_on_reserved = nullptr;
      void* caller_on_reserved_ctx = nullptr;
      nvme_codec::CompSlab* lane_slabs[2]{nullptr, nullptr};
      std::uint8_t* committed = nullptr;
      std::mutex seq_mu;
      std::condition_variable seq_cv;
      std::uint32_t next_reserve_chunk = 0U;
      std::atomic<bool> aborted{false};
      bool aborted_locked = false;
      bool lane1_ok = true;
      LaneTelemetry stats[2]{};
    };

    FanoutCtx fctx{};
    fctx.sup = this;
    fctx.store = store;
    fctx.bytes = bytes;
    fctx.byte_count = byte_count;
    fctx.incarnation = incarnation;
    fctx.session_id = session_id;
    fctx.object_id = object_id;
    fctx.generation = generation;
    fctx.chunk_count = chunk_count;
    fctx.ordered_reserve = ordered_reserve;
    fctx.compress_enabled = compress_enabled_;
    fctx.timing = __builtin_expect(codec_timing_enabled_, 0);
    fctx.mode_stats = __builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0);
    fctx.precomp_data = precomp_data;
    fctx.precomp_bytes = precomp_bytes;
    fctx.precomp_attempted = precomp_attempted;
    fctx.caller_on_reserved = on_reserved;
    fctx.caller_on_reserved_ctx = on_reserved_ctx;
    fctx.committed = committed_flags;
    if (compress_enabled_) {
      fctx.lane_slabs[0] = &thread_local_comp_slab();
      fctx.lane_slabs[1] = &thread_local_comp_slab_alt();
    }

    struct ChunkReserveCbCtx final {
      FanoutCtx* f = nullptr;
      std::uint32_t c = 0U;
      bool is_last = false;
      bool fired = false;
    };

    auto chunk_reserve_cb = [](void* raw) noexcept {
      auto* rc = static_cast<ChunkReserveCbCtx*>(raw);
      if (rc == nullptr || rc->fired) {
        return;
      }
      rc->fired = true;
      {
        std::lock_guard<std::mutex> lk(rc->f->seq_mu);
        if (rc->f->next_reserve_chunk == rc->c) {
          rc->f->next_reserve_chunk = rc->c + 1U;
        }
      }
      rc->f->seq_cv.notify_all();
      if (rc->is_last && rc->f->caller_on_reserved != nullptr) {
        rc->f->caller_on_reserved(rc->f->caller_on_reserved_ctx);
      }
    };

    auto run_lane = [chunk_reserve_cb](FanoutCtx& f, std::uint32_t lane_id) noexcept -> bool {
      auto& st = f.stats[lane_id];
      for (std::uint32_t c = lane_id; c < f.chunk_count; c += 2U) {
        if (__builtin_expect(f.aborted.load(std::memory_order_acquire), 0)) {
          return false;
        }
        const std::uint64_t off = static_cast<std::uint64_t>(c) * kNvmeTensorChunkBytes;
        const auto chunk_len = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(f.byte_count - off, kNvmeTensorChunkBytes));
        const bool is_last = (c + 1U == f.chunk_count);
        const void* write_ptr = f.bytes + off;
        std::uint32_t write_len = chunk_len;
        bool chunk_compressed = false;
        std::uint8_t chunk_mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);

        // Compress BEFORE waiting on Phase-1 reservation turn so both lanes overlap CPU codec
        // with each other and with sibling NVMe write DMA!
        if (f.compress_enabled) {
          if (c == 0U && f.precomp_data != nullptr && f.precomp_bytes > 0U &&
              f.precomp_bytes < chunk_len) {
            write_ptr = f.precomp_data;
            write_len = f.precomp_bytes;
            chunk_compressed = true;
            if (__builtin_expect(f.mode_stats, 0)) {
              LastPrecompInfo& last = thread_local_last_precomp();
              if (last.ptr == f.precomp_data && last.stored_bytes == f.precomp_bytes) {
                chunk_mode = last.mode;
                last.ptr = nullptr;
              } else if (f.precomp_bytes >= sizeof(nvme_codec::Header)) {
                chunk_mode = static_cast<const std::uint8_t*>(
                    f.precomp_data)[offsetof(nvme_codec::Header, mode)];
              }
            }
          } else if (!(c == 0U && f.precomp_attempted) &&
                     chunk_len >= nvme_codec::kMinCompressBytes) {
            nvme_codec::CompSlab* slab = f.lane_slabs[lane_id];
            if (slab != nullptr && slab->ensure(static_cast<std::size_t>(chunk_len))) {
              const std::uint64_t t0 = f.timing ? codec_now_ns() : 0U;
              const nvme_codec::CompressResult cr = nvme_codec::compress(
                  f.bytes + off, chunk_len, slab->data(), slab->capacity(), /*prefer_fast=*/true);
              if (f.timing) {
                const std::uint64_t dt = codec_now_ns() - t0;
                st.enc_ns += dt;
                if (f.mode_stats) {
                  const std::size_t midx =
                      (static_cast<std::size_t>(cr.mode) < kCodecModeCount)
                          ? static_cast<std::size_t>(cr.mode)
                          : static_cast<std::size_t>(nvme_codec::Mode::kRaw);
                  st.mode_enc_ns[midx] += dt;
                }
              }
              if (cr.compressed && cr.stored_bytes > 0U && cr.stored_bytes < chunk_len &&
                  cr.stored_bytes <= std::numeric_limits<std::uint32_t>::max()) {
                if (cr.zero_chunks > 0U) {
                  st.zero_chunks += cr.zero_chunks;
                }
                write_ptr = slab->data();
                write_len = static_cast<std::uint32_t>(cr.stored_bytes);
                chunk_compressed = true;
                chunk_mode = static_cast<std::uint8_t>(cr.mode);
              }
            }
          }
        }

        if (f.ordered_reserve) {
          std::unique_lock<std::mutex> lk(f.seq_mu);
          f.seq_cv.wait(lk, [&f, c]() { return f.aborted_locked || f.next_reserve_chunk == c; });
          if (f.aborted_locked) {
            return false;
          }
        }

        const mf_kv_key_v1 key =
            make_tensor_chunk_key(f.incarnation, f.session_id, f.object_id, f.generation, c);
        ChunkReserveCbCtx rctx{&f, c, is_last, false};
        const int put_rc = mf_kvstore_put_aligned_ex(
            f.store, &key, write_ptr, write_len,
            f.ordered_reserve ? static_cast<mf_kvstore_reserved_fn>(chunk_reserve_cb) : nullptr,
            f.ordered_reserve ? &rctx : nullptr);
        if (__builtin_expect(put_rc != MF_KV_OK, 0)) {
          f.aborted.store(true, std::memory_order_release);
          if (f.ordered_reserve) {
            {
              std::lock_guard<std::mutex> lk(f.seq_mu);
              f.aborted_locked = true;
            }
            f.seq_cv.notify_all();
          }
          return false;
        }
        if (f.ordered_reserve && !rctx.fired) {
          // Unaligned buffer redirected to mf_kvstore_put: still advance sequence to prevent wait.
          {
            std::lock_guard<std::mutex> lk(f.seq_mu);
            if (f.next_reserve_chunk == c) {
              f.next_reserve_chunk = c + 1U;
            }
          }
          f.seq_cv.notify_all();
        }
        f.committed[c] = 1U;
        st.raw_in += chunk_len;
        st.stored_out += write_len;
        if (chunk_compressed) {
          st.comp_puts += 1U;
        } else {
          st.raw_puts += 1U;
        }
        if (__builtin_expect(f.mode_stats, 0)) {
          const std::size_t midx =
              (static_cast<std::size_t>(chunk_mode) < kCodecModeCount)
                  ? static_cast<std::size_t>(chunk_mode)
                  : static_cast<std::size_t>(nvme_codec::Mode::kRaw);
          st.mode_puts[midx] += 1U;
          st.mode_raw[midx] += chunk_len;
          st.mode_stored[midx] += write_len;
        }
      }
      return true;
    };

    struct Lane1Run final {
      FanoutCtx* f = nullptr;
      decltype(run_lane)* fn = nullptr;
      static void exec(void* raw) noexcept {
        auto* self = static_cast<Lane1Run*>(raw);
        self->f->lane1_ok = (*self->fn)(*self->f, 1U);
      }
    };

    Lane1Run lane1_run{&fctx, &run_lane};
    MultiChunkCodecPool::Job lane1_job{};
    lane1_job.kind = MultiChunkCodecPool::Job::Kind::kCallback;
    lane1_job.callback = &Lane1Run::exec;
    lane1_job.callback_ctx = &lane1_run;

    struct FanoutGuard final {
      MultiChunkCodecPool* pool = nullptr;
      MultiChunkCodecPool::Job* job = nullptr;
      bool submitted = false;
      ~FanoutGuard() {
        if (pool != nullptr) {
          if (submitted && job != nullptr) {
            pool->wait(*job);
          }
          pool->release_write_fanout();
        }
      }
    };
    FanoutGuard fanout_guard{codec_pool_.get(), &lane1_job, false};

    if (codec_pool_->submit(&lane1_job)) {
      fanout_guard.submitted = true;
      const bool lane0_ok = run_lane(fctx, 0U);
      codec_pool_->wait(lane1_job);
      fanout_guard.submitted = false;
      if (!lane0_ok || !fctx.lane1_ok) {
        for (std::uint32_t c = 0U; c < chunk_count; ++c) {
          if (committed_flags[c] != 0U) {
            const mf_kv_key_v1 prev_key =
                make_tensor_chunk_key(incarnation, session_id, object_id, generation, c);
            (void)mf_kvstore_erase(store, &prev_key);
          }
        }
        return false;
      }
      const std::uint64_t raw_in = fctx.stats[0].raw_in + fctx.stats[1].raw_in;
      const std::uint64_t stored_out = fctx.stats[0].stored_out + fctx.stats[1].stored_out;
      const std::uint64_t comp_puts = fctx.stats[0].comp_puts + fctx.stats[1].comp_puts;
      const std::uint64_t raw_puts = fctx.stats[0].raw_puts + fctx.stats[1].raw_puts;
      const std::uint64_t zero_chunks = fctx.stats[0].zero_chunks + fctx.stats[1].zero_chunks;
      const std::uint64_t enc_ns = fctx.stats[0].enc_ns + fctx.stats[1].enc_ns;
      codec_raw_in_bytes_.fetch_add(raw_in, std::memory_order_relaxed);
      codec_stored_out_bytes_.fetch_add(stored_out, std::memory_order_relaxed);
      if (comp_puts > 0U) codec_comp_puts_.fetch_add(comp_puts, std::memory_order_relaxed);
      if (raw_puts > 0U) codec_raw_puts_.fetch_add(raw_puts, std::memory_order_relaxed);
      if (zero_chunks > 0U) codec_zero_chunks_.fetch_add(zero_chunks, std::memory_order_relaxed);
      if (enc_ns > 0U) codec_enc_ns_.fetch_add(enc_ns, std::memory_order_relaxed);
      if (__builtin_expect(fctx.mode_stats, 0)) {
        for (std::size_t m = 0U; m < kCodecModeCount; ++m) {
          const std::uint64_t mp = fctx.stats[0].mode_puts[m] + fctx.stats[1].mode_puts[m];
          const std::uint64_t mr = fctx.stats[0].mode_raw[m] + fctx.stats[1].mode_raw[m];
          const std::uint64_t ms = fctx.stats[0].mode_stored[m] + fctx.stats[1].mode_stored[m];
          const std::uint64_t me = fctx.stats[0].mode_enc_ns[m] + fctx.stats[1].mode_enc_ns[m];
          if ((mp | mr | ms | me) != 0U) {
            auto& entry = codec_mode_stats_->entries[m];
            if (mp > 0U) entry.puts.fetch_add(mp, std::memory_order_relaxed);
            if (mr > 0U) entry.raw_bytes.fetch_add(mr, std::memory_order_relaxed);
            if (ms > 0U) entry.stored_bytes.fetch_add(ms, std::memory_order_relaxed);
            if (me > 0U) entry.enc_ns.fetch_add(me, std::memory_order_relaxed);
          }
        }
      }
      return true;
    }
    // Pool submission failed (stopping): FanoutGuard releases fanout slot; fall through cleanly.
  }

  const bool use_pipelined_comp =
      (!single_chunk && compress_enabled_ && codec_pool_ != nullptr);
  std::uint64_t offset = 0U;
  std::uint32_t chunk_idx = 0U;
  std::uint32_t recorded_stored_bytes = 0U;

  // Double-buffered pipelined multi-chunk compression (> 32 MiB):
  //   - Slab 0 = thread_local_comp_slab() (also holds caller precomp_data for chunk 0)
  //   - Slab 1 = thread_local_comp_slab_alt() (never allocated for <= 32 MiB tensors)
  //   - Direct put_tensor(64M/128M): overlaps chunk 1 compression with chunk 0 compression!
  //   - Pre-compressed chunk 0 / chunk k>=1: overlaps chunk k+1 compression with chunk k DMA!
  nvme_codec::CompSlab* pipe_slabs[2]{nullptr, nullptr};
  MultiChunkCodecPool::Job next_comp_job{};
  bool next_comp_active = false;
  std::uint32_t next_comp_chunk_idx = 0U;
  struct PendingJobWaitGuard final {
    MultiChunkCodecPool* pool = nullptr;
    MultiChunkCodecPool::Job* job = nullptr;
    bool* active = nullptr;
    ~PendingJobWaitGuard() {
      if (pool != nullptr && job != nullptr && active != nullptr && *active) {
        pool->wait(*job);
        *active = false;
      }
    }
  };
  PendingJobWaitGuard comp_wait_guard{codec_pool_.get(), &next_comp_job, &next_comp_active};

  auto dispatch_next_compress = [&](std::uint32_t target_idx, int slab_idx) noexcept {
    const std::uint64_t next_off = static_cast<std::uint64_t>(target_idx) * kNvmeTensorChunkBytes;
    if (next_off >= byte_count) {
      return;
    }
    const auto next_len = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(byte_count - next_off, kNvmeTensorChunkBytes));
    if (next_len < nvme_codec::kMinCompressBytes) {
      return;
    }
    next_comp_job.kind = MultiChunkCodecPool::Job::Kind::kCompress;
    next_comp_job.src = bytes + next_off;
    next_comp_job.src_bytes = next_len;
    next_comp_job.dst = nullptr;
    next_comp_job.dst_bytes = 0U;
    next_comp_job.dst_slab = pipe_slabs[slab_idx];
    next_comp_job.timing = __builtin_expect(codec_timing_enabled_, 0);
    if (codec_pool_->submit(&next_comp_job)) {
      next_comp_active = true;
      next_comp_chunk_idx = target_idx;
    }
  };

  if (use_pipelined_comp) {
    pipe_slabs[0] = &thread_local_comp_slab();
    pipe_slabs[1] = &thread_local_comp_slab_alt();
    // Kick off chunk 1 compression immediately into slab 1 so it overlaps with either
    // chunk 0 compression (direct put_tensor) or chunk 0 DMA (precomp chunk 0).
    dispatch_next_compress(1U, 1);
  }

  while (offset < byte_count) {
    const auto chunk_len = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(byte_count - offset, kNvmeTensorChunkBytes));
    const bool is_last_chunk = (offset + chunk_len >= byte_count);
    const mf_kv_key_v1 key =
        make_tensor_chunk_key(incarnation, session_id, object_id, generation, chunk_idx);
    const void* write_ptr = bytes + offset;
    std::uint32_t write_len = chunk_len;
    bool chunk_compressed = false;
    std::uint8_t chunk_mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
    if (compress_enabled_) {
      if (chunk_idx == 0U && precomp_data != nullptr && precomp_bytes > 0U &&
          precomp_bytes < chunk_len) {
        write_ptr = precomp_data;
        write_len = precomp_bytes;
        chunk_compressed = true;
        if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
          LastPrecompInfo& last = thread_local_last_precomp();
          if (last.ptr == precomp_data && last.stored_bytes == precomp_bytes) {
            chunk_mode = last.mode;
            last.ptr = nullptr;
          } else if (precomp_bytes >= sizeof(nvme_codec::Header)) {
            chunk_mode = static_cast<const std::uint8_t*>(
                precomp_data)[offsetof(nvme_codec::Header, mode)];
          }
        }
      } else if (use_pipelined_comp && next_comp_active && next_comp_chunk_idx == chunk_idx) {
        codec_pool_->wait(next_comp_job);
        next_comp_active = false;
        const nvme_codec::CompressResult& cr = next_comp_job.comp_result;
        if (next_comp_job.timing) {
          codec_enc_ns_.fetch_add(next_comp_job.elapsed_ns, std::memory_order_relaxed);
          if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
            codec_mode_stats_->at(static_cast<std::uint8_t>(cr.mode))
                .enc_ns.fetch_add(next_comp_job.elapsed_ns, std::memory_order_relaxed);
          }
        }
        if (cr.compressed && cr.stored_bytes > 0U && cr.stored_bytes < chunk_len &&
            cr.stored_bytes <= std::numeric_limits<std::uint32_t>::max()) {
          if (cr.zero_chunks > 0U) {
            codec_zero_chunks_.fetch_add(cr.zero_chunks, std::memory_order_relaxed);
          }
          write_ptr = next_comp_job.dst_slab->data();
          write_len = static_cast<std::uint32_t>(cr.stored_bytes);
          chunk_compressed = true;
          chunk_mode = static_cast<std::uint8_t>(cr.mode);
        }
      } else if (!(chunk_idx == 0U && precomp_attempted) &&
                 chunk_len >= nvme_codec::kMinCompressBytes) {
        std::uint32_t comp_len = 0U;
        if (const void* cptr = try_compress_chunk(bytes + offset, chunk_len, comp_len);
            cptr != nullptr && comp_len > 0U && comp_len < chunk_len) {
          write_ptr = cptr;
          write_len = comp_len;
          chunk_compressed = true;
          if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
            LastPrecompInfo& last = thread_local_last_precomp();
            if (last.ptr == cptr && last.stored_bytes == comp_len) {
              chunk_mode = last.mode;
              last.ptr = nullptr;
            }
          }
        }
      }
      // Overlap chunk_idx + 1 compression into the alternate slab while chunk_idx runs NVMe DMA.
      // (Chunk 1 was already dispatched before chunk 0.)
      if (use_pipelined_comp && chunk_idx >= 1U && !is_last_chunk && !next_comp_active) {
        dispatch_next_compress(chunk_idx + 1U, static_cast<int>((chunk_idx + 1U) & 1U));
      }
    }
    if (mf_kvstore_put_aligned_ex(store, &key, write_ptr, write_len,
                                  is_last_chunk ? on_reserved : nullptr,
                                  is_last_chunk ? on_reserved_ctx : nullptr) != MF_KV_OK) {
      for (std::uint32_t prev = 0U; prev < chunk_idx; ++prev) {
        const mf_kv_key_v1 prev_key =
            make_tensor_chunk_key(incarnation, session_id, object_id, generation, prev);
        (void)mf_kvstore_erase(store, &prev_key);
      }
      return false;
    }
    codec_raw_in_bytes_.fetch_add(chunk_len, std::memory_order_relaxed);
    codec_stored_out_bytes_.fetch_add(write_len, std::memory_order_relaxed);
    if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
      auto& entry = codec_mode_stats_->at(chunk_mode);
      entry.puts.fetch_add(1U, std::memory_order_relaxed);
      entry.raw_bytes.fetch_add(chunk_len, std::memory_order_relaxed);
      entry.stored_bytes.fetch_add(write_len, std::memory_order_relaxed);
    }
    if (chunk_compressed) {
      codec_comp_puts_.fetch_add(1U, std::memory_order_relaxed);
      if (single_chunk) {
        recorded_stored_bytes = write_len;
      }
    } else {
      codec_raw_puts_.fetch_add(1U, std::memory_order_relaxed);
    }
    offset += chunk_len;
    ++chunk_idx;
  }
  if (out_stored_bytes != nullptr) {
    *out_stored_bytes = recorded_stored_bytes;
  }
  return true;
}

bool NvmeTierSupervisor::put_tensor(std::uint64_t incarnation, std::uint64_t session_id,
                                    std::uint64_t object_id, std::uint32_t generation,
                                    const void* data, std::uint64_t byte_count,
                                    std::uint32_t* out_stored_bytes) {
  return put_tensor_ordered(incarnation, session_id, object_id, generation, data, byte_count,
                            nullptr, nullptr, nullptr, 0U, out_stored_bytes);
}

bool NvmeTierSupervisor::put_tensors_batch(std::uint64_t incarnation, std::uint64_t session_id,
                                           BatchPutItem* items, std::size_t count) {
  if (!active_ || !engine_ || items == nullptr || count == 0U) {
    return false;
  }
  for (std::size_t i = 0U; i < count; ++i) {
    items[i].out_stored_bytes = 0U;
  }
  if (count == 1U) {
    return put_tensor_ordered(incarnation, session_id, items[0].object_id, items[0].generation,
                              items[0].data, items[0].byte_count, nullptr, nullptr,
                              items[0].precomp_data, items[0].precomp_bytes,
                              &items[0].out_stored_bytes, items[0].precomp_attempted);
  }
  mf_kvstore_t* store = engine_->raw_store();
  if (store == nullptr) {
    return false;
  }
  constexpr std::size_t kMaxBatch = 8U;
  bool can_batch = (count <= kMaxBatch && mf_kvstore_is_ephemeral(store) != 0);
  for (std::size_t i = 0U; i < count && can_batch; ++i) {
    if (items[i].data == nullptr || items[i].byte_count == 0U ||
        items[i].byte_count > kNvmeTensorChunkBytes) {
      can_batch = false;
    } else if (compress_enabled_ && !items[i].precomp_attempted &&
               items[i].precomp_data == nullptr &&
               items[i].byte_count >= nvme_codec::kMinCompressBytes) {
      can_batch = false;
    }
  }
  if (can_batch) {
    std::array<mf_kv_key_v1, kMaxBatch> keys{};
    std::array<mf_kv_put_item_v1, kMaxBatch> kv_items{};
    std::array<bool, kMaxBatch> chunk_compressed{};
    std::array<std::uint8_t, kMaxBatch> chunk_mode{};
    const bool mode_stats = __builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0);
    for (std::size_t i = 0U; i < count; ++i) {
      keys[i] = make_tensor_chunk_key(incarnation, session_id, items[i].object_id,
                                      items[i].generation, 0U);
      const void* write_ptr = items[i].data;
      auto write_len = static_cast<std::uint32_t>(items[i].byte_count);
      chunk_compressed[i] = false;
      chunk_mode[i] = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
      if (compress_enabled_ && items[i].precomp_data != nullptr &&
          items[i].precomp_bytes > 0U && items[i].precomp_bytes < items[i].byte_count) {
        write_ptr = items[i].precomp_data;
        write_len = items[i].precomp_bytes;
        chunk_compressed[i] = true;
        if (mode_stats && items[i].precomp_bytes >= sizeof(nvme_codec::Header)) {
          chunk_mode[i] = static_cast<const std::uint8_t*>(
              items[i].precomp_data)[offsetof(nvme_codec::Header, mode)];
        }
      }
      kv_items[i].key = &keys[i];
      kv_items[i].aligned_data = write_ptr;
      kv_items[i].len = write_len;
    }
    if (mf_kvstore_put_aligned_batch(store, kv_items.data(),
                                     static_cast<std::uint32_t>(count)) != MF_KV_OK) {
      return false;
    }
    std::uint64_t raw_in = 0U;
    std::uint64_t stored_out = 0U;
    std::uint64_t comp_puts = 0U;
    std::uint64_t raw_puts = 0U;
    for (std::size_t i = 0U; i < count; ++i) {
      raw_in += items[i].byte_count;
      stored_out += kv_items[i].len;
      if (chunk_compressed[i]) {
        ++comp_puts;
        items[i].out_stored_bytes = kv_items[i].len;
      } else {
        ++raw_puts;
      }
      if (mode_stats) {
        auto& entry = codec_mode_stats_->at(chunk_mode[i]);
        entry.puts.fetch_add(1U, std::memory_order_relaxed);
        entry.raw_bytes.fetch_add(items[i].byte_count, std::memory_order_relaxed);
        entry.stored_bytes.fetch_add(kv_items[i].len, std::memory_order_relaxed);
      }
    }
    codec_raw_in_bytes_.fetch_add(raw_in, std::memory_order_relaxed);
    codec_stored_out_bytes_.fetch_add(stored_out, std::memory_order_relaxed);
    if (comp_puts > 0U) {
      codec_comp_puts_.fetch_add(comp_puts, std::memory_order_relaxed);
    }
    if (raw_puts > 0U) {
      codec_raw_puts_.fetch_add(raw_puts, std::memory_order_relaxed);
    }
    return true;
  }

  for (std::size_t i = 0U; i < count; ++i) {
    if (!put_tensor_ordered(incarnation, session_id, items[i].object_id, items[i].generation,
                            items[i].data, items[i].byte_count, nullptr, nullptr,
                            items[i].precomp_data, items[i].precomp_bytes,
                            &items[i].out_stored_bytes, items[i].precomp_attempted)) {
      for (std::size_t prev = 0U; prev < i; ++prev) {
        erase_tensor(incarnation, session_id, items[prev].object_id, items[prev].generation,
                     items[prev].byte_count);
        items[prev].out_stored_bytes = 0U;
      }
      return false;
    }
  }
  return true;
}

bool NvmeTierSupervisor::get_tensor(std::uint64_t incarnation, std::uint64_t session_id,
                                    std::uint64_t object_id, std::uint32_t generation,
                                    void* out_data, std::uint64_t byte_count,
                                    std::uint64_t out_buffer_cap,
                                    std::uint32_t hint_stored_bytes,
                                    void (*on_dma_done)(void*) noexcept,
                                    void* on_dma_done_ctx) {
  struct DmaDoneGuard final {
    void (*fn)(void*) noexcept = nullptr;
    void* ctx = nullptr;
    bool fired = false;
    void fire() noexcept {
      if (!fired && fn != nullptr) {
        fired = true;
        fn(ctx);
      }
    }
    ~DmaDoneGuard() { fire(); }
  };
  DmaDoneGuard dma_guard{on_dma_done, on_dma_done_ctx, false};
  if (!active_ || !engine_ || out_data == nullptr || byte_count == 0U) {
    return false;
  }
  mf_kvstore_t* store = engine_->raw_store();
  if (store == nullptr) {
    return false;
  }
  auto* bytes = static_cast<std::uint8_t*>(out_data);
  const std::uint64_t total_cap =
      (out_buffer_cap >= byte_count) ? out_buffer_cap : byte_count;
  const bool single_chunk = (byte_count <= kNvmeTensorChunkBytes);
  const bool use_pipelined_decomp =
      (!single_chunk && compress_enabled_ && codec_pool_ != nullptr);
  std::uint64_t offset = 0U;
  std::uint32_t chunk_idx = 0U;

  // Pipelined zero-CompSlab multi-chunk decompression (> 32 MiB):
  // Overlap chunk k's in-place decompression inside [offset_k, offset_k + 32 MiB)
  // with chunk k+1's NVMe DMA read into disjoint [offset_{k+1}, offset_{k+1} + chunk_len).
  MultiChunkCodecPool::Job prev_decomp_job{};
  bool prev_decomp_active = false;
  std::uint32_t prev_decomp_chunk_len = 0U;
  std::uint32_t prev_decomp_got_len = 0U;
  std::uint8_t prev_decomp_mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
  struct PendingDecompWaitGuard final {
    MultiChunkCodecPool* pool = nullptr;
    MultiChunkCodecPool::Job* job = nullptr;
    bool* active = nullptr;
    ~PendingDecompWaitGuard() {
      if (pool != nullptr && job != nullptr && active != nullptr && *active) {
        pool->wait(*job);
        *active = false;
      }
    }
  };
  PendingDecompWaitGuard decomp_wait_guard{codec_pool_.get(), &prev_decomp_job, &prev_decomp_active};

  auto retire_prev_decomp = [&]() noexcept -> bool {
    if (!prev_decomp_active) {
      return true;
    }
    codec_pool_->wait(prev_decomp_job);
    prev_decomp_active = false;
    if (prev_decomp_job.timing) {
      codec_dec_ns_.fetch_add(prev_decomp_job.elapsed_ns, std::memory_order_relaxed);
    }
    if (!prev_decomp_job.decomp_ok) {
      return false;
    }
    codec_comp_gets_.fetch_add(1U, std::memory_order_relaxed);
    if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
      auto& entry = codec_mode_stats_->at(prev_decomp_mode);
      entry.gets.fetch_add(1U, std::memory_order_relaxed);
      entry.raw_bytes.fetch_add(prev_decomp_chunk_len, std::memory_order_relaxed);
      entry.stored_bytes.fetch_add(prev_decomp_got_len, std::memory_order_relaxed);
      if (prev_decomp_job.timing) {
        entry.dec_ns.fetch_add(prev_decomp_job.elapsed_ns, std::memory_order_relaxed);
      }
    }
    return true;
  };

  while (offset < byte_count) {
    const auto chunk_len = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(byte_count - offset, kNvmeTensorChunkBytes));
    std::uint32_t chunk_cap = chunk_len;
    if (offset + chunk_len == byte_count && total_cap > offset) {
      const std::uint64_t rem_cap = total_cap - offset;
      const std::uint64_t max_u32 = std::numeric_limits<std::uint32_t>::max();
      chunk_cap = static_cast<std::uint32_t>(std::min<std::uint64_t>(rem_cap, max_u32));
    }
    const mf_kv_key_v1 key =
        make_tensor_chunk_key(incarnation, session_id, object_id, generation, chunk_idx);
    const bool is_last_chunk = (offset + chunk_len >= byte_count);
    std::uint32_t got_len = 0U;
    std::uint32_t effective_hint = single_chunk ? hint_stored_bytes : 0U;
    if (!single_chunk && compress_enabled_) {
      std::uint32_t chunk_stored = 0U;
      if (mf_kvstore_contains(store, &key, &chunk_stored) != 0 && chunk_stored > 0U &&
          chunk_stored < chunk_len) {
        effective_hint = chunk_stored;
      }
    }
    if (compress_enabled_ && effective_hint > 0U && effective_hint < chunk_len) {
      const std::uint64_t aligned_hint =
          nvme_codec::detail::align_up_u64(effective_hint, nvme_codec::kAlign4K);
      // On small L2 budgets (<= 64 MiB, 2 prefetch slots), decode latency directly gates
      // NVMe DMA concurrency: read into thread-local CompSlab and run 3-way parallel Rans7
      // chunk decode across caller + MultiChunkCodecPool (~0.75 ms vs 2.22 ms!).
      const bool want_parallel_decomp =
          single_chunk && codec_pool_ != nullptr &&
          policy_.l2_budget_bytes <= (UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024)) &&
          chunk_len >= (UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024));
      const bool can_inplace =
          !want_parallel_decomp &&
          ((reinterpret_cast<std::uintptr_t>(bytes + offset) &
            (nvme_codec::kAlign4K - 1U)) == 0U) &&
          ((chunk_len & (nvme_codec::kAlign4K - 1U)) == 0U) &&
          (chunk_len > aligned_hint) &&
          ((chunk_len - aligned_hint) >= nvme_codec::kChunkBytes * 2U);
      if (can_inplace) {
        // Zero-CompSlab in-place compressed read: DMA stored_bytes into the tail of the
        // caller's 4 KiB-aligned L2 slab, release DMA-active accounting on the final chunk,
        // then decompress forward in-place (stage_if_overlap handles the final <= 128 KiB tail).
        const std::uint64_t shift = chunk_len - aligned_hint;
        if (mf_kvstore_get_aligned(store, &key, bytes + offset + shift,
                                   static_cast<std::uint32_t>(aligned_hint),
                                   &got_len) != MF_KV_OK ||
            got_len != effective_hint) {
          return false;
        }
        if (is_last_chunk) {
          dma_guard.fire();
        }
        std::uint8_t hdr_mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
        if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr &&
                                 got_len >= sizeof(nvme_codec::Header),
                             0)) {
          hdr_mode = (bytes + offset + shift)[offsetof(nvme_codec::Header, mode)];
        }
        if (use_pipelined_decomp && !is_last_chunk) {
          // Retire chunk k-1's decompression (almost certainly finished during chunk k DMA),
          // then dispatch chunk k's in-place decompression to overlap with chunk k+1 DMA!
          if (!retire_prev_decomp()) {
            return false;
          }
          prev_decomp_job.kind = MultiChunkCodecPool::Job::Kind::kDecompress;
          prev_decomp_job.src = bytes + offset + shift;
          prev_decomp_job.src_bytes = got_len;
          prev_decomp_job.dst = bytes + offset;
          prev_decomp_job.dst_bytes = chunk_len;
          prev_decomp_job.dst_slab = nullptr;
          prev_decomp_job.timing = __builtin_expect(codec_timing_enabled_, 0);
          prev_decomp_chunk_len = chunk_len;
          prev_decomp_got_len = got_len;
          prev_decomp_mode = hdr_mode;
          if (codec_pool_->submit(&prev_decomp_job)) {
            prev_decomp_active = true;
            offset += chunk_len;
            ++chunk_idx;
            continue;
          }
        }
        const bool timing = __builtin_expect(codec_timing_enabled_, 0);
        const std::uint64_t t0 = timing ? codec_now_ns() : 0U;
        const bool ok = nvme_codec::decompress(bytes + offset + shift, got_len,
                                               bytes + offset, chunk_len);
        const std::uint64_t dec_elapsed = timing ? (codec_now_ns() - t0) : 0U;
        if (timing) {
          codec_dec_ns_.fetch_add(dec_elapsed, std::memory_order_relaxed);
        }
        if (!ok) {
          return false;
        }
        codec_comp_gets_.fetch_add(1U, std::memory_order_relaxed);
        if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
          auto& entry = codec_mode_stats_->at(hdr_mode);
          entry.gets.fetch_add(1U, std::memory_order_relaxed);
          entry.raw_bytes.fetch_add(chunk_len, std::memory_order_relaxed);
          entry.stored_bytes.fetch_add(got_len, std::memory_order_relaxed);
          if (timing) {
            entry.dec_ns.fetch_add(dec_elapsed, std::memory_order_relaxed);
          }
        }
        offset += chunk_len;
        ++chunk_idx;
        continue;
      }
      // Fallback for tiny savings (< 128 KiB) or unaligned destination.
      nvme_codec::CompSlab& slab = thread_local_comp_slab();
      if (!slab.ensure(effective_hint)) {
        return false;
      }
      if (mf_kvstore_get_aligned(store, &key, slab.data(),
                                 static_cast<std::uint32_t>(slab.capacity()),
                                 &got_len) != MF_KV_OK ||
          got_len != effective_hint) {
        return false;
      }
      if (is_last_chunk) {
        dma_guard.fire();
      }
      std::uint8_t hdr_mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
      if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr &&
                               got_len >= sizeof(nvme_codec::Header),
                           0)) {
        hdr_mode = slab.data()[offsetof(nvme_codec::Header, mode)];
      }
      const bool timing = __builtin_expect(codec_timing_enabled_, 0);
      const std::uint64_t t0 = timing ? codec_now_ns() : 0U;
      bool ok = decompress_chunk_with_optional_parallel(slab.data(), got_len, bytes + offset,
                                                        chunk_len, want_parallel_decomp);
      const std::uint64_t dec_elapsed = timing ? (codec_now_ns() - t0) : 0U;
      if (timing) {
        codec_dec_ns_.fetch_add(dec_elapsed, std::memory_order_relaxed);
      }
      if (!ok) {
        return false;
      }
      codec_comp_gets_.fetch_add(1U, std::memory_order_relaxed);
      if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
        auto& entry = codec_mode_stats_->at(hdr_mode);
        entry.gets.fetch_add(1U, std::memory_order_relaxed);
        entry.raw_bytes.fetch_add(chunk_len, std::memory_order_relaxed);
        entry.stored_bytes.fetch_add(got_len, std::memory_order_relaxed);
        if (timing) {
          entry.dec_ns.fetch_add(dec_elapsed, std::memory_order_relaxed);
        }
      }
      offset += chunk_len;
      ++chunk_idx;
      continue;
    }
    if (mf_kvstore_get_aligned(store, &key, bytes + offset, chunk_cap, &got_len) != MF_KV_OK) {
      return false;
    }
    if (offset + chunk_len >= byte_count) {
      dma_guard.fire();
    }
    if (got_len != chunk_len) {
      if (compress_enabled_ && got_len >= sizeof(nvme_codec::Header) && got_len < chunk_len) {
        nvme_codec::CompSlab& slab = thread_local_comp_slab();
        if (!slab.ensure(chunk_len)) {
          return false;
        }
        std::uint8_t hdr_mode = static_cast<std::uint8_t>(nvme_codec::Mode::kRaw);
        if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
          hdr_mode = (bytes + offset)[offsetof(nvme_codec::Header, mode)];
        }
        const bool timing = __builtin_expect(codec_timing_enabled_, 0);
        const std::uint64_t t0 = timing ? codec_now_ns() : 0U;
        const bool ok = nvme_codec::decompress(bytes + offset, got_len, slab.data(), chunk_len);
        const std::uint64_t dec_elapsed = timing ? (codec_now_ns() - t0) : 0U;
        if (timing) {
          codec_dec_ns_.fetch_add(dec_elapsed, std::memory_order_relaxed);
        }
        if (!ok) {
          return false;
        }
        std::memcpy(bytes + offset, slab.data(), chunk_len);
        codec_comp_gets_.fetch_add(1U, std::memory_order_relaxed);
        if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
          auto& entry = codec_mode_stats_->at(hdr_mode);
          entry.gets.fetch_add(1U, std::memory_order_relaxed);
          entry.raw_bytes.fetch_add(chunk_len, std::memory_order_relaxed);
          entry.stored_bytes.fetch_add(got_len, std::memory_order_relaxed);
          if (timing) {
            entry.dec_ns.fetch_add(dec_elapsed, std::memory_order_relaxed);
          }
        }
      } else {
        return false;
      }
    } else if (__builtin_expect(mode_stats_enabled_ && codec_mode_stats_ != nullptr, 0)) {
      auto& entry = codec_mode_stats_->at(static_cast<std::uint8_t>(nvme_codec::Mode::kRaw));
      entry.gets.fetch_add(1U, std::memory_order_relaxed);
      entry.raw_bytes.fetch_add(chunk_len, std::memory_order_relaxed);
      entry.stored_bytes.fetch_add(got_len, std::memory_order_relaxed);
    }
    offset += chunk_len;
    ++chunk_idx;
  }
  return retire_prev_decomp();
}

void NvmeTierSupervisor::erase_tensor(std::uint64_t incarnation, std::uint64_t session_id,
                                      std::uint64_t object_id, std::uint32_t generation,
                                      std::uint64_t byte_count) {
  if (!active_ || !engine_ || byte_count == 0U) {
    return;
  }
  mf_kvstore_t* store = engine_->raw_store();
  if (store == nullptr) {
    return;
  }
  const std::uint32_t chunk_count = static_cast<std::uint32_t>(
      (byte_count + kNvmeTensorChunkBytes - 1U) / kNvmeTensorChunkBytes);
  for (std::uint32_t chunk_idx = 0U; chunk_idx < chunk_count; ++chunk_idx) {
    const mf_kv_key_v1 key =
        make_tensor_chunk_key(incarnation, session_id, object_id, generation, chunk_idx);
    (void)mf_kvstore_erase(store, &key);
  }
}

void NvmeTierSupervisor::trim_empty_segment() noexcept {
  if (!active_ || !engine_) {
    return;
  }
  if (mf_kvstore_t* store = engine_->raw_store(); store != nullptr) {
    mf_kvstore_trim_empty(store);
  }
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

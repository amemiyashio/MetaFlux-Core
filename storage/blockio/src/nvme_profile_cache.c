#define _GNU_SOURCE

#include "metaflux/storage/blockio/nvme_selfcheck.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void mkdir_p_dir(const char* dir) {
  if (!dir || dir[0] == '\0') {
    return;
  }
  char tmp[512];
  snprintf(tmp, sizeof(tmp), "%s", dir);
  for (char* p = tmp + 1; *p; ++p) {
    if (*p == '/') {
      *p = '\0';
      (void)mkdir(tmp, 0700);
      *p = '/';
    }
  }
  (void)mkdir(tmp, 0700);
}

int mf_nvme_profile_cache_path(const char* cache_dir, const char* target_dir,
                               const char* fingerprint_hex, char* out_path, size_t cap) {
  if (!fingerprint_hex || strlen(fingerprint_hex) < 16U || !out_path || cap < 64U) {
    return -EINVAL;
  }
  char base[384];
  if (cache_dir && cache_dir[0] != '\0') {
    snprintf(base, sizeof(base), "%s", cache_dir);
  } else {
    const char* xdg = getenv("XDG_CACHE_HOME");
    const char* home = getenv("HOME");
    if (xdg && xdg[0] != '\0') {
      snprintf(base, sizeof(base), "%s/metaflux", xdg);
    } else if (home && home[0] != '\0') {
      snprintf(base, sizeof(base), "%s/.cache/metaflux", home);
    } else if (target_dir && target_dir[0] != '\0') {
      snprintf(base, sizeof(base), "%s", target_dir);
    } else {
      snprintf(base, sizeof(base), ".");
    }
  }
  snprintf(out_path, cap, "%s/nvme-profile-%.16s.json", base, fingerprint_hex);
  return 0;
}

static bool extract_json_u64(const char* json, const char* key, uint64_t* out_val) {
  char pattern[96];
  snprintf(pattern, sizeof(pattern), "\"%s\":", key);
  const char* p = strstr(json, pattern);
  if (!p) {
    return false;
  }
  p += strlen(pattern);
  while (*p == ' ' || *p == '\t') ++p;
  char* end = NULL;
  errno = 0;
  unsigned long long v = strtoull(p, &end, 10);
  if (errno != 0 || end == p) {
    return false;
  }
  *out_val = (uint64_t)v;
  return true;
}

static bool extract_json_str(const char* json, const char* key, char* out_buf, size_t cap) {
  char pattern[96];
  snprintf(pattern, sizeof(pattern), "\"%s\":", key);
  const char* p = strstr(json, pattern);
  if (!p) {
    return false;
  }
  p += strlen(pattern);
  while (*p == ' ' || *p == '\t') ++p;
  if (*p != '"') {
    return false;
  }
  ++p;
  const char* end = strchr(p, '"');
  if (!end) {
    return false;
  }
  size_t len = (size_t)(end - p);
  if (len >= cap) len = cap - 1U;
  memcpy(out_buf, p, len);
  out_buf[len] = '\0';
  return true;
}

int mf_nvme_profile_cache_save(const char* path, const mf_nvme_device_info_v1* info,
                               const mf_nvme_calib_metrics_v1* metrics,
                               const mf_nvme_optimal_config_v1* cfg) {
  if (!path || !info || !metrics || !cfg) {
    return -EINVAL;
  }
  char dir[512];
  snprintf(dir, sizeof(dir), "%s", path);
  char* slash = strrchr(dir, '/');
  if (slash && slash != dir) {
    *slash = '\0';
    mkdir_p_dir(dir);
  }

  char tmp_path[640];
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
  int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) {
    return -errno;
  }

  char buf[4096];
  int n = snprintf(
      buf, sizeof(buf),
      "{\n"
      "  \"schema_version\": %u,\n"
      "  \"fingerprint_hex\": \"%s\",\n"
      "  \"calibrated_epoch_sec\": %llu,\n"
      "  \"model\": \"%s\",\n"
      "  \"seq_read_mbps\": %u,\n"
      "  \"seq_write_mbps\": %u,\n"
      "  \"rw_interference_p99_x100\": %u,\n"
      "  \"fixed_buf_gain_pct\": %u,\n"
      "  \"sqpoll_gain_pct\": %u,\n"
      "  \"calib_bytes_written\": %u,\n"
      "  \"calib_duration_ms\": %u,\n"
      "  \"health_state\": %u,\n"
      "  \"effective_tier_mode\": %u,\n"
      "  \"io_engine\": %u,\n"
      "  \"dma_mode\": %u,\n"
      "  \"chunk_bytes\": %u,\n"
      "  \"read_qd\": %u,\n"
      "  \"write_qd\": %u,\n"
      "  \"write_ioprio_low\": %u,\n"
      "  \"use_o_direct\": %u,\n"
      "  \"use_fixed_buffers\": %u,\n"
      "  \"fixed_buffer_budget_bytes\": %u,\n"
      "  \"use_sqpoll\": %u,\n"
      "  \"use_iopoll\": %u,\n"
      "  \"prefetch_chunks_ahead\": %u,\n"
      "  \"min_sparse_ctx_tokens\": %u,\n"
      "  \"expected_chunk_p50_us\": %u,\n"
      "  \"expected_chunk_bw_mbps\": %u,\n"
      "  \"hot_pool_bytes\": %llu,\n"
      "  \"disk_quota_bytes\": %llu,\n"
      "  \"daily_write_budget_bytes\": %llu,\n"
      "  \"reason_flags\": %llu\n"
      "}\n",
      cfg->schema_version, cfg->fingerprint_hex, (unsigned long long)cfg->calibrated_epoch_sec,
      info->model, metrics->seq_read_mbps, metrics->seq_write_mbps,
      metrics->rw_interference_p99_x100, metrics->fixed_buf_gain_pct, metrics->sqpoll_gain_pct,
      metrics->calib_bytes_written, metrics->calib_duration_ms,
      cfg->health_state, cfg->effective_tier_mode, cfg->io_engine, cfg->dma_mode,
      cfg->chunk_bytes, cfg->read_qd, cfg->write_qd, cfg->write_ioprio_low,
      cfg->use_o_direct, cfg->use_fixed_buffers, cfg->fixed_buffer_budget_bytes,
      cfg->use_sqpoll, cfg->use_iopoll, cfg->prefetch_chunks_ahead, cfg->min_sparse_ctx_tokens,
      cfg->expected_chunk_p50_us, cfg->expected_chunk_bw_mbps,
      (unsigned long long)cfg->hot_pool_bytes, (unsigned long long)cfg->disk_quota_bytes,
      (unsigned long long)cfg->daily_write_budget_bytes, (unsigned long long)cfg->reason_flags);

  int rc = 0;
  if (n < 0 || (size_t)n >= sizeof(buf)) {
    rc = -ENOSPC;
  } else if (write(fd, buf, (size_t)n) != (ssize_t)n) {
    rc = -errno;
  } else if (fsync(fd) != 0) {
    rc = -errno;
  }
  close(fd);
  if (rc == 0) {
    if (rename(tmp_path, path) != 0) {
      rc = -errno;
      unlink(tmp_path);
    }
  } else {
    unlink(tmp_path);
  }
  return rc;
}

int mf_nvme_profile_cache_load(const char* path, const char* expected_fingerprint,
                               uint64_t max_age_sec, mf_nvme_calib_metrics_v1* out_metrics,
                               mf_nvme_optimal_config_v1* out_cfg) {
  if (!path || !expected_fingerprint || !out_cfg) {
    return -EINVAL;
  }
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return -errno;
  }
  char buf[8192];
  ssize_t n = read(fd, buf, sizeof(buf) - 1U);
  close(fd);
  if (n <= 0) {
    return -EIO;
  }
  buf[n] = '\0';

  uint64_t schema = 0ULL, ts = 0ULL;
  char fp[65];
  if (!extract_json_u64(buf, "schema_version", &schema) || schema != MF_KVTIER_SCHEMA_VERSION) {
    return -EINVAL;
  }
  if (!extract_json_str(buf, "fingerprint_hex", fp, sizeof(fp)) ||
      strcmp(fp, expected_fingerprint) != 0) {
    return -ESTALE;
  }
  if (!extract_json_u64(buf, "calibrated_epoch_sec", &ts)) {
    return -EINVAL;
  }
  uint64_t now = (uint64_t)time(NULL);
  uint64_t ttl = max_age_sec ? max_age_sec : (UINT64_C(30) * 86400ULL);
  if (now > ts && (now - ts) > ttl) {
    return -ESTALE;
  }

  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = (uint32_t)schema;
  cfg.calibrated_epoch_sec = ts;
  snprintf(cfg.fingerprint_hex, sizeof(cfg.fingerprint_hex), "%s", fp);

  uint64_t v = 0ULL;
  if (!extract_json_u64(buf, "chunk_bytes", &v) || v < 4096ULL) return -EINVAL;
  cfg.chunk_bytes = (uint32_t)v;
  if (extract_json_u64(buf, "health_state", &v)) cfg.health_state = (uint32_t)v;
  if (extract_json_u64(buf, "effective_tier_mode", &v)) cfg.effective_tier_mode = (uint32_t)v;
  if (extract_json_u64(buf, "io_engine", &v)) cfg.io_engine = (uint32_t)v;
  if (extract_json_u64(buf, "dma_mode", &v)) cfg.dma_mode = (uint32_t)v;
  if (extract_json_u64(buf, "read_qd", &v)) cfg.read_qd = (uint32_t)v;
  if (extract_json_u64(buf, "write_qd", &v)) cfg.write_qd = (uint32_t)v;
  if (extract_json_u64(buf, "write_ioprio_low", &v)) cfg.write_ioprio_low = (uint32_t)v;
  if (extract_json_u64(buf, "use_o_direct", &v)) cfg.use_o_direct = (uint32_t)v;
  if (extract_json_u64(buf, "use_fixed_buffers", &v)) cfg.use_fixed_buffers = (uint32_t)v;
  if (extract_json_u64(buf, "fixed_buffer_budget_bytes", &v)) cfg.fixed_buffer_budget_bytes = (uint32_t)v;
  if (extract_json_u64(buf, "use_sqpoll", &v)) cfg.use_sqpoll = (uint32_t)v;
  if (extract_json_u64(buf, "use_iopoll", &v)) cfg.use_iopoll = (uint32_t)v;
  if (extract_json_u64(buf, "prefetch_chunks_ahead", &v)) cfg.prefetch_chunks_ahead = (uint32_t)v;
  if (extract_json_u64(buf, "min_sparse_ctx_tokens", &v)) cfg.min_sparse_ctx_tokens = (uint32_t)v;
  if (extract_json_u64(buf, "expected_chunk_p50_us", &v)) cfg.expected_chunk_p50_us = (uint32_t)v;
  if (extract_json_u64(buf, "expected_chunk_bw_mbps", &v)) cfg.expected_chunk_bw_mbps = (uint32_t)v;
  if (extract_json_u64(buf, "hot_pool_bytes", &v)) cfg.hot_pool_bytes = v;
  if (extract_json_u64(buf, "disk_quota_bytes", &v)) cfg.disk_quota_bytes = v;
  if (extract_json_u64(buf, "daily_write_budget_bytes", &v)) cfg.daily_write_budget_bytes = v;
  if (extract_json_u64(buf, "reason_flags", &v)) cfg.reason_flags = v | MF_NVME_REASON_CACHE_HIT;

  if (out_metrics) {
    memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->struct_size = (uint32_t)sizeof(*out_metrics);
    out_metrics->schema_version = MF_KVTIER_SCHEMA_VERSION;
    out_metrics->valid = 1U;
    if (extract_json_u64(buf, "seq_read_mbps", &v)) out_metrics->seq_read_mbps = (uint32_t)v;
    if (extract_json_u64(buf, "seq_write_mbps", &v)) out_metrics->seq_write_mbps = (uint32_t)v;
    if (extract_json_u64(buf, "rw_interference_p99_x100", &v)) out_metrics->rw_interference_p99_x100 = (uint32_t)v;
    if (extract_json_u64(buf, "fixed_buf_gain_pct", &v)) out_metrics->fixed_buf_gain_pct = (uint32_t)v;
    if (extract_json_u64(buf, "sqpoll_gain_pct", &v)) out_metrics->sqpoll_gain_pct = (uint32_t)v;
    if (extract_json_u64(buf, "calib_bytes_written", &v)) out_metrics->calib_bytes_written = (uint32_t)v;
    if (extract_json_u64(buf, "calib_duration_ms", &v)) out_metrics->calib_duration_ms = (uint32_t)v;
  }

  *out_cfg = cfg;
  return 0;
}

int mf_nvme_resolve_runtime_config(const mf_nvme_resolve_opts_t* opts,
                                   mf_nvme_optimal_config_v1* out_cfg,
                                   mf_nvme_selfcheck_report_v1* out_report) {
  if (!opts || !out_cfg) {
    return -EINVAL;
  }
  mf_nvme_selfcheck_report_v1 rep;
  memset(&rep, 0, sizeof(rep));
  rep.struct_size = (uint32_t)sizeof(rep);
  rep.schema_version = MF_KVTIER_SCHEMA_VERSION;

  const char* target_dir = opts->probe.target_dir;
  char default_dir[384];
  if (!target_dir || target_dir[0] == '\0') {
    const char* env_dir = getenv("METAFLUX_NVME_DIR");
    const char* xdg = getenv("XDG_CACHE_HOME");
    const char* home = getenv("HOME");
    if (env_dir && env_dir[0] != '\0') {
      snprintf(default_dir, sizeof(default_dir), "%s", env_dir);
    } else if (xdg && xdg[0] != '\0') {
      snprintf(default_dir, sizeof(default_dir), "%s/metaflux/kvstore", xdg);
    } else if (home && home[0] != '\0') {
      snprintf(default_dir, sizeof(default_dir), "%s/.cache/metaflux/kvstore", home);
    } else {
      snprintf(default_dir, sizeof(default_dir), ".");
    }
    target_dir = default_dir;
  }
  mkdir_p_dir(target_dir);
  snprintf(rep.target_dir, sizeof(rep.target_dir), "%s", target_dir);

  mf_nvme_probe_opts_t popts = opts->probe;
  popts.target_dir = target_dir;

  mf_nvme_health_state_t live_health = MF_NVME_HEALTH_HEALTHY;
  uint64_t live_reasons = 0ULL;
  int rc = mf_nvme_probe_status(&popts, &opts->bounds, &rep.device, &live_health, &live_reasons);
  if (rc != 0) {
    return rc;
  }

  /* Compute hardware fingerprint & cache path */
  char fp[65];
  mf_nvme_compute_fingerprint(&rep.device, fp);
  (void)mf_nvme_profile_cache_path(opts->cache_dir, target_dir, fp,
                                   rep.cache_path, sizeof(rep.cache_path));

  int force_recal = (opts->force_recalibrate != 0U);
  const char* env_recal = getenv("METAFLUX_NVME_RECALIBRATE");
  if (env_recal && strcmp(env_recal, "1") == 0) {
    force_recal = 1;
  }

  int cache_loaded = 0;
  if (!force_recal && live_health != MF_NVME_HEALTH_UNAVAILABLE && rep.cache_path[0] != '\0') {
    if (mf_nvme_profile_cache_load(rep.cache_path, fp, opts->cache_ttl_sec,
                                   &rep.metrics, &rep.config) == 0) {
      cache_loaded = 1;
      rep.from_cache = 1U;
      /* Always honor stricter live health (e.g. disk filled up or heated up since calibration). */
      if ((uint32_t)live_health > rep.config.health_state) {
        rep.config.health_state = (uint32_t)live_health;
        rep.config.reason_flags |= live_reasons;
        if (live_health == MF_NVME_HEALTH_READ_ONLY_ONLY) {
          rep.config.write_qd = 0U;
          rep.config.effective_tier_mode = MF_NVME_TIER_PERSIST_ONLY;
        }
      }
      /* Recompute disk_quota_bytes & daily_write_budget_bytes from live free disk & policy bounds
       * so stale cached quotas refresh cleanly without requiring recalibration. */
      mf_nvme_policy_bounds_v1 b;
      if (opts->bounds.struct_size >= sizeof(b)) {
        b = opts->bounds;
      } else {
        mf_nvme_policy_bounds_init_default(&b);
      }
      if (!b.min_free_disk_pct) b.min_free_disk_pct = 15U;
      if (!b.min_free_disk_bytes) b.min_free_disk_bytes = UINT64_C(32) * 1024ULL * 1024ULL * 1024ULL;
      if (!b.max_disk_quota_bytes) b.max_disk_quota_bytes = UINT64_C(256) * 1024ULL * 1024ULL * 1024ULL;
      if (!b.max_daily_write_bytes) b.max_daily_write_bytes = UINT64_C(512) * 1024ULL * 1024ULL * 1024ULL;
      if (live_health == MF_NVME_HEALTH_READ_ONLY_ONLY ||
          rep.config.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
        rep.config.disk_quota_bytes = 0ULL;
        rep.config.daily_write_budget_bytes = 0ULL;
      } else {
        const uint64_t max_pct_reserve = UINT64_C(64) * 1024ULL * 1024ULL * 1024ULL;
        uint64_t pct_floor = (rep.device.fs_total_bytes / 100ULL) * (uint64_t)b.min_free_disk_pct;
        if (pct_floor > max_pct_reserve) {
          pct_floor = max_pct_reserve;
        }
        uint64_t reserve = (b.min_free_disk_bytes > pct_floor) ? b.min_free_disk_bytes : pct_floor;
        uint64_t usable =
            (rep.device.fs_avail_bytes > reserve) ? (rep.device.fs_avail_bytes - reserve) : 0ULL;
        uint64_t quota = (usable / 4ULL) * 3ULL + ((usable % 4ULL) * 3ULL) / 4ULL;
        if (quota > b.max_disk_quota_bytes) {
          quota = b.max_disk_quota_bytes;
        }
        if (rep.device.fs_total_bytes == 0U) {
          quota = b.max_disk_quota_bytes;
        }
        rep.config.disk_quota_bytes = quota;
        rep.config.daily_write_budget_bytes =
            (rep.config.health_state == MF_NVME_HEALTH_DEGRADED)
                ? (b.max_daily_write_bytes / 2ULL)
                : b.max_daily_write_bytes;
      }
      /* Refresh fixed-buffer budget from live RLIMIT_MEMLOCK (matching
       * mf_nvme_analyze_optimal_config) so stale cached JSON budgets update cleanly. */
      uint64_t ring_need = (uint64_t)rep.config.chunk_bytes * (uint64_t)rep.config.read_qd;
      const uint64_t slab_target = UINT64_C(64) * 1024ULL * 1024ULL;
      if (ring_need < slab_target) {
        ring_need = slab_target;
      }
      uint64_t mlock_budget = (rep.device.rlimit_memlock_bytes == UINT64_MAX)
                                  ? ring_need
                                  : (rep.device.rlimit_memlock_bytes / 2ULL);
      if (rep.config.io_engine == MF_NVME_ENGINE_IO_URING &&
          mlock_budget >= (uint64_t)rep.config.chunk_bytes * 2ULL) {
        uint64_t cap = (ring_need < mlock_budget) ? ring_need : mlock_budget;
        cap = (cap / (uint64_t)rep.config.chunk_bytes) * (uint64_t)rep.config.chunk_bytes;
        rep.config.use_fixed_buffers = 1U;
        rep.config.fixed_buffer_budget_bytes = (cap > UINT32_MAX) ? UINT32_MAX : (uint32_t)cap;
      } else {
        rep.config.use_fixed_buffers = 0U;
        rep.config.fixed_buffer_budget_bytes = 0U;
      }
    }
  }

  if (!cache_loaded) {
    if (opts->allow_auto_calibrate &&
        live_health != MF_NVME_HEALTH_UNAVAILABLE &&
        live_health != MF_NVME_HEALTH_READ_ONLY_ONLY) {
      if (mf_nvme_run_calibration(&popts, &rep.device, &rep.metrics) == 0) {
        rep.calibration_ran = 1U;
      }
    }
    mf_nvme_analyze_optimal_config(&rep.device,
                                   rep.metrics.valid ? &rep.metrics : NULL,
                                   live_health, live_reasons, &opts->bounds, &rep.config);
    if (opts->save_cache && rep.calibration_ran && rep.cache_path[0] != '\0') {
      (void)mf_nvme_profile_cache_save(rep.cache_path, &rep.device, &rep.metrics, &rep.config);
    }
  }

  if (opts->apply_env_overrides) {
    mf_nvme_apply_env_overrides(&rep.config);
  }

  *out_cfg = rep.config;
  if (out_report) {
    *out_report = rep;
  }
  return 0;
}

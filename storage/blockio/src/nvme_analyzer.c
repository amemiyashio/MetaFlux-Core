#define _GNU_SOURCE

#include "metaflux/storage/blockio/nvme_selfcheck.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

const char* mf_nvme_health_name(uint32_t health_state) {
  switch (health_state) {
    case MF_NVME_HEALTH_HEALTHY:        return "HEALTHY";
    case MF_NVME_HEALTH_DEGRADED:       return "DEGRADED";
    case MF_NVME_HEALTH_READ_ONLY_ONLY: return "READ_ONLY_ONLY";
    case MF_NVME_HEALTH_UNAVAILABLE:    return "UNAVAILABLE";
    default:                            return "UNKNOWN";
  }
}

const char* mf_nvme_tier_mode_name(uint32_t tier_mode) {
  switch (tier_mode) {
    case MF_NVME_TIER_DISABLED:     return "DISABLED";
    case MF_NVME_TIER_PERSIST_ONLY: return "PERSIST_ONLY";
    case MF_NVME_TIER_FULL_TIERED:  return "FULL_TIERED";
    default:                        return "UNKNOWN";
  }
}

const char* mf_nvme_dma_mode_name(uint32_t dma_mode) {
  switch (dma_mode) {
    case MF_NVME_DMA_STAGED_COPY:   return "STAGED_COPY";
    case MF_NVME_DMA_IMPORTED_HOST: return "IMPORTED_HOST";
    case MF_NVME_DMA_DIRECT_GPU:    return "DIRECT_GPU";
    default:                        return "UNKNOWN";
  }
}

static uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {
  return (v < lo) ? lo : (v > hi ? hi : v);
}

static uint64_t clamp_u64(uint64_t v, uint64_t lo, uint64_t hi) {
  return (v < lo) ? lo : (v > hi ? hi : v);
}

/* Pure, zero-I/O deterministic optimal configuration solver. */
void mf_nvme_analyze_optimal_config(const mf_nvme_device_info_v1* info,
                                    const mf_nvme_calib_metrics_v1* metrics,
                                    mf_nvme_health_state_t health,
                                    uint64_t probe_reason_flags,
                                    const mf_nvme_policy_bounds_v1* bounds_in,
                                    mf_nvme_optimal_config_v1* out_cfg) {
  if (!out_cfg) {
    return;
  }
  mf_nvme_policy_bounds_v1 b;
  if (bounds_in && bounds_in->struct_size >= sizeof(b)) {
    b = *bounds_in;
  } else {
    mf_nvme_policy_bounds_init_default(&b);
  }
  if (!b.target_p99_us) b.target_p99_us = 1200U;
  if (!b.min_chunk_bytes) b.min_chunk_bytes = 4096U;
  if (!b.max_chunk_bytes) b.max_chunk_bytes = 262144U;
  if (!b.knee_bw_ratio_pct) b.knee_bw_ratio_pct = 75U;
  if (!b.max_read_qd) b.max_read_qd = 32U;
  if (!b.max_write_qd) b.max_write_qd = 8U;
  if (!b.min_free_disk_pct) b.min_free_disk_pct = 15U;
  if (!b.min_free_disk_bytes) b.min_free_disk_bytes = UINT64_C(32) * 1024ULL * 1024ULL * 1024ULL;
  if (!b.max_disk_quota_bytes) b.max_disk_quota_bytes = UINT64_C(256) * 1024ULL * 1024ULL * 1024ULL;
  if (!b.max_daily_write_bytes) b.max_daily_write_bytes = UINT64_C(512) * 1024ULL * 1024ULL * 1024ULL;

  memset(out_cfg, 0, sizeof(*out_cfg));
  out_cfg->struct_size = (uint32_t)sizeof(*out_cfg);
  out_cfg->schema_version = MF_KVTIER_SCHEMA_VERSION;
  out_cfg->health_state = (uint32_t)health;
  out_cfg->reason_flags = probe_reason_flags;
  out_cfg->calibrated_epoch_sec = (uint64_t)time(NULL);
  mf_nvme_compute_fingerprint(info, out_cfg->fingerprint_hex);

  if (!info || health == MF_NVME_HEALTH_UNAVAILABLE) {
    out_cfg->effective_tier_mode = MF_NVME_TIER_DISABLED;
    return;
  }

  /* 1. Select I/O engine & DMA mode. */
  out_cfg->io_engine = info->io_uring_enabled ? MF_NVME_ENGINE_IO_URING : MF_NVME_ENGINE_PREAD;
  out_cfg->use_o_direct = info->o_direct_supported ? 1U : 0U;
  if (info->direct_gpu_dma_probed && info->direct_gpu_dma_ok) {
    out_cfg->dma_mode = MF_NVME_DMA_DIRECT_GPU;
    out_cfg->reason_flags |= MF_NVME_REASON_DIRECT_GPU_DMA;
  } else if (b.allow_gpu_imported_host) {
    out_cfg->dma_mode = MF_NVME_DMA_IMPORTED_HOST;
  } else {
    out_cfg->dma_mode = MF_NVME_DMA_STAGED_COPY;
  }

  /* 2. Analyze calibration curve to locate the bandwidth-vs-p99 knee point. */
  uint32_t chosen_bs = 65536U;
  uint32_t chosen_rqd = clamp_u32(16U, 1U, b.max_read_qd);
  uint32_t chosen_bw = 0U;
  uint32_t chosen_p50 = 350U;

  if (metrics && metrics->valid && metrics->point_count > 0U) {
    out_cfg->reason_flags |= MF_NVME_REASON_CALIBRATED_LIVE;

    /* Find peak random-read bandwidth within [min_chunk_bytes, max_chunk_bytes]. */
    uint32_t peak_rand_bw = 0U;
    for (uint32_t i = 0U; i < metrics->point_count; ++i) {
      const mf_nvme_calib_point_v1* p = &metrics->points[i];
      if (p->is_write || (p->flags & MF_NVME_CALIB_FLAG_SEQ) != 0U) continue;
      if (p->block_bytes < b.min_chunk_bytes || p->block_bytes > b.max_chunk_bytes) continue;
      if (p->bw_mbps > peak_rand_bw) {
        peak_rand_bw = p->bw_mbps;
      }
    }

    const uint32_t bw_floor = (peak_rand_bw * b.knee_bw_ratio_pct) / 100U;
    int found_knee = 0;

    /* Pass A: smallest block_bytes meeting BOTH bw >= knee_ratio*peak AND p99 <= target_p99_us. */
    for (uint32_t i = 0U; i < metrics->point_count; ++i) {
      const mf_nvme_calib_point_v1* p = &metrics->points[i];
      if (p->is_write || (p->flags & MF_NVME_CALIB_FLAG_SEQ) != 0U) continue;
      if (p->block_bytes < b.min_chunk_bytes || p->block_bytes > b.max_chunk_bytes) continue;
      if (p->bw_mbps < bw_floor || p->p99_us > b.target_p99_us) continue;
      if (!found_knee || p->block_bytes < chosen_bs ||
          (p->block_bytes == chosen_bs && p->bw_mbps > chosen_bw)) {
        found_knee = 1;
        chosen_bs = p->block_bytes;
        chosen_rqd = clamp_u32(p->queue_depth, 4U, b.max_read_qd);
        chosen_bw = p->bw_mbps;
        chosen_p50 = p->p50_us;
      }
    }

    /* Pass B: if no point satisfied p99 cap, choose best bw / sqrt(p99) trade-off. */
    if (!found_knee) {
      uint64_t best_score = 0ULL;
      for (uint32_t i = 0U; i < metrics->point_count; ++i) {
        const mf_nvme_calib_point_v1* p = &metrics->points[i];
        if (p->is_write || (p->flags & MF_NVME_CALIB_FLAG_SEQ) != 0U) continue;
        if (p->block_bytes < b.min_chunk_bytes || p->block_bytes > b.max_chunk_bytes) continue;
        uint32_t denom = (p->p99_us > 50U) ? p->p99_us : 50U;
        uint64_t score = ((uint64_t)p->bw_mbps * 1000ULL) / (uint64_t)denom;
        if (score > best_score) {
          best_score = score;
          chosen_bs = p->block_bytes;
          chosen_rqd = clamp_u32(p->queue_depth, 4U, b.max_read_qd);
          chosen_bw = p->bw_mbps;
          chosen_p50 = p->p50_us;
        }
      }
    }
    if (chosen_bw == 0U) {
      chosen_bw = metrics->seq_read_mbps;
    }
  } else {
    out_cfg->reason_flags |= MF_NVME_REASON_STATIC_FALLBACK;
    /* Conservative defaults without live calibration: 64 KiB on NVMe, 128 KiB otherwise. */
    chosen_bs = info->is_nvme ? 65536U : 131072U;
    chosen_rqd = info->is_nvme ? clamp_u32(16U, 1U, b.max_read_qd) : 8U;
    chosen_bw = info->is_nvme ? 2500U : 500U;
  }

  /* Cap chunk size to controller max_hw_sectors_kb when reported. */
  if (info->max_hw_sectors_kb > 0U) {
    uint32_t hw_cap = info->max_hw_sectors_kb * 1024U;
    if (chosen_bs > hw_cap && hw_cap >= 4096U) {
      chosen_bs = hw_cap;
    }
  }
  chosen_bs = clamp_u32(chosen_bs, 4096U, b.max_chunk_bytes);
  out_cfg->chunk_bytes = chosen_bs;
  out_cfg->read_qd = chosen_rqd;
  out_cfg->expected_chunk_bw_mbps = chosen_bw;
  out_cfg->expected_chunk_p50_us = chosen_p50;

  /* 3. Write queue throttling & interference protection. */
  uint32_t wqd = b.max_write_qd;
  out_cfg->write_ioprio_low = 1U;
  if (metrics && metrics->valid && metrics->rw_interference_p99_x100 >= 140U) {
    out_cfg->reason_flags |= MF_NVME_REASON_RW_INTERFERENCE;
    wqd = clamp_u32(b.max_write_qd / 2U, 2U, 4U);
  }
  if (health == MF_NVME_HEALTH_DEGRADED) {
    wqd = clamp_u32(wqd / 2U, 2U, 4U);
  }
  if (health == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    wqd = 0U;
  }
  out_cfg->write_qd = wqd;

  /* 4. Fixed-buffer budget strictly obeys RLIMIT_MEMLOCK (never trigger ENOMEM),
   *    sizing up to 64 MiB (or RLIMIT_MEMLOCK / 2) to cover GPU hot-slab DMA pools. */
  uint64_t ring_need = (uint64_t)chosen_bs * (uint64_t)chosen_rqd;
  const uint64_t slab_target = UINT64_C(64) * 1024ULL * 1024ULL;
  if (ring_need < slab_target) ring_need = slab_target;
  uint64_t mlock_budget = (info->rlimit_memlock_bytes == UINT64_MAX)
                              ? ring_need
                              : (info->rlimit_memlock_bytes / 2ULL);
  if (out_cfg->io_engine == MF_NVME_ENGINE_IO_URING && mlock_budget >= (uint64_t)chosen_bs * 2ULL) {
    uint64_t cap = (ring_need < mlock_budget) ? ring_need : mlock_budget;
    cap = (cap / chosen_bs) * chosen_bs;
    out_cfg->use_fixed_buffers = 1U;
    out_cfg->fixed_buffer_budget_bytes = (cap > UINT32_MAX) ? UINT32_MAX : (uint32_t)cap;
  } else {
    out_cfg->use_fixed_buffers = 0U;
    out_cfg->fixed_buffer_budget_bytes = 0U;
  }

  /* 5. SQPOLL & IOPOLL gating (only enable SQPOLL when measured gain >= 20%
   *    to avoid spinning kernel-thread CPU contention on desktop/APU servers). */
  out_cfg->use_sqpoll = (out_cfg->io_engine == MF_NVME_ENGINE_IO_URING &&
                         info->sqpoll_supported && metrics && metrics->valid &&
                         metrics->sqpoll_gain_pct >= 20U)
                            ? 1U
                            : 0U;
  out_cfg->use_iopoll = (out_cfg->io_engine == MF_NVME_ENGINE_IO_URING &&
                         info->io_poll_enabled && out_cfg->use_o_direct)
                            ? 1U
                            : 0U;

  /* 6. Tier mode selection from measured speed + health. */
  if (health == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    out_cfg->effective_tier_mode = MF_NVME_TIER_PERSIST_ONLY;
  } else if (chosen_bw < 300U) {
    out_cfg->reason_flags |= MF_NVME_REASON_LOW_BANDWIDTH_DISK;
    out_cfg->effective_tier_mode = MF_NVME_TIER_PERSIST_ONLY;
  } else {
    out_cfg->effective_tier_mode = MF_NVME_TIER_FULL_TIERED;
  }

  /* 7. Prefetch depth & sparse threshold from measured latency/bandwidth. */
  if (chosen_p50 <= 400U) {
    out_cfg->prefetch_chunks_ahead = 8U;
  } else if (chosen_p50 <= 900U) {
    out_cfg->prefetch_chunks_ahead = 16U;
  } else {
    out_cfg->prefetch_chunks_ahead = 24U;
  }
  out_cfg->min_sparse_ctx_tokens = (chosen_bw >= 3000U) ? 8192U : 16384U;

  /* 8. Safe RAM hot-pool & disk quota calculation. */
  uint64_t hot_default = UINT64_C(4) * 1024ULL * 1024ULL * 1024ULL;
  if (info->host_mem_avail_bytes > 0U) {
    hot_default = (info->host_mem_avail_bytes * 35ULL) / 100ULL;
    hot_default = clamp_u64(hot_default, UINT64_C(512) * 1024ULL * 1024ULL,
                            UINT64_C(8) * 1024ULL * 1024ULL * 1024ULL);
  }
  if (b.max_hot_pool_bytes > 0U && hot_default > b.max_hot_pool_bytes) {
    hot_default = b.max_hot_pool_bytes;
  }
  out_cfg->hot_pool_bytes = (hot_default / chosen_bs) * chosen_bs;

  if (health == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    out_cfg->disk_quota_bytes = 0ULL;
    out_cfg->daily_write_budget_bytes = 0ULL;
  } else {
    const uint64_t max_pct_reserve = UINT64_C(64) * 1024ULL * 1024ULL * 1024ULL;
    uint64_t pct_floor = (info->fs_total_bytes / 100ULL) * (uint64_t)b.min_free_disk_pct;
    if (pct_floor > max_pct_reserve) {
      pct_floor = max_pct_reserve;
    }
    uint64_t reserve = (b.min_free_disk_bytes > pct_floor) ? b.min_free_disk_bytes : pct_floor;
    uint64_t usable = (info->fs_avail_bytes > reserve) ? (info->fs_avail_bytes - reserve) : 0ULL;
    /* Cap at 75% of remaining usable headroom and max_disk_quota_bytes. */
    uint64_t quota = (usable / 4ULL) * 3ULL + ((usable % 4ULL) * 3ULL) / 4ULL;
    if (quota > b.max_disk_quota_bytes) {
      quota = b.max_disk_quota_bytes;
    }
    if (info->fs_total_bytes == 0U) {
      quota = b.max_disk_quota_bytes;
    }
    out_cfg->disk_quota_bytes = quota;
    out_cfg->daily_write_budget_bytes =
        (health == MF_NVME_HEALTH_DEGRADED) ? (b.max_daily_write_bytes / 2ULL) : b.max_daily_write_bytes;
  }
}

void mf_nvme_apply_env_overrides(mf_nvme_optimal_config_v1* cfg) {
  if (!cfg) {
    return;
  }
  const char* v = NULL;
  if ((v = getenv("METAFLUX_NVME_ENABLE")) != NULL) {
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0) {
      cfg->effective_tier_mode = MF_NVME_TIER_DISABLED;
    } else if (strcmp(v, "persist") == 0) {
      if (cfg->effective_tier_mode != MF_NVME_TIER_DISABLED) {
        cfg->effective_tier_mode = MF_NVME_TIER_PERSIST_ONLY;
      }
    }
  }
  if ((v = getenv("METAFLUX_NVME_CHUNK_BYTES")) != NULL && v[0] != '\0') {
    unsigned long x = strtoul(v, NULL, 10);
    if (x >= 4096UL && x <= 1048576UL && (x & 4095UL) == 0UL) {
      cfg->chunk_bytes = (uint32_t)x;
    }
  }
  if ((v = getenv("METAFLUX_NVME_READ_QD")) != NULL && v[0] != '\0') {
    unsigned long x = strtoul(v, NULL, 10);
    if (x >= 1UL && x <= 256UL) cfg->read_qd = (uint32_t)x;
  }
  if ((v = getenv("METAFLUX_NVME_WRITE_QD")) != NULL && v[0] != '\0') {
    unsigned long x = strtoul(v, NULL, 10);
    if (x <= 128UL) cfg->write_qd = (uint32_t)x;
  }
  if ((v = getenv("METAFLUX_NVME_HOT_POOL_MB")) != NULL && v[0] != '\0') {
    unsigned long long mb = strtoull(v, NULL, 10);
    if (mb >= 64ULL) cfg->hot_pool_bytes = mb * 1024ULL * 1024ULL;
  }
  if ((v = getenv("METAFLUX_NVME_QUOTA_GB")) != NULL && v[0] != '\0') {
    unsigned long long gb = strtoull(v, NULL, 10);
    cfg->disk_quota_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
  }
  if ((v = getenv("METAFLUX_NVME_DAILY_TBW_GB")) != NULL && v[0] != '\0') {
    unsigned long long gb = strtoull(v, NULL, 10);
    cfg->daily_write_budget_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
  }
  if ((v = getenv("METAFLUX_NVME_SQPOLL")) != NULL && v[0] != '\0') {
    cfg->use_sqpoll = (strcmp(v, "1") == 0) ? 1U : 0U;
  }
}

void mf_nvme_format_summary(const mf_nvme_selfcheck_report_v1* report, char* out_buf, size_t cap) {
  if (!report || !out_buf || cap == 0U) {
    return;
  }
  const mf_nvme_device_info_v1* d = &report->device;
  const mf_nvme_optimal_config_v1* c = &report->config;
  const mf_nvme_calib_metrics_v1* m = &report->metrics;
  const char* src = report->from_cache ? "cache-hit"
                                       : (report->calibration_ran ? "calibrated" : "static");
  snprintf(
      out_buf, cap,
      "NVMe[%s | %s | %s | %s]: mode=%s engine=%s dma=%s chunk=%uKiB rQD=%u wQD=%u "
      "fixed=%uKiB sqpoll=%u hot_pool=%.1fGiB quota=%.1fGiB (seqR=%uMB/s chunkBW=%uMB/s p50=%uus)",
      d->model[0] ? d->model : (d->block_name[0] ? d->block_name : "unknown"),
      d->pci_bdf[0] ? d->pci_bdf : "fs",
      mf_nvme_health_name(c->health_state),
      src,
      mf_nvme_tier_mode_name(c->effective_tier_mode),
      c->io_engine == MF_NVME_ENGINE_IO_URING ? "io_uring" : "pread",
      mf_nvme_dma_mode_name(c->dma_mode),
      c->chunk_bytes / 1024U,
      c->read_qd,
      c->write_qd,
      c->fixed_buffer_budget_bytes / 1024U,
      c->use_sqpoll,
      (double)c->hot_pool_bytes / (1024.0 * 1024.0 * 1024.0),
      (double)c->disk_quota_bytes / (1024.0 * 1024.0 * 1024.0),
      m->seq_read_mbps,
      c->expected_chunk_bw_mbps,
      c->expected_chunk_p50_us);
}

size_t mf_nvme_format_report_json(const mf_nvme_selfcheck_report_v1* report, char* out_buf, size_t cap) {
  if (!report || !out_buf || cap == 0U) {
    return 0U;
  }
  const mf_nvme_device_info_v1* d = &report->device;
  const mf_nvme_calib_metrics_v1* m = &report->metrics;
  const mf_nvme_optimal_config_v1* c = &report->config;

  int n = snprintf(
      out_buf, cap,
      "{\n"
      "  \"schema_version\": %u,\n"
      "  \"from_cache\": %u,\n"
      "  \"calibration_ran\": %u,\n"
      "  \"target_dir\": \"%s\",\n"
      "  \"cache_path\": \"%s\",\n"
      "  \"device\": {\n"
      "    \"model\": \"%s\",\n"
      "    \"firmware\": \"%s\",\n"
      "    \"block_name\": \"%s\",\n"
      "    \"pci_bdf\": \"%s\",\n"
      "    \"fs_type\": \"%s\",\n"
      "    \"pcie_gtps_x10\": %u,\n"
      "    \"pcie_lanes\": %u,\n"
      "    \"logical_block_bytes\": %u,\n"
      "    \"is_nvme\": %u,\n"
      "    \"is_rotational\": %u,\n"
      "    \"is_root_or_shared_os\": %u,\n"
      "    \"controller_live\": %u,\n"
      "    \"temp_millicelsius\": %d,\n"
      "    \"io_uring_enabled\": %u,\n"
      "    \"o_direct_supported\": %u,\n"
      "    \"direct_gpu_dma_ok\": %u,\n"
      "    \"rlimit_memlock_bytes\": %llu,\n"
      "    \"fs_avail_bytes\": %llu,\n"
      "    \"host_mem_avail_bytes\": %llu\n"
      "  },\n"
      "  \"metrics\": {\n"
      "    \"valid\": %u,\n"
      "    \"seq_read_mbps\": %u,\n"
      "    \"seq_write_mbps\": %u,\n"
      "    \"rw_interference_p99_x100\": %u,\n"
      "    \"fixed_buf_gain_pct\": %u,\n"
      "    \"sqpoll_gain_pct\": %u,\n"
      "    \"calib_bytes_written\": %u,\n"
      "    \"calib_duration_ms\": %u,\n"
      "    \"point_count\": %u\n"
      "  },\n"
      "  \"optimal_config\": {\n"
      "    \"health_state\": \"%s\",\n"
      "    \"effective_tier_mode\": \"%s\",\n"
      "    \"io_engine\": \"%s\",\n"
      "    \"dma_mode\": \"%s\",\n"
      "    \"chunk_bytes\": %u,\n"
      "    \"read_qd\": %u,\n"
      "    \"write_qd\": %u,\n"
      "    \"write_ioprio_low\": %u,\n"
      "    \"use_o_direct\": %u,\n"
      "    \"use_fixed_buffers\": %u,\n"
      "    \"fixed_buffer_budget_bytes\": %u,\n"
      "    \"use_sqpoll\": %u,\n"
      "    \"use_iopoll\": %u,\n"
      "    \"prefetch_chunks_ahead\": %u,\n"
      "    \"min_sparse_ctx_tokens\": %u,\n"
      "    \"expected_chunk_bw_mbps\": %u,\n"
      "    \"expected_chunk_p50_us\": %u,\n"
      "    \"hot_pool_bytes\": %llu,\n"
      "    \"disk_quota_bytes\": %llu,\n"
      "    \"daily_write_budget_bytes\": %llu,\n"
      "    \"reason_flags\": %llu,\n"
      "    \"fingerprint_hex\": \"%s\"\n"
      "  }\n"
      "}\n",
      report->schema_version, report->from_cache, report->calibration_ran,
      report->target_dir, report->cache_path,
      d->model, d->firmware, d->block_name, d->pci_bdf, d->fs_type,
      d->pcie_gen_gtps_x10, d->pcie_lanes, d->logical_block_bytes,
      d->is_nvme, d->is_rotational, d->is_root_or_shared_os, d->controller_live,
      d->temp_millicelsius, d->io_uring_enabled, d->o_direct_supported, d->direct_gpu_dma_ok,
      (unsigned long long)d->rlimit_memlock_bytes,
      (unsigned long long)d->fs_avail_bytes, (unsigned long long)d->host_mem_avail_bytes,
      m->valid, m->seq_read_mbps, m->seq_write_mbps, m->rw_interference_p99_x100,
      m->fixed_buf_gain_pct, m->sqpoll_gain_pct, m->calib_bytes_written,
      m->calib_duration_ms, m->point_count,
      mf_nvme_health_name(c->health_state), mf_nvme_tier_mode_name(c->effective_tier_mode),
      c->io_engine == MF_NVME_ENGINE_IO_URING ? "io_uring" : "pread",
      mf_nvme_dma_mode_name(c->dma_mode),
      c->chunk_bytes, c->read_qd, c->write_qd, c->write_ioprio_low,
      c->use_o_direct, c->use_fixed_buffers, c->fixed_buffer_budget_bytes,
      c->use_sqpoll, c->use_iopoll, c->prefetch_chunks_ahead, c->min_sparse_ctx_tokens,
      c->expected_chunk_bw_mbps, c->expected_chunk_p50_us,
      (unsigned long long)c->hot_pool_bytes, (unsigned long long)c->disk_quota_bytes,
      (unsigned long long)c->daily_write_budget_bytes, (unsigned long long)c->reason_flags,
      c->fingerprint_hex);
  if (n < 0) return 0U;
  return ((size_t)n >= cap) ? (cap - 1U) : (size_t)n;
}

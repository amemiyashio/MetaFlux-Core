#ifndef METAFLUX_TRANSPORTS_NVME_SELFCHECK_H
#define METAFLUX_TRANSPORTS_NVME_SELFCHECK_H

/*
 * MetaFlux Transport Layer — NVMe State Self-Check, Bounded Live Calibration,
 * Pure-C17 Optimal Configuration Analyzer, and Fingerprinted Profile Cache.
 *
 * Pure C17 so adapters/ggml, transports/kvstore, services/metaflux-kvd, and
 * metaflux-nvme-ctl share one authoritative auto-configuration pipeline.
 */

#include "metaflux/contracts/storage/storage.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional callback allowing a GPU backend (e.g. Vulkan-Uni / KFD) to supply a
 * 4 KiB-aligned GPU-visible test buffer for live S1 O_DIRECT zero-copy probing.
 * Must return 0 on success (with *out_buf and *out_bytes >= 65536); cleanup_fn
 * releases *out_buf after the single-chunk probe completes. */
typedef int (*mf_nvme_gpu_buf_alloc_fn)(void* user_ctx, size_t bytes, void** out_buf);
typedef void (*mf_nvme_gpu_buf_free_fn)(void* user_ctx, void* buf, size_t bytes);

typedef struct mf_nvme_probe_opts_t {
  const char* target_dir;          /* Storage directory to inspect/calibrate */
  const char* sysfs_root;          /* NULL => "/sys" (injectable for tests) */
  const char* proc_root;           /* NULL => "/proc" (injectable for tests) */
  const char* override_block_name; /* NULL => auto from stat(target_dir) */
  uint32_t    calib_file_mb;       /* 0 => default 64 MiB (hard capped at 128 MiB) */
  uint32_t    quick_mode;          /* 1 => shorter per-point sweep (~0.5-1.0s) */
  mf_nvme_gpu_buf_alloc_fn gpu_buf_alloc;
  mf_nvme_gpu_buf_free_fn  gpu_buf_free;
  void*                    gpu_buf_ctx;
} mf_nvme_probe_opts_t;

typedef struct mf_nvme_resolve_opts_t {
  mf_nvme_probe_opts_t    probe;
  mf_nvme_policy_bounds_v1 bounds;
  const char*             cache_dir;            /* NULL => $XDG_CACHE_HOME/metaflux or target_dir */
  uint64_t                cache_ttl_sec;        /* 0 => default 30 days */
  uint32_t                allow_auto_calibrate; /* 1 => calibrate on cache miss */
  uint32_t                force_recalibrate;    /* 1 => ignore cache and recalibrate */
  uint32_t                save_cache;           /* 1 => atomically persist calibrated profile */
  uint32_t                apply_env_overrides;  /* 1 => apply METAFLUX_NVME_* env overrides */
} mf_nvme_resolve_opts_t;

/* Initialize safe default policy bounds (100 GiB quota, 32 GiB / 15% free floor, etc.). */
void mf_nvme_policy_bounds_init_default(mf_nvme_policy_bounds_v1* out_bounds);

/* Compute deterministic 64-hex SHA-256 hardware + OS environment fingerprint. */
void mf_nvme_compute_fingerprint(const mf_nvme_device_info_v1* info, char out_hex[65]);

/* Step 1: Zero-write status, topology, OS capability, and health probe (< 5 ms). */
int mf_nvme_probe_status(const mf_nvme_probe_opts_t* opts,
                         const mf_nvme_policy_bounds_v1* bounds,
                         mf_nvme_device_info_v1* out_info,
                         mf_nvme_health_state_t* out_health,
                         uint64_t* out_reason_flags);

/* Step 2: Bounded live calibration micro-benchmark (<= 128 MiB temp write, auto-unlinked). */
int mf_nvme_run_calibration(const mf_nvme_probe_opts_t* opts,
                            mf_nvme_device_info_v1* inout_info,
                            mf_nvme_calib_metrics_v1* out_metrics);

/* Step 3: Pure-C17 deterministic optimal-config solver (zero I/O; fully hermetic testable). */
void mf_nvme_analyze_optimal_config(const mf_nvme_device_info_v1* info,
                                    const mf_nvme_calib_metrics_v1* metrics,
                                    mf_nvme_health_state_t health,
                                    uint64_t probe_reason_flags,
                                    const mf_nvme_policy_bounds_v1* bounds,
                                    mf_nvme_optimal_config_v1* out_cfg);

/* Fingerprint-keyed profile cache load/save (atomic temp+fsync+rename). */
int mf_nvme_profile_cache_path(const char* cache_dir, const char* target_dir,
                               const char* fingerprint_hex, char* out_path, size_t cap);
int mf_nvme_profile_cache_load(const char* path, const char* expected_fingerprint,
                               uint64_t max_age_sec, mf_nvme_calib_metrics_v1* out_metrics,
                               mf_nvme_optimal_config_v1* out_cfg);
int mf_nvme_profile_cache_save(const char* path, const mf_nvme_device_info_v1* info,
                               const mf_nvme_calib_metrics_v1* metrics,
                               const mf_nvme_optimal_config_v1* cfg);

/* Apply METAFLUX_NVME_* environment variable overrides onto a resolved optimal config. */
void mf_nvme_apply_env_overrides(mf_nvme_optimal_config_v1* inout_cfg);

/* Step 4: One-call runtime entry: Probe -> Fingerprint -> Cache/Calibrate -> Analyze -> Env -> Ready. */
int mf_nvme_resolve_runtime_config(const mf_nvme_resolve_opts_t* opts,
                                   mf_nvme_optimal_config_v1* out_cfg,
                                   mf_nvme_selfcheck_report_v1* out_report);

/* Format a concise one-line diagnostic summary or full JSON report. */
void   mf_nvme_format_summary(const mf_nvme_selfcheck_report_v1* report, char* out_buf, size_t cap);
size_t mf_nvme_format_report_json(const mf_nvme_selfcheck_report_v1* report, char* out_buf, size_t cap);

const char* mf_nvme_health_name(uint32_t health_state);
const char* mf_nvme_tier_mode_name(uint32_t tier_mode);
const char* mf_nvme_dma_mode_name(uint32_t dma_mode);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_TRANSPORTS_NVME_SELFCHECK_H */

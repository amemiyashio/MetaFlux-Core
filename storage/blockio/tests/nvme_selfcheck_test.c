#define _GNU_SOURCE

#include "metaflux/storage/blockio/nvme_selfcheck.h"
#include "metaflux/os/async_io.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static mf_nvme_device_info_v1 make_sn7100_info(void) {
  mf_nvme_device_info_v1 d;
  memset(&d, 0, sizeof(d));
  d.struct_size = (uint32_t)sizeof(d);
  d.schema_version = MF_KVTIER_SCHEMA_VERSION;
  snprintf(d.model, sizeof(d.model), "WD_BLACK SN7100 1TB");
  snprintf(d.firmware, sizeof(d.firmware), "7615M0WD");
  snprintf(d.serial, sizeof(d.serial), "WD-TEST-001");
  snprintf(d.pci_bdf, sizeof(d.pci_bdf), "0000:02:00.0");
  snprintf(d.fs_type, sizeof(d.fs_type), "xfs");
  snprintf(d.kernel_release, sizeof(d.kernel_release), "7.3.0-cachyos");
  snprintf(d.block_name, sizeof(d.block_name), "nvme0n1");
  d.pci_vendor_id = 0x15b7U;
  d.pci_device_id = 0x5045U;
  d.pcie_gen_gtps_x10 = 160U;
  d.pcie_lanes = 4U;
  d.logical_block_bytes = 512U;
  d.physical_block_bytes = 512U;
  d.max_hw_sectors_kb = 128U;
  d.queue_count = 17U;
  d.sqsize = 1023U;
  d.is_nvme = 1U;
  d.is_rotational = 0U;
  d.is_root_or_shared_os = 1U;
  d.controller_live = 1U;
  d.temp_millicelsius = 45000;
  d.io_uring_enabled = 1U;
  d.sqpoll_supported = 1U;
  d.o_direct_supported = 1U;
  d.rlimit_memlock_bytes = UINT64_C(8) * 1024ULL * 1024ULL; /* 8 MiB host limit */
  d.fs_total_bytes = UINT64_C(931) * 1024ULL * 1024ULL * 1024ULL;
  d.fs_avail_bytes = UINT64_C(299) * 1024ULL * 1024ULL * 1024ULL;
  d.host_mem_total_bytes = UINT64_C(32) * 1024ULL * 1024ULL * 1024ULL;
  d.host_mem_avail_bytes = UINT64_C(15) * 1024ULL * 1024ULL * 1024ULL;
  return d;
}

static void test_analyzer_sn7100_profile(void) {
  mf_nvme_device_info_v1 info = make_sn7100_info();
  mf_nvme_calib_metrics_v1 m;
  memset(&m, 0, sizeof(m));
  m.struct_size = (uint32_t)sizeof(m);
  m.schema_version = MF_KVTIER_SCHEMA_VERSION;
  m.valid = 1U;
  m.seq_read_mbps = 7027U;
  m.seq_write_mbps = 6348U;
  m.rw_interference_p99_x100 = 156U; /* Write tail >1.5x read tail -> throttle write_qd */
  m.sqpoll_gain_pct = 1U;
  const mf_nvme_calib_point_v1 pts[] = {
      {4096U,   32U, 0U, 0U, 830U,  202648U, 138U,  224U},
      {16384U,  32U, 0U, 0U, 1777U, 108445U, 268U,  500U},
      {65536U,  32U, 0U, 0U, 5279U, 80544U,  344U,  1002U},
      {131072U, 16U, 0U, 0U, 5514U, 42071U,  350U,  842U},
      {262144U, 32U, 0U, 0U, 5603U, 21373U,  1494U, 2261U},
  };
  m.point_count = (uint32_t)(sizeof(pts) / sizeof(pts[0]));
  memcpy(m.points, pts, sizeof(pts));

  mf_nvme_policy_bounds_v1 bounds;
  mf_nvme_policy_bounds_init_default(&bounds);
  mf_nvme_optimal_config_v1 cfg;
  mf_nvme_analyze_optimal_config(&info, &m, MF_NVME_HEALTH_HEALTHY,
                                 MF_NVME_REASON_ROOT_SHARED_OS_DISK, &bounds, &cfg);

  /* Must pick 64 KiB knee (5279 MB/s >= 75% of 5603 AND p99=1002 <= 1200), NEVER 4 KiB! */
  assert(cfg.effective_tier_mode == MF_NVME_TIER_FULL_TIERED);
  assert(cfg.chunk_bytes == 65536U);
  assert(cfg.read_qd == 32U);
  assert(cfg.write_qd <= 4U);
  assert(cfg.write_ioprio_low == 1U);
  assert(cfg.use_fixed_buffers == 1U);
  assert(cfg.fixed_buffer_budget_bytes <= 4U * 1024U * 1024U); /* <= 8 MiB / 2 */
  assert(cfg.use_sqpoll == 0U);
  assert(cfg.dma_mode == MF_NVME_DMA_IMPORTED_HOST);
  assert(bounds.min_free_disk_pct == 15U);
  assert(bounds.min_free_disk_bytes == UINT64_C(32) * 1024ULL * 1024ULL * 1024ULL);
  assert(bounds.max_disk_quota_bytes == UINT64_C(256) * 1024ULL * 1024ULL * 1024ULL);
  assert(cfg.disk_quota_bytes <= bounds.max_disk_quota_bytes);
  assert(cfg.hot_pool_bytes >= 512ULL * 1024ULL * 1024ULL);
  assert(cfg.hot_pool_bytes <= 8ULL * 1024ULL * 1024ULL * 1024ULL);
  assert((cfg.reason_flags & MF_NVME_REASON_RW_INTERFERENCE) != 0ULL);
}

static void test_analyzer_enterprise_4k_and_fault_modes(void) {
  mf_nvme_policy_bounds_v1 bounds;
  mf_nvme_policy_bounds_init_default(&bounds);

  /* Enterprise U.2 drive hitting 4.5 GB/s already at 4 KiB -> analyzer picks 4 KiB! */
  mf_nvme_device_info_v1 ent = make_sn7100_info();
  ent.rlimit_memlock_bytes = UINT64_MAX;
  ent.direct_gpu_dma_probed = 1U;
  ent.direct_gpu_dma_ok = 1U;
  mf_nvme_calib_metrics_v1 em;
  memset(&em, 0, sizeof(em));
  em.valid = 1U;
  em.seq_read_mbps = 6500U;
  em.sqpoll_gain_pct = 22U;
  em.point_count = 2U;
  em.points[0] = (mf_nvme_calib_point_v1){4096U, 32U, 0U, 0U, 4500U, 1100000U, 80U, 150U};
  em.points[1] = (mf_nvme_calib_point_v1){65536U, 32U, 0U, 0U, 5500U, 85000U, 210U, 400U};
  mf_nvme_optimal_config_v1 ecfg;
  mf_nvme_analyze_optimal_config(&ent, &em, MF_NVME_HEALTH_HEALTHY, 0ULL, &bounds, &ecfg);
  assert(ecfg.chunk_bytes == 4096U);
  assert(ecfg.use_sqpoll == 1U);
  assert(ecfg.dma_mode == MF_NVME_DMA_DIRECT_GPU);

  /* Rotational HDD -> UNAVAILABLE -> DISABLED bypass */
  mf_nvme_device_info_v1 hdd = make_sn7100_info();
  hdd.is_rotational = 1U;
  mf_nvme_optimal_config_v1 hcfg;
  mf_nvme_analyze_optimal_config(&hdd, NULL, MF_NVME_HEALTH_UNAVAILABLE,
                                 MF_NVME_REASON_ROTATIONAL_DISK, &bounds, &hcfg);
  assert(hcfg.effective_tier_mode == MF_NVME_TIER_DISABLED);

  /* Read-only health -> write_qd == 0, quota == 0, PERSIST_ONLY */
  mf_nvme_optimal_config_v1 rcfg;
  mf_nvme_analyze_optimal_config(&ent, &em, MF_NVME_HEALTH_READ_ONLY_ONLY,
                                 MF_NVME_REASON_LOW_DISK_SPACE, &bounds, &rcfg);
  assert(rcfg.effective_tier_mode == MF_NVME_TIER_PERSIST_ONLY);
  assert(rcfg.write_qd == 0U);
  assert(rcfg.disk_quota_bytes == 0ULL);

  /* Fingerprint changes on firmware or memlock mutation */
  char fp1[65], fp2[65];
  mf_nvme_compute_fingerprint(&ent, fp1);
  snprintf(ent.firmware, sizeof(ent.firmware), "7619M0WD");
  mf_nvme_compute_fingerprint(&ent, fp2);
  assert(strcmp(fp1, fp2) != 0);
}

static int mock_gpu_alloc(void* ctx, size_t bytes, void** out_buf) {
  (void)ctx;
  *out_buf = mf_os_aligned_alloc(4096U, bytes);
  return (*out_buf != NULL) ? 0 : -12;
}

static void mock_gpu_free(void* ctx, void* buf, size_t bytes) {
  (void)ctx;
  (void)bytes;
  mf_os_aligned_free(buf);
}

static void test_live_selfcheck_and_cache_reuse(void) {
  char tmpl[] = "mf_nvme_sc_XXXXXX";
  char* dir = mkdtemp(tmpl);
  assert(dir != NULL);

  mf_nvme_resolve_opts_t opts;
  memset(&opts, 0, sizeof(opts));
  mf_nvme_policy_bounds_init_default(&opts.bounds);
  opts.probe.target_dir = dir;
  opts.probe.quick_mode = 1U;
  opts.probe.calib_file_mb = 16U;
  opts.probe.gpu_buf_alloc = mock_gpu_alloc;
  opts.probe.gpu_buf_free = mock_gpu_free;
  opts.cache_dir = dir;
  opts.allow_auto_calibrate = 1U;
  opts.force_recalibrate = 0U;
  opts.save_cache = 1U;
  opts.apply_env_overrides = 0U;

  mf_nvme_optimal_config_v1 cfg1, cfg2;
  mf_nvme_selfcheck_report_v1 rep1, rep2;

  /* Pass 1: cold miss -> runs bounded calibration <= 128 MiB -> saves profile cache */
  assert(mf_nvme_resolve_runtime_config(&opts, &cfg1, &rep1) == 0);
  assert(rep1.calibration_ran == 1U);
  assert(rep1.from_cache == 0U);
  assert(rep1.metrics.valid == 1U);
  assert(rep1.metrics.calib_bytes_written <= 128U * 1024U * 1024U);
  assert(rep1.device.direct_gpu_dma_probed == 1U);
  assert(rep1.device.direct_gpu_dma_ok == 1U);
  assert(cfg1.chunk_bytes >= 4096U && cfg1.chunk_bytes <= 262144U);
  assert(cfg1.effective_tier_mode != MF_NVME_TIER_DISABLED);

  char summary[512];
  mf_nvme_format_summary(&rep1, summary, sizeof(summary));
  assert(strstr(summary, "NVMe[") != NULL);

  /* Pass 2: verify saved profile file loads cleanly with matching fingerprint. */
  mf_nvme_calib_metrics_v1 loaded_m;
  assert(mf_nvme_profile_cache_load(rep1.cache_path, cfg1.fingerprint_hex, 3600ULL,
                                    &loaded_m, &cfg2) == 0);
  assert(cfg2.chunk_bytes == cfg1.chunk_bytes);
  assert(cfg2.read_qd == cfg1.read_qd);
  assert((cfg2.reason_flags & MF_NVME_REASON_CACHE_HIT) != 0ULL);

  /* Pass 3: repeat runtime resolution MUST hit the fingerprinted cache immediately
   * without re-running calibration, preserving the probed dma_mode. */
  assert(mf_nvme_resolve_runtime_config(&opts, &cfg2, &rep2) == 0);
  assert(rep2.from_cache == 1U);
  assert(rep2.calibration_ran == 0U);
  assert(cfg2.chunk_bytes == cfg1.chunk_bytes);
  assert(cfg2.dma_mode == cfg1.dma_mode);

  /* Pass 4: stale cached fixed_buffer_budget_bytes (e.g. legacy 2048 KiB JSON with matching
   * fingerprint) MUST refresh from live RLIMIT_MEMLOCK without forcing recalibration. */
  mf_nvme_optimal_config_v1 stale_cfg = cfg1;
  stale_cfg.use_fixed_buffers = 0U;
  stale_cfg.fixed_buffer_budget_bytes =
      (cfg1.fixed_buffer_budget_bytes > cfg1.chunk_bytes * 2U)
          ? (cfg1.chunk_bytes * 2U)
          : 0U;
  assert(mf_nvme_profile_cache_save(rep1.cache_path, &rep1.device, &rep1.metrics,
                                    &stale_cfg) == 0);
  mf_nvme_optimal_config_v1 cfg3;
  mf_nvme_selfcheck_report_v1 rep3;
  assert(mf_nvme_resolve_runtime_config(&opts, &cfg3, &rep3) == 0);
  assert(rep3.from_cache == 1U);
  assert(rep3.calibration_ran == 0U);
  assert(cfg3.use_fixed_buffers == cfg1.use_fixed_buffers);
  assert(cfg3.fixed_buffer_budget_bytes == cfg1.fixed_buffer_budget_bytes);

  char rm_cmd[512];
  snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", dir);
  assert(system(rm_cmd) == 0);
}

int main(void) {
  test_analyzer_sn7100_profile();
  test_analyzer_enterprise_4k_and_fault_modes();
  test_live_selfcheck_and_cache_reuse();
  printf("[PASS] metaflux.transport.nvme-selfcheck.unit\n");
  return 0;
}

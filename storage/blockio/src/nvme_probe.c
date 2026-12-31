#define _GNU_SOURCE

#include "metaflux/storage/blockio/nvme_selfcheck.h"
#include "metaflux/os/async_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---------------- Compact Pure-C17 SHA-256 for Hardware Fingerprints ---------------- */

typedef struct {
  uint32_t h[8];
  uint64_t bits;
  uint8_t  buf[64];
  size_t   len;
} mf_sha256_ctx_t;

static const uint32_t kSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U};

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

static void sha256_block(mf_sha256_ctx_t* c, const uint8_t b[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = ((uint32_t)b[i * 4] << 24U) | ((uint32_t)b[i * 4 + 1] << 16U) |
           ((uint32_t)b[i * 4 + 2] << 8U) | (uint32_t)b[i * 4 + 3];
  }
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr32(w[i - 15], 7U) ^ rotr32(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
    uint32_t s1 = rotr32(w[i - 2], 17U) ^ rotr32(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = c->h[0], b0 = c->h[1], c0 = c->h[2], d = c->h[3];
  uint32_t e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t s1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
    uint32_t s0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
    uint32_t maj = (a & b0) ^ (a & c0) ^ (b0 & c0);
    uint32_t t2 = s0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c0; c0 = b0; b0 = a; a = t1 + t2;
  }
  c->h[0] += a; c->h[1] += b0; c->h[2] += c0; c->h[3] += d;
  c->h[4] += e; c->h[5] += f;  c->h[6] += g;  c->h[7] += h;
}

static void sha256_init(mf_sha256_ctx_t* c) {
  c->h[0] = 0x6a09e667U; c->h[1] = 0xbb67ae85U; c->h[2] = 0x3c6ef372U; c->h[3] = 0xa54ff53aU;
  c->h[4] = 0x510e527fU; c->h[5] = 0x9b05688cU; c->h[6] = 0x1f83d9abU; c->h[7] = 0x5be0cd19U;
  c->bits = 0ULL;
  c->len = 0U;
}

static void sha256_update(mf_sha256_ctx_t* c, const void* data, size_t n) {
  const uint8_t* p = (const uint8_t*)data;
  c->bits += (uint64_t)n * 8ULL;
  while (n > 0U) {
    size_t take = 64U - c->len;
    if (take > n) take = n;
    memcpy(c->buf + c->len, p, take);
    c->len += take;
    p += take;
    n -= take;
    if (c->len == 64U) {
      sha256_block(c, c->buf);
      c->len = 0U;
    }
  }
}

static void sha256_final_hex(mf_sha256_ctx_t* c, char out_hex[65]) {
  static const char kHex[] = "0123456789abcdef";
  c->buf[c->len++] = 0x80U;
  if (c->len > 56U) {
    memset(c->buf + c->len, 0, 64U - c->len);
    sha256_block(c, c->buf);
    c->len = 0U;
  }
  memset(c->buf + c->len, 0, 56U - c->len);
  for (int i = 0; i < 8; ++i) {
    c->buf[56 + i] = (uint8_t)((c->bits >> (56 - i * 8)) & 0xFFU);
  }
  sha256_block(c, c->buf);
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 4; ++j) {
      uint8_t byte = (uint8_t)((c->h[i] >> (24 - j * 8)) & 0xFFU);
      out_hex[i * 8 + j * 2] = kHex[byte >> 4U];
      out_hex[i * 8 + j * 2 + 1] = kHex[byte & 0x0FU];
    }
  }
  out_hex[64] = '\0';
}

/* ---------------- Policy Bounds & Hardware Fingerprint ---------------- */

void mf_nvme_policy_bounds_init_default(mf_nvme_policy_bounds_v1* out_bounds) {
  if (!out_bounds) {
    return;
  }
  memset(out_bounds, 0, sizeof(*out_bounds));
  out_bounds->struct_size = (uint32_t)sizeof(*out_bounds);
  out_bounds->target_p99_us = 1200U;
  out_bounds->min_chunk_bytes = 4096U;
  out_bounds->max_chunk_bytes = 262144U;
  out_bounds->knee_bw_ratio_pct = 75U;
  out_bounds->max_read_qd = 32U;
  out_bounds->max_write_qd = 8U;
  out_bounds->min_free_disk_pct = 15U;
  out_bounds->min_free_disk_bytes = UINT64_C(32) * 1024ULL * 1024ULL * 1024ULL;
  out_bounds->max_disk_quota_bytes = UINT64_C(256) * 1024ULL * 1024ULL * 1024ULL;
  out_bounds->max_hot_pool_bytes = 0ULL; /* auto: 35% of MemAvailable, capped at 8 GiB */
  out_bounds->max_daily_write_bytes = UINT64_C(512) * 1024ULL * 1024ULL * 1024ULL;
  out_bounds->thermal_warn_millic = 75000U;
  out_bounds->thermal_crit_millic = 85000U;
  out_bounds->allow_gpu_imported_host = 1U;
}

void mf_nvme_compute_fingerprint(const mf_nvme_device_info_v1* info, char out_hex[65]) {
  char canonical[512];
  if (!info) {
    memset(out_hex, '0', 64U);
    out_hex[64] = '\0';
    return;
  }
  int n = snprintf(
      canonical, sizeof(canonical),
      "v1|m=%s|fw=%s|sn=%s|blk=%s|vid=%04x|did=%04x|gtps=%u|x%u|lbs=%u|q=%u|poll=%u|"
      "fs=%s|kern=%s|uring=%u|sqp=%u|od=%u|mlock=%llu",
      info->model, info->firmware, info->serial, info->block_name, info->pci_vendor_id,
      info->pci_device_id, info->pcie_gen_gtps_x10, info->pcie_lanes, info->logical_block_bytes,
      info->queue_count, info->io_poll_enabled, info->fs_type, info->kernel_release,
      info->io_uring_enabled, info->sqpoll_supported, info->o_direct_supported,
      (unsigned long long)info->rlimit_memlock_bytes);
  if (n < 0) n = 0;
  if ((size_t)n >= sizeof(canonical)) n = (int)(sizeof(canonical) - 1U);

  mf_sha256_ctx_t ctx;
  sha256_init(&ctx);
  sha256_update(&ctx, canonical, (size_t)n);
  sha256_final_hex(&ctx, out_hex);
}

static uint32_t probe_o_direct_support(const char* dir_path) {
  if (!dir_path || dir_path[0] == '\0') {
    return 0U;
  }
  struct stat st;
  if (stat(dir_path, &st) != 0 || !S_ISDIR(st.st_mode)) {
    return 0U;
  }
  char probe_path[640];
  snprintf(probe_path, sizeof(probe_path), "%s/.mf_odirect_probe_%ld", dir_path, (long)getpid());
  int fd = -1, used_direct = 0;
  int rc = mf_os_open_direct(probe_path, 1, &fd, &used_direct);
  if (fd >= 0) {
    close(fd);
    unlink(probe_path);
  }
  return (rc == 0 && used_direct != 0) ? 1U : 0U;
}

int mf_nvme_probe_status(const mf_nvme_probe_opts_t* opts,
                         const mf_nvme_policy_bounds_v1* bounds_in,
                         mf_nvme_device_info_v1* out_info,
                         mf_nvme_health_state_t* out_health,
                         uint64_t* out_reason_flags) {
  if (!out_info || !out_health) {
    return -EINVAL;
  }
  mf_nvme_policy_bounds_v1 bounds;
  if (bounds_in && bounds_in->struct_size >= sizeof(bounds)) {
    bounds = *bounds_in;
  } else {
    mf_nvme_policy_bounds_init_default(&bounds);
  }

  memset(out_info, 0, sizeof(*out_info));
  out_info->struct_size = (uint32_t)sizeof(*out_info);
  out_info->schema_version = MF_KVTIER_SCHEMA_VERSION;
  out_info->numa_node = -1;
  out_info->temp_millicelsius = -1;

  const char* target_dir = (opts && opts->target_dir) ? opts->target_dir : ".";
  mf_os_block_facts_t facts;
  int rc = mf_os_probe_block_facts(target_dir,
                                   opts ? opts->sysfs_root : NULL,
                                   opts ? opts->proc_root : NULL,
                                   opts ? opts->override_block_name : NULL,
                                   &facts);
  if (rc != 0) {
    return rc;
  }

  mf_os_uring_caps_t ucaps;
  mf_os_uring_probe_caps(&ucaps);

  snprintf(out_info->model, sizeof(out_info->model), "%s", facts.model);
  snprintf(out_info->firmware, sizeof(out_info->firmware), "%s", facts.firmware);
  snprintf(out_info->serial, sizeof(out_info->serial), "%s", facts.serial);
  snprintf(out_info->pci_bdf, sizeof(out_info->pci_bdf), "%s", facts.pci_bdf);
  snprintf(out_info->fs_type, sizeof(out_info->fs_type), "%s", facts.fs_type);
  snprintf(out_info->kernel_release, sizeof(out_info->kernel_release), "%s", facts.kernel_release);
  snprintf(out_info->block_name, sizeof(out_info->block_name), "%s", facts.block_name);

  out_info->pci_vendor_id = facts.pci_vendor_id;
  out_info->pci_device_id = facts.pci_device_id;
  out_info->pcie_gen_gtps_x10 = facts.pcie_gen_gtps_x10;
  out_info->pcie_lanes = facts.pcie_lanes;
  out_info->logical_block_bytes = facts.logical_block_bytes ? facts.logical_block_bytes : 512U;
  out_info->physical_block_bytes = facts.physical_block_bytes ? facts.physical_block_bytes : 4096U;
  out_info->max_hw_sectors_kb = facts.max_hw_sectors_kb;
  out_info->queue_count = facts.queue_count;
  out_info->sqsize = facts.sqsize;
  out_info->numa_node = facts.numa_node;
  out_info->is_nvme = facts.is_nvme;
  out_info->is_rotational = facts.is_rotational;
  out_info->is_root_or_shared_os = facts.is_root_or_shared_os;
  out_info->io_poll_enabled = facts.io_poll_enabled;
  out_info->controller_live = facts.controller_live;
  out_info->temp_millicelsius = facts.temp_millicelsius;
  out_info->io_uring_enabled = (ucaps.io_uring_supported && facts.io_uring_disabled_sysctl == 0U) ? 1U : 0U;
  out_info->sqpoll_supported = ucaps.sqpoll_supported;
  out_info->o_direct_supported = probe_o_direct_support(target_dir);
  out_info->rlimit_memlock_bytes = ucaps.rlimit_memlock_cur;
  out_info->fs_total_bytes = facts.fs_total_bytes;
  out_info->fs_avail_bytes = facts.fs_avail_bytes;
  out_info->host_mem_total_bytes = facts.host_mem_total_bytes;
  out_info->host_mem_avail_bytes = facts.host_mem_avail_bytes;

  /* Health state adjudication */
  uint64_t reasons = 0ULL;
  mf_nvme_health_state_t health = MF_NVME_HEALTH_HEALTHY;

  if (out_info->is_root_or_shared_os) {
    reasons |= MF_NVME_REASON_ROOT_SHARED_OS_DISK;
  }
  if (out_info->is_rotational) {
    reasons |= MF_NVME_REASON_ROTATIONAL_DISK;
    health = MF_NVME_HEALTH_UNAVAILABLE;
  }
  if (out_info->is_nvme && !out_info->controller_live) {
    reasons |= MF_NVME_REASON_CONTROLLER_NOT_LIVE;
    health = MF_NVME_HEALTH_UNAVAILABLE;
  }
  if (!out_info->io_uring_enabled) {
    reasons |= MF_NVME_REASON_NO_IO_URING;
    if (health == MF_NVME_HEALTH_HEALTHY) {
      health = MF_NVME_HEALTH_DEGRADED;
    }
  }
  if (!out_info->o_direct_supported) {
    reasons |= MF_NVME_REASON_NO_O_DIRECT;
    if (health == MF_NVME_HEALTH_HEALTHY) {
      health = MF_NVME_HEALTH_DEGRADED;
    }
  }
  if (out_info->rlimit_memlock_bytes < UINT64_C(16) * 1024ULL * 1024ULL) {
    reasons |= MF_NVME_REASON_MEMLOCK_CAPPED;
  }
  if (out_info->is_nvme && out_info->pcie_lanes > 0U &&
      (out_info->pcie_lanes < 4U || (out_info->pcie_gen_gtps_x10 > 0U && out_info->pcie_gen_gtps_x10 < 80U))) {
    reasons |= MF_NVME_REASON_PCIE_DOWNGRADED;
    if (health == MF_NVME_HEALTH_HEALTHY) {
      health = MF_NVME_HEALTH_DEGRADED;
    }
  }
  if (out_info->temp_millicelsius > 0) {
    uint32_t crit = bounds.thermal_crit_millic ? bounds.thermal_crit_millic : 85000U;
    uint32_t warn = bounds.thermal_warn_millic ? bounds.thermal_warn_millic : 75000U;
    if ((uint32_t)out_info->temp_millicelsius >= crit) {
      reasons |= MF_NVME_REASON_THERMAL_WARN;
      if (health < MF_NVME_HEALTH_READ_ONLY_ONLY) {
        health = MF_NVME_HEALTH_READ_ONLY_ONLY;
      }
    } else if ((uint32_t)out_info->temp_millicelsius >= warn) {
      reasons |= MF_NVME_REASON_THERMAL_WARN;
      if (health == MF_NVME_HEALTH_HEALTHY) {
        health = MF_NVME_HEALTH_DEGRADED;
      }
    }
  }
  if (out_info->smart_available &&
      (out_info->smart_avail_spare < 10U || out_info->smart_pct_used >= 95U)) {
    reasons |= MF_NVME_REASON_SMART_WEAR_WARN;
    if (health < MF_NVME_HEALTH_READ_ONLY_ONLY) {
      health = MF_NVME_HEALTH_READ_ONLY_ONLY;
    }
  }
  if (out_info->fs_total_bytes > 0U) {
    uint64_t min_bytes = bounds.min_free_disk_bytes ? bounds.min_free_disk_bytes
                                                    : (UINT64_C(32) * 1024ULL * 1024ULL * 1024ULL);
    uint32_t min_pct = bounds.min_free_disk_pct ? bounds.min_free_disk_pct : 15U;
    const uint64_t max_pct_reserve = UINT64_C(64) * 1024ULL * 1024ULL * 1024ULL;
    uint64_t pct_floor = (out_info->fs_total_bytes / 100ULL) * (uint64_t)min_pct;
    if (pct_floor > max_pct_reserve) {
      pct_floor = max_pct_reserve;
    }
    uint64_t floor = (min_bytes < pct_floor) ? min_bytes : pct_floor;
    if (out_info->fs_avail_bytes < floor / 2ULL) {
      reasons |= MF_NVME_REASON_LOW_DISK_SPACE;
      if (health < MF_NVME_HEALTH_READ_ONLY_ONLY) {
        health = MF_NVME_HEALTH_READ_ONLY_ONLY;
      }
    } else if (out_info->fs_avail_bytes < floor) {
      reasons |= MF_NVME_REASON_LOW_DISK_SPACE;
      if (health == MF_NVME_HEALTH_HEALTHY) {
        health = MF_NVME_HEALTH_DEGRADED;
      }
    }
  }

  *out_health = health;
  if (out_reason_flags) {
    *out_reason_flags = reasons;
  }
  return 0;
}

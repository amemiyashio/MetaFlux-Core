#define _GNU_SOURCE

#include "metaflux/transports/moe_tier.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "metaflux/transports/blockio.h"
#include "metaflux/transports/nvme_selfcheck.h"

#define MF_MOE_ALIGN 4096U
#define MF_MOE_IO_TIMEOUT_NS (5000ULL * 1000ULL * 1000ULL)

typedef enum mf_moe_state_e {
  MF_MOE_UNSTORED = 0,
  MF_MOE_COLD = 1,
  MF_MOE_PREFETCHING = 2,
  MF_MOE_RESIDENT = 3
} mf_moe_state_t;

typedef struct mf_moe_meta_s {
  uint64_t nvme_offset;
  uint64_t last_touch;
  uint32_t payload_bytes;
  uint32_t crc32;
  uint32_t hot_slot;
  uint32_t pin_count;
  uint32_t freq_score;
  uint8_t state;
  uint8_t reserved[3];
} mf_moe_meta_t;

struct mf_moe_tier {
  pthread_mutex_t mu;
  char tier_dir[PATH_MAX];
  char cold_path[PATH_MAX];

  mf_nvme_optimal_config_v1 config;
  mf_blockio_t* cold_io;

  uint32_t num_layers;
  uint32_t num_experts_per_layer;
  uint32_t total_experts;
  uint32_t expert_bytes_aligned;
  uint32_t hot_expert_slots;
  uint8_t verify_crc32;

  uint8_t* slab_base;
  size_t slab_bytes;
  uint8_t* store_stage;
  uint64_t base_gpu_va;
  uint8_t gpu_va_registered;

  uint32_t* hot_slot_owner;
  mf_moe_meta_t* experts;
  uint64_t clock_tick;
  uint64_t cold_preallocated_bytes;

  uint32_t resident_experts;
  uint32_t pinned_experts;
  uint32_t stored_experts;
  uint64_t hot_hits;
  uint64_t cold_loads;
  uint64_t evictions;
  uint64_t bytes_dma_read;
  uint64_t bytes_dma_written;
};

static uint32_t align_up_u32(uint32_t v, uint32_t a) {
  return (v + a - 1U) & ~(a - 1U);
}

static uint32_t crc32_ieee(const void* data, size_t len) {
  static uint32_t tbl[8][256];
  static int initialized = 0;
  if (!initialized) {
    for (uint32_t i = 0; i < 256U; ++i) {
      uint32_t c = i;
      for (int b = 0; b < 8; ++b) {
        c = (c >> 1) ^ (0xEDB88320U & -(c & 1U));
      }
      tbl[0][i] = c;
    }
    for (uint32_t t = 1; t < 8U; ++t) {
      for (uint32_t i = 0; i < 256U; ++i) {
        uint32_t c = tbl[t - 1U][i];
        tbl[t][i] = (c >> 8) ^ tbl[0][c & 0xFFU];
      }
    }
    initialized = 1;
  }

  const uint8_t* p = (const uint8_t*)data;
  uint32_t crc = 0xFFFFFFFFU;
  while (len >= 8U) {
    uint32_t lo, hi;
    memcpy(&lo, p, 4U);
    memcpy(&hi, p + 4U, 4U);
    lo ^= crc;
    crc = tbl[7][lo & 0xFFU] ^ tbl[6][(lo >> 8) & 0xFFU] ^
          tbl[5][(lo >> 16) & 0xFFU] ^ tbl[4][(lo >> 24) & 0xFFU] ^
          tbl[3][hi & 0xFFU] ^ tbl[2][(hi >> 8) & 0xFFU] ^
          tbl[1][(hi >> 16) & 0xFFU] ^ tbl[0][(hi >> 24) & 0xFFU];
    p += 8U;
    len -= 8U;
  }
  while (len-- > 0U) {
    crc = (crc >> 8) ^ tbl[0][(crc ^ *p++) & 0xFFU];
  }
  return ~crc;
}

static int ensure_dir_exists(const char* path) {
  struct stat st;
  if (stat(path, &st) == 0) {
    return S_ISDIR(st.st_mode) ? 0 : -ENOTDIR;
  }
  if (mkdir(path, 0755) == 0) return 0;
  return -errno;
}

static void* slot_host_ptr(const mf_moe_tier_t* t, uint32_t slot) {
  return (void*)(t->slab_base + (size_t)slot * (size_t)t->expert_bytes_aligned);
}

static uint64_t slot_gpu_va(const mf_moe_tier_t* t, uint32_t slot) {
  if (!t->gpu_va_registered) return 0ULL;
  return t->base_gpu_va + (uint64_t)slot * (uint64_t)t->expert_bytes_aligned;
}

static int acquire_hot_slot_lfu_lru_locked(mf_moe_tier_t* t,
                                           uint32_t* out_slot) {
  for (uint32_t s = 0U; s < t->hot_expert_slots; ++s) {
    if (t->hot_slot_owner[s] == UINT32_MAX) {
      *out_slot = s;
      return MF_KV_OK;
    }
  }

  /* Frequency-biased LRU eviction (keeps Zipfian-hot experts resident). */
  int best_slot = -1;
  uint64_t best_key = UINT64_MAX;
  for (uint32_t s = 0U; s < t->hot_expert_slots; ++s) {
    uint32_t gidx = t->hot_slot_owner[s];
    if (gidx == UINT32_MAX) continue;
    const mf_moe_meta_t* m = &t->experts[gidx];
    if (m->state != MF_MOE_RESIDENT || m->pin_count > 0U) continue;
    uint64_t age = (t->clock_tick > m->last_touch)
                       ? (t->clock_tick - m->last_touch)
                       : 0ULL;
    uint64_t score = (uint64_t)m->freq_score * 16ULL;
    /* Lower score - age penalty => evict cold infrequent/old experts first. */
    uint64_t key = (score > age) ? (score - age) : 0ULL;
    if (best_slot < 0 || key < best_key ||
        (key == best_key &&
         m->last_touch < t->experts[t->hot_slot_owner[best_slot]].last_touch)) {
      best_key = key;
      best_slot = (int)s;
    }
  }
  if (best_slot < 0) return MF_KV_ERR_QUOTA;

  /* Weights are read-only -> zero NVMe writeback on eviction! */
  uint32_t victim_gidx = t->hot_slot_owner[best_slot];
  mf_moe_meta_t* vm = &t->experts[victim_gidx];
  vm->hot_slot = UINT32_MAX;
  vm->state = MF_MOE_COLD;
  t->hot_slot_owner[best_slot] = UINT32_MAX;
  if (t->resident_experts > 0U) t->resident_experts--;
  t->evictions++;
  *out_slot = (uint32_t)best_slot;
  return MF_KV_OK;
}

void mf_moe_tier_opts_init_default(mf_moe_tier_opts_t* out_opts,
                                   const char* tier_dir, uint32_t num_layers,
                                   uint32_t num_experts_per_layer,
                                   uint32_t expert_bytes) {
  if (out_opts == NULL) return;
  memset(out_opts, 0, sizeof(*out_opts));
  out_opts->tier_dir = tier_dir;
  out_opts->num_layers = num_layers;
  out_opts->num_experts_per_layer = num_experts_per_layer;
  out_opts->expert_bytes = expert_bytes;
  out_opts->verify_crc32_on_load = 0U;
  out_opts->quick_calibrate = 1U;
}

int mf_moe_tier_open(const mf_moe_tier_opts_t* opts, mf_moe_tier_t** out_tier) {
  if (opts == NULL || opts->tier_dir == NULL || opts->tier_dir[0] == '\0' ||
      out_tier == NULL || opts->num_layers == 0U ||
      opts->num_experts_per_layer == 0U || opts->expert_bytes == 0U) {
    return MF_KV_ERR_INVALID_ARG;
  }
  *out_tier = NULL;

  uint64_t total_u64 =
      (uint64_t)opts->num_layers * (uint64_t)opts->num_experts_per_layer;
  if (total_u64 == 0ULL || total_u64 > 262144ULL) return MF_KV_ERR_INVALID_ARG;
  if (ensure_dir_exists(opts->tier_dir) != 0) return MF_KV_ERR_IO;

  mf_moe_tier_t* t = (mf_moe_tier_t*)calloc(1U, sizeof(*t));
  if (t == NULL) return MF_KV_ERR_NOMEM;
  pthread_mutex_init(&t->mu, NULL);
  snprintf(t->tier_dir, sizeof(t->tier_dir), "%s", opts->tier_dir);
  snprintf(t->cold_path, sizeof(t->cold_path), "%s/moe_experts.seg",
           opts->tier_dir);

  if (opts->explicit_config != NULL) {
    t->config = *opts->explicit_config;
  } else {
    mf_nvme_resolve_opts_t ropts;
    memset(&ropts, 0, sizeof(ropts));
    ropts.probe.target_dir = opts->tier_dir;
    ropts.probe.quick_mode = opts->quick_calibrate;
    mf_nvme_policy_bounds_init_default(&ropts.bounds);
    ropts.cache_dir = opts->cache_dir;
    ropts.allow_auto_calibrate = opts->skip_calibration ? 0U : 1U;
    ropts.save_cache = opts->skip_calibration ? 0U : 1U;
    ropts.apply_env_overrides = 1U;
    if (mf_nvme_resolve_runtime_config(&ropts, &t->config, NULL) != 0) {
      pthread_mutex_destroy(&t->mu);
      free(t);
      return MF_KV_ERR_IO;
    }
  }

  if (t->config.effective_tier_mode == MF_NVME_TIER_DISABLED ||
      t->config.health_state == MF_NVME_HEALTH_UNAVAILABLE) {
    pthread_mutex_destroy(&t->mu);
    free(t);
    return MF_KV_ERR_DISABLED;
  }

  t->num_layers = opts->num_layers;
  t->num_experts_per_layer = opts->num_experts_per_layer;
  t->total_experts = (uint32_t)total_u64;
  t->expert_bytes_aligned = align_up_u32(opts->expert_bytes, MF_MOE_ALIGN);
  t->verify_crc32 = opts->verify_crc32_on_load;

  uint32_t slots = opts->hot_expert_slots;
  if (slots == 0U) {
    uint64_t budget = t->config.hot_pool_bytes;
    uint64_t soft_cap = 128ULL * 1024ULL * 1024ULL;
    if (budget == 0ULL || budget > soft_cap) budget = soft_cap;
    slots = (uint32_t)(budget / (uint64_t)t->expert_bytes_aligned);
    if (slots < 4U) slots = 4U;
    if (slots > t->total_experts) slots = t->total_experts;
  }
  t->hot_expert_slots = slots;
  t->slab_bytes = (size_t)slots * (size_t)t->expert_bytes_aligned;

  const size_t slab_align =
      (t->slab_bytes >= (2U * 1024U * 1024U)) ? (2U * 1024U * 1024U) : MF_MOE_ALIGN;
  void* slab = NULL;
  if (posix_memalign(&slab, slab_align, t->slab_bytes) != 0 || slab == NULL) {
    pthread_mutex_destroy(&t->mu);
    free(t);
    return MF_KV_ERR_NOMEM;
  }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  (void)madvise(slab, t->slab_bytes, MADV_HUGEPAGE);
#endif
  memset(slab, 0, t->slab_bytes);
  t->slab_base = (uint8_t*)slab;

  if (opts->gpu_register != NULL) {
    uint64_t va = 0ULL;
    if (opts->gpu_register(opts->gpu_register_ctx, t->slab_base, t->slab_bytes,
                           &va) == 0 &&
        va != 0ULL) {
      t->base_gpu_va = va;
      t->gpu_va_registered = 1U;
    }
  }

  t->hot_slot_owner = (uint32_t*)malloc((size_t)slots * sizeof(uint32_t));
  t->experts = (mf_moe_meta_t*)calloc(t->total_experts, sizeof(mf_moe_meta_t));
  if (t->hot_slot_owner == NULL || t->experts == NULL) {
    free(t->experts);
    free(t->hot_slot_owner);
    free(t->slab_base);
    pthread_mutex_destroy(&t->mu);
    free(t);
    return MF_KV_ERR_NOMEM;
  }
  for (uint32_t s = 0U; s < slots; ++s) t->hot_slot_owner[s] = UINT32_MAX;
  for (uint32_t i = 0U; i < t->total_experts; ++i) {
    t->experts[i].hot_slot = UINT32_MAX;
    t->experts[i].nvme_offset = (uint64_t)i * (uint64_t)t->expert_bytes_aligned;
  }

  /* Ensure Top-K expert waves submit in a single io_uring wave and avoid
   * spinning SQPOLL kthread CPU contention unless explicitly opted in. */
  mf_nvme_optimal_config_v1 io_cfg = t->config;
  if (io_cfg.read_qd < 32U) io_cfg.read_qd = 32U;
  if (io_cfg.write_qd < 32U) io_cfg.write_qd = 32U;
  const char* sqp_env = getenv("METAFLUX_NVME_SQPOLL");
  if (sqp_env == NULL || strcmp(sqp_env, "1") != 0) {
    io_cfg.use_sqpoll = 0U;
  }

  if (mf_blockio_open(t->cold_path, 0ULL, &io_cfg, &t->cold_io) != 0 ||
      t->cold_io == NULL) {
    free(t->experts);
    free(t->hot_slot_owner);
    free(t->slab_base);
    pthread_mutex_destroy(&t->mu);
    free(t);
    return MF_KV_ERR_IO;
  }

  /* Optionally register a single contiguous hot-slab prefix as an io_uring fixed
   * buffer within fixed_buffer_budget_bytes (O(1) range check -> IORING_OP_READ_FIXED),
   * halving cleanly on RLIMIT_MEMLOCK pressure when multiple tiers coexist. */
  if (t->config.use_fixed_buffers &&
      t->config.fixed_buffer_budget_bytes >= t->expert_bytes_aligned) {
    size_t reg_len =
        (size_t)(t->config.fixed_buffer_budget_bytes / t->expert_bytes_aligned) *
        (size_t)t->expert_bytes_aligned;
    if (reg_len > t->slab_bytes) reg_len = t->slab_bytes;
    void* base = (void*)t->slab_base;
    while (reg_len >= t->expert_bytes_aligned) {
      int rrc = mf_blockio_register_buffers(t->cold_io, &base, &reg_len, 1U);
      if (rrc == 0 || rrc != -ENOMEM) break;
      reg_len = (size_t)((reg_len / 2U) / t->expert_bytes_aligned) *
                (size_t)t->expert_bytes_aligned;
    }
  }

  *out_tier = t;
  return MF_KV_OK;
}

void mf_moe_tier_close(mf_moe_tier_t* tier) {
  if (tier == NULL) return;
  pthread_mutex_lock(&tier->mu);
  if (tier->cold_io != NULL) {
    mf_blockio_close(tier->cold_io);
    tier->cold_io = NULL;
  }
  free(tier->experts);
  free(tier->hot_slot_owner);
  free(tier->store_stage);
  free(tier->slab_base);
  tier->experts = NULL;
  tier->hot_slot_owner = NULL;
  tier->store_stage = NULL;
  tier->slab_base = NULL;
  pthread_mutex_unlock(&tier->mu);
  pthread_mutex_destroy(&tier->mu);
  free(tier);
}

int mf_moe_tier_store_expert(mf_moe_tier_t* tier, uint32_t layer_id,
                             uint32_t expert_id, const void* weight_data,
                             uint32_t byte_len) {
  if (tier == NULL || weight_data == NULL || layer_id >= tier->num_layers ||
      expert_id >= tier->num_experts_per_layer ||
      byte_len > tier->expert_bytes_aligned) {
    return MF_KV_ERR_INVALID_ARG;
  }

  const uint32_t crc = tier->verify_crc32 ? crc32_ieee(weight_data, byte_len) : 0U;

  pthread_mutex_lock(&tier->mu);
  /* Always stage through anonymous RAM because caller weight_data may reside in
   * a GPU-mapped VM_PFNMAP/VM_IO region where O_DIRECT get_user_pages fails. */
  if (tier->store_stage == NULL) {
    void* stg = NULL;
    if (posix_memalign(&stg, MF_MOE_ALIGN, tier->expert_bytes_aligned) != 0 ||
        stg == NULL) {
      pthread_mutex_unlock(&tier->mu);
      return MF_KV_ERR_NOMEM;
    }
    tier->store_stage = (uint8_t*)stg;
  }
  memcpy(tier->store_stage, weight_data, byte_len);
  if (byte_len < tier->expert_bytes_aligned) {
    memset(tier->store_stage + byte_len, 0,
           tier->expert_bytes_aligned - byte_len);
  }
  void* io_buf = tier->store_stage;
  uint32_t gidx = layer_id * tier->num_experts_per_layer + expert_id;
  mf_moe_meta_t* m = &tier->experts[gidx];

  const uint64_t need_bytes = m->nvme_offset + (uint64_t)tier->expert_bytes_aligned;
  if (need_bytes > tier->cold_preallocated_bytes) {
    const uint64_t chunk = 64ULL * 1024ULL * 1024ULL;
    const uint64_t cap =
        (uint64_t)tier->total_experts * (uint64_t)tier->expert_bytes_aligned;
    uint64_t target = ((need_bytes + chunk - 1ULL) / chunk) * chunk;
    if (target > cap) target = cap;
    if (mf_blockio_preallocate(tier->cold_io, target) == 0) {
      tier->cold_preallocated_bytes = target;
    } else {
      tier->cold_preallocated_bytes = cap;
    }
  }

  int wrc = mf_blockio_rw_sync(tier->cold_io, MF_KV_IO_WRITE, m->nvme_offset,
                               io_buf, tier->expert_bytes_aligned,
                               MF_MOE_IO_TIMEOUT_NS);
  if (wrc != 0) {
    pthread_mutex_unlock(&tier->mu);
    return MF_KV_ERR_IO;
  }

  if (m->state == MF_MOE_UNSTORED) {
    m->state = MF_MOE_COLD;
    tier->stored_experts++;
  } else if (m->state == MF_MOE_RESIDENT && m->hot_slot != UINT32_MAX &&
             m->pin_count == 0U) {
    /* Invalidate stale hot-slot copy so subsequent prefetch loads updated weights. */
    tier->hot_slot_owner[m->hot_slot] = UINT32_MAX;
    m->hot_slot = UINT32_MAX;
    m->state = MF_MOE_COLD;
    if (tier->resident_experts > 0U) tier->resident_experts--;
  }
  m->payload_bytes = byte_len;
  m->crc32 = crc;
  tier->bytes_dma_written += tier->expert_bytes_aligned;

  pthread_mutex_unlock(&tier->mu);
  return MF_KV_OK;
}

static void moe_commit_stored_range_locked(mf_moe_tier_t* tier, uint32_t layer_id,
                                           uint32_t start_e, uint32_t wn,
                                           uint32_t byte_len,
                                           const uint32_t* crcs) {
  for (uint32_t i = 0U; i < wn; ++i) {
    uint32_t gidx = layer_id * tier->num_experts_per_layer + (start_e + i);
    mf_moe_meta_t* m = &tier->experts[gidx];
    if (m->state == MF_MOE_UNSTORED) {
      m->state = MF_MOE_COLD;
      tier->stored_experts++;
    } else if (m->state == MF_MOE_RESIDENT && m->hot_slot != UINT32_MAX &&
               m->pin_count == 0U) {
      tier->hot_slot_owner[m->hot_slot] = UINT32_MAX;
      m->hot_slot = UINT32_MAX;
      m->state = MF_MOE_COLD;
      if (tier->resident_experts > 0U) tier->resident_experts--;
    }
    m->payload_bytes = byte_len;
    m->crc32 = crcs[i];
    tier->bytes_dma_written += tier->expert_bytes_aligned;
  }
}

int mf_moe_tier_store_experts_batch(mf_moe_tier_t* tier, uint32_t layer_id,
                                    uint32_t start_expert, uint32_t count,
                                    const void* base_weights,
                                    size_t expert_stride_bytes,
                                    uint32_t byte_len) {
  if (tier == NULL || (count > 0U && base_weights == NULL) ||
      layer_id >= tier->num_layers || start_expert > tier->num_experts_per_layer ||
      count > tier->num_experts_per_layer - start_expert ||
      byte_len > tier->expert_bytes_aligned) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if (count == 0U) return MF_KV_OK;
  if (count == 1U) {
    return mf_moe_tier_store_expert(tier, layer_id, start_expert, base_weights,
                                    byte_len);
  }

  const uint32_t aligned_sz = tier->expert_bytes_aligned;
  enum { MOE_STAGE_MAX_EXPERTS = 64U, MOE_MAX_COALESCE = 1024U * 1024U };
  uint32_t wave_max = (32U * 1024U * 1024U) / aligned_sz;
  if (wave_max < 1U) wave_max = 1U;
  if (wave_max > MOE_STAGE_MAX_EXPERTS) wave_max = MOE_STAGE_MAX_EXPERTS;
  if (wave_max > count) wave_max = count;

  const size_t stage_bytes = (size_t)wave_max * (size_t)aligned_sz;
  const size_t stg_align =
      (stage_bytes >= (2U * 1024U * 1024U)) ? (2U * 1024U * 1024U) : MF_MOE_ALIGN;
  uint8_t* stg[2] = {NULL, NULL};
  if (posix_memalign((void**)&stg[0], stg_align, stage_bytes) != 0 ||
      stg[0] == NULL ||
      posix_memalign((void**)&stg[1], stg_align, stage_bytes) != 0 ||
      stg[1] == NULL) {
    free(stg[0]);
    free(stg[1]);
    const uint8_t* src = (const uint8_t*)base_weights;
    for (uint32_t i = 0U; i < count; ++i) {
      int rc = mf_moe_tier_store_expert(tier, layer_id, start_expert + i,
                                        src + (size_t)i * expert_stride_bytes,
                                        byte_len);
      if (rc != MF_KV_OK) return rc;
    }
    return MF_KV_OK;
  }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  (void)madvise(stg[0], stage_bytes, MADV_HUGEPAGE);
  (void)madvise(stg[1], stage_bytes, MADV_HUGEPAGE);
#endif

  pthread_mutex_lock(&tier->mu);
  const uint32_t last_gidx =
      layer_id * tier->num_experts_per_layer + (start_expert + count - 1U);
  const uint64_t need_bytes =
      tier->experts[last_gidx].nvme_offset + (uint64_t)aligned_sz;
  if (need_bytes > tier->cold_preallocated_bytes) {
    const uint64_t chunk = 64ULL * 1024ULL * 1024ULL;
    const uint64_t cap =
        (uint64_t)tier->total_experts * (uint64_t)aligned_sz;
    uint64_t target = ((need_bytes + chunk - 1ULL) / chunk) * chunk;
    if (target > cap) target = cap;
    if (mf_blockio_preallocate(tier->cold_io, target) == 0) {
      tier->cold_preallocated_bytes = target;
    } else {
      tier->cold_preallocated_bytes = cap;
    }
  }

  mf_kv_chunk_req_v1 reqs[2][MOE_STAGE_MAX_EXPERTS];
  mf_kv_status_v1 statuses[2][MOE_STAGE_MAX_EXPERTS];
  mf_kv_batch_v1 batches[2];
  uint32_t req_cnt[2] = {0U, 0U};
  uint32_t wave_start[2] = {0U, 0U};
  uint32_t wave_n[2] = {0U, 0U};
  uint32_t wave_crcs[2][MOE_STAGE_MAX_EXPERTS];
  int inflight_sb = -1;
  int rc = MF_KV_OK;
  uint32_t sb = 0U;
  uint32_t done = 0U;
  const uint8_t* src_base = (const uint8_t*)base_weights;

  while (done < count) {
    uint32_t wn = count - done;
    if (wn > wave_max) wn = wave_max;
    const uint32_t cur_start = start_expert + done;
    uint32_t n_reqs = 0U;
    for (uint32_t i = 0U; i < wn; ++i) {
      const uint8_t* src_i = src_base + (size_t)(done + i) * expert_stride_bytes;
      uint8_t* dst_i = stg[sb] + (size_t)i * (size_t)aligned_sz;
      memcpy(dst_i, src_i, byte_len);
      if (byte_len < aligned_sz) {
        memset(dst_i + byte_len, 0, aligned_sz - byte_len);
      }
      wave_crcs[sb][i] = tier->verify_crc32 ? crc32_ieee(dst_i, byte_len) : 0U;

      const uint32_t gidx = layer_id * tier->num_experts_per_layer + (cur_start + i);
      const uint64_t foff = tier->experts[gidx].nvme_offset;
      if (n_reqs > 0U) {
        mf_kv_chunk_req_v1* prev = &reqs[sb][n_reqs - 1U];
        if (prev->file_offset + (uint64_t)prev->byte_len == foff &&
            (const uint8_t*)prev->buffer + prev->byte_len == dst_i &&
            prev->byte_len + aligned_sz <= MOE_MAX_COALESCE) {
          prev->byte_len += aligned_sz;
          continue;
        }
      }
      reqs[sb][n_reqs].file_offset = foff;
      reqs[sb][n_reqs].buffer = dst_i;
      reqs[sb][n_reqs].byte_len = aligned_sz;
      reqs[sb][n_reqs].flags = 0U;
      reqs[sb][n_reqs].user_tag = (uint64_t)n_reqs;
      n_reqs++;
    }

    if (inflight_sb >= 0) {
      if (mf_blockio_finish(tier->cold_io, &batches[inflight_sb]) != 0) {
        rc = MF_KV_ERR_IO;
      } else {
        for (uint32_t r = 0U; r < req_cnt[inflight_sb]; ++r) {
          if (statuses[inflight_sb][r].code != MF_KV_IO_SUCCESS ||
              statuses[inflight_sb][r].bytes_transferred !=
                  reqs[inflight_sb][r].byte_len) {
            rc = MF_KV_ERR_IO;
            break;
          }
        }
      }
      if (rc == MF_KV_OK) {
        moe_commit_stored_range_locked(tier, layer_id, wave_start[inflight_sb],
                                       wave_n[inflight_sb], byte_len,
                                       wave_crcs[inflight_sb]);
      }
      inflight_sb = -1;
      if (rc != MF_KV_OK) break;
    }

    req_cnt[sb] = n_reqs;
    wave_start[sb] = cur_start;
    wave_n[sb] = wn;
    batches[sb].items = reqs[sb];
    batches[sb].count_ptr = &req_cnt[sb];
    batches[sb].capacity = n_reqs;
    batches[sb].op = MF_KV_IO_WRITE;
    batches[sb].results = statuses[sb];
    batches[sb].deadline_ns = 0ULL;
    if (mf_blockio_submit(tier->cold_io, &batches[sb]) != 0) {
      rc = MF_KV_ERR_IO;
      break;
    }
    inflight_sb = (int)sb;
    sb ^= 1U;
    done += wn;
  }

  if (inflight_sb >= 0) {
    if (mf_blockio_finish(tier->cold_io, &batches[inflight_sb]) != 0) {
      rc = MF_KV_ERR_IO;
    } else {
      for (uint32_t r = 0U; r < req_cnt[inflight_sb]; ++r) {
        if (statuses[inflight_sb][r].code != MF_KV_IO_SUCCESS ||
            statuses[inflight_sb][r].bytes_transferred !=
                reqs[inflight_sb][r].byte_len) {
          rc = MF_KV_ERR_IO;
          break;
        }
      }
    }
    if (rc == MF_KV_OK) {
      moe_commit_stored_range_locked(tier, layer_id, wave_start[inflight_sb],
                                     wave_n[inflight_sb], byte_len,
                                     wave_crcs[inflight_sb]);
    }
  }

  pthread_mutex_unlock(&tier->mu);
  free(stg[0]);
  free(stg[1]);
  return rc;
}

int mf_moe_tier_begin_prefetch(mf_moe_tier_t* tier, uint32_t layer_id,
                               const uint32_t* expert_ids, uint32_t top_k,
                               uint64_t deadline_ns,
                               mf_moe_prefetch_handle_t* out_handle) {
  if (tier == NULL || out_handle == NULL || layer_id >= tier->num_layers ||
      (top_k > 0U && expert_ids == NULL) || top_k > MF_MOE_MAX_TOPK) {
    return MF_KV_ERR_INVALID_ARG;
  }

  memset(out_handle, 0, sizeof(*out_handle));
  out_handle->layer_id = layer_id;

  pthread_mutex_lock(&tier->mu);
  for (uint32_t i = 0U; i < top_k; ++i) {
    uint32_t eid = expert_ids[i];
    if (eid >= tier->num_experts_per_layer) {
      pthread_mutex_unlock(&tier->mu);
      return MF_KV_ERR_INVALID_ARG;
    }
    uint32_t gidx = layer_id * tier->num_experts_per_layer + eid;
    mf_moe_meta_t* m = &tier->experts[gidx];
    if (m->state == MF_MOE_UNSTORED) {
      pthread_mutex_unlock(&tier->mu);
      return MF_KV_ERR_NOT_FOUND;
    }

    out_handle->req_expert_ids[i] = eid;
    out_handle->req_global_idx[i] = gidx;

    if (m->state == MF_MOE_RESIDENT || m->state == MF_MOE_PREFETCHING) {
      if (m->pin_count == 0U) tier->pinned_experts++;
      m->pin_count++;
      m->last_touch = ++tier->clock_tick;
      if (m->freq_score < UINT32_MAX - 1U) m->freq_score++;
      out_handle->req_slot_id[i] = m->hot_slot;
      out_handle->req_was_hit[i] = (m->state == MF_MOE_RESIDENT) ? 1U : 0U;
      if (m->state == MF_MOE_RESIDENT) tier->hot_hits++;
      continue;
    }

    uint32_t hslot = UINT32_MAX;
    int arc = acquire_hot_slot_lfu_lru_locked(tier, &hslot);
    if (arc != MF_KV_OK) {
      pthread_mutex_unlock(&tier->mu);
      return arc;
    }

    m->hot_slot = hslot;
    m->state = MF_MOE_PREFETCHING;
    if (m->pin_count == 0U) tier->pinned_experts++;
    m->pin_count++;
    m->last_touch = ++tier->clock_tick;
    if (m->freq_score < UINT32_MAX - 1U) m->freq_score++;
    tier->hot_slot_owner[hslot] = gidx;

    out_handle->req_slot_id[i] = hslot;
    out_handle->req_was_hit[i] = 0U;

    uint32_t io_i = out_handle->io_count++;
    out_handle->io_global_idx[io_i] = gidx;
    out_handle->io_reqs[io_i].file_offset = m->nvme_offset;
    out_handle->io_reqs[io_i].buffer = slot_host_ptr(tier, hslot);
    out_handle->io_reqs[io_i].byte_len = tier->expert_bytes_aligned;
    out_handle->io_reqs[io_i].flags = 0U;
    out_handle->io_reqs[io_i].user_tag = (uint64_t)gidx;
  }

  out_handle->req_count = top_k;
  out_handle->io_count_indirect = out_handle->io_count;
  out_handle->active = 1U;

  if (out_handle->io_count > 0U) {
    out_handle->batch.items = out_handle->io_reqs;
    out_handle->batch.count_ptr = &out_handle->io_count_indirect;
    out_handle->batch.capacity = out_handle->io_count;
    out_handle->batch.op = MF_KV_IO_READ;
    out_handle->batch.results = out_handle->io_statuses;
    out_handle->batch.deadline_ns = deadline_ns;

    if (mf_blockio_submit(tier->cold_io, &out_handle->batch) != 0) {
      out_handle->active = 0U;
      pthread_mutex_unlock(&tier->mu);
      return MF_KV_ERR_IO;
    }
  }

  pthread_mutex_unlock(&tier->mu);
  return MF_KV_OK;
}

int mf_moe_tier_finish_prefetch(mf_moe_tier_t* tier,
                                mf_moe_prefetch_handle_t* handle,
                                mf_moe_expert_view_t* out_views) {
  if (tier == NULL || handle == NULL || !handle->active) {
    return MF_KV_ERR_INVALID_ARG;
  }

  int io_err = MF_KV_OK;
  if (handle->io_count > 0U) {
    if (mf_blockio_finish(tier->cold_io, &handle->batch) != 0) {
      io_err = MF_KV_ERR_IO;
    }
  }

  pthread_mutex_lock(&tier->mu);
  for (uint32_t k = 0U; k < handle->io_count; ++k) {
    uint32_t gidx = handle->io_global_idx[k];
    mf_moe_meta_t* m = &tier->experts[gidx];
    if (handle->io_statuses[k].code == MF_KV_IO_SUCCESS &&
        handle->io_statuses[k].bytes_transferred == tier->expert_bytes_aligned) {
      if (tier->verify_crc32) {
        uint32_t actual =
            crc32_ieee(slot_host_ptr(tier, m->hot_slot), m->payload_bytes);
        if (actual != m->crc32) io_err = MF_KV_ERR_CORRUPT;
      }
      m->state = MF_MOE_RESIDENT;
      tier->resident_experts++;
      tier->cold_loads++;
      tier->bytes_dma_read += tier->expert_bytes_aligned;
    } else {
      io_err = MF_KV_ERR_IO;
      if (m->hot_slot != UINT32_MAX) {
        tier->hot_slot_owner[m->hot_slot] = UINT32_MAX;
        m->hot_slot = UINT32_MAX;
      }
      m->state = MF_MOE_COLD;
    }
  }

  if (out_views != NULL && io_err == MF_KV_OK) {
    for (uint32_t i = 0U; i < handle->req_count; ++i) {
      uint32_t gidx = handle->req_global_idx[i];
      uint32_t hslot = handle->req_slot_id[i];
      out_views[i].host_ptr = slot_host_ptr(tier, hslot);
      out_views[i].gpu_va = slot_gpu_va(tier, hslot);
      out_views[i].hot_slot_id = hslot;
      out_views[i].layer_id = handle->layer_id;
      out_views[i].expert_id = handle->req_expert_ids[i];
      out_views[i].byte_len = tier->experts[gidx].payload_bytes;
      out_views[i].was_hot_hit = handle->req_was_hit[i];
    }
  }

  handle->active = 0U;
  pthread_mutex_unlock(&tier->mu);
  return io_err;
}

int mf_moe_tier_unpin_experts(mf_moe_tier_t* tier, uint32_t layer_id,
                              const uint32_t* expert_ids, uint32_t top_k) {
  if (tier == NULL || layer_id >= tier->num_layers ||
      (top_k > 0U && expert_ids == NULL)) {
    return MF_KV_ERR_INVALID_ARG;
  }
  pthread_mutex_lock(&tier->mu);
  for (uint32_t i = 0U; i < top_k; ++i) {
    if (expert_ids[i] >= tier->num_experts_per_layer) continue;
    uint32_t gidx = layer_id * tier->num_experts_per_layer + expert_ids[i];
    mf_moe_meta_t* m = &tier->experts[gidx];
    if (m->pin_count > 0U) {
      m->pin_count--;
      if (m->pin_count == 0U && tier->pinned_experts > 0U) {
        tier->pinned_experts--;
      }
    }
  }
  pthread_mutex_unlock(&tier->mu);
  return MF_KV_OK;
}

void mf_moe_tier_get_stats(const mf_moe_tier_t* tier,
                           mf_moe_tier_stats_t* out_stats) {
  if (tier == NULL || out_stats == NULL) return;
  mf_moe_tier_t* mut = (mf_moe_tier_t*)tier;
  pthread_mutex_lock(&mut->mu);
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->num_layers = mut->num_layers;
  out_stats->num_experts_per_layer = mut->num_experts_per_layer;
  out_stats->expert_bytes_aligned = mut->expert_bytes_aligned;
  out_stats->hot_expert_slots = mut->hot_expert_slots;
  out_stats->resident_experts = mut->resident_experts;
  out_stats->pinned_experts = mut->pinned_experts;
  out_stats->stored_experts = mut->stored_experts;
  out_stats->namespace_id = MF_KV_NS_MOE_EXPERT;
  out_stats->hot_slab_bytes = (uint64_t)mut->slab_bytes;
  out_stats->base_gpu_va = mut->base_gpu_va;
  out_stats->hot_hits = mut->hot_hits;
  out_stats->cold_loads = mut->cold_loads;
  out_stats->evictions = mut->evictions;
  out_stats->bytes_dma_read = mut->bytes_dma_read;
  out_stats->bytes_dma_written = mut->bytes_dma_written;
  out_stats->gpu_va_registered = mut->gpu_va_registered;

  mf_blockio_stats_v1 bst;
  mf_blockio_get_stats(mut->cold_io, &bst);
  out_stats->using_io_uring = (uint8_t)bst.using_io_uring;
  out_stats->using_o_direct = (uint8_t)bst.using_o_direct;
  pthread_mutex_unlock(&mut->mu);
}

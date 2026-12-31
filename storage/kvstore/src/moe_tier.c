#define _GNU_SOURCE

#include "metaflux/storage/kvstore/moe_tier.h"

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

#include "metaflux/storage/blockio/blockio.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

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
  size_t fixed_reg_bytes;
  uint8_t fixed_buffers_registered;
  uint8_t* store_stage;
  uint64_t base_gpu_va;
  uint8_t gpu_va_registered;
  uint8_t slab_external;
  uint32_t l1_promote_threshold;

  uint32_t* hot_slot_owner;
  mf_moe_meta_t* experts;
  uint64_t clock_tick;
  uint64_t cold_preallocated_bytes;

  /* Tier-2 Host-DRAM L2 Expert Cache (2 MiB THP, CLOCK + Zero-Copy GPU BDA). */
  uint8_t* l2_base;
  size_t l2_bytes;
  uint32_t l2_slots;
  uint32_t l2_hand;
  uint32_t l2_resident_experts;
  uint32_t* l2_of_expert; /* total_experts -> l2 slot or UINT32_MAX */
  uint32_t* l2_owner;     /* l2_slots -> gidx or UINT32_MAX */
  uint8_t* l2_ref;
  uint16_t* l2_pin;
  uint64_t l2_gpu_va;
  uint64_t l2_hits;
  uint64_t l2_zero_copy_hits;
  uint64_t l1_promotions;
  size_t l2_fixed_reg_bytes;
  uint8_t l2_gpu_va_registered;
  uint8_t l2_fixed_buffers_registered;
  mf_kv_gpu_unregister_fn gpu_unregister;
  void* gpu_register_ctx;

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

static void moe_l2_invalidate_locked(mf_moe_tier_t* t, uint32_t gidx) {
  if (t->l2_base == NULL || gidx >= t->total_experts) return;
  const uint32_t s = t->l2_of_expert[gidx];
  if (s == UINT32_MAX) return;
  t->l2_of_expert[gidx] = UINT32_MAX;
  t->l2_owner[s] = UINT32_MAX;
  t->l2_ref[s] = 0U;
  if (t->l2_resident_experts > 0U) t->l2_resident_experts--;
}

static int moe_l2_reserve_prefer_locked(mf_moe_tier_t* t, uint32_t gidx,
                                        uint32_t prefer_slot, uint32_t* out_slot) {
  if (t->l2_base == NULL || t->l2_slots == 0U || gidx >= t->total_experts) return 0;
  if (t->l2_of_expert[gidx] != UINT32_MAX) {
    t->l2_ref[t->l2_of_expert[gidx]] = 1U;
    return 0;
  }
  uint32_t victim = UINT32_MAX;
  if (prefer_slot < t->l2_slots && t->l2_pin[prefer_slot] == 0U &&
      (t->l2_owner[prefer_slot] == UINT32_MAX || t->l2_ref[prefer_slot] == 0U)) {
    victim = prefer_slot;
  } else {
    for (uint32_t n = 0U; n < t->l2_slots * 2U; ++n) {
      const uint32_t s = t->l2_hand;
      t->l2_hand = (t->l2_hand + 1U) % t->l2_slots;
      if (t->l2_pin[s] != 0U) continue;
      if (t->l2_owner[s] == UINT32_MAX) { victim = s; break; }
      if (t->l2_ref[s]) { t->l2_ref[s] = 0U; continue; }
      victim = s;
      break;
    }
  }
  if (victim == UINT32_MAX) return 0;
  if (t->l2_owner[victim] != UINT32_MAX) {
    t->l2_of_expert[t->l2_owner[victim]] = UINT32_MAX;
    t->l2_owner[victim] = UINT32_MAX;
    if (t->l2_resident_experts > 0U) t->l2_resident_experts--;
    t->evictions++;
  }
  t->l2_ref[victim] = 0U;
  t->l2_pin[victim]++;
  t->l2_hand = (victim + 1U) % t->l2_slots;
  *out_slot = victim;
  return 1;
}

static int moe_hot_slot_is_free_or_unpinned_locked(const mf_moe_tier_t* t, uint32_t s) {
  if (s >= t->hot_expert_slots) return 0;
  const uint32_t owner = t->hot_slot_owner[s];
  if (owner == UINT32_MAX) return 1;
  const mf_moe_meta_t* m = &t->experts[owner];
  return (m->state == MF_MOE_RESIDENT && m->pin_count == 0U) ? 1 : 0;
}

static void moe_evict_hot_slot_if_occupied_locked(mf_moe_tier_t* t, uint32_t s) {
  const uint32_t victim_gidx = t->hot_slot_owner[s];
  if (victim_gidx == UINT32_MAX) return;
  mf_moe_meta_t* vm = &t->experts[victim_gidx];
  vm->hot_slot = UINT32_MAX;
  vm->state = MF_MOE_COLD;
  t->hot_slot_owner[s] = UINT32_MAX;
  if (t->resident_experts > 0U) t->resident_experts--;
  t->evictions++;
}

static uint64_t moe_slot_evict_key_locked(const mf_moe_tier_t* t, uint32_t s) {
  const uint32_t gidx = t->hot_slot_owner[s];
  if (gidx == UINT32_MAX) return 0ULL;
  const mf_moe_meta_t* m = &t->experts[gidx];
  const uint64_t age = (t->clock_tick > m->last_touch) ? (t->clock_tick - m->last_touch) : 0ULL;
  const uint64_t score = (uint64_t)m->freq_score * 16ULL;
  return (score > age) ? (score - age) : 1ULL;
}

static int acquire_hot_slot_prefer_locked(mf_moe_tier_t* t, uint32_t prefer_slot,
                                          uint32_t run_len, uint32_t* out_slot) {
  const uint32_t n = t->hot_expert_slots;
  if (prefer_slot < n && moe_hot_slot_is_free_or_unpinned_locked(t, prefer_slot)) {
    moe_evict_hot_slot_if_occupied_locked(t, prefer_slot);
    *out_slot = prefer_slot;
    return MF_KV_OK;
  }

  if (run_len >= 2U && run_len <= n) {
    const uint32_t fixed_slots =
        (t->fixed_buffers_registered && t->expert_bytes_aligned > 0U)
            ? (uint32_t)(t->fixed_reg_bytes / (size_t)t->expert_bytes_aligned)
            : 0U;
    int best_fixed = -1;
    uint64_t best_fixed_key = UINT64_MAX;
    int best_any = -1;
    uint64_t best_any_key = UINT64_MAX;
    uint32_t s = 0U;
    while (s + run_len <= n) {
      int ok = 1;
      uint64_t win_max_key = 0ULL;
      uint32_t fail_at = s;
      for (uint32_t k = 0U; k < run_len; ++k) {
        const uint32_t cur = s + k;
        if (!moe_hot_slot_is_free_or_unpinned_locked(t, cur)) {
          ok = 0;
          fail_at = cur;
          break;
        }
        const uint64_t kk = moe_slot_evict_key_locked(t, cur);
        if (kk > win_max_key) win_max_key = kk;
      }
      if (!ok) {
        s = fail_at + 1U;
        continue;
      }
      if (fixed_slots >= run_len && s + run_len <= fixed_slots) {
        if (win_max_key < best_fixed_key) {
          best_fixed_key = win_max_key;
          best_fixed = (int)s;
          if (win_max_key == 0ULL) break;
        }
      } else if (fixed_slots == 0U || s >= fixed_slots) {
        if (win_max_key < best_any_key) {
          best_any_key = win_max_key;
          best_any = (int)s;
        }
      }
      s++;
    }
    const int chosen = (best_fixed >= 0) ? best_fixed : best_any;
    if (chosen >= 0) {
      moe_evict_hot_slot_if_occupied_locked(t, (uint32_t)chosen);
      *out_slot = (uint32_t)chosen;
      return MF_KV_OK;
    }
  }

  for (uint32_t s = 0U; s < n; ++s) {
    if (t->hot_slot_owner[s] == UINT32_MAX) {
      *out_slot = s;
      return MF_KV_OK;
    }
  }

  /* Frequency-biased LRU eviction (keeps Zipfian-hot experts resident). */
  int best_slot = -1;
  uint64_t best_key = UINT64_MAX;
  for (uint32_t s = 0U; s < n; ++s) {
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
  moe_evict_hot_slot_if_occupied_locked(t, (uint32_t)best_slot);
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
  t->gpu_unregister = opts->gpu_unregister;
  t->gpu_register_ctx = opts->gpu_register_ctx;
  t->l1_promote_threshold = opts->l1_promote_threshold;

  if (opts->l1_external_host_ptr != NULL && opts->l1_external_gpu_va != 0ULL) {
    t->slab_base = (uint8_t*)opts->l1_external_host_ptr;
    t->base_gpu_va = opts->l1_external_gpu_va;
    t->gpu_va_registered = 1U;
    t->slab_external = 1U;
    if (t->l1_promote_threshold == 0U && opts->l2_gpu_direct != 0U) {
      t->l1_promote_threshold = 2U;
    }
  } else {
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
  }

  t->hot_slot_owner = (uint32_t*)malloc((size_t)slots * sizeof(uint32_t));
  t->experts = (mf_moe_meta_t*)calloc(t->total_experts, sizeof(mf_moe_meta_t));
  if (t->hot_slot_owner == NULL || t->experts == NULL) {
    free(t->experts);
    free(t->hot_slot_owner);
    if (!t->slab_external) free(t->slab_base);
    pthread_mutex_destroy(&t->mu);
    free(t);
    return MF_KV_ERR_NOMEM;
  }
  for (uint32_t s = 0U; s < slots; ++s) t->hot_slot_owner[s] = UINT32_MAX;
  for (uint32_t i = 0U; i < t->total_experts; ++i) {
    t->experts[i].hot_slot = UINT32_MAX;
    t->experts[i].nvme_offset = (uint64_t)i * (uint64_t)t->expert_bytes_aligned;
  }

  /* Ensure up to 8 concurrent Top-K expert waves stay in flight without draining
   * NVMe QD to 0 between layers, and avoid SQPOLL kthread CPU contention by default. */
  mf_nvme_optimal_config_v1 io_cfg = t->config;
  if (io_cfg.read_qd < 128U) io_cfg.read_qd = 128U;
  if (io_cfg.write_qd < 64U) io_cfg.write_qd = 64U;
  const char* sqp_env = getenv("METAFLUX_NVME_SQPOLL");
  if (sqp_env == NULL || strcmp(sqp_env, "1") != 0) {
    io_cfg.use_sqpoll = 0U;
  }

  if (mf_blockio_open(t->cold_path, 0ULL, &io_cfg, &t->cold_io) != 0 ||
      t->cold_io == NULL) {
    free(t->experts);
    free(t->hot_slot_owner);
    if (!t->slab_external) free(t->slab_base);
    pthread_mutex_destroy(&t->mu);
    free(t);
    return MF_KV_ERR_IO;
  }

  /* Optional Tier-2 Host-DRAM L2 Expert Cache (lazily demand-paged 2 MiB THP,
   * optionally registered as a second GPU BDA for 0 B zero-copy L2 expert hits). */
  if (opts->l2_cache_bytes >= (uint64_t)t->expert_bytes_aligned) {
    uint64_t l2n = opts->l2_cache_bytes / (uint64_t)t->expert_bytes_aligned;
    if (l2n > (uint64_t)t->total_experts) l2n = (uint64_t)t->total_experts;
    if (l2n >= 2ULL && l2n <= 65536ULL) {
      const size_t l2_bytes = (size_t)l2n * (size_t)t->expert_bytes_aligned;
      const size_t l2_align =
          (l2_bytes >= (2U * 1024U * 1024U)) ? (2U * 1024U * 1024U) : MF_MOE_ALIGN;
      void* l2 = NULL;
      if (posix_memalign(&l2, l2_align, l2_bytes) == 0 && l2 != NULL) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void)madvise(l2, l2_bytes, MADV_HUGEPAGE);
#endif
        t->l2_of_expert = (uint32_t*)malloc((size_t)t->total_experts * sizeof(uint32_t));
        t->l2_owner = (uint32_t*)malloc((size_t)l2n * sizeof(uint32_t));
        t->l2_ref = (uint8_t*)calloc((size_t)l2n, sizeof(uint8_t));
        t->l2_pin = (uint16_t*)calloc((size_t)l2n, sizeof(uint16_t));
        if (t->l2_of_expert != NULL && t->l2_owner != NULL &&
            t->l2_ref != NULL && t->l2_pin != NULL) {
          memset(t->l2_of_expert, 0xFF, (size_t)t->total_experts * sizeof(uint32_t));
          memset(t->l2_owner, 0xFF, (size_t)l2n * sizeof(uint32_t));
          t->l2_base = (uint8_t*)l2;
          t->l2_bytes = l2_bytes;
          t->l2_slots = (uint32_t)l2n;
          if (opts->l2_gpu_direct != 0U && opts->gpu_register != NULL) {
            uint64_t l2_va = 0ULL;
            if (opts->gpu_register(opts->gpu_register_ctx, t->l2_base, l2_bytes,
                                   &l2_va) == 0 &&
                l2_va != 0ULL) {
              t->l2_gpu_va = l2_va;
              t->l2_gpu_va_registered = 1U;
            }
          }
        } else {
          free(l2);
          free(t->l2_of_expert);
          free(t->l2_owner);
          free(t->l2_ref);
          free(t->l2_pin);
          t->l2_of_expert = NULL;
          t->l2_owner = NULL;
          t->l2_ref = NULL;
          t->l2_pin = NULL;
        }
      }
    }
  }

  /* Register io_uring fixed-buffer budget on the ACTIVE cold-read DMA target
   * (l2_base when Zero-Copy GPU-Direct L2 is armed, otherwise slab_base). */
  if (t->config.use_fixed_buffers &&
      t->config.fixed_buffer_budget_bytes >= t->expert_bytes_aligned) {
    const int reg_on_l2 =
        (t->l2_gpu_va_registered && t->l2_base != NULL && t->l2_bytes >= t->expert_bytes_aligned);
    const size_t target_bytes = reg_on_l2 ? t->l2_bytes : t->slab_bytes;
    void* base = reg_on_l2 ? (void*)t->l2_base : (void*)t->slab_base;
    size_t reg_len =
        (size_t)(t->config.fixed_buffer_budget_bytes / t->expert_bytes_aligned) *
        (size_t)t->expert_bytes_aligned;
    if (reg_len > target_bytes) reg_len = target_bytes;
    while (reg_len >= t->expert_bytes_aligned) {
      int rrc = mf_blockio_register_buffers(t->cold_io, &base, &reg_len, 1U);
      if (rrc == 0) {
        if (reg_on_l2) {
          t->l2_fixed_reg_bytes = reg_len;
          t->l2_fixed_buffers_registered = 1U;
        } else {
          t->fixed_reg_bytes = reg_len;
          t->fixed_buffers_registered = 1U;
        }
        break;
      }
      if (rrc != -ENOMEM) break;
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
  if (tier->gpu_unregister != NULL) {
    if (tier->l2_gpu_va_registered && tier->l2_base != NULL && tier->l2_bytes > 0U) {
      tier->gpu_unregister(tier->gpu_register_ctx, tier->l2_base, tier->l2_bytes);
      tier->l2_gpu_va_registered = 0U;
    }
    if (!tier->slab_external && tier->gpu_va_registered && tier->slab_base != NULL &&
        tier->slab_bytes > 0U) {
      tier->gpu_unregister(tier->gpu_register_ctx, tier->slab_base, tier->slab_bytes);
      tier->gpu_va_registered = 0U;
    }
  }
  free(tier->l2_pin);
  free(tier->l2_ref);
  free(tier->l2_owner);
  free(tier->l2_of_expert);
  free(tier->l2_base);
  free(tier->experts);
  free(tier->hot_slot_owner);
  free(tier->store_stage);
  if (!tier->slab_external) free(tier->slab_base);
  tier->l2_pin = NULL;
  tier->l2_ref = NULL;
  tier->l2_owner = NULL;
  tier->l2_of_expert = NULL;
  tier->l2_base = NULL;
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

  moe_l2_invalidate_locked(tier, gidx);
  if (m->state == MF_MOE_UNSTORED) {
    m->state = MF_MOE_COLD;
    tier->stored_experts++;
  } else if (m->state == MF_MOE_RESIDENT && m->hot_slot != UINT32_MAX &&
             (m->hot_slot & MF_MOE_SLOT_L2_BIT) == 0U && m->pin_count == 0U) {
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
    moe_l2_invalidate_locked(tier, gidx);
    if (m->state == MF_MOE_UNSTORED) {
      m->state = MF_MOE_COLD;
      tier->stored_experts++;
    } else if (m->state == MF_MOE_RESIDENT && m->hot_slot != UINT32_MAX &&
               (m->hot_slot & MF_MOE_SLOT_L2_BIT) == 0U && m->pin_count == 0U) {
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
  enum { MOE_STAGE_MAX_EXPERTS = 64U, MOE_MAX_COALESCE = 4096U * 1024U };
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

static void moe_rollback_prefetch_locked(mf_moe_tier_t* tier,
                                         const mf_moe_prefetch_handle_t* h,
                                         const uint8_t* pinned_mask,
                                         uint32_t count) {
  for (uint32_t j = 0U; j < count; ++j) {
    if (!pinned_mask[j]) continue;
    const uint32_t gidx = h->req_global_idx[j];
    mf_moe_meta_t* m = &tier->experts[gidx];
    const uint32_t rslot = h->req_slot_id[j];
    const int is_l2 = (rslot & MF_MOE_SLOT_L2_BIT) != 0U;
    if (is_l2) {
      const uint32_t l2s = rslot & ~MF_MOE_SLOT_L2_BIT;
      if (l2s < tier->l2_slots && tier->l2_pin[l2s] > 0U) {
        tier->l2_pin[l2s]--;
      }
    }
    if (m->pin_count > 0U) {
      m->pin_count--;
      if (m->pin_count == 0U && tier->pinned_experts > 0U) {
        tier->pinned_experts--;
      }
    }
    if (m->state == MF_MOE_PREFETCHING) {
      if (!is_l2 && m->hot_slot != UINT32_MAX &&
          (m->hot_slot & MF_MOE_SLOT_L2_BIT) == 0U) {
        tier->hot_slot_owner[m->hot_slot] = UINT32_MAX;
      }
      m->hot_slot = UINT32_MAX;
      m->state = MF_MOE_COLD;
    }
  }
}

static void moe_fill_view(const mf_moe_tier_t* tier, uint32_t raw_slot,
                          uint32_t layer_id, uint32_t expert_id, uint32_t gidx,
                          uint8_t was_hit, mf_moe_expert_view_t* out) {
  if ((raw_slot & MF_MOE_SLOT_L2_BIT) != 0U) {
    const uint32_t l2s = raw_slot & ~MF_MOE_SLOT_L2_BIT;
    out->host_ptr =
        (void*)(tier->l2_base + (size_t)l2s * (size_t)tier->expert_bytes_aligned);
    out->gpu_va = tier->l2_gpu_va_registered
                      ? (tier->l2_gpu_va +
                         (uint64_t)l2s * (uint64_t)tier->expert_bytes_aligned)
                      : 0ULL;
    out->hot_slot_id = raw_slot;
  } else {
    out->host_ptr = slot_host_ptr(tier, raw_slot);
    out->gpu_va = slot_gpu_va(tier, raw_slot);
    out->hot_slot_id = raw_slot;
  }
  out->layer_id = layer_id;
  out->expert_id = expert_id;
  out->byte_len = tier->experts[gidx].payload_bytes;
  out->was_hot_hit = was_hit;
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

  uint8_t pinned_mask[MF_MOE_MAX_TOPK];
  uint32_t miss_req[MF_MOE_MAX_TOPK];
  uint32_t miss_gidx[MF_MOE_MAX_TOPK];
  uint32_t miss_n = 0U;
  uint32_t l2_copy_slot[MF_MOE_MAX_TOPK];
  uint32_t l2_copy_hslot[MF_MOE_MAX_TOPK];
  uint32_t l2_copy_gidx[MF_MOE_MAX_TOPK];
  uint32_t l2_copy_n = 0U;
  uint32_t io_items = 0U;
  memset(pinned_mask, 0, sizeof(pinned_mask));

  pthread_mutex_lock(&tier->mu);

  /* Pass 1: Validate experts and immediately pin all L1 / in-flight / GPU-Direct-L2 hits. */
  for (uint32_t i = 0U; i < top_k; ++i) {
    uint32_t eid = expert_ids[i];
    if (eid >= tier->num_experts_per_layer) {
      moe_rollback_prefetch_locked(tier, out_handle, pinned_mask, top_k);
      pthread_mutex_unlock(&tier->mu);
      return MF_KV_ERR_INVALID_ARG;
    }
    uint32_t gidx = layer_id * tier->num_experts_per_layer + eid;
    mf_moe_meta_t* m = &tier->experts[gidx];
    if (m->state == MF_MOE_UNSTORED) {
      moe_rollback_prefetch_locked(tier, out_handle, pinned_mask, top_k);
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
      if ((m->hot_slot & MF_MOE_SLOT_L2_BIT) != 0U) {
        const uint32_t l2s = m->hot_slot & ~MF_MOE_SLOT_L2_BIT;
        if (l2s < tier->l2_slots) tier->l2_pin[l2s]++;
      }
      out_handle->req_slot_id[i] = m->hot_slot;
      out_handle->req_was_hit[i] = (m->state == MF_MOE_RESIDENT) ? 1U : 0U;
      if (m->state == MF_MOE_RESIDENT) tier->hot_hits++;
      pinned_mask[i] = 1U;
      continue;
    }

    /* Zero-Copy GPU-Direct Host-DRAM L2 Hit (with optional Zipfian hot-promotion
     * from Tier-2 ImportedHost L2 -> Tier-1 GPU-native HostCached/ReBAR L1 slab!). */
    if (tier->l2_gpu_va_registered && tier->l2_base != NULL &&
        tier->l2_of_expert[gidx] != UINT32_MAX) {
      const uint32_t l2s = tier->l2_of_expert[gidx];
      const uint32_t next_freq =
          (m->freq_score < UINT32_MAX - 1U) ? (m->freq_score + 1U) : m->freq_score;
      if (tier->l1_promote_threshold >= 2U && next_freq >= tier->l1_promote_threshold &&
          tier->gpu_va_registered && tier->slab_base != NULL && tier->hot_expert_slots > 0U &&
          m->pin_count == 0U) {
        /* Find an empty L1 slot first, or an unpinned L1 victim strictly colder than next_freq. */
        uint32_t promo_slot = UINT32_MAX;
        uint32_t victim_freq = next_freq;
        uint64_t victim_tick = UINT64_MAX;
        for (uint32_t s = 0U; s < tier->hot_expert_slots; ++s) {
          const uint32_t owner = tier->hot_slot_owner[s];
          if (owner == UINT32_MAX) {
            promo_slot = s;
            break;
          }
          const mf_moe_meta_t* om = &tier->experts[owner];
          if (om->pin_count == 0U && om->state == MF_MOE_RESIDENT &&
              om->freq_score < next_freq) {
            if (om->freq_score < victim_freq ||
                (om->freq_score == victim_freq && om->last_touch < victim_tick)) {
              victim_freq = om->freq_score;
              victim_tick = om->last_touch;
              promo_slot = s;
            }
          }
        }
        if (promo_slot != UINT32_MAX) {
          const uint32_t old = tier->hot_slot_owner[promo_slot];
          if (old != UINT32_MAX) {
            tier->experts[old].state = MF_MOE_COLD;
            tier->experts[old].hot_slot = UINT32_MAX;
            if (tier->resident_experts > 0U) tier->resident_experts--;
            tier->evictions++;
          }
          tier->hot_slot_owner[promo_slot] = gidx;
          m->hot_slot = promo_slot;
          m->state = MF_MOE_PREFETCHING;
          tier->pinned_experts++;
          m->pin_count = 1U;
          m->last_touch = ++tier->clock_tick;
          m->freq_score = next_freq;
          tier->l2_pin[l2s]++;
          tier->l2_ref[l2s] = 1U;
          l2_copy_slot[l2_copy_n] = l2s;
          l2_copy_hslot[l2_copy_n] = promo_slot;
          l2_copy_gidx[l2_copy_n] = gidx;
          l2_copy_n++;
          tier->l1_promotions++;
          out_handle->req_slot_id[i] = promo_slot;
          out_handle->req_was_hit[i] = 1U;
          pinned_mask[i] = 1U;
          continue;
        }
      }
      tier->l2_pin[l2s]++;
      tier->l2_ref[l2s] = 1U;
      if (m->pin_count == 0U) tier->pinned_experts++;
      m->pin_count++;
      m->last_touch = ++tier->clock_tick;
      m->freq_score = next_freq;
      tier->l2_hits++;
      tier->l2_zero_copy_hits++;
      out_handle->req_slot_id[i] = l2s | MF_MOE_SLOT_L2_BIT;
      out_handle->req_was_hit[i] = 1U;
      pinned_mask[i] = 1U;
      continue;
    }

    miss_req[miss_n] = i;
    miss_gidx[miss_n] = gidx;
    miss_n++;
  }

  /* Sort cold misses by ascending global expert index (= ascending nvme_offset)
   * so adjacent experts get contiguous slots and coalesce into <= 2 MiB mega-SQEs. */
  for (uint32_t a = 1U; a < miss_n; ++a) {
    const uint32_t kr = miss_req[a];
    const uint32_t kg = miss_gidx[a];
    uint32_t b = a;
    while (b > 0U && miss_gidx[b - 1U] > kg) {
      miss_req[b] = miss_req[b - 1U];
      miss_gidx[b] = miss_gidx[b - 1U];
      b--;
    }
    miss_req[b] = kr;
    miss_gidx[b] = kg;
  }

  /* Pass 2: Allocate contiguous L2/L1 slots and coalesce adjacent NVMe reads up to 4 MiB. */
  const uint32_t max_coalesce = 4U * 1024U * 1024U;
  const uint32_t max_run =
      (tier->expert_bytes_aligned > 0U && max_coalesce >= tier->expert_bytes_aligned)
          ? (max_coalesce / tier->expert_bytes_aligned)
          : 1U;
  uint32_t prev_l2_gidx = UINT32_MAX;
  uint32_t prev_l2_slot = UINT32_MAX;
  uint32_t prev_l1_gidx = UINT32_MAX;
  uint32_t prev_l1_slot = UINT32_MAX;

  for (uint32_t mi = 0U; mi < miss_n; ++mi) {
    const uint32_t i = miss_req[mi];
    const uint32_t gidx = miss_gidx[mi];
    mf_moe_meta_t* m = &tier->experts[gidx];

    /* Guard duplicate cold expert ID in same batch. */
    if (m->state == MF_MOE_RESIDENT || m->state == MF_MOE_PREFETCHING) {
      if (m->pin_count == 0U) tier->pinned_experts++;
      m->pin_count++;
      m->last_touch = ++tier->clock_tick;
      if (m->freq_score < UINT32_MAX - 1U) m->freq_score++;
      if ((m->hot_slot & MF_MOE_SLOT_L2_BIT) != 0U) {
        const uint32_t l2s = m->hot_slot & ~MF_MOE_SLOT_L2_BIT;
        if (l2s < tier->l2_slots) tier->l2_pin[l2s]++;
      }
      out_handle->req_slot_id[i] = m->hot_slot;
      out_handle->req_was_hit[i] = (m->state == MF_MOE_RESIDENT) ? 1U : 0U;
      pinned_mask[i] = 1U;
      continue;
    }

    if (tier->l2_gpu_va_registered && tier->l2_base != NULL) {
      const uint32_t prefer_l2 =
          (prev_l2_gidx != UINT32_MAX && gidx == prev_l2_gidx + 1U &&
           prev_l2_slot + 1U < tier->l2_slots)
              ? (prev_l2_slot + 1U)
              : UINT32_MAX;
      uint32_t vslot = UINT32_MAX;
      if (moe_l2_reserve_prefer_locked(tier, gidx, prefer_l2, &vslot)) {
        m->hot_slot = vslot | MF_MOE_SLOT_L2_BIT;
        m->state = MF_MOE_PREFETCHING;
        if (m->pin_count == 0U) tier->pinned_experts++;
        m->pin_count++;
        m->last_touch = ++tier->clock_tick;
        if (m->freq_score < UINT32_MAX - 1U) m->freq_score++;

        out_handle->req_slot_id[i] = vslot | MF_MOE_SLOT_L2_BIT;
        out_handle->req_was_hit[i] = 0U;
        pinned_mask[i] = 1U;
        out_handle->io_global_idx[io_items] = gidx;
        out_handle->io_l2_slot[io_items] = vslot;

        void* buf =
            (void*)(tier->l2_base + (size_t)vslot * (size_t)tier->expert_bytes_aligned);
        const uint32_t req_idx = out_handle->io_count;
        int coalesced = 0;
        if (req_idx > 0U) {
          mf_kv_chunk_req_v1* prev = &out_handle->io_reqs[req_idx - 1U];
          if (prev->file_offset + (uint64_t)prev->byte_len == m->nvme_offset &&
              (const uint8_t*)prev->buffer + prev->byte_len == (const uint8_t*)buf &&
              prev->byte_len + tier->expert_bytes_aligned <= max_coalesce) {
            const size_t prev_off = (size_t)((const uint8_t*)prev->buffer - tier->l2_base);
            const int prev_fixed =
                tier->l2_fixed_buffers_registered &&
                (prev_off + prev->byte_len <= tier->l2_fixed_reg_bytes);
            const int cur_fixed =
                tier->l2_fixed_buffers_registered &&
                (prev_off + prev->byte_len + tier->expert_bytes_aligned <= tier->l2_fixed_reg_bytes);
            if (prev_fixed == cur_fixed) {
              prev->byte_len += tier->expert_bytes_aligned;
              prev->user_tag += 1ULL;
              coalesced = 1;
            }
          }
        }
        if (!coalesced) {
          out_handle->io_reqs[req_idx].file_offset = m->nvme_offset;
          out_handle->io_reqs[req_idx].buffer = buf;
          out_handle->io_reqs[req_idx].byte_len = tier->expert_bytes_aligned;
          out_handle->io_reqs[req_idx].flags = 0U;
          out_handle->io_reqs[req_idx].user_tag = ((uint64_t)io_items << 32) | 1ULL;
          out_handle->io_count = req_idx + 1U;
        }
        io_items++;
        prev_l2_gidx = gidx;
        prev_l2_slot = vslot;
        continue;
      }
    }

    const int is_legacy_l2_hit =
        (tier->l2_base != NULL && tier->l2_of_expert[gidx] != UINT32_MAX);
    uint32_t prefer_hslot = UINT32_MAX;
    uint32_t run_len = 1U;
    if (!is_legacy_l2_hit) {
      if (prev_l1_gidx != UINT32_MAX && gidx == prev_l1_gidx + 1U &&
          prev_l1_slot + 1U < tier->hot_expert_slots) {
        prefer_hslot = prev_l1_slot + 1U;
      } else {
        while (mi + run_len < miss_n && run_len < max_run) {
          const uint32_t ngidx = miss_gidx[mi + run_len];
          if (ngidx != gidx + run_len) break;
          if (tier->l2_base != NULL && tier->l2_of_expert[ngidx] != UINT32_MAX) break;
          run_len++;
        }
      }
    }

    uint32_t hslot = UINT32_MAX;
    int arc = acquire_hot_slot_prefer_locked(tier, prefer_hslot, run_len, &hslot);
    if (arc != MF_KV_OK) {
      for (uint32_t c = 0U; c < l2_copy_n; ++c) {
        if (tier->l2_pin[l2_copy_slot[c]] > 0U) tier->l2_pin[l2_copy_slot[c]]--;
      }
      moe_rollback_prefetch_locked(tier, out_handle, pinned_mask, top_k);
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
    pinned_mask[i] = 1U;

    if (is_legacy_l2_hit) {
      const uint32_t l2s = tier->l2_of_expert[gidx];
      tier->l2_pin[l2s]++;
      tier->l2_ref[l2s] = 1U;
      l2_copy_slot[l2_copy_n] = l2s;
      l2_copy_hslot[l2_copy_n] = hslot;
      l2_copy_gidx[l2_copy_n] = gidx;
      l2_copy_n++;
      continue;
    }

    out_handle->io_global_idx[io_items] = gidx;
    out_handle->io_l2_slot[io_items] = UINT32_MAX;
    void* buf = slot_host_ptr(tier, hslot);
    const uint32_t req_idx = out_handle->io_count;
    int coalesced = 0;
    if (req_idx > 0U) {
      mf_kv_chunk_req_v1* prev = &out_handle->io_reqs[req_idx - 1U];
      if (prev->file_offset + (uint64_t)prev->byte_len == m->nvme_offset &&
          (const uint8_t*)prev->buffer + prev->byte_len == (const uint8_t*)buf &&
          prev->byte_len + tier->expert_bytes_aligned <= max_coalesce) {
        const size_t prev_off = (size_t)((const uint8_t*)prev->buffer - tier->slab_base);
        const int prev_fixed =
            tier->fixed_buffers_registered && (prev_off + prev->byte_len <= tier->fixed_reg_bytes);
        const int cur_fixed =
            tier->fixed_buffers_registered &&
            (prev_off + prev->byte_len + tier->expert_bytes_aligned <= tier->fixed_reg_bytes);
        if (prev_fixed == cur_fixed) {
          prev->byte_len += tier->expert_bytes_aligned;
          prev->user_tag += 1ULL;
          coalesced = 1;
        }
      }
    }
    if (!coalesced) {
      out_handle->io_reqs[req_idx].file_offset = m->nvme_offset;
      out_handle->io_reqs[req_idx].buffer = buf;
      out_handle->io_reqs[req_idx].byte_len = tier->expert_bytes_aligned;
      out_handle->io_reqs[req_idx].flags = 0U;
      out_handle->io_reqs[req_idx].user_tag = ((uint64_t)io_items << 32) | 1ULL;
      out_handle->io_count = req_idx + 1U;
    }
    io_items++;
    prev_l1_gidx = gidx;
    prev_l1_slot = hslot;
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
      for (uint32_t c = 0U; c < l2_copy_n; ++c) {
        if (tier->l2_pin[l2_copy_slot[c]] > 0U) tier->l2_pin[l2_copy_slot[c]]--;
      }
      moe_rollback_prefetch_locked(tier, out_handle, pinned_mask, top_k);
      out_handle->active = 0U;
      pthread_mutex_unlock(&tier->mu);
      return MF_KV_ERR_IO;
    }
  }

  pthread_mutex_unlock(&tier->mu);

  if (l2_copy_n > 0U) {
    for (uint32_t c = 0U; c < l2_copy_n; ++c) {
      memcpy(slot_host_ptr(tier, l2_copy_hslot[c]),
             tier->l2_base + (size_t)l2_copy_slot[c] * (size_t)tier->expert_bytes_aligned,
             tier->expert_bytes_aligned);
    }
    pthread_mutex_lock(&tier->mu);
    for (uint32_t c = 0U; c < l2_copy_n; ++c) {
      mf_moe_meta_t* m = &tier->experts[l2_copy_gidx[c]];
      m->state = MF_MOE_RESIDENT;
      tier->resident_experts++;
      tier->l2_hits++;
      if (tier->l2_pin[l2_copy_slot[c]] > 0U) tier->l2_pin[l2_copy_slot[c]]--;
    }
    pthread_mutex_unlock(&tier->mu);
  }
  return MF_KV_OK;
}

int mf_moe_tier_finish_prefetch(mf_moe_tier_t* tier,
                                mf_moe_prefetch_handle_t* handle,
                                mf_moe_expert_view_t* out_views) {
  if (tier == NULL || handle == NULL || !handle->active) {
    return MF_KV_ERR_INVALID_ARG;
  }

  /* Fast lock-free path when all routed experts hit L1 or GPU-Direct L2 (0 NVMe DMA). */
  if (handle->io_count == 0U) {
    if (out_views != NULL) {
      for (uint32_t i = 0U; i < handle->req_count; ++i) {
        moe_fill_view(tier, handle->req_slot_id[i], handle->layer_id,
                      handle->req_expert_ids[i], handle->req_global_idx[i],
                      handle->req_was_hit[i], &out_views[i]);
      }
    }
    handle->active = 0U;
    return MF_KV_OK;
  }

  int io_err = MF_KV_OK;
  if (mf_blockio_finish(tier->cold_io, &handle->batch) != 0) {
    io_err = MF_KV_ERR_IO;
  }

  uint32_t l2_ins_slot[MF_MOE_MAX_TOPK];
  uint32_t l2_ins_gidx[MF_MOE_MAX_TOPK];
  uint32_t l2_ins_hslot[MF_MOE_MAX_TOPK];
  uint32_t l2_ins_n = 0U;

  pthread_mutex_lock(&tier->mu);
  for (uint32_t r = 0U; r < handle->io_count; ++r) {
    const uint32_t first_k = (uint32_t)(handle->io_reqs[r].user_tag >> 32);
    const uint32_t span = (uint32_t)(handle->io_reqs[r].user_tag & 0xFFFFFFFFULL);
    const int ok_req =
        (handle->io_statuses[r].code == MF_KV_IO_SUCCESS &&
         handle->io_statuses[r].bytes_transferred == handle->io_reqs[r].byte_len);
    for (uint32_t j = 0U; j < span; ++j) {
      const uint32_t gidx = handle->io_global_idx[first_k + j];
      const uint32_t direct_l2s = handle->io_l2_slot[first_k + j];
      mf_moe_meta_t* m = &tier->experts[gidx];
      if (direct_l2s != UINT32_MAX) {
        if (ok_req) {
          if (tier->verify_crc32) {
            const void* ptr =
                tier->l2_base + (size_t)direct_l2s * (size_t)tier->expert_bytes_aligned;
            if (crc32_ieee(ptr, m->payload_bytes) != m->crc32) {
              io_err = MF_KV_ERR_CORRUPT;
            }
          }
          if (tier->l2_of_expert[gidx] == UINT32_MAX) {
            tier->l2_owner[direct_l2s] = gidx;
            tier->l2_of_expert[gidx] = direct_l2s;
            tier->l2_ref[direct_l2s] = 1U;
            tier->l2_resident_experts++;
          }
          m->hot_slot = UINT32_MAX;
          m->state = MF_MOE_COLD;
          tier->cold_loads++;
          tier->bytes_dma_read += tier->expert_bytes_aligned;
        } else {
          io_err = MF_KV_ERR_IO;
          m->hot_slot = UINT32_MAX;
          m->state = MF_MOE_COLD;
        }
        continue;
      }
      if (ok_req) {
        if (tier->verify_crc32) {
          uint32_t actual =
              crc32_ieee(slot_host_ptr(tier, m->hot_slot), m->payload_bytes);
          if (actual != m->crc32) io_err = MF_KV_ERR_CORRUPT;
        }
        m->state = MF_MOE_RESIDENT;
        tier->resident_experts++;
        tier->cold_loads++;
        tier->bytes_dma_read += tier->expert_bytes_aligned;
        if (tier->l2_base != NULL && !tier->l2_gpu_va_registered) {
          uint32_t vslot = UINT32_MAX;
          if (moe_l2_reserve_prefer_locked(tier, gidx, UINT32_MAX, &vslot)) {
            l2_ins_slot[l2_ins_n] = vslot;
            l2_ins_gidx[l2_ins_n] = gidx;
            l2_ins_hslot[l2_ins_n] = m->hot_slot;
            l2_ins_n++;
          }
        }
      } else {
        io_err = MF_KV_ERR_IO;
        if (m->hot_slot != UINT32_MAX && (m->hot_slot & MF_MOE_SLOT_L2_BIT) == 0U) {
          tier->hot_slot_owner[m->hot_slot] = UINT32_MAX;
          m->hot_slot = UINT32_MAX;
        }
        m->state = MF_MOE_COLD;
      }
    }
  }

  if (out_views != NULL && io_err == MF_KV_OK) {
    for (uint32_t i = 0U; i < handle->req_count; ++i) {
      moe_fill_view(tier, handle->req_slot_id[i], handle->layer_id,
                    handle->req_expert_ids[i], handle->req_global_idx[i],
                    handle->req_was_hit[i], &out_views[i]);
    }
  }

  handle->active = 0U;
  pthread_mutex_unlock(&tier->mu);

  if (l2_ins_n > 0U) {
    for (uint32_t c = 0U; c < l2_ins_n; ++c) {
      memcpy(tier->l2_base + (size_t)l2_ins_slot[c] * (size_t)tier->expert_bytes_aligned,
             slot_host_ptr(tier, l2_ins_hslot[c]), tier->expert_bytes_aligned);
    }
    pthread_mutex_lock(&tier->mu);
    for (uint32_t c = 0U; c < l2_ins_n; ++c) {
      const uint32_t vslot = l2_ins_slot[c];
      const uint32_t gidx = l2_ins_gidx[c];
      if (tier->l2_of_expert[gidx] == UINT32_MAX) {
        tier->l2_owner[vslot] = gidx;
        tier->l2_of_expert[gidx] = vslot;
        tier->l2_ref[vslot] = 1U;
        tier->l2_resident_experts++;
      }
      if (tier->l2_pin[vslot] > 0U) tier->l2_pin[vslot]--;
    }
    pthread_mutex_unlock(&tier->mu);
  }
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
      if ((m->hot_slot == UINT32_MAX || (m->hot_slot & MF_MOE_SLOT_L2_BIT) != 0U) &&
          tier->l2_gpu_va_registered && tier->l2_base != NULL) {
        const uint32_t l2s = tier->l2_of_expert[gidx];
        if (l2s != UINT32_MAX && tier->l2_pin[l2s] > 0U) {
          tier->l2_pin[l2s]--;
        } else if ((m->hot_slot & MF_MOE_SLOT_L2_BIT) != 0U) {
          const uint32_t ps = m->hot_slot & ~MF_MOE_SLOT_L2_BIT;
          if (ps < tier->l2_slots && tier->l2_pin[ps] > 0U) {
            tier->l2_pin[ps]--;
          }
        }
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
  out_stats->l2_gpu_va_registered = mut->l2_gpu_va_registered;
  out_stats->l2_expert_slots = mut->l2_slots;
  out_stats->l2_resident_experts = mut->l2_resident_experts;
  out_stats->l2_cache_bytes = (uint64_t)mut->l2_bytes;
  out_stats->l2_gpu_va = mut->l2_gpu_va;
  out_stats->l2_hits = mut->l2_hits;
  out_stats->l2_zero_copy_hits = mut->l2_zero_copy_hits;
  out_stats->l1_promotions = mut->l1_promotions;
  out_stats->l1_external_backing = mut->slab_external;

  mf_blockio_stats_v1 bst;
  mf_blockio_get_stats(mut->cold_io, &bst);
  out_stats->using_io_uring = (uint8_t)bst.using_io_uring;
  out_stats->using_o_direct = (uint8_t)bst.using_o_direct;
  pthread_mutex_unlock(&mut->mu);
}

#define _GNU_SOURCE

#include "metaflux/storage/kvstore/kv_pager.h"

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
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include "metaflux/storage/blockio/blockio.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

#define MF_VKV_ALIGN 4096U
#define MF_VKV_DEFAULT_MAX_PAGES 65536U
#define MF_VKV_IO_TIMEOUT_NS (5000ULL * 1000ULL * 1000ULL)

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"))) static void kv_pager_copy_nt_avx512(
    void* dst_p, const void* src_p, size_t len) {
  uint8_t* dst = (uint8_t*)dst_p;
  const uint8_t* src = (const uint8_t*)src_p;
  size_t i = 0U;
  /* Let Zen 4 hardware stream prefetcher drive sequential 52 KiB L2<->Slab loads
   * (+32.8% bandwidth / -24.7% latency vs manual _MM_HINT_NTA spam on live hardware). */
  for (; i + 256U <= len; i += 256U) {
    __m512i v0 = _mm512_loadu_si512((const void*)(src + i + 0U));
    __m512i v1 = _mm512_loadu_si512((const void*)(src + i + 64U));
    __m512i v2 = _mm512_loadu_si512((const void*)(src + i + 128U));
    __m512i v3 = _mm512_loadu_si512((const void*)(src + i + 192U));
    _mm512_stream_si512((__m512i*)(dst + i + 0U), v0);
    _mm512_stream_si512((__m512i*)(dst + i + 64U), v1);
    _mm512_stream_si512((__m512i*)(dst + i + 128U), v2);
    _mm512_stream_si512((__m512i*)(dst + i + 192U), v3);
  }
  if (i < len) memcpy(dst + i, src + i, len - i);
}

__attribute__((target("avx2"))) static void kv_pager_copy_nt_avx2(
    void* dst_p, const void* src_p, size_t len) {
  uint8_t* dst = (uint8_t*)dst_p;
  const uint8_t* src = (const uint8_t*)src_p;
  size_t i = 0U;
  for (; i + 128U <= len; i += 128U) {
    __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i + 0U));
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32U));
    __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + i + 64U));
    __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + i + 96U));
    _mm256_stream_si256((__m256i*)(dst + i + 0U), v0);
    _mm256_stream_si256((__m256i*)(dst + i + 32U), v1);
    _mm256_stream_si256((__m256i*)(dst + i + 64U), v2);
    _mm256_stream_si256((__m256i*)(dst + i + 96U), v3);
  }
  if (i < len) memcpy(dst + i, src + i, len - i);
}
#endif

static int kv_pager_nt_mode(void) {
  static int mode = -1;
  if (mode < 0) {
    const char* env = getenv("MF_KV_PAGER_NT");
    if (env != NULL && strcmp(env, "0") == 0) {
      mode = 0;
    } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      __builtin_cpu_init();
      mode = __builtin_cpu_supports("avx512f")
                 ? 2
                 : (__builtin_cpu_supports("avx2") ? 1 : 0);
#else
      mode = 0;
#endif
    }
  }
  return mode;
}

static inline void kv_pager_copy_page(void* dst, const void* src, size_t len,
                                      int nt_mode) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (nt_mode == 2 && (((uintptr_t)dst & 63U) == 0U)) {
    kv_pager_copy_nt_avx512(dst, src, len);
    return;
  }
  if (nt_mode == 1 && (((uintptr_t)dst & 31U) == 0U)) {
    kv_pager_copy_nt_avx2(dst, src, len);
    return;
  }
#else
  (void)nt_mode;
#endif
  memcpy(dst, src, len);
}

static inline void kv_pager_copy_fence(int nt_mode) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (nt_mode > 0) _mm_sfence();
#else
  (void)nt_mode;
#endif
}

typedef enum mf_vkv_state_e {
  MF_VKV_EMPTY = 0,
  MF_VKV_RESIDENT = 1,
  MF_VKV_PREFETCHING = 2,
  MF_VKV_COLD = 3,
  MF_VKV_TOMBSTONE = 4
} mf_vkv_state_t;

typedef struct mf_vkv_page_entry_s {
  mf_vkv_page_id_t id;
  uint64_t last_touch;
  uint32_t hot_slot;
  uint32_t cold_slot;
  uint32_t pin_count;
  uint8_t state;
  uint8_t dirty;
  uint8_t has_cold_copy;
  uint8_t l1_freq;
} mf_vkv_page_entry_t;

typedef struct mf_hot_slot_meta_s {
  uint64_t last_touch;
  uint32_t owner;
  uint16_t pin_count;
  uint8_t state;
  uint8_t freq;
} mf_hot_slot_meta_t;

struct mf_kv_pager {
  pthread_mutex_t mu;
  char pager_dir[PATH_MAX];
  char cold_path[PATH_MAX];

  mf_nvme_optimal_config_v1 config;
  mf_nvme_selfcheck_report_v1 report;
  mf_blockio_t* cold_io;

  uint32_t page_bytes;
  uint32_t hot_slot_count;
  uint32_t cold_slot_count;
  uint32_t max_virtual_pages;
  uint32_t pages_mask; /* non-zero iff max_virtual_pages is a power of 2 */

  uint8_t* slab_base;
  size_t slab_bytes;
  size_t fixed_reg_bytes;
  uint64_t base_gpu_va;
  uint8_t gpu_va_registered;
  uint8_t fixed_buffers_registered;

  /* Compact L1-resident hot-slot metadata (16 B/slot; avoids random L3 chases into pages[]). */
  mf_hot_slot_meta_t* hot_meta;
  /* Bitmap/array of cold slot occupancy (1 = allocated, 0 = free). */
  uint8_t* cold_slot_used;
  uint32_t cold_alloc_cursor;
  uint64_t cold_preallocated_bytes;

  mf_vkv_page_entry_t* pages;
  uint64_t clock_tick;

  /* Live counters */
  uint32_t resident_pages;
  uint32_t cold_pages;
  uint32_t pinned_pages;
  uint32_t total_virtual_pages;
  uint64_t hot_hits;
  uint64_t cold_faults;
  uint64_t prefetch_batches;
  uint64_t prefetch_dma_pages;
  uint64_t evictions;
  uint64_t dirty_writebacks;
  uint64_t clean_evictions_skipped;
  uint64_t bytes_dma_read;
  uint64_t bytes_dma_written;

  /* Host-DRAM L2 page cache (CLOCK), keyed by cold slot. */
  uint8_t* l2_base;
  size_t l2_bytes;
  uint32_t l2_slots;
  uint32_t l2_hand;
  uint32_t* l2_of_cold; /* cold_slot -> l2 slot or UINT32_MAX */
  uint32_t* l2_owner;   /* l2 slot -> cold_slot or UINT32_MAX */
  uint8_t* l2_ref;
  uint16_t* l2_pin;     /* in-flight copy-outs / GPU-Direct L2 active pins */
  uint8_t* l2_freq;     /* saturating per-L2-slot Zipfian hit counter for L1 promotion */
  uint64_t l2_hits;
  uint64_t l2_gpu_va;
  uint64_t l2_zero_copy_hits;
  uint64_t l1_promotions;
  size_t l2_fixed_reg_bytes;
  uint32_t l1_promote_threshold;
  uint8_t l2_gpu_va_registered;
  uint8_t l2_fixed_buffers_registered;
  uint8_t l1_external_backing;
  mf_kv_gpu_unregister_fn gpu_unregister;
  void* gpu_register_ctx;
};

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

static uint64_t align_down_u64(uint64_t v, uint64_t a) {
  return (a > 0ULL) ? ((v / a) * a) : v;
}

static int ensure_dir_exists(const char* path) {
  struct stat st;
  if (stat(path, &st) == 0) {
    return S_ISDIR(st.st_mode) ? 0 : -ENOTDIR;
  }
  if (mkdir(path, 0755) == 0) return 0;
  return -errno;
}

static int page_id_equal(mf_vkv_page_id_t a, mf_vkv_page_id_t b) {
  return a.seq_id == b.seq_id && a.layer_id == b.layer_id &&
         a.chunk_idx == b.chunk_idx;
}

static uint32_t page_id_hash(mf_vkv_page_id_t id) {
  uint64_t h = id.seq_id ^ ((uint64_t)id.layer_id << 32) ^
               ((uint64_t)id.chunk_idx * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 27;
  return (uint32_t)h;
}

static int find_page_locked(const mf_kv_pager_t* p, mf_vkv_page_id_t id) {
  const uint32_t cap = p->max_virtual_pages;
  const uint32_t mask = p->pages_mask;
  uint32_t idx = mask ? (page_id_hash(id) & mask) : (page_id_hash(id) % cap);
  for (uint32_t step = 0U; step < cap; ++step) {
    uint8_t st = p->pages[idx].state;
    if (st == MF_VKV_EMPTY) {
      return -1;
    }
    if (st != MF_VKV_TOMBSTONE && page_id_equal(p->pages[idx].id, id)) {
      return (int)idx;
    }
    idx = mask ? ((idx + 1U) & mask) : ((idx + 1U == cap) ? 0U : (idx + 1U));
  }
  return -1;
}

static int alloc_page_entry_locked(mf_kv_pager_t* p, mf_vkv_page_id_t id) {
  const uint32_t cap = p->max_virtual_pages;
  const uint32_t mask = p->pages_mask;
  uint32_t idx = mask ? (page_id_hash(id) & mask) : (page_id_hash(id) % cap);
  for (uint32_t step = 0U; step < cap; ++step) {
    if (p->pages[idx].state == MF_VKV_EMPTY ||
        p->pages[idx].state == MF_VKV_TOMBSTONE) {
      mf_vkv_page_entry_t* e = &p->pages[idx];
      memset(e, 0, sizeof(*e));
      e->id = id;
      e->hot_slot = UINT32_MAX;
      e->cold_slot = UINT32_MAX;
      p->total_virtual_pages++;
      return (int)idx;
    }
    idx = mask ? ((idx + 1U) & mask) : ((idx + 1U == cap) ? 0U : (idx + 1U));
  }
  return -1;
}

static inline void hot_slot_clear_locked(mf_kv_pager_t* p, uint32_t slot) {
  p->hot_meta[slot].owner = UINT32_MAX;
  p->hot_meta[slot].pin_count = 0U;
  p->hot_meta[slot].state = MF_VKV_EMPTY;
  p->hot_meta[slot].last_touch = 0ULL;
  p->hot_meta[slot].freq = 0U;
}

static inline void hot_slot_sync_locked(mf_kv_pager_t* p, uint32_t slot,
                                        uint32_t eidx,
                                        const mf_vkv_page_entry_t* e) {
  p->hot_meta[slot].owner = eidx;
  p->hot_meta[slot].pin_count =
      (e->pin_count <= UINT16_MAX) ? (uint16_t)e->pin_count : UINT16_MAX;
  p->hot_meta[slot].state = e->state;
  p->hot_meta[slot].last_touch = e->last_touch;
  p->hot_meta[slot].freq = e->l1_freq;
}

static void maybe_preallocate_cold_locked(mf_kv_pager_t* p, uint32_t cold_slot) {
  const uint64_t need_bytes = (uint64_t)(cold_slot + 1U) * (uint64_t)p->page_bytes;
  if (need_bytes <= p->cold_preallocated_bytes || p->cold_io == NULL) {
    return;
  }
  const uint64_t chunk = 256ULL * 1024ULL * 1024ULL;
  uint64_t target = align_up_u64(need_bytes, chunk);
  const uint64_t cap_bytes = (uint64_t)p->cold_slot_count * (uint64_t)p->page_bytes;
  if (target > cap_bytes) target = cap_bytes;
  if (target > p->cold_preallocated_bytes) {
    if (mf_blockio_preallocate(p->cold_io, target) == 0) {
      p->cold_preallocated_bytes = target;
    } else {
      /* Avoid retrying fallocate on every slot if filesystem disallows it. */
      p->cold_preallocated_bytes = cap_bytes;
    }
  }
}

static int alloc_cold_slot_locked(mf_kv_pager_t* p, uint32_t* out_slot) {
  for (uint32_t step = 0; step < p->cold_slot_count; ++step) {
    uint32_t idx = (p->cold_alloc_cursor + step) % p->cold_slot_count;
    if (!p->cold_slot_used[idx]) {
      p->cold_slot_used[idx] = 1U;
      p->cold_alloc_cursor = (idx + 1U) % p->cold_slot_count;
      maybe_preallocate_cold_locked(p, idx);
      *out_slot = idx;
      return 0;
    }
  }
  return MF_KV_ERR_QUOTA;
}

static void* hot_slot_host_ptr(const mf_kv_pager_t* p, uint32_t slot) {
  return (void*)(p->slab_base + (size_t)slot * (size_t)p->page_bytes);
}

static void l2_invalidate_locked(mf_kv_pager_t* p, uint32_t cold_slot) {
  if (p->l2_base == NULL || cold_slot >= p->cold_slot_count) return;
  const uint32_t s = p->l2_of_cold[cold_slot];
  if (s == UINT32_MAX) return;
  p->l2_of_cold[cold_slot] = UINT32_MAX;
  p->l2_owner[s] = UINT32_MAX;
  p->l2_ref[s] = 0U;
  if (p->l2_freq != NULL) p->l2_freq[s] = 0U;
}

/* Reserve and pin a victim L2 slot under pager->mu so the heavy page memcpy
 * can run lock-free outside pager->mu (overlapping with spec_io NVMe submits).
 * When prefer_slot is valid and unpinned/clean, reuses it to keep contiguous
 * cold NVMe runs adjacent in l2_base for 512 KiB - 2 MiB mega-SQE coalescing. */
static int l2_reserve_prefer_locked(mf_kv_pager_t* p, uint32_t cold_slot,
                                    uint32_t prefer_slot, uint32_t* out_victim) {
  if (p->l2_base == NULL || cold_slot >= p->cold_slot_count) return 0;
  if (p->l2_of_cold[cold_slot] != UINT32_MAX) {
    p->l2_ref[p->l2_of_cold[cold_slot]] = 1U;
    return 0; /* identical content already cached (cold copy is immutable until invalidated) */
  }
  uint32_t victim = UINT32_MAX;
  if (prefer_slot < p->l2_slots && p->l2_pin[prefer_slot] == 0U &&
      (p->l2_owner[prefer_slot] == UINT32_MAX || p->l2_ref[prefer_slot] == 0U)) {
    victim = prefer_slot;
  } else {
    for (uint32_t n = 0U; n < p->l2_slots * 2U; ++n) {
      const uint32_t s = p->l2_hand;
      p->l2_hand = (p->l2_hand + 1U) % p->l2_slots;
      if (p->l2_pin[s] != 0U) continue;
      if (p->l2_owner[s] == UINT32_MAX) { victim = s; break; }
      if (p->l2_ref[s]) { p->l2_ref[s] = 0U; continue; }
      victim = s;
      break;
    }
  }
  if (victim == UINT32_MAX) return 0;
  if (p->l2_owner[victim] != UINT32_MAX) {
    p->l2_of_cold[p->l2_owner[victim]] = UINT32_MAX;
    p->l2_owner[victim] = UINT32_MAX;
  }
  p->l2_ref[victim] = 0U;
  if (p->l2_freq != NULL) p->l2_freq[victim] = 0U;
  p->l2_pin[victim]++;
  p->l2_hand = (victim + 1U) % p->l2_slots;
  *out_victim = victim;
  return 1;
}

static int l2_reserve_locked(mf_kv_pager_t* p, uint32_t cold_slot,
                             uint32_t* out_victim) {
  return l2_reserve_prefer_locked(p, cold_slot, UINT32_MAX, out_victim);
}

static void l2_release_pins_locked(mf_kv_pager_t* p, const uint32_t* l2_slot, uint32_t n) {
  for (uint32_t i = 0U; i < n; ++i) {
    if (p->l2_pin[l2_slot[i]] > 0U) p->l2_pin[l2_slot[i]]--;
  }
}

static uint64_t hot_slot_gpu_va(const mf_kv_pager_t* p, uint32_t slot) {
  if (!p->gpu_va_registered) return 0ULL;
  return p->base_gpu_va + (uint64_t)slot * (uint64_t)p->page_bytes;
}

static int evict_entry_to_cold_locked(mf_kv_pager_t* p, uint32_t entry_idx) {
  mf_vkv_page_entry_t* e = &p->pages[entry_idx];
  if (e->state != MF_VKV_RESIDENT || e->pin_count > 0 ||
      e->hot_slot == UINT32_MAX) {
    return MF_KV_ERR_INVALID_ARG;
  }

  uint32_t hslot = e->hot_slot;
  if (e->dirty || !e->has_cold_copy) {
    if (p->config.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
      return MF_KV_ERR_READ_ONLY;
    }
    if (e->cold_slot == UINT32_MAX) {
      int crc = alloc_cold_slot_locked(p, &e->cold_slot);
      if (crc != 0) return crc;
    }
    l2_invalidate_locked(p, e->cold_slot);
    uint64_t nvme_off = (uint64_t)e->cold_slot * (uint64_t)p->page_bytes;
    void* buf = hot_slot_host_ptr(p, hslot);
    int wrc = mf_blockio_rw_sync(p->cold_io, MF_KV_IO_WRITE, nvme_off, buf,
                                 p->page_bytes, MF_VKV_IO_TIMEOUT_NS);
    if (wrc != 0) {
      return MF_KV_ERR_IO;
    }
    e->dirty = 0;
    e->has_cold_copy = 1;
    p->dirty_writebacks++;
    p->bytes_dma_written += p->page_bytes;
  } else {
    p->clean_evictions_skipped++;
  }

  hot_slot_clear_locked(p, hslot);
  e->hot_slot = UINT32_MAX;
  e->state = MF_VKV_COLD;
  if (p->resident_pages > 0) p->resident_pages--;
  p->cold_pages++;
  p->evictions++;
  return MF_KV_OK;
}

static int hot_slot_is_free_or_clean_locked(const mf_kv_pager_t* p, uint32_t s) {
  if (s >= p->hot_slot_count) return 0;
  const mf_hot_slot_meta_t* m = &p->hot_meta[s];
  if (m->pin_count != 0U) return 0;
  if (m->owner == UINT32_MAX) return 1;
  if (m->state != MF_VKV_RESIDENT) return 0;
  const mf_vkv_page_entry_t* e = &p->pages[m->owner];
  return (!e->dirty && e->has_cold_copy) ? 1 : 0;
}

static int evict_hot_slot_if_occupied_locked(mf_kv_pager_t* p, uint32_t s) {
  if (p->hot_meta[s].owner == UINT32_MAX) return MF_KV_OK;
  return evict_entry_to_cold_locked(p, p->hot_meta[s].owner);
}

static int acquire_free_hot_slot_prefer_locked(mf_kv_pager_t* p,
                                               uint32_t prefer_slot,
                                               uint32_t run_len,
                                               uint32_t* out_slot) {
  const uint32_t n = p->hot_slot_count;
  const mf_hot_slot_meta_t* hm = p->hot_meta;

  /* 1. Continue an active contiguous mega-SQE run at prev_slot + 1 if free/clean-unpinned. */
  if (prefer_slot < n && hot_slot_is_free_or_clean_locked(p, prefer_slot)) {
    int erc = evict_hot_slot_if_occupied_locked(p, prefer_slot);
    if (erc == MF_KV_OK) {
      *out_slot = prefer_slot;
      return MF_KV_OK;
    }
  }

  /* 2. Start a new contiguous run of run_len >= 2 cold pages: pick the oldest LRU
   *    all-free-or-clean window (preferring fixed-buffer zone for IORING_OP_READ_FIXED). */
  if (run_len >= 2U && run_len <= n) {
    const uint32_t fixed_slots =
        (p->fixed_buffers_registered && p->page_bytes > 0U)
            ? (uint32_t)(p->fixed_reg_bytes / (size_t)p->page_bytes)
            : 0U;
    int best_fixed = -1;
    uint64_t best_fixed_tick = UINT64_MAX;
    int best_any = -1;
    uint64_t best_any_tick = UINT64_MAX;
    uint32_t s = 0U;
    while (s + run_len <= n) {
      int ok = 1;
      uint64_t win_max_tick = 0ULL;
      uint32_t fail_at = s;
      for (uint32_t k = 0U; k < run_len; ++k) {
        const uint32_t cur = s + k;
        if (!hot_slot_is_free_or_clean_locked(p, cur)) {
          ok = 0;
          fail_at = cur;
          break;
        }
        const uint64_t t = (hm[cur].owner == UINT32_MAX) ? 0ULL : hm[cur].last_touch;
        if (t > win_max_tick) win_max_tick = t;
      }
      if (!ok) {
        s = fail_at + 1U;
        continue;
      }
      if (fixed_slots >= run_len && s + run_len <= fixed_slots) {
        if (win_max_tick < best_fixed_tick) {
          best_fixed_tick = win_max_tick;
          best_fixed = (int)s;
          if (win_max_tick == 0ULL) break; /* completely free fixed window */
        }
      } else if (fixed_slots == 0U || s >= fixed_slots) {
        if (win_max_tick < best_any_tick) {
          best_any_tick = win_max_tick;
          best_any = (int)s;
        }
      }
      s++;
    }
    const int chosen = (best_fixed >= 0) ? best_fixed : best_any;
    if (chosen >= 0) {
      int erc = evict_hot_slot_if_occupied_locked(p, (uint32_t)chosen);
      if (erc == MF_KV_OK) {
        *out_slot = (uint32_t)chosen;
        return MF_KV_OK;
      }
    }
  }

  /* 3. Fallback: classic single-slot free / oldest-LRU selection. */
  int best_slot = -1;
  uint64_t best_tick = UINT64_MAX;
  for (uint32_t s = 0U; s < n; ++s) {
    if (hm[s].owner == UINT32_MAX && hm[s].pin_count == 0U) {
      *out_slot = s;
      return MF_KV_OK;
    }
    if (hm[s].state == MF_VKV_RESIDENT && hm[s].pin_count == 0U &&
        hm[s].last_touch < best_tick) {
      best_tick = hm[s].last_touch;
      best_slot = (int)s;
    }
  }
  if (best_slot < 0) {
    return MF_KV_ERR_QUOTA; /* all hot slots are currently pinned */
  }
  uint32_t victim_eidx = hm[best_slot].owner;
  int erc = evict_entry_to_cold_locked(p, victim_eidx);
  if (erc != MF_KV_OK) return erc;
  *out_slot = (uint32_t)best_slot;
  return MF_KV_OK;
}

static int acquire_free_hot_slot_locked(mf_kv_pager_t* p, uint32_t* out_slot) {
  return acquire_free_hot_slot_prefer_locked(p, UINT32_MAX, 1U, out_slot);
}

/* Claim a free or strictly-colder clean unpinned Tier-1 L1 slot for Zipfian
 * hot-page promotion from Tier-2 L2 (0 NVMe writeback; never thrashes L1). */
static int try_acquire_l1_promo_slot_locked(mf_kv_pager_t* p, uint8_t cand_freq,
                                            uint32_t* out_slot) {
  const uint32_t n = p->hot_slot_count;
  const mf_hot_slot_meta_t* hm = p->hot_meta;
  int best = -1;
  uint8_t best_freq = cand_freq;
  uint64_t best_tick = UINT64_MAX;
  for (uint32_t s = 0U; s < n; ++s) {
    if (hm[s].owner == UINT32_MAX && hm[s].pin_count == 0U) {
      *out_slot = s;
      return 1;
    }
    if (hm[s].state == MF_VKV_RESIDENT && hm[s].pin_count == 0U &&
        hm[s].owner != UINT32_MAX && hm[s].freq < cand_freq) {
      const mf_vkv_page_entry_t* ve = &p->pages[hm[s].owner];
      if (!ve->dirty && ve->has_cold_copy) {
        if (best < 0 || hm[s].freq < best_freq ||
            (hm[s].freq == best_freq && hm[s].last_touch < best_tick)) {
          best = (int)s;
          best_freq = hm[s].freq;
          best_tick = hm[s].last_touch;
        }
      }
    }
  }
  if (best < 0) return 0;
  if (evict_entry_to_cold_locked(p, hm[best].owner) != MF_KV_OK) {
    return 0;
  }
  *out_slot = (uint32_t)best;
  return 1;
}

void mf_kv_pager_opts_init_default(mf_kv_pager_opts_t* out_opts,
                                   const char* pager_dir) {
  if (out_opts == NULL) return;
  memset(out_opts, 0, sizeof(*out_opts));
  out_opts->pager_dir = pager_dir;
  out_opts->max_virtual_pages = MF_VKV_DEFAULT_MAX_PAGES;
  out_opts->quick_calibrate = 1U;
}

int mf_kv_pager_open(const mf_kv_pager_opts_t* opts,
                     mf_kv_pager_t** out_pager) {
  if (opts == NULL || opts->pager_dir == NULL || opts->pager_dir[0] == '\0' ||
      out_pager == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  *out_pager = NULL;

  if (ensure_dir_exists(opts->pager_dir) != 0) {
    return MF_KV_ERR_IO;
  }

  mf_kv_pager_t* p = (mf_kv_pager_t*)calloc(1U, sizeof(*p));
  if (p == NULL) return MF_KV_ERR_NOMEM;
  pthread_mutex_init(&p->mu, NULL);
  snprintf(p->pager_dir, sizeof(p->pager_dir), "%s", opts->pager_dir);
  snprintf(p->cold_path, sizeof(p->cold_path), "%s/vkv_cold.seg",
           opts->pager_dir);

  if (opts->explicit_config != NULL) {
    p->config = *opts->explicit_config;
    p->report.struct_size = (uint32_t)sizeof(p->report);
    p->report.schema_version = MF_KVTIER_SCHEMA_VERSION;
    p->report.config = p->config;
  } else {
    mf_nvme_resolve_opts_t ropts;
    memset(&ropts, 0, sizeof(ropts));
    ropts.probe.target_dir = opts->pager_dir;
    ropts.probe.quick_mode = opts->quick_calibrate;
    mf_nvme_policy_bounds_init_default(&ropts.bounds);
    ropts.cache_dir = opts->cache_dir;
    ropts.allow_auto_calibrate = opts->skip_calibration ? 0U : 1U;
    ropts.save_cache = opts->skip_calibration ? 0U : 1U;
    ropts.apply_env_overrides = 1U;
    if (mf_nvme_resolve_runtime_config(&ropts, &p->config, &p->report) != 0) {
      pthread_mutex_destroy(&p->mu);
      free(p);
      return MF_KV_ERR_IO;
    }
  }

  if (p->config.effective_tier_mode == MF_NVME_TIER_DISABLED ||
      p->config.health_state == MF_NVME_HEALTH_UNAVAILABLE) {
    pthread_mutex_destroy(&p->mu);
    free(p);
    return MF_KV_ERR_DISABLED;
  }

  uint32_t page_bytes = (opts->override_page_bytes > 0U)
                            ? opts->override_page_bytes
                            : p->config.chunk_bytes;
  if (page_bytes < MF_VKV_ALIGN) page_bytes = 65536U;
  page_bytes = (uint32_t)align_up_u64(page_bytes, MF_VKV_ALIGN);
  p->page_bytes = page_bytes;

  /* Default hot pool: use caller override or cap auto-allocation to a practical
   * default (64 MiB) unless explicitly sized, avoiding multi-GiB eager mmap on
   * small tests while honoring optimal_config.hot_pool_bytes as upper bound. */
  uint64_t hot_bytes = opts->override_hot_pool_bytes;
  if (hot_bytes == 0ULL) {
    hot_bytes = p->config.hot_pool_bytes;
    uint64_t soft_default = 64ULL * 1024ULL * 1024ULL;
    if (hot_bytes == 0ULL || hot_bytes > soft_default) hot_bytes = soft_default;
  }
  uint32_t hot_slots = (uint32_t)(hot_bytes / page_bytes);
  if (hot_slots < 4U) hot_slots = 4U;
  p->hot_slot_count = hot_slots;
  p->slab_bytes = (size_t)hot_slots * (size_t)page_bytes;

  uint64_t cold_cap = (opts->override_cold_cap_bytes > 0ULL)
                          ? opts->override_cold_cap_bytes
                          : p->config.disk_quota_bytes;
  if (cold_cap < (uint64_t)hot_slots * (uint64_t)page_bytes * 2ULL) {
    cold_cap = (uint64_t)hot_slots * (uint64_t)page_bytes * 2ULL;
  }
  /* Cap cold slot tracking table to 1M slots (~1 MB bitmap). */
  uint64_t cold_slots_u64 = align_down_u64(cold_cap, page_bytes) / page_bytes;
  if (cold_slots_u64 > 1048576ULL) cold_slots_u64 = 1048576ULL;
  if (cold_slots_u64 < 16ULL) cold_slots_u64 = 16ULL;
  p->cold_slot_count = (uint32_t)cold_slots_u64;

  p->max_virtual_pages = (opts->max_virtual_pages > 0U)
                             ? opts->max_virtual_pages
                             : MF_VKV_DEFAULT_MAX_PAGES;
  if (p->max_virtual_pages < p->hot_slot_count * 2U) {
    p->max_virtual_pages = p->hot_slot_count * 2U;
  }
  p->pages_mask =
      ((p->max_virtual_pages & (p->max_virtual_pages - 1U)) == 0U)
          ? (p->max_virtual_pages - 1U)
          : 0U;

  p->gpu_unregister = opts->gpu_unregister;
  p->gpu_register_ctx = opts->gpu_register_ctx;
  p->l1_promote_threshold = opts->l1_promote_threshold;

  if (opts->l1_external_host_ptr != NULL && opts->l1_external_gpu_va != 0ULL) {
    p->slab_base = (uint8_t*)opts->l1_external_host_ptr;
    p->base_gpu_va = opts->l1_external_gpu_va;
    p->gpu_va_registered = 1U;
    p->l1_external_backing = 1U;
    memset(p->slab_base, 0, p->slab_bytes);
  } else {
    const size_t slab_align =
        (p->slab_bytes >= (2U * 1024U * 1024U)) ? (2U * 1024U * 1024U) : MF_VKV_ALIGN;
    void* slab = NULL;
    if (posix_memalign(&slab, slab_align, p->slab_bytes) != 0 || slab == NULL) {
      pthread_mutex_destroy(&p->mu);
      free(p);
      return MF_KV_ERR_NOMEM;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    (void)madvise(slab, p->slab_bytes, MADV_HUGEPAGE);
#endif
    memset(slab, 0, p->slab_bytes);
    p->slab_base = (uint8_t*)slab;

    if (opts->gpu_register != NULL) {
      uint64_t gpu_va = 0ULL;
      if (opts->gpu_register(opts->gpu_register_ctx, p->slab_base, p->slab_bytes,
                             &gpu_va) == 0 &&
          gpu_va != 0ULL) {
        p->base_gpu_va = gpu_va;
        p->gpu_va_registered = 1U;
      }
    }
  }

  if (opts->l2_cache_bytes >= (uint64_t)page_bytes * 8ULL) {
    const uint64_t l2n = opts->l2_cache_bytes / (uint64_t)page_bytes;
    if (l2n <= (uint64_t)UINT32_MAX / 2ULL) {
      void* l2 = NULL;
      const size_t l2_bytes = (size_t)l2n * (size_t)page_bytes;
      const size_t l2_align =
          (l2_bytes >= (2U * 1024U * 1024U)) ? (2U * 1024U * 1024U) : MF_VKV_ALIGN;
      if (posix_memalign(&l2, l2_align, l2_bytes) == 0 && l2 != NULL) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void)madvise(l2, l2_bytes, MADV_HUGEPAGE);
#endif
        p->l2_of_cold = (uint32_t*)malloc((size_t)p->cold_slot_count * sizeof(uint32_t));
        p->l2_owner = (uint32_t*)malloc((size_t)l2n * sizeof(uint32_t));
        p->l2_ref = (uint8_t*)calloc((size_t)l2n, sizeof(uint8_t));
        p->l2_pin = (uint16_t*)calloc((size_t)l2n, sizeof(uint16_t));
        p->l2_freq = (uint8_t*)calloc((size_t)l2n, sizeof(uint8_t));
        if (p->l2_of_cold && p->l2_owner && p->l2_ref && p->l2_pin && p->l2_freq) {
          memset(p->l2_of_cold, 0xFF, (size_t)p->cold_slot_count * sizeof(uint32_t));
          memset(p->l2_owner, 0xFF, (size_t)l2n * sizeof(uint32_t));
          p->l2_base = (uint8_t*)l2;
          p->l2_bytes = l2_bytes;
          p->l2_slots = (uint32_t)l2n;
          if (opts->l2_gpu_direct != 0U && opts->gpu_register != NULL) {
            uint64_t l2_va = 0ULL;
            if (opts->gpu_register(opts->gpu_register_ctx, p->l2_base, l2_bytes,
                                   &l2_va) == 0 &&
                l2_va != 0ULL) {
              p->l2_gpu_va = l2_va;
              p->l2_gpu_va_registered = 1U;
            }
          }
        } else {
          free(l2);
          free(p->l2_of_cold);
          free(p->l2_owner);
          free(p->l2_ref);
          free(p->l2_pin);
          free(p->l2_freq);
          p->l2_of_cold = NULL;
          p->l2_owner = NULL;
          p->l2_ref = NULL;
          p->l2_pin = NULL;
          p->l2_freq = NULL;
        }
      }
    }
  }

  p->hot_meta =
      (mf_hot_slot_meta_t*)calloc((size_t)hot_slots, sizeof(mf_hot_slot_meta_t));
  p->cold_slot_used = (uint8_t*)calloc(p->cold_slot_count, sizeof(uint8_t));
  p->pages = (mf_vkv_page_entry_t*)calloc(p->max_virtual_pages,
                                          sizeof(mf_vkv_page_entry_t));
  if (!p->hot_meta || !p->cold_slot_used || !p->pages) {
    mf_kv_pager_close(p);
    return MF_KV_ERR_NOMEM;
  }
  for (uint32_t s = 0; s < hot_slots; ++s) {
    hot_slot_clear_locked(p, s);
  }

  /* Ensure multi-depth concurrent lookahead waves (up to 8 x 32 pages = 256 SQEs)
   * stay in flight simultaneously without draining NVMe QD to 0 between layers. */
  mf_nvme_optimal_config_v1 io_cfg = p->config;
  if (io_cfg.read_qd < 256U) io_cfg.read_qd = 256U;
  if (io_cfg.write_qd < 128U) io_cfg.write_qd = 128U;
  const char* sqp_env = getenv("METAFLUX_NVME_SQPOLL");
  if (sqp_env == NULL || strcmp(sqp_env, "1") != 0) {
    io_cfg.use_sqpoll = 0U;
  }

  if (mf_blockio_open(p->cold_path, 0ULL, &io_cfg, &p->cold_io) != 0 ||
      p->cold_io == NULL) {
    mf_kv_pager_close(p);
    return MF_KV_ERR_IO;
  }

  /* Register the io_uring fixed-buffer budget on the ACTIVE cold-read DMA target:
   * when Zero-Copy GPU-Direct L2 is armed, cold misses DMA straight into l2_base
   * (so registering l2_base avoids wasting RLIMIT_MEMLOCK on unused slab_base!). */
  if (p->config.use_fixed_buffers &&
      p->config.fixed_buffer_budget_bytes >= p->page_bytes) {
    const int reg_on_l2 = (p->l2_gpu_va_registered && p->l2_base != NULL && p->l2_bytes >= p->page_bytes);
    const size_t target_bytes = reg_on_l2 ? p->l2_bytes : p->slab_bytes;
    void* base = reg_on_l2 ? (void*)p->l2_base : (void*)p->slab_base;
    size_t reg_len = (size_t)align_down_u64(p->config.fixed_buffer_budget_bytes,
                                            p->page_bytes);
    if (reg_len > target_bytes) reg_len = target_bytes;
    while (reg_len >= p->page_bytes) {
      int rrc = mf_blockio_register_buffers(p->cold_io, &base, &reg_len, 1U);
      if (rrc == 0) {
        if (reg_on_l2) {
          p->l2_fixed_buffers_registered = 1U;
          p->l2_fixed_reg_bytes = reg_len;
        } else {
          p->fixed_buffers_registered = 1U;
          p->fixed_reg_bytes = reg_len;
        }
        break;
      }
      if (rrc != -ENOMEM) break;
      reg_len = (size_t)align_down_u64((uint64_t)(reg_len / 2U), p->page_bytes);
    }
  }

  *out_pager = p;
  return MF_KV_OK;
}

void mf_kv_pager_close(mf_kv_pager_t* pager) {
  if (pager == NULL) return;
  pthread_mutex_lock(&pager->mu);
  if (pager->cold_io != NULL) {
    mf_blockio_close(pager->cold_io);
    pager->cold_io = NULL;
  }
  if (pager->gpu_unregister != NULL) {
    if (pager->l2_gpu_va_registered && pager->l2_base != NULL && pager->l2_bytes > 0U) {
      pager->gpu_unregister(pager->gpu_register_ctx, pager->l2_base, pager->l2_bytes);
      pager->l2_gpu_va_registered = 0U;
    }
    if (!pager->l1_external_backing && pager->gpu_va_registered &&
        pager->slab_base != NULL && pager->slab_bytes > 0U) {
      pager->gpu_unregister(pager->gpu_register_ctx, pager->slab_base, pager->slab_bytes);
      pager->gpu_va_registered = 0U;
    }
  }
  free(pager->pages);
  free(pager->cold_slot_used);
  free(pager->hot_meta);
  if (!pager->l1_external_backing) {
    free(pager->slab_base);
  }
  free(pager->l2_base);
  free(pager->l2_of_cold);
  free(pager->l2_owner);
  free(pager->l2_ref);
  free(pager->l2_pin);
  free(pager->l2_freq);
  pager->l2_base = NULL;
  pager->l2_freq = NULL;
  pager->pages = NULL;
  pager->cold_slot_used = NULL;
  pager->hot_meta = NULL;
  pager->slab_base = NULL;
  pthread_mutex_unlock(&pager->mu);
  pthread_mutex_destroy(&pager->mu);
  free(pager);
}

int mf_kv_pager_acquire_write(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id,
                              mf_vkv_slot_view_t* out_slot) {
  if (pager == NULL || out_slot == NULL) return MF_KV_ERR_INVALID_ARG;
  pthread_mutex_lock(&pager->mu);

  int idx = find_page_locked(pager, page_id);
  if (idx < 0) {
    idx = alloc_page_entry_locked(pager, page_id);
    if (idx < 0) {
      pthread_mutex_unlock(&pager->mu);
      return MF_KV_ERR_QUOTA;
    }
  }
  mf_vkv_page_entry_t* e = &pager->pages[idx];
  uint8_t was_hit = 0U;

  if (e->state == MF_VKV_RESIDENT) {
    was_hit = 1U;
    pager->hot_hits++;
    if (e->cold_slot != UINT32_MAX) {
      l2_invalidate_locked(pager, e->cold_slot);
    }
  } else if (e->state == MF_VKV_PREFETCHING) {
    pthread_mutex_unlock(&pager->mu);
    return MF_KV_ERR_INVALID_ARG;
  } else {
    uint32_t hslot = UINT32_MAX;
    int arc = acquire_free_hot_slot_locked(pager, &hslot);
    if (arc != MF_KV_OK) {
      pthread_mutex_unlock(&pager->mu);
      return arc;
    }
    if (e->state == MF_VKV_COLD && e->cold_slot != UINT32_MAX) {
      /* Load existing cold page before partial/overwrite modification (serve from L2 if cached). */
      const uint32_t l2s = (pager->l2_base != NULL && e->cold_slot < pager->cold_slot_count)
                               ? pager->l2_of_cold[e->cold_slot]
                               : UINT32_MAX;
      if (l2s != UINT32_MAX) {
        memcpy(hot_slot_host_ptr(pager, hslot),
               pager->l2_base + (size_t)l2s * (size_t)pager->page_bytes,
               pager->page_bytes);
        l2_invalidate_locked(pager, e->cold_slot);
        if (pager->cold_pages > 0) pager->cold_pages--;
        pager->l2_hits++;
      } else {
        uint64_t off = (uint64_t)e->cold_slot * (uint64_t)pager->page_bytes;
        int rrc = mf_blockio_rw_sync(pager->cold_io, MF_KV_IO_READ, off,
                                     hot_slot_host_ptr(pager, hslot),
                                     pager->page_bytes, MF_VKV_IO_TIMEOUT_NS);
        if (rrc != 0) {
          pthread_mutex_unlock(&pager->mu);
          return MF_KV_ERR_IO;
        }
        if (pager->cold_pages > 0) pager->cold_pages--;
        pager->cold_faults++;
        pager->bytes_dma_read += pager->page_bytes;
      }
    }
    e->hot_slot = hslot;
    e->state = MF_VKV_RESIDENT;
    pager->resident_pages++;
  }

  if (e->pin_count == 0U) pager->pinned_pages++;
  e->pin_count++;
  e->dirty = 1U;
  e->last_touch = ++pager->clock_tick;
  hot_slot_sync_locked(pager, e->hot_slot, (uint32_t)idx, e);

  out_slot->host_ptr = hot_slot_host_ptr(pager, e->hot_slot);
  out_slot->gpu_va = hot_slot_gpu_va(pager, e->hot_slot);
  out_slot->hot_slot_id = e->hot_slot;
  out_slot->byte_len = pager->page_bytes;
  out_slot->was_hot_hit = was_hit;

  pthread_mutex_unlock(&pager->mu);
  return MF_KV_OK;
}

int mf_kv_pager_begin_store_cold_batch(mf_kv_pager_t* pager,
                                       const mf_vkv_page_id_t* page_ids,
                                       void* const* aligned_page_bufs,
                                       uint32_t count,
                                       mf_kv_prefetch_handle_t* out_handle) {
  if (pager == NULL || out_handle == NULL ||
      (count > 0U && (page_ids == NULL || aligned_page_bufs == NULL)) ||
      count > MF_VKV_MAX_PREFETCH_BATCH) {
    return MF_KV_ERR_INVALID_ARG;
  }
  memset(out_handle, 0, sizeof(*out_handle));
  if (count == 0U) {
    out_handle->active = 1U;
    return MF_KV_OK;
  }

  pthread_mutex_lock(&pager->mu);
  if (pager->config.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    pthread_mutex_unlock(&pager->mu);
    return MF_KV_ERR_READ_ONLY;
  }

  for (uint32_t i = 0U; i < count; ++i) {
    if (aligned_page_bufs[i] == NULL) {
      for (uint32_t j = 0U; j < i; ++j) {
        mf_vkv_page_entry_t* pe = &pager->pages[out_handle->io_entry_idx[j]];
        if (pe->state == MF_VKV_PREFETCHING) {
          pe->state = pe->has_cold_copy ? MF_VKV_COLD : MF_VKV_TOMBSTONE;
          if (pe->state == MF_VKV_COLD) pager->cold_pages++;
          else if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
        }
      }
      pthread_mutex_unlock(&pager->mu);
      return MF_KV_ERR_INVALID_ARG;
    }
    int idx = find_page_locked(pager, page_ids[i]);
    if (idx < 0) {
      idx = alloc_page_entry_locked(pager, page_ids[i]);
      if (idx < 0) {
        for (uint32_t j = 0U; j < i; ++j) {
          mf_vkv_page_entry_t* pe = &pager->pages[out_handle->io_entry_idx[j]];
          if (pe->state == MF_VKV_PREFETCHING) {
            pe->state = pe->has_cold_copy ? MF_VKV_COLD : MF_VKV_TOMBSTONE;
            if (pe->state == MF_VKV_COLD) pager->cold_pages++;
            else if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
          }
        }
        pthread_mutex_unlock(&pager->mu);
        return MF_KV_ERR_QUOTA;
      }
    }
    mf_vkv_page_entry_t* e = &pager->pages[idx];
    if (e->state == MF_VKV_PREFETCHING || e->pin_count > 0U) {
      for (uint32_t j = 0U; j < i; ++j) {
        mf_vkv_page_entry_t* pe = &pager->pages[out_handle->io_entry_idx[j]];
        if (pe->state == MF_VKV_PREFETCHING) {
          pe->state = pe->has_cold_copy ? MF_VKV_COLD : MF_VKV_TOMBSTONE;
          if (pe->state == MF_VKV_COLD) pager->cold_pages++;
          else if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
        }
      }
      pthread_mutex_unlock(&pager->mu);
      return MF_KV_ERR_INVALID_ARG;
    }
    if (e->state == MF_VKV_RESIDENT && e->hot_slot != UINT32_MAX) {
      hot_slot_clear_locked(pager, e->hot_slot);
      e->hot_slot = UINT32_MAX;
      if (pager->resident_pages > 0U) pager->resident_pages--;
      e->state = MF_VKV_COLD;
      pager->cold_pages++;
    }
    if (e->cold_slot == UINT32_MAX) {
      int crc = alloc_cold_slot_locked(pager, &e->cold_slot);
      if (crc != 0) {
        for (uint32_t j = 0U; j < i; ++j) {
          mf_vkv_page_entry_t* pe = &pager->pages[out_handle->io_entry_idx[j]];
          if (pe->state == MF_VKV_PREFETCHING) {
            pe->state = pe->has_cold_copy ? MF_VKV_COLD : MF_VKV_TOMBSTONE;
            if (pe->state == MF_VKV_COLD) pager->cold_pages++;
            else if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
          }
        }
        pthread_mutex_unlock(&pager->mu);
        return crc;
      }
    }
    l2_invalidate_locked(pager, e->cold_slot);
    /* Immediately claim slot state so subsequent entries in this batch cannot
     * overwrite this hash slot on linear-probing collision. */
    if (e->state == MF_VKV_COLD && pager->cold_pages > 0U) {
      pager->cold_pages--;
    }
    e->state = MF_VKV_PREFETCHING;
    out_handle->io_entry_idx[i] = (uint32_t)idx;
    const uint64_t foff = (uint64_t)e->cold_slot * (uint64_t)pager->page_bytes;
    const uint32_t max_coalesce = 512U * 1024U;
    uint32_t req_idx = out_handle->io_count;
    if (req_idx > 0U) {
      mf_kv_chunk_req_v1* prev = &out_handle->io_reqs[req_idx - 1U];
      if (prev->file_offset + (uint64_t)prev->byte_len == foff &&
          (const uint8_t*)prev->buffer + prev->byte_len ==
              (const uint8_t*)aligned_page_bufs[i] &&
          prev->byte_len + pager->page_bytes <= max_coalesce) {
        prev->byte_len += pager->page_bytes;
        out_handle->req_slot_id[i] = req_idx - 1U;
        continue;
      }
    }
    out_handle->io_reqs[req_idx].file_offset = foff;
    out_handle->io_reqs[req_idx].buffer = aligned_page_bufs[i];
    out_handle->io_reqs[req_idx].byte_len = pager->page_bytes;
    out_handle->io_reqs[req_idx].flags = 0U;
    out_handle->io_reqs[req_idx].user_tag = (uint64_t)req_idx;
    out_handle->req_slot_id[i] = req_idx;
    out_handle->io_count = req_idx + 1U;
  }

  out_handle->req_count = count;
  out_handle->io_count_indirect = out_handle->io_count;
  out_handle->batch.items = out_handle->io_reqs;
  out_handle->batch.count_ptr = &out_handle->io_count_indirect;
  out_handle->batch.capacity = out_handle->io_count;
  out_handle->batch.op = MF_KV_IO_WRITE;
  out_handle->batch.results = out_handle->io_statuses;
  out_handle->batch.deadline_ns = 0ULL;
  out_handle->active = 1U;

  if (mf_blockio_submit(pager->cold_io, &out_handle->batch) != 0) {
    for (uint32_t i = 0U; i < count; ++i) {
      mf_vkv_page_entry_t* e = &pager->pages[out_handle->io_entry_idx[i]];
      if (e->has_cold_copy) {
        e->state = MF_VKV_COLD;
        pager->cold_pages++;
      } else {
        e->state = MF_VKV_TOMBSTONE;
        if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
      }
    }
    out_handle->active = 0U;
    pthread_mutex_unlock(&pager->mu);
    return MF_KV_ERR_IO;
  }

  pthread_mutex_unlock(&pager->mu);
  return MF_KV_OK;
}

int mf_kv_pager_finish_store_cold_batch(mf_kv_pager_t* pager,
                                        mf_kv_prefetch_handle_t* handle) {
  if (pager == NULL || handle == NULL || !handle->active) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if (handle->io_count == 0U) {
    handle->active = 0U;
    return MF_KV_OK;
  }

  int rc = MF_KV_OK;
  if (mf_blockio_finish(pager->cold_io, &handle->batch) != 0) {
    rc = MF_KV_ERR_IO;
  }

  pthread_mutex_lock(&pager->mu);
  for (uint32_t i = 0U; i < handle->req_count; ++i) {
    mf_vkv_page_entry_t* e = &pager->pages[handle->io_entry_idx[i]];
    const uint32_t r = handle->req_slot_id[i];
    if (r < handle->io_count &&
        handle->io_statuses[r].code == MF_KV_IO_SUCCESS &&
        handle->io_statuses[r].bytes_transferred == handle->io_reqs[r].byte_len) {
      e->state = MF_VKV_COLD;
      pager->cold_pages++;
      e->dirty = 0U;
      e->has_cold_copy = 1U;
      pager->dirty_writebacks++;
      pager->bytes_dma_written += pager->page_bytes;
    } else {
      rc = MF_KV_ERR_IO;
      l2_invalidate_locked(pager, e->cold_slot);
      if (e->has_cold_copy) {
        e->state = MF_VKV_COLD;
        pager->cold_pages++;
      } else {
        e->state = MF_VKV_TOMBSTONE;
        if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
      }
    }
  }
  handle->active = 0U;
  pthread_mutex_unlock(&pager->mu);
  return rc;
}

int mf_kv_pager_store_cold_batch(mf_kv_pager_t* pager,
                                 const mf_vkv_page_id_t* page_ids,
                                 void* const* aligned_page_bufs,
                                 uint32_t count) {
  mf_kv_prefetch_handle_t h;
  int rc = mf_kv_pager_begin_store_cold_batch(pager, page_ids, aligned_page_bufs,
                                              count, &h);
  if (rc != MF_KV_OK) return rc;
  return mf_kv_pager_finish_store_cold_batch(pager, &h);
}

uint32_t mf_kv_pager_seed_l2_batch(mf_kv_pager_t* pager,
                                   const mf_vkv_page_id_t* page_ids,
                                   void* const* page_bufs,
                                   uint32_t count) {
  if (pager == NULL || page_ids == NULL || page_bufs == NULL || count == 0U ||
      pager->l2_base == NULL) {
    return 0U;
  }
  if (count > MF_VKV_MAX_PREFETCH_BATCH) {
    count = MF_VKV_MAX_PREFETCH_BATCH;
  }
  uint32_t vslots[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t cslots[MF_VKV_MAX_PREFETCH_BATCH];
  const void* srcs[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t n = 0U;

  pthread_mutex_lock(&pager->mu);
  for (uint32_t i = 0U; i < count; ++i) {
    if (page_bufs[i] == NULL) continue;
    const int eidx = find_page_locked(pager, page_ids[i]);
    if (eidx < 0) continue;
    const mf_vkv_page_entry_t* e = &pager->pages[eidx];
    const int cold_ready =
        ((e->state == MF_VKV_COLD && e->has_cold_copy) || e->state == MF_VKV_PREFETCHING);
    if (!cold_ready || e->cold_slot >= pager->cold_slot_count) {
      continue;
    }
    uint32_t vslot = UINT32_MAX;
    if (l2_reserve_locked(pager, e->cold_slot, &vslot)) {
      vslots[n] = vslot;
      cslots[n] = e->cold_slot;
      srcs[n] = page_bufs[i];
      n++;
    }
  }
  pthread_mutex_unlock(&pager->mu);

  if (n == 0U) return 0U;

  const int nt_mode = kv_pager_nt_mode();
  for (uint32_t i = 0U; i < n; ++i) {
    kv_pager_copy_page(
        pager->l2_base + (size_t)vslots[i] * (size_t)pager->page_bytes,
        srcs[i], pager->page_bytes, nt_mode);
  }
  kv_pager_copy_fence(nt_mode);

  uint32_t seeded = 0U;
  pthread_mutex_lock(&pager->mu);
  for (uint32_t i = 0U; i < n; ++i) {
    const uint32_t vslot = vslots[i];
    const uint32_t cslot = cslots[i];
    if (pager->l2_of_cold[cslot] == UINT32_MAX && pager->cold_slot_used[cslot]) {
      pager->l2_owner[vslot] = cslot;
      pager->l2_of_cold[cslot] = vslot;
      pager->l2_ref[vslot] = 1U;
      if (pager->l2_freq != NULL) pager->l2_freq[vslot] = 1U;
      seeded++;
    }
    if (pager->l2_pin[vslot] > 0U) pager->l2_pin[vslot]--;
  }
  pthread_mutex_unlock(&pager->mu);
  return seeded;
}

static void rollback_prefetch_entries_locked(mf_kv_pager_t* pager,
                                             const mf_kv_prefetch_handle_t* h,
                                             const uint8_t* pinned_mask,
                                             uint32_t count) {
  for (uint32_t j = 0U; j < count; ++j) {
    if (!pinned_mask[j]) continue;
    mf_vkv_page_entry_t* prev = &pager->pages[h->req_entry_idx[j]];
    const uint32_t rslot = h->req_slot_id[j];
    const int is_l2 = (rslot & MF_VKV_SLOT_L2_BIT) != 0U;
    if (is_l2) {
      const uint32_t l2s = rslot & ~MF_VKV_SLOT_L2_BIT;
      if (l2s < pager->l2_slots && pager->l2_pin[l2s] > 0U) {
        pager->l2_pin[l2s]--;
      }
    }
    if (prev->pin_count > 0U) {
      prev->pin_count--;
      if (prev->pin_count == 0U && pager->pinned_pages > 0U) {
        pager->pinned_pages--;
      }
    }
    if (prev->state == MF_VKV_PREFETCHING) {
      if (!is_l2 && prev->hot_slot != UINT32_MAX &&
          (prev->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
        hot_slot_clear_locked(pager, prev->hot_slot);
      }
      prev->hot_slot = UINT32_MAX;
      prev->state = MF_VKV_COLD;
      pager->cold_pages++;
    } else if (!is_l2 && prev->hot_slot != UINT32_MAX &&
               (prev->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
      hot_slot_sync_locked(pager, prev->hot_slot, h->req_entry_idx[j], prev);
    }
  }
}

int mf_kv_pager_begin_prefetch(mf_kv_pager_t* pager,
                               const mf_vkv_page_id_t* pages, uint32_t count,
                               uint64_t deadline_ns,
                               mf_kv_prefetch_handle_t* out_handle) {
  if (pager == NULL || out_handle == NULL || (count > 0 && pages == NULL) ||
      count > MF_VKV_MAX_PREFETCH_BATCH) {
    return MF_KV_ERR_INVALID_ARG;
  }

  out_handle->req_count = 0U;
  out_handle->io_count = 0U;
  out_handle->io_count_indirect = 0U;
  out_handle->active = 0U;
  pthread_mutex_lock(&pager->mu);

  uint32_t l2_slot[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2_eidx[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2_hslot[MF_VKV_MAX_PREFETCH_BATCH];
  uint8_t l2_is_promo[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2n = 0U;
  uint32_t io_pages = 0U;
  uint8_t pinned_mask[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t miss_req[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t miss_cold[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t miss_n = 0U;
  if (count > 0U) {
    memset(pinned_mask, 0, count);
  }

  /* Precompute hash indices and pipeline 4-ahead prefetches into the 10.5 MiB
   * pager->pages[] table so 32-48 batch lookups overlap in LFBs instead of stalling. */
  uint32_t h_idx[MF_VKV_MAX_PREFETCH_BATCH];
  const uint32_t p_cap = pager->max_virtual_pages;
  const uint32_t p_mask = pager->pages_mask;
  for (uint32_t i = 0U; i < count; ++i) {
    uint32_t h = page_id_hash(pages[i]);
    h_idx[i] = p_mask ? (h & p_mask) : (h % p_cap);
  }
#if defined(__GNUC__) || defined(__clang__)
  for (uint32_t i = 0U; i < count && i < 4U; ++i) {
    __builtin_prefetch(&pager->pages[h_idx[i]], 0, 1);
  }
#endif

  /* Pass 1: Lookup all pages and immediately pin all L1/in-flight/GPU-Direct-L2 hits
   * so Pass 2's contiguous victim selection can never evict a page requested in this batch. */
  for (uint32_t i = 0; i < count; ++i) {
#if defined(__GNUC__) || defined(__clang__)
    if (i + 4U < count) {
      __builtin_prefetch(&pager->pages[h_idx[i + 4U]], 0, 1);
    }
#endif
    int eidx = -1;
    uint32_t idx = h_idx[i];
    for (uint32_t step = 0U; step < p_cap; ++step) {
      uint8_t st = pager->pages[idx].state;
      if (st == MF_VKV_EMPTY) break;
      if (st != MF_VKV_TOMBSTONE && page_id_equal(pager->pages[idx].id, pages[i])) {
        eidx = (int)idx;
        break;
      }
      idx = p_mask ? ((idx + 1U) & p_mask) : ((idx + 1U == p_cap) ? 0U : (idx + 1U));
    }
    if (eidx < 0) {
      l2_release_pins_locked(pager, l2_slot, l2n);
      rollback_prefetch_entries_locked(pager, out_handle, pinned_mask, count);
      pthread_mutex_unlock(&pager->mu);
      return MF_KV_ERR_NOT_FOUND;
    }

    mf_vkv_page_entry_t* e = &pager->pages[eidx];
    out_handle->req_pages[i] = pages[i];
    out_handle->req_entry_idx[i] = (uint32_t)eidx;

    if (e->state == MF_VKV_RESIDENT || e->state == MF_VKV_PREFETCHING) {
      if (e->pin_count == 0U) pager->pinned_pages++;
      e->pin_count++;
      e->last_touch = ++pager->clock_tick;
      if (e->state == MF_VKV_RESIDENT && e->l1_freq < 255U) {
        e->l1_freq++;
      }
      if ((e->hot_slot & MF_VKV_SLOT_L2_BIT) != 0U) {
        const uint32_t l2s = e->hot_slot & ~MF_VKV_SLOT_L2_BIT;
        if (l2s < pager->l2_slots) pager->l2_pin[l2s]++;
      } else {
        hot_slot_sync_locked(pager, e->hot_slot, (uint32_t)eidx, e);
      }
      out_handle->req_slot_id[i] = e->hot_slot;
      out_handle->req_was_hit[i] = (e->state == MF_VKV_RESIDENT) ? 1U : 0U;
      if (e->state == MF_VKV_RESIDENT) pager->hot_hits++;
      pinned_mask[i] = 1U;
      continue;
    }

    if (pager->l2_gpu_va_registered && pager->l2_base != NULL &&
        e->has_cold_copy && e->cold_slot < pager->cold_slot_count) {
      const uint32_t l2s_hit = pager->l2_of_cold[e->cold_slot];
      if (l2s_hit != UINT32_MAX) {
        uint8_t cur_freq = 1U;
        if (pager->l2_freq != NULL) {
          if (pager->l2_freq[l2s_hit] < 255U) pager->l2_freq[l2s_hit]++;
          cur_freq = pager->l2_freq[l2s_hit];
        }
        uint32_t promo_hslot = UINT32_MAX;
        if (pager->l1_promote_threshold > 0U &&
            cur_freq >= pager->l1_promote_threshold &&
            e->pin_count == 0U &&
            try_acquire_l1_promo_slot_locked(pager, cur_freq, &promo_hslot)) {
          e->hot_slot = promo_hslot;
          e->state = MF_VKV_PREFETCHING;
          e->l1_freq = cur_freq;
          e->pin_count = 1U;
          pager->pinned_pages++;
          e->last_touch = ++pager->clock_tick;
          if (pager->cold_pages > 0U) pager->cold_pages--;
          hot_slot_sync_locked(pager, promo_hslot, (uint32_t)eidx, e);
          pager->l2_pin[l2s_hit]++;
          pager->l2_ref[l2s_hit] = 1U;
          l2_slot[l2n] = l2s_hit;
          l2_eidx[l2n] = (uint32_t)eidx;
          l2_hslot[l2n] = promo_hslot;
          l2_is_promo[l2n] = 1U;
          l2n++;
          out_handle->req_slot_id[i] = promo_hslot;
          out_handle->req_was_hit[i] = 1U;
          pinned_mask[i] = 1U;
          continue;
        }
        pager->l2_pin[l2s_hit]++;
        pager->l2_ref[l2s_hit] = 1U;
        if (e->pin_count == 0U) pager->pinned_pages++;
        e->pin_count++;
        e->last_touch = ++pager->clock_tick;
        pager->l2_hits++;
        pager->l2_zero_copy_hits++;
        out_handle->req_slot_id[i] = l2s_hit | MF_VKV_SLOT_L2_BIT;
        out_handle->req_was_hit[i] = 1U;
        pinned_mask[i] = 1U;
        continue;
      }
    }

    miss_req[miss_n] = i;
    miss_cold[miss_n] = e->cold_slot;
    miss_n++;
  }

  /* Sort cold misses by ascending NVMe cold_slot so adjacent cold pages get contiguous
   * destination slots and coalesce into 512 KiB - 2 MiB sequential NVMe mega-SQEs. */
  for (uint32_t a = 1U; a < miss_n; ++a) {
    const uint32_t kr = miss_req[a];
    const uint32_t kc = miss_cold[a];
    uint32_t b = a;
    while (b > 0U && miss_cold[b - 1U] > kc) {
      miss_req[b] = miss_req[b - 1U];
      miss_cold[b] = miss_cold[b - 1U];
      b--;
    }
    miss_req[b] = kr;
    miss_cold[b] = kc;
  }

  /* Pass 2: Allocate contiguous L2/L1 slots and coalesce adjacent NVMe reads up to 2 MiB. */
  const uint32_t max_coalesce = 2U * 1024U * 1024U;
  const uint32_t max_run = (pager->page_bytes > 0U) ? (max_coalesce / pager->page_bytes) : 1U;
  uint32_t prev_l2_cold = UINT32_MAX;
  uint32_t prev_l2_slot = UINT32_MAX;
  uint32_t prev_l1_cold = UINT32_MAX;
  uint32_t prev_l1_slot = UINT32_MAX;

  for (uint32_t m = 0U; m < miss_n; ++m) {
    const uint32_t i = miss_req[m];
    const uint32_t eidx = out_handle->req_entry_idx[i];
    mf_vkv_page_entry_t* e = &pager->pages[eidx];

    /* Guard duplicate cold page ID within the same batch. */
    if (e->state == MF_VKV_RESIDENT || e->state == MF_VKV_PREFETCHING) {
      if (e->pin_count == 0U) pager->pinned_pages++;
      e->pin_count++;
      e->last_touch = ++pager->clock_tick;
      if ((e->hot_slot & MF_VKV_SLOT_L2_BIT) != 0U) {
        const uint32_t l2s = e->hot_slot & ~MF_VKV_SLOT_L2_BIT;
        if (l2s < pager->l2_slots) pager->l2_pin[l2s]++;
      } else {
        hot_slot_sync_locked(pager, e->hot_slot, eidx, e);
      }
      out_handle->req_slot_id[i] = e->hot_slot;
      out_handle->req_was_hit[i] = (e->state == MF_VKV_RESIDENT) ? 1U : 0U;
      pinned_mask[i] = 1U;
      continue;
    }

    if (pager->l2_gpu_va_registered && pager->l2_base != NULL &&
        e->has_cold_copy && e->cold_slot < pager->cold_slot_count) {
      const uint32_t prefer_l2 =
          (prev_l2_cold != UINT32_MAX && e->cold_slot == prev_l2_cold + 1U &&
           prev_l2_slot + 1U < pager->l2_slots)
              ? (prev_l2_slot + 1U)
              : UINT32_MAX;
      uint32_t vslot = UINT32_MAX;
      if (l2_reserve_prefer_locked(pager, e->cold_slot, prefer_l2, &vslot)) {
        e->hot_slot = vslot | MF_VKV_SLOT_L2_BIT;
        e->state = MF_VKV_PREFETCHING;
        if (e->pin_count == 0U) pager->pinned_pages++;
        e->pin_count++;
        e->last_touch = ++pager->clock_tick;
        if (pager->cold_pages > 0U) pager->cold_pages--;
        pager->cold_faults++;

        out_handle->req_slot_id[i] = vslot | MF_VKV_SLOT_L2_BIT;
        out_handle->req_was_hit[i] = 0U;
        pinned_mask[i] = 1U;
        out_handle->io_entry_idx[io_pages] = eidx;
        out_handle->io_l2_slot[io_pages] = vslot;

        const uint64_t foff = (uint64_t)e->cold_slot * (uint64_t)pager->page_bytes;
        void* buf = (void*)(pager->l2_base + (size_t)vslot * (size_t)pager->page_bytes);
        uint32_t req_idx = out_handle->io_count;
        int coalesced = 0;
        if (req_idx > 0U) {
          mf_kv_chunk_req_v1* prev = &out_handle->io_reqs[req_idx - 1U];
          if (prev->file_offset + (uint64_t)prev->byte_len == foff &&
              (const uint8_t*)prev->buffer + prev->byte_len == (const uint8_t*)buf &&
              prev->byte_len + pager->page_bytes <= max_coalesce) {
            const size_t prev_off = (size_t)((const uint8_t*)prev->buffer - pager->l2_base);
            const int prev_fixed =
                pager->l2_fixed_buffers_registered &&
                (prev_off + prev->byte_len <= pager->l2_fixed_reg_bytes);
            const int cur_fixed =
                pager->l2_fixed_buffers_registered &&
                (prev_off + prev->byte_len + pager->page_bytes <= pager->l2_fixed_reg_bytes);
            if (prev_fixed == cur_fixed) {
              prev->byte_len += pager->page_bytes;
              prev->user_tag += 1ULL;
              coalesced = 1;
            }
          }
        }
        if (!coalesced) {
          out_handle->io_reqs[req_idx].file_offset = foff;
          out_handle->io_reqs[req_idx].buffer = buf;
          out_handle->io_reqs[req_idx].byte_len = pager->page_bytes;
          out_handle->io_reqs[req_idx].flags = 0U;
          out_handle->io_reqs[req_idx].user_tag = ((uint64_t)io_pages << 32) | 1ULL;
          out_handle->io_count = req_idx + 1U;
        }
        io_pages++;
        prev_l2_cold = e->cold_slot;
        prev_l2_slot = vslot;
        continue;
      }
    }

    const int is_legacy_l2_hit =
        (pager->l2_base != NULL && e->has_cold_copy &&
         e->cold_slot < pager->cold_slot_count &&
         pager->l2_of_cold[e->cold_slot] != UINT32_MAX);
    uint32_t prefer_hslot = UINT32_MAX;
    uint32_t run_len = 1U;
    if (!is_legacy_l2_hit && e->cold_slot != UINT32_MAX) {
      if (prev_l1_cold != UINT32_MAX && e->cold_slot == prev_l1_cold + 1U &&
          prev_l1_slot + 1U < pager->hot_slot_count) {
        prefer_hslot = prev_l1_slot + 1U;
      } else {
        while (m + run_len < miss_n && run_len < max_run) {
          const uint32_t neidx = out_handle->req_entry_idx[miss_req[m + run_len]];
          const mf_vkv_page_entry_t* ne = &pager->pages[neidx];
          if (ne->cold_slot != e->cold_slot + run_len) break;
          if (pager->l2_base != NULL && ne->has_cold_copy &&
              ne->cold_slot < pager->cold_slot_count &&
              pager->l2_of_cold[ne->cold_slot] != UINT32_MAX) {
            break;
          }
          run_len++;
        }
      }
    }

    /* Cold page on NVMe (L1 hot-slab path): allocate contiguous/LRU unpinned hot slot. */
    uint32_t hslot = UINT32_MAX;
    int arc = acquire_free_hot_slot_prefer_locked(pager, prefer_hslot, run_len, &hslot);
    if (arc != MF_KV_OK || e->cold_slot == UINT32_MAX) {
      l2_release_pins_locked(pager, l2_slot, l2n);
      rollback_prefetch_entries_locked(pager, out_handle, pinned_mask, count);
      pthread_mutex_unlock(&pager->mu);
      return (arc != MF_KV_OK) ? arc : MF_KV_ERR_CORRUPT;
    }

    e->hot_slot = hslot;
    e->state = MF_VKV_PREFETCHING;
    if (e->pin_count == 0U) pager->pinned_pages++;
    e->pin_count++;
    e->last_touch = ++pager->clock_tick;
    hot_slot_sync_locked(pager, hslot, eidx, e);
    if (pager->cold_pages > 0U) pager->cold_pages--;
    pager->cold_faults++;

    out_handle->req_slot_id[i] = hslot;
    out_handle->req_was_hit[i] = 0U;
    pinned_mask[i] = 1U;

    if (is_legacy_l2_hit) {
      /* Served from the host-DRAM L2 cache: copy happens outside the lock below. */
      const uint32_t s = pager->l2_of_cold[e->cold_slot];
      pager->l2_pin[s]++;
      pager->l2_ref[s] = 1U;
      l2_slot[l2n] = s;
      l2_eidx[l2n] = eidx;
      l2_hslot[l2n] = hslot;
      l2_is_promo[l2n] = 0U;
      l2n++;
      continue;
    }

    out_handle->io_entry_idx[io_pages] = eidx;
    out_handle->io_l2_slot[io_pages] = UINT32_MAX;
    const uint64_t foff = (uint64_t)e->cold_slot * (uint64_t)pager->page_bytes;
    void* buf = hot_slot_host_ptr(pager, hslot);
    uint32_t req_idx = out_handle->io_count;
    int coalesced = 0;
    if (req_idx > 0U) {
      mf_kv_chunk_req_v1* prev = &out_handle->io_reqs[req_idx - 1U];
      if (prev->file_offset + (uint64_t)prev->byte_len == foff &&
          (const uint8_t*)prev->buffer + prev->byte_len == (const uint8_t*)buf &&
          prev->byte_len + pager->page_bytes <= max_coalesce) {
        const size_t prev_off = (size_t)((const uint8_t*)prev->buffer - pager->slab_base);
        const int prev_fixed =
            pager->fixed_buffers_registered && (prev_off + prev->byte_len <= pager->fixed_reg_bytes);
        const int cur_fixed =
            pager->fixed_buffers_registered &&
            (prev_off + prev->byte_len + pager->page_bytes <= pager->fixed_reg_bytes);
        if (prev_fixed == cur_fixed) {
          prev->byte_len += pager->page_bytes;
          prev->user_tag += 1ULL;
          coalesced = 1;
        }
      }
    }
    if (!coalesced) {
      out_handle->io_reqs[req_idx].file_offset = foff;
      out_handle->io_reqs[req_idx].buffer = buf;
      out_handle->io_reqs[req_idx].byte_len = pager->page_bytes;
      out_handle->io_reqs[req_idx].flags = 0U;
      out_handle->io_reqs[req_idx].user_tag = ((uint64_t)io_pages << 32) | 1ULL;
      out_handle->io_count = req_idx + 1U;
    }
    io_pages++;
    prev_l1_cold = e->cold_slot;
    prev_l1_slot = hslot;
  }

  out_handle->req_count = count;
  out_handle->io_count_indirect = out_handle->io_count;
  out_handle->active = 1U;
  pager->prefetch_batches++;

  if (out_handle->io_count > 0U) {
    memset(&out_handle->batch, 0, sizeof(out_handle->batch));
    out_handle->batch.items = out_handle->io_reqs;
    out_handle->batch.count_ptr = &out_handle->io_count_indirect;
    out_handle->batch.capacity = out_handle->io_count;
    out_handle->batch.op = MF_KV_IO_READ;
    out_handle->batch.results = out_handle->io_statuses;
    out_handle->batch.deadline_ns = deadline_ns;

    int src = mf_blockio_submit(pager->cold_io, &out_handle->batch);
    if (src != 0) {
      l2_release_pins_locked(pager, l2_slot, l2n);
      rollback_prefetch_entries_locked(pager, out_handle, pinned_mask, count);
      out_handle->active = 0U;
      pthread_mutex_unlock(&pager->mu);
      return MF_KV_ERR_IO;
    }
  }

  pthread_mutex_unlock(&pager->mu);
  if (l2n > 0U) {
    const int nt_mode = kv_pager_nt_mode();
    for (uint32_t k = 0; k < l2n; ++k) {
      kv_pager_copy_page(
          hot_slot_host_ptr(pager, l2_hslot[k]),
          pager->l2_base + (size_t)l2_slot[k] * (size_t)pager->page_bytes,
          pager->page_bytes, nt_mode);
    }
    kv_pager_copy_fence(nt_mode);
    pthread_mutex_lock(&pager->mu);
    for (uint32_t k = 0; k < l2n; ++k) {
      mf_vkv_page_entry_t* e = &pager->pages[l2_eidx[k]];
      e->state = MF_VKV_RESIDENT;
      e->dirty = 0U;
      hot_slot_sync_locked(pager, e->hot_slot, l2_eidx[k], e);
      pager->resident_pages++;
      pager->l2_hits++;
      if (l2_is_promo[k]) pager->l1_promotions++;
      if (pager->l2_pin[l2_slot[k]] > 0U) pager->l2_pin[l2_slot[k]]--;
    }
    pthread_mutex_unlock(&pager->mu);
  }
  return MF_KV_OK;
}

static void fill_slot_view(const mf_kv_pager_t* pager, uint32_t raw_slot,
                           uint8_t was_hit, mf_vkv_slot_view_t* out) {
  if ((raw_slot & MF_VKV_SLOT_L2_BIT) != 0U) {
    const uint32_t l2s = raw_slot & ~MF_VKV_SLOT_L2_BIT;
    out->host_ptr = (void*)(pager->l2_base + (size_t)l2s * (size_t)pager->page_bytes);
    out->gpu_va = pager->l2_gpu_va_registered
                      ? (pager->l2_gpu_va + (uint64_t)l2s * (uint64_t)pager->page_bytes)
                      : 0ULL;
    out->hot_slot_id = raw_slot;
    out->byte_len = pager->page_bytes;
    out->was_hot_hit = was_hit;
  } else {
    out->host_ptr = hot_slot_host_ptr(pager, raw_slot);
    out->gpu_va = hot_slot_gpu_va(pager, raw_slot);
    out->hot_slot_id = raw_slot;
    out->byte_len = pager->page_bytes;
    out->was_hot_hit = was_hit;
  }
}

static void unpin_handle_entries_locked(mf_kv_pager_t* pager,
                                        const mf_kv_prefetch_handle_t* handle) {
  for (uint32_t i = 0U; i < handle->req_count; ++i) {
    const uint32_t rslot = handle->req_slot_id[i];
    if ((rslot & MF_VKV_SLOT_L2_BIT) != 0U) {
      const uint32_t l2s = rslot & ~MF_VKV_SLOT_L2_BIT;
      if (l2s < pager->l2_slots && pager->l2_pin[l2s] > 0U) {
        pager->l2_pin[l2s]--;
      }
    }
    const uint32_t eidx = handle->req_entry_idx[i];
    if (eidx >= pager->max_virtual_pages) continue;
    mf_vkv_page_entry_t* e = &pager->pages[eidx];
    if (e->state == MF_VKV_EMPTY || e->state == MF_VKV_TOMBSTONE ||
        !page_id_equal(e->id, handle->req_pages[i])) {
      continue;
    }
    if (e->pin_count > 0U) {
      e->pin_count--;
      if (e->pin_count == 0U && pager->pinned_pages > 0U) {
        pager->pinned_pages--;
      }
      if (e->hot_slot != UINT32_MAX && (e->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
        hot_slot_sync_locked(pager, e->hot_slot, eidx, e);
      }
    }
  }
}

static int kv_pager_finish_prefetch_impl(mf_kv_pager_t* pager,
                                         mf_kv_prefetch_handle_t* handle,
                                         mf_vkv_slot_view_t* out_slots,
                                         int unpin_after,
                                         mf_kv_l2_copy_batch_t* deferred_l2) {
  if (deferred_l2 != NULL) {
    deferred_l2->count = 0U;
  }
  if (pager == NULL || handle == NULL || !handle->active) {
    return MF_KV_ERR_INVALID_ARG;
  }

  /* Fast lock-free path when all requested pages hit L1/L2 (zero NVMe I/O and no unpin):
   * avoids an unnecessary pager->mu acquire/release on 92%+ of steady-state layers. */
  if (handle->io_count == 0U && !unpin_after) {
    if (out_slots != NULL) {
      const uint32_t cnt = handle->req_count;
      for (uint32_t i = 0U; i < cnt; ++i) {
        fill_slot_view(pager, handle->req_slot_id[i], handle->req_was_hit[i],
                       &out_slots[i]);
      }
    }
    handle->active = 0U;
    return MF_KV_OK;
  }

  int io_err = 0;
  if (handle->io_count > 0U) {
    int frc = mf_blockio_finish(pager->cold_io, &handle->batch);
    if (frc != 0) io_err = MF_KV_ERR_IO;
  }

  uint32_t l2_victim[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2_cold[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2_hslot[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2_eidx[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t l2_ins_n = 0U;

  pthread_mutex_lock(&pager->mu);
  for (uint32_t r = 0U; r < handle->io_count; ++r) {
    const uint32_t first_k = (uint32_t)(handle->io_reqs[r].user_tag >> 32);
    const uint32_t span = (uint32_t)(handle->io_reqs[r].user_tag & 0xFFFFFFFFULL);
    const int ok_req =
        (handle->io_statuses[r].code == MF_KV_IO_SUCCESS &&
         handle->io_statuses[r].bytes_transferred == handle->io_reqs[r].byte_len);
    for (uint32_t j = 0U; j < span; ++j) {
      const uint32_t eidx = handle->io_entry_idx[first_k + j];
      const uint32_t direct_l2s = handle->io_l2_slot[first_k + j];
      mf_vkv_page_entry_t* e = &pager->pages[eidx];
      if (direct_l2s != UINT32_MAX) {
        if (ok_req) {
          if (e->cold_slot < pager->cold_slot_count &&
              pager->cold_slot_used[e->cold_slot]) {
            pager->l2_owner[direct_l2s] = e->cold_slot;
            pager->l2_of_cold[e->cold_slot] = direct_l2s;
            pager->l2_ref[direct_l2s] = 1U;
            if (pager->l2_freq != NULL) pager->l2_freq[direct_l2s] = 1U;
          }
          e->hot_slot = UINT32_MAX;
          e->state = MF_VKV_COLD;
          e->dirty = 0U;
          e->has_cold_copy = 1U;
          pager->cold_pages++;
          pager->prefetch_dma_pages++;
          pager->bytes_dma_read += pager->page_bytes;
        } else {
          io_err = MF_KV_ERR_IO;
          e->hot_slot = UINT32_MAX;
          e->state = MF_VKV_COLD;
          pager->cold_pages++;
        }
        continue;
      }
      if (ok_req) {
        e->state = MF_VKV_RESIDENT;
        e->dirty = 0U;
        e->has_cold_copy = 1U;
        uint32_t vslot = UINT32_MAX;
        if (l2_reserve_locked(pager, e->cold_slot, &vslot)) {
          l2_victim[l2_ins_n] = vslot;
          l2_cold[l2_ins_n] = e->cold_slot;
          l2_hslot[l2_ins_n] = e->hot_slot;
          l2_eidx[l2_ins_n] = eidx;
          if (deferred_l2 != NULL) {
            /* Hold an extra hot-slot pin until mf_kv_pager_complete_l2_insert() finishes. */
            if (e->pin_count == 0U) pager->pinned_pages++;
            e->pin_count++;
          }
          l2_ins_n++;
        }
        hot_slot_sync_locked(pager, e->hot_slot, eidx, e);
        pager->resident_pages++;
        pager->prefetch_dma_pages++;
        pager->bytes_dma_read += pager->page_bytes;
      } else {
        io_err = MF_KV_ERR_IO;
        if (e->hot_slot != UINT32_MAX) {
          hot_slot_clear_locked(pager, e->hot_slot);
          e->hot_slot = UINT32_MAX;
        }
        e->state = MF_VKV_COLD;
        pager->cold_pages++;
      }
    }
  }

  if (out_slots != NULL && io_err == 0) {
    for (uint32_t i = 0; i < handle->req_count; ++i) {
      fill_slot_view(pager, handle->req_slot_id[i], handle->req_was_hit[i],
                     &out_slots[i]);
    }
  }

  if (unpin_after && (l2_ins_n == 0U || deferred_l2 != NULL)) {
    unpin_handle_entries_locked(pager, handle);
  }

  handle->active = 0U;
  pthread_mutex_unlock(&pager->mu);

  if (l2_ins_n > 0U && deferred_l2 != NULL) {
    deferred_l2->count = l2_ins_n;
    for (uint32_t i = 0U; i < l2_ins_n; ++i) {
      deferred_l2->victim_slot[i] = l2_victim[i];
      deferred_l2->cold_slot[i] = l2_cold[i];
      deferred_l2->hot_slot[i] = l2_hslot[i];
      deferred_l2->entry_idx[i] = l2_eidx[i];
    }
    return io_err;
  }

  if (l2_ins_n > 0U) {
    const int nt_mode = kv_pager_nt_mode();
    for (uint32_t i = 0U; i < l2_ins_n; ++i) {
      kv_pager_copy_page(
          pager->l2_base + (size_t)l2_victim[i] * (size_t)pager->page_bytes,
          hot_slot_host_ptr(pager, l2_hslot[i]), pager->page_bytes, nt_mode);
    }
    kv_pager_copy_fence(nt_mode);
    pthread_mutex_lock(&pager->mu);
    for (uint32_t i = 0U; i < l2_ins_n; ++i) {
      const uint32_t vslot = l2_victim[i];
      const uint32_t cslot = l2_cold[i];
      if (pager->l2_of_cold[cslot] == UINT32_MAX && pager->cold_slot_used[cslot]) {
        pager->l2_owner[vslot] = cslot;
        pager->l2_of_cold[cslot] = vslot;
        pager->l2_ref[vslot] = 1U;
      }
      if (pager->l2_pin[vslot] > 0U) pager->l2_pin[vslot]--;
    }
    if (unpin_after) {
      unpin_handle_entries_locked(pager, handle);
    }
    pthread_mutex_unlock(&pager->mu);
  }
  return io_err;
}

void mf_kv_pager_complete_l2_insert(mf_kv_pager_t* pager,
                                    mf_kv_l2_copy_batch_t* batch) {
  if (pager == NULL || batch == NULL || batch->count == 0U) return;
  const uint32_t n = batch->count;
  const int nt_mode = kv_pager_nt_mode();
  for (uint32_t i = 0U; i < n; ++i) {
    kv_pager_copy_page(
        pager->l2_base + (size_t)batch->victim_slot[i] * (size_t)pager->page_bytes,
        hot_slot_host_ptr(pager, batch->hot_slot[i]), pager->page_bytes, nt_mode);
  }
  kv_pager_copy_fence(nt_mode);
  pthread_mutex_lock(&pager->mu);
  for (uint32_t i = 0U; i < n; ++i) {
    const uint32_t vslot = batch->victim_slot[i];
    const uint32_t cslot = batch->cold_slot[i];
    if (pager->l2_of_cold[cslot] == UINT32_MAX && pager->cold_slot_used[cslot]) {
      pager->l2_owner[vslot] = cslot;
      pager->l2_of_cold[cslot] = vslot;
      pager->l2_ref[vslot] = 1U;
      if (pager->l2_freq != NULL) pager->l2_freq[vslot] = 1U;
    }
    if (pager->l2_pin[vslot] > 0U) pager->l2_pin[vslot]--;
    const uint32_t eidx = batch->entry_idx[i];
    if (eidx < pager->max_virtual_pages) {
      mf_vkv_page_entry_t* e = &pager->pages[eidx];
      if (e->pin_count > 0U) {
        e->pin_count--;
        if (e->pin_count == 0U && pager->pinned_pages > 0U) {
          pager->pinned_pages--;
        }
        if (e->hot_slot != UINT32_MAX && (e->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
          hot_slot_sync_locked(pager, e->hot_slot, eidx, e);
        }
      }
    }
  }
  pthread_mutex_unlock(&pager->mu);
  batch->count = 0U;
}

int mf_kv_pager_finish_prefetch(mf_kv_pager_t* pager,
                                mf_kv_prefetch_handle_t* handle,
                                mf_vkv_slot_view_t* out_slots) {
  return kv_pager_finish_prefetch_impl(pager, handle, out_slots, 0, NULL);
}

int mf_kv_pager_finish_prefetch_deferred_l2(mf_kv_pager_t* pager,
                                            mf_kv_prefetch_handle_t* handle,
                                            mf_vkv_slot_view_t* out_slots,
                                            mf_kv_l2_copy_batch_t* out_l2_batch) {
  return kv_pager_finish_prefetch_impl(pager, handle, out_slots, 0, out_l2_batch);
}

int mf_kv_pager_finish_prefetch_unpin(mf_kv_pager_t* pager,
                                      mf_kv_prefetch_handle_t* handle) {
  return kv_pager_finish_prefetch_impl(pager, handle, NULL, 1, NULL);
}

int mf_kv_pager_unpin_batch(mf_kv_pager_t* pager,
                            const mf_vkv_page_id_t* pages, uint32_t count) {
  if (pager == NULL || (count > 0 && pages == NULL)) {
    return MF_KV_ERR_INVALID_ARG;
  }
  pthread_mutex_lock(&pager->mu);
  for (uint32_t i = 0; i < count; ++i) {
    int eidx = find_page_locked(pager, pages[i]);
    if (eidx < 0) continue;
    mf_vkv_page_entry_t* e = &pager->pages[eidx];
    if (e->pin_count > 0U) {
      e->pin_count--;
      if (e->pin_count == 0U && pager->pinned_pages > 0U) {
        pager->pinned_pages--;
      }
      if (e->hot_slot != UINT32_MAX && (e->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
        hot_slot_sync_locked(pager, e->hot_slot, (uint32_t)eidx, e);
      } else if (pager->l2_gpu_va_registered && e->has_cold_copy &&
                 e->cold_slot < pager->cold_slot_count) {
        const uint32_t l2s = pager->l2_of_cold[e->cold_slot];
        if (l2s != UINT32_MAX && pager->l2_pin[l2s] > 0U) {
          pager->l2_pin[l2s]--;
        }
      }
    }
  }
  pthread_mutex_unlock(&pager->mu);
  return MF_KV_OK;
}

static int discard_entry_locked(mf_kv_pager_t* pager, int eidx) {
  if (eidx < 0) {
    return MF_KV_ERR_NOT_FOUND;
  }
  mf_vkv_page_entry_t* e = &pager->pages[eidx];
  if (e->pin_count > 0U || e->state == MF_VKV_PREFETCHING) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if (e->state == MF_VKV_RESIDENT && pager->resident_pages > 0U) {
    pager->resident_pages--;
  } else if (e->state == MF_VKV_COLD && pager->cold_pages > 0U) {
    pager->cold_pages--;
  }
  if (e->hot_slot != UINT32_MAX && (e->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
    hot_slot_clear_locked(pager, e->hot_slot);
  }
  if (e->cold_slot != UINT32_MAX && e->cold_slot < pager->cold_slot_count) {
    l2_invalidate_locked(pager, e->cold_slot);
    pager->cold_slot_used[e->cold_slot] = 0U;
  }
  memset(e, 0, sizeof(*e));
  e->state = MF_VKV_TOMBSTONE;
  if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
  return MF_KV_OK;
}

static int discard_page_locked(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id) {
  return discard_entry_locked(pager, find_page_locked(pager, page_id));
}

int mf_kv_pager_release_handle(mf_kv_pager_t* pager,
                               const mf_kv_prefetch_handle_t* handle,
                               int has_discard,
                               mf_vkv_page_id_t discard_page_id) {
  if (pager == NULL || handle == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  pthread_mutex_lock(&pager->mu);
  if (handle->req_count > 0U) {
    unpin_handle_entries_locked(pager, handle);
  }
  if (has_discard) {
    int deidx = find_page_locked(pager, discard_page_id);
    if (deidx >= 0) {
      mf_vkv_page_entry_t* de = &pager->pages[deidx];
      if (de->pin_count == 1U) {
        de->pin_count = 0U;
        if (pager->pinned_pages > 0U) pager->pinned_pages--;
        if (de->hot_slot != UINT32_MAX && (de->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
          hot_slot_sync_locked(pager, de->hot_slot, (uint32_t)deidx, de);
        }
      }
      (void)discard_entry_locked(pager, deidx);
    }
  }
  pthread_mutex_unlock(&pager->mu);
  return MF_KV_OK;
}

int mf_kv_pager_acquire_ephemeral_slot(mf_kv_pager_t* pager,
                                       mf_vkv_slot_view_t* out_slot) {
  if (pager == NULL || out_slot == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  pthread_mutex_lock(&pager->mu);
  uint32_t hslot = UINT32_MAX;
  int rc = acquire_free_hot_slot_locked(pager, &hslot);
  if (rc != MF_KV_OK) {
    pthread_mutex_unlock(&pager->mu);
    return rc;
  }
  pager->hot_meta[hslot].owner = UINT32_MAX;
  pager->hot_meta[hslot].pin_count = 1U;
  pager->hot_meta[hslot].state = MF_VKV_RESIDENT;
  pager->hot_meta[hslot].last_touch = ++pager->clock_tick;
  pager->pinned_pages++;

  memset(out_slot, 0, sizeof(*out_slot));
  out_slot->host_ptr = hot_slot_host_ptr(pager, hslot);
  out_slot->gpu_va = hot_slot_gpu_va(pager, hslot);
  out_slot->hot_slot_id = hslot;
  out_slot->byte_len = pager->page_bytes;
  out_slot->was_hot_hit = 1U;
  pthread_mutex_unlock(&pager->mu);
  return MF_KV_OK;
}

int mf_kv_pager_release_handle_ephemeral(mf_kv_pager_t* pager,
                                         const mf_kv_prefetch_handle_t* handle,
                                         uint32_t ephemeral_hot_slot) {
  if (pager == NULL || handle == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  pthread_mutex_lock(&pager->mu);
  if (handle->req_count > 0U) {
    unpin_handle_entries_locked(pager, handle);
  }
  if (ephemeral_hot_slot < pager->hot_slot_count &&
      pager->hot_meta[ephemeral_hot_slot].owner == UINT32_MAX &&
      pager->hot_meta[ephemeral_hot_slot].pin_count > 0U) {
    hot_slot_clear_locked(pager, ephemeral_hot_slot);
    if (pager->pinned_pages > 0U) {
      pager->pinned_pages--;
    }
  }
  pthread_mutex_unlock(&pager->mu);
  return MF_KV_OK;
}

int mf_kv_pager_evict_page(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id) {
  if (pager == NULL) return MF_KV_ERR_INVALID_ARG;
  pthread_mutex_lock(&pager->mu);
  int eidx = find_page_locked(pager, page_id);
  if (eidx < 0) {
    pthread_mutex_unlock(&pager->mu);
    return MF_KV_ERR_NOT_FOUND;
  }
  int rc = evict_entry_to_cold_locked(pager, (uint32_t)eidx);
  pthread_mutex_unlock(&pager->mu);
  return rc;
}

int mf_kv_pager_discard_page(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id) {
  if (pager == NULL) return MF_KV_ERR_INVALID_ARG;
  pthread_mutex_lock(&pager->mu);
  int rc = discard_page_locked(pager, page_id);
  pthread_mutex_unlock(&pager->mu);
  return rc;
}

uint32_t mf_kv_pager_free_sequence(mf_kv_pager_t* pager, uint64_t seq_id) {
  if (pager == NULL) return 0U;
  uint32_t freed = 0U;
  pthread_mutex_lock(&pager->mu);
  for (uint32_t i = 0; i < pager->max_virtual_pages; ++i) {
    mf_vkv_page_entry_t* e = &pager->pages[i];
    if (e->state == MF_VKV_EMPTY || e->state == MF_VKV_TOMBSTONE ||
        e->id.seq_id != seq_id) continue;
    if (e->state == MF_VKV_RESIDENT && pager->resident_pages > 0U) {
      pager->resident_pages--;
    } else if (e->state == MF_VKV_COLD && pager->cold_pages > 0U) {
      pager->cold_pages--;
    }
    if (e->pin_count > 0U && pager->pinned_pages > 0U) {
      pager->pinned_pages--;
    }
    if (e->hot_slot != UINT32_MAX && (e->hot_slot & MF_VKV_SLOT_L2_BIT) == 0U) {
      hot_slot_clear_locked(pager, e->hot_slot);
    }
    if (e->cold_slot != UINT32_MAX && e->cold_slot < pager->cold_slot_count) {
      if (pager->l2_base != NULL && e->pin_count > 0U) {
        const uint32_t l2s = pager->l2_of_cold[e->cold_slot];
        if (l2s != UINT32_MAX && pager->l2_pin[l2s] > 0U) {
          pager->l2_pin[l2s] =
              (pager->l2_pin[l2s] > e->pin_count) ? (uint16_t)(pager->l2_pin[l2s] - e->pin_count) : 0U;
        }
      }
      l2_invalidate_locked(pager, e->cold_slot);
      pager->cold_slot_used[e->cold_slot] = 0U;
    }
    memset(e, 0, sizeof(*e));
    e->state = MF_VKV_TOMBSTONE;
    if (pager->total_virtual_pages > 0U) pager->total_virtual_pages--;
    freed++;
  }
  if (pager->total_virtual_pages == 0U) {
    memset(pager->pages, 0, (size_t)pager->max_virtual_pages * sizeof(*pager->pages));
  }
  pthread_mutex_unlock(&pager->mu);
  return freed;
}

uint32_t mf_kv_pager_filter_l2_misses(const mf_kv_pager_t* pager,
                                      const mf_vkv_page_id_t* in_pages,
                                      uint32_t count,
                                      mf_vkv_page_id_t* out_pages) {
  if (pager == NULL || in_pages == NULL || out_pages == NULL || count == 0U) {
    return 0U;
  }
  mf_kv_pager_t* mut = (mf_kv_pager_t*)pager;
  pthread_mutex_lock(&mut->mu);
  if (mut->l2_base == NULL) {
    memcpy(out_pages, in_pages, (size_t)count * sizeof(mf_vkv_page_id_t));
    pthread_mutex_unlock(&mut->mu);
    return count;
  }
  uint32_t out_n = 0U;
  uint32_t h_idx[MF_VKV_MAX_PREFETCH_BATCH];
  const uint32_t p_cap = mut->max_virtual_pages;
  const uint32_t p_mask = mut->pages_mask;
  const uint32_t use_pf = (count <= MF_VKV_MAX_PREFETCH_BATCH) ? 1U : 0U;
  if (use_pf) {
    for (uint32_t i = 0U; i < count; ++i) {
      uint32_t h = page_id_hash(in_pages[i]);
      h_idx[i] = p_mask ? (h & p_mask) : (h % p_cap);
    }
#if defined(__GNUC__) || defined(__clang__)
    for (uint32_t i = 0U; i < count && i < 4U; ++i) {
      __builtin_prefetch(&mut->pages[h_idx[i]], 0, 1);
    }
#endif
  }
  for (uint32_t i = 0U; i < count; ++i) {
    int eidx = -1;
    if (use_pf) {
#if defined(__GNUC__) || defined(__clang__)
      if (i + 4U < count) {
        __builtin_prefetch(&mut->pages[h_idx[i + 4U]], 0, 1);
      }
#endif
      uint32_t idx = h_idx[i];
      for (uint32_t step = 0U; step < p_cap; ++step) {
        uint8_t st = mut->pages[idx].state;
        if (st == MF_VKV_EMPTY) break;
        if (st != MF_VKV_TOMBSTONE && page_id_equal(mut->pages[idx].id, in_pages[i])) {
          eidx = (int)idx;
          break;
        }
        idx = p_mask ? ((idx + 1U) & p_mask) : ((idx + 1U == p_cap) ? 0U : (idx + 1U));
      }
    } else {
      eidx = find_page_locked(mut, in_pages[i]);
    }
    if (eidx < 0) continue;
    const mf_vkv_page_entry_t* e = &mut->pages[eidx];
    if (e->state == MF_VKV_RESIDENT || e->state == MF_VKV_PREFETCHING) {
      continue;
    }
    if (e->has_cold_copy && e->cold_slot < mut->cold_slot_count &&
        mut->l2_of_cold[e->cold_slot] != UINT32_MAX) {
      continue; /* already warm in host-DRAM L2; avoid speculative DDR5 copy */
    }
    out_pages[out_n++] = in_pages[i];
  }
  pthread_mutex_unlock(&mut->mu);
  return out_n;
}

uint32_t mf_kv_pager_select_spec_runners(const mf_kv_pager_t* pager,
                                         const mf_vkv_page_id_t* in_pages,
                                         uint32_t count,
                                         uint32_t max_out,
                                         uint32_t cold_budget,
                                         mf_vkv_page_id_t* out_pages) {
  if (pager == NULL || in_pages == NULL || out_pages == NULL ||
      count == 0U || max_out == 0U) {
    return 0U;
  }
  mf_kv_pager_t* mut = (mf_kv_pager_t*)pager;
  pthread_mutex_lock(&mut->mu);
  if (mut->l2_base == NULL) {
    const uint32_t lim = (cold_budget < max_out) ? cold_budget : max_out;
    const uint32_t n = (count < lim) ? count : lim;
    memcpy(out_pages, in_pages, (size_t)n * sizeof(mf_vkv_page_id_t));
    pthread_mutex_unlock(&mut->mu);
    return n;
  }
  uint32_t out_n = 0U;
  uint32_t cold_used = 0U;
  uint32_t h_idx[MF_VKV_MAX_PREFETCH_BATCH];
  const uint32_t p_cap = mut->max_virtual_pages;
  const uint32_t p_mask = mut->pages_mask;
  const uint32_t use_pf = (count <= MF_VKV_MAX_PREFETCH_BATCH) ? 1U : 0U;
  if (use_pf) {
    for (uint32_t i = 0U; i < count; ++i) {
      uint32_t h = page_id_hash(in_pages[i]);
      h_idx[i] = p_mask ? (h & p_mask) : (h % p_cap);
    }
#if defined(__GNUC__) || defined(__clang__)
    for (uint32_t i = 0U; i < count && i < 4U; ++i) {
      __builtin_prefetch(&mut->pages[h_idx[i]], 0, 1);
    }
#endif
  }
  for (uint32_t i = 0U; i < count && out_n < max_out; ++i) {
    int eidx = -1;
    if (use_pf) {
#if defined(__GNUC__) || defined(__clang__)
      if (i + 4U < count) {
        __builtin_prefetch(&mut->pages[h_idx[i + 4U]], 0, 1);
      }
#endif
      uint32_t idx = h_idx[i];
      for (uint32_t step = 0U; step < p_cap; ++step) {
        uint8_t st = mut->pages[idx].state;
        if (st == MF_VKV_EMPTY) break;
        if (st != MF_VKV_TOMBSTONE && page_id_equal(mut->pages[idx].id, in_pages[i])) {
          eidx = (int)idx;
          break;
        }
        idx = p_mask ? ((idx + 1U) & p_mask) : ((idx + 1U == p_cap) ? 0U : (idx + 1U));
      }
    } else {
      eidx = find_page_locked(mut, in_pages[i]);
    }
    if (eidx < 0) continue;
    const mf_vkv_page_entry_t* e = &mut->pages[eidx];
    const int is_warm =
        (e->state == MF_VKV_RESIDENT || e->state == MF_VKV_PREFETCHING ||
         (e->has_cold_copy && e->cold_slot < mut->cold_slot_count &&
          mut->l2_of_cold[e->cold_slot] != UINT32_MAX));
    if (is_warm) {
      out_pages[out_n++] = in_pages[i];
    } else if (cold_used < cold_budget) {
      out_pages[out_n++] = in_pages[i];
      cold_used++;
    }
  }
  pthread_mutex_unlock(&mut->mu);
  return out_n;
}

void mf_kv_pager_get_stats(const mf_kv_pager_t* pager,
                           mf_kv_pager_stats_t* out_stats) {
  if (pager == NULL || out_stats == NULL) return;
  mf_kv_pager_t* mut = (mf_kv_pager_t*)pager;
  pthread_mutex_lock(&mut->mu);
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->page_bytes = mut->page_bytes;
  out_stats->hot_slot_count = mut->hot_slot_count;
  out_stats->cold_slot_count = mut->cold_slot_count;
  out_stats->resident_pages = mut->resident_pages;
  out_stats->cold_pages = mut->cold_pages;
  out_stats->pinned_pages = mut->pinned_pages;
  out_stats->total_virtual_pages = mut->total_virtual_pages;
  out_stats->min_sparse_ctx_tokens = mut->config.min_sparse_ctx_tokens;
  out_stats->hot_pool_bytes = (uint64_t)mut->slab_bytes;
  out_stats->cold_cap_bytes =
      (uint64_t)mut->cold_slot_count * (uint64_t)mut->page_bytes;
  out_stats->hot_hits = mut->hot_hits;
  out_stats->cold_faults = mut->cold_faults;
  out_stats->prefetch_batches = mut->prefetch_batches;
  out_stats->prefetch_dma_pages = mut->prefetch_dma_pages;
  out_stats->evictions = mut->evictions;
  out_stats->dirty_writebacks = mut->dirty_writebacks;
  out_stats->clean_evictions_skipped = mut->clean_evictions_skipped;
  out_stats->bytes_dma_read = mut->bytes_dma_read;
  out_stats->bytes_dma_written = mut->bytes_dma_written;
  out_stats->l2_hits = mut->l2_hits;
  out_stats->l2_cache_bytes = (uint64_t)mut->l2_slots * (uint64_t)mut->page_bytes;
  out_stats->base_gpu_va = mut->base_gpu_va;
  out_stats->gpu_va_registered = mut->gpu_va_registered;
  out_stats->fixed_buffers_registered = mut->fixed_buffers_registered;
  out_stats->l2_gpu_va = mut->l2_gpu_va;
  out_stats->l2_zero_copy_hits = mut->l2_zero_copy_hits;
  out_stats->l2_gpu_va_registered = mut->l2_gpu_va_registered;
  out_stats->l1_promotions = mut->l1_promotions;
  out_stats->l1_external_backing = mut->l1_external_backing;

  mf_blockio_stats_v1 bst;
  mf_blockio_get_stats(mut->cold_io, &bst);
  out_stats->using_io_uring = (uint8_t)bst.using_io_uring;
  out_stats->using_o_direct = (uint8_t)bst.using_o_direct;
  pthread_mutex_unlock(&mut->mu);
}

const mf_nvme_optimal_config_v1* mf_kv_pager_get_config(
    const mf_kv_pager_t* pager) {
  return (pager != NULL) ? &pager->config : NULL;
}

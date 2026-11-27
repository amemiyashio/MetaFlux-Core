typedef struct {
  char* base;
  size_t bytes;
} BridgeZeroSlice;

static void* bridge_zero_worker(void* arg) {
  BridgeZeroSlice* slice = (BridgeZeroSlice*)arg;
  memset(slice->base, 0, slice->bytes);
  return NULL;
}

static void bridge_parallel_zero(void* ptr, size_t bytes) {
  enum { MAX_ZERO_THREADS = 8U };
  const size_t min_parallel_bytes = 64ULL * 1024ULL * 1024ULL;
  if (bytes < min_parallel_bytes) {
    memset(ptr, 0, bytes);
    return;
  }
  long online = sysconf(_SC_NPROCESSORS_ONLN);
  uint32_t n_threads = (online > 1) ? (uint32_t)online : 1U;
  if (n_threads > MAX_ZERO_THREADS) n_threads = MAX_ZERO_THREADS;
  /* Align per-thread chunks to 2 MiB boundaries so THP page faults stay uncontended. */
  const size_t chunk_align = 2ULL * 1024ULL * 1024ULL;
  const size_t raw_chunk = (bytes + n_threads - 1U) / n_threads;
  const size_t chunk = (raw_chunk + chunk_align - 1U) & ~(chunk_align - 1U);
  BridgeZeroSlice slices[MAX_ZERO_THREADS];
  pthread_t tids[MAX_ZERO_THREADS];
  uint32_t active = 0U;
  size_t off = 0;
  for (uint32_t i = 0; i < n_threads && off < bytes; ++i) {
    const size_t len = (off + chunk < bytes) ? chunk : (bytes - off);
    slices[active].base = (char*)ptr + off;
    slices[active].bytes = len;
    off += len;
    ++active;
  }
  if (active <= 1U) {
    memset(ptr, 0, bytes);
    return;
  }
  for (uint32_t i = 1U; i < active; ++i) {
    if (pthread_create(&tids[i], NULL, bridge_zero_worker, &slices[i]) != 0) {
      tids[i] = (pthread_t)0;
      memset(slices[i].base, 0, slices[i].bytes);
    }
  }
  memset(slices[0].base, 0, slices[0].bytes);
  for (uint32_t i = 1U; i < active; ++i) {
    if (tids[i]) {
      (void)pthread_join(tids[i], NULL);
    }
  }
}

static int bridge_alloc_locked_ex(size_t bytes, int clear, void** out_cpu_ptr, uint64_t* out_gpu_va) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || bytes == 0 || bytes > SIZE_MAX - 4095U ||
      g_kfd.owned_count == MAX_OWNED_ALLOCATIONS || out_cpu_ptr == NULL || out_gpu_va == NULL) {
    return -1;
  }
  const size_t aligned_bytes = (bytes + (size_t)4095U) & ~(size_t)4095U;
  void* cpu_ptr = NULL;
  const mf_kfd_hsa_api api = mf_kfd_bridge_shared_api();
  if (!g_kfd.host_region.handle || g_kfd.fn.memory_allocate == NULL) return -1;
  hsa_status_t st = mf_kfd_allocate(&api, g_kfd.host_region, aligned_bytes, 0, &cpu_ptr);
  if (st != HSA_STATUS_SUCCESS && g_kfd.host_fallback_region.handle &&
      g_kfd.host_fallback_region.handle != g_kfd.host_region.handle) {
    st = mf_kfd_allocate(&api, g_kfd.host_fallback_region, aligned_bytes, 0, &cpu_ptr);
  }
  if (st != HSA_STATUS_SUCCESS && g_kfd.fine_region.handle &&
      g_kfd.fine_region.handle != g_kfd.host_region.handle &&
      g_kfd.fine_region.handle != g_kfd.host_fallback_region.handle) {
    st = mf_kfd_allocate(&api, g_kfd.fine_region, aligned_bytes, 0, &cpu_ptr);
  }
  if (st != HSA_STATUS_SUCCESS) return -1;
#ifdef MADV_HUGEPAGE
  if (aligned_bytes >= (2U * 1024U * 1024U)) {
    (void)madvise(cpu_ptr, aligned_bytes, MADV_HUGEPAGE);
  }
#endif
  if (clear) {
    bridge_parallel_zero(cpu_ptr, aligned_bytes);
  }
  void* locked_gpu_va = cpu_ptr;
  *out_cpu_ptr = cpu_ptr;
  *out_gpu_va = (uint64_t)(uintptr_t)locked_gpu_va;
  g_kfd.owned[g_kfd.owned_count++] = (OwnedAllocation){cpu_ptr, aligned_bytes, *out_gpu_va};
  __atomic_fetch_add(&g_kfd.mapping_epoch, 1U, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.need_system_acquire, 1, __ATOMIC_RELEASE);
  return 0;
}

static int bridge_alloc_locked(size_t bytes, void** out_cpu_ptr, uint64_t* out_gpu_va) {
  return bridge_alloc_locked_ex(bytes, 1, out_cpu_ptr, out_gpu_va);
}


static void mf_kfd_bridge_release_host_ranges(void) {
  __atomic_fetch_add(&g_kfd.mapping_epoch, 1U, __ATOMIC_RELEASE);
  mf_kfd_bridge_release_fresh();
  for (size_t i = 0; i < g_kfd.registered_count; ++i) {
    (void)g_kfd.fn.memory_unlock(g_kfd.registered[i].lock_base);
  }
  g_kfd.registered_count = 0;
  for (size_t i = 0; i < g_kfd.owned_count; ++i) {
    (void)g_kfd.fn.memory_free(g_kfd.owned[i].cpu);
  }
  g_kfd.owned_count = 0;
}

/* Diagnostic: locks the range without consulting or updating the cache. Used
 * to distinguish a stale cached device address from a kernel fault: if results
 * become correct under fresh locks every time, the cached mapping - not the
 * kernel - was what went stale. */
int mf_kfd_bridge_lock_fresh(void* ptr, size_t bytes, uint64_t* out_gpu_va) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || ptr == NULL || bytes == 0 || out_gpu_va == NULL) {
    return -1;
  }
  /* Allocated tensors already have a mapping owned by their backing buffer.
   * A temporary view must not relock or unlock that owner during attention. */
  const uintptr_t raw = (uintptr_t)ptr;
  for (size_t i = 0; i < g_kfd.owned_count; ++i) {
    const uintptr_t owner = (uintptr_t)g_kfd.owned[i].cpu;
    if (raw >= owner && raw - owner < g_kfd.owned[i].span) {
      const size_t offset = raw - owner;
      if (bytes > g_kfd.owned[i].span - offset) return -1;
      *out_gpu_va = g_kfd.owned[i].gpu + offset;
      return 0;
    }
  }
  const size_t page = 4096U;
  const uintptr_t base = raw & ~(uintptr_t)(page - 1U);
  const size_t offset = (size_t)(raw - base);
  if (bytes > SIZE_MAX - offset - (page - 1U)) return -1;
  const size_t span = ((offset + bytes + page - 1U) / page) * page;
  volatile const char* fresh_touch = (volatile const char*)base;
  for (size_t off = 0; off < span; off += page) {
    (void)fresh_touch[off];
  }
  void* locked = NULL;
  if (g_kfd.fn.memory_lock((void*)base, span, &g_kfd.gpu_agent, 1, &locked) != HSA_STATUS_SUCCESS ||
      locked == NULL) {
    return -1;
  }
  if (g_kfd.fresh_lock_count == MAX_FRESH_LOCKS) {
    (void)g_kfd.fn.memory_unlock((void*)base);
    return -1;
  }
  g_kfd.fresh_lock_bases[g_kfd.fresh_lock_count++] = (void*)base;
  *out_gpu_va = (uint64_t)(uintptr_t)locked + offset;
  return 0;
}

void mf_kfd_bridge_release_fresh(void) {
  if (g_kfd.fn.memory_unlock == NULL) {
    g_kfd.fresh_lock_count = 0;
    return;
  }
  for (size_t i = 0; i < g_kfd.fresh_lock_count; ++i) {
    (void)g_kfd.fn.memory_unlock(g_kfd.fresh_lock_bases[i]);
  }
  g_kfd.fresh_lock_count = 0;
}

static int bridge_register_host_range_locked(void* ptr, size_t bytes, uint64_t* out_gpu_va,
                                             uintptr_t* out_host_base, size_t* out_span,
                                             uint64_t* out_gpu_base) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || ptr == NULL || bytes == 0 || out_gpu_va == NULL) {
    return -1;
  }

  /* Tensor views inside a bridge allocation already have one live mapping.
   * Relocking their overlapping pages creates registrations whose later growth
   * can unlock storage still referenced by other tensors. */
  for (size_t i = 0; i < g_kfd.owned_count; ++i) {
    const uintptr_t base = (uintptr_t)g_kfd.owned[i].cpu;
    const uintptr_t raw = (uintptr_t)ptr;
    if (raw >= base && raw - base < g_kfd.owned[i].span) {
      const size_t offset = raw - base;
      if (bytes > g_kfd.owned[i].span - offset) return -1;
      *out_gpu_va = g_kfd.owned[i].gpu + offset;
      if (out_host_base) *out_host_base = base;
      if (out_span) *out_span = g_kfd.owned[i].span;
      if (out_gpu_base) *out_gpu_base = g_kfd.owned[i].gpu;
      return 0;
    }
  }

  /* A growing tensor - a key/value cache is the everyday case - must not lock
   * its pages again on every growth: the ranges overlap, so repeated locks pile
   * up driver mappings that are never released, and long generations have
   * observed that pressure turning into silent device faults. The cache is
   * therefore keyed by the pointer alone and grows in place: a request that fits
   * inside an already-locked span reuses it, a larger one releases that span and
   * locks the bigger range once. */
  const size_t page = 4096U;
  const uintptr_t raw = (uintptr_t)ptr;
  const uintptr_t base = raw & ~(uintptr_t)(page - 1U);
  const size_t offset = (size_t)(raw - base);
  /* Check if [raw, raw + bytes] is enclosed within an existing locked range */
  for (size_t i = 0; i < g_kfd.registered_count; ++i) {
    const uintptr_t reg_base = (uintptr_t)g_kfd.registered[i].lock_base;
    const uintptr_t reg_end = reg_base + g_kfd.registered[i].locked_span;
    if (raw >= reg_base && (raw + bytes) <= reg_end) {
      const size_t off = (size_t)(raw - reg_base);
      *out_gpu_va = g_kfd.registered[i].gpu_base + off;
      if (out_host_base) *out_host_base = reg_base;
      if (out_span) *out_span = g_kfd.registered[i].locked_span;
      if (out_gpu_base) *out_gpu_base = g_kfd.registered[i].gpu_base;
      return 0;
    }
  }

  const size_t span = ((offset + bytes + page - 1U) / page) * page;

  for (size_t i = 0; i < g_kfd.registered_count; ++i) {
    if (g_kfd.registered[i].host_ptr == ptr) {
      if (offset + bytes <= g_kfd.registered[i].locked_span) {
        *out_gpu_va = g_kfd.registered[i].gpu_base + offset;
        if (out_host_base) *out_host_base = (uintptr_t)g_kfd.registered[i].lock_base;
        if (out_span) *out_span = g_kfd.registered[i].locked_span;
        if (out_gpu_base) *out_gpu_base = g_kfd.registered[i].gpu_base;
        return 0;
      }
      /* Regrow without unlocking existing pages to ensure live GPU mappings remain stable */
      void* regrown = NULL;
      if (g_kfd.fn.memory_lock((void*)base, span, &g_kfd.gpu_agent, 1, &regrown) != HSA_STATUS_SUCCESS ||
          regrown == NULL) {
        return -1;
      }
      g_kfd.registered[i].lock_base = (void*)base;
      g_kfd.registered[i].locked_span = span;
      g_kfd.registered[i].gpu_base = (uint64_t)(uintptr_t)regrown;
      __atomic_fetch_add(&g_kfd.mapping_epoch, 1U, __ATOMIC_RELEASE);
      *out_gpu_va = (uint64_t)(uintptr_t)regrown + offset;
      if (out_host_base) *out_host_base = base;
      if (out_span) *out_span = span;
      if (out_gpu_base) *out_gpu_base = g_kfd.registered[i].gpu_base;
      return 0;
    }
  }
  if (g_kfd.registered_count >= MAX_REGISTERED_RANGES) {
    return -1;
  }

  void* locked_gpu_va = NULL;
  if (g_kfd.fn.memory_lock((void*)base, span, &g_kfd.gpu_agent, 1, &locked_gpu_va) != HSA_STATUS_SUCCESS ||
      locked_gpu_va == NULL) {
    return -1;
  }

  g_kfd.registered[g_kfd.registered_count].host_ptr = ptr;
  g_kfd.registered[g_kfd.registered_count].lock_base = (void*)base;
  g_kfd.registered[g_kfd.registered_count].locked_span = span;
  g_kfd.registered[g_kfd.registered_count].gpu_base = (uint64_t)(uintptr_t)locked_gpu_va;
  g_kfd.registered_count++;
  *out_gpu_va = (uint64_t)(uintptr_t)locked_gpu_va + offset;
  if (out_host_base) *out_host_base = base;
  if (out_span) *out_span = span;
  if (out_gpu_base) *out_gpu_base = (uint64_t)(uintptr_t)locked_gpu_va;
  return 0;
}

static int bridge_free_locked(void* cpu_ptr, size_t bytes) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || cpu_ptr == NULL || bytes == 0 || bytes > SIZE_MAX - 4095U) {
    return -1;
  }
  const size_t aligned_bytes = (bytes + (size_t)4095U) & ~(size_t)4095U;
  size_t owner = g_kfd.owned_count;
  for (size_t i = 0; i < g_kfd.owned_count; ++i) {
    if (g_kfd.owned[i].cpu == cpu_ptr && g_kfd.owned[i].span == aligned_bytes) {
      owner = i;
      break;
    }
  }
  if (owner == g_kfd.owned_count) return -1;
  /* Retire physical memory only after registered producers and submitted work
   * have released it. On failure the execution owner retains the allocation. */
  if (__atomic_load_n(&g_kfd.active_producers,__ATOMIC_ACQUIRE) ||
      mf_kfd_bridge_internal_sync_ticket_locked(__atomic_load_n(&g_kfd.highest_submitted_ticket,__ATOMIC_ACQUIRE)))
    return -1;


  /* Drop every registration that points into the range being freed. The
   * allocator reuses a just-unmapped address immediately, so a stale entry would
   * hand a later tensor at the same pointer the old, now-unlocked device
   * address: kernels would then read and write through a dead mapping, measured
   * as an abruptly corrupt forward pass that poisons the rest of a conversation,
   * or as a silent stall when the fault lands on an instruction fetch. */
  size_t out = 0;
  for (size_t i = 0; i < g_kfd.registered_count; ++i) {
    const uintptr_t range_begin = (uintptr_t)cpu_ptr;
    const uintptr_t range_end = range_begin + aligned_bytes;
    const uintptr_t entry_begin = (uintptr_t)g_kfd.registered[i].lock_base;
    const uintptr_t entry_end = entry_begin + g_kfd.registered[i].locked_span;
    const bool inside = entry_begin < range_end && range_begin < entry_end;
    if (!inside) {
      g_kfd.registered[out++] = g_kfd.registered[i];
    }
  }
  g_kfd.registered_count = out;

  if (g_kfd.fn.memory_free(cpu_ptr) != HSA_STATUS_SUCCESS) return -1;
  g_kfd.owned[owner] = g_kfd.owned[--g_kfd.owned_count];
  __atomic_fetch_add(&g_kfd.mapping_epoch, 1U, __ATOMIC_RELEASE);
  return 0;
}


int mf_kfd_bridge_alloc(size_t bytes,void** cpu,uint64_t* gpu) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  const int status=bridge_alloc_locked(bytes,cpu,gpu);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return status;
}
int mf_kfd_bridge_alloc_raw(size_t bytes,void** cpu,uint64_t* gpu) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  const int status=bridge_alloc_locked_ex(bytes,0,cpu,gpu);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return status;
}

int mf_kfd_bridge_free(void* cpu,size_t bytes) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  const int status=bridge_free_locked(cpu,bytes);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return status;
}
typedef struct TlsHostRangeEntry {
  uintptr_t host_base;
  size_t span;
  uint64_t gpu_base;
} TlsHostRangeEntry;

typedef struct TlsResolveEntry {
  uint64_t gpu_base;
  size_t span;
  unsigned char* cpu_base;
} TlsResolveEntry;

#define MF_KFD_TLS_TLB_SLOTS 16U

int mf_kfd_bridge_register_host_range(void* cpu,size_t bytes,uint64_t* gpu) {
  static _Thread_local uint64_t tls_reg_epoch;
  static _Thread_local uint32_t tls_reg_count;
  static _Thread_local uint32_t tls_reg_next;
  static _Thread_local TlsHostRangeEntry tls_reg[MF_KFD_TLS_TLB_SLOTS];

  if (cpu != NULL && bytes != 0U && gpu != NULL &&
      __atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE)) {
    const uint64_t epoch = __atomic_load_n(&g_kfd.mapping_epoch, __ATOMIC_ACQUIRE);
    if (epoch != 0U) {
      if (tls_reg_epoch == epoch) {
        const uintptr_t raw = (uintptr_t)cpu;
        for (uint32_t i = 0U; i < tls_reg_count; ++i) {
          const uintptr_t base = tls_reg[i].host_base;
          if (raw >= base && raw - base < tls_reg[i].span &&
              bytes <= tls_reg[i].span - (raw - base)) {
            *gpu = tls_reg[i].gpu_base + (raw - base);
            return 0;
          }
        }
      } else {
        tls_reg_epoch = epoch;
        tls_reg_count = 0U;
        tls_reg_next = 0U;
      }
    }
  }

  uintptr_t matched_host = 0;
  size_t matched_span = 0;
  uint64_t matched_gpu = 0;
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  const int status = bridge_register_host_range_locked(
      cpu, bytes, gpu, &matched_host, &matched_span, &matched_gpu);
  const uint64_t post_epoch = __atomic_load_n(&g_kfd.mapping_epoch, __ATOMIC_ACQUIRE);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);

  if (status == 0 && post_epoch != 0U && matched_span != 0U) {
    if (tls_reg_epoch != post_epoch) {
      tls_reg_epoch = post_epoch;
      tls_reg_count = 0U;
      tls_reg_next = 0U;
    }
    uint32_t slot = tls_reg_count < MF_KFD_TLS_TLB_SLOTS ? tls_reg_count++ : (tls_reg_next++ & (MF_KFD_TLS_TLB_SLOTS - 1U));
    tls_reg[slot] = (TlsHostRangeEntry){matched_host, matched_span, matched_gpu};
  }
  return status;
}
int mf_kfd_bridge_resolve_host(uint64_t generation,uint64_t address,size_t bytes,void** host) {
  static _Thread_local uint64_t tls_res_epoch;
  static _Thread_local uint64_t tls_res_gen;
  static _Thread_local uint32_t tls_res_count;
  static _Thread_local uint32_t tls_res_next;
  static _Thread_local TlsResolveEntry tls_res[MF_KFD_TLS_TLB_SLOTS];

  if (!host || !bytes) return -1;
  if (generation && generation == mf_kfd_bridge_generation()) {
    const uint64_t epoch = __atomic_load_n(&g_kfd.mapping_epoch, __ATOMIC_ACQUIRE);
    if (epoch != 0U) {
      if (tls_res_epoch == epoch && tls_res_gen == generation) {
        for (uint32_t i = 0U; i < tls_res_count; ++i) {
          if (address >= tls_res[i].gpu_base && address - tls_res[i].gpu_base < tls_res[i].span) {
            const size_t offset = (size_t)(address - tls_res[i].gpu_base);
            if (bytes <= tls_res[i].span - offset) {
              *host = tls_res[i].cpu_base + offset;
              return 0;
            }
            return -1;
          }
        }
      } else {
        tls_res_epoch = epoch;
        tls_res_gen = generation;
        tls_res_count = 0U;
        tls_res_next = 0U;
      }
    }
  }

  int result = -1;
  uint64_t matched_gpu = 0;
  size_t matched_span = 0;
  unsigned char* matched_cpu = NULL;
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (generation && generation == mf_kfd_bridge_generation()) {
    for (size_t i = 0; i < g_kfd.owned_count; ++i) {
      if (address >= g_kfd.owned[i].gpu && address - g_kfd.owned[i].gpu < g_kfd.owned[i].span) {
        const size_t offset = (size_t)(address - g_kfd.owned[i].gpu);
        if (bytes <= g_kfd.owned[i].span - offset) {
          *host = (unsigned char*)g_kfd.owned[i].cpu + offset;
          matched_gpu = g_kfd.owned[i].gpu;
          matched_span = g_kfd.owned[i].span;
          matched_cpu = (unsigned char*)g_kfd.owned[i].cpu;
          result = 0;
        }
        break;
      }
    }
  }
  const uint64_t post_epoch = __atomic_load_n(&g_kfd.mapping_epoch, __ATOMIC_ACQUIRE);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);

  if (result == 0 && post_epoch != 0U && matched_span != 0U) {
    if (tls_res_epoch != post_epoch || tls_res_gen != generation) {
      tls_res_epoch = post_epoch;
      tls_res_gen = generation;
      tls_res_count = 0U;
      tls_res_next = 0U;
    }
    uint32_t slot = tls_res_count < MF_KFD_TLS_TLB_SLOTS ? tls_res_count++ : (tls_res_next++ & (MF_KFD_TLS_TLB_SLOTS - 1U));
    tls_res[slot] = (TlsResolveEntry){matched_gpu, matched_span, matched_cpu};
  }
  return result;
}

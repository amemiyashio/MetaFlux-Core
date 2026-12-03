static mf_kfd_hsa_api mf_kfd_bridge_shared_api(void) {
  const mf_kfd_hsa_api api = {
    g_kfd.fn.iterate_agents,
    g_kfd.fn.agent_get_info,
    g_kfd.fn.agent_iterate_regions,
    g_kfd.fn.region_get_info,
    g_kfd.fn.memory_allocate,
    g_kfd.fn.memory_free,
    g_kfd.fn.code_object_reader_create_from_memory,
    g_kfd.fn.code_object_reader_destroy,
    g_kfd.fn.executable_create_alt,
    g_kfd.fn.executable_destroy,
    g_kfd.fn.executable_load_agent_code_object,
    g_kfd.fn.executable_freeze,
    g_kfd.fn.signal_load_scacquire,
    g_kfd.fn.signal_wait_scacquire
  };
  return api;
}


void mf_kfd_bridge_set_test_launch_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data) {
  g_kfd.test_launch_pre_admission_pause_hook = hook;
  g_kfd.test_launch_pre_admission_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data) {
  g_kfd.test_sync_pre_admission_pause_hook = hook;
  g_kfd.test_sync_pre_admission_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_outer_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data) {
  g_kfd.test_sync_outer_pre_admission_pause_hook = hook;
  g_kfd.test_sync_outer_pre_admission_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_device_wait_hook(mf_kfd_test_sync_device_wait_hook_t hook, void* user_data) {
  g_kfd.test_sync_device_wait_hook = hook;
  g_kfd.test_sync_device_wait_user_data = user_data;
}

int mf_kfd_bridge_test_sync_at_device_wait(void) {
  return __atomic_load_n(&g_kfd.sync_at_device_wait, __ATOMIC_ACQUIRE);
}


void mf_kfd_bridge_set_test_gpu_gate_hook(mf_kfd_gpu_gate_hook_t hook, void* user_data) {
  g_kfd.test_gpu_gate_hook = hook;
  g_kfd.test_gpu_gate_user_data = user_data;
}

uint64_t mf_kfd_bridge_session_id(void) {
  return __atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_lowest_uncompleted_ticket(void) {
  return __atomic_load_n(&g_kfd.lowest_uncompleted_ticket, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_highest_submitted_ticket(void) {
  return __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_set_sync_timeout_ms(uint32_t ms) {
  __atomic_store_n(&g_kfd.sync_timeout_ns, (uint64_t)ms * 1000000ULL, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_test_corrupt_signal_handle(uint32_t slot_idx, uint64_t handle) {
  if (slot_idx < MF_KFD_SIGNAL_POOL) {
    g_kfd.signal_slots[slot_idx].signal.handle = handle;
  }
}

uint64_t mf_kfd_bridge_test_get_signal_handle(uint32_t slot_idx) {
  if (slot_idx < MF_KFD_SIGNAL_POOL) {
    return g_kfd.signal_slots[slot_idx].signal.handle;
  }
  return 0;
}

void mf_kfd_bridge_test_set_signal_slot_tickets(uint32_t slot_idx, uint64_t assigned_ticket, uint64_t completed_ticket) {
  if (slot_idx < MF_KFD_SIGNAL_POOL) {
    __atomic_store_n(&g_kfd.signal_slots[slot_idx].assigned_ticket, assigned_ticket, __ATOMIC_RELEASE);
    __atomic_store_n(&g_kfd.signal_slots[slot_idx].completed_ticket, completed_ticket, __ATOMIC_RELEASE);
  }
}

void mf_kfd_bridge_test_set_signal_pool_count(uint32_t count) {
  g_kfd.signal_pool_count = count;
}

void mf_kfd_bridge_test_set_shutting_down(int shutting_down) {
  __atomic_store_n(&g_kfd.shutting_down, shutting_down, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_test_set_highest_submitted_ticket(uint64_t ticket) {
  __atomic_store_n(&g_kfd.highest_submitted_ticket, ticket, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_test_set_lowest_uncompleted_ticket(uint64_t ticket) {
  __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, ticket, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_set_test_post_queue_reserve_hook(mf_kfd_post_queue_reserve_hook_t hook, void* user_data) {
  g_kfd.test_post_queue_reserve_hook = hook;
  g_kfd.test_post_queue_reserve_user_data = user_data;
}

void mf_kfd_bridge_set_test_producer_pause_hook(mf_kfd_producer_pause_hook_t hook, void* user_data) {
  g_kfd.test_producer_pause_hook = hook;
  g_kfd.test_producer_pause_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_pause_hook(mf_kfd_sync_pause_hook_t hook, void* user_data) {
  g_kfd.test_sync_pause_hook = hook;
  g_kfd.test_sync_pause_user_data = user_data;
}

uint32_t mf_kfd_bridge_active_syncs(void) {
  return __atomic_load_n(&g_kfd.active_syncs, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_set_test_init_pause_hook(mf_kfd_init_pause_hook_t hook, void* user_data) {
  g_kfd.test_init_pause_hook = hook;
  g_kfd.test_init_pause_user_data = user_data;
}

int mf_kfd_bridge_is_initializing(void) {
  return __atomic_load_n(&g_kfd.initializing, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_set_test_shutdown_wait_hook(mf_kfd_bridge_shutdown_wait_hook_t hook, void* user_data) {
  g_kfd.test_shutdown_wait_hook = hook;
  g_kfd.test_shutdown_wait_user_data = user_data;
}

int mf_kfd_bridge_is_shutdown_waiting(void) {
  return __atomic_load_n(&g_kfd.shutdown_at_drain_wait, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_inject_queue_destroy_failure(int enable) {
  g_kfd.inject_queue_destroy_failure = enable;
}

void mf_kfd_bridge_inject_sync_failure(int enable) {
  g_kfd.inject_sync_failure = enable;
}

void mf_kfd_bridge_set_producer_drain_timeout_ms(uint32_t ms) {
  __atomic_store_n(&g_kfd.producer_drain_timeout_ms, ms, __ATOMIC_RELEASE);
}

uint32_t mf_kfd_bridge_get_producer_drain_timeout_ms(void) {
  return __atomic_load_n(&g_kfd.producer_drain_timeout_ms, __ATOMIC_ACQUIRE);
}

int mf_kfd_bridge_test_has_reclaimed_resources(void) {
  return g_kfd.test_resources_reclaimed;
}

uint64_t mf_kfd_bridge_current_kernarg_offset(void) {
  return g_kfd.kernarg_offset;
}

uint32_t mf_kfd_bridge_active_producers(void) {
  return __atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE);
}


int mf_kfd_bridge_is_active(void) {
  return __atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_generation(void) {
  return __atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE)
      ? __atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE) : 0;
}

static hsa_status_t bridge_find_cpu_agent_cb(hsa_agent_t agent, void* data) {
  hsa_agent_t* out = (hsa_agent_t*)data;
  hsa_device_type_t type = HSA_DEVICE_TYPE_GPU;
  if (g_kfd.fn.agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) == HSA_STATUS_SUCCESS &&
      type == HSA_DEVICE_TYPE_CPU) {
    *out = agent;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

typedef struct BridgeCoarseSearch {
  hsa_region_t first_coarse;
  hsa_region_t second_coarse;
} BridgeCoarseSearch;

static hsa_status_t bridge_find_coarse_cb(hsa_region_t region, void* data) {
  BridgeCoarseSearch* s = (BridgeCoarseSearch*)data;
  hsa_region_segment_t seg = HSA_REGION_SEGMENT_GROUP;
  if (g_kfd.fn.region_get_info(region, HSA_REGION_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS ||
      seg != HSA_REGION_SEGMENT_GLOBAL) {
    return HSA_STATUS_SUCCESS;
  }
  bool allowed = false;
  if (g_kfd.fn.region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &allowed) != HSA_STATUS_SUCCESS ||
      !allowed) {
    return HSA_STATUS_SUCCESS;
  }
  uint32_t flags = 0;
  if (g_kfd.fn.region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS ||
      !(flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED)) {
    return HSA_STATUS_SUCCESS;
  }
  if (!s->first_coarse.handle) {
    s->first_coarse = region;
  } else if (!s->second_coarse.handle) {
    s->second_coarse = region;
  }
  return HSA_STATUS_SUCCESS;
}

static int bridge_region_cpu_accessible(hsa_region_t region) {
  if (!region.handle || !g_kfd.cpu_agent.handle || !g_kfd.fn.agent_memory_pool_get_info) {
    return 0;
  }
  hsa_amd_memory_pool_t pool = {region.handle};
  hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  if (g_kfd.fn.agent_memory_pool_get_info(g_kfd.cpu_agent, pool,
                                      HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access) != HSA_STATUS_SUCCESS) {
    return 0;
  }
  return access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
}

static void bridge_apply_runtime_wait_hints(const mf_power_policy_v1* pol) {
  if (pol == NULL) {
    return;
  }
  uint32_t active_poll = 0U;
  uint32_t spin_iters = 0U;
  uint32_t defer_lim = 16U;

  if (pol->wait_policy == MF_POWER_WAIT_INTERRUPT_C6) {
    active_poll = 0U;
    spin_iters = pol->spin_threshold_us > 0U ? pol->spin_threshold_us * 20U : 0U;
  } else if (pol->wait_policy == MF_POWER_WAIT_ACTIVE_POLL) {
    active_poll = 1U;
    spin_iters = pol->spin_threshold_us > 0U ? pol->spin_threshold_us * 20U : 4000U;
  } else if (pol->wait_policy == MF_POWER_WAIT_HYBRID_SPIN) {
    active_poll = 0U;
    spin_iters = pol->spin_threshold_us > 0U ? pol->spin_threshold_us * 20U : 4000U;
  } else {
    const char* w = getenv("MF_KFD_SYNC_WAIT");
    active_poll = (w != NULL && strcmp(w, "active") == 0) ? 1U : 0U;
    spin_iters = 0U;
  }
  if (pol->batch_coalesce_limit > 0U) {
    defer_lim = pol->batch_coalesce_limit > 64U ? 64U : pol->batch_coalesce_limit;
  }
  __atomic_store_n(&g_kfd.wait_active_poll, active_poll, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.wait_spin_iters, spin_iters, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.defer_doorbell_limit, defer_lim, __ATOMIC_RELEASE);
}

static void bridge_init_power_controller_locked(uint32_t cu_count) {
  if (g_kfd.power_ctrl != NULL) {
    mf_amd_power_destroy(g_kfd.power_ctrl);
    g_kfd.power_ctrl = NULL;
  }
  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = MF_AMD_PCI_VENDOR_ID;
  sel.drm_render_minor = -1;
  sel.drm_card_index = -1;
  sel.cu_count = cu_count;
  sel.is_kfd_backend = 1U;

  DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
  if (d != NULL) {
    struct dirent* ent = NULL;
    while ((ent = readdir(d)) != NULL) {
      if (ent->d_name[0] == '.') continue;
      char ppath[512];
      snprintf(ppath, sizeof(ppath), "/sys/class/kfd/kfd/topology/nodes/%s/properties", ent->d_name);
      FILE* f = fopen(ppath, "r");
      if (f == NULL) continue;
      char key[64];
      unsigned long val = 0UL;
      uint32_t vid = 0U, did = 0U, gfx = 0U, simd = 0U;
      int32_t rminor = -1;
      while (fscanf(f, "%63s %lu", key, &val) == 2) {
        if (strcmp(key, "vendor_id") == 0) vid = (uint32_t)val;
        else if (strcmp(key, "device_id") == 0) did = (uint32_t)val;
        else if (strcmp(key, "simd_count") == 0) simd = (uint32_t)val;
        else if (strcmp(key, "drm_render_minor") == 0) rminor = (int32_t)val;
        else if (strcmp(key, "gfx_target_version") == 0) {
          gfx = (val >= 10000UL) ? (uint32_t)((val / 10000UL) * 100UL + (val % 100UL))
                                 : (uint32_t)val;
        }
      }
      fclose(f);
      if (simd > 0U && did != 0U) {
        sel.vendor_id = vid != 0U ? vid : MF_AMD_PCI_VENDOR_ID;
        sel.device_id = did;
        sel.gfx_ip = gfx;
        sel.is_integrated_apu = (gfx == 1103U) ? 1U : 0U;
        sel.drm_render_minor = rminor;
        break;
      }
    }
    closedir(d);
  }

  g_kfd.power_ctrl = mf_amd_power_create(&sel);
  if (g_kfd.power_ctrl != NULL) {
    mf_power_caps_v1 caps;
    memset(&caps, 0, sizeof(caps));
    caps.struct_size = (uint32_t)sizeof(caps);
    if (mf_amd_power_query_caps(g_kfd.power_ctrl, &caps) == MF_BACKEND_SUCCESS) {
      mf_power_policy_v1 env_pol;
      if (mf_amd_power_resolve_from_environment(&caps, 1U, NULL, NULL, &env_pol) ==
          MF_BACKEND_SUCCESS) {
        if (env_pol.mode != MF_POWER_MODE_AUTO || env_pol.wait_policy != MF_POWER_WAIT_AUTO ||
            (env_pol.flags & MF_POWER_FLAG_EXPLICIT_SPIN_US) != 0U) {
          (void)mf_amd_power_apply_policy(g_kfd.power_ctrl, &env_pol, NULL);
        }
        bridge_apply_runtime_wait_hints(&env_pol);
      }
    }
  }
}

int mf_kfd_bridge_init(const void* code, size_t code_size) {
  if ((!code && code_size) || (code && !code_size)) return -1;
  if (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0 ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.initializing, __ATOMIC_ACQUIRE)) {
    fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior producers still active or shutdown/init in progress\n");
    return -1;
  }

  pthread_mutex_lock(&g_kfd.lifecycle_mutex);

  if (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0 ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.initializing, __ATOMIC_ACQUIRE)) {
    fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior producers still active or shutdown/init in progress\n");
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return -1;
  }

  __atomic_store_n(&g_kfd.initializing, 1, __ATOMIC_RELEASE);

  if (g_kfd.test_init_pause_hook) {
    g_kfd.test_init_pause_hook(g_kfd.test_init_pause_user_data);
  }

#define INIT_FAIL_RETURN(ret_val) do { \
  __atomic_store_n(&g_kfd.initializing, 0, __ATOMIC_RELEASE); \
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex); \
  return (ret_val); \
} while (0)

  if (__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) &&
      !__atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) &&
      g_kfd.hsa_queue != NULL) {
    INIT_FAIL_RETURN(0);
  }

  /* Handle ownership of residual resources from prior failed teardown */
  if (g_kfd.hsa_queue != NULL || g_kfd.executable.handle != 0 || g_kfd.extra_executable.handle != 0 ||
      g_kfd.reader.handle != 0 || g_kfd.kernarg_cpu != NULL) {
    if (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0 ||
        __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE)) {
      fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior producers still active or shutdown in progress\n");
      INIT_FAIL_RETURN(-1);
    }
    __atomic_store_n(&g_kfd.active, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&g_kfd.queue_wedged, 0, __ATOMIC_RELEASE);
    if (mf_kfd_bridge_internal_shutdown_locked() != 0) {
      fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior resources cannot be drained\n");
      INIT_FAIL_RETURN(-1);
    }
  }

  if (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0 ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE)) {
    INIT_FAIL_RETURN(-1);
  }

  /* Check device permissions before loading library */
  int kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (kfd_fd < 0) {
    INIT_FAIL_RETURN(-1);
  }
  close(kfd_fd);

  if (!g_kfd.hsa_lib) {
    char rocm_candidate_so1[512];
    char rocm_candidate_so[512];
    const char* rocm_path = getenv("ROCM_PATH");
    if (!rocm_path || rocm_path[0] == '\0') {
      rocm_path = getenv("ROCM_HOME");
    }

    /* Try multiple DSO names for ROCm runtime */
    const char* lib_candidates[8];
    size_t n = 0;
    if (rocm_path && rocm_path[0] != '\0') {
      snprintf(rocm_candidate_so1, sizeof(rocm_candidate_so1), "%s/lib/libhsa-runtime64.so.1", rocm_path);
      lib_candidates[n++] = rocm_candidate_so1;
      snprintf(rocm_candidate_so, sizeof(rocm_candidate_so), "%s/lib/libhsa-runtime64.so", rocm_path);
      lib_candidates[n++] = rocm_candidate_so;
    }
    lib_candidates[n++] = "libhsa-runtime64.so.1";
    lib_candidates[n++] = "libhsa-runtime64.so";
    lib_candidates[n++] = "/opt/rocm/lib/libhsa-runtime64.so.1";
    lib_candidates[n++] = "/opt/rocm/lib/libhsa-runtime64.so";
    lib_candidates[n] = NULL;

    void* lib = NULL;
    for (size_t i = 0; lib_candidates[i] != NULL; ++i) {
      lib = dlopen(lib_candidates[i], RTLD_NOW | RTLD_LOCAL);
      if (lib != NULL) break;
    }
    if (!lib) {
      INIT_FAIL_RETURN(-1);
    }

    g_kfd.hsa_lib = lib;

    #define LOAD_SYM(name, field) \
      do { \
        *(void**)(&g_kfd.fn.field) = dlsym(g_kfd.hsa_lib, name); \
        if (!g_kfd.fn.field) { \
          dlclose(g_kfd.hsa_lib); \
          g_kfd.hsa_lib = NULL; \
          INIT_FAIL_RETURN(-1); \
        } \
      } while (0)

    LOAD_SYM("hsa_init", init);
    LOAD_SYM("hsa_shut_down", shut_down);
    LOAD_SYM("hsa_iterate_agents", iterate_agents);
    LOAD_SYM("hsa_agent_get_info", agent_get_info);
    LOAD_SYM("hsa_queue_create", queue_create);
    LOAD_SYM("hsa_queue_destroy", queue_destroy);
    LOAD_SYM("hsa_signal_create", signal_create);
    LOAD_SYM("hsa_signal_destroy", signal_destroy);
    LOAD_SYM("hsa_signal_load_scacquire", signal_load_scacquire);
    LOAD_SYM("hsa_signal_store_screlease", signal_store_screlease);
    LOAD_SYM("hsa_signal_wait_scacquire", signal_wait_scacquire);
    LOAD_SYM("hsa_amd_memory_lock", memory_lock);
    LOAD_SYM("hsa_amd_memory_unlock", memory_unlock);
    LOAD_SYM("hsa_agent_iterate_regions", agent_iterate_regions);
    LOAD_SYM("hsa_region_get_info", region_get_info);
    LOAD_SYM("hsa_memory_allocate", memory_allocate);
    LOAD_SYM("hsa_memory_free", memory_free);
    LOAD_SYM("hsa_code_object_reader_create_from_memory", code_object_reader_create_from_memory);
    LOAD_SYM("hsa_code_object_reader_destroy", code_object_reader_destroy);
    LOAD_SYM("hsa_executable_create_alt", executable_create_alt);
    LOAD_SYM("hsa_executable_destroy", executable_destroy);
    LOAD_SYM("hsa_executable_load_agent_code_object", executable_load_agent_code_object);
    LOAD_SYM("hsa_executable_freeze", executable_freeze);
    LOAD_SYM("hsa_executable_get_symbol_by_name", executable_get_symbol_by_name);
    LOAD_SYM("hsa_executable_symbol_get_info", executable_symbol_get_info);
    #undef LOAD_SYM
    *(void**)(&g_kfd.fn.agent_memory_pool_get_info) = dlsym(g_kfd.hsa_lib, "hsa_amd_agent_memory_pool_get_info");

    if (g_kfd.fn.init() != HSA_STATUS_SUCCESS) {
      dlclose(g_kfd.hsa_lib);
      g_kfd.hsa_lib = NULL;
      INIT_FAIL_RETURN(-1);
    }
  }

  /* Discover AMD GPU agent */
  g_kfd.gpu_agent.handle = 0;
  const mf_kfd_hsa_api api = mf_kfd_bridge_shared_api();
  (void)mf_kfd_find_gpu(&api, &g_kfd.gpu_agent);
  if (g_kfd.gpu_agent.handle == 0) {
    fprintf(stderr, "DEBUG: g_kfd.gpu_agent.handle == 0\n");
    g_kfd.fn.shut_down();
    dlclose(g_kfd.hsa_lib);
    g_kfd.hsa_lib = NULL;
    INIT_FAIL_RETURN(-1);
  }

  g_kfd.cpu_agent.handle = 0;
  (void)g_kfd.fn.iterate_agents(bridge_find_cpu_agent_cb, &g_kfd.cpu_agent);

  g_kfd.host_region.handle = 0;
  g_kfd.host_fallback_region.handle = 0;
  g_kfd.fine_region.handle = 0;
  g_kfd.kernarg_region.handle = 0;
  mf_kfd_regions regions;
  (void)mf_kfd_find_regions(&api, g_kfd.gpu_agent, &regions);
  BridgeCoarseSearch coarse_search = {{0}, {0}};
  (void)g_kfd.fn.agent_iterate_regions(g_kfd.gpu_agent, bridge_find_coarse_cb, &coarse_search);
  const hsa_region_t gpu_coarse = bridge_region_cpu_accessible(coarse_search.first_coarse)
      ? coarse_search.first_coarse : (hsa_region_t){0};
  const hsa_region_t sys_coarse = bridge_region_cpu_accessible(coarse_search.second_coarse)
      ? coarse_search.second_coarse : (hsa_region_t){0};

  g_kfd.fine_region = regions.fine;
  const char* mem_region_env = getenv("MF_METAFLUX_MEM_REGION");
  if (mem_region_env && strcmp(mem_region_env, "fine") == 0) {
    g_kfd.host_region = regions.fine;
    g_kfd.host_fallback_region = (hsa_region_t){0};
  } else if (mem_region_env && strcmp(mem_region_env, "sys-coarse") == 0 && sys_coarse.handle) {
    g_kfd.host_region = sys_coarse;
    g_kfd.host_fallback_region = regions.fine;
  } else if (gpu_coarse.handle) {
    g_kfd.host_region = gpu_coarse;
    g_kfd.host_fallback_region = sys_coarse.handle ? sys_coarse : regions.fine;
  } else if (sys_coarse.handle) {
    g_kfd.host_region = sys_coarse;
    g_kfd.host_fallback_region = regions.fine;
  } else {
    g_kfd.host_region = regions.fine;
    g_kfd.host_fallback_region = (hsa_region_t){0};
  }
  g_kfd.kernarg_region = regions.fine_kernarg;
  __atomic_store_n(&g_kfd.need_system_acquire, 1, __ATOMIC_RELEASE);
  if (!g_kfd.host_region.handle || !g_kfd.kernarg_region.handle) {
    fprintf(stderr, "DEBUG: find_host_region failed\n");
    g_kfd.fn.shut_down();
    dlclose(g_kfd.hsa_lib);
    g_kfd.hsa_lib = NULL;
    INIT_FAIL_RETURN(-1);
  }

  /* Create hardware AQL queue with 1024 packets */
  hsa_queue_t* q = NULL;
  hsa_status_t q_status = g_kfd.fn.queue_create(
      g_kfd.gpu_agent, 1024, HSA_QUEUE_TYPE_MULTI, NULL, NULL, UINT32_MAX, UINT32_MAX, &q);
  if (q_status != HSA_STATUS_SUCCESS || q == NULL) {
    g_kfd.fn.shut_down();
    dlclose(g_kfd.hsa_lib);
    g_kfd.hsa_lib = NULL;
    INIT_FAIL_RETURN(-1);
  }

  g_kfd.hsa_queue = q;
  g_kfd.ring_packet_count = q->size;
  g_kfd.ring_packets = (AqlKernelDispatchPacket*)q->base_address;
  g_kfd.queue_hw = (AmdQueueHw*)q;
  {
    uint32_t cu_count = 0;
    if (g_kfd.fn.agent_get_info(g_kfd.gpu_agent,
                            (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT,
                            &cu_count) != HSA_STATUS_SUCCESS || cu_count == 0) {
      cu_count = (g_kfd.queue_hw && g_kfd.queue_hw->max_cu_id > 0) ? (g_kfd.queue_hw->max_cu_id + 1U) : 12U;
    }
    __atomic_store_n(&g_kfd.gpu_cu_count, cu_count, __ATOMIC_RELEASE);
  }

  /* Create completion signals in pool with explicit ticket tracking */
  for (uint32_t i = 0; i < MF_KFD_SIGNAL_POOL; ++i) {
    hsa_signal_t sig = {0};
    if (g_kfd.fn.signal_create(1, 0, NULL, &sig) != HSA_STATUS_SUCCESS) {
      g_kfd.signal_pool_count = i;
      break;
    }
    g_kfd.signal_slots[i].signal = sig;
    __atomic_store_n(&g_kfd.signal_slots[i].assigned_ticket, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_kfd.signal_slots[i].completed_ticket, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_kfd.signal_slots[i].no_completion_ticket, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_kfd.signal_slots[i].no_barrier_ticket, 0, __ATOMIC_RELAXED);
    g_kfd.signal_pool_count = i + 1U;
  }
  if (g_kfd.signal_pool_count == 0) {
    __atomic_store_n(&g_kfd.active, 1, __ATOMIC_RELEASE);
    mf_kfd_bridge_internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }
  __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.queue_wedged, 0, __ATOMIC_RELEASE);
  g_kfd.test_resources_reclaimed = 0;
  __atomic_store_n(&g_kfd.kernarg_in_flight_allocations, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.dispatch_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.highest_submitted_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.last_doorbell_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, 1, __ATOMIC_RELAXED);
  pthread_mutex_lock(&g_kfd.symbol_cache_mutex);
  g_kfd.kernel_cache_count = 0;
  pthread_mutex_unlock(&g_kfd.symbol_cache_mutex);
  if (g_kfd.fn.signal_create(1, 0, NULL, &g_kfd.completion_signal) != HSA_STATUS_SUCCESS) {
    __atomic_store_n(&g_kfd.active, 1, __ATOMIC_RELEASE);
    mf_kfd_bridge_internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }

  /* Allocate the argument ring from the runtime's coherent kernarg region. */
  if (g_kfd.fn.memory_allocate(g_kfd.kernarg_region, (size_t)KFD_KERNARG_RING_SIZE,
                           &g_kfd.kernarg_cpu) != HSA_STATUS_SUCCESS || g_kfd.kernarg_cpu == NULL) {
    __atomic_store_n(&g_kfd.active, 1, __ATOMIC_RELEASE);
    mf_kfd_bridge_internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }
  memset(g_kfd.kernarg_cpu, 0, (size_t)KFD_KERNARG_RING_SIZE);
  g_kfd.kernarg_gpu_va = (uint64_t)(uintptr_t)g_kfd.kernarg_cpu;

  /* Load the caller-supplied opaque code object. */
  if (code_size > 0) {
    mf_kfd_code_object object;
    const hsa_status_t status = mf_kfd_code_open(&api, g_kfd.gpu_agent,
        code, code_size, &object);
    g_kfd.reader = object.reader;
    g_kfd.executable = object.executable;
    if (status != HSA_STATUS_SUCCESS) {
      __atomic_store_n(&g_kfd.active, 1, __ATOMIC_RELEASE);
      (void)mf_kfd_bridge_internal_shutdown_locked();
      INIT_FAIL_RETURN(-1);
    }
  }

  /* Ensure no producers entered during initialization */
  if (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0) {
    mf_kfd_bridge_internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }

  __atomic_fetch_add(&g_kfd.session_id, 1U, __ATOMIC_RELEASE);
  __atomic_fetch_add(&g_kfd.mapping_epoch, 1U, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.active, 1, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.initializing, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.queue_wedged, 0, __ATOMIC_RELEASE);
  bridge_init_power_controller_locked(__atomic_load_n(&g_kfd.gpu_cu_count, __ATOMIC_ACQUIRE));
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return 0;
#undef INIT_FAIL_RETURN
}


static int mf_kfd_bridge_internal_shutdown_locked(void) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE)) return 0;
  __atomic_store_n(&g_kfd.shutting_down, 1, __ATOMIC_SEQ_CST);

  /* Drain any in-flight producers currently in launch_kernel */
  int producers_drained = 1;
  pthread_mutex_lock(&g_kfd.producer_mutex);
  if (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_SEQ_CST) > 0) {
    __atomic_store_n(&g_kfd.shutdown_at_drain_wait, 1, __ATOMIC_RELEASE);
    if (g_kfd.test_shutdown_wait_hook) {
      g_kfd.test_shutdown_wait_hook(g_kfd.test_shutdown_wait_user_data);
    }
    uint32_t timeout_ms = __atomic_load_n(&g_kfd.producer_drain_timeout_ms, __ATOMIC_ACQUIRE);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
      ts.tv_sec += 1;
      ts.tv_nsec -= 1000000000L;
    }
    while (__atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0) {
      int rc = pthread_cond_timedwait(&g_kfd.producer_cond, &g_kfd.producer_mutex, &ts);
      if (rc == ETIMEDOUT && __atomic_load_n(&g_kfd.active_producers, __ATOMIC_ACQUIRE) > 0) {
        producers_drained = 0;
        break;
      }
    }
    __atomic_store_n(&g_kfd.shutdown_at_drain_wait, 0, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&g_kfd.producer_mutex);

  if (!producers_drained) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: in-flight producers failed to drain, retaining all resources\n");
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    g_kfd.test_resources_reclaimed = 0;
    __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* Drain in-flight external sync callers before destroying queue or freeing signals */
  int syncs_drained = 1;
  pthread_mutex_lock(&g_kfd.sync_drain_mutex);
  if (__atomic_load_n(&g_kfd.active_syncs, __ATOMIC_SEQ_CST) > 0) {
    __atomic_store_n(&g_kfd.shutdown_at_drain_wait, 1, __ATOMIC_RELEASE);
    if (g_kfd.test_shutdown_wait_hook) {
      g_kfd.test_shutdown_wait_hook(g_kfd.test_shutdown_wait_user_data);
    }
    uint32_t timeout_ms = __atomic_load_n(&g_kfd.producer_drain_timeout_ms, __ATOMIC_ACQUIRE);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
      ts.tv_sec += 1;
      ts.tv_nsec -= 1000000000L;
    }
    while (__atomic_load_n(&g_kfd.active_syncs, __ATOMIC_ACQUIRE) > 0) {
      int rc = pthread_cond_timedwait(&g_kfd.sync_cond, &g_kfd.sync_drain_mutex, &ts);
      if (rc == ETIMEDOUT && __atomic_load_n(&g_kfd.active_syncs, __ATOMIC_ACQUIRE) > 0) {
        syncs_drained = 0;
        break;
      }
    }
    __atomic_store_n(&g_kfd.shutdown_at_drain_wait, 0, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&g_kfd.sync_drain_mutex);

  if (!syncs_drained) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: in-flight syncs failed to drain, retaining all resources\n");
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    g_kfd.test_resources_reclaimed = 0;
    __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* Drain any remaining in-flight dispatch before destroying queue or freeing resources.
   * Explicitly check the return value; do not discard! */
  int sync_rc = 0;
  if (g_kfd.inject_sync_failure) {
    sync_rc = -1;
  } else {
    const uint64_t target = __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
    sync_rc = mf_kfd_bridge_internal_sync_ticket_locked(target);
  }

  const int gpu_drained = (sync_rc==0 && !__atomic_load_n(&g_kfd.queue_wedged,__ATOMIC_ACQUIRE));
  if (!gpu_drained) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: teardown failed (producers_drained=%d, gpu_drained=%d, queue_destroy_ok=1); retaining resources\n",
            producers_drained, gpu_drained);
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    g_kfd.test_resources_reclaimed = 0;
    __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* Retire the queue before releasing code, arguments or completion signals. */
  int queue_destroy_ok = 1;
  if (g_kfd.inject_queue_destroy_failure) {
    queue_destroy_ok = 0;
  } else if (g_kfd.hsa_queue != NULL && g_kfd.fn.queue_destroy) {
    hsa_status_t qst = g_kfd.fn.queue_destroy(g_kfd.hsa_queue);
    if (qst != HSA_STATUS_SUCCESS) {
      queue_destroy_ok = 0;
    } else {
      g_kfd.hsa_queue = NULL;
      g_kfd.queue_hw = NULL;
      g_kfd.ring_packets = NULL;
    }
  }

  if (!queue_destroy_ok) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: teardown failed (producers_drained=%d, gpu_drained=%d, queue_destroy_ok=%d); retaining resources\n",
            producers_drained, gpu_drained, queue_destroy_ok);
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    g_kfd.test_resources_reclaimed = 0;
    __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* All drained and queue destroyed cleanly: reclaim all remaining resources */
  g_kfd.ring_packet_count = 0;

  pthread_mutex_lock(&g_kfd.symbol_cache_mutex);
  g_kfd.kernel_cache_count = 0;
  if (g_kfd.executable.handle != 0 && g_kfd.fn.executable_destroy) {
    g_kfd.fn.executable_destroy(g_kfd.executable);
    g_kfd.executable.handle = 0;
  }
  if (g_kfd.extra_executable.handle != 0 && g_kfd.fn.executable_destroy) {
    g_kfd.fn.executable_destroy(g_kfd.extra_executable);
    g_kfd.extra_executable.handle = 0;
  }
  if (g_kfd.reader.handle != 0 && g_kfd.fn.code_object_reader_destroy) {
    g_kfd.fn.code_object_reader_destroy(g_kfd.reader);
    g_kfd.reader.handle = 0;
  }
  pthread_mutex_unlock(&g_kfd.symbol_cache_mutex);

  if (g_kfd.kernarg_cpu != NULL && g_kfd.fn.memory_free) {
    g_kfd.fn.memory_free(g_kfd.kernarg_cpu);
    g_kfd.kernarg_cpu = NULL;
    g_kfd.kernarg_gpu_va = 0;
  }
  pthread_mutex_lock(&g_kfd.sync_mutex);
  if (g_kfd.fn.signal_destroy) {
    for (uint32_t i = 0; i < g_kfd.signal_pool_count; ++i) {
      if (g_kfd.signal_slots[i].signal.handle != 0) {
        g_kfd.fn.signal_destroy(g_kfd.signal_slots[i].signal);
        g_kfd.signal_slots[i].signal.handle = 0;
      }
      __atomic_store_n(&g_kfd.signal_slots[i].assigned_ticket, 0, __ATOMIC_RELAXED);
      __atomic_store_n(&g_kfd.signal_slots[i].completed_ticket, 0, __ATOMIC_RELAXED);
      __atomic_store_n(&g_kfd.signal_slots[i].no_completion_ticket, 0, __ATOMIC_RELAXED);
      __atomic_store_n(&g_kfd.signal_slots[i].no_barrier_ticket, 0, __ATOMIC_RELAXED);
    }
    g_kfd.signal_pool_count = 0;
  }
  if (g_kfd.completion_signal.handle != 0 && g_kfd.fn.signal_destroy) {
    g_kfd.fn.signal_destroy(g_kfd.completion_signal);
    g_kfd.completion_signal.handle = 0;
  }
  pthread_mutex_unlock(&g_kfd.sync_mutex);
  mf_kfd_bridge_release_host_ranges();
  g_kfd.test_resources_reclaimed = 1;
  __atomic_store_n(&g_kfd.queue_wedged, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.active, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.shutting_down, 0, __ATOMIC_RELEASE);

  pthread_mutex_lock(&g_kfd.symbol_cache_mutex);
  g_kfd.kernel_cache_count = 0;
  pthread_mutex_unlock(&g_kfd.symbol_cache_mutex);
  g_kfd.kernarg_offset = 0;
  __atomic_store_n(&g_kfd.kernarg_in_flight_allocations, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.dispatch_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.highest_submitted_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.last_doorbell_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, 1, __ATOMIC_RELAXED);
  g_kfd.host_region.handle = 0;
  g_kfd.host_fallback_region.handle = 0;
  g_kfd.fine_region.handle = 0;
  g_kfd.kernarg_region.handle = 0;
  g_kfd.cpu_agent.handle = 0;
  __atomic_store_n(&g_kfd.gpu_cu_count, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_kfd.need_system_acquire, 0, __ATOMIC_RELAXED);
  if (g_kfd.power_ctrl != NULL) {
    mf_amd_power_destroy(g_kfd.power_ctrl);
    g_kfd.power_ctrl = NULL;
  }
  __atomic_store_n(&g_kfd.wait_active_poll, 0U, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.wait_spin_iters, 0U, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.defer_doorbell_limit, 16U, __ATOMIC_RELEASE);
  return 0;
}

int mf_kfd_bridge_shutdown(void) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  int rc = mf_kfd_bridge_internal_shutdown_locked();
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return rc;
}


uint32_t mf_kfd_bridge_cu_count(void) {
  const uint32_t cu = __atomic_load_n(&g_kfd.gpu_cu_count, __ATOMIC_ACQUIRE);
  return cu > 0 ? cu : 12U;
}

mf_backend_status_v1 mf_kfd_bridge_query_power_caps(mf_power_caps_v1* out_caps) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (g_kfd.power_ctrl == NULL) {
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st = mf_amd_power_query_caps(g_kfd.power_ctrl, out_caps);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return st;
}

mf_backend_status_v1 mf_kfd_bridge_get_power_policy(mf_power_policy_v1* out_policy) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (g_kfd.power_ctrl == NULL) {
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st = mf_amd_power_get_policy(g_kfd.power_ctrl, out_policy);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return st;
}

mf_backend_status_v1 mf_kfd_bridge_set_power_policy(const mf_power_policy_v1* policy,
                                                    mf_power_telemetry_v1* out_telemetry) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (g_kfd.power_ctrl == NULL) {
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st =
      mf_amd_power_apply_policy(g_kfd.power_ctrl, policy, out_telemetry);
  mf_power_policy_v1 active;
  memset(&active, 0, sizeof(active));
  active.struct_size = (uint32_t)sizeof(active);
  if (mf_amd_power_get_policy(g_kfd.power_ctrl, &active) == MF_BACKEND_SUCCESS) {
    bridge_apply_runtime_wait_hints(&active);
  }
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return st;
}

mf_backend_status_v1 mf_kfd_bridge_read_power_telemetry(mf_power_telemetry_v1* out_telemetry) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (g_kfd.power_ctrl == NULL) {
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st = mf_amd_power_read_telemetry(g_kfd.power_ctrl, out_telemetry);
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return st;
}

mf_backend_status_v1 mf_kfd_bridge_restore_power(void) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (g_kfd.power_ctrl == NULL) {
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st = mf_amd_power_restore(g_kfd.power_ctrl);
  mf_power_policy_v1 active;
  memset(&active, 0, sizeof(active));
  active.struct_size = (uint32_t)sizeof(active);
  if (mf_amd_power_get_policy(g_kfd.power_ctrl, &active) == MF_BACKEND_SUCCESS) {
    bridge_apply_runtime_wait_hints(&active);
  }
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
  return st;
}

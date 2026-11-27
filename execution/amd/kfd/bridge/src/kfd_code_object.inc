/* Replaceable supplementary opaque code, fenced before replacement. */
int mf_kfd_bridge_load_extra_code_object(const char* path) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || path == NULL) {
    return -1;
  }
  FILE* stream = fopen(path, "rb");
  if (stream == NULL) {
    return -1;
  }
  if (fseek(stream, 0, SEEK_END) != 0) {
    fclose(stream);
    return -1;
  }
  const long size = ftell(stream);
  if (size <= 0) {
    fclose(stream);
    return -1;
  }
  rewind(stream);
  void* image = malloc((size_t)size);
  if (image == NULL) {
    fclose(stream);
    return -1;
  }
  const size_t read_bytes = fread(image, 1, (size_t)size, stream);
  fclose(stream);
  if (read_bytes != (size_t)size) {
    free(image);
    return -1;
  }

  const mf_kfd_hsa_api api = mf_kfd_bridge_shared_api();
  mf_kfd_code_object object;
  hsa_status_t status = mf_kfd_code_open(&api, g_kfd.gpu_agent, image, (size_t)size, &object);
  if (status == HSA_STATUS_SUCCESS && g_kfd.extra_executable.handle && mf_kfd_bridge_sync() != 0) {
    mf_kfd_code_close(&api, &object);
    status = HSA_STATUS_ERROR;
  }
  if (status == HSA_STATUS_SUCCESS) {
    if (g_kfd.extra_executable.handle) g_kfd.fn.executable_destroy(g_kfd.extra_executable);
    g_kfd.extra_executable = object.executable;
    g_kfd.kernel_cache_count = 0;
    (void)g_kfd.fn.code_object_reader_destroy(object.reader);
  }
  free(image);
  return status == HSA_STATUS_SUCCESS ? 0 : -1;
}


static int resolve_kernel_symbol(const char* symbol_name, hsa_executable_symbol_t* out_symbol) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || symbol_name == NULL || g_kfd.executable.handle == 0 || out_symbol == NULL) {
    return -1;
  }

  const char* target_name = symbol_name;

  char kd_name[256];
  if (strstr(target_name, ".kd") == NULL) {
    (void)snprintf(kd_name, sizeof(kd_name), "%s.kd", target_name);
  } else {
    (void)snprintf(kd_name, sizeof(kd_name), "%s", target_name);
  }

  hsa_status_t st = g_kfd.fn.executable_get_symbol_by_name(g_kfd.executable, kd_name, &g_kfd.gpu_agent, out_symbol);
  if (st != HSA_STATUS_SUCCESS) {
    st = g_kfd.fn.executable_get_symbol_by_name(g_kfd.executable, target_name, &g_kfd.gpu_agent, out_symbol);
  }
  if (st != HSA_STATUS_SUCCESS && target_name != symbol_name) {
    st = g_kfd.fn.executable_get_symbol_by_name(g_kfd.executable, symbol_name, &g_kfd.gpu_agent, out_symbol);
  }
  if (st != HSA_STATUS_SUCCESS && g_kfd.extra_executable.handle != 0) {
    st = g_kfd.fn.executable_get_symbol_by_name(g_kfd.extra_executable, kd_name, &g_kfd.gpu_agent, out_symbol);
    if (st != HSA_STATUS_SUCCESS) {
      st = g_kfd.fn.executable_get_symbol_by_name(g_kfd.extra_executable, target_name, &g_kfd.gpu_agent, out_symbol);
    }
  }
  return st == HSA_STATUS_SUCCESS ? 0 : -1;
}

uint64_t mf_kfd_bridge_get_kernel_object(const char* symbol_name) {
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || symbol_name == NULL || g_kfd.executable.handle == 0) {
    return 0;
  }
  /* Check cache first */
  for (size_t i = 0; i < g_kfd.kernel_cache_count; ++i) {
    if (g_kfd.kernel_cache[i].name == symbol_name || strcmp(g_kfd.kernel_cache[i].name, symbol_name) == 0) {
      return g_kfd.kernel_cache[i].kernel_object;
    }
  }

  hsa_executable_symbol_t symbol = {0};
  if (resolve_kernel_symbol(symbol_name, &symbol) != 0) {
    return 0;
  }

  uint64_t kernel_object = 0;
  hsa_status_t st = g_kfd.fn.executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel_object);
  if (st != HSA_STATUS_SUCCESS || kernel_object == 0) {
    return 0;
  }

  uint32_t group_segment_size = 0;
  int has_lds = (g_kfd.fn.executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_segment_size) == HSA_STATUS_SUCCESS);

  if (g_kfd.kernel_cache_count < MAX_CACHED_KERNELS) {
    g_kfd.kernel_cache[g_kfd.kernel_cache_count].name = symbol_name;
    g_kfd.kernel_cache[g_kfd.kernel_cache_count].kernel_object = kernel_object;
    g_kfd.kernel_cache[g_kfd.kernel_cache_count].group_segment_size = group_segment_size;
    g_kfd.kernel_cache[g_kfd.kernel_cache_count].has_group_segment_size = has_lds;
    g_kfd.kernel_cache_count++;
  }

  return kernel_object;
}

uint32_t mf_kfd_bridge_get_kernel_group_segment_size(const char* symbol_name) {
  uint32_t size = 0;
  (void)mf_kfd_bridge_query_kernel_group_segment_size(symbol_name, &size);
  return size;
}

int mf_kfd_bridge_query_kernel_group_segment_size(const char* symbol_name, uint32_t* size) {
  if (!size || !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) || symbol_name == NULL || g_kfd.executable.handle == 0) {
    return -1;
  }
  for (size_t i = 0; i < g_kfd.kernel_cache_count; ++i) {
    if ((g_kfd.kernel_cache[i].name == symbol_name || strcmp(g_kfd.kernel_cache[i].name, symbol_name) == 0) &&
        g_kfd.kernel_cache[i].has_group_segment_size) {
      *size = g_kfd.kernel_cache[i].group_segment_size;
      return 0;
    }
  }
  hsa_executable_symbol_t symbol = {0};
  if (resolve_kernel_symbol(symbol_name, &symbol) != 0) return -1;
  uint32_t group_segment_size = 0;
  hsa_status_t st = g_kfd.fn.executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_segment_size);
  if (st != HSA_STATUS_SUCCESS) return -1;
  *size = group_segment_size;
  for (size_t i = 0; i < g_kfd.kernel_cache_count; ++i) {
    if (g_kfd.kernel_cache[i].name == symbol_name || strcmp(g_kfd.kernel_cache[i].name, symbol_name) == 0) {
      g_kfd.kernel_cache[i].group_segment_size = group_segment_size;
      g_kfd.kernel_cache[i].has_group_segment_size = 1;
      break;
    }
  }
  return 0;
}

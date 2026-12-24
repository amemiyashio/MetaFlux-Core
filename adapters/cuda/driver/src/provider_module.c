#include "provider_internal.h"

uint8_t mf_module_deferred[MF_CUDA_MODULE_CAPACITY];
uint8_t mf_module_jiterator_flags[MF_CUDA_MODULE_CAPACITY];
uint8_t mf_module_jiterator_extra[MF_CUDA_MODULE_CAPACITY];
uint8_t mf_module_uses_baseline_cache[MF_CUDA_MODULE_CAPACITY];
mf_cuda_baseline_cache_entry mf_cuda_baseline_cache[MF_CUDA_BASELINE_CACHE_CAPACITY];
uint32_t mf_module_kernel_operation[MF_CUDA_MODULE_CAPACITY];
uint32_t mf_module_materialized_operation[MF_CUDA_MODULE_CAPACITY];
uint32_t mf_module_materialized_variant[MF_CUDA_MODULE_CAPACITY];
mf_cuda_module_mat_cache_entry mf_module_mat_cache[MF_CUDA_MODULE_CAPACITY];
char mf_function_names[MF_CUDA_FUNCTION_CAPACITY][512];
mf_cuda_function_route_cache_entry mf_function_route_cache[MF_CUDA_FUNCTION_CAPACITY];
const unsigned char* mf_module_blob[MF_CUDA_MODULE_CAPACITY];
size_t mf_module_blob_size[MF_CUDA_MODULE_CAPACITY];
uint32_t mf_kernel_entry_parsed[MF_CUDA_MODULE_CAPACITY];

#define MF_KERNEL_ENTRY_MAX UINT32_C(4095)
static struct {
  uint32_t module_index;
  uint32_t module_generation;
  uint32_t name_offset;
} mf_kernel_entries[MF_KERNEL_ENTRY_MAX];
static uint32_t mf_kernel_entry_count;
static char mf_kernel_arena[8 * 1024 * 1024];
static size_t mf_kernel_arena_used;

#if defined(METAFLUX_PROVIDER_TESTING)
void mf_cuda_module_reset_test_state_locked(void) {
  mf_cuda_h2d_stage_reset_local_locked();
  (void)memset(mf_cuda_global.memory_arg_cache_refs, 0,
               sizeof(mf_cuda_global.memory_arg_cache_refs));
  (void)memset(mf_cuda_global.memory_copy_cache_refs, 0,
               sizeof(mf_cuda_global.memory_copy_cache_refs));
  (void)memset(mf_cuda_global.memory_pending_refs, 0, sizeof(mf_cuda_global.memory_pending_refs));
  (void)memset(mf_module_deferred, 0, sizeof(mf_module_deferred));
  (void)memset(mf_module_jiterator_flags, 0, sizeof(mf_module_jiterator_flags));
  (void)memset(mf_module_jiterator_extra, 0, sizeof(mf_module_jiterator_extra));
  (void)memset(mf_module_uses_baseline_cache, 0, sizeof(mf_module_uses_baseline_cache));
  (void)memset(mf_cuda_baseline_cache, 0, sizeof(mf_cuda_baseline_cache));
  (void)memset(mf_module_kernel_operation, 0, sizeof(mf_module_kernel_operation));
  (void)memset(mf_module_materialized_operation, 0, sizeof(mf_module_materialized_operation));
  (void)memset(mf_module_materialized_variant, 0, sizeof(mf_module_materialized_variant));
  (void)memset(mf_module_mat_cache, 0, sizeof(mf_module_mat_cache));
  (void)memset(mf_function_route_cache, 0, sizeof(mf_function_route_cache));
  (void)memset(mf_module_blob, 0, sizeof(mf_module_blob));
  (void)memset(mf_module_blob_size, 0, sizeof(mf_module_blob_size));
  (void)memset(mf_kernel_entries, 0, sizeof(mf_kernel_entries));
  (void)memset(mf_kernel_entry_parsed, 0, sizeof(mf_kernel_entry_parsed));
  mf_kernel_entry_count = UINT32_C(0);
  mf_kernel_arena_used = (size_t)0;
}
#endif

static uint32_t mf_fatbin_read_u16(const unsigned char* base, size_t offset) {
  return (uint32_t)base[offset] | ((uint32_t)base[offset + 1] << 8U);
}

static uint32_t mf_fatbin_read_u32(const unsigned char* base, size_t offset) {
  return (uint32_t)base[offset] | ((uint32_t)base[offset + 1] << 8U) |
         ((uint32_t)base[offset + 2] << 16U) | ((uint32_t)base[offset + 3] << 24U);
}

static uint64_t mf_fatbin_read_u64(const unsigned char* base, size_t offset) {
  return (uint64_t)mf_fatbin_read_u32(base, offset) |
         ((uint64_t)mf_fatbin_read_u32(base, offset + 4) << 32U);
}

static int mf_kernel_arena_store(const char* name, size_t length, uint32_t* out_offset) {
  if (mf_kernel_arena_used + length + 1 > sizeof(mf_kernel_arena)) {
    return 0;
  }
  memcpy(mf_kernel_arena + mf_kernel_arena_used, name, length);
  mf_kernel_arena[mf_kernel_arena_used + length] = '\0';
  *out_offset = (uint32_t)mf_kernel_arena_used;
  mf_kernel_arena_used += length + 1;
  return 1;
}

static void mf_module_collect_elf_kernels(uint32_t module_index, uint32_t module_generation,
                                          const unsigned char* cubin, size_t size) {
  uint64_t section_offset = 0;
  uint16_t section_entry_size = 0;
  uint16_t section_count = 0;
  uint16_t section_index = 0;
  uint32_t symbol_table_offset = 0;
  uint32_t string_table_index = 0;
  uint64_t symbol_table_size = 0;
  const unsigned char* string_table = (const unsigned char*)0;
  uint32_t symbol_index = 0;
  if (size < 64 || cubin[0] != 0x7f || cubin[1] != 'E' || cubin[2] != 'L' || cubin[3] != 'F' ||
      cubin[4] != 2) {
    return;
  }
  section_offset = mf_fatbin_read_u64(cubin, 0x28);
  section_entry_size = (uint16_t)mf_fatbin_read_u16(cubin, 0x3a);
  section_count = (uint16_t)mf_fatbin_read_u16(cubin, 0x3c);
  if (section_entry_size < 64 || section_offset == 0 ||
      section_offset + (uint64_t)section_entry_size * section_count > size) {
    return;
  }
  uint64_t string_table_size = 0;
  for (section_index = 0; section_index < section_count; ++section_index) {
    const size_t section = (size_t)section_offset + (size_t)section_index * section_entry_size;
    if (mf_fatbin_read_u32(cubin, section + 4) == 2u) { /* SHT_SYMTAB */
      symbol_table_offset = mf_fatbin_read_u32(cubin, section + 24);
      symbol_table_size = mf_fatbin_read_u64(cubin, section + 32);
      string_table_index = mf_fatbin_read_u32(cubin, section + 40);
      break;
    }
  }
  if (symbol_table_offset == 0 || string_table_index >= section_count) {
    return;
  }
  {
    const size_t string_section =
        (size_t)section_offset + (size_t)string_table_index * section_entry_size;
    const uint64_t string_offset = mf_fatbin_read_u64(cubin, string_section + 24);
    const uint64_t string_size = mf_fatbin_read_u64(cubin, string_section + 32);
    if (string_offset >= size || string_offset + string_size > size) {
      return;
    }
    string_table = cubin + string_offset;
    if (string_table_size > size - string_offset) {
      symbol_table_size = 0; /* bound-check below rejects */
    }
    if (symbol_table_offset >= size || symbol_table_offset + symbol_table_size > size) {
      return;
    }
    for (symbol_index = 0; symbol_index * 24 < symbol_table_size; ++symbol_index) {
      const size_t symbol = (size_t)symbol_table_offset + (size_t)symbol_index * 24;
      const uint32_t name_offset = mf_fatbin_read_u32(cubin, symbol);
      const unsigned char info = cubin[symbol + 4];
      const char* name = (const char*)0;
      size_t length = 0;
      if ((info & 0xfu) != 2u || name_offset == 0) { /* STT_FUNC */
        continue;
      }
      if (name_offset >= string_size) {
        continue;
      }
      name = (const char*)string_table + name_offset;
      length = strlen(name);
      if (length == 0 || length >= 200 || name[0] == '$') {
        continue;
      }
      if (mf_kernel_entry_count >= MF_KERNEL_ENTRY_MAX) {
        return;
      }
      if (!mf_kernel_arena_store(name, length, &mf_kernel_entries[mf_kernel_entry_count].name_offset)) {
        return;
      }
      mf_kernel_entries[mf_kernel_entry_count].module_index = module_index;
      mf_kernel_entries[mf_kernel_entry_count].module_generation = module_generation;
      mf_kernel_entry_count += 1;
    }
  }
}

static void mf_module_parse_kernels(uint32_t module_index, uint32_t module_generation) {
  const unsigned char* blob = mf_module_blob[module_index];
  size_t size = mf_module_blob_size[module_index];
  size_t position = 0;
  uint32_t seen = mf_kernel_entry_parsed[module_index];
  if (seen != 0 || blob == (const unsigned char*)0 || size < 16) {
    return;
  }
  mf_kernel_entry_parsed[module_index] = 1;
  if (mf_fatbin_read_u32(blob, 0) != 0xba55ed50u) {
    return;
  }
  {
    uint64_t total = mf_fatbin_read_u64(blob, 8);
    if (total > size) {
      total = size;
    }
    position = (size_t)mf_fatbin_read_u16(blob, 4);
    while (position + 32 <= total) {
      const uint32_t kind = mf_fatbin_read_u16(blob, position);
      const uint32_t entry_header = mf_fatbin_read_u32(blob, position + 4);
      const uint64_t padded = mf_fatbin_read_u64(blob, position + 8);
      if ((kind != 1u && kind != 2u) || entry_header < 24 || padded == 0) {
        break;
      }
      if (kind == 2u && entry_header + padded <= total - position) {
        mf_module_collect_elf_kernels(module_index, module_generation,
                                      blob + position + entry_header,
                                      (size_t)padded);
      }
      position += entry_header + (size_t)padded;
    }
  }
}


static uint32_t mf_module_kernel_count(uint32_t module_index, uint32_t module_generation) {
  uint32_t index = 0;
  uint32_t count = 0;
  mf_module_parse_kernels(module_index, module_generation);
  for (index = 0; index < mf_kernel_entry_count; ++index) {
    if (mf_kernel_entries[index].module_index == module_index &&
        mf_kernel_entries[index].module_generation == module_generation) {
      count += 1;
    }
  }
  return count;
}
static uint32_t mf_cuda_transformer_entry_operation(const char* image) {
  /* Transformer-operator client modules (SDPA and RoPE) name their entry
     points "metaflux_<family>_<dtype>" so the launch adapter can normalize
     the client argument layout and materialize the matching daemon-owned
     baseline kernel. The dtype is read from the suffix directly following
     the family prefix; scanning for bare dtype substrings would misread PTX
     register names such as %f160. */
  static const char sdpa_prefix[] = "metaflux_sdpa_";
  static const char rope_prefix[] = "metaflux_rope_";
  const char* sdpa_entry = strstr(image, sdpa_prefix);
  const char* rope_entry = strstr(image, rope_prefix);
  const char* suffix = (const char*)0;
  int rope_family = 0;
  if (sdpa_entry != (char*)0) {
    suffix = sdpa_entry + (sizeof(sdpa_prefix) - 1U);
  } else if (rope_entry != (char*)0) {
    suffix = rope_entry + (sizeof(rope_prefix) - 1U);
    rope_family = 1;
  } else {
    return UINT32_C(0);
  }
  if (strncmp(suffix, "bf16", 4) == 0) {
    return rope_family ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1
                       : MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1;
  }
  if (strncmp(suffix, "f16", 3) == 0) {
    return rope_family ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1
                       : MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1;
  }
  if (strncmp(suffix, "f32", 3) == 0) {
    return rope_family ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1
                       : MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F32_V1;
  }
  return UINT32_C(0);
}

static int mf_module_parse_jiterator_elf64(const unsigned char* bytes, uint8_t* out_flags,
                                           uint8_t* out_extra) {
  if (bytes == (const unsigned char*)0 || out_flags == (uint8_t*)0 || bytes[5] != UINT8_C(1)) {
    return 0;
  }
  const uint64_t e_shoff = mf_fatbin_read_u64(bytes, (size_t)0x28);
  const uint32_t e_shentsize = mf_fatbin_read_u16(bytes, (size_t)0x3a);
  const uint32_t e_shnum = mf_fatbin_read_u16(bytes, (size_t)0x3c);
  const uint32_t e_shstrndx = mf_fatbin_read_u16(bytes, (size_t)0x3e);
  if (e_shoff < UINT64_C(64) || e_shoff > (UINT64_C(1) << 26U) || e_shentsize < UINT32_C(64) ||
      e_shentsize > UINT32_C(256) || e_shnum == UINT32_C(0) || e_shnum > UINT32_C(4096) ||
      e_shstrndx >= e_shnum) {
    return 0;
  }
  const uint64_t shstr_hdr = e_shoff + (uint64_t)e_shstrndx * (uint64_t)e_shentsize;
  const uint64_t shstr_off = mf_fatbin_read_u64(bytes, (size_t)shstr_hdr + (size_t)24);
  const uint64_t shstr_sz = mf_fatbin_read_u64(bytes, (size_t)shstr_hdr + (size_t)32);
  if (shstr_off < UINT64_C(64) || shstr_off > (UINT64_C(1) << 26U) || shstr_sz == UINT64_C(0) ||
      shstr_sz > (UINT64_C(1) << 22U)) {
    return 0;
  }
  uint8_t has_f2f = UINT8_C(0);
  uint8_t has_dfp = UINT8_C(0);
  uint8_t param2_trivial = UINT8_C(0);
  uint8_t stg_code = UINT8_C(0);
  uint8_t has_16bit_mem = UINT8_C(0);
  uint32_t max_ord = UINT32_C(0);
  uint32_t last_param_bytes = UINT32_C(0);
  int has_kparam = 0;
  for (uint32_t si = UINT32_C(0); si < e_shnum; ++si) {
    const size_t sh_hdr = (size_t)(e_shoff + (uint64_t)si * (uint64_t)e_shentsize);
    const uint32_t sh_name = mf_fatbin_read_u32(bytes, sh_hdr);
    const uint32_t sh_type = mf_fatbin_read_u32(bytes, sh_hdr + (size_t)4);
    const uint64_t sh_off = mf_fatbin_read_u64(bytes, sh_hdr + (size_t)24);
    const uint64_t sh_sz = mf_fatbin_read_u64(bytes, sh_hdr + (size_t)32);
    if (sh_type == UINT32_C(8) || sh_sz == UINT64_C(0) || sh_off < UINT64_C(64) ||
        sh_off > (UINT64_C(1) << 26U) || sh_sz > (UINT64_C(1) << 25U) ||
        (uint64_t)sh_name >= shstr_sz) {
      continue;
    }
    const char* sname = (const char*)(bytes + (size_t)shstr_off + (size_t)sh_name);
    const size_t rem_name = (size_t)(shstr_sz - (uint64_t)sh_name);
    if (rem_name >= (size_t)6 && memcmp(sname, ".text.", (size_t)6) == 0) {
      for (uint64_t pos = UINT64_C(0); pos + UINT64_C(16) <= sh_sz; pos += UINT64_C(16)) {
        const uint64_t lo = mf_fatbin_read_u64(bytes, (size_t)(sh_off + pos));
        const uint64_t hi = mf_fatbin_read_u64(bytes, (size_t)(sh_off + pos + UINT64_C(8)));
        const uint32_t op = (uint32_t)(lo & UINT64_C(0xfff));
        const uint32_t w = (uint32_t)((hi >> 8U) & UINT64_C(0xf));
        if (op == UINT32_C(0x304) || op == UINT32_C(0x230) ||
            (op == UINT32_C(0x23e) && (hi & UINT64_C(0x1000)) == UINT64_C(0))) {
          has_f2f = UINT8_C(1);
        }
        if (op == UINT32_C(0x229) || op == UINT32_C(0x22a) || op == UINT32_C(0x22b) ||
            op == UINT32_C(0x429) || op == UINT32_C(0x42a) || op == UINT32_C(0x42b) ||
            op == UINT32_C(0x829) || op == UINT32_C(0x82a) || op == UINT32_C(0x82b)) {
          has_dfp = UINT8_C(1);
        }
        if (op == UINT32_C(0x386) || op == UINT32_C(0x385) || op == UINT32_C(0x986)) {
          uint8_t code = UINT8_C(0);
          if (w == UINT32_C(0x5)) {
            code = UINT8_C(1);
            has_16bit_mem = UINT8_C(1);
          } else if (w == UINT32_C(0x9)) {
            code = UINT8_C(2);
          } else if (w == UINT32_C(0xb)) {
            code = UINT8_C(3);
          } else if (w == UINT32_C(0xd)) {
            code = UINT8_C(4);
          }
          if (code > stg_code) {
            stg_code = code;
          }
        }
        if ((op == UINT32_C(0x381) || op == UINT32_C(0x981)) && w == UINT32_C(0x5)) {
          has_16bit_mem = UINT8_C(1);
        }
      }
    } else if (rem_name >= (size_t)9 && memcmp(sname, ".nv.info.", (size_t)9) == 0) {
      const unsigned char* nv = bytes + (size_t)sh_off;
      uint64_t pos = UINT64_C(0);
      while (pos + UINT64_C(4) <= sh_sz) {
        const uint8_t fmt = nv[pos];
        const uint8_t attr = nv[pos + UINT64_C(1)];
        if (fmt == UINT8_C(0x01) || fmt == UINT8_C(0x02) || fmt == UINT8_C(0x03)) {
          pos += UINT64_C(4);
        } else if (fmt == UINT8_C(0x04)) {
          const uint32_t plen = mf_fatbin_read_u16(nv, (size_t)pos + (size_t)2);
          if (pos + UINT64_C(4) + (uint64_t)plen > sh_sz) {
            break;
          }
          if (attr == UINT8_C(0x17) && plen >= UINT32_C(12)) {
            const uint32_t ord = mf_fatbin_read_u16(nv, (size_t)pos + (size_t)8);
            const uint32_t size_hi = mf_fatbin_read_u32(nv, (size_t)pos + (size_t)12);
            const uint32_t pbytes = size_hi >> 18U;
            if (ord == UINT32_C(2) && pbytes <= UINT32_C(4)) {
              param2_trivial = UINT8_C(1);
            }
            if (has_kparam == 0 || ord >= max_ord) {
              has_kparam = 1;
              max_ord = ord;
              last_param_bytes = pbytes;
            }
          }
          pos += UINT64_C(4) + (uint64_t)plen;
        } else {
          break;
        }
      }
    }
  }
  *out_flags = (uint8_t)(UINT8_C(1) | (uint8_t)(has_f2f << 1U) | (uint8_t)(has_dfp << 2U) |
                         (uint8_t)(param2_trivial << 3U) |
                         (uint8_t)((stg_code & UINT8_C(7)) << 4U) |
                         (uint8_t)(has_16bit_mem << 7U));
  if (out_extra != (uint8_t*)0) {
    const uint8_t sz_code =
        (last_param_bytes == UINT32_C(4))
            ? UINT8_C(1)
            : ((last_param_bytes == UINT32_C(8)) ? UINT8_C(2) : UINT8_C(0));
    const uint8_t ord_lo = (uint8_t)(has_kparam != 0 ? (max_ord > UINT32_C(15) ? UINT32_C(15) : max_ord)
                                                     : UINT32_C(0));
    *out_extra = (uint8_t)(ord_lo | (uint8_t)(sz_code << 4U));
  }
  return 1;
}

CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  uint32_t context_index = 0;
  uint32_t module_index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_client_completion_v1 completion = {0};
  mf_cuda_command command;
  size_t image_size = 0;
  uint64_t artifact_id = 0;
  uint64_t artifact_generation = 0;
  uint16_t control_opcode = MF_CLIENT_CONTROL_ARTIFACT_REGISTER_V1;
  uint16_t control_flags = MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_PTX;
  uint32_t kernel_operation = UINT32_C(0);
  int defer_module_load = 0;
  CUresult result = CUDA_SUCCESS;
  if (module == (CUmodule*)0 || image == (const void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    if (mf_client_load_le32_v1((const uint8_t*)image) == MF_CLIENT_KERNEL_REQUEST_MAGIC_V1) {
      const mf_client_kernel_request_v1* request = (const mf_client_kernel_request_v1*)image;
      const uint64_t request_size = mf_client_load_le64_v1(request->bytes + 8);
      if (request_size > (uint64_t)(1U << 20U) ||
          mf_client_kernel_request_validate_v1((const uint8_t*)image, request_size) !=
              MF_CLIENT_CONTROL_OK) {
        result = CUDA_ERROR_INVALID_IMAGE;
      } else {
        image_size = (size_t)request_size;
        kernel_operation = mf_client_load_le32_v1(request->bytes + 20);
        defer_module_load =
            (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F32_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F64_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F32_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F64_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1);
        control_opcode = MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1;
        control_flags = MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD;
      }
    } else if (((const unsigned char*)image)[0] == UINT8_C(0x7f) &&
               ((const unsigned char*)image)[1] == (unsigned char)'E' &&
               ((const unsigned char*)image)[2] == (unsigned char)'L' &&
               ((const unsigned char*)image)[3] == (unsigned char)'F' &&
               ((const unsigned char*)image)[4] == UINT8_C(2)) {
      uint8_t jit_flags = UINT8_C(0);
      uint8_t jit_extra = UINT8_C(0);
      if (mf_module_parse_jiterator_elf64((const unsigned char*)image, &jit_flags, &jit_extra) ==
          0) {
        result = CUDA_ERROR_INVALID_IMAGE;
      } else {
        module_index = mf_cuda_free_module_slot();
        if (module_index == MF_CUDA_MODULE_CAPACITY) {
          result = CUDA_ERROR_OUT_OF_MEMORY;
        } else {
          result = mf_cuda_activate_locked(&mf_cuda_global.modules[module_index],
                                           MF_CUDA_OBJECT_MODULE, context->device_index,
                                           context_index);
        }
        if (result == CUDA_SUCCESS) {
          mf_cuda_object* rec = &mf_cuda_global.modules[module_index];
          rec->remote_id = UINT64_C(0);
          rec->remote_generation = UINT64_C(0);
          rec->materialized_id = UINT64_C(0);
          rec->materialized_generation = UINT64_C(0);
          mf_module_deferred[module_index] = UINT8_C(1);
          mf_module_uses_baseline_cache[module_index] = UINT8_C(1);
          mf_module_jiterator_flags[module_index] = jit_flags;
          mf_module_jiterator_extra[module_index] = jit_extra;
          mf_module_kernel_operation[module_index] = UINT32_C(0);
          mf_module_materialized_operation[module_index] = UINT32_C(0);
          mf_module_materialized_variant[module_index] = UINT32_C(0);
          (void)memset(&mf_module_mat_cache[module_index], 0,
                       sizeof(mf_module_mat_cache[module_index]));
          mf_module_blob[module_index] = (const unsigned char*)0;
          mf_module_blob_size[module_index] = (size_t)0;
          mf_kernel_entry_parsed[module_index] = UINT32_C(0);
          *module = (CUmodule)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_MODULE, module_index,
                                                       rec->generation);
        }
      }
      mf_cuda_unlock();
      return result;
    } else {
      image_size = mf_cuda_string_length((const char*)image, (size_t)(1U << 20U));
      if (image_size == (size_t)0 || image_size == (size_t)(1U << 20U)) {
        result = CUDA_ERROR_INVALID_IMAGE;
      }
      /* Transformer-operator client images keep their daemon intake deferred:
         execution is the materialized baseline kernel, so the client image is
         registered as an artifact but never module-loaded or compiled. */
      kernel_operation = mf_cuda_transformer_entry_operation((const char*)image);
      defer_module_load = kernel_operation != UINT32_C(0) ? 1 : defer_module_load;
    }
  }
  module_index = mf_cuda_free_module_slot();
  if (result == CUDA_SUCCESS && module_index == MF_CUDA_MODULE_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_control_locked(
        control_opcode, control_flags, mf_cuda_global.transport.runtime_context_id,
        (uint64_t)image_size, image, (uint64_t)image_size, &artifact_id, &artifact_generation);
  }
  if (result == CUDA_SUCCESS && defer_module_load == 0) {
    command.kind = MF_CUDA_COMMAND_MODULE_LOAD;
    command.target = artifact_id;
    command.arguments[0] = artifact_generation;
    command.arguments[1] = UINT64_C(0);
    command.arguments[2] = UINT64_C(0);
    command.arguments[3] = UINT64_C(0);
    command.flags = UINT32_C(0);
    result = mf_cuda_submit_locked(&command, &completion);
  }
  if (result == CUDA_SUCCESS && defer_module_load == 0 &&
      (completion.result_id == UINT64_C(0) || completion.result_generation == UINT64_C(0))) {
    result = CUDA_ERROR_UNKNOWN;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_activate_locked(&mf_cuda_global.modules[module_index], MF_CUDA_OBJECT_MODULE,
                                     context->device_index, context_index);
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_global.modules[module_index].remote_id = completion.result_id;
    mf_cuda_global.modules[module_index].remote_generation = completion.result_generation;
    mf_cuda_global.modules[module_index].materialized_id = artifact_id;
    mf_cuda_global.modules[module_index].materialized_generation = artifact_generation;
    mf_module_jiterator_flags[module_index] = UINT8_C(0);
    mf_module_jiterator_extra[module_index] = UINT8_C(0);
    mf_module_kernel_operation[module_index] = kernel_operation;
    if ((kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
         kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
         kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) &&
        mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_PYTORCH_BASELINE_REQUEST profile=baseline operation=%s "
                      "version=1 kernel-ir=2 lifetime=module-load\n",
              kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 ? "matmul-bf16" :
              kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ? "matmul-f16" : "matmul-f32");
    }
    *module = (CUmodule)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_MODULE, module_index,
                                                 mf_cuda_global.modules[module_index].generation);
  } else {
    if (completion.result_id != UINT64_C(0) && completion.result_generation != UINT64_C(0)) {
      mf_client_completion_v1 cleanup_completion;
      const mf_cuda_command cleanup_command = {MF_CUDA_COMMAND_MODULE_UNLOAD,
                                               completion.result_id,
                                               {completion.result_generation, 0, 0, 0},
                                               0};
      (void)mf_cuda_submit_locked(&cleanup_command, &cleanup_completion);
    }
    if (artifact_id != UINT64_C(0)) {
      (void)mf_cuda_control_locked(MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, UINT16_C(0), artifact_id,
                                   artifact_generation, (const void*)0, UINT64_C(0), (uint64_t*)0,
                                   (uint64_t*)0);
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuModuleUnload(CUmodule module) {
  uint32_t module_index = 0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_lookup_token_locked((void*)module, MF_CUDA_TAG_MODULE, MF_CUDA_OBJECT_MODULE,
                                         mf_cuda_global.modules, &module_index, &record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_release_module_locked(module_index, record);
    if (result == CUDA_SUCCESS) {
      mf_module_jiterator_flags[module_index] = UINT8_C(0);
      mf_module_jiterator_extra[module_index] = UINT8_C(0);
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
  uint32_t module_index = 0;
  uint32_t function_index = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (function == (CUfunction*)0 || name == (const char*)0 || name[0] == '\0') {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_lookup_token_locked((void*)module, MF_CUDA_TAG_MODULE, MF_CUDA_OBJECT_MODULE,
                                         mf_cuda_global.modules, &module_index, &module_record);
  }
  /* Deferred library intake carries client cubins outside current daemon
     compiler coverage. An approved adapter materializes its own neutral
     daemon artifact at launch time. */
  if (result == CUDA_SUCCESS && mf_module_deferred[module_index] == 0 &&
      module_record->remote_id == UINT64_C(0) &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F32_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F64_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F32_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F64_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1 &&
      mf_module_kernel_operation[module_index] != MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1) {
    mf_client_completion_v1 load_completion = {0};
    const mf_cuda_command load_command = {MF_CUDA_COMMAND_MODULE_LOAD,
                                          module_record->materialized_id,
                                          {module_record->materialized_generation, 0, 0, 0}, 0};
    result = mf_cuda_submit_locked(&load_command, &load_completion);
    if (result == CUDA_SUCCESS &&
        (load_completion.result_id == UINT64_C(0) ||
         load_completion.result_generation == UINT64_C(0))) {
      result = CUDA_ERROR_UNKNOWN;
    }
    if (result == CUDA_SUCCESS) {
      module_record->remote_id = load_completion.result_id;
      module_record->remote_generation = load_completion.result_generation;
    }
  }
  if (result == CUDA_SUCCESS) {
    uint32_t scan_fi = 0;
    for (scan_fi = 0; scan_fi < MF_CUDA_FUNCTION_CAPACITY; ++scan_fi) {
      mf_cuda_object* f_rec = &mf_cuda_global.functions[scan_fi];
      if (f_rec->active != 0 && f_rec->aux == (uint64_t)module_index &&
          strcmp(mf_function_names[scan_fi], name) == 0) {
        *function = (CUfunction)(uintptr_t)mf_cuda_token(
            MF_CUDA_TAG_FUNCTION, scan_fi, f_rec->generation);
        mf_cuda_unlock();
        return CUDA_SUCCESS;
      }
    }
  }
  /* Kernel-name resolution is delegated to the module's compiled artifact:
     any name the module exposes resolves to a function token. */
  function_index = mf_cuda_free_function_slot();
  if (result == CUDA_SUCCESS && function_index == MF_CUDA_FUNCTION_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    result =
        mf_cuda_activate_locked(&mf_cuda_global.functions[function_index], MF_CUDA_OBJECT_FUNCTION,
                                module_record->device_index, module_record->owner_context);
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_object* record = &mf_cuda_global.functions[function_index];
    record->remote_id = mf_cuda_global.transport.runtime_add_kernel_id;
    record->aux = module_index;
    record->size = UINT64_C(4);
    record->reserved = UINT32_C(0);
    (void)memset(&mf_function_route_cache[function_index], 0,
                 sizeof(mf_function_route_cache[function_index]));
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MGF name=%s deferred=%u midx=%u\n", name,
              (unsigned)mf_module_deferred[module_index], module_index);
    }
    {
      size_t name_length = strlen(name);
      if (name_length >= sizeof(mf_function_names[function_index])) {
        name_length = sizeof(mf_function_names[function_index]) - 1;
      }
      memcpy(mf_function_names[function_index], name, name_length);
      mf_function_names[function_index][name_length] = '\0';
    }
    *function = (CUfunction)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_FUNCTION, function_index,
                                                     record->generation);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode* mode) {
  if (mode == (CUmoduleLoadingMode*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  /* CUDA 12.x wheels are built against the lazy-loading default: on a hash
     miss inside cudaLaunchKernel, cudart itself drives the module load and
     kernel binding through cuLibraryLoadData/cuLibraryGetKernel. Reporting
     EAGER makes cudart skip that load path and fail the launch with
     invalid-device-function before any driver call. */
  *mode = CU_MODULE_LAZY_LOADING;
  return CUDA_SUCCESS;
}

/* CUlibrary and CUkernel handles are the module and function tokens: the
   library API shares the module object table, so the CUDA 12 entry points
   delegate to the CUDA 11 implementations above. */

/* CUDA 12 library intake is context-free by contract: cudart loads framework
   fatbins (e.g. torch's __fatDeviceText) before any context exists, and the
   CUDA_MODULE_LAZY_LOADING contract defers materialization to first kernel
   use. Registration stores the artifact identity on a context-free module
   record; MF_CUDA_COMMAND_MODULE_LOAD runs lazily from cuModuleGetFunction
   when a kernel is first resolved. MetaFlux-strengthened behavior. */
CUresult cuLibraryLoadData(CUlibrary* library, const void* code, CUjit_option* jit_options,
                           void** jit_option_values, unsigned int num_jit_options,
                           CUjit_option* library_options, void** library_option_values,
                           unsigned int num_library_options) {
  uint32_t module_index = 0;
  uint32_t device_registry_index = 0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  size_t image_size = 0;
  uint64_t artifact_id = 0;
  uint64_t artifact_generation = 0;
  const unsigned char* fatbin_data = (const unsigned char*)0;
  CUresult result = CUDA_SUCCESS;
  (void)artifact_id;
  (void)artifact_generation;
  (void)jit_options;
  (void)jit_option_values;
  (void)num_jit_options;
  (void)library_options;
  (void)library_option_values;
  (void)num_library_options;
  if (library == (CUlibrary*)0 || code == (const void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_LLD require=%d\n", (int)result);
  }
  if (result == CUDA_SUCCESS) {
    const unsigned char* fdata = (const unsigned char*)code;
    /* Unwrap __fatDeviceText wrapper (magic 0x466243b1): +0x08 = fatbin ptr */
    if (mf_fatbin_read_u32(fdata, 0) == 0x466243b1u) {
      fdata = (const unsigned char*)mf_fatbin_read_u64(fdata, 8);
    }
    /* Fatbin header: total size at +0x08 */
    if (mf_fatbin_read_u32(fdata, 0) == 0xba55ed50u) {
      image_size = (size_t)mf_fatbin_read_u64(fdata, 8);
    } else {
      image_size = mf_cuda_string_length((const char*)fdata, (size_t)(1U << 22U));
    }
    if (image_size == (size_t)0 || image_size > (size_t)(1U << 26U)) {
      result = CUDA_ERROR_INVALID_IMAGE;
    }
    fatbin_data = fdata;
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_LLD size=%zu magic=%x\n", image_size,
              *(unsigned int*)fatbin_data);
    }
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_registry_index_locked((CUdevice)0, &device_registry_index);
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_LLD regidx rc=%d\n", (int)result);
    }
  }
  module_index = mf_cuda_free_module_slot();
  if (result == CUDA_SUCCESS && module_index == MF_CUDA_MODULE_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_activate_locked(&mf_cuda_global.modules[module_index],
                                     MF_CUDA_OBJECT_MODULE, device_registry_index,
                                     MF_CUDA_INDEX_NONE);
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_LLD activate rc=%d\n", (int)result);
    }
  }
  if (result == CUDA_SUCCESS) {
    record = &mf_cuda_global.modules[module_index];
    /* Deferred intake: no daemon ARTIFACT_REGISTER or MODULE_LOAD. The
       blob tracks the fatbin pointer locally. */
    mf_module_deferred[module_index] = 1;
    mf_module_jiterator_flags[module_index] = UINT8_C(0);
    mf_module_jiterator_extra[module_index] = UINT8_C(0);
    mf_module_blob[module_index] = fatbin_data;
    mf_module_blob_size[module_index] = image_size;
    record->remote_id = UINT64_C(0);
    record->remote_generation = UINT64_C(0);
    record->materialized_id = UINT64_C(0);
    record->materialized_generation = UINT64_C(0);
    *library = (CUlibrary)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_MODULE, module_index,
                                                   record->generation);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuLibraryLoadFromFile(CUlibrary* library, const char* file_name, CUjit_option* jit_options,
                               void** jit_option_values, unsigned int num_jit_options,
                               CUjit_option* library_options, void** library_option_values,
                               unsigned int num_library_options) {
  (void)library;
  (void)file_name;
  (void)jit_options;
  (void)jit_option_values;
  (void)num_jit_options;
  (void)library_options;
  (void)library_option_values;
  (void)num_library_options;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuLibraryUnload(CUlibrary library) { return cuModuleUnload((CUmodule)library); }

/* Kernel tokens encode (kernel-entry index + 1) in the function tag; the
   entry carries the owning deferred module for adapter selection. */
static CUresult mf_kernel_token_decode_locked(CUkernel kernel, uint32_t* entry_index,
                                              uint32_t* module_index,
                                              mf_cuda_object** module_record) {
  uint32_t generation = 0;
  uint32_t index = 0;
  if (!mf_cuda_decode((void*)kernel, MF_CUDA_TAG_FUNCTION, &index, &generation) ||
      index == 0 || index > mf_kernel_entry_count) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  *entry_index = index - 1;
  *module_index = mf_kernel_entries[*entry_index].module_index;
  if (*module_index >= MF_CUDA_MODULE_CAPACITY ||
      mf_kernel_entries[*entry_index].module_generation != generation ||
      mf_module_deferred[*module_index] == UINT8_C(0)) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  if (mf_cuda_validate_locked(&mf_cuda_global.modules[*module_index], generation,
                              MF_CUDA_OBJECT_MODULE) != CUDA_SUCCESS) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  *module_record = &mf_cuda_global.modules[*module_index];
  return CUDA_SUCCESS;
}

CUresult cuLibraryGetKernel(CUkernel* kernel, CUlibrary library, const char* name) {
  if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_KQ %s\n", "LGK"); }
  uint32_t module_index = 0;
  uint32_t entry_index = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (kernel == (CUkernel*)0 || name == (const char*)0 || name[0] == '\0') {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_lookup_token_locked((void*)library, MF_CUDA_TAG_MODULE, MF_CUDA_OBJECT_MODULE,
                                         mf_cuda_global.modules, &module_index, &module_record);
  }
  if (result != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return result;
  }
  if (mf_module_deferred[module_index] == UINT8_C(0)) {
    mf_cuda_unlock();
    return cuModuleGetFunction((CUfunction*)kernel, (CUmodule)library, name);
  }
  mf_module_parse_kernels(module_index, module_record->generation);
  for (entry_index = 0; entry_index < mf_kernel_entry_count; ++entry_index) {
    if (mf_kernel_entries[entry_index].module_index == module_index &&
        mf_kernel_entries[entry_index].module_generation == module_record->generation &&
        strcmp(mf_kernel_arena + mf_kernel_entries[entry_index].name_offset, name) == 0) {
      *kernel = (CUkernel)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_FUNCTION, entry_index + 1,
                                                  module_record->generation);
      mf_cuda_unlock();
      return CUDA_SUCCESS;
    }
  }
  mf_cuda_unlock();
  return CUDA_ERROR_NOT_FOUND;
}

CUresult cuLibraryGetModule(CUmodule* module, CUlibrary library) {
  uint32_t module_index = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (module == (CUmodule*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_lookup_token_locked((void*)library, MF_CUDA_TAG_MODULE, MF_CUDA_OBJECT_MODULE,
                                         mf_cuda_global.modules, &module_index, &module_record);
  }
  if (result == CUDA_SUCCESS) {
    *module = (CUmodule)library;
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuKernelGetFunction(CUfunction* function, CUkernel kernel) {
  if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_KQ %s\n", "KGF"); }
  uint32_t entry_index = 0;
  uint32_t module_index = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUmodule module = (CUmodule)0;
  const char* name = (const char*)0;
  CUresult result = CUDA_SUCCESS;
  if (function == (CUfunction*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_kernel_token_decode_locked(kernel, &entry_index, &module_index, &module_record);
  }
  if (result == CUDA_SUCCESS) {
    module = (CUmodule)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_MODULE, module_index,
                                                module_record->generation);
    name = mf_kernel_arena + mf_kernel_entries[entry_index].name_offset;
  }
  mf_cuda_unlock();
  return result == CUDA_SUCCESS ? cuModuleGetFunction(function, module, name) : result;
}

CUresult cuLibraryGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUlibrary library, const char* name) {
  (void)dptr;
  (void)bytes;
  (void)library;
  (void)name;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuLibraryGetManaged(CUdeviceptr* dptr, size_t* bytes, CUlibrary library,
                             const char* name) {
  (void)dptr;
  (void)bytes;
  (void)library;
  (void)name;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuLibraryGetUnifiedFunction(void** fptr, CUlibrary library, const char* name) {
  (void)fptr;
  (void)library;
  (void)name;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuLibraryGetKernelCount(unsigned int* count, CUlibrary library) {
  if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_KQ %s\n", "GKC"); }
  uint32_t module_index = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (count == (unsigned int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_lookup_token_locked((void*)library, MF_CUDA_TAG_MODULE, MF_CUDA_OBJECT_MODULE,
                                         mf_cuda_global.modules, &module_index, &module_record);
  }
  if (result == CUDA_SUCCESS && mf_module_deferred[module_index] == UINT8_C(0)) {
    result = CUDA_ERROR_NOT_SUPPORTED;
  }
  if (result == CUDA_SUCCESS) {
    *count = mf_module_kernel_count(module_index, module_record->generation);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuLibraryEnumerateKernels(CUkernel* kernels, unsigned int num_kernels,
                                   CUlibrary library) {
  if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_KQ %s\n", "LEK"); }
  uint32_t module_index = 0;
  uint32_t entry_index = 0;
  uint32_t filled = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (kernels == (CUkernel*)0 && num_kernels != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_lookup_token_locked((void*)library, MF_CUDA_TAG_MODULE, MF_CUDA_OBJECT_MODULE,
                                         mf_cuda_global.modules, &module_index, &module_record);
  }
  if (result == CUDA_SUCCESS && mf_module_deferred[module_index] == UINT8_C(0)) {
    result = CUDA_ERROR_NOT_SUPPORTED;
  }
  if (result != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return result;
  }
  mf_module_parse_kernels(module_index, module_record->generation);
  for (entry_index = 0; entry_index < mf_kernel_entry_count && filled < num_kernels;
       ++entry_index) {
    if (mf_kernel_entries[entry_index].module_index == module_index &&
        mf_kernel_entries[entry_index].module_generation == module_record->generation) {
      kernels[filled] =
          (CUkernel)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_FUNCTION, entry_index + 1,
                                            module_record->generation);
      filled += 1;
    }
  }
  mf_cuda_unlock();
  return CUDA_SUCCESS;
}

CUresult cuKernelGetAttribute(int* pi, CUfunction_attribute attrib, CUkernel kernel,
                              CUdevice device) {
  (void)pi;
  (void)attrib;
  (void)kernel;
  (void)device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuKernelSetAttribute(CUfunction_attribute attrib, int value, CUkernel kernel,
                              CUdevice device) {
  (void)attrib;
  (void)value;
  (void)kernel;
  (void)device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuKernelSetCacheConfig(CUfunc_config config, CUkernel kernel, CUdevice device) {
  (void)config;
  (void)kernel;
  (void)device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuKernelGetName(const char** name, CUkernel kernel) {
  if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_KQ %s\n", "KGN"); }
  uint32_t entry_index = 0;
  uint32_t module_index = 0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (name == (const char**)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_kernel_token_decode_locked(kernel, &entry_index, &module_index, &module_record);
  }
  if (result == CUDA_SUCCESS) {
    *name = mf_kernel_arena + mf_kernel_entries[entry_index].name_offset;
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuKernelGetParamInfo(CUkernel kernel, size_t index, size_t* param_offset,
                              size_t* param_size) {
  (void)kernel;
  (void)index;
  (void)param_offset;
  (void)param_size;
  return CUDA_ERROR_NOT_SUPPORTED;
}

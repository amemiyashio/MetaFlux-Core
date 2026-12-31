#include "metaflux/contracts/protocol/client.h"

#include <stdint.h>
#include <string.h>

uint32_t mf_cuda_provider_bootstrap_abi_version(void) { return UINT32_C(1); }

int cuCtxGetCurrent(void** context) {
  if (context == NULL) {
    return 1;
  }
  *context = (void*)(uintptr_t)UINT64_C(0x4355000100000001);
  return 0;
}

int cuModuleLoadData(void** module, const void* image) {
  const mf_client_kernel_request_v1* request = (const mf_client_kernel_request_v1*)image;
  uint64_t size = 0U;
  if (module == NULL || image == NULL) {
    return 1;
  }
  size = mf_client_load_le64_v1(request->bytes + 8);
  {
    const uint32_t op = mf_client_load_le32_v1(request->bytes + 20);
    if (mf_client_kernel_request_validate_v1((const uint8_t*)image, size) != MF_CLIENT_CONTROL_OK ||
        (op != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 &&
         op != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 &&
         op != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1)) {
      return 200;
    }
  }
  *module = (void*)(uintptr_t)UINT64_C(0x4d4f4401);
  return 0;
}

int cuModuleGetFunction(void** function, void* module, const char* name) {
  if (function == NULL || module != (void*)(uintptr_t)UINT64_C(0x4d4f4401) || name == NULL) {
    return 1;
  }
  if (strcmp(name, "metaflux_cublas_sgemm_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e01);
  } else if (strcmp(name, "metaflux_cublas_lt_matmul_bias_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e02);
  } else if (strcmp(name, "metaflux_cublas_hgemm_f16") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e03);
  } else if (strcmp(name, "metaflux_cublas_level1_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e04);
  } else if (strcmp(name, "metaflux_cublas_strided_batched_sgemm_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e05);
  } else if (strcmp(name, "metaflux_cublas_strided_batched_hgemm_f16") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e06);
  } else if (strcmp(name, "metaflux_cublas_lt_matmul_bias_f16") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e07);
  } else if (strcmp(name, "metaflux_cublas_hgemm_bf16") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e08);
  } else if (strcmp(name, "metaflux_cublas_trsm_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e09);
  } else if (strcmp(name, "metaflux_cublas_getrf_getrs_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e0a);
  } else if (strcmp(name, "metaflux_cublas_geqrf_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e0b);
  } else if (strcmp(name, "metaflux_cusolver_dense_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e0c);
  } else if (strcmp(name, "metaflux_cufft_f32") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e0d);
  } else if (strcmp(name, "metaflux_cublas_badd_axpby") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e0e);
  } else if (strcmp(name, "metaflux_cublas_strided_batched_hgemm_bf16") == 0) {
    *function = (void*)(uintptr_t)UINT64_C(0x46554e0f);
  } else {
    return 1;
  }
  return 0;
}

static uint8_t mf_fake_alloc_scratch[8][256] = {{0}};
static int mf_fake_alloc_live[8] = {0};
static uint8_t mf_fake_dev_mem[4096] = {0};
static uint8_t mf_fake_large_mem[2U * 1024U * 1024U] = {0};
static uint32_t mf_fake_slaswp_calls = 0U;

unsigned int mf_fake_get_slaswp_calls(void) { return mf_fake_slaswp_calls; }

static int mf_fake_alloc_slot(unsigned long long dptr) {
  for (uint32_t i = UINT32_C(0); i < UINT32_C(8); ++i) {
    const unsigned long long addr =
        (unsigned long long)(UINT64_C(0x20000000) + (uint64_t)i * UINT64_C(0x01000000));
    if (dptr >= addr && dptr < addr + (unsigned long long)UINT64_C(0x00100000) &&
        mf_fake_alloc_live[i] != 0) {
      return (int)i;
    }
  }
  return -1;
}

int cuMemAlloc_v2(unsigned long long* dptr, size_t bytesize) {
  if (dptr == NULL || bytesize == (size_t)0) {
    return 1;
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(8); ++i) {
    if (mf_fake_alloc_live[i] == 0) {
      mf_fake_alloc_live[i] = 1;
      (void)memset(mf_fake_alloc_scratch[i], 0, sizeof(mf_fake_alloc_scratch[i]));
      *dptr = (unsigned long long)(UINT64_C(0x20000000) + (uint64_t)i * UINT64_C(0x01000000));
      return 0;
    }
  }
  return 1;
}

int cuMemFree_v2(unsigned long long dptr) {
  for (uint32_t i = UINT32_C(0); i < UINT32_C(8); ++i) {
    const unsigned long long addr =
        (unsigned long long)(UINT64_C(0x20000000) + (uint64_t)i * UINT64_C(0x01000000));
    if (dptr == addr && mf_fake_alloc_live[i] != 0) {
      mf_fake_alloc_live[i] = 0;
      return 0;
    }
  }
  return 1;
}

int cuMemcpyDtoD_v2(unsigned long long dst_device, unsigned long long src_device,
                    size_t byte_count) {
  if (dst_device == 0ULL || src_device == 0ULL || byte_count == (size_t)0) {
    return 1;
  }
  return 0;
}

int cuMemcpyDtoDAsync_v2(unsigned long long dst_device, unsigned long long src_device,
                         size_t byte_count, void* stream) {
  (void)stream;
  return cuMemcpyDtoD_v2(dst_device, src_device, byte_count);
}

int cuMemcpyDtoH_v2(void* dst_host, unsigned long long src_device, size_t byte_count) {
  if (dst_host == NULL || byte_count == (size_t)0) {
    return 1;
  }
  if (src_device >= (unsigned long long)UINT64_C(0x50000000) &&
      src_device < (unsigned long long)(UINT64_C(0x50000000) + sizeof(mf_fake_dev_mem))) {
    const size_t off = (size_t)(src_device - (unsigned long long)UINT64_C(0x50000000));
    if (byte_count > sizeof(mf_fake_dev_mem) - off) {
      return 1;
    }
    (void)memcpy(dst_host, mf_fake_dev_mem + off, byte_count);
    return 0;
  }
  if (src_device >= (unsigned long long)UINT64_C(0x60000000) &&
      src_device < (unsigned long long)(UINT64_C(0x60000000) + sizeof(mf_fake_large_mem))) {
    const size_t off = (size_t)(src_device - (unsigned long long)UINT64_C(0x60000000));
    if (byte_count > sizeof(mf_fake_large_mem) - off) {
      return 1;
    }
    (void)memcpy(dst_host, mf_fake_large_mem + off, byte_count);
    return 0;
  }
  {
    const int slot = mf_fake_alloc_slot(src_device);
    if (slot >= 0) {
      if (byte_count <= sizeof(mf_fake_alloc_scratch[0])) {
        (void)memcpy(dst_host, mf_fake_alloc_scratch[slot], byte_count);
        return 0;
      }
      if (byte_count <= sizeof(mf_fake_large_mem)) {
        (void)memcpy(dst_host, mf_fake_large_mem, byte_count);
        return 0;
      }
    }
  }
  if (byte_count == sizeof(uint16_t)) {
    uint16_t hval = 0U;
    if (src_device == (unsigned long long)UINT64_C(0x30000010)) {
      hval = UINT16_C(0x3e00); /* 1.5h */
    } else if (src_device == (unsigned long long)UINT64_C(0x30000012)) {
      hval = UINT16_C(0x3800); /* 0.5h */
    } else if (src_device == (unsigned long long)UINT64_C(0x30000018)) {
      hval = UINT16_C(0x0000); /* 0.0h */
    } else {
      return 1;
    }
    (void)memcpy(dst_host, &hval, sizeof(hval));
    return 0;
  }
  if (byte_count == sizeof(float)) {
    float val = 0.0F;
    if (src_device == (unsigned long long)UINT64_C(0x30000000)) {
      val = 1.5F;
    } else if (src_device == (unsigned long long)UINT64_C(0x30000004)) {
      val = 0.5F;
    } else if (src_device == (unsigned long long)UINT64_C(0x30000008)) {
      val = 2.0F;
    } else if (src_device == (unsigned long long)UINT64_C(0x3000000c)) {
      val = 0.0F;
    } else if (src_device == (unsigned long long)UINT64_C(0x30000014)) {
      val = 1.0F;
    } else {
      return 1;
    }
    (void)memcpy(dst_host, &val, sizeof(val));
    return 0;
  }
  if ((byte_count % sizeof(void*)) == (size_t)0 &&
      (src_device == (unsigned long long)UINT64_C(0x40000000) ||
       src_device == (unsigned long long)UINT64_C(0x40001000) ||
       src_device == (unsigned long long)UINT64_C(0x40002000) ||
       src_device == (unsigned long long)UINT64_C(0x40003000) ||
       src_device == (unsigned long long)UINT64_C(0x40004000) ||
       src_device == (unsigned long long)UINT64_C(0x40005000))) {
    const size_t nptrs = byte_count / sizeof(void*);
    uintptr_t* out = (uintptr_t*)dst_host;
    uint64_t base = UINT64_C(0x10000000);
    uint64_t stride = UINT64_C(0x1000);
    if (src_device == (unsigned long long)UINT64_C(0x40001000)) {
      base = UINT64_C(0x10000200);
    } else if (src_device == (unsigned long long)UINT64_C(0x40002000)) {
      base = UINT64_C(0x10000400);
    } else if (src_device == (unsigned long long)UINT64_C(0x40003000)) {
      base = UINT64_C(0x11000000);
      stride = UINT64_C(64); /* 4x4 f32 contiguous */
    } else if (src_device == (unsigned long long)UINT64_C(0x40004000)) {
      base = UINT64_C(0x11100000);
      stride = UINT64_C(32); /* 4x2 f32 contiguous */
    } else if (src_device == (unsigned long long)UINT64_C(0x40005000)) {
      base = UINT64_C(0x11200000);
      stride = UINT64_C(16); /* 4 f32 tau contiguous */
    }
    for (size_t i = 0U; i < nptrs; ++i) {
      out[i] = (uintptr_t)(base + (uint64_t)i * stride);
    }
    return 0;
  }
  return 1;
}

int cuMemcpyDtoHAsync_v2(void* dst_host, unsigned long long src_device, size_t byte_count,
                         void* stream) {
  (void)stream;
  return cuMemcpyDtoH_v2(dst_host, src_device, byte_count);
}

int cuMemcpyHtoD_v2(unsigned long long dst_device, const void* src_host, size_t byte_count) {
  if (src_host == NULL || dst_device == (unsigned long long)0 || byte_count == (size_t)0) {
    return 1;
  }
  if (dst_device >= (unsigned long long)UINT64_C(0x50000000) &&
      dst_device < (unsigned long long)(UINT64_C(0x50000000) + sizeof(mf_fake_dev_mem))) {
    const size_t off = (size_t)(dst_device - (unsigned long long)UINT64_C(0x50000000));
    if (byte_count > sizeof(mf_fake_dev_mem) - off) {
      return 1;
    }
    (void)memcpy(mf_fake_dev_mem + off, src_host, byte_count);
    return 0;
  }
  if (dst_device >= (unsigned long long)UINT64_C(0x60000000) &&
      dst_device < (unsigned long long)(UINT64_C(0x60000000) + sizeof(mf_fake_large_mem))) {
    const size_t off = (size_t)(dst_device - (unsigned long long)UINT64_C(0x60000000));
    if (byte_count > sizeof(mf_fake_large_mem) - off) {
      return 1;
    }
    (void)memcpy(mf_fake_large_mem + off, src_host, byte_count);
    return 0;
  }
  {
    const int slot = mf_fake_alloc_slot(dst_device);
    if (slot >= 0) {
      if (byte_count <= sizeof(mf_fake_alloc_scratch[0])) {
        (void)memcpy(mf_fake_alloc_scratch[slot], src_host, byte_count);
        return 0;
      }
      if (byte_count <= sizeof(mf_fake_large_mem)) {
        return 0;
      }
    }
  }
  return (byte_count <= sizeof(mf_fake_alloc_scratch[0])) ? 0 : 1;
}

int cuMemcpyHtoDAsync_v2(unsigned long long dst_device, const void* src_host, size_t byte_count,
                         void* stream) {
  (void)stream;
  return cuMemcpyHtoD_v2(dst_device, src_host, byte_count);
}

int cuMemsetD8_v2(unsigned long long dst_device, unsigned char uc, size_t n) {
  if (n == (size_t)0) {
    return 0;
  }
  if (dst_device == 0ULL) {
    return 1;
  }
  if (dst_device >= (unsigned long long)UINT64_C(0x50000000) &&
      dst_device < (unsigned long long)(UINT64_C(0x50000000) + sizeof(mf_fake_dev_mem))) {
    const size_t off = (size_t)(dst_device - (unsigned long long)UINT64_C(0x50000000));
    if (n > sizeof(mf_fake_dev_mem) - off) {
      return 1;
    }
    (void)memset(mf_fake_dev_mem + off, (int)uc, n);
    return 0;
  }
  if (dst_device >= (unsigned long long)UINT64_C(0x60000000) &&
      dst_device < (unsigned long long)(UINT64_C(0x60000000) + sizeof(mf_fake_large_mem))) {
    const size_t off = (size_t)(dst_device - (unsigned long long)UINT64_C(0x60000000));
    if (n > sizeof(mf_fake_large_mem) - off) {
      return 1;
    }
    (void)memset(mf_fake_large_mem + off, (int)uc, n);
    return 0;
  }
  {
    const int slot = mf_fake_alloc_slot(dst_device);
    if (slot >= 0 && n <= sizeof(mf_fake_alloc_scratch[0])) {
      (void)memset(mf_fake_alloc_scratch[slot], (int)uc, n);
    }
  }
  return 0;
}

int cuMemsetD8(unsigned long long dst_device, unsigned char uc, size_t n) {
  return cuMemsetD8_v2(dst_device, uc, n);
}

int cuMemsetD8Async(unsigned long long dst_device, unsigned char uc, size_t n, void* stream) {
  (void)stream;
  return cuMemsetD8_v2(dst_device, uc, n);
}

int cuStreamSynchronize(void* stream) {
  (void)stream;
  return 0;
}

int cuModuleUnload(void* module) {
  return module == (void*)(uintptr_t)UINT64_C(0x4d4f4401) ? 0 : 1;
}

int cuLaunchKernel(void* function, unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
                   unsigned int block_x, unsigned int block_y, unsigned int block_z,
                   unsigned int shared_memory_bytes, void* stream, void** parameters,
                   void** extra) {
  uint32_t index = 0U;
  uint32_t argument_count = 0U;
  uint32_t scalar_offset = 0U;
  uint32_t epilogue = UINT32_C(0);
  (void)stream;
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e04)) {
    if (grid_x != 1U || grid_y != 1U || grid_z != 1U || block_x != 128U || block_y != 1U ||
        block_z != 1U || shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(7); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long dst_addr = *(const unsigned long long*)parameters[0];
      const unsigned long long src_addr = *(const unsigned long long*)parameters[1];
      const uint32_t op = *(const uint32_t*)parameters[2];
      const uint32_t n = *(const uint32_t*)parameters[3];
      const uint32_t incx = *(const uint32_t*)parameters[4];
      const uint32_t incy = *(const uint32_t*)parameters[5];
      const uint32_t alpha_bits = *(const uint32_t*)parameters[6];
      if (dst_addr == 0ULL || src_addr == 0ULL || op > UINT32_C(4) || n == 0U || incx == 0U ||
          (op <= UINT32_C(1) && incy == 0U) ||
          (alpha_bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
        return 1;
      }
      {
        const int slot = mf_fake_alloc_slot(dst_addr);
        if (op == UINT32_C(3) && slot >= 0) {
          const float v = (float)n + 0.25F;
          (void)memcpy(mf_fake_alloc_scratch[slot], &v, sizeof(v));
        } else if (op == UINT32_C(4) && slot >= 0) {
          const float v = (float)n + 0.75F;
          (void)memcpy(mf_fake_alloc_scratch[slot], &v, sizeof(v));
        }
      }
      return 0;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e09)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 128U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(8); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long b_addr = *(const unsigned long long*)parameters[0];
      const unsigned long long a_addr = *(const unsigned long long*)parameters[1];
      const uint32_t flags = *(const uint32_t*)parameters[2];
      const uint32_t m = *(const uint32_t*)parameters[3];
      const uint32_t n = *(const uint32_t*)parameters[4];
      const uint32_t lda = *(const uint32_t*)parameters[5];
      const uint32_t ldb = *(const uint32_t*)parameters[6];
      const uint32_t alpha_bits = *(const uint32_t*)parameters[7];
      const uint32_t side = flags & UINT32_C(1);
      const uint32_t k_a = (side == 0U) ? m : n;
      const uint32_t expected_grid = (((side == 0U) ? n : m) + 127U) / 128U;
      return (b_addr != 0ULL && a_addr != 0ULL && flags <= UINT32_C(15) && m > 0U && n > 0U &&
              lda >= k_a && ldb >= m && grid_x == expected_grid &&
              (alpha_bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000))
                 ? 0
                 : 1;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e0a)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 32U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(10); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long a_addr = *(const unsigned long long*)parameters[0];
      const unsigned long long b_addr = *(const unsigned long long*)parameters[1];
      const unsigned long long ipiv_addr = *(const unsigned long long*)parameters[2];
      const unsigned long long info_addr = *(const unsigned long long*)parameters[3];
      const uint32_t batch = *(const uint32_t*)parameters[4];
      const uint32_t flags = *(const uint32_t*)parameters[5];
      const uint32_t n = *(const uint32_t*)parameters[6];
      const uint32_t nrhs = *(const uint32_t*)parameters[7];
      const uint32_t lda = *(const uint32_t*)parameters[8];
      const uint32_t ldb = *(const uint32_t*)parameters[9];
      const uint32_t mode = flags & UINT32_C(7);
      if (a_addr == 0ULL || b_addr == 0ULL || ipiv_addr == 0ULL || info_addr == 0ULL ||
          batch == 0U || n == 0U) {
        return 1;
      }
      if (mode == UINT32_C(0)) {
        return ((flags == UINT32_C(0) || flags == UINT32_C(8)) && lda >= n && grid_x == batch) ? 0
                                                                                                : 1;
      }
      if (mode == UINT32_C(1) || mode == UINT32_C(2)) {
        return ((flags == UINT32_C(1) || flags == UINT32_C(2)) && nrhs > 0U && lda >= n &&
                ldb >= n && grid_x == batch)
                   ? 0
                   : 1;
      }
      if (mode == UINT32_C(3)) {
        return (flags == UINT32_C(3) && batch == 1U && nrhs > 0U && lda > 0U &&
                grid_x == (n + 31U) / 32U)
                   ? 0
                   : 1;
      }
      if (mode == UINT32_C(4) || mode == UINT32_C(5)) {
        if ((flags != UINT32_C(4) && flags != UINT32_C(5)) || batch != 1U || nrhs == 0U ||
            grid_x != 1U) {
          return 1;
        }
        const int32_t idx_val = (flags == UINT32_C(4)) ? (int32_t)n : INT32_C(1);
        const int slot = mf_fake_alloc_slot(ipiv_addr);
        if (slot >= 0) {
          (void)memcpy(mf_fake_alloc_scratch[slot], &idx_val, sizeof(idx_val));
        } else if (ipiv_addr >= (unsigned long long)UINT64_C(0x50000000) &&
                   ipiv_addr <= (unsigned long long)(UINT64_C(0x50000000) +
                                                     sizeof(mf_fake_dev_mem) - sizeof(idx_val))) {
          const size_t off = (size_t)(ipiv_addr - (unsigned long long)UINT64_C(0x50000000));
          (void)memcpy(mf_fake_dev_mem + off, &idx_val, sizeof(idx_val));
        }
        return 0;
      }
      if (mode == UINT32_C(7)) {
        if (flags != UINT32_C(7) || batch != 1U || nrhs + ldb > lda || ldb == 0U ||
            grid_x != (n + 255U) / 256U) {
          return 1;
        }
        ++mf_fake_slaswp_calls;
        return 0;
      }
      return 1;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e0b)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 32U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(10); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long a_addr = *(const unsigned long long*)parameters[0];
      const unsigned long long tau_addr = *(const unsigned long long*)parameters[1];
      const unsigned long long info_addr = *(const unsigned long long*)parameters[2];
      const unsigned long long dummy_addr = *(const unsigned long long*)parameters[3];
      const uint32_t batch = *(const uint32_t*)parameters[4];
      const uint32_t flags = *(const uint32_t*)parameters[5];
      const uint32_t m = *(const uint32_t*)parameters[6];
      const uint32_t n = *(const uint32_t*)parameters[7];
      const uint32_t lda = *(const uint32_t*)parameters[8];
      const uint32_t stride_tau = *(const uint32_t*)parameters[9];
      const uint32_t k_min = (m < n) ? m : n;
      return (a_addr != 0ULL && tau_addr != 0ULL && info_addr != 0ULL && dummy_addr != 0ULL &&
              batch > 0U && flags == 0U && m > 0U && n > 0U && lda >= m &&
              stride_tau == k_min && grid_x == batch)
                 ? 0
                 : 1;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e0c)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 32U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(10); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long b0 = *(const unsigned long long*)parameters[0];
      const unsigned long long b1 = *(const unsigned long long*)parameters[1];
      const unsigned long long b2 = *(const unsigned long long*)parameters[2];
      const unsigned long long b3 = *(const unsigned long long*)parameters[3];
      const uint32_t batch = *(const uint32_t*)parameters[4];
      const uint32_t flags = *(const uint32_t*)parameters[5];
      const uint32_t m = *(const uint32_t*)parameters[6];
      const uint32_t n = *(const uint32_t*)parameters[7];
      const uint32_t k = *(const uint32_t*)parameters[8];
      const uint32_t ld_pack = *(const uint32_t*)parameters[9];
      const uint32_t mode = flags & UINT32_C(7);
      if (b0 == 0ULL || b1 == 0ULL || b2 == 0ULL || b3 == 0ULL || batch == 0U || grid_x != batch) {
        return 1;
      }
      if (mode == UINT32_C(0)) {
        return ((flags & ~UINT32_C(8)) == UINT32_C(0) && m > 0U && n == m && k == 0U &&
                ld_pack >= m)
                   ? 0
                   : 1;
      }
      if (mode == UINT32_C(1)) {
        const uint32_t lda = ld_pack & UINT32_C(0xFFFF);
        const uint32_t stau = (ld_pack >> 16U) & UINT32_C(0xFFFF);
        return (flags == UINT32_C(1) && m > 0U && n > 0U && n <= m && k <= n && lda >= m &&
                stau >= (k > 0U ? k : 1U))
                   ? 0
                   : 1;
      }
      if (mode == UINT32_C(2)) {
        const uint32_t lda = ld_pack & UINT32_C(0xFFFF);
        const uint32_t ldc = (ld_pack >> 16U) & UINT32_C(0xFFFF);
        const uint32_t nq = ((flags & UINT32_C(8)) != 0U) ? n : m;
        return ((flags & ~UINT32_C(24)) == UINT32_C(2) && m > 0U && n > 0U && k > 0U && k <= nq &&
                lda >= nq && ldc >= m)
                   ? 0
                   : 1;
      }
      if (mode == UINT32_C(3)) {
        return ((flags & ~UINT32_C(24)) == UINT32_C(3) && m > 0U && n == m && k > 0U &&
                ld_pack >= m)
                   ? 0
                   : 1;
      }
      if (mode == UINT32_C(4)) {
        const uint32_t lda = ld_pack & UINT32_C(0x3FF);
        const uint32_t ldu = (ld_pack >> 10U) & UINT32_C(0x3FF);
        const uint32_t ldv = (ld_pack >> 20U) & UINT32_C(0x3FF);
        const uint32_t min_mn = (m < n) ? m : n;
        const uint32_t v_cols = ((flags & UINT32_C(128)) != 0U) ? n : min_mn;
        const uint32_t min_ldv = ((flags & UINT32_C(64)) != 0U) ? v_cols : n;
        const int u_ok = ((flags & UINT32_C(8)) == 0U) || (ldu >= m);
        const int v_ok = ((flags & UINT32_C(32)) == 0U) || (ldv >= min_ldv);
        return ((flags & ~UINT32_C(248)) == UINT32_C(4) && m > 0U && n > 0U && lda >= m &&
                u_ok != 0 && v_ok != 0)
                   ? 0
                   : 1;
      }
      return 1;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e0d)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 256U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(10); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long dst_addr = *(const unsigned long long*)parameters[0];
      const unsigned long long src_addr = *(const unsigned long long*)parameters[1];
      const unsigned long long tmp_addr = *(const unsigned long long*)parameters[2];
      const unsigned long long rsv_addr = *(const unsigned long long*)parameters[3];
      const uint32_t batch = *(const uint32_t*)parameters[4];
      const uint32_t flags = *(const uint32_t*)parameters[5];
      const uint32_t n = *(const uint32_t*)parameters[6];
      const uint32_t stage_len = *(const uint32_t*)parameters[7];
      const uint32_t elem_stride = *(const uint32_t*)parameters[8];
      const uint32_t inner_count = *(const uint32_t*)parameters[9];
      const uint32_t mode = flags & UINT32_C(3);
      const uint32_t stage_mode = (flags >> 4U) & UINT32_C(0xF);
      const uint32_t eff_str = (elem_stride == 0U) ? 1U : elem_stride;
      const uint32_t eff_in = (inner_count == 0U) ? 1U : inner_count;
      if (dst_addr == 0ULL || src_addr == 0ULL || tmp_addr == 0ULL || rsv_addr == 0ULL ||
          batch == 0U || n == 0U || (n & (n - 1U)) != 0U || (flags & ~UINT32_C(0x1F)) != 0U ||
          mode > UINT32_C(2) || stage_mode > UINT32_C(1) || eff_in > eff_str) {
        return 1;
      }
      if (dst_addr != src_addr && (tmp_addr == src_addr || rsv_addr == src_addr)) {
        return 1;
      }
      if (stage_mode == UINT32_C(0)) {
        if (n > UINT32_C(4096) || grid_x != batch) {
          return 1;
        }
        if (mode != UINT32_C(0) && (n < UINT32_C(2) || eff_str != 1U || eff_in != 1U)) {
          return 1;
        }
        return 0;
      }
      {
        const uint64_t half_total = (uint64_t)batch * (uint64_t)(n >> 1U);
        const uint32_t exp_gx = (uint32_t)((half_total + UINT64_C(255)) / UINT64_C(256));
        if (mode != UINT32_C(0) || n < UINT32_C(2) || dst_addr == src_addr || stage_len == 0U ||
            stage_len > (n >> 1U) || (stage_len & (stage_len - 1U)) != 0U || grid_x != exp_gx) {
          return 1;
        }
        /* Record Stockham mh mask in scratch slot if dst_addr is a fake alloc slot. */
        {
          const int slot = mf_fake_alloc_slot(dst_addr);
          if (slot >= 0) {
            uint32_t prev = 0U;
            (void)memcpy(&prev, mf_fake_alloc_scratch[slot], sizeof(prev));
            prev |= stage_len;
            (void)memcpy(mf_fake_alloc_scratch[slot], &prev, sizeof(prev));
          }
        }
        return 0;
      }
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e0e)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 128U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(6); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const unsigned long long dst_p = *(const unsigned long long*)parameters[0];
      const unsigned long long left_p = *(const unsigned long long*)parameters[1];
      const unsigned long long right_p = *(const unsigned long long*)parameters[2];
      const uint32_t count = *(const uint32_t*)parameters[3];
      const uint32_t dt_id = *(const uint32_t*)parameters[4];
      const uint32_t beta_bits = *(const uint32_t*)parameters[5];
      return (dst_p != 0ULL && left_p != 0ULL && right_p != 0ULL && dst_p == right_p &&
              left_p != dst_p && count > 0U && dt_id <= UINT32_C(2) &&
              grid_x == (count + 127U) / 128U && beta_bits != UINT32_C(0) &&
              beta_bits != UINT32_C(2143346349) && beta_bits != UINT32_C(2143338223))
                 ? 0
                 : 1;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e05) ||
      function == (void*)(uintptr_t)UINT64_C(0x46554e06) ||
      function == (void*)(uintptr_t)UINT64_C(0x46554e0f)) {
    if (grid_y != 1U || grid_z != 1U || block_x != 128U || block_y != 1U || block_z != 1U ||
        shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
      return 1;
    }
    for (index = 0U; index < UINT32_C(16); ++index) {
      if (parameters[index] == NULL) {
        return 1;
      }
    }
    {
      const uint32_t elem_count = *(const uint32_t*)parameters[3];
      const uint32_t transa = *(const uint32_t*)parameters[4];
      const uint32_t transb = *(const uint32_t*)parameters[5];
      const uint32_t rows = *(const uint32_t*)parameters[6];
      const uint32_t cols = *(const uint32_t*)parameters[7];
      const uint32_t inner = *(const uint32_t*)parameters[8];
      const uint32_t lda = *(const uint32_t*)parameters[9];
      const uint32_t ldb = *(const uint32_t*)parameters[10];
      const uint32_t ldc = *(const uint32_t*)parameters[11];
      const uint32_t alpha_bits = *(const uint32_t*)parameters[15];
      const uint32_t min_lda = (transa == 0U) ? rows : inner;
      const uint32_t min_ldb = (transb == 0U) ? inner : cols;
      return (rows > 0U && cols > 0U && inner > 0U && transa <= 1U && transb <= 1U &&
              lda >= min_lda && ldb >= min_ldb && ldc >= rows &&
              elem_count > 0U && (elem_count % (rows * cols)) == 0U &&
              grid_x == (elem_count + 127U) / 128U &&
              alpha_bits != UINT32_C(0) &&
              (alpha_bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000))
                 ? 0
                 : 1;
    }
  }
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e01) ||
      function == (void*)(uintptr_t)UINT64_C(0x46554e03) ||
      function == (void*)(uintptr_t)UINT64_C(0x46554e08)) {
    argument_count = UINT32_C(14);
    scalar_offset = UINT32_C(3);
  } else if (function == (void*)(uintptr_t)UINT64_C(0x46554e02) ||
             function == (void*)(uintptr_t)UINT64_C(0x46554e07)) {
    argument_count = UINT32_C(16);
    scalar_offset = UINT32_C(4);
    epilogue = UINT32_C(4);
  } else {
    return 1;
  }
  if (grid_z != 1U || block_x != 8U || block_y != 8U || block_z != 1U ||
      shared_memory_bytes != 0U || parameters == NULL || extra != NULL) {
    return 1;
  }
  for (index = 0U; index < argument_count; ++index) {
    if (parameters[index] == NULL) {
      return 1;
    }
  }
  {
    const uint32_t elem_count = *(const uint32_t*)parameters[scalar_offset];
    const uint32_t transa = *(const uint32_t*)parameters[scalar_offset + 1U];
    const uint32_t transb = *(const uint32_t*)parameters[scalar_offset + 2U];
    const uint32_t rows = *(const uint32_t*)parameters[scalar_offset + 3U];
    const uint32_t cols = *(const uint32_t*)parameters[scalar_offset + 4U];
    const uint32_t inner = *(const uint32_t*)parameters[scalar_offset + 5U];
    const uint32_t lda = *(const uint32_t*)parameters[scalar_offset + 6U];
    const uint32_t ldb = *(const uint32_t*)parameters[scalar_offset + 7U];
    const uint32_t ldc = *(const uint32_t*)parameters[scalar_offset + 8U];
    const uint32_t alpha_bits = *(const uint32_t*)parameters[scalar_offset + 9U];
    const uint32_t beta_bits = *(const uint32_t*)parameters[scalar_offset + 10U];
    if (rows == 0U || cols == 0U || inner == 0U ||
        grid_x != (rows + block_x - 1U) / block_x ||
        grid_y != (cols + block_y - 1U) / block_y) {
      return 1;
    }
    if (rows == 1U || cols == 1U || rows >= 4U || cols >= 4U || inner >= 4U) {
      const uint32_t min_lda = (transa == 0U) ? rows : inner;
      const uint32_t min_ldb = (transb == 0U) ? inner : cols;
      const unsigned long long dst_addr = *(const unsigned long long*)parameters[0];
      const uint32_t ep_val =
          epilogue != UINT32_C(0) ? *(const uint32_t*)parameters[scalar_offset + 11U] : UINT32_C(0);
      const int ep_ok =
          (epilogue == UINT32_C(0)) ||
          (ep_val == UINT32_C(1) || ep_val == UINT32_C(2) || ep_val == UINT32_C(4) ||
           ep_val == UINT32_C(6) || ep_val == UINT32_C(32) || ep_val == UINT32_C(36));
      const int ok = elem_count == rows * cols && transa <= 1U && transb <= 1U &&
                     lda >= min_lda && ldb >= min_ldb && ldc >= rows && ep_ok != 0 &&
                     (alpha_bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000) &&
                     (beta_bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000) &&
                     (function != (void*)(uintptr_t)UINT64_C(0x46554e03) ||
                      rows != UINT32_C(4) || cols != UINT32_C(4) || inner != UINT32_C(4) ||
                      (alpha_bits == UINT32_C(0x3fc00000) && beta_bits == UINT32_C(0x3f000000)));
      {
        const int slot = mf_fake_alloc_slot(dst_addr);
        if (ok != 0 && epilogue == UINT32_C(0) && rows == 1U && cols == 1U && slot >= 0) {
          if (function == (void*)(uintptr_t)UINT64_C(0x46554e03)) {
            const uint16_t h16_val = UINT16_C(0x3e00); /* 1.5h */
            (void)memcpy(mf_fake_alloc_scratch[slot], &h16_val, sizeof(h16_val));
          } else if (function == (void*)(uintptr_t)UINT64_C(0x46554e08)) {
            const uint16_t bf16_val = UINT16_C(0x3fc0); /* 1.5bf */
            (void)memcpy(mf_fake_alloc_scratch[slot], &bf16_val, sizeof(bf16_val));
          } else {
            const float fval = (float)inner + 0.5F;
            (void)memcpy(mf_fake_alloc_scratch[slot], &fval, sizeof(fval));
          }
        }
      }
      return ok != 0 ? 0 : 1;
    }
    {
      const uint32_t ep_val =
          epilogue != UINT32_C(0) ? *(const uint32_t*)parameters[scalar_offset + 11U] : UINT32_C(0);
      const int ep_ok =
          (epilogue == UINT32_C(0)) ||
          (ep_val == UINT32_C(1) || ep_val == UINT32_C(2) || ep_val == UINT32_C(4) ||
           ep_val == UINT32_C(6) || ep_val == UINT32_C(32) || ep_val == UINT32_C(36));
      return elem_count == 4U && rows == 2U && cols == 2U && inner == 2U &&
                     alpha_bits == UINT32_C(0x3f800000) &&
                     (beta_bits == UINT32_C(0) ||
                      (epilogue == UINT32_C(0) && beta_bits == UINT32_C(0x3f800000))) &&
                     ep_ok != 0
                 ? 0
                 : 1;
    }
  }
}

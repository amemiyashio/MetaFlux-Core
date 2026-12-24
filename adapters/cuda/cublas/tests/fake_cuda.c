#include "metaflux/client/protocol.h"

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
  } else {
    return 1;
  }
  return 0;
}

static float mf_fake_dot_scratch = 0.0F;
static int mf_fake_dot_scratch_live = 0;

int cuMemAlloc_v2(unsigned long long* dptr, size_t bytesize) {
  if (dptr == NULL || bytesize == (size_t)0) {
    return 1;
  }
  mf_fake_dot_scratch = 0.0F;
  mf_fake_dot_scratch_live = 1;
  *dptr = (unsigned long long)UINT64_C(0x20000000);
  return 0;
}

int cuMemFree_v2(unsigned long long dptr) {
  if (dptr != (unsigned long long)UINT64_C(0x20000000) || mf_fake_dot_scratch_live == 0) {
    return 1;
  }
  mf_fake_dot_scratch_live = 0;
  return 0;
}

int cuMemcpyDtoH_v2(void* dst_host, unsigned long long src_device, size_t byte_count) {
  if (dst_host == NULL || byte_count == (size_t)0) {
    return 1;
  }
  if (src_device == (unsigned long long)UINT64_C(0x20000000) &&
      byte_count <= sizeof(mf_fake_dot_scratch)) {
    (void)memcpy(dst_host, &mf_fake_dot_scratch, byte_count);
    return 0;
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
       src_device == (unsigned long long)UINT64_C(0x40002000))) {
    const size_t nptrs = byte_count / sizeof(void*);
    uintptr_t* out = (uintptr_t*)dst_host;
    const uint64_t base =
        (src_device == (unsigned long long)UINT64_C(0x40000000))
            ? UINT64_C(0x10000000)
            : (src_device == (unsigned long long)UINT64_C(0x40001000) ? UINT64_C(0x10000200)
                                                                      : UINT64_C(0x10000400));
    for (size_t i = 0U; i < nptrs; ++i) {
      out[i] = (uintptr_t)(base + (uint64_t)i * UINT64_C(0x1000));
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
  if (src_host == NULL || dst_device == (unsigned long long)0 ||
      byte_count > sizeof(mf_fake_dot_scratch)) {
    return 1;
  }
  if (dst_device == (unsigned long long)UINT64_C(0x20000000)) {
    (void)memcpy(&mf_fake_dot_scratch, src_host, byte_count);
  }
  return 0;
}

int cuMemcpyHtoDAsync_v2(unsigned long long dst_device, const void* src_host, size_t byte_count,
                         void* stream) {
  (void)stream;
  return cuMemcpyHtoD_v2(dst_device, src_host, byte_count);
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
      if (op == UINT32_C(3) && dst_addr == (unsigned long long)UINT64_C(0x20000000)) {
        mf_fake_dot_scratch = (float)n + 0.25F;
      } else if (op == UINT32_C(4) && dst_addr == (unsigned long long)UINT64_C(0x20000000)) {
        mf_fake_dot_scratch = (float)n + 0.75F;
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
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e05) ||
      function == (void*)(uintptr_t)UINT64_C(0x46554e06)) {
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
      if (ok != 0 && epilogue == UINT32_C(0) && rows == 1U && cols == 1U &&
          dst_addr == (unsigned long long)UINT64_C(0x20000000)) {
        mf_fake_dot_scratch = (float)inner + 0.5F;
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

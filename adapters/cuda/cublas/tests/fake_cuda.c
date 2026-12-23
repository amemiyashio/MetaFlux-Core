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
  if (mf_client_kernel_request_validate_v1((const uint8_t*)image, size) != MF_CLIENT_CONTROL_OK ||
      mf_client_load_le32_v1(request->bytes + 20) !=
          MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1) {
    return 200;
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
  } else {
    return 1;
  }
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
  if (function == (void*)(uintptr_t)UINT64_C(0x46554e01)) {
    argument_count = UINT32_C(14);
    scalar_offset = UINT32_C(3);
  } else if (function == (void*)(uintptr_t)UINT64_C(0x46554e02)) {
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
    if (epilogue == UINT32_C(0) && (rows == 1U || cols == 1U)) {
      const uint32_t min_lda = (transa == 0U) ? rows : inner;
      const uint32_t min_ldb = (transb == 0U) ? inner : cols;
      return elem_count == rows * cols && transa <= 1U && transb <= 1U && lda >= min_lda &&
                     ldb >= min_ldb && ldc >= rows &&
                     (alpha_bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000) &&
                     (beta_bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000)
                 ? 0
                 : 1;
    }
    return elem_count == 4U && rows == 2U && cols == 2U && inner == 2U &&
                   alpha_bits == UINT32_C(0x3f800000) &&
                   (beta_bits == UINT32_C(0) ||
                    (epilogue == UINT32_C(0) && beta_bits == UINT32_C(0x3f800000))) &&
                   (epilogue == UINT32_C(0) ||
                    *(const uint32_t*)parameters[scalar_offset + 11U] == epilogue)
               ? 0
               : 1;
  }
}

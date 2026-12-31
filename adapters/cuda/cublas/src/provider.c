#define _GNU_SOURCE

#include "internal.h"

#include "metaflux/contracts/protocol/client.h"
#include "metaflux/contracts/operator/operator.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void mf_cublas_populate_gemm_descriptor(
    mf_gemm_descriptor_t* desc,
    uint64_t m, uint64_t n, uint64_t k,
    const void* a, const void* b, const void* c, void* d,
    float alpha, float beta,
    mf_operator_dtype_t dtype) {
  if (desc == NULL) return;
  memset(desc, 0, sizeof(*desc));
  desc->schema_version = 1;
  desc->m = m;
  desc->n = n;
  desc->k = k;
  desc->alpha = alpha;
  desc->beta = beta;

  desc->a.device_address = (uint64_t)(uintptr_t)a;
  desc->a.dtype = dtype;
  desc->a.layout = MF_OPERATOR_LAYOUT_COL_MAJOR;
  desc->a.rank = 2;
  desc->a.shape[0] = m;
  desc->a.shape[1] = k;

  desc->b.device_address = (uint64_t)(uintptr_t)b;
  desc->b.dtype = dtype;
  desc->b.layout = MF_OPERATOR_LAYOUT_COL_MAJOR;
  desc->b.rank = 2;
  desc->b.shape[0] = k;
  desc->b.shape[1] = n;

  desc->c.device_address = (uint64_t)(uintptr_t)c;
  desc->c.dtype = dtype;
  desc->c.layout = MF_OPERATOR_LAYOUT_COL_MAJOR;
  desc->c.rank = 2;
  desc->c.shape[0] = m;
  desc->c.shape[1] = n;

  desc->d.device_address = (uint64_t)(uintptr_t)d;
  desc->d.dtype = dtype;
  desc->d.layout = MF_OPERATOR_LAYOUT_COL_MAJOR;
  desc->d.rank = 2;
  desc->d.shape[0] = m;
  desc->d.shape[1] = n;

  desc->algorithm_hint = (uint8_t)MF_GEMM_ALGO_BALANCED_STRIPE;
}

#define MF_CUBLAS_LT_DESC_MAGIC UINT32_C(0x4d464c44)
#define MF_CUBLAS_LT_LAYOUT_MAGIC UINT32_C(0x4d464c4c)
#define MF_CUBLAS_LT_PREFERENCE_MAGIC UINT32_C(0x4d464c50)
#define MF_CUBLAS_LT_ALGORITHM_MAGIC UINT64_C(0x4d464c414c474f31)
#define MF_CUBLAS_KERNEL_ENTRY "metaflux_cublas_sgemm_f32"
#define MF_CUBLAS_LT_BIAS_KERNEL_ENTRY "metaflux_cublas_lt_matmul_bias_f32"

struct mf_cublas_lt_matmul_desc {
  uint32_t magic;
  cublasComputeType_t compute_type;
  cudaDataType_t scale_type;
  cublasOperation_t transa;
  cublasOperation_t transb;
  cublasLtEpilogue_t epilogue;
  const void* bias;
  struct mf_cublas_lt_matmul_desc* next;
};

struct mf_cublas_lt_matrix_layout {
  uint32_t magic;
  cudaDataType_t type;
  uint64_t rows;
  uint64_t columns;
  int64_t leading;
  cublasLtOrder_t order;
  int32_t batch_count;
  int64_t batch_stride;
  struct mf_cublas_lt_matrix_layout* next;
};

struct mf_cublas_lt_matmul_preference {
  uint32_t magic;
  uint64_t workspace_size;
  uint32_t minimum_alignment[4];
  struct mf_cublas_lt_matmul_preference* next;
};

pthread_mutex_t mf_cublas_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct cublasContext* mf_cublas_handles;
static mf_cublas_driver mf_cublas_async_driver;
static struct mf_cublas_lt_matmul_desc* mf_cublas_lt_descriptors;
static struct mf_cublas_lt_matrix_layout* mf_cublas_lt_layouts;
static struct mf_cublas_lt_matmul_preference* mf_cublas_lt_preferences;

static const char mf_cublas_sgemm_ptx[] = ".version 9.0\n"
                                          ".target sm_70\n"
                                          ".address_size 64\n"
                                          ".visible .entry " MF_CUBLAS_KERNEL_ENTRY "(\n"
                                          "  .param .u64 destination,\n"
                                          "  .param .u64 left,\n"
                                          "  .param .u64 right,\n"
                                          "  .param .u32 element_count,\n"
                                          "  .param .u32 transpose_left,\n"
                                          "  .param .u32 transpose_right,\n"
                                          "  .param .u32 rows,\n"
                                          "  .param .u32 columns,\n"
                                          "  .param .u32 inner,\n"
                                          "  .param .u32 leading_left,\n"
                                          "  .param .u32 leading_right,\n"
                                          "  .param .u32 leading_destination,\n"
                                          "  .param .u32 alpha_bits,\n"
                                          "  .param .u32 beta_bits\n"
                                          ")\n"
                                          "{\n"
                                          "  ret;\n"
                                          "}\n";

static const char mf_cublas_level1_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_level1_f32(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 src,\n"
    "  .param .u32 op,\n"
    "  .param .u32 n,\n"
    "  .param .u32 incx,\n"
    "  .param .u32 incy,\n"
    "  .param .u32 alpha_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_trsm_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_trsm_f32(\n"
    "  .param .u64 b,\n"
    "  .param .u64 a,\n"
    "  .param .u32 flags,\n"
    "  .param .u32 m,\n"
    "  .param .u32 n,\n"
    "  .param .u32 lda,\n"
    "  .param .u32 ldb,\n"
    "  .param .u32 alpha_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_getrf_getrs_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_getrf_getrs_f32(\n"
    "  .param .u64 a,\n"
    "  .param .u64 b,\n"
    "  .param .u64 ipiv,\n"
    "  .param .u64 info,\n"
    "  .param .u32 batch_size,\n"
    "  .param .u32 flags,\n"
    "  .param .u32 n,\n"
    "  .param .u32 nrhs,\n"
    "  .param .u32 lda,\n"
    "  .param .u32 ldb\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_geqrf_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_geqrf_f32(\n"
    "  .param .u64 a,\n"
    "  .param .u64 tau,\n"
    "  .param .u64 info,\n"
    "  .param .u64 dummy,\n"
    "  .param .u32 batch_size,\n"
    "  .param .u32 flags,\n"
    "  .param .u32 m,\n"
    "  .param .u32 n,\n"
    "  .param .u32 lda,\n"
    "  .param .u32 stride_tau\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cusolver_dense_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cusolver_dense_f32(\n"
    "  .param .u64 buf0,\n"
    "  .param .u64 buf1,\n"
    "  .param .u64 buf2,\n"
    "  .param .u64 buf3,\n"
    "  .param .u32 batch_size,\n"
    "  .param .u32 flags,\n"
    "  .param .u32 m,\n"
    "  .param .u32 n,\n"
    "  .param .u32 k,\n"
    "  .param .u32 ld_pack\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cufft_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cufft_f32(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 src,\n"
    "  .param .u64 tmp,\n"
    "  .param .u64 reserved,\n"
    "  .param .u32 batch,\n"
    "  .param .u32 flags,\n"
    "  .param .u32 n,\n"
    "  .param .u32 stage_len,\n"
    "  .param .u32 elem_stride,\n"
    "  .param .u32 inner_count\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_lt_bias_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry " MF_CUBLAS_LT_BIAS_KERNEL_ENTRY "(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u64 bias,\n"
    "  .param .u32 element_count,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 alpha_bits,\n"
    "  .param .u32 beta_bits,\n"
    "  .param .u32 epilogue\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_hgemm_ptx[] = ".version 9.0\n"
                                          ".target sm_70\n"
                                          ".address_size 64\n"
                                          ".visible .entry metaflux_cublas_hgemm_f16(\n"
                                          "  .param .u64 destination,\n"
                                          "  .param .u64 left,\n"
                                          "  .param .u64 right,\n"
                                          "  .param .u32 element_count,\n"
                                          "  .param .u32 transpose_left,\n"
                                          "  .param .u32 transpose_right,\n"
                                          "  .param .u32 rows,\n"
                                          "  .param .u32 columns,\n"
                                          "  .param .u32 inner,\n"
                                          "  .param .u32 leading_left,\n"
                                          "  .param .u32 leading_right,\n"
                                          "  .param .u32 leading_destination,\n"
                                          "  .param .u32 alpha_bits,\n"
                                          "  .param .u32 beta_bits\n"
                                          ")\n"
                                          "{\n"
                                          "  ret;\n"
                                          "}\n";

static const char mf_cublas_lt_bias_f16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_lt_matmul_bias_f16(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u64 bias,\n"
    "  .param .u32 element_count,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 alpha_bits,\n"
    "  .param .u32 beta_bits,\n"
    "  .param .u32 epilogue\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_bf16_gemm_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_hgemm_bf16(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u32 element_count,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 alpha_bits,\n"
    "  .param .u32 beta_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_lt_bias_bf16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_lt_matmul_bias_bf16(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u64 bias,\n"
    "  .param .u32 element_count,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 alpha_bits,\n"
    "  .param .u32 beta_bits,\n"
    "  .param .u32 epilogue\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_batched_bf16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_strided_batched_hgemm_bf16(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u32 total_elements,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 stride_left,\n"
    "  .param .u32 stride_right,\n"
    "  .param .u32 stride_destination,\n"
    "  .param .u32 alpha_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_batched_sgemm_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_strided_batched_sgemm_f32(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u32 total_elements,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 stride_left,\n"
    "  .param .u32 stride_right,\n"
    "  .param .u32 stride_destination,\n"
    "  .param .u32 alpha_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_batched_hgemm_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_strided_batched_hgemm_f16(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u32 total_elements,\n"
    "  .param .u32 transpose_left,\n"
    "  .param .u32 transpose_right,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 columns,\n"
    "  .param .u32 inner,\n"
    "  .param .u32 leading_left,\n"
    "  .param .u32 leading_right,\n"
    "  .param .u32 leading_destination,\n"
    "  .param .u32 stride_left,\n"
    "  .param .u32 stride_right,\n"
    "  .param .u32 stride_destination,\n"
    "  .param .u32 alpha_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static const char mf_cublas_badd_axpby_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry metaflux_cublas_badd_axpby(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u32 count,\n"
    "  .param .u32 dtype_id,\n"
    "  .param .u32 beta_bits\n"
    ")\n"
    "{\n"
    "  ret;\n"
    "}\n";

static int mf_cublas_trace_enabled(void) {
  static int enabled = -1;
  if (enabled < 0) {
    enabled = getenv("METAFLUX_TRACE_STUBS") != NULL ? 1 : 0;
  }
  return enabled;
}

static int mf_cublas_resolve(void* library, const char* name, void* destination,
                             size_t destination_size) {
  void* symbol = NULL;
  if (library == NULL || name == NULL || destination == NULL ||
      destination_size != sizeof(symbol)) {
    return 0;
  }
  symbol = dlsym(library, name);
  if (symbol == NULL) {
    return 0;
  }
  (void)memcpy(destination, &symbol, sizeof(symbol));
  return 1;
}

void mf_cublas_driver_close(mf_cublas_driver* driver) {
  if (driver != NULL && driver->library != NULL) {
    (void)dlclose(driver->library);
    (void)memset(driver, 0, sizeof(*driver));
  }
}

cublasStatus_t mf_cublas_driver_open(mf_cublas_driver* driver) {
  mf_cuda_bootstrap_fn bootstrap = NULL;
  mf_cu_context current = NULL;
  typedef mf_cu_result (*mf_cu_primary_retain_fn)(mf_cu_context* ctx, int dev);
  mf_cu_primary_retain_fn primary_retain = NULL;
  if (driver == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  (void)memset(driver, 0, sizeof(*driver));
  driver->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (driver->library == NULL ||
      !mf_cublas_resolve(driver->library, "mf_cuda_provider_bootstrap_abi_version", &bootstrap,
                         sizeof(bootstrap)) ||
      bootstrap() != MF_CUBLAS_DRIVER_BOOTSTRAP_ABI ||
      !mf_cublas_resolve(driver->library, "cuCtxGetCurrent", &driver->ctx_get_current,
                         sizeof(driver->ctx_get_current)) ||
      !mf_cublas_resolve(driver->library, "cuModuleLoadData", &driver->module_load_data,
                         sizeof(driver->module_load_data)) ||
      !mf_cublas_resolve(driver->library, "cuModuleGetFunction", &driver->module_get_function,
                         sizeof(driver->module_get_function)) ||
      !mf_cublas_resolve(driver->library, "cuModuleUnload", &driver->module_unload,
                         sizeof(driver->module_unload)) ||
      !mf_cublas_resolve(driver->library, "cuLaunchKernel", &driver->launch_kernel,
                         sizeof(driver->launch_kernel))) {
    mf_cublas_driver_close(driver);
    return CUBLAS_STATUS_NOT_INITIALIZED;
  }
  typedef mf_cu_result (*mf_cu_init_fn)(unsigned int flags);
  typedef mf_cu_result (*mf_cu_push_fn)(mf_cu_context ctx);
  mf_cu_init_fn cu_init = NULL;
  mf_cu_push_fn ctx_push = NULL;
  if (mf_cublas_resolve(driver->library, "cuInit", &cu_init, sizeof(cu_init))) {
    (void)cu_init(0);
  }
  int had_current = 0;
  if (driver->ctx_get_current(&current) == 0 && current != NULL) {
    had_current = 1;
  } else if (mf_cublas_resolve(driver->library, "cuDevicePrimaryCtxRetain", &primary_retain,
                               sizeof(primary_retain))) {
    (void)primary_retain(&current, 0);
  }
  if (current != NULL && had_current == 0) {
    if (mf_cublas_resolve(driver->library, "cuCtxPushCurrent_v2", &ctx_push, sizeof(ctx_push)) ||
        mf_cublas_resolve(driver->library, "cuCtxPushCurrent", &ctx_push, sizeof(ctx_push))) {
      (void)ctx_push(current);
    }
  }
  if (current == NULL) {
    mf_cublas_driver_close(driver);
    return CUBLAS_STATUS_NOT_INITIALIZED;
  }
  if (!mf_cublas_resolve(driver->library, "cuMemAlloc_v2", &driver->mem_alloc,
                         sizeof(driver->mem_alloc))) {
    (void)mf_cublas_resolve(driver->library, "cuMemAlloc", &driver->mem_alloc,
                            sizeof(driver->mem_alloc));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemFree_v2", &driver->mem_free,
                         sizeof(driver->mem_free))) {
    (void)mf_cublas_resolve(driver->library, "cuMemFree", &driver->mem_free,
                            sizeof(driver->mem_free));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemcpyDtoH_v2", &driver->memcpy_dtoh,
                         sizeof(driver->memcpy_dtoh))) {
    (void)mf_cublas_resolve(driver->library, "cuMemcpyDtoH", &driver->memcpy_dtoh,
                            sizeof(driver->memcpy_dtoh));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemcpyDtoHAsync_v2", &driver->memcpy_dtoh_async,
                         sizeof(driver->memcpy_dtoh_async))) {
    (void)mf_cublas_resolve(driver->library, "cuMemcpyDtoHAsync", &driver->memcpy_dtoh_async,
                            sizeof(driver->memcpy_dtoh_async));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemcpyHtoD_v2", &driver->memcpy_htod,
                         sizeof(driver->memcpy_htod))) {
    (void)mf_cublas_resolve(driver->library, "cuMemcpyHtoD", &driver->memcpy_htod,
                            sizeof(driver->memcpy_htod));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemcpyHtoDAsync_v2", &driver->memcpy_htod_async,
                         sizeof(driver->memcpy_htod_async))) {
    (void)mf_cublas_resolve(driver->library, "cuMemcpyHtoDAsync", &driver->memcpy_htod_async,
                            sizeof(driver->memcpy_htod_async));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemcpyDtoD_v2", &driver->memcpy_dtod,
                         sizeof(driver->memcpy_dtod))) {
    (void)mf_cublas_resolve(driver->library, "cuMemcpyDtoD", &driver->memcpy_dtod,
                            sizeof(driver->memcpy_dtod));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemcpyDtoDAsync_v2", &driver->memcpy_dtod_async,
                         sizeof(driver->memcpy_dtod_async))) {
    (void)mf_cublas_resolve(driver->library, "cuMemcpyDtoDAsync", &driver->memcpy_dtod_async,
                            sizeof(driver->memcpy_dtod_async));
  }
  if (!mf_cublas_resolve(driver->library, "cuMemsetD8_v2", &driver->memset_d8,
                         sizeof(driver->memset_d8))) {
    (void)mf_cublas_resolve(driver->library, "cuMemsetD8", &driver->memset_d8,
                            sizeof(driver->memset_d8));
  }
  (void)mf_cublas_resolve(driver->library, "cuMemsetD8Async", &driver->memset_d8_async,
                          sizeof(driver->memset_d8_async));
  (void)mf_cublas_resolve(driver->library, "cuStreamSynchronize", &driver->stream_synchronize,
                          sizeof(driver->stream_synchronize));
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t mf_cublas_get_any_driver_locked(mf_cublas_driver** out_driver) {
  if (out_driver == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (mf_cublas_handles != NULL) {
    *out_driver = &mf_cublas_handles->driver;
    return CUBLAS_STATUS_SUCCESS;
  }
  if (mf_cublas_async_driver.library == NULL) {
    const cublasStatus_t status = mf_cublas_driver_open(&mf_cublas_async_driver);
    if (status != CUBLAS_STATUS_SUCCESS) {
      return status;
    }
  }
  *out_driver = &mf_cublas_async_driver;
  return CUBLAS_STATUS_SUCCESS;
}

struct cublasContext* mf_cublas_find_locked(cublasHandle_t handle) {
  struct cublasContext* current = mf_cublas_handles;
  while (current != NULL) {
    if (current == handle && current->magic == MF_CUBLAS_HANDLE_MAGIC) {
      return current;
    }
    current = current->next;
  }
  return NULL;
}

static struct mf_cublas_lt_matmul_desc*
mf_cublas_lt_find_descriptor_locked(cublasLtMatmulDesc_t descriptor) {
  struct mf_cublas_lt_matmul_desc* current = mf_cublas_lt_descriptors;
  while (current != NULL) {
    if (current == descriptor && current->magic == MF_CUBLAS_LT_DESC_MAGIC) {
      return current;
    }
    current = current->next;
  }
  return NULL;
}

static struct mf_cublas_lt_matrix_layout*
mf_cublas_lt_find_layout_locked(cublasLtMatrixLayout_t layout) {
  struct mf_cublas_lt_matrix_layout* current = mf_cublas_lt_layouts;
  while (current != NULL) {
    if (current == layout && current->magic == MF_CUBLAS_LT_LAYOUT_MAGIC) {
      return current;
    }
    current = current->next;
  }
  return NULL;
}

static struct mf_cublas_lt_matmul_preference*
mf_cublas_lt_find_preference_locked(cublasLtMatmulPreference_t preference) {
  struct mf_cublas_lt_matmul_preference* current = mf_cublas_lt_preferences;
  while (current != NULL) {
    if (current == preference && current->magic == MF_CUBLAS_LT_PREFERENCE_MAGIC) {
      return current;
    }
    current = current->next;
  }
  return NULL;
}

cublasStatus_t mf_cublas_map_driver_status(mf_cu_result result) {
  switch (result) {
  case 0:
    return CUBLAS_STATUS_SUCCESS;
  case 1:
  case 201:
  case 400:
    return CUBLAS_STATUS_INVALID_VALUE;
  case 2:
    return CUBLAS_STATUS_ALLOC_FAILED;
  case 3:
  case 4:
  case 100:
    return CUBLAS_STATUS_NOT_INITIALIZED;
  case 801:
    return CUBLAS_STATUS_NOT_SUPPORTED;
  default:
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

static int mf_cublas_operation_supported(cublasOperation_t operation) {
  return operation == CUBLAS_OP_N || operation == CUBLAS_OP_T || operation == CUBLAS_OP_C;
}

static int mf_cublas_matrix_span(uint32_t rows, uint32_t columns, uint32_t leading,
                                 uint32_t* span) {
  const uint64_t required =
      columns == UINT32_C(0) ? UINT64_C(0) : (uint64_t)(columns - UINT32_C(1)) * leading + rows;
  if (span == NULL || rows == UINT32_C(0) || columns == UINT32_C(0) || leading < rows ||
      required > UINT32_MAX) {
    return 0;
  }
  *span = (uint32_t)required;
  return 1;
}

static cublasStatus_t mf_cublas_prepare_sgemm_locked(struct cublasContext* handle) {
  uint8_t payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(mf_cublas_sgemm_ptx) - 1U];
  mf_client_kernel_request_v1* request = (mf_client_kernel_request_v1*)payload;
  mf_cu_result result = 0;
  if (handle->module != NULL && handle->function != NULL) {
    return CUBLAS_STATUS_SUCCESS;
  }
  mf_client_kernel_request_init_v1(request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   sizeof(payload));
  (void)memcpy(payload + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, mf_cublas_sgemm_ptx,
               sizeof(mf_cublas_sgemm_ptx) - 1U);
  result = handle->driver.module_load_data(&handle->module, payload);
  if (result == 0) {
    result = handle->driver.module_get_function(&handle->function, handle->module,
                                                MF_CUBLAS_KERNEL_ENTRY);
  }
  if (result != 0) {
    if (handle->module != NULL) {
      (void)handle->driver.module_unload(handle->module);
    }
    handle->module = NULL;
    handle->function = NULL;
  }
  return mf_cublas_map_driver_status(result);
}

static cublasStatus_t mf_cublas_prepare_lt_bias_locked(struct cublasContext* handle) {
  uint8_t payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(mf_cublas_lt_bias_ptx) - 1U];
  mf_client_kernel_request_v1* request = (mf_client_kernel_request_v1*)payload;
  mf_cu_result result = 0;
  if (handle->lt_bias_module != NULL && handle->lt_bias_function != NULL) {
    return CUBLAS_STATUS_SUCCESS;
  }
  mf_client_kernel_request_init_v1(request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   sizeof(payload));
  (void)memcpy(payload + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, mf_cublas_lt_bias_ptx,
               sizeof(mf_cublas_lt_bias_ptx) - 1U);
  result = handle->driver.module_load_data(&handle->lt_bias_module, payload);
  if (result == 0) {
    result = handle->driver.module_get_function(&handle->lt_bias_function, handle->lt_bias_module,
                                                MF_CUBLAS_LT_BIAS_KERNEL_ENTRY);
  }
  if (result != 0) {
    if (handle->lt_bias_module != NULL) {
      (void)handle->driver.module_unload(handle->lt_bias_module);
    }
    handle->lt_bias_module = NULL;
    handle->lt_bias_function = NULL;
  }
  return mf_cublas_map_driver_status(result);
}

static cublasStatus_t mf_cublas_prepare_hgemm_locked(struct cublasContext* handle) {
  uint8_t payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(mf_cublas_hgemm_ptx) - 1U];
  mf_client_kernel_request_v1* request = (mf_client_kernel_request_v1*)payload;
  mf_cu_result result = 0;
  if (handle->hgemm_module != NULL && handle->hgemm_function != NULL) {
    return CUBLAS_STATUS_SUCCESS;
  }
  mf_client_kernel_request_init_v1(request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   sizeof(payload));
  (void)memcpy(payload + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, mf_cublas_hgemm_ptx,
               sizeof(mf_cublas_hgemm_ptx) - 1U);
  result = handle->driver.module_load_data(&handle->hgemm_module, payload);
  if (result == 0) {
    result = handle->driver.module_get_function(&handle->hgemm_function, handle->hgemm_module,
                                                "metaflux_cublas_hgemm_f16");
  }
  if (result != 0) {
    if (handle->hgemm_module != NULL) {
      (void)handle->driver.module_unload(handle->hgemm_module);
    }
    handle->hgemm_module = NULL;
    handle->hgemm_function = NULL;
  }
  return mf_cublas_map_driver_status(result);
}

cublasStatus_t mf_cublas_prepare_custom_locked(
    struct cublasContext* handle, mf_cu_module* out_mod, mf_cu_function* out_fn,
    uint32_t operation, const char* ptx, size_t ptx_len, const char* entry_name) {
  uint8_t payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1024U];
  mf_client_kernel_request_v1* request = (mf_client_kernel_request_v1*)payload;
  mf_cu_result result = 0;
  if (*out_mod != NULL && *out_fn != NULL) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (ptx_len > 1024U) {
    return CUBLAS_STATUS_INTERNAL_ERROR;
  }
  mf_client_kernel_request_init_v1(request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   operation, MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + ptx_len);
  (void)memcpy(payload + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, ptx, ptx_len);
  result = handle->driver.module_load_data(out_mod, payload);
  if (result == 0) {
    result = handle->driver.module_get_function(out_fn, *out_mod, entry_name);
  }
  if (result != 0) {
    if (*out_mod != NULL) {
      (void)handle->driver.module_unload(*out_mod);
    }
    *out_mod = NULL;
    *out_fn = NULL;
  }
  return mf_cublas_map_driver_status(result);
}

uint32_t mf_cublas_provider_bootstrap_abi_version(void) { return UINT32_C(1); }

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
  struct cublasContext* created = NULL;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (handle == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  *handle = NULL;
  created = (struct cublasContext*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  status = mf_cublas_driver_open(&created->driver);
  if (status != CUBLAS_STATUS_SUCCESS) {
    free(created);
    return status;
  }
  created->magic = MF_CUBLAS_HANDLE_MAGIC;
  created->pointer_mode = CUBLAS_POINTER_MODE_HOST;
  created->math_mode = CUBLAS_DEFAULT_MATH;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cublas_handles;
  mf_cublas_handles = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *handle = created;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
  struct cublasContext** link = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cublas_handles;
  while (*link != NULL && *link != handle) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUBLAS_HANDLE_MAGIC) {
    struct cublasContext* current = *link;
    if (current->module != NULL) {
      status = mf_cublas_map_driver_status(current->driver.module_unload(current->module));
    } else {
      status = CUBLAS_STATUS_SUCCESS;
    }
    if (current->lt_bias_module != NULL) {
      const cublasStatus_t lt_status =
          mf_cublas_map_driver_status(current->driver.module_unload(current->lt_bias_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = lt_status;
      }
    }
    if (current->hgemm_module != NULL) {
      const cublasStatus_t hg_status =
          mf_cublas_map_driver_status(current->driver.module_unload(current->hgemm_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = hg_status;
      }
    }
    if (current->lt_bias_f16_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->lt_bias_f16_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->batched_sgemm_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->batched_sgemm_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->batched_hgemm_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->batched_hgemm_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->lt_bias_bf16_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->lt_bias_bf16_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->bf16_gemm_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->bf16_gemm_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->batched_bf16_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->batched_bf16_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->level1_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->level1_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->trsm_f32_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->trsm_f32_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->getrf_getrs_f32_module != NULL) {
      const cublasStatus_t s = mf_cublas_map_driver_status(
          current->driver.module_unload(current->getrf_getrs_f32_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->geqrf_f32_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->geqrf_f32_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->cusolver_dense_f32_module != NULL) {
      const cublasStatus_t s = mf_cublas_map_driver_status(
          current->driver.module_unload(current->cusolver_dense_f32_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->cufft_f32_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->cufft_f32_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->badd_axpby_module != NULL) {
      const cublasStatus_t s =
          mf_cublas_map_driver_status(current->driver.module_unload(current->badd_axpby_module));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = s;
      }
    }
    if (current->badd_scratch != (mf_cu_device_pointer)0 && current->driver.mem_free != NULL) {
      (void)current->driver.mem_free(current->badd_scratch);
      current->badd_scratch = (mf_cu_device_pointer)0;
      current->badd_scratch_bytes = (size_t)0;
    }
    if (current->dot_scratch != (mf_cu_device_pointer)0 && current->driver.mem_free != NULL) {
      (void)current->driver.mem_free(current->dot_scratch);
      current->dot_scratch = (mf_cu_device_pointer)0;
    }
    if (current->cusolver_scratch != (mf_cu_device_pointer)0 && current->driver.mem_free != NULL) {
      (void)current->driver.mem_free(current->cusolver_scratch);
      current->cusolver_scratch = (mf_cu_device_pointer)0;
      current->cusolver_scratch_bytes = (size_t)0;
    }
    if (current->cusolver_ipiv32 != (mf_cu_device_pointer)0 && current->driver.mem_free != NULL) {
      (void)current->driver.mem_free(current->cusolver_ipiv32);
      current->cusolver_ipiv32 = (mf_cu_device_pointer)0;
      current->cusolver_ipiv32_bytes = (size_t)0;
    }
    *link = current->next;
    current->magic = UINT32_C(0);
    mf_cublas_driver_close(&current->driver);
    free(current);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int* version) {
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cublas_find_locked(handle) != NULL) {
    status = version == NULL ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_SUCCESS;
    if (version != NULL) {
      *version = MF_CUBLAS_VERSION;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasGetProperty(mf_cublas_library_property property, int* value) {
  if (value == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  switch (property) {
  case MF_CUBLAS_LIBRARY_PROPERTY_MAJOR:
    *value = 12;
    break;
  case MF_CUBLAS_LIBRARY_PROPERTY_MINOR:
    *value = 6;
    break;
  case MF_CUBLAS_LIBRARY_PROPERTY_PATCH:
    *value = 4;
    break;
  default:
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  return CUBLAS_STATUS_SUCCESS;
}

size_t cublasGetCudartVersion(void) { return (size_t)MF_CUBLAS_CUDART_VERSION; }

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void* workspace,
                                     size_t workspace_size) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    if ((workspace == NULL) != (workspace_size == 0U)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      current->workspace = workspace;
      current->workspace_size = workspace_size;
      status = CUBLAS_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t stream) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    current->stream = stream;
    status = CUBLAS_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t* stream) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    status = stream == NULL ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_SUCCESS;
    if (stream != NULL) {
      *stream = current->stream;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t* mode) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    status = mode == NULL ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_SUCCESS;
    if (mode != NULL) {
      *mode = current->pointer_mode;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t mode) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      current->pointer_mode = mode;
      status = CUBLAS_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t* mode) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    status = mode == NULL ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_SUCCESS;
    if (mode != NULL) {
      *mode = current->math_mode;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  const int base = (int)mode & 0xf;
  const int flags = (int)mode & ~0xf;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current != NULL) {
    if (base > (int)CUBLAS_TF32_TENSOR_OP_MATH ||
        (flags & ~(int)CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != 0) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      current->math_mode = mode;
      status = CUBLAS_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

const char* cublasGetStatusName(cublasStatus_t status) {
  switch (status) {
  case CUBLAS_STATUS_SUCCESS:
    return "CUBLAS_STATUS_SUCCESS";
  case CUBLAS_STATUS_NOT_INITIALIZED:
    return "CUBLAS_STATUS_NOT_INITIALIZED";
  case CUBLAS_STATUS_ALLOC_FAILED:
    return "CUBLAS_STATUS_ALLOC_FAILED";
  case CUBLAS_STATUS_INVALID_VALUE:
    return "CUBLAS_STATUS_INVALID_VALUE";
  case CUBLAS_STATUS_ARCH_MISMATCH:
    return "CUBLAS_STATUS_ARCH_MISMATCH";
  case CUBLAS_STATUS_MAPPING_ERROR:
    return "CUBLAS_STATUS_MAPPING_ERROR";
  case CUBLAS_STATUS_EXECUTION_FAILED:
    return "CUBLAS_STATUS_EXECUTION_FAILED";
  case CUBLAS_STATUS_INTERNAL_ERROR:
    return "CUBLAS_STATUS_INTERNAL_ERROR";
  case CUBLAS_STATUS_NOT_SUPPORTED:
    return "CUBLAS_STATUS_NOT_SUPPORTED";
  case CUBLAS_STATUS_LICENSE_ERROR:
    return "CUBLAS_STATUS_LICENSE_ERROR";
  default:
    return "CUBLAS_STATUS_UNKNOWN";
  }
}

const char* cublasGetStatusString(cublasStatus_t status) {
  switch (status) {
  case CUBLAS_STATUS_SUCCESS:
    return "success";
  case CUBLAS_STATUS_NOT_INITIALIZED:
    return "library or MetaFlux CUDA context is not initialized";
  case CUBLAS_STATUS_ALLOC_FAILED:
    return "resource allocation failed";
  case CUBLAS_STATUS_INVALID_VALUE:
    return "invalid value";
  case CUBLAS_STATUS_NOT_SUPPORTED:
    return "operation is outside the qualified MetaFlux cuBLAS profile";
  case CUBLAS_STATUS_EXECUTION_FAILED:
    return "daemon submission failed";
  default:
    return "cuBLAS operation failed";
  }
}

static int mf_cublas_float_is_finite(float value) {
  uint32_t bits = UINT32_C(0);
  (void)memcpy(&bits, &value, sizeof(bits));
  return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

static uint32_t mf_cublas_f16_bits_to_f32_bits(uint16_t h) {
  const uint32_t sign = ((uint32_t)(h & UINT16_C(0x8000))) << 16U;
  const uint32_t exp = (uint32_t)((h >> 10U) & UINT16_C(0x1f));
  const uint32_t frac = (uint32_t)(h & UINT16_C(0x03ff));
  if (exp == UINT32_C(0)) {
    if (frac == UINT32_C(0)) {
      return sign;
    }
    uint32_t f = frac;
    uint32_t e = UINT32_C(127) - UINT32_C(14);
    while ((f & UINT32_C(0x0400)) == UINT32_C(0)) {
      f <<= 1U;
      e -= UINT32_C(1);
    }
    f &= UINT32_C(0x03ff);
    return sign | (e << 23U) | (f << 13U);
  }
  if (exp == UINT32_C(31)) {
    return sign | UINT32_C(0x7f800000) | (frac << 13U);
  }
  return sign | ((exp + (UINT32_C(127) - UINT32_C(15))) << 23U) | (frac << 13U);
}

cublasStatus_t mf_cublas_copy_dtoh_locked(struct cublasContext* current, void* host_dst,
                                          mf_cu_device_pointer dev_src, size_t bytes) {
  mf_cu_result res = 0;
  if (current->stream != NULL && current->driver.memcpy_dtoh_async != NULL &&
      current->driver.stream_synchronize != NULL) {
    res = current->driver.memcpy_dtoh_async(host_dst, dev_src, bytes, current->stream);
    if (res == 0) {
      res = current->driver.stream_synchronize(current->stream);
    }
    return mf_cublas_map_driver_status(res);
  }
  if (current->driver.memcpy_dtoh != NULL) {
    if (current->stream != NULL && current->driver.stream_synchronize != NULL) {
      res = current->driver.stream_synchronize(current->stream);
      if (res != 0) {
        return mf_cublas_map_driver_status(res);
      }
    }
    res = current->driver.memcpy_dtoh(host_dst, dev_src, bytes);
    return mf_cublas_map_driver_status(res);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t mf_cublas_copy_htod_locked(struct cublasContext* current,
                                          mf_cu_device_pointer dev_dst, const void* host_src,
                                          size_t bytes) {
  if (bytes == (size_t)0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (current->stream != NULL && current->driver.memcpy_htod_async != NULL) {
    return mf_cublas_map_driver_status(
        current->driver.memcpy_htod_async(dev_dst, host_src, bytes, current->stream));
  }
  if (current->driver.memcpy_htod != NULL) {
    return mf_cublas_map_driver_status(current->driver.memcpy_htod(dev_dst, host_src, bytes));
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t mf_cublas_zero_device_bytes_locked(struct cublasContext* current,
                                                  mf_cu_device_pointer dst, size_t bytes) {
  if (bytes == (size_t)0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (current->driver.memset_d8_async != NULL) {
    return mf_cublas_map_driver_status(
        current->driver.memset_d8_async(dst, 0U, bytes, current->stream));
  }
  if (current->driver.memset_d8 != NULL) {
    return mf_cublas_map_driver_status(current->driver.memset_d8(dst, 0U, bytes));
  }
  {
    uint8_t z_stack[256];
    uint8_t* z_buf = z_stack;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    if (bytes > sizeof(z_stack)) {
      z_buf = (uint8_t*)calloc(1U, bytes);
      if (z_buf == NULL) {
        return CUBLAS_STATUS_ALLOC_FAILED;
      }
    } else {
      (void)memset(z_stack, 0, bytes);
    }
    st = mf_cublas_copy_htod_locked(current, dst, z_buf, bytes);
    if (z_buf != z_stack) {
      free(z_buf);
    }
    return st;
  }
}

static cublasStatus_t mf_cublas_read_f32_scalar_locked(struct cublasContext* current,
                                                       const float* scalar, float* out_val) {
  if (scalar == NULL || out_val == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
    *out_val = *scalar;
  } else {
    const cublasStatus_t st = mf_cublas_copy_dtoh_locked(
        current, out_val, (mf_cu_device_pointer)(uintptr_t)scalar, sizeof(float));
    if (st != CUBLAS_STATUS_SUCCESS) {
      return st;
    }
  }
  return mf_cublas_float_is_finite(*out_val) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}

static cublasStatus_t mf_cublas_read_scalar_f32_bits_locked(struct cublasContext* current,
                                                            const void* scalar, int is_f16_scalar,
                                                            uint32_t* out_f32_bits) {
  uint32_t f32_bits = UINT32_C(0);
  if (scalar == NULL || out_f32_bits == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (is_f16_scalar != 0) {
    uint16_t h16 = UINT16_C(0);
    if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      (void)memcpy(&h16, scalar, sizeof(h16));
    } else {
      const cublasStatus_t st = mf_cublas_copy_dtoh_locked(
          current, &h16, (mf_cu_device_pointer)(uintptr_t)scalar, sizeof(h16));
      if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
      }
    }
    f32_bits = mf_cublas_f16_bits_to_f32_bits(h16);
  } else {
    if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      (void)memcpy(&f32_bits, scalar, sizeof(f32_bits));
    } else {
      const cublasStatus_t st = mf_cublas_copy_dtoh_locked(
          current, &f32_bits, (mf_cu_device_pointer)(uintptr_t)scalar, sizeof(f32_bits));
      if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
      }
    }
  }
  if ((f32_bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if ((f32_bits & UINT32_C(0x7fffffff)) == UINT32_C(0)) {
    f32_bits = UINT32_C(0);
  }
  *out_f32_bits = f32_bits;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t mf_cublas_strided_batched_launch_locked(
    struct cublasContext* current, cudaDataType_t dtype, uint32_t trans_left, uint32_t trans_right,
    uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb, uint32_t ldc, uint32_t stride_a,
    uint32_t stride_b, uint32_t stride_c, uint32_t batch_count, uint32_t alpha_bits, const void* a,
    const void* b, void* c, cudaStream_t stream) {
  const int is_f16 = (dtype == CUDA_R_16F);
  const int is_bf16 = (dtype == MF_CUDA_R_16BF);
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  mf_cu_device_pointer ptrs[3];
  uint32_t vals[13];
  void* params[16];
  if (is_bf16) {
    st = mf_cublas_prepare_custom_locked(
        current, &current->batched_bf16_module, &current->batched_bf16_function,
        MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1, mf_cublas_batched_bf16_ptx,
        sizeof(mf_cublas_batched_bf16_ptx) - 1U, "metaflux_cublas_strided_batched_hgemm_bf16");
  } else if (is_f16) {
    st = mf_cublas_prepare_custom_locked(
        current, &current->batched_hgemm_module, &current->batched_hgemm_function,
        MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1, mf_cublas_batched_hgemm_ptx,
        sizeof(mf_cublas_batched_hgemm_ptx) - 1U, "metaflux_cublas_strided_batched_hgemm_f16");
  } else {
    st = mf_cublas_prepare_custom_locked(
        current, &current->batched_sgemm_module, &current->batched_sgemm_function,
        MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_batched_sgemm_ptx,
        sizeof(mf_cublas_batched_sgemm_ptx) - 1U, "metaflux_cublas_strided_batched_sgemm_f32");
  }
  if (st != CUBLAS_STATUS_SUCCESS) {
    return st;
  }
  ptrs[0] = (mf_cu_device_pointer)(uintptr_t)c;
  ptrs[1] = (mf_cu_device_pointer)(uintptr_t)a;
  ptrs[2] = (mf_cu_device_pointer)(uintptr_t)b;
  vals[0] = batch_count * m * n;
  vals[1] = trans_left;
  vals[2] = trans_right;
  vals[3] = m;
  vals[4] = n;
  vals[5] = k;
  vals[6] = lda;
  vals[7] = ldb;
  vals[8] = ldc;
  vals[9] = stride_a;
  vals[10] = stride_b;
  vals[11] = stride_c;
  vals[12] = alpha_bits;
  for (uint32_t pi = 0U; pi < 3U; ++pi) {
    params[pi] = &ptrs[pi];
  }
  for (uint32_t pi = 0U; pi < 13U; ++pi) {
    params[3U + pi] = &vals[pi];
  }
  {
    const unsigned int bx = 128U;
    const unsigned int gx = (vals[0] + bx - 1U) / bx;
    const mf_cu_result lres = current->driver.launch_kernel(
        is_bf16 ? current->batched_bf16_function
                : (is_f16 ? current->batched_hgemm_function : current->batched_sgemm_function),
        gx, 1U, 1U, bx, 1U, 1U, 0U, stream, params, NULL);
    return mf_cublas_map_driver_status(lres);
  }
}

static cublasStatus_t mf_cublas_strided_batched_badd_locked(
    struct cublasContext* current, cudaDataType_t dtype, uint32_t trans_left, uint32_t trans_right,
    uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb, uint32_t ldc, uint32_t stride_a,
    uint32_t stride_b, uint32_t stride_c, uint32_t batch_count, uint32_t alpha_bits,
    uint32_t beta_bits, const void* a, const void* b, void* c, cudaStream_t stream) {
  const size_t elem_size = (dtype == CUDA_R_16F || dtype == MF_CUDA_R_16BF) ? 2U : 4U;
  const uint64_t total_elems = (uint64_t)batch_count * (uint64_t)m * (uint64_t)n;
  /* Cap FP16/BF16 scratch-combine to <= 4 MiB so large batched matmuls avoid
     extra DRAM bandwidth and double-rounding while F32 stays bit-exact up to 256 MiB. */
  const size_t max_scratch_bytes =
      (dtype == CUDA_R_16F || dtype == MF_CUDA_R_16BF)
          ? (size_t)4U * (size_t)1024U * (size_t)1024U
          : (size_t)256U * (size_t)1024U * (size_t)1024U;
  const uint32_t dt_id =
      (dtype == MF_CUDA_R_16BF) ? UINT32_C(1) : ((dtype == CUDA_R_16F) ? UINT32_C(2) : UINT32_C(0));
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  size_t need_bytes = 0U;

  if (current->driver.mem_alloc == NULL || current->driver.mem_free == NULL ||
      total_elems == UINT64_C(0) || total_elems > UINT32_MAX ||
      total_elems > max_scratch_bytes / elem_size || beta_bits == UINT32_C(2143346349) ||
      beta_bits == UINT32_C(2143338223)) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  need_bytes = (size_t)(total_elems * (uint64_t)elem_size);
  if (current->badd_scratch == (mf_cu_device_pointer)0 ||
      current->badd_scratch_bytes < need_bytes) {
    mf_cu_device_pointer new_ptr = (mf_cu_device_pointer)0;
    if (current->badd_scratch != (mf_cu_device_pointer)0) {
      (void)current->driver.mem_free(current->badd_scratch);
      current->badd_scratch = (mf_cu_device_pointer)0;
      current->badd_scratch_bytes = (size_t)0;
    }
    st = mf_cublas_map_driver_status(current->driver.mem_alloc(&new_ptr, need_bytes));
    if (st != CUBLAS_STATUS_SUCCESS || new_ptr == (mf_cu_device_pointer)0) {
      return st != CUBLAS_STATUS_SUCCESS ? st : CUBLAS_STATUS_ALLOC_FAILED;
    }
    current->badd_scratch = new_ptr;
    current->badd_scratch_bytes = need_bytes;
  }
  st = mf_cublas_prepare_custom_locked(
      current, &current->badd_axpby_module, &current->badd_axpby_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_badd_axpby_ptx,
      sizeof(mf_cublas_badd_axpby_ptx) - 1U, "metaflux_cublas_badd_axpby");
  if (st != CUBLAS_STATUS_SUCCESS) {
    return st;
  }
  st = mf_cublas_strided_batched_launch_locked(
      current, dtype, trans_left, trans_right, m, n, k, lda, ldb, ldc, stride_a, stride_b, stride_c,
      batch_count, alpha_bits, a, b, (void*)(uintptr_t)current->badd_scratch, stream);
  if (st != CUBLAS_STATUS_SUCCESS) {
    return st;
  }
  {
    mf_cu_device_pointer ptrs[3] = {(mf_cu_device_pointer)(uintptr_t)c, current->badd_scratch,
                                    (mf_cu_device_pointer)(uintptr_t)c};
    uint32_t vals[3] = {(uint32_t)total_elems, dt_id, beta_bits};
    void* params[6] = {&ptrs[0], &ptrs[1], &ptrs[2], &vals[0], &vals[1], &vals[2]};
    const unsigned int gx = (unsigned int)((vals[0] + 127U) / 128U);
    return mf_cublas_map_driver_status(current->driver.launch_kernel(
        current->badd_axpby_function, gx, 1U, 1U, 128U, 1U, 1U, 0U, stream, params, NULL));
  }
}

cublasStatus_t mf_cublas_sgemm_submit_locked(
    struct cublasContext* current, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
    int k, const float* alpha, const float* a, int lda, const float* b, int ldb, const float* beta,
    float* c, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  uint32_t output_span = 0U;
  uint32_t left_span = 0U;
  uint32_t right_span = 0U;
  uint32_t values[11];
  mf_cu_device_pointer pointers[3];
  void* parameters[14];
  mf_cu_result result = 0;
  uint32_t transpose_left = 0U;
  uint32_t transpose_right = 0U;
  uint32_t element_count = 0U;
  unsigned int grid_x = 0U;
  unsigned int grid_y = 0U;
  const unsigned int block_x = 8U;
  const unsigned int block_y = 8U;

  transpose_left = transa == CUBLAS_OP_N ? UINT32_C(0) : UINT32_C(1);
  transpose_right = transb == CUBLAS_OP_N ? UINT32_C(0) : UINT32_C(1);
  if (!mf_cublas_matrix_span(transpose_left == 0U ? (uint32_t)m : (uint32_t)k,
                             transpose_left == 0U ? (uint32_t)k : (uint32_t)m, (uint32_t)lda,
                             &left_span) ||
      !mf_cublas_matrix_span(transpose_right == 0U ? (uint32_t)k : (uint32_t)n,
                             transpose_right == 0U ? (uint32_t)n : (uint32_t)k, (uint32_t)ldb,
                             &right_span) ||
      !mf_cublas_matrix_span((uint32_t)m, (uint32_t)n, (uint32_t)ldc, &output_span) ||
      (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n > UINT32_MAX) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  status = mf_cublas_prepare_sgemm_locked(current);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }

  element_count = (uint32_t)m * (uint32_t)n;
  pointers[0] = (mf_cu_device_pointer)(uintptr_t)c;
  pointers[1] = (mf_cu_device_pointer)(uintptr_t)a;
  pointers[2] = (mf_cu_device_pointer)(uintptr_t)b;
  values[0] = element_count;
  values[1] = transpose_left;
  values[2] = transpose_right;
  values[3] = (uint32_t)m;
  values[4] = (uint32_t)n;
  values[5] = (uint32_t)k;
  values[6] = (uint32_t)lda;
  values[7] = (uint32_t)ldb;
  values[8] = (uint32_t)ldc;
  if (*alpha == 0.0F) {
    values[9] = UINT32_C(0);
  } else {
    (void)memcpy(&values[9], alpha, sizeof(values[9]));
  }
  if (*beta == 0.0F) {
    values[10] = UINT32_C(0);
  } else {
    (void)memcpy(&values[10], beta, sizeof(values[10]));
  }
  parameters[0] = &pointers[0];
  parameters[1] = &pointers[1];
  parameters[2] = &pointers[2];
  parameters[3] = &values[0];
  parameters[4] = &values[1];
  parameters[5] = &values[2];
  parameters[6] = &values[3];
  parameters[7] = &values[4];
  parameters[8] = &values[5];
  parameters[9] = &values[6];
  parameters[10] = &values[7];
  parameters[11] = &values[8];
  parameters[12] = &values[9];
  parameters[13] = &values[10];
  mf_gemm_descriptor_t op_desc;
  mf_cublas_populate_gemm_descriptor(&op_desc, (uint64_t)m, (uint64_t)n, (uint64_t)k, a, b, c, c,
                                     *alpha, *beta, MF_OPERATOR_DTYPE_F32);
  (void)op_desc;

  grid_x = ((unsigned int)m + block_x - 1U) / block_x;
  grid_y = ((unsigned int)n + block_y - 1U) / block_y;
  result = current->driver.launch_kernel(current->function, grid_x, grid_y, 1U, block_x, block_y,
                                         1U, 0U, current->stream, parameters, NULL);
  status = mf_cublas_map_driver_status(result);
  if (status == CUBLAS_STATUS_SUCCESS && mf_cublas_trace_enabled() != 0) {
    fprintf(stderr,
            "MF_CUBLAS_REQUEST operation=sgemm-f32 transa=%u transb=%u m=%u n=%u k=%u "
            "lda=%u ldb=%u ldc=%u alpha-bits=%08x beta-bits=%08x "
            "left-span=%u right-span=%u output-span=%u\n",
            transpose_left, transpose_right, (uint32_t)m, (uint32_t)n, (uint32_t)k, (uint32_t)lda,
            (uint32_t)ldb, (uint32_t)ldc, values[9], values[10], left_span, right_span,
            output_span);
  }
  return status;
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k, const float* alpha,
                              const float* a, int lda, const float* b, int ldb, const float* beta,
                              float* c, int ldc) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  float beta_val = 0.0F;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (!mf_cublas_operation_supported(transa) || !mf_cublas_operation_supported(transb) || m <= 0 ||
      n <= 0 || k <= 0 || alpha == NULL || beta == NULL || a == NULL || b == NULL || c == NULL) {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    if (status == CUBLAS_STATUS_INVALID_VALUE && current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      status = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, beta, &beta_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    if (status == CUBLAS_STATUS_INVALID_VALUE && current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      status = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    goto done;
  }
  if (m < 4 && n < 4 && k < 4 && (alpha_val != 1.0F || (beta_val != 0.0F && beta_val != 1.0F))) {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = mf_cublas_sgemm_submit_locked(current, transa, transb, m, n, k, &alpha_val, a, lda, b,
                                         ldb, &beta_val, c, ldc);

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* descriptor,
                                        cublasComputeType_t compute_type,
                                        cudaDataType_t scale_type) {
  struct mf_cublas_lt_matmul_desc* created = NULL;
  if (descriptor == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  *descriptor = NULL;
  if ((compute_type != CUBLAS_COMPUTE_32F && compute_type != CUBLAS_COMPUTE_16F) ||
      (scale_type != CUDA_R_32F && scale_type != CUDA_R_16F)) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  created = (struct mf_cublas_lt_matmul_desc*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUBLAS_LT_DESC_MAGIC;
  created->compute_type = compute_type;
  created->scale_type = scale_type;
  created->transa = CUBLAS_OP_N;
  created->transb = CUBLAS_OP_N;
  created->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cublas_lt_descriptors;
  mf_cublas_lt_descriptors = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *descriptor = created;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t descriptor) {
  struct mf_cublas_lt_matmul_desc** link = NULL;
  cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cublas_lt_descriptors;
  while (*link != NULL && *link != descriptor) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUBLAS_LT_DESC_MAGIC) {
    struct mf_cublas_lt_matmul_desc* current = *link;
    *link = current->next;
    current->magic = UINT32_C(0);
    free(current);
    status = CUBLAS_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(
    cublasLtMatmulDesc_t descriptor, cublasLtMatmulDescAttributes_t attribute,
    const void* buffer, size_t size) {
  struct mf_cublas_lt_matmul_desc* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_lt_find_descriptor_locked(descriptor);
  if (current == NULL || buffer == NULL) {
    goto done;
  }
  switch (attribute) {
  case CUBLASLT_MATMUL_DESC_TRANSA:
    if (size == sizeof(current->transa)) {
      (void)memcpy(&current->transa, buffer, size);
      status = mf_cublas_operation_supported(current->transa) ? CUBLAS_STATUS_SUCCESS
                                                              : CUBLAS_STATUS_NOT_SUPPORTED;
    }
    break;
  case CUBLASLT_MATMUL_DESC_TRANSB:
    if (size == sizeof(current->transb)) {
      (void)memcpy(&current->transb, buffer, size);
      status = mf_cublas_operation_supported(current->transb) ? CUBLAS_STATUS_SUCCESS
                                                              : CUBLAS_STATUS_NOT_SUPPORTED;
    }
    break;
  case CUBLASLT_MATMUL_DESC_EPILOGUE:
    if (size == sizeof(current->epilogue)) {
      (void)memcpy(&current->epilogue, buffer, size);
      const uint32_t ep = (uint32_t)current->epilogue;
      status = (ep == (uint32_t)CUBLASLT_EPILOGUE_DEFAULT ||
                ep == (uint32_t)CUBLASLT_EPILOGUE_RELU ||
                ep == (uint32_t)CUBLASLT_EPILOGUE_BIAS ||
                ep == (uint32_t)CUBLASLT_EPILOGUE_RELU_BIAS ||
                ep == UINT32_C(32) || ep == UINT32_C(36))
                   ? CUBLAS_STATUS_SUCCESS
                   : CUBLAS_STATUS_NOT_SUPPORTED;
    }
    break;
  case CUBLASLT_MATMUL_DESC_BIAS_POINTER:
    if (size == sizeof(current->bias)) {
      (void)memcpy(&current->bias, buffer, size);
      status = current->bias != NULL ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
    }
    break;
  default:
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    break;
  }

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* layout,
                                           cudaDataType_t type, uint64_t rows,
                                           uint64_t columns, int64_t leading) {
  struct mf_cublas_lt_matrix_layout* created = NULL;
  uint64_t min_dim = UINT64_C(0);
  if (layout == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  *layout = NULL;
  min_dim = rows < columns ? rows : columns;
  if ((type != CUDA_R_32F && type != CUDA_R_16F && type != MF_CUDA_R_16BF) ||
      rows == UINT64_C(0) || columns == UINT64_C(0) ||
      rows > UINT32_MAX || columns > UINT32_MAX ||
      leading <= 0 || (uint64_t)leading > UINT32_MAX || (uint64_t)leading < min_dim) {
    return (type == CUDA_R_32F || type == CUDA_R_16F || type == MF_CUDA_R_16BF)
               ? CUBLAS_STATUS_INVALID_VALUE
               : CUBLAS_STATUS_NOT_SUPPORTED;
  }
  created = (struct mf_cublas_lt_matrix_layout*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUBLAS_LT_LAYOUT_MAGIC;
  created->type = type;
  created->rows = rows;
  created->columns = columns;
  created->leading = leading;
  created->order = CUBLASLT_ORDER_COL;
  created->batch_count = 1;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cublas_lt_layouts;
  mf_cublas_lt_layouts = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *layout = created;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t layout) {
  struct mf_cublas_lt_matrix_layout** link = NULL;
  cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cublas_lt_layouts;
  while (*link != NULL && *link != layout) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUBLAS_LT_LAYOUT_MAGIC) {
    struct mf_cublas_lt_matrix_layout* current = *link;
    *link = current->next;
    current->magic = UINT32_C(0);
    free(current);
    status = CUBLAS_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(
    cublasLtMatrixLayout_t layout, cublasLtMatrixLayoutAttribute_t attribute,
    const void* buffer, size_t size) {
  struct mf_cublas_lt_matrix_layout* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_lt_find_layout_locked(layout);
  if (current == NULL || buffer == NULL) {
    goto done;
  }
  if (attribute == CUBLASLT_MATRIX_LAYOUT_ORDER &&
      size == sizeof(current->order)) {
    cublasLtOrder_t order = CUBLASLT_ORDER_COL;
    (void)memcpy(&order, buffer, size);
    if (order == CUBLASLT_ORDER_COL || order == CUBLASLT_ORDER_ROW) {
      current->order = order;
      status = CUBLAS_STATUS_SUCCESS;
    } else {
      status = CUBLAS_STATUS_NOT_SUPPORTED;
    }
  } else if (attribute == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT &&
             size == sizeof(current->batch_count)) {
    int32_t batch_count = 0;
    (void)memcpy(&batch_count, buffer, size);
    if (batch_count >= 1) {
      current->batch_count = batch_count;
      status = CUBLAS_STATUS_SUCCESS;
    } else {
      status = CUBLAS_STATUS_INVALID_VALUE;
    }
  } else if (attribute == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET &&
             size == sizeof(current->batch_stride)) {
    int64_t batch_stride = 0;
    (void)memcpy(&batch_stride, buffer, size);
    if (batch_stride >= 0) {
      current->batch_stride = batch_stride;
      status = CUBLAS_STATUS_SUCCESS;
    } else {
      status = CUBLAS_STATUS_INVALID_VALUE;
    }
  } else {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
  }

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t
cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* preference) {
  struct mf_cublas_lt_matmul_preference* created = NULL;
  if (preference == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  *preference = NULL;
  created = (struct mf_cublas_lt_matmul_preference*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUBLAS_LT_PREFERENCE_MAGIC;
  created->minimum_alignment[0] = UINT32_C(256);
  created->minimum_alignment[1] = UINT32_C(256);
  created->minimum_alignment[2] = UINT32_C(256);
  created->minimum_alignment[3] = UINT32_C(256);
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cublas_lt_preferences;
  mf_cublas_lt_preferences = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *preference = created;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t preference) {
  struct mf_cublas_lt_matmul_preference** link = NULL;
  cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cublas_lt_preferences;
  while (*link != NULL && *link != preference) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUBLAS_LT_PREFERENCE_MAGIC) {
    struct mf_cublas_lt_matmul_preference* current = *link;
    *link = current->next;
    current->magic = UINT32_C(0);
    free(current);
    status = CUBLAS_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(
    cublasLtMatmulPreference_t preference,
    cublasLtMatmulPreferenceAttributes_t attribute, const void* buffer,
    size_t size) {
  struct mf_cublas_lt_matmul_preference* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_lt_find_preference_locked(preference);
  if (current == NULL || buffer == NULL) {
    goto done;
  }
  if (attribute == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES) {
    if (size == sizeof(current->workspace_size)) {
      (void)memcpy(&current->workspace_size, buffer, size);
      status = CUBLAS_STATUS_SUCCESS;
    }
  } else if (attribute >= CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES &&
             attribute <= CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES) {
    const size_t index =
        (size_t)(attribute - CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES);
    uint32_t alignment = UINT32_C(0);
    if (size == sizeof(alignment)) {
      (void)memcpy(&alignment, buffer, size);
      if (alignment != UINT32_C(0) &&
          (alignment & (alignment - UINT32_C(1))) == UINT32_C(0)) {
        current->minimum_alignment[index] = alignment;
        status = CUBLAS_STATUS_SUCCESS;
      }
    }
  } else {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
  }

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static int mf_cublas_lt_layout_span(const struct mf_cublas_lt_matrix_layout* layout,
                                    uint32_t* out_span) {
  if (layout == NULL || out_span == NULL) {
    return 0;
  }
  if (layout->order == CUBLASLT_ORDER_ROW) {
    return mf_cublas_matrix_span((uint32_t)layout->columns, (uint32_t)layout->rows,
                                 (uint32_t)layout->leading, out_span);
  }
  return mf_cublas_matrix_span((uint32_t)layout->rows, (uint32_t)layout->columns,
                               (uint32_t)layout->leading, out_span);
}

static int mf_cublas_lt_configuration_locked(
    struct mf_cublas_lt_matmul_desc* operation,
    struct mf_cublas_lt_matrix_layout* a,
    struct mf_cublas_lt_matrix_layout* b,
    struct mf_cublas_lt_matrix_layout* c,
    struct mf_cublas_lt_matrix_layout* d, uint32_t* rows,
    uint32_t* columns, uint32_t* inner) {
  uint64_t output_rows = UINT64_C(0);
  uint64_t output_columns = UINT64_C(0);
  uint64_t left_inner = UINT64_C(0);
  uint64_t right_inner = UINT64_C(0);
  uint32_t tmp_span = UINT32_C(0);
  if (operation == NULL || a == NULL || b == NULL || c == NULL || d == NULL ||
      rows == NULL || columns == NULL || inner == NULL ||
      (operation->compute_type != CUBLAS_COMPUTE_32F && operation->compute_type != CUBLAS_COMPUTE_16F) ||
      (operation->scale_type != CUDA_R_32F && operation->scale_type != CUDA_R_16F) ||
      !mf_cublas_operation_supported(operation->transa) ||
      !mf_cublas_operation_supported(operation->transb) ||
      ((uint32_t)operation->epilogue != (uint32_t)CUBLASLT_EPILOGUE_DEFAULT &&
       (uint32_t)operation->epilogue != (uint32_t)CUBLASLT_EPILOGUE_RELU &&
       (uint32_t)operation->epilogue != (uint32_t)CUBLASLT_EPILOGUE_BIAS &&
       (uint32_t)operation->epilogue != (uint32_t)CUBLASLT_EPILOGUE_RELU_BIAS &&
       (uint32_t)operation->epilogue != UINT32_C(32) &&
       (uint32_t)operation->epilogue != UINT32_C(36)) ||
      ((((uint32_t)operation->epilogue & UINT32_C(4)) != UINT32_C(0)) &&
       operation->bias == NULL) ||
      (a->type != CUDA_R_32F && a->type != CUDA_R_16F && a->type != MF_CUDA_R_16BF) ||
      (b->type != CUDA_R_32F && b->type != CUDA_R_16F && b->type != MF_CUDA_R_16BF) ||
      (c->type != CUDA_R_32F && c->type != CUDA_R_16F && c->type != MF_CUDA_R_16BF) ||
      (d->type != CUDA_R_32F && d->type != CUDA_R_16F && d->type != MF_CUDA_R_16BF) ||
      (a->order != CUBLASLT_ORDER_COL && a->order != CUBLASLT_ORDER_ROW) ||
      (b->order != CUBLASLT_ORDER_COL && b->order != CUBLASLT_ORDER_ROW) ||
      (c->order != CUBLASLT_ORDER_COL && c->order != CUBLASLT_ORDER_ROW) ||
      (d->order != CUBLASLT_ORDER_COL && d->order != CUBLASLT_ORDER_ROW) ||
      c->order != d->order ||
      (d->order == CUBLASLT_ORDER_ROW &&
       (((uint32_t)operation->epilogue & UINT32_C(4)) != UINT32_C(0))) ||
      d->batch_count < 1 ||
      (a->batch_count != d->batch_count && a->batch_count != 1) ||
      (b->batch_count != d->batch_count && b->batch_count != 1) ||
      c->batch_count != d->batch_count ||
      a->batch_stride < INT64_C(0) || b->batch_stride < INT64_C(0) ||
      c->batch_stride < INT64_C(0) || d->batch_stride < INT64_C(0)) {
    return 0;
  }
  output_rows = operation->transa == CUBLAS_OP_T ? a->columns : a->rows;
  left_inner = operation->transa == CUBLAS_OP_T ? a->rows : a->columns;
  right_inner = operation->transb == CUBLAS_OP_T ? b->columns : b->rows;
  output_columns = operation->transb == CUBLAS_OP_T ? b->rows : b->columns;
  if (left_inner != right_inner || c->rows != output_rows ||
      c->columns != output_columns || d->rows != output_rows ||
      d->columns != output_columns || output_rows > UINT32_MAX ||
      output_columns > UINT32_MAX || left_inner > UINT32_MAX ||
      !mf_cublas_lt_layout_span(a, &tmp_span) ||
      !mf_cublas_lt_layout_span(b, &tmp_span) ||
      !mf_cublas_lt_layout_span(c, &tmp_span) ||
      !mf_cublas_lt_layout_span(d, &tmp_span)) {
    return 0;
  }
  if (a->type != b->type || a->type != c->type || a->type != d->type) {
    return 0;
  }
  *rows = (uint32_t)output_rows;
  *columns = (uint32_t)output_columns;
  *inner = (uint32_t)left_inner;
  return 1;
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t descriptor,
    cublasLtMatrixLayout_t a_layout, cublasLtMatrixLayout_t b_layout,
    cublasLtMatrixLayout_t c_layout, cublasLtMatrixLayout_t d_layout,
    cublasLtMatmulPreference_t preference, int requested_count,
    cublasLtMatmulHeuristicResult_t results[], int* returned_count) {
  struct cublasContext* current = NULL;
  struct mf_cublas_lt_matmul_desc* operation = NULL;
  struct mf_cublas_lt_matrix_layout* a = NULL;
  struct mf_cublas_lt_matrix_layout* b = NULL;
  struct mf_cublas_lt_matrix_layout* c = NULL;
  struct mf_cublas_lt_matrix_layout* d = NULL;
  struct mf_cublas_lt_matmul_preference* pref = NULL;
  uint32_t rows = UINT32_C(0);
  uint32_t columns = UINT32_C(0);
  uint32_t inner = UINT32_C(0);
  cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
  if (requested_count <= 0 || results == NULL || returned_count == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  *returned_count = 0;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked((cublasHandle_t)(void*)handle);
  operation = mf_cublas_lt_find_descriptor_locked(descriptor);
  a = mf_cublas_lt_find_layout_locked(a_layout);
  b = mf_cublas_lt_find_layout_locked(b_layout);
  c = mf_cublas_lt_find_layout_locked(c_layout);
  d = mf_cublas_lt_find_layout_locked(d_layout);
  pref = mf_cublas_lt_find_preference_locked(preference);
  if (current == NULL) {
    status = CUBLAS_STATUS_NOT_INITIALIZED;
  } else if (operation == NULL || a == NULL || b == NULL || c == NULL ||
             d == NULL || pref == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
  } else if (mf_cublas_lt_configuration_locked(operation, a, b, c, d, &rows,
                                                &columns, &inner)) {
    (void)memset(&results[0], 0, sizeof(results[0]));
    results[0].algo.data[0] = MF_CUBLAS_LT_ALGORITHM_MAGIC;
    results[0].workspaceSize = UINT64_C(0);
    results[0].state = CUBLAS_STATUS_SUCCESS;
    results[0].wavesCount = 1.0F;
    *returned_count = 1;
    status = CUBLAS_STATUS_SUCCESS;
  }
  (void)rows;
  (void)columns;
  (void)inner;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t descriptor,
    const void* alpha, const void* a_pointer, cublasLtMatrixLayout_t a_layout,
    const void* b_pointer, cublasLtMatrixLayout_t b_layout, const void* beta,
    const void* c_pointer, cublasLtMatrixLayout_t c_layout, void* d_pointer,
    cublasLtMatrixLayout_t d_layout, const cublasLtMatmulAlgo_t* algorithm,
    void* workspace, size_t workspace_size, cudaStream_t stream) {
  struct cublasContext* current = NULL;
  struct mf_cublas_lt_matmul_desc* operation = NULL;
  struct mf_cublas_lt_matrix_layout* a = NULL;
  struct mf_cublas_lt_matrix_layout* b = NULL;
  struct mf_cublas_lt_matrix_layout* c = NULL;
  struct mf_cublas_lt_matrix_layout* d = NULL;
  mf_cu_device_pointer pointers[4];
  uint32_t values[12] = {0};
  void* parameters[16];
  uint32_t rows = UINT32_C(0);
  uint32_t columns = UINT32_C(0);
  uint32_t inner = UINT32_C(0);
  uint32_t eff_m = UINT32_C(0);
  uint32_t eff_n = UINT32_C(0);
  uint32_t eff_transa = UINT32_C(0);
  uint32_t eff_transb = UINT32_C(0);
  uint32_t eff_lda = UINT32_C(0);
  uint32_t eff_ldb = UINT32_C(0);
  uint32_t eff_ldd = UINT32_C(0);
  int64_t eff_stride_left = INT64_C(0);
  int64_t eff_stride_right = INT64_C(0);
  int64_t eff_stride_out = INT64_C(0);
  const void* eff_left_ptr = NULL;
  const void* eff_right_ptr = NULL;
  uint32_t left_span = UINT32_C(0);
  uint32_t right_span = UINT32_C(0);
  uint32_t output_span = UINT32_C(0);
  uint32_t alpha_bits = UINT32_C(0);
  uint32_t beta_bits = UINT32_C(0);
  unsigned int grid_x = UINT32_C(0);
  unsigned int grid_y = UINT32_C(0);
  const unsigned int block_x = UINT32_C(8);
  const unsigned int block_y = UINT32_C(8);
  cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
  mf_cu_result result = 0;
  if (alpha == NULL || beta == NULL || a_pointer == NULL ||
      b_pointer == NULL || c_pointer == NULL || d_pointer == NULL ||
      algorithm == NULL || (workspace_size != 0U && workspace == NULL)) {
    if (mf_cublas_trace_enabled() != 0) {
      fprintf(stderr, "MF_CUBLAS_REJECT operation=lt-matmul-bias-f32 reason=arguments\n");
    }
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked((cublasHandle_t)(void*)handle);
  operation = mf_cublas_lt_find_descriptor_locked(descriptor);
  a = mf_cublas_lt_find_layout_locked(a_layout);
  b = mf_cublas_lt_find_layout_locked(b_layout);
  c = mf_cublas_lt_find_layout_locked(c_layout);
  d = mf_cublas_lt_find_layout_locked(d_layout);
  if (current == NULL) {
    if (mf_cublas_trace_enabled() != 0) {
      fprintf(stderr, "MF_CUBLAS_REJECT operation=lt-matmul-bias-f32 reason=handle\n");
    }
    status = CUBLAS_STATUS_NOT_INITIALIZED;
    goto done;
  }
  if (operation == NULL || a == NULL || b == NULL || c == NULL || d == NULL) {
    if (mf_cublas_trace_enabled() != 0) {
      fprintf(stderr,
              "MF_CUBLAS_REJECT operation=lt-matmul-bias-f32 reason=objects "
              "descriptor=%u a=%u b=%u c=%u d=%u\n",
              operation != NULL, a != NULL, b != NULL, c != NULL, d != NULL);
    }
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (!mf_cublas_lt_configuration_locked(operation, a, b, c, d, &rows,
                                          &columns, &inner)) {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (algorithm->data[0] != MF_CUBLAS_LT_ALGORITHM_MAGIC) {
    if (mf_cublas_trace_enabled() != 0) {
      fprintf(stderr, "MF_CUBLAS_REJECT operation=lt-matmul-bias-f32 reason=algorithm\n");
    }
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(
      current, alpha, operation->scale_type == CUDA_R_16F ? 1 : 0, &alpha_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(
      current, beta, operation->scale_type == CUDA_R_16F ? 1 : 0, &beta_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if (beta_bits != UINT32_C(0) &&
      (c_pointer != d_pointer || c->leading != d->leading ||
       c->batch_stride != d->batch_stride)) {
    if (mf_cublas_trace_enabled() != 0) {
      fprintf(stderr,
              "MF_CUBLAS_REJECT operation=lt-matmul-bias-f32 reason=out-of-place-beta "
              "beta-bits=%08x same-output=%u\n",
              beta_bits, c_pointer == d_pointer);
    }
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  {
    const uint32_t ta = (operation->transa == CUBLAS_OP_T) ? UINT32_C(1) : UINT32_C(0);
    const uint32_t tb = (operation->transb == CUBLAS_OP_T) ? UINT32_C(1) : UINT32_C(0);
    if (d->order == CUBLASLT_ORDER_ROW) {
      /* Row-major D[M,N] = opA(A) @ opB(B) <=> Col-major D^T[N,M] = opB(B)^T @ opA(A)^T. */
      eff_m = columns;
      eff_n = rows;
      eff_left_ptr = b_pointer;
      eff_right_ptr = a_pointer;
      eff_transa = (b->order == CUBLASLT_ORDER_ROW) ? tb : (tb ^ UINT32_C(1));
      eff_transb = (a->order == CUBLASLT_ORDER_ROW) ? ta : (ta ^ UINT32_C(1));
      eff_lda = (uint32_t)b->leading;
      eff_ldb = (uint32_t)a->leading;
      eff_ldd = (uint32_t)d->leading;
      eff_stride_left = (b->batch_count > 1) ? b->batch_stride : INT64_C(0);
      eff_stride_right = (a->batch_count > 1) ? a->batch_stride : INT64_C(0);
      eff_stride_out = (d->batch_count > 1) ? d->batch_stride : INT64_C(0);
    } else {
      eff_m = rows;
      eff_n = columns;
      eff_left_ptr = a_pointer;
      eff_right_ptr = b_pointer;
      eff_transa = (a->order == CUBLASLT_ORDER_ROW) ? (ta ^ UINT32_C(1)) : ta;
      eff_transb = (b->order == CUBLASLT_ORDER_ROW) ? (tb ^ UINT32_C(1)) : tb;
      eff_lda = (uint32_t)a->leading;
      eff_ldb = (uint32_t)b->leading;
      eff_ldd = (uint32_t)d->leading;
      eff_stride_left = (a->batch_count > 1) ? a->batch_stride : INT64_C(0);
      eff_stride_right = (b->batch_count > 1) ? b->batch_stride : INT64_C(0);
      eff_stride_out = (d->batch_count > 1) ? d->batch_stride : INT64_C(0);
    }
  }
  if (eff_m < UINT32_C(4) && eff_n < UINT32_C(4) && inner < UINT32_C(4) &&
      eff_m != UINT32_C(1) && eff_n != UINT32_C(1) &&
      (alpha_bits != UINT32_C(0x3f800000) || beta_bits != UINT32_C(0))) {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!mf_cublas_matrix_span(eff_transa == UINT32_C(0) ? eff_m : inner,
                             eff_transa == UINT32_C(0) ? inner : eff_m, eff_lda, &left_span) ||
      !mf_cublas_matrix_span(eff_transb == UINT32_C(0) ? inner : eff_n,
                             eff_transb == UINT32_C(0) ? eff_n : inner, eff_ldb, &right_span) ||
      !mf_cublas_matrix_span(eff_m, eff_n, eff_ldd, &output_span) ||
      (uint64_t)eff_m * (uint64_t)eff_n > UINT32_MAX) {
    if (mf_cublas_trace_enabled() != 0) {
      fprintf(stderr, "MF_CUBLAS_REJECT operation=lt-matmul-bias-f32 reason=layout-span\n");
    }
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  {
    const int is_lt_f16 = (a->type == CUDA_R_16F);
    const int is_lt_bf16 = (a->type == MF_CUDA_R_16BF);
    const size_t elem_bytes = (is_lt_f16 || is_lt_bf16) ? 2U : 4U;
    if (d->batch_count > 1 &&
        (uint32_t)operation->epilogue == (uint32_t)CUBLASLT_EPILOGUE_DEFAULT &&
        alpha_bits != UINT32_C(0) &&
        (eff_m >= UINT32_C(4) || eff_n >= UINT32_C(4) || inner >= UINT32_C(4)) &&
        eff_stride_left <= (int64_t)UINT32_MAX && eff_stride_right <= (int64_t)UINT32_MAX &&
        eff_stride_out <= (int64_t)UINT32_MAX &&
        (uint64_t)(uint32_t)d->batch_count * (uint64_t)eff_m * (uint64_t)eff_n <= UINT32_MAX) {
      if (beta_bits == UINT32_C(0)) {
        status = mf_cublas_strided_batched_launch_locked(
            current, a->type, eff_transa, eff_transb, eff_m, eff_n, inner, eff_lda, eff_ldb, eff_ldd,
            (uint32_t)eff_stride_left, (uint32_t)eff_stride_right, (uint32_t)eff_stride_out,
            (uint32_t)d->batch_count, alpha_bits, eff_left_ptr, eff_right_ptr, d_pointer, stream);
        goto done;
      }
      if (c_pointer == d_pointer && eff_ldd == eff_m &&
          eff_stride_out == (int64_t)((uint64_t)eff_m * (uint64_t)eff_n)) {
        status = mf_cublas_strided_batched_badd_locked(
            current, a->type, eff_transa, eff_transb, eff_m, eff_n, inner, eff_lda, eff_ldb, eff_ldd,
            (uint32_t)eff_stride_left, (uint32_t)eff_stride_right, (uint32_t)eff_stride_out,
            (uint32_t)d->batch_count, alpha_bits, beta_bits, eff_left_ptr, eff_right_ptr, d_pointer,
            stream);
        if (status == CUBLAS_STATUS_SUCCESS) {
          goto done;
        }
      }
    }
    if (is_lt_bf16) {
      status = mf_cublas_prepare_custom_locked(
          current, &current->lt_bias_bf16_module, &current->lt_bias_bf16_function,
          MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1, mf_cublas_lt_bias_bf16_ptx,
          sizeof(mf_cublas_lt_bias_bf16_ptx) - 1U, "metaflux_cublas_lt_matmul_bias_bf16");
    } else if (is_lt_f16) {
      status = mf_cublas_prepare_custom_locked(
          current, &current->lt_bias_f16_module, &current->lt_bias_f16_function,
          MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1, mf_cublas_lt_bias_f16_ptx,
          sizeof(mf_cublas_lt_bias_f16_ptx) - 1U, "metaflux_cublas_lt_matmul_bias_f16");
    } else {
      status = mf_cublas_prepare_lt_bias_locked(current);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      goto done;
    }
    values[0] = eff_m * eff_n;
    values[1] = eff_transa;
    values[2] = eff_transb;
    values[3] = eff_m;
    values[4] = eff_n;
    values[5] = inner;
    values[6] = eff_lda;
    values[7] = eff_ldb;
    values[8] = eff_ldd;
    values[9] = alpha_bits;
    values[10] = beta_bits;
    values[11] = (uint32_t)operation->epilogue;
    for (uint32_t index = UINT32_C(0); index < UINT32_C(4); ++index) {
      parameters[index] = &pointers[index];
    }
    for (uint32_t index = UINT32_C(0); index < UINT32_C(12); ++index) {
      parameters[index + UINT32_C(4)] = &values[index];
    }
    {
      float alpha_f = 0.0F;
      float beta_f = 0.0F;
      mf_gemm_descriptor_t lt_op_desc;
      (void)memcpy(&alpha_f, &alpha_bits, sizeof(alpha_f));
      (void)memcpy(&beta_f, &beta_bits, sizeof(beta_f));
      mf_cublas_populate_gemm_descriptor(&lt_op_desc, (uint64_t)eff_m, (uint64_t)eff_n,
                                         (uint64_t)inner, eff_left_ptr, eff_right_ptr, c_pointer,
                                         d_pointer, alpha_f, beta_f,
                                         is_lt_bf16 ? MF_OPERATOR_DTYPE_BF16
                                                    : (is_lt_f16 ? MF_OPERATOR_DTYPE_F16
                                                                 : MF_OPERATOR_DTYPE_F32));
      if (operation->bias != NULL) {
        lt_op_desc.epilogue_op_id = (uint64_t)MF_EPILOGUE_KIND_BIAS;
        lt_op_desc.epilogue_aux_address = (uint64_t)(uintptr_t)operation->bias;
      }
      (void)lt_op_desc;
    }
    grid_x = (eff_m + block_x - UINT32_C(1)) / block_x;
    grid_y = (eff_n + block_y - UINT32_C(1)) / block_y;
    for (int32_t bi = 0; bi < d->batch_count; ++bi) {
      const char* cur_left =
          (const char*)eff_left_ptr + (size_t)bi * (size_t)eff_stride_left * elem_bytes;
      const char* cur_right =
          (const char*)eff_right_ptr + (size_t)bi * (size_t)eff_stride_right * elem_bytes;
      char* cur_out = (char*)d_pointer + (size_t)bi * (size_t)eff_stride_out * elem_bytes;
      pointers[0] = (mf_cu_device_pointer)(uintptr_t)cur_out;
      pointers[1] = (mf_cu_device_pointer)(uintptr_t)cur_left;
      pointers[2] = (mf_cu_device_pointer)(uintptr_t)cur_right;
      pointers[3] = (mf_cu_device_pointer)(uintptr_t)(operation->bias != NULL ? operation->bias
                                                                              : (void*)cur_out);
      result = current->driver.launch_kernel(
          is_lt_bf16 ? current->lt_bias_bf16_function
                     : (is_lt_f16 ? current->lt_bias_f16_function : current->lt_bias_function),
          grid_x, grid_y, UINT32_C(1), block_x, block_y, UINT32_C(1), UINT32_C(0), stream,
          parameters, NULL);
      status = mf_cublas_map_driver_status(result);
      if (status != CUBLAS_STATUS_SUCCESS) {
        break;
      }
    }
    if (status == CUBLAS_STATUS_SUCCESS && mf_cublas_trace_enabled() != 0) {
      fprintf(stderr,
              "MF_CUBLAS_REQUEST operation=lt-matmul-bias-f32 "
              "transa=%u transb=%u m=%u n=%u k=%u lda=%u ldb=%u ldc=%u "
              "alpha-bits=%08x beta-bits=%08x epilogue=%u "
              "left-span=%u right-span=%u bias-span=%u output-span=%u\n",
              eff_transa, eff_transb, eff_m, eff_n, inner, eff_lda, eff_ldb, eff_ldd, alpha_bits,
              beta_bits, (uint32_t)operation->epilogue, left_span, right_span, eff_m, output_span);
    }
  }

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static cublasStatus_t mf_cublas_hgemm_submit_locked(
    struct cublasContext* current, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
    int k, uint32_t alpha_bits, const void* a, int lda, const void* b, int ldb, uint32_t beta_bits,
    void* c, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  uint32_t output_span = 0U;
  uint32_t left_span = 0U;
  uint32_t right_span = 0U;
  uint32_t values[11];
  mf_cu_device_pointer pointers[3];
  void* parameters[14];
  mf_cu_result result = 0;
  uint32_t transpose_left = 0U;
  uint32_t transpose_right = 0U;
  uint32_t element_count = 0U;
  unsigned int grid_x = 0U;
  unsigned int grid_y = 0U;
  const unsigned int block_x = 8U;
  const unsigned int block_y = 8U;

  transpose_left = transa == CUBLAS_OP_N ? UINT32_C(0) : UINT32_C(1);
  transpose_right = transb == CUBLAS_OP_N ? UINT32_C(0) : UINT32_C(1);
  if (!mf_cublas_matrix_span(transpose_left == 0U ? (uint32_t)m : (uint32_t)k,
                             transpose_left == 0U ? (uint32_t)k : (uint32_t)m, (uint32_t)lda,
                             &left_span) ||
      !mf_cublas_matrix_span(transpose_right == 0U ? (uint32_t)k : (uint32_t)n,
                             transpose_right == 0U ? (uint32_t)n : (uint32_t)k, (uint32_t)ldb,
                             &right_span) ||
      !mf_cublas_matrix_span((uint32_t)m, (uint32_t)n, (uint32_t)ldc, &output_span) ||
      (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n > UINT32_MAX) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  status = mf_cublas_prepare_hgemm_locked(current);
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cublasHgemm_v2: prepare failed with %d\n", (int)status);
    return status;
  }

  element_count = (uint32_t)m * (uint32_t)n;
  pointers[0] = (mf_cu_device_pointer)(uintptr_t)c;
  pointers[1] = (mf_cu_device_pointer)(uintptr_t)a;
  pointers[2] = (mf_cu_device_pointer)(uintptr_t)b;
  values[0] = element_count;
  values[1] = transpose_left;
  values[2] = transpose_right;
  values[3] = (uint32_t)m;
  values[4] = (uint32_t)n;
  values[5] = (uint32_t)k;
  values[6] = (uint32_t)lda;
  values[7] = (uint32_t)ldb;
  values[8] = (uint32_t)ldc;
  values[9] = alpha_bits;
  values[10] = beta_bits;
  parameters[0] = &pointers[0];
  parameters[1] = &pointers[1];
  parameters[2] = &pointers[2];
  parameters[3] = &values[0];
  parameters[4] = &values[1];
  parameters[5] = &values[2];
  parameters[6] = &values[3];
  parameters[7] = &values[4];
  parameters[8] = &values[5];
  parameters[9] = &values[6];
  parameters[10] = &values[7];
  parameters[11] = &values[8];
  parameters[12] = &values[9];
  parameters[13] = &values[10];

  grid_x = ((unsigned int)m + block_x - 1U) / block_x;
  grid_y = ((unsigned int)n + block_y - 1U) / block_y;
  result = current->driver.launch_kernel(current->hgemm_function, grid_x, grid_y, 1U, block_x,
                                         block_y, 1U, 0U, current->stream, parameters, NULL);
  status = mf_cublas_map_driver_status(result);
  if (mf_cublas_trace_enabled() != 0) {
    fprintf(stderr, "cublasHgemm_v2: launch result=%d status=%d\n", (int)result, (int)status);
  }
  return status;
}

static cublasStatus_t mf_cublas_hgemm_internal(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
    const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c,
    int ldc, int scalars_are_f32) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  uint32_t alpha_bits = UINT32_C(0);
  uint32_t beta_bits = UINT32_C(0);

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (!mf_cublas_operation_supported(transa) || !mf_cublas_operation_supported(transb) || m <= 0 ||
      n <= 0 || k <= 0 || alpha == NULL || beta == NULL || a == NULL || b == NULL || c == NULL) {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(current, alpha, scalars_are_f32 == 0 ? 1 : 0,
                                                 &alpha_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(current, beta, scalars_are_f32 == 0 ? 1 : 0,
                                                 &beta_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_hgemm_submit_locked(current, transa, transb, m, n, k, alpha_bits, a, lda, b,
                                         ldb, beta_bits, c, ldc);

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasHgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const void* alpha, const void* a, int lda,
                              const void* b, int ldb, const void* beta,
                              void* c, int ldc) {
  return mf_cublas_hgemm_internal(handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c,
                                  ldc, 0);
}

cublasStatus_t cublasHgemm(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int m, int n, int k,
                           const void* alpha, const void* a, int lda,
                           const void* b, int ldb, const void* beta,
                           void* c, int ldc) {
  return cublasHgemm_v2(handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
  if (lightHandle == NULL) return CUBLAS_STATUS_INVALID_VALUE;
  return cublasCreate_v2((cublasHandle_t*)lightHandle);
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
  return cublasDestroy_v2((cublasHandle_t)lightHandle);
}

static cublasStatus_t mf_cublas_bf16_gemm_submit_locked(
    struct cublasContext* current, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
    int k, uint32_t alpha_bits, const void* a, int lda, const void* b, int ldb, uint32_t beta_bits,
    void* c, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  uint32_t output_span = 0U, left_span = 0U, right_span = 0U;
  uint32_t values[11];
  mf_cu_device_pointer pointers[3];
  void* parameters[14];
  mf_cu_result result = 0;
  uint32_t transpose_left = 0U, transpose_right = 0U, element_count = 0U;
  const unsigned int block_x = 8U, block_y = 8U;
  transpose_left = transa == CUBLAS_OP_N ? UINT32_C(0) : UINT32_C(1);
  transpose_right = transb == CUBLAS_OP_N ? UINT32_C(0) : UINT32_C(1);
  if (!mf_cublas_matrix_span(transpose_left == 0U ? (uint32_t)m : (uint32_t)k,
                             transpose_left == 0U ? (uint32_t)k : (uint32_t)m, (uint32_t)lda,
                             &left_span) ||
      !mf_cublas_matrix_span(transpose_right == 0U ? (uint32_t)k : (uint32_t)n,
                             transpose_right == 0U ? (uint32_t)n : (uint32_t)k, (uint32_t)ldb,
                             &right_span) ||
      !mf_cublas_matrix_span((uint32_t)m, (uint32_t)n, (uint32_t)ldc, &output_span) ||
      (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n > UINT32_MAX) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  status = mf_cublas_prepare_custom_locked(
      current, &current->bf16_gemm_module, &current->bf16_gemm_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1, mf_cublas_bf16_gemm_ptx,
      sizeof(mf_cublas_bf16_gemm_ptx) - 1U, "metaflux_cublas_hgemm_bf16");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  element_count = (uint32_t)m * (uint32_t)n;
  pointers[0] = (mf_cu_device_pointer)(uintptr_t)c;
  pointers[1] = (mf_cu_device_pointer)(uintptr_t)a;
  pointers[2] = (mf_cu_device_pointer)(uintptr_t)b;
  values[0] = element_count;
  values[1] = transpose_left;
  values[2] = transpose_right;
  values[3] = (uint32_t)m;
  values[4] = (uint32_t)n;
  values[5] = (uint32_t)k;
  values[6] = (uint32_t)lda;
  values[7] = (uint32_t)ldb;
  values[8] = (uint32_t)ldc;
  values[9] = alpha_bits;
  values[10] = beta_bits;
  for (uint32_t i = 0U; i < 3U; ++i) {
    parameters[i] = &pointers[i];
  }
  for (uint32_t i = 0U; i < 11U; ++i) {
    parameters[3U + i] = &values[i];
  }
  result = current->driver.launch_kernel(
      current->bf16_gemm_function, ((unsigned int)m + block_x - 1U) / block_x,
      ((unsigned int)n + block_y - 1U) / block_y, 1U, block_x, block_y, 1U, 0U, current->stream,
      parameters, NULL);
  return mf_cublas_map_driver_status(result);
}

static cublasStatus_t mf_cublas_bf16_gemm(cublasHandle_t handle, cublasOperation_t transa,
                                          cublasOperation_t transb, int m, int n, int k,
                                          const void* alpha, const void* a, int lda,
                                          const void* b, int ldb, const void* beta,
                                          void* c, int ldc) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  uint32_t alpha_bits = UINT32_C(0);
  uint32_t beta_bits = UINT32_C(0);
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (!mf_cublas_operation_supported(transa) || !mf_cublas_operation_supported(transb) ||
      m <= 0 || n <= 0 || k <= 0 || alpha == NULL || beta == NULL ||
      a == NULL || b == NULL || c == NULL) {
    status = CUBLAS_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(current, alpha, 0, &alpha_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(current, beta, 0, &beta_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_bf16_gemm_submit_locked(current, transa, transb, m, n, k, alpha_bits, a, lda,
                                             b, ldb, beta_bits, c, ldc);
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

cublasStatus_t cublasGemmEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType_t a_type,
    int lda, const void* b, cudaDataType_t b_type, int ldb, const void* beta,
    void* c, cudaDataType_t c_type, int ldc, cublasComputeType_t compute_type,
    cublasLtMatmulAlgo_t algo) {
  (void)compute_type;
  (void)algo;
  (void)b_type;
  (void)c_type;
  if (mf_cublas_trace_enabled() != 0) {
    fprintf(stderr, "MF_GEMMEX transa=%d transb=%d m=%d n=%d k=%d a_type=%d c_type=%d lda=%d ldb=%d ldc=%d\n",
            (int)transa, (int)transb, m, n, k, (int)a_type, (int)c_type, lda, ldb, ldc);
  }
  if (a_type == MF_CUDA_R_16BF) {
    return mf_cublas_bf16_gemm(handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }
  if (a_type == CUDA_R_16F) {
    return mf_cublas_hgemm_internal(handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta,
                                    c, ldc, compute_type != CUBLAS_COMPUTE_16F ? 1 : 0);
  }
  return cublasSgemm_v2(handle, transa, transb, m, n, k, (const float*)alpha, (const float*)a, lda,
                        (const float*)b, ldb, (const float*)beta, (float*)c, ldc);
}

cublasStatus_t cublasSgemmEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float* alpha, const void* a, cudaDataType_t a_type,
    int lda, const void* b, cudaDataType_t b_type, int ldb, const float* beta,
    void* c, cudaDataType_t c_type, int ldc) {
  cublasLtMatmulAlgo_t algo;
  (void)memset(&algo, 0, sizeof(algo));
  return cublasGemmEx(handle, transa, transb, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, beta,
                      c, c_type, ldc, CUBLAS_COMPUTE_32F, algo);
}

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType_t a_type,
    int lda, long long int strideA, const void* b, cudaDataType_t b_type, int ldb,
    long long int strideB, const void* beta, void* c, cudaDataType_t c_type,
    int ldc, long long int strideC, int batchCount,
    cublasComputeType_t compute_type, cublasLtMatmulAlgo_t algo) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  uint32_t alpha_bits = UINT32_C(0);
  uint32_t beta_bits = UINT32_C(0);
  float alpha_f = 0.0F;
  float beta_f = 0.0F;
  int is_f16_scalar = 0;
  (void)algo;
  if (batchCount < 0) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (batchCount == 0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if ((a_type != CUDA_R_32F && a_type != CUDA_R_16F && a_type != MF_CUDA_R_16BF) ||
      a_type != b_type || a_type != c_type || !mf_cublas_operation_supported(transa) ||
      !mf_cublas_operation_supported(transb) || m <= 0 || n <= 0 || k <= 0 ||
      alpha == NULL || beta == NULL || a == NULL || b == NULL || c == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  is_f16_scalar = (a_type == CUDA_R_16F && compute_type == CUBLAS_COMPUTE_16F) ? 1 : 0;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(current, alpha, is_f16_scalar, &alpha_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_read_scalar_f32_bits_locked(current, beta, is_f16_scalar, &beta_bits);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  (void)memcpy(&alpha_f, &alpha_bits, sizeof(alpha_f));
  (void)memcpy(&beta_f, &beta_bits, sizeof(beta_f));
  if (batchCount > 1 && alpha_bits != UINT32_C(0) &&
      (m >= 4 || n >= 4 || k >= 4) && strideA >= 0 && strideB >= 0 && strideC >= 0 &&
      strideA <= (long long int)UINT32_MAX && strideB <= (long long int)UINT32_MAX &&
      strideC <= (long long int)UINT32_MAX &&
      (uint64_t)(uint32_t)batchCount * (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n <=
          UINT32_MAX) {
    if (beta_bits == UINT32_C(0)) {
      status = mf_cublas_strided_batched_launch_locked(
          current, a_type, transa == CUBLAS_OP_T ? UINT32_C(1) : UINT32_C(0),
          transb == CUBLAS_OP_T ? UINT32_C(1) : UINT32_C(0), (uint32_t)m, (uint32_t)n, (uint32_t)k,
          (uint32_t)lda, (uint32_t)ldb, (uint32_t)ldc, (uint32_t)strideA, (uint32_t)strideB,
          (uint32_t)strideC, (uint32_t)batchCount, alpha_bits, a, b, c, current->stream);
      if (status == CUBLAS_STATUS_SUCCESS) {
        goto done;
      }
    } else if (ldc == m &&
               strideC == (long long int)((uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n)) {
      status = mf_cublas_strided_batched_badd_locked(
          current, a_type, transa == CUBLAS_OP_T ? UINT32_C(1) : UINT32_C(0),
          transb == CUBLAS_OP_T ? UINT32_C(1) : UINT32_C(0), (uint32_t)m, (uint32_t)n, (uint32_t)k,
          (uint32_t)lda, (uint32_t)ldb, (uint32_t)ldc, (uint32_t)strideA, (uint32_t)strideB,
          (uint32_t)strideC, (uint32_t)batchCount, alpha_bits, beta_bits, a, b, c,
          current->stream);
      if (status == CUBLAS_STATUS_SUCCESS) {
        goto done;
      }
    }
  }
  {
    const size_t elem_size = (a_type == CUDA_R_16F || a_type == MF_CUDA_R_16BF) ? 2U : 4U;
    status = CUBLAS_STATUS_SUCCESS;
    for (int i = 0; i < batchCount; ++i) {
      const void* cur_a = (const char*)a + (ptrdiff_t)i * (ptrdiff_t)strideA * (ptrdiff_t)elem_size;
      const void* cur_b = (const char*)b + (ptrdiff_t)i * (ptrdiff_t)strideB * (ptrdiff_t)elem_size;
      void* cur_c = (char*)c + (ptrdiff_t)i * (ptrdiff_t)strideC * (ptrdiff_t)elem_size;
      if (a_type == MF_CUDA_R_16BF) {
        status = mf_cublas_bf16_gemm_submit_locked(current, transa, transb, m, n, k, alpha_bits,
                                                   cur_a, lda, cur_b, ldb, beta_bits, cur_c, ldc);
      } else if (a_type == CUDA_R_16F) {
        status = mf_cublas_hgemm_submit_locked(current, transa, transb, m, n, k, alpha_bits, cur_a,
                                               lda, cur_b, ldb, beta_bits, cur_c, ldc);
      } else {
        status = mf_cublas_sgemm_submit_locked(current, transa, transb, m, n, k, &alpha_f,
                                               (const float*)cur_a, lda, (const float*)cur_b, ldb,
                                               &beta_f, (float*)cur_c, ldc);
      }
      if (status != CUBLAS_STATUS_SUCCESS) {
        break;
      }
    }
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans,
                                                int m, int n, const float* alpha, const float* a,
                                                int lda, const float* x, int incx,
                                                const float* beta, float* y, int incy) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  float beta_val = 0.0F;
  int rows_y = 0;
  int cols_x = 0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (!mf_cublas_operation_supported(trans) || m < 0 || n < 0 || lda < (m > 0 ? m : 1) ||
      incx <= 0 || incy <= 0 || alpha == NULL || beta == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, beta, &beta_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if (m == 0 || n == 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (a == NULL || x == NULL || y == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  rows_y = (trans == CUBLAS_OP_N) ? m : n;
  cols_x = (trans == CUBLAS_OP_N) ? n : m;
  if (incx == 1 && incy == 1) {
    status = mf_cublas_sgemm_submit_locked(current, trans, CUBLAS_OP_N, rows_y, 1, cols_x,
                                           &alpha_val, a, lda, x, cols_x, &beta_val, y, rows_y);
  } else {
    status = mf_cublas_sgemm_submit_locked(
        current, CUBLAS_OP_N, (trans == CUBLAS_OP_N) ? CUBLAS_OP_T : CUBLAS_OP_N, 1, rows_y, cols_x,
        &alpha_val, x, incx, a, lda, &beta_val, y, incy);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double* alpha, const double* a, int lda, const double* b, int ldb, const double* beta, double* c, int ldc) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb, const void* beta, void* c, int ldc) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const double* alpha, const double* a, int lda, const double* x, int incx, const double* beta, double* y, int incy) { (void)handle; (void)trans; (void)m; (void)n; (void)alpha; (void)a; (void)lda; (void)x; (void)incx; (void)beta; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const void* alpha, const void* a, int lda, const void* x, int incx, const void* beta, void* y, int incy) { (void)handle; (void)trans; (void)m; (void)n; (void)alpha; (void)a; (void)lda; (void)x; (void)incx; (void)beta; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const void* alpha, const void* a, int lda, const void* x, int incx, const void* beta, void* y, int incy) { (void)handle; (void)trans; (void)m; (void)n; (void)alpha; (void)a; (void)lda; (void)x; (void)incx; (void)beta; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
static cublasStatus_t mf_cublas_ensure_dot_scratch_locked(struct cublasContext* current) {
  if (current->dot_scratch != (mf_cu_device_pointer)0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (current->driver.mem_alloc == NULL) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  return mf_cublas_map_driver_status(current->driver.mem_alloc(&current->dot_scratch, (size_t)16));
}

static cublasStatus_t mf_cublas_dot_copy_back_locked(struct cublasContext* current, void* host_dst,
                                                     size_t bytes) {
  mf_cu_result res = 0;
  if (current->stream != NULL && current->driver.memcpy_dtoh_async != NULL &&
      current->driver.stream_synchronize != NULL) {
    res = current->driver.memcpy_dtoh_async(host_dst, current->dot_scratch, bytes, current->stream);
    if (res == 0) {
      res = current->driver.stream_synchronize(current->stream);
    }
    return mf_cublas_map_driver_status(res);
  }
  if (current->driver.memcpy_dtoh != NULL) {
    if (current->stream != NULL && current->driver.stream_synchronize != NULL) {
      res = current->driver.stream_synchronize(current->stream);
      if (res != 0) {
        return mf_cublas_map_driver_status(res);
      }
    }
    res = current->driver.memcpy_dtoh(host_dst, current->dot_scratch, bytes);
    return mf_cublas_map_driver_status(res);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

static cublasStatus_t mf_cublas_dot_zero_device_locked(struct cublasContext* current, void* dev_dst,
                                                       size_t bytes) {
  const uint32_t zero_word = UINT32_C(0);
  mf_cu_result res = 0;
  if (current->stream != NULL && current->driver.memcpy_htod_async != NULL) {
    res = current->driver.memcpy_htod_async((mf_cu_device_pointer)(uintptr_t)dev_dst, &zero_word,
                                            bytes, current->stream);
    return mf_cublas_map_driver_status(res);
  }
  if (current->driver.memcpy_htod != NULL) {
    res = current->driver.memcpy_htod((mf_cu_device_pointer)(uintptr_t)dev_dst, &zero_word, bytes);
    return mf_cublas_map_driver_status(res);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

static cublasStatus_t mf_cublas_dot_16b_locked(struct cublasContext* current, int is_bf16,
                                               int result_is_f32, int n, const void* x, int incx,
                                               const void* y, int incy, void* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  uint32_t left_span = 0U;
  uint32_t right_span = 0U;
  uint32_t values[11];
  mf_cu_device_pointer pointers[3];
  void* parameters[14];
  mf_cu_device_pointer dst_ptr = (mf_cu_device_pointer)0;
  mf_cu_result launch_res = 0;
  mf_cu_function fn = NULL;

  if (result == NULL || incx <= 0 || incy <= 0) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (n <= 0) {
    if (result_is_f32 != 0) {
      if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        const float zero32 = 0.0F;
        (void)memcpy(result, &zero32, sizeof(zero32));
        return CUBLAS_STATUS_SUCCESS;
      }
      return mf_cublas_dot_zero_device_locked(current, result, sizeof(float));
    }
    if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      const uint16_t zero16 = UINT16_C(0);
      (void)memcpy(result, &zero16, sizeof(zero16));
      return CUBLAS_STATUS_SUCCESS;
    }
    return mf_cublas_dot_zero_device_locked(current, result, sizeof(uint16_t));
  }
  if (x == NULL || y == NULL ||
      !mf_cublas_matrix_span(UINT32_C(1), (uint32_t)n, (uint32_t)incx, &left_span) ||
      !mf_cublas_matrix_span(UINT32_C(1), (uint32_t)n, (uint32_t)incy, &right_span)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST || result_is_f32 != 0) {
    status = mf_cublas_ensure_dot_scratch_locked(current);
    if (status != CUBLAS_STATUS_SUCCESS) {
      return status;
    }
    dst_ptr = current->dot_scratch;
  } else {
    dst_ptr = (mf_cu_device_pointer)(uintptr_t)result;
  }
  if (is_bf16 != 0) {
    status = mf_cublas_prepare_custom_locked(
        current, &current->bf16_gemm_module, &current->bf16_gemm_function,
        MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1, mf_cublas_bf16_gemm_ptx,
        sizeof(mf_cublas_bf16_gemm_ptx) - 1U, "metaflux_cublas_hgemm_bf16");
    fn = current->bf16_gemm_function;
  } else {
    status = mf_cublas_prepare_hgemm_locked(current);
    fn = current->hgemm_function;
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  pointers[0] = dst_ptr;
  pointers[1] = (mf_cu_device_pointer)(uintptr_t)x;
  pointers[2] = (mf_cu_device_pointer)(uintptr_t)y;
  values[0] = UINT32_C(1);
  values[1] = UINT32_C(0); /* ta = N -> lda = incx */
  values[2] = UINT32_C(1); /* tb = T -> ldb = incy */
  values[3] = UINT32_C(1);
  values[4] = UINT32_C(1);
  values[5] = (uint32_t)n;
  values[6] = (uint32_t)incx;
  values[7] = (uint32_t)incy;
  values[8] = UINT32_C(1);
  values[9] = UINT32_C(0x3f800000); /* alpha = 1.0f */
  values[10] = UINT32_C(0);         /* beta = 0.0f */
  for (uint32_t i = 0U; i < 3U; ++i) {
    parameters[i] = &pointers[i];
  }
  for (uint32_t i = 0U; i < 11U; ++i) {
    parameters[3U + i] = &values[i];
  }
  launch_res = current->driver.launch_kernel(fn, 1U, 1U, 1U, 8U, 8U, 1U, 0U, current->stream,
                                             parameters, NULL);
  status = mf_cublas_map_driver_status(launch_res);
  if (status == CUBLAS_STATUS_SUCCESS && result_is_f32 != 0) {
    uint16_t raw16 = UINT16_C(0);
    status = mf_cublas_dot_copy_back_locked(current, &raw16, sizeof(raw16));
    if (status == CUBLAS_STATUS_SUCCESS) {
      const uint32_t f32_bits =
          (is_bf16 != 0) ? (((uint32_t)raw16) << 16U) : mf_cublas_f16_bits_to_f32_bits(raw16);
      if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        (void)memcpy(result, &f32_bits, sizeof(f32_bits));
      } else if (current->stream != NULL && current->driver.memcpy_htod_async != NULL) {
        status = mf_cublas_map_driver_status(current->driver.memcpy_htod_async(
            (mf_cu_device_pointer)(uintptr_t)result, &f32_bits, sizeof(f32_bits), current->stream));
      } else if (current->driver.memcpy_htod != NULL) {
        status = mf_cublas_map_driver_status(current->driver.memcpy_htod(
            (mf_cu_device_pointer)(uintptr_t)result, &f32_bits, sizeof(f32_bits)));
      } else {
        status = CUBLAS_STATUS_NOT_SUPPORTED;
      }
    }
  } else if (status == CUBLAS_STATUS_SUCCESS &&
             current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
    status = mf_cublas_dot_copy_back_locked(current, result, sizeof(uint16_t));
  }
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSdot_v2(cublasHandle_t handle, int n, const float* x,
                                               int incx, const float* y, int incy, float* result) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  const float alpha = 1.0F;
  const float beta = 0.0F;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (result == NULL || incx <= 0 || incy <= 0) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0) {
    if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      *result = 0.0F;
      status = CUBLAS_STATUS_SUCCESS;
    } else {
      status = mf_cublas_dot_zero_device_locked(current, result, sizeof(float));
    }
    goto done;
  }
  if (x == NULL || y == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
    status = mf_cublas_ensure_dot_scratch_locked(current);
    if (status != CUBLAS_STATUS_SUCCESS) {
      goto done;
    }
    status = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_T, 1, 1, n, &alpha, x,
                                           incx, y, incy, &beta,
                                           (float*)(uintptr_t)current->dot_scratch, 1);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_dot_copy_back_locked(current, result, sizeof(float));
    }
  } else {
    status = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_T, 1, 1, n, &alpha, x,
                                           incx, y, incy, &beta, result, 1);
  }

done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDdot_v2(cublasHandle_t handle, int n, const double* x, int incx, const double* y, int incy, double* result) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCdotu_v2(cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCdotc_v2(cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZdotu_v2(cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZdotc_v2(cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDotEx(cublasHandle_t handle, int n, const void* x,
                                             cudaDataType_t xType, int incx, const void* y,
                                             cudaDataType_t yType, int incy, void* result,
                                             cudaDataType_t resultType,
                                             cudaDataType_t executionType) {
  if (xType == CUDA_R_32F && yType == CUDA_R_32F && resultType == CUDA_R_32F &&
      executionType == CUDA_R_32F) {
    return cublasSdot_v2(handle, n, (const float*)x, incx, (const float*)y, incy, (float*)result);
  }
  if ((xType == CUDA_R_16F || xType == MF_CUDA_R_16BF) && yType == xType &&
      (resultType == xType || resultType == CUDA_R_32F) &&
      (executionType == CUDA_R_32F || (resultType == xType && executionType == xType))) {
    struct cublasContext* current = NULL;
    cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
    (void)pthread_mutex_lock(&mf_cublas_mutex);
    current = mf_cublas_find_locked(handle);
    if (current != NULL) {
      status = mf_cublas_dot_16b_locked(current, xType == MF_CUDA_R_16BF ? 1 : 0,
                                        resultType == CUDA_R_32F ? 1 : 0, n, x, incx, y, incy,
                                        result);
    }
    (void)pthread_mutex_unlock(&mf_cublas_mutex);
    return status;
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
cublasStatus_t mf_cublas_trsm_submit_locked(struct cublasContext* current, int side,
                                            int uplo, int trans, int diag, int m, int n,
                                            uint32_t alpha_bits, const float* a, int lda,
                                            float* b, int ldb) {
  const uint32_t k_a = (side == 0) ? (uint32_t)m : (uint32_t)n;
  uint32_t a_span = UINT32_C(0);
  uint32_t b_span = UINT32_C(0);
  mf_cu_device_pointer ptrs[2];
  uint32_t vals[6];
  void* params[8];
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  unsigned int count = 0U;
  unsigned int grid_x = 0U;

  if (!mf_cublas_matrix_span(k_a, k_a, (uint32_t)lda, &a_span) ||
      !mf_cublas_matrix_span((uint32_t)m, (uint32_t)n, (uint32_t)ldb, &b_span)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  status = mf_cublas_prepare_custom_locked(
      current, &current->trsm_f32_module, &current->trsm_f32_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_trsm_f32_ptx,
      sizeof(mf_cublas_trsm_f32_ptx) - 1U, "metaflux_cublas_trsm_f32");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  ptrs[0] = (mf_cu_device_pointer)(uintptr_t)b;
  ptrs[1] = (mf_cu_device_pointer)(uintptr_t)a;
  vals[0] = (uint32_t)side | ((uint32_t)uplo << 1U) |
            ((trans != 0 ? UINT32_C(1) : UINT32_C(0)) << 2U) | ((uint32_t)diag << 3U);
  vals[1] = (uint32_t)m;
  vals[2] = (uint32_t)n;
  vals[3] = (uint32_t)lda;
  vals[4] = (uint32_t)ldb;
  vals[5] = alpha_bits;
  params[0] = &ptrs[0];
  params[1] = &ptrs[1];
  for (uint32_t i = UINT32_C(0); i < UINT32_C(6); ++i) {
    params[UINT32_C(2) + i] = &vals[i];
  }
  count = (side == 0) ? (unsigned int)n : (unsigned int)m;
  grid_x = (count + 127U) / 128U;
  return mf_cublas_map_driver_status(current->driver.launch_kernel(
      current->trsm_f32_function, grid_x, 1U, 1U, 128U, 1U, 1U, 0U, current->stream, params, NULL));
}

void mf_cublas_strsv_host(int uplo, int trans, int unit_diag, int n, int nrhs, const float* a,
                          int lda, float* b, int ldb) {
  const size_t ulda = (size_t)(uint32_t)lda;
  const size_t uldb = (size_t)(uint32_t)ldb;
  if (trans == 0) {
    if (uplo == 0) {
      int c = 0;
      for (; c + 3 < nrhs; c += 4) {
        float* b0 = b + (size_t)(uint32_t)c * uldb;
        float* b1 = b0 + uldb;
        float* b2 = b1 + uldb;
        float* b3 = b2 + uldb;
        for (int j = 0; j < n; ++j) {
          const float* col_j = a + (size_t)(uint32_t)j * ulda;
          float x0 = b0[j];
          float x1 = b1[j];
          float x2 = b2[j];
          float x3 = b3[j];
          if (unit_diag == 0) {
            const float inv = 1.0F / col_j[j];
            x0 *= inv;
            x1 *= inv;
            x2 *= inv;
            x3 *= inv;
            b0[j] = x0;
            b1[j] = x1;
            b2[j] = x2;
            b3[j] = x3;
          }
          for (int i = j + 1; i < n; ++i) {
            const float aij = col_j[i];
            b0[i] -= aij * x0;
            b1[i] -= aij * x1;
            b2[i] -= aij * x2;
            b3[i] -= aij * x3;
          }
        }
      }
      for (; c < nrhs; ++c) {
        float* bc = b + (size_t)(uint32_t)c * uldb;
        for (int j = 0; j < n; ++j) {
          const float* col_j = a + (size_t)(uint32_t)j * ulda;
          float xj = bc[j];
          if (unit_diag == 0) {
            xj /= col_j[j];
            bc[j] = xj;
          }
          if (xj != 0.0F) {
            for (int i = j + 1; i < n; ++i) {
              bc[i] -= col_j[i] * xj;
            }
          }
        }
      }
    } else {
      int c = 0;
      for (; c + 3 < nrhs; c += 4) {
        float* b0 = b + (size_t)(uint32_t)c * uldb;
        float* b1 = b0 + uldb;
        float* b2 = b1 + uldb;
        float* b3 = b2 + uldb;
        for (int j = n - 1; j >= 0; --j) {
          const float* col_j = a + (size_t)(uint32_t)j * ulda;
          float x0 = b0[j];
          float x1 = b1[j];
          float x2 = b2[j];
          float x3 = b3[j];
          if (unit_diag == 0) {
            const float inv = 1.0F / col_j[j];
            x0 *= inv;
            x1 *= inv;
            x2 *= inv;
            x3 *= inv;
            b0[j] = x0;
            b1[j] = x1;
            b2[j] = x2;
            b3[j] = x3;
          }
          for (int i = 0; i < j; ++i) {
            const float aij = col_j[i];
            b0[i] -= aij * x0;
            b1[i] -= aij * x1;
            b2[i] -= aij * x2;
            b3[i] -= aij * x3;
          }
        }
      }
      for (; c < nrhs; ++c) {
        float* bc = b + (size_t)(uint32_t)c * uldb;
        for (int j = n - 1; j >= 0; --j) {
          const float* col_j = a + (size_t)(uint32_t)j * ulda;
          float xj = bc[j];
          if (unit_diag == 0) {
            xj /= col_j[j];
            bc[j] = xj;
          }
          if (xj != 0.0F) {
            for (int i = 0; i < j; ++i) {
              bc[i] -= col_j[i] * xj;
            }
          }
        }
      }
    }
  } else if (uplo == 0) {
    int c = 0;
    for (; c + 3 < nrhs; c += 4) {
      float* b0 = b + (size_t)(uint32_t)c * uldb;
      float* b1 = b0 + uldb;
      float* b2 = b1 + uldb;
      float* b3 = b2 + uldb;
      for (int j = n - 1; j >= 0; --j) {
        const float* col_j = a + (size_t)(uint32_t)j * ulda;
        float s0 = b0[j];
        float s1 = b1[j];
        float s2 = b2[j];
        float s3 = b3[j];
        for (int i = j + 1; i < n; ++i) {
          const float aij = col_j[i];
          s0 -= aij * b0[i];
          s1 -= aij * b1[i];
          s2 -= aij * b2[i];
          s3 -= aij * b3[i];
        }
        if (unit_diag == 0) {
          const float inv = 1.0F / col_j[j];
          s0 *= inv;
          s1 *= inv;
          s2 *= inv;
          s3 *= inv;
        }
        b0[j] = s0;
        b1[j] = s1;
        b2[j] = s2;
        b3[j] = s3;
      }
    }
    for (; c < nrhs; ++c) {
      float* bc = b + (size_t)(uint32_t)c * uldb;
      for (int j = n - 1; j >= 0; --j) {
        const float* col_j = a + (size_t)(uint32_t)j * ulda;
        float s = bc[j];
        for (int i = j + 1; i < n; ++i) {
          s -= col_j[i] * bc[i];
        }
        bc[j] = (unit_diag != 0) ? s : (s / col_j[j]);
      }
    }
  } else {
    int c = 0;
    for (; c + 3 < nrhs; c += 4) {
      float* b0 = b + (size_t)(uint32_t)c * uldb;
      float* b1 = b0 + uldb;
      float* b2 = b1 + uldb;
      float* b3 = b2 + uldb;
      for (int j = 0; j < n; ++j) {
        const float* col_j = a + (size_t)(uint32_t)j * ulda;
        float s0 = b0[j];
        float s1 = b1[j];
        float s2 = b2[j];
        float s3 = b3[j];
        for (int i = 0; i < j; ++i) {
          const float aij = col_j[i];
          s0 -= aij * b0[i];
          s1 -= aij * b1[i];
          s2 -= aij * b2[i];
          s3 -= aij * b3[i];
        }
        if (unit_diag == 0) {
          const float inv = 1.0F / col_j[j];
          s0 *= inv;
          s1 *= inv;
          s2 *= inv;
          s3 *= inv;
        }
        b0[j] = s0;
        b1[j] = s1;
        b2[j] = s2;
        b3[j] = s3;
      }
    }
    for (; c < nrhs; ++c) {
      float* bc = b + (size_t)(uint32_t)c * uldb;
      for (int j = 0; j < n; ++j) {
        const float* col_j = a + (size_t)(uint32_t)j * ulda;
        float s = bc[j];
        for (int i = 0; i < j; ++i) {
          s -= col_j[i] * bc[i];
        }
        bc[j] = (unit_diag != 0) ? s : (s / col_j[j]);
      }
    }
  }
}

cublasStatus_t mf_cublas_trsm_blocked_locked(struct cublasContext* current, int side, int uplo,
                                             int trans, int diag, int m, int n, float alpha_val,
                                             uint32_t alpha_bits, const float* a, int lda, float* b,
                                             int ldb) {
  const int k_a = (side == 0) ? m : n;
  const int nb = 64;
  const int is_trans = (trans != 0) ? 1 : 0;
  const uint32_t ua_ld = (uint32_t)lda;
  const uint32_t ub_ld = (uint32_t)ldb;
  const float neg_one = -1.0F;
  const float one = 1.0F;
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;

  if (k_a < 128 || alpha_val == 0.0F || m == 0 || n == 0) {
    return mf_cublas_trsm_submit_locked(current, side, uplo, trans, diag, m, n, alpha_bits, a, lda,
                                        b, ldb);
  }
  /* Host fast path for contiguous LEFT small-NRHS solves (128 <= m <= 512, n <= 64):
     avoids 8-16 GPU TRSM+SGEMM launches for solve_ex / lstsq / triangular_solve. */
  if (side == 0 && m >= 128 && m <= 512 && n >= 1 && n <= 64 && lda == m && ldb == m && a != b &&
      (uint64_t)(uint32_t)m <= SIZE_MAX / ((uint64_t)(uint32_t)m * sizeof(float)) &&
      (uint64_t)(uint32_t)m <= SIZE_MAX / ((uint64_t)(uint32_t)n * sizeof(float))) {
    const size_t a_bytes = (size_t)(uint32_t)m * (size_t)(uint32_t)m * sizeof(float);
    const size_t b_bytes = (size_t)(uint32_t)m * (size_t)(uint32_t)n * sizeof(float);
    float* h_a = (float*)malloc(a_bytes);
    float* h_b = (float*)malloc(b_bytes);
    st = (h_a != NULL && h_b != NULL) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
    if (st == CUBLAS_STATUS_SUCCESS) {
      st = mf_cublas_copy_dtoh_locked(current, h_a, (mf_cu_device_pointer)(uintptr_t)a, a_bytes);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
      st = mf_cublas_copy_dtoh_locked(current, h_b, (mf_cu_device_pointer)(uintptr_t)b, b_bytes);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
      if (alpha_val != 1.0F) {
        const size_t total = (size_t)(uint32_t)m * (size_t)(uint32_t)n;
        for (size_t i = 0U; i < total; ++i) {
          h_b[i] *= alpha_val;
        }
      }
      mf_cublas_strsv_host(uplo, is_trans, diag, m, n, h_a, m, h_b, m);
      st = mf_cublas_copy_htod_locked(current, (mf_cu_device_pointer)(uintptr_t)b, h_b, b_bytes);
    }
    free(h_b);
    free(h_a);
    return st;
  }
  if (side == 0 && is_trans == 0 && uplo == 0) {
    /* LEFT LOWER N: L * X = alpha * B (forward). */
    for (int k = 0; st == CUBLAS_STATUS_SUCCESS && k < m; k += nb) {
      const int jb = (m - k < nb) ? (m - k) : nb;
      const int rem = m - k - jb;
      const uint32_t pa = (k == 0) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == 0) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k;
      st = mf_cublas_trsm_submit_locked(current, 0, 0, CUBLAS_OP_N, diag, jb, n, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && rem > 0) {
        st = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_N, rem, n, jb, &neg_one,
                                           a_kk + (uint32_t)jb, lda, b_k, ldb, &pb,
                                           b_k + (uint32_t)jb, ldb);
      }
    }
  } else if (side == 0 && is_trans == 0) {
    /* LEFT UPPER N: U * X = alpha * B (backward). */
    const int k_last = ((m - 1) / nb) * nb;
    for (int k = k_last; st == CUBLAS_STATUS_SUCCESS && k >= 0; k -= nb) {
      const int jb = (m - k < nb) ? (m - k) : nb;
      const uint32_t pa = (k == k_last) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == k_last) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k;
      st = mf_cublas_trsm_submit_locked(current, 0, 1, CUBLAS_OP_N, diag, jb, n, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && k > 0) {
        st = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_N, k, n, jb, &neg_one,
                                           a + (size_t)(uint32_t)k * (size_t)ua_ld, lda, b_k, ldb,
                                           &pb, b, ldb);
      }
    }
  } else if (side == 0 && uplo == 1) {
    /* LEFT UPPER T: U^T * X = alpha * B (forward). */
    for (int k = 0; st == CUBLAS_STATUS_SUCCESS && k < m; k += nb) {
      const int jb = (m - k < nb) ? (m - k) : nb;
      const int rem = m - k - jb;
      const uint32_t pa = (k == 0) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == 0) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k;
      st = mf_cublas_trsm_submit_locked(current, 0, 1, CUBLAS_OP_T, diag, jb, n, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && rem > 0) {
        st = mf_cublas_sgemm_submit_locked(
            current, CUBLAS_OP_T, CUBLAS_OP_N, rem, n, jb, &neg_one,
            a_kk + (size_t)(uint32_t)jb * (size_t)ua_ld, lda, b_k, ldb, &pb, b_k + (uint32_t)jb,
            ldb);
      }
    }
  } else if (side == 0) {
    /* LEFT LOWER T: L^T * X = alpha * B (backward). */
    const int k_last = ((m - 1) / nb) * nb;
    for (int k = k_last; st == CUBLAS_STATUS_SUCCESS && k >= 0; k -= nb) {
      const int jb = (m - k < nb) ? (m - k) : nb;
      const uint32_t pa = (k == k_last) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == k_last) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k;
      st = mf_cublas_trsm_submit_locked(current, 0, 0, CUBLAS_OP_T, diag, jb, n, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && k > 0) {
        st = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_T, CUBLAS_OP_N, k, n, jb, &neg_one,
                                           a + (size_t)(uint32_t)k, lda, b_k, ldb, &pb, b, ldb);
      }
    }
  } else if (is_trans == 0 && uplo == 0) {
    /* RIGHT LOWER N: X * L = alpha * B (backward). */
    const int k_last = ((n - 1) / nb) * nb;
    for (int k = k_last; st == CUBLAS_STATUS_SUCCESS && k >= 0; k -= nb) {
      const int jb = (n - k < nb) ? (n - k) : nb;
      const uint32_t pa = (k == k_last) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == k_last) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k * (size_t)ub_ld;
      st = mf_cublas_trsm_submit_locked(current, 1, 0, CUBLAS_OP_N, diag, m, jb, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && k > 0) {
        st = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_N, m, k, jb, &neg_one,
                                           b_k, ldb, a + (size_t)(uint32_t)k, lda, &pb, b, ldb);
      }
    }
  } else if (is_trans == 0) {
    /* RIGHT UPPER N: X * U = alpha * B (forward). */
    for (int k = 0; st == CUBLAS_STATUS_SUCCESS && k < n; k += nb) {
      const int jb = (n - k < nb) ? (n - k) : nb;
      const int rem = n - k - jb;
      const uint32_t pa = (k == 0) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == 0) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k * (size_t)ub_ld;
      st = mf_cublas_trsm_submit_locked(current, 1, 1, CUBLAS_OP_N, diag, m, jb, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && rem > 0) {
        st = mf_cublas_sgemm_submit_locked(
            current, CUBLAS_OP_N, CUBLAS_OP_N, m, rem, jb, &neg_one, b_k, ldb,
            a_kk + (size_t)(uint32_t)jb * (size_t)ua_ld, lda, &pb,
            b_k + (size_t)(uint32_t)jb * (size_t)ub_ld, ldb);
      }
    }
  } else if (uplo == 1) {
    /* RIGHT UPPER T: X * U^T = alpha * B (backward). */
    const int k_last = ((n - 1) / nb) * nb;
    for (int k = k_last; st == CUBLAS_STATUS_SUCCESS && k >= 0; k -= nb) {
      const int jb = (n - k < nb) ? (n - k) : nb;
      const uint32_t pa = (k == k_last) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == k_last) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k * (size_t)ub_ld;
      st = mf_cublas_trsm_submit_locked(current, 1, 1, CUBLAS_OP_T, diag, m, jb, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && k > 0) {
        st = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_T, m, k, jb, &neg_one,
                                           b_k, ldb, a + (size_t)(uint32_t)k * (size_t)ua_ld, lda,
                                           &pb, b, ldb);
      }
    }
  } else {
    /* RIGHT LOWER T: X * L^T = alpha * B (forward). */
    for (int k = 0; st == CUBLAS_STATUS_SUCCESS && k < n; k += nb) {
      const int jb = (n - k < nb) ? (n - k) : nb;
      const int rem = n - k - jb;
      const uint32_t pa = (k == 0) ? alpha_bits : UINT32_C(0x3f800000);
      const float pb = (k == 0) ? alpha_val : one;
      const float* a_kk = a + (size_t)(uint32_t)k * (size_t)ua_ld + (size_t)(uint32_t)k;
      float* b_k = b + (size_t)(uint32_t)k * (size_t)ub_ld;
      st = mf_cublas_trsm_submit_locked(current, 1, 0, CUBLAS_OP_T, diag, m, jb, pa, a_kk, lda, b_k,
                                        ldb);
      if (st == CUBLAS_STATUS_SUCCESS && rem > 0) {
        st = mf_cublas_sgemm_submit_locked(current, CUBLAS_OP_N, CUBLAS_OP_T, m, rem, jb, &neg_one,
                                           b_k, ldb, a_kk + (uint32_t)jb, lda, &pb,
                                           b_k + (size_t)(uint32_t)jb * (size_t)ub_ld, ldb);
      }
    }
  }
  return st;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasStrsm_v2(cublasHandle_t handle, int side, int uplo,
                                                int trans, int diag, int m, int n,
                                                const float* alpha, const float* A, int lda,
                                                float* B, int ldb) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  uint32_t alpha_bits = UINT32_C(0);
  int k_a = 0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (side < 0 || side > 1 || uplo < 0 || uplo > 1 || trans < 0 || trans > 2 || diag < 0 ||
      diag > 1 || m < 0 || n < 0 || alpha == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  k_a = (side == 0) ? m : n;
  if (lda < (k_a > 0 ? k_a : 1) || ldb < (m > 0 ? m : 1)) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if (m == 0 || n == 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (A == NULL || B == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (alpha_val != 0.0F) {
    (void)memcpy(&alpha_bits, &alpha_val, sizeof(alpha_bits));
  }
  status = mf_cublas_trsm_blocked_locked(current, side, uplo, trans, diag, m, n, alpha_val,
                                         alpha_bits, A, lda, B, ldb);
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDtrsm_v2(cublasHandle_t handle, int side, int uplo, int trans, int diag, int m, int n, const double* alpha, const double* A, int lda, double* B, int ldb) { (void)handle; (void)side; (void)uplo; (void)trans; (void)diag; (void)m; (void)n; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCtrsm_v2(cublasHandle_t handle, int side, int uplo, int trans, int diag, int m, int n, const void* alpha, const void* A, int lda, void* B, int ldb) { (void)handle; (void)side; (void)uplo; (void)trans; (void)diag; (void)m; (void)n; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZtrsm_v2(cublasHandle_t handle, int side, int uplo, int trans, int diag, int m, int n, const void* alpha, const void* A, int lda, void* B, int ldb) { (void)handle; (void)side; (void)uplo; (void)trans; (void)diag; (void)m; (void)n; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, int side, int uplo,
                                                     int trans, int diag, int m, int n,
                                                     const float* alpha, const float* const A[],
                                                     int lda, float* const B[], int ldb,
                                                     int batchCount) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  uint32_t alpha_bits = UINT32_C(0);
  int k_a = 0;
  const float* a_stack[64];
  float* b_stack[64];
  const float** a_ptrs = a_stack;
  float** b_ptrs = b_stack;
  int heap_alloc = 0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (side < 0 || side > 1 || uplo < 0 || uplo > 1 || trans < 0 || trans > 2 || diag < 0 ||
      diag > 1 || m < 0 || n < 0 || batchCount < 0 || alpha == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  k_a = (side == 0) ? m : n;
  if (lda < (k_a > 0 ? k_a : 1) || ldb < (m > 0 ? m : 1)) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchCount == 0 || m == 0 || n == 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (A == NULL || B == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if (alpha_val != 0.0F) {
    (void)memcpy(&alpha_bits, &alpha_val, sizeof(alpha_bits));
  }
  if ((size_t)batchCount > 64U) {
    a_ptrs = (const float**)malloc((size_t)batchCount * sizeof(*a_ptrs));
    b_ptrs = (float**)malloc((size_t)batchCount * sizeof(*b_ptrs));
    if (a_ptrs == NULL || b_ptrs == NULL) {
      free(a_ptrs);
      free(b_ptrs);
      status = CUBLAS_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  {
    const size_t ptr_bytes = (size_t)batchCount * sizeof(void*);
    status =
        mf_cublas_copy_dtoh_locked(current, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A, ptr_bytes);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_copy_dtoh_locked(current, b_ptrs, (mf_cu_device_pointer)(uintptr_t)B,
                                          ptr_bytes);
    }
  }
  for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchCount; ++i) {
    if (a_ptrs[i] == NULL || b_ptrs[i] == NULL) {
      status = CUBLAS_STATUS_INVALID_VALUE;
      break;
    }
    status = mf_cublas_trsm_submit_locked(current, side, uplo, trans, diag, m, n, alpha_bits,
                                          a_ptrs[i], lda, b_ptrs[i], ldb);
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
    free(b_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDtrsmBatched(cublasHandle_t handle, int side, int uplo, int trans, int diag, int m, int n, const double* alpha, const double* const A[], int lda, double* const B[], int ldb, int batchCount) { (void)handle; (void)side; (void)uplo; (void)trans; (void)diag; (void)m; (void)n; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCtrsmBatched(cublasHandle_t handle, int side, int uplo, int trans, int diag, int m, int n, const void* alpha, const void* const A[], int lda, void* const B[], int ldb, int batchCount) { (void)handle; (void)side; (void)uplo; (void)trans; (void)diag; (void)m; (void)n; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZtrsmBatched(cublasHandle_t handle, int side, int uplo, int trans, int diag, int m, int n, const void* alpha, const void* const A[], int lda, void* const B[], int ldb, int batchCount) { (void)handle; (void)side; (void)uplo; (void)trans; (void)diag; (void)m; (void)n; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t mf_cublas_copy_dtod_async_locked(struct cublasContext* current,
                                                mf_cu_device_pointer dst,
                                                mf_cu_device_pointer src, size_t bytes) {
  if (bytes == (size_t)0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (current->driver.memcpy_dtod_async != NULL) {
    return mf_cublas_map_driver_status(
        current->driver.memcpy_dtod_async(dst, src, bytes, current->stream));
  }
  if (current->driver.memcpy_dtod != NULL) {
    return mf_cublas_map_driver_status(current->driver.memcpy_dtod(dst, src, bytes));
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

int mf_cublas_ptrs_uniform_stride(const void* const* ptrs, int batch_size,
                                  size_t expected_stride) {
  if (batch_size <= 1) {
    return 1;
  }
  const uintptr_t base = (uintptr_t)ptrs[0];
  for (int i = 1; i < batch_size; ++i) {
    if ((uintptr_t)ptrs[i] != base + (uintptr_t)((size_t)i * expected_stride)) {
      return 0;
    }
  }
  return 1;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                                                    int m, int n, int nrhs, float* const A[],
                                                    int lda, float* const C[], int ldc, int* info,
                                                    int* devInfoArray, int batchSize) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float* a_stack[64];
  float* c_stack[64];
  float** a_ptrs = a_stack;
  float** c_ptrs = c_stack;
  int heap_alloc = 0;
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer q_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer tau_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer y_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer dev_info_scr = (mf_cu_device_pointer)0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (info == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (trans != CUBLAS_OP_N) {
    *info = -2;
    status = (trans == CUBLAS_OP_T || trans == CUBLAS_OP_C) ? CUBLAS_STATUS_NOT_SUPPORTED
                                                            : CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (m < 0 || n < 0 || nrhs < 0 || batchSize < 0 || m < n || lda < (m > 0 ? m : 1) ||
      ldc < (m > 0 ? m : 1)) {
    *info = -1;
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0 || m == 0 || n == 0 || nrhs == 0) {
    if (devInfoArray != NULL && batchSize > 0) {
      int32_t z_stack[64];
      int32_t* z_buf = z_stack;
      const size_t z_bytes = (size_t)batchSize * sizeof(int32_t);
      if (batchSize > 64) {
        z_buf = (int32_t*)calloc((size_t)batchSize, sizeof(int32_t));
      } else {
        (void)memset(z_stack, 0, z_bytes);
      }
      if (z_buf == NULL) {
        status = CUBLAS_STATUS_ALLOC_FAILED;
        goto done;
      }
      if (current->stream != NULL && current->driver.memcpy_htod_async != NULL) {
        status = mf_cublas_map_driver_status(current->driver.memcpy_htod_async(
            (mf_cu_device_pointer)(uintptr_t)devInfoArray, z_buf, z_bytes, current->stream));
      } else if (current->driver.memcpy_htod != NULL) {
        status = mf_cublas_map_driver_status(current->driver.memcpy_htod(
            (mf_cu_device_pointer)(uintptr_t)devInfoArray, z_buf, z_bytes));
      } else {
        status = CUBLAS_STATUS_NOT_SUPPORTED;
      }
      if (batchSize > 64) {
        free(z_buf);
      }
      if (status != CUBLAS_STATUS_SUCCESS) {
        goto done;
      }
    }
    *info = 0;
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (A == NULL || C == NULL) {
    *info = (A == NULL) ? -6 : -8;
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((size_t)batchSize > 64U) {
    a_ptrs = (float**)malloc((size_t)batchSize * sizeof(*a_ptrs));
    c_ptrs = (float**)malloc((size_t)batchSize * sizeof(*c_ptrs));
    if (a_ptrs == NULL || c_ptrs == NULL) {
      free(a_ptrs);
      free(c_ptrs);
      status = CUBLAS_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  {
    const size_t ptr_bytes = (size_t)batchSize * sizeof(void*);
    status =
        mf_cublas_copy_dtoh_locked(current, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A, ptr_bytes);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_copy_dtoh_locked(current, c_ptrs, (mf_cu_device_pointer)(uintptr_t)C,
                                          ptr_bytes);
    }
  }
  for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
    if (a_ptrs[i] == NULL || c_ptrs[i] == NULL) {
      status = CUBLAS_STATUS_INVALID_VALUE;
      break;
    }
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    const uint64_t a_mat_elems = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t a_tot_elems = (uint64_t)(uint32_t)batchSize * a_mat_elems;
    const uint64_t q_mat_elems = (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n;
    const uint64_t q_tot_elems = (uint64_t)(uint32_t)batchSize * q_mat_elems;
    const uint64_t tau_tot_elems = (uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)n;
    const uint64_t y_mat_elems = (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)nrhs;
    if (a_mat_elems == UINT64_C(0) || a_tot_elems > UINT32_MAX || q_tot_elems > UINT32_MAX ||
        tau_tot_elems > UINT32_MAX || y_mat_elems > UINT32_MAX ||
        a_tot_elems > SIZE_MAX / sizeof(float) || q_tot_elems > SIZE_MAX / sizeof(float) ||
        y_mat_elems > SIZE_MAX / sizeof(float)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else if (current->driver.mem_alloc == NULL || current->driver.mem_free == NULL) {
      status = CUBLAS_STATUS_NOT_SUPPORTED;
    } else {
      const size_t a_stride_bytes = (size_t)(a_mat_elems * sizeof(float));
      const size_t q_stride_bytes = (size_t)(q_mat_elems * sizeof(float));
      const size_t y_stride_bytes = (size_t)(y_mat_elems * sizeof(float));
      const int a_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)a_ptrs, batchSize, a_stride_bytes);
      mf_cu_device_pointer a_base = (mf_cu_device_pointer)(uintptr_t)a_ptrs[0];
      mf_cu_device_pointer info_base = (mf_cu_device_pointer)(uintptr_t)devInfoArray;
      /* 1. Snapshot original A into q_scr (m x n, ld=m) before geqrf overwrites A with R & v. */
      status = mf_cublas_map_driver_status(
          current->driver.mem_alloc(&q_scr, (size_t)(q_tot_elems * sizeof(float))));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&tau_scr, (size_t)(tau_tot_elems * sizeof(float))));
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = mf_cublas_map_driver_status(current->driver.mem_alloc(&y_scr, y_stride_bytes));
      }
      if (status == CUBLAS_STATUS_SUCCESS && devInfoArray == NULL) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&dev_info_scr, (size_t)batchSize * sizeof(int32_t)));
        info_base = dev_info_scr;
      }
      if (status == CUBLAS_STATUS_SUCCESS && a_contig == 0) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&a_scr, (size_t)(a_tot_elems * sizeof(float))));
        a_base = a_scr;
      }
      for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
        const mf_cu_device_pointer src_a = (mf_cu_device_pointer)(uintptr_t)a_ptrs[i];
        const mf_cu_device_pointer dst_q = q_scr + (uint64_t)i * (uint64_t)q_stride_bytes;
        if (lda == m) {
          status = mf_cublas_copy_dtod_async_locked(current, dst_q, src_a, q_stride_bytes);
        } else {
          const size_t col_bytes = (size_t)(uint32_t)m * sizeof(float);
          for (int col = 0; status == CUBLAS_STATUS_SUCCESS && col < n; ++col) {
            status = mf_cublas_copy_dtod_async_locked(
                current, dst_q + (uint64_t)(uint32_t)col * (uint64_t)col_bytes,
                src_a + (uint64_t)(uint32_t)col * (uint64_t)(uint32_t)lda * sizeof(float),
                col_bytes);
          }
        }
        if (status == CUBLAS_STATUS_SUCCESS && a_scr != (mf_cu_device_pointer)0) {
          status = mf_cublas_copy_dtod_async_locked(
              current, a_scr + (uint64_t)i * (uint64_t)a_stride_bytes, src_a, a_stride_bytes);
        }
      }
      /* 2. Batched Householder QR: A_i -> (R_i, v_i), info_base[i] = 0. */
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = mf_cublas_prepare_custom_locked(
            current, &current->geqrf_f32_module, &current->geqrf_f32_function,
            MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_geqrf_f32_ptx,
            sizeof(mf_cublas_geqrf_f32_ptx) - 1U, "metaflux_cublas_geqrf_f32");
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        mf_cu_device_pointer ptrs[4] = {a_base, tau_scr, info_base, a_base};
        uint32_t vals[6] = {(uint32_t)batchSize, UINT32_C(0),  (uint32_t)m,
                            (uint32_t)n,         (uint32_t)lda, (uint32_t)n};
        void* params[10];
        for (uint32_t pi = UINT32_C(0); pi < UINT32_C(4); ++pi) {
          params[pi] = &ptrs[pi];
        }
        for (uint32_t pi = UINT32_C(0); pi < UINT32_C(6); ++pi) {
          params[UINT32_C(4) + pi] = &vals[pi];
        }
        status = mf_cublas_map_driver_status(current->driver.launch_kernel(
            current->geqrf_f32_function, (unsigned int)batchSize, 1U, 1U, 32U, 1U, 1U, 0U,
            current->stream, params, NULL));
      }
      /* 3. For each batch: Q_1 = A_orig * R^{-1}, Y = Q_1^T * C, solve R * X = Y -> C[0:n,:]. */
      {
        const float one_f = 1.0F;
        const float zero_f = 0.0F;
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          const mf_cu_device_pointer a_i = a_base + (uint64_t)i * (uint64_t)a_stride_bytes;
          const mf_cu_device_pointer q_i = q_scr + (uint64_t)i * (uint64_t)q_stride_bytes;
          const mf_cu_device_pointer c_i = (mf_cu_device_pointer)(uintptr_t)c_ptrs[i];
          /* Q_1 = A_orig * R^{-1} (RIGHT, UPPER, N, NON_UNIT). */
          status = mf_cublas_trsm_submit_locked(current, 1, 1, 0, 0, m, n, UINT32_C(0x3f800000),
                                                (const float*)(uintptr_t)a_i, lda,
                                                (float*)(uintptr_t)q_i, m);
          /* Y = Q_1^T * C (n x nrhs). */
          if (status == CUBLAS_STATUS_SUCCESS) {
            status = mf_cublas_sgemm_submit_locked(
                current, CUBLAS_OP_T, CUBLAS_OP_N, n, nrhs, m, &one_f,
                (const float*)(uintptr_t)q_i, m, (const float*)(uintptr_t)c_i, ldc, &zero_f,
                (float*)(uintptr_t)y_scr, n);
          }
          /* Solve R * X = Y in-place in y_scr (LEFT, UPPER, N, NON_UNIT). */
          if (status == CUBLAS_STATUS_SUCCESS) {
            status = mf_cublas_trsm_submit_locked(current, 0, 1, 0, 0, n, nrhs,
                                                  UINT32_C(0x3f800000),
                                                  (const float*)(uintptr_t)a_i, lda,
                                                  (float*)(uintptr_t)y_scr, n);
          }
          /* Write solution X (n x nrhs) into top n rows of C_i (ldc). */
          if (status == CUBLAS_STATUS_SUCCESS) {
            if (ldc == n) {
              status = mf_cublas_copy_dtod_async_locked(current, c_i, y_scr, y_stride_bytes);
            } else {
              const size_t x_col_bytes = (size_t)(uint32_t)n * sizeof(float);
              for (int col = 0; status == CUBLAS_STATUS_SUCCESS && col < nrhs; ++col) {
                status = mf_cublas_copy_dtod_async_locked(
                    current, c_i + (uint64_t)(uint32_t)col * (uint64_t)(uint32_t)ldc * sizeof(float),
                    y_scr + (uint64_t)(uint32_t)col * (uint64_t)x_col_bytes, x_col_bytes);
              }
            }
          }
        }
      }
      /* 4. Unpack QR factors back to A_i when non-contiguous. */
      if (status == CUBLAS_STATUS_SUCCESS && a_scr != (mf_cu_device_pointer)0) {
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, (mf_cu_device_pointer)(uintptr_t)a_ptrs[i],
              a_scr + (uint64_t)i * (uint64_t)a_stride_bytes, a_stride_bytes);
        }
      }
      if (a_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(a_scr);
      }
      if (dev_info_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(dev_info_scr);
      }
      if (y_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(y_scr);
      }
      if (tau_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(tau_scr);
      }
      if (q_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(q_scr);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        *info = 0;
      }
    }
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
    free(c_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, double* const A[], int lda, double* const C[], int ldc, int* info, int* devInfoArray, int batchSize) { (void)handle; (void)trans; (void)m; (void)n; (void)nrhs; (void)A; (void)lda; (void)C; (void)ldc; (void)info; (void)devInfoArray; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, void* const A[], int lda, void* const C[], int ldc, int* info, int* devInfoArray, int batchSize) { (void)handle; (void)trans; (void)m; (void)n; (void)nrhs; (void)A; (void)lda; (void)C; (void)ldc; (void)info; (void)devInfoArray; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, void* const A[], int lda, void* const C[], int ldc, int* info, int* devInfoArray, int batchSize) { (void)handle; (void)trans; (void)m; (void)n; (void)nrhs; (void)A; (void)lda; (void)C; (void)ldc; (void)info; (void)devInfoArray; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }

cublasStatus_t mf_cublas_launch_getrf_getrs_locked(
    struct cublasContext* current, mf_cu_device_pointer a_ptr, mf_cu_device_pointer b_ptr,
    mf_cu_device_pointer ipiv_ptr, mf_cu_device_pointer info_ptr, uint32_t batch_size,
    uint32_t flags, uint32_t n, uint32_t nrhs, uint32_t lda, uint32_t ldb, unsigned int grid_x) {
  mf_cu_device_pointer ptrs[4] = {a_ptr, b_ptr, ipiv_ptr, info_ptr};
  uint32_t vals[6] = {batch_size, flags, n, nrhs, lda, ldb};
  void* params[10];
  cublasStatus_t status = mf_cublas_prepare_custom_locked(
      current, &current->getrf_getrs_f32_module, &current->getrf_getrs_f32_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_getrf_getrs_f32_ptx,
      sizeof(mf_cublas_getrf_getrs_f32_ptx) - 1U, "metaflux_cublas_getrf_getrs_f32");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(4); ++i) {
    params[i] = &ptrs[i];
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(6); ++i) {
    params[UINT32_C(4) + i] = &vals[i];
  }
  return mf_cublas_map_driver_status(current->driver.launch_kernel(
      current->getrf_getrs_f32_function, grid_x, 1U, 1U, 32U, 1U, 1U, 0U, current->stream, params,
      NULL));
}

cublasStatus_t mf_cublas_launch_geqrf_locked(struct cublasContext* current,
                                             mf_cu_device_pointer a_ptr,
                                             mf_cu_device_pointer tau_ptr,
                                             mf_cu_device_pointer info_ptr, uint32_t batch_size,
                                             uint32_t m, uint32_t n, uint32_t lda,
                                             uint32_t stride_tau) {
  mf_cu_device_pointer ptrs[4] = {a_ptr, tau_ptr, info_ptr, a_ptr};
  uint32_t vals[6] = {batch_size, UINT32_C(0), m, n, lda, stride_tau};
  void* params[10];
  cublasStatus_t status = mf_cublas_prepare_custom_locked(
      current, &current->geqrf_f32_module, &current->geqrf_f32_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_geqrf_f32_ptx,
      sizeof(mf_cublas_geqrf_f32_ptx) - 1U, "metaflux_cublas_geqrf_f32");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(4); ++i) {
    params[i] = &ptrs[i];
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(6); ++i) {
    params[UINT32_C(4) + i] = &vals[i];
  }
  return mf_cublas_map_driver_status(current->driver.launch_kernel(
      current->geqrf_f32_function, (unsigned int)batch_size, 1U, 1U, 32U, 1U, 1U, 0U,
      current->stream, params, NULL));
}

cublasStatus_t mf_cublas_launch_cusolver_dense_locked(
    struct cublasContext* current, mf_cu_device_pointer buf0, mf_cu_device_pointer buf1,
    mf_cu_device_pointer buf2, mf_cu_device_pointer buf3, uint32_t batch_size, uint32_t flags,
    uint32_t m, uint32_t n, uint32_t k, uint32_t ld_pack) {
  mf_cu_device_pointer ptrs[4] = {buf0, buf1, buf2, buf3};
  uint32_t vals[6] = {batch_size, flags, m, n, k, ld_pack};
  void* params[10];
  cublasStatus_t status = mf_cublas_prepare_custom_locked(
      current, &current->cusolver_dense_f32_module, &current->cusolver_dense_f32_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cusolver_dense_f32_ptx,
      sizeof(mf_cusolver_dense_f32_ptx) - 1U, "metaflux_cusolver_dense_f32");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(4); ++i) {
    params[i] = &ptrs[i];
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(6); ++i) {
    params[UINT32_C(4) + i] = &vals[i];
  }
  return mf_cublas_map_driver_status(current->driver.launch_kernel(
      current->cusolver_dense_f32_function, (unsigned int)batch_size, 1U, 1U, 32U, 1U, 1U, 0U,
      current->stream, params, NULL));
}

cublasStatus_t mf_cublas_launch_cufft_locked(
    struct cublasContext* current, mf_cu_device_pointer dst, mf_cu_device_pointer src,
    mf_cu_device_pointer tmp, mf_cu_device_pointer reserved, uint32_t batch_size, uint32_t flags,
    uint32_t n, uint32_t stage_len, uint32_t elem_stride, uint32_t inner_count,
    unsigned int grid_x) {
  mf_cu_device_pointer ptrs[4] = {dst, src, tmp, reserved};
  uint32_t vals[6] = {batch_size, flags, n, stage_len, elem_stride, inner_count};
  void* params[10];
  cublasStatus_t status = mf_cublas_prepare_custom_locked(
      current, &current->cufft_f32_module, &current->cufft_f32_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cufft_f32_ptx,
      sizeof(mf_cufft_f32_ptx) - 1U, "metaflux_cufft_f32");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(4); ++i) {
    params[i] = &ptrs[i];
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(6); ++i) {
    params[UINT32_C(4) + i] = &vals[i];
  }
  return mf_cublas_map_driver_status(current->driver.launch_kernel(
      current->cufft_f32_function, grid_x, 1U, 1U, 256U, 1U, 1U, 0U, current->stream, params,
      NULL));
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSgeqrfBatched(cublasHandle_t handle, int m, int n,
                                                     float* const A[], int lda, float* const Tau[],
                                                     int* info, int batchSize) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float* a_stack[64];
  float* tau_stack[64];
  float** a_ptrs = a_stack;
  float** tau_ptrs = tau_stack;
  int heap_alloc = 0;
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer tau_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer dev_info = (mf_cu_device_pointer)0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (info == NULL || m < 0 || n < 0 || batchSize < 0 || lda < (m > 0 ? m : 1)) {
    if (info != NULL) {
      *info = -1;
    }
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0 || m == 0 || n == 0) {
    *info = 0;
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (A == NULL || Tau == NULL) {
    *info = -4;
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((size_t)batchSize > 64U) {
    a_ptrs = (float**)malloc((size_t)batchSize * sizeof(*a_ptrs));
    tau_ptrs = (float**)malloc((size_t)batchSize * sizeof(*tau_ptrs));
    if (a_ptrs == NULL || tau_ptrs == NULL) {
      free(a_ptrs);
      free(tau_ptrs);
      status = CUBLAS_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  {
    const size_t ptr_bytes = (size_t)batchSize * sizeof(void*);
    status =
        mf_cublas_copy_dtoh_locked(current, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A, ptr_bytes);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_copy_dtoh_locked(current, tau_ptrs, (mf_cu_device_pointer)(uintptr_t)Tau,
                                          ptr_bytes);
    }
  }
  for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
    if (a_ptrs[i] == NULL || tau_ptrs[i] == NULL) {
      status = CUBLAS_STATUS_INVALID_VALUE;
      break;
    }
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    const uint32_t k_min = (uint32_t)(m < n ? m : n);
    const uint64_t a_mat_elems = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t a_tot_elems = (uint64_t)(uint32_t)batchSize * a_mat_elems;
    const uint64_t tau_tot_elems = (uint64_t)(uint32_t)batchSize * (uint64_t)k_min;
    if (a_mat_elems == UINT64_C(0) || a_tot_elems > UINT32_MAX || tau_tot_elems > UINT32_MAX ||
        a_tot_elems > SIZE_MAX / sizeof(float)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      const size_t a_stride_bytes = (size_t)(a_mat_elems * sizeof(float));
      const size_t tau_stride_bytes = (size_t)((uint64_t)k_min * sizeof(float));
      const int a_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)a_ptrs, batchSize, a_stride_bytes);
      const int tau_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)tau_ptrs, batchSize, tau_stride_bytes);
      mf_cu_device_pointer a_base = (mf_cu_device_pointer)(uintptr_t)a_ptrs[0];
      mf_cu_device_pointer tau_base = (mf_cu_device_pointer)(uintptr_t)tau_ptrs[0];
      if (current->driver.mem_alloc == NULL || current->driver.mem_free == NULL) {
        status = CUBLAS_STATUS_NOT_SUPPORTED;
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&dev_info, (size_t)batchSize * sizeof(int32_t)));
      }
      if (status == CUBLAS_STATUS_SUCCESS && a_contig == 0) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&a_scr, (size_t)(a_tot_elems * sizeof(float))));
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, a_scr + (uint64_t)i * (uint64_t)a_stride_bytes,
              (mf_cu_device_pointer)(uintptr_t)a_ptrs[i], a_stride_bytes);
        }
        a_base = a_scr;
      }
      if (status == CUBLAS_STATUS_SUCCESS && tau_contig == 0) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&tau_scr, (size_t)(tau_tot_elems * sizeof(float))));
        tau_base = tau_scr;
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = mf_cublas_prepare_custom_locked(
            current, &current->geqrf_f32_module, &current->geqrf_f32_function,
            MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_geqrf_f32_ptx,
            sizeof(mf_cublas_geqrf_f32_ptx) - 1U, "metaflux_cublas_geqrf_f32");
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        mf_cu_device_pointer ptrs[4] = {a_base, tau_base, dev_info, a_base};
        uint32_t vals[6] = {(uint32_t)batchSize, UINT32_C(0),  (uint32_t)m,
                            (uint32_t)n,         (uint32_t)lda, k_min};
        void* params[10];
        for (uint32_t i = UINT32_C(0); i < UINT32_C(4); ++i) {
          params[i] = &ptrs[i];
        }
        for (uint32_t i = UINT32_C(0); i < UINT32_C(6); ++i) {
          params[UINT32_C(4) + i] = &vals[i];
        }
        status = mf_cublas_map_driver_status(current->driver.launch_kernel(
            current->geqrf_f32_function, (unsigned int)batchSize, 1U, 1U, 32U, 1U, 1U, 0U,
            current->stream, params, NULL));
      }
      if (status == CUBLAS_STATUS_SUCCESS && a_scr != (mf_cu_device_pointer)0) {
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, (mf_cu_device_pointer)(uintptr_t)a_ptrs[i],
              a_scr + (uint64_t)i * (uint64_t)a_stride_bytes, a_stride_bytes);
        }
      }
      if (status == CUBLAS_STATUS_SUCCESS && tau_scr != (mf_cu_device_pointer)0) {
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, (mf_cu_device_pointer)(uintptr_t)tau_ptrs[i],
              tau_scr + (uint64_t)i * (uint64_t)tau_stride_bytes, tau_stride_bytes);
        }
      }
      if (tau_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(tau_scr);
      }
      if (a_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(a_scr);
      }
      if (dev_info != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(dev_info);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        *info = 0;
      }
    }
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
    free(tau_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgeqrfBatched(cublasHandle_t handle, int m, int n, double* const A[], int lda, double* const Tau[], int* info, int batchSize) { (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)Tau; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgeqrfBatched(cublasHandle_t handle, int m, int n, void* const A[], int lda, void* const Tau[], int* info, int batchSize) { (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)Tau; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgeqrfBatched(cublasHandle_t handle, int m, int n, void* const A[], int lda, void* const Tau[], int* info, int batchSize) { (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)Tau; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float* const A[],
                                                     int lda, int* P, int* info, int batchSize) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float* a_stack[64];
  float** a_ptrs = a_stack;
  int heap_alloc = 0;
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (n < 0 || batchSize < 0 || lda < (n > 0 ? n : 1)) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0 || n == 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (A == NULL || info == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((size_t)batchSize > 64U) {
    a_ptrs = (float**)malloc((size_t)batchSize * sizeof(*a_ptrs));
    if (a_ptrs == NULL) {
      status = CUBLAS_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  status = mf_cublas_copy_dtoh_locked(current, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A,
                                      (size_t)batchSize * sizeof(void*));
  for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
    if (a_ptrs[i] == NULL) {
      status = CUBLAS_STATUS_INVALID_VALUE;
      break;
    }
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    const uint64_t a_mat_elems = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t a_tot_elems = (uint64_t)(uint32_t)batchSize * a_mat_elems;
    const uint64_t p_tot_elems = (uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)n;
    if (a_mat_elems == UINT64_C(0) || a_tot_elems > UINT32_MAX || p_tot_elems > UINT32_MAX ||
        a_tot_elems > SIZE_MAX / sizeof(float)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      const size_t a_stride_bytes = (size_t)(a_mat_elems * sizeof(float));
      const int a_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)a_ptrs, batchSize, a_stride_bytes);
      mf_cu_device_pointer a_base = (mf_cu_device_pointer)(uintptr_t)a_ptrs[0];
      if (a_contig == 0) {
        if (current->driver.mem_alloc == NULL || current->driver.mem_free == NULL) {
          status = CUBLAS_STATUS_NOT_SUPPORTED;
        } else {
          status = mf_cublas_map_driver_status(
              current->driver.mem_alloc(&a_scr, (size_t)(a_tot_elems * sizeof(float))));
          for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
            status = mf_cublas_copy_dtod_async_locked(
                current, a_scr + (uint64_t)i * (uint64_t)a_stride_bytes,
                (mf_cu_device_pointer)(uintptr_t)a_ptrs[i], a_stride_bytes);
          }
          a_base = a_scr;
        }
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        const uint32_t flags = (P == NULL) ? UINT32_C(8) : UINT32_C(0);
        const mf_cu_device_pointer info_dev = (mf_cu_device_pointer)(uintptr_t)info;
        const mf_cu_device_pointer ipiv_dev =
            (P != NULL) ? (mf_cu_device_pointer)(uintptr_t)P : info_dev;
        status = mf_cublas_launch_getrf_getrs_locked(
            current, a_base, a_base, ipiv_dev, info_dev, (uint32_t)batchSize, flags, (uint32_t)n,
            UINT32_C(0), (uint32_t)lda, UINT32_C(0), (unsigned int)batchSize);
      }
      if (status == CUBLAS_STATUS_SUCCESS && a_scr != (mf_cu_device_pointer)0) {
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, (mf_cu_device_pointer)(uintptr_t)a_ptrs[i],
              a_scr + (uint64_t)i * (uint64_t)a_stride_bytes, a_stride_bytes);
        }
      }
      if (a_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(a_scr);
      }
    }
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgetrfBatched(cublasHandle_t handle, int n, double* const A[], int lda, int* P, int* info, int batchSize) { (void)handle; (void)n; (void)A; (void)lda; (void)P; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgetrfBatched(cublasHandle_t handle, int n, void* const A[], int lda, int* P, int* info, int batchSize) { (void)handle; (void)n; (void)A; (void)lda; (void)P; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgetrfBatched(cublasHandle_t handle, int n, void* const A[], int lda, int* P, int* info, int batchSize) { (void)handle; (void)n; (void)A; (void)lda; (void)P; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans,
                                                     int n, int nrhs, const float* const A[],
                                                     int lda, const int* devIpiv, float* const B[],
                                                     int ldb, int* info, int batchSize) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  const float* a_stack[64];
  float* b_stack[64];
  const float** a_ptrs = a_stack;
  float** b_ptrs = b_stack;
  int heap_alloc = 0;
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer b_scr = (mf_cu_device_pointer)0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (info == NULL || (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
      n < 0 || nrhs < 0 || batchSize < 0 || lda < (n > 0 ? n : 1) || ldb < (n > 0 ? n : 1)) {
    if (info != NULL) {
      *info = -1;
    }
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0 || n == 0 || nrhs == 0) {
    *info = 0;
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (A == NULL || B == NULL || devIpiv == NULL) {
    *info = -5;
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((size_t)batchSize > 64U) {
    a_ptrs = (const float**)malloc((size_t)batchSize * sizeof(*a_ptrs));
    b_ptrs = (float**)malloc((size_t)batchSize * sizeof(*b_ptrs));
    if (a_ptrs == NULL || b_ptrs == NULL) {
      free(a_ptrs);
      free(b_ptrs);
      status = CUBLAS_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  {
    const size_t ptr_bytes = (size_t)batchSize * sizeof(void*);
    status =
        mf_cublas_copy_dtoh_locked(current, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A, ptr_bytes);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_copy_dtoh_locked(current, b_ptrs, (mf_cu_device_pointer)(uintptr_t)B,
                                          ptr_bytes);
    }
  }
  for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
    if (a_ptrs[i] == NULL || b_ptrs[i] == NULL) {
      status = CUBLAS_STATUS_INVALID_VALUE;
      break;
    }
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    const uint64_t a_mat_elems = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t b_mat_elems = (uint64_t)(uint32_t)ldb * (uint64_t)(uint32_t)nrhs;
    const uint64_t a_tot_elems = (uint64_t)(uint32_t)batchSize * a_mat_elems;
    const uint64_t b_tot_elems = (uint64_t)(uint32_t)batchSize * b_mat_elems;
    const uint64_t p_tot_elems = (uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)n;
    if (a_mat_elems == UINT64_C(0) || b_mat_elems == UINT64_C(0) || a_tot_elems > UINT32_MAX ||
        b_tot_elems > UINT32_MAX || p_tot_elems > UINT32_MAX ||
        a_tot_elems > SIZE_MAX / sizeof(float) || b_tot_elems > SIZE_MAX / sizeof(float)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      const size_t a_stride_bytes = (size_t)(a_mat_elems * sizeof(float));
      const size_t b_stride_bytes = (size_t)(b_mat_elems * sizeof(float));
      const int a_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)a_ptrs, batchSize, a_stride_bytes);
      const int b_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)b_ptrs, batchSize, b_stride_bytes);
      mf_cu_device_pointer a_base = (mf_cu_device_pointer)(uintptr_t)a_ptrs[0];
      mf_cu_device_pointer b_base = (mf_cu_device_pointer)(uintptr_t)b_ptrs[0];
      if ((a_contig == 0 || b_contig == 0) &&
          (current->driver.mem_alloc == NULL || current->driver.mem_free == NULL)) {
        status = CUBLAS_STATUS_NOT_SUPPORTED;
      }
      if (status == CUBLAS_STATUS_SUCCESS && a_contig == 0) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&a_scr, (size_t)(a_tot_elems * sizeof(float))));
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, a_scr + (uint64_t)i * (uint64_t)a_stride_bytes,
              (mf_cu_device_pointer)(uintptr_t)a_ptrs[i], a_stride_bytes);
        }
        a_base = a_scr;
      }
      if (status == CUBLAS_STATUS_SUCCESS && b_contig == 0) {
        status = mf_cublas_map_driver_status(
            current->driver.mem_alloc(&b_scr, (size_t)(b_tot_elems * sizeof(float))));
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, b_scr + (uint64_t)i * (uint64_t)b_stride_bytes,
              (mf_cu_device_pointer)(uintptr_t)b_ptrs[i], b_stride_bytes);
        }
        b_base = b_scr;
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        const uint32_t flags = (trans == CUBLAS_OP_N) ? UINT32_C(1) : UINT32_C(2);
        status = mf_cublas_launch_getrf_getrs_locked(
            current, a_base, b_base, (mf_cu_device_pointer)(uintptr_t)devIpiv, a_base,
            (uint32_t)batchSize, flags, (uint32_t)n, (uint32_t)nrhs, (uint32_t)lda, (uint32_t)ldb,
            (unsigned int)batchSize);
      }
      if (status == CUBLAS_STATUS_SUCCESS && b_scr != (mf_cu_device_pointer)0) {
        for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cublas_copy_dtod_async_locked(
              current, (mf_cu_device_pointer)(uintptr_t)b_ptrs[i],
              b_scr + (uint64_t)i * (uint64_t)b_stride_bytes, b_stride_bytes);
        }
      }
      if (b_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(b_scr);
      }
      if (a_scr != (mf_cu_device_pointer)0) {
        (void)current->driver.mem_free(a_scr);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        *info = 0;
      }
    }
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
    free(b_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const double* const A[], int lda, const int* devIpiv, double* const B[], int ldb, int* info, int batchSize) { (void)handle; (void)trans; (void)n; (void)nrhs; (void)A; (void)lda; (void)devIpiv; (void)B; (void)ldb; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const void* const A[], int lda, const int* devIpiv, void* const B[], int ldb, int* info, int batchSize) { (void)handle; (void)trans; (void)n; (void)nrhs; (void)A; (void)lda; (void)devIpiv; (void)B; (void)ldb; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const void* const A[], int lda, const int* devIpiv, void* const B[], int ldb, int* info, int batchSize) { (void)handle; (void)trans; (void)n; (void)nrhs; (void)A; (void)lda; (void)devIpiv; (void)B; (void)ldb; (void)info; (void)batchSize; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* a, int lda, long long int strideA, const float* b, int ldb,
    long long int strideB, const float* beta, float* c, int ldc, long long int strideC,
    int batchCount) {
  cublasLtMatmulAlgo_t algo;
  (void)memset(&algo, 0, sizeof(algo));
  return cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, a, CUDA_R_32F, lda,
                                    strideA, b, CUDA_R_32F, ldb, strideB, beta, c, CUDA_R_32F, ldc,
                                    strideC, batchCount, CUBLAS_COMPUTE_32F, algo);
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double* alpha, const double* a, int lda, long long int strideA, const double* b, int ldb, long long int strideB, const double* beta, double* c, int ldc, long long int strideC, int batchCount) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)strideA; (void)b; (void)ldb; (void)strideB; (void)beta; (void)c; (void)ldc; (void)strideC; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* a, int lda, long long int strideA, const void* b, int ldb, long long int strideB, const void* beta, void* c, int ldc, long long int strideC, int batchCount) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)strideA; (void)b; (void)ldb; (void)strideB; (void)beta; (void)c; (void)ldc; (void)strideC; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* a, int lda, long long int strideA, const void* b, int ldb, long long int strideB, const void* beta, void* c, int ldc, long long int strideC, int batchCount) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)strideA; (void)b; (void)ldb; (void)strideB; (void)beta; (void)c; (void)ldc; (void)strideC; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }

static cublasStatus_t mf_cublas_level1_launch_locked(struct cublasContext* current,
                                                     mf_cu_device_pointer dst_ptr,
                                                     mf_cu_device_pointer src_ptr, uint32_t op,
                                                     uint32_t n, uint32_t incx, uint32_t incy,
                                                     uint32_t alpha_bits) {
  void* parameters[7];
  cublasStatus_t status = mf_cublas_prepare_custom_locked(
      current, &current->level1_module, &current->level1_function,
      MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1, mf_cublas_level1_ptx,
      sizeof(mf_cublas_level1_ptx) - 1U, "metaflux_cublas_level1_f32");
  if (status != CUBLAS_STATUS_SUCCESS) {
    return status;
  }
  parameters[0] = &dst_ptr;
  parameters[1] = &src_ptr;
  parameters[2] = &op;
  parameters[3] = &n;
  parameters[4] = &incx;
  parameters[5] = &incy;
  parameters[6] = &alpha_bits;
  return mf_cublas_map_driver_status(current->driver.launch_kernel(
      current->level1_function, 1U, 1U, 1U, 128U, 1U, 1U, 0U, current->stream, parameters, NULL));
}

static cublasStatus_t mf_cublas_level1_norm_impl(cublasHandle_t handle, uint32_t op, int n,
                                                 const float* x, int incx, float* result) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (result == NULL || incx <= 0) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0) {
    if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      *result = 0.0F;
      status = CUBLAS_STATUS_SUCCESS;
    } else {
      status = mf_cublas_dot_zero_device_locked(current, result, sizeof(float));
    }
    goto done;
  }
  if (x == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
    status = mf_cublas_ensure_dot_scratch_locked(current);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_level1_launch_locked(current, current->dot_scratch,
                                              (mf_cu_device_pointer)(uintptr_t)x, op, (uint32_t)n,
                                              (uint32_t)incx, (uint32_t)incx, UINT32_C(0));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_dot_copy_back_locked(current, result, sizeof(float));
    }
  } else {
    status = mf_cublas_level1_launch_locked(current, (mf_cu_device_pointer)(uintptr_t)result,
                                            (mf_cu_device_pointer)(uintptr_t)x, op, (uint32_t)n,
                                            (uint32_t)incx, (uint32_t)incx, UINT32_C(0));
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSasum_v2(cublasHandle_t handle, int n, const float* x,
                                                int incx, float* result) {
  return mf_cublas_level1_norm_impl(handle, UINT32_C(4), n, x, incx, result);
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n, const float* alpha,
                                                const float* x, int incx, float* y, int incy) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  uint32_t alpha_bits = UINT32_C(0);
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (alpha == NULL || incx <= 0 || incy <= 0) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (x == NULL || y == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if (alpha_val == 0.0F) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  (void)memcpy(&alpha_bits, &alpha_val, sizeof(alpha_bits));
  status = mf_cublas_level1_launch_locked(
      current, (mf_cu_device_pointer)(uintptr_t)y, (mf_cu_device_pointer)(uintptr_t)x, UINT32_C(0),
      (uint32_t)n, (uint32_t)incx, (uint32_t)incy, alpha_bits);
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasScopy_v2(cublasHandle_t handle, int n, const float* x,
                                                int incx, float* y, int incy) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (incx <= 0 || incy <= 0) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (x == NULL || y == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_level1_launch_locked(
      current, (mf_cu_device_pointer)(uintptr_t)y, (mf_cu_device_pointer)(uintptr_t)x, UINT32_C(1),
      (uint32_t)n, (uint32_t)incx, (uint32_t)incy, UINT32_C(0));
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSnrm2_v2(cublasHandle_t handle, int n, const float* x,
                                                int incx, float* result) {
  return mf_cublas_level1_norm_impl(handle, UINT32_C(3), n, x, incx, result);
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n, const float* alpha,
                                                float* x, int incx) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  uint32_t alpha_bits = UINT32_C(0);
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (alpha == NULL || incx <= 0) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (x == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if (alpha_val == 1.0F) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  (void)memcpy(&alpha_bits, &alpha_val, sizeof(alpha_bits));
  status = mf_cublas_level1_launch_locked(
      current, (mf_cu_device_pointer)(uintptr_t)x, (mf_cu_device_pointer)(uintptr_t)x, UINT32_C(2),
      (uint32_t)n, (uint32_t)incx, (uint32_t)incx, alpha_bits);
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasSswap_v2(cublasHandle_t handle, int n, float* x, int incx,
                                                float* y, int incy) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (incx <= 0 || incy <= 0) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (x == NULL || y == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (x == y && incx == incy) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  {
    const mf_cu_device_pointer x_dev = (mf_cu_device_pointer)(uintptr_t)x;
    const mf_cu_device_pointer y_dev = (mf_cu_device_pointer)(uintptr_t)y;
    const unsigned int grid_x = ((unsigned int)n + 31U) / 32U;
    status = mf_cublas_launch_getrf_getrs_locked(current, x_dev, y_dev, x_dev, y_dev, UINT32_C(1),
                                                 UINT32_C(3), (uint32_t)n, (uint32_t)incx,
                                                 (uint32_t)incy, UINT32_C(0), grid_x);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDasum_v2(cublasHandle_t handle, int n, const double* x, int incx, double* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDaxpy_v2(cublasHandle_t handle, int n, const double* alpha, const double* x, int incx, double* y, int incy) { (void)handle; (void)n; (void)alpha; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDcopy_v2(cublasHandle_t handle, int n, const double* x, int incx, double* y, int incy) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDnrm2_v2(cublasHandle_t handle, int n, const double* x, int incx, double* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDscal_v2(cublasHandle_t handle, int n, const double* alpha, double* x, int incx) { (void)handle; (void)n; (void)alpha; (void)x; (void)incx; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasDswap_v2(cublasHandle_t handle, int n, double* x, int incx, double* y, int incy) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCaxpy_v2(cublasHandle_t handle, int n, const void* alpha, const void* x, int incx, void* y, int incy) { (void)handle; (void)n; (void)alpha; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCcopy_v2(cublasHandle_t handle, int n, const void* x, int incx, void* y, int incy) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCscal_v2(cublasHandle_t handle, int n, const void* alpha, void* x, int incx) { (void)handle; (void)n; (void)alpha; (void)x; (void)incx; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCswap_v2(cublasHandle_t handle, int n, void* x, int incx, void* y, int incy) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZaxpy_v2(cublasHandle_t handle, int n, const void* alpha, const void* x, int incx, void* y, int incy) { (void)handle; (void)n; (void)alpha; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZcopy_v2(cublasHandle_t handle, int n, const void* x, int incx, void* y, int incy) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZscal_v2(cublasHandle_t handle, int n, const void* alpha, void* x, int incx) { (void)handle; (void)n; (void)alpha; (void)x; (void)incx; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZswap_v2(cublasHandle_t handle, int n, void* x, int incx, void* y, int incy) { (void)handle; (void)n; (void)x; (void)incx; (void)y; (void)incy; return CUBLAS_STATUS_NOT_SUPPORTED; }
static cublasStatus_t mf_cublas_isamax_isamin_impl(cublasHandle_t handle, uint32_t flags, int n,
                                                 const float* x, int incx, int* result) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (result == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n <= 0 || incx <= 0) {
    if (current->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
      status = mf_cublas_dot_zero_device_locked(current, result, sizeof(int));
    } else {
      *result = 0;
      status = CUBLAS_STATUS_SUCCESS;
    }
    goto done;
  }
  if (x == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  {
    const mf_cu_device_pointer x_dev = (mf_cu_device_pointer)(uintptr_t)x;
    mf_cu_device_pointer out_dev = (mf_cu_device_pointer)0;
    if (current->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
      out_dev = (mf_cu_device_pointer)(uintptr_t)result;
      status = CUBLAS_STATUS_SUCCESS;
    } else {
      status = mf_cublas_ensure_dot_scratch_locked(current);
      out_dev = current->dot_scratch;
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_launch_getrf_getrs_locked(current, x_dev, x_dev, out_dev, x_dev,
                                                   UINT32_C(1), flags, (uint32_t)n, (uint32_t)incx,
                                                   UINT32_C(1), UINT32_C(1), 1U);
    }
    if (status == CUBLAS_STATUS_SUCCESS && current->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
      status = mf_cublas_dot_copy_back_locked(current, result, sizeof(int));
    }
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasIsamax_v2(cublasHandle_t handle, int n, const float* x,
                                                 int incx, int* result) {
  return mf_cublas_isamax_isamin_impl(handle, UINT32_C(4), n, x, incx, result);
}
MF_CUBLAS_ABI_API cublasStatus_t cublasIdamax_v2(cublasHandle_t handle, int n, const double* x, int incx, int* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasIcamax_v2(cublasHandle_t handle, int n, const void* x, int incx, int* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasIzamax_v2(cublasHandle_t handle, int n, const void* x, int incx, int* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasIsamin_v2(cublasHandle_t handle, int n, const float* x,
                                                 int incx, int* result) {
  return mf_cublas_isamax_isamin_impl(handle, UINT32_C(5), n, x, incx, result);
}
MF_CUBLAS_ABI_API cublasStatus_t cublasIdamin_v2(cublasHandle_t handle, int n, const double* x, int incx, int* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasIcamin_v2(cublasHandle_t handle, int n, const void* x, int incx, int* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasIzamin_v2(cublasHandle_t handle, int n, const void* x, int incx, int* result) { (void)handle; (void)n; (void)x; (void)incx; (void)result; return CUBLAS_STATUS_NOT_SUPPORTED; }

static cublasStatus_t mf_cublas_copy_htod_stream(mf_cublas_driver* drv, mf_cu_device_pointer dst,
                                                 const void* src, size_t bytes,
                                                 cudaStream_t stream) {
  if (drv->memcpy_htod_async != NULL) {
    return mf_cublas_map_driver_status(drv->memcpy_htod_async(dst, src, bytes, stream));
  }
  if (drv->memcpy_htod != NULL) {
    return mf_cublas_map_driver_status(drv->memcpy_htod(dst, src, bytes));
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

static cublasStatus_t mf_cublas_copy_dtoh_stream(mf_cublas_driver* drv, void* dst,
                                                 mf_cu_device_pointer src, size_t bytes,
                                                 cudaStream_t stream) {
  if (drv->memcpy_dtoh_async != NULL) {
    return mf_cublas_map_driver_status(drv->memcpy_dtoh_async(dst, src, bytes, stream));
  }
  if (drv->memcpy_dtoh != NULL) {
    return mf_cublas_map_driver_status(drv->memcpy_dtoh(dst, src, bytes));
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSetVectorAsync(int n, int elemSize, const void* x, int incx,
                                                      void* y, int incy, cudaStream_t stream) {
  mf_cublas_driver* drv = NULL;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (n < 0 || elemSize <= 0 || incx <= 0 || incy <= 0) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (n == 0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (x == NULL || y == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  status = mf_cublas_get_any_driver_locked(&drv);
  if (status == CUBLAS_STATUS_SUCCESS) {
    const size_t esz = (size_t)elemSize;
    if ((size_t)n > SIZE_MAX / esz) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else if (incx == 1 && incy == 1) {
      status = mf_cublas_copy_htod_stream(drv, (mf_cu_device_pointer)(uintptr_t)y, x,
                                          (size_t)n * esz, stream);
    } else {
      const uint8_t* src_b = (const uint8_t*)x;
      const mf_cu_device_pointer dst_base = (mf_cu_device_pointer)(uintptr_t)y;
      const size_t x_step = (size_t)incx * esz;
      const uint64_t y_step = (uint64_t)(uint32_t)incy * (uint64_t)esz;
      for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < n; ++i) {
        status = mf_cublas_copy_htod_stream(drv, dst_base + (uint64_t)(uint32_t)i * y_step,
                                            src_b + (size_t)i * x_step, esz, stream);
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasGetVectorAsync(int n, int elemSize, const void* x, int incx,
                                                      void* y, int incy, cudaStream_t stream) {
  mf_cublas_driver* drv = NULL;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (n < 0 || elemSize <= 0 || incx <= 0 || incy <= 0) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (n == 0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (x == NULL || y == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  status = mf_cublas_get_any_driver_locked(&drv);
  if (status == CUBLAS_STATUS_SUCCESS) {
    const size_t esz = (size_t)elemSize;
    if ((size_t)n > SIZE_MAX / esz) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else if (incx == 1 && incy == 1) {
      status = mf_cublas_copy_dtoh_stream(drv, y, (mf_cu_device_pointer)(uintptr_t)x,
                                          (size_t)n * esz, stream);
    } else {
      const mf_cu_device_pointer src_base = (mf_cu_device_pointer)(uintptr_t)x;
      uint8_t* dst_b = (uint8_t*)y;
      const uint64_t x_step = (uint64_t)(uint32_t)incx * (uint64_t)esz;
      const size_t y_step = (size_t)incy * esz;
      for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < n; ++i) {
        status = mf_cublas_copy_dtoh_stream(drv, dst_b + (size_t)i * y_step,
                                            src_base + (uint64_t)(uint32_t)i * x_step, esz, stream);
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasSetMatrixAsync(int rows, int cols, int elemSize,
                                                      const void* A, int lda, void* B, int ldb,
                                                      cudaStream_t stream) {
  mf_cublas_driver* drv = NULL;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (rows < 0 || cols < 0 || elemSize <= 0 || lda < (rows > 0 ? rows : 1) ||
      ldb < (rows > 0 ? rows : 1)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (rows == 0 || cols == 0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (A == NULL || B == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  status = mf_cublas_get_any_driver_locked(&drv);
  if (status == CUBLAS_STATUS_SUCCESS) {
    const size_t esz = (size_t)elemSize;
    if ((size_t)rows > SIZE_MAX / esz || (size_t)cols > SIZE_MAX / ((size_t)rows * esz)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      const size_t col_bytes = (size_t)rows * esz;
      if ((lda == rows && ldb == rows) || cols == 1) {
        status = mf_cublas_copy_htod_stream(drv, (mf_cu_device_pointer)(uintptr_t)B, A,
                                            col_bytes * (size_t)cols, stream);
      } else {
        const uint8_t* src_b = (const uint8_t*)A;
        const mf_cu_device_pointer dst_base = (mf_cu_device_pointer)(uintptr_t)B;
        const size_t a_step = (size_t)lda * esz;
        const uint64_t b_step = (uint64_t)(uint32_t)ldb * (uint64_t)esz;
        for (int c = 0; status == CUBLAS_STATUS_SUCCESS && c < cols; ++c) {
          status = mf_cublas_copy_htod_stream(drv, dst_base + (uint64_t)(uint32_t)c * b_step,
                                              src_b + (size_t)c * a_step, col_bytes, stream);
        }
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cublasStatus_t cublasGetMatrixAsync(int rows, int cols, int elemSize,
                                                      const void* A, int lda, void* B, int ldb,
                                                      cudaStream_t stream) {
  mf_cublas_driver* drv = NULL;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (rows < 0 || cols < 0 || elemSize <= 0 || lda < (rows > 0 ? rows : 1) ||
      ldb < (rows > 0 ? rows : 1)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (rows == 0 || cols == 0) {
    return CUBLAS_STATUS_SUCCESS;
  }
  if (A == NULL || B == NULL) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  status = mf_cublas_get_any_driver_locked(&drv);
  if (status == CUBLAS_STATUS_SUCCESS) {
    const size_t esz = (size_t)elemSize;
    if ((size_t)rows > SIZE_MAX / esz || (size_t)cols > SIZE_MAX / ((size_t)rows * esz)) {
      status = CUBLAS_STATUS_INVALID_VALUE;
    } else {
      const size_t col_bytes = (size_t)rows * esz;
      if ((lda == rows && ldb == rows) || cols == 1) {
        status = mf_cublas_copy_dtoh_stream(drv, B, (mf_cu_device_pointer)(uintptr_t)A,
                                            col_bytes * (size_t)cols, stream);
      } else {
        const mf_cu_device_pointer src_base = (mf_cu_device_pointer)(uintptr_t)A;
        uint8_t* dst_b = (uint8_t*)B;
        const uint64_t a_step = (uint64_t)(uint32_t)lda * (uint64_t)esz;
        const size_t b_step = (size_t)ldb * esz;
        for (int c = 0; status == CUBLAS_STATUS_SUCCESS && c < cols; ++c) {
          status = mf_cublas_copy_dtoh_stream(drv, dst_b + (size_t)c * b_step,
                                              src_base + (uint64_t)(uint32_t)c * a_step, col_bytes,
                                              stream);
        }
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasSgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* const A[], int lda, const float* const B[], int ldb,
    const float* beta, float* const C[], int ldc, int batchCount) {
  struct cublasContext* current = NULL;
  cublasStatus_t status = CUBLAS_STATUS_NOT_INITIALIZED;
  float alpha_val = 0.0F;
  float beta_val = 0.0F;
  const float* a_stack[64];
  const float* b_stack[64];
  float* c_stack[64];
  const float** a_ptrs = a_stack;
  const float** b_ptrs = b_stack;
  float** c_ptrs = c_stack;
  int heap_alloc = 0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  current = mf_cublas_find_locked(handle);
  if (current == NULL) {
    goto done;
  }
  if (!mf_cublas_operation_supported(transa) || !mf_cublas_operation_supported(transb) || m < 0 ||
      n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || batchCount < 0 || alpha == NULL ||
      beta == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchCount == 0 || m == 0 || n == 0) {
    status = CUBLAS_STATUS_SUCCESS;
    goto done;
  }
  if (k == 0 || A == NULL || B == NULL || C == NULL) {
    status = CUBLAS_STATUS_INVALID_VALUE;
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, alpha, &alpha_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  status = mf_cublas_read_f32_scalar_locked(current, beta, &beta_val);
  if (status != CUBLAS_STATUS_SUCCESS) {
    goto done;
  }
  if ((size_t)batchCount > 64U) {
    a_ptrs = (const float**)malloc((size_t)batchCount * sizeof(*a_ptrs));
    b_ptrs = (const float**)malloc((size_t)batchCount * sizeof(*b_ptrs));
    c_ptrs = (float**)malloc((size_t)batchCount * sizeof(*c_ptrs));
    if (a_ptrs == NULL || b_ptrs == NULL || c_ptrs == NULL) {
      free(a_ptrs);
      free(b_ptrs);
      free(c_ptrs);
      status = CUBLAS_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  {
    const size_t ptr_bytes = (size_t)batchCount * sizeof(void*);
    status =
        mf_cublas_copy_dtoh_locked(current, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A, ptr_bytes);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_copy_dtoh_locked(current, b_ptrs, (mf_cu_device_pointer)(uintptr_t)B,
                                          ptr_bytes);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = mf_cublas_copy_dtoh_locked(current, c_ptrs, (mf_cu_device_pointer)(uintptr_t)C,
                                          ptr_bytes);
    }
  }
  for (int i = 0; status == CUBLAS_STATUS_SUCCESS && i < batchCount; ++i) {
    if (a_ptrs[i] == NULL || b_ptrs[i] == NULL || c_ptrs[i] == NULL) {
      status = CUBLAS_STATUS_INVALID_VALUE;
      break;
    }
    status = mf_cublas_sgemm_submit_locked(current, transa, transb, m, n, k, &alpha_val, a_ptrs[i],
                                           lda, b_ptrs[i], ldb, &beta_val, c_ptrs[i], ldc);
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
    free(b_ptrs);
    free(c_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}
MF_CUBLAS_ABI_API cublasStatus_t cublasDgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double* alpha, const double* const A[], int lda, const double* const B[], int ldb, const double* beta, double* const C[], int ldc, int batchCount) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; (void)beta; (void)C; (void)ldc; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasCgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* const A[], int lda, const void* const B[], int ldb, const void* beta, void* const C[], int ldc, int batchCount) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; (void)beta; (void)C; (void)ldc; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }
MF_CUBLAS_ABI_API cublasStatus_t cublasZgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* const A[], int lda, const void* const B[], int ldb, const void* beta, void* const C[], int ldc, int batchCount) { (void)handle; (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)A; (void)lda; (void)B; (void)ldb; (void)beta; (void)C; (void)ldc; (void)batchCount; return CUBLAS_STATUS_NOT_SUPPORTED; }

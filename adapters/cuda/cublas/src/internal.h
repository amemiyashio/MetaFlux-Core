#ifndef METAFLUX_CUBLAS_INTERNAL_H
#define METAFLUX_CUBLAS_INTERNAL_H

#include "metaflux/adapters/cuda/cublas/abi.h"
#include "metaflux/adapters/cuda/cublas/provider.h"

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#define MF_CUBLAS_HANDLE_MAGIC UINT32_C(0x4d46424c)
#define MF_CUBLAS_DRIVER_BOOTSTRAP_ABI UINT32_C(1)
#define MF_CUDA_R_16BF ((cudaDataType_t)14)

typedef int mf_cu_result;
typedef void* mf_cu_context;
typedef void* mf_cu_module;
typedef void* mf_cu_function;
typedef unsigned long long mf_cu_device_pointer;

typedef uint32_t (*mf_cuda_bootstrap_fn)(void);
typedef mf_cu_result (*mf_cu_ctx_get_current_fn)(mf_cu_context* context);
typedef mf_cu_result (*mf_cu_module_load_data_fn)(mf_cu_module* module, const void* image);
typedef mf_cu_result (*mf_cu_module_get_function_fn)(mf_cu_function* function, mf_cu_module module,
                                                     const char* name);
typedef mf_cu_result (*mf_cu_module_unload_fn)(mf_cu_module module);
typedef mf_cu_result (*mf_cu_launch_kernel_fn)(
    mf_cu_function function, unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int block_y, unsigned int block_z,
    unsigned int shared_memory_bytes, cudaStream_t stream, void** kernel_parameters, void** extra);
typedef mf_cu_result (*mf_cu_mem_alloc_fn)(mf_cu_device_pointer* dptr, size_t bytesize);
typedef mf_cu_result (*mf_cu_mem_free_fn)(mf_cu_device_pointer dptr);
typedef mf_cu_result (*mf_cu_memcpy_dtoh_fn)(void* dst_host, mf_cu_device_pointer src_device,
                                             size_t byte_count);
typedef mf_cu_result (*mf_cu_memcpy_dtoh_async_fn)(void* dst_host, mf_cu_device_pointer src_device,
                                                   size_t byte_count, cudaStream_t stream);
typedef mf_cu_result (*mf_cu_memcpy_htod_fn)(mf_cu_device_pointer dst_device, const void* src_host,
                                             size_t byte_count);
typedef mf_cu_result (*mf_cu_memcpy_htod_async_fn)(mf_cu_device_pointer dst_device,
                                                   const void* src_host, size_t byte_count,
                                                   cudaStream_t stream);
typedef mf_cu_result (*mf_cu_memcpy_dtod_fn)(mf_cu_device_pointer dst_device,
                                             mf_cu_device_pointer src_device, size_t byte_count);
typedef mf_cu_result (*mf_cu_memcpy_dtod_async_fn)(mf_cu_device_pointer dst_device,
                                                   mf_cu_device_pointer src_device,
                                                   size_t byte_count, cudaStream_t stream);
typedef mf_cu_result (*mf_cu_memset_d8_fn)(mf_cu_device_pointer dst_device, unsigned char uc,
                                           size_t count);
typedef mf_cu_result (*mf_cu_memset_d8_async_fn)(mf_cu_device_pointer dst_device, unsigned char uc,
                                                 size_t count, cudaStream_t stream);
typedef mf_cu_result (*mf_cu_stream_synchronize_fn)(cudaStream_t stream);

typedef struct mf_cublas_driver {
  void* library;
  mf_cu_ctx_get_current_fn ctx_get_current;
  mf_cu_module_load_data_fn module_load_data;
  mf_cu_module_get_function_fn module_get_function;
  mf_cu_module_unload_fn module_unload;
  mf_cu_launch_kernel_fn launch_kernel;
  mf_cu_mem_alloc_fn mem_alloc;
  mf_cu_mem_free_fn mem_free;
  mf_cu_memcpy_dtoh_fn memcpy_dtoh;
  mf_cu_memcpy_dtoh_async_fn memcpy_dtoh_async;
  mf_cu_memcpy_htod_fn memcpy_htod;
  mf_cu_memcpy_htod_async_fn memcpy_htod_async;
  mf_cu_memcpy_dtod_fn memcpy_dtod;
  mf_cu_memcpy_dtod_async_fn memcpy_dtod_async;
  mf_cu_memset_d8_fn memset_d8;
  mf_cu_memset_d8_async_fn memset_d8_async;
  mf_cu_stream_synchronize_fn stream_synchronize;
} mf_cublas_driver;

struct cublasContext {
  uint32_t magic;
  cudaStream_t stream;
  void* workspace;
  size_t workspace_size;
  cublasPointerMode_t pointer_mode;
  cublasMath_t math_mode;
  mf_cublas_driver driver;
  mf_cu_module module;
  mf_cu_function function;
  mf_cu_module lt_bias_module;
  mf_cu_function lt_bias_function;
  mf_cu_module lt_bias_f16_module;
  mf_cu_function lt_bias_f16_function;
  mf_cu_module lt_bias_bf16_module;
  mf_cu_function lt_bias_bf16_function;
  mf_cu_module hgemm_module;
  mf_cu_function hgemm_function;
  mf_cu_module bf16_gemm_module;
  mf_cu_function bf16_gemm_function;
  mf_cu_module batched_sgemm_module;
  mf_cu_function batched_sgemm_function;
  mf_cu_module batched_hgemm_module;
  mf_cu_function batched_hgemm_function;
  mf_cu_module batched_bf16_module;
  mf_cu_function batched_bf16_function;
  mf_cu_module level1_module;
  mf_cu_function level1_function;
  mf_cu_module trsm_f32_module;
  mf_cu_function trsm_f32_function;
  mf_cu_module getrf_getrs_f32_module;
  mf_cu_function getrf_getrs_f32_function;
  mf_cu_module geqrf_f32_module;
  mf_cu_function geqrf_f32_function;
  mf_cu_module cusolver_dense_f32_module;
  mf_cu_function cusolver_dense_f32_function;
  mf_cu_module cufft_f32_module;
  mf_cu_function cufft_f32_function;
  mf_cu_module badd_axpby_module;
  mf_cu_function badd_axpby_function;
  mf_cu_device_pointer badd_scratch;
  size_t badd_scratch_bytes;
  mf_cu_device_pointer dot_scratch;
  mf_cu_device_pointer cusolver_scratch;
  size_t cusolver_scratch_bytes;
  mf_cu_device_pointer cusolver_ipiv32;
  size_t cusolver_ipiv32_bytes;
  struct cublasContext* next;
};

/* Hidden internal state & helpers exported by provider.c for cusolver.c. */
extern pthread_mutex_t mf_cublas_mutex;

cublasStatus_t mf_cublas_driver_open(mf_cublas_driver* driver);
void mf_cublas_driver_close(mf_cublas_driver* driver);
struct cublasContext* mf_cublas_find_locked(cublasHandle_t handle);
cublasStatus_t mf_cublas_map_driver_status(mf_cu_result result);
cublasStatus_t mf_cublas_prepare_custom_locked(struct cublasContext* handle, mf_cu_module* out_mod,
                                               mf_cu_function* out_fn, uint32_t operation,
                                               const char* ptx, size_t ptx_len,
                                               const char* entry_name);
cublasStatus_t mf_cublas_copy_dtoh_locked(struct cublasContext* current, void* host_dst,
                                          mf_cu_device_pointer dev_src, size_t bytes);
cublasStatus_t mf_cublas_copy_htod_locked(struct cublasContext* current,
                                          mf_cu_device_pointer dev_dst, const void* host_src,
                                          size_t bytes);
cublasStatus_t mf_cublas_copy_dtod_async_locked(struct cublasContext* current,
                                                mf_cu_device_pointer dst,
                                                mf_cu_device_pointer src, size_t bytes);
cublasStatus_t mf_cublas_zero_device_bytes_locked(struct cublasContext* current,
                                                  mf_cu_device_pointer dst, size_t bytes);
int mf_cublas_ptrs_uniform_stride(const void* const* ptrs, int batch_size, size_t expected_stride);
cublasStatus_t mf_cublas_sgemm_submit_locked(
    struct cublasContext* current, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
    int k, const float* alpha, const float* a, int lda, const float* b, int ldb, const float* beta,
    float* c, int ldc);
cublasStatus_t mf_cublas_trsm_submit_locked(struct cublasContext* current, int side, int uplo,
                                            int trans, int diag, int m, int n, uint32_t alpha_bits,
                                            const float* a, int lda, float* b, int ldb);
cublasStatus_t mf_cublas_trsm_blocked_locked(struct cublasContext* current, int side, int uplo,
                                             int trans, int diag, int m, int n, float alpha_val,
                                             uint32_t alpha_bits, const float* a, int lda, float* b,
                                             int ldb);
void mf_cublas_strsv_host(int uplo, int trans, int unit_diag, int n, int nrhs, const float* a,
                          int lda, float* b, int ldb);
cublasStatus_t mf_cublas_launch_getrf_getrs_locked(
    struct cublasContext* current, mf_cu_device_pointer a_ptr, mf_cu_device_pointer b_ptr,
    mf_cu_device_pointer ipiv_ptr, mf_cu_device_pointer info_ptr, uint32_t batch_size,
    uint32_t flags, uint32_t n, uint32_t nrhs, uint32_t lda, uint32_t ldb, unsigned int grid_x);
cublasStatus_t mf_cublas_launch_geqrf_locked(struct cublasContext* current,
                                             mf_cu_device_pointer a_ptr,
                                             mf_cu_device_pointer tau_ptr,
                                             mf_cu_device_pointer info_ptr, uint32_t batch_size,
                                             uint32_t m, uint32_t n, uint32_t lda,
                                             uint32_t stride_tau);
cublasStatus_t mf_cublas_launch_cusolver_dense_locked(
    struct cublasContext* current, mf_cu_device_pointer buf0, mf_cu_device_pointer buf1,
    mf_cu_device_pointer buf2, mf_cu_device_pointer buf3, uint32_t batch_size, uint32_t flags,
    uint32_t m, uint32_t n, uint32_t k, uint32_t ld_pack);
cublasStatus_t mf_cublas_launch_cufft_locked(
    struct cublasContext* current, mf_cu_device_pointer dst, mf_cu_device_pointer src,
    mf_cu_device_pointer tmp, mf_cu_device_pointer reserved, uint32_t batch_size, uint32_t flags,
    uint32_t n, uint32_t stage_len, uint32_t elem_stride, uint32_t inner_count,
    unsigned int grid_x);

#endif

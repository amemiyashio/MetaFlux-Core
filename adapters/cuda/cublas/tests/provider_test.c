#include "metaflux/cublas/abi.h"
#include "metaflux/cublas/provider.h"

#include <stdint.h>
#include <string.h>

MF_CUBLAS_ABI_API cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans,
                                                int m, int n, const float* alpha, const float* a,
                                                int lda, const float* x, int incx,
                                                const float* beta, float* y, int incy);
MF_CUBLAS_ABI_API cublasStatus_t cublasSdot_v2(cublasHandle_t handle, int n, const float* x,
                                               int incx, const float* y, int incy, float* result);
MF_CUBLAS_ABI_API cublasStatus_t cublasDotEx(cublasHandle_t handle, int n, const void* x,
                                             cudaDataType_t xType, int incx, const void* y,
                                             cudaDataType_t yType, int incy, void* result,
                                             cudaDataType_t resultType,
                                             cudaDataType_t executionType);
MF_CUBLAS_ABI_API cublasStatus_t cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* a, int lda, long long int strideA, const float* b, int ldb,
    long long int strideB, const float* beta, float* c, int ldc, long long int strideC,
    int batchCount);
MF_CUBLAS_ABI_API cublasStatus_t cublasSgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* const A[], int lda, const float* const B[], int ldb,
    const float* beta, float* const C[], int ldc, int batchCount);
MF_CUBLAS_ABI_API cublasStatus_t cublasSasum_v2(cublasHandle_t handle, int n, const float* x,
                                                int incx, float* result);
MF_CUBLAS_ABI_API cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n, const float* alpha,
                                                const float* x, int incx, float* y, int incy);
MF_CUBLAS_ABI_API cublasStatus_t cublasScopy_v2(cublasHandle_t handle, int n, const float* x,
                                                int incx, float* y, int incy);
MF_CUBLAS_ABI_API cublasStatus_t cublasSnrm2_v2(cublasHandle_t handle, int n, const float* x,
                                                int incx, float* result);
MF_CUBLAS_ABI_API cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n, const float* alpha,
                                                float* x, int incx);
MF_CUBLAS_ABI_API cublasStatus_t cublasStrsm_v2(cublasHandle_t handle, int side, int uplo,
                                                int trans, int diag, int m, int n,
                                                const float* alpha, const float* A, int lda,
                                                float* B, int ldb);
MF_CUBLAS_ABI_API cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, int side, int uplo,
                                                     int trans, int diag, int m, int n,
                                                     const float* alpha, const float* const A[],
                                                     int lda, float* const B[], int ldb,
                                                     int batchCount);

int main(void) {
  cublasHandle_t handle = NULL;
  cublasLtMatmulDesc_t lt_descriptor = NULL;
  cublasLtMatrixLayout_t lt_left_layout = NULL;
  cublasLtMatrixLayout_t lt_right_layout = NULL;
  cublasLtMatrixLayout_t lt_output_layout = NULL;
  cublasLtMatmulPreference_t lt_preference = NULL;
  cublasLtMatmulHeuristicResult_t lt_result = {0};
  cublasLtMatmulAlgo_t invalid_algorithm = {{0}};
  int lt_result_count = 0;
  cublasOperation_t lt_transpose = CUBLAS_OP_T;
  cublasOperation_t lt_no_transpose = CUBLAS_OP_N;
  cublasLtEpilogue_t lt_epilogue = CUBLASLT_EPILOGUE_BIAS;
  uint64_t lt_workspace_limit = UINT64_C(1048576);
  uint32_t lt_alignment = UINT32_C(256);
  uint32_t lt_invalid_alignment = UINT32_C(3);
  cublasLtOrder_t lt_row_order = CUBLASLT_ORDER_ROW;
  cudaStream_t stream = (cudaStream_t)(uintptr_t)UINT64_C(0x53545201);
  cudaStream_t observed_stream = NULL;
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  cublasMath_t math_mode = CUBLAS_TENSOR_OP_MATH;
  int version = 0;
  int property = 0;
  float alpha = 1.0F;
  float beta = 0.0F;
  float beta_one = 1.0F;
  float unsupported_alpha = 2.0F;
  float unsupported_beta = 2.0F;
  const float* left = (const float*)(uintptr_t)UINT64_C(0x10000000);
  const float* right = (const float*)(uintptr_t)UINT64_C(0x10000200);
  float* output = (float*)(uintptr_t)UINT64_C(0x10000400);
  const float* bias = (const float*)(uintptr_t)UINT64_C(0x10000600);
  void* workspace = (void*)(uintptr_t)UINT64_C(0x10201000);

  if (mf_cublas_provider_bootstrap_abi_version() != UINT32_C(1) ||
      cublasCreate_v2(NULL) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasCreate_v2(&handle) != CUBLAS_STATUS_SUCCESS || handle == NULL ||
      cublasGetVersion_v2(handle, &version) != CUBLAS_STATUS_SUCCESS ||
      version != MF_CUBLAS_VERSION ||
      cublasGetProperty(MF_CUBLAS_LIBRARY_PROPERTY_MAJOR, &property) != CUBLAS_STATUS_SUCCESS ||
      property != 12 || cublasGetCudartVersion() != (size_t)MF_CUBLAS_CUDART_VERSION ||
      cublasSetStream_v2(handle, stream) != CUBLAS_STATUS_SUCCESS ||
      cublasGetStream_v2(handle, &observed_stream) != CUBLAS_STATUS_SUCCESS ||
      observed_stream != stream ||
      cublasSetWorkspace_v2(handle, workspace, 8519680U) != CUBLAS_STATUS_SUCCESS ||
      cublasGetPointerMode_v2(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS ||
      pointer_mode != CUBLAS_POINTER_MODE_HOST ||
      cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
      cublasGetMathMode(handle, &math_mode) != CUBLAS_STATUS_SUCCESS ||
      math_mode != CUBLAS_DEFAULT_MATH ||
      cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha, left, 2, right, 2, &beta,
                     output, 2) != CUBLAS_STATUS_SUCCESS ||
      cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha, left, 2, right, 2,
                     &beta_one, output, 2) != CUBLAS_STATUS_SUCCESS ||
      cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &unsupported_alpha, left, 2, right,
                     2, &beta, output, 2) != CUBLAS_STATUS_NOT_SUPPORTED ||
      cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha, left, 2, right, 2,
                     &unsupported_beta, output, 2) != CUBLAS_STATUS_NOT_SUPPORTED ||
      cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
      cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2,
                     (const float*)(uintptr_t)UINT64_C(0x30000014), left, 2, right, 2,
                     (const float*)(uintptr_t)UINT64_C(0x3000000c), output, 2) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha, left, 2, right, 2, &beta,
                     output, 2) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasDestroy_v2(handle) != CUBLAS_STATUS_SUCCESS ||
      cublasDestroy_v2(handle) != CUBLAS_STATUS_NOT_INITIALIZED ||
      cublasGetVersion_v2(handle, &version) != CUBLAS_STATUS_NOT_INITIALIZED) {
    return 1;
  }
  if (cublasCreate_v2(&handle) != CUBLAS_STATUS_SUCCESS) {
    return 2;
  }
  if (sizeof(cublasLtMatmulAlgo_t) != 64U ||
      sizeof(cublasLtMatmulHeuristicResult_t) != 96U) {
    return 3;
  }
  if (cublasLtMatmulDescCreate(NULL, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_INVALID_VALUE ||
      cublasLtMatmulDescCreate(&lt_descriptor, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lt_left_layout, CUDA_R_32F, 2U, 2U, 2) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lt_right_layout, CUDA_R_32F, 2U, 2U, 2) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lt_output_layout, CUDA_R_32F, 2U, 2U, 2) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&lt_preference) != CUBLAS_STATUS_SUCCESS) {
    return 4;
  }
  if (cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_TRANSA,
                                     &lt_transpose, sizeof(lt_transpose)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_TRANSB,
                                     &lt_no_transpose, sizeof(lt_no_transpose)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                     &lt_epilogue, sizeof(lt_epilogue)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                     &bias, sizeof(bias)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(
          lt_preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
          &lt_workspace_limit, sizeof(lt_workspace_limit)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(
          lt_preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
          &lt_alignment, sizeof(lt_alignment)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(
          lt_preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
          &lt_alignment, sizeof(lt_alignment)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(
          lt_preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
          &lt_alignment, sizeof(lt_alignment)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(
          lt_preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
          &lt_alignment, sizeof(lt_alignment)) != CUBLAS_STATUS_SUCCESS) {
    return 5;
  }
  if (cublasLtMatmulAlgoGetHeuristic(
          (cublasLtHandle_t)(void*)handle, lt_descriptor, lt_left_layout,
          lt_right_layout, lt_output_layout, lt_output_layout, lt_preference,
          1, &lt_result, &lt_result_count) != CUBLAS_STATUS_SUCCESS ||
      lt_result_count != 1 || lt_result.state != CUBLAS_STATUS_SUCCESS ||
      lt_result.workspaceSize != 0U) {
    return 6;
  }
  if (cublasLtMatmul((cublasLtHandle_t)(void*)handle, lt_descriptor, &alpha,
                     left, lt_left_layout, right, lt_right_layout, &beta,
                     output, lt_output_layout, output, lt_output_layout,
                     &lt_result.algo, workspace, (size_t)lt_workspace_limit,
                     stream) != CUBLAS_STATUS_SUCCESS) {
    return 7;
  }
  if (cublasLtMatmul((cublasLtHandle_t)(void*)handle, lt_descriptor, &alpha,
                     left, lt_left_layout, right, lt_right_layout, &beta_one,
                     output, lt_output_layout, output, lt_output_layout,
                     &lt_result.algo, workspace, (size_t)lt_workspace_limit,
                     stream) != CUBLAS_STATUS_NOT_SUPPORTED ||
      cublasLtMatmul((cublasLtHandle_t)(void*)handle, lt_descriptor, &alpha,
                     left, lt_left_layout, right, lt_right_layout, &beta,
                     output, lt_output_layout, output, lt_output_layout,
                     &invalid_algorithm, workspace, (size_t)lt_workspace_limit,
                     stream) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_TRANSA,
                                     &lt_transpose, 1U) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasLtMatrixLayoutSetAttribute(lt_left_layout,
                                       CUBLASLT_MATRIX_LAYOUT_ORDER,
                                       &(cublasLtOrder_t){(cublasLtOrder_t)99},
                                       sizeof(lt_row_order)) !=
          CUBLAS_STATUS_NOT_SUPPORTED ||
      cublasLtMatmulPreferenceSetAttribute(
          lt_preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
          &lt_invalid_alignment, sizeof(lt_invalid_alignment)) !=
          CUBLAS_STATUS_INVALID_VALUE ||
      cublasLtMatmulAlgoGetHeuristic(
          (cublasLtHandle_t)(void*)handle, lt_descriptor, lt_left_layout,
          lt_right_layout, lt_output_layout, lt_output_layout, lt_preference,
          0, &lt_result, &lt_result_count) != CUBLAS_STATUS_INVALID_VALUE) {
    return 8;
  }
  {
    float gemv_alpha = 2.5F;
    float gemv_beta = 0.5F;
    uint32_t nan_bits = UINT32_C(0x7fc00000);
    float nan_val = 0.0F;
    (void)memcpy(&nan_val, &nan_bits, sizeof(nan_val));
    if (cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 4, &alpha, left, 3, right, 1, &beta, output, 1) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_T, 3, 4, &gemv_alpha, left, 3, right, 1, &gemv_beta,
                       output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_C, 3, 4, &gemv_alpha, left, 4, right, 1, &gemv_beta,
                       output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 4, &gemv_alpha, left, 3, right, 2, &gemv_beta,
                       output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_T, 3, 4, &gemv_alpha, left, 3, right, 2, &gemv_beta,
                       output, 2) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 0, 4, &gemv_alpha, NULL, 1, NULL, 1, &gemv_beta, NULL,
                       1) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 0, &gemv_alpha, NULL, 3, NULL, 1, &gemv_beta, NULL,
                       1) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, -1, 4, &gemv_alpha, left, 1, right, 1, &gemv_beta,
                       output, 1) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 4, &gemv_alpha, left, 2, right, 1, &gemv_beta,
                       output, 1) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 4, &gemv_alpha, left, 3, right, 0, &gemv_beta,
                       output, 1) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 4, &nan_val, left, 3, right, 1, &gemv_beta, output,
                       1) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSgemv_v2(NULL, CUBLAS_OP_N, 3, 4, &gemv_alpha, left, 3, right, 1, &gemv_beta, output,
                       1) != CUBLAS_STATUS_NOT_INITIALIZED) {
      return 10;
    }
  }
  /* Batch 117: cublasSdot_v2 (HOST + DEVICE modes, n <= 0, strided), cublasDotEx,
     cublasSgemm_v2 (m >= 4 with finite alpha/beta), cublasSgemmStridedBatched (baddbmm). */
  {
    float dot_host_res = -1.0F;
    float sgemm_alpha = 1.5F;
    float sgemm_beta = 0.5F;
    if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
        cublasSdot_v2(handle, 8, left, 1, right, 1, &dot_host_res) != CUBLAS_STATUS_SUCCESS ||
        dot_host_res != 8.5F ||
        cublasSdot_v2(handle, 5, left, 2, right, 3, &dot_host_res) != CUBLAS_STATUS_SUCCESS ||
        dot_host_res != 5.5F ||
        cublasSdot_v2(handle, 0, NULL, 1, NULL, 1, &dot_host_res) != CUBLAS_STATUS_SUCCESS ||
        dot_host_res != 0.0F ||
        cublasDotEx(handle, 6, left, CUDA_R_32F, 1, right, CUDA_R_32F, 1, &dot_host_res,
                    CUDA_R_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        dot_host_res != 6.5F ||
        cublasSdot_v2(handle, 4, left, 0, right, 1, &dot_host_res) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
        cublasSdot_v2(handle, 8, left, 1, right, 1, output) != CUBLAS_STATUS_SUCCESS ||
        cublasSdot_v2(handle, 0, NULL, 1, NULL, 1, output) != CUBLAS_STATUS_SUCCESS ||
        cublasDotEx(handle, 8, left, CUDA_R_32F, 1, right, CUDA_R_32F, 1, output, CUDA_R_32F,
                    CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &sgemm_alpha, left, 4, right, 4,
                       &sgemm_beta, output, 4) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &sgemm_alpha, left, 4,
                                  16, right, 4, 16, &sgemm_beta, output, 4, 16, 2) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &sgemm_alpha, left, 4,
                                  16, right, 4, 16, &sgemm_beta, output, 4, 16, 0) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &sgemm_alpha, left, 4,
                                  16, right, 4, 16, &sgemm_beta, output, 4, 16, -1) !=
            CUBLAS_STATUS_INVALID_VALUE ||
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &sgemm_alpha, left, CUDA_R_16F, 4,
                     right, CUDA_R_16F, 4, &sgemm_beta, output, CUDA_R_16F, 4, CUBLAS_COMPUTE_32F,
                     invalid_algorithm) != CUBLAS_STATUS_SUCCESS) {
      return 11;
    }
    cublasLtEpilogue_t ep_relu_bias = CUBLASLT_EPILOGUE_RELU_BIAS;
    cublasLtEpilogue_t ep_gelu_bias = (cublasLtEpilogue_t)36;
    if (cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                       &ep_relu_bias, sizeof(ep_relu_bias)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmul((cublasLtHandle_t)handle, lt_descriptor, &alpha, left, lt_left_layout, right,
                       lt_right_layout, &beta, output, lt_output_layout, output,
                       lt_output_layout, &lt_result.algo, NULL, 0U, stream) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(lt_descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                       &ep_gelu_bias, sizeof(ep_gelu_bias)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmul((cublasLtHandle_t)handle, lt_descriptor, &alpha, left, lt_left_layout, right,
                       lt_right_layout, &beta, output, lt_output_layout, output,
                       lt_output_layout, &lt_result.algo, NULL, 0U, stream) !=
            CUBLAS_STATUS_SUCCESS) {
      return 12;
    }
  }
  /* Batch 118: cublasSgemmBatched (stack & heap >64 batches, HOST + DEVICE pointer modes,
     batchCount==0, invalid args) + Level-1 BLAS (Saxpy, Scopy, Sscal, Snrm2, Sasum). */
  {
    const float* const* dev_a_arr = (const float* const*)(uintptr_t)UINT64_C(0x40000000);
    const float* const* dev_b_arr = (const float* const*)(uintptr_t)UINT64_C(0x40001000);
    float* const* dev_c_arr = (float* const*)(uintptr_t)UINT64_C(0x40002000);
    const float* dev_alpha = (const float*)(uintptr_t)UINT64_C(0x30000000);
    const float* dev_beta = (const float*)(uintptr_t)UINT64_C(0x30000004);
    const float* dev_scale = (const float*)(uintptr_t)UINT64_C(0x30000008);
    float h_alpha = 1.5F;
    float h_beta = 0.5F;
    float h_zero = 0.0F;
    float h_one = 1.0F;
    float res_nrm2 = -1.0F;
    float res_asum = -1.0F;
    if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &h_alpha, dev_a_arr, 4,
                           dev_b_arr, 4, &h_beta, dev_c_arr, 4, 3) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, 4, 4, 4, &h_alpha, dev_a_arr, 4,
                           dev_b_arr, 4, &h_beta, dev_c_arr, 4, 70) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &h_alpha, NULL, 4, NULL, 4,
                           &h_beta, NULL, 4, 0) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &h_alpha, dev_a_arr, 4,
                           dev_b_arr, 4, &h_beta, dev_c_arr, 4, -1) !=
            CUBLAS_STATUS_INVALID_VALUE ||
        cublasSgemmBatched(NULL, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &h_alpha, dev_a_arr, 4,
                           dev_b_arr, 4, &h_beta, dev_c_arr, 4, 2) !=
            CUBLAS_STATUS_NOT_INITIALIZED ||
        cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, dev_alpha, dev_a_arr, 4,
                           dev_b_arr, 4, dev_beta, dev_c_arr, 4, 2) != CUBLAS_STATUS_SUCCESS) {
      return 13;
    }
    if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 8, &h_alpha, left, 1, output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 6, &h_alpha, left, 2, output, 3) != CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 8, &h_zero, left, 1, output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 0, &h_alpha, NULL, 1, NULL, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 8, &h_alpha, left, 0, output, 1) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasScopy_v2(handle, 8, left, 1, output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasScopy_v2(handle, 5, left, 2, output, 3) != CUBLAS_STATUS_SUCCESS ||
        cublasScopy_v2(handle, 0, NULL, 1, NULL, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasScopy_v2(handle, 5, left, 1, output, 0) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSscal_v2(handle, 8, &h_alpha, output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSscal_v2(handle, 5, &h_alpha, output, 2) != CUBLAS_STATUS_SUCCESS ||
        cublasSscal_v2(handle, 8, &h_one, output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSscal_v2(handle, 0, &h_alpha, NULL, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSscal_v2(handle, 5, &h_alpha, output, 0) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSnrm2_v2(handle, 12, left, 2, &res_nrm2) != CUBLAS_STATUS_SUCCESS ||
        res_nrm2 != 12.25F ||
        cublasSnrm2_v2(handle, 0, NULL, 1, &res_nrm2) != CUBLAS_STATUS_SUCCESS ||
        res_nrm2 != 0.0F ||
        cublasSnrm2_v2(handle, 4, left, 0, &res_nrm2) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSasum_v2(handle, 10, left, 1, &res_asum) != CUBLAS_STATUS_SUCCESS ||
        res_asum != 10.75F ||
        cublasSasum_v2(handle, 0, NULL, 1, &res_asum) != CUBLAS_STATUS_SUCCESS ||
        res_asum != 0.0F ||
        cublasSasum_v2(handle, 4, left, 0, &res_asum) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 8, dev_scale, left, 1, output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSscal_v2(handle, 8, dev_scale, output, 2) != CUBLAS_STATUS_SUCCESS ||
        cublasSnrm2_v2(handle, 8, left, 1, output) != CUBLAS_STATUS_SUCCESS ||
        cublasSnrm2_v2(handle, 0, NULL, 1, output) != CUBLAS_STATUS_SUCCESS ||
        cublasSasum_v2(handle, 8, left, 2, output) != CUBLAS_STATUS_SUCCESS ||
        cublasSasum_v2(handle, 0, NULL, 1, output) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
      return 14;
    }
  }
  /* Batch 119: strided batched arbitrary alpha (single-launch), LtMatmul ORDER_ROW + C!=D +
     batch_count>1 + arbitrary alpha/beta, and DEVICE pointer mode across GEMM/GEMV/LtMatmul. */
  {
    const float* dev_alpha_f32 = (const float*)(uintptr_t)UINT64_C(0x30000000); /* 1.5f */
    const float* dev_beta_f32 = (const float*)(uintptr_t)UINT64_C(0x30000004);  /* 0.5f */
    const float* dev_zero_f32 = (const float*)(uintptr_t)UINT64_C(0x3000000c);  /* 0.0f */
    const void* dev_alpha_f16 = (const void*)(uintptr_t)UINT64_C(0x30000010);   /* 1.5h */
    const void* dev_beta_f16 = (const void*)(uintptr_t)UINT64_C(0x30000012);    /* 0.5h */
    const void* dev_zero_f16 = (const void*)(uintptr_t)UINT64_C(0x30000018);    /* 0.0h */
    float arb_alpha = 2.5F;
    float arb_beta = 0.25F;
    float zero_beta = 0.0F;
    uint16_t h16_alpha = UINT16_C(0x4100); /* 2.5h */
    uint16_t h16_zero = UINT16_C(0x0000);
    cublasLtMatmulAlgo_t dummy_algo;
    (void)memset(&dummy_algo, 0, sizeof(dummy_algo));
    /* Single-launch strided batched with arbitrary alpha != 1.0 (f32 and f16). */
    if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &arb_alpha, left, 4,
                                  16, right, 4, 16, &zero_beta, output, 4, 16, 3) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, 4, 4, 4, &h16_alpha, left,
                                   CUDA_R_16F, 4, 16, right, CUDA_R_16F, 4, 16, &h16_zero, output,
                                   CUDA_R_16F, 4, 16, 3, CUBLAS_COMPUTE_16F, dummy_algo) !=
            CUBLAS_STATUS_SUCCESS) {
      return 15;
    }
    /* CUBLAS_POINTER_MODE_DEVICE across Sgemm_v2, Hgemm, GemmEx, Sgemv_v2, StridedBatched. */
    if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, dev_alpha_f32, left, 4, right, 4,
                       dev_beta_f32, output, 4) != CUBLAS_STATUS_SUCCESS ||
        cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, dev_alpha_f16, left, 4, right, 4,
                    dev_beta_f16, output, 4) != CUBLAS_STATUS_SUCCESS ||
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, dev_alpha_f32, left, CUDA_R_16F, 4,
                     right, CUDA_R_16F, 4, dev_beta_f32, output, CUDA_R_16F, 4, CUBLAS_COMPUTE_32F,
                     dummy_algo) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemv_v2(handle, CUBLAS_OP_N, 4, 4, dev_alpha_f32, left, 4, right, 1, dev_beta_f32,
                       output, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, dev_alpha_f32, left, 4,
                                  16, right, 4, 16, dev_zero_f32, output, 4, 16, 2) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, dev_alpha_f16, left,
                                   CUDA_R_16F, 4, 16, right, CUDA_R_16F, 4, 16, dev_zero_f16,
                                   output, CUDA_R_16F, 4, 16, 2, CUBLAS_COMPUTE_16F, dummy_algo) !=
            CUBLAS_STATUS_SUCCESS) {
      return 16;
    }
    /* cublasLtMatmul: ORDER_ROW, C != D when beta == 0, batch_count > 1, arbitrary alpha/beta,
       and DEVICE pointer mode. */
    {
      cublasLtMatmulDesc_t row_desc = NULL;
      cublasLtMatrixLayout_t row_a = NULL;
      cublasLtMatrixLayout_t row_b = NULL;
      cublasLtMatrixLayout_t row_c = NULL;
      cublasLtMatrixLayout_t row_d = NULL;
      cublasLtMatmulHeuristicResult_t row_heur;
      int row_heur_count = 0;
      int32_t batch3 = 3;
      int64_t stride24 = 24;
      int64_t stride32 = 32;
      int64_t stride48 = 48;
      cublasLtEpilogue_t ep_def = CUBLASLT_EPILOGUE_DEFAULT;
      float* alt_c = (float*)(uintptr_t)UINT64_C(0x10000900);
      if (cublasLtMatmulDescCreate(&row_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescSetAttribute(row_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep_def,
                                         sizeof(ep_def)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutCreate(&row_a, CUDA_R_32F, 6U, 4U, 4) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutCreate(&row_b, CUDA_R_32F, 4U, 8U, 8) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutCreate(&row_c, CUDA_R_32F, 6U, 8U, 8) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutCreate(&row_d, CUDA_R_32F, 6U, 8U, 8) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_a, CUBLASLT_MATRIX_LAYOUT_ORDER, &lt_row_order,
                                           sizeof(lt_row_order)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_b, CUBLASLT_MATRIX_LAYOUT_ORDER, &lt_row_order,
                                           sizeof(lt_row_order)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_c, CUBLASLT_MATRIX_LAYOUT_ORDER, &lt_row_order,
                                           sizeof(lt_row_order)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_d, CUBLASLT_MATRIX_LAYOUT_ORDER, &lt_row_order,
                                           sizeof(lt_row_order)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulAlgoGetHeuristic((cublasLtHandle_t)(void*)handle, row_desc, row_a, row_b,
                                         row_c, row_d, lt_preference, 1, &row_heur,
                                         &row_heur_count) != CUBLAS_STATUS_SUCCESS ||
          row_heur_count != 1 ||
          /* DEVICE pointer mode + ORDER_ROW + C != D (beta == 0). */
          cublasLtMatmul((cublasLtHandle_t)(void*)handle, row_desc, dev_alpha_f32, left, row_a,
                         right, row_b, dev_zero_f32, alt_c, row_c, output, row_d, &row_heur.algo,
                         NULL, 0U, stream) != CUBLAS_STATUS_SUCCESS ||
          /* HOST pointer mode + ORDER_ROW + C == D + arbitrary beta != 0. */
          cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmul((cublasLtHandle_t)(void*)handle, row_desc, &arb_alpha, left, row_a, right,
                         row_b, &arb_beta, output, row_c, output, row_d, &row_heur.algo, NULL, 0U,
                         stream) != CUBLAS_STATUS_SUCCESS ||
          /* C != D with beta != 0 rejected cleanly. */
          cublasLtMatmul((cublasLtHandle_t)(void*)handle, row_desc, &arb_alpha, left, row_a, right,
                         row_b, &arb_beta, alt_c, row_c, output, row_d, &row_heur.algo, NULL, 0U,
                         stream) != CUBLAS_STATUS_NOT_SUPPORTED ||
          /* Strided batched LtMatmul (batch_count = 3, single-launch beta == 0 & loop beta != 0). */
          cublasLtMatrixLayoutSetAttribute(row_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch3,
                                           sizeof(batch3)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride24, sizeof(stride24)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch3,
                                           sizeof(batch3)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride32, sizeof(stride32)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch3,
                                           sizeof(batch3)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride48, sizeof(stride48)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch3,
                                           sizeof(batch3)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutSetAttribute(row_d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride48, sizeof(stride48)) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmul((cublasLtHandle_t)(void*)handle, row_desc, &arb_alpha, left, row_a, right,
                         row_b, &zero_beta, alt_c, row_c, output, row_d, &row_heur.algo, NULL, 0U,
                         stream) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmul((cublasLtHandle_t)(void*)handle, row_desc, &arb_alpha, left, row_a, right,
                         row_b, &arb_beta, output, row_c, output, row_d, &row_heur.algo, NULL, 0U,
                         stream) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutDestroy(row_a) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutDestroy(row_b) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutDestroy(row_c) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatrixLayoutDestroy(row_d) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulDescDestroy(row_desc) != CUBLAS_STATUS_SUCCESS) {
        return 17;
      }
    }
    /* Batch 120: decode GEMV (cublasSgemv_v2 / FP16 / BF16 M=128,N=1..4,K=64),
       FP16 64x64 small-N (M=128,N=32,K=64), and 3x3x3 SGEMM negative sentinel intact. */
    {
      float neg_zero = -0.0F;
      float s_one = 1.0F;
      float s_bad = 2.0F;
      uint16_t h_one = UINT16_C(0x3c00);
      uint16_t h_zero = UINT16_C(0x0000);
      if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
          cublasSgemv_v2(handle, CUBLAS_OP_N, 128, 64, &s_one, left, 128, right, 1, &neg_zero,
                         output, 1) != CUBLAS_STATUS_SUCCESS ||
          cublasSgemv_v2(handle, CUBLAS_OP_T, 64, 128, &arb_alpha, left, 64, right, 1, &arb_beta,
                         output, 1) != CUBLAS_STATUS_SUCCESS ||
          cublasSgemv_v2(handle, CUBLAS_OP_N, 128, 64, &s_one, left, 128, right, 2, &arb_beta,
                         output, 2) != CUBLAS_STATUS_SUCCESS ||
          cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 128, 1, 64, &h_one, left, 64, right, 64,
                      &h_zero, output, 128) != CUBLAS_STATUS_SUCCESS ||
          cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 128, 32, 64, &h_one, left, 128, right, 64,
                      &h_zero, output, 128) != CUBLAS_STATUS_SUCCESS ||
          cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 128, 4, 64, &s_one, left,
                       (cudaDataType_t)14, 64, right, (cudaDataType_t)14, 64, &zero_beta, output,
                       (cudaDataType_t)14, 128, CUBLAS_COMPUTE_32F, dummy_algo) !=
              CUBLAS_STATUS_SUCCESS ||
          /* 3x3x3 SGEMM negative sentinel with non-unit alpha MUST stay rejected. */
          cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, 3, 3, 3, &s_bad, left, 3, right, 3,
                         &zero_beta, output, 3) != CUBLAS_STATUS_NOT_SUPPORTED) {
        return 18;
      }
    }
    /* Batch 121: cublasStrsm_v2 & cublasStrsmBatched (LEFT/RIGHT, LOWER/UPPER, N/T/C,
       NON_UNIT/UNIT, HOST + DEVICE pointer modes, stack & heap >64 batches, invalid args). */
    {
      const float* const* dev_a_arr = (const float* const*)(uintptr_t)UINT64_C(0x40000000);
      float* const* dev_b_arr = (float* const*)(uintptr_t)UINT64_C(0x40001000);
      float trsm_alpha = 2.0F;
      float trsm_zero = 0.0F;
      uint32_t nan_bits = UINT32_C(0x7fc00000);
      float nan_val = 0.0F;
      (void)memcpy(&nan_val, &nan_bits, sizeof(nan_val));
      if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 0, 4, 8, &trsm_alpha, left, 4, output, 4) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 0, 1, CUBLAS_OP_T, 1, 6, 3, &trsm_alpha, left, 8, output, 6) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 1, 0, CUBLAS_OP_C, 0, 130, 5, &trsm_alpha, left, 5, output,
                         130) != CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 1, 1, CUBLAS_OP_N, 1, 4, 4, &trsm_zero, left, 4, output, 4) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 0, 0, 4, &trsm_alpha, NULL, 1, NULL, 1) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 0, 4, 0, &trsm_alpha, NULL, 4, NULL, 4) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 2, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, left, 4, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 0, 2, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, left, 4, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 0, 0, 3, 0, 4, 4, &trsm_alpha, left, 4, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 2, 4, 4, &trsm_alpha, left, 4, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, left, 3, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 1, 0, CUBLAS_OP_N, 0, 4, 6, &trsm_alpha, left, 5, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, left, 4, output, 3) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(handle, 0, 0, CUBLAS_OP_N, 0, 4, 4, &nan_val, left, 4, output, 4) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsm_v2(NULL, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, left, 4, output, 4) !=
              CUBLAS_STATUS_NOT_INITIALIZED ||
          cublasStrsmBatched(handle, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, dev_a_arr, 4,
                             dev_b_arr, 4, 3) != CUBLAS_STATUS_SUCCESS ||
          cublasStrsmBatched(handle, 1, 1, CUBLAS_OP_T, 1, 4, 6, &trsm_alpha, dev_a_arr, 6,
                             dev_b_arr, 4, 70) != CUBLAS_STATUS_SUCCESS ||
          cublasStrsmBatched(handle, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, NULL, 4, NULL, 4,
                             0) != CUBLAS_STATUS_SUCCESS ||
          cublasStrsmBatched(handle, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, dev_a_arr, 4,
                             dev_b_arr, 4, -1) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasStrsmBatched(NULL, 0, 0, CUBLAS_OP_N, 0, 4, 4, &trsm_alpha, dev_a_arr, 4,
                             dev_b_arr, 4, 2) != CUBLAS_STATUS_NOT_INITIALIZED ||
          cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
          cublasStrsm_v2(handle, 0, 1, CUBLAS_OP_N, 0, 4, 4, dev_alpha_f32, left, 4, output, 4) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasStrsmBatched(handle, 0, 0, CUBLAS_OP_T, 1, 4, 4, dev_alpha_f32, dev_a_arr, 4,
                             dev_b_arr, 4, 2) != CUBLAS_STATUS_SUCCESS ||
          cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
        return 19;
      }
    }
  }
  if (cublasLtMatmulPreferenceDestroy(lt_preference) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceDestroy(lt_preference) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasLtMatrixLayoutDestroy(lt_left_layout) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutDestroy(lt_left_layout) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasLtMatrixLayoutDestroy(lt_right_layout) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutDestroy(lt_output_layout) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescDestroy(lt_descriptor) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescDestroy(lt_descriptor) != CUBLAS_STATUS_INVALID_VALUE ||
      cublasDestroy_v2(handle) != CUBLAS_STATUS_SUCCESS) {
    return 9;
  }
  return 0;
}

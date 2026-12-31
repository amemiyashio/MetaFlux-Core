#include "metaflux/adapters/cuda/cublas/abi.h"
#include "metaflux/adapters/cuda/cublas/provider.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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
MF_CUBLAS_ABI_API cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float* const A[],
                                                     int lda, int* P, int* info, int batchSize);
MF_CUBLAS_ABI_API cublasStatus_t cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans,
                                                     int n, int nrhs, const float* const A[],
                                                     int lda, const int* devIpiv, float* const B[],
                                                     int ldb, int* info, int batchSize);
MF_CUBLAS_ABI_API cublasStatus_t cublasSgeqrfBatched(cublasHandle_t handle, int m, int n,
                                                     float* const A[], int lda, float* const Tau[],
                                                     int* info, int batchSize);
MF_CUBLAS_ABI_API cublasStatus_t cublasSgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                                                    int m, int n, int nrhs, float* const A[],
                                                    int lda, float* const C[], int ldc, int* info,
                                                    int* devInfoArray, int batchSize);

typedef int cusolverStatus_t;
typedef struct cusolverDnContext* cusolverDnHandle_t;
typedef struct cusolverDnParams* cusolverDnParams_t;
typedef struct syevjInfo* syevjInfo_t;
typedef struct gesvdjInfo* gesvdjInfo_t;

enum {
  TEST_CUSOLVER_SUCCESS = 0,
  TEST_CUSOLVER_NOT_INITIALIZED = 1,
  TEST_CUSOLVER_INVALID_VALUE = 3,
  TEST_CUSOLVER_NOT_SUPPORTED = 9
};

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* handle);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t handle);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t handle,
                                                       cudaStream_t streamId);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t handle,
                                                       cudaStream_t* streamId);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* params);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t params);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjSetTolerance(syevjInfo_t info, double tolerance);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjSetMaxSweeps(syevjInfo_t info, int max_sweeps);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjSetSortEig(syevjInfo_t info, int sort_eig);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjGetSweeps(cusolverDnHandle_t handle,
                                                             syevjInfo_t info, int* executed);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjGetResidual(cusolverDnHandle_t handle,
                                                               syevjInfo_t info, double* residual);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreateGesvdjInfo(gesvdjInfo_t* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroyGesvdjInfo(gesvdjInfo_t info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjSetTolerance(gesvdjInfo_t info,
                                                                 double tolerance);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo_t info, int max_sweeps);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjSetSortEig(gesvdjInfo_t info, int sort_eig);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjGetSweeps(cusolverDnHandle_t handle,
                                                              gesvdjInfo_t info, int* executed);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjGetResidual(cusolverDnHandle_t handle,
                                                                gesvdjInfo_t info,
                                                                double* residual);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrf_bufferSize(cusolverDnHandle_t handle, int uplo,
                                                               int n, float* A, int lda,
                                                               int* Lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrf(cusolverDnHandle_t handle, int uplo, int n,
                                                    float* A, int lda, float* Workspace, int Lwork,
                                                    int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrfBatched(cusolverDnHandle_t handle, int uplo,
                                                           int n, float* Aarray[], int lda,
                                                           int* infoArray, int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrs(cusolverDnHandle_t handle, int uplo, int n,
                                                    int nrhs, const float* A, int lda, float* B,
                                                    int ldb, int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrsBatched(cusolverDnHandle_t handle, int uplo,
                                                           int n, int nrhs, float* A[], int lda,
                                                           float* B[], int ldb, int* d_info,
                                                           int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXpotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int uplo, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXpotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int uplo, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t computeType,
    void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
    size_t workspaceInBytesOnHost, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXpotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int uplo, int64_t n, int64_t nrhs,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeB, void* B,
    int64_t ldb, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgetrf_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, float* A, int lda,
                                                               int* Lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgetrf(cusolverDnHandle_t handle, int m, int n,
                                                    float* A, int lda, float* Workspace,
                                                    int* devIpiv, int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgetrs(cusolverDnHandle_t handle,
                                                    cublasOperation_t trans, int n, int nrhs,
                                                    const float* A, int lda, const int* devIpiv,
                                                    float* B, int ldb, int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgetrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgetrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, int64_t* ipiv, cudaDataType_t computeType,
    void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
    size_t workspaceInBytesOnHost, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgetrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans, int64_t n,
    int64_t nrhs, cudaDataType_t dataTypeA, const void* A, int64_t lda, const int64_t* ipiv,
    cudaDataType_t dataTypeB, void* B, int64_t ldb, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgeqrf_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, float* A, int lda,
                                                               int* lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgeqrf(cusolverDnHandle_t handle, int m, int n,
                                                    float* A, int lda, float* TAU, float* Workspace,
                                                    int Lwork, int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgeqrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeTau,
    const void* tau, cudaDataType_t computeType, size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgeqrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t dataTypeTau, void* tau,
    cudaDataType_t computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
    void* bufferOnHost, size_t workspaceInBytesOnHost, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSorgqr_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, int k, const float* A,
                                                               int lda, const float* tau,
                                                               int* lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSorgqr(cusolverDnHandle_t handle, int m, int n, int k,
                                                    float* A, int lda, const float* tau,
                                                    float* work, int lwork, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSormqr_bufferSize(
    cusolverDnHandle_t handle, int side, cublasOperation_t trans, int m, int n, int k,
    const float* A, int lda, const float* tau, const float* C, int ldc, int* lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSormqr(cusolverDnHandle_t handle, int side,
                                                    cublasOperation_t trans, int m, int n, int k,
                                                    const float* A, int lda, const float* tau,
                                                    float* C, int ldc, float* work, int lwork,
                                                    int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevd_bufferSize(cusolverDnHandle_t handle, int jobz,
                                                               int uplo, int n, const float* A,
                                                               int lda, const float* W, int* lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevd(cusolverDnHandle_t handle, int jobz, int uplo,
                                                    int n, float* A, int lda, float* W, float* work,
                                                    int lwork, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int jobz, int uplo, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeW, const void* W,
    cudaDataType_t computeType, size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevd(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int jobz, int uplo, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t dataTypeW, void* W,
    cudaDataType_t computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
    void* bufferOnHost, size_t workspaceInBytesOnHost, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevj_bufferSize(cusolverDnHandle_t handle, int jobz,
                                                               int uplo, int n, const float* A,
                                                               int lda, const float* W, int* lwork,
                                                               syevjInfo_t params);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevj(cusolverDnHandle_t handle, int jobz, int uplo,
                                                    int n, float* A, int lda, float* W, float* work,
                                                    int lwork, int* info, syevjInfo_t params);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevjBatched_bufferSize(
    cusolverDnHandle_t handle, int jobz, int uplo, int n, const float* A, int lda, const float* W,
    int* lwork, syevjInfo_t params, int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevjBatched(cusolverDnHandle_t handle, int jobz,
                                                           int uplo, int n, float* A, int lda,
                                                           float* W, float* work, int lwork,
                                                           int* info, syevjInfo_t params,
                                                           int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int jobz, int uplo, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeW, const void* W,
    cudaDataType_t computeType, size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost,
    int64_t batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevBatched(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int jobz, int uplo, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t dataTypeW, void* W,
    cudaDataType_t computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
    void* bufferOnHost, size_t workspaceInBytesOnHost, int* info, int64_t batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvd_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, int* lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvd(cusolverDnHandle_t handle, signed char jobu,
                                                    signed char jobvt, int m, int n, float* A,
                                                    int lda, float* S, float* U, int ldu, float* VT,
                                                    int ldvt, float* work, int lwork, float* rwork,
                                                    int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdj_bufferSize(
    cusolverDnHandle_t handle, int jobz, int econ, int m, int n, const float* A, int lda,
    const float* S, const float* U, int ldu, const float* V, int ldv, int* lwork,
    gesvdjInfo_t params);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdj(cusolverDnHandle_t handle, int jobz, int econ,
                                                     int m, int n, float* A, int lda, float* S,
                                                     float* U, int ldu, float* V, int ldv,
                                                     float* work, int lwork, int* info,
                                                     gesvdjInfo_t params);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdjBatched_bufferSize(
    cusolverDnHandle_t handle, int jobz, int m, int n, const float* A, int lda, const float* S,
    const float* U, int ldu, const float* V, int ldv, int* lwork, gesvdjInfo_t params,
    int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdjBatched(cusolverDnHandle_t handle, int jobz,
                                                            int m, int n, float* A, int lda,
                                                            float* S, float* U, int ldu, float* V,
                                                            int ldv, float* work, int lwork,
                                                            int* info, gesvdjInfo_t params,
                                                            int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdaStridedBatched_bufferSize(
    cusolverDnHandle_t handle, int jobz, int rank, int m, int n, const float* d_A, int lda,
    long long int strideA, const float* d_S, long long int strideS, const float* d_U, int ldu,
    long long int strideU, const float* d_V, int ldv, long long int strideV, int* lwork,
    int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdaStridedBatched(
    cusolverDnHandle_t handle, int jobz, int rank, int m, int n, const float* d_A, int lda,
    long long int strideA, float* d_S, long long int strideS, float* d_U, int ldu,
    long long int strideU, float* d_V, int ldv, long long int strideV, float* d_work, int lwork,
    int* d_info, double* h_R_nrmF, int batchSize);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdp_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int jobz, int econ, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeS, const void* S,
    cudaDataType_t dataTypeU, const void* U, int64_t ldu, cudaDataType_t dataTypeV, const void* V,
    int64_t ldv, cudaDataType_t computeType, size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdp(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int jobz, int econ, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t dataTypeS, void* S,
    cudaDataType_t dataTypeU, void* U, int64_t ldu, cudaDataType_t dataTypeV, void* V, int64_t ldv,
    cudaDataType_t computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
    void* bufferOnHost, size_t workspaceInBytesOnHost, int* info, double* h_err_sigma);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsytrf_bufferSize(cusolverDnHandle_t handle, int n,
                                                               float* A, int lda, int* lwork);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsytrf(cusolverDnHandle_t handle, int uplo, int n,
                                                    float* A, int lda, int* ipiv, float* work,
                                                    int lwork, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsytrs_bufferSize(
    cusolverDnHandle_t handle, int uplo, int64_t n, int64_t nrhs, cudaDataType_t dataTypeA,
    const void* A, int64_t lda, const int64_t* ipiv, cudaDataType_t dataTypeB, void* B, int64_t ldb,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDpotrf(cusolverDnHandle_t handle, int uplo, int n,
                                                    double* A, int lda, double* Workspace,
                                                    int Lwork, int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCgeqrf(cusolverDnHandle_t handle, int m, int n,
                                                    void* A, int lda, void* TAU, void* Workspace,
                                                    int Lwork, int* devInfo);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnZgesvd(cusolverDnHandle_t handle, signed char jobu,
                                                    signed char jobvt, int m, int n, void* A,
                                                    int lda, double* S, void* U, int ldu, void* VT,
                                                    int ldvt, void* work, int lwork, double* rwork,
                                                    int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCheevd(cusolverDnHandle_t handle, int jobz, int uplo,
                                                    int n, void* A, int lda, float* W, void* work,
                                                    int lwork, int* info);
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnZungqr(cusolverDnHandle_t handle, int m, int n, int k,
                                                    void* A, int lda, const void* tau, void* work,
                                                    int lwork, int* info);

int main(int argc, char** argv) {
  (void)argc;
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
    /* Batch 122: cublasSgetrfBatched, cublasSgetrsBatched, cublasSgeqrfBatched (zero-copy
       contiguous fastpath + pack/unpack non-contiguous path + >64 batch heap path + validation). */
    {
      float* const* dev_a_noncontig = (float* const*)(uintptr_t)UINT64_C(0x40000000);
      float* const* dev_b_noncontig = (float* const*)(uintptr_t)UINT64_C(0x40001000);
      float* const* dev_a_contig = (float* const*)(uintptr_t)UINT64_C(0x40003000);
      float* const* dev_b_contig = (float* const*)(uintptr_t)UINT64_C(0x40004000);
      float* const* dev_tau_contig = (float* const*)(uintptr_t)UINT64_C(0x40005000);
      int* dev_ipiv = (int*)(uintptr_t)UINT64_C(0x10000800);
      int* dev_info = (int*)(uintptr_t)UINT64_C(0x10000c00);
      int host_info = -99;
      if (cublasSgetrfBatched(handle, 4, dev_a_contig, 4, dev_ipiv, dev_info, 3) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasSgetrfBatched(handle, 4, dev_a_noncontig, 4, dev_ipiv, dev_info, 3) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasSgetrfBatched(handle, 4, dev_a_noncontig, 4, NULL, dev_info, 2) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasSgetrfBatched(handle, 4, dev_a_contig, 4, dev_ipiv, dev_info, 70) !=
              CUBLAS_STATUS_SUCCESS ||
          cublasSgetrfBatched(handle, 4, NULL, 4, NULL, NULL, 0) != CUBLAS_STATUS_SUCCESS ||
          cublasSgetrfBatched(handle, 0, NULL, 1, NULL, NULL, 2) != CUBLAS_STATUS_SUCCESS ||
          cublasSgetrfBatched(handle, -1, dev_a_contig, 1, dev_ipiv, dev_info, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrfBatched(handle, 4, dev_a_contig, 3, dev_ipiv, dev_info, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrfBatched(handle, 4, dev_a_contig, 4, dev_ipiv, NULL, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrfBatched(NULL, 4, dev_a_contig, 4, dev_ipiv, dev_info, 2) !=
              CUBLAS_STATUS_NOT_INITIALIZED) {
        return 20;
      }
      if (cublasSgetrsBatched(handle, CUBLAS_OP_N, 4, 2, (const float* const*)dev_a_contig, 4,
                              dev_ipiv, dev_b_contig, 4, &host_info, 3) != CUBLAS_STATUS_SUCCESS ||
          host_info != 0 ||
          (host_info = -77,
           cublasSgetrsBatched(handle, CUBLAS_OP_T, 4, 2, (const float* const*)dev_a_noncontig, 4,
                               dev_ipiv, dev_b_noncontig, 4, &host_info, 3) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -55,
           cublasSgetrsBatched(handle, CUBLAS_OP_C, 4, 2, (const float* const*)dev_a_contig, 4,
                               dev_ipiv, dev_b_contig, 4, &host_info, 70) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -33,
           cublasSgetrsBatched(handle, CUBLAS_OP_N, 4, 2, NULL, 4, NULL, NULL, 4, &host_info, 0) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          cublasSgetrsBatched(handle, CUBLAS_OP_N, 4, 2, (const float* const*)dev_a_contig, 4, NULL,
                              dev_b_contig, 4, &host_info, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrsBatched(handle, CUBLAS_OP_N, 4, 2, (const float* const*)dev_a_contig, 4,
                              dev_ipiv, dev_b_contig, 4, NULL, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrsBatched(handle, (cublasOperation_t)99, 4, 2,
                              (const float* const*)dev_a_contig, 4, dev_ipiv, dev_b_contig, 4,
                              &host_info, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrsBatched(handle, CUBLAS_OP_N, 4, 2, (const float* const*)dev_a_contig, 4,
                              dev_ipiv, dev_b_contig, 3, &host_info, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgetrsBatched(NULL, CUBLAS_OP_N, 4, 2, (const float* const*)dev_a_contig, 4,
                              dev_ipiv, dev_b_contig, 4, &host_info, 2) !=
              CUBLAS_STATUS_NOT_INITIALIZED) {
        return 21;
      }
      if ((host_info = -99,
           cublasSgeqrfBatched(handle, 4, 4, dev_a_contig, 4, dev_tau_contig, &host_info, 3) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -88,
           cublasSgeqrfBatched(handle, 6, 4, dev_a_noncontig, 6, dev_b_noncontig, &host_info, 3) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -77,
           cublasSgeqrfBatched(handle, 3, 5, dev_a_noncontig, 4, dev_b_noncontig, &host_info, 70) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -66,
           cublasSgeqrfBatched(handle, 4, 4, NULL, 4, NULL, &host_info, 0) !=
               CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          cublasSgeqrfBatched(handle, 4, 4, dev_a_contig, 3, dev_tau_contig, &host_info, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgeqrfBatched(handle, 4, 4, dev_a_contig, 4, NULL, &host_info, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgeqrfBatched(handle, 4, 4, dev_a_contig, 4, dev_tau_contig, NULL, 2) !=
              CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgeqrfBatched(NULL, 4, 4, dev_a_contig, 4, dev_tau_contig, &host_info, 2) !=
              CUBLAS_STATUS_NOT_INITIALIZED) {
        return 22;
      }
    }
    /* Batch 122 libcublas.so.12 exports: cublasSswap_v2, cublasIsamax_v2, cublasIsamin_v2,
       cublas{Set,Get}{Vector,Matrix}Async (contiguous & strided roundtrips + lazy async driver). */
    {
      char lib_path[4096];
      void* cublas_dl = NULL;
      if (argv != NULL && argv[0] != NULL) {
        const char* slash = strrchr(argv[0], '/');
        if (slash != NULL) {
          const size_t dir_len = (size_t)(slash - argv[0]);
          if (dir_len + 32U < sizeof(lib_path)) {
            (void)memcpy(lib_path, argv[0], dir_len);
            (void)snprintf(lib_path + dir_len, sizeof(lib_path) - dir_len, "/../libcublas.so.12");
            cublas_dl = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
          }
        }
      }
      if (cublas_dl == NULL) {
        cublas_dl = dlopen("../libcublas.so.12", RTLD_NOW | RTLD_LOCAL);
      }
      if (cublas_dl == NULL) {
        return 23;
      }
      typedef cublasStatus_t (*fn_create)(cublasHandle_t*);
      typedef cublasStatus_t (*fn_destroy)(cublasHandle_t);
      typedef cublasStatus_t (*fn_set_pm)(cublasHandle_t, cublasPointerMode_t);
      typedef cublasStatus_t (*fn_sswap)(cublasHandle_t, int, float*, int, float*, int);
      typedef cublasStatus_t (*fn_isamax)(cublasHandle_t, int, const float*, int, int*);
      typedef cublasStatus_t (*fn_vec_async)(int, int, const void*, int, void*, int, cudaStream_t);
      typedef cublasStatus_t (*fn_mat_async)(int, int, int, const void*, int, void*, int,
                                             cudaStream_t);
      fn_create p_create = NULL;
      fn_destroy p_destroy = NULL;
      fn_set_pm p_set_pm = NULL;
      fn_sswap p_sswap = NULL;
      fn_isamax p_isamax = NULL;
      fn_isamax p_isamin = NULL;
      fn_vec_async p_set_vec = NULL;
      fn_vec_async p_get_vec = NULL;
      fn_mat_async p_set_mat = NULL;
      fn_mat_async p_get_mat = NULL;
      {
        void* sym = dlsym(cublas_dl, "cublasCreate_v2");
        (void)memcpy(&p_create, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasDestroy_v2");
        (void)memcpy(&p_destroy, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasSetPointerMode_v2");
        (void)memcpy(&p_set_pm, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasSswap_v2");
        (void)memcpy(&p_sswap, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasIsamax_v2");
        (void)memcpy(&p_isamax, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasIsamin_v2");
        (void)memcpy(&p_isamin, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasSetVectorAsync");
        (void)memcpy(&p_set_vec, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasGetVectorAsync");
        (void)memcpy(&p_get_vec, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasSetMatrixAsync");
        (void)memcpy(&p_set_mat, &sym, sizeof(sym));
        sym = dlsym(cublas_dl, "cublasGetMatrixAsync");
        (void)memcpy(&p_get_mat, &sym, sizeof(sym));
      }
      if (p_create == NULL || p_destroy == NULL || p_set_pm == NULL || p_sswap == NULL ||
          p_isamax == NULL || p_isamin == NULL || p_set_vec == NULL || p_get_vec == NULL ||
          p_set_mat == NULL || p_get_mat == NULL) {
        (void)dlclose(cublas_dl);
        return 24;
      }
      /* Test Set/GetVectorAsync & Set/GetMatrixAsync BEFORE any handle exists (lazy driver). */
      {
        float h_src_v[8] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F};
        float h_dst_v[8] = {0};
        float h_dst_vs[12] = {0};
        void* dev_buf = (void*)(uintptr_t)UINT64_C(0x50000000);
        void* dev_mat = (void*)(uintptr_t)UINT64_C(0x50000200);
        /* Contiguous vector roundtrip */
        if (p_set_vec(4, (int)sizeof(float), h_src_v, 1, dev_buf, 1, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            p_get_vec(4, (int)sizeof(float), dev_buf, 1, h_dst_v, 1, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            h_dst_v[0] != 1.0F || h_dst_v[1] != 2.0F || h_dst_v[2] != 3.0F || h_dst_v[3] != 4.0F) {
          (void)dlclose(cublas_dl);
          return 25;
        }
        /* Strided vector roundtrip: src incx=2 {1,3,5,7} -> dev incy=3 -> dst incx=3, incy=2 */
        if (p_set_vec(4, (int)sizeof(float), h_src_v, 2, dev_buf, 3, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            p_get_vec(4, (int)sizeof(float), dev_buf, 3, h_dst_vs, 2, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            h_dst_vs[0] != 1.0F || h_dst_vs[2] != 3.0F || h_dst_vs[4] != 5.0F ||
            h_dst_vs[6] != 7.0F ||
            p_set_vec(0, 4, NULL, 1, NULL, 1, stream) != CUBLAS_STATUS_SUCCESS ||
            p_set_vec(-1, 4, h_src_v, 1, dev_buf, 1, stream) != CUBLAS_STATUS_INVALID_VALUE ||
            p_get_vec(4, 0, dev_buf, 1, h_dst_v, 1, stream) != CUBLAS_STATUS_INVALID_VALUE ||
            p_get_vec(4, 4, dev_buf, 0, h_dst_v, 1, stream) != CUBLAS_STATUS_INVALID_VALUE) {
          (void)dlclose(cublas_dl);
          return 26;
        }
        /* Contiguous & strided matrix roundtrip (rows=2, cols=3, lda=3 -> ldb=4 -> dst ldb=3) */
        {
          float h_mat_src[9] = {10.0F, 20.0F, -1.0F, 30.0F, 40.0F, -2.0F, 50.0F, 60.0F, -3.0F};
          float h_mat_dst[9] = {0};
          float h_mat_c[6] = {0};
          if (p_set_mat(2, 3, (int)sizeof(float), h_mat_src, 3, dev_mat, 4, stream) !=
                  CUBLAS_STATUS_SUCCESS ||
              p_get_mat(2, 3, (int)sizeof(float), dev_mat, 4, h_mat_dst, 3, stream) !=
                  CUBLAS_STATUS_SUCCESS ||
              h_mat_dst[0] != 10.0F || h_mat_dst[1] != 20.0F || h_mat_dst[3] != 30.0F ||
              h_mat_dst[4] != 40.0F || h_mat_dst[6] != 50.0F || h_mat_dst[7] != 60.0F ||
              p_set_mat(2, 3, (int)sizeof(float), h_mat_src, 2, dev_mat, 2, stream) !=
                  CUBLAS_STATUS_SUCCESS ||
              p_get_mat(2, 3, (int)sizeof(float), dev_mat, 2, h_mat_c, 2, stream) !=
                  CUBLAS_STATUS_SUCCESS ||
              h_mat_c[0] != 10.0F || h_mat_c[5] != -2.0F ||
              p_set_mat(0, 3, 4, NULL, 1, NULL, 1, stream) != CUBLAS_STATUS_SUCCESS ||
              p_get_mat(2, 0, 4, NULL, 2, NULL, 2, stream) != CUBLAS_STATUS_SUCCESS ||
              p_set_mat(3, 2, 4, h_mat_src, 2, dev_mat, 3, stream) != CUBLAS_STATUS_INVALID_VALUE ||
              p_get_mat(3, 2, 4, dev_mat, 3, h_mat_dst, 2, stream) != CUBLAS_STATUS_INVALID_VALUE) {
            (void)dlclose(cublas_dl);
            return 27;
          }
        }
      }
      {
        cublasHandle_t dl_handle = NULL;
        int idx_res = -1;
        int* dev_idx = (int*)(uintptr_t)UINT64_C(0x50000400);
        int readback_idx = -1;
        if (p_create(&dl_handle) != CUBLAS_STATUS_SUCCESS ||
            p_sswap(dl_handle, 65, output, 1, (float*)(uintptr_t)UINT64_C(0x10000000), 1) !=
                CUBLAS_STATUS_SUCCESS ||
            p_sswap(dl_handle, 16, output, 2, (float*)(uintptr_t)UINT64_C(0x10000000), 3) !=
                CUBLAS_STATUS_SUCCESS ||
            p_sswap(dl_handle, 8, output, 1, output, 1) != CUBLAS_STATUS_SUCCESS ||
            p_sswap(dl_handle, 0, NULL, 1, NULL, 1) != CUBLAS_STATUS_SUCCESS ||
            p_sswap(dl_handle, 8, output, 0, (float*)(uintptr_t)UINT64_C(0x10000000), 1) !=
                CUBLAS_STATUS_INVALID_VALUE ||
            p_sswap(NULL, 8, output, 1, (float*)(uintptr_t)UINT64_C(0x10000000), 1) !=
                CUBLAS_STATUS_NOT_INITIALIZED ||
            p_isamax(dl_handle, 12, left, 1, &idx_res) != CUBLAS_STATUS_SUCCESS || idx_res != 12 ||
            p_isamin(dl_handle, 12, left, 2, &idx_res) != CUBLAS_STATUS_SUCCESS || idx_res != 1 ||
            p_isamax(dl_handle, 0, NULL, 1, &idx_res) != CUBLAS_STATUS_SUCCESS || idx_res != 0 ||
            p_isamin(dl_handle, 5, left, 0, &idx_res) != CUBLAS_STATUS_SUCCESS || idx_res != 0 ||
            p_isamax(dl_handle, 5, left, 1, NULL) != CUBLAS_STATUS_INVALID_VALUE ||
            p_isamin(dl_handle, 5, NULL, 1, &idx_res) != CUBLAS_STATUS_INVALID_VALUE ||
            p_isamax(NULL, 5, left, 1, &idx_res) != CUBLAS_STATUS_NOT_INITIALIZED ||
            p_set_pm(dl_handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
            p_isamax(dl_handle, 9, left, 1, dev_idx) != CUBLAS_STATUS_SUCCESS ||
            p_get_vec(1, (int)sizeof(int), dev_idx, 1, &readback_idx, 1, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            readback_idx != 9 ||
            p_isamin(dl_handle, 9, left, 1, dev_idx) != CUBLAS_STATUS_SUCCESS ||
            p_get_vec(1, (int)sizeof(int), dev_idx, 1, &readback_idx, 1, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            readback_idx != 1 ||
            p_isamax(dl_handle, 0, NULL, 1, dev_idx) != CUBLAS_STATUS_SUCCESS ||
            p_get_vec(1, (int)sizeof(int), dev_idx, 1, &readback_idx, 1, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            readback_idx != 0 ||
            p_destroy(dl_handle) != CUBLAS_STATUS_SUCCESS) {
          (void)dlclose(cublas_dl);
          return 28;
        }
      }
      (void)dlclose(cublas_dl);
    }
    /* Batch 123: cublasSgelsBatched (square, overdetermined m>n, heap >64, devInfoArray NULL/non-NULL,
       zero-size, validation) + cublasDotEx FP16/BF16 & mixed-F32 (HOST & DEVICE modes). */
    {
      float* const* dev_a_contig = (float* const*)(uintptr_t)UINT64_C(0x40003000);
      float* const* dev_c_contig = (float* const*)(uintptr_t)UINT64_C(0x40004000);
      float* const* dev_a_noncontig = (float* const*)(uintptr_t)UINT64_C(0x40000000);
      float* const* dev_c_noncontig = (float* const*)(uintptr_t)UINT64_C(0x40001000);
      int* dev_info = (int*)(uintptr_t)UINT64_C(0x50000600);
      int host_info = -99;
      if ((host_info = -99,
           cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 2, dev_a_contig, 4, dev_c_contig, 4,
                              &host_info, dev_info, 3) != CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -88,
           cublasSgelsBatched(handle, CUBLAS_OP_N, 6, 4, 2, dev_a_noncontig, 8, dev_c_noncontig, 8,
                              &host_info, NULL, 3) != CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -77,
           cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 2, dev_a_contig, 4, dev_c_contig, 4,
                              &host_info, NULL, 70) != CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -66,
           cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 2, NULL, 4, NULL, 4, &host_info, NULL,
                              0) != CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          (host_info = -55,
           cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 0, NULL, 4, NULL, 4, &host_info, dev_info,
                              2) != CUBLAS_STATUS_SUCCESS) ||
          host_info != 0 ||
          cublasSgelsBatched(handle, CUBLAS_OP_N, 3, 4, 2, dev_a_contig, 4, dev_c_contig, 4,
                             &host_info, NULL, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgelsBatched(handle, CUBLAS_OP_T, 4, 4, 2, dev_a_contig, 4, dev_c_contig, 4,
                             &host_info, NULL, 2) != CUBLAS_STATUS_NOT_SUPPORTED ||
          cublasSgelsBatched(handle, (cublasOperation_t)99, 4, 4, 2, dev_a_contig, 4, dev_c_contig,
                             4, &host_info, NULL, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 2, dev_a_contig, 3, dev_c_contig, 4,
                             &host_info, NULL, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 2, dev_a_contig, 4, dev_c_contig, 3,
                             &host_info, NULL, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgelsBatched(handle, CUBLAS_OP_N, 4, 4, 2, dev_a_contig, 4, dev_c_contig, 4, NULL,
                             NULL, 2) != CUBLAS_STATUS_INVALID_VALUE ||
          cublasSgelsBatched(NULL, CUBLAS_OP_N, 4, 4, 2, dev_a_contig, 4, dev_c_contig, 4,
                             &host_info, NULL, 2) != CUBLAS_STATUS_NOT_INITIALIZED) {
        return 29;
      }
      {
        const cudaDataType_t kBf16 = (cudaDataType_t)14;
        uint16_t h16_out = 0U;
        uint16_t bf16_out = 0U;
        float f32_out = 0.0F;
        void* dev_res = (void*)(uintptr_t)UINT64_C(0x50000700);
        if (cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
            cublasDotEx(handle, 8, left, CUDA_R_16F, 1, right, CUDA_R_16F, 1, &h16_out, CUDA_R_16F,
                        CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            h16_out != UINT16_C(0x3e00) ||
            cublasDotEx(handle, 5, left, CUDA_R_16F, 2, right, CUDA_R_16F, 3, &h16_out, CUDA_R_16F,
                        CUDA_R_16F) != CUBLAS_STATUS_SUCCESS ||
            h16_out != UINT16_C(0x3e00) ||
            cublasDotEx(handle, 0, NULL, CUDA_R_16F, 1, NULL, CUDA_R_16F, 1, &h16_out, CUDA_R_16F,
                        CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            h16_out != UINT16_C(0) ||
            cublasDotEx(handle, 8, left, kBf16, 1, right, kBf16, 1, &bf16_out, kBf16, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            bf16_out != UINT16_C(0x3fc0) ||
            cublasDotEx(handle, 8, left, kBf16, 2, right, kBf16, 1, &bf16_out, kBf16, kBf16) !=
                CUBLAS_STATUS_SUCCESS ||
            bf16_out != UINT16_C(0x3fc0) ||
            cublasDotEx(handle, 0, NULL, kBf16, 1, NULL, kBf16, 1, &bf16_out, kBf16, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            bf16_out != UINT16_C(0) ||
            /* Mixed FP16/BF16 inputs -> FP32 result. */
            cublasDotEx(handle, 8, left, CUDA_R_16F, 1, right, CUDA_R_16F, 1, &f32_out, CUDA_R_32F,
                        CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            f32_out != 1.5F ||
            (f32_out = 0.0F,
             cublasDotEx(handle, 8, left, kBf16, 1, right, kBf16, 1, &f32_out, CUDA_R_32F,
                         CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) ||
            f32_out != 1.5F ||
            cublasDotEx(handle, 0, NULL, kBf16, 1, NULL, kBf16, 1, &f32_out, CUDA_R_32F,
                        CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            f32_out != 0.0F ||
            /* DEVICE pointer mode for FP16, BF16, and mixed F32. */
            cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
            cublasDotEx(handle, 8, left, CUDA_R_16F, 1, right, CUDA_R_16F, 1, dev_res, CUDA_R_16F,
                        CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasDotEx(handle, 8, left, kBf16, 1, right, kBf16, 1, dev_res, kBf16, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasDotEx(handle, 8, left, kBf16, 1, right, kBf16, 1, dev_res, CUDA_R_32F,
                        CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasDotEx(handle, 0, NULL, kBf16, 1, NULL, kBf16, 1, dev_res, kBf16, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS ||
            cublasDotEx(handle, 8, left, CUDA_R_16F, 0, right, CUDA_R_16F, 1, &h16_out, CUDA_R_16F,
                        CUDA_R_32F) != CUBLAS_STATUS_INVALID_VALUE ||
            cublasDotEx(handle, 8, left, CUDA_R_16F, 1, right, kBf16, 1, &h16_out, CUDA_R_16F,
                        CUDA_R_32F) != CUBLAS_STATUS_NOT_SUPPORTED ||
            cublasDotEx(NULL, 8, left, kBf16, 1, right, kBf16, 1, &bf16_out, kBf16, CUDA_R_32F) !=
                CUBLAS_STATUS_NOT_INITIALIZED) {
          return 30;
        }
      }
    }
    /* Batch 124: cuSOLVER Dense FP32 (libcusolver.so.11) shim tests. */
    {
      cusolverDnHandle_t sh = NULL;
      cusolverDnParams_t sparams = NULL;
      syevjInfo_t syevj_info = NULL;
      gesvdjInfo_t gesvdj_info = NULL;
      cudaStream_t sh_stream = NULL;
      int lwork = 0;
      size_t d_bytes = 0U;
      size_t h_bytes = 99U;
      int executed_sweeps = -1;
      double residual = -1.0;
      float* dev_a = (float*)(uintptr_t)UINT64_C(0x10000000);
      float* dev_b = (float*)(uintptr_t)UINT64_C(0x10001000);
      float* dev_u = (float*)(uintptr_t)UINT64_C(0x10002000);
      float* dev_v = (float*)(uintptr_t)UINT64_C(0x10003000);
      float* dev_s = (float*)(uintptr_t)UINT64_C(0x10004000);
      float* dev_work = (float*)(uintptr_t)UINT64_C(0x10008000);
      int* dev_ipiv = (int*)(uintptr_t)UINT64_C(0x50000800);
      int64_t* dev_ipiv64 = (int64_t*)(uintptr_t)UINT64_C(0x50000880);
      int* dev_info = (int*)(uintptr_t)UINT64_C(0x50000900);
      float** dev_a_contig = (float**)(uintptr_t)UINT64_C(0x40003000);
      float** dev_b_contig = (float**)(uintptr_t)UINT64_C(0x40004000);
      float** dev_a_noncontig = (float**)(uintptr_t)UINT64_C(0x40000000);
      float** dev_b_noncontig = (float**)(uintptr_t)UINT64_C(0x40001000);
      double h_nrm[2] = {1.0, 2.0};
      double h_err_sigma = 5.0;
      if (cusolverDnCreate(NULL) != TEST_CUSOLVER_INVALID_VALUE ||
          cusolverDnCreate(&sh) != TEST_CUSOLVER_SUCCESS || sh == NULL ||
          cusolverDnSetStream(sh, stream) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnGetStream(sh, &sh_stream) != TEST_CUSOLVER_SUCCESS || sh_stream != stream ||
          cusolverDnCreateParams(&sparams) != TEST_CUSOLVER_SUCCESS || sparams == NULL ||
          cusolverDnCreateSyevjInfo(&syevj_info) != TEST_CUSOLVER_SUCCESS || syevj_info == NULL ||
          cusolverDnXsyevjSetTolerance(syevj_info, 1e-6) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXsyevjSetMaxSweeps(syevj_info, 32) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXsyevjSetSortEig(syevj_info, 1) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXsyevjGetSweeps(sh, syevj_info, &executed_sweeps) != TEST_CUSOLVER_SUCCESS ||
          executed_sweeps != 0 ||
          cusolverDnXsyevjGetResidual(sh, syevj_info, &residual) != TEST_CUSOLVER_SUCCESS ||
          residual != 0.0 ||
          cusolverDnCreateGesvdjInfo(&gesvdj_info) != TEST_CUSOLVER_SUCCESS ||
          gesvdj_info == NULL ||
          cusolverDnXgesvdjSetTolerance(gesvdj_info, 1e-6) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgesvdjSetMaxSweeps(gesvdj_info, 40) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgesvdjSetSortEig(gesvdj_info, 1) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgesvdjGetSweeps(sh, gesvdj_info, &executed_sweeps) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgesvdjGetResidual(sh, gesvdj_info, &residual) != TEST_CUSOLVER_SUCCESS) {
        return 31;
      }
      /* Cholesky: Spotrf, SpotrfBatched, Spotrs, SpotrsBatched, Xpotrf, Xpotrs */
      if (cusolverDnSpotrf_bufferSize(sh, 0, 8, dev_a, 8, &lwork) != TEST_CUSOLVER_SUCCESS ||
          lwork < 1 ||
          cusolverDnSpotrf(sh, 0, 8, dev_a, 8, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrf(sh, 1, 8, dev_a, 8, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrf(sh, 0, 0, NULL, 1, NULL, 0, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrf(sh, 0, 4, dev_a, 3, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_INVALID_VALUE ||
          cusolverDnSpotrfBatched(sh, 0, 4, dev_a_contig, 4, dev_info, 3) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrfBatched(sh, 1, 4, dev_a_noncontig, 4, dev_info, 3) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrfBatched(sh, 0, 4, dev_a_contig, 4, dev_info, 70) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrfBatched(sh, 0, 4, NULL, 4, NULL, 0) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrs(sh, 0, 4, 2, dev_a, 4, dev_b, 4, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrs(sh, 1, 4, 2, dev_a, 4, dev_b, 4, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrs(sh, 0, 4, 0, dev_a, 4, NULL, 4, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrsBatched(sh, 0, 4, 2, dev_a_contig, 4, dev_b_contig, 4, dev_info, 3) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSpotrsBatched(sh, 1, 4, 2, dev_a_noncontig, 4, dev_b_noncontig, 4, dev_info,
                                  3) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXpotrf_bufferSize(sh, sparams, 0, 8, CUDA_R_32F, dev_a, 8, CUDA_R_32F, &d_bytes,
                                      &h_bytes) != TEST_CUSOLVER_SUCCESS ||
          h_bytes != 0U ||
          cusolverDnXpotrf(sh, sparams, 0, 8, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_work, d_bytes,
                           NULL, 0U, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXpotrs(sh, sparams, 1, 8, 3, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_b, 8,
                           dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXpotrf(sh, sparams, 0, 8, (cudaDataType_t)1, dev_a, 8, (cudaDataType_t)1,
                           dev_work, d_bytes, NULL, 0U, dev_info) != TEST_CUSOLVER_NOT_SUPPORTED) {
        return 32;
      }
      /* Batch 127: blocked Cholesky (n=128, NB=32, uplo=0/1) & cached ipiv32 reuse. */
      {
        float* dev_large = (float*)(uintptr_t)UINT64_C(0x60000000);
        if (cusolverDnSpotrf(sh, 0, 128, dev_large, 128, dev_work, 1, dev_info) !=
                TEST_CUSOLVER_SUCCESS ||
            cusolverDnSpotrf(sh, 1, 128, dev_large, 128, dev_work, 1, dev_info) !=
                TEST_CUSOLVER_SUCCESS) {
          return 32;
        }
      }
      /* Batch 128: blocked LU (pivoting, cross-panel ipiv, singular info, devIpiv==NULL),
         blocked TRSM (LEFT/RIGHT x LOWER/UPPER x N/T), blocked sgetrs, blocked WY sgeqrf/sorgqr. */
      {
        float* dev_large = (float*)(uintptr_t)UINT64_C(0x60000000);
        int* dev_ipiv128 = (int*)(uintptr_t)UINT64_C(0x60010000);
        int* dev_info128 = (int*)(uintptr_t)UINT64_C(0x60010400);
        float* dev_tau128 = (float*)(uintptr_t)UINT64_C(0x60010800);
        float* dev_b128 = (float*)(uintptr_t)UINT64_C(0x60011000);
        float trsm_a = 2.5F;
        void* cuda_dl = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        typedef int (*fn_htod)(unsigned long long, const void*, size_t);
        typedef int (*fn_dtoh)(void*, unsigned long long, size_t);
        fn_htod p_htod = NULL;
        fn_dtoh p_dtoh = NULL;
        if (cuda_dl == NULL) {
          return 50;
        }
        {
          void* sym = dlsym(cuda_dl, "cuMemcpyHtoD_v2");
          (void)memcpy(&p_htod, &sym, sizeof(sym));
          sym = dlsym(cuda_dl, "cuMemcpyDtoH_v2");
          (void)memcpy(&p_dtoh, &sym, sizeof(sym));
        }
        if (p_htod == NULL || p_dtoh == NULL) {
          (void)dlclose(cuda_dl);
          return 50;
        }
        /* Cross-panel pivot (row 100 has dominant entry for col 0 -> ipiv[0] == 101)
           plus singular zero column at index 70 -> info == 71. */
        {
          float* h_mat = (float*)calloc(128U * 128U, sizeof(float));
          int32_t h_ipiv[128];
          int32_t h_info = -1;
          if (h_mat == NULL) {
            (void)dlclose(cuda_dl);
            return 50;
          }
          for (int i = 0; i < 128; ++i) {
            h_mat[(size_t)i * 128U + (size_t)i] = (i == 70) ? 0.0F : 4.0F;
          }
          h_mat[0U * 128U + 100U] = 99.0F;
          (void)memset(h_ipiv, 0, sizeof(h_ipiv));
          if (p_htod(UINT64_C(0x60000000), h_mat, 128U * 128U * sizeof(float)) != 0 ||
              cusolverDnSgetrf(sh, 128, 128, dev_large, 128, dev_work, dev_ipiv128, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              p_dtoh(h_ipiv, UINT64_C(0x60010000), sizeof(h_ipiv)) != 0 ||
              p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 ||
              h_ipiv[0] != 101 || h_info != 71) {
            free(h_mat);
            (void)dlclose(cuda_dl);
            return 51;
          }
          /* devIpiv == NULL (no-pivot GPU path) + blocked sgetrs (N & T) + blocked WY QR. */
          if (cusolverDnSgetrf(sh, 128, 128, dev_large, 128, dev_work, NULL, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              cusolverDnSgetrs(sh, CUBLAS_OP_N, 128, 4, dev_large, 128, dev_ipiv128, dev_b128, 128,
                               dev_info128) != TEST_CUSOLVER_SUCCESS ||
              cusolverDnSgetrs(sh, CUBLAS_OP_T, 128, 4, dev_large, 128, dev_ipiv128, dev_b128, 128,
                               dev_info128) != TEST_CUSOLVER_SUCCESS ||
              cusolverDnSgeqrf(sh, 128, 128, dev_large, 128, dev_tau128, dev_work, 1, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              cusolverDnSorgqr(sh, 128, 128, 128, dev_large, 128, dev_tau128, dev_work, 1,
                               dev_info128) != TEST_CUSOLVER_SUCCESS) {
            free(h_mat);
            (void)dlclose(cuda_dl);
            return 52;
          }
          /* Non-multiple-of-64 square n=130 -> Wait: 130*130*4 fits in 128 KiB (67600 B). */
          for (int i = 0; i < 128; ++i) {
            h_mat[(size_t)i * 128U + (size_t)i] = 2.0F;
          }
          h_mat[0U * 128U + 100U] = 0.0F;
          if (p_htod(UINT64_C(0x60000000), h_mat, 128U * 128U * sizeof(float)) != 0 ||
              cusolverDnSgetrf(sh, 128, 128, dev_large, 128, dev_work, dev_ipiv128, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 || h_info != 0) {
            free(h_mat);
            (void)dlclose(cuda_dl);
            return 53;
          }
          /* Blocked cublasStrsm_v2 across all 8 side/uplo/trans combinations at k_a = 128. */
          for (int side = 0; side <= 1; ++side) {
            for (int uplo = 0; uplo <= 1; ++uplo) {
              for (int tr = 0; tr <= 1; ++tr) {
                if (cublasStrsm_v2(handle, side, uplo, tr, 0, 128, 128, &trsm_a, dev_large, 128,
                                   dev_b128, 128) != CUBLAS_STATUS_SUCCESS) {
                  free(h_mat);
                  (void)dlclose(cuda_dl);
                  return 54;
                }
              }
            }
          }
          free(h_mat);
        }
        /* Batch 129: host L1/L2-hot spotrf (L/U + opposite-triangle + non-SPD info),
           nopiv/piv sgetrf (L*U accuracy + singular info), and single-panel sgeqrf/sorgqr (64,96). */
        {
          float* h_a = (float*)calloc(96U * 96U, sizeof(float));
          float* h_orig = (float*)calloc(96U * 96U, sizeof(float));
          float* h_q = (float*)calloc(96U * 96U, sizeof(float));
          float* h_tau = (float*)calloc(96U, sizeof(float));
          int32_t h_info = -1;
          if (h_a == NULL || h_orig == NULL || h_q == NULL || h_tau == NULL) {
            free(h_a);
            free(h_orig);
            free(h_q);
            free(h_tau);
            (void)dlclose(cuda_dl);
            return 55;
          }
          /* 1. spotrf n=64 LOWER & UPPER + bit-exact opposite triangle + non-SPD info=18 */
          for (int uplo = 0; uplo <= 1; ++uplo) {
            for (int c = 0; c < 64; ++c) {
              for (int r = 0; r < 64; ++r) {
                float v = (r == c) ? 16.0F : ((r - c == 1 || c - r == 1) ? 0.5F : 0.0F);
                h_orig[(size_t)c * 64U + (size_t)r] = v;
                h_a[(size_t)c * 64U + (size_t)r] = v;
                if (uplo == 0 && r < c) {
                  h_a[(size_t)c * 64U + (size_t)r] = 77.25F + (float)(c - r);
                } else if (uplo == 1 && r > c) {
                  h_a[(size_t)c * 64U + (size_t)r] = -33.5F - (float)(r - c);
                }
              }
            }
            if (p_htod(UINT64_C(0x60000000), h_a, 64U * 64U * sizeof(float)) != 0 ||
                cusolverDnSpotrf(sh, uplo, 64, dev_large, 64, dev_work, 1, dev_info128) !=
                    TEST_CUSOLVER_SUCCESS ||
                p_dtoh(h_q, UINT64_C(0x60000000), 64U * 64U * sizeof(float)) != 0 ||
                p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 || h_info != 0) {
              free(h_a);
              free(h_orig);
              free(h_q);
              free(h_tau);
              (void)dlclose(cuda_dl);
              return 55;
            }
            for (int c = 0; c < 64; ++c) {
              for (int r = 0; r < 64; ++r) {
                if ((uplo == 0 && r < c) || (uplo == 1 && r > c)) {
                  if (h_q[(size_t)c * 64U + (size_t)r] != h_a[(size_t)c * 64U + (size_t)r]) {
                    free(h_a);
                    free(h_orig);
                    free(h_q);
                    free(h_tau);
                    (void)dlclose(cuda_dl);
                    return 56;
                  }
                } else {
                  float sum = 0.0F;
                  for (int k = 0; k < 64; ++k) {
                    float a_rk = 0.0F;
                    float a_ck = 0.0F;
                    if (uplo == 0) {
                      a_rk = (r >= k) ? h_q[(size_t)k * 64U + (size_t)r] : 0.0F;
                      a_ck = (c >= k) ? h_q[(size_t)k * 64U + (size_t)c] : 0.0F;
                    } else {
                      a_rk = (k <= r) ? h_q[(size_t)r * 64U + (size_t)k] : 0.0F;
                      a_ck = (k <= c) ? h_q[(size_t)c * 64U + (size_t)k] : 0.0F;
                    }
                    sum += a_rk * a_ck;
                  }
                  const float diff = sum - h_orig[(size_t)c * 64U + (size_t)r];
                  if (diff > 1.0e-3F || diff < -1.0e-3F) {
                    free(h_a);
                    free(h_orig);
                    free(h_q);
                    free(h_tau);
                    (void)dlclose(cuda_dl);
                    return 56;
                  }
                }
              }
            }
          }
          h_a[17U * 64U + 17U] = -1.0F;
          for (int c = 0; c < 64; ++c) {
            for (int r = 0; r < 64; ++r) {
              h_a[(size_t)c * 64U + (size_t)r] = (r == c) ? ((r == 17) ? -1.0F : 4.0F) : 0.0F;
            }
          }
          if (p_htod(UINT64_C(0x60000000), h_a, 64U * 64U * sizeof(float)) != 0 ||
              cusolverDnSpotrf(sh, 0, 64, dev_large, 64, dev_work, 1, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 || h_info != 18) {
            free(h_a);
            free(h_orig);
            free(h_q);
            free(h_tau);
            (void)dlclose(cuda_dl);
            return 57;
          }
          /* 2. sgetrf nopiv n=64 L*U accuracy + singular info=23 */
          for (int c = 0; c < 64; ++c) {
            for (int r = 0; r < 64; ++r) {
              const float v = (r == c) ? 10.0F : (((r + 3 * c) % 7) - 3) * 0.1F;
              h_orig[(size_t)c * 64U + (size_t)r] = v;
              h_a[(size_t)c * 64U + (size_t)r] = v;
            }
          }
          if (p_htod(UINT64_C(0x60000000), h_a, 64U * 64U * sizeof(float)) != 0 ||
              cusolverDnSgetrf(sh, 64, 64, dev_large, 64, dev_work, NULL, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              p_dtoh(h_q, UINT64_C(0x60000000), 64U * 64U * sizeof(float)) != 0 ||
              p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 || h_info != 0) {
            free(h_a);
            free(h_orig);
            free(h_q);
            free(h_tau);
            (void)dlclose(cuda_dl);
            return 58;
          }
          for (int c = 0; c < 64; ++c) {
            for (int r = 0; r < 64; ++r) {
              float sum = 0.0F;
              const int kmax = (r < c) ? r : c;
              for (int k = 0; k <= kmax; ++k) {
                const float l_rk = (r == k) ? 1.0F : h_q[(size_t)k * 64U + (size_t)r];
                const float u_kc = h_q[(size_t)c * 64U + (size_t)k];
                sum += l_rk * u_kc;
              }
              const float diff = sum - h_orig[(size_t)c * 64U + (size_t)r];
              if (diff > 1.0e-3F || diff < -1.0e-3F) {
                free(h_a);
                free(h_orig);
                free(h_q);
                free(h_tau);
                (void)dlclose(cuda_dl);
                return 58;
              }
            }
          }
          for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
              h_a[(size_t)j * 64U + (size_t)i] = (i == j && i != 22) ? 3.0F : 0.0F;
            }
          }
          if (p_htod(UINT64_C(0x60000000), h_a, 64U * 64U * sizeof(float)) != 0 ||
              cusolverDnSgetrf(sh, 64, 64, dev_large, 64, dev_work, NULL, dev_info128) !=
                  TEST_CUSOLVER_SUCCESS ||
              p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 || h_info != 23) {
            free(h_a);
            free(h_orig);
            free(h_q);
            free(h_tau);
            (void)dlclose(cuda_dl);
            return 58;
          }
          /* 3. Single-panel sgeqrf + sorgqr at n=64 and n=96: verify Q^T*Q == I and Q*R == A */
          for (int ni = 0; ni < 2; ++ni) {
            const int qn = (ni == 0) ? 64 : 96;
            const size_t qn_sz = (size_t)qn;
            for (int c = 0; c < qn; ++c) {
              for (int r = 0; r < qn; ++r) {
                const float v = (r == c) ? 5.0F : (((r * 7 + c * 11) % 13) - 6) * 0.1F;
                h_orig[(size_t)c * qn_sz + (size_t)r] = v;
                h_a[(size_t)c * qn_sz + (size_t)r] = v;
              }
            }
            if (p_htod(UINT64_C(0x60000000), h_a, qn_sz * qn_sz * sizeof(float)) != 0 ||
                cusolverDnSgeqrf(sh, qn, qn, dev_large, qn, dev_tau128, dev_work, 1, dev_info128) !=
                    TEST_CUSOLVER_SUCCESS ||
                p_dtoh(h_a, UINT64_C(0x60000000), qn_sz * qn_sz * sizeof(float)) != 0 ||
                cusolverDnSorgqr(sh, qn, qn, qn, dev_large, qn, dev_tau128, dev_work, 1,
                                 dev_info128) != TEST_CUSOLVER_SUCCESS ||
                p_dtoh(h_q, UINT64_C(0x60000000), qn_sz * qn_sz * sizeof(float)) != 0 ||
                p_dtoh(&h_info, UINT64_C(0x60010400), sizeof(h_info)) != 0 || h_info != 0) {
              free(h_a);
              free(h_orig);
              free(h_q);
              free(h_tau);
              (void)dlclose(cuda_dl);
              return 59;
            }
            for (int c = 0; c < qn; ++c) {
              for (int r = 0; r < qn; ++r) {
                float qr_sum = 0.0F;
                float qq_sum = 0.0F;
                for (int k = 0; k <= c; ++k) {
                  qr_sum += h_q[(size_t)k * qn_sz + (size_t)r] * h_a[(size_t)c * qn_sz + (size_t)k];
                }
                for (int k = 0; k < qn; ++k) {
                  qq_sum += h_q[(size_t)r * qn_sz + (size_t)k] * h_q[(size_t)c * qn_sz + (size_t)k];
                }
                const float qr_diff = qr_sum - h_orig[(size_t)c * qn_sz + (size_t)r];
                const float qq_diff = qq_sum - ((r == c) ? 1.0F : 0.0F);
                if (qr_diff > 2.0e-3F || qr_diff < -2.0e-3F || qq_diff > 1.0e-3F ||
                    qq_diff < -1.0e-3F) {
                  free(h_a);
                  free(h_orig);
                  free(h_q);
                  free(h_tau);
                  (void)dlclose(cuda_dl);
                  return 59;
                }
              }
            }
          }
          free(h_a);
          free(h_orig);
          free(h_q);
          free(h_tau);
        }
        /* Batch 130: checks 60..63 — batched beta!=0 badd_axpby, host strsm (128x5),
           blocked spotrs + zero-roundtrip Xgetrf/Xgetrs (128x4), and host/blocked sormqr. */
        {
          const float alpha_b130 = 1.5F;
          const float beta_b130 = 0.5F;
          const float nan_tag_f = 0.0F;
          uint32_t nan_tag_bits = UINT32_C(2143346349);
          float bad_beta = nan_tag_f;
          (void)memcpy(&bad_beta, &nan_tag_bits, sizeof(bad_beta));
          /* 60. Batched beta!=0 badd_axpby (F32/F16/BF16) + magic-tag fallback */
          if (cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 8, 8, 8, &alpha_b130,
                                        left, 8, 64, right, 8, 64, &beta_b130, output, 8, 64,
                                        3) != CUBLAS_STATUS_SUCCESS ||
              cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 8, 8, 8, &alpha_b130,
                                         left, CUDA_R_16F, 8, 64, right, CUDA_R_16F, 8, 64,
                                         &beta_b130, output, CUDA_R_16F, 8, 64, 3,
                                         CUBLAS_COMPUTE_32F, dummy_algo) != CUBLAS_STATUS_SUCCESS ||
              cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 8, 8, 8, &alpha_b130,
                                         left, (cudaDataType_t)14, 8, 64, right,
                                         (cudaDataType_t)14, 8, 64, &beta_b130, output,
                                         (cudaDataType_t)14, 8, 64, 3, CUBLAS_COMPUTE_32F,
                                         dummy_algo) != CUBLAS_STATUS_SUCCESS ||
              cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 8, 8, 8, &alpha_b130,
                                        left, 8, 64, right, 8, 64, &beta_b130, output, 16, 128,
                                        2) != CUBLAS_STATUS_SUCCESS ||
              cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 8, 8, 8, &alpha_b130,
                                        left, 8, 64, right, 8, 64, &bad_beta, output, 8, 64,
                                        2) != CUBLAS_STATUS_INVALID_VALUE) {
            (void)dlclose(cuda_dl);
            return 60;
          }
        }
        {
          /* 61. cublasStrsm_v2 host fast path (LEFT, m=128, n=5, L/U x N/T, unit/non-unit, alpha=2) */
          float* h_a = (float*)calloc(128U * 128U, sizeof(float));
          float* h_b = (float*)calloc(128U * 5U, sizeof(float));
          float* h_x = (float*)calloc(128U * 5U, sizeof(float));
          float* d_a = (float*)(uintptr_t)UINT64_C(0x60000000);
          float* d_b = (float*)(uintptr_t)(UINT64_C(0x60000000) + 128U * 128U * 4U);
          const float alpha2 = 2.0F;
          if (h_a == NULL || h_b == NULL || h_x == NULL) {
            free(h_a);
            free(h_b);
            free(h_x);
            (void)dlclose(cuda_dl);
            return 61;
          }
          for (int c = 0; c < 128; ++c) {
            for (int r = 0; r < 128; ++r) {
              h_a[(size_t)c * 128U + (size_t)r] =
                  (r == c) ? 4.0F : (0.01F * (float)(((r * 13 + c * 7) % 11) - 5));
            }
          }
          for (int c = 0; c < 5; ++c) {
            for (int r = 0; r < 128; ++r) {
              h_b[(size_t)c * 128U + (size_t)r] = 0.1F * (float)(((r + 3 * c) % 17) - 8);
            }
          }
          for (int uplo = 0; uplo <= 1; ++uplo) {
            for (int trans = 0; trans <= 1; ++trans) {
              for (int diag = 0; diag <= 1; ++diag) {
                if (p_htod((unsigned long long)(uintptr_t)d_a, h_a, 128U * 128U * 4U) != 0 ||
                    p_htod((unsigned long long)(uintptr_t)d_b, h_b, 128U * 5U * 4U) != 0 ||
                    cublasStrsm_v2(handle, 0, uplo, trans, diag, 128, 5, &alpha2, d_a, 128, d_b,
                                   128) != CUBLAS_STATUS_SUCCESS ||
                    p_dtoh(h_x, (unsigned long long)(uintptr_t)d_b, 128U * 5U * 4U) != 0) {
                  free(h_a);
                  free(h_b);
                  free(h_x);
                  (void)dlclose(cuda_dl);
                  return 61;
                }
                for (int c = 0; c < 5; ++c) {
                  for (int r = 0; r < 128; ++r) {
                    float acc = 0.0F;
                    for (int k = 0; k < 128; ++k) {
                      float aik = 0.0F;
                      const int ar = (trans == 0) ? r : k;
                      const int ac = (trans == 0) ? k : r;
                      if ((uplo == 0 && ar > ac) || (uplo == 1 && ar < ac)) {
                        aik = h_a[(size_t)ac * 128U + (size_t)ar];
                      } else if (ar == ac) {
                        aik = (diag != 0) ? 1.0F : h_a[(size_t)ac * 128U + (size_t)ar];
                      }
                      acc += aik * h_x[(size_t)c * 128U + (size_t)k];
                    }
                    const float diff = acc - alpha2 * h_b[(size_t)c * 128U + (size_t)r];
                    if (diff > 1e-3F || diff < -1e-3F) {
                      free(h_a);
                      free(h_b);
                      free(h_x);
                      (void)dlclose(cuda_dl);
                      return 61;
                    }
                  }
                }
              }
            }
          }
          free(h_a);
          free(h_b);
          free(h_x);
        }
        {
          /* 62. cusolverDnXgetrf + Xgetrs (n=128, nrhs=4, OP_N/OP_T, zero-roundtrip ipiv)
             and cusolverDnSpotrs (n=128, nrhs=128 blocked path). */
          float* h_a = (float*)calloc(128U * 128U, sizeof(float));
          float* h_lu = (float*)calloc(128U * 128U, sizeof(float));
          float* h_b = (float*)calloc(128U * 4U, sizeof(float));
          float* h_x = (float*)calloc(128U * 4U, sizeof(float));
          float* d_a = (float*)(uintptr_t)UINT64_C(0x60000000);
          float* d_b = (float*)(uintptr_t)(UINT64_C(0x60000000) + 128U * 128U * 4U);
          int64_t* d_ip = (int64_t*)(uintptr_t)(UINT64_C(0x60000000) + 128U * 128U * 4U + 8192U);
          int* d_inf = (int*)(uintptr_t)UINT64_C(0x50000000);
          int32_t h_inf = -1;
          if (h_a == NULL || h_lu == NULL || h_b == NULL || h_x == NULL) {
            free(h_a);
            free(h_lu);
            free(h_b);
            free(h_x);
            (void)dlclose(cuda_dl);
            return 62;
          }
          for (int c = 0; c < 128; ++c) {
            for (int r = 0; r < 128; ++r) {
              h_a[(size_t)c * 128U + (size_t)r] =
                  (r == c) ? 5.0F : (0.02F * (float)(((r * 11 + c * 17) % 13) - 6));
            }
          }
          for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 128; ++r) {
              h_b[(size_t)c * 128U + (size_t)r] = 0.2F * (float)(((r * 3 + c * 5) % 19) - 9);
            }
          }
          if (p_htod((unsigned long long)(uintptr_t)d_a, h_a, 128U * 128U * 4U) != 0 ||
              cusolverDnXgetrf(sh, sparams, 128, 128, CUDA_R_32F, d_a, 128, d_ip, CUDA_R_32F, NULL,
                               0U, NULL, 0U, d_inf) != TEST_CUSOLVER_SUCCESS ||
              p_dtoh(&h_inf, (unsigned long long)(uintptr_t)d_inf, sizeof(h_inf)) != 0 ||
              h_inf != 0) {
            free(h_a);
            free(h_lu);
            free(h_b);
            free(h_x);
            (void)dlclose(cuda_dl);
            return 62;
          }
          for (int op = 0; op <= 1; ++op) {
            const cublasOperation_t trans = (op == 0) ? CUBLAS_OP_N : CUBLAS_OP_T;
            if (p_htod((unsigned long long)(uintptr_t)d_b, h_b, 128U * 4U * 4U) != 0 ||
                cusolverDnXgetrs(sh, sparams, trans, 128, 4, CUDA_R_32F, d_a, 128, d_ip, CUDA_R_32F,
                                 d_b, 128, d_inf) != TEST_CUSOLVER_SUCCESS ||
                p_dtoh(h_x, (unsigned long long)(uintptr_t)d_b, 128U * 4U * 4U) != 0) {
              free(h_a);
              free(h_lu);
              free(h_b);
              free(h_x);
              (void)dlclose(cuda_dl);
              return 62;
            }
            for (int c = 0; c < 4; ++c) {
              for (int r = 0; r < 128; ++r) {
                float acc = 0.0F;
                for (int k = 0; k < 128; ++k) {
                  const float aij = (op == 0) ? h_a[(size_t)k * 128U + (size_t)r]
                                              : h_a[(size_t)r * 128U + (size_t)k];
                  acc += aij * h_x[(size_t)c * 128U + (size_t)k];
                }
                const float diff = acc - h_b[(size_t)c * 128U + (size_t)r];
                if (diff > 1e-3F || diff < -1e-3F) {
                  free(h_a);
                  free(h_lu);
                  free(h_b);
                  free(h_x);
                  (void)dlclose(cuda_dl);
                  return 62;
                }
              }
            }
          }
          /* Blocked spotrs (n=128, nrhs=128, lower & upper) */
          if (cusolverDnSpotrs(sh, 0, 128, 128, d_a, 128, d_b, 128, d_inf) !=
                  TEST_CUSOLVER_SUCCESS ||
              cusolverDnSpotrs(sh, 1, 128, 128, d_a, 128, d_b, 128, d_inf) !=
                  TEST_CUSOLVER_SUCCESS) {
            free(h_a);
            free(h_lu);
            free(h_b);
            free(h_x);
            (void)dlclose(cuda_dl);
            return 62;
          }
          free(h_a);
          free(h_lu);
          free(h_b);
          free(h_x);
        }
        {
          /* 63. cusolverDnSormqr host fast path (nq=64, w=5, k=4, L/R x N/T parity) +
             blocked compact-WY path (m=64, n=65, k=4, LEFT x N/T). */
          float* h_a = (float*)calloc(64U * 4U, sizeof(float));
          float* h_tau = (float*)calloc(4U, sizeof(float));
          float* h_c0 = (float*)calloc(64U * 65U, sizeof(float));
          float* h_c = (float*)calloc(64U * 65U, sizeof(float));
          float* h_ref = (float*)calloc(64U * 5U, sizeof(float));
          float* d_a = (float*)(uintptr_t)UINT64_C(0x60000000);
          float* d_tau = (float*)(uintptr_t)(UINT64_C(0x60000000) + 64U * 4U * 4U);
          float* d_c = (float*)(uintptr_t)(UINT64_C(0x60000000) + 2048U);
          int* d_inf = (int*)(uintptr_t)UINT64_C(0x50000000);
          if (h_a == NULL || h_tau == NULL || h_c0 == NULL || h_c == NULL || h_ref == NULL) {
            free(h_a);
            free(h_tau);
            free(h_c0);
            free(h_c);
            free(h_ref);
            (void)dlclose(cuda_dl);
            return 63;
          }
          for (int j = 0; j < 4; ++j) {
            float nrm2 = 1.0F;
            h_a[(size_t)j * 64U + (size_t)j] = 3.0F;
            for (int r = j + 1; r < 64; ++r) {
              const float v = 0.05F * (float)(((r * 7 + j * 13) % 9) - 4);
              h_a[(size_t)j * 64U + (size_t)r] = v;
              nrm2 += v * v;
            }
            h_tau[j] = 2.0F / nrm2;
          }
          for (int c = 0; c < 65; ++c) {
            for (int r = 0; r < 64; ++r) {
              h_c0[(size_t)c * 64U + (size_t)r] = 0.1F * (float)(((r + c * 5) % 13) - 6);
            }
          }
          if (p_htod((unsigned long long)(uintptr_t)d_a, h_a, 64U * 4U * 4U) != 0 ||
              p_htod((unsigned long long)(uintptr_t)d_tau, h_tau, 4U * 4U) != 0) {
            free(h_a);
            free(h_tau);
            free(h_c0);
            free(h_c);
            free(h_ref);
            (void)dlclose(cuda_dl);
            return 63;
          }
          for (int side = 0; side <= 1; ++side) {
            const int cm = (side == 0) ? 64 : 5;
            const int cn = (side == 0) ? 5 : 64;
            for (int op = 0; op <= 1; ++op) {
              const cublasOperation_t trans = (op == 0) ? CUBLAS_OP_N : CUBLAS_OP_T;
              const size_t cbytes = (size_t)cm * (size_t)cn * sizeof(float);
              (void)memcpy(h_ref, h_c0, cbytes);
              const int fwd = (side == 0) ? op : (1 - op);
              for (int j = fwd ? 0 : 3; fwd ? (j < 4) : (j >= 0); j += (fwd ? 1 : -1)) {
                const float tj = h_tau[j];
                if (side == 0) {
                  for (int c = 0; c < cn; ++c) {
                    float d = h_ref[(size_t)c * (size_t)cm + (size_t)j];
                    for (int r = j + 1; r < 64; ++r) {
                      d += h_a[(size_t)j * 64U + (size_t)r] *
                           h_ref[(size_t)c * (size_t)cm + (size_t)r];
                    }
                    const float w = tj * d;
                    h_ref[(size_t)c * (size_t)cm + (size_t)j] -= w;
                    for (int r = j + 1; r < 64; ++r) {
                      h_ref[(size_t)c * (size_t)cm + (size_t)r] -=
                          w * h_a[(size_t)j * 64U + (size_t)r];
                    }
                  }
                } else {
                  for (int r = 0; r < cm; ++r) {
                    float d = h_ref[(size_t)j * (size_t)cm + (size_t)r];
                    for (int c = j + 1; c < 64; ++c) {
                      d += h_ref[(size_t)c * (size_t)cm + (size_t)r] *
                           h_a[(size_t)j * 64U + (size_t)c];
                    }
                    const float w = tj * d;
                    h_ref[(size_t)j * (size_t)cm + (size_t)r] -= w;
                    for (int c = j + 1; c < 64; ++c) {
                      h_ref[(size_t)c * (size_t)cm + (size_t)r] -=
                          w * h_a[(size_t)j * 64U + (size_t)c];
                    }
                  }
                }
              }
              if (p_htod((unsigned long long)(uintptr_t)d_c, h_c0, cbytes) != 0 ||
                  cusolverDnSormqr(sh, side, trans, cm, cn, 4, d_a, 64, d_tau, d_c, cm, NULL, 0,
                                   d_inf) != TEST_CUSOLVER_SUCCESS ||
                  p_dtoh(h_c, (unsigned long long)(uintptr_t)d_c, cbytes) != 0) {
                free(h_a);
                free(h_tau);
                free(h_c0);
                free(h_c);
                free(h_ref);
                (void)dlclose(cuda_dl);
                return 63;
              }
              for (size_t i = 0U; i < (size_t)cm * (size_t)cn; ++i) {
                const float diff = h_c[i] - h_ref[i];
                if (diff > 1e-5F || diff < -1e-5F) {
                  free(h_a);
                  free(h_tau);
                  free(h_c0);
                  free(h_c);
                  free(h_ref);
                  (void)dlclose(cuda_dl);
                  return 63;
                }
              }
            }
          }
          /* Blocked compact-WY path (width=65 > 64) */
          if (p_htod((unsigned long long)(uintptr_t)d_c, h_c0, 64U * 65U * 4U) != 0 ||
              cusolverDnSormqr(sh, 0, CUBLAS_OP_N, 64, 65, 4, d_a, 64, d_tau, d_c, 64, NULL, 0,
                               d_inf) != TEST_CUSOLVER_SUCCESS ||
              cusolverDnSormqr(sh, 0, CUBLAS_OP_T, 64, 65, 4, d_a, 64, d_tau, d_c, 64, NULL, 0,
                               d_inf) != TEST_CUSOLVER_SUCCESS) {
            free(h_a);
            free(h_tau);
            free(h_c0);
            free(h_c);
            free(h_ref);
            (void)dlclose(cuda_dl);
            return 63;
          }
          free(h_a);
          free(h_tau);
          free(h_c0);
          free(h_c);
          free(h_ref);
        }
        (void)dlclose(cuda_dl);
      }
      /* LU: Sgetrf (square & rectangular), Sgetrs, Xgetrf, Xgetrs */
      if (cusolverDnSgetrf_bufferSize(sh, 32, 32, dev_a, 32, &lwork) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgetrf(sh, 32, 32, dev_a, 32, dev_work, dev_ipiv, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgetrf(sh, 8, 4, dev_a, 8, dev_work, dev_ipiv, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgetrf(sh, 4, 8, dev_a, 4, dev_work, NULL, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgetrs(sh, CUBLAS_OP_N, 8, 3, dev_a, 8, dev_ipiv, dev_b, 8, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgetrs(sh, CUBLAS_OP_T, 8, 3, dev_a, 8, dev_ipiv, dev_b, 8, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgetrf_bufferSize(sh, sparams, 4, 4, CUDA_R_32F, dev_a, 4, CUDA_R_32F, &d_bytes,
                                      &h_bytes) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgetrf(sh, sparams, 4, 4, CUDA_R_32F, dev_a, 4, dev_ipiv64, CUDA_R_32F,
                           (void*)(uintptr_t)UINT64_C(0x50000a00), d_bytes, NULL, 0U, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgetrs(sh, sparams, CUBLAS_OP_N, 4, 2, CUDA_R_32F, dev_a, 4, dev_ipiv64,
                           CUDA_R_32F, dev_b, 4, dev_info) != TEST_CUSOLVER_SUCCESS) {
        return 33;
      }
      /* QR: Sgeqrf, Xgeqrf, Sorgqr, Sormqr */
      if (cusolverDnSgeqrf_bufferSize(sh, 8, 4, dev_a, 8, &lwork) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgeqrf(sh, 8, 4, dev_a, 8, dev_s, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgeqrf_bufferSize(sh, sparams, 8, 4, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_s,
                                      CUDA_R_32F, &d_bytes, &h_bytes) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgeqrf(sh, sparams, 8, 4, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_s, CUDA_R_32F,
                           dev_work, d_bytes, NULL, 0U, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSorgqr_bufferSize(sh, 8, 4, 4, dev_a, 8, dev_s, &lwork) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSorgqr(sh, 8, 4, 4, dev_a, 8, dev_s, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSorgqr(sh, 8, 4, 0, dev_a, 8, NULL, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSormqr_bufferSize(sh, 0, CUBLAS_OP_N, 8, 3, 4, dev_a, 8, dev_s, dev_b, 8,
                                      &lwork) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSormqr(sh, 0, CUBLAS_OP_N, 8, 3, 4, dev_a, 8, dev_s, dev_b, 8, dev_work, lwork,
                           dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSormqr(sh, 1, CUBLAS_OP_T, 3, 8, 4, dev_a, 8, dev_s, dev_b, 3, dev_work, lwork,
                           dev_info) != TEST_CUSOLVER_SUCCESS) {
        return 34;
      }
      /* Symmetric Eigen: Ssyevd, Xsyevd, Ssyevj, SsyevjBatched, XsyevBatched */
      if (cusolverDnSsyevd_bufferSize(sh, 1, 0, 8, dev_a, 8, dev_s, &lwork) !=
              TEST_CUSOLVER_SUCCESS ||
          lwork < 64 ||
          cusolverDnSsyevd(sh, 1, 0, 8, dev_a, 8, dev_s, dev_work, lwork, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSsyevd(sh, 0, 1, 8, dev_a, 8, dev_s, NULL, 0, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnXsyevd_bufferSize(sh, sparams, 1, 0, 8, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_s,
                                      CUDA_R_32F, &d_bytes, &h_bytes) != TEST_CUSOLVER_SUCCESS ||
          d_bytes < 64U * sizeof(float) ||
          cusolverDnXsyevd(sh, sparams, 1, 0, 8, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_s,
                           CUDA_R_32F, dev_work, d_bytes, NULL, 0U, dev_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSsyevj_bufferSize(sh, 1, 0, 8, dev_a, 8, dev_s, &lwork, syevj_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSsyevj(sh, 1, 0, 8, dev_a, 8, dev_s, dev_work, lwork, dev_info, syevj_info) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSsyevjBatched_bufferSize(sh, 1, 0, 6, dev_a, 6, dev_s, &lwork, syevj_info, 3) !=
              TEST_CUSOLVER_SUCCESS ||
          lwork < 108 ||
          cusolverDnSsyevjBatched(sh, 1, 0, 6, dev_a, 6, dev_s, dev_work, lwork, dev_info,
                                  syevj_info, 3) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXsyevBatched_bufferSize(sh, sparams, 1, 1, 6, CUDA_R_32F, dev_a, 6, CUDA_R_32F,
                                            dev_s, CUDA_R_32F, &d_bytes, &h_bytes, 3) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnXsyevBatched(sh, sparams, 1, 1, 6, CUDA_R_32F, dev_a, 6, CUDA_R_32F, dev_s,
                                 CUDA_R_32F, dev_work, d_bytes, NULL, 0U, dev_info, 3) !=
              TEST_CUSOLVER_SUCCESS) {
        return 35;
      }
      /* SVD: Sgesvd, Sgesvdj, SgesvdjBatched, SgesvdaStridedBatched, Xgesvdp */
      if (cusolverDnSgesvd_bufferSize(sh, 8, 4, &lwork) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvd(sh, 'A', 'A', 8, 4, dev_a, 8, dev_s, dev_u, 8, dev_v, 4, dev_work, lwork,
                           NULL, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvd(sh, 'S', 'S', 8, 4, dev_a, 8, dev_s, dev_u, 8, dev_v, 4, dev_work, lwork,
                           NULL, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvd(sh, 'N', 'N', 4, 8, dev_a, 4, dev_s, NULL, 1, NULL, 1, dev_work, lwork,
                           NULL, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvd(sh, 'O', 'S', 8, 4, dev_a, 8, dev_s, NULL, 1, dev_v, 4, dev_work, lwork,
                           NULL, dev_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvdj_bufferSize(sh, 1, 1, 8, 4, dev_a, 8, dev_s, dev_u, 8, dev_v, 4, &lwork,
                                       gesvdj_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvdj(sh, 1, 1, 8, 4, dev_a, 8, dev_s, dev_u, 8, dev_v, 4, dev_work, lwork,
                            dev_info, gesvdj_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvdjBatched_bufferSize(sh, 1, 6, 4, dev_a, 6, dev_s, dev_u, 6, dev_v, 4,
                                              &lwork, gesvdj_info, 2) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvdjBatched(sh, 1, 6, 4, dev_a, 6, dev_s, dev_u, 6, dev_v, 4, dev_work, lwork,
                                   dev_info, gesvdj_info, 2) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvdaStridedBatched_bufferSize(sh, 1, 4, 6, 4, dev_a, 6, 24, dev_s, 4, dev_u,
                                                     6, 24, dev_v, 4, 16, &lwork, 2) !=
              TEST_CUSOLVER_SUCCESS ||
          cusolverDnSgesvdaStridedBatched(sh, 1, 4, 6, 4, dev_a, 6, 24, dev_s, 4, dev_u, 6, 24,
                                          dev_v, 4, 16, dev_work, lwork, dev_info, h_nrm, 2) !=
              TEST_CUSOLVER_SUCCESS ||
          h_nrm[0] != 0.0 || h_nrm[1] != 0.0 ||
          cusolverDnXgesvdp_bufferSize(sh, sparams, 1, 1, 8, 4, CUDA_R_32F, dev_a, 8, CUDA_R_32F,
                                       dev_s, CUDA_R_32F, dev_u, 8, CUDA_R_32F, dev_v, 4,
                                       CUDA_R_32F, &d_bytes, &h_bytes) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnXgesvdp(sh, sparams, 1, 1, 8, 4, CUDA_R_32F, dev_a, 8, CUDA_R_32F, dev_s,
                            CUDA_R_32F, dev_u, 8, CUDA_R_32F, dev_v, 4, CUDA_R_32F, dev_work,
                            d_bytes, NULL, 0U, dev_info, &h_err_sigma) != TEST_CUSOLVER_SUCCESS ||
          h_err_sigma != 0.0) {
        return 36;
      }
      /* Unsupported sytrf/sytrs & D/C/Z stubs */
      if (cusolverDnSsytrf_bufferSize(sh, 4, dev_a, 4, &lwork) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSsytrf(sh, 0, 4, dev_a, 4, dev_ipiv, dev_work, 1, dev_info) !=
              TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnXsytrs_bufferSize(sh, 0, 4, 1, CUDA_R_32F, dev_a, 4, dev_ipiv64, CUDA_R_32F,
                                      dev_b, 4, &d_bytes, &h_bytes) !=
              TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnDpotrf(sh, 0, 4, NULL, 4, NULL, 1, dev_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnCgeqrf(sh, 4, 4, NULL, 4, NULL, NULL, 1, dev_info) !=
              TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnZgesvd(sh, 'A', 'A', 4, 4, NULL, 4, NULL, NULL, 4, NULL, 4, NULL, 1, NULL,
                           dev_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnCheevd(sh, 1, 0, 4, NULL, 4, NULL, NULL, 1, dev_info) !=
              TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnZungqr(sh, 4, 4, 4, NULL, 4, NULL, NULL, 1, dev_info) !=
              TEST_CUSOLVER_NOT_SUPPORTED) {
        return 37;
      }
      /* Batch 125: SVD 10-bit ld_pack overflow guards (lda/ldu/ldv >= 1024). */
      if (cusolverDnSgesvd(sh, 'S', 'S', 8, 4, dev_a, 1024, dev_s, dev_u, 8, dev_v, 4, dev_work,
                           lwork, NULL, dev_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSgesvd(sh, 'S', 'S', 8, 4, dev_a, 8, dev_s, dev_u, 1024, dev_v, 4, dev_work,
                           lwork, NULL, dev_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSgesvd(sh, 'S', 'S', 8, 4, dev_a, 8, dev_s, dev_u, 8, dev_v, 1024, dev_work,
                           lwork, NULL, dev_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSgesvdj(sh, 1, 1, 8, 4, dev_a, 1024, dev_s, dev_u, 8, dev_v, 4, dev_work,
                            lwork, dev_info, gesvdj_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSgesvdj(sh, 1, 1, 8, 4, dev_a, 8, dev_s, dev_u, 1024, dev_v, 4, dev_work,
                            lwork, dev_info, gesvdj_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSgesvdj(sh, 1, 1, 8, 4, dev_a, 8, dev_s, dev_u, 8, dev_v, 1024, dev_work,
                            lwork, dev_info, gesvdj_info) != TEST_CUSOLVER_NOT_SUPPORTED ||
          cusolverDnSgesvdjBatched(sh, 1, 6, 4, dev_a, 1024, dev_s, dev_u, 6, dev_v, 4, dev_work,
                                   lwork, dev_info, gesvdj_info, 2) !=
              TEST_CUSOLVER_NOT_SUPPORTED) {
        return 41;
      }
      if (cusolverDnDestroyGesvdjInfo(gesvdj_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnDestroyGesvdjInfo(gesvdj_info) != TEST_CUSOLVER_INVALID_VALUE ||
          cusolverDnDestroySyevjInfo(syevj_info) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnDestroySyevjInfo(syevj_info) != TEST_CUSOLVER_INVALID_VALUE ||
          cusolverDnDestroyParams(sparams) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnDestroyParams(sparams) != TEST_CUSOLVER_INVALID_VALUE ||
          cusolverDnDestroy(sh) != TEST_CUSOLVER_SUCCESS ||
          cusolverDnDestroy(sh) != TEST_CUSOLVER_NOT_INITIALIZED) {
        return 38;
      }
      /* Standalone libcusolver.so.11 smoke test */
      {
        char lib_path[4096];
        void* cs_dl = NULL;
        if (argv != NULL && argv[0] != NULL) {
          const char* slash = strrchr(argv[0], '/');
          if (slash != NULL) {
            const size_t dir_len = (size_t)(slash - argv[0]);
            if (dir_len + 32U < sizeof(lib_path)) {
              (void)memcpy(lib_path, argv[0], dir_len);
              (void)snprintf(lib_path + dir_len, sizeof(lib_path) - dir_len,
                             "/../libcusolver.so.11");
              cs_dl = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
            }
          }
        }
        if (cs_dl == NULL) {
          cs_dl = dlopen("../libcusolver.so.11", RTLD_NOW | RTLD_LOCAL);
        }
        if (cs_dl == NULL) {
          return 39;
        }
        typedef cusolverStatus_t (*fn_cs_create)(cusolverDnHandle_t*);
        typedef cusolverStatus_t (*fn_cs_destroy)(cusolverDnHandle_t);
        typedef cusolverStatus_t (*fn_cs_spotrf)(cusolverDnHandle_t, int, int, float*, int, float*,
                                                 int, int*);
        fn_cs_create p_cs_create = NULL;
        fn_cs_destroy p_cs_destroy = NULL;
        fn_cs_spotrf p_cs_spotrf = NULL;
        {
          void* sym = dlsym(cs_dl, "cusolverDnCreate");
          (void)memcpy(&p_cs_create, &sym, sizeof(sym));
          sym = dlsym(cs_dl, "cusolverDnDestroy");
          (void)memcpy(&p_cs_destroy, &sym, sizeof(sym));
          sym = dlsym(cs_dl, "cusolverDnSpotrf");
          (void)memcpy(&p_cs_spotrf, &sym, sizeof(sym));
        }
        cusolverDnHandle_t dl_sh = NULL;
        if (p_cs_create == NULL || p_cs_destroy == NULL || p_cs_spotrf == NULL ||
            p_cs_create(&dl_sh) != TEST_CUSOLVER_SUCCESS ||
            p_cs_spotrf(dl_sh, 0, 4, dev_a, 4, dev_work, 1, dev_info) != TEST_CUSOLVER_SUCCESS ||
            p_cs_destroy(dl_sh) != TEST_CUSOLVER_SUCCESS) {
          (void)dlclose(cs_dl);
          return 40;
        }
        (void)dlclose(cs_dl);
      }
      /* Batch 125: cuFFT 7-symbol shim tests (dual-export + standalone libcufft.so.11). */
      {
        typedef int test_cufft_handle;
        typedef int test_cufft_result;
        typedef test_cufft_result (*fn_cufft_create)(test_cufft_handle*);
        typedef test_cufft_result (*fn_cufft_destroy)(test_cufft_handle);
        typedef test_cufft_result (*fn_cufft_set_auto_alloc)(test_cufft_handle, int);
        typedef test_cufft_result (*fn_cufft_xt_make_plan_many)(
            test_cufft_handle, int, long long int*, long long int*, long long int, long long int,
            cudaDataType_t, long long int*, long long int, long long int, cudaDataType_t,
            long long int, size_t*, cudaDataType_t);
        typedef test_cufft_result (*fn_cufft_set_stream)(test_cufft_handle, cudaStream_t);
        typedef test_cufft_result (*fn_cufft_set_work_area)(test_cufft_handle, void*);
        typedef test_cufft_result (*fn_cufft_xt_exec)(test_cufft_handle, void*, void*, int);
        const cudaDataType_t kC32 = (cudaDataType_t)4;
        const cudaDataType_t kR64 = (cudaDataType_t)1;
        const cudaDataType_t kC64 = (cudaDataType_t)5;
        const cudaDataType_t kC16 = (cudaDataType_t)6;
        const int kFwd = -1;
        const int kInv = 1;
        const test_cufft_result kOk = 0;
        const test_cufft_result kInvalidPlan = 1;
        const test_cufft_result kInvalidVal = 4;
        const test_cufft_result kNotSupported = 16;

        char lib_path[4096];
        void* fft_dl = NULL;
        if (argv != NULL && argv[0] != NULL) {
          const char* slash = strrchr(argv[0], '/');
          if (slash != NULL) {
            const size_t dir_len = (size_t)(slash - argv[0]);
            if (dir_len + 32U < sizeof(lib_path)) {
              (void)memcpy(lib_path, argv[0], dir_len);
              (void)snprintf(lib_path + dir_len, sizeof(lib_path) - dir_len,
                             "/../libcufft.so.11");
              fft_dl = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
            }
          }
        }
        if (fft_dl == NULL) {
          fft_dl = dlopen("../libcufft.so.11", RTLD_NOW | RTLD_LOCAL);
        }
        if (fft_dl == NULL) {
          return 42;
        }
        fn_cufft_create p_create = NULL;
        fn_cufft_destroy p_destroy = NULL;
        fn_cufft_set_auto_alloc p_auto = NULL;
        fn_cufft_xt_make_plan_many p_plan = NULL;
        fn_cufft_set_stream p_stream = NULL;
        fn_cufft_set_work_area p_work = NULL;
        fn_cufft_xt_exec p_exec = NULL;
        {
          void* sym = dlsym(fft_dl, "cufftCreate");
          (void)memcpy(&p_create, &sym, sizeof(sym));
          sym = dlsym(fft_dl, "cufftDestroy");
          (void)memcpy(&p_destroy, &sym, sizeof(sym));
          sym = dlsym(fft_dl, "cufftSetAutoAllocation");
          (void)memcpy(&p_auto, &sym, sizeof(sym));
          sym = dlsym(fft_dl, "cufftXtMakePlanMany");
          (void)memcpy(&p_plan, &sym, sizeof(sym));
          sym = dlsym(fft_dl, "cufftSetStream");
          (void)memcpy(&p_stream, &sym, sizeof(sym));
          sym = dlsym(fft_dl, "cufftSetWorkArea");
          (void)memcpy(&p_work, &sym, sizeof(sym));
          sym = dlsym(fft_dl, "cufftXtExec");
          (void)memcpy(&p_exec, &sym, sizeof(sym));
        }
        if (p_create == NULL || p_destroy == NULL || p_auto == NULL || p_plan == NULL ||
            p_stream == NULL || p_work == NULL || p_exec == NULL) {
          (void)dlclose(fft_dl);
          return 43;
        }
        /* Also verify dual-export in libmetaflux-cublas-provider.so.1 (default namespace). */
        extern test_cufft_result cufftCreate(test_cufft_handle*);
        extern test_cufft_result cufftDestroy(test_cufft_handle);
        {
          test_cufft_handle prov_h = 0;
          if (cufftCreate(&prov_h) != kOk || prov_h <= 0 || cufftDestroy(prov_h) != kOk ||
              cufftDestroy(prov_h) != kInvalidPlan) {
            (void)dlclose(fft_dl);
            return 44;
          }
        }
        test_cufft_handle ph = 0;
        size_t ws = 999U;
        long long int n1[1] = {256};
        long long int n2[2] = {8, 16};
        long long int n3[3] = {4, 8, 16};
        long long int n_one[1] = {1};
        long long int n_8k[1] = {8192};
        long long int n_16k[1] = {16384};
        long long int n_bad[1] = {300};
        long long int bad_embed[2] = {8, 32};
        void* fft_in = (void*)(uintptr_t)UINT64_C(0x50000000);
        void* fft_out = (void*)(uintptr_t)UINT64_C(0x50000800);
        void* fft_ws = (void*)(uintptr_t)UINT64_C(0x50001000);
        if (p_create(NULL) != kInvalidVal || p_create(&ph) != kOk || ph <= 0 ||
            p_auto(ph, 0) != kOk || p_stream(ph, NULL) != kOk || p_work(ph, NULL) != kOk ||
            p_exec(ph, fft_in, fft_out, kFwd) != kInvalidPlan) {
          (void)dlclose(fft_dl);
          return 45;
        }
        /* 1D C2C fwd/inv (out-of-place & in-place) + N=1 copy */
        if (p_plan(ph, 1, n1, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 4, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_in, fft_out, kInv) != kOk ||
            p_exec(ph, fft_out, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_in, fft_out, 0) != kInvalidVal ||
            p_plan(ph, 1, n_one, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 2, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_out, fft_out, kFwd) != kOk) {
          (void)p_destroy(ph);
          (void)dlclose(fft_dl);
          return 46;
        }
        /* 1D/2D/3D R2C & C2R + wrong direction rejection + auto-scratch C2R */
        if (p_plan(ph, 1, n1, NULL, 1, 1, CUDA_R_32F, NULL, 1, 1, kC32, 3, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_in, fft_out, kInv) != kInvalidVal ||
            p_plan(ph, 1, n1, NULL, 1, 1, kC32, NULL, 1, 1, CUDA_R_32F, 3, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kInv) != kOk ||
            p_exec(ph, fft_in, fft_out, kFwd) != kInvalidVal ||
            p_plan(ph, 2, n2, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 2, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_plan(ph, 3, n3, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 2, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kInv) != kOk ||
            p_plan(ph, 2, n2, NULL, 1, 1, CUDA_R_32F, NULL, 1, 1, kC32, 2, &ws, kC32) != kOk ||
            ws != 0U || p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_out, fft_out, kFwd) != kNotSupported ||
            p_plan(ph, 2, n2, NULL, 1, 1, kC32, NULL, 1, 1, CUDA_R_32F, 2, &ws, kC32) != kOk ||
            ws != (size_t)(2U * 8U * 9U * 8U) ||
            p_work(ph, fft_ws) != kOk || p_exec(ph, fft_in, fft_out, kInv) != kOk ||
            p_work(ph, NULL) != kOk || p_exec(ph, fft_in, fft_out, kInv) != kOk ||
            p_plan(ph, 3, n3, NULL, 1, 1, CUDA_R_32F, NULL, 1, 1, kC32, 1, &ws, kC32) != kOk ||
            p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_plan(ph, 3, n3, NULL, 1, 1, kC32, NULL, 1, 1, CUDA_R_32F, 1, &ws, kC32) != kOk ||
            ws != (size_t)(4U * 8U * 9U * 8U) ||
            p_work(ph, fft_ws) != kOk || p_exec(ph, fft_in, fft_out, kInv) != kOk) {
          (void)p_destroy(ph);
          (void)dlclose(fft_dl);
          return 47;
        }
        /* N=8192 (13 passes, odd) & N=16384 (14 passes, even) Stockham C2C + aliasing guard */
        if (p_plan(ph, 1, n_8k, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 2, &ws, kC32) != kOk ||
            ws != (size_t)(2U * 8192U * 8U) ||
            p_work(ph, fft_in) != kOk || p_exec(ph, fft_in, fft_out, kFwd) != kInvalidVal ||
            p_work(ph, fft_ws) != kOk || p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_out, fft_out, kInv) != kOk ||
            p_plan(ph, 1, n_16k, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 1, &ws, kC32) != kOk ||
            ws != (size_t)(16384U * 8U) ||
            p_exec(ph, fft_in, fft_out, kFwd) != kOk ||
            p_exec(ph, fft_out, fft_out, kInv) != kOk) {
          (void)p_destroy(ph);
          (void)dlclose(fft_dl);
          return 48;
        }
        /* Clean CUFFT_NOT_SUPPORTED for non-pow2, FP64, FP16, N>4096 R2C/C2R, non-contig embed */
        if (p_plan(ph, 1, n_bad, NULL, 1, 1, kC32, NULL, 1, 1, kC32, 1, &ws, kC32) !=
                kNotSupported ||
            p_plan(ph, 1, n1, NULL, 1, 1, kC64, NULL, 1, 1, kC64, 1, &ws, kC64) !=
                kNotSupported ||
            p_plan(ph, 1, n1, NULL, 1, 1, kR64, NULL, 1, 1, kC64, 1, &ws, kC64) !=
                kNotSupported ||
            p_plan(ph, 1, n1, NULL, 1, 1, kC16, NULL, 1, 1, kC16, 1, &ws, kC16) !=
                kNotSupported ||
            p_plan(ph, 1, n_8k, NULL, 1, 1, CUDA_R_32F, NULL, 1, 1, kC32, 1, &ws, kC32) !=
                kNotSupported ||
            p_plan(ph, 1, n_8k, NULL, 1, 1, kC32, NULL, 1, 1, CUDA_R_32F, 1, &ws, kC32) !=
                kNotSupported ||
            p_plan(ph, 2, n2, bad_embed, 1, 256, kC32, NULL, 1, 1, kC32, 2, &ws, kC32) !=
                kNotSupported ||
            p_destroy(ph) != kOk || p_destroy(ph) != kInvalidPlan) {
          (void)dlclose(fft_dl);
          return 49;
        }
        (void)dlclose(fft_dl);
      }
    }
  }
  /* Batch 133: check 64 — cusolverDnSgetrf n=576 (>512) with heavy pivoting routes trailing
     slab swaps through GPU slaswp mode 7 (batch=1, flags=7, grid_x=(ncols+255)/256). */
  {
    void* cdl = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    void* solv_dl = dlopen("./libcusolver.so.11", RTLD_NOW | RTLD_LOCAL);
    if (solv_dl == NULL) {
      solv_dl = dlopen("./libmetaflux-cublas-provider.so.1", RTLD_NOW | RTLD_LOCAL);
    }
    if (cdl != NULL && solv_dl != NULL) {
      typedef int (*fn_cs_create)(void**);
      typedef int (*fn_cs_destroy)(void*);
      typedef int (*fn_cs_sgetrf)(void*, int, int, float*, int, float*, int*, int*);
      typedef int (*fn_htod)(unsigned long long, const void*, size_t);
      typedef unsigned int (*fn_get_sw)(void);
      fn_cs_create p_create = NULL;
      fn_cs_destroy p_destroy = NULL;
      fn_cs_sgetrf p_sgetrf = NULL;
      fn_htod p_htod = NULL;
      fn_get_sw p_get_sw = NULL;
      void* ch = NULL;
      const int n576 = 576;
      const size_t mat_b = (size_t)n576 * (size_t)n576 * sizeof(float);
      float* h_m = (float*)calloc((size_t)n576 * (size_t)n576, sizeof(float));
      void* sym_c = dlsym(solv_dl, "cusolverDnCreate");
      void* sym_d = dlsym(solv_dl, "cusolverDnDestroy");
      void* sym_g = dlsym(solv_dl, "cusolverDnSgetrf");
      void* sym_h = dlsym(cdl, "cuMemcpyHtoD_v2");
      void* sym_sw = dlsym(cdl, "mf_fake_get_slaswp_calls");
      (void)memcpy(&p_create, &sym_c, sizeof(p_create));
      (void)memcpy(&p_destroy, &sym_d, sizeof(p_destroy));
      (void)memcpy(&p_sgetrf, &sym_g, sizeof(p_sgetrf));
      (void)memcpy(&p_htod, &sym_h, sizeof(p_htod));
      (void)memcpy(&p_get_sw, &sym_sw, sizeof(p_get_sw));
      if (p_create != NULL && p_destroy != NULL && p_sgetrf != NULL && p_htod != NULL &&
          h_m != NULL && p_create(&ch) == 0) {
        /* Anti-diagonal matrix forces pivoting on every panel k=0..511. */
        for (int c = 0; c < n576; ++c) {
          h_m[(size_t)c * (size_t)n576 + (size_t)(n576 - 1 - c)] = 2.0F;
          h_m[(size_t)c * (size_t)n576 + (size_t)c] = 0.5F;
        }
        float* d_a = (float*)(uintptr_t)UINT64_C(0x60000000);
        int* d_ipiv = (int*)(uintptr_t)UINT64_C(0x50000000);
        int* d_info = (int*)(uintptr_t)UINT64_C(0x50004000);
        const unsigned int sw_before = (p_get_sw != NULL) ? p_get_sw() : 0U;
        if (p_htod((unsigned long long)(uintptr_t)d_a, h_m, mat_b) != 0 ||
            p_sgetrf(ch, n576, n576, d_a, n576, NULL, d_ipiv, d_info) != 0 ||
            p_get_sw == NULL || p_get_sw() <= sw_before) {
          free(h_m);
          (void)p_destroy(ch);
          (void)dlclose(solv_dl);
          (void)dlclose(cdl);
          return 64;
        }
        (void)p_destroy(ch);
      }
      free(h_m);
    }
    if (solv_dl != NULL) {
      (void)dlclose(solv_dl);
    }
    if (cdl != NULL) {
      (void)dlclose(cdl);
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

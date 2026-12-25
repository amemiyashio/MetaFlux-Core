#define _GNU_SOURCE

#include "internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MF_CUSOLVER_HANDLE_MAGIC UINT32_C(0x4d46534c)
#define MF_CUSOLVER_PARAMS_MAGIC UINT32_C(0x4d465350)
#define MF_CUSOLVER_SYEVJ_MAGIC UINT32_C(0x4d465345)
#define MF_CUSOLVER_GESVDJ_MAGIC UINT32_C(0x4d465356)
#define MF_CUSOLVER_DEFAULT_SWEEPS UINT32_C(100)

typedef enum mf_cusolver_status {
  CUSOLVER_STATUS_SUCCESS = 0,
  CUSOLVER_STATUS_NOT_INITIALIZED = 1,
  CUSOLVER_STATUS_ALLOC_FAILED = 2,
  CUSOLVER_STATUS_INVALID_VALUE = 3,
  CUSOLVER_STATUS_ARCH_MISMATCH = 4,
  CUSOLVER_STATUS_MAPPING_ERROR = 5,
  CUSOLVER_STATUS_EXECUTION_FAILED = 6,
  CUSOLVER_STATUS_INTERNAL_ERROR = 7,
  CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
  CUSOLVER_STATUS_NOT_SUPPORTED = 9
} cusolverStatus_t;

typedef enum mf_cusolver_eig_mode {
  CUSOLVER_EIG_MODE_NOVECTOR = 0,
  CUSOLVER_EIG_MODE_VECTOR = 1
} cusolverEigMode_t;

typedef int cublasFillMode_t;
typedef int cublasSideMode_t;

struct cusolverDnContext {
  uint32_t magic;
  cublasHandle_t cublas;
  struct cusolverDnContext* next;
};
typedef struct cusolverDnContext* cusolverDnHandle_t;

struct cusolverDnParams {
  uint32_t magic;
  struct cusolverDnParams* next;
};
typedef struct cusolverDnParams* cusolverDnParams_t;

struct syevjInfo {
  uint32_t magic;
  double tolerance;
  int max_sweeps;
  int sort_eig;
  int executed_sweeps;
  double residual;
  struct syevjInfo* next;
};
typedef struct syevjInfo* syevjInfo_t;

struct gesvdjInfo {
  uint32_t magic;
  double tolerance;
  int max_sweeps;
  int sort_svd;
  int executed_sweeps;
  double residual;
  struct gesvdjInfo* next;
};
typedef struct gesvdjInfo* gesvdjInfo_t;

static struct cusolverDnContext* mf_cusolver_handles;
static struct cusolverDnParams* mf_cusolver_params;
static struct syevjInfo* mf_cusolver_syevj_infos;
static struct gesvdjInfo* mf_cusolver_gesvdj_infos;

static cusolverStatus_t mf_cusolver_from_cublas(cublasStatus_t status) {
  switch (status) {
  case CUBLAS_STATUS_SUCCESS:
    return CUSOLVER_STATUS_SUCCESS;
  case CUBLAS_STATUS_NOT_INITIALIZED:
    return CUSOLVER_STATUS_NOT_INITIALIZED;
  case CUBLAS_STATUS_ALLOC_FAILED:
    return CUSOLVER_STATUS_ALLOC_FAILED;
  case CUBLAS_STATUS_INVALID_VALUE:
    return CUSOLVER_STATUS_INVALID_VALUE;
  case CUBLAS_STATUS_ARCH_MISMATCH:
    return CUSOLVER_STATUS_ARCH_MISMATCH;
  case CUBLAS_STATUS_MAPPING_ERROR:
    return CUSOLVER_STATUS_MAPPING_ERROR;
  case CUBLAS_STATUS_EXECUTION_FAILED:
    return CUSOLVER_STATUS_EXECUTION_FAILED;
  case CUBLAS_STATUS_NOT_SUPPORTED:
    return CUSOLVER_STATUS_NOT_SUPPORTED;
  default:
    return CUSOLVER_STATUS_INTERNAL_ERROR;
  }
}

static struct cusolverDnContext* mf_cusolver_find_handle_locked(cusolverDnHandle_t handle) {
  struct cusolverDnContext* cur = mf_cusolver_handles;
  while (cur != NULL) {
    if (cur == handle && cur->magic == MF_CUSOLVER_HANDLE_MAGIC) {
      return cur;
    }
    cur = cur->next;
  }
  return NULL;
}

static struct cublasContext* mf_cusolver_cublas_locked(cusolverDnHandle_t handle) {
  struct cusolverDnContext* sh = mf_cusolver_find_handle_locked(handle);
  if (sh == NULL) {
    return NULL;
  }
  return mf_cublas_find_locked(sh->cublas);
}

static struct syevjInfo* mf_cusolver_find_syevj_locked(syevjInfo_t info) {
  struct syevjInfo* cur = mf_cusolver_syevj_infos;
  while (cur != NULL) {
    if (cur == info && cur->magic == MF_CUSOLVER_SYEVJ_MAGIC) {
      return cur;
    }
    cur = cur->next;
  }
  return NULL;
}

static struct gesvdjInfo* mf_cusolver_find_gesvdj_locked(gesvdjInfo_t info) {
  struct gesvdjInfo* cur = mf_cusolver_gesvdj_infos;
  while (cur != NULL) {
    if (cur == info && cur->magic == MF_CUSOLVER_GESVDJ_MAGIC) {
      return cur;
    }
    cur = cur->next;
  }
  return NULL;
}

static int mf_cusolver_uplo_valid(cublasFillMode_t uplo) { return uplo == 0 || uplo == 1; }

static int mf_cusolver_side_valid(cublasSideMode_t side) { return side == 0 || side == 1; }

static int mf_cusolver_op_valid(cublasOperation_t op) {
  return op == CUBLAS_OP_N || op == CUBLAS_OP_T || op == CUBLAS_OP_C;
}

static int mf_cusolver_eig_mode_valid(cusolverEigMode_t jobz) {
  return jobz == CUSOLVER_EIG_MODE_NOVECTOR || jobz == CUSOLVER_EIG_MODE_VECTOR;
}

static char mf_cusolver_upper_job(signed char job) {
  if (job >= 'a' && job <= 'z') {
    return (char)(job - ('a' - 'A'));
  }
  return (char)job;
}

/* ==================== Handle, Stream, Params, Info ==================== */

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* handle) {
  struct cusolverDnContext* created = NULL;
  cublasHandle_t cublas = NULL;
  cublasStatus_t cb_st = CUBLAS_STATUS_SUCCESS;
  if (handle == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  *handle = NULL;
  cb_st = cublasCreate_v2(&cublas);
  if (cb_st != CUBLAS_STATUS_SUCCESS) {
    return mf_cusolver_from_cublas(cb_st);
  }
  created = (struct cusolverDnContext*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    (void)cublasDestroy_v2(cublas);
    return CUSOLVER_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUSOLVER_HANDLE_MAGIC;
  created->cublas = cublas;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cusolver_handles;
  mf_cusolver_handles = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *handle = created;
  return CUSOLVER_STATUS_SUCCESS;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t handle) {
  struct cusolverDnContext** link = NULL;
  cublasHandle_t owned = NULL;
  int found = 0;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cusolver_handles;
  while (*link != NULL && *link != handle) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUSOLVER_HANDLE_MAGIC) {
    struct cusolverDnContext* cur = *link;
    *link = cur->next;
    owned = cur->cublas;
    cur->magic = UINT32_C(0);
    cur->cublas = NULL;
    free(cur);
    found = 1;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  if (found == 0) {
    return CUSOLVER_STATUS_NOT_INITIALIZED;
  }
  return mf_cusolver_from_cublas(cublasDestroy_v2(owned));
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t handle,
                                                       cudaStream_t streamId) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    cur->stream = streamId;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t handle,
                                                       cudaStream_t* streamId) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (streamId == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *streamId = cur->stream;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* params) {
  struct cusolverDnParams* created = NULL;
  if (params == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  *params = NULL;
  created = (struct cusolverDnParams*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUSOLVER_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUSOLVER_PARAMS_MAGIC;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cusolver_params;
  mf_cusolver_params = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *params = created;
  return CUSOLVER_STATUS_SUCCESS;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t params) {
  struct cusolverDnParams** link = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cusolver_params;
  while (*link != NULL && *link != params) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUSOLVER_PARAMS_MAGIC) {
    struct cusolverDnParams* cur = *link;
    *link = cur->next;
    cur->magic = UINT32_C(0);
    free(cur);
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* info) {
  struct syevjInfo* created = NULL;
  if (info == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  *info = NULL;
  created = (struct syevjInfo*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUSOLVER_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUSOLVER_SYEVJ_MAGIC;
  created->tolerance = 1.0e-7;
  created->max_sweeps = (int)MF_CUSOLVER_DEFAULT_SWEEPS;
  created->sort_eig = 1;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cusolver_syevj_infos;
  mf_cusolver_syevj_infos = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *info = created;
  return CUSOLVER_STATUS_SUCCESS;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t info) {
  struct syevjInfo** link = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cusolver_syevj_infos;
  while (*link != NULL && *link != info) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUSOLVER_SYEVJ_MAGIC) {
    struct syevjInfo* cur = *link;
    *link = cur->next;
    cur->magic = UINT32_C(0);
    free(cur);
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjSetTolerance(syevjInfo_t info,
                                                                double tolerance) {
  struct syevjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  if (tolerance < 0.0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_find_syevj_locked(info);
  if (cur != NULL) {
    cur->tolerance = tolerance;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjSetMaxSweeps(syevjInfo_t info, int max_sweeps) {
  struct syevjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  if (max_sweeps <= 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_find_syevj_locked(info);
  if (cur != NULL) {
    cur->max_sweeps = max_sweeps;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjSetSortEig(syevjInfo_t info, int sort_eig) {
  struct syevjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_find_syevj_locked(info);
  if (cur != NULL) {
    cur->sort_eig = sort_eig != 0 ? 1 : 0;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjGetSweeps(cusolverDnHandle_t handle,
                                                             syevjInfo_t info,
                                                             int* executed_sweeps) {
  struct syevjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    cur = mf_cusolver_find_syevj_locked(info);
    if (cur == NULL || executed_sweeps == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *executed_sweeps = cur->executed_sweeps;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevjGetResidual(cusolverDnHandle_t handle,
                                                               syevjInfo_t info, double* residual) {
  struct syevjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    cur = mf_cusolver_find_syevj_locked(info);
    if (cur == NULL || residual == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *residual = cur->residual;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnCreateGesvdjInfo(gesvdjInfo_t* info) {
  struct gesvdjInfo* created = NULL;
  if (info == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  *info = NULL;
  created = (struct gesvdjInfo*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    return CUSOLVER_STATUS_ALLOC_FAILED;
  }
  created->magic = MF_CUSOLVER_GESVDJ_MAGIC;
  created->tolerance = 1.0e-7;
  created->max_sweeps = (int)MF_CUSOLVER_DEFAULT_SWEEPS;
  created->sort_svd = 1;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->next = mf_cusolver_gesvdj_infos;
  mf_cusolver_gesvdj_infos = created;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  *info = created;
  return CUSOLVER_STATUS_SUCCESS;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnDestroyGesvdjInfo(gesvdjInfo_t info) {
  struct gesvdjInfo** link = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cusolver_gesvdj_infos;
  while (*link != NULL && *link != info) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUSOLVER_GESVDJ_MAGIC) {
    struct gesvdjInfo* cur = *link;
    *link = cur->next;
    cur->magic = UINT32_C(0);
    free(cur);
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjSetTolerance(gesvdjInfo_t info,
                                                                 double tolerance) {
  struct gesvdjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  if (tolerance < 0.0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_find_gesvdj_locked(info);
  if (cur != NULL) {
    cur->tolerance = tolerance;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo_t info,
                                                                 int max_sweeps) {
  struct gesvdjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  if (max_sweeps <= 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_find_gesvdj_locked(info);
  if (cur != NULL) {
    cur->max_sweeps = max_sweeps;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjSetSortEig(gesvdjInfo_t info, int sort_svd) {
  struct gesvdjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_INVALID_VALUE;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_find_gesvdj_locked(info);
  if (cur != NULL) {
    cur->sort_svd = sort_svd != 0 ? 1 : 0;
    status = CUSOLVER_STATUS_SUCCESS;
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjGetSweeps(cusolverDnHandle_t handle,
                                                              gesvdjInfo_t info,
                                                              int* executed_sweeps) {
  struct gesvdjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    cur = mf_cusolver_find_gesvdj_locked(info);
    if (cur == NULL || executed_sweeps == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *executed_sweeps = cur->executed_sweeps;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdjGetResidual(cusolverDnHandle_t handle,
                                                                gesvdjInfo_t info,
                                                                double* residual) {
  struct gesvdjInfo* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    cur = mf_cusolver_find_gesvdj_locked(info);
    if (cur == NULL || residual == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *residual = cur->residual;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

/* ==================== Cholesky (potrf / potrs) ==================== */

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrf_bufferSize(cusolverDnHandle_t handle,
                                                               cublasFillMode_t uplo, int n,
                                                               float* A, int lda, int* Lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_uplo_valid(uplo) || n < 0 || lda < (n > 0 ? n : 1) || Lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *Lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static cusolverStatus_t mf_cusolver_ensure_scratch_locked(struct cublasContext* cur,
                                                          mf_cu_device_pointer* slot,
                                                          size_t* cap_bytes, size_t need_bytes,
                                                          mf_cu_device_pointer* out_ptr) {
  if (cur == NULL || slot == NULL || cap_bytes == NULL || out_ptr == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  *out_ptr = (mf_cu_device_pointer)0;
  if (need_bytes == (size_t)0) {
    return CUSOLVER_STATUS_SUCCESS;
  }
  if (*slot != (mf_cu_device_pointer)0 && *cap_bytes >= need_bytes) {
    *out_ptr = *slot;
    return CUSOLVER_STATUS_SUCCESS;
  }
  if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
    return CUSOLVER_STATUS_NOT_SUPPORTED;
  }
  if (*slot != (mf_cu_device_pointer)0) {
    (void)cur->driver.mem_free(*slot);
    *slot = (mf_cu_device_pointer)0;
    *cap_bytes = (size_t)0;
  }
  {
    mf_cu_device_pointer ptr = (mf_cu_device_pointer)0;
    const cusolverStatus_t st =
        mf_cusolver_from_cublas(mf_cublas_map_driver_status(cur->driver.mem_alloc(&ptr, need_bytes)));
    if (st != CUSOLVER_STATUS_SUCCESS || ptr == (mf_cu_device_pointer)0) {
      return st != CUSOLVER_STATUS_SUCCESS ? st : CUSOLVER_STATUS_ALLOC_FAILED;
    }
    *slot = ptr;
    *cap_bytes = need_bytes;
    *out_ptr = ptr;
  }
  return CUSOLVER_STATUS_SUCCESS;
}

static float mf_cusolver_sqrtf(float x);

static void mf_cusolver_spotf2_host(int uplo, int n, float* a, int lda, int* out_info) {
  const size_t ulda = (size_t)(uint32_t)lda;
  *out_info = 0;
  if (uplo == 0) {
    for (int j = 0; j < n; ++j) {
      float* col_j = a + (size_t)(uint32_t)j * ulda;
      float ajj = col_j[j];
      for (int k = 0; k < j; ++k) {
        const float ljk = a[(size_t)(uint32_t)k * ulda + (size_t)(uint32_t)j];
        ajj -= ljk * ljk;
      }
      if (!(ajj > 0.0F)) {
        *out_info = j + 1;
        return;
      }
      ajj = mf_cusolver_sqrtf(ajj);
      col_j[j] = ajj;
      if (j + 1 < n) {
        const float inv = 1.0F / ajj;
        int k = 0;
        for (; k + 3 < j; k += 4) {
          const float* c0 = a + (size_t)(uint32_t)k * ulda;
          const float* c1 = c0 + ulda;
          const float* c2 = c1 + ulda;
          const float* c3 = c2 + ulda;
          const float l0 = c0[j];
          const float l1 = c1[j];
          const float l2 = c2[j];
          const float l3 = c3[j];
          for (int i = j + 1; i < n; ++i) {
            col_j[i] -= c0[i] * l0 + c1[i] * l1 + c2[i] * l2 + c3[i] * l3;
          }
        }
        for (; k < j; ++k) {
          const float* col_k = a + (size_t)(uint32_t)k * ulda;
          const float ljk = col_k[j];
          if (ljk != 0.0F) {
            for (int i = j + 1; i < n; ++i) {
              col_j[i] -= col_k[i] * ljk;
            }
          }
        }
        for (int i = j + 1; i < n; ++i) {
          col_j[i] *= inv;
        }
      }
    }
  } else {
    for (int j = 0; j < n; ++j) {
      float* col_j = a + (size_t)(uint32_t)j * ulda;
      for (int i = 0; i < j; ++i) {
        const float* col_i = a + (size_t)(uint32_t)i * ulda;
        float sum = col_j[i];
        for (int k = 0; k < i; ++k) {
          sum -= col_i[k] * col_j[k];
        }
        col_j[i] = sum / col_i[i];
      }
      float ajj = col_j[j];
      for (int k = 0; k < j; ++k) {
        const float ukj = col_j[k];
        ajj -= ukj * ukj;
      }
      if (!(ajj > 0.0F)) {
        *out_info = j + 1;
        return;
      }
      col_j[j] = mf_cusolver_sqrtf(ajj);
    }
  }
}

static cusolverStatus_t mf_cusolver_spotrf_locked(struct cublasContext* cur, cublasFillMode_t uplo,
                                                  int n, float* A, int lda, int* devInfo) {
  if (!mf_cusolver_uplo_valid(uplo) || n < 0 || lda < (n > 0 ? n : 1) || devInfo == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (n == 0) {
    return mf_cusolver_from_cublas(
        mf_cublas_zero_device_bytes_locked(cur, (mf_cu_device_pointer)(uintptr_t)devInfo,
                                           sizeof(int32_t)));
  }
  if (A == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  {
    const uint64_t a_tot = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint32_t flags = (uplo == 1) ? UINT32_C(8) : UINT32_C(0);
    const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
    const mf_cu_device_pointer info_ptr = (mf_cu_device_pointer)(uintptr_t)devInfo;
    if (a_tot > UINT32_MAX) {
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
    /* Host L1/L2-hot Cholesky for contiguous square 64 <= n <= 512: single DtoH+HtoD round-trip,
       preserves the strict opposite triangle bit-exact without GPU panel/sync overhead. */
    if (n >= 64 && n <= 512 && lda == n &&
        (uint64_t)(uint32_t)n <= SIZE_MAX / ((uint64_t)(uint32_t)n * sizeof(float))) {
      const size_t mat_bytes = (size_t)(uint32_t)n * (size_t)(uint32_t)n * sizeof(float);
      float* h_a = (float*)malloc(mat_bytes);
      cusolverStatus_t st = (h_a != NULL) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_ALLOC_FAILED;
      int32_t h_info = 0;
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_a, a_ptr, mat_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        mf_cusolver_spotf2_host(uplo, n, h_a, n, &h_info);
        if (h_info == 0) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_ptr, h_a, mat_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, info_ptr, &h_info, sizeof(h_info)));
        }
      }
      free(h_a);
      return st;
    }
    /* Right-looking blocked Cholesky (NB=64) with host spotf2 panels for contiguous n > 512:
       eliminates per-panel GPU launches and p_info syncs while offloading trailing TRSM+SGEMM
       to GPU BLAS-3 and preserving the strict opposite triangle via a single bulk merge. */
    if (n > 512 && lda == n && (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n <= UINT32_MAX &&
        (uint64_t)(uint32_t)n <= (SIZE_MAX - 512U) / (((uint64_t)(uint32_t)n + 1U) * sizeof(float)) &&
        cur->driver.mem_alloc != NULL && cur->driver.mem_free != NULL) {
      const int nb = 64;
      const uint32_t un = (uint32_t)n;
      const size_t mat_bytes = (size_t)un * (size_t)un * sizeof(float);
      const size_t pad_bytes = (size_t)un * sizeof(float);
      const size_t info_off = (mat_bytes + pad_bytes + 255U) & ~(size_t)255U;
      const size_t scr_bytes = info_off + 256U;
      mf_cu_device_pointer scr = (mf_cu_device_pointer)0;
      float* h_orig = (float*)malloc(mat_bytes);
      float* h_fact = (float*)malloc(mat_bytes);
      cusolverStatus_t st = (h_orig != NULL && h_fact != NULL) ? CUSOLVER_STATUS_SUCCESS
                                                               : CUSOLVER_STATUS_ALLOC_FAILED;
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_ensure_scratch_locked(
            cur, &cur->cusolver_scratch, &cur->cusolver_scratch_bytes, scr_bytes, &scr);
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        float* w_host_alias = (float*)(uintptr_t)scr;
        const float neg_one = -1.0F;
        const float one = 1.0F;
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(cur, scr, a_ptr, mat_bytes));
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_orig, a_ptr, mat_bytes));
        }
        int failed = 0;
        for (int k = 0; st == CUSOLVER_STATUS_SUCCESS && k < n; k += nb) {
          const int jb = (n - k < nb) ? (n - k) : nb;
          const int rem = n - k - jb;
          const size_t col_k_off = (size_t)(uint32_t)k * (size_t)un;
          const size_t slab_bytes = (size_t)(uint32_t)jb * (size_t)un * sizeof(float);
          const uint64_t kk_off = (col_k_off + (size_t)(uint32_t)k) * sizeof(float);
          const mf_cu_device_pointer w_kk = scr + kk_off;
          int32_t h_info = 0;
          if (k > 0) {
            st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
                cur, h_fact + col_k_off, scr + col_k_off * sizeof(float), slab_bytes));
          } else {
            (void)memcpy(h_fact, h_orig, slab_bytes);
          }
          if (st == CUSOLVER_STATUS_SUCCESS) {
            mf_cusolver_spotf2_host(uplo, jb, h_fact + col_k_off + (size_t)(uint32_t)k, n, &h_info);
            if (h_info > 0) {
              const int32_t full_info = (int32_t)k + h_info;
              st = mf_cusolver_from_cublas(
                  mf_cublas_copy_htod_locked(cur, info_ptr, &full_info, sizeof(full_info)));
              failed = 1;
              break;
            }
            if (rem > 0) {
              st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
                  cur, scr + col_k_off * sizeof(float), h_fact + col_k_off, slab_bytes));
            }
          }
          if (st == CUSOLVER_STATUS_SUCCESS && rem > 0) {
            const float* w_kk_f = (const float*)(uintptr_t)w_kk;
            const uint64_t next_off = ((uint64_t)(uint32_t)(k + jb) * (uint64_t)un +
                                       (uint64_t)(uint32_t)(k + jb)) *
                                      sizeof(float);
            float* w_22_f = w_host_alias + (next_off / sizeof(float));
            if (uplo == 0) {
              float* w_21_f = w_host_alias + (uint64_t)(uint32_t)k * (uint64_t)un +
                              (uint64_t)(uint32_t)(k + jb);
              st = mf_cusolver_from_cublas(mf_cublas_trsm_submit_locked(
                  cur, 1, 0, CUBLAS_OP_T, 0, rem, jb, UINT32_C(0x3f800000), w_kk_f, n, w_21_f, n));
              if (st == CUSOLVER_STATUS_SUCCESS) {
                st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                    cur, CUBLAS_OP_N, CUBLAS_OP_T, rem, rem, jb, &neg_one, w_21_f, n, w_21_f, n,
                    &one, w_22_f, n));
              }
            } else {
              float* w_12_f = w_host_alias + (uint64_t)(uint32_t)(k + jb) * (uint64_t)un +
                              (uint64_t)(uint32_t)k;
              st = mf_cusolver_from_cublas(mf_cublas_trsm_submit_locked(
                  cur, 0, 1, CUBLAS_OP_T, 0, jb, rem, UINT32_C(0x3f800000), w_kk_f, n, w_12_f, n));
              if (st == CUSOLVER_STATUS_SUCCESS) {
                st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                    cur, CUBLAS_OP_T, CUBLAS_OP_N, rem, rem, jb, &neg_one, w_12_f, n, w_12_f, n,
                    &one, w_22_f, n));
              }
            }
          }
        }
        if (st == CUSOLVER_STATUS_SUCCESS && failed == 0) {
          const int last_k = ((n - 1) / nb) * nb;
          if (last_k > 0) {
            st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
                cur, h_fact, scr, (size_t)(uint32_t)last_k * (size_t)un * sizeof(float)));
          }
          if (st == CUSOLVER_STATUS_SUCCESS) {
            for (int c = 0; c < n; ++c) {
              const size_t col_off = (size_t)(uint32_t)c * (size_t)un;
              if (uplo == 0) {
                const size_t keep = (size_t)(uint32_t)(n - c);
                (void)memcpy(h_orig + col_off + (size_t)(uint32_t)c,
                             h_fact + col_off + (size_t)(uint32_t)c, keep * sizeof(float));
              } else {
                const size_t keep = (size_t)(uint32_t)(c + 1);
                (void)memcpy(h_orig + col_off, h_fact + col_off, keep * sizeof(float));
              }
            }
            st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_ptr, h_orig, mat_bytes));
          }
          if (st == CUSOLVER_STATUS_SUCCESS) {
            st = mf_cusolver_from_cublas(
                mf_cublas_zero_device_bytes_locked(cur, info_ptr, sizeof(int32_t)));
          }
        }
      }
      free(h_orig);
      free(h_fact);
      return st;
    }
    return mf_cusolver_from_cublas(mf_cublas_launch_cusolver_dense_locked(
        cur, a_ptr, a_ptr, a_ptr, info_ptr, UINT32_C(1), flags, (uint32_t)n, (uint32_t)n,
        UINT32_C(0), (uint32_t)lda));
  }
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrf(cusolverDnHandle_t handle,
                                                    cublasFillMode_t uplo, int n, float* A, int lda,
                                                    float* Workspace, int Lwork, int* devInfo) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)Workspace;
  if (Lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_spotrf_locked(cur, uplo, n, A, lda, devInfo);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrfBatched(cusolverDnHandle_t handle,
                                                           cublasFillMode_t uplo, int n,
                                                           float* Aarray[], int lda, int* infoArray,
                                                           int batchSize) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  float* a_stack[64];
  float** a_ptrs = a_stack;
  int heap_alloc = 0;
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (!mf_cusolver_uplo_valid(uplo) || n < 0 || batchSize < 0 || lda < (n > 0 ? n : 1)) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0) {
    status = CUSOLVER_STATUS_SUCCESS;
    goto done;
  }
  if (infoArray == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n == 0) {
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)infoArray, (size_t)batchSize * sizeof(int32_t)));
    goto done;
  }
  if (Aarray == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((size_t)batchSize > 64U) {
    a_ptrs = (float**)malloc((size_t)batchSize * sizeof(*a_ptrs));
    if (a_ptrs == NULL) {
      status = CUSOLVER_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  status = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
      cur, a_ptrs, (mf_cu_device_pointer)(uintptr_t)Aarray, (size_t)batchSize * sizeof(void*)));
  for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
    if (a_ptrs[i] == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
      break;
    }
  }
  if (status == CUSOLVER_STATUS_SUCCESS) {
    const uint64_t a_mat_elems = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t a_tot_elems = (uint64_t)(uint32_t)batchSize * a_mat_elems;
    if (a_tot_elems == UINT64_C(0) || a_tot_elems > UINT32_MAX ||
        a_tot_elems > SIZE_MAX / sizeof(float)) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const size_t a_stride_bytes = (size_t)(a_mat_elems * sizeof(float));
      const int a_contig =
          mf_cublas_ptrs_uniform_stride((const void* const*)a_ptrs, batchSize, a_stride_bytes);
      mf_cu_device_pointer a_base = (mf_cu_device_pointer)(uintptr_t)a_ptrs[0];
      if (a_contig == 0) {
        if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
          status = CUSOLVER_STATUS_NOT_SUPPORTED;
        } else {
          status = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
              cur->driver.mem_alloc(&a_scr, (size_t)(a_tot_elems * sizeof(float)))));
          for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
            status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
                cur, a_scr + (uint64_t)(uint32_t)i * (uint64_t)a_stride_bytes,
                (mf_cu_device_pointer)(uintptr_t)a_ptrs[i], a_stride_bytes));
          }
          a_base = a_scr;
        }
      }
      if (status == CUSOLVER_STATUS_SUCCESS) {
        const uint32_t flags = (uplo == 1) ? UINT32_C(8) : UINT32_C(0);
        status = mf_cusolver_from_cublas(mf_cublas_launch_cusolver_dense_locked(
            cur, a_base, a_base, a_base, (mf_cu_device_pointer)(uintptr_t)infoArray,
            (uint32_t)batchSize, flags, (uint32_t)n, (uint32_t)n, UINT32_C(0), (uint32_t)lda));
      }
      if (status == CUSOLVER_STATUS_SUCCESS && a_scr != (mf_cu_device_pointer)0) {
        for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
          status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
              cur, (mf_cu_device_pointer)(uintptr_t)a_ptrs[i],
              a_scr + (uint64_t)(uint32_t)i * (uint64_t)a_stride_bytes, a_stride_bytes));
        }
      }
      if (a_scr != (mf_cu_device_pointer)0) {
        (void)cur->driver.mem_free(a_scr);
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

static cusolverStatus_t mf_cusolver_spotrs_pair_locked(struct cublasContext* cur,
                                                       cublasFillMode_t uplo, int n, int nrhs,
                                                       const float* A, int lda, float* B, int ldb) {
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  if (uplo == 0) {
    /* A = L * L^T: solve L * Y = B then L^T * X = Y via blocked BLAS-3 TRSM. */
    st = mf_cublas_trsm_blocked_locked(cur, 0, 0, CUBLAS_OP_N, 0, n, nrhs, 1.0F,
                                       UINT32_C(0x3f800000), A, lda, B, ldb);
    if (st == CUBLAS_STATUS_SUCCESS) {
      st = mf_cublas_trsm_blocked_locked(cur, 0, 0, CUBLAS_OP_T, 0, n, nrhs, 1.0F,
                                         UINT32_C(0x3f800000), A, lda, B, ldb);
    }
  } else {
    /* A = U^T * U: solve U^T * Y = B then U * X = Y via blocked BLAS-3 TRSM. */
    st = mf_cublas_trsm_blocked_locked(cur, 0, 1, CUBLAS_OP_T, 0, n, nrhs, 1.0F,
                                       UINT32_C(0x3f800000), A, lda, B, ldb);
    if (st == CUBLAS_STATUS_SUCCESS) {
      st = mf_cublas_trsm_blocked_locked(cur, 0, 1, CUBLAS_OP_N, 0, n, nrhs, 1.0F,
                                         UINT32_C(0x3f800000), A, lda, B, ldb);
    }
  }
  return mf_cusolver_from_cublas(st);
}

static cusolverStatus_t mf_cusolver_spotrs_locked(struct cublasContext* cur, cublasFillMode_t uplo,
                                                  int n, int nrhs, const float* A, int lda,
                                                  float* B, int ldb, int* devInfo) {
  cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
  if (!mf_cusolver_uplo_valid(uplo) || n < 0 || nrhs < 0 || lda < (n > 0 ? n : 1) ||
      ldb < (n > 0 ? n : 1) || devInfo == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (n == 0 || nrhs == 0) {
    return mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
  }
  if (A == NULL || B == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  st = mf_cusolver_spotrs_pair_locked(cur, uplo, n, nrhs, A, lda, B, ldb);
  if (st == CUSOLVER_STATUS_SUCCESS) {
    st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
  }
  return st;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrs(cusolverDnHandle_t handle,
                                                    cublasFillMode_t uplo, int n, int nrhs,
                                                    const float* A, int lda, float* B, int ldb,
                                                    int* devInfo) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_spotrs_locked(cur, uplo, n, nrhs, A, lda, B, ldb, devInfo);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSpotrsBatched(cusolverDnHandle_t handle,
                                                           cublasFillMode_t uplo, int n, int nrhs,
                                                           float* A[], int lda, float* B[], int ldb,
                                                           int* d_info, int batchSize) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  float* a_stack[64];
  float* b_stack[64];
  float** a_ptrs = a_stack;
  float** b_ptrs = b_stack;
  int heap_alloc = 0;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (!mf_cusolver_uplo_valid(uplo) || n < 0 || nrhs < 0 || batchSize < 0 ||
      lda < (n > 0 ? n : 1) || ldb < (n > 0 ? n : 1) || d_info == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0 || n == 0 || nrhs == 0) {
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)d_info, sizeof(int32_t)));
    goto done;
  }
  if (A == NULL || B == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((size_t)batchSize > 64U) {
    a_ptrs = (float**)malloc((size_t)batchSize * sizeof(*a_ptrs));
    b_ptrs = (float**)malloc((size_t)batchSize * sizeof(*b_ptrs));
    if (a_ptrs == NULL || b_ptrs == NULL) {
      free(a_ptrs);
      free(b_ptrs);
      status = CUSOLVER_STATUS_ALLOC_FAILED;
      goto done;
    }
    heap_alloc = 1;
  }
  {
    const size_t ptr_bytes = (size_t)batchSize * sizeof(void*);
    status = mf_cusolver_from_cublas(
        mf_cublas_copy_dtoh_locked(cur, a_ptrs, (mf_cu_device_pointer)(uintptr_t)A, ptr_bytes));
    if (status == CUSOLVER_STATUS_SUCCESS) {
      status = mf_cusolver_from_cublas(
          mf_cublas_copy_dtoh_locked(cur, b_ptrs, (mf_cu_device_pointer)(uintptr_t)B, ptr_bytes));
    }
  }
  for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
    if (a_ptrs[i] == NULL || b_ptrs[i] == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
      break;
    }
    status = mf_cusolver_spotrs_pair_locked(cur, uplo, n, nrhs, a_ptrs[i], lda, b_ptrs[i], ldb);
  }
  if (status == CUSOLVER_STATUS_SUCCESS) {
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)d_info, sizeof(int32_t)));
  }
  if (heap_alloc != 0) {
    free(a_ptrs);
    free(b_ptrs);
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXpotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)A;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (dataTypeA != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (!mf_cusolver_uplo_valid(uplo) || n < 0 || lda < (n > 0 ? n : 1) || n > INT32_MAX ||
               lda > INT32_MAX || workspaceInBytesOnDevice == NULL ||
               workspaceInBytesOnHost == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *workspaceInBytesOnDevice = sizeof(float);
      *workspaceInBytesOnHost = (size_t)0;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXpotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t computeType,
    void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
    size_t workspaceInBytesOnHost, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)bufferOnDevice;
  (void)workspaceInBytesOnDevice;
  (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (dataTypeA != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (n < 0 || lda < 0 || n > INT32_MAX || lda > INT32_MAX) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      status = mf_cusolver_spotrf_locked(cur, uplo, (int)n, (float*)A, (int)lda, info);
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXpotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeB,
    void* B, int64_t ldb, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeB != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (n < 0 || nrhs < 0 || lda < 0 || ldb < 0 || n > INT32_MAX || nrhs > INT32_MAX ||
               lda > INT32_MAX || ldb > INT32_MAX) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      status = mf_cusolver_spotrs_locked(cur, uplo, (int)n, (int)nrhs, (const float*)A, (int)lda,
                                         (float*)B, (int)ldb, info);
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

/* ==================== LU (getrf / getrs) ==================== */

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgetrf_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, float* A, int lda,
                                                               int* Lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (m < 0 || n < 0 || lda < (m > 0 ? m : 1) || Lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else if (m == n || m == 0 || n == 0) {
      *Lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    } else {
      const uint64_t kmax = (uint64_t)(uint32_t)(m > n ? m : n);
      const uint64_t need = kmax * kmax + kmax;
      if (need > (uint64_t)INT32_MAX) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *Lwork = (int)need;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static float mf_cusolver_absf(float x) {
  uint32_t bits = UINT32_C(0);
  (void)memcpy(&bits, &x, sizeof(bits));
  bits &= UINT32_C(0x7fffffff);
  (void)memcpy(&x, &bits, sizeof(x));
  return x;
}

static void mf_cusolver_sgetf2_nopiv_host(int m_rem, int jb, float* a, int lda,
                                          int32_t* first_info, int k_base) {
  const size_t ulda = (size_t)(uint32_t)lda;
  for (int j = 0; j < jb; ++j) {
    float* col_j = a + (size_t)(uint32_t)j * ulda;
    const float diag = col_j[j];
    if (diag == 0.0F) {
      if (*first_info == 0) {
        *first_info = (int32_t)(k_base + j + 1);
      }
      continue;
    }
    const float inv_diag = 1.0F / diag;
    for (int r = j + 1; r < m_rem; ++r) {
      col_j[r] *= inv_diag;
    }
    int c = j + 1;
    for (; c + 3 < jb; c += 4) {
      float* c0 = a + (size_t)(uint32_t)c * ulda;
      float* c1 = c0 + ulda;
      float* c2 = c1 + ulda;
      float* c3 = c2 + ulda;
      const float u0 = c0[j];
      const float u1 = c1[j];
      const float u2 = c2[j];
      const float u3 = c3[j];
      for (int r = j + 1; r < m_rem; ++r) {
        const float lv = col_j[r];
        c0[r] -= lv * u0;
        c1[r] -= lv * u1;
        c2[r] -= lv * u2;
        c3[r] -= lv * u3;
      }
    }
    for (; c < jb; ++c) {
      float* col_c = a + (size_t)(uint32_t)c * ulda;
      const float u_jc = col_c[j];
      if (u_jc != 0.0F) {
        for (int r = j + 1; r < m_rem; ++r) {
          col_c[r] -= col_j[r] * u_jc;
        }
      }
    }
  }
}

static cusolverStatus_t mf_cusolver_sgetrf_impl_locked(struct cublasContext* cur, int m, int n,
                                                       float* A, int lda, int* devIpiv,
                                                       int32_t* h_ipiv_out, int* h_ipiv_ready,
                                                       int* devInfo) {
  if (h_ipiv_ready != NULL) {
    *h_ipiv_ready = 0;
  }
  if (m < 0 || n < 0 || lda < (m > 0 ? m : 1) || devInfo == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (m == 0 || n == 0) {
    return mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
  }
  if (A == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (m == n) {
    const uint64_t a_tot = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint32_t flags = (devIpiv == NULL && h_ipiv_out == NULL) ? UINT32_C(8) : UINT32_C(0);
    const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
    const mf_cu_device_pointer info_ptr = (mf_cu_device_pointer)(uintptr_t)devInfo;
    const mf_cu_device_pointer ipiv_ptr =
        (devIpiv != NULL) ? (mf_cu_device_pointer)(uintptr_t)devIpiv : info_ptr;
    const int want_piv = (devIpiv != NULL || h_ipiv_out != NULL) ? 1 : 0;
    if (a_tot > UINT32_MAX) {
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
    /* Host L1/L2-hot LU for contiguous square matrices:
       - devIpiv == NULL (nopiv): n <= 512 (beats GPU/blocked 1.53-23.6x).
       - devIpiv != NULL (piv):   n <= 384 (beats blocked NB=64; GPU TRSM+SGEMM wins >= 512). */
    if (n >= 64 && n <= 512 && lda == n &&
        (uint64_t)(uint32_t)n <= SIZE_MAX / ((uint64_t)(uint32_t)n * sizeof(float))) {
      const uint32_t un = (uint32_t)n;
      const size_t mat_bytes = (size_t)un * (size_t)un * sizeof(float);
      float* h_buf = (float*)malloc(mat_bytes);
      int32_t first_info = 0;
      if (want_piv == 0) {
        cusolverStatus_t st =
            (h_buf != NULL) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_ALLOC_FAILED;
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_buf, a_ptr, mat_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          mf_cusolver_sgetf2_nopiv_host(n, n, h_buf, n, &first_info, 0);
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_ptr, h_buf, mat_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, info_ptr, &first_info, sizeof(first_info)));
        }
        free(h_buf);
        return st;
      }
      {
        int32_t stack_ipiv[256];
        int32_t* h_ipiv =
            (h_ipiv_out != NULL)
                ? h_ipiv_out
                : ((n <= 256) ? stack_ipiv : (int32_t*)malloc((size_t)un * sizeof(int32_t)));
        cusolverStatus_t st = (h_ipiv != NULL && h_buf != NULL) ? CUSOLVER_STATUS_SUCCESS
                                                                : CUSOLVER_STATUS_ALLOC_FAILED;
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_buf, a_ptr, mat_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          for (int j = 0; j < n; ++j) {
            float* col_j = h_buf + (size_t)(uint32_t)j * (size_t)un;
            int piv = j;
            float best = mf_cusolver_absf(col_j[j]);
            for (int r = j + 1; r < n; ++r) {
              const float av = mf_cusolver_absf(col_j[r]);
              if (av > best) {
                best = av;
                piv = r;
              }
            }
            h_ipiv[j] = (int32_t)(piv + 1);
            if (piv != j) {
              for (int c = 0; c < n; ++c) {
                float* col_c = h_buf + (size_t)(uint32_t)c * (size_t)un;
                const float tmp = col_c[j];
                col_c[j] = col_c[piv];
                col_c[piv] = tmp;
              }
            }
            {
              const float diag = col_j[j];
              if (diag == 0.0F) {
                if (first_info == 0) {
                  first_info = (int32_t)(j + 1);
                }
                continue;
              }
              const float inv_diag = 1.0F / diag;
              for (int r = j + 1; r < n; ++r) {
                col_j[r] *= inv_diag;
              }
              int c = j + 1;
              for (; c + 3 < n; c += 4) {
                float* c0 = h_buf + (size_t)(uint32_t)c * (size_t)un;
                float* c1 = c0 + (size_t)un;
                float* c2 = c1 + (size_t)un;
                float* c3 = c2 + (size_t)un;
                const float u0 = c0[j];
                const float u1 = c1[j];
                const float u2 = c2[j];
                const float u3 = c3[j];
                for (int r = j + 1; r < n; ++r) {
                  const float lv = col_j[r];
                  c0[r] -= lv * u0;
                  c1[r] -= lv * u1;
                  c2[r] -= lv * u2;
                  c3[r] -= lv * u3;
                }
              }
              for (; c < n; ++c) {
                float* col_c = h_buf + (size_t)(uint32_t)c * (size_t)un;
                const float u_jc = col_c[j];
                if (u_jc != 0.0F) {
                  for (int r = j + 1; r < n; ++r) {
                    col_c[r] -= col_j[r] * u_jc;
                  }
                }
              }
            }
          }
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_ptr, h_buf, mat_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS && h_ipiv_out != NULL && h_ipiv_ready != NULL) {
          *h_ipiv_ready = 1;
        } else if (st == CUSOLVER_STATUS_SUCCESS && devIpiv != NULL) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
              cur, (mf_cu_device_pointer)(uintptr_t)devIpiv, h_ipiv, (size_t)un * sizeof(int32_t)));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, info_ptr, &first_info, sizeof(first_info)));
        }
        free(h_buf);
        if (h_ipiv != stack_ipiv && h_ipiv != h_ipiv_out) {
          free(h_ipiv);
        }
        return st;
      }
    }
    /* Right-looking blocked LU (NB=64) for contiguous square n > 512:
       - devIpiv == NULL: host sgetf2_nopiv factors the full (n-k) x jb panel (L11, U11, L21),
         eliminating the GPU panel kernel, per-panel info sync, and L21 GPU TRSM.
       - devIpiv != NULL: host partial-pivoted panel + deferred left swaps + GPU TRSM/SGEMM. */
    if (want_piv == 0 && n > 512 && lda == n &&
        (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n <= UINT32_MAX &&
        (uint64_t)(uint32_t)n <= SIZE_MAX / ((uint64_t)(uint32_t)n * sizeof(float))) {
      const int nb = 64;
      const uint32_t un = (uint32_t)n;
      const float neg_one = -1.0F;
      const float one = 1.0F;
      int32_t first_info = 0;
      const size_t panel_bytes = (size_t)(uint32_t)nb * (size_t)un * sizeof(float);
      float* h_panel = (float*)malloc(panel_bytes);
      cusolverStatus_t st =
          (h_panel != NULL) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_ALLOC_FAILED;
      for (int k = 0; st == CUSOLVER_STATUS_SUCCESS && k < n; k += nb) {
        const int jb = (n - k < nb) ? (n - k) : nb;
        const int rem = n - k - jb;
        const int m_rem = n - k;
        const size_t col_k_off = (size_t)(uint32_t)k * (size_t)un;
        const size_t p_bytes = (size_t)(uint32_t)jb * (size_t)un * sizeof(float);
        const mf_cu_device_pointer a_col_k = a_ptr + col_k_off * sizeof(float);
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_panel, a_col_k, p_bytes));
        if (st != CUSOLVER_STATUS_SUCCESS) {
          break;
        }
        int32_t p_info = 0;
        mf_cusolver_sgetf2_nopiv_host(m_rem, jb, h_panel + (size_t)(uint32_t)k, n, &p_info, k);
        st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_col_k, h_panel, p_bytes));
        if (st != CUSOLVER_STATUS_SUCCESS) {
          break;
        }
        if (p_info > 0) {
          first_info = p_info;
          break;
        }
        if (rem > 0) {
          const mf_cu_device_pointer w_kk = a_col_k + (uint64_t)(uint32_t)k * sizeof(float);
          const float* w_kk_f = (const float*)(uintptr_t)w_kk;
          float* w_21_f = (float*)(uintptr_t)(w_kk + (uint64_t)(uint32_t)jb * sizeof(float));
          float* w_12_f =
              (float*)(uintptr_t)(w_kk + (uint64_t)(uint32_t)jb * (uint64_t)un * sizeof(float));
          float* w_22_f = w_12_f + (uint32_t)jb;
          st = mf_cusolver_from_cublas(mf_cublas_trsm_submit_locked(
              cur, 0, 0, CUBLAS_OP_N, 1, jb, rem, UINT32_C(0x3f800000), w_kk_f, n, w_12_f, n));
          if (st == CUSOLVER_STATUS_SUCCESS) {
            st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                cur, CUBLAS_OP_N, CUBLAS_OP_N, rem, rem, jb, &neg_one, w_21_f, n, w_12_f, n, &one,
                w_22_f, n));
          }
        }
      }
      free(h_panel);
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_htod_locked(cur, info_ptr, &first_info, sizeof(first_info)));
      }
      return st;
    }
    if (want_piv != 0 && n > 512 && lda == n &&
        (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n <= UINT32_MAX &&
        (uint64_t)(uint32_t)n <= SIZE_MAX / ((uint64_t)(uint32_t)n * sizeof(float))) {
      const int nb = 64;
      const uint32_t un = (uint32_t)n;
      const int gpu_defer_left = (n > 2048) ? 1 : 0;
      const size_t h_buf_bytes =
          (gpu_defer_left != 0) ? ((size_t)(uint32_t)nb * (size_t)un * sizeof(float))
                                : ((size_t)un * (size_t)un * sizeof(float));
      {
        int32_t stack_ipiv[256];
        int32_t* h_ipiv =
            (h_ipiv_out != NULL)
                ? h_ipiv_out
                : ((n <= 256) ? stack_ipiv : (int32_t*)malloc((size_t)un * sizeof(int32_t)));
        float* h_buf = (float*)malloc(h_buf_bytes);
        mf_cu_device_pointer ipiv_scr = (mf_cu_device_pointer)0;
        mf_cu_device_pointer eff_ipiv = (mf_cu_device_pointer)(uintptr_t)devIpiv;
        const int n_panels = (n + nb - 1) / nb;
        int32_t stack_sw_lo[64];
        int32_t stack_sw_hi[64];
        int32_t* p_sw_lo =
            (n_panels <= 64) ? stack_sw_lo : (int32_t*)malloc((size_t)(uint32_t)n_panels * sizeof(int32_t));
        int32_t* p_sw_hi =
            (n_panels <= 64) ? stack_sw_hi : (int32_t*)malloc((size_t)(uint32_t)n_panels * sizeof(int32_t));
        cusolverStatus_t st =
            (h_ipiv != NULL && h_buf != NULL && p_sw_lo != NULL && p_sw_hi != NULL)
                ? CUSOLVER_STATUS_SUCCESS
                : CUSOLVER_STATUS_ALLOC_FAILED;
        if (st == CUSOLVER_STATUS_SUCCESS && eff_ipiv == (mf_cu_device_pointer)0) {
          if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
            st = CUSOLVER_STATUS_NOT_SUPPORTED;
          } else {
            st = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
                cur->driver.mem_alloc(&ipiv_scr, (size_t)un * sizeof(int32_t))));
            eff_ipiv = ipiv_scr;
          }
        }
        const float neg_one = -1.0F;
        const float one = 1.0F;
        int32_t first_info = 0;
        int any_deferred_swap = 0;
        for (int k = 0, pidx = 0; st == CUSOLVER_STATUS_SUCCESS && k < n; k += nb, ++pidx) {
          const int jb = (n - k < nb) ? (n - k) : nb;
          const int rem = n - k - jb;
          const size_t col_k_off = (size_t)(uint32_t)k * (size_t)un;
          const size_t panel_bytes = (size_t)(uint32_t)jb * (size_t)un * sizeof(float);
          const mf_cu_device_pointer a_col_k = a_ptr + col_k_off * sizeof(float);
          float* pbase = (gpu_defer_left != 0) ? h_buf : (h_buf + col_k_off);
          /* Pull panel columns only; trailing right swaps run on GPU via slaswp mode 7. */
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_dtoh_locked(cur, pbase, a_col_k, panel_bytes));
          if (st != CUSOLVER_STATUS_SUCCESS) {
            break;
          }
          int first_swap_j = -1;
          int last_swap_j = -1;
          /* Factor panel A[k:n, k:k+jb] with partial pivoting across full remaining rows. */
          for (int j = k; j < k + jb; ++j) {
            const int pj = j - k;
            float* col_j = pbase + (size_t)(uint32_t)pj * (size_t)un;
            int piv = j;
            float best = mf_cusolver_absf(col_j[j]);
            for (int r = j + 1; r < n; ++r) {
              const float av = mf_cusolver_absf(col_j[r]);
              if (av > best) {
                best = av;
                piv = r;
              }
            }
            h_ipiv[j] = (int32_t)(piv + 1);
            if (piv != j) {
              if (first_swap_j < 0) {
                first_swap_j = j;
              }
              last_swap_j = j;
              for (int c = 0; c < jb; ++c) {
                float* col_c = pbase + (size_t)(uint32_t)c * (size_t)un;
                const float tmp = col_c[j];
                col_c[j] = col_c[piv];
                col_c[piv] = tmp;
              }
            }
            {
              const float diag = col_j[j];
              if (diag == 0.0F) {
                if (first_info == 0) {
                  first_info = (int32_t)(j + 1);
                }
                continue;
              }
              const float inv_diag = 1.0F / diag;
              for (int r = j + 1; r < n; ++r) {
                col_j[r] *= inv_diag;
              }
              int c = pj + 1;
              for (; c + 3 < jb; c += 4) {
                float* c0 = pbase + (size_t)(uint32_t)c * (size_t)un;
                float* c1 = c0 + (size_t)un;
                float* c2 = c1 + (size_t)un;
                float* c3 = c2 + (size_t)un;
                const float u0 = c0[j];
                const float u1 = c1[j];
                const float u2 = c2[j];
                const float u3 = c3[j];
                for (int r = j + 1; r < n; ++r) {
                  const float lv = col_j[r];
                  c0[r] -= lv * u0;
                  c1[r] -= lv * u1;
                  c2[r] -= lv * u2;
                  c3[r] -= lv * u3;
                }
              }
              for (; c < jb; ++c) {
                float* col_c = pbase + (size_t)(uint32_t)c * (size_t)un;
                const float u_jc = col_c[j];
                if (u_jc != 0.0F) {
                  for (int r = j + 1; r < n; ++r) {
                    col_c[r] -= col_j[r] * u_jc;
                  }
                }
              }
            }
          }
          p_sw_lo[pidx] = (int32_t)first_swap_j;
          p_sw_hi[pidx] = (int32_t)last_swap_j;
          if (first_swap_j >= 0 && k > 0) {
            any_deferred_swap = 1;
          }
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, a_col_k, pbase, panel_bytes));
          if (st == CUSOLVER_STATUS_SUCCESS && first_swap_j >= 0 &&
              (rem > 0 || (gpu_defer_left != 0 && k > 0))) {
            const uint32_t sw_start = (uint32_t)first_swap_j;
            const uint32_t sw_npiv = (uint32_t)(last_swap_j - first_swap_j + 1);
            const mf_cu_device_pointer sw_ipiv =
                eff_ipiv + (uint64_t)sw_start * sizeof(int32_t);
            st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
                cur, sw_ipiv, h_ipiv + sw_start, (size_t)sw_npiv * sizeof(int32_t)));
            if (st == CUSOLVER_STATUS_SUCCESS && rem > 0) {
              const size_t right_off = (size_t)(uint32_t)(k + jb) * (size_t)un;
              const mf_cu_device_pointer a_right = a_ptr + right_off * sizeof(float);
              const unsigned int gx_r = ((unsigned int)(uint32_t)rem + 255U) / 256U;
              st = mf_cusolver_from_cublas(mf_cublas_launch_getrf_getrs_locked(
                  cur, a_right, a_right, sw_ipiv, a_right, UINT32_C(1), UINT32_C(7),
                  (uint32_t)rem, sw_start, un, sw_npiv, gx_r));
            }
          }
          if (st == CUSOLVER_STATUS_SUCCESS && rem > 0) {
            const mf_cu_device_pointer w_kk = a_col_k + (uint64_t)(uint32_t)k * sizeof(float);
            const float* w_kk_f = (const float*)(uintptr_t)w_kk;
            float* w_21_f = (float*)(uintptr_t)(w_kk + (uint64_t)(uint32_t)jb * sizeof(float));
            float* w_12_f =
                (float*)(uintptr_t)(w_kk + (uint64_t)(uint32_t)jb * (uint64_t)un * sizeof(float));
            float* w_22_f = w_12_f + (uint32_t)jb;
            st = mf_cusolver_from_cublas(mf_cublas_trsm_submit_locked(
                cur, 0, 0, CUBLAS_OP_N, 1, jb, rem, UINT32_C(0x3f800000), w_kk_f, n, w_12_f, n));
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, CUBLAS_OP_N, CUBLAS_OP_N, rem, rem, jb, &neg_one, w_21_f, n, w_12_f, n,
                  &one, w_22_f, n));
            }
          }
        }
        /* Apply deferred left-slab swaps in exact panel order:
           - n <= 2048: CPU L3 1-pass swap (<=16 MiB, beats uncoalesced DRAM passes).
           - n > 2048:  deferred GPU slaswp mode 7 burst (avoids >36 MiB DtoH/HtoD). */
        if (st == CUSOLVER_STATUS_SUCCESS && any_deferred_swap != 0) {
          if (gpu_defer_left != 0) {
            for (int pidx = 1; st == CUSOLVER_STATUS_SUCCESS && pidx < n_panels; ++pidx) {
              if (p_sw_lo[pidx] < 0) {
                continue;
              }
              const uint32_t k_left = (uint32_t)(pidx * nb);
              const uint32_t sw_start = (uint32_t)p_sw_lo[pidx];
              const uint32_t sw_npiv = (uint32_t)(p_sw_hi[pidx] - p_sw_lo[pidx] + 1);
              const mf_cu_device_pointer sw_ipiv =
                  eff_ipiv + (uint64_t)sw_start * sizeof(int32_t);
              const unsigned int gx_l = (k_left + 255U) / 256U;
              st = mf_cusolver_from_cublas(mf_cublas_launch_getrf_getrs_locked(
                  cur, a_ptr, a_ptr, sw_ipiv, a_ptr, UINT32_C(1), UINT32_C(7), k_left, sw_start,
                  un, sw_npiv, gx_l));
            }
          } else {
            const int last_k = ((n - 1) / nb) * nb;
            const size_t left_bytes = (size_t)(uint32_t)last_k * (size_t)un * sizeof(float);
            st = mf_cusolver_from_cublas(
                mf_cublas_copy_dtoh_locked(cur, h_buf, a_ptr, left_bytes));
            if (st == CUSOLVER_STATUS_SUCCESS) {
              for (int c = 0; c < last_k; ++c) {
                float* col_c = h_buf + (size_t)(uint32_t)c * (size_t)un;
                const int p_end = ((c / nb) + 1) * nb;
                for (int j = p_end; j < n; ++j) {
                  const int p = (int)h_ipiv[j] - 1;
                  if (p != j) {
                    const float tmp = col_c[j];
                    col_c[j] = col_c[p];
                    col_c[p] = tmp;
                  }
                }
              }
              st = mf_cusolver_from_cublas(
                  mf_cublas_copy_htod_locked(cur, a_ptr, h_buf, left_bytes));
            }
          }
        }
        if (st == CUSOLVER_STATUS_SUCCESS && h_ipiv_out != NULL && h_ipiv_ready != NULL) {
          *h_ipiv_ready = 1;
        } else if (st == CUSOLVER_STATUS_SUCCESS && devIpiv != NULL) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
              cur, (mf_cu_device_pointer)(uintptr_t)devIpiv, h_ipiv, (size_t)un * sizeof(int32_t)));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, info_ptr, &first_info, sizeof(first_info)));
        }
        if (ipiv_scr != (mf_cu_device_pointer)0) {
          (void)cur->driver.mem_free(ipiv_scr);
        }
        if (p_sw_lo != stack_sw_lo) {
          free(p_sw_lo);
        }
        if (p_sw_hi != stack_sw_hi) {
          free(p_sw_hi);
        }
        free(h_buf);
        if (h_ipiv != stack_ipiv && h_ipiv != h_ipiv_out) {
          free(h_ipiv);
        }
        return st;
      }
    }
    return mf_cusolver_from_cublas(mf_cublas_launch_getrf_getrs_locked(
        cur, a_ptr, a_ptr, ipiv_ptr, info_ptr, UINT32_C(1), flags, (uint32_t)n, UINT32_C(0),
        (uint32_t)lda, UINT32_C(0), 1U));
  }
  /* Rectangular m != n: embed A into kmax x kmax padded square scratch with unit diagonal tail. */
  if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
    return CUSOLVER_STATUS_NOT_SUPPORTED;
  }
  {
    const uint32_t kmax = (uint32_t)(m > n ? m : n);
    const uint32_t kmin = (uint32_t)(m < n ? m : n);
    const uint64_t sq_elems = (uint64_t)kmax * (uint64_t)kmax;
    mf_cu_device_pointer sq_dev = (mf_cu_device_pointer)0;
    mf_cu_device_pointer ipiv_dev = (mf_cu_device_pointer)0;
    cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
    if (sq_elems > UINT32_MAX || sq_elems > SIZE_MAX / sizeof(float)) {
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
    st = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
        cur->driver.mem_alloc(&sq_dev, (size_t)(sq_elems * sizeof(float)))));
    if (st == CUSOLVER_STATUS_SUCCESS && devIpiv != NULL) {
      st = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
          cur->driver.mem_alloc(&ipiv_dev, (size_t)kmax * sizeof(int32_t))));
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      st = mf_cusolver_from_cublas(
          mf_cublas_zero_device_bytes_locked(cur, sq_dev, (size_t)(sq_elems * sizeof(float))));
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      const uint32_t tail = kmax - kmin;
      const uint64_t tail_elems = (uint64_t)tail * (uint64_t)kmax;
      const size_t tail_bytes = (size_t)(tail_elems * sizeof(float));
      if (tail > UINT32_C(1) && tail_elems <= (UINT64_C(262144) / sizeof(float))) {
        float* h_tail = (float*)calloc(1U, tail_bytes);
        if (h_tail != NULL) {
          for (uint32_t d = kmin; d < kmax; ++d) {
            h_tail[(uint64_t)(d - kmin) * (uint64_t)kmax + (uint64_t)d] = 1.0F;
          }
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
              cur, sq_dev + (uint64_t)kmin * (uint64_t)kmax * sizeof(float), h_tail, tail_bytes));
          free(h_tail);
        } else {
          const float one_f = 1.0F;
          for (uint32_t d = kmin; st == CUSOLVER_STATUS_SUCCESS && d < kmax; ++d) {
            const uint64_t off = ((uint64_t)d * (uint64_t)kmax + (uint64_t)d) * sizeof(float);
            st = mf_cusolver_from_cublas(
                mf_cublas_copy_htod_locked(cur, sq_dev + off, &one_f, sizeof(one_f)));
          }
        }
      } else {
        const float one_f = 1.0F;
        for (uint32_t d = kmin; st == CUSOLVER_STATUS_SUCCESS && d < kmax; ++d) {
          const uint64_t off = ((uint64_t)d * (uint64_t)kmax + (uint64_t)d) * sizeof(float);
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, sq_dev + off, &one_f, sizeof(one_f)));
        }
      }
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
      const size_t col_bytes = (size_t)(uint32_t)m * sizeof(float);
      for (int c = 0; st == CUSOLVER_STATUS_SUCCESS && c < n; ++c) {
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
            cur, sq_dev + (uint64_t)(uint32_t)c * (uint64_t)kmax * sizeof(float),
            a_ptr + (uint64_t)(uint32_t)c * (uint64_t)(uint32_t)lda * sizeof(float), col_bytes));
      }
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      const uint32_t flags = (devIpiv == NULL) ? UINT32_C(8) : UINT32_C(0);
      const mf_cu_device_pointer info_ptr = (mf_cu_device_pointer)(uintptr_t)devInfo;
      const mf_cu_device_pointer eff_ipiv = (devIpiv != NULL) ? ipiv_dev : info_ptr;
      st = mf_cusolver_from_cublas(mf_cublas_launch_getrf_getrs_locked(
          cur, sq_dev, sq_dev, eff_ipiv, info_ptr, UINT32_C(1), flags, kmax, UINT32_C(0), kmax,
          UINT32_C(0), 1U));
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
      const size_t col_bytes = (size_t)(uint32_t)m * sizeof(float);
      for (int c = 0; st == CUSOLVER_STATUS_SUCCESS && c < n; ++c) {
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
            cur, a_ptr + (uint64_t)(uint32_t)c * (uint64_t)(uint32_t)lda * sizeof(float),
            sq_dev + (uint64_t)(uint32_t)c * (uint64_t)kmax * sizeof(float), col_bytes));
      }
    }
    if (st == CUSOLVER_STATUS_SUCCESS && devIpiv != NULL) {
      st = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
          cur, (mf_cu_device_pointer)(uintptr_t)devIpiv, ipiv_dev,
          (size_t)kmin * sizeof(int32_t)));
    }
    if (st == CUSOLVER_STATUS_SUCCESS && m > n) {
      int32_t h_info = 0;
      if (mf_cublas_copy_dtoh_locked(cur, &h_info, (mf_cu_device_pointer)(uintptr_t)devInfo,
                                     sizeof(h_info)) == CUBLAS_STATUS_SUCCESS &&
          h_info > n) {
        h_info = 0;
        st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
            cur, (mf_cu_device_pointer)(uintptr_t)devInfo, &h_info, sizeof(h_info)));
      }
    }
    if (ipiv_dev != (mf_cu_device_pointer)0) {
      (void)cur->driver.mem_free(ipiv_dev);
    }
    if (sq_dev != (mf_cu_device_pointer)0) {
      (void)cur->driver.mem_free(sq_dev);
    }
    return st;
  }
}

static cusolverStatus_t mf_cusolver_sgetrf_locked(struct cublasContext* cur, int m, int n, float* A,
                                                  int lda, int* devIpiv, int* devInfo) {
  return mf_cusolver_sgetrf_impl_locked(cur, m, n, A, lda, devIpiv, NULL, NULL, devInfo);
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgetrf(cusolverDnHandle_t handle, int m, int n,
                                                    float* A, int lda, float* Workspace,
                                                    int* devIpiv, int* devInfo) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)Workspace;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_sgetrf_locked(cur, m, n, A, lda, devIpiv, devInfo);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static cusolverStatus_t mf_cusolver_sgetrs_impl_locked(struct cublasContext* cur,
                                                       cublasOperation_t trans, int n, int nrhs,
                                                       const float* A, int lda, const int* devIpiv,
                                                       const int32_t* h_ipiv_in, float* B, int ldb,
                                                       int* devInfo) {
  cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
  if (!mf_cusolver_op_valid(trans) || n < 0 || nrhs < 0 || lda < (n > 0 ? n : 1) ||
      ldb < (n > 0 ? n : 1) || devInfo == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (n == 0 || nrhs == 0) {
    return mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
  }
  if (A == NULL || B == NULL || (devIpiv == NULL && h_ipiv_in == NULL)) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  {
    const uint64_t a_tot = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t b_tot = (uint64_t)(uint32_t)ldb * (uint64_t)(uint32_t)nrhs;
    const uint32_t flags = (trans == CUBLAS_OP_N) ? UINT32_C(1) : UINT32_C(2);
    if (a_tot > UINT32_MAX || b_tot > UINT32_MAX) {
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
    /* Host fast path for contiguous small-NRHS solves (64 <= n <= 512, nrhs <= 64):
       replaces 14-16 GPU TRSM+SGEMM launches with 1 DtoH(A)+DtoH(B) and 1 HtoD(B). */
    if (n >= 64 && n <= 512 && nrhs >= 1 && nrhs <= 64 && lda == n && ldb == n && A != B &&
        (uint64_t)(uint32_t)n <= SIZE_MAX / sizeof(int32_t) &&
        a_tot <= SIZE_MAX / sizeof(float) && b_tot <= SIZE_MAX / sizeof(float)) {
      const size_t a_bytes = (size_t)(a_tot * sizeof(float));
      const size_t b_bytes = (size_t)(b_tot * sizeof(float));
      const size_t ipiv_bytes = (size_t)(uint32_t)n * sizeof(int32_t);
      int32_t stack_ipiv[256];
      int32_t* h_ipiv =
          (h_ipiv_in != NULL) ? (int32_t*)h_ipiv_in
                              : ((n <= 256) ? stack_ipiv : (int32_t*)malloc(ipiv_bytes));
      float* h_a = (float*)malloc(a_bytes);
      float* h_b = (float*)malloc(b_bytes);
      st = (h_ipiv != NULL && h_a != NULL && h_b != NULL) ? CUSOLVER_STATUS_SUCCESS
                                                          : CUSOLVER_STATUS_ALLOC_FAILED;
      if (st == CUSOLVER_STATUS_SUCCESS && h_ipiv_in == NULL) {
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
            cur, h_ipiv, (mf_cu_device_pointer)(uintptr_t)devIpiv, ipiv_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_dtoh_locked(cur, h_a, (mf_cu_device_pointer)(uintptr_t)A, a_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_dtoh_locked(cur, h_b, (mf_cu_device_pointer)(uintptr_t)B, b_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        if (trans == CUBLAS_OP_N) {
          for (int c = 0; c < nrhs; ++c) {
            float* col = h_b + (size_t)(uint32_t)c * (size_t)(uint32_t)n;
            for (int i = 0; i < n; ++i) {
              const int p = (int)h_ipiv[i] - 1;
              if (p != i && p >= 0 && p < n) {
                const float tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
              }
            }
          }
          mf_cublas_strsv_host(0, 0, 1, n, nrhs, h_a, n, h_b, n);
          mf_cublas_strsv_host(1, 0, 0, n, nrhs, h_a, n, h_b, n);
        } else {
          mf_cublas_strsv_host(1, 1, 0, n, nrhs, h_a, n, h_b, n);
          mf_cublas_strsv_host(0, 1, 1, n, nrhs, h_a, n, h_b, n);
          for (int c = 0; c < nrhs; ++c) {
            float* col = h_b + (size_t)(uint32_t)c * (size_t)(uint32_t)n;
            for (int i = n - 1; i >= 0; --i) {
              const int p = (int)h_ipiv[i] - 1;
              if (p != i && p >= 0 && p < n) {
                const float tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
              }
            }
          }
        }
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_htod_locked(cur, (mf_cu_device_pointer)(uintptr_t)B, h_b, b_bytes));
      }
      free(h_b);
      free(h_a);
      if (h_ipiv != stack_ipiv && h_ipiv != h_ipiv_in) {
        free(h_ipiv);
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
            cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
      }
      return st;
    }
    /* For n >= 128, replace single-WG Wave32 sgetrs with host bulk row permutation +
       blocked GPU BLAS-3 triangular solves (TRSM + SGEMM). */
    if (n >= 128 && b_tot <= UINT64_C(16777216) &&
        (uint64_t)(uint32_t)n <= SIZE_MAX / sizeof(int32_t) &&
        b_tot <= SIZE_MAX / sizeof(float)) {
      const size_t b_bytes = (size_t)(b_tot * sizeof(float));
      const size_t ipiv_bytes = (size_t)(uint32_t)n * sizeof(int32_t);
      const mf_cu_device_pointer b_ptr = (mf_cu_device_pointer)(uintptr_t)B;
      const mf_cu_device_pointer ipiv_ptr = (mf_cu_device_pointer)(uintptr_t)devIpiv;
      int32_t stack_ipiv[256];
      int32_t* h_ipiv =
          (h_ipiv_in != NULL) ? (int32_t*)h_ipiv_in
                              : ((n <= 256) ? stack_ipiv : (int32_t*)malloc(ipiv_bytes));
      float* h_b = (float*)malloc(b_bytes);
      st = (h_ipiv != NULL && h_b != NULL) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_ALLOC_FAILED;
      if (st == CUSOLVER_STATUS_SUCCESS && h_ipiv_in == NULL) {
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_ipiv, ipiv_ptr, ipiv_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS && trans == CUBLAS_OP_N) {
        st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_b, b_ptr, b_bytes));
        if (st == CUSOLVER_STATUS_SUCCESS) {
          for (int c = 0; c < nrhs; ++c) {
            float* col = h_b + (size_t)(uint32_t)c * (size_t)(uint32_t)ldb;
            for (int i = 0; i < n; ++i) {
              const int p = (int)h_ipiv[i] - 1;
              if (p != i && p >= 0 && p < n) {
                const float tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
              }
            }
          }
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, b_ptr, h_b, b_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_trsm_blocked_locked(
              cur, 0, 0, CUBLAS_OP_N, 1, n, nrhs, 1.0F, UINT32_C(0x3f800000), A, lda, B, ldb));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_trsm_blocked_locked(
              cur, 0, 1, CUBLAS_OP_N, 0, n, nrhs, 1.0F, UINT32_C(0x3f800000), A, lda, B, ldb));
        }
      } else if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(mf_cublas_trsm_blocked_locked(
            cur, 0, 1, CUBLAS_OP_T, 0, n, nrhs, 1.0F, UINT32_C(0x3f800000), A, lda, B, ldb));
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_trsm_blocked_locked(
              cur, 0, 0, CUBLAS_OP_T, 1, n, nrhs, 1.0F, UINT32_C(0x3f800000), A, lda, B, ldb));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_b, b_ptr, b_bytes));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          for (int c = 0; c < nrhs; ++c) {
            float* col = h_b + (size_t)(uint32_t)c * (size_t)(uint32_t)ldb;
            for (int i = n - 1; i >= 0; --i) {
              const int p = (int)h_ipiv[i] - 1;
              if (p != i && p >= 0 && p < n) {
                const float tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
              }
            }
          }
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, b_ptr, h_b, b_bytes));
        }
      }
      free(h_b);
      if (h_ipiv != stack_ipiv && h_ipiv != h_ipiv_in) {
        free(h_ipiv);
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
            cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
      }
      return st;
    }
    {
      mf_cu_device_pointer eff_ipiv = (mf_cu_device_pointer)(uintptr_t)devIpiv;
      if (eff_ipiv == (mf_cu_device_pointer)0 && h_ipiv_in != NULL) {
        st = mf_cusolver_ensure_scratch_locked(
            cur, &cur->cusolver_ipiv32, &cur->cusolver_ipiv32_bytes,
            (size_t)(uint32_t)n * sizeof(int32_t), &eff_ipiv);
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
              cur, eff_ipiv, h_ipiv_in, (size_t)(uint32_t)n * sizeof(int32_t)));
        }
        if (st != CUSOLVER_STATUS_SUCCESS) {
          return st;
        }
      }
      st = mf_cusolver_from_cublas(mf_cublas_launch_getrf_getrs_locked(
          cur, (mf_cu_device_pointer)(uintptr_t)A, (mf_cu_device_pointer)(uintptr_t)B, eff_ipiv,
          (mf_cu_device_pointer)(uintptr_t)devInfo, UINT32_C(1), flags, (uint32_t)n,
          (uint32_t)nrhs, (uint32_t)lda, (uint32_t)ldb, 1U));
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
          cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
    }
  }
  return st;
}

static cusolverStatus_t mf_cusolver_sgetrs_locked(struct cublasContext* cur,
                                                  cublasOperation_t trans, int n, int nrhs,
                                                  const float* A, int lda, const int* devIpiv,
                                                  float* B, int ldb, int* devInfo) {
  return mf_cusolver_sgetrs_impl_locked(cur, trans, n, nrhs, A, lda, devIpiv, NULL, B, ldb,
                                        devInfo);
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgetrs(cusolverDnHandle_t handle,
                                                    cublasOperation_t trans, int n, int nrhs,
                                                    const float* A, int lda, const int* devIpiv,
                                                    float* B, int ldb, int* devInfo) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_sgetrs_locked(cur, trans, n, nrhs, A, lda, devIpiv, B, ldb, devInfo);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgetrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)A;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (dataTypeA != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (m < 0 || n < 0 || lda < (m > 0 ? m : 1) || m > INT32_MAX || n > INT32_MAX ||
               lda > INT32_MAX || workspaceInBytesOnDevice == NULL ||
               workspaceInBytesOnHost == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t kmin = (uint64_t)(uint32_t)(m < n ? m : n);
      *workspaceInBytesOnDevice =
          (kmin > UINT64_C(0)) ? (size_t)(kmin * sizeof(int32_t)) : sizeof(int32_t);
      *workspaceInBytesOnHost = (size_t)0;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgetrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, int64_t* ipiv, cudaDataType_t computeType,
    void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
    size_t workspaceInBytesOnHost, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (dataTypeA != CUDA_R_32F || computeType != CUDA_R_32F) {
    status = CUSOLVER_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (m < 0 || n < 0 || lda < 0 || m > INT32_MAX || n > INT32_MAX || lda > INT32_MAX) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (ipiv == NULL || m == 0 || n == 0) {
    status = mf_cusolver_sgetrf_locked(cur, (int)m, (int)n, (float*)A, (int)lda, NULL, info);
    goto done;
  }
  {
    const size_t kmin = (size_t)(m < n ? m : n);
    mf_cu_device_pointer ipiv32_dev = (mf_cu_device_pointer)0;
    int32_t stack32[256];
    int64_t stack64[256];
    int32_t* h32 = kmin <= 256U ? stack32 : (int32_t*)malloc(kmin * sizeof(int32_t));
    int64_t* h64 = kmin <= 256U ? stack64 : (int64_t*)malloc(kmin * sizeof(int64_t));
    int h_ipiv_ready = 0;
    if (h32 == NULL || h64 == NULL) {
      if (h32 != stack32) {
        free(h32);
      }
      if (h64 != stack64) {
        free(h64);
      }
      status = CUSOLVER_STATUS_ALLOC_FAILED;
      goto done;
    }
    if (bufferOnDevice != NULL && workspaceInBytesOnDevice >= kmin * sizeof(int32_t)) {
      ipiv32_dev = (mf_cu_device_pointer)(uintptr_t)bufferOnDevice;
    } else if (!(m == n && m >= 64 && lda == m)) {
      status = mf_cusolver_ensure_scratch_locked(
          cur, &cur->cusolver_ipiv32, &cur->cusolver_ipiv32_bytes, kmin * sizeof(int32_t),
          &ipiv32_dev);
      if (status != CUSOLVER_STATUS_SUCCESS) {
        if (h32 != stack32) {
          free(h32);
        }
        if (h64 != stack64) {
          free(h64);
        }
        goto done;
      }
    }
    status = mf_cusolver_sgetrf_impl_locked(cur, (int)m, (int)n, (float*)A, (int)lda,
                                            (int*)(uintptr_t)ipiv32_dev, h32, &h_ipiv_ready, info);
    if (status == CUSOLVER_STATUS_SUCCESS) {
      if (h_ipiv_ready == 0) {
        status = mf_cusolver_from_cublas(
            mf_cublas_copy_dtoh_locked(cur, h32, ipiv32_dev, kmin * sizeof(int32_t)));
      }
      if (status == CUSOLVER_STATUS_SUCCESS) {
        for (size_t i = 0U; i < kmin; ++i) {
          h64[i] = (int64_t)h32[i];
        }
        status = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
            cur, (mf_cu_device_pointer)(uintptr_t)ipiv, h64, kmin * sizeof(int64_t)));
      }
    }
    if (h32 != stack32) {
      free(h32);
    }
    if (h64 != stack64) {
      free(h64);
    }
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgetrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans, int64_t n,
    int64_t nrhs, cudaDataType_t dataTypeA, const void* A, int64_t lda, const int64_t* ipiv,
    cudaDataType_t dataTypeB, void* B, int64_t ldb, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (dataTypeA != CUDA_R_32F || dataTypeB != CUDA_R_32F) {
    status = CUSOLVER_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (n < 0 || nrhs < 0 || lda < 0 || ldb < 0 || n > INT32_MAX || nrhs > INT32_MAX ||
      lda > INT32_MAX || ldb > INT32_MAX) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (n == 0 || nrhs == 0) {
    status = mf_cusolver_sgetrs_locked(cur, trans, (int)n, (int)nrhs, (const float*)A, (int)lda,
                                       NULL, (float*)B, (int)ldb, info);
    goto done;
  }
  if (ipiv == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
    status = CUSOLVER_STATUS_NOT_SUPPORTED;
    goto done;
  }
  {
    const size_t cnt = (size_t)n;
    int64_t stack64[256];
    int32_t stack32[256];
    int64_t* h64 = cnt <= 256U ? stack64 : (int64_t*)malloc(cnt * sizeof(int64_t));
    int32_t* h32 = cnt <= 256U ? stack32 : (int32_t*)malloc(cnt * sizeof(int32_t));
    if (h64 == NULL || h32 == NULL) {
      if (h64 != stack64) {
        free(h64);
      }
      if (h32 != stack32) {
        free(h32);
      }
      status = CUSOLVER_STATUS_ALLOC_FAILED;
      goto done;
    }
    status = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
        cur, h64, (mf_cu_device_pointer)(uintptr_t)ipiv, cnt * sizeof(int64_t)));
    if (status == CUSOLVER_STATUS_SUCCESS) {
      for (size_t i = 0U; i < cnt; ++i) {
        h32[i] = (int32_t)h64[i];
      }
      /* Pass host h32 directly to skip redundant HtoD(ipiv32) + DtoH(ipiv32) round-trip. */
      status = mf_cusolver_sgetrs_impl_locked(cur, trans, (int)n, (int)nrhs, (const float*)A,
                                              (int)lda, NULL, h32, (float*)B, (int)ldb, info);
    }
    if (h64 != stack64) {
      free(h64);
    }
    if (h32 != stack32) {
      free(h32);
    }
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

/* ==================== QR (geqrf / orgqr / ormqr) ==================== */

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgeqrf_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, float* A, int lda,
                                                               int* lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (m < 0 || n < 0 || lda < (m > 0 ? m : 1) || lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static float mf_cusolver_sqrtf(float x) {
  if (x <= 0.0F) {
    return 0.0F;
  }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  {
    float r = 0.0F;
    __asm__("sqrtss %1, %0" : "=x"(r) : "x"(x));
    return r;
  }
#else
  {
    double d = (double)x;
    double g = d > 1.0 ? d : 1.0;
    for (int i = 0; i < 60; ++i) {
      const double nxt = 0.5 * (g + d / g);
      if (nxt == g) {
        break;
      }
      g = nxt;
    }
    return (float)g;
  }
#endif
}

static void mf_cusolver_build_wy_v_t(const float* h_panel, int ld_panel, int row_off,
                                     const float* h_tau_k, int m_rem, int jb, float* h_v,
                                     float* h_t) {
  const size_t t_bytes = (size_t)(uint32_t)jb * (size_t)(uint32_t)jb * sizeof(float);
  for (int j = 0; j < jb; ++j) {
    float* vcol = h_v + (size_t)(uint32_t)j * (size_t)(uint32_t)m_rem;
    const float* pcol = h_panel + (size_t)(uint32_t)j * (size_t)(uint32_t)ld_panel +
                        (size_t)(uint32_t)row_off;
    for (int r = 0; r < j; ++r) {
      vcol[r] = 0.0F;
    }
    vcol[j] = 1.0F;
    if (j + 1 < m_rem) {
      (void)memcpy(vcol + j + 1, pcol + j + 1, (size_t)(uint32_t)(m_rem - j - 1) * sizeof(float));
    }
  }
  (void)memset(h_t, 0, t_bytes);
  for (int j = 0; j < jb; ++j) {
    const float tj = h_tau_k[j];
    float* tcol = h_t + (size_t)(uint32_t)j * (size_t)(uint32_t)jb;
    if (tj == 0.0F) {
      continue;
    }
    {
      const float* vj = h_v + (size_t)(uint32_t)j * (size_t)(uint32_t)m_rem;
      for (int i = 0; i < j; ++i) {
        const float* vi = h_v + (size_t)(uint32_t)i * (size_t)(uint32_t)m_rem;
        float sum = vi[j];
        for (int r = j + 1; r < m_rem; ++r) {
          sum += vi[r] * vj[r];
        }
        tcol[i] = -tj * sum;
      }
      for (int i = 0; i < j; ++i) {
        float sum = h_t[(size_t)(uint32_t)i * (size_t)(uint32_t)jb + (size_t)(uint32_t)i] *
                    tcol[i];
        for (int c = i + 1; c < j; ++c) {
          sum += h_t[(size_t)(uint32_t)c * (size_t)(uint32_t)jb + (size_t)(uint32_t)i] * tcol[c];
        }
        tcol[i] = sum;
      }
      tcol[j] = tj;
    }
  }
}

static cusolverStatus_t mf_cusolver_sgeqrf_locked(struct cublasContext* cur, int m, int n, float* A,
                                                  int lda, float* tau, int* devInfo) {
  if (m < 0 || n < 0 || lda < (m > 0 ? m : 1) || devInfo == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (m == 0 || n == 0) {
    return mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
  }
  if (A == NULL || tau == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  {
    const uint32_t kmin = (uint32_t)(m < n ? m : n);
    const uint64_t a_tot = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    if (a_tot > UINT32_MAX) {
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
    /* Blocked compact-WY Householder QR (NB=64) for contiguous m >= 64 && n >= 64, with a
       single-panel zero-scratch host sgeqr2 fast path when m <= 128 && n <= 128 && n <= m. */
    if (m >= 64 && n >= 64 && lda == m &&
        (uint64_t)(uint32_t)m <= (SIZE_MAX - 1024U) / (128U * sizeof(float)) &&
        (uint64_t)(uint32_t)n <= (SIZE_MAX - 1024U) / (128U * sizeof(float))) {
      const int single_panel = (m <= 128 && n <= 128 && n <= m) ? 1 : 0;
      const int nb = single_panel ? n : 64;
      const uint32_t um = (uint32_t)m;
      const uint32_t un = (uint32_t)n;
      const size_t panel_cap = (size_t)um * (size_t)(uint32_t)nb * sizeof(float);
      const size_t v_off = (size_t)0;
      const size_t t_off = (panel_cap + 255U) & ~(size_t)255U;
      const size_t t_cap = (size_t)(uint32_t)nb * (size_t)(uint32_t)nb * sizeof(float);
      const size_t w_off = (t_off + t_cap + 255U) & ~(size_t)255U;
      const size_t w_cap = (size_t)(uint32_t)nb * (size_t)un * sizeof(float);
      const size_t w2_off = (w_off + w_cap + 255U) & ~(size_t)255U;
      const size_t scr_bytes = w2_off + w_cap;
      mf_cu_device_pointer scr = (mf_cu_device_pointer)0;
      float stack_tau[256];
      float* h_tau = (kmin <= UINT32_C(256)) ? stack_tau : (float*)malloc((size_t)kmin * sizeof(float));
      float* h_panel = (float*)malloc(panel_cap);
      float* h_v = single_panel ? NULL : (float*)malloc(panel_cap);
      float* h_t = single_panel ? NULL : (float*)malloc(t_cap);
      cusolverStatus_t st =
          (h_tau != NULL && h_panel != NULL && (single_panel || (h_v != NULL && h_t != NULL)))
              ? CUSOLVER_STATUS_SUCCESS
              : CUSOLVER_STATUS_ALLOC_FAILED;
      if (st == CUSOLVER_STATUS_SUCCESS && !single_panel) {
        st = mf_cusolver_ensure_scratch_locked(
            cur, &cur->cusolver_scratch, &cur->cusolver_scratch_bytes, scr_bytes, &scr);
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
        const mf_cu_device_pointer tau_ptr = (mf_cu_device_pointer)(uintptr_t)tau;
        const float* v_dev = (const float*)(uintptr_t)(scr + (mf_cu_device_pointer)v_off);
        const float* t_dev = (const float*)(uintptr_t)(scr + (mf_cu_device_pointer)t_off);
        float* w_dev = (float*)(uintptr_t)(scr + (mf_cu_device_pointer)w_off);
        float* w2_dev = (float*)(uintptr_t)(scr + (mf_cu_device_pointer)w2_off);
        const float one = 1.0F;
        const float zero = 0.0F;
        const float neg_one = -1.0F;
        for (int k = 0; st == CUSOLVER_STATUS_SUCCESS && k < (int)kmin; k += nb) {
          const int jb = ((int)kmin - k < nb) ? ((int)kmin - k) : nb;
          const int m_rem = m - k;
          const int rem = n - k - jb;
          const size_t p_bytes = (size_t)um * (size_t)(uint32_t)jb * sizeof(float);
          const mf_cu_device_pointer a_col_k =
              a_ptr + (uint64_t)(uint32_t)k * (uint64_t)um * sizeof(float);
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_panel, a_col_k, p_bytes));
          if (st != CUSOLVER_STATUS_SUCCESS) {
            break;
          }
          /* Unblocked Householder QR (sgeqr2) on panel A[k:m, k:k+jb]. */
          for (int j = 0; j < jb; ++j) {
            const int r0 = k + j;
            const int len = m - r0;
            float* x = h_panel + (size_t)(uint32_t)j * (size_t)um + (size_t)(uint32_t)r0;
            float max_tail = 0.0F;
            for (int i = 1; i < len; ++i) {
              const float av = mf_cusolver_absf(x[i]);
              if (av > max_tail) {
                max_tail = av;
              }
            }
            if (len <= 1 || max_tail == 0.0F) {
              h_tau[k + j] = 0.0F;
              continue;
            }
            {
              const float alpha = x[0];
              const float aabs = mf_cusolver_absf(alpha);
              const float scale_max = (aabs > max_tail) ? aabs : max_tail;
              const float inv_max = 1.0F / scale_max;
              float ssq = 0.0F;
              for (int i = 0; i < len; ++i) {
                const float s = x[i] * inv_max;
                ssq += s * s;
              }
              const float norm = scale_max * mf_cusolver_sqrtf(ssq);
              const float beta = (alpha >= 0.0F) ? -norm : norm;
              const float tau_j = (beta - alpha) / beta;
              const float inv_denom = 1.0F / (alpha - beta);
              x[0] = beta;
              for (int i = 1; i < len; ++i) {
                x[i] *= inv_denom;
              }
              h_tau[k + j] = tau_j;
              /* Apply H_j to remaining panel columns j+1..jb-1. */
              for (int c = j + 1; c < jb; ++c) {
                float* yc = h_panel + (size_t)(uint32_t)c * (size_t)um + (size_t)(uint32_t)r0;
                float dot = yc[0];
                for (int i = 1; i < len; ++i) {
                  dot += x[i] * yc[i];
                }
                const float wt = tau_j * dot;
                yc[0] -= wt;
                for (int i = 1; i < len; ++i) {
                  yc[i] -= wt * x[i];
                }
              }
            }
          }
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_col_k, h_panel, p_bytes));
          if (st == CUSOLVER_STATUS_SUCCESS && rem > 0) {
            const size_t v_bytes = (size_t)(uint32_t)m_rem * (size_t)(uint32_t)jb * sizeof(float);
            const size_t t_bytes = (size_t)(uint32_t)jb * (size_t)(uint32_t)jb * sizeof(float);
            mf_cusolver_build_wy_v_t(h_panel, m, k, h_tau + k, m_rem, jb, h_v, h_t);
            st = mf_cusolver_from_cublas(
                mf_cublas_copy_htod_locked(cur, scr + (mf_cu_device_pointer)v_off, h_v, v_bytes));
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(
                  mf_cublas_copy_htod_locked(cur, scr + (mf_cu_device_pointer)t_off, h_t, t_bytes));
            }
            if (st == CUSOLVER_STATUS_SUCCESS) {
              float* a2_dev = (float*)(uintptr_t)(a_ptr + ((uint64_t)(uint32_t)(k + jb) *
                                                               (uint64_t)um +
                                                           (uint64_t)(uint32_t)k) *
                                                              sizeof(float));
              /* A2 <- (I - V * T^T * V^T) * A2 via 3 GPU SGEMMs. */
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, CUBLAS_OP_T, CUBLAS_OP_N, jb, rem, m_rem, &one, v_dev, m_rem, a2_dev, m,
                  &zero, w_dev, jb));
              if (st == CUSOLVER_STATUS_SUCCESS) {
                st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                    cur, CUBLAS_OP_T, CUBLAS_OP_N, jb, rem, jb, &one, t_dev, jb, w_dev, jb, &zero,
                    w2_dev, jb));
              }
              if (st == CUSOLVER_STATUS_SUCCESS) {
                st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                    cur, CUBLAS_OP_N, CUBLAS_OP_N, m_rem, rem, jb, &neg_one, v_dev, m_rem, w2_dev,
                    jb, &one, a2_dev, m));
              }
            }
          }
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, tau_ptr, h_tau, (size_t)kmin * sizeof(float)));
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
              cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
        }
      }
      free(h_t);
      free(h_v);
      free(h_panel);
      if (h_tau != stack_tau) {
        free(h_tau);
      }
      return st;
    }
    return mf_cusolver_from_cublas(mf_cublas_launch_geqrf_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)A, (mf_cu_device_pointer)(uintptr_t)tau,
        (mf_cu_device_pointer)(uintptr_t)devInfo, UINT32_C(1), (uint32_t)m, (uint32_t)n,
        (uint32_t)lda, kmin));
  }
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgeqrf(cusolverDnHandle_t handle, int m, int n,
                                                    float* A, int lda, float* TAU, float* Workspace,
                                                    int Lwork, int* devInfo) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)Workspace;
  if (Lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_sgeqrf_locked(cur, m, n, A, lda, TAU, devInfo);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgeqrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, cudaDataType_t dataTypeTau,
    const void* tau, cudaDataType_t computeType, size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)A;
  (void)tau;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeTau != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (m < 0 || n < 0 || lda < (m > 0 ? m : 1) || m > INT32_MAX || n > INT32_MAX ||
               lda > INT32_MAX || workspaceInBytesOnDevice == NULL ||
               workspaceInBytesOnHost == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *workspaceInBytesOnDevice = sizeof(float);
      *workspaceInBytesOnHost = (size_t)0;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgeqrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t dataTypeTau, void* tau,
    cudaDataType_t computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
    void* bufferOnHost, size_t workspaceInBytesOnHost, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)bufferOnDevice;
  (void)workspaceInBytesOnDevice;
  (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeTau != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (m < 0 || n < 0 || lda < 0 || m > INT32_MAX || n > INT32_MAX || lda > INT32_MAX) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      status = mf_cusolver_sgeqrf_locked(cur, (int)m, (int)n, (float*)A, (int)lda, (float*)tau,
                                         info);
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSorgqr_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, int k, const float* A,
                                                               int lda, const float* tau,
                                                               int* lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)tau;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (m < 0 || n < 0 || k < 0 || m < n || n < k || lda < (m > 0 ? m : 1) || lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSorgqr(cusolverDnHandle_t handle, int m, int n, int k,
                                                    float* A, int lda, const float* tau,
                                                    float* work, int lwork, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)work;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (m < 0 || n < 0 || k < 0 || m < n || n < k || lda < (m > 0 ? m : 1) || info == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (m == 0 || n == 0) {
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)info, sizeof(int32_t)));
    goto done;
  }
  if (A == NULL || (k > 0 && tau == NULL)) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  /* Backward blocked compact-WY QR accumulation (sorgqr, NB=64) for contiguous m >= 64 && n >= 64,
     with a single-panel zero-scratch host sorg2r fast path when m <= 128 && n <= 128 && k == n. */
  if (m >= 64 && n >= 64 && k >= 1 && lda == m &&
      (uint64_t)(uint32_t)m <= (SIZE_MAX - 1024U) / (128U * sizeof(float)) &&
      (uint64_t)(uint32_t)n <= (SIZE_MAX - 1024U) / (128U * sizeof(float))) {
    const int single_panel = (m <= 128 && n <= 128 && k == n) ? 1 : 0;
    const int nb = single_panel ? n : 64;
    const uint32_t um = (uint32_t)m;
    const uint32_t un = (uint32_t)n;
    const size_t panel_cap = (size_t)um * (size_t)(uint32_t)nb * sizeof(float);
    const size_t v_off = (size_t)0;
    const size_t t_off = (panel_cap + 255U) & ~(size_t)255U;
    const size_t t_cap = (size_t)(uint32_t)nb * (size_t)(uint32_t)nb * sizeof(float);
    const size_t w_off = (t_off + t_cap + 255U) & ~(size_t)255U;
    const size_t w_cap = (size_t)(uint32_t)nb * (size_t)un * sizeof(float);
    const size_t w2_off = (w_off + w_cap + 255U) & ~(size_t)255U;
    const size_t scr_bytes = w2_off + w_cap;
    mf_cu_device_pointer scr = (mf_cu_device_pointer)0;
    float stack_tau[256];
    float* h_tau = (k <= 256) ? stack_tau : (float*)malloc((size_t)(uint32_t)k * sizeof(float));
    float* h_panel = (float*)malloc(panel_cap);
    float* h_v = single_panel ? NULL : (float*)malloc(panel_cap);
    float* h_t = single_panel ? NULL : (float*)malloc(t_cap);
    cusolverStatus_t st =
        (h_tau != NULL && h_panel != NULL && (single_panel || (h_v != NULL && h_t != NULL)))
            ? CUSOLVER_STATUS_SUCCESS
            : CUSOLVER_STATUS_ALLOC_FAILED;
    if (st == CUSOLVER_STATUS_SUCCESS && !single_panel) {
      st = mf_cusolver_ensure_scratch_locked(
          cur, &cur->cusolver_scratch, &cur->cusolver_scratch_bytes, scr_bytes, &scr);
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
      st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
          cur, h_tau, (mf_cu_device_pointer)(uintptr_t)tau, (size_t)(uint32_t)k * sizeof(float)));
      if (st == CUSOLVER_STATUS_SUCCESS && n > k) {
        const size_t tail_bytes = (size_t)um * (size_t)(uint32_t)(n - k) * sizeof(float);
        float* h_tail = (float*)calloc(1U, tail_bytes);
        if (h_tail == NULL) {
          st = CUSOLVER_STATUS_ALLOC_FAILED;
        } else {
          for (int c = k; c < n; ++c) {
            h_tail[(size_t)(uint32_t)(c - k) * (size_t)um + (size_t)(uint32_t)c] = 1.0F;
          }
          st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(
              cur, a_ptr + (uint64_t)(uint32_t)k * (uint64_t)um * sizeof(float), h_tail,
              tail_bytes));
          free(h_tail);
        }
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        const float* v_dev = (const float*)(uintptr_t)(scr + (mf_cu_device_pointer)v_off);
        const float* t_dev = (const float*)(uintptr_t)(scr + (mf_cu_device_pointer)t_off);
        float* w_dev = (float*)(uintptr_t)(scr + (mf_cu_device_pointer)w_off);
        float* w2_dev = (float*)(uintptr_t)(scr + (mf_cu_device_pointer)w2_off);
        const float one = 1.0F;
        const float zero = 0.0F;
        const float neg_one = -1.0F;
        for (int p = ((k - 1) / nb) * nb; st == CUSOLVER_STATUS_SUCCESS && p >= 0; p -= nb) {
          const int jb = (k - p < nb) ? (k - p) : nb;
          const int m_rem = m - p;
          const int rem = n - p - jb;
          const size_t p_bytes = (size_t)um * (size_t)(uint32_t)jb * sizeof(float);
          const mf_cu_device_pointer a_col_p =
              a_ptr + (uint64_t)(uint32_t)p * (uint64_t)um * sizeof(float);
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_panel, a_col_p, p_bytes));
          if (st != CUSOLVER_STATUS_SUCCESS) {
            break;
          }
          if (rem > 0) {
            const size_t v_bytes = (size_t)(uint32_t)m_rem * (size_t)(uint32_t)jb * sizeof(float);
            const size_t t_bytes = (size_t)(uint32_t)jb * (size_t)(uint32_t)jb * sizeof(float);
            mf_cusolver_build_wy_v_t(h_panel, m, p, h_tau + p, m_rem, jb, h_v, h_t);
            st = mf_cusolver_from_cublas(
                mf_cublas_copy_htod_locked(cur, scr + (mf_cu_device_pointer)v_off, h_v, v_bytes));
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(
                  mf_cublas_copy_htod_locked(cur, scr + (mf_cu_device_pointer)t_off, h_t, t_bytes));
            }
            if (st == CUSOLVER_STATUS_SUCCESS) {
              float* q2_dev = (float*)(uintptr_t)(a_ptr + ((uint64_t)(uint32_t)(p + jb) *
                                                               (uint64_t)um +
                                                           (uint64_t)(uint32_t)p) *
                                                              sizeof(float));
              /* Q2 <- (I - V * T * V^T) * Q2 via 3 GPU SGEMMs. */
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, CUBLAS_OP_T, CUBLAS_OP_N, jb, rem, m_rem, &one, v_dev, m_rem, q2_dev, m,
                  &zero, w_dev, jb));
              if (st == CUSOLVER_STATUS_SUCCESS) {
                st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                    cur, CUBLAS_OP_N, CUBLAS_OP_N, jb, rem, jb, &one, t_dev, jb, w_dev, jb, &zero,
                    w2_dev, jb));
              }
              if (st == CUSOLVER_STATUS_SUCCESS) {
                st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                    cur, CUBLAS_OP_N, CUBLAS_OP_N, m_rem, rem, jb, &neg_one, v_dev, m_rem, w2_dev,
                    jb, &one, q2_dev, m));
              }
            }
          }
          /* Form panel Q[0:m, p:p+jb] = H_p * ... * H_{p+jb-1} * [0; I_jb; 0] via sorg2r. */
          if (st == CUSOLVER_STATUS_SUCCESS) {
            for (int j = jb - 1; j >= 0; --j) {
              const int r0 = p + j;
              const int len = m - r0;
              float* vj = h_panel + (size_t)(uint32_t)j * (size_t)um + (size_t)(uint32_t)r0;
              const float tj = h_tau[r0];
              for (int c = j + 1; c < jb; ++c) {
                float* qc = h_panel + (size_t)(uint32_t)c * (size_t)um + (size_t)(uint32_t)r0;
                float dot = 0.0F;
                if (tj != 0.0F) {
                  for (int i = 1; i < len; ++i) {
                    dot += vj[i] * qc[i];
                  }
                  const float wt = tj * dot;
                  qc[0] = -wt;
                  for (int i = 1; i < len; ++i) {
                    qc[i] -= wt * vj[i];
                  }
                } else {
                  qc[0] = 0.0F;
                }
              }
              if (tj != 0.0F) {
                vj[0] = 1.0F - tj;
                for (int i = 1; i < len; ++i) {
                  vj[i] *= -tj;
                }
              } else {
                vj[0] = 1.0F;
                for (int i = 1; i < len; ++i) {
                  vj[i] = 0.0F;
                }
              }
              if (r0 > 0) {
                (void)memset(h_panel + (size_t)(uint32_t)j * (size_t)um, 0,
                             (size_t)(uint32_t)r0 * sizeof(float));
              }
            }
            st = mf_cusolver_from_cublas(mf_cublas_copy_htod_locked(cur, a_col_p, h_panel, p_bytes));
          }
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
              cur, (mf_cu_device_pointer)(uintptr_t)info, sizeof(int32_t)));
        }
      }
    }
    free(h_t);
    free(h_v);
    free(h_panel);
    if (h_tau != stack_tau) {
      free(h_tau);
    }
    status = st;
    goto done;
  }
  if ((uint32_t)lda > UINT32_C(0xFFFF) || (uint32_t)k > UINT32_C(0xFFFF)) {
    status = CUSOLVER_STATUS_NOT_SUPPORTED;
    goto done;
  }
  {
    const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
    const mf_cu_device_pointer tau_ptr =
        (k > 0) ? (mf_cu_device_pointer)(uintptr_t)tau : a_ptr;
    const uint32_t stride_tau = (k > 0) ? (uint32_t)k : UINT32_C(1);
    const uint32_t ld_pack = ((uint32_t)lda & UINT32_C(0xFFFF)) |
                             ((stride_tau & UINT32_C(0xFFFF)) << 16U);
    status = mf_cusolver_from_cublas(mf_cublas_launch_cusolver_dense_locked(
        cur, a_ptr, tau_ptr, a_ptr, (mf_cu_device_pointer)(uintptr_t)info, UINT32_C(1),
        UINT32_C(1), (uint32_t)m, (uint32_t)n, (uint32_t)k, ld_pack));
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSormqr_bufferSize(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, int m, int n, int k,
    const float* A, int lda, const float* tau, const float* C, int ldc, int* lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  const int nq = (side == 0) ? m : n;
  (void)A;
  (void)tau;
  (void)C;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_side_valid(side) || !mf_cusolver_op_valid(trans) || m < 0 || n < 0 || k < 0 ||
        k > nq || lda < (nq > 0 ? nq : 1) || ldc < (m > 0 ? m : 1) || lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSormqr(cusolverDnHandle_t handle,
                                                    cublasSideMode_t side, cublasOperation_t trans,
                                                    int m, int n, int k, const float* A, int lda,
                                                    const float* tau, float* C, int ldc,
                                                    float* work, int lwork, int* devInfo) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  const int nq = (side == 0) ? m : n;
  (void)work;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (!mf_cusolver_side_valid(side) || !mf_cusolver_op_valid(trans) || m < 0 || n < 0 || k < 0 ||
      k > nq || lda < (nq > 0 ? nq : 1) || ldc < (m > 0 ? m : 1) || devInfo == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (m == 0 || n == 0 || k == 0) {
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
    goto done;
  }
  if (A == NULL || tau == NULL || C == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  /* Host fast path for contiguous small-width sormqr (nq in [64, 512], width <= 64):
     replaces single-WG 32-thread GPU kernel with single DtoH+HtoD and 4-col unrolled apply. */
  {
    const int width = (side == 0) ? n : m;
    if (nq >= 64 && nq <= 512 && width >= 1 && width <= 64 && k >= 1 && lda == nq && ldc == m &&
        A != C && (uint64_t)(uint32_t)nq <= SIZE_MAX / ((uint64_t)(uint32_t)k * sizeof(float)) &&
        (uint64_t)(uint32_t)m <= SIZE_MAX / ((uint64_t)(uint32_t)n * sizeof(float))) {
      const uint32_t unq = (uint32_t)nq;
      const uint32_t um = (uint32_t)m;
      const uint32_t un = (uint32_t)n;
      const size_t a_bytes = (size_t)unq * (size_t)(uint32_t)k * sizeof(float);
      const size_t c_bytes = (size_t)um * (size_t)un * sizeof(float);
      const size_t tau_bytes = (size_t)(uint32_t)k * sizeof(float);
      float stack_tau[256];
      float* h_tau = (k <= 256) ? stack_tau : (float*)malloc(tau_bytes);
      float* h_a = (float*)malloc(a_bytes);
      float* h_c = (float*)malloc(c_bytes);
      cusolverStatus_t st =
          (h_tau != NULL && h_a != NULL && h_c != NULL) ? CUSOLVER_STATUS_SUCCESS
                                                        : CUSOLVER_STATUS_ALLOC_FAILED;
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_dtoh_locked(cur, h_a, (mf_cu_device_pointer)(uintptr_t)A, a_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_dtoh_locked(cur, h_tau, (mf_cu_device_pointer)(uintptr_t)tau, tau_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_dtoh_locked(cur, h_c, (mf_cu_device_pointer)(uintptr_t)C, c_bytes));
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        const int is_trans = (trans != CUBLAS_OP_N) ? 1 : 0;
        const int forward = (side == 0) ? is_trans : (1 - is_trans);
        const int j_start = forward ? 0 : (k - 1);
        const int j_end = forward ? k : -1;
        const int j_step = forward ? 1 : -1;
        for (int j = j_start; j != j_end; j += j_step) {
          const float tj = h_tau[j];
          if (tj == 0.0F) {
            continue;
          }
          const int len = nq - j;
          const float* vj = h_a + (size_t)(uint32_t)j * (size_t)unq + (size_t)(uint32_t)j;
          if (side == 0) {
            /* C[j:m, 0:n] <- (I - tau_j * v_j * v_j^T) * C[j:m, 0:n]. */
            int c = 0;
            for (; c + 3 < n; c += 4) {
              float* c0 = h_c + (size_t)(uint32_t)c * (size_t)um + (size_t)(uint32_t)j;
              float* c1 = c0 + (size_t)um;
              float* c2 = c1 + (size_t)um;
              float* c3 = c2 + (size_t)um;
              float d0 = c0[0];
              float d1 = c1[0];
              float d2 = c2[0];
              float d3 = c3[0];
              for (int i = 1; i < len; ++i) {
                const float vi = vj[i];
                d0 += vi * c0[i];
                d1 += vi * c1[i];
                d2 += vi * c2[i];
                d3 += vi * c3[i];
              }
              const float w0 = tj * d0;
              const float w1 = tj * d1;
              const float w2 = tj * d2;
              const float w3 = tj * d3;
              c0[0] -= w0;
              c1[0] -= w1;
              c2[0] -= w2;
              c3[0] -= w3;
              for (int i = 1; i < len; ++i) {
                const float vi = vj[i];
                c0[i] -= w0 * vi;
                c1[i] -= w1 * vi;
                c2[i] -= w2 * vi;
                c3[i] -= w3 * vi;
              }
            }
            for (; c < n; ++c) {
              float* cc = h_c + (size_t)(uint32_t)c * (size_t)um + (size_t)(uint32_t)j;
              float d = cc[0];
              for (int i = 1; i < len; ++i) {
                d += vj[i] * cc[i];
              }
              const float w = tj * d;
              cc[0] -= w;
              for (int i = 1; i < len; ++i) {
                cc[i] -= w * vj[i];
              }
            }
          } else {
            /* C[0:m, j:n] <- C[0:m, j:n] * (I - tau_j * v_j * v_j^T). */
            for (int r = 0; r < m; ++r) {
              float* row_r = h_c + (size_t)(uint32_t)j * (size_t)um + (size_t)(uint32_t)r;
              float d = row_r[0];
              for (int i = 1; i < len; ++i) {
                d += row_r[(size_t)(uint32_t)i * (size_t)um] * vj[i];
              }
              const float w = tj * d;
              row_r[0] -= w;
              for (int i = 1; i < len; ++i) {
                row_r[(size_t)(uint32_t)i * (size_t)um] -= w * vj[i];
              }
            }
          }
        }
        st = mf_cusolver_from_cublas(
            mf_cublas_copy_htod_locked(cur, (mf_cu_device_pointer)(uintptr_t)C, h_c, c_bytes));
      }
      free(h_c);
      free(h_a);
      if (h_tau != stack_tau) {
        free(h_tau);
      }
      if (st == CUSOLVER_STATUS_SUCCESS) {
        st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
            cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
      }
      status = st;
      goto done;
    }
  }
  /* Blocked compact-WY Householder apply (sormqr, NB=64) for general contiguous nq >= 64. */
  if (nq >= 64 && k >= 1 && lda == nq && ldc == m && A != C &&
      (uint64_t)(uint32_t)nq <= (SIZE_MAX - 1024U) / (128U * sizeof(float)) &&
      (uint64_t)(uint32_t)((side == 0) ? n : m) <= (SIZE_MAX - 1024U) / (128U * sizeof(float))) {
    const int nb = 64;
    const uint32_t unq = (uint32_t)nq;
    const uint32_t um = (uint32_t)m;
    const uint32_t uwidth = (uint32_t)((side == 0) ? n : m);
    const size_t panel_cap = (size_t)unq * (size_t)(uint32_t)nb * sizeof(float);
    const size_t v_off = (size_t)0;
    const size_t t_off = (panel_cap + 255U) & ~(size_t)255U;
    const size_t t_cap = (size_t)(uint32_t)nb * (size_t)(uint32_t)nb * sizeof(float);
    const size_t w_off = (t_off + t_cap + 255U) & ~(size_t)255U;
    const size_t w_cap = (size_t)(uint32_t)nb * (size_t)uwidth * sizeof(float);
    const size_t w2_off = (w_off + w_cap + 255U) & ~(size_t)255U;
    const size_t scr_bytes = w2_off + w_cap;
    mf_cu_device_pointer scr = (mf_cu_device_pointer)0;
    float stack_tau[256];
    float* h_tau = (k <= 256) ? stack_tau : (float*)malloc((size_t)(uint32_t)k * sizeof(float));
    float* h_panel = (float*)malloc(panel_cap);
    float* h_v = (float*)malloc(panel_cap);
    float* h_t = (float*)malloc(t_cap);
    cusolverStatus_t st =
        (h_tau != NULL && h_panel != NULL && h_v != NULL && h_t != NULL)
            ? CUSOLVER_STATUS_SUCCESS
            : CUSOLVER_STATUS_ALLOC_FAILED;
    if (st == CUSOLVER_STATUS_SUCCESS) {
      st = mf_cusolver_ensure_scratch_locked(
          cur, &cur->cusolver_scratch, &cur->cusolver_scratch_bytes, scr_bytes, &scr);
    }
    if (st == CUSOLVER_STATUS_SUCCESS) {
      const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
      const mf_cu_device_pointer c_ptr = (mf_cu_device_pointer)(uintptr_t)C;
      st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(
          cur, h_tau, (mf_cu_device_pointer)(uintptr_t)tau, (size_t)(uint32_t)k * sizeof(float)));
      if (st == CUSOLVER_STATUS_SUCCESS) {
        const float* v_dev = (const float*)(uintptr_t)(scr + (mf_cu_device_pointer)v_off);
        const float* t_dev = (const float*)(uintptr_t)(scr + (mf_cu_device_pointer)t_off);
        float* w_dev = (float*)(uintptr_t)(scr + (mf_cu_device_pointer)w_off);
        float* w2_dev = (float*)(uintptr_t)(scr + (mf_cu_device_pointer)w2_off);
        const float one = 1.0F;
        const float zero = 0.0F;
        const float neg_one = -1.0F;
        const int is_trans = (trans != CUBLAS_OP_N) ? 1 : 0;
        const int forward = (side == 0) ? is_trans : (1 - is_trans);
        const int p_last = ((k - 1) / nb) * nb;
        const int p_start = forward ? 0 : p_last;
        const int p_step = forward ? nb : -nb;
        const cublasOperation_t t_op = is_trans ? CUBLAS_OP_T : CUBLAS_OP_N;
        for (int p = p_start; st == CUSOLVER_STATUS_SUCCESS && p >= 0 && p < k; p += p_step) {
          const int jb = (k - p < nb) ? (k - p) : nb;
          const int nq_rem = nq - p;
          const size_t p_bytes = (size_t)unq * (size_t)(uint32_t)jb * sizeof(float);
          const size_t v_bytes = (size_t)(uint32_t)nq_rem * (size_t)(uint32_t)jb * sizeof(float);
          const size_t t_bytes = (size_t)(uint32_t)jb * (size_t)(uint32_t)jb * sizeof(float);
          const mf_cu_device_pointer a_col_p =
              a_ptr + (uint64_t)(uint32_t)p * (uint64_t)unq * sizeof(float);
          st = mf_cusolver_from_cublas(mf_cublas_copy_dtoh_locked(cur, h_panel, a_col_p, p_bytes));
          if (st != CUSOLVER_STATUS_SUCCESS) {
            break;
          }
          mf_cusolver_build_wy_v_t(h_panel, nq, p, h_tau + p, nq_rem, jb, h_v, h_t);
          st = mf_cusolver_from_cublas(
              mf_cublas_copy_htod_locked(cur, scr + (mf_cu_device_pointer)v_off, h_v, v_bytes));
          if (st == CUSOLVER_STATUS_SUCCESS) {
            st = mf_cusolver_from_cublas(
                mf_cublas_copy_htod_locked(cur, scr + (mf_cu_device_pointer)t_off, h_t, t_bytes));
          }
          if (st == CUSOLVER_STATUS_SUCCESS && side == 0) {
            float* c_sub = (float*)(uintptr_t)(c_ptr + (uint64_t)(uint32_t)p * sizeof(float));
            st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                cur, CUBLAS_OP_T, CUBLAS_OP_N, jb, n, nq_rem, &one, v_dev, nq_rem, c_sub, m, &zero,
                w_dev, jb));
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, t_op, CUBLAS_OP_N, jb, n, jb, &one, t_dev, jb, w_dev, jb, &zero, w2_dev,
                  jb));
            }
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, CUBLAS_OP_N, CUBLAS_OP_N, nq_rem, n, jb, &neg_one, v_dev, nq_rem, w2_dev, jb,
                  &one, c_sub, m));
            }
          } else if (st == CUSOLVER_STATUS_SUCCESS) {
            float* c_sub = (float*)(uintptr_t)(
                c_ptr + (uint64_t)(uint32_t)p * (uint64_t)um * sizeof(float));
            st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                cur, CUBLAS_OP_N, CUBLAS_OP_N, m, jb, nq_rem, &one, c_sub, m, v_dev, nq_rem, &zero,
                w_dev, m));
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, CUBLAS_OP_N, t_op, m, jb, jb, &one, w_dev, m, t_dev, jb, &zero, w2_dev, m));
            }
            if (st == CUSOLVER_STATUS_SUCCESS) {
              st = mf_cusolver_from_cublas(mf_cublas_sgemm_submit_locked(
                  cur, CUBLAS_OP_N, CUBLAS_OP_T, m, nq_rem, jb, &neg_one, w2_dev, m, v_dev, nq_rem,
                  &one, c_sub, m));
            }
          }
        }
        if (st == CUSOLVER_STATUS_SUCCESS) {
          st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
              cur, (mf_cu_device_pointer)(uintptr_t)devInfo, sizeof(int32_t)));
        }
      }
    }
    free(h_t);
    free(h_v);
    free(h_panel);
    if (h_tau != stack_tau) {
      free(h_tau);
    }
    status = st;
    goto done;
  }
  if ((uint32_t)lda > UINT32_C(0xFFFF) || (uint32_t)ldc > UINT32_C(0xFFFF)) {
    status = CUSOLVER_STATUS_NOT_SUPPORTED;
    goto done;
  }
  {
    const uint32_t flags = UINT32_C(2) | (side == 1 ? UINT32_C(8) : UINT32_C(0)) |
                           (trans != CUBLAS_OP_N ? UINT32_C(16) : UINT32_C(0));
    const uint32_t ld_pack =
        ((uint32_t)lda & UINT32_C(0xFFFF)) | (((uint32_t)ldc & UINT32_C(0xFFFF)) << 16U);
    status = mf_cusolver_from_cublas(mf_cublas_launch_cusolver_dense_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)A, (mf_cu_device_pointer)(uintptr_t)tau,
        (mf_cu_device_pointer)(uintptr_t)C, (mf_cu_device_pointer)(uintptr_t)devInfo, UINT32_C(1),
        flags, (uint32_t)m, (uint32_t)n, (uint32_t)k, ld_pack));
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

/* ==================== Symmetric Eigensolver (syevd / syevj) ==================== */

static cusolverStatus_t mf_cusolver_syev_locked(struct cublasContext* cur, cusolverEigMode_t jobz,
                                                cublasFillMode_t uplo, int n, float* A, int lda,
                                                float* W, float* work, uint64_t work_floats,
                                                int* info, uint32_t max_sweeps, int batch_size) {
  if (!mf_cusolver_eig_mode_valid(jobz) || !mf_cusolver_uplo_valid(uplo) || n < 0 ||
      batch_size < 0 || lda < (n > 0 ? n : 1)) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (batch_size == 0) {
    return CUSOLVER_STATUS_SUCCESS;
  }
  if (info == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (n == 0) {
    return mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)info, (size_t)batch_size * sizeof(int32_t)));
  }
  if (A == NULL || W == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  {
    const uint64_t a_tot =
        (uint64_t)(uint32_t)batch_size * (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t wk_need =
        (uint64_t)(uint32_t)batch_size * (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n;
    mf_cu_device_pointer wk_ptr = (mf_cu_device_pointer)0;
    cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
    if (a_tot > UINT32_MAX || wk_need > UINT32_MAX || wk_need > SIZE_MAX / sizeof(float)) {
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
    if (work != NULL && work_floats >= wk_need) {
      wk_ptr = (mf_cu_device_pointer)(uintptr_t)work;
    } else {
      st = mf_cusolver_ensure_scratch_locked(
          cur, &cur->cusolver_scratch, &cur->cusolver_scratch_bytes,
          (size_t)(wk_need * sizeof(float)), &wk_ptr);
      if (st != CUSOLVER_STATUS_SUCCESS) {
        return st;
      }
    }
    {
      const uint32_t sweeps = max_sweeps > UINT32_C(0) ? max_sweeps : MF_CUSOLVER_DEFAULT_SWEEPS;
      const uint32_t flags = UINT32_C(3) | (uplo == 1 ? UINT32_C(8) : UINT32_C(0)) |
                             (jobz == CUSOLVER_EIG_MODE_VECTOR ? UINT32_C(16) : UINT32_C(0));
      st = mf_cusolver_from_cublas(mf_cublas_launch_cusolver_dense_locked(
          cur, (mf_cu_device_pointer)(uintptr_t)A, (mf_cu_device_pointer)(uintptr_t)W, wk_ptr,
          (mf_cu_device_pointer)(uintptr_t)info, (uint32_t)batch_size, flags, (uint32_t)n,
          (uint32_t)n, sweeps, (uint32_t)lda));
    }
    return st;
  }
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevd_bufferSize(cusolverDnHandle_t handle,
                                                               cusolverEigMode_t jobz,
                                                               cublasFillMode_t uplo, int n,
                                                               const float* A, int lda,
                                                               const float* W, int* lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)W;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_eig_mode_valid(jobz) || !mf_cusolver_uplo_valid(uplo) || n < 0 ||
        lda < (n > 0 ? n : 1) || lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t need = (n > 0) ? ((uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n) : UINT64_C(1);
      if (need > (uint64_t)INT32_MAX) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *lwork = (int)need;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevd(cusolverDnHandle_t handle,
                                                    cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                                    int n, float* A, int lda, float* W, float* work,
                                                    int lwork, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_syev_locked(cur, jobz, uplo, n, A, lda, W, work, (uint64_t)(uint32_t)lwork,
                                     info, MF_CUSOLVER_DEFAULT_SWEEPS, 1);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType_t dataTypeA, const void* A, int64_t lda,
    cudaDataType_t dataTypeW, const void* W, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)A;
  (void)W;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeW != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (!mf_cusolver_eig_mode_valid(jobz) || !mf_cusolver_uplo_valid(uplo) || n < 0 ||
               lda < (n > 0 ? n : 1) || n > INT32_MAX || lda > INT32_MAX ||
               workspaceInBytesOnDevice == NULL || workspaceInBytesOnHost == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t need = (n > 0) ? ((uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n) : UINT64_C(1);
      if (need > UINT32_MAX || need > SIZE_MAX / sizeof(float)) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *workspaceInBytesOnDevice = (size_t)(need * sizeof(float));
        *workspaceInBytesOnHost = (size_t)0;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevd(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType_t dataTypeA, void* A, int64_t lda,
    cudaDataType_t dataTypeW, void* W, cudaDataType_t computeType, void* bufferOnDevice,
    size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost, int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeW != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (n < 0 || lda < 0 || n > INT32_MAX || lda > INT32_MAX) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      status = mf_cusolver_syev_locked(cur, jobz, uplo, (int)n, (float*)A, (int)lda, (float*)W,
                                       (float*)bufferOnDevice,
                                       (uint64_t)(workspaceInBytesOnDevice / sizeof(float)), info,
                                       MF_CUSOLVER_DEFAULT_SWEEPS, 1);
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevj_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const float* A,
    int lda, const float* W, int* lwork, syevjInfo_t params) {
  (void)params;
  return cusolverDnSsyevd_bufferSize(handle, jobz, uplo, n, A, lda, W, lwork);
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevj(cusolverDnHandle_t handle,
                                                    cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                                    int n, float* A, int lda, float* W, float* work,
                                                    int lwork, int* info, syevjInfo_t params) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  uint32_t sweeps = MF_CUSOLVER_DEFAULT_SWEEPS;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    struct syevjInfo* sj = mf_cusolver_find_syevj_locked(params);
    if (sj != NULL && sj->max_sweeps > 0) {
      sweeps = (uint32_t)sj->max_sweeps;
    }
    status = mf_cusolver_syev_locked(cur, jobz, uplo, n, A, lda, W, work, (uint64_t)(uint32_t)lwork,
                                     info, sweeps, 1);
    if (status == CUSOLVER_STATUS_SUCCESS && sj != NULL) {
      sj->executed_sweeps = 1;
      sj->residual = 0.0;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevjBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const float* A,
    int lda, const float* W, int* lwork, syevjInfo_t params, int batchSize) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)W;
  (void)params;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_eig_mode_valid(jobz) || !mf_cusolver_uplo_valid(uplo) || n < 0 ||
        batchSize < 0 || lda < (n > 0 ? n : 1) || lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t need =
          (n > 0 && batchSize > 0)
              ? ((uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n)
              : UINT64_C(1);
      if (need > (uint64_t)INT32_MAX) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *lwork = (int)need;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsyevjBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, float* A,
    int lda, float* W, float* work, int lwork, int* info, syevjInfo_t params, int batchSize) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  uint32_t sweeps = MF_CUSOLVER_DEFAULT_SWEEPS;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    struct syevjInfo* sj = mf_cusolver_find_syevj_locked(params);
    if (sj != NULL && sj->max_sweeps > 0) {
      sweeps = (uint32_t)sj->max_sweeps;
    }
    status = mf_cusolver_syev_locked(cur, jobz, uplo, n, A, lda, W, work, (uint64_t)(uint32_t)lwork,
                                     info, sweeps, batchSize);
    if (status == CUSOLVER_STATUS_SUCCESS && sj != NULL) {
      sj->executed_sweeps = 1;
      sj->residual = 0.0;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType_t dataTypeA, const void* A, int64_t lda,
    cudaDataType_t dataTypeW, const void* W, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost, int64_t batchSize) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)A;
  (void)W;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeW != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (!mf_cusolver_eig_mode_valid(jobz) || !mf_cusolver_uplo_valid(uplo) || n < 0 ||
               batchSize < 0 || lda < (n > 0 ? n : 1) || n > INT32_MAX || lda > INT32_MAX ||
               batchSize > INT32_MAX || workspaceInBytesOnDevice == NULL ||
               workspaceInBytesOnHost == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t need =
          (n > 0 && batchSize > 0)
              ? ((uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)n)
              : UINT64_C(1);
      if (need > UINT32_MAX || need > SIZE_MAX / sizeof(float)) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *workspaceInBytesOnDevice = (size_t)(need * sizeof(float));
        *workspaceInBytesOnHost = (size_t)0;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsyevBatched(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType_t dataTypeA, void* A, int64_t lda,
    cudaDataType_t dataTypeW, void* W, cudaDataType_t computeType, void* bufferOnDevice,
    size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost, int* info,
    int64_t batchSize) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeW != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (n < 0 || lda < 0 || batchSize < 0 || n > INT32_MAX || lda > INT32_MAX ||
               batchSize > INT32_MAX) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      status = mf_cusolver_syev_locked(cur, jobz, uplo, (int)n, (float*)A, (int)lda, (float*)W,
                                       (float*)bufferOnDevice,
                                       (uint64_t)(workspaceInBytesOnDevice / sizeof(float)), info,
                                       MF_CUSOLVER_DEFAULT_SWEEPS, (int)batchSize);
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

/* ==================== SVD (gesvd / gesvdj / gesvda / Xgesvdp) ==================== */

static cusolverStatus_t mf_cusolver_svd_submit_locked(
    struct cublasContext* cur, mf_cu_device_pointer a_ptr, mf_cu_device_pointer s_ptr,
    mf_cu_device_pointer u_ptr, mf_cu_device_pointer v_ptr, mf_cu_device_pointer info_ptr,
    uint32_t batch_size, uint32_t mode4_flags, uint32_t m, uint32_t n, uint32_t lda, uint32_t ldu,
    uint32_t ldv) {
  cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
  if (lda > UINT32_C(0x3FF) || ldu > UINT32_C(0x3FF) || ldv > UINT32_C(0x3FF)) {
    return CUSOLVER_STATUS_NOT_SUPPORTED;
  }
  {
    const uint32_t ld_pack = (lda & UINT32_C(0x3FF)) | ((ldu & UINT32_C(0x3FF)) << 10U) |
                             ((ldv & UINT32_C(0x3FF)) << 20U);
    st = mf_cusolver_from_cublas(mf_cublas_launch_cusolver_dense_locked(
        cur, a_ptr, s_ptr, u_ptr, v_ptr, batch_size, UINT32_C(4) | mode4_flags, m, n, UINT32_C(0),
        ld_pack));
    if (st == CUSOLVER_STATUS_SUCCESS && info_ptr != (mf_cu_device_pointer)0) {
      st = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
          cur, info_ptr, (size_t)batch_size * sizeof(int32_t)));
    }
  }
  return st;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvd_bufferSize(cusolverDnHandle_t handle, int m,
                                                               int n, int* lwork) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (m < 0 || n < 0 || lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t need =
          (m > 0 && n > 0) ? ((uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n) : UINT64_C(1);
      if (need > (uint64_t)INT32_MAX) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *lwork = (int)need;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt, int m, int n, float* A, int lda,
    float* S, float* U, int ldu, float* VT, int ldvt, float* work, int lwork, float* rwork,
    int* info) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  const char ju = mf_cusolver_upper_job(jobu);
  const char jv = mf_cusolver_upper_job(jobvt);
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;
  (void)rwork;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if ((ju != 'A' && ju != 'S' && ju != 'O' && ju != 'N') ||
      (jv != 'A' && jv != 'S' && jv != 'O' && jv != 'N') || (ju == 'O' && jv == 'O') || m < 0 ||
      n < 0 || lda < (m > 0 ? m : 1) || info == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (m == 0 || n == 0) {
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)info, sizeof(int32_t)));
    goto done;
  }
  if (A == NULL || S == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  {
    const uint32_t min_mn = (uint32_t)(m < n ? m : n);
    uint32_t svd_flags = UINT32_C(0);
    mf_cu_device_pointer a_work = (mf_cu_device_pointer)(uintptr_t)A;
    uint32_t eff_lda = (uint32_t)lda;
    mf_cu_device_pointer u_ptr = a_work;
    mf_cu_device_pointer v_ptr = a_work;
    uint32_t eff_ldu = UINT32_C(1);
    uint32_t eff_ldv = UINT32_C(1);

    if (ju == 'A' || ju == 'S') {
      if (U == NULL || ldu < m) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
        goto done;
      }
      u_ptr = (mf_cu_device_pointer)(uintptr_t)U;
      eff_ldu = (uint32_t)ldu;
      svd_flags |= UINT32_C(8) | (ju == 'A' ? UINT32_C(16) : UINT32_C(0));
    } else if (ju == 'O') {
      u_ptr = (mf_cu_device_pointer)(uintptr_t)A;
      eff_ldu = (uint32_t)lda;
      svd_flags |= UINT32_C(8);
    }
    if (jv == 'A' || jv == 'S') {
      const int v_rows = (jv == 'A') ? n : (int)min_mn;
      if (VT == NULL || ldvt < v_rows) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
        goto done;
      }
      v_ptr = (mf_cu_device_pointer)(uintptr_t)VT;
      eff_ldv = (uint32_t)ldvt;
      svd_flags |= UINT32_C(32) | UINT32_C(64) | (jv == 'A' ? UINT32_C(128) : UINT32_C(0));
    } else if (jv == 'O') {
      v_ptr = (mf_cu_device_pointer)(uintptr_t)A;
      eff_ldv = (uint32_t)lda;
      svd_flags |= UINT32_C(32) | UINT32_C(64);
    }
    if (eff_lda > UINT32_C(0x3FF) || eff_ldu > UINT32_C(0x3FF) || eff_ldv > UINT32_C(0x3FF)) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
      goto done;
    }
    if (ju == 'O' || jv == 'O') {
      const uint64_t a_elems = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
      if (a_elems > UINT32_MAX || a_elems > SIZE_MAX / sizeof(float)) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
        goto done;
      }
      if (work != NULL && (uint64_t)(uint32_t)lwork >= a_elems) {
        a_work = (mf_cu_device_pointer)(uintptr_t)work;
      } else if (cur->driver.mem_alloc != NULL && cur->driver.mem_free != NULL) {
        status = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
            cur->driver.mem_alloc(&a_scr, (size_t)(a_elems * sizeof(float)))));
        if (status != CUSOLVER_STATUS_SUCCESS) {
          goto done;
        }
        a_work = a_scr;
      } else {
        status = CUSOLVER_STATUS_NOT_SUPPORTED;
        goto done;
      }
      status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
          cur, a_work, (mf_cu_device_pointer)(uintptr_t)A, (size_t)(a_elems * sizeof(float))));
      if (status != CUSOLVER_STATUS_SUCCESS) {
        goto done;
      }
      if (ju == 'N') {
        u_ptr = a_work;
      }
      if (jv == 'N') {
        v_ptr = a_work;
      }
    }
    status = mf_cusolver_svd_submit_locked(cur, a_work, (mf_cu_device_pointer)(uintptr_t)S, u_ptr,
                                           v_ptr, (mf_cu_device_pointer)(uintptr_t)info,
                                           UINT32_C(1), svd_flags, (uint32_t)m, (uint32_t)n,
                                           eff_lda, eff_ldu, eff_ldv);
  }
done:
  if (a_scr != (mf_cu_device_pointer)0 && cur != NULL) {
    (void)cur->driver.mem_free(a_scr);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdj_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, const float* A,
    int lda, const float* S, const float* U, int ldu, const float* V, int ldv, int* lwork,
    gesvdjInfo_t params) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)S;
  (void)U;
  (void)V;
  (void)params;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_eig_mode_valid(jobz) || (econ != 0 && econ != 1) || m < 0 || n < 0 ||
        lda < (m > 0 ? m : 1) || (jobz == CUSOLVER_EIG_MODE_VECTOR && (ldu < (m > 0 ? m : 1) ||
                                                                       ldv < (n > 0 ? n : 1))) ||
        lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

static cusolverStatus_t mf_cusolver_sgesvdj_locked(struct cublasContext* cur,
                                                   cusolverEigMode_t jobz, int econ, int m, int n,
                                                   float* A, int lda, float* S, float* U, int ldu,
                                                   float* V, int ldv, int* info, int batch_size,
                                                   gesvdjInfo_t params) {
  if (!mf_cusolver_eig_mode_valid(jobz) || (econ != 0 && econ != 1) || m < 0 || n < 0 ||
      batch_size < 0 || lda < (m > 0 ? m : 1)) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (batch_size == 0) {
    return CUSOLVER_STATUS_SUCCESS;
  }
  if (info == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (m == 0 || n == 0) {
    return mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)info, (size_t)batch_size * sizeof(int32_t)));
  }
  if (A == NULL || S == NULL) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (jobz == CUSOLVER_EIG_MODE_VECTOR && (U == NULL || V == NULL || ldu < m || ldv < n)) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  {
    const mf_cu_device_pointer a_ptr = (mf_cu_device_pointer)(uintptr_t)A;
    const mf_cu_device_pointer u_ptr =
        (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (mf_cu_device_pointer)(uintptr_t)U : a_ptr;
    const mf_cu_device_pointer v_ptr =
        (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (mf_cu_device_pointer)(uintptr_t)V : a_ptr;
    const uint32_t eff_ldu = (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (uint32_t)ldu : UINT32_C(1);
    const uint32_t eff_ldv = (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (uint32_t)ldv : UINT32_C(1);
    const uint32_t svd_flags =
        (jobz == CUSOLVER_EIG_MODE_VECTOR)
            ? (UINT32_C(8) | UINT32_C(32) | (econ == 0 ? (UINT32_C(16) | UINT32_C(128)) : 0U))
            : UINT32_C(0);
    if ((uint32_t)lda > UINT32_C(0x3FF) || eff_ldu > UINT32_C(0x3FF) || eff_ldv > UINT32_C(0x3FF)) {
      return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    const cusolverStatus_t st = mf_cusolver_svd_submit_locked(
        cur, a_ptr, (mf_cu_device_pointer)(uintptr_t)S, u_ptr, v_ptr,
        (mf_cu_device_pointer)(uintptr_t)info, (uint32_t)batch_size, svd_flags, (uint32_t)m,
        (uint32_t)n, (uint32_t)lda, eff_ldu, eff_ldv);
    if (st == CUSOLVER_STATUS_SUCCESS && params != NULL) {
      struct gesvdjInfo* gj = mf_cusolver_find_gesvdj_locked(params);
      if (gj != NULL) {
        gj->executed_sweeps = 1;
        gj->residual = 0.0;
      }
    }
    return st;
  }
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdj(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, float* A, int lda,
    float* S, float* U, int ldu, float* V, int ldv, float* work, int lwork, int* info,
    gesvdjInfo_t params) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)work;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    status = mf_cusolver_sgesvdj_locked(cur, jobz, econ, m, n, A, lda, S, U, ldu, V, ldv, info, 1,
                                        params);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdjBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, const float* A, int lda,
    const float* S, const float* U, int ldu, const float* V, int ldv, int* lwork,
    gesvdjInfo_t params, int batchSize) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)A;
  (void)S;
  (void)U;
  (void)V;
  (void)params;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_eig_mode_valid(jobz) || m < 0 || n < 0 || batchSize < 0 ||
        lda < (m > 0 ? m : 1) ||
        (jobz == CUSOLVER_EIG_MODE_VECTOR &&
         (ldu < (m > 0 ? m : 1) || ldv < (n > 0 ? n : 1))) ||
        lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *lwork = 1;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdjBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, float* A, int lda, float* S,
    float* U, int ldu, float* V, int ldv, float* work, int lwork, int* info, gesvdjInfo_t params,
    int batchSize) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)work;
  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    /* gesvdjBatched always produces full U (m x m) and V (n x n) when jobz == VECTOR. */
    status = mf_cusolver_sgesvdj_locked(cur, jobz, 0, m, n, A, lda, S, U, ldu, V, ldv, info,
                                        batchSize, params);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdaStridedBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n, const float* d_A,
    int lda, long long int strideA, const float* d_S, long long int strideS, const float* d_U,
    int ldu, long long int strideU, const float* d_V, int ldv, long long int strideV, int* lwork,
    int batchSize) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  const int min_mn = (m < n) ? m : n;
  (void)d_A;
  (void)strideA;
  (void)d_S;
  (void)strideS;
  (void)d_U;
  (void)strideU;
  (void)d_V;
  (void)strideV;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (!mf_cusolver_eig_mode_valid(jobz) || m < 0 || n < 0 || rank < 0 || rank > min_mn ||
        batchSize < 0 || lda < (m > 0 ? m : 1) ||
        (jobz == CUSOLVER_EIG_MODE_VECTOR &&
         (ldu < (m > 0 ? m : 1) || ldv < (n > 0 ? n : 1))) ||
        lwork == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      const uint64_t a_tot =
          (m > 0 && n > 0 && batchSize > 0)
              ? ((uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n)
              : UINT64_C(1);
      if (a_tot > (uint64_t)INT32_MAX) {
        status = CUSOLVER_STATUS_INVALID_VALUE;
      } else {
        *lwork = (int)a_tot;
        status = CUSOLVER_STATUS_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSgesvdaStridedBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n, const float* d_A,
    int lda, long long int strideA, float* d_S, long long int strideS, float* d_U, int ldu,
    long long int strideU, float* d_V, int ldv, long long int strideV, float* d_work, int lwork,
    int* d_info, double* h_R_nrmF, int batchSize) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  mf_cu_device_pointer a_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer s_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer u_scr = (mf_cu_device_pointer)0;
  mf_cu_device_pointer v_scr = (mf_cu_device_pointer)0;
  const int min_mn = (m < n) ? m : n;

  if (lwork < 0) {
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur == NULL) {
    goto done;
  }
  if (!mf_cusolver_eig_mode_valid(jobz) || m < 0 || n < 0 || rank < 0 || rank > min_mn ||
      batchSize < 0 || lda < (m > 0 ? m : 1) || strideA < 0 || strideS < 0 || strideU < 0 ||
      strideV < 0) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (batchSize == 0) {
    status = CUSOLVER_STATUS_SUCCESS;
    goto done;
  }
  if (d_info == NULL) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  if (m == 0 || n == 0 || rank == 0) {
    if (h_R_nrmF != NULL) {
      (void)memset(h_R_nrmF, 0, (size_t)batchSize * sizeof(double));
    }
    status = mf_cusolver_from_cublas(mf_cublas_zero_device_bytes_locked(
        cur, (mf_cu_device_pointer)(uintptr_t)d_info, (size_t)batchSize * sizeof(int32_t)));
    goto done;
  }
  if (d_A == NULL || d_S == NULL ||
      (jobz == CUSOLVER_EIG_MODE_VECTOR && (d_U == NULL || d_V == NULL || ldu < m || ldv < n))) {
    status = CUSOLVER_STATUS_INVALID_VALUE;
    goto done;
  }
  {
    const uint64_t a_mat = (uint64_t)(uint32_t)lda * (uint64_t)(uint32_t)n;
    const uint64_t a_tot = (uint64_t)(uint32_t)batchSize * a_mat;
    const uint64_t s_tot = (uint64_t)(uint32_t)batchSize * (uint64_t)(uint32_t)min_mn;
    const uint64_t u_mat =
        (jobz == CUSOLVER_EIG_MODE_VECTOR)
            ? ((uint64_t)(uint32_t)ldu * (uint64_t)(uint32_t)min_mn)
            : UINT64_C(0);
    const uint64_t v_mat =
        (jobz == CUSOLVER_EIG_MODE_VECTOR)
            ? ((uint64_t)(uint32_t)ldv * (uint64_t)(uint32_t)min_mn)
            : UINT64_C(0);
    const uint64_t u_tot = (uint64_t)(uint32_t)batchSize * u_mat;
    const uint64_t v_tot = (uint64_t)(uint32_t)batchSize * v_mat;
    const int s_direct = (batchSize == 1 || (uint64_t)strideS == (uint64_t)(uint32_t)min_mn) &&
                         (rank == min_mn);
    const int u_direct = (jobz == CUSOLVER_EIG_MODE_NOVECTOR) ||
                         ((batchSize == 1 || (uint64_t)strideU == u_mat) && (rank == min_mn));
    const int v_direct = (jobz == CUSOLVER_EIG_MODE_NOVECTOR) ||
                         ((batchSize == 1 || (uint64_t)strideV == v_mat) && (rank == min_mn));
    mf_cu_device_pointer a_work = (mf_cu_device_pointer)0;
    mf_cu_device_pointer s_buf = (mf_cu_device_pointer)(uintptr_t)d_S;
    mf_cu_device_pointer u_buf = (mf_cu_device_pointer)(uintptr_t)d_U;
    mf_cu_device_pointer v_buf = (mf_cu_device_pointer)(uintptr_t)d_V;

    if (a_tot > UINT32_MAX || s_tot > UINT32_MAX || u_tot > UINT32_MAX || v_tot > UINT32_MAX ||
        a_tot > SIZE_MAX / sizeof(float) || u_tot > SIZE_MAX / sizeof(float) ||
        v_tot > SIZE_MAX / sizeof(float)) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
      goto done;
    }
    /* Copy const d_A into contiguous a_work so caller's d_A is preserved. */
    if (d_work != NULL && (uint64_t)(uint32_t)lwork >= a_tot) {
      a_work = (mf_cu_device_pointer)(uintptr_t)d_work;
    } else if (cur->driver.mem_alloc != NULL && cur->driver.mem_free != NULL) {
      status = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
          cur->driver.mem_alloc(&a_scr, (size_t)(a_tot * sizeof(float)))));
      if (status != CUSOLVER_STATUS_SUCCESS) {
        goto done;
      }
      a_work = a_scr;
    } else {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
      goto done;
    }
    if (batchSize == 1 || (uint64_t)strideA == a_mat) {
      status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
          cur, a_work, (mf_cu_device_pointer)(uintptr_t)d_A, (size_t)(a_tot * sizeof(float))));
    } else {
      const size_t mat_bytes = (size_t)(a_mat * sizeof(float));
      for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
        status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
            cur, a_work + (uint64_t)(uint32_t)i * (uint64_t)mat_bytes,
            (mf_cu_device_pointer)(uintptr_t)d_A +
                (uint64_t)(uint32_t)i * (uint64_t)strideA * sizeof(float),
            mat_bytes));
      }
    }
    if (status != CUSOLVER_STATUS_SUCCESS) {
      goto done;
    }
    if (s_direct == 0) {
      if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
        status = CUSOLVER_STATUS_NOT_SUPPORTED;
        goto done;
      }
      status = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
          cur->driver.mem_alloc(&s_scr, (size_t)(s_tot * sizeof(float)))));
      if (status != CUSOLVER_STATUS_SUCCESS) {
        goto done;
      }
      s_buf = s_scr;
    }
    if (u_direct == 0) {
      if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
        status = CUSOLVER_STATUS_NOT_SUPPORTED;
        goto done;
      }
      status = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
          cur->driver.mem_alloc(&u_scr, (size_t)(u_tot * sizeof(float)))));
      if (status != CUSOLVER_STATUS_SUCCESS) {
        goto done;
      }
      u_buf = u_scr;
    }
    if (v_direct == 0) {
      if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
        status = CUSOLVER_STATUS_NOT_SUPPORTED;
        goto done;
      }
      status = mf_cusolver_from_cublas(mf_cublas_map_driver_status(
          cur->driver.mem_alloc(&v_scr, (size_t)(v_tot * sizeof(float)))));
      if (status != CUSOLVER_STATUS_SUCCESS) {
        goto done;
      }
      v_buf = v_scr;
    }
    if (jobz == CUSOLVER_EIG_MODE_NOVECTOR) {
      u_buf = a_work;
      v_buf = a_work;
    }
    {
      const uint32_t svd_flags =
          (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (UINT32_C(8) | UINT32_C(32)) : UINT32_C(0);
      const uint32_t eff_ldu = (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (uint32_t)ldu : UINT32_C(1);
      const uint32_t eff_ldv = (jobz == CUSOLVER_EIG_MODE_VECTOR) ? (uint32_t)ldv : UINT32_C(1);
      status = mf_cusolver_svd_submit_locked(
          cur, a_work, s_buf, u_buf, v_buf, (mf_cu_device_pointer)(uintptr_t)d_info,
          (uint32_t)batchSize, svd_flags, (uint32_t)m, (uint32_t)n, (uint32_t)lda, eff_ldu,
          eff_ldv);
    }
    if (status == CUSOLVER_STATUS_SUCCESS && s_scr != (mf_cu_device_pointer)0) {
      const size_t s_copy = (size_t)(uint32_t)rank * sizeof(float);
      for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
        status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
            cur,
            (mf_cu_device_pointer)(uintptr_t)d_S +
                (uint64_t)(uint32_t)i * (uint64_t)strideS * sizeof(float),
            s_scr + (uint64_t)(uint32_t)i * (uint64_t)(uint32_t)min_mn * sizeof(float), s_copy));
      }
    }
    if (status == CUSOLVER_STATUS_SUCCESS && u_scr != (mf_cu_device_pointer)0) {
      const size_t u_copy = (size_t)((uint64_t)(uint32_t)ldu * (uint64_t)(uint32_t)rank *
                                     sizeof(float));
      for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
        status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
            cur,
            (mf_cu_device_pointer)(uintptr_t)d_U +
                (uint64_t)(uint32_t)i * (uint64_t)strideU * sizeof(float),
            u_scr + (uint64_t)(uint32_t)i * u_mat * sizeof(float), u_copy));
      }
    }
    if (status == CUSOLVER_STATUS_SUCCESS && v_scr != (mf_cu_device_pointer)0) {
      const size_t v_copy = (size_t)((uint64_t)(uint32_t)ldv * (uint64_t)(uint32_t)rank *
                                     sizeof(float));
      for (int i = 0; status == CUSOLVER_STATUS_SUCCESS && i < batchSize; ++i) {
        status = mf_cusolver_from_cublas(mf_cublas_copy_dtod_async_locked(
            cur,
            (mf_cu_device_pointer)(uintptr_t)d_V +
                (uint64_t)(uint32_t)i * (uint64_t)strideV * sizeof(float),
            v_scr + (uint64_t)(uint32_t)i * v_mat * sizeof(float), v_copy));
      }
    }
    if (status == CUSOLVER_STATUS_SUCCESS && h_R_nrmF != NULL) {
      (void)memset(h_R_nrmF, 0, (size_t)batchSize * sizeof(double));
    }
  }
done:
  if (cur != NULL) {
    if (v_scr != (mf_cu_device_pointer)0) {
      (void)cur->driver.mem_free(v_scr);
    }
    if (u_scr != (mf_cu_device_pointer)0) {
      (void)cur->driver.mem_free(u_scr);
    }
    if (s_scr != (mf_cu_device_pointer)0) {
      (void)cur->driver.mem_free(s_scr);
    }
    if (a_scr != (mf_cu_device_pointer)0) {
      (void)cur->driver.mem_free(a_scr);
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdp_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz, int econ,
    int64_t m, int64_t n, cudaDataType_t dataTypeA, const void* A, int64_t lda,
    cudaDataType_t dataTypeS, const void* S, cudaDataType_t dataTypeU, const void* U, int64_t ldu,
    cudaDataType_t dataTypeV, const void* V, int64_t ldv, cudaDataType_t computeType,
    size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)A;
  (void)S;
  (void)U;
  (void)V;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  if (mf_cusolver_cublas_locked(handle) != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeS != CUDA_R_32F || dataTypeU != CUDA_R_32F ||
        dataTypeV != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (!mf_cusolver_eig_mode_valid(jobz) || (econ != 0 && econ != 1) || m < 0 || n < 0 ||
               lda < (m > 0 ? m : 1) || m > INT32_MAX || n > INT32_MAX || lda > INT32_MAX ||
               (jobz == CUSOLVER_EIG_MODE_VECTOR &&
                (ldu < (m > 0 ? m : 1) || ldv < (n > 0 ? n : 1) || ldu > INT32_MAX ||
                 ldv > INT32_MAX)) ||
               workspaceInBytesOnDevice == NULL || workspaceInBytesOnHost == NULL) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      *workspaceInBytesOnDevice = sizeof(float);
      *workspaceInBytesOnHost = (size_t)0;
      status = CUSOLVER_STATUS_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXgesvdp(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz, int econ,
    int64_t m, int64_t n, cudaDataType_t dataTypeA, void* A, int64_t lda, cudaDataType_t dataTypeS,
    void* S, cudaDataType_t dataTypeU, void* U, int64_t ldu, cudaDataType_t dataTypeV, void* V,
    int64_t ldv, cudaDataType_t computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
    void* bufferOnHost, size_t workspaceInBytesOnHost, int* d_info, double* h_err_sigma) {
  struct cublasContext* cur = NULL;
  cusolverStatus_t status = CUSOLVER_STATUS_NOT_INITIALIZED;
  (void)params;
  (void)bufferOnDevice;
  (void)workspaceInBytesOnDevice;
  (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  cur = mf_cusolver_cublas_locked(handle);
  if (cur != NULL) {
    if (dataTypeA != CUDA_R_32F || dataTypeS != CUDA_R_32F || dataTypeU != CUDA_R_32F ||
        dataTypeV != CUDA_R_32F || computeType != CUDA_R_32F) {
      status = CUSOLVER_STATUS_NOT_SUPPORTED;
    } else if (m < 0 || n < 0 || lda < 0 || ldu < 0 || ldv < 0 || m > INT32_MAX || n > INT32_MAX ||
               lda > INT32_MAX || ldu > INT32_MAX || ldv > INT32_MAX) {
      status = CUSOLVER_STATUS_INVALID_VALUE;
    } else {
      status = mf_cusolver_sgesvdj_locked(cur, jobz, econ, (int)m, (int)n, (float*)A, (int)lda,
                                          (float*)S, (float*)U, (int)ldu, (float*)V, (int)ldv,
                                          d_info, 1, NULL);
      if (status == CUSOLVER_STATUS_SUCCESS && h_err_sigma != NULL) {
        *h_err_sigma = 0.0;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

/* ==================== Unsupported FP32 sytrf/sytrs & D/C/Z Stubs ==================== */

MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsytrf_bufferSize(cusolverDnHandle_t handle, int n,
                                                               float* A, int lda, int* lwork) {
  (void)handle; (void)n; (void)A; (void)lda; (void)lwork;
  return CUSOLVER_STATUS_NOT_SUPPORTED;
}
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnSsytrf(cusolverDnHandle_t handle,
                                                    cublasFillMode_t uplo, int n, float* A, int lda,
                                                    int* ipiv, float* work, int lwork, int* info) {
  (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)ipiv; (void)work; (void)lwork;
  (void)info;
  return CUSOLVER_STATUS_NOT_SUPPORTED;
}
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsytrs_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, const int64_t* ipiv,
    cudaDataType_t dataTypeB, void* B, int64_t ldb, size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost) {
  (void)handle; (void)uplo; (void)n; (void)nrhs; (void)dataTypeA; (void)A; (void)lda; (void)ipiv;
  (void)dataTypeB; (void)B; (void)ldb; (void)workspaceInBytesOnDevice;
  (void)workspaceInBytesOnHost;
  return CUSOLVER_STATUS_NOT_SUPPORTED;
}
MF_CUBLAS_ABI_API cusolverStatus_t cusolverDnXsytrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
    cudaDataType_t dataTypeA, const void* A, int64_t lda, const int64_t* ipiv,
    cudaDataType_t dataTypeB, void* B, int64_t ldb, void* bufferOnDevice,
    size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost, int* info) {
  (void)handle; (void)uplo; (void)n; (void)nrhs; (void)dataTypeA; (void)A; (void)lda; (void)ipiv;
  (void)dataTypeB; (void)B; (void)ldb; (void)bufferOnDevice; (void)workspaceInBytesOnDevice;
  (void)bufferOnHost; (void)workspaceInBytesOnHost; (void)info;
  return CUSOLVER_STATUS_NOT_SUPPORTED;
}

#define MF_CUSOLVER_DEFINE_UNSUPPORTED_FAMILY(P, T, REAL_T, EIG_NAME, OR_NAME)                     \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##geqrf_bufferSize(                              \
      cusolverDnHandle_t handle, int m, int n, T* A, int lda, int* lwork) {                        \
    (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)lwork;                               \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##geqrf(                                         \
      cusolverDnHandle_t handle, int m, int n, T* A, int lda, T* TAU, T* Workspace, int Lwork,     \
      int* devInfo) {                                                                              \
    (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)TAU; (void)Workspace; (void)Lwork;   \
    (void)devInfo;                                                                                 \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvd_bufferSize(                              \
      cusolverDnHandle_t handle, int m, int n, int* lwork) {                                       \
    (void)handle; (void)m; (void)n; (void)lwork;                                                   \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvd(                                         \
      cusolverDnHandle_t handle, signed char jobu, signed char jobvt, int m, int n, T* A, int lda, \
      REAL_T* S, T* U, int ldu, T* VT, int ldvt, T* work, int lwork, REAL_T* rwork, int* info) {   \
    (void)handle; (void)jobu; (void)jobvt; (void)m; (void)n; (void)A; (void)lda; (void)S;          \
    (void)U; (void)ldu; (void)VT; (void)ldvt; (void)work; (void)lwork; (void)rwork; (void)info;    \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvdaStridedBatched_bufferSize(               \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n, const T* d_A,     \
      int lda, long long int strideA, const REAL_T* d_S, long long int strideS, const T* d_U,      \
      int ldu, long long int strideU, const T* d_V, int ldv, long long int strideV, int* lwork,    \
      int batchSize) {                                                                             \
    (void)handle; (void)jobz; (void)rank; (void)m; (void)n; (void)d_A; (void)lda; (void)strideA;   \
    (void)d_S; (void)strideS; (void)d_U; (void)ldu; (void)strideU; (void)d_V; (void)ldv;           \
    (void)strideV; (void)lwork; (void)batchSize;                                                   \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvdaStridedBatched(                          \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n, const T* d_A,     \
      int lda, long long int strideA, REAL_T* d_S, long long int strideS, T* d_U, int ldu,         \
      long long int strideU, T* d_V, int ldv, long long int strideV, T* d_work, int lwork,         \
      int* d_info, double* h_R_nrmF, int batchSize) {                                              \
    (void)handle; (void)jobz; (void)rank; (void)m; (void)n; (void)d_A; (void)lda; (void)strideA;   \
    (void)d_S; (void)strideS; (void)d_U; (void)ldu; (void)strideU; (void)d_V; (void)ldv;           \
    (void)strideV; (void)d_work; (void)lwork; (void)d_info; (void)h_R_nrmF; (void)batchSize;       \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvdj_bufferSize(                             \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, const T* A,       \
      int lda, const REAL_T* S, const T* U, int ldu, const T* V, int ldv, int* lwork,              \
      gesvdjInfo_t params) {                                                                       \
    (void)handle; (void)jobz; (void)econ; (void)m; (void)n; (void)A; (void)lda; (void)S;           \
    (void)U; (void)ldu; (void)V; (void)ldv; (void)lwork; (void)params;                             \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvdj(                                        \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, T* A, int lda,    \
      REAL_T* S, T* U, int ldu, T* V, int ldv, T* work, int lwork, int* info,                      \
      gesvdjInfo_t params) {                                                                       \
    (void)handle; (void)jobz; (void)econ; (void)m; (void)n; (void)A; (void)lda; (void)S;           \
    (void)U; (void)ldu; (void)V; (void)ldv; (void)work; (void)lwork; (void)info; (void)params;     \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvdjBatched_bufferSize(                      \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, const T* A, int lda,        \
      const REAL_T* S, const T* U, int ldu, const T* V, int ldv, int* lwork, gesvdjInfo_t params,  \
      int batchSize) {                                                                             \
    (void)handle; (void)jobz; (void)m; (void)n; (void)A; (void)lda; (void)S; (void)U; (void)ldu;   \
    (void)V; (void)ldv; (void)lwork; (void)params; (void)batchSize;                                \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##gesvdjBatched(                                 \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, T* A, int lda, REAL_T* S,   \
      T* U, int ldu, T* V, int ldv, T* work, int lwork, int* info, gesvdjInfo_t params,            \
      int batchSize) {                                                                             \
    (void)handle; (void)jobz; (void)m; (void)n; (void)A; (void)lda; (void)S; (void)U; (void)ldu;   \
    (void)V; (void)ldv; (void)work; (void)lwork; (void)info; (void)params; (void)batchSize;        \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##getrf_bufferSize(                              \
      cusolverDnHandle_t handle, int m, int n, T* A, int lda, int* Lwork) {                        \
    (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)Lwork;                               \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##getrf(                                         \
      cusolverDnHandle_t handle, int m, int n, T* A, int lda, T* Workspace, int* devIpiv,          \
      int* devInfo) {                                                                              \
    (void)handle; (void)m; (void)n; (void)A; (void)lda; (void)Workspace; (void)devIpiv;            \
    (void)devInfo;                                                                                 \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##getrs(                                         \
      cusolverDnHandle_t handle, cublasOperation_t trans, int n, int nrhs, const T* A, int lda,    \
      const int* devIpiv, T* B, int ldb, int* devInfo) {                                           \
    (void)handle; (void)trans; (void)n; (void)nrhs; (void)A; (void)lda; (void)devIpiv; (void)B;    \
    (void)ldb; (void)devInfo;                                                                      \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##OR_NAME##gqr_bufferSize(                       \
      cusolverDnHandle_t handle, int m, int n, int k, const T* A, int lda, const T* tau,           \
      int* lwork) {                                                                                \
    (void)handle; (void)m; (void)n; (void)k; (void)A; (void)lda; (void)tau; (void)lwork;           \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##OR_NAME##gqr(                                  \
      cusolverDnHandle_t handle, int m, int n, int k, T* A, int lda, const T* tau, T* work,        \
      int lwork, int* info) {                                                                      \
    (void)handle; (void)m; (void)n; (void)k; (void)A; (void)lda; (void)tau; (void)work;            \
    (void)lwork; (void)info;                                                                       \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##OR_NAME##mqr_bufferSize(                       \
      cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, int m, int n,     \
      int k, const T* A, int lda, const T* tau, const T* C, int ldc, int* lwork) {                 \
    (void)handle; (void)side; (void)trans; (void)m; (void)n; (void)k; (void)A; (void)lda;          \
    (void)tau; (void)C; (void)ldc; (void)lwork;                                                    \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##OR_NAME##mqr(                                  \
      cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, int m, int n,     \
      int k, const T* A, int lda, const T* tau, T* C, int ldc, T* work, int lwork, int* devInfo) { \
    (void)handle; (void)side; (void)trans; (void)m; (void)n; (void)k; (void)A; (void)lda;          \
    (void)tau; (void)C; (void)ldc; (void)work; (void)lwork; (void)devInfo;                         \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##potrf_bufferSize(                              \
      cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, T* A, int lda, int* Lwork) {        \
    (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)Lwork;                            \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##potrf(                                         \
      cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, T* A, int lda, T* Workspace,        \
      int Lwork, int* devInfo) {                                                                   \
    (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)Workspace; (void)Lwork;           \
    (void)devInfo;                                                                                 \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##potrfBatched(                                  \
      cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, T* Aarray[], int lda,               \
      int* infoArray, int batchSize) {                                                             \
    (void)handle; (void)uplo; (void)n; (void)Aarray; (void)lda; (void)infoArray; (void)batchSize;  \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##potrs(                                         \
      cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, const T* A, int lda,      \
      T* B, int ldb, int* devInfo) {                                                               \
    (void)handle; (void)uplo; (void)n; (void)nrhs; (void)A; (void)lda; (void)B; (void)ldb;         \
    (void)devInfo;                                                                                 \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##potrsBatched(                                  \
      cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, T* A[], int lda, T* B[],  \
      int ldb, int* d_info, int batchSize) {                                                       \
    (void)handle; (void)uplo; (void)n; (void)nrhs; (void)A; (void)lda; (void)B; (void)ldb;         \
    (void)d_info; (void)batchSize;                                                                 \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##EIG_NAME##evd_bufferSize(                      \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const T* A, \
      int lda, const REAL_T* W, int* lwork) {                                                      \
    (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)lwork;       \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##EIG_NAME##evd(                                 \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T* A,       \
      int lda, REAL_T* W, T* work, int lwork, int* info) {                                         \
    (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)work;        \
    (void)lwork; (void)info;                                                                       \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##EIG_NAME##evj_bufferSize(                      \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const T* A, \
      int lda, const REAL_T* W, int* lwork, syevjInfo_t params) {                                  \
    (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)lwork;       \
    (void)params;                                                                                  \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##EIG_NAME##evj(                                 \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T* A,       \
      int lda, REAL_T* W, T* work, int lwork, int* info, syevjInfo_t params) {                     \
    (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)work;        \
    (void)lwork; (void)info; (void)params;                                                         \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##EIG_NAME##evjBatched_bufferSize(               \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const T* A, \
      int lda, const REAL_T* W, int* lwork, syevjInfo_t params, int batchSize) {                   \
    (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)lwork;       \
    (void)params; (void)batchSize;                                                                 \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##EIG_NAME##evjBatched(                          \
      cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T* A,       \
      int lda, REAL_T* W, T* work, int lwork, int* info, syevjInfo_t params, int batchSize) {      \
    (void)handle; (void)jobz; (void)uplo; (void)n; (void)A; (void)lda; (void)W; (void)work;        \
    (void)lwork; (void)info; (void)params; (void)batchSize;                                        \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##sytrf_bufferSize(                              \
      cusolverDnHandle_t handle, int n, T* A, int lda, int* lwork) {                               \
    (void)handle; (void)n; (void)A; (void)lda; (void)lwork;                                        \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }                                                                                                \
  MF_CUBLAS_ABI_API cusolverStatus_t cusolverDn##P##sytrf(                                         \
      cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, T* A, int lda, int* ipiv, T* work,  \
      int lwork, int* info) {                                                                      \
    (void)handle; (void)uplo; (void)n; (void)A; (void)lda; (void)ipiv; (void)work; (void)lwork;    \
    (void)info;                                                                                    \
    return CUSOLVER_STATUS_NOT_SUPPORTED;                                                          \
  }

MF_CUSOLVER_DEFINE_UNSUPPORTED_FAMILY(D, double, double, sy, or)
MF_CUSOLVER_DEFINE_UNSUPPORTED_FAMILY(C, void, float, he, un)
MF_CUSOLVER_DEFINE_UNSUPPORTED_FAMILY(Z, void, double, he, un)

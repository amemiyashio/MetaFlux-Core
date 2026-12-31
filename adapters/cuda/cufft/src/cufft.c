#define _GNU_SOURCE

#include "internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MF_CUFFT_PLAN_MAGIC UINT32_C(0x4d464654)
#define MF_CUFFT_MAX_RANK 3
#define MF_CUFFT_LDS_MAX_N UINT32_C(4096)

#define MF_CUFFT_FORWARD (-1)
#define MF_CUFFT_INVERSE 1

#define MF_CUFFT_MODE_C2C UINT32_C(0)
#define MF_CUFFT_MODE_R2C UINT32_C(1)
#define MF_CUFFT_MODE_C2R UINT32_C(2)

#define MF_CUFFT_CUDA_R_32F ((cudaDataType_t)0)
#define MF_CUFFT_CUDA_C_32F ((cudaDataType_t)4)

typedef int cufftHandle;

typedef enum mf_cufft_result {
  CUFFT_SUCCESS = 0x0,
  CUFFT_INVALID_PLAN = 0x1,
  CUFFT_ALLOC_FAILED = 0x2,
  CUFFT_INVALID_TYPE = 0x3,
  CUFFT_INVALID_VALUE = 0x4,
  CUFFT_INTERNAL_ERROR = 0x5,
  CUFFT_EXEC_FAILED = 0x6,
  CUFFT_SETUP_FAILED = 0x7,
  CUFFT_INVALID_SIZE = 0x8,
  CUFFT_UNALIGNED_DATA = 0x9,
  CUFFT_INCOMPLETE_PARAMETER_LIST = 0xA,
  CUFFT_INVALID_DEVICE = 0xB,
  CUFFT_PARSE_ERROR = 0xC,
  CUFFT_NO_WORKSPACE = 0xD,
  CUFFT_NOT_IMPLEMENTED = 0xE,
  CUFFT_LICENSE_ERROR = 0x0F,
  CUFFT_NOT_SUPPORTED = 0x10
} cufftResult;

struct mf_cufft_plan {
  uint32_t magic;
  cufftHandle id;
  cublasHandle_t cublas;
  int auto_allocate;
  int planned;
  uint32_t rank;
  uint32_t mode;
  uint32_t n[MF_CUFFT_MAX_RANK];
  uint32_t batch;
  size_t work_size;
  void* work_area;
  mf_cu_device_pointer scratch[2];
  size_t scratch_bytes[2];
  struct mf_cufft_plan* next;
};

static struct mf_cufft_plan* mf_cufft_plans;
static cufftHandle mf_cufft_next_id = 1;

static cufftResult mf_cufft_from_cublas(cublasStatus_t status) {
  switch (status) {
  case CUBLAS_STATUS_SUCCESS:
    return CUFFT_SUCCESS;
  case CUBLAS_STATUS_NOT_INITIALIZED:
    return CUFFT_INVALID_PLAN;
  case CUBLAS_STATUS_ALLOC_FAILED:
    return CUFFT_ALLOC_FAILED;
  case CUBLAS_STATUS_INVALID_VALUE:
    return CUFFT_INVALID_VALUE;
  case CUBLAS_STATUS_EXECUTION_FAILED:
    return CUFFT_EXEC_FAILED;
  case CUBLAS_STATUS_NOT_SUPPORTED:
    return CUFFT_NOT_SUPPORTED;
  default:
    return CUFFT_INTERNAL_ERROR;
  }
}

static int mf_cufft_is_pow2_u64(uint64_t x) { return x > UINT64_C(0) && (x & (x - UINT64_C(1))) == UINT64_C(0); }

static struct mf_cufft_plan* mf_cufft_find_locked(cufftHandle plan) {
  struct mf_cufft_plan* cur = mf_cufft_plans;
  if (plan <= 0) {
    return NULL;
  }
  while (cur != NULL) {
    if (cur->id == plan && cur->magic == MF_CUFFT_PLAN_MAGIC) {
      return cur;
    }
    cur = cur->next;
  }
  return NULL;
}

static cufftHandle mf_cufft_alloc_id_locked(void) {
  for (;;) {
    cufftHandle candidate = mf_cufft_next_id;
    if (candidate <= 0) {
      candidate = 1;
    }
    mf_cufft_next_id = (candidate == INT32_MAX) ? 1 : (candidate + 1);
    if (mf_cufft_find_locked(candidate) == NULL) {
      return candidate;
    }
  }
}

static void mf_cufft_free_scratch_locked(struct mf_cufft_plan* p, struct cublasContext* cur) {
  for (uint32_t i = UINT32_C(0); i < UINT32_C(2); ++i) {
    if (p->scratch[i] != (mf_cu_device_pointer)0) {
      if (cur != NULL && cur->driver.mem_free != NULL) {
        (void)cur->driver.mem_free(p->scratch[i]);
      }
      p->scratch[i] = (mf_cu_device_pointer)0;
      p->scratch_bytes[i] = 0U;
    }
  }
}

static int mf_cufft_embed_matches_contiguous(int rank, const long long int* n,
                                             const long long int* embed, long long int stride,
                                             long long int dist, int is_onesided,
                                             long long int batch, uint64_t* out_elems) {
  uint64_t expected_dist = UINT64_C(1);
  uint64_t last_dim = UINT64_C(0);
  if (out_elems == NULL) {
    return 0;
  }
  last_dim = is_onesided != 0 ? ((uint64_t)n[rank - 1] / UINT64_C(2) + UINT64_C(1))
                              : (uint64_t)n[rank - 1];
  for (int i = 0; i < rank; ++i) {
    const uint64_t d = (i == rank - 1) ? last_dim : (uint64_t)n[i];
    if (d == UINT64_C(0) || expected_dist > UINT64_MAX / d) {
      return 0;
    }
    expected_dist *= d;
  }
  if (embed != NULL) {
    if (stride != INT64_C(1)) {
      return 0;
    }
    for (int i = 1; i < rank; ++i) {
      const uint64_t d = (i == rank - 1) ? last_dim : (uint64_t)n[i];
      if (embed[i] != (long long int)d) {
        return 0;
      }
    }
    if (batch > INT64_C(1) && dist != (long long int)expected_dist) {
      return 0;
    }
  }
  *out_elems = expected_dist;
  return 1;
}

static cufftResult mf_cufft_acquire_scratch_locked(struct mf_cufft_plan* p,
                                                   struct cublasContext* cur, uint32_t slot,
                                                   size_t bytes, mf_cu_device_pointer* out_ptr) {
  if (slot >= UINT32_C(2) || out_ptr == NULL) {
    return CUFFT_INVALID_VALUE;
  }
  if (bytes == 0U) {
    *out_ptr = (mf_cu_device_pointer)0;
    return CUFFT_SUCCESS;
  }
  if (p->scratch[slot] != (mf_cu_device_pointer)0 && p->scratch_bytes[slot] >= bytes) {
    *out_ptr = p->scratch[slot];
    return CUFFT_SUCCESS;
  }
  if (cur->driver.mem_alloc == NULL || cur->driver.mem_free == NULL) {
    return CUFFT_ALLOC_FAILED;
  }
  if (p->scratch[slot] != (mf_cu_device_pointer)0) {
    (void)cur->driver.mem_free(p->scratch[slot]);
    p->scratch[slot] = (mf_cu_device_pointer)0;
    p->scratch_bytes[slot] = 0U;
  }
  {
    mf_cu_device_pointer ptr = (mf_cu_device_pointer)0;
    const cublasStatus_t st = mf_cublas_map_driver_status(cur->driver.mem_alloc(&ptr, bytes));
    if (st != CUBLAS_STATUS_SUCCESS || ptr == (mf_cu_device_pointer)0) {
      return (st != CUBLAS_STATUS_SUCCESS) ? mf_cufft_from_cublas(st) : CUFFT_ALLOC_FAILED;
    }
    p->scratch[slot] = ptr;
    p->scratch_bytes[slot] = bytes;
    *out_ptr = ptr;
  }
  return CUFFT_SUCCESS;
}

static cufftResult mf_cufft_exec_c2c_axis_locked(
    struct cublasContext* cur, mf_cu_device_pointer orig_src, mf_cu_device_pointer dst,
    mf_cu_device_pointer scratch, uint32_t batch_axis, uint32_t n_len, uint32_t inv_bit,
    uint32_t elem_stride, uint32_t inner_count, size_t total_cplx_bytes) {
  if (n_len == UINT32_C(1)) {
    if (orig_src != dst) {
      return mf_cufft_from_cublas(
          mf_cublas_copy_dtod_async_locked(cur, dst, orig_src, total_cplx_bytes));
    }
    return CUFFT_SUCCESS;
  }
  if (n_len <= MF_CUFFT_LDS_MAX_N) {
    const uint32_t flags = MF_CUFFT_MODE_C2C | inv_bit;
    return mf_cufft_from_cublas(mf_cublas_launch_cufft_locked(
        cur, dst, orig_src, dst, dst, batch_axis, flags, n_len, UINT32_C(0), elem_stride,
        inner_count, (unsigned int)batch_axis));
  }
  {
    /* Global Stockham ping-pong C2C pass (stage_mode=1, stage_len=mh=1,2,4,...,n/2). */
    uint32_t passes = UINT32_C(0);
    for (uint32_t t = n_len; t > UINT32_C(1); t >>= 1U) {
      ++passes;
    }
    if (scratch == (mf_cu_device_pointer)0 || scratch == dst || scratch == orig_src) {
      return CUFFT_INVALID_VALUE;
    }
    const uint64_t half_total = (uint64_t)batch_axis * (uint64_t)(n_len >> 1U);
    const uint64_t gx_u64 = (half_total + UINT64_C(255)) / UINT64_C(256);
    if (gx_u64 == UINT64_C(0) || gx_u64 > UINT32_MAX) {
      return CUFFT_INVALID_SIZE;
    }
    const unsigned int gx = (unsigned int)gx_u64;
    const uint32_t flags = MF_CUFFT_MODE_C2C | inv_bit | (UINT32_C(1) << 4U);
    mf_cu_device_pointer cur_src = orig_src;
    mf_cu_device_pointer cur_dst = (mf_cu_device_pointer)0;
    if (orig_src == dst) {
      if ((passes & UINT32_C(1)) != UINT32_C(0)) {
        const cublasStatus_t cp =
            mf_cublas_copy_dtod_async_locked(cur, scratch, dst, total_cplx_bytes);
        if (cp != CUBLAS_STATUS_SUCCESS) {
          return mf_cufft_from_cublas(cp);
        }
        cur_src = scratch;
        cur_dst = dst;
      } else {
        cur_src = dst;
        cur_dst = scratch;
      }
    } else {
      cur_dst = ((passes & UINT32_C(1)) != UINT32_C(0)) ? dst : scratch;
    }
    for (uint32_t pass = UINT32_C(0), mh = UINT32_C(1); pass < passes; ++pass, mh <<= 1U) {
      const cublasStatus_t st = mf_cublas_launch_cufft_locked(
          cur, cur_dst, cur_src, cur_dst, cur_dst, batch_axis, flags, n_len, mh, elem_stride,
          inner_count, gx);
      if (st != CUBLAS_STATUS_SUCCESS) {
        return mf_cufft_from_cublas(st);
      }
      {
        const mf_cu_device_pointer next_src = cur_dst;
        const mf_cu_device_pointer next_dst = (cur_dst == dst) ? scratch : dst;
        cur_src = next_src;
        cur_dst = next_dst;
      }
    }
  }
  return CUFFT_SUCCESS;
}

MF_CUBLAS_ABI_API cufftResult cufftCreate(cufftHandle* handle) {
  struct mf_cufft_plan* created = NULL;
  cublasHandle_t cublas = NULL;
  cublasStatus_t cb_st = CUBLAS_STATUS_SUCCESS;
  if (handle == NULL) {
    return CUFFT_INVALID_VALUE;
  }
  *handle = 0;
  cb_st = cublasCreate_v2(&cublas);
  if (cb_st != CUBLAS_STATUS_SUCCESS) {
    return mf_cufft_from_cublas(cb_st);
  }
  created = (struct mf_cufft_plan*)calloc(1U, sizeof(*created));
  if (created == NULL) {
    (void)cublasDestroy_v2(cublas);
    return CUFFT_ALLOC_FAILED;
  }
  created->magic = MF_CUFFT_PLAN_MAGIC;
  created->cublas = cublas;
  created->auto_allocate = 1;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  created->id = mf_cufft_alloc_id_locked();
  created->next = mf_cufft_plans;
  mf_cufft_plans = created;
  *handle = created->id;
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return CUFFT_SUCCESS;
}

MF_CUBLAS_ABI_API cufftResult cufftDestroy(cufftHandle plan) {
  struct mf_cufft_plan** link = NULL;
  struct mf_cufft_plan* victim = NULL;
  cublasHandle_t owned = NULL;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  link = &mf_cufft_plans;
  while (*link != NULL && (*link)->id != plan) {
    link = &(*link)->next;
  }
  if (*link != NULL && (*link)->magic == MF_CUFFT_PLAN_MAGIC) {
    victim = *link;
    *link = victim->next;
    owned = victim->cublas;
    mf_cufft_free_scratch_locked(victim, mf_cublas_find_locked(owned));
    victim->magic = UINT32_C(0);
    victim->cublas = NULL;
    free(victim);
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  if (victim == NULL) {
    return CUFFT_INVALID_PLAN;
  }
  return mf_cufft_from_cublas(cublasDestroy_v2(owned));
}

MF_CUBLAS_ABI_API cufftResult cufftSetAutoAllocation(cufftHandle plan, int autoAllocate) {
  cufftResult status = CUFFT_INVALID_PLAN;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  {
    struct mf_cufft_plan* p = mf_cufft_find_locked(plan);
    if (p != NULL) {
      p->auto_allocate = (autoAllocate != 0) ? 1 : 0;
      status = CUFFT_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cufftResult cufftSetStream(cufftHandle plan, cudaStream_t stream) {
  cufftResult status = CUFFT_INVALID_PLAN;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  {
    struct mf_cufft_plan* p = mf_cufft_find_locked(plan);
    if (p != NULL) {
      struct cublasContext* cur = mf_cublas_find_locked(p->cublas);
      if (cur != NULL) {
        cur->stream = stream;
        status = CUFFT_SUCCESS;
      }
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cufftResult cufftSetWorkArea(cufftHandle plan, void* workArea) {
  cufftResult status = CUFFT_INVALID_PLAN;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  {
    struct mf_cufft_plan* p = mf_cufft_find_locked(plan);
    if (p != NULL) {
      p->work_area = workArea;
      status = CUFFT_SUCCESS;
    }
  }
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cufftResult cufftXtMakePlanMany(
    cufftHandle plan, int rank, long long int* n, long long int* inembed, long long int istride,
    long long int idist, cudaDataType_t inputtype, long long int* onembed, long long int ostride,
    long long int odist, cudaDataType_t outputtype, long long int batch, size_t* workSize,
    cudaDataType_t executiontype) {
  cufftResult status = CUFFT_INVALID_PLAN;
  uint32_t mode = MF_CUFFT_MODE_C2C;
  uint64_t in_sig_elems = UINT64_C(0);
  uint64_t out_sig_elems = UINT64_C(0);
  uint64_t cplx_sig_elems = UINT64_C(0);
  uint64_t total_cplx_elems = UINT64_C(0);
  int need_stockham = 0;
  size_t ws_bytes = 0U;

  (void)pthread_mutex_lock(&mf_cublas_mutex);
  {
    struct mf_cufft_plan* p = mf_cufft_find_locked(plan);
    struct cublasContext* cur = (p != NULL) ? mf_cublas_find_locked(p->cublas) : NULL;
    if (p == NULL || cur == NULL) {
      goto done;
    }
    if (rank < 1 || rank > MF_CUFFT_MAX_RANK || n == NULL || workSize == NULL ||
        batch < INT64_C(0) || batch > (long long int)UINT32_MAX) {
      status = CUFFT_INVALID_VALUE;
      goto done;
    }
    if (executiontype != MF_CUFFT_CUDA_C_32F) {
      status = CUFFT_NOT_SUPPORTED;
      goto done;
    }
    if (inputtype == MF_CUFFT_CUDA_C_32F && outputtype == MF_CUFFT_CUDA_C_32F) {
      mode = MF_CUFFT_MODE_C2C;
    } else if (inputtype == MF_CUFFT_CUDA_R_32F && outputtype == MF_CUFFT_CUDA_C_32F) {
      mode = MF_CUFFT_MODE_R2C;
    } else if (inputtype == MF_CUFFT_CUDA_C_32F && outputtype == MF_CUFFT_CUDA_R_32F) {
      mode = MF_CUFFT_MODE_C2R;
    } else {
      status = CUFFT_NOT_SUPPORTED;
      goto done;
    }
    for (int i = 0; i < rank; ++i) {
      if (n[i] <= INT64_C(0)) {
        status = CUFFT_INVALID_SIZE;
        goto done;
      }
      if ((uint64_t)n[i] > UINT32_MAX || !mf_cufft_is_pow2_u64((uint64_t)n[i])) {
        status = CUFFT_NOT_SUPPORTED;
        goto done;
      }
      if (mode != MF_CUFFT_MODE_C2C && i == rank - 1) {
        if (n[i] < INT64_C(2) || (uint64_t)n[i] > MF_CUFFT_LDS_MAX_N) {
          status = CUFFT_NOT_SUPPORTED;
          goto done;
        }
      } else if ((uint64_t)n[i] > MF_CUFFT_LDS_MAX_N) {
        need_stockham = 1;
      }
    }
    if (!mf_cufft_embed_matches_contiguous(rank, n, inembed, istride, idist,
                                           mode == MF_CUFFT_MODE_C2R, batch, &in_sig_elems) ||
        !mf_cufft_embed_matches_contiguous(rank, n, onembed, ostride, odist,
                                           mode == MF_CUFFT_MODE_R2C, batch, &out_sig_elems)) {
      status = CUFFT_NOT_SUPPORTED;
      goto done;
    }
    cplx_sig_elems = (mode == MF_CUFFT_MODE_C2R) ? in_sig_elems : out_sig_elems;
    if (batch > INT64_C(0)) {
      if (in_sig_elems > UINT64_MAX / (uint64_t)batch ||
          out_sig_elems > UINT64_MAX / (uint64_t)batch ||
          cplx_sig_elems > UINT64_MAX / (uint64_t)batch) {
        status = CUFFT_INVALID_SIZE;
        goto done;
      }
      const uint64_t total_in = in_sig_elems * (uint64_t)batch;
      const uint64_t total_out = out_sig_elems * (uint64_t)batch;
      total_cplx_elems = cplx_sig_elems * (uint64_t)batch;
      /* Driver BufferU32 spans must fit in uint32_t words (2 u32 words per complex element). */
      if (total_cplx_elems > (UINT32_MAX / UINT64_C(2)) ||
          (mode == MF_CUFFT_MODE_R2C && total_in > UINT32_MAX) ||
          (mode == MF_CUFFT_MODE_C2R && total_out > UINT32_MAX)) {
        status = CUFFT_NOT_SUPPORTED;
        goto done;
      }
      if (total_cplx_elems > (SIZE_MAX / (size_t)16U)) {
        status = CUFFT_INVALID_SIZE;
        goto done;
      }
      const size_t cplx_bytes = (size_t)(total_cplx_elems * UINT64_C(8));
      if (mode == MF_CUFFT_MODE_C2R && rank > 1) {
        ws_bytes = need_stockham != 0 ? (cplx_bytes * 2U) : cplx_bytes;
      } else if (need_stockham != 0) {
        ws_bytes = cplx_bytes;
      }
    }
    p->rank = (uint32_t)rank;
    p->mode = mode;
    for (int i = 0; i < MF_CUFFT_MAX_RANK; ++i) {
      p->n[i] = (i < rank) ? (uint32_t)n[i] : UINT32_C(1);
    }
    p->batch = (uint32_t)batch;
    p->work_size = ws_bytes;
    p->planned = 1;
    *workSize = ws_bytes;
    status = CUFFT_SUCCESS;
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

MF_CUBLAS_ABI_API cufftResult cufftXtExec(cufftHandle plan, void* input, void* output,
                                          int direction) {
  cufftResult status = CUFFT_INVALID_PLAN;
  (void)pthread_mutex_lock(&mf_cublas_mutex);
  {
    struct mf_cufft_plan* p = mf_cufft_find_locked(plan);
    struct cublasContext* cur = (p != NULL) ? mf_cublas_find_locked(p->cublas) : NULL;
    if (p == NULL || cur == NULL) {
      goto done;
    }
    if (p->planned == 0) {
      status = CUFFT_INVALID_PLAN;
      goto done;
    }
    if (direction != MF_CUFFT_FORWARD && direction != MF_CUFFT_INVERSE) {
      status = CUFFT_INVALID_VALUE;
      goto done;
    }
    if (p->mode == MF_CUFFT_MODE_R2C && direction != MF_CUFFT_FORWARD) {
      status = CUFFT_INVALID_VALUE;
      goto done;
    }
    if (p->mode == MF_CUFFT_MODE_C2R && direction != MF_CUFFT_INVERSE) {
      status = CUFFT_INVALID_VALUE;
      goto done;
    }
    if (p->batch == UINT32_C(0)) {
      status = CUFFT_SUCCESS;
      goto done;
    }
    if (input == NULL || output == NULL) {
      status = CUFFT_INVALID_VALUE;
      goto done;
    }
    if (p->mode != MF_CUFFT_MODE_C2C && p->rank > UINT32_C(1) && input == output &&
        p->mode == MF_CUFFT_MODE_R2C) {
      status = CUFFT_NOT_SUPPORTED;
      goto done;
    }
    {
      const mf_cu_device_pointer src_ptr = (mf_cu_device_pointer)(uintptr_t)input;
      const mf_cu_device_pointer dst_ptr = (mf_cu_device_pointer)(uintptr_t)output;
      const uint32_t inv_bit = (direction == MF_CUFFT_INVERSE) ? (UINT32_C(1) << 2U) : UINT32_C(0);
      const uint32_t rank = p->rank;
      const uint32_t last = rank - UINT32_C(1);
      const uint32_t n_last = p->n[last];
      const uint32_t cplx_last =
          (p->mode == MF_CUFFT_MODE_C2C) ? n_last : (n_last / UINT32_C(2) + UINT32_C(1));
      uint64_t outer_prod = (uint64_t)p->batch;
      for (uint32_t d = UINT32_C(0); d < last; ++d) {
        outer_prod *= (uint64_t)p->n[d];
      }
      const uint64_t total_cplx = outer_prod * (uint64_t)cplx_last;
      const size_t cplx_bytes = (size_t)(total_cplx * UINT64_C(8));
      mf_cu_device_pointer work0 = (mf_cu_device_pointer)0;
      mf_cu_device_pointer work1 = (mf_cu_device_pointer)0;
      int need_work0 = (p->mode == MF_CUFFT_MODE_C2R && rank > UINT32_C(1)) ? 1 : 0;
      int need_work1 = 0;
      for (uint32_t d = UINT32_C(0); d < rank; ++d) {
        if ((p->mode == MF_CUFFT_MODE_C2C || d < last) && p->n[d] > MF_CUFFT_LDS_MAX_N) {
          if (p->mode == MF_CUFFT_MODE_C2R && rank > UINT32_C(1)) {
            need_work1 = 1;
          } else {
            need_work0 = 1;
          }
        }
      }
      if (need_work0 != 0) {
        if (p->work_area != NULL) {
          work0 = (mf_cu_device_pointer)(uintptr_t)p->work_area;
          if (work0 == src_ptr || work0 == dst_ptr) {
            status = CUFFT_INVALID_VALUE;
            goto done;
          }
          if (need_work1 != 0) {
            work1 = work0 + (mf_cu_device_pointer)cplx_bytes;
            if (work1 == src_ptr || work1 == dst_ptr) {
              status = CUFFT_INVALID_VALUE;
              goto done;
            }
          }
        } else {
          status = mf_cufft_acquire_scratch_locked(p, cur, UINT32_C(0), cplx_bytes, &work0);
          if (status != CUFFT_SUCCESS) {
            goto done;
          }
          if (need_work1 != 0) {
            status = mf_cufft_acquire_scratch_locked(p, cur, UINT32_C(1), cplx_bytes, &work1);
            if (status != CUFFT_SUCCESS) {
              goto done;
            }
          }
        }
      }

      if (p->mode == MF_CUFFT_MODE_C2C) {
        uint64_t inner = UINT64_C(1);
        for (int d = (int)last; d >= 0; --d) {
          const uint32_t n_d = p->n[d];
          uint64_t outer = (uint64_t)p->batch;
          for (int k = 0; k < d; ++k) {
            outer *= (uint64_t)p->n[k];
          }
          const uint32_t axis_batch = (uint32_t)(outer * inner);
          const mf_cu_device_pointer axis_src = (d == (int)last) ? src_ptr : dst_ptr;
          status = mf_cufft_exec_c2c_axis_locked(cur, axis_src, dst_ptr, work0, axis_batch, n_d,
                                                 inv_bit, (uint32_t)inner, (uint32_t)inner,
                                                 cplx_bytes);
          if (status != CUFFT_SUCCESS) {
            goto done;
          }
          inner *= (uint64_t)n_d;
        }
      } else if (p->mode == MF_CUFFT_MODE_R2C) {
        const uint32_t r2c_flags = MF_CUFFT_MODE_R2C;
        status = mf_cufft_from_cublas(mf_cublas_launch_cufft_locked(
            cur, dst_ptr, src_ptr, dst_ptr, dst_ptr, (uint32_t)outer_prod, r2c_flags, n_last,
            UINT32_C(0), UINT32_C(1), UINT32_C(1), (unsigned int)outer_prod));
        if (status != CUFFT_SUCCESS) {
          goto done;
        }
        if (rank > UINT32_C(1)) {
          uint64_t inner = (uint64_t)cplx_last;
          for (int d = (int)last - 1; d >= 0; --d) {
            const uint32_t n_d = p->n[d];
            uint64_t outer = (uint64_t)p->batch;
            for (int k = 0; k < d; ++k) {
              outer *= (uint64_t)p->n[k];
            }
            const uint32_t axis_batch = (uint32_t)(outer * inner);
            status = mf_cufft_exec_c2c_axis_locked(cur, dst_ptr, dst_ptr, work0, axis_batch, n_d,
                                                   UINT32_C(0), (uint32_t)inner, (uint32_t)inner,
                                                   cplx_bytes);
            if (status != CUFFT_SUCCESS) {
              goto done;
            }
            inner *= (uint64_t)n_d;
          }
        }
      } else {
        /* C2R: run outer inverse C2C axes first into work0 (preserving src), then final C2R. */
        mf_cu_device_pointer c2r_src = src_ptr;
        if (rank > UINT32_C(1)) {
          uint64_t inner = (uint64_t)cplx_last;
          for (int d = (int)last - 1; d >= 0; --d) {
            const uint32_t n_d = p->n[d];
            uint64_t outer = (uint64_t)p->batch;
            for (int k = 0; k < d; ++k) {
              outer *= (uint64_t)p->n[k];
            }
            const uint32_t axis_batch = (uint32_t)(outer * inner);
            const mf_cu_device_pointer axis_src = (d == (int)last - 1) ? src_ptr : work0;
            status = mf_cufft_exec_c2c_axis_locked(cur, axis_src, work0, work1, axis_batch, n_d,
                                                   inv_bit, (uint32_t)inner, (uint32_t)inner,
                                                   cplx_bytes);
            if (status != CUFFT_SUCCESS) {
              goto done;
            }
            inner *= (uint64_t)n_d;
          }
          c2r_src = work0;
        }
        {
          const uint32_t c2r_flags = MF_CUFFT_MODE_C2R | inv_bit;
          status = mf_cufft_from_cublas(mf_cublas_launch_cufft_locked(
              cur, dst_ptr, c2r_src, dst_ptr, dst_ptr, (uint32_t)outer_prod, c2r_flags, n_last,
              UINT32_C(0), UINT32_C(1), UINT32_C(1), (unsigned int)outer_prod));
        }
      }
    }
  }
done:
  (void)pthread_mutex_unlock(&mf_cublas_mutex);
  return status;
}

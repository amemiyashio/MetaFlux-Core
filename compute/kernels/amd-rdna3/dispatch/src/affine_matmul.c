#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/compute/kernels/amd_rdna3/device_ops.h"
#include "metaflux/hal/binding/queue.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

void mf_compute_release_affine(mf_compute_affine_weight *w) {
    if (!w) return;
    if (w->generation==mf_rdna3_get_device_ops()->generation()) {
        if (w->packed_host) mf_rdna3_get_device_ops()->free(w->packed_host,w->packed_bytes);
        if (w->scales_host) mf_rdna3_get_device_ops()->free(w->scales_host,w->group_bytes);
        if (w->offsets_host) mf_rdna3_get_device_ops()->free(w->offsets_host,w->offset_bytes ? w->offset_bytes : w->group_bytes);
    }
    memset(w,0,sizeof(*w));
}

typedef enum {
    MF_APACK_I8 = 0,
    MF_APACK_U4 = 1,
    MF_APACK_I6 = 2,
    MF_APACK_I6_BLOCK256 = 3
} mf_affine_pack_kind;

typedef struct {
    mf_affine_pack_kind kind;
    const char *src;
    size_t stride;
    uint32_t k, n, col_begin, col_end;
    bool offsets;
    mf_compute_decode_affine_row decode;
    mf_compute_decode_i6_block256_row decode_b256;
    uint32_t *packed;
    void *scales;
    void *offsets_dst;
    bool ok;
} mf_affine_pack_task;

static void *mf_affine_pack_worker(void *arg) {
    mf_affine_pack_task *t = (mf_affine_pack_task *)arg;
    enum { TILE_COLS = 32U };
    const uint32_t k = t->k, n = t->n;
    int8_t *q = (int8_t *)malloc(k);
    if (!q) { t->ok = false; return NULL; }

    bool ok = true;
    if (t->kind == MF_APACK_I6_BLOCK256) {
        const uint32_t groups = k / 16U;
        const uint32_t super_groups = k / 256U;
        const uint32_t words_per_col = groups * 3U;
        int8_t *sub_s = (int8_t *)malloc(groups);
        uint16_t *sup_d = (uint16_t *)malloc((size_t)super_groups * sizeof(uint16_t));
        uint32_t *tp = (uint32_t *)malloc((size_t)words_per_col * TILE_COLS * sizeof(uint32_t));
        int8_t *ts = (int8_t *)malloc((size_t)groups * TILE_COLS);
        uint16_t *td = (uint16_t *)malloc((size_t)super_groups * TILE_COLS * sizeof(uint16_t));
        if (!sub_s || !sup_d || !tp || !ts || !td) {
            free(q); free(sub_s); free(sup_d); free(tp); free(ts); free(td);
            t->ok = false; return NULL;
        }
        int8_t *scales_out = (int8_t *)t->scales;
        uint16_t *super_out = (uint16_t *)t->offsets_dst;
        for (uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += TILE_COLS) {
            const uint32_t cnt = (cb + TILE_COLS <= t->col_end) ? TILE_COLS : (t->col_end - cb);
            for (uint32_t j = 0; ok && j < cnt; ++j) {
                ok = t->decode_b256(t->src + (size_t)(cb + j) * t->stride, q, sub_s, sup_d, k);
                if (!ok) break;
                for (uint32_t sg = 0; sg < super_groups; ++sg) {
                    td[(size_t)sg * cnt + j] = sup_d[sg];
                }
                for (uint32_t g = 0; ok && g < groups; ++g) {
                    uint32_t w0 = 0, w1 = 0, w2 = 0;
                    const int8_t *qg = q + (size_t)g * 16U;
                    for (unsigned lane = 0; lane < 16U; ++lane) {
                        const int v = (int)qg[lane] + 32;
                        if (v < 0 || v > 63) { ok = false; break; }
                        const uint32_t u = (uint32_t)v;
                        if (lane < 8U) w0 |= (u & 15U) << (4U * lane);
                        else w1 |= (u & 15U) << (4U * (lane - 8U));
                        w2 |= ((u >> 4U) & 3U) << (2U * lane);
                    }
                    if (!ok) break;
                    tp[(size_t)(g * 3U + 0U) * cnt + j] = w0;
                    tp[(size_t)(g * 3U + 1U) * cnt + j] = w1;
                    tp[(size_t)(g * 3U + 2U) * cnt + j] = w2;
                    ts[(size_t)g * cnt + j] = sub_s[g];
                }
            }
            if (!ok) break;
            for (uint32_t sg = 0; sg < super_groups; ++sg) {
                memcpy(super_out + (size_t)sg * n + cb, td + (size_t)sg * cnt, cnt * sizeof(uint16_t));
            }
            for (uint32_t g = 0; g < groups; ++g) {
                memcpy(scales_out + (size_t)g * n + cb, ts + (size_t)g * cnt, cnt);
            }
            for (uint32_t w = 0; w < words_per_col; ++w) {
                memcpy(t->packed + (size_t)w * n + cb, tp + (size_t)w * cnt, cnt * sizeof(uint32_t));
            }
        }
        free(sub_s); free(sup_d); free(tp); free(ts); free(td);
    } else {
        const uint32_t dec_groups = k / 16U;
        const uint32_t out_groups = (t->kind == MF_APACK_U4) ? (k / 32U) : dec_groups;
        const uint32_t words_per_col = (t->kind == MF_APACK_I8) ? (k / 4U)
                                     : ((t->kind == MF_APACK_U4) ? (k / 8U) : (dec_groups * 3U));
        float *sc = (float *)malloc((size_t)dec_groups * sizeof(float));
        float *off = (float *)calloc(dec_groups, sizeof(float));
        uint32_t *tp = (uint32_t *)malloc((size_t)words_per_col * TILE_COLS * sizeof(uint32_t));
        float *ts = (float *)malloc((size_t)out_groups * TILE_COLS * sizeof(float));
        float *to = t->offsets ? (float *)malloc((size_t)out_groups * TILE_COLS * sizeof(float)) : NULL;
        if (!sc || !off || !tp || !ts || (t->offsets && !to)) {
            free(q); free(sc); free(off); free(tp); free(ts); free(to);
            t->ok = false; return NULL;
        }
        float *scales_out = (float *)t->scales;
        float *offsets_out = (float *)t->offsets_dst;
        for (uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += TILE_COLS) {
            const uint32_t cnt = (cb + TILE_COLS <= t->col_end) ? TILE_COLS : (t->col_end - cb);
            for (uint32_t j = 0; ok && j < cnt; ++j) {
                ok = t->decode(t->src + (size_t)(cb + j) * t->stride, q, sc, off, k);
                if (!ok) break;
                if (t->kind == MF_APACK_I8) {
                    for (uint32_t i = 0; i < k; i += 4U) {
                        uint32_t word = 0;
                        for (unsigned lane = 0; lane < 4U; ++lane) word |= (uint32_t)(uint8_t)q[i + lane] << (8U * lane);
                        tp[(size_t)(i / 4U) * cnt + j] = word;
                    }
                    for (uint32_t g = 0; g < out_groups; ++g) {
                        ts[(size_t)g * cnt + j] = sc[g];
                        if (t->offsets) to[(size_t)g * cnt + j] = off[g];
                    }
                } else if (t->kind == MF_APACK_U4) {
                    for (uint32_t i = 0; i < k; i += 8U) {
                        uint32_t word = 0;
                        for (unsigned lane = 0; lane < 8U; ++lane) {
                            if (q[i + lane] < 0 || q[i + lane] > 15) { ok = false; break; }
                            word |= (uint32_t)(uint8_t)q[i + lane] << (4U * lane);
                        }
                        if (!ok) break;
                        tp[(size_t)(i / 8U) * cnt + j] = word;
                    }
                    for (uint32_t g = 0; ok && g < out_groups; ++g) {
                        if (sc[g * 2U] != sc[g * 2U + 1U] || (t->offsets && off[g * 2U] != off[g * 2U + 1U])) {
                            ok = false; break;
                        }
                        ts[(size_t)g * cnt + j] = sc[g * 2U];
                        if (t->offsets) to[(size_t)g * cnt + j] = off[g * 2U];
                    }
                } else {
                    for (uint32_t g = 0; ok && g < dec_groups; ++g) {
                        uint32_t w0 = 0, w1 = 0, w2 = 0;
                        for (unsigned lane = 0; lane < 16U; ++lane) {
                            const int v = (int)q[g * 16U + lane] + 32;
                            if (v < 0 || v > 63) { ok = false; break; }
                            const uint32_t u = (uint32_t)v;
                            if (lane < 8U) w0 |= (u & 15U) << (4U * lane);
                            else w1 |= (u & 15U) << (4U * (lane - 8U));
                            w2 |= ((u >> 4U) & 3U) << (2U * lane);
                        }
                        if (!ok) break;
                        tp[(size_t)(g * 3U + 0U) * cnt + j] = w0;
                        tp[(size_t)(g * 3U + 1U) * cnt + j] = w1;
                        tp[(size_t)(g * 3U + 2U) * cnt + j] = w2;
                        ts[(size_t)g * cnt + j] = sc[g];
                    }
                }
            }
            if (!ok) break;
            for (uint32_t g = 0; g < out_groups; ++g) {
                memcpy(scales_out + (size_t)g * n + cb, ts + (size_t)g * cnt, cnt * sizeof(float));
                if (t->offsets) memcpy(offsets_out + (size_t)g * n + cb, to + (size_t)g * cnt, cnt * sizeof(float));
            }
            for (uint32_t w = 0; w < words_per_col; ++w) {
                memcpy(t->packed + (size_t)w * n + cb, tp + (size_t)w * cnt, cnt * sizeof(uint32_t));
            }
        }
        free(sc); free(off); free(tp); free(ts); free(to);
    }
    free(q);
    t->ok = ok;
    return NULL;
}

static bool mf_run_affine_pack(mf_affine_pack_kind kind, const void *src, size_t stride,
                               uint32_t k, uint32_t n, bool offsets,
                               mf_compute_decode_affine_row decode,
                               mf_compute_decode_i6_block256_row decode_b256,
                               mf_compute_affine_weight *w) {
    enum { MAX_PACK_THREADS = 8U };
    uint32_t n_threads = (n >= 512U && k >= 256U) ? MAX_PACK_THREADS : 1U;
    const uint32_t cols_per = ((n / n_threads) + 31U) & ~31U;
    if (cols_per == 0U) n_threads = 1U;
    mf_affine_pack_task tasks[MAX_PACK_THREADS];
    pthread_t tids[MAX_PACK_THREADS];
    uint32_t active = 0U;
    for (uint32_t ti = 0; ti < n_threads; ++ti) {
        const uint32_t cb = ti * cols_per;
        if (cb >= n) break;
        const uint32_t ce = (ti + 1U == n_threads || cb + cols_per > n) ? n : (cb + cols_per);
        tasks[active] = (mf_affine_pack_task){
            kind, (const char *)src, stride, k, n, cb, ce, offsets,
            decode, decode_b256, (uint32_t *)w->packed_host, w->scales_host, w->offsets_host, false
        };
        ++active;
    }
    if (active <= 1U) {
        mf_affine_pack_worker(&tasks[0]);
    } else {
        uint32_t spawned = 0U;
        for (uint32_t ti = 1U; ti < active; ++ti) {
            if (pthread_create(&tids[ti], NULL, mf_affine_pack_worker, &tasks[ti]) == 0) {
                ++spawned;
            } else {
                mf_affine_pack_worker(&tasks[ti]);
                tids[ti] = (pthread_t)0;
            }
        }
        mf_affine_pack_worker(&tasks[0]);
        for (uint32_t ti = 1U; ti < active; ++ti) {
            if (spawned && tids[ti]) pthread_join(tids[ti], NULL);
        }
    }
    for (uint32_t ti = 0; ti < active; ++ti) {
        if (!tasks[ti].ok) return false;
    }
    return true;
}

bool mf_compute_pack_affine(const void *src,size_t stride,uint32_t k,uint32_t n,
        bool offsets,mf_compute_decode_affine_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_rdna3_get_device_ops()->generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)k*n; w->group_bytes=(size_t)(k/16)*n*sizeof(float);
    w->offset_bytes=offsets ? w->group_bytes : 0;
    if (mf_rdna3_get_device_ops()->alloc_raw(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->group_bytes,&w->scales_host,&w->scales_va) ||
        (offsets && mf_rdna3_get_device_ops()->alloc_raw(w->offset_bytes,&w->offsets_host,&w->offsets_va))) {
        mf_compute_release_affine(w); return false;
    }
    if (!mf_run_affine_pack(MF_APACK_I8,src,stride,k,n,offsets,decode,NULL,w)) {
        mf_compute_release_affine(w); return false;
    }
    return true;
}

bool mf_compute_pack_affine_u4(const void *src,size_t stride,uint32_t k,uint32_t n,
        bool offsets,mf_compute_decode_affine_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_rdna3_get_device_ops()->generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)(k/8)*n*sizeof(uint32_t);
    w->group_bytes=(size_t)(k/32)*n*sizeof(float);
    w->offset_bytes=offsets ? w->group_bytes : 0;
    if (mf_rdna3_get_device_ops()->alloc_raw(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->group_bytes,&w->scales_host,&w->scales_va) ||
        (offsets && mf_rdna3_get_device_ops()->alloc_raw(w->offset_bytes,&w->offsets_host,&w->offsets_va))) {
        mf_compute_release_affine(w); return false;
    }
    if (!mf_run_affine_pack(MF_APACK_U4,src,stride,k,n,offsets,decode,NULL,w)) {
        mf_compute_release_affine(w); return false;
    }
    return true;
}

bool mf_compute_pack_affine_i6(const void *src,size_t stride,uint32_t k,uint32_t n,
        mf_compute_decode_affine_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_rdna3_get_device_ops()->generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)(k/16)*3U*n*sizeof(uint32_t);
    w->group_bytes=(size_t)(k/16)*n*sizeof(float);
    if (mf_rdna3_get_device_ops()->alloc_raw(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->group_bytes,&w->scales_host,&w->scales_va)) {
        mf_compute_release_affine(w); return false;
    }
    if (!mf_run_affine_pack(MF_APACK_I6,src,stride,k,n,false,decode,NULL,w)) {
        mf_compute_release_affine(w); return false;
    }
    return true;
}

bool mf_compute_pack_affine_i6_block256(const void *src,size_t stride,uint32_t k,uint32_t n,
        mf_compute_decode_i6_block256_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_rdna3_get_device_ops()->generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)(k/16)*3U*n*sizeof(uint32_t);
    w->group_bytes=(size_t)(k/16)*n;
    w->offset_bytes=(size_t)(k/256)*n*sizeof(uint16_t);
    if (mf_rdna3_get_device_ops()->alloc_raw(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->group_bytes,&w->scales_host,&w->scales_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->offset_bytes,&w->offsets_host,&w->offsets_va)) {
        mf_compute_release_affine(w); return false;
    }
    if (!mf_run_affine_pack(MF_APACK_I6_BLOCK256,src,stride,k,n,true,NULL,decode,w)) {
        mf_compute_release_affine(w); return false;
    }
    return true;
}

static bool affine_gpu_pack_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("MF_METAFLUX_GPU_PACK");
        cached = (!env || strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached != 0;
}

bool mf_compute_pack_affine_u4_gpu(uint64_t src_va, size_t stride, uint32_t k, uint32_t n,
                                   mf_compute_affine_weight *w) {
    if (!affine_gpu_pack_enabled() || !src_va || !w || !k || k % 256U || !n || n % 4U || n > 262144U) {
        return false;
    }
    if (stride < (size_t)(k / 256U) * 144U) return false;
    const uint64_t gen = mf_rdna3_get_device_ops()->generation();
    if (!gen) return false;
    const uint64_t kernel = mf_rdna3_get_device_ops()->get_kernel_object("pack_q4k_to_affine_u4");
    if (!kernel) return false;
    memset(w, 0, sizeof(*w));
    w->generation = gen;
    w->k = k; w->n = n;
    w->packed_bytes = (size_t)(k / 8U) * n * sizeof(uint32_t);
    w->group_bytes = (size_t)(k / 32U) * n * sizeof(float);
    w->offset_bytes = w->group_bytes;
    if (mf_rdna3_get_device_ops()->alloc_raw(w->packed_bytes, &w->packed_host, &w->packed_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->group_bytes, &w->scales_host, &w->scales_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->offset_bytes, &w->offsets_host, &w->offsets_va)) {
        mf_compute_release_affine(w);
        return false;
    }
    struct {
        uint64_t packed, scales_out, offsets_out, src;
        uint32_t k, n;
        uint64_t row_stride;
    } args = {w->packed_va, w->scales_va, w->offsets_va, src_va, k, n, (uint64_t)stride};
    const uint32_t gx = ((n + 255U) / 256U) * 256U;
    const uint32_t gy = k / 32U;
    const bool graph_async = mf_queue_is_graph_async();
    const bool ok = mf_queue_enqueue_flags(kernel, &args, sizeof(args), gx, gy, 1U,
                                           256U, 1U, 1U, 0U, 0U);
    const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) {
        mf_compute_release_affine(w);
        return false;
    }
    return true;
}

bool mf_compute_pack_affine_i6_block256_gpu(uint64_t src_va, size_t stride, uint32_t k, uint32_t n,
                                            mf_compute_affine_weight *w) {
    if (!affine_gpu_pack_enabled() || !src_va || !w || !k || k % 256U || !n || n % 4U || n > 262144U) {
        return false;
    }
    if (stride < (size_t)(k / 256U) * 210U) return false;
    const uint64_t gen = mf_rdna3_get_device_ops()->generation();
    if (!gen) return false;
    const uint64_t kernel = mf_rdna3_get_device_ops()->get_kernel_object("pack_q6k_to_affine_i6b");
    if (!kernel) return false;
    memset(w, 0, sizeof(*w));
    w->generation = gen;
    w->k = k; w->n = n;
    w->packed_bytes = (size_t)(k / 16U) * 3U * n * sizeof(uint32_t);
    w->group_bytes = (size_t)(k / 16U) * n;
    w->offset_bytes = (size_t)(k / 256U) * n * sizeof(uint16_t);
    if (mf_rdna3_get_device_ops()->alloc_raw(w->packed_bytes, &w->packed_host, &w->packed_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->group_bytes, &w->scales_host, &w->scales_va) ||
        mf_rdna3_get_device_ops()->alloc_raw(w->offset_bytes, &w->offsets_host, &w->offsets_va)) {
        mf_compute_release_affine(w);
        return false;
    }
    struct {
        uint64_t packed, sub_s_out, super_d_out, src;
        uint32_t k, n;
        uint64_t row_stride;
    } args = {w->packed_va, w->scales_va, w->offsets_va, src_va, k, n, (uint64_t)stride};
    const uint32_t gx = ((n + 255U) / 256U) * 256U;
    const uint32_t gy = k / 16U;
    const bool graph_async = mf_queue_is_graph_async();
    const bool ok = mf_queue_enqueue_flags(kernel, &args, sizeof(args), gx, gy, 1U,
                                           256U, 1U, 1U, 0U, 0U);
    const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) {
        mf_compute_release_affine(w);
        return false;
    }
    return true;
}

/* Scratch belongs to execution. No live view survives its generation. */
static _Thread_local uint64_t generation,partial_va,output_va;
static _Thread_local void *partial_host,*output_host;
static _Thread_local size_t partial_capacity,output_capacity;
static bool reserve(void **host,uint64_t *va,size_t *capacity,size_t bytes) {
    if (*host && *capacity>=bytes) return true;
    if (*host) { if (!mf_queue_flush()) return false; mf_rdna3_get_device_ops()->free(*host,*capacity); *host=NULL; *capacity=0; }
    if (mf_rdna3_get_device_ops()->alloc(bytes,host,va)) return false;
    *capacity=bytes;return true;
}
mf_backend_status_v1 mf_compute_affine_gemm(mf_compute_context *ctx,const mf_gemm_descriptor_t *d) {
    if (!ctx || !d || !d->m || !d->n || !d->k ||
        !d->a.device_address || !d->b.device_address || !d->d.device_address ||
        !d->quant_scale_address) return MF_BACKEND_INVALID_ARGUMENT;
    const bool is_i8 = d->quant_flags==MF_GEMM_QUANT_I8_AFFINE_GROUP16 && d->quant_group_size==16;
    const bool is_u4 = d->quant_flags==MF_GEMM_QUANT_U4_AFFINE_GROUP32 && d->quant_group_size==32;
    const bool is_i6 = d->quant_flags==MF_GEMM_QUANT_I6_AFFINE_GROUP16 && d->quant_group_size==16 && !d->quant_zero_address;
    const bool is_i6b = d->quant_flags==MF_GEMM_QUANT_I6_BLOCK256_GROUP16 && d->quant_group_size==16 && d->quant_zero_address!=0;
    if (d->schema_version!=1 || d->algorithm_hint!=MF_GEMM_ALGO_DEFAULT ||
        !(is_i8 || is_u4 || is_i6 || is_i6b) ||
        d->alpha!=1 || d->beta!=0 || d->trans_a || d->trans_b || d->epilogue_op_id ||
        d->epilogue_aux_address || d->c.device_address || d->reserved ||
        d->m>4096 || d->n>262144 || d->k>65536 || d->k%256 || d->n%4 ||
        d->a.dtype!=MF_OPERATOR_DTYPE_F32 || d->b.dtype!=MF_OPERATOR_DTYPE_I8 ||
        d->d.dtype!=MF_OPERATOR_DTYPE_F32) return MF_BACKEND_UNSUPPORTED;
    const mf_tensor_view_t *views[]={&d->a,&d->b,&d->d};
    for (unsigned i=0;i<3;++i) {
        if (views[i]->rank!=2 || views[i]->layout!=MF_OPERATOR_LAYOUT_ROW_MAJOR) return MF_BACKEND_UNSUPPORTED;
        for (unsigned j=0;j<4;++j) if (views[i]->strides[j]) return MF_BACKEND_UNSUPPORTED;
    }
    if (d->a.shape[0]!=d->m || d->a.shape[1]!=d->k || d->b.shape[0]!=d->k ||
        d->b.shape[1]!=d->n || d->d.shape[0]!=d->m || d->d.shape[1]!=d->n)
        return MF_BACKEND_INVALID_ARGUMENT;
    const uint32_t m=(uint32_t)d->m,n=(uint32_t)d->n,k=(uint32_t)d->k;
    const size_t weight_bytes = is_u4 ? (size_t)(k/8)*n*4U : ((is_i6 || is_i6b) ? (size_t)(k/16)*3U*n*4U : (size_t)k*n);
    const size_t group_bytes = is_i6b ? (size_t)(k/16)*n : (size_t)(k/(is_u4 ? 32U : 16U))*n*4U;
    const size_t zero_bytes = is_i6b ? (size_t)(k/256)*n*sizeof(uint16_t) : group_bytes;
    void *destination=NULL,*checked=NULL;
    if (mf_rdna3_get_device_ops()->resolve_host(ctx->generation,d->d.device_address,(size_t)m*n*4,&destination) ||
        mf_rdna3_get_device_ops()->resolve_host(ctx->generation,d->a.device_address,(size_t)m*k*4,&checked) ||
        mf_rdna3_get_device_ops()->resolve_host(ctx->generation,d->b.device_address,weight_bytes,&checked) ||
        mf_rdna3_get_device_ops()->resolve_host(ctx->generation,d->quant_scale_address,group_bytes,&checked) ||
        (d->quant_zero_address && mf_rdna3_get_device_ops()->resolve_host(ctx->generation,d->quant_zero_address,zero_bytes,&checked)))
        return MF_BACKEND_INVALID_ARGUMENT;
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async && !mf_queue_flush()) return MF_BACKEND_INTERNAL_ERROR;
    if (generation!=ctx->generation) {
        generation=ctx->generation; partial_host=output_host=NULL;
        partial_capacity=output_capacity=0; partial_va=output_va=0;
    }
    uint32_t row_groups = 1U;
    uint32_t col_step = 4U;
    bool affine_wmma = false;
    const char *name = NULL;
    static int affine_wmma_cached = -1;
    if (affine_wmma_cached < 0) {
        const char *aw_env = getenv("MF_METAFLUX_AFFINE_WMMA");
        affine_wmma_cached = (!aw_env || strcmp(aw_env, "0") != 0) ? 1 : 0;
    }
    if (is_u4) {
        static const char *const u4_kernels[8] = {
            "gemm_affine_u4_f32_m1", "gemm_affine_u4_f32_m2",
            "gemm_affine_u4_f32_m3", "gemm_affine_u4_f32_m4",
            "gemm_affine_u4_f32_m5", "gemm_affine_u4_f32_m6",
            "gemm_affine_u4_f32_m7", "gemm_affine_u4_f32_m8"
        };
        if (m <= 8U) { row_groups = 1U; name = u4_kernels[m - 1U]; }
        else if (affine_wmma_cached != 0 && (n % 128U) == 0U) {
            if (m > 32U) {
                row_groups = (m + 63U) / 64U;
                affine_wmma = true;
                name = "gemm_affine_u4_wmma64";
            } else if (m > 16U) {
                row_groups = (m + 31U) / 32U;
                affine_wmma = true;
                name = "gemm_affine_u4_wmma32";
            } else {
                row_groups = (m + 15U) / 16U;
                affine_wmma = true;
                name = "gemm_affine_u4_wmma16";
            }
        } else { row_groups = (m + 15U) / 16U; name = "gemm_affine_u4_f32_m16"; }
    } else if (is_i6b) {
        static const char *const i6b_kernels[8] = {
            "gemm_affine_i6b_f32_m1", "gemm_affine_i6b_f32_m2",
            "gemm_affine_i6b_f32_m3", "gemm_affine_i6b_f32_m4",
            "gemm_affine_i6b_f32_m5", "gemm_affine_i6b_f32_m6",
            "gemm_affine_i6b_f32_m7", "gemm_affine_i6b_f32_m8"
        };
        if (m <= 8U) { row_groups = 1U; name = i6b_kernels[m - 1U]; }
        else if (affine_wmma_cached != 0 && (n % 128U) == 0U) {
            if (m > 32U) {
                row_groups = (m + 63U) / 64U;
                affine_wmma = true;
                name = "gemm_affine_i6b_wmma64";
            } else if (m > 16U) {
                row_groups = (m + 31U) / 32U;
                affine_wmma = true;
                name = "gemm_affine_i6b_wmma32";
            } else {
                row_groups = (m + 15U) / 16U;
                affine_wmma = true;
                name = "gemm_affine_i6b_wmma16";
            }
        } else { row_groups = (m + 15U) / 16U; name = "gemm_affine_i6b_f32_m16"; }
    } else if (is_i6) {
        static const char *const i6_kernels[8] = {
            "gemm_affine_i6_f32_m1", "gemm_affine_i6_f32_m2",
            "gemm_affine_i6_f32_m3", "gemm_affine_i6_f32_m4",
            "gemm_affine_i6_f32_m5", "gemm_affine_i6_f32_m6",
            "gemm_affine_i6_f32_m7", "gemm_affine_i6_f32_m8"
        };
        if (m <= 8U) { row_groups = 1U; name = i6_kernels[m - 1U]; }
        else { row_groups = (m + 15U) / 16U; name = "gemm_affine_i6_f32_m16"; }
    } else {
        /* The measured output projection uses scale-only weights and full eight-row tiles. */
        const bool rows8 = (m == 8 || m == 16) && n == 152064 && k == 3584 && !d->quant_zero_address;
        /* Within each K partition, one row group can share decoded weights across
         * every live row. The reducer still consumes [row][split][column]. */
        const bool tail = m >= 5 && m <= 8 &&
            (n < 8192U || n < 32768U || (m < 8 && !d->quant_zero_address));
        row_groups = tail ? 1 : (rows8 ? m / 8 : (m + 3) / 4);
        name = m == 1 ? "gemm_affine_i8_f32" : "gemm_affine_i8_f32_m4";
        if (tail) {
            static const char *const kernels[] = {
                "gemm_affine_i8_f32_m5", "gemm_affine_i8_f32_m6",
                "gemm_affine_i8_f32_m7", "gemm_affine_i8_f32_m8"
            };
            name = kernels[m - 5];
        } else if (rows8) name = "gemm_affine_i8_f32_m8";
    }
    const uint32_t col_groups = affine_wmma ? (n / 128U) : ((n / col_step + 255U) / 256U);
    const uint32_t cu = mf_rdna3_get_device_ops()->cu_count();
    uint32_t split = n < 8192U ? 8U : (n < 32768U ? 4U : 1U);
    if (m >= 8U && col_groups * row_groups >= cu * 4U) {
        split = 1U;
    } else if (m >= 8U && col_groups * row_groups >= cu * 2U && split > 2U) {
        split = 2U;
    }
    if (affine_wmma && (k / 32U) < split) {
        split = 1U;
    }
    static int direct_cached = -1;
    if (direct_cached < 0) {
        const char *direct_env = getenv("MF_METAFLUX_DIRECT_OUT");
        direct_cached = (!direct_env || strcmp(direct_env, "0") != 0) ? 1 : 0;
    }
    const bool direct_out = (direct_cached != 0) &&
                            d->d.device_address != d->a.device_address;
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    static _Thread_local uint64_t kcache_gen;
    static _Thread_local struct { const char *name; uint64_t obj; uint32_t lds; } kcache[32];
    static _Thread_local uint32_t kcache_count;
    static _Thread_local uint64_t reduce_cached;
    if (kcache_gen != ctx->generation) {
        kcache_gen = ctx->generation;
        kcache_count = 0;
        reduce_cached = 0;
    }
    uint64_t kernel = 0;
    uint32_t kernel_lds = 0;
    for (uint32_t ci = 0; ci < kcache_count; ++ci) {
        if (kcache[ci].name == name) {
            kernel = kcache[ci].obj;
            kernel_lds = kcache[ci].lds;
            break;
        }
    }
    if (!kernel) {
        kernel = mf_rdna3_get_device_ops()->get_kernel_object(name);
        if (kernel) {
            kernel_lds = mf_rdna3_get_device_ops()->get_kernel_group_segment_size(name);
            if (kcache_count < 32U) {
                kcache[kcache_count].name = name;
                kcache[kcache_count].obj = kernel;
                kcache[kcache_count].lds = kernel_lds;
                ++kcache_count;
            }
        }
    }
    if (!reduce_cached) reduce_cached = mf_rdna3_get_device_ops()->get_kernel_object("affine_reduce_f4");
    const uint64_t reduce = reduce_cached;
    if (!kernel || !reduce ||
        (!direct_out && !reserve(&output_host,&output_va,&output_capacity,(size_t)m*n*4)) ||
        (split>1 && !reserve(&partial_host,&partial_va,&partial_capacity,(size_t)m*split*n*4)))
        return MF_BACKEND_INTERNAL_ERROR;
    const uint64_t out_dst_va = direct_out ? d->d.device_address : output_va;
    const uint32_t tail_flags = (graph_async && direct_out) ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
    struct { uint64_t out,a,q,s,o; uint32_t m,n,k,split; } args={
        split>1?partial_va:out_dst_va,d->a.device_address,d->b.device_address,
        d->quant_scale_address,d->quant_zero_address,m,n,k,split};
    bool ok=mf_queue_enqueue_flags(kernel,&args,sizeof(args),col_groups*256U,
        row_groups,split,256,1,1,kernel_lds,
        split>1 ? inter_flags : tail_flags);
    if (ok && split>1) {
        struct { uint64_t out,partials; uint32_t m,n,split,pad; } r={out_dst_va,partial_va,m,n,split,0};
        const uint32_t n4 = n >> 2;
        ok=mf_queue_enqueue_flags(reduce,&r,sizeof(r),((n4+255U)/256U)*256U,m,1,256,1,1,0,tail_flags);
    }
    const bool drained=(!ok || !direct_out || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) return MF_BACKEND_INTERNAL_ERROR;
    if (!direct_out) {
        const uint64_t started=mf_repo_measurement_start();
        memcpy(destination,output_host,(size_t)m*n*4);
        mf_repo_measurement_transfer(started);
    }
    return MF_BACKEND_SUCCESS;
}

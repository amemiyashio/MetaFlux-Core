/* RDNA3 W4/W8 matmul, fused Gate+Up+SwiGLU, and fused MatMul+Residual+RMSNorm dispatchers. */
#include "matmul_internal.h"
#include "metaflux/compute/hw_cost_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool mf_compute_matmul(const mf_compute_matmul_request *request, mf_compute_matmul_result *result) {
    return mf_compute_matmul_fused(request, result, 0, 0);
}

bool mf_compute_matmul_prepared(const mf_compute_matmul_request *request, mf_compute_matmul_result *result,
                                uint64_t version) {
    return mf_compute_matmul_fused(request, result, version, 0);
}

bool mf_compute_matmul_fused(const mf_compute_matmul_request *request, mf_compute_matmul_result *result,
                             uint64_t version, uint64_t bias_va) {
    if (!request || !result || !request->weight || !request->m || !request->activation_va ||
        !request->output_va || !request->output_cpu) return false;
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    const mf_compute_weight *weight = request->weight;
    const uint64_t generation = dev->generation();
    if (!generation || weight->generation != generation) return false;
    const uint32_t k = weight->k, n = weight->n, m = request->m;
    if (!k || k % 256U || !n || n % MF_W_ROW_TILE || n > 262144U ||
        m > UINT32_MAX - MF_W_ROW_TILE || m > (UINT32_MAX - 1023U) / k ||
        !weight->packed_va || !weight->scales_va ||
        request->output_row_stride != (size_t)n * sizeof(float)) return false;
    memset(result, 0, sizeof(*result));
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async && !mf_queue_flush()) return false;
    mf_matmul_bind_scratch_generation(generation);
    mf_matmul_tls_state *tls = mf_matmul_tls();

    static int wmma16_env_cached = -1;
    if (wmma16_env_cached < 0) {
        const char *w16 = getenv("MF_METAFLUX_W4_WMMA16");
        wmma16_env_cached = !w16 ? 2 : (strcmp(w16, "0") == 0 ? 0 : (strcmp(w16, "m9") == 0 ? 1 : 2));
    }
    const bool batch_invariant = (mf_hw_batch_invariant_env() != 0U);
    const bool wmma64_narrow = weight->w4 && wmma16_env_cached != 0 && k >= 1024U && (
        (m > 32U && m <= 64U && n <= 4096U) ||
        (m > 64U && m <= 128U && (n <= 1024U || (n >= 2048U && n <= 4096U && k >= 8192U))));
    const bool wmma16 = (batch_invariant && weight->w4 && wmma16_env_cached != 0) ||
                        wmma64_narrow ||
                        (weight->w4 && ((wmma16_env_cached == 1 && m >= 9U && m <= 32U) ||
                                        (wmma16_env_cached == 2 && m >= 8U && m <= 32U)));
    const bool shared_rows = weight->w4 && m > 1U && m < 32U && !wmma16;
    const bool gate_up = n == 18944U && k == 3584U;
    const bool down = n == 3584U && k == 18944U;
    const bool small_ffn = (n == 8960U && k == 1536U) || (n == 1536U && k == 8960U);
    const bool attention_projection = (k == 3584U && (n == k || n == 512U)) ||
                                      (k == 1536U && (n == k || n == 256U));
    const bool wide_shape = (m >= 5U && m <= 7U) || ((m == 8U || m == 16U) &&
                             (gate_up || down || small_ffn || attention_projection));
    static int wide_env_cached = -1;
    if (wide_env_cached < 0) {
        const char *wm = getenv("MF_METAFLUX_W4_ROWS8");
        wide_env_cached = !wm ? 0 : (strcmp(wm, "1") == 0 ? 1 : (strcmp(wm, "m16") == 0 ? 2 : 0));
    }
    const bool wide_rows = shared_rows && wide_shape &&
        (wide_env_cached == 1 || (m == 16U && wide_env_cached == 2));
    const uint32_t m1_split = mf_matmul_choose_split_k(n, k);
    const bool lds_cast_fits = (k + m1_split - 1U) / m1_split <= 2368U;
    static int fused_env_cached = -1;
    if (fused_env_cached < 0) {
        const char *fm = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        fused_env_cached = !fm ? 0 : (strcmp(fm, "1") == 0 ? 1 : (strcmp(fm, "gate-up") == 0 ? 2 : (strcmp(fm, "down") == 0 ? 3 : 0)));
    }
    const bool fused_cast = weight->w4 && m == 1U && lds_cast_fits &&
        (fused_env_cached == 1 || (gate_up && fused_env_cached == 2) || (down && fused_env_cached == 3));
    const bool batched = m >= MF_W_WMMA_MIN_M && !shared_rows && !wmma16;
    const bool has_bias = bias_va != 0U;
    const struct mf_projection_plan *plan = mf_matmul_prepare_projection(
        generation, m, n, k, weight->w4, shared_rows, batched, wmma16, wide_rows,
        fused_cast, has_bias, graph_async);
    if (!plan) return false;
    const uint32_t tiled_m = plan->tiled_m, split_k = plan->split;
    const uint32_t zero_rows = plan->tail_safe ? m :
        (batched && tiled_m == 64U && m < MF_W_ROW_TILE ? MF_W_ROW_TILE : tiled_m);
    const size_t activation_bytes = (size_t)zero_rows * k * sizeof(uint16_t);
    const bool same_input = version && version == tls->saved_version &&
                            generation == tls->saved_generation &&
                            request->activation_va == tls->saved_source && m == tls->saved_m && k == tls->saved_k;
    const bool reuse = tls->saved_cast_valid && tls->a_capacity >= activation_bytes && same_input;
    if (!same_input || !graph_async) {
        tls->saved_out_count = 0;
        tls->partials_slot = 0;
    }
    tls->saved_version = 0;
    tls->saved_cast_valid = false;
    static int direct_cached = -1;
    if (direct_cached < 0) {
        const char *direct_env = getenv("MF_METAFLUX_DIRECT_OUT");
        direct_cached = (!direct_env || strcmp(direct_env, "0") != 0) ? 1 : 0;
    }
    static int route_trace_cached = -1;
    if (route_trace_cached < 0) {
        route_trace_cached = getenv("MF_REPO_ROUTE_TRACE") != NULL ? 1 : 0;
    }
    static int no_barrier_cached = -1;
    if (no_barrier_cached < 0) {
        const char *nb_env = getenv("MF_METAFLUX_SIBLING_CONCUR");
        no_barrier_cached = (!nb_env || strcmp(nb_env, "0") != 0) ? 1 : 0;
    }
    const bool direct_out = (direct_cached != 0) && request->output_va != request->activation_va &&
                            (shared_rows || wmma16 || (batched && (tiled_m == m || plan->tail_safe)));
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const bool need_post_bias = has_bias && !(weight->w4 && (batched || wmma16)) && (split_k == 1U);
    const size_t out_bytes = (size_t)m * n * sizeof(float);
    const size_t partials_bytes = ((size_t)split_k * n * m * sizeof(float) + 255ULL) & ~255ULL;
    const size_t partials_alloc = (split_k > 1U && partials_bytes <= (8ULL * 1024ULL * 1024ULL))
        ? (partials_bytes * 3ULL) : partials_bytes;
    if ((!fused_cast && !mf_matmul_ensure_scratch(&tls->a_cpu, &tls->a_va, &tls->a_capacity,
                                          activation_bytes)) ||
        ((batched || shared_rows || wmma16) && !direct_out &&
         !mf_matmul_ensure_scratch(&tls->c_cpu, &tls->c_va, &tls->c_capacity, (size_t)tiled_m * n * sizeof(float))) ||
        (split_k > 1U && !mf_matmul_ensure_scratch(&tls->partials_cpu, &tls->partials_va, &tls->partials_capacity,
                                           partials_alloc))) return false;
    bool sibling_disjoint = no_barrier_cached != 0 && graph_async && same_input &&
                            tls->saved_out_count > 0U &&
                            (reuse || fused_cast) &&
                            (direct_out || !(batched || shared_rows || wmma16)) &&
                            (split_k == 1U || partials_bytes * 3ULL <= tls->partials_capacity);
    if (sibling_disjoint) {
        for (uint32_t si = 0; si < tls->saved_out_count; ++si) {
            if (!(request->output_va + out_bytes <= tls->saved_out_va[si] ||
                  tls->saved_out_va[si] + tls->saved_out_bytes[si] <= request->output_va)) {
                sibling_disjoint = false;
                break;
            }
        }
    }
    const uint32_t sibling_flag = sibling_disjoint ? MF_BACKEND_LAUNCH_NO_BARRIER : 0U;
    if (sibling_disjoint && split_k > 1U) {
        tls->partials_slot = (tls->partials_slot + 1U) % 3U;
    } else {
        tls->partials_slot = 0U;
    }
    const uint64_t active_partials_va = tls->partials_va + (uint64_t)tls->partials_slot * (uint64_t)partials_bytes;
    if (zero_rows > m) {
        if (!mf_queue_flush()) return false;
        memset((uint16_t *)tls->a_cpu + (size_t)m * k, 0, (size_t)(zero_rows - m) * k * sizeof(uint16_t));
    }
    const uint32_t tail_flags = (graph_async && (direct_out || !(batched || shared_rows || wmma16)))
        ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
    const uint32_t matmul_tail_flags = need_post_bias ? inter_flags : tail_flags;
    const double started = mf_now();
    struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; };
    struct mf_cast_args cast_args = {tls->a_va, request->activation_va, m * k, 0};
    const uint32_t cast_groups = (m * k + 1023U) / 1024U;
    bool ok = fused_cast || reuse || mf_queue_enqueue_flags(plan->cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                            1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
    const uint64_t out_dst_va = direct_out ? request->output_va : tls->c_va;
    if (ok && wmma16) {
        struct {
            uint64_t c, a, b, scales, bias;
            uint32_t m, n, k, group, split, pad;
        } args = {split_k > 1U ? active_partials_va : out_dst_va, tls->a_va,
                  weight->packed_va, weight->scales_va, split_k == 1U ? bias_va : 0ULL,
                  m, n, k, MF_W_GROUP_SIZE, split_k, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    plan->wg_threads, 1U, 1U, plan->kernel_lds,
                                    (split_k > 1U ? inter_flags : matmul_tail_flags) | sibling_flag);
        if (ok && split_k > 1U) {
            if (plan->reduce_2d) {
                struct mf_reduce_f4_args r = {out_dst_va, active_partials_va, bias_va, m, n, split_k, 0};
                ok = mf_queue_enqueue_flags(plan->reduce, &r, sizeof(r), plan->reduce_x, m, 1U,
                                            MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds, tail_flags);
            } else {
                struct mf_reduce_args reduction = {out_dst_va, active_partials_va, bias_va, m * n, n, split_k, has_bias ? 1U : 0U};
                ok = mf_queue_enqueue_flags(plan->reduce, &reduction, sizeof(reduction), plan->reduce_x, 1U, 1U,
                                            MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds, tail_flags);
            }
        }
    } else if (ok && batched) {
        if (plan->tail_safe || (has_bias && weight->w4)) {
            struct mf_wmma_bias_args args = {out_dst_va,
                tls->a_va, weight->packed_va, weight->scales_va, bias_va,
                plan->tail_safe ? m : tiled_m, n, k, MF_W_GROUP_SIZE};
            ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x,
                                 plan->grid_y, plan->grid_z, MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, tail_flags | sibling_flag);
        } else {
            struct mf_wmma_args args = {out_dst_va,
                tls->a_va, weight->packed_va, weight->scales_va, tiled_m, n, k, MF_W_GROUP_SIZE};
            ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x,
                                 plan->grid_y, plan->grid_z, MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, matmul_tail_flags | sibling_flag);
        }
    } else if (ok && shared_rows) {
        struct {
            uint64_t out, a, b, scales;
            uint32_t n, k, split, group, m, pad;
        } args = {split_k > 1U ? active_partials_va : out_dst_va, tls->a_va,
            weight->packed_va, weight->scales_va, n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
            MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, (split_k > 1U ? inter_flags : matmul_tail_flags) | sibling_flag);
        if (ok && wide_rows && route_trace_cached)
            fprintf(stderr, "MF_ROWS8_DISPATCH m=%u n=%u k=%u\n", m, n, k);
        if (ok && split_k > 1U) {
            if (plan->reduce_2d) {
                struct mf_reduce_f4_args r = {out_dst_va, active_partials_va, bias_va, m, n, split_k, 0};
                ok = mf_queue_enqueue_flags(plan->reduce, &r, sizeof(r), plan->reduce_x, m, 1U,
                    MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds, tail_flags);
            } else {
                struct mf_reduce_args reduction = {out_dst_va, active_partials_va, bias_va, m * n, n, split_k, has_bias ? 1U : 0U};
                ok = mf_queue_enqueue_flags(plan->reduce, &reduction, sizeof(reduction), plan->reduce_x, 1U, 1U,
                    MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds, tail_flags);
            }
        }
    } else if (ok) {
        for (uint32_t r = 0; r < m && ok; ++r) {
            const uint64_t row_out = request->output_va + (uint64_t)r * n * sizeof(float);
            const uint64_t row_partials = split_k > 1U
                ? active_partials_va + (uint64_t)r * split_k * n * sizeof(float) : row_out;
            const uint64_t activation = fused_cast ? request->activation_va :
                tls->a_va + (uint64_t)r * k * sizeof(uint16_t);
            const bool is_last_row = (r + 1U == m);
            struct mf_gemv_args args = {row_partials, activation,
                weight->packed_va, weight->scales_va, n, k, split_k, MF_W_GROUP_SIZE};
            ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                 MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds,
                                 ((split_k > 1U || !is_last_row) ? inter_flags : matmul_tail_flags) |
                                 (r == 0U ? sibling_flag : 0U));
            if (ok && fused_cast && route_trace_cached)
                fprintf(stderr, "MF_M1_FUSED_CAST n=%u k=%u\n", n, k);
            if (ok && split_k > 1U) {
                if (plan->reduce_2d) {
                    struct mf_reduce_f4_args red = {row_out, row_partials, bias_va, 1U, n, split_k, 0};
                    ok = mf_queue_enqueue_flags(plan->reduce, &red, sizeof(red), plan->reduce_x, 1U, 1U,
                                         MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds,
                                         is_last_row ? tail_flags : inter_flags);
                } else {
                    struct mf_reduce_args reduction = {row_out, row_partials, bias_va, n, n, split_k, has_bias ? 1U : 0U};
                    ok = mf_queue_enqueue_flags(plan->reduce, &reduction, sizeof(reduction), plan->reduce_x, 1U, 1U,
                                         MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds,
                                         is_last_row ? tail_flags : inter_flags);
                }
            }
        }
    }
    if (ok && need_post_bias) {
        const uint64_t v4 = dev->get_kernel_object("binary_row_f32_v4");
        if (v4 && (n & 3U) == 0U && ((out_dst_va | bias_va) & 15ULL) == 0ULL) {
            const uint32_t bn4 = n >> 2;
            struct { uint64_t c, a, b; uint32_t bn4, rows, multiply, pad; } bargs = {
                out_dst_va, out_dst_va, bias_va, bn4, m, 0U, 0U};
            ok = mf_queue_enqueue_flags(v4, &bargs, sizeof(bargs), ((bn4 + 255U) / 256U) * 256U, m, 1U,
                                        256U, 1U, 1U, 0U, tail_flags);
        } else {
            const uint64_t br = dev->get_kernel_object("binary_row_f32");
            struct { uint64_t c, a, b; uint32_t total, bn, multiply, pad; } bargs = {
                out_dst_va, out_dst_va, bias_va, m * n, n, 0U, 0U};
            ok = br && mf_queue_enqueue_flags(br, &bargs, sizeof(bargs), ((m * n + 255U) / 256U) * 256U, 1U, 1U,
                                              256U, 1U, 1U, 0U, tail_flags);
        }
    }
    const bool need_host_copy = (batched || shared_rows || wmma16) && !direct_out;
    const bool drained = (!ok || need_host_copy || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) return false;
    if (need_host_copy) {
        const uint64_t copy_started = mf_repo_measurement_start();
        memcpy(request->output_cpu, tls->c_cpu, (size_t)m * n * sizeof(float));
        mf_repo_measurement_transfer(copy_started);
    }
    if (version) {
        tls->saved_version = version; tls->saved_generation = generation; tls->saved_source = request->activation_va;
        tls->saved_m = m; tls->saved_k = k; tls->saved_cast_valid = !fused_cast;
        if (graph_async && tls->saved_out_count < 4U) {
            tls->saved_out_va[tls->saved_out_count] = request->output_va;
            tls->saved_out_bytes[tls->saved_out_count] = out_bytes;
            ++tls->saved_out_count;
        }
    }
    result->batched = batched || wmma16;
    result->gpu_seconds = mf_now() - started;
    return true;
}

bool mf_compute_ffn_swiglu(const mf_compute_ffn_swiglu_request *request, mf_compute_matmul_result *result) {
    if (!request || !result || !request->gate_weight || !request->up_weight ||
        !request->m || !request->activation_va || !request->output_va) return false;
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async) return false;
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    const mf_compute_weight *wg = request->gate_weight;
    const mf_compute_weight *wu = request->up_weight;
    const uint64_t generation = dev->generation();
    if (!generation || wg->generation != generation || wu->generation != generation ||
        !wg->w4 || !wu->w4 || wg->k != wu->k || wg->n != wu->n) return false;
    const uint32_t m = request->m, n = wg->n, k = wg->k;
    if (!k || k % 256U || !n || n % MF_W_ROW_TILE || n > 262144U ||
        m > UINT32_MAX - MF_W_ROW_TILE || m > (UINT32_MAX - 1023U) / k ||
        !wg->packed_va || !wg->scales_va || !wu->packed_va || !wu->scales_va) return false;
    memset(result, 0, sizeof(*result));
    mf_matmul_bind_scratch_generation(generation);
    mf_matmul_tls_state *tls = mf_matmul_tls();

    static _Thread_local uint64_t ffn_kgen;
    static _Thread_local uint64_t k_ffn_128x64, k_ffn_64, k_ffn_32, k_ffn_16, k_red_f16, k_red_f32, k_cast;
    static _Thread_local uint32_t lds_ffn_128x64, lds_ffn_64, lds_ffn_32, lds_ffn_16;
    if (ffn_kgen != generation) {
        ffn_kgen = generation;
        k_ffn_128x64 = dev->get_kernel_object("gemm_wmma_w4a16_128x64_gate_up_swiglu_f16");
        lds_ffn_128x64 = k_ffn_128x64 ? dev->get_kernel_group_segment_size("gemm_wmma_w4a16_128x64_gate_up_swiglu_f16") : 0U;
        k_ffn_64 = dev->get_kernel_object("gemm_wmma_w4a16_64x128_gate_up_swiglu_f16");
        lds_ffn_64 = k_ffn_64 ? dev->get_kernel_group_segment_size("gemm_wmma_w4a16_64x128_gate_up_swiglu_f16") : 0U;
        k_ffn_32 = dev->get_kernel_object("gemm_wmma_w4a16_32x128_gate_up_swiglu_f16");
        lds_ffn_32 = k_ffn_32 ? dev->get_kernel_group_segment_size("gemm_wmma_w4a16_32x128_gate_up_swiglu_f16") : 0U;
        k_ffn_16 = dev->get_kernel_object("gemm_wmma_w4a16_16x128_gate_up_swiglu_f16");
        lds_ffn_16 = k_ffn_16 ? dev->get_kernel_group_segment_size("gemm_wmma_w4a16_16x128_gate_up_swiglu_f16") : 0U;
        k_red_f16 = dev->get_kernel_object("split_k_reduce_swiglu_f16");
        k_red_f32 = dev->get_kernel_object("split_k_reduce_swiglu_f32");
        k_cast = dev->get_kernel_object("cast_f32_to_f16");
    }

    const bool out_f16 = request->output_f16 != 0U;
    const size_t activation_bytes = (size_t)m * (size_t)k * sizeof(uint16_t);
    const size_t out_f16_bytes = (size_t)m * (size_t)n * sizeof(uint16_t);
    const bool same_input = request->input_version && request->input_version == tls->saved_version &&
                            generation == tls->saved_generation &&
                            request->activation_va == tls->saved_source && m == tls->saved_m && k == tls->saved_k;
    const bool reuse = tls->saved_cast_valid && tls->a_capacity >= activation_bytes && same_input;
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const double started = mf_now();

    static int ffn_wmma16_m8 = -1;
    if (ffn_wmma16_m8 < 0) {
        const char *e16 = getenv("MF_METAFLUX_FFN_WMMA16_M8");
        ffn_wmma16_m8 = (!e16 || strcmp(e16, "0") != 0) ? 1 : 0;
    }
    static int ffn_wmma64_max_m = -1;
    if (ffn_wmma64_max_m < 0) {
        const char *em = getenv("MF_METAFLUX_FFN_WMMA64_MAX_M");
        ffn_wmma64_max_m = em ? atoi(em) : 512;
    }
    const bool batch_invariant = (mf_hw_batch_invariant_env() != 0U);
    const bool use_wmma128x64 = !batch_invariant && out_f16 && m > 64U && m <= (uint32_t)ffn_wmma64_max_m &&
                                (n % 64U) == 0U && k_ffn_128x64 != 0ULL;
    const bool use_wmma64 = !batch_invariant && out_f16 && !use_wmma128x64 &&
                            m > 32U && m <= (uint32_t)ffn_wmma64_max_m && k_ffn_64 != 0ULL;
    const bool use_wmma32 = !batch_invariant && out_f16 && !use_wmma128x64 && !use_wmma64 &&
                            m > 16U && m <= 32U && (n / 128U) >= 48U && k_ffn_32 != 0ULL;
    const bool use_wmma16 = out_f16 && !use_wmma128x64 && !use_wmma64 && !use_wmma32 &&
                            k_ffn_16 != 0ULL &&
                            (batch_invariant || (m >= (ffn_wmma16_m8 != 0 ? 8U : 9U) && m <= 32U &&
                                                 (n / 128U) >= 48U));
    if (use_wmma128x64 || use_wmma64 || use_wmma32 || use_wmma16) {
        if ((!reuse && (!k_cast || !mf_matmul_ensure_scratch(&tls->a_cpu, &tls->a_va, &tls->a_capacity, activation_bytes))) ||
            !mf_matmul_ensure_scratch(&tls->a_alt_cpu, &tls->a_alt_va, &tls->a_alt_capacity, out_f16_bytes)) {
            return false;
        }
        bool ok = true;
        if (!reuse) {
            struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; } cast_args = {tls->a_va, request->activation_va, m * k, 0};
            const uint32_t cast_groups = (m * k + 1023U) / 1024U;
            ok = mf_queue_enqueue_flags(k_cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                        1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
        }
        if (ok) {
            struct {
                uint64_t c_f16, a, b_gate, s_gate, b_up, s_up;
                uint32_t m, n, k, group;
            } fargs = {tls->a_alt_va, tls->a_va, wg->packed_va, wg->scales_va, wu->packed_va, wu->scales_va,
                       m, n, k, MF_W_GROUP_SIZE};
            const uint32_t tile_n = use_wmma128x64 ? 64U : 128U;
            const uint32_t tile_m = use_wmma128x64 ? 128U : (use_wmma64 ? 64U : (use_wmma32 ? 32U : 16U));
            const uint64_t fk = use_wmma128x64 ? k_ffn_128x64
                              : (use_wmma64 ? k_ffn_64 : (use_wmma32 ? k_ffn_32 : k_ffn_16));
            const uint32_t flds = use_wmma128x64 ? lds_ffn_128x64
                                : (use_wmma64 ? lds_ffn_64 : (use_wmma32 ? lds_ffn_32 : lds_ffn_16));
            const uint32_t gx = (n / tile_n) * 256U;
            const uint32_t gy = (m + tile_m - 1U) / tile_m;
            ok = mf_queue_enqueue_flags(fk, &fargs, sizeof(fargs),
                                        gx, gy, 1U, 256U, 1U, 1U, flds, inter_flags);
        }
        if (!ok) return false;
        void *tmp_cpu = tls->a_cpu; tls->a_cpu = tls->a_alt_cpu; tls->a_alt_cpu = tmp_cpu;
        uint64_t tmp_va = tls->a_va; tls->a_va = tls->a_alt_va; tls->a_alt_va = tmp_va;
        size_t tmp_cap = tls->a_capacity; tls->a_capacity = tls->a_alt_capacity; tls->a_alt_capacity = tmp_cap;
        tls->saved_version = request->output_version;
        tls->saved_generation = generation;
        tls->saved_source = request->output_va;
        tls->saved_m = m;
        tls->saved_k = n;
        tls->saved_cast_valid = (request->output_version != 0ULL);
        tls->saved_out_count = 0;
        tls->partials_slot = 0;
        result->batched = true;
        result->gpu_seconds = mf_now() - started;
        return true;
    }

    if (m > 8U) return false;
    const uint64_t red_kernel = out_f16 ? k_red_f16 : k_red_f32;
    if (!red_kernel) return false;
    const bool shared_rows = (m > 1U);
    const bool gate_up = (n == 18944U && k == 3584U);
    const bool small_ffn = (n == 8960U && k == 1536U);
    const bool wide_shape = (m >= 5U && m <= 7U) || (m == 8U && (gate_up || small_ffn));
    static int wide_env_cached = -1;
    if (wide_env_cached < 0) {
        const char *wm = getenv("MF_METAFLUX_W4_ROWS8");
        wide_env_cached = !wm ? 0 : (strcmp(wm, "1") == 0 ? 1 : 0);
    }
    const bool wide_rows = shared_rows && wide_shape && (wide_env_cached == 1);
    const uint32_t m1_split = mf_matmul_choose_split_k(n, k);
    const bool lds_cast_fits = (k + m1_split - 1U) / m1_split <= 2368U;
    static int fused_env_cached = -1;
    if (fused_env_cached < 0) {
        const char *fm = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        fused_env_cached = !fm ? 0 : (strcmp(fm, "1") == 0 ? 1 : (strcmp(fm, "gate-up") == 0 ? 2 : 0));
    }
    const bool fused_cast = (m == 1U) && lds_cast_fits &&
        (fused_env_cached == 1 || (gate_up && fused_env_cached == 2));
    const struct mf_projection_plan *plan = mf_matmul_prepare_projection(
        generation, m, n, k, true, shared_rows, false, false, wide_rows, fused_cast, false, graph_async);
    if (!plan || plan->split <= 1U) return false;
    const uint32_t split_k = plan->split;
    const size_t partials_bytes = ((size_t)split_k * (size_t)m * (size_t)n * sizeof(float) + 255ULL) & ~255ULL;
    if ((!fused_cast && !reuse && !mf_matmul_ensure_scratch(&tls->a_cpu, &tls->a_va, &tls->a_capacity, activation_bytes)) ||
        !mf_matmul_ensure_scratch(&tls->partials_cpu, &tls->partials_va, &tls->partials_capacity, partials_bytes * 2ULL) ||
        (out_f16 && !mf_matmul_ensure_scratch(&tls->a_alt_cpu, &tls->a_alt_va, &tls->a_alt_capacity, out_f16_bytes))) {
        return false;
    }
    const uint64_t p_gate = tls->partials_va;
    const uint64_t p_up = tls->partials_va + partials_bytes;
    bool ok = true;
    if (!fused_cast && !reuse) {
        struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; } cast_args = {tls->a_va, request->activation_va, m * k, 0};
        const uint32_t cast_groups = (m * k + 1023U) / 1024U;
        ok = mf_queue_enqueue_flags(plan->cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                    1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
    }
    if (ok && shared_rows) {
        struct { uint64_t out, a, b, scales; uint32_t n, k, split, group, m, pad; } ag = {
            p_gate, tls->a_va, wg->packed_va, wg->scales_va, n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        struct { uint64_t out, a, b, scales; uint32_t n, k, split, group, m, pad; } au = {
            p_up, tls->a_va, wu->packed_va, wu->scales_va, n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &ag, sizeof(ag), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags) &&
             mf_queue_enqueue_flags(plan->kernel, &au, sizeof(au), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds,
                                    inter_flags | MF_BACKEND_LAUNCH_NO_BARRIER);
    } else if (ok) {
        const uint64_t act = fused_cast ? request->activation_va : tls->a_va;
        struct mf_gemv_args ag = {p_gate, act, wg->packed_va, wg->scales_va, n, k, split_k, MF_W_GROUP_SIZE};
        struct mf_gemv_args au = {p_up, act, wu->packed_va, wu->scales_va, n, k, split_k, MF_W_GROUP_SIZE};
        ok = mf_queue_enqueue_flags(plan->kernel, &ag, sizeof(ag), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags) &&
             mf_queue_enqueue_flags(plan->kernel, &au, sizeof(au), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds,
                                    inter_flags | MF_BACKEND_LAUNCH_NO_BARRIER);
    }
    if (ok) {
        struct { uint64_t c, p_gate, p_up; uint32_t m, n, split_k, pad; } rargs = {
            out_f16 ? tls->a_alt_va : request->output_va, p_gate, p_up, m, n, split_k, 0U};
        const uint32_t rx = ((n / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        ok = mf_queue_enqueue_flags(red_kernel, &rargs, sizeof(rargs), rx, m, 1U,
                                    MF_W_GEMV_THREADS, 1U, 1U, 0U, inter_flags);
    }
    if (!ok) return false;
    if (out_f16) {
        void *tmp_cpu = tls->a_cpu; tls->a_cpu = tls->a_alt_cpu; tls->a_alt_cpu = tmp_cpu;
        uint64_t tmp_va = tls->a_va; tls->a_va = tls->a_alt_va; tls->a_alt_va = tmp_va;
        size_t tmp_cap = tls->a_capacity; tls->a_capacity = tls->a_alt_capacity; tls->a_alt_capacity = tmp_cap;
        tls->saved_version = request->output_version;
        tls->saved_generation = generation;
        tls->saved_source = request->output_va;
        tls->saved_m = m;
        tls->saved_k = n;
        tls->saved_cast_valid = (request->output_version != 0ULL);
    } else {
        tls->saved_version = 0;
        tls->saved_cast_valid = false;
    }
    tls->saved_out_count = 0;
    tls->partials_slot = 0;
    result->batched = false;
    result->gpu_seconds = mf_now() - started;
    return true;
}

bool mf_compute_matmul_residual_norm(const mf_compute_matmul_residual_norm_request *req,
                                     mf_compute_matmul_result *result) {
    if (!req || !result || !req->request.weight || !req->request.m ||
        !req->request.activation_va || !req->residual_in || !req->residual_out ||
        !isfinite(req->eps) || req->eps < 0.0f) return false;
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async) return false;
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    const mf_compute_weight *weight = req->request.weight;
    const uint64_t generation = dev->generation();
    if (!generation || weight->generation != generation || !weight->w4) return false;
    const uint32_t k = weight->k, n = weight->n, m = req->request.m;
    const bool out_f16 = req->output_f16 != 0U;
    if (!k || k % 256U || !n || n % MF_W_ROW_TILE || n > 4096U || (n & 3U) != 0U ||
        (m > 64U && (m > 128U || k < 8192U)) || m > (UINT32_MAX - 1023U) / k ||
        !weight->packed_va || !weight->scales_va || (!out_f16 && !req->norm_out)) return false;
    if (((req->residual_in | req->residual_out | req->gamma | (out_f16 ? 0ULL : req->norm_out)) & 15ULL) != 0ULL)
        return false;
    memset(result, 0, sizeof(*result));
    mf_matmul_bind_scratch_generation(generation);
    mf_matmul_tls_state *tls = mf_matmul_tls();

    static _Thread_local uint64_t mrn_kgen;
    static _Thread_local uint64_t k_red_rn_f16, k_red_rn_f32;
    static _Thread_local uint32_t lds_red_rn_f16, lds_red_rn_f32;
    if (mrn_kgen != generation) {
        mrn_kgen = generation;
        k_red_rn_f16 = dev->get_kernel_object("split_k_reduce_residual_rmsnorm_f16");
        lds_red_rn_f16 = k_red_rn_f16 ? dev->get_kernel_group_segment_size("split_k_reduce_residual_rmsnorm_f16") : 0U;
        k_red_rn_f32 = dev->get_kernel_object("split_k_reduce_residual_rmsnorm_f32");
        lds_red_rn_f32 = k_red_rn_f32 ? dev->get_kernel_group_segment_size("split_k_reduce_residual_rmsnorm_f32") : 0U;
    }
    const uint64_t red_kernel = out_f16 ? k_red_rn_f16 : k_red_rn_f32;
    const uint32_t red_lds = out_f16 ? lds_red_rn_f16 : lds_red_rn_f32;
    if (!red_kernel) return false;

    static int wmma16_env_cached = -1;
    if (wmma16_env_cached < 0) {
        const char *w16 = getenv("MF_METAFLUX_W4_WMMA16");
        wmma16_env_cached = !w16 ? 2 : (strcmp(w16, "0") == 0 ? 0 : (strcmp(w16, "m9") == 0 ? 1 : 2));
    }
    const bool wmma16 = (wmma16_env_cached == 1 && m >= 9U) || (wmma16_env_cached == 2 && m >= 8U);
    const bool shared_rows = m > 1U && !wmma16;
    const bool down = (n == 3584U && k == 18944U);
    const bool small_ffn = (n == 1536U && k == 8960U);
    const bool attention_projection = (k == 3584U && n == 3584U) || (k == 1536U && n == 1536U);
    const bool wide_shape = (m >= 5U && m <= 7U) || ((m == 8U || m == 16U) && (down || small_ffn || attention_projection));
    static int wide_env_cached = -1;
    if (wide_env_cached < 0) {
        const char *wm = getenv("MF_METAFLUX_W4_ROWS8");
        wide_env_cached = !wm ? 0 : (strcmp(wm, "1") == 0 ? 1 : (strcmp(wm, "m16") == 0 ? 2 : 0));
    }
    const bool wide_rows = shared_rows && wide_shape && (wide_env_cached == 1 || (m == 16U && wide_env_cached == 2));
    const uint32_t m1_split = mf_matmul_choose_split_k(n, k);
    const bool lds_cast_fits = (k + m1_split - 1U) / m1_split <= 2368U;
    static int fused_env_cached = -1;
    if (fused_env_cached < 0) {
        const char *fm = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        fused_env_cached = !fm ? 0 : (strcmp(fm, "1") == 0 ? 1 : (strcmp(fm, "down") == 0 ? 3 : 0));
    }
    const bool fused_cast = (m == 1U) && lds_cast_fits &&
        (fused_env_cached == 1 || (down && fused_env_cached == 3));
    const struct mf_projection_plan *plan = mf_matmul_prepare_projection(
        generation, m, n, k, true, shared_rows, false, wmma16, wide_rows, fused_cast, false, graph_async);
    if (!plan || plan->split <= 1U) return false;
    const uint32_t split_k = plan->split;
    const size_t activation_bytes = (size_t)m * (size_t)k * sizeof(uint16_t);
    const size_t out_f16_bytes = (size_t)m * (size_t)n * sizeof(uint16_t);
    const size_t need_a_bytes = (out_f16 && out_f16_bytes > activation_bytes) ? out_f16_bytes : activation_bytes;
    const size_t partials_bytes = ((size_t)split_k * (size_t)m * (size_t)n * sizeof(float) + 255ULL) & ~255ULL;
    const bool same_input = req->input_version && req->input_version == tls->saved_version &&
                            generation == tls->saved_generation &&
                            req->request.activation_va == tls->saved_source && m == tls->saved_m && k == tls->saved_k;
    const bool reuse = tls->saved_cast_valid && tls->a_capacity >= need_a_bytes && same_input;
    if (((!fused_cast || out_f16) && !mf_matmul_ensure_scratch(&tls->a_cpu, &tls->a_va, &tls->a_capacity, need_a_bytes)) ||
        !mf_matmul_ensure_scratch(&tls->partials_cpu, &tls->partials_va, &tls->partials_capacity, partials_bytes)) {
        return false;
    }
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const double started = mf_now();
    bool ok = true;
    if (!fused_cast && !reuse) {
        struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; } cast_args = {tls->a_va, req->request.activation_va, m * k, 0};
        const uint32_t cast_groups = (m * k + 1023U) / 1024U;
        ok = mf_queue_enqueue_flags(plan->cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                    1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
    }
    if (ok && wmma16) {
        struct {
            uint64_t c, a, b, scales, bias;
            uint32_t m, n, k, group, split, pad;
        } args = {tls->partials_va, tls->a_va, weight->packed_va, weight->scales_va, 0ULL,
                  m, n, k, MF_W_GROUP_SIZE, split_k, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags);
    } else if (ok && shared_rows) {
        struct {
            uint64_t out, a, b, scales;
            uint32_t n, k, split, group, m, pad;
        } args = {tls->partials_va, tls->a_va, weight->packed_va, weight->scales_va,
                  n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags);
    } else if (ok) {
        const uint64_t act = fused_cast ? req->request.activation_va : tls->a_va;
        struct mf_gemv_args args = {tls->partials_va, act, weight->packed_va, weight->scales_va,
                                    n, k, split_k, MF_W_GROUP_SIZE};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags);
    }
    if (ok) {
        struct {
            uint64_t y_out, res_out, c_partial, res_in, gamma;
            uint32_t m, n, split_k;
            float eps;
        } rargs = {
            out_f16 ? tls->a_va : req->norm_out, req->residual_out, tls->partials_va,
            req->residual_in, req->gamma, m, n, split_k, req->eps
        };
        ok = mf_queue_enqueue_flags(red_kernel, &rargs, sizeof(rargs), 256U, m, 1U,
                                    256U, 1U, 1U, red_lds, inter_flags);
    }
    if (!ok) return false;
    if (out_f16) {
        tls->saved_version = req->output_version;
        tls->saved_generation = generation;
        tls->saved_source = req->norm_out;
        tls->saved_m = m;
        tls->saved_k = n;
        tls->saved_cast_valid = (req->output_version != 0ULL);
    } else {
        tls->saved_version = 0;
        tls->saved_cast_valid = false;
    }
    tls->saved_out_count = 0;
    tls->partials_slot = 0;
    result->batched = wmma16;
    result->gpu_seconds = mf_now() - started;
    return true;
}

/* Live RDNA3 KFD hardware test for DeepInfer-style P1.4:
 *   1. sample_fixed_f32: 2-level uint64 fixed-point CDF + Philox4x32-10 PRNG
 *      - Bit-exact match against independent CPU reference (matching Vulkan-Uni GLSL bit-for-bit!)
 *      - 1-way vs 7-way vs 16-way vs 64-way vs reversed-64-way permutation invariance (memcmp == 0)
 *      - Vocab sizes V=1024 and V=32000 (multi-chunk binary search)
 *   2. rejection_sample_f32: Exact int64 speculative rejection sampling
 *      - Bit-exact match against independent CPU reference
 *      - 1-way vs 7-way vs 16-way vs 64-way vs reversed-64-way invariance
 *      - p == q 100% accept + 4096-position lossless marginal distribution verification
 */
#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/runtime/client/amd_direct.h"
#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include "metaflux/hal/binding/queue.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t ref_prob_to_fixed_u32(float p) {
    if (!(p > 0.0f)) return 0U;
    if (p >= 1.0f) return 0x7FFFFFFFU;
    return (uint32_t)(p * 2147483648.0f);
}

static uint32_t ref_prob_to_fixed_u30(float p) {
    if (!(p > 0.0f)) return 0U;
    if (p >= 1.0f) return 0x3FFFFFFFU;
    return (uint32_t)(p * 1073741824.0f);
}

typedef struct { uint32_t x, y, z, w; } uvec4_ref_t;

static uvec4_ref_t ref_philox4x32_10(uint64_t seed, uint64_t seq, uint32_t ctr_hi, uint32_t domain) {
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(seed >> 32U);
    uint32_t c0 = (uint32_t)(seq & 0xFFFFFFFFULL);
    uint32_t c1 = (uint32_t)(seq >> 32U);
    uint32_t c2 = ctr_hi;
    uint32_t c3 = domain;
    const uint32_t M0 = 0xD2511F53U;
    const uint32_t M1 = 0xCD9E8D57U;
    const uint32_t W0 = 0x9E3779B9U;
    const uint32_t W1 = 0xBB67AE85U;
    for (uint32_t r = 0U; r < 10U; ++r) {
        const uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32U);
        const uint32_t lo0 = (uint32_t)(p0 & 0xFFFFFFFFULL);
        const uint32_t hi1 = (uint32_t)(p1 >> 32U);
        const uint32_t lo1 = (uint32_t)(p1 & 0xFFFFFFFFULL);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    uvec4_ref_t out = {c0, c1, c2, c3};
    return out;
}

static uint64_t ref_philox_randint_u64(uint64_t seed, uint64_t seq, uint32_t domain, uint64_t limit) {
    if (limit <= 1ULL) return 0ULL;
    const uint64_t cutoff = (0xFFFFFFFFFFFFFFFFULL / limit) * limit;
    for (uint32_t ctr = 0U; ctr < 64U; ++ctr) {
        const uvec4_ref_t v = ref_philox4x32_10(seed, seq, ctr, domain);
        const uint64_t u0 = ((uint64_t)v.y << 32U) | (uint64_t)v.x;
        if (u0 < cutoff) return u0 % limit;
        const uint64_t u1 = ((uint64_t)v.w << 32U) | (uint64_t)v.z;
        if (u1 < cutoff) return u1 % limit;
    }
    const uvec4_ref_t v = ref_philox4x32_10(seed, seq, 64U, domain);
    return (((uint64_t)v.y << 32U) | (uint64_t)v.x) % limit;
}

static int32_t ref_sample_fixed_row(const float *probs, uint32_t vocab, uint64_t seed, uint32_t pos,
                                    uint32_t stream_kind) {
    uint64_t total = 0ULL;
    for (uint32_t i = 0U; i < vocab; ++i) {
        total += (uint64_t)ref_prob_to_fixed_u32(probs[i]);
    }
    if (total == 0ULL) return 0;
    const uint64_t seq = (uint64_t)pos * 3ULL + (uint64_t)stream_kind;
    const uint64_t u = ref_philox_randint_u64(seed, seq, 0U, total);
    uint64_t cdf = 0ULL;
    for (uint32_t i = 0U; i < vocab; ++i) {
        cdf += (uint64_t)ref_prob_to_fixed_u32(probs[i]);
        if (u < cdf) return (int32_t)i;
    }
    return (int32_t)(vocab - 1U);
}

static void ref_rejection_sample_row(const float *target_p, const float *draft_q, uint32_t vocab,
                                     int32_t draft_x, uint64_t seed, uint32_t pos,
                                     int32_t *out_tok, int32_t *out_acc) {
    uint64_t Zp = 0ULL, Zq = 0ULL;
    for (uint32_t i = 0U; i < vocab; ++i) {
        Zp += (uint64_t)ref_prob_to_fixed_u30(target_p[i]);
        Zq += (uint64_t)ref_prob_to_fixed_u30(draft_q[i]);
    }
    const uint32_t x_idx = (draft_x >= 0 && (uint32_t)draft_x < vocab) ? (uint32_t)draft_x : 0U;
    const uint64_t px = Zq * (uint64_t)ref_prob_to_fixed_u30(target_p[x_idx]);
    const uint64_t qx = Zp * (uint64_t)ref_prob_to_fixed_u30(draft_q[x_idx]);
    const uint64_t seq = (uint64_t)pos * 3ULL + 2ULL;
    bool accepted = false;
    if (qx > 0ULL) {
        if (px >= qx) accepted = true;
        else if (px > 0ULL) accepted = (ref_philox_randint_u64(seed, seq, 0U, qx) < px);
    }
    if (accepted) {
        *out_tok = (int32_t)x_idx;
        *out_acc = 1;
        return;
    }
    uint64_t total_res = 0ULL;
    for (uint32_t i = 0U; i < vocab; ++i) {
        const uint64_t pt = Zq * (uint64_t)ref_prob_to_fixed_u30(target_p[i]);
        const uint64_t qt = Zp * (uint64_t)ref_prob_to_fixed_u30(draft_q[i]);
        total_res += (pt > qt) ? (pt - qt) : 0ULL;
    }
    *out_acc = 0;
    if (total_res == 0ULL) {
        *out_tok = 0;
        return;
    }
    const uint64_t u = ref_philox_randint_u64(seed, seq, 1U, total_res);
    uint64_t cdf = 0ULL;
    for (uint32_t i = 0U; i < vocab; ++i) {
        const uint64_t pt = Zq * (uint64_t)ref_prob_to_fixed_u30(target_p[i]);
        const uint64_t qt = Zp * (uint64_t)ref_prob_to_fixed_u30(draft_q[i]);
        const uint64_t w = (pt > qt) ? (pt - qt) : 0ULL;
        cdf += w;
        if (u < cdf) {
            *out_tok = (int32_t)i;
            return;
        }
    }
    *out_tok = 0;
}

static bool test_sample_fixed(uint32_t vocab) {
    const uint32_t max_rows = 64U;
    float *all_probs = (float *)malloc((size_t)max_rows * vocab * sizeof(float));
    uint64_t *all_seeds = (uint64_t *)malloc(max_rows * sizeof(uint64_t));
    uint32_t *all_pos = (uint32_t *)malloc(max_rows * sizeof(uint32_t));
    int32_t *ref_tok = (int32_t *)malloc(max_rows * sizeof(int32_t));
    int32_t *tok64 = (int32_t *)malloc(max_rows * sizeof(int32_t));
    float *lp64 = (float *)malloc(max_rows * sizeof(float));
    if (!all_probs || !all_seeds || !all_pos || !ref_tok || !tok64 || !lp64) return false;

    for (uint32_t r = 0U; r < max_rows; ++r) {
        all_seeds[r] = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)r * 0xBF58476D1CE4E5B9ULL);
        all_pos[r] = 17U + r * 31U;
        double sum = 0.0;
        for (uint32_t v = 0U; v < vocab; ++v) {
            const float raw = 0.5f + 0.45f * sinf(0.013f * (float)v + 0.37f * (float)r);
            const float p = (raw > 0.0f) ? (raw * raw * raw) : 0.0f;
            all_probs[(size_t)r * vocab + v] = p;
            sum += (double)p;
        }
        const float inv = (float)(1.0 / sum);
        for (uint32_t v = 0U; v < vocab; ++v) all_probs[(size_t)r * vocab + v] *= inv;
        ref_tok[r] = ref_sample_fixed_row(all_probs + (size_t)r * vocab, vocab, all_seeds[r], all_pos[r], 0U);
    }

    const size_t probs_bytes = (size_t)max_rows * vocab * sizeof(float);
    const size_t seeds_bytes = (size_t)max_rows * sizeof(uint64_t);
    const size_t pos_bytes = (size_t)max_rows * sizeof(uint32_t);
    const size_t out_bytes = (size_t)max_rows * sizeof(int32_t);
    void *d_probs_cpu = NULL, *d_seeds_cpu = NULL, *d_pos_cpu = NULL, *d_tok_cpu = NULL, *d_lp_cpu = NULL;
    uint64_t d_probs_va = 0, d_seeds_va = 0, d_pos_va = 0, d_tok_va = 0, d_lp_va = 0;
    if (mf_kfd_bridge_alloc(probs_bytes, &d_probs_cpu, &d_probs_va) != 0 ||
        mf_kfd_bridge_alloc(seeds_bytes, &d_seeds_cpu, &d_seeds_va) != 0 ||
        mf_kfd_bridge_alloc(pos_bytes, &d_pos_cpu, &d_pos_va) != 0 ||
        mf_kfd_bridge_alloc(out_bytes, &d_tok_cpu, &d_tok_va) != 0 ||
        mf_kfd_bridge_alloc(out_bytes, &d_lp_cpu, &d_lp_va) != 0) {
        return false;
    }

    bool ok = true;
    /* 64-way baseline */
    memcpy(d_probs_cpu, all_probs, probs_bytes);
    memcpy(d_seeds_cpu, all_seeds, seeds_bytes);
    memcpy(d_pos_cpu, all_pos, pos_bytes);
    ok = mf_compute_sample_fixed_f32(d_tok_va, d_lp_va, d_probs_va, d_seeds_va, d_pos_va,
                                     (uint64_t)vocab * sizeof(float), vocab, max_rows, 0U) &&
         mf_queue_flush();
    if (!ok) {
        fprintf(stderr, "[RDNA3] sample_fixed_f32 launch/flush failed!\n");
    } else {
        memcpy(tok64, d_tok_cpu, out_bytes);
        memcpy(lp64, d_lp_cpu, out_bytes);
        if (memcmp(tok64, ref_tok, out_bytes) != 0) {
            for (uint32_t i = 0; i < max_rows; ++i) {
                if (tok64[i] != ref_tok[i]) {
                    fprintf(stderr, "[RDNA3] tok64[%u]=%d != ref[%u]=%d\n", i, tok64[i], i, ref_tok[i]);
                    break;
                }
            }
            ok = false;
        }
    }

    /* 1-way, 7-way, 16-way, and reversed 64-way permutation invariance */
    const uint32_t batches[] = {1U, 7U, 16U, 64U};
    for (size_t bi = 0; bi < 4 && ok; ++bi) {
        const uint32_t B = batches[bi];
        uint32_t ids[64];
        for (uint32_t i = 0U; i < B; ++i) {
            ids[i] = (B == 64U) ? (max_rows - 1U - i) : ((i * 3U + 5U) % max_rows);
            memcpy((float *)d_probs_cpu + (size_t)i * vocab,
                   all_probs + (size_t)ids[i] * vocab, (size_t)vocab * sizeof(float));
            ((uint64_t *)d_seeds_cpu)[i] = all_seeds[ids[i]];
            ((uint32_t *)d_pos_cpu)[i] = all_pos[ids[i]];
        }
        const uint64_t lp_dst = (B == 7U) ? 0ULL : d_lp_va;
        ok = mf_compute_sample_fixed_f32(d_tok_va, lp_dst, d_probs_va, d_seeds_va, d_pos_va,
                                         (uint64_t)vocab * sizeof(float), vocab, B, 0U) &&
             mf_queue_flush();
        for (uint32_t i = 0U; i < B && ok; ++i) {
            if (((const int32_t *)d_tok_cpu)[i] != tok64[ids[i]]) ok = false;
            if (lp_dst != 0ULL &&
                memcmp((const float *)d_lp_cpu + i, lp64 + ids[i], sizeof(float)) != 0) {
                ok = false;
            }
        }
    }

    mf_kfd_bridge_free(d_lp_cpu, out_bytes);
    mf_kfd_bridge_free(d_tok_cpu, out_bytes);
    mf_kfd_bridge_free(d_pos_cpu, pos_bytes);
    mf_kfd_bridge_free(d_seeds_cpu, seeds_bytes);
    mf_kfd_bridge_free(d_probs_cpu, probs_bytes);
    free(lp64); free(tok64); free(ref_tok); free(all_pos); free(all_seeds); free(all_probs);
    printf("[RDNA3] sample_fixed_f32 (V=%u, 1/7/16/64/rev bit-exact == CPU Philox): %s\n",
           vocab, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_rejection_sample(void) {
    const uint32_t V = 1024U, B64 = 64U;
    float *all_p = (float *)malloc((size_t)B64 * V * sizeof(float));
    float *all_q = (float *)malloc((size_t)B64 * V * sizeof(float));
    int32_t *all_dx = (int32_t *)malloc(B64 * sizeof(int32_t));
    uint64_t *all_seeds = (uint64_t *)malloc(B64 * sizeof(uint64_t));
    uint32_t *all_pos = (uint32_t *)malloc(B64 * sizeof(uint32_t));
    int32_t *ref_tok = (int32_t *)malloc(B64 * sizeof(int32_t));
    int32_t *ref_acc = (int32_t *)malloc(B64 * sizeof(int32_t));
    int32_t *tok64 = (int32_t *)malloc(B64 * sizeof(int32_t));
    int32_t *acc64 = (int32_t *)malloc(B64 * sizeof(int32_t));

    for (uint32_t r = 0U; r < B64; ++r) {
        all_seeds[r] = 0x123456789ABCDEF0ULL + (uint64_t)r * 997ULL;
        all_pos[r] = 100U + r;
        double sp = 0.0, sq = 0.0;
        for (uint32_t v = 0U; v < V; ++v) {
            float pv = 0.5f + 0.5f * sinf(0.031f * (float)(v + r));
            float qv = 0.5f + 0.5f * cosf(0.029f * (float)(v + 2U * r));
            if (pv < 0.0f) pv = 0.0f;
            if (qv < 0.0f) qv = 0.0f;
            all_p[(size_t)r * V + v] = pv;
            all_q[(size_t)r * V + v] = qv;
            sp += pv; sq += qv;
        }
        for (uint32_t v = 0U; v < V; ++v) {
            all_p[(size_t)r * V + v] /= (float)sp;
            all_q[(size_t)r * V + v] /= (float)sq;
        }
        all_dx[r] = ref_sample_fixed_row(all_q + (size_t)r * V, V, all_seeds[r], all_pos[r], 1U);
        ref_rejection_sample_row(all_p + (size_t)r * V, all_q + (size_t)r * V, V, all_dx[r],
                                 all_seeds[r], all_pos[r], &ref_tok[r], &ref_acc[r]);
    }

    const size_t p_bytes = (size_t)B64 * V * sizeof(float);
    const size_t i32_bytes = (size_t)B64 * sizeof(int32_t);
    const size_t u64_bytes = (size_t)B64 * sizeof(uint64_t);
    void *dp = NULL, *dq = NULL, *ddx = NULL, *ds = NULL, *dpos = NULL, *dtok = NULL, *dacc = NULL;
    uint64_t vp = 0, vq = 0, vdx = 0, vs = 0, vpos = 0, vtok = 0, vacc = 0;
    if (mf_kfd_bridge_alloc(p_bytes, &dp, &vp) != 0 ||
        mf_kfd_bridge_alloc(p_bytes, &dq, &vq) != 0 ||
        mf_kfd_bridge_alloc(i32_bytes, &ddx, &vdx) != 0 ||
        mf_kfd_bridge_alloc(u64_bytes, &ds, &vs) != 0 ||
        mf_kfd_bridge_alloc(i32_bytes, &dpos, &vpos) != 0 ||
        mf_kfd_bridge_alloc(i32_bytes, &dtok, &vtok) != 0 ||
        mf_kfd_bridge_alloc(i32_bytes, &dacc, &vacc) != 0) {
        return false;
    }

    bool ok = true;
    memcpy(dp, all_p, p_bytes);
    memcpy(dq, all_q, p_bytes);
    memcpy(ddx, all_dx, i32_bytes);
    memcpy(ds, all_seeds, u64_bytes);
    memcpy(dpos, all_pos, i32_bytes);
    ok = mf_compute_rejection_sample_f32(vtok, vacc, vp, vq, vdx, vs, vpos,
                                         (uint64_t)V * sizeof(float), V, B64) &&
         mf_queue_flush();
    if (ok) {
        memcpy(tok64, dtok, i32_bytes);
        memcpy(acc64, dacc, i32_bytes);
        if (memcmp(tok64, ref_tok, i32_bytes) != 0 || memcmp(acc64, ref_acc, i32_bytes) != 0) {
            ok = false;
        }
    }

    const uint32_t batches[] = {1U, 7U, 16U, 64U};
    for (size_t bi = 0; bi < 4 && ok; ++bi) {
        const uint32_t B = batches[bi];
        uint32_t ids[64];
        for (uint32_t i = 0U; i < B; ++i) {
            ids[i] = (B == 64U) ? (B64 - 1U - i) : ((i * 5U + 3U) % B64);
            memcpy((float *)dp + (size_t)i * V, all_p + (size_t)ids[i] * V, V * sizeof(float));
            memcpy((float *)dq + (size_t)i * V, all_q + (size_t)ids[i] * V, V * sizeof(float));
            ((int32_t *)ddx)[i] = all_dx[ids[i]];
            ((uint64_t *)ds)[i] = all_seeds[ids[i]];
            ((uint32_t *)dpos)[i] = all_pos[ids[i]];
        }
        ok = mf_compute_rejection_sample_f32(vtok, vacc, vp, vq, vdx, vs, vpos,
                                             (uint64_t)V * sizeof(float), V, B) &&
             mf_queue_flush();
        for (uint32_t i = 0U; i < B && ok; ++i) {
            if (((const int32_t *)dtok)[i] != tok64[ids[i]] ||
                ((const int32_t *)dacc)[i] != acc64[ids[i]]) {
                ok = false;
            }
        }
    }

    mf_kfd_bridge_free(dacc, i32_bytes);
    mf_kfd_bridge_free(dtok, i32_bytes);
    mf_kfd_bridge_free(dpos, i32_bytes);
    mf_kfd_bridge_free(ds, u64_bytes);
    mf_kfd_bridge_free(ddx, i32_bytes);
    mf_kfd_bridge_free(dq, p_bytes);
    mf_kfd_bridge_free(dp, p_bytes);

    /* 4096-trial exact marginal invariance verification on live RDNA3 KFD GPU */
    const uint32_t kTrials = 4096U, kSmallV = 8U;
    const float target_p[8] = {0.35f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f, 0.03f, 0.02f};
    const float draft_q[8]  = {0.10f, 0.40f, 0.05f, 0.20f, 0.10f, 0.02f, 0.08f, 0.05f};
    const size_t mp_bytes = (size_t)kTrials * kSmallV * sizeof(float);
    const size_t mi_bytes = (size_t)kTrials * sizeof(int32_t);
    const size_t ms_bytes = (size_t)kTrials * sizeof(uint64_t);
    void *mp = NULL, *mq = NULL, *ms = NULL, *mpos = NULL, *mdx = NULL, *mout = NULL, *macc = NULL;
    uint64_t vmp = 0, vmq = 0, vms = 0, vmpos = 0, vmdx = 0, vmout = 0, vmacc = 0;
    if (ok &&
        mf_kfd_bridge_alloc(mp_bytes, &mp, &vmp) == 0 &&
        mf_kfd_bridge_alloc(mp_bytes, &mq, &vmq) == 0 &&
        mf_kfd_bridge_alloc(ms_bytes, &ms, &vms) == 0 &&
        mf_kfd_bridge_alloc(mi_bytes, &mpos, &vmpos) == 0 &&
        mf_kfd_bridge_alloc(mi_bytes, &mdx, &vmdx) == 0 &&
        mf_kfd_bridge_alloc(mi_bytes, &mout, &vmout) == 0 &&
        mf_kfd_bridge_alloc(mi_bytes, &macc, &vmacc) == 0) {
        for (uint32_t i = 0U; i < kTrials; ++i) {
            memcpy((float *)mp + (size_t)i * kSmallV, target_p, sizeof(target_p));
            memcpy((float *)mq + (size_t)i * kSmallV, draft_q, sizeof(draft_q));
            ((uint64_t *)ms)[i] = 0xCAFEBABE12345678ULL;
            ((uint32_t *)mpos)[i] = i;
        }
        ok = mf_compute_sample_fixed_f32(vmdx, 0ULL, vmq, vms, vmpos, kSmallV * sizeof(float),
                                         kSmallV, kTrials, 1U) &&
             mf_compute_rejection_sample_f32(vmout, vmacc, vmp, vmq, vmdx, vms, vmpos,
                                             kSmallV * sizeof(float), kSmallV, kTrials) &&
             mf_queue_flush();
        uint32_t counts[8] = {0};
        uint32_t acc_sum = 0U;
        for (uint32_t i = 0U; i < kTrials && ok; ++i) {
            const int32_t tok = ((const int32_t *)mout)[i];
            if (tok < 0 || (uint32_t)tok >= kSmallV) { ok = false; break; }
            ++counts[tok];
            acc_sum += (uint32_t)((const int32_t *)macc)[i];
        }
        float max_err = 0.0f;
        for (uint32_t v = 0U; v < kSmallV; ++v) {
            const float emp = (float)counts[v] / (float)kTrials;
            const float err = fabsf(emp - target_p[v]);
            if (err > max_err) max_err = err;
        }
        const float emp_acc = (float)acc_sum / (float)kTrials;
        if (fabsf(emp_acc - 0.65f) >= 0.03f || max_err >= 0.025f) ok = false;

        /* Verify p == q gives 100% acceptance */
        ok = ok &&
             mf_compute_rejection_sample_f32(vmout, vmacc, vmp, vmp, vmdx, vms, vmpos,
                                             kSmallV * sizeof(float), kSmallV, 64U) &&
             mf_queue_flush();
        for (uint32_t i = 0U; i < 64U && ok; ++i) {
            if (((const int32_t *)macc)[i] != 1) ok = false;
        }
        printf("[RDNA3] rejection_sample_f32 (bit-exact == CPU int64; accept=%.4f vs 0.6500, max_marginal_err=%.4f): %s\n",
               emp_acc, max_err, ok ? "PASS" : "FAIL");
        mf_kfd_bridge_free(macc, mi_bytes);
        mf_kfd_bridge_free(mout, mi_bytes);
        mf_kfd_bridge_free(mdx, mi_bytes);
        mf_kfd_bridge_free(mpos, mi_bytes);
        mf_kfd_bridge_free(ms, ms_bytes);
        mf_kfd_bridge_free(mq, mp_bytes);
        mf_kfd_bridge_free(mp, mp_bytes);
    } else {
        ok = false;
    }

    free(acc64); free(tok64); free(ref_acc); free(ref_tok);
    free(all_pos); free(all_seeds); free(all_dx); free(all_q); free(all_p);
    return ok;
}

int main(void) {
    if (mf_runtime_amd_init() != 0) {
        fprintf(stderr, "test_rdna3_sampling_batch_invariant: KFD unavailable\n");
        return 1;
    }
    mf_backend_binding_v1 binding;
    if (mf_kfd_bridge_binding(&binding) != MF_BACKEND_SUCCESS ||
        !mf_queue_bind(&binding, mf_kfd_bridge_queue_depth())) {
        fprintf(stderr, "test_rdna3_sampling_batch_invariant: queue bind failed\n");
        return 1;
    }
    const bool ok = test_sample_fixed(1024U) && test_sample_fixed(32000U) && test_rejection_sample();
    printf("metaflux.compute-routing.sampling-batch-invariant: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

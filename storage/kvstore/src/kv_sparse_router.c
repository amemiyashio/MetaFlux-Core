#define _GNU_SOURCE

#include "metaflux/storage/kvstore/kv_sparse_router.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#define MF_SPARSE_DEFAULT_MAX_PAGES 65536U
#define MF_SPARSE_FAST_LAYERS 256U
#define MF_LM_EMPTY     0U
#define MF_LM_LIVE      1U
#define MF_LM_TOMBSTONE 2U

typedef struct mf_landmark_entry_s {
  mf_vkv_page_id_t id;
  uint32_t token_count;
  uint32_t dense_pos;
  uint8_t occupied;
  uint8_t reserved[3];
} mf_landmark_entry_t;

#define MF_SPARSE_MAX_SEQ_SLICES 16U
#define MF_SPARSE_MAX_SEQ_EXTRAS 8U
#define MF_SB_SHIFT 4U
#define MF_SB_PAGES (1U << MF_SB_SHIFT) /* 16 pages (1,024 tokens) per L1 spherical ball */
#define MF_MB_SHIFT 4U
#define MF_MB_SB    (1U << MF_MB_SHIFT) /* 16 L1 superblocks = 256 pages (16,384 tok) per L2 mega-ball */
#define MF_MB_PAGE_SHIFT (MF_SB_SHIFT + MF_MB_SHIFT)
#define MF_MB_PAGES (1U << MF_MB_PAGE_SHIFT)

typedef struct mf_layer_seq_slice_s {
  uint64_t seq_id;
  uint32_t dense_first;
  uint32_t dense_len;
  uint32_t count;
  uint32_t total_tokens;
  uint32_t max_chunk_idx;
  uint32_t extra_count;
  uint32_t extra_pos[MF_SPARSE_MAX_SEQ_EXTRAS];
  uint8_t usable;
  uint8_t reserved[3];
} mf_layer_seq_slice_t;

typedef struct mf_layer_dense_s {
  uint32_t count;
  uint32_t cap;
  mf_vkv_page_id_t* ids;
  uint32_t* token_counts;
  uint32_t* entry_slots; /* direct index into router->landmarks[] (0 hash probes on refine) */
  float* vecs;           /* [count * summary_dim] contiguous for L2/L3 sequential dot_f32 */
  uint16_t* vecs_bf16;   /* [count * 128] BF16 landmarks (256 B/page, vdpbf16ps) */
  uint8_t* vecs_u8;      /* [count * 128] 64B-aligned UINT8 (+128) landmarks (128 B/page, vpdpbusd!) */
  float* vec_scales;     /* [count] 64B-aligned per-page symmetric INT8 dequant scale */
  uint32_t sb_cap;       /* number of 16-page superblocks allocated (= cap >> 4) */
  uint8_t* sb_cent_u8;   /* [sb_cap * 128] 64B-aligned UINT8 (+128) spherical ball centroids */
  float* sb_cent_scale;  /* [sb_cap] 64B-aligned centroid dequant scale */
  float* sb_radius;      /* [sb_cap] 64B-aligned exact L2 ball radius around quantized centroid */
  float* sb_ub_scratch;  /* [sb_cap] 64B-aligned reusable upper-bound scratch (0 malloc/select) */
  uint8_t* sb_dirty;     /* [sb_cap] 1 = needs ball rebuild, 0 = valid exact bound */
  uint32_t mb_cap;       /* number of 256-page L2 mega-balls (= sb_cap >> 4) */
  uint8_t* mb_cent_u8;   /* [mb_cap * 128] 64B-aligned UINT8 (+128) mega-ball centroids (0.5 B/page) */
  float* mb_cent_scale;  /* [mb_cap] 64B-aligned mega-ball centroid dequant scale */
  float* mb_radius;      /* [mb_cap] 64B-aligned exact triangle-inequality mega-ball radius */
  float* mb_ub_scratch;  /* [mb_cap] 64B-aligned reusable mega-ball upper-bound scratch */
  uint8_t* mb_dirty;     /* [mb_cap] 1 = needs mega-ball rebuild, 0 = valid exact bound */
  uint32_t num_slices;
  mf_layer_seq_slice_t slices[MF_SPARSE_MAX_SEQ_SLICES];
} mf_layer_dense_t;

typedef struct mf_cand_s {
  mf_vkv_page_id_t id;
  float score;
  uint32_t slot;
} mf_cand_t;

struct mf_kv_sparse_router {
  uint32_t summary_dim;
  uint32_t tokens_per_page;
  uint32_t sink_pages;
  uint32_t recent_pages;
  uint32_t min_sparse_ctx_tokens;
  uint32_t max_pages;
  uint32_t pages_mask;
  uint32_t indexed_pages;
  int use_bf16;
  int use_vnni;
  int approx_scores;

  mf_landmark_entry_t* entries;
  float* landmarks; /* fallback for layer_id >= MF_SPARSE_FAST_LAYERS */
  mf_layer_dense_t layers[MF_SPARSE_FAST_LAYERS];

  mf_cand_t* scratch_all;
  mf_cand_t* scratch_mand;
  uint32_t scratch_cap;

  uint64_t select_calls;
  uint64_t sparse_calls;
  uint64_t dense_bypass_calls;
  uint64_t total_pages_evaluated;
  uint64_t total_pages_selected;
};

static int page_id_eq(mf_vkv_page_id_t a, mf_vkv_page_id_t b) {
  return a.seq_id == b.seq_id && a.layer_id == b.layer_id &&
         a.chunk_idx == b.chunk_idx;
}

static uint32_t page_hash(mf_vkv_page_id_t id) {
  uint64_t h = id.seq_id ^ ((uint64_t)id.layer_id << 32) ^
               ((uint64_t)id.chunk_idx * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ULL;
  return (uint32_t)(h ^ (h >> 27));
}

static float dot_f32_scalar(const float* a, const float* b, uint32_t n) {
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  uint32_t i = 0U;
  for (; i + 4U <= n; i += 4U) {
    acc0 += a[i] * b[i];
    acc1 += a[i + 1U] * b[i + 1U];
    acc2 += a[i + 2U] * b[i + 2U];
    acc3 += a[i + 3U] * b[i + 3U];
  }
  float sum = (acc0 + acc1) + (acc2 + acc3);
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"))) static float dot_f32_avx512(const float* a,
                                                               const float* b,
                                                               uint32_t n) {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps();
  __m512 s3 = _mm512_setzero_ps();
  uint32_t i = 0U;
  for (; i + 64U <= n; i += 64U) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 0U), _mm512_loadu_ps(b + i + 0U), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16U), _mm512_loadu_ps(b + i + 16U), s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32U), _mm512_loadu_ps(b + i + 32U), s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48U), _mm512_loadu_ps(b + i + 48U), s3);
  }
  __m512 acc = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i + 16U <= n; i += 16U) {
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

__attribute__((target("avx512bf16,avx512f"))) static void pack_f32_to_bf16_128_avx512(
    uint16_t* dst, const float* src) {
  for (uint32_t j = 0U; j < 128U; j += 32U) {
    __m512 lo = _mm512_loadu_ps(src + j);
    __m512 hi = _mm512_loadu_ps(src + j + 16U);
    __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
    _mm512_storeu_si512((void*)(dst + j), (__m512i)bh);
  }
}

__attribute__((target("avx512vnni,avx512bw,avx512f"))) static void pack_f32_to_u8_128_avx512(
    uint8_t* dst, float* out_scale, const float* src) {
  __m512 f0 = _mm512_loadu_ps(src + 0U);
  __m512 f1 = _mm512_loadu_ps(src + 16U);
  __m512 f2 = _mm512_loadu_ps(src + 32U);
  __m512 f3 = _mm512_loadu_ps(src + 48U);
  __m512 f4 = _mm512_loadu_ps(src + 64U);
  __m512 f5 = _mm512_loadu_ps(src + 80U);
  __m512 f6 = _mm512_loadu_ps(src + 96U);
  __m512 f7 = _mm512_loadu_ps(src + 112U);
  __m512 m01 = _mm512_max_ps(_mm512_abs_ps(f0), _mm512_abs_ps(f1));
  __m512 m23 = _mm512_max_ps(_mm512_abs_ps(f2), _mm512_abs_ps(f3));
  __m512 m45 = _mm512_max_ps(_mm512_abs_ps(f4), _mm512_abs_ps(f5));
  __m512 m67 = _mm512_max_ps(_mm512_abs_ps(f6), _mm512_abs_ps(f7));
  const float mx = _mm512_reduce_max_ps(
      _mm512_max_ps(_mm512_max_ps(m01, m23), _mm512_max_ps(m45, m67)));
  if (mx <= 1e-12f) {
    *out_scale = 0.0f;
    memset(dst, 128, 128U);
    return;
  }
  *out_scale = mx * (1.0f / 127.0f);
  const __m512 vinv = _mm512_set1_ps(127.0f / mx);
  const __m512 voff = _mm512_set1_ps(128.0f);
  const __m512i vlo = _mm512_set1_epi32(1);
  const __m512i vhi = _mm512_set1_epi32(255);
#define MF_PACK_U8_CHUNK(fv, off)                                                             \
  do {                                                                                        \
    __m512i qi = _mm512_cvtps_epi32(_mm512_fmadd_ps((fv), vinv, voff));                       \
    qi = _mm512_min_epi32(_mm512_max_epi32(qi, vlo), vhi);                                    \
    _mm_storeu_si128((__m128i*)(dst + (off)), _mm512_cvtusepi32_epi8(qi));                    \
  } while (0)
  MF_PACK_U8_CHUNK(f0, 0U);
  MF_PACK_U8_CHUNK(f1, 16U);
  MF_PACK_U8_CHUNK(f2, 32U);
  MF_PACK_U8_CHUNK(f3, 48U);
  MF_PACK_U8_CHUNK(f4, 64U);
  MF_PACK_U8_CHUNK(f5, 80U);
  MF_PACK_U8_CHUNK(f6, 96U);
  MF_PACK_U8_CHUNK(f7, 112U);
#undef MF_PACK_U8_CHUNK
}

__attribute__((target("avx512vnni,avx512bw,avx512f"))) static void quantize_query_i8_128_avx512(
    const float* q, int8_t qi8[128], int32_t* out_qbias, float* out_qscale) {
  __m512 f0 = _mm512_loadu_ps(q + 0U);
  __m512 f1 = _mm512_loadu_ps(q + 16U);
  __m512 f2 = _mm512_loadu_ps(q + 32U);
  __m512 f3 = _mm512_loadu_ps(q + 48U);
  __m512 f4 = _mm512_loadu_ps(q + 64U);
  __m512 f5 = _mm512_loadu_ps(q + 80U);
  __m512 f6 = _mm512_loadu_ps(q + 96U);
  __m512 f7 = _mm512_loadu_ps(q + 112U);
  __m512 m01 = _mm512_max_ps(_mm512_abs_ps(f0), _mm512_abs_ps(f1));
  __m512 m23 = _mm512_max_ps(_mm512_abs_ps(f2), _mm512_abs_ps(f3));
  __m512 m45 = _mm512_max_ps(_mm512_abs_ps(f4), _mm512_abs_ps(f5));
  __m512 m67 = _mm512_max_ps(_mm512_abs_ps(f6), _mm512_abs_ps(f7));
  const float mx = _mm512_reduce_max_ps(
      _mm512_max_ps(_mm512_max_ps(m01, m23), _mm512_max_ps(m45, m67)));
  if (mx <= 1e-12f) {
    memset(qi8, 0, 128U);
    *out_qbias = 0;
    *out_qscale = 0.0f;
    return;
  }
  *out_qscale = mx * (1.0f / 127.0f);
  const __m512 vinv = _mm512_set1_ps(127.0f / mx);
  const __m512i vlo = _mm512_set1_epi32(-127);
  const __m512i vhi = _mm512_set1_epi32(127);
  __m512i vsum = _mm512_setzero_si512();
#define MF_QUANT_Q_CHUNK(fv, off)                                                             \
  do {                                                                                        \
    __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps((fv), vinv));                               \
    qi = _mm512_min_epi32(_mm512_max_epi32(qi, vlo), vhi);                                    \
    vsum = _mm512_add_epi32(vsum, qi);                                                        \
    _mm_storeu_si128((__m128i*)(qi8 + (off)), _mm512_cvtsepi32_epi8(qi));                     \
  } while (0)
  MF_QUANT_Q_CHUNK(f0, 0U);
  MF_QUANT_Q_CHUNK(f1, 16U);
  MF_QUANT_Q_CHUNK(f2, 32U);
  MF_QUANT_Q_CHUNK(f3, 48U);
  MF_QUANT_Q_CHUNK(f4, 64U);
  MF_QUANT_Q_CHUNK(f5, 80U);
  MF_QUANT_Q_CHUNK(f6, 96U);
  MF_QUANT_Q_CHUNK(f7, 112U);
#undef MF_QUANT_Q_CHUNK
  *out_qbias = _mm512_reduce_add_epi32(vsum) * 128;
}

/* Build 100% mathematically exact spherical ball envelope (quantized UINT8 centroid +
 * exact L2 radius around the quantized centroid) for 16 contiguous pages [sb*16..+15]:
 * enables 16x-smaller L3-resident hierarchical Cauchy-Schwarz pruning with 0 recall loss. */
__attribute__((target("avx512vnni,avx512bw,avx512f"))) static void
build_superblock_ball_128_avx512(mf_layer_dense_t* dl, uint32_t sb) {
  const uint32_t base = sb << MF_SB_SHIFT;
  const __m512i v128 = _mm512_set1_epi32(128);
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
  __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
  __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
  float max_sc = 0.0f;

  for (uint32_t k = 0U; k < MF_SB_PAGES; ++k) {
    const uint32_t p = base + k;
    const float sc = dl->vec_scales[p];
    if (sc > max_sc) max_sc = sc;
    const __m512 vsc = _mm512_set1_ps(sc);
    const uint8_t* vp = dl->vecs_u8 + (size_t)p * 128U;
#define MF_SB_ACC(acc, off)                                                                   \
  do {                                                                                        \
    __m512i u32 = _mm512_sub_epi32(                                                           \
        _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vp + (off)))), v128);           \
    (acc) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(u32), vsc, (acc));                             \
  } while (0)
    MF_SB_ACC(s0, 0U);
    MF_SB_ACC(s1, 16U);
    MF_SB_ACC(s2, 32U);
    MF_SB_ACC(s3, 48U);
    MF_SB_ACC(s4, 64U);
    MF_SB_ACC(s5, 80U);
    MF_SB_ACC(s6, 96U);
    MF_SB_ACC(s7, 112U);
#undef MF_SB_ACC
  }

  float cent[128] __attribute__((aligned(64)));
  const __m512 vinv16 = _mm512_set1_ps(1.0f / (float)MF_SB_PAGES);
  _mm512_store_ps(cent + 0U, _mm512_mul_ps(s0, vinv16));
  _mm512_store_ps(cent + 16U, _mm512_mul_ps(s1, vinv16));
  _mm512_store_ps(cent + 32U, _mm512_mul_ps(s2, vinv16));
  _mm512_store_ps(cent + 48U, _mm512_mul_ps(s3, vinv16));
  _mm512_store_ps(cent + 64U, _mm512_mul_ps(s4, vinv16));
  _mm512_store_ps(cent + 80U, _mm512_mul_ps(s5, vinv16));
  _mm512_store_ps(cent + 96U, _mm512_mul_ps(s6, vinv16));
  _mm512_store_ps(cent + 112U, _mm512_mul_ps(s7, vinv16));

  uint8_t* cu8 = dl->sb_cent_u8 + (size_t)sb * 128U;
  float csc = 0.0f;
  pack_f32_to_u8_128_avx512(cu8, &csc, cent);
  dl->sb_cent_scale[sb] = csc;
  if (csc > max_sc) max_sc = csc;

  /* Reconstruct the EXACT quantized centroid so quantization error is absorbed into radius! */
  const __m512 vcsc = _mm512_set1_ps(csc);
  const __m512 c0 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 0U))), v128)), vcsc);
  const __m512 c1 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 16U))), v128)), vcsc);
  const __m512 c2 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 32U))), v128)), vcsc);
  const __m512 c3 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 48U))), v128)), vcsc);
  const __m512 c4 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 64U))), v128)), vcsc);
  const __m512 c5 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 80U))), v128)), vcsc);
  const __m512 c6 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 96U))), v128)), vcsc);
  const __m512 c7 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cu8 + 112U))), v128)), vcsc);

  float max_r2 = 0.0f;
  for (uint32_t k = 0U; k < MF_SB_PAGES; ++k) {
    const uint32_t p = base + k;
    const __m512 vsc = _mm512_set1_ps(dl->vec_scales[p]);
    const uint8_t* vp = dl->vecs_u8 + (size_t)p * 128U;
    __m512 dsum0 = _mm512_setzero_ps();
    __m512 dsum1 = _mm512_setzero_ps();
#define MF_SB_DIST(dacc, cv, off)                                                             \
  do {                                                                                        \
    __m512 vf = _mm512_mul_ps(                                                                \
        _mm512_cvtepi32_ps(_mm512_sub_epi32(                                                  \
            _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vp + (off)))), v128)),      \
        vsc);                                                                                 \
    __m512 df = _mm512_sub_ps(vf, (cv));                                                      \
    (dacc) = _mm512_fmadd_ps(df, df, (dacc));                                                 \
  } while (0)
    MF_SB_DIST(dsum0, c0, 0U);
    MF_SB_DIST(dsum1, c1, 16U);
    MF_SB_DIST(dsum0, c2, 32U);
    MF_SB_DIST(dsum1, c3, 48U);
    MF_SB_DIST(dsum0, c4, 64U);
    MF_SB_DIST(dsum1, c5, 80U);
    MF_SB_DIST(dsum0, c6, 96U);
    MF_SB_DIST(dsum1, c7, 112U);
#undef MF_SB_DIST
    const float r2 = _mm512_reduce_add_ps(_mm512_add_ps(dsum0, dsum1));
    if (r2 > max_r2) max_r2 = r2;
  }
  const float r = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(max_r2)));
  dl->sb_radius[sb] = r * 1.0002f + max_sc * 1e-4f + 1e-4f;
  dl->sb_dirty[sb] = 0U;
}

/* Build 100% mathematically exact Level-2 256-page (16,384-token) spherical mega-ball
 * directly from its 16 child L1 superblocks via triangle inequality:
 *   ||x_p - C_mb||_2 <= ||x_p - c_s||_2 + ||c_s - C_mb||_2 <= r_s + d_s <= R_mb.
 * Footprint: 0.53 B/page (0.9 MiB @ 4M tok, 1.8 MiB @ 8M tok = 100% L2/L3-resident!). */
__attribute__((target("avx512vnni,avx512bw,avx512f"))) static void
build_megaball_128_avx512(mf_layer_dense_t* dl, uint32_t mb) {
  const uint32_t sb_base = mb << MF_MB_SHIFT;
  for (uint32_t k = 0U; k < MF_MB_SB; ++k) {
    const uint32_t s = sb_base + k;
    if (__builtin_expect(dl->sb_dirty[s] != 0U, 0)) {
      build_superblock_ball_128_avx512(dl, s);
    }
  }
  const __m512i v128 = _mm512_set1_epi32(128);
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
  __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
  __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
  float max_sc = 0.0f;
  for (uint32_t k = 0U; k < MF_MB_SB; ++k) {
    const uint32_t s = sb_base + k;
    const float sc = dl->sb_cent_scale[s];
    if (sc > max_sc) max_sc = sc;
    const __m512 vsc = _mm512_set1_ps(sc);
    const uint8_t* cp = dl->sb_cent_u8 + (size_t)s * 128U;
#define MF_MB_ACC(acc, off)                                                                   \
  do {                                                                                        \
    __m512i u32 = _mm512_sub_epi32(                                                           \
        _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cp + (off)))), v128);            \
    (acc) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(u32), vsc, (acc));                             \
  } while (0)
    MF_MB_ACC(s0, 0U);
    MF_MB_ACC(s1, 16U);
    MF_MB_ACC(s2, 32U);
    MF_MB_ACC(s3, 48U);
    MF_MB_ACC(s4, 64U);
    MF_MB_ACC(s5, 80U);
    MF_MB_ACC(s6, 96U);
    MF_MB_ACC(s7, 112U);
#undef MF_MB_ACC
  }

  float cent[128] __attribute__((aligned(64)));
  const __m512 vinv16 = _mm512_set1_ps(1.0f / (float)MF_MB_SB);
  _mm512_store_ps(cent + 0U, _mm512_mul_ps(s0, vinv16));
  _mm512_store_ps(cent + 16U, _mm512_mul_ps(s1, vinv16));
  _mm512_store_ps(cent + 32U, _mm512_mul_ps(s2, vinv16));
  _mm512_store_ps(cent + 48U, _mm512_mul_ps(s3, vinv16));
  _mm512_store_ps(cent + 64U, _mm512_mul_ps(s4, vinv16));
  _mm512_store_ps(cent + 80U, _mm512_mul_ps(s5, vinv16));
  _mm512_store_ps(cent + 96U, _mm512_mul_ps(s6, vinv16));
  _mm512_store_ps(cent + 112U, _mm512_mul_ps(s7, vinv16));

  uint8_t* mcu8 = dl->mb_cent_u8 + (size_t)mb * 128U;
  float mcsc = 0.0f;
  pack_f32_to_u8_128_avx512(mcu8, &mcsc, cent);
  dl->mb_cent_scale[mb] = mcsc;
  if (mcsc > max_sc) max_sc = mcsc;

  const __m512 vmcsc = _mm512_set1_ps(mcsc);
  const __m512 c0 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 0U))), v128)), vmcsc);
  const __m512 c1 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 16U))), v128)), vmcsc);
  const __m512 c2 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 32U))), v128)), vmcsc);
  const __m512 c3 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 48U))), v128)), vmcsc);
  const __m512 c4 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 64U))), v128)), vmcsc);
  const __m512 c5 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 80U))), v128)), vmcsc);
  const __m512 c6 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 96U))), v128)), vmcsc);
  const __m512 c7 = _mm512_mul_ps(
      _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(mcu8 + 112U))), v128)), vmcsc);

  float max_r = 0.0f;
  for (uint32_t k = 0U; k < MF_MB_SB; ++k) {
    const uint32_t s = sb_base + k;
    const __m512 vsc = _mm512_set1_ps(dl->sb_cent_scale[s]);
    const uint8_t* cp = dl->sb_cent_u8 + (size_t)s * 128U;
    __m512 dsum0 = _mm512_setzero_ps();
    __m512 dsum1 = _mm512_setzero_ps();
#define MF_MB_DIST(dacc, cv, off)                                                             \
  do {                                                                                        \
    __m512 vf = _mm512_mul_ps(                                                                \
        _mm512_cvtepi32_ps(_mm512_sub_epi32(                                                  \
            _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(cp + (off)))), v128)),       \
        vsc);                                                                                 \
    __m512 df = _mm512_sub_ps(vf, (cv));                                                      \
    (dacc) = _mm512_fmadd_ps(df, df, (dacc));                                                 \
  } while (0)
    MF_MB_DIST(dsum0, c0, 0U);
    MF_MB_DIST(dsum1, c1, 16U);
    MF_MB_DIST(dsum0, c2, 32U);
    MF_MB_DIST(dsum1, c3, 48U);
    MF_MB_DIST(dsum0, c4, 64U);
    MF_MB_DIST(dsum1, c5, 80U);
    MF_MB_DIST(dsum0, c6, 96U);
    MF_MB_DIST(dsum1, c7, 112U);
#undef MF_MB_DIST
    const float d2 = _mm512_reduce_add_ps(_mm512_add_ps(dsum0, dsum1));
    const float cand_r = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(d2))) + dl->sb_radius[s];
    if (cand_r > max_r) max_r = cand_r;
  }
  dl->mb_radius[mb] = max_r * 1.0002f + max_sc * 1e-4f + 1e-4f;
  dl->mb_dirty[mb] = 0U;
}

/* Q-in-ZMM 4-way batched 128-dim AVX-512 BF16 (vdpbf16ps) landmark scorer:
 * halves landmark memory footprint (256 B/page -> 6.77 MiB across 28 layers @ 60.5K,
 * 100% L3-resident) and executes 4 vdpbf16ps per 128-dim page (2.33x faster than FP32). */
__attribute__((target("avx512bf16,avx512f"))) static uint32_t score_layer_128_bf16_avx512(
    const mf_vkv_page_id_t* ids, const uint32_t* tcs, const uint32_t* eslots,
    const uint16_t* vecs, uint32_t n, uint64_t seq_id, const float* q,
    mf_cand_t* dst, uint32_t* out_total_tokens, uint32_t* out_max_chunk) {
  const __m512bh q0 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 16U), _mm512_loadu_ps(q + 0U));
  const __m512bh q1 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 48U), _mm512_loadu_ps(q + 32U));
  const __m512bh q2 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 80U), _mm512_loadu_ps(q + 64U));
  const __m512bh q3 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 112U), _mm512_loadu_ps(q + 96U));
  const __m512 z = _mm512_setzero_ps();

  uint32_t match_count = 0U;
  uint32_t total_tokens = 0U;
  uint32_t max_chunk_idx = 0U;
  uint32_t i = 0U;
  while (i < n) {
    if (i + 3U < n && ids[i].seq_id == seq_id && ids[i + 1U].seq_id == seq_id &&
        ids[i + 2U].seq_id == seq_id && ids[i + 3U].seq_id == seq_id) {
      const uint16_t* v0 = vecs + (size_t)(i + 0U) * 128U;
      const uint16_t* v1 = vecs + (size_t)(i + 1U) * 128U;
      const uint16_t* v2 = vecs + (size_t)(i + 2U) * 128U;
      const uint16_t* v3 = vecs + (size_t)(i + 3U) * 128U;

      __m512 s0 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 0U)));
      __m512 s1 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 0U)));
      __m512 s2 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 0U)));
      __m512 s3 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 0U)));

      s0 = _mm512_dpbf16_ps(s0, q1, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 32U)));
      s1 = _mm512_dpbf16_ps(s1, q1, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 32U)));
      s2 = _mm512_dpbf16_ps(s2, q1, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 32U)));
      s3 = _mm512_dpbf16_ps(s3, q1, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 32U)));

      s0 = _mm512_dpbf16_ps(s0, q2, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 64U)));
      s1 = _mm512_dpbf16_ps(s1, q2, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 64U)));
      s2 = _mm512_dpbf16_ps(s2, q2, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 64U)));
      s3 = _mm512_dpbf16_ps(s3, q2, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 64U)));

      s0 = _mm512_dpbf16_ps(s0, q3, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 96U)));
      s1 = _mm512_dpbf16_ps(s1, q3, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 96U)));
      s2 = _mm512_dpbf16_ps(s2, q3, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 96U)));
      s3 = _mm512_dpbf16_ps(s3, q3, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 96U)));

      __m256 y0 = _mm256_add_ps(
          _mm512_castps512_ps256(s0),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1)));
      __m256 y1 = _mm256_add_ps(
          _mm512_castps512_ps256(s1),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1)));
      __m256 y2 = _mm256_add_ps(
          _mm512_castps512_ps256(s2),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1)));
      __m256 y3 = _mm256_add_ps(
          _mm512_castps512_ps256(s3),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1)));

      __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(y0), _mm256_extractf128_ps(y0, 1));
      __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(y1), _mm256_extractf128_ps(y1, 1));
      __m128 r2 = _mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1));
      __m128 r3 = _mm_add_ps(_mm256_castps256_ps128(y3), _mm256_extractf128_ps(y3, 1));

      _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
      __m128 sums = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
      float sc[4];
      _mm_storeu_ps(sc, sums);

      dst[match_count + 0U].id = ids[i + 0U];
      dst[match_count + 0U].score = sc[0];
      dst[match_count + 0U].slot = eslots[i + 0U];
      dst[match_count + 1U].id = ids[i + 1U];
      dst[match_count + 1U].score = sc[1];
      dst[match_count + 1U].slot = eslots[i + 1U];
      dst[match_count + 2U].id = ids[i + 2U];
      dst[match_count + 2U].score = sc[2];
      dst[match_count + 2U].slot = eslots[i + 2U];
      dst[match_count + 3U].id = ids[i + 3U];
      dst[match_count + 3U].score = sc[3];
      dst[match_count + 3U].slot = eslots[i + 3U];

      match_count += 4U;
      total_tokens += tcs[i] + tcs[i + 1U] + tcs[i + 2U] + tcs[i + 3U];
      for (uint32_t k = 0U; k < 4U; ++k) {
        if (ids[i + k].chunk_idx > max_chunk_idx) max_chunk_idx = ids[i + k].chunk_idx;
      }
      i += 4U;
      continue;
    }
    if (ids[i].seq_id == seq_id) {
      const uint16_t* v = vecs + (size_t)i * 128U;
      __m512 s = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v + 0U)));
      s = _mm512_dpbf16_ps(s, q1, (__m512bh)_mm512_loadu_si512((const void*)(v + 32U)));
      s = _mm512_dpbf16_ps(s, q2, (__m512bh)_mm512_loadu_si512((const void*)(v + 64U)));
      s = _mm512_dpbf16_ps(s, q3, (__m512bh)_mm512_loadu_si512((const void*)(v + 96U)));
      dst[match_count].id = ids[i];
      dst[match_count].score = _mm512_reduce_add_ps(s);
      dst[match_count].slot = eslots[i];
      match_count++;
      total_tokens += tcs[i];
      if (ids[i].chunk_idx > max_chunk_idx) max_chunk_idx = ids[i].chunk_idx;
    }
    ++i;
  }
  *out_total_tokens = total_tokens;
  *out_max_chunk = max_chunk_idx;
  return match_count;
}

/* Q-in-ZMM 4-way batched 128-dim landmark scorer: hoists query_vec[0..127] into
 * 8 ZMM registers once per layer and scores 4 matching pages in parallel,
 * eliminating per-page indirect calls, Q reloads, and horizontal-add stalls. */
__attribute__((target("avx512f"))) static uint32_t score_layer_128_avx512(
    const mf_vkv_page_id_t* ids, const uint32_t* tcs, const float* vecs,
    uint32_t n, uint64_t seq_id, const float* q, mf_cand_t* dst,
    uint32_t* out_total_tokens, uint32_t* out_max_chunk) {
  const __m512 q0 = _mm512_loadu_ps(q + 0U);
  const __m512 q1 = _mm512_loadu_ps(q + 16U);
  const __m512 q2 = _mm512_loadu_ps(q + 32U);
  const __m512 q3 = _mm512_loadu_ps(q + 48U);
  const __m512 q4 = _mm512_loadu_ps(q + 64U);
  const __m512 q5 = _mm512_loadu_ps(q + 80U);
  const __m512 q6 = _mm512_loadu_ps(q + 96U);
  const __m512 q7 = _mm512_loadu_ps(q + 112U);

  uint32_t match_count = 0U;
  uint32_t total_tokens = 0U;
  uint32_t max_chunk_idx = 0U;
  uint32_t i = 0U;
  while (i < n) {
    if (i + 3U < n && ids[i].seq_id == seq_id && ids[i + 1U].seq_id == seq_id &&
        ids[i + 2U].seq_id == seq_id && ids[i + 3U].seq_id == seq_id) {
      if (i + 7U < n) {
        __builtin_prefetch(vecs + (size_t)(i + 4U) * 128U, 0, 1);
        __builtin_prefetch(vecs + (size_t)(i + 5U) * 128U, 0, 1);
        __builtin_prefetch(vecs + (size_t)(i + 6U) * 128U, 0, 1);
        __builtin_prefetch(vecs + (size_t)(i + 7U) * 128U, 0, 1);
      }
      const float* v0 = vecs + (size_t)(i + 0U) * 128U;
      const float* v1 = vecs + (size_t)(i + 1U) * 128U;
      const float* v2 = vecs + (size_t)(i + 2U) * 128U;
      const float* v3 = vecs + (size_t)(i + 3U) * 128U;

      __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(v0 + 0U));
      __m512 a1 = _mm512_mul_ps(q0, _mm512_loadu_ps(v1 + 0U));
      __m512 a2 = _mm512_mul_ps(q0, _mm512_loadu_ps(v2 + 0U));
      __m512 a3 = _mm512_mul_ps(q0, _mm512_loadu_ps(v3 + 0U));

      __m512 b0 = _mm512_mul_ps(q1, _mm512_loadu_ps(v0 + 16U));
      __m512 b1 = _mm512_mul_ps(q1, _mm512_loadu_ps(v1 + 16U));
      __m512 b2 = _mm512_mul_ps(q1, _mm512_loadu_ps(v2 + 16U));
      __m512 b3 = _mm512_mul_ps(q1, _mm512_loadu_ps(v3 + 16U));

      a0 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(v0 + 32U), a0);
      a1 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(v1 + 32U), a1);
      a2 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(v2 + 32U), a2);
      a3 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(v3 + 32U), a3);

      b0 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(v0 + 48U), b0);
      b1 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(v1 + 48U), b1);
      b2 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(v2 + 48U), b2);
      b3 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(v3 + 48U), b3);

      a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(v0 + 64U), a0);
      a1 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(v1 + 64U), a1);
      a2 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(v2 + 64U), a2);
      a3 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(v3 + 64U), a3);

      b0 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(v0 + 80U), b0);
      b1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(v1 + 80U), b1);
      b2 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(v2 + 80U), b2);
      b3 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(v3 + 80U), b3);

      a0 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(v0 + 96U), a0);
      a1 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(v1 + 96U), a1);
      a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(v2 + 96U), a2);
      a3 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(v3 + 96U), a3);

      b0 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(v0 + 112U), b0);
      b1 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(v1 + 112U), b1);
      b2 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(v2 + 112U), b2);
      b3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(v3 + 112U), b3);

      __m512 s0 = _mm512_add_ps(a0, b0);
      __m512 s1 = _mm512_add_ps(a1, b1);
      __m512 s2 = _mm512_add_ps(a2, b2);
      __m512 s3 = _mm512_add_ps(a3, b3);

      __m256 y0 = _mm256_add_ps(
          _mm512_castps512_ps256(s0),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1)));
      __m256 y1 = _mm256_add_ps(
          _mm512_castps512_ps256(s1),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1)));
      __m256 y2 = _mm256_add_ps(
          _mm512_castps512_ps256(s2),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1)));
      __m256 y3 = _mm256_add_ps(
          _mm512_castps512_ps256(s3),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1)));

      __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(y0), _mm256_extractf128_ps(y0, 1));
      __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(y1), _mm256_extractf128_ps(y1, 1));
      __m128 r2 = _mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1));
      __m128 r3 = _mm_add_ps(_mm256_castps256_ps128(y3), _mm256_extractf128_ps(y3, 1));

      _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
      __m128 sums = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
      float sc[4];
      _mm_storeu_ps(sc, sums);

      dst[match_count + 0U].id = ids[i + 0U];
      dst[match_count + 0U].score = sc[0];
      dst[match_count + 1U].id = ids[i + 1U];
      dst[match_count + 1U].score = sc[1];
      dst[match_count + 2U].id = ids[i + 2U];
      dst[match_count + 2U].score = sc[2];
      dst[match_count + 3U].id = ids[i + 3U];
      dst[match_count + 3U].score = sc[3];

      match_count += 4U;
      total_tokens += tcs[i] + tcs[i + 1U] + tcs[i + 2U] + tcs[i + 3U];
      for (uint32_t k = 0U; k < 4U; ++k) {
        if (ids[i + k].chunk_idx > max_chunk_idx) max_chunk_idx = ids[i + k].chunk_idx;
      }
      i += 4U;
      continue;
    }
    if (ids[i].seq_id == seq_id) {
      const float* v = vecs + (size_t)i * 128U;
      __m512 s0 = _mm512_mul_ps(q0, _mm512_loadu_ps(v + 0U));
      __m512 s1 = _mm512_mul_ps(q1, _mm512_loadu_ps(v + 16U));
      __m512 s2 = _mm512_mul_ps(q2, _mm512_loadu_ps(v + 32U));
      __m512 s3 = _mm512_mul_ps(q3, _mm512_loadu_ps(v + 48U));
      s0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(v + 64U), s0);
      s1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(v + 80U), s1);
      s2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(v + 96U), s2);
      s3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(v + 112U), s3);
      dst[match_count].id = ids[i];
      dst[match_count].score = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1),
                                                                  _mm512_add_ps(s2, s3)));
      match_count++;
      total_tokens += tcs[i];
      if (ids[i].chunk_idx > max_chunk_idx) max_chunk_idx = ids[i].chunk_idx;
    }
    ++i;
  }
  *out_total_tokens = total_tokens;
  *out_max_chunk = max_chunk_idx;
  return match_count;
}

__attribute__((target("avx2,fma"))) static float dot_f32_avx2(const float* a,
                                                              const float* b,
                                                              uint32_t n) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  uint32_t i = 0U;
  for (; i + 32U <= n; i += 32U) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0U), _mm256_loadu_ps(b + i + 0U), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8U), _mm256_loadu_ps(b + i + 8U), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16U), _mm256_loadu_ps(b + i + 16U), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24U), _mm256_loadu_ps(b + i + 24U), s3);
  }
  __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  for (; i + 8U <= n; i += 8U) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  }
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 v4 = _mm_add_ps(lo, hi);
  __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
  __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
  float sum = _mm_cvtss_f32(v1);
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}
#endif

typedef float (*mf_dot_f32_fn)(const float*, const float*, uint32_t);

static mf_dot_f32_fn resolve_dot_f32(void) {
  static mf_dot_f32_fn fn = NULL;
  if (fn == NULL) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) {
      fn = dot_f32_avx512;
    } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
      fn = dot_f32_avx2;
    } else {
      fn = dot_f32_scalar;
    }
#else
    fn = dot_f32_scalar;
#endif
  }
  return fn;
}

static inline float dot_f32(const float* a, const float* b, uint32_t n) {
  return resolve_dot_f32()(a, b, n);
}

void mf_kv_sparse_router_opts_init_default(mf_kv_sparse_router_opts_t* out_opts,
                                           uint32_t summary_dim,
                                           uint32_t tokens_per_page) {
  if (out_opts == NULL) return;
  memset(out_opts, 0, sizeof(*out_opts));
  out_opts->summary_dim = (summary_dim > 0U) ? summary_dim : 64U;
  out_opts->tokens_per_page = (tokens_per_page > 0U) ? tokens_per_page : 64U;
  out_opts->sink_pages = 1U;
  out_opts->recent_pages = 2U;
  out_opts->min_sparse_ctx_tokens = 0U; /* inherit from optimal_config */
  out_opts->max_indexed_pages = MF_SPARSE_DEFAULT_MAX_PAGES;
}

static int ensure_fallback_landmarks(mf_kv_sparse_router_t* r) {
  if (r->landmarks != NULL) return 0;
  r->landmarks = (float*)calloc((size_t)r->max_pages * (size_t)r->summary_dim,
                                sizeof(float));
  return (r->landmarks != NULL) ? 0 : -1;
}

static inline mf_layer_seq_slice_t* layer_dense_find_slice(
    mf_layer_dense_t* dl, uint64_t seq_id) {
  for (uint32_t i = 0U; i < dl->num_slices; ++i) {
    if (dl->slices[i].seq_id == seq_id) return &dl->slices[i];
  }
  return NULL;
}

static void layer_dense_track_append(mf_layer_dense_t* dl, uint32_t pos,
                                     mf_vkv_page_id_t id,
                                     uint32_t token_count) {
  mf_layer_seq_slice_t* s = layer_dense_find_slice(dl, id.seq_id);
  if (s != NULL) {
    s->count++;
    s->total_tokens += token_count;
    if (id.chunk_idx > s->max_chunk_idx) s->max_chunk_idx = id.chunk_idx;
    if (s->usable) {
      if (s->extra_count == 0U && pos == s->dense_first + s->dense_len &&
          id.chunk_idx == s->dense_len) {
        s->dense_len++;
      } else if (s->extra_count < MF_SPARSE_MAX_SEQ_EXTRAS) {
        s->extra_pos[s->extra_count++] = pos;
      } else {
        s->usable = 0U;
      }
    }
    return;
  }
  if (dl->num_slices < MF_SPARSE_MAX_SEQ_SLICES) {
    s = &dl->slices[dl->num_slices++];
    memset(s, 0, sizeof(*s));
    s->seq_id = id.seq_id;
    s->count = 1U;
    s->total_tokens = token_count;
    s->max_chunk_idx = id.chunk_idx;
    if (id.chunk_idx == 0U) {
      s->dense_first = pos;
      s->dense_len = 1U;
      s->usable = 1U;
    } else {
      s->extra_pos[0] = pos;
      s->extra_count = 1U;
      s->usable = 1U;
    }
  }
}

static void layer_dense_rebuild_slices(mf_layer_dense_t* dl) {
  dl->num_slices = 0U;
  for (uint32_t i = 0U; i < dl->count; ++i) {
    layer_dense_track_append(dl, i, dl->ids[i], dl->token_counts[i]);
  }
}

static void* realloc_aligned64(void* old_ptr, size_t old_bytes, size_t new_bytes) {
  void* p = NULL;
  if (posix_memalign(&p, 64U, new_bytes) != 0 || p == NULL) return NULL;
  if (old_ptr != NULL && old_bytes > 0U) {
    memcpy(p, old_ptr, (old_bytes < new_bytes) ? old_bytes : new_bytes);
  }
  free(old_ptr);
  return p;
}

static int layer_dense_append(mf_layer_dense_t* dl, uint32_t dim, int keep_u8,
                              int keep_bf16, int keep_f32, uint32_t entry_slot,
                              mf_vkv_page_id_t id, uint32_t token_count,
                              const float* vec, uint32_t* out_pos) {
  if (dl->count >= dl->cap) {
    uint32_t new_cap = (dl->cap > 0U) ? (dl->cap * 2U) : 256U;
    mf_vkv_page_id_t* n_ids =
        (mf_vkv_page_id_t*)realloc(dl->ids, (size_t)new_cap * sizeof(*n_ids));
    if (n_ids == NULL) return -1;
    dl->ids = n_ids;
    uint32_t* n_tc =
        (uint32_t*)realloc(dl->token_counts, (size_t)new_cap * sizeof(*n_tc));
    if (n_tc == NULL) return -1;
    dl->token_counts = n_tc;
    uint32_t* n_es =
        (uint32_t*)realloc(dl->entry_slots, (size_t)new_cap * sizeof(*n_es));
    if (n_es == NULL) return -1;
    dl->entry_slots = n_es;
    if (keep_u8) {
      uint8_t* n_u8 = (uint8_t*)realloc_aligned64(
          dl->vecs_u8, (size_t)dl->count * (size_t)dim * sizeof(uint8_t),
          (size_t)new_cap * (size_t)dim * sizeof(uint8_t));
      if (n_u8 == NULL) return -1;
      dl->vecs_u8 = n_u8;
      float* n_sc = (float*)realloc_aligned64(
          dl->vec_scales, (size_t)dl->count * sizeof(float),
          (size_t)new_cap * sizeof(float));
      if (n_sc == NULL) return -1;
      dl->vec_scales = n_sc;
      const uint32_t old_sb_cap = dl->sb_cap;
      const uint32_t new_sb_cap = new_cap >> MF_SB_SHIFT;
      if (new_sb_cap > old_sb_cap) {
        uint8_t* n_sbc = (uint8_t*)realloc_aligned64(
            dl->sb_cent_u8, (size_t)old_sb_cap * (size_t)dim * sizeof(uint8_t),
            (size_t)new_sb_cap * (size_t)dim * sizeof(uint8_t));
        if (n_sbc == NULL) return -1;
        dl->sb_cent_u8 = n_sbc;
        float* n_sbs = (float*)realloc_aligned64(
            dl->sb_cent_scale, (size_t)old_sb_cap * sizeof(float),
            (size_t)new_sb_cap * sizeof(float));
        if (n_sbs == NULL) return -1;
        dl->sb_cent_scale = n_sbs;
        float* n_sbr = (float*)realloc_aligned64(
            dl->sb_radius, (size_t)old_sb_cap * sizeof(float),
            (size_t)new_sb_cap * sizeof(float));
        if (n_sbr == NULL) return -1;
        dl->sb_radius = n_sbr;
        float* n_sbu = (float*)realloc_aligned64(
            dl->sb_ub_scratch, (size_t)old_sb_cap * sizeof(float),
            (size_t)new_sb_cap * sizeof(float));
        if (n_sbu == NULL) return -1;
        dl->sb_ub_scratch = n_sbu;
        uint8_t* n_sbd = (uint8_t*)realloc(dl->sb_dirty, (size_t)new_sb_cap);
        if (n_sbd == NULL) return -1;
        memset(n_sbd + old_sb_cap, 1, (size_t)(new_sb_cap - old_sb_cap));
        dl->sb_dirty = n_sbd;
        dl->sb_cap = new_sb_cap;
        const uint32_t old_mb_cap = dl->mb_cap;
        const uint32_t new_mb_cap = new_sb_cap >> MF_MB_SHIFT;
        if (new_mb_cap > old_mb_cap) {
          uint8_t* n_mbc = (uint8_t*)realloc_aligned64(
              dl->mb_cent_u8, (size_t)old_mb_cap * (size_t)dim * sizeof(uint8_t),
              (size_t)new_mb_cap * (size_t)dim * sizeof(uint8_t));
          if (n_mbc == NULL) return -1;
          dl->mb_cent_u8 = n_mbc;
          float* n_mbs = (float*)realloc_aligned64(
              dl->mb_cent_scale, (size_t)old_mb_cap * sizeof(float),
              (size_t)new_mb_cap * sizeof(float));
          if (n_mbs == NULL) return -1;
          dl->mb_cent_scale = n_mbs;
          float* n_mbr = (float*)realloc_aligned64(
              dl->mb_radius, (size_t)old_mb_cap * sizeof(float),
              (size_t)new_mb_cap * sizeof(float));
          if (n_mbr == NULL) return -1;
          dl->mb_radius = n_mbr;
          float* n_mbu = (float*)realloc_aligned64(
              dl->mb_ub_scratch, (size_t)old_mb_cap * sizeof(float),
              (size_t)new_mb_cap * sizeof(float));
          if (n_mbu == NULL) return -1;
          dl->mb_ub_scratch = n_mbu;
          uint8_t* n_mbd = (uint8_t*)realloc(dl->mb_dirty, (size_t)new_mb_cap);
          if (n_mbd == NULL) return -1;
          memset(n_mbd + old_mb_cap, 1, (size_t)(new_mb_cap - old_mb_cap));
          dl->mb_dirty = n_mbd;
          dl->mb_cap = new_mb_cap;
        }
      }
    }
    if (keep_bf16) {
      uint16_t* n_bf16 = (uint16_t*)realloc_aligned64(
          dl->vecs_bf16, (size_t)dl->count * (size_t)dim * sizeof(uint16_t),
          (size_t)new_cap * (size_t)dim * sizeof(uint16_t));
      if (n_bf16 == NULL) return -1;
      dl->vecs_bf16 = n_bf16;
    }
    if (keep_f32) {
      float* n_vecs = (float*)realloc_aligned64(
          dl->vecs, (size_t)dl->count * (size_t)dim * sizeof(float),
          (size_t)new_cap * (size_t)dim * sizeof(float));
      if (n_vecs == NULL) return -1;
      dl->vecs = n_vecs;
    }
    dl->cap = new_cap;
  }
  uint32_t pos = dl->count++;
  dl->ids[pos] = id;
  dl->token_counts[pos] = token_count;
  dl->entry_slots[pos] = entry_slot;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (keep_u8) {
    pack_f32_to_u8_128_avx512(dl->vecs_u8 + (size_t)pos * (size_t)dim,
                              &dl->vec_scales[pos], vec);
    if (dl->sb_dirty != NULL) {
      const uint32_t sb = pos >> MF_SB_SHIFT;
      dl->sb_dirty[sb] = 1U;
      if (dl->mb_dirty != NULL && (sb >> MF_MB_SHIFT) < dl->mb_cap) {
        dl->mb_dirty[sb >> MF_MB_SHIFT] = 1U;
      }
      if ((pos & (MF_SB_PAGES - 1U)) == (MF_SB_PAGES - 1U) && sb < dl->sb_cap) {
        build_superblock_ball_128_avx512(dl, sb);
        const uint32_t mb = pos >> MF_MB_PAGE_SHIFT;
        if ((pos & (MF_MB_PAGES - 1U)) == (MF_MB_PAGES - 1U) &&
            dl->mb_dirty != NULL && mb < dl->mb_cap) {
          build_megaball_128_avx512(dl, mb);
        }
      }
    }
  }
  if (keep_bf16) {
    pack_f32_to_bf16_128_avx512(dl->vecs_bf16 + (size_t)pos * (size_t)dim, vec);
  }
#else
  (void)keep_u8;
  (void)keep_bf16;
#endif
  if (keep_f32) {
    memcpy(dl->vecs + (size_t)pos * (size_t)dim, vec, (size_t)dim * sizeof(float));
  }
  layer_dense_track_append(dl, pos, id, token_count);
  if (out_pos != NULL) *out_pos = pos;
  return 0;
}

int mf_kv_sparse_router_create(const mf_kv_sparse_router_opts_t* opts,
                               const mf_kv_pager_t* pager,
                               mf_kv_sparse_router_t** out_router) {
  if (opts == NULL || out_router == NULL || opts->summary_dim == 0U ||
      opts->summary_dim > 4096U) {
    return MF_KV_ERR_INVALID_ARG;
  }
  *out_router = NULL;

  mf_kv_sparse_router_t* r = (mf_kv_sparse_router_t*)calloc(1U, sizeof(*r));
  if (r == NULL) return MF_KV_ERR_NOMEM;

  r->summary_dim = opts->summary_dim;
  r->tokens_per_page = (opts->tokens_per_page > 0U) ? opts->tokens_per_page : 64U;
  r->sink_pages = opts->sink_pages;
  r->recent_pages = opts->recent_pages;
  r->max_pages = (opts->max_indexed_pages > 0U) ? opts->max_indexed_pages
                                                : MF_SPARSE_DEFAULT_MAX_PAGES;
  r->pages_mask = ((r->max_pages & (r->max_pages - 1U)) == 0U)
                      ? (r->max_pages - 1U)
                      : 0U;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  r->use_bf16 = (r->summary_dim == 128U && __builtin_cpu_supports("avx512bf16") &&
                 __builtin_cpu_supports("avx512f"))
                    ? 1
                    : 0;
  r->use_vnni = (r->summary_dim == 128U && __builtin_cpu_supports("avx512vnni") &&
                 __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512f"))
                    ? 1
                    : 0;
#else
  r->use_bf16 = 0;
  r->use_vnni = 0;
#endif

  if (opts->min_sparse_ctx_tokens > 0U) {
    r->min_sparse_ctx_tokens = opts->min_sparse_ctx_tokens;
  } else if (pager != NULL) {
    const mf_nvme_optimal_config_v1* cfg = mf_kv_pager_get_config(pager);
    r->min_sparse_ctx_tokens =
        (cfg != NULL && cfg->min_sparse_ctx_tokens > 0U)
            ? cfg->min_sparse_ctx_tokens
            : 8192U;
  } else {
    r->min_sparse_ctx_tokens = 8192U;
  }

  r->entries =
      (mf_landmark_entry_t*)calloc(r->max_pages, sizeof(mf_landmark_entry_t));
  /* Lazy-allocate r->landmarks only if layer_id >= MF_SPARSE_FAST_LAYERS is ever used,
   * avoiding 128 MiB of unused RAM and ~26K cold OS page faults on 60.5K ingest. */
  r->landmarks = NULL;
  if (r->entries == NULL) {
    free(r);
    return MF_KV_ERR_NOMEM;
  }

  *out_router = r;
  return MF_KV_OK;
}

void mf_kv_sparse_router_set_approx_scores(mf_kv_sparse_router_t* router,
                                           int enable) {
  if (router == NULL) return;
  router->approx_scores = enable ? 1 : 0;
}

void mf_kv_sparse_router_destroy(mf_kv_sparse_router_t* router) {
  if (router == NULL) return;
  for (uint32_t l = 0U; l < MF_SPARSE_FAST_LAYERS; ++l) {
    free(router->layers[l].mb_dirty);
    free(router->layers[l].mb_ub_scratch);
    free(router->layers[l].mb_radius);
    free(router->layers[l].mb_cent_scale);
    free(router->layers[l].mb_cent_u8);
    free(router->layers[l].sb_dirty);
    free(router->layers[l].sb_ub_scratch);
    free(router->layers[l].sb_radius);
    free(router->layers[l].sb_cent_scale);
    free(router->layers[l].sb_cent_u8);
    free(router->layers[l].vec_scales);
    free(router->layers[l].vecs_u8);
    free(router->layers[l].vecs_bf16);
    free(router->layers[l].vecs);
    free(router->layers[l].entry_slots);
    free(router->layers[l].token_counts);
    free(router->layers[l].ids);
  }
  free(router->scratch_mand);
  free(router->scratch_all);
  free(router->landmarks);
  free(router->entries);
  free(router);
}

int mf_kv_sparse_router_register_page(mf_kv_sparse_router_t* router,
                                      mf_vkv_page_id_t page_id,
                                      const float* landmark_vec,
                                      uint32_t token_count) {
  if (router == NULL || landmark_vec == NULL) return MF_KV_ERR_INVALID_ARG;

  const uint32_t tc = (token_count > 0U) ? token_count : router->tokens_per_page;
  const uint32_t cap = router->max_pages;
  const uint32_t mask = router->pages_mask;
  uint32_t idx = mask ? (page_hash(page_id) & mask) : (page_hash(page_id) % cap);
  int first_free = -1;
  const int keep_u8 = (router->use_vnni && router->approx_scores) ? 1 : 0;
  const int keep_bf16 = (router->use_bf16 && !keep_u8) ? 1 : 0;
  const int keep_f32 = (!keep_u8 && (!router->use_bf16 || !router->approx_scores)) ? 1 : 0;
  for (uint32_t step = 0U; step < cap; ++step) {
    uint8_t occ = router->entries[idx].occupied;
    if (occ == MF_LM_LIVE) {
      if (page_id_eq(router->entries[idx].id, page_id)) {
        router->entries[idx].token_count = tc;
        if (page_id.layer_id < MF_SPARSE_FAST_LAYERS) {
          mf_layer_dense_t* dl = &router->layers[page_id.layer_id];
          uint32_t dp = router->entries[idx].dense_pos;
          if (dp < dl->count) {
            const uint32_t old_tc = dl->token_counts[dp];
            dl->token_counts[dp] = tc;
            mf_layer_seq_slice_t* s = layer_dense_find_slice(dl, page_id.seq_id);
            if (s != NULL) {
              s->total_tokens = s->total_tokens - old_tc + tc;
            }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (keep_u8 && dl->vecs_u8 != NULL && dl->vec_scales != NULL) {
              pack_f32_to_u8_128_avx512(
                  dl->vecs_u8 + (size_t)dp * (size_t)router->summary_dim,
                  &dl->vec_scales[dp], landmark_vec);
              if (dl->sb_dirty != NULL && (dp >> MF_SB_SHIFT) < dl->sb_cap) {
                dl->sb_dirty[dp >> MF_SB_SHIFT] = 1U;
              }
              if (dl->mb_dirty != NULL && (dp >> MF_MB_PAGE_SHIFT) < dl->mb_cap) {
                dl->mb_dirty[dp >> MF_MB_PAGE_SHIFT] = 1U;
              }
            }
            if (keep_bf16 && dl->vecs_bf16 != NULL) {
              pack_f32_to_bf16_128_avx512(
                  dl->vecs_bf16 + (size_t)dp * (size_t)router->summary_dim,
                  landmark_vec);
            }
#endif
            if (keep_f32 && dl->vecs != NULL) {
              memcpy(dl->vecs + (size_t)dp * (size_t)router->summary_dim,
                     landmark_vec, (size_t)router->summary_dim * sizeof(float));
            }
          }
        } else if (router->landmarks != NULL) {
          memcpy(router->landmarks + (size_t)idx * (size_t)router->summary_dim,
                 landmark_vec, (size_t)router->summary_dim * sizeof(float));
        }
        return MF_KV_OK;
      }
    } else if (occ == MF_LM_TOMBSTONE) {
      if (first_free < 0) first_free = (int)idx;
      /* Keep probing past tombstones so existing colliding entries are updated in-place. */
    } else {
      if (first_free < 0) first_free = (int)idx;
      break;
    }
    idx = mask ? ((idx + 1U) & mask) : ((idx + 1U == cap) ? 0U : (idx + 1U));
  }
  if (first_free < 0) return MF_KV_ERR_QUOTA;

  uint32_t slot = (uint32_t)first_free;
  uint32_t dense_pos = UINT32_MAX;
  if (page_id.layer_id < MF_SPARSE_FAST_LAYERS) {
    if (layer_dense_append(&router->layers[page_id.layer_id], router->summary_dim,
                           keep_u8, keep_bf16, keep_f32, slot, page_id, tc,
                           landmark_vec, &dense_pos) != 0) {
      return MF_KV_ERR_NOMEM;
    }
  } else {
    if (ensure_fallback_landmarks(router) != 0) {
      return MF_KV_ERR_NOMEM;
    }
    memcpy(router->landmarks + (size_t)slot * (size_t)router->summary_dim,
           landmark_vec, (size_t)router->summary_dim * sizeof(float));
  }
  router->entries[slot].id = page_id;
  router->entries[slot].token_count = tc;
  router->entries[slot].dense_pos = dense_pos;
  router->entries[slot].occupied = MF_LM_LIVE;
  router->indexed_pages++;
  return MF_KV_OK;
}

uint32_t mf_kv_sparse_router_free_sequence(mf_kv_sparse_router_t* router,
                                           uint64_t seq_id) {
  if (router == NULL) return 0U;
  uint32_t freed = 0U;
  const uint32_t dim = router->summary_dim;
  for (uint32_t l = 0U; l < MF_SPARSE_FAST_LAYERS; ++l) {
    mf_layer_dense_t* dl = &router->layers[l];
    if (dl->count == 0U) continue;
    uint32_t w = 0U;
    for (uint32_t i = 0U; i < dl->count; ++i) {
      const uint32_t slot = dl->entry_slots[i];
      if (dl->ids[i].seq_id == seq_id) {
        if (slot < router->max_pages && router->entries[slot].occupied == MF_LM_LIVE) {
          memset(&router->entries[slot], 0, sizeof(router->entries[slot]));
          router->entries[slot].occupied = MF_LM_TOMBSTONE;
          if (router->indexed_pages > 0U) router->indexed_pages--;
          freed++;
        }
        continue;
      }
      if (w != i) {
        dl->ids[w] = dl->ids[i];
        dl->token_counts[w] = dl->token_counts[i];
        dl->entry_slots[w] = slot;
        if (dl->vecs_u8 != NULL) {
          memcpy(dl->vecs_u8 + (size_t)w * (size_t)dim,
                 dl->vecs_u8 + (size_t)i * (size_t)dim,
                 (size_t)dim * sizeof(uint8_t));
        }
        if (dl->vec_scales != NULL) {
          dl->vec_scales[w] = dl->vec_scales[i];
        }
        if (dl->vecs_bf16 != NULL) {
          memcpy(dl->vecs_bf16 + (size_t)w * (size_t)dim,
                 dl->vecs_bf16 + (size_t)i * (size_t)dim,
                 (size_t)dim * sizeof(uint16_t));
        }
        if (dl->vecs != NULL) {
          memcpy(dl->vecs + (size_t)w * (size_t)dim,
                 dl->vecs + (size_t)i * (size_t)dim,
                 (size_t)dim * sizeof(float));
        }
        if (slot < router->max_pages) {
          router->entries[slot].dense_pos = w;
        }
      }
      w++;
    }
    if (w != dl->count) {
      dl->count = w;
      if (dl->sb_dirty != NULL && dl->sb_cap > 0U) {
        memset(dl->sb_dirty, 1, dl->sb_cap);
      }
      if (dl->mb_dirty != NULL && dl->mb_cap > 0U) {
        memset(dl->mb_dirty, 1, dl->mb_cap);
      }
      layer_dense_rebuild_slices(dl);
    }
  }
  if (router->landmarks != NULL) {
    for (uint32_t i = 0U; i < router->max_pages; ++i) {
      if (router->entries[i].occupied == MF_LM_LIVE &&
          router->entries[i].id.seq_id == seq_id &&
          router->entries[i].id.layer_id >= MF_SPARSE_FAST_LAYERS) {
        memset(&router->entries[i], 0, sizeof(router->entries[i]));
        router->entries[i].occupied = MF_LM_TOMBSTONE;
        if (router->indexed_pages > 0U) router->indexed_pages--;
        freed++;
      }
    }
  }
  if (router->indexed_pages == 0U) {
    memset(router->entries, 0,
           (size_t)router->max_pages * sizeof(mf_landmark_entry_t));
  }
  return freed;
}

uint32_t mf_kv_sparse_router_truncate_layer(mf_kv_sparse_router_t* router,
                                            uint64_t seq_id,
                                            uint32_t layer_id,
                                            uint32_t keep_chunks) {
  if (router == NULL) return 0U;
  uint32_t freed = 0U;
  if (layer_id < MF_SPARSE_FAST_LAYERS) {
    mf_layer_dense_t* dl = &router->layers[layer_id];
    const uint32_t dim = router->summary_dim;
    uint32_t w = 0U;
    for (uint32_t i = 0U; i < dl->count; ++i) {
      mf_vkv_page_id_t id = dl->ids[i];
      const uint32_t slot = dl->entry_slots[i];
      if (id.seq_id == seq_id && id.chunk_idx >= keep_chunks) {
        if (slot < router->max_pages && router->entries[slot].occupied == MF_LM_LIVE) {
          memset(&router->entries[slot], 0, sizeof(router->entries[slot]));
          router->entries[slot].occupied = MF_LM_TOMBSTONE;
          if (router->indexed_pages > 0U) router->indexed_pages--;
          freed++;
        }
        continue;
      }
      if (w != i) {
        dl->ids[w] = id;
        dl->token_counts[w] = dl->token_counts[i];
        dl->entry_slots[w] = slot;
        if (dl->vecs_u8 != NULL) {
          memcpy(dl->vecs_u8 + (size_t)w * (size_t)dim,
                 dl->vecs_u8 + (size_t)i * (size_t)dim,
                 (size_t)dim * sizeof(uint8_t));
        }
        if (dl->vec_scales != NULL) {
          dl->vec_scales[w] = dl->vec_scales[i];
        }
        if (dl->vecs_bf16 != NULL) {
          memcpy(dl->vecs_bf16 + (size_t)w * (size_t)dim,
                 dl->vecs_bf16 + (size_t)i * (size_t)dim,
                 (size_t)dim * sizeof(uint16_t));
        }
        if (dl->vecs != NULL) {
          memcpy(dl->vecs + (size_t)w * (size_t)dim,
                 dl->vecs + (size_t)i * (size_t)dim,
                 (size_t)dim * sizeof(float));
        }
        if (slot < router->max_pages) {
          router->entries[slot].dense_pos = w;
        }
      }
      w++;
    }
    if (w != dl->count) {
      dl->count = w;
      if (dl->sb_dirty != NULL && dl->sb_cap > 0U) {
        memset(dl->sb_dirty, 1, dl->sb_cap);
      }
      if (dl->mb_dirty != NULL && dl->mb_cap > 0U) {
        memset(dl->mb_dirty, 1, dl->mb_cap);
      }
      layer_dense_rebuild_slices(dl);
    }
  } else {
    for (uint32_t i = 0U; i < router->max_pages; ++i) {
      if (router->entries[i].occupied == MF_LM_LIVE &&
          router->entries[i].id.seq_id == seq_id &&
          router->entries[i].id.layer_id == layer_id &&
          router->entries[i].id.chunk_idx >= keep_chunks) {
        memset(&router->entries[i], 0, sizeof(router->entries[i]));
        router->entries[i].occupied = MF_LM_TOMBSTONE;
        if (router->indexed_pages > 0U) router->indexed_pages--;
        freed++;
      }
    }
  }
  if (router->indexed_pages == 0U) {
    memset(router->entries, 0,
           (size_t)router->max_pages * sizeof(mf_landmark_entry_t));
  }
  return freed;
}

static int ensure_router_scratch(mf_kv_sparse_router_t* r, uint32_t need) {
  if (need <= r->scratch_cap) return 0;
  uint32_t cap = (r->scratch_cap > 0U) ? r->scratch_cap : 1024U;
  while (cap < need) cap *= 2U;
  mf_cand_t* a = (mf_cand_t*)realloc(r->scratch_all, (size_t)cap * sizeof(mf_cand_t));
  if (a == NULL) return -1;
  r->scratch_all = a;
  mf_cand_t* m = (mf_cand_t*)realloc(r->scratch_mand, (size_t)cap * sizeof(mf_cand_t));
  if (m == NULL) return -1;
  r->scratch_mand = m;
  r->scratch_cap = cap;
  return 0;
}

static int cmp_cand_chunk_asc(const void* a, const void* b) {
  const mf_cand_t* ca = (const mf_cand_t*)a;
  const mf_cand_t* cb = (const mf_cand_t*)b;
  if (ca->id.chunk_idx < cb->id.chunk_idx) return -1;
  if (ca->id.chunk_idx > cb->id.chunk_idx) return 1;
  return 0;
}

static inline int cand_better(mf_cand_t a, mf_cand_t b) {
  if (a.score != b.score) return a.score > b.score;
  return a.id.chunk_idx < b.id.chunk_idx;
}

static inline void topk_min_heap_push(mf_cand_t* out_top, uint32_t* io_hsz,
                                      uint32_t k, float* io_min_sc,
                                      mf_cand_t c) {
  uint32_t hsz = *io_hsz;
  if (hsz < k) {
    uint32_t pos = hsz++;
    out_top[pos] = c;
    while (pos > 0U) {
      uint32_t par = (pos - 1U) >> 1U;
      if (cand_better(out_top[par], out_top[pos])) {
        mf_cand_t tmp = out_top[par];
        out_top[par] = out_top[pos];
        out_top[pos] = tmp;
        pos = par;
      } else {
        break;
      }
    }
    *io_hsz = hsz;
    if (hsz == k) *io_min_sc = out_top[0].score;
  } else if (c.score > *io_min_sc ||
             (c.score == *io_min_sc && c.id.chunk_idx < out_top[0].id.chunk_idx)) {
    out_top[0] = c;
    uint32_t pos = 0U;
    for (;;) {
      uint32_t l = (pos << 1U) + 1U;
      if (l >= k) break;
      uint32_t r = l + 1U;
      uint32_t worst = (r < k && cand_better(out_top[l], out_top[r])) ? r : l;
      if (cand_better(out_top[pos], out_top[worst])) {
        mf_cand_t tmp = out_top[pos];
        out_top[pos] = out_top[worst];
        out_top[worst] = tmp;
        pos = worst;
      } else {
        break;
      }
    }
    *io_min_sc = out_top[0].score;
  }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
typedef struct mf_fast_cand_s {
  uint32_t chunk_idx;
  float score;
} mf_fast_cand_t;

static inline int fcand_better(mf_fast_cand_t a, mf_fast_cand_t b) {
  if (a.score != b.score) return a.score > b.score;
  return a.chunk_idx < b.chunk_idx;
}

static inline void sort_fcands_score_desc(mf_fast_cand_t* arr, uint32_t n) {
  for (uint32_t i = 1U; i < n; ++i) {
    mf_fast_cand_t v = arr[i];
    uint32_t j = i;
    while (j > 0U && fcand_better(v, arr[j - 1U])) {
      arr[j] = arr[j - 1U];
      --j;
    }
    arr[j] = v;
  }
}

static inline void fast_topk_min_heap_push(mf_fast_cand_t* out_top,
                                           uint32_t* io_hsz, uint32_t k,
                                           float* io_min_sc, mf_fast_cand_t c) {
  uint32_t hsz = *io_hsz;
  if (hsz < k) {
    uint32_t pos = hsz++;
    out_top[pos] = c;
    while (pos > 0U) {
      uint32_t par = (pos - 1U) >> 1U;
      if (fcand_better(out_top[par], out_top[pos])) {
        mf_fast_cand_t tmp = out_top[par];
        out_top[par] = out_top[pos];
        out_top[pos] = tmp;
        pos = par;
      } else {
        break;
      }
    }
    *io_hsz = hsz;
    if (hsz == k) *io_min_sc = out_top[0].score;
  } else if (c.score > *io_min_sc ||
             (c.score == *io_min_sc && c.chunk_idx < out_top[0].chunk_idx)) {
    out_top[0] = c;
    uint32_t pos = 0U;
    for (;;) {
      uint32_t l = (pos << 1U) + 1U;
      if (l >= k) break;
      uint32_t r = l + 1U;
      uint32_t worst = (r < k && fcand_better(out_top[l], out_top[r])) ? r : l;
      if (fcand_better(out_top[pos], out_top[worst])) {
        mf_fast_cand_t tmp = out_top[pos];
        out_top[pos] = out_top[worst];
        out_top[worst] = tmp;
        pos = worst;
      } else {
        break;
      }
    }
    *io_min_sc = out_top[0].score;
  }
}

/* Zero-metadata-scan contiguous AVX-512 BF16 (vdpbf16ps) + SIMD v_min gate + inline
 * 8-byte compact top-K min-heap over a per-sequence contiguous dense slice: touches
 * ONLY 64B-aligned vecs_bf16[] for the active tenant's middle pages. */
__attribute__((target("avx512bf16,avx512f"))) static uint32_t
score_and_select_128_bf16_slice_avx512(
    const mf_layer_dense_t* dl, const mf_layer_seq_slice_t* sl, uint32_t layer_id,
    const float* q, uint32_t sink_end, uint32_t recent_start, uint32_t want_total,
    mf_vkv_page_id_t* out_mand, uint32_t* out_n_mand, mf_fast_cand_t* out_top) {
  const __m512bh q0 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 16U), _mm512_loadu_ps(q + 0U));
  const __m512bh q1 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 48U), _mm512_loadu_ps(q + 32U));
  const __m512bh q2 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 80U), _mm512_loadu_ps(q + 64U));
  const __m512bh q3 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 112U), _mm512_loadu_ps(q + 96U));
  const __m512 z = _mm512_setzero_ps();

  const uint64_t seq_id = sl->seq_id;
  const uint32_t dlen = sl->dense_len;
  const uint16_t* base_vecs = dl->vecs_bf16 + (size_t)sl->dense_first * 128U;

  uint32_t n_mand = 0U;
  const uint32_t s_end = (sink_end < dlen) ? sink_end : dlen;
  for (uint32_t c = 0U; c < s_end && n_mand < MF_SPARSE_MAX_SELECTED; ++c) {
    out_mand[n_mand].seq_id = seq_id;
    out_mand[n_mand].layer_id = layer_id;
    out_mand[n_mand].chunk_idx = c;
    n_mand++;
  }
  const uint32_t r_beg = (recent_start > s_end) ? recent_start : s_end;
  for (uint32_t c = r_beg; c < dlen && n_mand < MF_SPARSE_MAX_SELECTED; ++c) {
    out_mand[n_mand].seq_id = seq_id;
    out_mand[n_mand].layer_id = layer_id;
    out_mand[n_mand].chunk_idx = c;
    n_mand++;
  }

  uint32_t hsz = 0U;
  float min_sc = -INFINITY;
  __m128 v_min = _mm_set1_ps(min_sc);

  const uint32_t mid_end = (recent_start < dlen) ? recent_start : dlen;
  if (want_total > 0U && s_end < mid_end) {
    uint32_t c = s_end;
    const uint16_t* vp = base_vecs + (size_t)c * 128U;
    for (; c + 3U < mid_end; c += 4U, vp += 512U) {
      __m512 s0 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_load_si512((const void*)(vp + 0U)));
      __m512 s1 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_load_si512((const void*)(vp + 128U)));
      __m512 s2 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_load_si512((const void*)(vp + 256U)));
      __m512 s3 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_load_si512((const void*)(vp + 384U)));

      s0 = _mm512_dpbf16_ps(s0, q1, (__m512bh)_mm512_load_si512((const void*)(vp + 32U)));
      s1 = _mm512_dpbf16_ps(s1, q1, (__m512bh)_mm512_load_si512((const void*)(vp + 160U)));
      s2 = _mm512_dpbf16_ps(s2, q1, (__m512bh)_mm512_load_si512((const void*)(vp + 288U)));
      s3 = _mm512_dpbf16_ps(s3, q1, (__m512bh)_mm512_load_si512((const void*)(vp + 416U)));

      s0 = _mm512_dpbf16_ps(s0, q2, (__m512bh)_mm512_load_si512((const void*)(vp + 64U)));
      s1 = _mm512_dpbf16_ps(s1, q2, (__m512bh)_mm512_load_si512((const void*)(vp + 192U)));
      s2 = _mm512_dpbf16_ps(s2, q2, (__m512bh)_mm512_load_si512((const void*)(vp + 320U)));
      s3 = _mm512_dpbf16_ps(s3, q2, (__m512bh)_mm512_load_si512((const void*)(vp + 448U)));

      s0 = _mm512_dpbf16_ps(s0, q3, (__m512bh)_mm512_load_si512((const void*)(vp + 96U)));
      s1 = _mm512_dpbf16_ps(s1, q3, (__m512bh)_mm512_load_si512((const void*)(vp + 224U)));
      s2 = _mm512_dpbf16_ps(s2, q3, (__m512bh)_mm512_load_si512((const void*)(vp + 352U)));
      s3 = _mm512_dpbf16_ps(s3, q3, (__m512bh)_mm512_load_si512((const void*)(vp + 480U)));

      __m256 y0 = _mm256_add_ps(
          _mm512_castps512_ps256(s0),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1)));
      __m256 y1 = _mm256_add_ps(
          _mm512_castps512_ps256(s1),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1)));
      __m256 y2 = _mm256_add_ps(
          _mm512_castps512_ps256(s2),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1)));
      __m256 y3 = _mm256_add_ps(
          _mm512_castps512_ps256(s3),
          _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1)));

      __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(y0), _mm256_extractf128_ps(y0, 1));
      __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(y1), _mm256_extractf128_ps(y1, 1));
      __m128 r2 = _mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1));
      __m128 r3 = _mm_add_ps(_mm256_castps256_ps128(y3), _mm256_extractf128_ps(y3, 1));

      _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
      __m128 sums = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
      const int mask = (hsz < want_total) ? 0xF : _mm_movemask_ps(_mm_cmpgt_ps(sums, v_min));
      if (__builtin_expect(mask != 0, 0)) {
        float sc[4];
        _mm_storeu_ps(sc, sums);
        for (uint32_t j = 0U; j < 4U; ++j) {
          if (mask & (1 << j)) {
            mf_fast_cand_t cand = {c + j, sc[j]};
            fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
          }
        }
        v_min = _mm_set1_ps(min_sc);
      }
    }
    for (; c < mid_end; ++c, vp += 128U) {
      __m512 s = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_load_si512((const void*)(vp + 0U)));
      s = _mm512_dpbf16_ps(s, q1, (__m512bh)_mm512_load_si512((const void*)(vp + 32U)));
      s = _mm512_dpbf16_ps(s, q2, (__m512bh)_mm512_load_si512((const void*)(vp + 64U)));
      s = _mm512_dpbf16_ps(s, q3, (__m512bh)_mm512_load_si512((const void*)(vp + 96U)));
      mf_fast_cand_t cand = {c, _mm512_reduce_add_ps(s)};
      fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
    }
  }

  for (uint32_t e = 0U; e < sl->extra_count; ++e) {
    const uint32_t pos = sl->extra_pos[e];
    const mf_vkv_page_id_t pid = dl->ids[pos];
    if (pid.chunk_idx < sink_end || pid.chunk_idx >= recent_start) {
      if (n_mand < MF_SPARSE_MAX_SELECTED) {
        out_mand[n_mand++] = pid;
      }
    } else if (want_total > 0U) {
      const uint16_t* v = dl->vecs_bf16 + (size_t)pos * 128U;
      __m512 s = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_load_si512((const void*)(v + 0U)));
      s = _mm512_dpbf16_ps(s, q1, (__m512bh)_mm512_load_si512((const void*)(v + 32U)));
      s = _mm512_dpbf16_ps(s, q2, (__m512bh)_mm512_load_si512((const void*)(v + 64U)));
      s = _mm512_dpbf16_ps(s, q3, (__m512bh)_mm512_load_si512((const void*)(v + 96U)));
      mf_fast_cand_t cand = {pid.chunk_idx, _mm512_reduce_add_ps(s)};
      fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
    }
  }

  *out_n_mand = n_mand;
  return hsz;
}

/* Fused single-pass AVX-512 BF16 (vdpbf16ps) + SIMD v_min gate + inline top-K min-heap:
 * eliminates the 22+ KiB scratch_all[] write+read pass, skips dot products for mandatory
 * sink/recent pages and inactive multi-tenant blocks (4-at-a-time), and rejects ~96% of
 * 4-page blocks in one _mm_movemask_ps(_mm_cmpge_ps(sums, v_min)). */
__attribute__((target("avx512bf16,avx512f"))) static uint32_t
score_and_select_128_bf16_fused_avx512(
    const mf_vkv_page_id_t* ids, const uint16_t* vecs, uint32_t n,
    uint64_t seq_id, const float* q, uint32_t sink_end, uint32_t recent_start,
    uint32_t want_total, mf_vkv_page_id_t* out_mand, uint32_t* out_n_mand,
    mf_cand_t* out_top) {
  const __m512bh q0 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 16U), _mm512_loadu_ps(q + 0U));
  const __m512bh q1 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 48U), _mm512_loadu_ps(q + 32U));
  const __m512bh q2 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 80U), _mm512_loadu_ps(q + 64U));
  const __m512bh q3 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + 112U), _mm512_loadu_ps(q + 96U));
  const __m512 z = _mm512_setzero_ps();

  uint32_t n_mand = 0U;
  uint32_t hsz = 0U;
  float min_sc = -FLT_MAX;
  __m128 v_min = _mm_set1_ps(min_sc);

  uint32_t i = 0U;
  while (i < n) {
    if (i + 3U < n) {
      const uint64_t s0_id = ids[i + 0U].seq_id;
      const uint64_t s1_id = ids[i + 1U].seq_id;
      const uint64_t s2_id = ids[i + 2U].seq_id;
      const uint64_t s3_id = ids[i + 3U].seq_id;
      if (s0_id != seq_id && s1_id != seq_id && s2_id != seq_id && s3_id != seq_id) {
        i += 4U;
        continue;
      }
      if (s0_id == seq_id && s1_id == seq_id && s2_id == seq_id && s3_id == seq_id) {
        const uint32_t c0 = ids[i + 0U].chunk_idx;
        const uint32_t c1 = ids[i + 1U].chunk_idx;
        const uint32_t c2 = ids[i + 2U].chunk_idx;
        const uint32_t c3 = ids[i + 3U].chunk_idx;
        if (c0 >= sink_end && c0 < recent_start && c1 >= sink_end && c1 < recent_start &&
            c2 >= sink_end && c2 < recent_start && c3 >= sink_end && c3 < recent_start) {
          if (want_total > 0U) {
            const uint16_t* v0 = vecs + (size_t)(i + 0U) * 128U;
            const uint16_t* v1 = vecs + (size_t)(i + 1U) * 128U;
            const uint16_t* v2 = vecs + (size_t)(i + 2U) * 128U;
            const uint16_t* v3 = vecs + (size_t)(i + 3U) * 128U;

            __m512 s0 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 0U)));
            __m512 s1 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 0U)));
            __m512 s2 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 0U)));
            __m512 s3 = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 0U)));

            s0 = _mm512_dpbf16_ps(s0, q1, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 32U)));
            s1 = _mm512_dpbf16_ps(s1, q1, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 32U)));
            s2 = _mm512_dpbf16_ps(s2, q1, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 32U)));
            s3 = _mm512_dpbf16_ps(s3, q1, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 32U)));

            s0 = _mm512_dpbf16_ps(s0, q2, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 64U)));
            s1 = _mm512_dpbf16_ps(s1, q2, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 64U)));
            s2 = _mm512_dpbf16_ps(s2, q2, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 64U)));
            s3 = _mm512_dpbf16_ps(s3, q2, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 64U)));

            s0 = _mm512_dpbf16_ps(s0, q3, (__m512bh)_mm512_loadu_si512((const void*)(v0 + 96U)));
            s1 = _mm512_dpbf16_ps(s1, q3, (__m512bh)_mm512_loadu_si512((const void*)(v1 + 96U)));
            s2 = _mm512_dpbf16_ps(s2, q3, (__m512bh)_mm512_loadu_si512((const void*)(v2 + 96U)));
            s3 = _mm512_dpbf16_ps(s3, q3, (__m512bh)_mm512_loadu_si512((const void*)(v3 + 96U)));

            __m256 y0 = _mm256_add_ps(
                _mm512_castps512_ps256(s0),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1)));
            __m256 y1 = _mm256_add_ps(
                _mm512_castps512_ps256(s1),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1)));
            __m256 y2 = _mm256_add_ps(
                _mm512_castps512_ps256(s2),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1)));
            __m256 y3 = _mm256_add_ps(
                _mm512_castps512_ps256(s3),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1)));

            __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(y0), _mm256_extractf128_ps(y0, 1));
            __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(y1), _mm256_extractf128_ps(y1, 1));
            __m128 r2 = _mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1));
            __m128 r3 = _mm_add_ps(_mm256_castps256_ps128(y3), _mm256_extractf128_ps(y3, 1));

            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            __m128 sums = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
            const int mask = (hsz < want_total) ? 0xF : _mm_movemask_ps(_mm_cmpge_ps(sums, v_min));
            if (__builtin_expect(mask != 0, 0)) {
              float sc[4];
              _mm_storeu_ps(sc, sums);
              for (uint32_t j = 0U; j < 4U; ++j) {
                if (mask & (1 << j)) {
                  mf_cand_t c;
                  c.id = ids[i + j];
                  c.score = sc[j];
                  c.slot = 0U;
                  topk_min_heap_push(out_top, &hsz, want_total, &min_sc, c);
                }
              }
              v_min = _mm_set1_ps(min_sc);
            }
          }
          i += 4U;
          continue;
        }
      }
    }
    if (ids[i].seq_id == seq_id) {
      const uint32_t cidx = ids[i].chunk_idx;
      if (cidx < sink_end || cidx >= recent_start) {
        if (n_mand < MF_SPARSE_MAX_SELECTED) {
          out_mand[n_mand++] = ids[i];
        }
      } else if (want_total > 0U) {
        const uint16_t* v = vecs + (size_t)i * 128U;
        __m512 s = _mm512_dpbf16_ps(z, q0, (__m512bh)_mm512_loadu_si512((const void*)(v + 0U)));
        s = _mm512_dpbf16_ps(s, q1, (__m512bh)_mm512_loadu_si512((const void*)(v + 32U)));
        s = _mm512_dpbf16_ps(s, q2, (__m512bh)_mm512_loadu_si512((const void*)(v + 64U)));
        s = _mm512_dpbf16_ps(s, q3, (__m512bh)_mm512_loadu_si512((const void*)(v + 96U)));
        mf_cand_t c;
        c.id = ids[i];
        c.score = _mm512_reduce_add_ps(s);
        c.slot = 0U;
        topk_min_heap_push(out_top, &hsz, want_total, &min_sc, c);
        v_min = _mm_set1_ps(min_sc);
      }
    }
    ++i;
  }
  *out_n_mand = n_mand;
  return hsz;
}

/* Score 16 contiguous pages [c_base..c_base+15] (dense_first + c_base) using exact
 * AVX-512 VNNI INT8 and push qualifying candidates into the deterministic min-heap. */
__attribute__((target("avx512vnni,avx512bw,avx512f"))) static inline void
score_vnni_16_pages_avx512(const uint8_t* base_vecs, const float* base_scales,
                           uint32_t c_base, __m512i vq0, __m512i vq1, __m512i z,
                           __m128i v_bias, uint32_t want_total,
                           mf_fast_cand_t* out_top, uint32_t* io_hsz,
                           float* io_min_sc, __m128* io_vmin) {
  uint32_t hsz = *io_hsz;
  float min_sc = *io_min_sc;
  __m128 v_min = *io_vmin;
  const uint8_t* vp = base_vecs + (size_t)c_base * 128U;
  for (uint32_t k = 0U; k < MF_SB_PAGES; k += 4U, vp += 512U) {
    __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 0U)), vq0);
    __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 128U)), vq0);
    __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 256U)), vq0);
    __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 384U)), vq0);

    a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(vp + 64U)), vq1);
    a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(vp + 192U)), vq1);
    a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(vp + 320U)), vq1);
    a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(vp + 448U)), vq1);

    __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
    __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
    __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
    __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));

    __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
    __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
    __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
    __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));

    __m128i h01 = _mm_hadd_epi32(r0, r1);
    __m128i h23 = _mm_hadd_epi32(r2, r3);
    __m128i dots = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), v_bias);
    __m128 sums = _mm_mul_ps(_mm_cvtepi32_ps(dots), _mm_loadu_ps(base_scales + c_base + k));
    const int mask = (hsz < want_total) ? 0xF : _mm_movemask_ps(_mm_cmpge_ps(sums, v_min));
    if (__builtin_expect(mask != 0, 0)) {
      float sc[4];
      _mm_storeu_ps(sc, sums);
      for (uint32_t j = 0U; j < 4U; ++j) {
        if (mask & (1 << j)) {
          mf_fast_cand_t cand = {c_base + k + j, sc[j]};
          fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
        }
      }
      v_min = _mm_set1_ps(min_sc);
    }
  }
  *io_hsz = hsz;
  *io_min_sc = min_sc;
  *io_vmin = v_min;
}

/* Score the 16 child L1 superblocks of mega-ball mb, returning their exact L1 upper
 * bounds in out_ub[16] and the index of the highest-ub child superblock. */
__attribute__((target("avx512vnni,avx512bw,avx512f"))) static inline uint32_t
score_megaball_children_avx512(const mf_layer_dense_t* dl, uint32_t mb,
                               __m512i vq0, __m512i vq1, __m512i z,
                               __m128i v_bias, __m128 v_qnorm,
                               float out_ub[MF_MB_SB]) {
  const uint32_t sb_base = mb << MF_MB_SHIFT;
  const uint8_t* cp = dl->sb_cent_u8 + (size_t)sb_base * 128U;
  uint32_t best_k = 0U;
  float best_ub = -INFINITY;
  for (uint32_t k = 0U; k < MF_MB_SB; k += 4U, cp += 512U) {
    __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 0U)), vq0);
    __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 128U)), vq0);
    __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 256U)), vq0);
    __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 384U)), vq0);

    a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(cp + 64U)), vq1);
    a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(cp + 192U)), vq1);
    a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(cp + 320U)), vq1);
    a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(cp + 448U)), vq1);

    __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
    __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
    __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
    __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));

    __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
    __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
    __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
    __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));

    __m128i h01 = _mm_hadd_epi32(r0, r1);
    __m128i h23 = _mm_hadd_epi32(r2, r3);
    __m128i cdots = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), v_bias);
    __m128 csc = _mm_mul_ps(_mm_cvtepi32_ps(cdots), _mm_load_ps(dl->sb_cent_scale + sb_base + k));
    __m128 ub = _mm_fmadd_ps(v_qnorm, _mm_load_ps(dl->sb_radius + sb_base + k), csc);
    _mm_store_ps(out_ub + k, ub);
    for (uint32_t j = 0U; j < 4U; ++j) {
      if (out_ub[k + j] > best_ub) {
        best_ub = out_ub[k + j];
        best_k = k + j;
      }
    }
  }
  return best_k;
}

/* Expand one 256-page L2 mega-ball via exact L1 16-page superblock Cauchy-Schwarz pruning. */
__attribute__((target("avx512vnni,avx512bw,avx512f"))) static inline void
expand_megaball_vnni_avx512(const mf_layer_dense_t* dl, uint32_t dense_first,
                            const uint8_t* base_vecs, const float* base_scales,
                            uint32_t mb, __m512i vq0, __m512i vq1, __m512i z,
                            __m128i v_bias, __m128 v_qnorm, uint32_t want_total,
                            mf_fast_cand_t* out_top, uint32_t* io_hsz,
                            float* io_min_sc, __m128* io_vmin) {
  const uint32_t sb_base = mb << MF_MB_SHIFT;
  float local_ub[MF_MB_SB] __attribute__((aligned(64)));
  const uint32_t best_k =
      score_megaball_children_avx512(dl, mb, vq0, vq1, z, v_bias, v_qnorm, local_ub);
  if (*io_hsz < want_total || local_ub[best_k] >= *io_min_sc) {
    local_ub[best_k] = -INFINITY;
    const uint32_t cb = ((sb_base + best_k) << MF_SB_SHIFT) - dense_first;
    score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                               want_total, out_top, io_hsz, io_min_sc, io_vmin);
  }
  __m512 v_ub16 = _mm512_load_ps(local_ub);
  __mmask16 km =
      (*io_hsz < want_total)
          ? (__mmask16)0xFFFFU
          : _mm512_cmp_ps_mask(v_ub16, _mm512_set1_ps(*io_min_sc), _CMP_GE_OQ);
  uint32_t bits = (uint32_t)km;
  while (bits != 0U) {
    const uint32_t k = (uint32_t)__builtin_ctz(bits);
    bits &= bits - 1U;
    if (local_ub[k] == -INFINITY) continue;
    if (*io_hsz == want_total && local_ub[k] < *io_min_sc) continue;
    const uint32_t cb = ((sb_base + k) << MF_SB_SHIFT) - dense_first;
    score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                               want_total, out_top, io_hsz, io_min_sc, io_vmin);
  }
}

/* Zero-metadata-scan contiguous AVX-512 VNNI INT8 (vpdpbusd) + Exact Hierarchical
 * Spherical Ball-Bound Pruning (16 pages/ball = 16x less DRAM traffic, 100% bit-exact
 * Top-K output!) + compact 8-byte inline min-heap over a per-sequence contiguous slice. */
__attribute__((target("avx512vnni,avx512bw,avx512f"))) static uint32_t
score_and_select_128_vnni_slice_avx512(
    mf_layer_dense_t* dl, const mf_layer_seq_slice_t* sl, uint32_t layer_id,
    const float* q, uint32_t sink_end, uint32_t recent_start, uint32_t want_total,
    mf_vkv_page_id_t* out_mand, uint32_t* out_n_mand, mf_fast_cand_t* out_top,
    float* out_qscale) {
  int8_t qi8[128] __attribute__((aligned(64)));
  int32_t qbias = 0;
  float qscale = 0.0f;
  quantize_query_i8_128_avx512(q, qi8, &qbias, &qscale);
  *out_qscale = qscale;

  const __m512i vq0 = _mm512_load_si512((const void*)(qi8 + 0U));
  const __m512i vq1 = _mm512_load_si512((const void*)(qi8 + 64U));
  const __m512i z = _mm512_setzero_si512();
  const __m128i v_bias = _mm_set1_epi32(qbias);

  const uint64_t seq_id = sl->seq_id;
  const uint32_t dlen = sl->dense_len;
  const uint8_t* base_vecs = dl->vecs_u8 + (size_t)sl->dense_first * 128U;
  const float* base_scales = dl->vec_scales + sl->dense_first;

  uint32_t n_mand = 0U;
  const uint32_t s_end = (sink_end < dlen) ? sink_end : dlen;
  for (uint32_t c = 0U; c < s_end && n_mand < MF_SPARSE_MAX_SELECTED; ++c) {
    out_mand[n_mand].seq_id = seq_id;
    out_mand[n_mand].layer_id = layer_id;
    out_mand[n_mand].chunk_idx = c;
    n_mand++;
  }
  const uint32_t r_beg = (recent_start > s_end) ? recent_start : s_end;
  for (uint32_t c = r_beg; c < dlen && n_mand < MF_SPARSE_MAX_SELECTED; ++c) {
    out_mand[n_mand].seq_id = seq_id;
    out_mand[n_mand].layer_id = layer_id;
    out_mand[n_mand].chunk_idx = c;
    n_mand++;
  }

  uint32_t hsz = 0U;
  float min_sc = -INFINITY;
  __m128 v_min = _mm_set1_ps(min_sc);

  const uint32_t mid_end = (recent_start < dlen) ? recent_start : dlen;
  if (want_total > 0U && s_end < mid_end) {
    const uint32_t mid_n = mid_end - s_end;
    const uint32_t g_beg = sl->dense_first + s_end;
    const uint32_t g_end = sl->dense_first + mid_end;
    const uint32_t sb_beg = (g_beg + MF_SB_PAGES - 1U) >> MF_SB_SHIFT;
    const uint32_t sb_end = g_end >> MF_SB_SHIFT;
    const uint32_t n_sb = (sb_end > sb_beg) ? (sb_end - sb_beg) : 0U;

    int use_sb_prune = 0;
    float q_norm = 0.0f;
    if (mid_n >= 4U * MF_SB_PAGES && n_sb >= 4U && dl->sb_cent_u8 != NULL &&
        dl->sb_cent_scale != NULL && dl->sb_radius != NULL &&
        dl->sb_ub_scratch != NULL && dl->sb_dirty != NULL && sb_end <= dl->sb_cap) {
      int32_t qsq = 0;
      for (uint32_t d = 0U; d < 128U; ++d) {
        const int32_t v = (int32_t)qi8[d];
        qsq += v * v;
      }
      if (qsq > 0) {
        q_norm = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((float)qsq)));
        use_sb_prune = 1;
      }
    }

    if (use_sb_prune) {
      const uint32_t c_sb_beg = (sb_beg << MF_SB_SHIFT) - sl->dense_first;
      const uint32_t c_sb_end = (sb_end << MF_SB_SHIFT) - sl->dense_first;
      const uint32_t mb_beg = (sb_beg + MF_MB_SB - 1U) >> MF_MB_SHIFT;
      const uint32_t mb_end = sb_end >> MF_MB_SHIFT;
      const uint32_t n_mb = (mb_end > mb_beg) ? (mb_end - mb_beg) : 0U;
      const int use_mb_prune =
          (n_mb >= 4U && dl->mb_cent_u8 != NULL && dl->mb_cent_scale != NULL &&
           dl->mb_radius != NULL && dl->mb_ub_scratch != NULL &&
           dl->mb_dirty != NULL && mb_end <= dl->mb_cap);

      /* 1. Exact VNNI on unaligned prefix [s_end .. sb_beg*16 - dense_first) & suffix. */
      for (uint32_t c = s_end; c < c_sb_beg; ++c) {
        const uint8_t* vp = base_vecs + (size_t)c * 128U;
        __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 0U)), vq0);
        a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(vp + 64U)), vq1);
        const float s = (float)(_mm512_reduce_add_epi32(a) - qbias) * base_scales[c];
        mf_fast_cand_t cand = {c, s};
        fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
      }
      for (uint32_t c = c_sb_end; c < mid_end; ++c) {
        const uint8_t* vp = base_vecs + (size_t)c * 128U;
        __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 0U)), vq0);
        a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(vp + 64U)), vq1);
        const float s = (float)(_mm512_reduce_add_epi32(a) - qbias) * base_scales[c];
        mf_fast_cand_t cand = {c, s};
        fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
      }
      v_min = _mm_set1_ps(min_sc);
      const __m128 v_qnorm = _mm_set1_ps(q_norm);

      if (use_mb_prune) {
        /* 2-Level Exact Hierarchical Mega-Ball Pruning (256 pages/ball = 0.53 B/page ->
         * 0.9 MiB @ 4M tok, 1.8 MiB @ 8M tok = 100% L2/L3-resident, 0 recall loss!). */
        const uint32_t sb_mb_beg = mb_beg << MF_MB_SHIFT;
        const uint32_t sb_mb_end = mb_end << MF_MB_SHIFT;
        for (uint32_t mb = mb_beg; mb < mb_end; ++mb) {
          if (__builtin_expect(dl->mb_dirty[mb] != 0U, 0)) {
            build_megaball_128_avx512(dl, mb);
          }
        }
        /* Score coarse Level-2 mega-balls (1,024 pages per AVX-512 iteration!). */
        uint32_t mb_seed_k = (want_total > 4U) ? want_total : 4U;
        if (mb_seed_k > MF_SPARSE_MAX_SELECTED) mb_seed_k = MF_SPARSE_MAX_SELECTED;
        if (mb_seed_k > n_mb) mb_seed_k = n_mb;
        mf_fast_cand_t mb_seed[MF_SPARSE_MAX_SELECTED];
        uint32_t mb_seed_hsz = 0U;
        float mb_seed_min = -INFINITY;
        __m128 v_msmin = _mm_set1_ps(mb_seed_min);
        float* mb_ub = dl->mb_ub_scratch;
        uint32_t mb = mb_beg;
        const uint8_t* mp = dl->mb_cent_u8 + (size_t)mb * 128U;
        for (; mb + 3U < mb_end; mb += 4U, mp += 512U) {
          __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(mp + 0U)), vq0);
          __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(mp + 128U)), vq0);
          __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(mp + 256U)), vq0);
          __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(mp + 384U)), vq0);

          a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(mp + 64U)), vq1);
          a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(mp + 192U)), vq1);
          a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(mp + 320U)), vq1);
          a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(mp + 448U)), vq1);

          __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
          __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
          __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
          __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));

          __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
          __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
          __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
          __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));

          __m128i h01 = _mm_hadd_epi32(r0, r1);
          __m128i h23 = _mm_hadd_epi32(r2, r3);
          __m128i cdots = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), v_bias);
          __m128 csc = _mm_mul_ps(_mm_cvtepi32_ps(cdots), _mm_loadu_ps(dl->mb_cent_scale + mb));
          __m128 ub = _mm_fmadd_ps(v_qnorm, _mm_loadu_ps(dl->mb_radius + mb), csc);
          _mm_storeu_ps(mb_ub + mb, ub);
          const int smask =
              (mb_seed_hsz < mb_seed_k) ? 0xF : _mm_movemask_ps(_mm_cmpgt_ps(ub, v_msmin));
          if (__builtin_expect(smask != 0, 0)) {
            float ubs[4];
            _mm_storeu_ps(ubs, ub);
            for (uint32_t j = 0U; j < 4U; ++j) {
              if (smask & (1 << j)) {
                mf_fast_cand_t sc = {mb + j, ubs[j]};
                fast_topk_min_heap_push(mb_seed, &mb_seed_hsz, mb_seed_k, &mb_seed_min, sc);
              }
            }
            v_msmin = _mm_set1_ps(mb_seed_min);
          }
        }
        for (; mb < mb_end; ++mb, mp += 128U) {
          __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(mp + 0U)), vq0);
          a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(mp + 64U)), vq1);
          const float cs = (float)(_mm512_reduce_add_epi32(a) - qbias) * dl->mb_cent_scale[mb];
          const float ub = cs + q_norm * dl->mb_radius[mb];
          mb_ub[mb] = ub;
          mf_fast_cand_t sc = {mb, ub};
          fast_topk_min_heap_push(mb_seed, &mb_seed_hsz, mb_seed_k, &mb_seed_min, sc);
        }

        /* Pass A (Best-Child-First Seed): visit ONLY the single highest-ub child superblock
         * of each top mega-ball first so all want_total top-K slots slam min_sc straight up
         * to the true top-K floor before verifying the remaining 15 children (eliminates
         * premature expansion of 15/16 negative children during heap warmup!). */
        sort_fcands_score_desc(mb_seed, mb_seed_hsz);
        float seed_child_ub[MF_SPARSE_MAX_SELECTED][MF_MB_SB] __attribute__((aligned(64)));
        uint32_t seed_done_n = 0U;
        for (uint32_t i = 0U; i < mb_seed_hsz; ++i) {
          const uint32_t m = mb_seed[i].chunk_idx;
          if (hsz == want_total && mb_ub[m] < min_sc) break;
          mb_ub[m] = -INFINITY;
          const uint32_t bk = score_megaball_children_avx512(
              dl, m, vq0, vq1, z, v_bias, v_qnorm, seed_child_ub[i]);
          if (hsz < want_total || seed_child_ub[i][bk] >= min_sc) {
            seed_child_ub[i][bk] = -INFINITY;
            const uint32_t cb = (((m << MF_MB_SHIFT) + bk) << MF_SB_SHIFT) - sl->dense_first;
            score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                       want_total, out_top, &hsz, &min_sc, &v_min);
          }
          seed_done_n = i + 1U;
        }
        /* Pass B: verify remaining 15 child superblocks of Pass-A mega-balls against tightened min_sc. */
        for (uint32_t i = 0U; i < seed_done_n; ++i) {
          const uint32_t sb_base = mb_seed[i].chunk_idx << MF_MB_SHIFT;
          __mmask16 km =
              (hsz < want_total)
                  ? (__mmask16)0xFFFFU
                  : _mm512_cmp_ps_mask(_mm512_load_ps(seed_child_ub[i]),
                                       _mm512_set1_ps(min_sc), _CMP_GE_OQ);
          uint32_t bits = (uint32_t)km;
          while (bits != 0U) {
            const uint32_t k = (uint32_t)__builtin_ctz(bits);
            bits &= bits - 1U;
            if (seed_child_ub[i][k] == -INFINITY) continue;
            if (hsz == want_total && seed_child_ub[i][k] < min_sc) continue;
            const uint32_t cb = ((sb_base + k) << MF_SB_SHIFT) - sl->dense_first;
            score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                       want_total, out_top, &hsz, &min_sc, &v_min);
          }
        }

        /* Exact 16-wide AVX-512 mega-ball pruning sweep (skips 4,096 pages per instruction!). */
        __m512 v_min512 = _mm512_set1_ps(min_sc);
        mb = mb_beg;
        for (; mb + 15U < mb_end; mb += 16U) {
          __mmask16 km =
              (hsz < want_total)
                  ? (__mmask16)0xFFFFU
                  : _mm512_cmp_ps_mask(_mm512_loadu_ps(mb_ub + mb), v_min512, _CMP_GE_OQ);
          if (__builtin_expect(km != 0U, 0)) {
            uint32_t bits = (uint32_t)km;
            while (bits != 0U) {
              const uint32_t b = (uint32_t)__builtin_ctz(bits);
              bits &= bits - 1U;
              const uint32_t m = mb + b;
              if (hsz == want_total && mb_ub[m] < min_sc) continue;
              expand_megaball_vnni_avx512(dl, sl->dense_first, base_vecs, base_scales, m,
                                          vq0, vq1, z, v_bias, v_qnorm, want_total,
                                          out_top, &hsz, &min_sc, &v_min);
            }
            v_min512 = _mm512_set1_ps(min_sc);
          }
        }
        for (; mb < mb_end; ++mb) {
          if (hsz < want_total || mb_ub[mb] >= min_sc) {
            expand_megaball_vnni_avx512(dl, sl->dense_first, base_vecs, base_scales, mb,
                                        vq0, vq1, z, v_bias, v_qnorm, want_total,
                                        out_top, &hsz, &min_sc, &v_min);
          }
        }

        /* Exact L1 superblock check on the <= 15 unaligned edge superblocks at either end. */
        for (uint32_t sb = sb_beg; sb < sb_mb_beg; ++sb) {
          if (__builtin_expect(dl->sb_dirty[sb] != 0U, 0)) {
            build_superblock_ball_128_avx512(dl, sb);
          }
          const uint8_t* cp = dl->sb_cent_u8 + (size_t)sb * 128U;
          __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 0U)), vq0);
          a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(cp + 64U)), vq1);
          const float ub =
              (float)(_mm512_reduce_add_epi32(a) - qbias) * dl->sb_cent_scale[sb] +
              q_norm * dl->sb_radius[sb];
          if (hsz < want_total || ub >= min_sc) {
            const uint32_t cb = (sb << MF_SB_SHIFT) - sl->dense_first;
            score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                       want_total, out_top, &hsz, &min_sc, &v_min);
          }
        }
        for (uint32_t sb = sb_mb_end; sb < sb_end; ++sb) {
          if (__builtin_expect(dl->sb_dirty[sb] != 0U, 0)) {
            build_superblock_ball_128_avx512(dl, sb);
          }
          const uint8_t* cp = dl->sb_cent_u8 + (size_t)sb * 128U;
          __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 0U)), vq0);
          a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(cp + 64U)), vq1);
          const float ub =
              (float)(_mm512_reduce_add_epi32(a) - qbias) * dl->sb_cent_scale[sb] +
              q_norm * dl->sb_radius[sb];
          if (hsz < want_total || ub >= min_sc) {
            const uint32_t cb = (sb << MF_SB_SHIFT) - sl->dense_first;
            score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                       want_total, out_top, &hsz, &min_sc, &v_min);
          }
        }
      } else {
        /* 1-Level Exact Spherical Pruning for smaller contexts (64..1,023 pages). */
        for (uint32_t sb = sb_beg; sb < sb_end; ++sb) {
          if (__builtin_expect(dl->sb_dirty[sb] != 0U, 0)) {
            build_superblock_ball_128_avx512(dl, sb);
          }
        }
        uint32_t seed_k = (want_total > 4U) ? want_total : 4U;
        if (seed_k > MF_SPARSE_MAX_SELECTED) seed_k = MF_SPARSE_MAX_SELECTED;
        if (seed_k > n_sb) seed_k = n_sb;
        mf_fast_cand_t seed_heap[MF_SPARSE_MAX_SELECTED];
        uint32_t seed_hsz = 0U;
        float seed_min = -INFINITY;
        __m128 v_smin = _mm_set1_ps(seed_min);

        float* sb_ub = dl->sb_ub_scratch;
        uint32_t sb = sb_beg;
        const uint8_t* cp = dl->sb_cent_u8 + (size_t)sb * 128U;
        for (; sb + 3U < sb_end; sb += 4U, cp += 512U) {
          __builtin_prefetch(cp + 1024U, 0, 1);
          __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 0U)), vq0);
          __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 128U)), vq0);
          __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 256U)), vq0);
          __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 384U)), vq0);

          a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(cp + 64U)), vq1);
          a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(cp + 192U)), vq1);
          a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(cp + 320U)), vq1);
          a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(cp + 448U)), vq1);

          __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
          __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
          __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
          __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));

          __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
          __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
          __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
          __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));

          __m128i h01 = _mm_hadd_epi32(r0, r1);
          __m128i h23 = _mm_hadd_epi32(r2, r3);
          __m128i cdots = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), v_bias);
          __m128 csc = _mm_mul_ps(_mm_cvtepi32_ps(cdots), _mm_loadu_ps(dl->sb_cent_scale + sb));
          __m128 ub = _mm_fmadd_ps(v_qnorm, _mm_loadu_ps(dl->sb_radius + sb), csc);
          _mm_storeu_ps(sb_ub + sb, ub);
          const int smask =
              (seed_hsz < seed_k) ? 0xF : _mm_movemask_ps(_mm_cmpgt_ps(ub, v_smin));
          if (__builtin_expect(smask != 0, 0)) {
            float ubs[4];
            _mm_storeu_ps(ubs, ub);
            for (uint32_t j = 0U; j < 4U; ++j) {
              if (smask & (1 << j)) {
                mf_fast_cand_t sc = {sb + j, ubs[j]};
                fast_topk_min_heap_push(seed_heap, &seed_hsz, seed_k, &seed_min, sc);
              }
            }
            v_smin = _mm_set1_ps(seed_min);
          }
        }
        for (; sb < sb_end; ++sb, cp += 128U) {
          __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(cp + 0U)), vq0);
          a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(cp + 64U)), vq1);
          const float cs = (float)(_mm512_reduce_add_epi32(a) - qbias) * dl->sb_cent_scale[sb];
          const float ub = cs + q_norm * dl->sb_radius[sb];
          sb_ub[sb] = ub;
          mf_fast_cand_t sc = {sb, ub};
          fast_topk_min_heap_push(seed_heap, &seed_hsz, seed_k, &seed_min, sc);
        }

        for (uint32_t i = 0U; i < seed_hsz; ++i) {
          const uint32_t s = seed_heap[i].chunk_idx;
          sb_ub[s] = -INFINITY;
          const uint32_t cb = (s << MF_SB_SHIFT) - sl->dense_first;
          score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                     want_total, out_top, &hsz, &min_sc, &v_min);
        }

        __m512 v_min512 = _mm512_set1_ps(min_sc);
        sb = sb_beg;
        for (; sb + 15U < sb_end; sb += 16U) {
          __mmask16 km =
              (hsz < want_total)
                  ? (__mmask16)0xFFFFU
                  : _mm512_cmp_ps_mask(_mm512_loadu_ps(sb_ub + sb), v_min512, _CMP_GE_OQ);
          if (__builtin_expect(km != 0U, 0)) {
            uint32_t bits = (uint32_t)km;
            while (bits != 0U) {
              const uint32_t b = (uint32_t)__builtin_ctz(bits);
              bits &= bits - 1U;
              const uint32_t s = sb + b;
              if (hsz == want_total && sb_ub[s] < min_sc) continue;
              const uint32_t cb = (s << MF_SB_SHIFT) - sl->dense_first;
              score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                         want_total, out_top, &hsz, &min_sc, &v_min);
            }
            v_min512 = _mm512_set1_ps(min_sc);
          }
        }
        for (; sb < sb_end; ++sb) {
          if (hsz < want_total || sb_ub[sb] >= min_sc) {
            const uint32_t cb = (sb << MF_SB_SHIFT) - sl->dense_first;
            score_vnni_16_pages_avx512(base_vecs, base_scales, cb, vq0, vq1, z, v_bias,
                                       want_total, out_top, &hsz, &min_sc, &v_min);
          }
        }
      }
    } else {
      uint32_t c = s_end;
      const uint8_t* vp = base_vecs + (size_t)c * 128U;
      for (; c + 3U < mid_end; c += 4U, vp += 512U) {
        __builtin_prefetch(vp + 1024U, 0, 1);
        __builtin_prefetch(vp + 1280U, 0, 1);
        __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 0U)), vq0);
        __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 128U)), vq0);
        __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 256U)), vq0);
        __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 384U)), vq0);

        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(vp + 64U)), vq1);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(vp + 192U)), vq1);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(vp + 320U)), vq1);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(vp + 448U)), vq1);

        __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
        __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
        __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
        __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));

        __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
        __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
        __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
        __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));

        __m128i h01 = _mm_hadd_epi32(r0, r1);
        __m128i h23 = _mm_hadd_epi32(r2, r3);
        __m128i dots = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), v_bias);
        __m128 sums = _mm_mul_ps(_mm_cvtepi32_ps(dots), _mm_loadu_ps(base_scales + c));
        const int mask = (hsz < want_total) ? 0xF : _mm_movemask_ps(_mm_cmpgt_ps(sums, v_min));
        if (__builtin_expect(mask != 0, 0)) {
          float sc[4];
          _mm_storeu_ps(sc, sums);
          for (uint32_t j = 0U; j < 4U; ++j) {
            if (mask & (1 << j)) {
              mf_fast_cand_t cand = {c + j, sc[j]};
              fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
            }
          }
          v_min = _mm_set1_ps(min_sc);
        }
      }
      for (; c < mid_end; ++c, vp += 128U) {
        __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 0U)), vq0);
        a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(vp + 64U)), vq1);
        const float s = (float)(_mm512_reduce_add_epi32(a) - qbias) * base_scales[c];
        mf_fast_cand_t cand = {c, s};
        fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
      }
    }
  }

  for (uint32_t e = 0U; e < sl->extra_count; ++e) {
    const uint32_t pos = sl->extra_pos[e];
    const mf_vkv_page_id_t pid = dl->ids[pos];
    if (pid.chunk_idx < sink_end || pid.chunk_idx >= recent_start) {
      if (n_mand < MF_SPARSE_MAX_SELECTED) {
        out_mand[n_mand++] = pid;
      }
    } else if (want_total > 0U) {
      const uint8_t* v = dl->vecs_u8 + (size_t)pos * 128U;
      __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(v + 0U)), vq0);
      a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(v + 64U)), vq1);
      const float s = (float)(_mm512_reduce_add_epi32(a) - qbias) * dl->vec_scales[pos];
      mf_fast_cand_t cand = {pid.chunk_idx, s};
      fast_topk_min_heap_push(out_top, &hsz, want_total, &min_sc, cand);
    }
  }

  *out_n_mand = n_mand;
  return hsz;
}

__attribute__((target("avx512vnni,avx512bw,avx512f"))) static uint32_t
score_and_select_128_vnni_fused_avx512(
    const mf_vkv_page_id_t* ids, const uint8_t* vecs_u8, const float* scales,
    uint32_t n, uint64_t seq_id, const float* q, uint32_t sink_end,
    uint32_t recent_start, uint32_t want_total, mf_vkv_page_id_t* out_mand,
    uint32_t* out_n_mand, mf_cand_t* out_top, float* out_qscale) {
  int8_t qi8[128] __attribute__((aligned(64)));
  int32_t qbias = 0;
  float qscale = 0.0f;
  quantize_query_i8_128_avx512(q, qi8, &qbias, &qscale);
  *out_qscale = qscale;

  const __m512i vq0 = _mm512_load_si512((const void*)(qi8 + 0U));
  const __m512i vq1 = _mm512_load_si512((const void*)(qi8 + 64U));
  const __m512i z = _mm512_setzero_si512();
  const __m128i v_bias = _mm_set1_epi32(qbias);

  uint32_t n_mand = 0U;
  uint32_t hsz = 0U;
  float min_sc = -INFINITY;
  __m128 v_min = _mm_set1_ps(min_sc);

  uint32_t i = 0U;
  while (i < n) {
    if (i + 3U < n) {
      const uint64_t s0_id = ids[i + 0U].seq_id;
      const uint64_t s1_id = ids[i + 1U].seq_id;
      const uint64_t s2_id = ids[i + 2U].seq_id;
      const uint64_t s3_id = ids[i + 3U].seq_id;
      if (s0_id != seq_id && s1_id != seq_id && s2_id != seq_id && s3_id != seq_id) {
        i += 4U;
        continue;
      }
      if (s0_id == seq_id && s1_id == seq_id && s2_id == seq_id && s3_id == seq_id) {
        const uint32_t c0 = ids[i + 0U].chunk_idx;
        const uint32_t c1 = ids[i + 1U].chunk_idx;
        const uint32_t c2 = ids[i + 2U].chunk_idx;
        const uint32_t c3 = ids[i + 3U].chunk_idx;
        if (c0 >= sink_end && c0 < recent_start && c1 >= sink_end && c1 < recent_start &&
            c2 >= sink_end && c2 < recent_start && c3 >= sink_end && c3 < recent_start) {
          if (want_total > 0U) {
            const uint8_t* vp = vecs_u8 + (size_t)i * 128U;
            __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 0U)), vq0);
            __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 128U)), vq0);
            __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 256U)), vq0);
            __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(vp + 384U)), vq0);

            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(vp + 64U)), vq1);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(vp + 192U)), vq1);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(vp + 320U)), vq1);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(vp + 448U)), vq1);

            __m256i y0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
            __m256i y1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
            __m256i y2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
            __m256i y3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));

            __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(y0), _mm256_extracti128_si256(y0, 1));
            __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(y1), _mm256_extracti128_si256(y1, 1));
            __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(y2), _mm256_extracti128_si256(y2, 1));
            __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(y3), _mm256_extracti128_si256(y3, 1));

            __m128i h01 = _mm_hadd_epi32(r0, r1);
            __m128i h23 = _mm_hadd_epi32(r2, r3);
            __m128i dots = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), v_bias);
            __m128 sums = _mm_mul_ps(_mm_cvtepi32_ps(dots), _mm_loadu_ps(scales + i));
            const int mask = (hsz < want_total) ? 0xF : _mm_movemask_ps(_mm_cmpge_ps(sums, v_min));
            if (__builtin_expect(mask != 0, 0)) {
              float sc[4];
              _mm_storeu_ps(sc, sums);
              for (uint32_t j = 0U; j < 4U; ++j) {
                if (mask & (1 << j)) {
                  mf_cand_t c;
                  c.id = ids[i + j];
                  c.score = sc[j];
                  c.slot = 0U;
                  topk_min_heap_push(out_top, &hsz, want_total, &min_sc, c);
                }
              }
              v_min = _mm_set1_ps(min_sc);
            }
          }
          i += 4U;
          continue;
        }
      }
    }
    if (ids[i].seq_id == seq_id) {
      const uint32_t cidx = ids[i].chunk_idx;
      if (cidx < sink_end || cidx >= recent_start) {
        if (n_mand < MF_SPARSE_MAX_SELECTED) {
          out_mand[n_mand++] = ids[i];
        }
      } else if (want_total > 0U) {
        const uint8_t* v = vecs_u8 + (size_t)i * 128U;
        __m512i a = _mm512_dpbusd_epi32(z, _mm512_load_si512((const void*)(v + 0U)), vq0);
        a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(v + 64U)), vq1);
        mf_cand_t c;
        c.id = ids[i];
        c.score = (float)(_mm512_reduce_add_epi32(a) - qbias) * scales[i];
        c.slot = 0U;
        topk_min_heap_push(out_top, &hsz, want_total, &min_sc, c);
        v_min = _mm_set1_ps(min_sc);
      }
    }
    ++i;
  }
  *out_n_mand = n_mand;
  return hsz;
}
#endif

static inline void sort_cands_score_desc(mf_cand_t* arr, uint32_t n) {
  for (uint32_t i = 1U; i < n; ++i) {
    mf_cand_t v = arr[i];
    uint32_t j = i;
    while (j > 0U && cand_better(v, arr[j - 1U])) {
      arr[j] = arr[j - 1U];
      --j;
    }
    arr[j] = v;
  }
}

static inline void sort_sel_chunk_asc(mf_vkv_page_id_t* pages, float* scores,
                                      uint32_t n) {
  for (uint32_t i = 1U; i < n; ++i) {
    mf_vkv_page_id_t pid = pages[i];
    float sc = scores[i];
    uint32_t j = i;
    while (j > 0U && pages[j - 1U].chunk_idx > pid.chunk_idx) {
      pages[j] = pages[j - 1U];
      scores[j] = scores[j - 1U];
      --j;
    }
    pages[j] = pid;
    scores[j] = sc;
  }
}

/* Single-pass partition + exact top-K min-heap extraction directly over all[],
 * avoiding an extra scratch_mid copy and rejecting ~96% of pages on a single
 * scalar float compare against the heap minimum. */
static uint32_t partition_and_select_top_k_desc(const mf_cand_t* all,
                                                uint32_t match_count,
                                                uint32_t sink_end,
                                                uint32_t recent_start,
                                                uint32_t k,
                                                mf_cand_t* mandatory,
                                                uint32_t* out_n_mand,
                                                mf_cand_t* out_top) {
  uint32_t n_mand = 0U;
  uint32_t hsz = 0U;
  float min_sc = -FLT_MAX;
  for (uint32_t i = 0U; i < match_count; ++i) {
    const mf_cand_t c = all[i];
    const uint32_t cidx = c.id.chunk_idx;
    if (cidx < sink_end || cidx >= recent_start) {
      mandatory[n_mand++] = c;
      continue;
    }
    if (k == 0U) continue;
    if (hsz < k) {
      uint32_t pos = hsz++;
      out_top[pos] = c;
      while (pos > 0U) {
        uint32_t par = (pos - 1U) >> 1U;
        if (cand_better(out_top[par], out_top[pos])) {
          mf_cand_t tmp = out_top[par];
          out_top[par] = out_top[pos];
          out_top[pos] = tmp;
          pos = par;
        } else {
          break;
        }
      }
      if (hsz == k) min_sc = out_top[0].score;
    } else if (c.score > min_sc ||
               (c.score == min_sc && cidx < out_top[0].id.chunk_idx)) {
      out_top[0] = c;
      uint32_t pos = 0U;
      for (;;) {
        uint32_t l = (pos << 1U) + 1U;
        if (l >= k) break;
        uint32_t r = l + 1U;
        uint32_t worst = (r < k && cand_better(out_top[l], out_top[r])) ? r : l;
        if (cand_better(out_top[pos], out_top[worst])) {
          mf_cand_t tmp = out_top[pos];
          out_top[pos] = out_top[worst];
          out_top[worst] = tmp;
          pos = worst;
        } else {
          break;
        }
      }
      min_sc = out_top[0].score;
    }
  }
  *out_n_mand = n_mand;
  sort_cands_score_desc(out_top, hsz);
  return hsz;
}

int mf_kv_sparse_router_select_ex(mf_kv_sparse_router_t* router, uint64_t seq_id,
                                  uint32_t layer_id, const float* query_vec,
                                  uint32_t top_k_cold, uint32_t spec_extra,
                                  mf_kv_sparse_selection_t* out_sel,
                                  mf_vkv_page_id_t* out_runner_ups,
                                  uint32_t* out_runner_up_count) {
  if (out_runner_up_count != NULL) *out_runner_up_count = 0U;
  if (router == NULL || query_vec == NULL || out_sel == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  out_sel->count = 0U;
  out_sel->evaluated_pages = 0U;
  out_sel->total_ctx_tokens = 0U;
  out_sel->dense_bypass = 0U;

  /* Collect & score all indexed chunks for (seq_id, layer_id) in ONE O(layer_pages) pass. */
  uint32_t match_count = 0U;
  uint32_t max_chunk_idx = 0U;
  uint32_t total_tokens = 0U;

  if (layer_id < MF_SPARSE_FAST_LAYERS) {
    mf_layer_dense_t* dl = &router->layers[layer_id];
    const uint32_t n = dl->count;
    const mf_vkv_page_id_t* ids = dl->ids;
    const uint32_t* tcs = dl->token_counts;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    /* Fused single-pass AVX-512 VNNI INT8 (128 B/page, 2x less cold-DRAM traffic) or
     * BF16 (256 B/page) sparse hot path (approx_scores=1): prefers the O(1) per-sequence
     * contiguous dense slice (zero ids[]/token_counts[] scan and zero inactive-tenant
     * memory traffic), falling back to the general fused scanner. */
    const int use_vnni_fast =
        (router->use_vnni && router->approx_scores && dl->vecs_u8 != NULL &&
         dl->vec_scales != NULL)
            ? 1
            : 0;
    const int use_bf16_fast =
        (!use_vnni_fast && router->use_bf16 && router->approx_scores && dl->vecs_bf16 != NULL)
            ? 1
            : 0;
    if (use_vnni_fast || use_bf16_fast) {
      const mf_layer_seq_slice_t* sl = NULL;
      for (uint32_t si = 0U; si < dl->num_slices; ++si) {
        if (dl->slices[si].seq_id == seq_id) {
          sl = &dl->slices[si];
          break;
        }
      }
      if (sl != NULL && sl->usable) {
        match_count = sl->count;
        total_tokens = sl->total_tokens;
        max_chunk_idx = sl->max_chunk_idx;
      } else {
        for (uint32_t i = 0U; i < n; ++i) {
          if (ids[i].seq_id != seq_id) continue;
          match_count++;
          total_tokens += tcs[i];
          if (ids[i].chunk_idx > max_chunk_idx) max_chunk_idx = ids[i].chunk_idx;
        }
      }
      if (match_count == 0U) {
        router->select_calls++;
        out_sel->evaluated_pages = 0U;
        out_sel->total_ctx_tokens = 0U;
        return MF_KV_OK;
      }
      if (total_tokens >= router->min_sparse_ctx_tokens ||
          match_count > MF_SPARSE_MAX_SELECTED) {
        router->select_calls++;
        out_sel->evaluated_pages = match_count;
        out_sel->total_ctx_tokens = total_tokens;
        router->total_pages_evaluated += match_count;

        const uint32_t sink_end = router->sink_pages;
        const uint32_t recent_start = (max_chunk_idx + 1U > router->recent_pages)
                                          ? (max_chunk_idx + 1U - router->recent_pages)
                                          : 0U;
        uint32_t want_total = top_k_cold + ((out_runner_ups != NULL) ? spec_extra : 0U);
        if (want_total > MF_SPARSE_MAX_SELECTED) want_total = MF_SPARSE_MAX_SELECTED;

        mf_vkv_page_id_t mand_buf[MF_SPARSE_MAX_SELECTED];
        uint32_t n_mand = 0U;
        uint32_t out_n = 0U;
        if (sl != NULL && sl->usable) {
          mf_fast_cand_t ftop_buf[MF_SPARSE_MAX_SELECTED];
          float score_mul = 1.0f;
          const uint32_t got_mid =
              use_vnni_fast
                  ? score_and_select_128_vnni_slice_avx512(
                        dl, sl, layer_id, query_vec, sink_end, recent_start, want_total,
                        mand_buf, &n_mand, ftop_buf, &score_mul)
                  : score_and_select_128_bf16_slice_avx512(
                        dl, sl, layer_id, query_vec, sink_end, recent_start, want_total,
                        mand_buf, &n_mand, ftop_buf);
          sort_fcands_score_desc(ftop_buf, got_mid);
          for (uint32_t i = 0U; i < n_mand && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
            out_sel->pages[out_n] = mand_buf[i];
            out_sel->scores[out_n] = 0.0f;
            out_n++;
          }
          const uint32_t emit_mid = (top_k_cold < got_mid) ? top_k_cold : got_mid;
          for (uint32_t i = 0U; i < emit_mid && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
            out_sel->pages[out_n].seq_id = seq_id;
            out_sel->pages[out_n].layer_id = layer_id;
            out_sel->pages[out_n].chunk_idx = ftop_buf[i].chunk_idx;
            out_sel->scores[out_n] = ftop_buf[i].score * score_mul;
            out_n++;
          }
          if (out_runner_ups != NULL && out_runner_up_count != NULL && got_mid > emit_mid) {
            uint32_t r_cnt = 0U;
            for (uint32_t i = emit_mid; i < got_mid && r_cnt < spec_extra; ++i) {
              out_runner_ups[r_cnt].seq_id = seq_id;
              out_runner_ups[r_cnt].layer_id = layer_id;
              out_runner_ups[r_cnt].chunk_idx = ftop_buf[i].chunk_idx;
              r_cnt++;
            }
            *out_runner_up_count = r_cnt;
          }
        } else {
          mf_cand_t top_buf[MF_SPARSE_MAX_SELECTED];
          float score_mul = 1.0f;
          const uint32_t got_mid =
              use_vnni_fast
                  ? score_and_select_128_vnni_fused_avx512(
                        ids, dl->vecs_u8, dl->vec_scales, n, seq_id, query_vec, sink_end,
                        recent_start, want_total, mand_buf, &n_mand, top_buf, &score_mul)
                  : score_and_select_128_bf16_fused_avx512(
                        ids, dl->vecs_bf16, n, seq_id, query_vec, sink_end, recent_start,
                        want_total, mand_buf, &n_mand, top_buf);
          sort_cands_score_desc(top_buf, got_mid);
          for (uint32_t i = 0U; i < n_mand && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
            out_sel->pages[out_n] = mand_buf[i];
            out_sel->scores[out_n] = 0.0f;
            out_n++;
          }
          const uint32_t emit_mid = (top_k_cold < got_mid) ? top_k_cold : got_mid;
          for (uint32_t i = 0U; i < emit_mid && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
            out_sel->pages[out_n] = top_buf[i].id;
            out_sel->scores[out_n] = top_buf[i].score * score_mul;
            out_n++;
          }
          if (out_runner_ups != NULL && out_runner_up_count != NULL && got_mid > emit_mid) {
            uint32_t r_cnt = 0U;
            for (uint32_t i = emit_mid; i < got_mid && r_cnt < spec_extra; ++i) {
              out_runner_ups[r_cnt++] = top_buf[i].id;
            }
            *out_runner_up_count = r_cnt;
          }
        }
        sort_sel_chunk_asc(out_sel->pages, out_sel->scores, out_n);
        out_sel->count = out_n;
        out_sel->dense_bypass = 0U;
        router->sparse_calls++;
        router->total_pages_selected += out_n;
        return MF_KV_OK;
      }
      /* Dense bypass in approx mode: emit all <= MF_SPARSE_MAX_SELECTED pages directly
       * without requiring vecs[]/vecs_bf16[] allocation. */
      uint32_t out_n = 0U;
      for (uint32_t i = 0U; i < n && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
        if (ids[i].seq_id != seq_id) continue;
        out_sel->pages[out_n] = ids[i];
        out_sel->scores[out_n] = 0.0f;
        out_n++;
      }
      sort_sel_chunk_asc(out_sel->pages, out_sel->scores, out_n);
      router->select_calls++;
      out_sel->evaluated_pages = match_count;
      out_sel->total_ctx_tokens = total_tokens;
      out_sel->count = out_n;
      out_sel->dense_bypass = 1U;
      router->dense_bypass_calls++;
      router->total_pages_evaluated += match_count;
      router->total_pages_selected += out_n;
      return MF_KV_OK;
    }
#endif
    if (n > 0U && n > router->scratch_cap && ensure_router_scratch(router, n) != 0) {
      return MF_KV_ERR_NOMEM;
    }
    const float* vecs = dl->vecs;
    const uint32_t dim = router->summary_dim;
    mf_cand_t* dst = router->scratch_all;
    const mf_dot_f32_fn dot_fn = resolve_dot_f32();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (router->use_bf16 && dl->vecs_bf16 != NULL) {
      match_count = score_layer_128_bf16_avx512(ids, tcs, dl->entry_slots,
                                                dl->vecs_bf16, n, seq_id,
                                                query_vec, dst, &total_tokens,
                                                &max_chunk_idx);
    } else if (dim == 128U && dot_fn == dot_f32_avx512 && vecs != NULL) {
      match_count = score_layer_128_avx512(ids, tcs, vecs, n, seq_id, query_vec,
                                           dst, &total_tokens, &max_chunk_idx);
    } else
#endif
    {
      for (uint32_t i = 0U; i < n; ++i) {
        if (ids[i].seq_id != seq_id) continue;
#if defined(__GNUC__) || defined(__clang__)
        if (i + 2U < n) {
          __builtin_prefetch(vecs + (size_t)(i + 2U) * (size_t)dim, 0, 1);
        }
#endif
        dst[match_count].id = ids[i];
        dst[match_count].score = dot_fn(query_vec, vecs + (size_t)i * (size_t)dim, dim);
        dst[match_count].slot = dl->entry_slots[i];
        match_count++;
        total_tokens += tcs[i];
        if (ids[i].chunk_idx > max_chunk_idx) max_chunk_idx = ids[i].chunk_idx;
      }
    }
  } else if (router->landmarks != NULL) {
    for (uint32_t i = 0U; i < router->max_pages; ++i) {
      const mf_landmark_entry_t* e = &router->entries[i];
      if (e->occupied != MF_LM_LIVE || e->id.seq_id != seq_id || e->id.layer_id != layer_id) {
        continue;
      }
      if (match_count >= router->scratch_cap &&
          ensure_router_scratch(router, match_count + 1U) != 0) {
        return MF_KV_ERR_NOMEM;
      }
      router->scratch_all[match_count].id = e->id;
      router->scratch_all[match_count].score = dot_f32(
          query_vec, router->landmarks + (size_t)i * (size_t)router->summary_dim,
          router->summary_dim);
      match_count++;
      total_tokens += e->token_count;
      if (e->id.chunk_idx > max_chunk_idx) max_chunk_idx = e->id.chunk_idx;
    }
  }

  router->select_calls++;
  out_sel->evaluated_pages = match_count;
  out_sel->total_ctx_tokens = total_tokens;
  router->total_pages_evaluated += match_count;
  if (match_count == 0U) return MF_KV_OK;

  mf_cand_t* all = router->scratch_all;

  /* Dense bypass if context is shorter than min_sparse_ctx_tokens AND fits in
   * one prefetch batch. */
  if (total_tokens < router->min_sparse_ctx_tokens &&
      match_count <= MF_SPARSE_MAX_SELECTED) {
    qsort(all, match_count, sizeof(mf_cand_t), cmp_cand_chunk_asc);
    for (uint32_t i = 0U; i < match_count; ++i) {
      out_sel->pages[i] = all[i].id;
      out_sel->scores[i] = all[i].score;
    }
    out_sel->count = match_count;
    out_sel->dense_bypass = 1U;
    router->dense_bypass_calls++;
    router->total_pages_selected += match_count;
    return MF_KV_OK;
  }

  /* Sparse selection: mandatory sinks + mandatory recent window + Top-K middle. */
  uint32_t sink_end = router->sink_pages;
  uint32_t recent_start = (max_chunk_idx + 1U > router->recent_pages)
                              ? (max_chunk_idx + 1U - router->recent_pages)
                              : 0U;

  mf_cand_t* mandatory = router->scratch_mand;
  uint32_t want_total = top_k_cold + ((out_runner_ups != NULL) ? spec_extra : 0U);
  if (want_total > MF_SPARSE_MAX_SELECTED) want_total = MF_SPARSE_MAX_SELECTED;
  mf_cand_t top_buf[MF_SPARSE_MAX_SELECTED];
  uint32_t n_mand = 0U;
  uint32_t got_mid = partition_and_select_top_k_desc(
      all, match_count, sink_end, recent_start, want_total, mandatory, &n_mand,
      top_buf);

  uint32_t out_n = 0U;
  uint32_t out_slots[MF_SPARSE_MAX_SELECTED];
  for (uint32_t i = 0U; i < n_mand && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
    out_sel->pages[out_n] = mandatory[i].id;
    out_sel->scores[out_n] = mandatory[i].score;
    out_slots[out_n] = mandatory[i].slot;
    out_n++;
  }
  uint32_t emit_mid = (top_k_cold < got_mid) ? top_k_cold : got_mid;
  for (uint32_t i = 0U; i < emit_mid && out_n < MF_SPARSE_MAX_SELECTED; ++i) {
    out_sel->pages[out_n] = top_buf[i].id;
    out_sel->scores[out_n] = top_buf[i].score;
    out_slots[out_n] = top_buf[i].slot;
    out_n++;
  }
  if (out_runner_ups != NULL && out_runner_up_count != NULL && got_mid > emit_mid) {
    uint32_t r_cnt = 0U;
    for (uint32_t i = emit_mid; i < got_mid && r_cnt < spec_extra; ++i) {
      out_runner_ups[r_cnt++] = top_buf[i].id;
    }
    *out_runner_up_count = r_cnt;
  }

  /* Refine exact FP32 scores for the <= 32 selected pages from dense per-layer
   * vecs[] when exact scores are requested (skipped in approx_scores mode). */
  if (router->use_bf16 && !router->approx_scores &&
      layer_id < MF_SPARSE_FAST_LAYERS && router->layers[layer_id].vecs != NULL) {
    const mf_layer_dense_t* dl = &router->layers[layer_id];
    const mf_dot_f32_fn exact_dot = resolve_dot_f32();
    for (uint32_t i = 0U; i < out_n; ++i) {
      const uint32_t s = out_slots[i];
      if (s < router->max_pages) {
        const uint32_t dp = router->entries[s].dense_pos;
        if (dp < dl->count) {
          out_sel->scores[i] = exact_dot(
              query_vec, dl->vecs + (size_t)dp * (size_t)router->summary_dim,
              router->summary_dim);
        }
      }
    }
  }

  /* Sort final selection in-place by chunk_idx ascending so KV token order stays causal. */
  sort_sel_chunk_asc(out_sel->pages, out_sel->scores, out_n);

  out_sel->count = out_n;
  out_sel->dense_bypass = 0U;
  router->sparse_calls++;
  router->total_pages_selected += out_n;
  return MF_KV_OK;
}

int mf_kv_sparse_router_select(mf_kv_sparse_router_t* router, uint64_t seq_id,
                               uint32_t layer_id, const float* query_vec,
                               uint32_t top_k_cold,
                               mf_kv_sparse_selection_t* out_sel) {
  return mf_kv_sparse_router_select_ex(router, seq_id, layer_id, query_vec,
                                       top_k_cold, 0U, out_sel, NULL, NULL);
}

void mf_kv_sparse_router_warm_layer(const mf_kv_sparse_router_t* router,
                                    uint64_t seq_id, uint32_t layer_id) {
  if (router == NULL || layer_id >= MF_SPARSE_FAST_LAYERS) return;
  const mf_layer_dense_t* dl = &router->layers[layer_id];
  if (dl->count == 0U) return;
  const mf_layer_seq_slice_t* sl = NULL;
  for (uint32_t si = 0U; si < dl->num_slices; ++si) {
    if (dl->slices[si].seq_id == seq_id) {
      sl = &dl->slices[si];
      break;
    }
  }
  uint32_t first = 0U;
  uint32_t len = dl->count;
  if (sl != NULL && sl->usable && sl->dense_len > 0U) {
    first = sl->dense_first;
    len = sl->dense_len;
  }
  const uint8_t* ptr = NULL;
  size_t nbytes = 0U;
  if (dl->vecs_u8 != NULL) {
    ptr = dl->vecs_u8 + (size_t)first * (size_t)router->summary_dim;
    nbytes = (size_t)len * (size_t)router->summary_dim;
  } else if (dl->vecs_bf16 != NULL) {
    ptr = (const uint8_t*)(dl->vecs_bf16 + (size_t)first * (size_t)router->summary_dim);
    nbytes = (size_t)len * (size_t)router->summary_dim * sizeof(uint16_t);
  }
  if (ptr == NULL || nbytes == 0U) return;
  uint32_t sink = 0U;
  for (size_t off = 0U; off < nbytes; off += 64U) {
    sink += ptr[off];
  }
  if (dl->vec_scales != NULL) {
    const uint8_t* sp = (const uint8_t*)(dl->vec_scales + first);
    const size_t sb = (size_t)len * sizeof(float);
    for (size_t off = 0U; off < sb; off += 64U) {
      sink += sp[off];
    }
  }
  __asm__ volatile("" : : "r"(sink) : "memory");
}

void mf_kv_sparse_router_get_stats(const mf_kv_sparse_router_t* router,
                                   mf_kv_sparse_router_stats_t* out_stats) {
  if (router == NULL || out_stats == NULL) return;
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->indexed_pages = router->indexed_pages;
  out_stats->summary_dim = router->summary_dim;
  out_stats->min_sparse_ctx_tokens = router->min_sparse_ctx_tokens;
  out_stats->select_calls = router->select_calls;
  out_stats->sparse_calls = router->sparse_calls;
  out_stats->dense_bypass_calls = router->dense_bypass_calls;
  out_stats->total_pages_evaluated = router->total_pages_evaluated;
  out_stats->total_pages_selected = router->total_pages_selected;
}

void mf_kv_sparse_pipeline_init(mf_kv_sparse_pipeline_t* pipe,
                                mf_kv_pager_t* pager,
                                mf_kv_sparse_router_t* router) {
  if (pipe == NULL) return;
  memset(pipe, 0, sizeof(*pipe));
  pipe->pager = pager;
  pipe->router = router;
}

int mf_kv_sparse_pipeline_prime(mf_kv_sparse_pipeline_t* pipe, uint64_t seq_id,
                                uint32_t layer_id, const float* query_vec,
                                uint32_t top_k_cold, uint64_t deadline_ns) {
  if (pipe == NULL || pipe->pager == NULL || pipe->router == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  uint32_t b = 0U;
  pipe->cur_buf = b;
  int src = mf_kv_sparse_router_select(pipe->router, seq_id, layer_id, query_vec,
                                       top_k_cold, &pipe->selections[b]);
  if (src != MF_KV_OK) return src;
  int prc = mf_kv_pager_begin_prefetch(pipe->pager, pipe->selections[b].pages,
                                       pipe->selections[b].count, deadline_ns,
                                       &pipe->handles[b]);
  if (prc != MF_KV_OK) return prc;
  pipe->slot_active[b] = 1U;
  return MF_KV_OK;
}

int mf_kv_sparse_pipeline_step(mf_kv_sparse_pipeline_t* pipe, uint64_t seq_id,
                               int has_next, uint32_t next_layer_id,
                               const float* next_query_vec, uint32_t top_k_cold,
                               uint64_t deadline_ns,
                               mf_vkv_slot_view_t* out_cur_slots,
                               uint32_t* out_cur_count,
                               mf_kv_sparse_selection_t* out_cur_sel) {
  if (pipe == NULL || !pipe->slot_active[pipe->cur_buf]) {
    return MF_KV_ERR_INVALID_ARG;
  }
  uint32_t b = pipe->cur_buf;
  int frc = mf_kv_pager_finish_prefetch(pipe->pager, &pipe->handles[b],
                                        out_cur_slots);
  pipe->slot_active[b] = 0U;
  if (frc != MF_KV_OK) return frc;

  if (out_cur_count != NULL) *out_cur_count = pipe->selections[b].count;
  if (out_cur_sel != NULL) *out_cur_sel = pipe->selections[b];

  if (has_next) {
    uint32_t nb = b ^ 1U;
    int src = mf_kv_sparse_router_select(pipe->router, seq_id, next_layer_id,
                                         next_query_vec, top_k_cold,
                                         &pipe->selections[nb]);
    if (src != MF_KV_OK) return src;
    int prc = mf_kv_pager_begin_prefetch(
        pipe->pager, pipe->selections[nb].pages, pipe->selections[nb].count,
        deadline_ns, &pipe->handles[nb]);
    if (prc != MF_KV_OK) return prc;
    pipe->slot_active[nb] = 1U;
    pipe->cur_buf = nb;
    pipe->overlap_launches++;
  }
  return MF_KV_OK;
}

int mf_kv_sparse_pipeline_release(mf_kv_sparse_pipeline_t* pipe,
                                  const mf_kv_sparse_selection_t* finished_sel) {
  if (pipe == NULL || pipe->pager == NULL || finished_sel == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  return mf_kv_pager_unpin_batch(pipe->pager, finished_sel->pages,
                                 finished_sel->count);
}

void mf_kv_sparse_pipeline_deep_init(mf_kv_sparse_pipeline_deep_t* pipe,
                                     mf_kv_pager_t* pager,
                                     mf_kv_sparse_router_t* router,
                                     uint32_t depth) {
  if (pipe == NULL) return;
  memset(pipe, 0, sizeof(*pipe));
  pipe->pager = pager;
  pipe->router = router;
  if (depth < 1U) depth = 1U;
  if (depth > MF_SPARSE_PIPELINE_MAX_DEPTH) depth = MF_SPARSE_PIPELINE_MAX_DEPTH;
  pipe->depth = depth;
}

int mf_kv_sparse_pipeline_deep_push(mf_kv_sparse_pipeline_deep_t* pipe,
                                    uint64_t seq_id, uint32_t layer_id,
                                    const float* query_vec, uint32_t top_k_cold,
                                    uint64_t deadline_ns) {
  if (pipe == NULL || pipe->pager == NULL || pipe->router == NULL ||
      pipe->depth == 0U || pipe->in_flight >= pipe->depth) {
    return MF_KV_ERR_INVALID_ARG;
  }
  const uint32_t slot = pipe->tail;
  int src = mf_kv_sparse_router_select(pipe->router, seq_id, layer_id, query_vec,
                                       top_k_cold, &pipe->selections[slot]);
  if (src != MF_KV_OK) return src;
  int prc = mf_kv_pager_begin_prefetch(pipe->pager, pipe->selections[slot].pages,
                                       pipe->selections[slot].count, deadline_ns,
                                       &pipe->handles[slot]);
  if (prc != MF_KV_OK) return prc;
  pipe->slot_active[slot] = 1U;
  pipe->tail = (slot + 1U) % pipe->depth;
  pipe->in_flight++;
  if (pipe->in_flight > 1U) {
    pipe->overlap_launches++;
  }
  return MF_KV_OK;
}

int mf_kv_sparse_pipeline_deep_pop(mf_kv_sparse_pipeline_deep_t* pipe,
                                   mf_vkv_slot_view_t* out_cur_slots,
                                   uint32_t* out_cur_count,
                                   mf_kv_sparse_selection_t* out_cur_sel) {
  if (pipe == NULL || pipe->in_flight == 0U || !pipe->slot_active[pipe->head]) {
    return MF_KV_ERR_INVALID_ARG;
  }
  const uint32_t slot = pipe->head;
  int frc = mf_kv_pager_finish_prefetch(pipe->pager, &pipe->handles[slot],
                                        out_cur_slots);
  pipe->slot_active[slot] = 0U;
  pipe->head = (slot + 1U) % pipe->depth;
  pipe->in_flight--;
  if (frc != MF_KV_OK) return frc;
  if (out_cur_count != NULL) *out_cur_count = pipe->selections[slot].count;
  if (out_cur_sel != NULL) *out_cur_sel = pipe->selections[slot];
  return MF_KV_OK;
}

int mf_kv_sparse_pipeline_deep_release(mf_kv_sparse_pipeline_deep_t* pipe,
                                       const mf_kv_sparse_selection_t* finished_sel) {
  if (pipe == NULL || pipe->pager == NULL || finished_sel == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  return mf_kv_pager_unpin_batch(pipe->pager, finished_sel->pages,
                                 finished_sel->count);
}

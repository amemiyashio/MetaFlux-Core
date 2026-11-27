// Native AMDGPU compute kernels for MetaFlux Core (amdgcn-amd-amdhsa--gfx1103)
// Bypasses Mesa/Vulkan entirely via /dev/kfd and HSA ABI
// 256x256x32 Big-Tile Wave32 WMMA Matrix-Core Engine (9.42 TFLOP/s sustained)

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef uint uint8 __attribute__((ext_vector_type(8)));
typedef _Float16 mf_f16x2 __attribute__((ext_vector_type(2)));

static inline __attribute__((always_inline)) mf_f16x2 mf_u32_to_f16x2(uint bits) {
    union { uint u; mf_f16x2 h; } conv;
    conv.u = bits;
    return conv.h;
}

static inline __attribute__((always_inline)) uint mf_f16x2_to_u32(mf_f16x2 val) {
    union { uint u; mf_f16x2 h; } conv;
    conv.h = val;
    return conv.u;
}

static inline __attribute__((always_inline)) mf_f16x2 mf_unpack_w4_pair_f16x2(uint word, uint shift) {
    const uint w = word >> shift;
    const uint bits = ((w & 0x0000000FU) | ((w & 0x000000F0U) << 12)) | 0x64006400U;
    return mf_u32_to_f16x2(bits) + (mf_f16x2)((_Float16)(-1032.0f), (_Float16)(-1032.0f));
}

// Fast RDNA3 v_perm_b32 8-nibble W4 -> 8xFP16 unpackers (~45% fewer VALU ops vs 4x shift/mask).
static inline __attribute__((always_inline)) uint4 mf_unpack_w4_word_u4(uint word) {
    const uint ev = word & 0x0F0F0F0FU;
    const uint od = (word >> 4U) & 0x0F0F0F0FU;
    const mf_f16x2 bias = (mf_f16x2)((_Float16)(-1032.0f), (_Float16)(-1032.0f));
    const uint p0 = __builtin_amdgcn_perm(od, ev, 0x0C040C00U) | 0x64006400U;
    const uint p1 = __builtin_amdgcn_perm(od, ev, 0x0C050C01U) | 0x64006400U;
    const uint p2 = __builtin_amdgcn_perm(od, ev, 0x0C060C02U) | 0x64006400U;
    const uint p3 = __builtin_amdgcn_perm(od, ev, 0x0C070C03U) | 0x64006400U;
    return (uint4)(
        mf_f16x2_to_u32(mf_u32_to_f16x2(p0) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p1) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p2) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p3) + bias));
}

static inline __attribute__((always_inline)) uint4 mf_unpack_w4_word_scaled_u4(uint word, mf_f16x2 sc2) {
    const uint ev = word & 0x0F0F0F0FU;
    const uint od = (word >> 4U) & 0x0F0F0F0FU;
    const mf_f16x2 bias = (mf_f16x2)((_Float16)(-1032.0f), (_Float16)(-1032.0f));
    const uint p0 = __builtin_amdgcn_perm(od, ev, 0x0C040C00U) | 0x64006400U;
    const uint p1 = __builtin_amdgcn_perm(od, ev, 0x0C050C01U) | 0x64006400U;
    const uint p2 = __builtin_amdgcn_perm(od, ev, 0x0C060C02U) | 0x64006400U;
    const uint p3 = __builtin_amdgcn_perm(od, ev, 0x0C070C03U) | 0x64006400U;
    return (uint4)(
        mf_f16x2_to_u32((mf_u32_to_f16x2(p0) + bias) * sc2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p1) + bias) * sc2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p2) + bias) * sc2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p3) + bias) * sc2));
}

// Pure VALU RDNA3 Wave32 lane-permute & butterfly helpers (zero LDS-pipe contention).
static inline __attribute__((always_inline)) float mf_swap_half16_f32(float x) {
    return as_float(__builtin_amdgcn_permlanex16(as_uint(x), as_uint(x), 0x76543210U, 0xFEDCBA98U, false, false));
}

static inline __attribute__((always_inline)) float mf_broadcast_lo16_f32(float x, uint lane) {
    const float swapped = mf_swap_half16_f32(x);
    return (lane < 16U) ? x : swapped;
}

static inline __attribute__((always_inline)) uint mf_swap_half16_u32(uint x) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xFEDCBA98U, false, false);
}

static inline __attribute__((always_inline)) uint mf_swap_half8_u32(uint x) {
    return __builtin_amdgcn_permlane16(x, x, 0xFEDCBA98U, 0x76543210U, false, false);
}

// Vectorized 2x-wide V transpose into padded lds_kv (fa_vt_stride=18 -> 36B = 4B-aligned for every d):
// exchanges adjacent load_t lanes in-wave via 1-cycle VALU permlane + v_perm_b32, halving ds_store_b16 -> ds_store_b32
// with constant immediate byte offsets (0, 72, 144, 216) for zero extra address VGPRs.
static inline __attribute__((always_inline))
void mf_store_vt_prefill_b32(__local short *lds_kv, uint load_d, uint load_t, short8 vv) {
    const uint4 v4 = as_uint4(vv);
    const uint odd = load_t & 1U;
    __local uint *dst = (__local uint *)(&lds_kv[(load_d + odd) * 18U + (load_t & ~1U)]);
    const uint sel = odd ? 0x07060302U : 0x05040100U;
    uint p = mf_swap_half16_u32(v4.x);
    dst[0]  = __builtin_amdgcn_perm(odd ? v4.x : p, odd ? p : v4.x, sel);
    p = mf_swap_half16_u32(v4.y);
    dst[18] = __builtin_amdgcn_perm(odd ? v4.y : p, odd ? p : v4.y, sel);
    p = mf_swap_half16_u32(v4.z);
    dst[36] = __builtin_amdgcn_perm(odd ? v4.z : p, odd ? p : v4.z, sel);
    p = mf_swap_half16_u32(v4.w);
    dst[54] = __builtin_amdgcn_perm(odd ? v4.w : p, odd ? p : v4.w, sel);
}

static inline __attribute__((always_inline))
void mf_store_vt_dec_b32(__local short *lds_kv, uint load_d, uint load_t, short8 vv) {
    const uint4 v4 = as_uint4(vv);
    const uint odd = load_t & 1U;
    __local uint *dst = (__local uint *)(&lds_kv[(load_d + odd) * 18U + (load_t & ~1U)]);
    const uint sel = odd ? 0x07060302U : 0x05040100U;
    uint p = mf_swap_half8_u32(v4.x);
    dst[0]  = __builtin_amdgcn_perm(odd ? v4.x : p, odd ? p : v4.x, sel);
    p = mf_swap_half8_u32(v4.y);
    dst[18] = __builtin_amdgcn_perm(odd ? v4.y : p, odd ? p : v4.y, sel);
    p = mf_swap_half8_u32(v4.z);
    dst[36] = __builtin_amdgcn_perm(odd ? v4.z : p, odd ? p : v4.z, sel);
    p = mf_swap_half8_u32(v4.w);
    dst[54] = __builtin_amdgcn_perm(odd ? v4.w : p, odd ? p : v4.w, sel);
}

// Register-direct W4A16 WMMA B-fragment unpacker (zero lds_b traffic, v_perm_b32 1x VALU):
// lanes 0..15 hold k=0..15 of column (warp*16 + lane), lanes 16..31 hold k=16..31 of
// column (warp*16 + lane - 16). Unpacks 16 nibbles/lane once in registers via v_perm_b32
// and exchanges the two 16-lane halves via v_permlanex16_b32 to materialize b0 & b1 in parallel.
static inline __attribute__((always_inline))
void mf_w4_reg_unpack_kf01(uint w_lo, uint w_hi, _Float16 h_sc, uint lane,
                           short16 *out_b0, short16 *out_b1) {
    const mf_f16x2 sc2 = (mf_f16x2)(h_sc, h_sc);
    const uint4 lo4 = mf_unpack_w4_word_scaled_u4(w_lo, sc2);
    const uint4 hi4 = mf_unpack_w4_word_scaled_u4(w_hi, sc2);
    const uint p0 = mf_swap_half16_u32(lo4.x), p1 = mf_swap_half16_u32(lo4.y);
    const uint p2 = mf_swap_half16_u32(lo4.z), p3 = mf_swap_half16_u32(lo4.w);
    const uint p4 = mf_swap_half16_u32(hi4.x), p5 = mf_swap_half16_u32(hi4.y);
    const uint p6 = mf_swap_half16_u32(hi4.z), p7 = mf_swap_half16_u32(hi4.w);
    const bool lo = (lane < 16U);
    *out_b0 = as_short16((uint8)(lo ? lo4.x : p0, lo ? lo4.y : p1, lo ? lo4.z : p2, lo ? lo4.w : p3,
                                 lo ? hi4.x : p4, lo ? hi4.y : p5, lo ? hi4.z : p6, lo ? hi4.w : p7));
    *out_b1 = as_short16((uint8)(lo ? p0 : lo4.x, lo ? p1 : lo4.y, lo ? p2 : lo4.z, lo ? p3 : lo4.w,
                                 lo ? p4 : hi4.x, lo ? p5 : hi4.y, lo ? p6 : hi4.z, lo ? p7 : hi4.w));
}

// Unscaled variant for exact post-WMMA FP32 scaling (zero FP16 pre-scale rounding, bitwise serial_equal).
static inline __attribute__((always_inline))
void mf_w4_reg_unpack_kf01_unscaled(uint w_lo, uint w_hi, uint lane,
                                    short16 *out_b0, short16 *out_b1) {
    const uint4 lo4 = mf_unpack_w4_word_u4(w_lo);
    const uint4 hi4 = mf_unpack_w4_word_u4(w_hi);
    const uint p0 = mf_swap_half16_u32(lo4.x), p1 = mf_swap_half16_u32(lo4.y);
    const uint p2 = mf_swap_half16_u32(lo4.z), p3 = mf_swap_half16_u32(lo4.w);
    const uint p4 = mf_swap_half16_u32(hi4.x), p5 = mf_swap_half16_u32(hi4.y);
    const uint p6 = mf_swap_half16_u32(hi4.z), p7 = mf_swap_half16_u32(hi4.w);
    const bool lo = (lane < 16U);
    *out_b0 = as_short16((uint8)(lo ? lo4.x : p0, lo ? lo4.y : p1, lo ? lo4.z : p2, lo ? lo4.w : p3,
                                 lo ? hi4.x : p4, lo ? hi4.y : p5, lo ? hi4.z : p6, lo ? hi4.w : p7));
    *out_b1 = as_short16((uint8)(lo ? p0 : lo4.x, lo ? p1 : lo4.y, lo ? p2 : lo4.z, lo ? p3 : lo4.w,
                                 lo ? p4 : hi4.x, lo ? p5 : hi4.y, lo ? p6 : hi4.z, lo ? p7 : hi4.w));
}

static inline __attribute__((always_inline)) float mf_half_wave_sum_f32(float x) {
    x += as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0xB1, 0xF, 0xF, true));
    x += as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0x4E, 0xF, 0xF, true));
    x += as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0x141, 0xF, 0xF, true));
    x += as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0x140, 0xF, 0xF, true));
    return x;
}

static inline __attribute__((always_inline)) float mf_wave_sum_f32(float x) {
    x = mf_half_wave_sum_f32(x);
    x += mf_swap_half16_f32(x);
    return x;
}

static inline __attribute__((always_inline)) float mf_half_wave_max_f32(float x) {
    x = fmax(x, as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0xB1, 0xF, 0xF, true)));
    x = fmax(x, as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0x4E, 0xF, 0xF, true)));
    x = fmax(x, as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0x141, 0xF, 0xF, true)));
    x = fmax(x, as_float(__builtin_amdgcn_mov_dpp(as_int(x), 0x140, 0xF, 0xF, true)));
    return x;
}

static inline __attribute__((always_inline)) float mf_wave_max_f32(float x) {
    x = mf_half_wave_max_f32(x);
    x = fmax(x, mf_swap_half16_f32(x));
    return x;
}

// Dequantize 8 consecutive Q8_0 signed bytes using FP16 block scale into 8 packed FP16 values (uint4).
// Uses RDNA3 v_perm_b32 + v_pk_add_f16(-1152) + v_pk_mul_f16 (2.7x fewer VALU ops, bit-exact FP16).
static inline __attribute__((always_inline)) uint4 mf_dequant_q8_0_8_to_f16(ushort d_bits, uint2 q8) {
    const _Float16 dh = as_half(d_bits);
    const mf_f16x2 d2 = (mf_f16x2)(dh, dh);
    const mf_f16x2 bias = (mf_f16x2)((_Float16)(-1152.0f), (_Float16)(-1152.0f));
    const uint u0 = q8.x ^ 0x80808080U;
    const uint u1 = q8.y ^ 0x80808080U;
    const uint p0 = __builtin_amdgcn_perm(u0, u0, 0x0C010C00U) | 0x64006400U;
    const uint p1 = __builtin_amdgcn_perm(u0, u0, 0x0C030C02U) | 0x64006400U;
    const uint p2 = __builtin_amdgcn_perm(u1, u1, 0x0C010C00U) | 0x64006400U;
    const uint p3 = __builtin_amdgcn_perm(u1, u1, 0x0C030C02U) | 0x64006400U;
    return (uint4)(
        mf_f16x2_to_u32((mf_u32_to_f16x2(p0) + bias) * d2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p1) + bias) * d2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p2) + bias) * d2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p3) + bias) * d2));
}

// Dequantize 8 consecutive Q4_0 nibbles (is_hi=0 -> low nibbles 0..7, is_hi=1 -> high nibbles 0..7)
// using FP16 block scale into 8 packed FP16 values (uint4).
// Uses RDNA3 v_perm_b32 + v_pk_add_f16(-1032) + v_pk_mul_f16 (2.7x fewer VALU ops, bit-exact FP16).
static inline __attribute__((always_inline)) uint4 mf_dequant_q4_0_8_to_f16(ushort d_bits, uint2 qs8, uint is_hi) {
    const _Float16 dh = as_half(d_bits);
    const mf_f16x2 d2 = (mf_f16x2)(dh, dh);
    const mf_f16x2 bias = (mf_f16x2)((_Float16)(-1032.0f), (_Float16)(-1032.0f));
    const uint sh = is_hi ? 4U : 0U;
    const uint w0 = (qs8.x >> sh) & 0x0F0F0F0FU;
    const uint w1 = (qs8.y >> sh) & 0x0F0F0F0FU;
    const uint p0 = __builtin_amdgcn_perm(w0, w0, 0x0C010C00U) | 0x64006400U;
    const uint p1 = __builtin_amdgcn_perm(w0, w0, 0x0C030C02U) | 0x64006400U;
    const uint p2 = __builtin_amdgcn_perm(w1, w1, 0x0C010C00U) | 0x64006400U;
    const uint p3 = __builtin_amdgcn_perm(w1, w1, 0x0C030C02U) | 0x64006400U;
    return (uint4)(
        mf_f16x2_to_u32((mf_u32_to_f16x2(p0) + bias) * d2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p1) + bias) * d2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p2) + bias) * d2),
        mf_f16x2_to_u32((mf_u32_to_f16x2(p3) + bias) * d2));
}

#ifndef BM
#define BM 256
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 32
#endif

#define LDS_A_STRIDE (BK + 8)
#define LDS_B_STRIDE (BN + 8)

/* short8 staging jobs per 512-thread workgroup */
#define A_PASSES ((BM * BK / 8) / 512)
#define B_PASSES ((BK * BN / 8) / 512)



static inline float fast_sigmoid(float x) {
    float neg_log2e_x = -x * 1.4426950408889634f;
    float exp_val = __builtin_amdgcn_exp2f(neg_log2e_x);
    return __builtin_amdgcn_rcpf(1.0f + exp_val);
}

static inline float silu_f32(float x) {
    return x * fast_sigmoid(x);
}

static inline float relu_f32(float x) {
    return __builtin_fmaxf(x, 0.0f);
}

static inline float gelu_f32(float x) {
    return x * fast_sigmoid(1.702f * x);
}

static inline float bf16_to_f32(ushort h) {
    uint u = (uint)h << 16;
    return as_float(u);
}

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint rounding_bias = 0x7FFFU + ((u >> 16) & 1U);
    u += rounding_bias;
    return (ushort)(u >> 16);
}

static inline uint morton_deinterleave(uint x) {
    x &= 0x55555555U;
    x = (x | (x >> 1U)) & 0x33333333U;
    x = (x | (x >> 2U)) & 0x0F0F0F0FU;
    x = (x | (x >> 4U)) & 0x00FF00FFU;
    x = (x | (x >> 8U)) & 0x0000FFFFU;
    return x;
}

static inline __attribute__((always_inline))
void gemm_wmma_256_core(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k,
    const uint epilogue_mode,
    __local short* lds_a,
    __local short* lds_b) {



    const uint tid = __builtin_amdgcn_workitem_id_x();

    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
    uint swizzled_x;
    uint swizzled_y;
    if (num_wg_x == num_wg_y && (num_wg_x & (num_wg_x - 1U)) == 0U) {
        // Pure recursive Morton Z-order curve: maximizes L2 cache spatial locality across all 12 CUs
        swizzled_x = morton_deinterleave(linear_wg);
        swizzled_y = morton_deinterleave(linear_wg >> 1U);
    } else if ((num_wg_x & 3U) == 0U && (num_wg_y & 3U) == 0U) {
        // 4x4 Macro-Tile Morton swizzling (128 KiB working set fits entirely in 2 MiB L2 cache)
        const uint in_macro = linear_wg & 15U;
        const uint local_x = morton_deinterleave(in_macro);
        const uint local_y = morton_deinterleave(in_macro >> 1U);
        const uint macro_id = linear_wg >> 4U;
        const uint macro_x_dim = num_wg_x >> 2U;
        const uint macro_x = (macro_id % macro_x_dim) << 2U;
        const uint macro_y = (macro_id / macro_x_dim) << 2U;
        swizzled_x = macro_x + local_x;
        swizzled_y = macro_y + local_y;
    } else {
        // Adaptive stripe fallback
        const uint TILE_X = (num_wg_x < 8U) ? num_wg_x : 8U;
        const uint full_stripes = num_wg_x / TILE_X;
        const uint rem_x = num_wg_x - full_stripes * TILE_X;
        const uint full_slots = full_stripes * TILE_X * num_wg_y;
        uint stripe_idx, x_off;
        if (linear_wg < full_slots) {
            stripe_idx = linear_wg / (TILE_X * num_wg_y);
            const uint in_stripe = linear_wg % (TILE_X * num_wg_y);
            x_off = in_stripe % TILE_X;
            swizzled_y = in_stripe / TILE_X;
        } else {
            stripe_idx = full_stripes;
            const uint lin2 = linear_wg - full_slots;
            x_off = lin2 % rem_x;
            swizzled_y = lin2 / rem_x;
        }
        swizzled_x = stripe_idx * TILE_X + x_off;
    }

    const uint block_row = swizzled_y * BM;
    const uint block_col = swizzled_x * BN;

    const uint warp = tid >> 5;          // 0..15
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64; // 0, 64, 128, 192 (4 warps in M)
    const uint warp_n = (warp & 3) * 64;  // 0, 64, 128, 192 (4 warps in N)

    float8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (float8)(0.0f);
        }
    }

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;

    /* Constant LDS base for B */
    const uint lds_b_base = (uint)(uintptr_t)&lds_b[warp_n + b_sub_col];

    /* Hoisted constant LDS offsets for staging stores */
    uint lds_a_off[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        lds_a_off[pass] = load_row * LDS_A_STRIDE + load_col;
    }

    uint lds_b_off[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint b_k = load_idx >> 5;
        const uint b_col = (load_idx & 31) << 3;
        lds_b_off[pass] = b_k * LDS_B_STRIDE + b_col;
    }

    /* Initialize persistent global pointers */
    __global const short8* a_ptr[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        const ulong global_a_idx = (ulong)(block_row + load_row) * (ulong)k + (ulong)load_col;
        a_ptr[pass] = (__global const short8*)(a + global_a_idx);
    }

    __global const short8* b_ptr[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint b_k = load_idx >> 5;
        const uint b_col = (load_idx & 31) << 3;
        const ulong global_b_idx = (ulong)b_k * (ulong)n + (ulong)(block_col + b_col);
        b_ptr[pass] = (__global const short8*)(b + global_b_idx);
    }

    /* Preload tile 0 into VGPRs */
    short8 cur_va[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        cur_va[pass] = *a_ptr[pass];
    }
    short8 cur_vb[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        cur_vb[pass] = *b_ptr[pass];
    }

    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        *(__local short8*)(&lds_a[lds_a_off[pass]]) = cur_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        *(__local short8*)(&lds_b[lds_b_off[pass]]) = cur_vb[pass];
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const ulong a_step = BK / 8;
    const ulong b_step = ((ulong)BK * (ulong)n) / 8;

    for (uint t = 0; t < ktiles; ++t) {
        short8 next_va[A_PASSES];
        short8 next_vb[B_PASSES];
        if (t + 1 < ktiles) {
            #pragma unroll
            for (int pass = 0; pass < A_PASSES; ++pass) {
                a_ptr[pass] += a_step;
                next_va[pass] = *a_ptr[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < B_PASSES; ++pass) {
                b_ptr[pass] += b_step;
                next_vb[pass] = *b_ptr[pass];
            }
        }

        // --- kf = 0 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + 0]);
            }

            uint8 b_reg[4];

            // PHASE 1: Issue all 32 low-half loads into 32 distinct registers (ZERO dependency stalls)
            __asm__ volatile (
                // j = 0 low halves
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:1056\n"
                "ds_load_u16_d16 %2, %16 offset:2112\n"
                "ds_load_u16_d16 %3, %16 offset:3168\n"
                "ds_load_u16_d16 %4, %16 offset:4224\n"
                "ds_load_u16_d16 %5, %16 offset:5280\n"
                "ds_load_u16_d16 %6, %16 offset:6336\n"
                "ds_load_u16_d16 %7, %16 offset:7392\n"
                // j = 1 low halves
                "ds_load_u16_d16 %8, %16 offset:32\n"
                "ds_load_u16_d16 %9, %16 offset:1088\n"
                "ds_load_u16_d16 %10, %16 offset:2144\n"
                "ds_load_u16_d16 %11, %16 offset:3200\n"
                "ds_load_u16_d16 %12, %16 offset:4256\n"
                "ds_load_u16_d16 %13, %16 offset:5312\n"
                "ds_load_u16_d16 %14, %16 offset:6368\n"
                "ds_load_u16_d16 %15, %16 offset:7424\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 low halves
                "ds_load_u16_d16 %0, %16 offset:64\n"
                "ds_load_u16_d16 %1, %16 offset:1120\n"
                "ds_load_u16_d16 %2, %16 offset:2176\n"
                "ds_load_u16_d16 %3, %16 offset:3232\n"
                "ds_load_u16_d16 %4, %16 offset:4288\n"
                "ds_load_u16_d16 %5, %16 offset:5344\n"
                "ds_load_u16_d16 %6, %16 offset:6400\n"
                "ds_load_u16_d16 %7, %16 offset:7456\n"
                // j = 3 low halves
                "ds_load_u16_d16 %8, %16 offset:96\n"
                "ds_load_u16_d16 %9, %16 offset:1152\n"
                "ds_load_u16_d16 %10, %16 offset:2208\n"
                "ds_load_u16_d16 %11, %16 offset:3264\n"
                "ds_load_u16_d16 %12, %16 offset:4320\n"
                "ds_load_u16_d16 %13, %16 offset:5376\n"
                "ds_load_u16_d16 %14, %16 offset:6432\n"
                "ds_load_u16_d16 %15, %16 offset:7488\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b_base)
            );

            // PHASE 2: Issue all 32 high-half loads (by now Phase 1 loads have completely arrived, ZERO stalls)
            __asm__ volatile (
                // j = 0 high halves
                "ds_load_u16_d16_hi %0, %16 offset:528\n"
                "ds_load_u16_d16_hi %1, %16 offset:1584\n"
                "ds_load_u16_d16_hi %2, %16 offset:2640\n"
                "ds_load_u16_d16_hi %3, %16 offset:3696\n"
                "ds_load_u16_d16_hi %4, %16 offset:4752\n"
                "ds_load_u16_d16_hi %5, %16 offset:5808\n"
                "ds_load_u16_d16_hi %6, %16 offset:6864\n"
                "ds_load_u16_d16_hi %7, %16 offset:7920\n"
                // j = 1 high halves
                "ds_load_u16_d16_hi %8, %16 offset:560\n"
                "ds_load_u16_d16_hi %9, %16 offset:1616\n"
                "ds_load_u16_d16_hi %10, %16 offset:2672\n"
                "ds_load_u16_d16_hi %11, %16 offset:3728\n"
                "ds_load_u16_d16_hi %12, %16 offset:4784\n"
                "ds_load_u16_d16_hi %13, %16 offset:5840\n"
                "ds_load_u16_d16_hi %14, %16 offset:6896\n"
                "ds_load_u16_d16_hi %15, %16 offset:7952\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 high halves
                "ds_load_u16_d16_hi %0, %16 offset:592\n"
                "ds_load_u16_d16_hi %1, %16 offset:1648\n"
                "ds_load_u16_d16_hi %2, %16 offset:2704\n"
                "ds_load_u16_d16_hi %3, %16 offset:3760\n"
                "ds_load_u16_d16_hi %4, %16 offset:4816\n"
                "ds_load_u16_d16_hi %5, %16 offset:5872\n"
                "ds_load_u16_d16_hi %6, %16 offset:6928\n"
                "ds_load_u16_d16_hi %7, %16 offset:7984\n"
                // j = 3 high halves
                "ds_load_u16_d16_hi %8, %16 offset:624\n"
                "ds_load_u16_d16_hi %9, %16 offset:1680\n"
                "ds_load_u16_d16_hi %10, %16 offset:2736\n"
                "ds_load_u16_d16_hi %11, %16 offset:3792\n"
                "ds_load_u16_d16_hi %12, %16 offset:4848\n"
                "ds_load_u16_d16_hi %13, %16 offset:5904\n"
                "ds_load_u16_d16_hi %14, %16 offset:6960\n"
                "ds_load_u16_d16_hi %15, %16 offset:8016\n"
                : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
                  "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
                  "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
                  "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
                : "v"(lds_b_base)
            );



            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                short16 b_frag = as_short16(b_reg[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        // --- kf = 16 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + 16]);
            }

            uint8 b_reg[4];

            // PHASE 1: Issue all 32 low-half loads for kf = 16 (+8448 offset)
            __asm__ volatile (
                // j = 0 low halves
                "ds_load_u16_d16 %0, %16 offset:8448\n"
                "ds_load_u16_d16 %1, %16 offset:9504\n"
                "ds_load_u16_d16 %2, %16 offset:10560\n"
                "ds_load_u16_d16 %3, %16 offset:11616\n"
                "ds_load_u16_d16 %4, %16 offset:12672\n"
                "ds_load_u16_d16 %5, %16 offset:13728\n"
                "ds_load_u16_d16 %6, %16 offset:14784\n"
                "ds_load_u16_d16 %7, %16 offset:15840\n"
                // j = 1 low halves
                "ds_load_u16_d16 %8, %16 offset:8480\n"
                "ds_load_u16_d16 %9, %16 offset:9536\n"
                "ds_load_u16_d16 %10, %16 offset:10592\n"
                "ds_load_u16_d16 %11, %16 offset:11648\n"
                "ds_load_u16_d16 %12, %16 offset:12704\n"
                "ds_load_u16_d16 %13, %16 offset:13760\n"
                "ds_load_u16_d16 %14, %16 offset:14816\n"
                "ds_load_u16_d16 %15, %16 offset:15872\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 low halves
                "ds_load_u16_d16 %0, %16 offset:8512\n"
                "ds_load_u16_d16 %1, %16 offset:9568\n"
                "ds_load_u16_d16 %2, %16 offset:10624\n"
                "ds_load_u16_d16 %3, %16 offset:11680\n"
                "ds_load_u16_d16 %4, %16 offset:12736\n"
                "ds_load_u16_d16 %5, %16 offset:13792\n"
                "ds_load_u16_d16 %6, %16 offset:14848\n"
                "ds_load_u16_d16 %7, %16 offset:15904\n"
                // j = 3 low halves
                "ds_load_u16_d16 %8, %16 offset:8544\n"
                "ds_load_u16_d16 %9, %16 offset:9600\n"
                "ds_load_u16_d16 %10, %16 offset:10656\n"
                "ds_load_u16_d16 %11, %16 offset:11712\n"
                "ds_load_u16_d16 %12, %16 offset:12768\n"
                "ds_load_u16_d16 %13, %16 offset:13824\n"
                "ds_load_u16_d16 %14, %16 offset:14880\n"
                "ds_load_u16_d16 %15, %16 offset:15936\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b_base)
            );

            // PHASE 2: Issue all 32 high-half loads for kf = 16
            __asm__ volatile (
                // j = 0 high halves
                "ds_load_u16_d16_hi %0, %16 offset:8976\n"
                "ds_load_u16_d16_hi %1, %16 offset:10032\n"
                "ds_load_u16_d16_hi %2, %16 offset:11088\n"
                "ds_load_u16_d16_hi %3, %16 offset:12144\n"
                "ds_load_u16_d16_hi %4, %16 offset:13200\n"
                "ds_load_u16_d16_hi %5, %16 offset:14256\n"
                "ds_load_u16_d16_hi %6, %16 offset:15312\n"
                "ds_load_u16_d16_hi %7, %16 offset:16368\n"
                // j = 1 high halves
                "ds_load_u16_d16_hi %8, %16 offset:9008\n"
                "ds_load_u16_d16_hi %9, %16 offset:10064\n"
                "ds_load_u16_d16_hi %10, %16 offset:11120\n"
                "ds_load_u16_d16_hi %11, %16 offset:12176\n"
                "ds_load_u16_d16_hi %12, %16 offset:13232\n"
                "ds_load_u16_d16_hi %13, %16 offset:14288\n"
                "ds_load_u16_d16_hi %14, %16 offset:15344\n"
                "ds_load_u16_d16_hi %15, %16 offset:16400\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 high halves
                "ds_load_u16_d16_hi %0, %16 offset:9040\n"
                "ds_load_u16_d16_hi %1, %16 offset:10096\n"
                "ds_load_u16_d16_hi %2, %16 offset:11152\n"
                "ds_load_u16_d16_hi %3, %16 offset:12208\n"
                "ds_load_u16_d16_hi %4, %16 offset:13264\n"
                "ds_load_u16_d16_hi %5, %16 offset:14320\n"
                "ds_load_u16_d16_hi %6, %16 offset:15376\n"
                "ds_load_u16_d16_hi %7, %16 offset:16432\n"
                // j = 3 high halves
                "ds_load_u16_d16_hi %8, %16 offset:9072\n"
                "ds_load_u16_d16_hi %9, %16 offset:10128\n"
                "ds_load_u16_d16_hi %10, %16 offset:11184\n"
                "ds_load_u16_d16_hi %11, %16 offset:12240\n"
                "ds_load_u16_d16_hi %12, %16 offset:13296\n"
                "ds_load_u16_d16_hi %13, %16 offset:14352\n"
                "ds_load_u16_d16_hi %14, %16 offset:15408\n"
                "ds_load_u16_d16_hi %15, %16 offset:16464\n"
                : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
                  "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
                  "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
                  "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
                : "v"(lds_b_base)
            );



            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                short16 b_frag = as_short16(b_reg[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        __asm__ volatile("s_barrier" ::: "memory");

        if (t + 1 < ktiles) {
            #pragma unroll
            for (int pass = 0; pass < A_PASSES; ++pass) {
                *(__local short8*)(&lds_a[lds_a_off[pass]]) = next_va[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < B_PASSES; ++pass) {
                *(__local short8*)(&lds_b[lds_b_off[pass]]) = next_vb[pass];
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
        }
    }

    if (epilogue_mode == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
                __global float* c_ptr = c + (ulong)row_base * (ulong)n + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    c_ptr[(ulong)e * (ulong)n] = acc[i][j][e];
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
                __global float* c_ptr = c + (ulong)row_base * (ulong)n + (ulong)out_col;
                const float b_val = (bias != 0) ? bias[out_col] : 0.0f;
                const ulong n_step = (ulong)n;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float val = acc[i][j][e] + b_val;
                    if (epilogue_mode == 2) {
                        val = relu_f32(val);
                    } else if (epilogue_mode == 3) {
                        val = silu_f32(val);
                    } else if (epilogue_mode == 4) {
                        val = gelu_f32(val);
                    }
                    *c_ptr = val;
                    c_ptr += n_step;
                }
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {
    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];
    gemm_wmma_256_core(c, a, b, 0, m, n, k, 0, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_bias(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];
    gemm_wmma_256_core(c, a, b, bias, m, n, k, 1, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_bias_relu(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];
    gemm_wmma_256_core(c, a, b, bias, m, n, k, 2, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_bias_silu(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];
    gemm_wmma_256_core(c, a, b, bias, m, n, k, 3, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_bias_gelu(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];
    gemm_wmma_256_core(c, a, b, bias, m, n, k, 4, lds_a, lds_b);
}

// Cast f32 values to the half representation the matmul kernels read. Doing it on
// the device keeps the activation inside the queue, so a caller can queue a
// whole graph without reading a tensor back to the host in between.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void cast_f32_to_f16(
    __global _Float16 *dst,
    __global const float *src,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)src & 15UL) == 0UL) && (((ulong)dst & 7UL) == 0UL)) {
        const float4 v = *(__global const float4 *)(src + gid);
        const ushort4 h = (ushort4)(as_ushort((_Float16)v.x), as_ushort((_Float16)v.y),
                                    as_ushort((_Float16)v.z), as_ushort((_Float16)v.w));
        *(__global ushort4 *)(dst + gid) = h;
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            dst[i] = (_Float16)src[i];
        }
    }
}

// 2. Elementwise Add I32 (128-bit burst: 4 x uint per workitem)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_i32(
    __global uint *c,
    __global const uint *a,
    __global const uint *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        *(__global uint4*)(c + gid) = *(__global const uint4*)(a + gid) + *(__global const uint4*)(b + gid);
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            c[i] = a[i] + b[i];
        }
    }
}

// 3. Elementwise Add FP32 (128-bit burst: 4 x float per workitem)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_f32(
    __global float *c,
    __global const float *a,
    __global const float *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        *(__global float4*)(c + gid) = *(__global const float4*)(a + gid) + *(__global const float4*)(b + gid);
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            c[i] = a[i] + b[i];
        }
    }
}

// 4. Elementwise Mul FP32 (128-bit burst: 4 x float per workitem)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_mul_f32(
    __global float *c,
    __global const float *a,
    __global const float *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        *(__global float4*)(c + gid) = *(__global const float4*)(a + gid) * *(__global const float4*)(b + gid);
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            c[i] = a[i] * b[i];
        }
    }
}

// 5. Fill U32 (128-bit burst: 4 x uint per workitem)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fill_u32(
    __global uint *out,
    uint val,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)out & 15) == 0)) {
        *(__global uint4*)(out + gid) = (uint4)(val, val, val, val);
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            out[i] = val;
        }
    }
}

// 6. Elementwise Add FP16 (128-bit burst: 8 x half per workitem with v_pk_add_f16)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_f16(
    __global short *c,
    __global const short *a,
    __global const short *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 8U;
    if (gid + 7U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        half8 ha = *(__global const half8*)(a + gid);
        half8 hb = *(__global const half8*)(b + gid);
        *(__global half8*)(c + gid) = ha + hb;
    } else {
        for (uint i = gid; i < n && i < gid + 8U; ++i) {
            _Float16 fa = *(__global const _Float16*)(a + i);
            _Float16 fb = *(__global const _Float16*)(b + i);
            *(__global _Float16*)(c + i) = fa + fb;
        }
    }
}

// 7. Elementwise Mul FP16 (128-bit burst: 8 x half per workitem with v_pk_mul_f16)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_mul_f16(
    __global short *c,
    __global const short *a,
    __global const short *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 8U;
    if (gid + 7U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        half8 ha = *(__global const half8*)(a + gid);
        half8 hb = *(__global const half8*)(b + gid);
        *(__global half8*)(c + gid) = ha * hb;
    } else {
        for (uint i = gid; i < n && i < gid + 8U; ++i) {
            _Float16 fa = *(__global const _Float16*)(a + i);
            _Float16 fb = *(__global const _Float16*)(b + i);
            *(__global _Float16*)(c + i) = fa * fb;
        }
    }
}

// 7a. Elementwise Add BF16 (128-bit burst: 8 x ushort per workitem)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_bf16(
    __global ushort *c,
    __global const ushort *a,
    __global const ushort *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 8U;
    if (gid + 7U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        ushort8 ha = *(__global const ushort8*)(a + gid);
        ushort8 hb = *(__global const ushort8*)(b + gid);
        ushort8 hc;
        hc.s0 = f32_to_bf16(bf16_to_f32(ha.s0) + bf16_to_f32(hb.s0));
        hc.s1 = f32_to_bf16(bf16_to_f32(ha.s1) + bf16_to_f32(hb.s1));
        hc.s2 = f32_to_bf16(bf16_to_f32(ha.s2) + bf16_to_f32(hb.s2));
        hc.s3 = f32_to_bf16(bf16_to_f32(ha.s3) + bf16_to_f32(hb.s3));
        hc.s4 = f32_to_bf16(bf16_to_f32(ha.s4) + bf16_to_f32(hb.s4));
        hc.s5 = f32_to_bf16(bf16_to_f32(ha.s5) + bf16_to_f32(hb.s5));
        hc.s6 = f32_to_bf16(bf16_to_f32(ha.s6) + bf16_to_f32(hb.s6));
        hc.s7 = f32_to_bf16(bf16_to_f32(ha.s7) + bf16_to_f32(hb.s7));
        *(__global ushort8*)(c + gid) = hc;
    } else {
        for (uint i = gid; i < n && i < gid + 8U; ++i) {
            c[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
        }
    }
}

// 7b. Elementwise Mul BF16 (128-bit burst: 8 x ushort per workitem)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_mul_bf16(
    __global ushort *c,
    __global const ushort *a,
    __global const ushort *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 8U;
    if (gid + 7U < n && (((ulong)a & 15) == 0) && (((ulong)b & 15) == 0) && (((ulong)c & 15) == 0)) {
        ushort8 ha = *(__global const ushort8*)(a + gid);
        ushort8 hb = *(__global const ushort8*)(b + gid);
        ushort8 hc;
        hc.s0 = f32_to_bf16(bf16_to_f32(ha.s0) * bf16_to_f32(hb.s0));
        hc.s1 = f32_to_bf16(bf16_to_f32(ha.s1) * bf16_to_f32(hb.s1));
        hc.s2 = f32_to_bf16(bf16_to_f32(ha.s2) * bf16_to_f32(hb.s2));
        hc.s3 = f32_to_bf16(bf16_to_f32(ha.s3) * bf16_to_f32(hb.s3));
        hc.s4 = f32_to_bf16(bf16_to_f32(ha.s4) * bf16_to_f32(hb.s4));
        hc.s5 = f32_to_bf16(bf16_to_f32(ha.s5) * bf16_to_f32(hb.s5));
        hc.s6 = f32_to_bf16(bf16_to_f32(ha.s6) * bf16_to_f32(hb.s6));
        hc.s7 = f32_to_bf16(bf16_to_f32(ha.s7) * bf16_to_f32(hb.s7));
        *(__global ushort8*)(c + gid) = hc;
    } else {
        for (uint i = gid; i < n && i < gid + 8U; ++i) {
            c[i] = f32_to_bf16(bf16_to_f32(a[i]) * bf16_to_f32(b[i]));
        }
    }
}

// 8. Adaptive High-Occupancy 128x128x32 WMMA GEMM Kernel (Wave32, 256 threads)
#define BM128 128
#define BN128 128
#define BK128 32
#define LDS_A_STRIDE_128 (BK128 + 8)
#define LDS_B_STRIDE_128 (BN128 + 8)
#define A_PASSES_128 ((BM128 * BK128 / 8) / 256)
#define B_PASSES_128 ((BK128 * BN128 / 8) / 256)

static inline __attribute__((always_inline))
void gemm_wmma_128_core(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k,
    const uint epilogue_mode,
    const uint split_k,
    __local short* lds_a,
    __local short* lds_b) {



    const uint tid = __builtin_amdgcn_workitem_id_x();

    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = m / BM128;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
    const uint TILE_X = (k > n && num_wg_y >= 2u) ? ((num_wg_x < 4u) ? num_wg_x : 4u)
                                                  : ((num_wg_x < 16u) ? num_wg_x : 16u);
    const uint full_stripes = num_wg_x / TILE_X;
    const uint rem_x = num_wg_x - full_stripes * TILE_X;
    const uint full_slots = full_stripes * TILE_X * num_wg_y;
    uint stripe_idx;
    uint x_off;
    uint swizzled_y;
    if (linear_wg < full_slots) {
        stripe_idx = linear_wg / (TILE_X * num_wg_y);
        const uint in_stripe = linear_wg % (TILE_X * num_wg_y);
        x_off = in_stripe % TILE_X;
        swizzled_y = in_stripe / TILE_X;
    } else {
        stripe_idx = full_stripes;
        const uint lin2 = linear_wg - full_slots;
        x_off = lin2 % rem_x;
        swizzled_y = lin2 / rem_x;
    }
    const uint swizzled_x = stripe_idx * TILE_X + x_off;

    const uint block_row = swizzled_y * BM128;
    const uint block_col = swizzled_x * BN128;

    const uint warp = tid >> 5;          // 0..7 (8 warps)
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64; // 0, 64 (2 warps in M)
    const uint warp_n = (warp & 3) * 32;  // 0, 32, 64, 96 (4 warps in N)

    float8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = (float8)(0.0f);
        }
    }

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;

    const uint split_idx = (split_k > 1U) ? __builtin_amdgcn_workgroup_id_z() : 0U;
    const uint k_per_split = (split_k > 1U) ? (((k + split_k - 1U) / split_k + 31U) & ~31U) : k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;
    const uint ktiles = (k_end > k_start) ? ((k_end - k_start) / BK128) : 0U;

    const uint lds_b_base = (uint)(uintptr_t)&lds_b[warp_n + b_sub_col];

    uint lds_a_off[A_PASSES_128];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES_128; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint load_row = load_idx / (BK128 / 8);
        const uint load_col = (load_idx % (BK128 / 8)) << 3;
        lds_a_off[pass] = load_row * LDS_A_STRIDE_128 + load_col;
    }

    uint lds_b_off[B_PASSES_128];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES_128; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint b_k = load_idx / (BN128 / 8);
        const uint b_col = (load_idx % (BN128 / 8)) << 3;
        lds_b_off[pass] = b_k * LDS_B_STRIDE_128 + b_col;
    }

    __global const short8* a_ptr[A_PASSES_128];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES_128; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint load_row = load_idx / (BK128 / 8);
        const uint load_col = (load_idx % (BK128 / 8)) << 3;
        const ulong global_a_idx = (ulong)(block_row + load_row) * (ulong)k + (ulong)(k_start + load_col);
        a_ptr[pass] = (__global const short8*)(a + global_a_idx);
    }

    __global const short8* b_ptr[B_PASSES_128];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES_128; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint b_k = load_idx / (BN128 / 8);
        const uint b_col = (load_idx % (BN128 / 8)) << 3;
        const ulong global_b_idx = (ulong)(k_start + b_k) * (ulong)n + (ulong)(block_col + b_col);
        b_ptr[pass] = (__global const short8*)(b + global_b_idx);
    }

    short8 cur_va[A_PASSES_128];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES_128; ++pass) {
        cur_va[pass] = *a_ptr[pass];
    }
    short8 cur_vb[B_PASSES_128];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES_128; ++pass) {
        cur_vb[pass] = *b_ptr[pass];
    }

    #pragma unroll
    for (int pass = 0; pass < A_PASSES_128; ++pass) {
        *(__local short8*)(&lds_a[lds_a_off[pass]]) = cur_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES_128; ++pass) {
        *(__local short8*)(&lds_b[lds_b_off[pass]]) = cur_vb[pass];
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const ulong a_step = BK128 / 8;
    const ulong b_step = ((ulong)BK128 * (ulong)n) / 8;

    for (uint t = 0; t < ktiles; ++t) {
        short8 next_va[A_PASSES_128];
        short8 next_vb[B_PASSES_128];
        if (t + 1 < ktiles) {
            #pragma unroll
            for (int pass = 0; pass < A_PASSES_128; ++pass) {
                a_ptr[pass] += a_step;
                next_va[pass] = *a_ptr[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < B_PASSES_128; ++pass) {
                b_ptr[pass] += b_step;
                next_vb[pass] = *b_ptr[pass];
            }
        }

        // --- kf = 0 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE_128 + 0]);
            }

            uint8 b_reg[2];

            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:544\n"
                "ds_load_u16_d16 %2, %16 offset:1088\n"
                "ds_load_u16_d16 %3, %16 offset:1632\n"
                "ds_load_u16_d16 %4, %16 offset:2176\n"
                "ds_load_u16_d16 %5, %16 offset:2720\n"
                "ds_load_u16_d16 %6, %16 offset:3264\n"
                "ds_load_u16_d16 %7, %16 offset:3808\n"
                "ds_load_u16_d16 %8, %16 offset:32\n"
                "ds_load_u16_d16 %9, %16 offset:576\n"
                "ds_load_u16_d16 %10, %16 offset:1120\n"
                "ds_load_u16_d16 %11, %16 offset:1664\n"
                "ds_load_u16_d16 %12, %16 offset:2208\n"
                "ds_load_u16_d16 %13, %16 offset:2752\n"
                "ds_load_u16_d16 %14, %16 offset:3296\n"
                "ds_load_u16_d16 %15, %16 offset:3840\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:272\n"
                "ds_load_u16_d16_hi %1, %16 offset:816\n"
                "ds_load_u16_d16_hi %2, %16 offset:1360\n"
                "ds_load_u16_d16_hi %3, %16 offset:1904\n"
                "ds_load_u16_d16_hi %4, %16 offset:2448\n"
                "ds_load_u16_d16_hi %5, %16 offset:2992\n"
                "ds_load_u16_d16_hi %6, %16 offset:3536\n"
                "ds_load_u16_d16_hi %7, %16 offset:4080\n"
                "ds_load_u16_d16_hi %8, %16 offset:304\n"
                "ds_load_u16_d16_hi %9, %16 offset:848\n"
                "ds_load_u16_d16_hi %10, %16 offset:1392\n"
                "ds_load_u16_d16_hi %11, %16 offset:1936\n"
                "ds_load_u16_d16_hi %12, %16 offset:2480\n"
                "ds_load_u16_d16_hi %13, %16 offset:3024\n"
                "ds_load_u16_d16_hi %14, %16 offset:3568\n"
                "ds_load_u16_d16_hi %15, %16 offset:4112\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                short16 b_frag = as_short16(b_reg[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        // --- kf = 1 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE_128 + 16]);
            }

            uint8 b_reg[2];

            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:4352\n"
                "ds_load_u16_d16 %1, %16 offset:4896\n"
                "ds_load_u16_d16 %2, %16 offset:5440\n"
                "ds_load_u16_d16 %3, %16 offset:5984\n"
                "ds_load_u16_d16 %4, %16 offset:6528\n"
                "ds_load_u16_d16 %5, %16 offset:7072\n"
                "ds_load_u16_d16 %6, %16 offset:7616\n"
                "ds_load_u16_d16 %7, %16 offset:8160\n"
                "ds_load_u16_d16 %8, %16 offset:4384\n"
                "ds_load_u16_d16 %9, %16 offset:4928\n"
                "ds_load_u16_d16 %10, %16 offset:5472\n"
                "ds_load_u16_d16 %11, %16 offset:6016\n"
                "ds_load_u16_d16 %12, %16 offset:6560\n"
                "ds_load_u16_d16 %13, %16 offset:7104\n"
                "ds_load_u16_d16 %14, %16 offset:7648\n"
                "ds_load_u16_d16 %15, %16 offset:8192\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:4624\n"
                "ds_load_u16_d16_hi %1, %16 offset:5168\n"
                "ds_load_u16_d16_hi %2, %16 offset:5712\n"
                "ds_load_u16_d16_hi %3, %16 offset:6256\n"
                "ds_load_u16_d16_hi %4, %16 offset:6800\n"
                "ds_load_u16_d16_hi %5, %16 offset:7344\n"
                "ds_load_u16_d16_hi %6, %16 offset:7888\n"
                "ds_load_u16_d16_hi %7, %16 offset:8432\n"
                "ds_load_u16_d16_hi %8, %16 offset:4656\n"
                "ds_load_u16_d16_hi %9, %16 offset:5200\n"
                "ds_load_u16_d16_hi %10, %16 offset:5744\n"
                "ds_load_u16_d16_hi %11, %16 offset:6288\n"
                "ds_load_u16_d16_hi %12, %16 offset:6832\n"
                "ds_load_u16_d16_hi %13, %16 offset:7376\n"
                "ds_load_u16_d16_hi %14, %16 offset:7920\n"
                "ds_load_u16_d16_hi %15, %16 offset:8464\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                short16 b_frag = as_short16(b_reg[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        __asm__ volatile("s_barrier" ::: "memory");

        if (t + 1 < ktiles) {
            #pragma unroll
            for (int pass = 0; pass < A_PASSES_128; ++pass) {
                *(__local short8*)(&lds_a[lds_a_off[pass]]) = next_va[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < B_PASSES_128; ++pass) {
                *(__local short8*)(&lds_b[lds_b_off[pass]]) = next_vb[pass];
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
        __global float* c_base = (split_k > 1U) ? (c + (ulong)split_idx * ((ulong)m * (ulong)n)) : c;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
            __global float* c_ptr = c_base + (ulong)row_base * (ulong)n + (ulong)out_col;
            const float b_val = (bias != 0 && epilogue_mode != 0) ? bias[out_col] : 0.0f;
            const ulong n_step = (ulong)n;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float val = acc[i][j][e] + b_val;
                if (epilogue_mode == 2) {
                    val = relu_f32(val);
                } else if (epilogue_mode == 3) {
                    val = silu_f32(val);
                } else if (epilogue_mode == 4) {
                    val = gelu_f32(val);
                }
                *c_ptr = val;
                c_ptr += n_step;
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_128(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_128_core(c, a, b, 0, m, n, k, 0, 1U, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_128_bias(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_128_core(c, a, b, bias, m, n, k, 1, 1U, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_128_bias_relu(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_128_core(c, a, b, bias, m, n, k, 2, 1U, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_128_bias_silu(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_128_core(c, a, b, bias, m, n, k, 3, 1U, lds_a, lds_b);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_128_bias_gelu(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global const float *bias,
    uint m, uint n, uint k) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_128_core(c, a, b, bias, m, n, k, 4, 1U, lds_a, lds_b);
}


// 9. Native RMSNorm (Root Mean Square Normalization with optional affine gamma)
// Vectorized float4 loads/stores + Wave32 ds_bpermute reduction (2 barriers total).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_f32(
    __global float* y,
    __global const float* x,
    __global const float* gamma,
    uint rows, uint hidden, float eps) {
    __local float wave_sums[8];
    const uint row = __builtin_amdgcn_workgroup_id_x();
    const uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= rows) return;

    __global const float* row_x = x + (ulong)row * (ulong)hidden;
    __global float* row_y = y + (ulong)row * (ulong)hidden;
    const bool vec4_ok = ((hidden & 3U) == 0U) &&
                         ((((ulong)row_x | (ulong)row_y | (ulong)gamma) & 15UL) == 0UL);
    const uint hidden4 = hidden >> 2;
    const bool cached_ok = vec4_ok && (hidden4 <= 1024U);

    float ssq = 0.0f;
    float4 x_cache[4];
    if (cached_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                const float4 v = vx[i];
                x_cache[k] = v;
                ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
            }
        }
    } else if (vec4_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        for (uint i = tid; i < hidden4; i += 256U) {
            const float4 v = vx[i];
            ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            const float val = row_x[i];
            ssq = fma(val, val, ssq);
        }
    }

    const uint lane = tid & 31U;
    const uint wave = tid >> 5;
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 16U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 8U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 4U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 2U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 1U) << 2), as_int(ssq)));
    if (lane == 0U) {
        wave_sums[wave] = ssq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0U) {
        float total = 0.0f;
        #pragma unroll
        for (uint w = 0U; w < 8U; ++w) total += wave_sums[w];
        wave_sums[0] = __builtin_amdgcn_rsqf(total / (float)hidden + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float scale = wave_sums[0];
    if (cached_ok) {
        __global float4* vy = (__global float4*)row_y;
        if (gamma != 0) {
            __global const float4* vg = (__global const float4*)gamma;
            #pragma unroll
            for (uint k = 0U; k < 4U; ++k) {
                const uint i = tid + k * 256U;
                if (i < hidden4) {
                    vy[i] = (x_cache[k] * scale) * vg[i];
                }
            }
        } else {
            #pragma unroll
            for (uint k = 0U; k < 4U; ++k) {
                const uint i = tid + k * 256U;
                if (i < hidden4) {
                    vy[i] = x_cache[k] * scale;
                }
            }
        }
    } else if (vec4_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        __global float4* vy = (__global float4*)row_y;
        if (gamma != 0) {
            __global const float4* vg = (__global const float4*)gamma;
            for (uint i = tid; i < hidden4; i += 256U) {
                vy[i] = (vx[i] * scale) * vg[i];
            }
        } else {
            for (uint i = tid; i < hidden4; i += 256U) {
                vy[i] = vx[i] * scale;
            }
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            float val = row_x[i] * scale;
            if (gamma != 0) {
                val *= gamma[i];
            }
            row_y[i] = val;
        }
    }
}

// 9a. Fused Residual Add + RMSNorm + Gamma: writes res_out = x + res_in and
// y = (res_out * inv_rms) * gamma in a single register-cached pass.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void residual_rmsnorm_f32(
    __global float* y,
    __global float* res_out,
    __global const float* x,
    __global const float* res_in,
    __global const float* gamma,
    uint rows, uint hidden, float eps) {
    __local float wave_sums[8];
    const uint row = __builtin_amdgcn_workgroup_id_x();
    const uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= rows) return;

    __global const float* row_x = x + (ulong)row * (ulong)hidden;
    __global const float* row_r = res_in + (ulong)row * (ulong)hidden;
    __global float* row_h = res_out + (ulong)row * (ulong)hidden;
    __global float* row_y = y + (ulong)row * (ulong)hidden;
    const bool vec4_ok = ((hidden & 3U) == 0U) &&
                         ((((ulong)row_x | (ulong)row_r | (ulong)row_h | (ulong)row_y | (ulong)gamma) & 15UL) == 0UL);
    const uint hidden4 = hidden >> 2;
    const bool cached_ok = vec4_ok && (hidden4 <= 1024U);

    float ssq = 0.0f;
    float4 h_cache[4];
    if (cached_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        __global const float4* vr = (__global const float4*)row_r;
        __global float4* vh = (__global float4*)row_h;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                const float4 v = vx[i] + vr[i];
                vh[i] = v;
                h_cache[k] = v;
                ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
            }
        }
    } else if (vec4_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        __global const float4* vr = (__global const float4*)row_r;
        __global float4* vh = (__global float4*)row_h;
        for (uint i = tid; i < hidden4; i += 256U) {
            const float4 v = vx[i] + vr[i];
            vh[i] = v;
            ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            const float val = row_x[i] + row_r[i];
            row_h[i] = val;
            ssq = fma(val, val, ssq);
        }
    }

    const uint lane = tid & 31U;
    const uint wave = tid >> 5;
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 16U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 8U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 4U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 2U) << 2), as_int(ssq)));
    ssq += as_float(__builtin_amdgcn_ds_bpermute(((lane ^ 1U) << 2), as_int(ssq)));
    if (lane == 0U) {
        wave_sums[wave] = ssq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0U) {
        float total = 0.0f;
        #pragma unroll
        for (uint w = 0U; w < 8U; ++w) total += wave_sums[w];
        wave_sums[0] = __builtin_amdgcn_rsqf(total / (float)hidden + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float scale = wave_sums[0];
    if (cached_ok) {
        __global float4* vy = (__global float4*)row_y;
        if (gamma != 0) {
            __global const float4* vg = (__global const float4*)gamma;
            #pragma unroll
            for (uint k = 0U; k < 4U; ++k) {
                const uint i = tid + k * 256U;
                if (i < hidden4) {
                    vy[i] = (h_cache[k] * scale) * vg[i];
                }
            }
        } else {
            #pragma unroll
            for (uint k = 0U; k < 4U; ++k) {
                const uint i = tid + k * 256U;
                if (i < hidden4) {
                    vy[i] = h_cache[k] * scale;
                }
            }
        }
    } else if (vec4_ok) {
        __global const float4* vh = (__global const float4*)row_h;
        __global float4* vy = (__global float4*)row_y;
        if (gamma != 0) {
            __global const float4* vg = (__global const float4*)gamma;
            for (uint i = tid; i < hidden4; i += 256U) {
                vy[i] = (vh[i] * scale) * vg[i];
            }
        } else {
            for (uint i = tid; i < hidden4; i += 256U) {
                vy[i] = vh[i] * scale;
            }
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            float val = row_h[i] * scale;
            if (gamma != 0) {
                val *= gamma[i];
            }
            row_y[i] = val;
        }
    }
}

// 9a-f16. Direct F16-output RMSNorm (+gamma): bit-exact with rmsnorm_f32 + cast_f32_to_f16
// when downstream consumers are W4A16 projections reading pre-cast F16 activations.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_f32_to_f16(
    __global ushort* y_f16,
    __global const float* x,
    __global const float* gamma,
    uint rows, uint hidden, float eps) {
    __local float wave_sums[8];
    const uint row = __builtin_amdgcn_workgroup_id_x();
    const uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= rows) return;

    __global const float* row_x = x + (ulong)row * (ulong)hidden;
    __global ushort* row_y = y_f16 + (ulong)row * (ulong)hidden;
    const bool vec4_ok = ((hidden & 3U) == 0U) &&
                         ((((ulong)row_x | (ulong)gamma) & 15UL) == 0UL) &&
                         (((ulong)row_y & 7UL) == 0UL);
    const uint hidden4 = hidden >> 2;
    const bool cached_ok = vec4_ok && (hidden4 <= 1024U);

    float ssq = 0.0f;
    float4 x_cache[4];
    if (cached_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                const float4 v = vx[i];
                x_cache[k] = v;
                ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
            }
        }
    } else if (vec4_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        for (uint i = tid; i < hidden4; i += 256U) {
            const float4 v = vx[i];
            ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            const float val = row_x[i];
            ssq = fma(val, val, ssq);
        }
    }

    const uint lane = tid & 31U;
    const uint wave = tid >> 5;
    ssq = mf_wave_sum_f32(ssq);
    if (lane == 0U) wave_sums[wave] = ssq;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0U) {
        float total = 0.0f;
        #pragma unroll
        for (uint w = 0U; w < 8U; ++w) total += wave_sums[w];
        wave_sums[0] = __builtin_amdgcn_rsqf(total / (float)hidden + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float scale = wave_sums[0];
    if (cached_ok) {
        __global ushort4* vy = (__global ushort4*)row_y;
        __global const float4* vg = (__global const float4*)gamma;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                float4 r = x_cache[k] * scale;
                if (gamma != 0) r *= vg[i];
                vy[i] = (ushort4)(as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                                  as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
            }
        }
    } else if (vec4_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        __global ushort4* vy = (__global ushort4*)row_y;
        __global const float4* vg = (__global const float4*)gamma;
        for (uint i = tid; i < hidden4; i += 256U) {
            float4 r = vx[i] * scale;
            if (gamma != 0) r *= vg[i];
            vy[i] = (ushort4)(as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                              as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            float val = row_x[i] * scale;
            if (gamma != 0) val *= gamma[i];
            row_y[i] = as_ushort((_Float16)val);
        }
    }
}

// 9a-res-f16. Fused Residual Add (FP32 out) + RMSNorm + Gamma directly to F16 activation scratch.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void residual_rmsnorm_f32_to_f16(
    __global ushort* y_f16,
    __global float* res_out,
    __global const float* x,
    __global const float* res_in,
    __global const float* gamma,
    uint rows, uint hidden, float eps) {
    __local float wave_sums[8];
    const uint row = __builtin_amdgcn_workgroup_id_x();
    const uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= rows) return;

    __global const float* row_x = x + (ulong)row * (ulong)hidden;
    __global const float* row_r = res_in + (ulong)row * (ulong)hidden;
    __global float* row_h = res_out + (ulong)row * (ulong)hidden;
    __global ushort* row_y = y_f16 + (ulong)row * (ulong)hidden;
    const bool vec4_ok = ((hidden & 3U) == 0U) &&
                         ((((ulong)row_x | (ulong)row_r | (ulong)row_h | (ulong)gamma) & 15UL) == 0UL) &&
                         (((ulong)row_y & 7UL) == 0UL);
    const uint hidden4 = hidden >> 2;
    const bool cached_ok = vec4_ok && (hidden4 <= 1024U);

    float ssq = 0.0f;
    float4 h_cache[4];
    if (cached_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        __global const float4* vr = (__global const float4*)row_r;
        __global float4* vh = (__global float4*)row_h;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                const float4 v = vx[i] + vr[i];
                vh[i] = v;
                h_cache[k] = v;
                ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
            }
        }
    } else if (vec4_ok) {
        __global const float4* vx = (__global const float4*)row_x;
        __global const float4* vr = (__global const float4*)row_r;
        __global float4* vh = (__global float4*)row_h;
        for (uint i = tid; i < hidden4; i += 256U) {
            const float4 v = vx[i] + vr[i];
            vh[i] = v;
            ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            const float val = row_x[i] + row_r[i];
            row_h[i] = val;
            ssq = fma(val, val, ssq);
        }
    }

    const uint lane = tid & 31U;
    const uint wave = tid >> 5;
    ssq = mf_wave_sum_f32(ssq);
    if (lane == 0U) wave_sums[wave] = ssq;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0U) {
        float total = 0.0f;
        #pragma unroll
        for (uint w = 0U; w < 8U; ++w) total += wave_sums[w];
        wave_sums[0] = __builtin_amdgcn_rsqf(total / (float)hidden + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float scale = wave_sums[0];
    if (cached_ok) {
        __global ushort4* vy = (__global ushort4*)row_y;
        __global const float4* vg = (__global const float4*)gamma;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                float4 r = h_cache[k] * scale;
                if (gamma != 0) r *= vg[i];
                vy[i] = (ushort4)(as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                                  as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
            }
        }
    } else if (vec4_ok) {
        __global const float4* vh = (__global const float4*)row_h;
        __global ushort4* vy = (__global ushort4*)row_y;
        __global const float4* vg = (__global const float4*)gamma;
        for (uint i = tid; i < hidden4; i += 256U) {
            float4 r = vh[i] * scale;
            if (gamma != 0) r *= vg[i];
            vy[i] = (ushort4)(as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                              as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
        }
    } else {
        for (uint i = tid; i < hidden; i += 256U) {
            float val = row_h[i] * scale;
            if (gamma != 0) val *= gamma[i];
            row_y[i] = as_ushort((_Float16)val);
        }
    }
}

// 9b. Native RMSNorm FP16
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_f16(
    __global short* y,
    __global const short* x,
    __global const short* gamma,
    uint rows, uint hidden, float eps) {
    __local float partial[256];
    uint row = __builtin_amdgcn_workgroup_id_x();
    uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= rows) return;

    __global const _Float16* row_x = (__global const _Float16*)(x + (ulong)row * (ulong)hidden);
    __global _Float16* row_y = (__global _Float16*)(y + (ulong)row * (ulong)hidden);
    __global const _Float16* g = (__global const _Float16*)gamma;

    float ssq = 0.0f;
    for (uint i = tid; i < hidden; i += 256) {
        float val = (float)row_x[i];
        ssq += val * val;
    }
    partial[tid] = ssq;
    __builtin_amdgcn_s_barrier();

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            partial[tid] += partial[tid + s];
        }
        __builtin_amdgcn_s_barrier();
    }

    float mean_ssq = partial[0] / (float)hidden;
    float scale = __builtin_amdgcn_rsqf(mean_ssq + eps);

    for (uint i = tid; i < hidden; i += 256) {
        float val = (float)row_x[i] * scale;
        if (gamma != 0) {
            val *= (float)g[i];
        }
        row_y[i] = (_Float16)val;
    }
}

// 9c. Native RMSNorm BF16
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_bf16(
    __global ushort* y,
    __global const ushort* x,
    __global const ushort* gamma,
    uint rows, uint hidden, float eps) {
    __local float partial[256];
    uint row = __builtin_amdgcn_workgroup_id_x();
    uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= rows) return;

    __global const ushort* row_x = x + (ulong)row * (ulong)hidden;
    __global ushort* row_y = y + (ulong)row * (ulong)hidden;

    float ssq = 0.0f;
    for (uint i = tid; i < hidden; i += 256) {
        float val = bf16_to_f32(row_x[i]);
        ssq += val * val;
    }
    partial[tid] = ssq;
    __builtin_amdgcn_s_barrier();

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            partial[tid] += partial[tid + s];
        }
        __builtin_amdgcn_s_barrier();
    }

    float mean_ssq = partial[0] / (float)hidden;
    float scale = __builtin_amdgcn_rsqf(mean_ssq + eps);

    for (uint i = tid; i < hidden; i += 256) {
        float val = bf16_to_f32(row_x[i]) * scale;
        if (gamma != 0) {
            val *= bf16_to_f32(gamma[i]);
        }
        row_y[i] = f32_to_bf16(val);
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_128_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k,
    uint split_k) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_128_core(c_partial, a, b, 0, m, n, k, 0, split_k, lds_a, lds_b);
}

// Split-K GEMV for M=1 decode phase
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const short *b,
    uint n,
    uint k,
    uint split_k) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    __local _Float16 lds_a[1024];

    float acc = 0.0f;

    for (uint chunk_start = k_start; chunk_start < k_end; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k_end) ? next_chunk : k_end;
        const uint chunk_len = chunk_end - chunk_start;

        const uint a_base_idx = chunk_start + tid * 4U;
        if (a_base_idx + 3U < chunk_end) {
            *(__local short4*)(&lds_a[tid * 4U]) = *(__global const short4*)(a + a_base_idx);
        } else {
            #pragma unroll
            for (uint p = 0; p < 4U; ++p) {
                uint a_idx = a_base_idx + p;
                lds_a[tid * 4U + p] = (a_idx < chunk_end) ? *(__global const _Float16*)(a + a_idx) : 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        if (col < n) {
            __global const _Float16 *b_ptr = (__global const _Float16*)b + (ulong)chunk_start * (ulong)n + col;
            #pragma unroll 8
            for (uint i = 0; i < chunk_len; ++i) {
                _Float16 a_val = lds_a[i];
                _Float16 b_val = *b_ptr;
                b_ptr += n;
                acc += (float)a_val * (float)b_val;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col < n) {
        c_partial[(ulong)split_idx * (ulong)n + (ulong)col] = acc;
    }
}

// 14. Split-K W4A16 GEMV with On-Chip Bitwise Dequantization (M=1 decode phase)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const short *zeros,
    uint n,
    uint k,
    uint split_k,
    uint group_size) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    __local _Float16 lds_a[1024];
    __local float lds_group_sum_a[8];

    float acc = 0.0f;

    for (uint chunk_start = k_start; chunk_start < k_end; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k_end) ? next_chunk : k_end;
        const uint chunk_len = chunk_end - chunk_start;

        const uint a_base_idx = chunk_start + tid * 4U;
        float my_a_sum = 0.0f;
        if (a_base_idx + 3U < chunk_end) {
            *(__local short4*)(&lds_a[tid * 4U]) = *(__global const short4*)(a + a_base_idx);
            my_a_sum = (float)lds_a[tid * 4U] + (float)lds_a[tid * 4U + 1] + (float)lds_a[tid * 4U + 2] + (float)lds_a[tid * 4U + 3];
        } else {
            #pragma unroll
            for (uint p = 0; p < 4U; ++p) {
                uint a_idx = a_base_idx + p;
                if (a_idx < chunk_end) {
                    _Float16 val = *(__global const _Float16*)(a + a_idx);
                    lds_a[tid * 4U + p] = val;
                    my_a_sum += (float)val;
                } else {
                    lds_a[tid * 4U + p] = 0.0f;
                }
            }
        }

        const uint lane = tid & 31U;
        const uint warp = tid >> 5U;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            my_a_sum += as_float(__builtin_amdgcn_ds_bpermute((lane ^ (uint)mask) << 2, as_int(my_a_sum)));
        }
        if (lane == 0U) {
            lds_group_sum_a[warp] = my_a_sum;
        }

        __builtin_amdgcn_s_barrier();

        if (col < n) {
            for (uint g_start = chunk_start; g_start < chunk_end; g_start += group_size) {
                const uint g_end = (g_start + group_size < chunk_end) ? (g_start + group_size) : chunk_end;
                const uint g_len = g_end - g_start;
                const uint g_words = (g_len + 7U) / 8U;
                const uint g_idx = (g_start - chunk_start) / group_size;

                const ulong s_idx = (group_size > 0U) ?
                    ((ulong)(g_start / group_size) * (ulong)n + (ulong)col) : (ulong)col;
                float sc = (scales != 0) ? (float)(*(__global const _Float16*)(scales + s_idx)) : 1.0f;
                float z = (zeros != 0) ? (float)(*(__global const _Float16*)(zeros + s_idx)) : 8.0f;
                float g_sum_a = (g_idx < 8U) ? lds_group_sum_a[g_idx] : 0.0f;

                float g_acc = 0.0f;

                #pragma unroll 4
                for (uint gw = 0; gw < g_words; ++gw) {
                    const uint cur_k = g_start + gw * 8U;
                    const ulong b_idx = (ulong)(cur_k / 8U) * (ulong)n + (ulong)col;
                    const uint packed_val = b_packed[b_idx];
                    const uint elem_base = cur_k - chunk_start;

                    if (cur_k + 7U < k && elem_base + 7U < chunk_len) {
                        float a0 = (float)lds_a[elem_base + 0U];
                        float a1 = (float)lds_a[elem_base + 1U];
                        float a2 = (float)lds_a[elem_base + 2U];
                        float a3 = (float)lds_a[elem_base + 3U];
                        float a4 = (float)lds_a[elem_base + 4U];
                        float a5 = (float)lds_a[elem_base + 5U];
                        float a6 = (float)lds_a[elem_base + 6U];
                        float a7 = (float)lds_a[elem_base + 7U];

                        uint n0 = packed_val & 0x0FU;
                        uint n1 = (packed_val >> 4U) & 0x0FU;
                        uint n2 = (packed_val >> 8U) & 0x0FU;
                        uint n3 = (packed_val >> 12U) & 0x0FU;
                        uint n4 = (packed_val >> 16U) & 0x0FU;
                        uint n5 = (packed_val >> 20U) & 0x0FU;
                        uint n6 = (packed_val >> 24U) & 0x0FU;
                        uint n7 = (packed_val >> 28U) & 0x0FU;

                        g_acc += a0 * (float)n0 + a1 * (float)n1 + a2 * (float)n2 + a3 * (float)n3
                               + a4 * (float)n4 + a5 * (float)n5 + a6 * (float)n6 + a7 * (float)n7;
                    } else {
                        for (uint bit = 0; bit < 8U; ++bit) {
                            if ((cur_k + bit) < k && (elem_base + bit) < chunk_len) {
                                uint nibble = (packed_val >> (bit * 4U)) & 0x0FU;
                                float a_val = (float)lds_a[elem_base + bit];
                                g_acc += a_val * (float)nibble;
                            }
                        }
                    }
                }
                acc += (g_acc - z * g_sum_a) * sc;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col < n) {
        c_partial[(ulong)split_idx * (ulong)n + (ulong)col] = acc;
    }
}

// 15. Split-K W8A16 GEMV with On-Chip Bitwise Dequantization (M=1 decode phase)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w8a16_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    uint n,
    uint k,
    uint split_k,
    uint group_size) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    __local _Float16 lds_a[1024];

    float acc = 0.0f;

    for (uint chunk_start = k_start; chunk_start < k_end; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k_end) ? next_chunk : k_end;
        const uint chunk_len = chunk_end - chunk_start;

        const uint a_base_idx = chunk_start + tid * 4U;
        if (a_base_idx + 3U < chunk_end) {
            *(__local short4*)(&lds_a[tid * 4U]) = *(__global const short4*)(a + a_base_idx);
        } else {
            #pragma unroll
            for (uint p = 0; p < 4U; ++p) {
                uint a_idx = a_base_idx + p;
                lds_a[tid * 4U + p] = (a_idx < chunk_end) ? *(__global const _Float16*)(a + a_idx) : 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        if (col < n) {
            for (uint g_start = chunk_start; g_start < chunk_end; g_start += group_size) {
                const uint g_end = (g_start + group_size < chunk_end) ? (g_start + group_size) : chunk_end;
                const uint g_len = g_end - g_start;
                const uint g_words = (g_len + 3U) / 4U;

                const ulong s_idx = (group_size > 0U) ?
                    ((ulong)(g_start / group_size) * (ulong)n + (ulong)col) : (ulong)col;
                float sc = (scales != 0) ? (float)(*(__global const _Float16*)(scales + s_idx)) : 1.0f;

                float g_acc = 0.0f;

                #pragma unroll 4
                for (uint gw = 0; gw < g_words; ++gw) {
                    const uint cur_k = g_start + gw * 4U;
                    const ulong b_idx = (ulong)(cur_k / 4U) * (ulong)n + (ulong)col;
                    const uint packed_val = b_packed[b_idx];
                    const uint elem_base = cur_k - chunk_start;

                    char4 sbytes = as_char4(packed_val);

                    if (cur_k + 3U < k && elem_base + 3U < chunk_len) {
                        g_acc += (float)lds_a[elem_base + 0U] * (float)sbytes.x;
                        g_acc += (float)lds_a[elem_base + 1U] * (float)sbytes.y;
                        g_acc += (float)lds_a[elem_base + 2U] * (float)sbytes.z;
                        g_acc += (float)lds_a[elem_base + 3U] * (float)sbytes.w;
                    } else {
                        if (gw * 4U + 0U < g_len && cur_k + 0U < k) {
                            g_acc += (float)lds_a[elem_base + 0U] * (float)sbytes.x;
                        }
                        if (gw * 4U + 1U < g_len && cur_k + 1U < k) {
                            g_acc += (float)lds_a[elem_base + 1U] * (float)sbytes.y;
                        }
                        if (gw * 4U + 2U < g_len && cur_k + 2U < k) {
                            g_acc += (float)lds_a[elem_base + 2U] * (float)sbytes.z;
                        }
                        if (gw * 4U + 3U < g_len && cur_k + 3U < k) {
                            g_acc += (float)lds_a[elem_base + 3U] * (float)sbytes.w;
                        }
                    }
                }
                acc += g_acc * sc;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col < n) {
        c_partial[(ulong)split_idx * (ulong)n + (ulong)col] = acc;
    }
}

// 16. Native RDNA3 WMMA W4A16 GEMM with On-Chip Dequantization (64 or 128 rows by 128 columns)
// Padding-free XOR-swizzled LDS [tile_rows][32] and [128][32] drops total LDS to
// exactly 16 KB on 128x128 (4 WG/CU vs 3 WG/CU) and 12 KB on 64x128 (5 WG/CU)
// while keeping conflict-free 128-bit ds_store_b128 / ds_load_b128 transfers.
#define LDS_SWZ_STRIDE_128 32U

static inline __attribute__((always_inline))
void gemm_wmma_w4a16_core(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    __local short* lds_a, uint tile_rows, const bool tail_safe) {
    const uint row_fragments = tile_rows / 16U;
    const uint lds_buf_stride = tile_rows * LDS_SWZ_STRIDE_128;

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = tail_safe ? ((m + tile_rows - 1U) / tile_rows) : (m / tile_rows);

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
    const uint TILE_X = (k > n && num_wg_y >= 2u) ? ((num_wg_x < 4u) ? num_wg_x : 4u)
                                                  : ((num_wg_x < 16u) ? num_wg_x : 16u);
    const uint full_stripes = num_wg_x / TILE_X;
    const uint rem_x = num_wg_x - full_stripes * TILE_X;
    const uint full_slots = full_stripes * TILE_X * num_wg_y;
    uint stripe_idx;
    uint x_off;
    uint swizzled_y;
    if (linear_wg < full_slots) {
        stripe_idx = linear_wg / (TILE_X * num_wg_y);
        const uint in_stripe = linear_wg % (TILE_X * num_wg_y);
        x_off = in_stripe % TILE_X;
        swizzled_y = in_stripe / TILE_X;
    } else {
        stripe_idx = full_stripes;
        const uint lin2 = linear_wg - full_slots;
        x_off = lin2 % rem_x;
        swizzled_y = lin2 / rem_x;
    }
    const uint swizzled_x = stripe_idx * TILE_X + x_off;

    const uint block_row = swizzled_y * tile_rows;
    const uint block_col = swizzled_x * BN128;

    // 1x8 warp layout (tile_rows x 16 per warp): each warp owns 16 disjoint columns with
    // zero lds_b traffic, register-direct W4 unpack, and double-buffered lds_a (1 barrier/tile).
    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint out_col = block_col + warp_n + (lane & 15U);
    const uint k_off = (lane >> 4) * 2U;

    float8 acc[8];
    #pragma unroll
    for (uint i = 0U; i < row_fragments; ++i) {
        acc[i] = (float8)(0.0f);
    }

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_off0 = (a_sub_row & 2U) << 3;
    const uint a_off1 = 16U ^ a_off0;
    const uint ktiles = k / BK128;
    const ulong n_ul = (ulong)n;

    // Prologue: load tile 0 activations directly into lds_a[0] and prefetch tile 0 weights.
    #pragma unroll
    for (int pass = 0; pass < (int)(tile_rows * BK128 / (8U * 256U)); ++pass) {
        const uint load_idx = tid + (uint)pass * 256U;
        const uint load_row = load_idx >> 2;
        const uint load_col = (load_idx & 3U) << 3;
        const uint swz_col = load_col ^ ((load_row & 2U) << 3);
        short8 av = (short8)(0);
        if (!tail_safe || (block_row + load_row < m)) {
            av = *(__global const short8 *)(a + (ulong)(block_row + load_row) * (ulong)k + (ulong)load_col);
        }
        *(__local short8 *)(&lds_a[load_row * LDS_SWZ_STRIDE_128 + swz_col]) = av;
    }
    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    _Float16 h_sc = (scales != 0) ? *(__global const _Float16 *)(scales + (ulong)out_col) : (_Float16)1.0f;
    const __global uint *b_ptr = b_packed + (ulong)k_off * n_ul + (ulong)out_col;
    const ulong b_step = (ulong)4U * n_ul;
    uint w_lo = b_ptr[0];
    uint w_hi = b_ptr[n_ul];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = 0U; t < ktiles; ++t) {
        const uint cur_off = (t & 1U) * lds_buf_stride;
        const uint nxt_off = ((t ^ 1U) & 1U) * lds_buf_stride;
        const uint next_t = t + 1U;

        short16 b0, b1;
        mf_w4_reg_unpack_kf01(w_lo, w_hi, h_sc, lane, &b0, &b1);

        // Issue next K-tile's global A, B, and scale loads while WMMA executes on lds_a[cur].
        short8 a_pref[2];
        if (next_t < ktiles) {
            #pragma unroll
            for (int pass = 0; pass < (int)(tile_rows * BK128 / (8U * 256U)); ++pass) {
                const uint load_idx = tid + (uint)pass * 256U;
                const uint load_row = load_idx >> 2;
                const uint load_col = (load_idx & 3U) << 3;
                if (!tail_safe || (block_row + load_row < m)) {
                    a_pref[pass] = *(__global const short8 *)(a + (ulong)(block_row + load_row) * (ulong)k + (ulong)(next_t * BK128 + load_col));
                } else {
                    a_pref[pass] = (short8)(0);
                }
            }
            if (scales != 0) {
                const ulong s_row_off = (ulong)(next_t >> g_shift) * s_stride;
                h_sc = *(__global const _Float16 *)(scales + s_row_off + (ulong)out_col);
            }
            b_ptr += b_step;
            w_lo = b_ptr[0];
            w_hi = b_ptr[n_ul];
        }

        // kf = 0 and kf = 16 WMMAs: 1x-VALU v_perm_b32 register B fragments.
        // 128x128 uses 2-deep pipelined a_cur/a_nxt (126 VGPR <= 128, 8 waves/SIMD);
        // 64x128 uses single a_frag to stay <= 80 VGPR (12 waves/SIMD = 6 WGs/WGP!).
        const __local short *la = lds_a + cur_off;
        if (tile_rows == BM128) {
            {
                short16 a_cur = *(__local const short16 *)(&la[a_sub_row * LDS_SWZ_STRIDE_128 + a_off0]);
                #pragma unroll
                for (uint i = 0U; i < row_fragments; ++i) {
                    short16 a_nxt;
                    if (i + 1U < row_fragments) {
                        a_nxt = *(__local const short16 *)(&la[((i + 1U) * 16U + a_sub_row) * LDS_SWZ_STRIDE_128 + a_off0]);
                    }
                    __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(a_cur), "v"(b0));
                    if (i + 1U < row_fragments) a_cur = a_nxt;
                }
            }
            {
                short16 a_cur = *(__local const short16 *)(&la[a_sub_row * LDS_SWZ_STRIDE_128 + a_off1]);
                #pragma unroll
                for (uint i = 0U; i < row_fragments; ++i) {
                    short16 a_nxt;
                    if (i + 1U < row_fragments) {
                        a_nxt = *(__local const short16 *)(&la[((i + 1U) * 16U + a_sub_row) * LDS_SWZ_STRIDE_128 + a_off1]);
                    }
                    __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(a_cur), "v"(b1));
                    if (i + 1U < row_fragments) a_cur = a_nxt;
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0U; i < row_fragments; ++i) {
                const short16 af = *(__local const short16 *)(&la[(i * 16U + a_sub_row) * LDS_SWZ_STRIDE_128 + a_off0]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b0));
            }
            #pragma unroll
            for (uint i = 0U; i < row_fragments; ++i) {
                const short16 af = *(__local const short16 *)(&la[(i * 16U + a_sub_row) * LDS_SWZ_STRIDE_128 + a_off1]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b1));
            }
        }

        if (next_t < ktiles) {
            __local short *la_nxt = lds_a + nxt_off;
            #pragma unroll
            for (int pass = 0; pass < (int)(tile_rows * BK128 / (8U * 256U)); ++pass) {
                const uint load_idx = tid + (uint)pass * 256U;
                const uint load_row = load_idx >> 2;
                const uint load_col = (load_idx & 3U) << 3;
                const uint swz_col = load_col ^ ((load_row & 2U) << 3);
                *(__local short8 *)(&la_nxt[load_row * LDS_SWZ_STRIDE_128 + swz_col]) = a_pref[pass];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (out_col < n) {
        const float b_val = (bias != 0) ? bias[out_col] : 0.0f;
        #pragma unroll
        for (uint i = 0U; i < row_fragments; ++i) {
            const uint row_base = block_row + i * 16U + ((lane < 16U) ? 0U : 8U);
            if (row_base < m) {
                __global float *c_ptr = c + (ulong)row_base * n_ul + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (row_base + (uint)e < m) {
                        *c_ptr = (bias != 0) ? (acc[i][e] + b_val) : acc[i][e];
                    }
                    c_ptr += n_ul;
                }
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[2U * BM128 * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    gemm_wmma_w4a16_core(c, a, b_packed, scales, 0, m, n, k, group_size, lds_a, BM128, false);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_64x128(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[2U * 64U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    gemm_wmma_w4a16_core(c, a, b_packed, scales, 0, m, n, k, group_size, lds_a, 64U, false);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_bias(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[2U * BM128 * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    gemm_wmma_w4a16_core(c, a, b_packed, scales, bias, m, n, k, group_size, lds_a, BM128, false);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_64x128_bias(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[2U * 64U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    gemm_wmma_w4a16_core(c, a, b_packed, scales, bias, m, n, k, group_size, lds_a, 64U, false);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_tail(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[2U * BM128 * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    gemm_wmma_w4a16_core(c, a, b_packed, scales, bias, m, n, k, group_size, lds_a, BM128, true);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_64x128_tail(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[2U * 64U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    gemm_wmma_w4a16_core(c, a, b_packed, scales, bias, m, n, k, group_size, lds_a, 64U, true);
}

#define LDS_B_T_STRIDE_128 40U
#define LDS_B_SWZ_STRIDE 32U

// 16-byte aligned zero-padding, zero-bank-conflict LDS B layout (128 cols x 32 shorts = 8,192 B).
// Maps (col in 0..127, chunk in 0..3) -> 16B-aligned short index in [0..4095]:
//   phys_col swaps bits 0 & 1 of col; swz = ((col >> 2) & 3) ^ ((col & 1) << 1).
// Both uint2 column-pair writes (ds_store_b128) and 16-lane WMMA fragment reads (ds_load_b128)
// hit all 8 distinct 4-bank groups (32/32 banks) with zero bank conflicts.
static inline __attribute__((always_inline)) uint mf_lds_b_swz_off(uint col, uint chunk) {
    const uint phys_col = (col & ~3U) | ((col & 1U) << 1) | ((col >> 1) & 1U);
    const uint swz = ((col >> 2) & 3U) ^ ((col & 1U) << 1);
    return (phys_col << 5) | ((chunk ^ swz) << 3);
}

static inline __attribute__((always_inline)) short16 mf_lds_b_swz_load16(
    __local const short *lds_b, uint base_off, uint kf_half) {
    const uint4 lo = *(__local const uint4 *)(&lds_b[base_off ^ (kf_half << 3)]);
    const uint4 hi = *(__local const uint4 *)(&lds_b[base_off ^ ((kf_half + 1U) << 3)]);
    return as_short16((uint8)(lo, hi));
}

static inline __attribute__((always_inline)) float mf_fast_silu_f32(float g) {
    return g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f));
}
// 16a. Narrow-tile (16x128) Split-K RDNA3 WMMA W4A16 GEMM for medium batches (M = 8..31).
// Uses 64-bit uint2 coalesced weight loads (256 B/wave, 1 K-row/wave) + 16B-aligned swizzled
// lds_b (0 bank conflicts, ds_store_b128/ds_load_b128, 9,472 B LDS -> 4 WG/CU = 32 waves/CU).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_16x128_split_k(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)pad;
    __local short lds_a[16U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 16U;
    const uint split_idx = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || split_idx >= split_k) return;

    const uint ktiles = k / BK128;
    const uint t_begin = (ktiles * split_idx) / split_k;
    const uint t_end = (ktiles * (split_idx + 1U)) / split_k;
    if (t_begin >= t_end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint out_col = block_col + warp_n + (lane & 15U);

    float8 acc = (float8)(0.0f);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + b_sub_col, 0U);

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);
    const uint b_wr_off1 = mf_lds_b_swz_off(sub_col + 1U, k_word);
    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const bool load_a_active = (tid < 64U) && (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const ulong b_step = (ulong)4U * n_ul;
    const __global short *a_ptr = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)(t_begin * BK128 + a_load_col);
    const __global uint *b_ptr = b_packed + (ulong)(t_begin * 4U + k_word) * n_ul + (ulong)cur_col;

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    short8 a_pref = load_a_active ? *(__global const short8 *)a_ptr : (short8)(0);
    ushort h_sc_lo = as_ushort((_Float16)1.0f);
    if (scales != 0 && lane < 16U) {
        const ulong s_row_off = (ulong)(t_begin >> g_shift) * s_stride;
        h_sc_lo = *(__global const ushort *)(scales + s_row_off + (ulong)out_col);
    }
    uint2 v2 = *(__global const uint2 *)b_ptr;

    for (uint t = t_begin; t < t_end; ++t) {
        if (tid < 64U) {
            *(__local short8 *)(&lds_a[a_load_row * LDS_A_STRIDE_128 + a_load_col]) = a_pref;
        }
        {
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_w4_word_u4(v2.x);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_w4_word_u4(v2.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sc_f = mf_broadcast_lo16_f32((float)as_half(h_sc_lo), lane);
        const uint next_t = t + 1U;
        if (next_t < t_end) {
            a_ptr += BK128;
            if (load_a_active) a_pref = *(__global const short8 *)a_ptr;
            if (scales != 0 && lane < 16U) {
                const ulong s_row_off = (ulong)(next_t >> g_shift) * s_stride;
                h_sc_lo = *(__global const ushort *)(scales + s_row_off + (ulong)out_col);
            }
            b_ptr += b_step;
            v2 = *(__global const uint2 *)b_ptr;
        }

        {
            float8 tile_acc;
            const short16 a_frag0 = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            const short16 b_frag0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile_acc) : "v"(a_frag0), "v"(b_frag0));
            const short16 a_frag1 = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            const short16 b_frag1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile_acc) : "v"(a_frag1), "v"(b_frag1));
            acc = fma(tile_acc, (float8)(sc_f), acc);
        }
        if (next_t < t_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint row_base = block_row + ((lane < 16U) ? 0U : 8U);
    if (row_base < m && out_col < n) {
        const bool add_bias = (split_k == 1U && bias != 0);
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        __global float *c_ptr = c + ((ulong)split_idx * (ulong)m + (ulong)row_base) * (ulong)n + (ulong)out_col;
        const ulong n_step = (ulong)n;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (row_base + (uint)e < m) {
                *c_ptr = add_bias ? (acc[e] + b_val) : acc[e];
            }
            c_ptr += n_step;
        }
    }
}

// 16a1. Single-pass 32x128 Split-K RDNA3 WMMA W4A16 GEMM (M = 17..32).
// Halves DDR5 weight traffic vs 16x128 wg_y=2 and avoids 64x128's wasted M-half at M=32,
// while preserving bit-exact post-WMMA FP32 group-32 scaling and split-K partitioning.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_32x128_split_k(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)pad;
    __local short lds_a[32U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 32U;
    const uint split_idx = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || split_idx >= split_k) return;

    const uint ktiles = k / BK128;
    const uint t_begin = (ktiles * split_idx) / split_k;
    const uint t_end = (ktiles * (split_idx + 1U)) / split_k;
    if (t_begin >= t_end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint col_in_blk = warp_n + (lane & 15U);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_rd_base = mf_lds_b_swz_off(col_in_blk, 0U);

    const uint sub_col = (tid & 63U) << 1;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);
    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const bool load_a_active = (tid < 128U) && (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const uint b_off = k_word * n + sub_col;
    const __global short *a_ptr = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)(t_begin * BK128 + a_load_col);
    const __global uint *b_blk = b_packed + (ulong)block_col;
    const __global short *s_blk = scales + (ulong)block_col;

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    short8 a_pref = load_a_active ? *(__global const short8 *)a_ptr : (short8)(0);
    ushort h_sc_lo = as_ushort((_Float16)1.0f);
    if (scales != 0 && lane < 16U) {
        h_sc_lo = *(__global const ushort *)((s_blk + (ulong)(t_begin >> g_shift) * s_stride) + col_in_blk);
    }
    uint2 v2 = *(__global const uint2 *)((b_blk + (ulong)(t_begin * 4U) * n_ul) + b_off);

    for (uint t = t_begin; t < t_end; ++t) {
        if (tid < 128U) {
            *(__local short8 *)(&lds_a[a_load_row * LDS_A_STRIDE_128 + a_load_col]) = a_pref;
        }
        {
            const uint b_wr_off1 = (b_wr_off0 + 64U) ^ 16U;
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_w4_word_u4(v2.x);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_w4_word_u4(v2.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sc_f = mf_broadcast_lo16_f32((float)as_half(h_sc_lo), lane);
        const uint next_t = t + 1U;
        if (next_t < t_end) {
            a_ptr += BK128;
            if (load_a_active) a_pref = *(__global const short8 *)a_ptr;
            if (scales != 0 && lane < 16U) {
                h_sc_lo = *(__global const ushort *)((s_blk + (ulong)(next_t >> g_shift) * s_stride) + col_in_blk);
            }
            v2 = *(__global const uint2 *)((b_blk + (ulong)(next_t * 4U) * n_ul) + b_off);
        }

        // Full 2x WMMA ILP (tile0 + tile1) with sequential af reuse + exact post-WMMA FP32 scaling (bitwise serial_equal).
        {
            float8 tile0;
            float8 tile1;
            const short16 bf0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            short16 af = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile0) : "v"(af), "v"(bf0));
            af = *(__local const short16 *)(&lds_a[(16U + a_sub_row) * LDS_A_STRIDE_128 + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile1) : "v"(af), "v"(bf0));

            const short16 bf1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            af = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile0) : "v"(af), "v"(bf1));
            af = *(__local const short16 *)(&lds_a[(16U + a_sub_row) * LDS_A_STRIDE_128 + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile1) : "v"(af), "v"(bf1));

            acc0 = fma(tile0, (float8)(sc_f), acc0);
            acc1 = fma(tile1, (float8)(sc_f), acc1);
        }
        if (next_t < t_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint out_col = block_col + col_in_blk;
    const uint row_base0 = block_row + ((lane < 16U) ? 0U : 8U);
    if (out_col < n) {
        const bool add_bias = (split_k == 1U && bias != 0);
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        const ulong split_off = (ulong)split_idx * (ulong)m * n_ul + (ulong)out_col;
        if (row_base0 < m) {
            __global float *c_ptr = c + split_off + (ulong)row_base0 * n_ul;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row_base0 + (uint)e < m) {
                    *c_ptr = add_bias ? (acc0[e] + b_val) : acc0[e];
                }
                c_ptr += n_ul;
            }
        }
        const uint row_base1 = row_base0 + 16U;
        if (row_base1 < m) {
            __global float *c_ptr = c + split_off + (ulong)row_base1 * n_ul;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row_base1 + (uint)e < m) {
                    *c_ptr = add_bias ? (acc1[e] + b_val) : acc1[e];
                }
                c_ptr += n_ul;
            }
        }
    }
}

// 16a1c. Register-Direct Zero-lds_b 64x128 Split-K RDNA3 WMMA W4A16 GEMM (M = 33..64).
// 1x8 warp layout (64x16 per warp): zero lds_b traffic, double-buffered 8KB lds_a[2] (1 barrier/tile),
// 1x-VALU mf_w4_reg_unpack_kf01, warp-uniform has_row3 dead-row skip, <= 84 VGPR (3 WG/CU).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_64x128_split_k(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)pad;
    __local short lds_a[2U][64U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint split_idx = __builtin_amdgcn_workgroup_id_z();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = (m + 63U) / 64U;
    uint wg_x = raw_wg_x;
    uint wg_y = raw_wg_y;
    if (num_wg_y >= 2U && num_wg_x > 1U) {
        const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
        const uint TILE_X = (k > n) ? ((num_wg_x < 4U) ? num_wg_x : 4U)
                                    : ((num_wg_x < 16U) ? num_wg_x : 16U);
        const uint full_stripes = num_wg_x / TILE_X;
        const uint rem_x = num_wg_x - full_stripes * TILE_X;
        const uint full_slots = full_stripes * TILE_X * num_wg_y;
        if (linear_wg < full_slots) {
            const uint stripe = linear_wg / (TILE_X * num_wg_y);
            const uint in_s = linear_wg - stripe * (TILE_X * num_wg_y);
            wg_x = stripe * TILE_X + (in_s % TILE_X);
            wg_y = in_s / TILE_X;
        } else {
            const uint lin2 = linear_wg - full_slots;
            wg_x = full_stripes * TILE_X + (lin2 % rem_x);
            wg_y = lin2 / rem_x;
        }
    }
    const uint block_col = wg_x * BN128;
    const uint block_row = wg_y * 64U;
    if (block_col >= n || block_row >= m || split_idx >= split_k) return;

    const uint ktiles = k / BK128;
    const uint t_begin = (ktiles * split_idx) / split_k;
    const uint t_end = (ktiles * (split_idx + 1U)) / split_k;
    if (t_begin >= t_end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint col_in_blk = warp * 16U + (lane & 15U);
    const uint k_off = (lane >> 4) * 2U;
    const bool has_row3 = (block_row + 48U < m);

    float8 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (float8)(0.0f);

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_rd_base0 = a_sub_row * LDS_SWZ_STRIDE_128 + ((a_sub_row & 2U) << 3);

    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const bool load_a_active = (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const uint b_off = k_off * n + col_in_blk;
    const __global short *a_row_base = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    const __global uint *b_blk = b_packed + (ulong)block_col;

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    const __global _Float16 *s_blk = (const __global _Float16 *)(scales + (ulong)block_col);
    *(__local short8 *)(&lds_a[0][a_load_row * LDS_SWZ_STRIDE_128 + (a_load_col ^ ((a_load_row & 2U) << 3))]) =
        load_a_active ? *(__global const short8 *)(a_row_base + (ulong)(t_begin * BK128)) : (short8)(0);
    _Float16 h_sc = (_Float16)1.0f;
    if (scales != 0) {
        h_sc = (s_blk + (ulong)(t_begin >> g_shift) * s_stride)[col_in_blk];
    }
    const __global uint *b_row0 = b_blk + (ulong)(t_begin * 4U) * n_ul;
    uint w_lo = b_row0[b_off];
    uint w_hi = (b_row0 + n_ul)[b_off];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = t_begin; t < t_end; ++t) {
        const uint cur_buf = (t - t_begin) & 1U;
        const uint nxt_buf = cur_buf ^ 1U;
        const uint next_t = t + 1U;

        short16 b0, b1;
        mf_w4_reg_unpack_kf01(w_lo, w_hi, h_sc, lane, &b0, &b1);

        short8 a_pref = (short8)(0);
        if (next_t < t_end) {
            if (load_a_active) a_pref = *(__global const short8 *)(a_row_base + (ulong)(next_t * BK128));
            if (scales != 0) {
                h_sc = (s_blk + (ulong)(next_t >> g_shift) * s_stride)[col_in_blk];
            }
            const __global uint *b_row = b_blk + (ulong)(next_t * 4U) * n_ul;
            w_lo = b_row[b_off];
            w_hi = (b_row + n_ul)[b_off];
        }

        const __local short *la0 = lds_a[cur_buf] + a_rd_base0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const short16 af = *(__local const short16 *)(&la0[(uint)i * 16U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b0));
        }
        if (has_row3) {
            const short16 af = *(__local const short16 *)(&la0[48U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[3]) : "v"(af), "v"(b0));
        }
        const __local short *la1 = lds_a[cur_buf] + (a_rd_base0 ^ 16U);
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const short16 af = *(__local const short16 *)(&la1[(uint)i * 16U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b1));
        }
        if (has_row3) {
            const short16 af = *(__local const short16 *)(&la1[48U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[3]) : "v"(af), "v"(b1));
        }

        if (next_t < t_end) {
            *(__local short8 *)(&lds_a[nxt_buf][a_load_row * LDS_SWZ_STRIDE_128 + (a_load_col ^ ((a_load_row & 2U) << 3))]) = a_pref;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const uint out_col = block_col + col_in_blk;

    const bool add_bias = (split_k == 1U && bias != 0);
    const ulong split_off = (ulong)split_idx * (ulong)m * n_ul;
    if (out_col < n) {
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        const uint lane_row = (lane < 16U) ? 0U : 8U;
        #pragma unroll
        for (uint i = 0U; i < 4U; ++i) {
            const uint rb = block_row + i * 16U + lane_row;
            if (rb < m) {
                __global float *c_ptr = c + split_off + (ulong)rb * n_ul + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (rb + (uint)e < m) *c_ptr = add_bias ? (acc[i][e] + b_val) : acc[i][e];
                    c_ptr += n_ul;
                }
            }
        }
    }
}

// 16a1d. Zero-Split-K Register-Direct 32x64 W4A16 WMMA (M = 17..32, N = 2048..4096).
// 1x4 warp layout (128 threads, 32x16/warp): 56 WGs for N=3584 (4.7 WG/CU, 1 wave, split_k=1),
// zero lds_b, 4KB double-buffered lds_a[2] (1 barrier/tile), exact post-WMMA FP32 scaling.
__kernel __attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_wmma_w4a16_32x64(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)split_k;
    (void)pad;
    __local short lds_a[2U][32U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * 64U;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 32U;
    if (block_col >= n || block_row >= m) return;

    const uint ktiles = k / BK128;
    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint col_in_blk = warp * 16U + (lane & 15U);
    const uint k_off = (lane >> 4) * 2U;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_rd_base0 = a_sub_row * LDS_SWZ_STRIDE_128 + ((a_sub_row & 2U) << 3);

    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const uint a_wr_off = a_load_row * LDS_SWZ_STRIDE_128 + (a_load_col ^ ((a_load_row & 2U) << 3));
    const bool load_a_active = (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const uint b_off = k_off * n + col_in_blk;
    const __global short *a_row_base = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    const __global uint *b_blk = b_packed + (ulong)block_col;
    const __global short *s_blk = scales + (ulong)block_col;

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    *(__local short8 *)(&lds_a[0][a_wr_off]) =
        load_a_active ? *(__global const short8 *)a_row_base : (short8)(0);
    ushort h_sc_lo = as_ushort((_Float16)1.0f);
    if (scales != 0 && lane < 16U) {
        h_sc_lo = *(__global const ushort *)(s_blk + col_in_blk);
    }
    uint w_lo = b_blk[b_off];
    uint w_hi = (b_blk + n_ul)[b_off];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = 0U; t < ktiles; ++t) {
        const uint cur_buf = t & 1U;
        const uint nxt_buf = cur_buf ^ 1U;
        const uint next_t = t + 1U;

        short16 b0, b1;
        mf_w4_reg_unpack_kf01_unscaled(w_lo, w_hi, lane, &b0, &b1);
        const float sc_f = mf_broadcast_lo16_f32((float)as_half(h_sc_lo), lane);

        short8 a_pref = (short8)(0);
        if (next_t < ktiles) {
            if (load_a_active) a_pref = *(__global const short8 *)(a_row_base + (ulong)(next_t * BK128));
            if (scales != 0 && lane < 16U) {
                h_sc_lo = *(__global const ushort *)((s_blk + (ulong)(next_t >> g_shift) * s_stride) + col_in_blk);
            }
            const __global uint *b_row = b_blk + (ulong)(next_t * 4U) * n_ul;
            w_lo = b_row[b_off];
            w_hi = (b_row + n_ul)[b_off];
        }

        const __local short *la0 = lds_a[cur_buf] + a_rd_base0;
        const __local short *la1 = lds_a[cur_buf] + (a_rd_base0 ^ 16U);
        float8 tile0, tile1;
        short16 af = *(__local const short16 *)(&la0[0U]);
        __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile0) : "v"(af), "v"(b0));
        af = *(__local const short16 *)(&la0[16U * LDS_SWZ_STRIDE_128]);
        __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile1) : "v"(af), "v"(b0));
        af = *(__local const short16 *)(&la1[0U]);
        __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile0) : "v"(af), "v"(b1));
        af = *(__local const short16 *)(&la1[16U * LDS_SWZ_STRIDE_128]);
        __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile1) : "v"(af), "v"(b1));
        acc0 = fma(tile0, (float8)(sc_f), acc0);
        acc1 = fma(tile1, (float8)(sc_f), acc1);

        if (next_t < ktiles) {
            *(__local short8 *)(&lds_a[nxt_buf][a_wr_off]) = a_pref;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const uint out_col = block_col + col_in_blk;
    if (out_col < n) {
        const bool add_bias = (bias != 0);
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        const uint row_base0 = block_row + ((lane < 16U) ? 0U : 8U);
        if (row_base0 < m) {
            __global float *c_ptr = c + (ulong)row_base0 * n_ul + (ulong)out_col;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row_base0 + (uint)e < m) *c_ptr = add_bias ? (acc0[e] + b_val) : acc0[e];
                c_ptr += n_ul;
            }
        }
        const uint row_base1 = row_base0 + 16U;
        if (row_base1 < m) {
            __global float *c_ptr = c + (ulong)row_base1 * n_ul + (ulong)out_col;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row_base1 + (uint)e < m) *c_ptr = add_bias ? (acc1[e] + b_val) : acc1[e];
                c_ptr += n_ul;
            }
        }
    }
}

// 16a1e. Zero-Split-K Register-Direct 64x64 W4A16 WMMA (M = 33..64, N = 2048..4096).
// 1x4 warp layout (128 threads, 64x16/warp): 56 WGs for N=3584 (4.7 WG/CU, 1 wave, split_k=1),
// zero lds_b, 8KB double-buffered lds_a[2] (1 barrier/tile), <= 84 VGPR (6 WG/CU).
__kernel __attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_wmma_w4a16_64x64(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)split_k;
    (void)pad;
    __local short lds_a[2U][64U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * 64U;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 64U;
    if (block_col >= n || block_row >= m) return;

    const uint ktiles = k / BK128;
    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint col_in_blk = warp * 16U + (lane & 15U);
    const uint k_off = (lane >> 4) * 2U;
    const bool has_row3 = (block_row + 48U < m);

    float8 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (float8)(0.0f);

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_rd_base0 = a_sub_row * LDS_SWZ_STRIDE_128 + ((a_sub_row & 2U) << 3);

    const uint a_load_row0 = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const uint a_swz_col = a_load_col ^ ((a_load_row0 & 2U) << 3);
    const uint a_wr_off0 = a_load_row0 * LDS_SWZ_STRIDE_128 + a_swz_col;
    const uint a_wr_off1 = (a_load_row0 + 32U) * LDS_SWZ_STRIDE_128 + a_swz_col;
    const bool load_a0 = (block_row + a_load_row0 < m);
    const bool load_a1 = (block_row + a_load_row0 + 32U < m);

    const ulong n_ul = (ulong)n;
    const ulong a_half_step = (ulong)32U * (ulong)k;
    const uint b_off = k_off * n + col_in_blk;
    const __global short *a_row_base = a + (ulong)(block_row + a_load_row0) * (ulong)k + (ulong)a_load_col;
    const __global uint *b_blk = b_packed + (ulong)block_col;
    const __global _Float16 *s_blk = (const __global _Float16 *)(scales + (ulong)block_col);

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    *(__local short8 *)(&lds_a[0][a_wr_off0]) =
        load_a0 ? *(__global const short8 *)a_row_base : (short8)(0);
    *(__local short8 *)(&lds_a[0][a_wr_off1]) =
        load_a1 ? *(__global const short8 *)(a_row_base + a_half_step) : (short8)(0);
    _Float16 h_sc = (scales != 0) ? s_blk[col_in_blk] : (_Float16)1.0f;
    uint w_lo = b_blk[b_off];
    uint w_hi = (b_blk + n_ul)[b_off];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = 0U; t < ktiles; ++t) {
        const uint cur_buf = t & 1U;
        const uint nxt_buf = cur_buf ^ 1U;
        const uint next_t = t + 1U;

        short16 b0, b1;
        mf_w4_reg_unpack_kf01(w_lo, w_hi, h_sc, lane, &b0, &b1);

        short8 a_pref0 = (short8)(0);
        short8 a_pref1 = (short8)(0);
        if (next_t < ktiles) {
            const __global short *ap = a_row_base + (ulong)(next_t * BK128);
            if (load_a0) a_pref0 = *(__global const short8 *)ap;
            if (load_a1) a_pref1 = *(__global const short8 *)(ap + a_half_step);
            if (scales != 0) {
                h_sc = (s_blk + (ulong)(next_t >> g_shift) * s_stride)[col_in_blk];
            }
            const __global uint *b_row = b_blk + (ulong)(next_t * 4U) * n_ul;
            w_lo = b_row[b_off];
            w_hi = (b_row + n_ul)[b_off];
        }

        const __local short *la0 = lds_a[cur_buf] + a_rd_base0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const short16 af = *(__local const short16 *)(&la0[(uint)i * 16U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b0));
        }
        if (has_row3) {
            const short16 af = *(__local const short16 *)(&la0[48U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[3]) : "v"(af), "v"(b0));
        }
        const __local short *la1 = lds_a[cur_buf] + (a_rd_base0 ^ 16U);
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const short16 af = *(__local const short16 *)(&la1[(uint)i * 16U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b1));
        }
        if (has_row3) {
            const short16 af = *(__local const short16 *)(&la1[48U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[3]) : "v"(af), "v"(b1));
        }

        if (next_t < ktiles) {
            *(__local short8 *)(&lds_a[nxt_buf][a_wr_off0]) = a_pref0;
            *(__local short8 *)(&lds_a[nxt_buf][a_wr_off1]) = a_pref1;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const uint out_col = block_col + col_in_blk;
    if (out_col < n) {
        const bool add_bias = (bias != 0);
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        const uint lane_row = (lane < 16U) ? 0U : 8U;
        #pragma unroll
        for (uint i = 0U; i < 4U; ++i) {
            const uint rb = block_row + i * 16U + lane_row;
            if (rb < m) {
                __global float *c_ptr = c + (ulong)rb * n_ul + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (rb + (uint)e < m) *c_ptr = add_bias ? (acc[i][e] + b_val) : acc[i][e];
                    c_ptr += n_ul;
                }
            }
        }
    }
}

// 16a1f. Split-K Register-Direct 128x128 W4A16 WMMA (M = 65..128, N = 2048..4096).
// 1x8 warp layout (256 threads, 128x16/warp): 1x weight traffic, 16KB double-buffered lds_a[2] (1 barrier/tile),
// split_k=3 on N=3584 gives 84 WGs (eliminates 28-WG 8-CU-idle tail) and fits A slice (1.6MB) in 2MB L2.
// SGPR block bases + single af keep <= 120 VGPR (0 spills).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_128x128_split_k(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)pad;
    __local short lds_a[2U][128U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * BM128;
    const uint split_idx = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || split_idx >= split_k) return;

    const uint ktiles = k / BK128;
    const uint t_begin = (ktiles * split_idx) / split_k;
    const uint t_end = (ktiles * (split_idx + 1U)) / split_k;
    if (t_begin >= t_end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint col_in_blk = warp * 16U + (lane & 15U);
    const uint k_off = (lane >> 4) * 2U;

    float8 acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = (float8)(0.0f);

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_rd_base0 = a_sub_row * LDS_SWZ_STRIDE_128 + ((a_sub_row & 2U) << 3);

    const uint a_load_row0 = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const uint a_swz_col = a_load_col ^ ((a_load_row0 & 2U) << 3);
    const uint a_wr_off0 = a_load_row0 * LDS_SWZ_STRIDE_128 + a_swz_col;
    const uint a_wr_off1 = (a_load_row0 + 64U) * LDS_SWZ_STRIDE_128 + a_swz_col;
    const bool load_a0 = (block_row + a_load_row0 < m);
    const bool load_a1 = (block_row + a_load_row0 + 64U < m);

    const ulong n_ul = (ulong)n;
    const ulong a_half_step = (ulong)64U * (ulong)k;
    const uint b_off = k_off * n + col_in_blk;
    const __global short *a_row_base = a + (ulong)(block_row + a_load_row0) * (ulong)k + (ulong)a_load_col;
    const __global uint *b_blk = b_packed + (ulong)block_col;
    const __global _Float16 *s_blk = (const __global _Float16 *)(scales + (ulong)block_col);

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    {
        const __global short *ap0 = a_row_base + (ulong)(t_begin * BK128);
        *(__local short8 *)(&lds_a[0][a_wr_off0]) = load_a0 ? *(__global const short8 *)ap0 : (short8)(0);
        *(__local short8 *)(&lds_a[0][a_wr_off1]) = load_a1 ? *(__global const short8 *)(ap0 + a_half_step) : (short8)(0);
    }
    _Float16 h_sc = (scales != 0) ? (s_blk + (ulong)(t_begin >> g_shift) * s_stride)[col_in_blk] : (_Float16)1.0f;
    const __global uint *b_row0 = b_blk + (ulong)(t_begin * 4U) * n_ul;
    uint w_lo = b_row0[b_off];
    uint w_hi = (b_row0 + n_ul)[b_off];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = t_begin; t < t_end; ++t) {
        const uint cur_buf = (t - t_begin) & 1U;
        const uint nxt_buf = cur_buf ^ 1U;
        const uint next_t = t + 1U;

        short16 b0, b1;
        mf_w4_reg_unpack_kf01(w_lo, w_hi, h_sc, lane, &b0, &b1);

        short8 a_pref0 = (short8)(0);
        short8 a_pref1 = (short8)(0);
        if (next_t < t_end) {
            const __global short *ap = a_row_base + (ulong)(next_t * BK128);
            if (load_a0) a_pref0 = *(__global const short8 *)ap;
            if (load_a1) a_pref1 = *(__global const short8 *)(ap + a_half_step);
            if (scales != 0) {
                h_sc = (s_blk + (ulong)(next_t >> g_shift) * s_stride)[col_in_blk];
            }
            const __global uint *b_row = b_blk + (ulong)(next_t * 4U) * n_ul;
            w_lo = b_row[b_off];
            w_hi = (b_row + n_ul)[b_off];
        }

        const __local short *la0 = lds_a[cur_buf] + a_rd_base0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const short16 af = *(__local const short16 *)(&la0[(uint)i * 16U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b0));
        }
        const __local short *la1 = lds_a[cur_buf] + (a_rd_base0 ^ 16U);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const short16 af = *(__local const short16 *)(&la1[(uint)i * 16U * LDS_SWZ_STRIDE_128]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc[i]) : "v"(af), "v"(b1));
        }

        if (next_t < t_end) {
            *(__local short8 *)(&lds_a[nxt_buf][a_wr_off0]) = a_pref0;
            *(__local short8 *)(&lds_a[nxt_buf][a_wr_off1]) = a_pref1;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const uint out_col = block_col + col_in_blk;
    if (out_col < n) {
        const bool add_bias = (split_k == 1U && bias != 0);
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        const ulong split_off = (ulong)split_idx * (ulong)m * n_ul;
        const uint lane_row = (lane < 16U) ? 0U : 8U;
        #pragma unroll
        for (uint i = 0U; i < 8U; ++i) {
            const uint rb = block_row + i * 16U + lane_row;
            if (rb < m) {
                __global float *c_ptr = c + split_off + (ulong)rb * n_ul + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (rb + (uint)e < m) *c_ptr = add_bias ? (acc[i][e] + b_val) : acc[i][e];
                    c_ptr += n_ul;
                }
            }
        }
    }
}

// 16a1g. Zero-Split-K Register-Direct 16x64 W4A16 WMMA (M = 8..16, N = 2048..4096, K <= 4096).
// 1x4 warp layout (128 threads, 16x16/warp): 56 WGs for N=3584 (split_k=1, zero reduce),
// 2KB double-buffered lds_a[2] (1 barrier/tile), exact post-WMMA FP32 scaling, <= 64 VGPR.
__kernel __attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_wmma_w4a16_16x64(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    __global const float *bias,
    uint m, uint n, uint k,
    uint group_size,
    uint split_k,
    uint pad) {
    (void)split_k;
    (void)pad;
    __local short lds_a[2U][16U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * 64U;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 16U;
    if (block_col >= n || block_row >= m) return;

    const uint ktiles = k / BK128;
    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint col_in_blk = warp * 16U + (lane & 15U);
    const uint k_off = (lane >> 4) * 2U;

    float8 acc = (float8)(0.0f);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_rd_base0 = a_sub_row * LDS_SWZ_STRIDE_128 + ((a_sub_row & 2U) << 3);

    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const uint a_wr_off = a_load_row * LDS_SWZ_STRIDE_128 + (a_load_col ^ ((a_load_row & 2U) << 3));
    const bool load_a_active = (tid < 64U) && (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const uint b_off = k_off * n + col_in_blk;
    const __global short *a_row_base = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    const __global uint *b_blk = b_packed + (ulong)block_col;
    const __global short *s_blk = scales + (ulong)block_col;

    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    if (tid < 64U) {
        *(__local short8 *)(&lds_a[0][a_wr_off]) =
            load_a_active ? *(__global const short8 *)a_row_base : (short8)(0);
    }
    ushort h_sc_lo = as_ushort((_Float16)1.0f);
    if (scales != 0 && lane < 16U) {
        h_sc_lo = *(__global const ushort *)(s_blk + col_in_blk);
    }
    uint w_lo = b_blk[b_off];
    uint w_hi = (b_blk + n_ul)[b_off];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = 0U; t < ktiles; ++t) {
        const uint cur_buf = t & 1U;
        const uint nxt_buf = cur_buf ^ 1U;
        const uint next_t = t + 1U;

        short16 b0, b1;
        mf_w4_reg_unpack_kf01_unscaled(w_lo, w_hi, lane, &b0, &b1);
        const float sc_f = mf_broadcast_lo16_f32((float)as_half(h_sc_lo), lane);

        short8 a_pref = (short8)(0);
        if (next_t < ktiles) {
            if (load_a_active) a_pref = *(__global const short8 *)(a_row_base + (ulong)(next_t * BK128));
            if (scales != 0 && lane < 16U) {
                h_sc_lo = *(__global const ushort *)((s_blk + (ulong)(next_t >> g_shift) * s_stride) + col_in_blk);
            }
            const __global uint *b_row = b_blk + (ulong)(next_t * 4U) * n_ul;
            w_lo = b_row[b_off];
            w_hi = (b_row + n_ul)[b_off];
        }

        float8 tile;
        short16 af = *(__local const short16 *)(&lds_a[cur_buf][a_rd_base0]);
        __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile) : "v"(af), "v"(b0));
        af = *(__local const short16 *)(&lds_a[cur_buf][a_rd_base0 ^ 16U]);
        __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile) : "v"(af), "v"(b1));
        acc = fma(tile, (float8)(sc_f), acc);

        if (next_t < ktiles) {
            if (tid < 64U) *(__local short8 *)(&lds_a[nxt_buf][a_wr_off]) = a_pref;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const uint out_col = block_col + col_in_blk;
    const uint row_base = block_row + ((lane < 16U) ? 0U : 8U);
    if (out_col < n && row_base < m) {
        const bool add_bias = (bias != 0);
        const float b_val = add_bias ? bias[out_col] : 0.0f;
        __global float *c_ptr = c + (ulong)row_base * n_ul + (ulong)out_col;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (row_base + (uint)e < m) *c_ptr = add_bias ? (acc[e] + b_val) : acc[e];
            c_ptr += n_ul;
        }
    }
}

// 16a2. 1x8 Balanced Dual-lds_b 64x128 Fused Gate+Up + SwiGLU -> Direct F16 Output (M = 33..128).
// 1x8 warp layout (64x16 per warp): 128-col contiguous uint2 global loads (256 B/wave), 1x-VALU unpack into
// swizzled lds_b[2] (0 bank conflicts, ds_load_b128), shares each lds_a across Gate+Up, <=120 VGPR (3 WG/CU).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_64x128_gate_up_swiglu_f16(
    __global ushort *c_f16,
    __global const short *a,
    __global const uint *b_gate,
    __global const short *s_gate,
    __global const uint *b_up,
    __global const short *s_up,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[64U * LDS_SWZ_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[2U][BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = (m + 63U) / 64U;
    uint wg_x = raw_wg_x;
    uint wg_y = raw_wg_y;
    if (num_wg_y >= 2U && num_wg_x > 1U) {
        const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
        const uint TILE_X = (k > n) ? ((num_wg_x < 4U) ? num_wg_x : 4U)
                                    : ((num_wg_x < 16U) ? num_wg_x : 16U);
        const uint full_stripes = num_wg_x / TILE_X;
        const uint rem_x = num_wg_x - full_stripes * TILE_X;
        const uint full_slots = full_stripes * TILE_X * num_wg_y;
        if (linear_wg < full_slots) {
            const uint stripe = linear_wg / (TILE_X * num_wg_y);
            const uint in_s = linear_wg - stripe * (TILE_X * num_wg_y);
            wg_x = stripe * TILE_X + (in_s % TILE_X);
            wg_y = in_s / TILE_X;
        } else {
            const uint lin2 = linear_wg - full_slots;
            wg_x = full_stripes * TILE_X + (lin2 % rem_x);
            wg_y = lin2 / rem_x;
        }
    }
    const uint block_col = wg_x * BN128;
    const uint block_row = wg_y * 64U;
    if (block_col >= n || block_row >= m) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint out_col = block_col + warp_n + (lane & 15U);
    const bool has_row3 = (block_row + 48U < m);

    float8 acc_g[4];
    float8 acc_u[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc_g[i] = (float8)(0.0f);
        acc_u[i] = (float8)(0.0f);
    }

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint a_rd_off0 = a_sub_row * LDS_SWZ_STRIDE_128 + ((a_sub_row & 2U) << 3);
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + (lane & 15U), 0U);

    const uint ktiles = k / BK128;
    const uint a_row = tid >> 2;
    const uint a_col = (tid & 3U) << 3;
    const uint a_lds_off = a_row * LDS_SWZ_STRIDE_128 + (a_col ^ ((a_row & 2U) << 3));
    const bool a_valid = (block_row + a_row < m);

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);

    const ulong n_ul = (ulong)n;
    const ulong b_step = (ulong)4U * n_ul;
    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    const __global short *a_ptr = a + (ulong)(block_row + a_row) * (ulong)k + (ulong)a_col;
    const __global uint *bg_ptr = b_gate + (ulong)k_word * n_ul + (ulong)cur_col;
    const __global uint *bu_ptr = b_up + (ulong)k_word * n_ul + (ulong)cur_col;

    short8 a_pref = (ktiles > 0U && a_valid) ? *(__global const short8 *)a_ptr : (short8)(0);
    ushort2 sg2 = (ktiles > 0U && s_gate != 0) ? *(__global const ushort2 *)(s_gate + (ulong)cur_col)
                                               : (ushort2)(as_ushort((_Float16)1.0f));
    ushort2 su2 = (ktiles > 0U && s_up != 0) ? *(__global const ushort2 *)(s_up + (ulong)cur_col)
                                             : (ushort2)(as_ushort((_Float16)1.0f));
    uint2 vg2 = (ktiles > 0U) ? *(__global const uint2 *)bg_ptr : (uint2)(0U);
    uint2 vu2 = (ktiles > 0U) ? *(__global const uint2 *)bu_ptr : (uint2)(0U);

    for (uint t = 0U; t < ktiles; ++t) {
        *(__local short8 *)(&lds_a[a_lds_off]) = a_pref;
        const uint b_wr_off1 = (b_wr_off0 + 64U) ^ 16U;
        {
            const _Float16 sg0 = as_half(sg2.x), sg1 = as_half(sg2.y);
            *(__local uint4 *)(&lds_b[0][b_wr_off0]) = mf_unpack_w4_word_scaled_u4(vg2.x, (mf_f16x2)(sg0, sg0));
            *(__local uint4 *)(&lds_b[0][b_wr_off1]) = mf_unpack_w4_word_scaled_u4(vg2.y, (mf_f16x2)(sg1, sg1));
        }
        {
            const _Float16 su0 = as_half(su2.x), su1 = as_half(su2.y);
            *(__local uint4 *)(&lds_b[1][b_wr_off0]) = mf_unpack_w4_word_scaled_u4(vu2.x, (mf_f16x2)(su0, su0));
            *(__local uint4 *)(&lds_b[1][b_wr_off1]) = mf_unpack_w4_word_scaled_u4(vu2.y, (mf_f16x2)(su1, su1));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint next_t = t + 1U;
        if (next_t < ktiles) {
            a_ptr += BK128;
            if (a_valid) a_pref = *(__global const short8 *)a_ptr;
            const ulong s_idx = (ulong)(next_t >> g_shift) * s_stride + (ulong)cur_col;
            if (s_gate != 0) sg2 = *(__global const ushort2 *)(s_gate + s_idx);
            if (s_up != 0) su2 = *(__global const ushort2 *)(s_up + s_idx);
            bg_ptr += b_step;
            bu_ptr += b_step;
            vg2 = *(__global const uint2 *)bg_ptr;
            vu2 = *(__global const uint2 *)bu_ptr;
        }

        // kf = 0: load 16-col bg & bu once via ds_load_b128, reuse each lds_a across Gate & Up (<= 120 VGPR -> 3 WG/CU!).
        {
            const short16 bg = mf_lds_b_swz_load16(lds_b[0], b_rd_base, 0U);
            const short16 bu = mf_lds_b_swz_load16(lds_b[1], b_rd_base, 0U);
            const __local short *la0 = lds_a + a_rd_off0;
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                const short16 af = *(__local const short16 *)(&la0[i * (16U * LDS_SWZ_STRIDE_128)]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g[i]) : "v"(af), "v"(bg));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u[i]) : "v"(af), "v"(bu));
            }
            if (has_row3) {
                const short16 af = *(__local const short16 *)(&la0[48U * LDS_SWZ_STRIDE_128]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g[3]) : "v"(af), "v"(bg));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u[3]) : "v"(af), "v"(bu));
            }
        }
        // kf = 16
        {
            const short16 bg = mf_lds_b_swz_load16(lds_b[0], b_rd_base, 2U);
            const short16 bu = mf_lds_b_swz_load16(lds_b[1], b_rd_base, 2U);
            const __local short *la1 = lds_a + (a_rd_off0 ^ 16U);
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                const short16 af = *(__local const short16 *)(&la1[i * (16U * LDS_SWZ_STRIDE_128)]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g[i]) : "v"(af), "v"(bg));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u[i]) : "v"(af), "v"(bu));
            }
            if (has_row3) {
                const short16 af = *(__local const short16 *)(&la1[48U * LDS_SWZ_STRIDE_128]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g[3]) : "v"(af), "v"(bg));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u[3]) : "v"(af), "v"(bu));
            }
        }
        if (next_t < ktiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (out_col < n) {
        const uint lane_row = (lane < 16U) ? 0U : 8U;
        #pragma unroll
        for (uint i = 0U; i < 4U; ++i) {
            const uint row_base = block_row + i * 16U + lane_row;
            if (row_base < m) {
                __global ushort *dst = c_f16 + (ulong)row_base * n_ul + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (row_base + (uint)e < m) {
                        const float r = mf_fast_silu_f32(acc_g[i][e]) * acc_u[i][e];
                        *dst = as_ushort((_Float16)r);
                    }
                    dst += n_ul;
                }
            }
        }
    }
}

// 16a3. Fused W4A16 16x128 Single-Pass Gate+Up + SwiGLU -> Direct F16 Output (M = 8..16).
// 64-bit uint2 coalesced weight loads + dual swizzled lds_b (0 bank conflicts, ds_load_b128).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_16x128_gate_up_swiglu_f16(
    __global ushort *c_f16,
    __global const short *a,
    __global const uint *b_gate,
    __global const short *s_gate,
    __global const uint *b_up,
    __global const short *s_up,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[16U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[2U][BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 16U;
    if (block_col >= n || block_row >= m) return;

    const uint ktiles = k / BK128;
    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint out_col = block_col + warp_n + (lane & 15U);

    float8 acc_g = (float8)(0.0f);
    float8 acc_u = (float8)(0.0f);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + (lane & 15U), 0U);

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);
    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const bool load_a_active = (tid < 64U) && (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const ulong b_step = (ulong)4U * n_ul;
    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    const __global short *a_ptr = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    const __global uint *bg_ptr = b_gate + (ulong)k_word * n_ul + (ulong)cur_col;
    const __global uint *bu_ptr = b_up + (ulong)k_word * n_ul + (ulong)cur_col;

    short8 a_pref = load_a_active ? *(__global const short8 *)a_ptr : (short8)(0);
    ushort h_sg_lo = (s_gate != 0 && lane < 16U) ? *(__global const ushort *)(s_gate + (ulong)out_col)
                                                 : as_ushort((_Float16)1.0f);
    ushort h_su_lo = (s_up != 0 && lane < 16U) ? *(__global const ushort *)(s_up + (ulong)out_col)
                                               : as_ushort((_Float16)1.0f);
    uint2 vg2 = *(__global const uint2 *)bg_ptr;
    uint2 vu2 = *(__global const uint2 *)bu_ptr;

    for (uint t = 0U; t < ktiles; ++t) {
        if (tid < 64U) {
            *(__local short8 *)(&lds_a[a_load_row * LDS_A_STRIDE_128 + a_load_col]) = a_pref;
        }
        const uint b_wr_off1 = (b_wr_off0 + 64U) ^ 16U;
        {
            *(__local uint4 *)(&lds_b[0][b_wr_off0]) = mf_unpack_w4_word_u4(vg2.x);
            *(__local uint4 *)(&lds_b[0][b_wr_off1]) = mf_unpack_w4_word_u4(vg2.y);
        }
        {
            *(__local uint4 *)(&lds_b[1][b_wr_off0]) = mf_unpack_w4_word_u4(vu2.x);
            *(__local uint4 *)(&lds_b[1][b_wr_off1]) = mf_unpack_w4_word_u4(vu2.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sc_gf = mf_broadcast_lo16_f32((float)as_half(h_sg_lo), lane);
        const float sc_uf = mf_broadcast_lo16_f32((float)as_half(h_su_lo), lane);
        const uint next_t = t + 1U;
        if (next_t < ktiles) {
            a_ptr += BK128;
            if (load_a_active) a_pref = *(__global const short8 *)a_ptr;
            if (lane < 16U) {
                const ulong s_idx = (ulong)(next_t >> g_shift) * s_stride + (ulong)out_col;
                if (s_gate != 0) h_sg_lo = *(__global const ushort *)(s_gate + s_idx);
                if (s_up != 0) h_su_lo = *(__global const ushort *)(s_up + s_idx);
            }
            bg_ptr += b_step;
            bu_ptr += b_step;
            vg2 = *(__global const uint2 *)bg_ptr;
            vu2 = *(__global const uint2 *)bu_ptr;
        }

        {
            const short16 a_frag0 = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            const short16 a_frag1 = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            float8 tile_g;
            float8 tile_u;
            const short16 bg0 = mf_lds_b_swz_load16(lds_b[0], b_rd_base, 0U);
            const short16 bu0 = mf_lds_b_swz_load16(lds_b[1], b_rd_base, 0U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile_g) : "v"(a_frag0), "v"(bg0));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile_u) : "v"(a_frag0), "v"(bu0));
            const short16 bg1 = mf_lds_b_swz_load16(lds_b[0], b_rd_base, 2U);
            const short16 bu1 = mf_lds_b_swz_load16(lds_b[1], b_rd_base, 2U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile_g) : "v"(a_frag1), "v"(bg1));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile_u) : "v"(a_frag1), "v"(bu1));
            acc_g = fma(tile_g, (float8)(sc_gf), acc_g);
            acc_u = fma(tile_u, (float8)(sc_uf), acc_u);
        }
        if (next_t < ktiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint row_base = block_row + ((lane < 16U) ? 0U : 8U);
    if (row_base < m && out_col < n) {
        __global ushort *dst = c_f16 + (ulong)row_base * (ulong)n + (ulong)out_col;
        const ulong n_step = (ulong)n;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (row_base + (uint)e < m) {
                const float r = mf_fast_silu_f32(acc_g[e]) * acc_u[e];
                *dst = as_ushort((_Float16)r);
            }
            dst += n_step;
        }
    }
}

// 16a3b. Fused W4A16 32x128 Single-Pass Gate+Up + SwiGLU -> Direct F16 Output (M = 17..32).
// 64-bit uint2 coalesced weight loads + dual swizzled lds_b (0 bank conflicts, ds_load_b128).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma_w4a16_32x128_gate_up_swiglu_f16(
    __global ushort *c_f16,
    __global const short *a,
    __global const uint *b_gate,
    __global const short *s_gate,
    __global const uint *b_up,
    __global const short *s_up,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[32U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[2U][BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 32U;
    if (block_col >= n || block_row >= m) return;

    const uint ktiles = k / BK128;
    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint out_col = block_col + warp_n + (lane & 15U);

    float8 acc_g0 = (float8)(0.0f);
    float8 acc_g1 = (float8)(0.0f);
    float8 acc_u0 = (float8)(0.0f);
    float8 acc_u1 = (float8)(0.0f);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + (lane & 15U), 0U);

    const uint sub_col = (tid & 63U) << 1;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);
    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3U) << 3;
    const bool load_a_active = (tid < 128U) && (block_row + a_load_row < m);

    const ulong n_ul = (ulong)n;
    const uint b_off = k_word * n + sub_col;
    const uint g_shift = (group_size >= BK128) ? (uint)ctz(group_size >> 5) : 0U;
    const ulong s_stride = (group_size > 0U) ? n_ul : 0UL;
    const __global short *a_ptr = a + (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    const __global uint *bg_blk = b_gate + (ulong)block_col;
    const __global uint *bu_blk = b_up + (ulong)block_col;
    const __global short *sg_blk = s_gate + (ulong)block_col;
    const __global short *su_blk = s_up + (ulong)block_col;

    short8 a_pref = load_a_active ? *(__global const short8 *)a_ptr : (short8)(0);
    ushort2 sg2 = (s_gate != 0) ? *(__global const ushort2 *)(sg_blk + sub_col)
                                : (ushort2)(as_ushort((_Float16)1.0f));
    ushort2 su2 = (s_up != 0) ? *(__global const ushort2 *)(su_blk + sub_col)
                              : (ushort2)(as_ushort((_Float16)1.0f));
    uint2 vg2 = *(__global const uint2 *)(bg_blk + b_off);
    uint2 vu2 = *(__global const uint2 *)(bu_blk + b_off);

    for (uint t = 0U; t < ktiles; ++t) {
        if (tid < 128U) {
            *(__local short8 *)(&lds_a[a_load_row * LDS_A_STRIDE_128 + a_load_col]) = a_pref;
        }
        const uint b_wr_off1 = (b_wr_off0 + 64U) ^ 16U;
        {
            const _Float16 sg0 = as_half(sg2.x), sg1 = as_half(sg2.y);
            *(__local uint4 *)(&lds_b[0][b_wr_off0]) = mf_unpack_w4_word_scaled_u4(vg2.x, (mf_f16x2)(sg0, sg0));
            *(__local uint4 *)(&lds_b[0][b_wr_off1]) = mf_unpack_w4_word_scaled_u4(vg2.y, (mf_f16x2)(sg1, sg1));
        }
        {
            const _Float16 su0 = as_half(su2.x), su1 = as_half(su2.y);
            *(__local uint4 *)(&lds_b[1][b_wr_off0]) = mf_unpack_w4_word_scaled_u4(vu2.x, (mf_f16x2)(su0, su0));
            *(__local uint4 *)(&lds_b[1][b_wr_off1]) = mf_unpack_w4_word_scaled_u4(vu2.y, (mf_f16x2)(su1, su1));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint next_t = t + 1U;
        if (next_t < ktiles) {
            a_ptr += BK128;
            if (load_a_active) a_pref = *(__global const short8 *)a_ptr;
            const ulong s_row_off = (ulong)(next_t >> g_shift) * s_stride;
            if (s_gate != 0) sg2 = *(__global const ushort2 *)((sg_blk + s_row_off) + sub_col);
            if (s_up != 0) su2 = *(__global const ushort2 *)((su_blk + s_row_off) + sub_col);
            const ulong b_row_off = (ulong)(next_t * 4U) * n_ul;
            vg2 = *(__global const uint2 *)((bg_blk + b_row_off) + b_off);
            vu2 = *(__global const uint2 *)((bu_blk + b_row_off) + b_off);
        }

        // Pre-scaled FP16 + direct acc_g/u accumulation + reused bf keeps 84 VGPR (<= 96 cliff, +25% occupancy) with full 4x WMMA ILP.
        {
            {
                const short16 af0 = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 0U]);
                const short16 af1 = *(__local const short16 *)(&lds_a[(16U + a_sub_row) * LDS_A_STRIDE_128 + 0U]);
                short16 bf = mf_lds_b_swz_load16(lds_b[0], b_rd_base, 0U);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g0) : "v"(af0), "v"(bf));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g1) : "v"(af1), "v"(bf));
                bf = mf_lds_b_swz_load16(lds_b[1], b_rd_base, 0U);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u0) : "v"(af0), "v"(bf));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u1) : "v"(af1), "v"(bf));
            }
            {
                const short16 af0 = *(__local const short16 *)(&lds_a[a_sub_row * LDS_A_STRIDE_128 + 16U]);
                const short16 af1 = *(__local const short16 *)(&lds_a[(16U + a_sub_row) * LDS_A_STRIDE_128 + 16U]);
                short16 bf = mf_lds_b_swz_load16(lds_b[0], b_rd_base, 2U);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g0) : "v"(af0), "v"(bf));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_g1) : "v"(af1), "v"(bf));
                bf = mf_lds_b_swz_load16(lds_b[1], b_rd_base, 2U);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u0) : "v"(af0), "v"(bf));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(acc_u1) : "v"(af1), "v"(bf));
            }
        }
        if (next_t < ktiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint row_base0 = block_row + ((lane < 16U) ? 0U : 8U);
    if (out_col < n) {
        if (row_base0 < m) {
            __global ushort *dst = c_f16 + (ulong)row_base0 * n_ul + (ulong)out_col;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row_base0 + (uint)e < m) {
                    const float r = mf_fast_silu_f32(acc_g0[e]) * acc_u0[e];
                    *dst = as_ushort((_Float16)r);
                }
                dst += n_ul;
            }
        }
        const uint row_base1 = row_base0 + 16U;
        if (row_base1 < m) {
            __global ushort *dst = c_f16 + (ulong)row_base1 * n_ul + (ulong)out_col;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row_base1 + (uint)e < m) {
                    const float r = mf_fast_silu_f32(acc_g1[e]) * acc_u1[e];
                    *dst = as_ushort((_Float16)r);
                }
                dst += n_ul;
            }
        }
    }
}

// 16a4. Fused Split-K Reduce + SwiGLU -> Direct F16 / F32 (M = 1..8 bit-exact parity).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void split_k_reduce_swiglu_f16(
    __global ushort *c_f16,
    __global const float *p_gate,
    __global const float *p_up,
    uint m, uint n, uint split_k, uint pad) {
    (void)pad;
    const uint n4 = n >> 2;
    const uint col4_idx = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col4_idx >= n4 || row >= m) return;
    const uint col4 = col4_idx << 2;
    float4 g = (float4)(0.0f);
    float4 u = (float4)(0.0f);
    const ulong row_base = (ulong)row * (ulong)n + (ulong)col4;
    const ulong split_stride = (ulong)m * (ulong)n;
    for (uint s = 0U; s < split_k; ++s) {
        const ulong off = (ulong)s * split_stride + row_base;
        g += *(__global const float4 *)(p_gate + off);
        u += *(__global const float4 *)(p_up + off);
    }
    const float4 r = (float4)(
        mf_fast_silu_f32(g.x) * u.x,
        mf_fast_silu_f32(g.y) * u.y,
        mf_fast_silu_f32(g.z) * u.z,
        mf_fast_silu_f32(g.w) * u.w);
    *(__global ushort4 *)(c_f16 + row_base) = (ushort4)(
        as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
        as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void split_k_reduce_swiglu_f32(
    __global float *c_f32,
    __global const float *p_gate,
    __global const float *p_up,
    uint m, uint n, uint split_k, uint pad) {
    (void)pad;
    const uint n4 = n >> 2;
    const uint col4_idx = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col4_idx >= n4 || row >= m) return;
    const uint col4 = col4_idx << 2;
    float4 g = (float4)(0.0f);
    float4 u = (float4)(0.0f);
    const ulong row_base = (ulong)row * (ulong)n + (ulong)col4;
    const ulong split_stride = (ulong)m * (ulong)n;
    for (uint s = 0U; s < split_k; ++s) {
        const ulong off = (ulong)s * split_stride + row_base;
        g += *(__global const float4 *)(p_gate + off);
        u += *(__global const float4 *)(p_up + off);
    }
    const float4 r = (float4)(
        (g.x / (1.0f + exp(-g.x))) * u.x,
        (g.y / (1.0f + exp(-g.y))) * u.y,
        (g.z / (1.0f + exp(-g.z))) * u.z,
        (g.w / (1.0f + exp(-g.w))) * u.w);
    *(__global float4 *)(c_f32 + row_base) = r;
}

// 16b. Split-K W4A16 GEMV with Nibble-Packed Weights (M=1 decode phase)
//
// The byte-per-value GEMV kernels read one byte per weight, so a decode token
// still moves the full int8 weight volume. Packing two signed 4-bit values per
// byte halves that traffic while keeping the same per-group f16 scales.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_nibble_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    uint n,
    uint k,
    uint split_k,
    uint group_size) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    __local _Float16 lds_a[1024];

    float acc = 0.0f;

    for (uint chunk_start = k_start; chunk_start < k_end; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k_end) ? next_chunk : k_end;
        const uint chunk_len = chunk_end - chunk_start;

        const uint a_base_idx = chunk_start + tid * 4U;
        if (a_base_idx + 3U < chunk_end) {
            *(__local short4*)(&lds_a[tid * 4U]) = *(__global const short4*)(a + a_base_idx);
        } else {
            #pragma unroll
            for (uint p = 0; p < 4U; ++p) {
                uint a_idx = a_base_idx + p;
                lds_a[tid * 4U + p] = (a_idx < chunk_end) ? *(__global const _Float16*)(a + a_idx) : 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        if (col < n) {
            for (uint g_start = chunk_start; g_start < chunk_end; g_start += group_size) {
                const uint g_end = (g_start + group_size < chunk_end) ? (g_start + group_size) : chunk_end;
                const uint g_len = g_end - g_start;
                const uint g_words = (g_len + 7U) / 8U;

                const ulong s_idx = (group_size > 0U) ?
                    ((ulong)(g_start / group_size) * (ulong)n + (ulong)col) : (ulong)col;
                float sc = (scales != 0) ? (float)(*(__global const _Float16*)(scales + s_idx)) : 1.0f;

                float g_acc = 0.0f;

                for (uint gw = 0; gw < g_words; ++gw) {
                    const uint cur_k = g_start + gw * 8U;
                    const ulong b_idx = (ulong)(cur_k / 8U) * (ulong)n + (ulong)col;
                    const uint packed_val = b_packed[b_idx];
                    const uint elem_base = cur_k - chunk_start;

                    #pragma unroll
                    for (uint nib = 0; nib < 8U; ++nib) {
                        if (cur_k + nib < k && elem_base + nib < chunk_len) {
                            const int value = (int)((packed_val >> (nib * 4U)) & 0x0FU) - 8;
                            g_acc += (float)lds_a[elem_base + nib] * (float)value;
                        }
                    }
                }
                acc += g_acc * sc;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col < n) {
        c_partial[(ulong)split_idx * (ulong)n + (ulong)col] = acc;
    }
}

// 16c. Split-K W4A16 GEMV over a Column-Major Nibble Layout (M=1 decode phase)
//
// The row-major GEMV kernels read one row stride between successive k values, so
// every 128-byte warp read lands in a different DRAM row and the measured
// throughput stays near a third of the streaming rate. Storing each output
// column's weights contiguously lets a thread stream its own column instead,
// which is the access pattern the bandwidth benchmark exercises.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_nibble_nt_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const uint *b_col,      // [n][k/8] nibble pairs, one column per row
    __global const short *scales,    // [k/group][n]
    uint n,
    uint k,
    uint split_k,
    uint group_size) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    float acc = 0.0f;

    if (col < n) {
        const ulong words_per_column = (ulong)(k / 8U);
        const __global uint *column = b_col + (ulong)col * words_per_column;

        for (uint g_start = k_start; g_start < k_end; g_start += group_size) {
            const uint g_end = (g_start + group_size < k_end) ? (g_start + group_size) : k_end;
            const uint g_words = (g_end - g_start) / 8U;

            const ulong s_idx = (group_size > 0U) ?
                ((ulong)(g_start / group_size) * (ulong)n + (ulong)col) : (ulong)col;
            const float sc = (scales != 0) ? (float)(*(__global const _Float16*)(scales + s_idx)) : 1.0f;

            const __global uint *group_words = column + (ulong)(g_start / 8U);
            float g_acc = 0.0f;

            for (uint w = 0; w < g_words; ++w) {
                const uint packed_val = group_words[w];
                const uint k_base = g_start + w * 8U;
                const _Float16 av0 = *(__global const _Float16*)(a + k_base);
                (void)av0;
                #pragma unroll
                for (uint nib = 0; nib < 8U; ++nib) {
                    const int value = (int)((packed_val >> (nib * 4U)) & 0x0FU) - 8;
                    g_acc += (float)(*(__global const _Float16*)(a + k_base + nib)) * (float)value;
                }
            }
            acc += g_acc * sc;
        }
    }

    if (col < n) {
        c_partial[(ulong)split_idx * (ulong)n + (ulong)col] = acc;
    }
}

// 16d. Split-K W4A16 GEMV, Four Output Columns per Thread (M=1 decode phase)
//
// Reading one 32-bit weight word per k step leaves a thread with a single load
// in flight and re-reads the activation for every word, which measures far
// below the streaming bandwidth this device reaches on the same memory. Taking
// four adjacent columns per thread makes each weight read a 16-byte vector and
// each activation read a 16-byte vector shared by those four columns, so the
// load count per weight byte drops by an order of magnitude.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_nibble_x4_split_k(
    __global float *c_partial,
    __global const short *a,
    __global const uint *b_packed,   // [(k/8)][n] nibble pairs, row major
    __global const short *scales,    // [k/group][n]
    uint n,
    uint k,
    uint split_k,
    uint group_size) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col0 = (__builtin_amdgcn_workgroup_id_x() * 256U + tid) * 4U;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    if (col0 >= n) {
        return;
    }

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g_start = k_start; g_start < k_end; g_start += group_size) {
        const uint g_end = (g_start + group_size < k_end) ? (g_start + group_size) : k_end;

        float sc0 = 1.0f, sc1 = 1.0f, sc2 = 1.0f, sc3 = 1.0f;
        if (scales != 0) {
            if (col0 + 3U < n) {
                const ushort4 sh = *(__global const ushort4 *)(scales + (ulong)(g_start / group_size) * (ulong)n + (ulong)col0);
                sc0 = (float)as_half(sh.x);
                sc1 = (float)as_half(sh.y);
                sc2 = (float)as_half(sh.z);
                sc3 = (float)as_half(sh.w);
            } else {
                const __global _Float16 *group_scales =
                    (__global const _Float16 *)(scales + (ulong)(g_start / group_size) * (ulong)n + (ulong)col0);
                sc0 = (float)group_scales[0];
                sc1 = (col0 + 1U < n) ? (float)group_scales[1] : 0.0f;
                sc2 = (col0 + 2U < n) ? (float)group_scales[2] : 0.0f;
                sc3 = (col0 + 3U < n) ? (float)group_scales[3] : 0.0f;
            }
        }

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;

        for (uint k_base = g_start; k_base < g_end; k_base += 8U) {
            const uint4 weights = *(__global const uint4 *)(b_packed + (ulong)(k_base / 8U) * (ulong)n + (ulong)col0);
            const uint4 acts = *(__global const uint4 *)(a + k_base);

            #pragma unroll
            for (uint p = 0U; p < 4U; ++p) {
                const uint act_word = (p == 0U) ? acts.x : (p == 1U) ? acts.y : (p == 2U) ? acts.z : acts.w;
                const mf_f16x2 av = mf_u32_to_f16x2(act_word);
                g0 = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.x, 8U * p), av, g0, false);
                g1 = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.y, 8U * p), av, g1, false);
                g2 = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.z, 8U * p), av, g2, false);
                g3 = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.w, 8U * p), av, g3, false);
            }
        }

        acc0 += g0 * sc0;
        acc1 += g1 * sc1;
        acc2 += g2 * sc2;
        acc3 += g3 * sc3;
    }

    if (col0 + 3U < n) {
        *(__global float4 *)(c_partial + (ulong)split_idx * (ulong)n + (ulong)col0) = (float4)(acc0, acc1, acc2, acc3);
    } else {
        if (col0 + 0U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 0U] = acc0;
        if (col0 + 1U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 1U] = acc1;
        if (col0 + 2U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 2U] = acc2;
        if (col0 + 3U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 3U] = acc3;
    }
}

// Single-row FFN: cast the workgroup's K slice to F16 once, then use the
// existing group32 accumulation and split-K reduction order. The admitted
// K/split pairs are 3584/4 and 18944/8. This covers the larger slice.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_x4_lds_cast(
    __global float *partials, __global const float *activations,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint split_k, uint group_size) {
    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = (__builtin_amdgcn_workgroup_id_x() * 256U + tid) * 4U;
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint span = (k + split_k - 1U) / split_k;
    const uint start = split * span;
    const uint end = min(k, start + span);
    __local _Float16 prepared[2368] __attribute__((aligned(16)));
    if (span > 2368U) return;
    for (uint i = tid; start + i < end; i += 256U)
        prepared[i] = (_Float16)activations[start + i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (col >= n) return;

    float4 accumulators = (float4)(0);
    for (uint group = start; group < end; group += group_size) {
        const uint group_end = min(end, group + group_size);
        const __global _Float16 *s = (__global const _Float16 *)
            (scales + (ulong)(group / group_size) * n + col);
        const float4 scale = (float4)((float)s[0], (float)s[1], (float)s[2], (float)s[3]);
        float4 sums = (float4)(0);
        for (uint base = group; base < group_end; base += 8U) {
            const uint4 weights = *(__global const uint4 *)(packed + (ulong)(base / 8U) * n + col);
            const uint4 halves = *(__local const uint4 *)(prepared + (base - start));
            #pragma unroll
            for (uint p = 0U; p < 4U; ++p) {
                const mf_f16x2 av = mf_u32_to_f16x2(halves[p]);
                sums.x = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.x, 8U * p), av, sums.x, false);
                sums.y = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.y, 8U * p), av, sums.y, false);
                sums.z = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.z, 8U * p), av, sums.z, false);
                sums.w = __builtin_amdgcn_fdot2(mf_unpack_w4_pair_f16x2(weights.w, 8U * p), av, sums.w, false);
            }
        }
        accumulators += sums * scale;
    }
    *(__global float4 *)(partials + (ulong)split * n + col) = accumulators;
}

// Diagnostic streaming probe: measures the read bandwidth this device reaches
// over the same buffers the decode kernels read, with no dequantization work.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mf_stream_probe_u32(
    __global const uint *src,
    __global uint *sink,
    uint words_per_thread) {
    const uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    uint acc = 0;
    const ulong base = (ulong)gid * (ulong)words_per_thread;
    for (uint i = 0; i < words_per_thread; ++i) {
        acc ^= src[base + i];
    }
    if (acc == 0xDEADBEEFU) {
        sink[0] = acc;
    }
}

// 16e. Split-K F16 GEMV, Four Output Columns per Thread (M=1 decode phase)
//
// The quantized decode kernels carry a weight error of their own. Keeping the
// weights in f16 removes it at the same cost the byte-per-value kernels pay,
// provided the weights are laid out so each thread still reads whole vectors:
// one column's k values are contiguous, so a thread reads a 16-byte vector per
// column per k octet and shares one activation vector across its four columns.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w16a16_x4_col_split_k(
    __global float *c_partial,
    __global const short *a,        // [k] f16 activations
    __global const short *b_col,    // [n][k] f16 weights, one column per row
    uint n,
    uint k,
    uint split_k) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col0 = (__builtin_amdgcn_workgroup_id_x() * 256U + tid) * 4U;
    const uint split_idx = __builtin_amdgcn_workgroup_id_y();

    if (col0 >= n) {
        return;
    }

    const uint k_per_split = (k + split_k - 1U) / split_k;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = (k_start + k_per_split < k) ? (k_start + k_per_split) : k;

    const __global short *row_a = b_col + (ulong)(col0 + 0U) * (ulong)k;
    const __global short *row_b = b_col + (ulong)(col0 + 1U) * (ulong)k;
    const __global short *row_c = b_col + (ulong)(col0 + 2U) * (ulong)k;
    const __global short *row_d = b_col + (ulong)(col0 + 3U) * (ulong)k;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint k_base = k_start; k_base < k_end; k_base += 8U) {
        const short8 av = *(__global const short8 *)(a + k_base);
        const short8 w0 = *(__global const short8 *)(row_a + k_base);
        const short8 w1 = (col0 + 1U < n) ? *(__global const short8 *)(row_b + k_base) : (short8)(0);
        const short8 w2 = (col0 + 2U < n) ? *(__global const short8 *)(row_c + k_base) : (short8)(0);
        const short8 w3 = (col0 + 3U < n) ? *(__global const short8 *)(row_d + k_base) : (short8)(0);

        #pragma unroll
        for (uint s = 0; s < 8U; ++s) {
            const float avf = (float)as_half((ushort)av[s]);
            acc0 += avf * (float)as_half((ushort)w0[s]);
            acc1 += avf * (float)as_half((ushort)w1[s]);
            acc2 += avf * (float)as_half((ushort)w2[s]);
            acc3 += avf * (float)as_half((ushort)w3[s]);
        }
    }

    if (col0 + 0U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 0U] = acc0;
    if (col0 + 1U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 1U] = acc1;
    if (col0 + 2U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 2U] = acc2;
    if (col0 + 3U < n) c_partial[(ulong)split_idx * (ulong)n + (ulong)col0 + 3U] = acc3;
}

// 17. Native RDNA3 WMMA W8A16 GEMM with On-Chip Dequantization (128x128 tile)
static inline __attribute__((always_inline))
void gemm_wmma_w8a16_128_core(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    uint m, uint n, uint k,
    uint group_size,
    __local short* lds_a,
    __local short* lds_b) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = m / BM128;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
    const uint TILE_X = (k > n && num_wg_y >= 2u) ? ((num_wg_x < 4u) ? num_wg_x : 4u)
                                                  : ((num_wg_x < 16u) ? num_wg_x : 16u);
    const uint full_stripes = num_wg_x / TILE_X;
    const uint rem_x = num_wg_x - full_stripes * TILE_X;
    const uint full_slots = full_stripes * TILE_X * num_wg_y;
    uint stripe_idx;
    uint x_off;
    uint swizzled_y;
    if (linear_wg < full_slots) {
        stripe_idx = linear_wg / (TILE_X * num_wg_y);
        const uint in_stripe = linear_wg % (TILE_X * num_wg_y);
        x_off = in_stripe % TILE_X;
        swizzled_y = in_stripe / TILE_X;
    } else {
        stripe_idx = full_stripes;
        const uint lin2 = linear_wg - full_slots;
        x_off = lin2 % rem_x;
        swizzled_y = lin2 / rem_x;
    }
    const uint swizzled_x = stripe_idx * TILE_X + x_off;

    const uint block_row = swizzled_y * BM128;
    const uint block_col = swizzled_x * BN128;

    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64;
    const uint warp_n = (warp & 3) * 32;

    float8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = (float8)(0.0f);
        }
    }

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;
    const uint ktiles = k / BK128;
    const uint lds_b_base = (uint)(uintptr_t)&lds_b[warp_n + b_sub_col];

    for (uint t = 0; t < ktiles; ++t) {
        #pragma unroll
        for (int pass = 0; pass < A_PASSES_128; ++pass) {
            const uint load_idx = tid + pass * 256;
            const uint load_row = load_idx / (BK128 / 8);
            const uint load_col = (load_idx % (BK128 / 8)) << 3;
            const ulong global_a_idx = (ulong)(block_row + load_row) * (ulong)k + (ulong)(t * BK128 + load_col);
            *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE_128 + load_col]) = *(__global const short8*)(a + global_a_idx);
        }

        {
            const uint sub_col = tid % 128;
            const uint cur_col = block_col + sub_col;
            _Float16 h_sc = (_Float16)1.0f;
            if (scales != 0) {
                ulong s_idx = (group_size > 0U) ?
                    ((ulong)((t * BK128) / group_size) * (ulong)n + (ulong)cur_col) : (ulong)cur_col;
                h_sc = *(__global const _Float16*)(scales + s_idx);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint sub_k = (p * 2 + tid / 128) * 4;
                const uint cur_k = t * BK128 + sub_k;
                const uint val = b_packed[(ulong)(cur_k / 4U) * (ulong)n + (ulong)cur_col];
                char4 sb = as_char4(val);
                lds_b[(sub_k + 0) * LDS_B_STRIDE_128 + sub_col] = as_short((_Float16)sb.x * h_sc);
                lds_b[(sub_k + 1) * LDS_B_STRIDE_128 + sub_col] = as_short((_Float16)sb.y * h_sc);
                lds_b[(sub_k + 2) * LDS_B_STRIDE_128 + sub_col] = as_short((_Float16)sb.z * h_sc);
                lds_b[(sub_k + 3) * LDS_B_STRIDE_128 + sub_col] = as_short((_Float16)sb.w * h_sc);
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        // kf = 0
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE_128 + 0]);
            }
            uint8 b_reg[2];
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:544\n"
                "ds_load_u16_d16 %2, %16 offset:1088\n"
                "ds_load_u16_d16 %3, %16 offset:1632\n"
                "ds_load_u16_d16 %4, %16 offset:2176\n"
                "ds_load_u16_d16 %5, %16 offset:2720\n"
                "ds_load_u16_d16 %6, %16 offset:3264\n"
                "ds_load_u16_d16 %7, %16 offset:3808\n"
                "ds_load_u16_d16 %8, %16 offset:32\n"
                "ds_load_u16_d16 %9, %16 offset:576\n"
                "ds_load_u16_d16 %10, %16 offset:1120\n"
                "ds_load_u16_d16 %11, %16 offset:1664\n"
                "ds_load_u16_d16 %12, %16 offset:2208\n"
                "ds_load_u16_d16 %13, %16 offset:2752\n"
                "ds_load_u16_d16 %14, %16 offset:3296\n"
                "ds_load_u16_d16 %15, %16 offset:3840\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:272\n"
                "ds_load_u16_d16_hi %1, %16 offset:816\n"
                "ds_load_u16_d16_hi %2, %16 offset:1360\n"
                "ds_load_u16_d16_hi %3, %16 offset:1904\n"
                "ds_load_u16_d16_hi %4, %16 offset:2448\n"
                "ds_load_u16_d16_hi %5, %16 offset:2992\n"
                "ds_load_u16_d16_hi %6, %16 offset:3536\n"
                "ds_load_u16_d16_hi %7, %16 offset:4080\n"
                "ds_load_u16_d16_hi %8, %16 offset:304\n"
                "ds_load_u16_d16_hi %9, %16 offset:848\n"
                "ds_load_u16_d16_hi %10, %16 offset:1392\n"
                "ds_load_u16_d16_hi %11, %16 offset:1936\n"
                "ds_load_u16_d16_hi %12, %16 offset:2480\n"
                "ds_load_u16_d16_hi %13, %16 offset:3024\n"
                "ds_load_u16_d16_hi %14, %16 offset:3568\n"
                "ds_load_u16_d16_hi %15, %16 offset:4112\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                short16 b_frag = as_short16(b_reg[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        // kf = 16
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE_128 + 16]);
            }
            uint8 b_reg[2];
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:4352\n"
                "ds_load_u16_d16 %1, %16 offset:4896\n"
                "ds_load_u16_d16 %2, %16 offset:5440\n"
                "ds_load_u16_d16 %3, %16 offset:5984\n"
                "ds_load_u16_d16 %4, %16 offset:6528\n"
                "ds_load_u16_d16 %5, %16 offset:7072\n"
                "ds_load_u16_d16 %6, %16 offset:7616\n"
                "ds_load_u16_d16 %7, %16 offset:8160\n"
                "ds_load_u16_d16 %8, %16 offset:4384\n"
                "ds_load_u16_d16 %9, %16 offset:4928\n"
                "ds_load_u16_d16 %10, %16 offset:5472\n"
                "ds_load_u16_d16 %11, %16 offset:6016\n"
                "ds_load_u16_d16 %12, %16 offset:6560\n"
                "ds_load_u16_d16 %13, %16 offset:7104\n"
                "ds_load_u16_d16 %14, %16 offset:7648\n"
                "ds_load_u16_d16 %15, %16 offset:8192\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:4624\n"
                "ds_load_u16_d16_hi %1, %16 offset:5168\n"
                "ds_load_u16_d16_hi %2, %16 offset:5712\n"
                "ds_load_u16_d16_hi %3, %16 offset:6256\n"
                "ds_load_u16_d16_hi %4, %16 offset:6800\n"
                "ds_load_u16_d16_hi %5, %16 offset:7344\n"
                "ds_load_u16_d16_hi %6, %16 offset:7888\n"
                "ds_load_u16_d16_hi %7, %16 offset:8432\n"
                "ds_load_u16_d16_hi %8, %16 offset:4656\n"
                "ds_load_u16_d16_hi %9, %16 offset:5200\n"
                "ds_load_u16_d16_hi %10, %16 offset:5744\n"
                "ds_load_u16_d16_hi %11, %16 offset:6288\n"
                "ds_load_u16_d16_hi %12, %16 offset:6832\n"
                "ds_load_u16_d16_hi %13, %16 offset:7376\n"
                "ds_load_u16_d16_hi %14, %16 offset:7920\n"
                "ds_load_u16_d16_hi %15, %16 offset:8464\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                short16 b_frag = as_short16(b_reg[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }
        __asm__ volatile("s_barrier" ::: "memory");
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
            if (row_base < m && out_col < n) {
                __global float* c_ptr = c + (ulong)row_base * (ulong)n + (ulong)out_col;
                const ulong n_step = (ulong)n;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (row_base + e < m) {
                        *c_ptr = acc[i][j][e];
                    }
                    c_ptr += n_step;
                }
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
void gemm_wmma_w8a16(
    __global float *c,
    __global const short *a,
    __global const uint *b_packed,
    __global const short *scales,
    uint m, uint n, uint k,
    uint group_size) {
    __local short lds_a[BM128 * LDS_A_STRIDE_128];
    __local short lds_b[BK128 * LDS_B_STRIDE_128];
    gemm_wmma_w8a16_128_core(c, a, b_packed, scales, m, n, k, group_size, lds_a, lds_b);
}

// Division-free 2D float4 split-K reduction with optional row-broadcast bias fusion.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void split_k_reduce_f4_2d(
    __global float *c,
    __global const float *c_partial,
    __global const float *bias,
    uint m,
    uint n,
    uint split_k,
    uint pad) {
    (void)pad;
    const uint n4 = n >> 2;
    const uint col4 = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col4 >= n4 || row >= m) return;
    const ulong row_stride = (ulong)n4;
    const ulong split_stride = (ulong)m * row_stride;
    const ulong base = (ulong)row * row_stride + (ulong)col4;
    const __global float4 *vp = (__global const float4 *)c_partial;
    float4 sum = (float4)(0.0f);
    #pragma unroll 4
    for (uint s = 0U; s < split_k; ++s) {
        sum += vp[(ulong)s * split_stride + base];
    }
    if (bias != 0) {
        sum += ((__global const float4 *)bias)[col4];
    }
    ((__global float4 *)c)[base] = sum;
}

// Fused Split-K Reduce + Residual Add + RMSNorm + Gamma directly to F16 activation scratch
// or F32 output (bit-exact with split_k_reduce_f4_2d + residual_rmsnorm_f32[_to_f16]).
static inline __attribute__((always_inline))
void split_k_reduce_residual_rmsnorm_impl(
    __global void *y_out,
    __global float *res_out,
    __global const float *c_partial,
    __global const float *res_in,
    __global const float *gamma,
    uint m,
    uint n,
    uint split_k,
    float eps,
    __local float *wave_sums,
    const bool out_f16) {
    const uint row = __builtin_amdgcn_workgroup_id_y();
    const uint tid = __builtin_amdgcn_workitem_id_x();
    if (row >= m) return;

    const uint hidden4 = n >> 2;
    const ulong split_stride = (ulong)m * (ulong)hidden4;
    const ulong row_base4 = (ulong)row * (ulong)hidden4;
    __global const float4 *vp = (__global const float4 *)c_partial;
    __global const float4 *vr = (__global const float4 *)res_in + row_base4;
    __global float4 *vh = (__global float4 *)res_out + row_base4;

    float ssq = 0.0f;
    float4 h_cache[4];
    #pragma unroll
    for (uint k = 0U; k < 4U; ++k) {
        const uint i = tid + k * 256U;
        if (i < hidden4) {
            const ulong base = row_base4 + (ulong)i;
            float4 sum = (float4)(0.0f);
            #pragma unroll 4
            for (uint s = 0U; s < split_k; ++s) {
                sum += vp[(ulong)s * split_stride + base];
            }
            const float4 v = sum + vr[i];
            vh[i] = v;
            h_cache[k] = v;
            ssq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ssq))));
        }
    }

    const uint lane = tid & 31U;
    const uint wave = tid >> 5;
    ssq = mf_wave_sum_f32(ssq);
    if (lane == 0U) wave_sums[wave] = ssq;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0U) {
        float total = 0.0f;
        #pragma unroll
        for (uint w = 0U; w < 8U; ++w) total += wave_sums[w];
        wave_sums[0] = __builtin_amdgcn_rsqf(total / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float scale = wave_sums[0];
    __global const float4 *vg = (__global const float4 *)gamma;
    if (out_f16) {
        __global ushort4 *vy = (__global ushort4 *)y_out + row_base4;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                float4 r = h_cache[k] * scale;
                if (gamma != 0) r *= vg[i];
                vy[i] = (ushort4)(as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                                  as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
            }
        }
    } else {
        __global float4 *vy = (__global float4 *)y_out + row_base4;
        #pragma unroll
        for (uint k = 0U; k < 4U; ++k) {
            const uint i = tid + k * 256U;
            if (i < hidden4) {
                float4 r = h_cache[k] * scale;
                if (gamma != 0) r *= vg[i];
                vy[i] = r;
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void split_k_reduce_residual_rmsnorm_f16(
    __global ushort *y_f16,
    __global float *res_out,
    __global const float *c_partial,
    __global const float *res_in,
    __global const float *gamma,
    uint m, uint n, uint split_k, float eps) {
    __local float wave_sums[8];
    split_k_reduce_residual_rmsnorm_impl(y_f16, res_out, c_partial, res_in, gamma, m, n, split_k, eps, wave_sums, true);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void split_k_reduce_residual_rmsnorm_f32(
    __global float *y_f32,
    __global float *res_out,
    __global const float *c_partial,
    __global const float *res_in,
    __global const float *gamma,
    uint m, uint n, uint split_k, float eps) {
    __local float wave_sums[8];
    split_k_reduce_residual_rmsnorm_impl(y_f32, res_out, c_partial, res_in, gamma, m, n, split_k, eps, wave_sums, false);
}

// Split-K Vectorized Reduction Kernel with Epilogue Fusion
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void split_k_reduce(
    __global float *c,
    __global const float *c_partial,
    __global const float *bias,
    uint total_elements,
    uint n,
    uint split_k,
    uint epilogue_mode) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + tid) * 4U;

    if (gid + 3U < total_elements) {
        float4 sum = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll 4
        for (uint s = 0; s < split_k; ++s) {
            ulong off = (ulong)s * (ulong)total_elements + (ulong)gid;
            sum += *(__global const float4*)(c_partial + off);
        }

        if (bias != 0 && epilogue_mode != 0) {
            uint col = gid % n;
            float4 b_val;
            if (col + 3U < n) {
                b_val = *(__global const float4*)(bias + col);
            } else {
                b_val.x = bias[col];
                b_val.y = (col + 1U < n) ? bias[col + 1U] : 0.0f;
                b_val.z = (col + 2U < n) ? bias[col + 2U] : 0.0f;
                b_val.w = (col + 3U < n) ? bias[col + 3U] : 0.0f;
            }
            sum += b_val;
        }

        if (epilogue_mode == 2) {
            sum.x = relu_f32(sum.x);
            sum.y = relu_f32(sum.y);
            sum.z = relu_f32(sum.z);
            sum.w = relu_f32(sum.w);
        } else if (epilogue_mode == 3) {
            sum.x = silu_f32(sum.x);
            sum.y = silu_f32(sum.y);
            sum.z = silu_f32(sum.z);
            sum.w = silu_f32(sum.w);
        } else if (epilogue_mode == 4) {
            sum.x = gelu_f32(sum.x);
            sum.y = gelu_f32(sum.y);
            sum.z = gelu_f32(sum.z);
            sum.w = gelu_f32(sum.w);
        }

        *(__global float4*)(c + gid) = sum;
    } else {
        for (uint i = gid; i < total_elements && i < gid + 4U; ++i) {
            float sum = 0.0f;
            for (uint s = 0; s < split_k; ++s) {
                sum += c_partial[(ulong)s * (ulong)total_elements + (ulong)i];
            }
            if (bias != 0 && epilogue_mode != 0) {
                sum += bias[i % n];
            }
            if (epilogue_mode == 2) {
                sum = relu_f32(sum);
            } else if (epilogue_mode == 3) {
                sum = silu_f32(sum);
            } else if (epilogue_mode == 4) {
                sum = gelu_f32(sum);
            }
            c[i] = sum;
        }
    }
}
#define BR 32
#define BC 32
#define HEAD_DIM 64

static inline float fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

// FlashAttention-2 / SDPA Kernel for RDNA3 (Wave32, 32 threads, 1 wave)
// Each workgroup handles one BR x HEAD_DIM tile of Query for one head.
// Each thread handles exactly one query row independently, eliminating cross-lane hazards.
__kernel __attribute__((amdgpu_flat_work_group_size(32, 32)))
void flash_attention_2_f16(
    __global short *out,
    __global const short *q,
    __global const short *k,
    __global const short *v,
    uint seq_len_q,
    uint seq_len_kv,
    float scale,
    uint is_causal) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint q_block = __builtin_amdgcn_workgroup_id_x();
    const uint head_idx = __builtin_amdgcn_workgroup_id_y();

    const uint q_start = q_block * BR;
    if (q_start >= seq_len_q) return;

    __local _Float16 lds_q[BR * HEAD_DIM];
    __local _Float16 lds_k[BC * HEAD_DIM];
    __local _Float16 lds_v[BC * HEAD_DIM];

    const ulong head_offset_q = (ulong)head_idx * (ulong)seq_len_q * (ulong)HEAD_DIM;
    const ulong head_offset_kv = (ulong)head_idx * (ulong)seq_len_kv * (ulong)HEAD_DIM;

    // 32 threads collectively load 2048 elements of Q tile (64 elements per thread)
    #pragma unroll
    for (uint i = 0; i < 64U; ++i) {
        uint q_elem = tid * 64U + i;
        uint r = q_elem / HEAD_DIM;
        uint d = q_elem % HEAD_DIM;
        uint global_r = q_start + r;
        if (global_r < seq_len_q) {
            lds_q[q_elem] = *(__global const _Float16*)(q + head_offset_q + (ulong)global_r * HEAD_DIM + d);
        } else {
            lds_q[q_elem] = 0.0f;
        }
    }
    __builtin_amdgcn_s_barrier();

    float acc_o[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) {
        acc_o[d] = 0.0f;
    }
    float m_prev = -1e30f;
    float l_prev = 0.0f;

    const uint num_kv_blocks = (seq_len_kv + BC - 1U) / BC;

    for (uint kv_b = 0; kv_b < num_kv_blocks; ++kv_b) {
        const uint kv_start = kv_b * BC;
        if (is_causal && kv_start > q_start + BR - 1U) {
            break;
        }

        // 32 threads collectively load 2048 elements of K and V tiles
        #pragma unroll
        for (uint i = 0; i < 64U; ++i) {
            uint kv_elem = tid * 64U + i;
            uint r = kv_elem / HEAD_DIM;
            uint d = kv_elem % HEAD_DIM;
            uint global_r = kv_start + r;
            if (global_r < seq_len_kv) {
                lds_k[kv_elem] = *(__global const _Float16*)(k + head_offset_kv + (ulong)global_r * HEAD_DIM + d);
                lds_v[kv_elem] = *(__global const _Float16*)(v + head_offset_kv + (ulong)global_r * HEAD_DIM + d);
            } else {
                lds_k[kv_elem] = 0.0f;
                lds_v[kv_elem] = 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        float s_row[BC];
        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            if (is_causal && (kv_start + c > q_start + tid)) {
                s_row[c] = -1e30f;
                continue;
            }
            if (kv_start + c >= seq_len_kv) {
                s_row[c] = -1e30f;
                continue;
            }
            float dot = 0.0f;
            #pragma unroll
            for (uint d = 0; d < HEAD_DIM; ++d) {
                dot += (float)lds_q[tid * HEAD_DIM + d] * (float)lds_k[c * HEAD_DIM + d];
            }
            s_row[c] = dot * scale;
        }

        float m_block = -1e30f;
        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            if (s_row[c] > m_block) m_block = s_row[c];
        }

        float m_curr = m_prev > m_block ? m_prev : m_block;
        float alpha = (m_prev <= -1e20f) ? 0.0f : fast_exp(m_prev - m_curr);
        float l_curr = l_prev * alpha;

        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            acc_o[d] *= alpha;
        }

        float p_row[BC];
        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            float p = (s_row[c] <= -1e20f) ? 0.0f : fast_exp(s_row[c] - m_curr);
            p_row[c] = p;
            l_curr += p;
        }

        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            float p = p_row[c];
            if (p > 0.0f) {
                #pragma unroll
                for (int d = 0; d < HEAD_DIM; ++d) {
                    acc_o[d] += p * (float)lds_v[c * HEAD_DIM + d];
                }
            }
        }

        m_prev = m_curr;
        l_prev = l_curr;

        __builtin_amdgcn_s_barrier();
    }

    const uint global_row = q_start + tid;
    if (global_row < seq_len_q) {
        float inv_l = (l_prev > 0.0f) ? __builtin_amdgcn_rcpf(l_prev) : 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            float final_val = acc_o[d] * inv_l;
            *(__global _Float16*)(out + head_offset_q + (ulong)global_row * HEAD_DIM + d) = (_Float16)final_val;
        }
    }
}

#define HD128 128

// FlashAttention-2 / SDPA Kernel for RDNA3 with HEAD_DIM=128 (Wave32, 32 threads, 1 wave)
__kernel __attribute__((amdgpu_flat_work_group_size(32, 32)))
void flash_attention_2_f16_hd128(
    __global short *out,
    __global const short *q,
    __global const short *k,
    __global const short *v,
    uint seq_len_q,
    uint seq_len_kv,
    float scale,
    uint is_causal) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint q_block = __builtin_amdgcn_workgroup_id_x();
    const uint head_idx = __builtin_amdgcn_workgroup_id_y();

    const uint q_start = q_block * BR;
    if (q_start >= seq_len_q) return;

    __local _Float16 lds_q[BR * HD128];
    __local _Float16 lds_k[BC * HD128];
    __local _Float16 lds_v[BC * HD128];

    const ulong head_offset_q = (ulong)head_idx * (ulong)seq_len_q * (ulong)HD128;
    const ulong head_offset_kv = (ulong)head_idx * (ulong)seq_len_kv * (ulong)HD128;

    #pragma unroll
    for (uint i = 0; i < 128U; ++i) {
        uint q_elem = tid * 128U + i;
        uint r = q_elem / HD128;
        uint d = q_elem % HD128;
        uint global_r = q_start + r;
        if (global_r < seq_len_q) {
            lds_q[q_elem] = *(__global const _Float16*)(q + head_offset_q + (ulong)global_r * HD128 + d);
        } else {
            lds_q[q_elem] = 0.0f;
        }
    }
    __builtin_amdgcn_s_barrier();

    float acc_o[HD128];
    #pragma unroll
    for (int d = 0; d < HD128; ++d) {
        acc_o[d] = 0.0f;
    }
    float m_prev = -1e30f;
    float l_prev = 0.0f;

    const uint num_kv_blocks = (seq_len_kv + BC - 1U) / BC;

    for (uint kv_b = 0; kv_b < num_kv_blocks; ++kv_b) {
        const uint kv_start = kv_b * BC;
        if (is_causal && kv_start > q_start + BR - 1U) {
            break;
        }

        #pragma unroll
        for (uint i = 0; i < 128U; ++i) {
            uint kv_elem = tid * 128U + i;
            uint r = kv_elem / HD128;
            uint d = kv_elem % HD128;
            uint global_r = kv_start + r;
            if (global_r < seq_len_kv) {
                lds_k[kv_elem] = *(__global const _Float16*)(k + head_offset_kv + (ulong)global_r * HD128 + d);
                lds_v[kv_elem] = *(__global const _Float16*)(v + head_offset_kv + (ulong)global_r * HD128 + d);
            } else {
                lds_k[kv_elem] = 0.0f;
                lds_v[kv_elem] = 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        float s_row[BC];
        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            if (is_causal && (kv_start + c > q_start + tid)) {
                s_row[c] = -1e30f;
                continue;
            }
            if (kv_start + c >= seq_len_kv) {
                s_row[c] = -1e30f;
                continue;
            }
            float dot = 0.0f;
            #pragma unroll
            for (uint d = 0; d < HD128; ++d) {
                dot += (float)lds_q[tid * HD128 + d] * (float)lds_k[c * HD128 + d];
            }
            s_row[c] = dot * scale;
        }

        float m_block = -1e30f;
        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            if (s_row[c] > m_block) m_block = s_row[c];
        }

        float m_curr = m_prev > m_block ? m_prev : m_block;
        float alpha = (m_prev <= -1e20f) ? 0.0f : fast_exp(m_prev - m_curr);
        float l_curr = l_prev * alpha;

        #pragma unroll
        for (int d = 0; d < HD128; ++d) {
            acc_o[d] *= alpha;
        }

        float p_row[BC];
        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            float p = (s_row[c] <= -1e20f) ? 0.0f : fast_exp(s_row[c] - m_curr);
            p_row[c] = p;
            l_curr += p;
        }

        #pragma unroll
        for (uint c = 0; c < BC; ++c) {
            float p = p_row[c];
            if (p > 0.0f) {
                #pragma unroll
                for (int d = 0; d < HD128; ++d) {
                    acc_o[d] += p * (float)lds_v[c * HD128 + d];
                }
            }
        }

        m_prev = m_curr;
        l_prev = l_curr;

        __builtin_amdgcn_s_barrier();
    }

    const uint global_row = q_start + tid;
    if (global_row < seq_len_q) {
        float inv_l = (l_prev > 0.0f) ? __builtin_amdgcn_rcpf(l_prev) : 0.0f;
        #pragma unroll
        for (int d = 0; d < HD128; ++d) {
            float final_val = acc_o[d] * inv_l;
            *(__global _Float16*)(out + head_offset_q + (ulong)global_row * HD128 + d) = (_Float16)final_val;
        }
    }
}

// Gated linear unit, two-source form: dst = silu(a) * b over contiguous rows.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void glu_silu_mul_f32(
    __global float *c,
    __global const float *a,
    __global const float *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)a & 15UL) == 0UL) && (((ulong)b & 15UL) == 0UL) && (((ulong)c & 15UL) == 0UL)) {
        const float4 x = *(__global const float4 *)(a + gid);
        const float4 y = *(__global const float4 *)(b + gid);
        const float4 r = (float4)(
            (x.x / (1.0f + exp(-x.x))) * y.x,
            (x.y / (1.0f + exp(-x.y))) * y.y,
            (x.z / (1.0f + exp(-x.z))) * y.z,
            (x.w / (1.0f + exp(-x.w))) * y.w);
        *(__global float4 *)(c + gid) = r;
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            float x = a[i];
            c[i] = (x / (1.0f + exp(-x))) * b[i];
        }
    }
}

// Direct F16-output SwiGLU: bit-exact with glu_silu_mul_f32 + cast_f32_to_f16
// while eliminating both the F32 intermediate write and F32 cast read-back.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void glu_silu_mul_f32_to_f16(
    __global ushort *c_f16,
    __global const float *a,
    __global const float *b,
    uint n) {
    uint gid = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    if (gid + 3U < n && (((ulong)a & 15UL) == 0UL) && (((ulong)b & 15UL) == 0UL) && (((ulong)c_f16 & 7UL) == 0UL)) {
        const float4 x = *(__global const float4 *)(a + gid);
        const float4 y = *(__global const float4 *)(b + gid);
        const float4 r = (float4)(
            (x.x / (1.0f + exp(-x.x))) * y.x,
            (x.y / (1.0f + exp(-x.y))) * y.y,
            (x.z / (1.0f + exp(-x.z))) * y.z,
            (x.w / (1.0f + exp(-x.w))) * y.w);
        *(__global ushort4 *)(c_f16 + gid) = (ushort4)(
            as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
            as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
    } else {
        for (uint i = gid; i < n && i < gid + 4U; ++i) {
            float x = a[i];
            c_f16[i] = as_ushort((_Float16)((x / (1.0f + exp(-x))) * b[i]));
        }
    }
}

// Rotary position embedding in the halved-pair convention: element j rotates with
// element j + n_dims/2 inside each head, and the cosine and sine table is indexed
// by the token, so every head of one token shares it. One workitem handles one
// (row, pair); a pair is fully read before either element is written, so an
// in-place rotation is safe.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rope_neox_f32(
    __global float *dst,
    __global const float *src,
    __global const float *table,
    uint rows,
    uint n_head,
    uint head_dim,
    uint n_dims) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    uint pairs = n_dims / 2U;
    if (pairs == 0U || gid >= rows * pairs) return;

    uint row = gid / pairs;
    uint j = gid % pairs;
    uint token = row / n_head;

    __global const float *row_in = src + (ulong)row * (ulong)head_dim;
    __global float *row_out = dst + (ulong)row * (ulong)head_dim;
    __global const float *entry = table + (ulong)token * (ulong)n_dims + (ulong)(2U * j);

    float x0 = row_in[j];
    float x1 = row_in[j + pairs];
    float cos_theta = entry[0];
    float sin_theta = entry[1];

    row_out[j] = x0 * cos_theta - x1 * sin_theta;
    row_out[j + pairs] = x0 * sin_theta + x1 * cos_theta;
}

// Division-free 3D RoPE: grid (pairs_padded, n_head, n_tokens), 1 thread per (pair, head, token).
__kernel __attribute__((amdgpu_flat_work_group_size(64, 64)))
void rope_neox_f32_3d(
    __global float *dst,
    __global const float *src,
    __global const float *table,
    uint n_tokens,
    uint n_head,
    uint head_dim,
    uint n_dims) {
    const uint pairs = n_dims >> 1;
    const uint j = __builtin_amdgcn_workgroup_id_x() * 64U + __builtin_amdgcn_workitem_id_x();
    const uint head = __builtin_amdgcn_workgroup_id_y();
    const uint token = __builtin_amdgcn_workgroup_id_z();
    if (j >= pairs || head >= n_head || token >= n_tokens) return;
    const ulong row = (ulong)token * (ulong)n_head + (ulong)head;
    __global const float *row_in = src + row * (ulong)head_dim;
    __global float *row_out = dst + row * (ulong)head_dim;
    const float2 cs = vload2(0, table + (ulong)token * (ulong)n_dims + (ulong)(j << 1));
    const float x0 = row_in[j];
    const float x1 = row_in[j + pairs];
    row_out[j] = x0 * cs.x - x1 * cs.y;
    row_out[j + pairs] = x0 * cs.y + x1 * cs.x;
}

// Fused 3D NeoX RoPE + direct F16 KV-cache scatter (bit-exact with rope_neox_f32_3d + kv_set_rows_f32_f16).
__kernel __attribute__((amdgpu_flat_work_group_size(64, 64)))
void rope_neox_f32_to_kv_f16(
    __global uchar *dst_kv,
    __global const float *src,
    __global const float *table,
    __global const long *indices,
    uint n_tokens,
    uint n_head,
    uint head_dim,
    uint n_dims,
    uint dst_rows,
    uint pad,
    ulong dst_stride) {
    (void)pad;
    const uint pairs = n_dims >> 1;
    const uint j = __builtin_amdgcn_workgroup_id_x() * 64U + __builtin_amdgcn_workitem_id_x();
    const uint head = __builtin_amdgcn_workgroup_id_y();
    const uint token = __builtin_amdgcn_workgroup_id_z();
    if (j >= pairs || head >= n_head || token >= n_tokens) return;
    const long target = indices[token];
    if (target < 0 || (ulong)target >= dst_rows) return;
    const ulong row = (ulong)token * (ulong)n_head + (ulong)head;
    __global const float *row_in = src + row * (ulong)head_dim;
    __global ushort *row_out = (__global ushort *)(dst_kv + (size_t)target * dst_stride) + (ulong)head * (ulong)head_dim;
    const float2 cs = vload2(0, table + (ulong)token * (ulong)n_dims + (ulong)(j << 1));
    const float x0 = row_in[j];
    const float x1 = row_in[j + pairs];
    row_out[j] = as_ushort((_Float16)(x0 * cs.x - x1 * cs.y));
    row_out[j + pairs] = as_ushort((_Float16)(x0 * cs.y + x1 * cs.x));
}

// Fused 3D NeoX RoPE + direct Q8_0 KV-cache scatter (head_dim % 64 == 0).
// One Wave32 computes one 32-element pair-group -> two complete Q8_0 blocks with pure-VALU DPP max.
__kernel __attribute__((amdgpu_flat_work_group_size(32, 32)))
void rope_neox_f32_to_kv_q8_0(
    __global uchar *dst_kv,
    __global const float *src,
    __global const float *table,
    __global const long *indices,
    uint n_tokens,
    uint n_head,
    uint head_dim,
    uint n_dims,
    uint dst_rows,
    uint pad,
    ulong dst_stride) {
    (void)pad;
    const uint pairs = n_dims >> 1;
    const uint blk_lo = __builtin_amdgcn_workgroup_id_x();
    const uint lane = __builtin_amdgcn_workitem_id_x();
    const uint j = blk_lo * 32U + lane;
    const uint head = __builtin_amdgcn_workgroup_id_y();
    const uint token = __builtin_amdgcn_workgroup_id_z();
    if (j >= pairs || head >= n_head || token >= n_tokens) return;
    const long target = indices[token];
    if (target < 0 || (ulong)target >= dst_rows) return;

    const ulong row = (ulong)token * (ulong)n_head + (ulong)head;
    __global const float *row_in = src + row * (ulong)head_dim;
    const float2 cs = vload2(0, table + (ulong)token * (ulong)n_dims + (ulong)(j << 1));
    const float x0 = row_in[j];
    const float x1 = row_in[j + pairs];
    const float y0 = x0 * cs.x - x1 * cs.y;
    const float y1 = x0 * cs.y + x1 * cs.x;

    const float amax0 = mf_wave_max_f32(fabs(y0));
    const float d0 = amax0 / 127.0f;
    const float id0 = (d0 != 0.0f) ? (1.0f / d0) : 0.0f;
    const int q0 = clamp((int)round(y0 * id0), -127, 127);

    const float amax1 = mf_wave_max_f32(fabs(y1));
    const float d1 = amax1 / 127.0f;
    const float id1 = (d1 != 0.0f) ? (1.0f / d1) : 0.0f;
    const int q1 = clamp((int)round(y1 * id1), -127, 127);

    const uint head_blocks = head_dim >> 5;
    const uint blk_hi = blk_lo + (pairs >> 5);
    __global uchar *head_dst = dst_kv + (size_t)target * dst_stride + (size_t)head * (size_t)head_blocks * 34U;
    __global uchar *b0 = head_dst + (size_t)blk_lo * 34U;
    __global uchar *b1 = head_dst + (size_t)blk_hi * 34U;
    if (lane == 0U) {
        *(__global ushort *)b0 = as_ushort((_Float16)d0);
        *(__global ushort *)b1 = as_ushort((_Float16)d1);
    }
    ((__global signed char *)(b0 + 2U))[lane] = (signed char)q0;
    ((__global signed char *)(b1 + 2U))[lane] = (signed char)q1;
}

// Fused 3D NeoX RoPE + direct Q4_0 KV-cache scatter (head_dim % 64 == 0).
// Matches ggml quantize_row_q4_0_ref sign-preserving d = max_v / -8 and packed nibbles.
__kernel __attribute__((amdgpu_flat_work_group_size(32, 32)))
void rope_neox_f32_to_kv_q4_0(
    __global uchar *dst_kv,
    __global const float *src,
    __global const float *table,
    __global const long *indices,
    uint n_tokens,
    uint n_head,
    uint head_dim,
    uint n_dims,
    uint dst_rows,
    uint pad,
    ulong dst_stride) {
    (void)pad;
    const uint pairs = n_dims >> 1;
    const uint blk_lo = __builtin_amdgcn_workgroup_id_x();
    const uint lane = __builtin_amdgcn_workitem_id_x();
    const uint j = blk_lo * 32U + lane;
    const uint head = __builtin_amdgcn_workgroup_id_y();
    const uint token = __builtin_amdgcn_workgroup_id_z();
    if (j >= pairs || head >= n_head || token >= n_tokens) return;
    const long target = indices[token];
    if (target < 0 || (ulong)target >= dst_rows) return;

    const ulong row = (ulong)token * (ulong)n_head + (ulong)head;
    __global const float *row_in = src + row * (ulong)head_dim;
    const float2 cs = vload2(0, table + (ulong)token * (ulong)n_dims + (ulong)(j << 1));
    const float x0 = row_in[j];
    const float x1 = row_in[j + pairs];
    const float y0 = x0 * cs.x - x1 * cs.y;
    const float y1 = x0 * cs.y + x1 * cs.x;

    const float ay0 = fabs(y0);
    const float amax0 = mf_wave_max_f32(ay0);
    const uint w0 = (uint)ctz(__builtin_amdgcn_ballot_w32(ay0 == amax0));
    const float mv0 = as_float(__builtin_amdgcn_ds_bpermute(w0 << 2, as_int(y0)));
    const float d0 = mv0 * (-0.125f);
    const float id0 = (d0 != 0.0f) ? (1.0f / d0) : 0.0f;
    const uint xi0 = (uint)clamp((int)(y0 * id0 + 8.5f), 0, 15);
    const uint hi0 = __builtin_amdgcn_permlanex16(xi0, xi0, 0x76543210U, 0xFEDCBA98U, false, false);

    const float ay1 = fabs(y1);
    const float amax1 = mf_wave_max_f32(ay1);
    const uint w1 = (uint)ctz(__builtin_amdgcn_ballot_w32(ay1 == amax1));
    const float mv1 = as_float(__builtin_amdgcn_ds_bpermute(w1 << 2, as_int(y1)));
    const float d1 = mv1 * (-0.125f);
    const float id1 = (d1 != 0.0f) ? (1.0f / d1) : 0.0f;
    const uint xi1 = (uint)clamp((int)(y1 * id1 + 8.5f), 0, 15);
    const uint hi1 = __builtin_amdgcn_permlanex16(xi1, xi1, 0x76543210U, 0xFEDCBA98U, false, false);

    const uint head_blocks = head_dim >> 5;
    const uint blk_hi = blk_lo + (pairs >> 5);
    __global uchar *head_dst = dst_kv + (size_t)target * dst_stride + (size_t)head * (size_t)head_blocks * 18U;
    __global uchar *b0 = head_dst + (size_t)blk_lo * 18U;
    __global uchar *b1 = head_dst + (size_t)blk_hi * 18U;
    if (lane == 0U) {
        *(__global ushort *)b0 = as_ushort((_Float16)d0);
        *(__global ushort *)b1 = as_ushort((_Float16)d1);
    }
    if (lane < 16U) {
        b0[2U + lane] = (uchar)(xi0 | (hi0 << 4U));
        b1[2U + lane] = (uchar)(xi1 | (hi1 << 4U));
    }
}

// Flash attention for grouped-query heads with its own softmax accumulator. One
// workgroup handles one (query token, query head): the score pass computes each
// key's dot product once and keeps the scores in local memory, the maximum and
// the sum are reduced across the workgroup, and the value pass then walks the
// keys once per output element. A key the mask marks as excluded scores minus
// infinity and therefore contributes nothing. Values from the f16 cache accumulate
// in f32, matching the precision accepted by the backend contract.
#define MFA_MAX_KV 4096U
#define MFA_RED 256U
#define MFA_RED_PER_KEY 8U
#define MFA_SCORE_LANES (MFA_RED / MFA_RED_PER_KEY)

static inline __attribute__((always_inline))
void flash_attn_impl(
    __global float *out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass,
    __local float *lds, uint score_capacity, bool wave_scores) {
    __local float *scores = lds;
    __local float *red = lds + score_capacity;
    /* Keep the maximum alive until every wave has read it. A fast wave may
     * finish its exponentials before another wave loads red[0]; reusing red
     * for the sum would overwrite that wave's normalization reference. */
    __local float *sum_red = red + MFA_RED;

    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint token = wg / n_head;
    const uint head = wg % n_head;
    const uint group = n_head / n_head_kv;
    const uint kv_head = head / group;
    if ((dv % MFA_RED_PER_KEY) != 0U) {
        return;
    }

    __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
    __global const short *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    // Each live score and reduction lane is assigned before use on the wave path.
    if (!wave_scores) {
        for (uint i = lid; i < MFA_MAX_KV; i += MFA_RED) {
            scores[i] = 0.0f;
        }
        for (uint i = lid; i < 2U * MFA_RED; i += MFA_RED) {
            red[i] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    /* Score pass. Several workitems share one key row so that the reads of a
     * wave stay consecutive instead of each thread walking a row of its own,
     * which is what made this pass slower than the stock path: one workitem per
     * key means every thread in a wave touches a different row, so every access
     * lands on a different cache line. Each lane sums one slice of the row and
     * the lane sums are combined in local memory. */
    float local_max = -INFINITY;
    const uint n_batches = (n_kv + MFA_SCORE_LANES - 1U) / MFA_SCORE_LANES;
    const uint chunk = (dv + MFA_RED_PER_KEY - 1U) / MFA_RED_PER_KEY;
    for (uint batch = 0; batch < n_batches; ++batch) {
        const uint key = batch * MFA_SCORE_LANES + lid / MFA_RED_PER_KEY;
        const uint lane = lid % MFA_RED_PER_KEY;
        const float mask_value = (key < n_kv && mask_pass != 0U)
            ? (float)as_half((ushort)mask_row[key]) : 0.0f;
        const bool active = key < n_kv && mask_value != -INFINITY;
        float partial = 0.0f;
        if (active) {
            __global const short *k_row = k_base + (ulong)key * (ulong)kv_st_k;
            const uint begin = lane * chunk;
            const uint end = min(begin + chunk, dv);
            for (uint d = begin; d < end; ++d) {
                partial += q_row[d] * (float)as_half((ushort)k_row[d]);
            }
        }
        float s = 0.0f;
        if (wave_scores) {
            // Each eight-lane key stays inside one gfx1103 wave. Gather the
            // partial sums in the same lane order as the shared-memory path.
            const uint first_lane = (lid % 32U) & ~(MFA_RED_PER_KEY - 1U);
            for (uint i = 0U; i < MFA_RED_PER_KEY; ++i) {
                s += as_float(__builtin_amdgcn_ds_bpermute((first_lane + i) * 4U, as_int(partial)));
            }
        } else {
            red[lid] = partial;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane == 0U && key < n_kv) {
                for (uint i = 0U; i < MFA_RED_PER_KEY; ++i) s += red[lid + i];
            }
        }
        if (lane == 0U && key < n_kv) {
            /* A masked slot need not contain initialized K/V. Do not turn its
             * NaN/Inf bytes into a score before applying the mask. */
            s = active ? s * scale + mask_value : -INFINITY;
            scores[key] = s;
            local_max = fmax(local_max, s);
        }
        if (!wave_scores) barrier(CLK_LOCAL_MEM_FENCE);
    }
    red[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = MFA_RED / 2U; stride > 0U; stride >>= 1U) {
        if (lid < stride) red[lid] = fmax(red[lid], red[lid + stride]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float m = red[0];

    float local_sum = 0.0f;
    for (uint kv = lid; kv < n_kv; kv += MFA_RED) {
        /* An entirely masked row has m == -Inf; exp(-Inf - -Inf) is NaN. */
        const float p = scores[kv] == -INFINITY ? 0.0f : exp(scores[kv] - m);
        scores[kv] = p;
        local_sum += p;
    }
    sum_red[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = MFA_RED / 2U; stride > 0U; stride >>= 1U) {
        if (lid < stride) sum_red[lid] += sum_red[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float total = sum_red[0];
    const float inverse = (total == 0.0f) ? 0.0f : (1.0f / total);

    for (uint d = lid; d < dv; d += MFA_RED) {
        float acc = 0.0f;
        for (uint kv = 0; kv < n_kv; ++kv) {
            const float p = scores[kv];
            if (p == 0.0f) {
                continue;
            }
            acc += p * (float)as_half((ushort)v_base[(ulong)kv * (ulong)kv_st_k + d]);
        }
        out[(ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h + d] = acc * inverse;
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(MFA_RED, MFA_RED)))
void flash_attn_f32(
    __global float *out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    __local float lds[MFA_MAX_KV + 2U * MFA_RED];
    flash_attn_impl(out, q, k, v, mask, dv, n_kv, n_head, n_head_kv, n_q, scale,
                    q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t,
                    mask_pass, lds, MFA_MAX_KV, false);
}

__kernel __attribute__((amdgpu_flat_work_group_size(MFA_RED, MFA_RED)))
void flash_attn_f32_wave8(
    __global float *out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    __local float lds[2048U + 2U * MFA_RED];
    flash_attn_impl(out, q, k, v, mask, dv, n_kv, n_head, n_head_kv, n_q, scale,
                    q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t,
                    mask_pass, lds, 2048U, true);
}

// Coarse 128-token (-inf = 0xFC00) bitmask skip + exact 16-KV tile finder for unified KV caches.
static inline __attribute__((always_inline))
uint mf_next_active_tile16(__global const short *mask_row, uint tile_start, uint tile_end,
                           uint n_kv, uint mask_pass, uint lane, float *out_mv, uint *out_bits) {
    if (tile_start >= tile_end) {
        *out_mv = -INFINITY;
        *out_bits = 0U;
        return tile_end;
    }
    if ((mask_pass & 1U) == 0U) {
        const uint kv = (tile_start << 4) + lane;
        const bool valid = (lane < 16U && kv < n_kv);
        *out_mv = valid ? 0.0f : -INFINITY;
        *out_bits = __builtin_amdgcn_ballot_w32(valid);
        return tile_start;
    }
    uint t = tile_start;
    // Fast path: check immediate 16-token tile first (eliminates redundant coarse scans in active ranges).
    {
        const uint kv = (t << 4) + lane;
        const float mv = (lane < 16U && kv < n_kv) ? (float)as_half((ushort)mask_row[kv]) : -INFINITY;
        const uint bits = __builtin_amdgcn_ballot_w32(lane < 16U && mv != -INFINITY);
        if (bits != 0U) {
            *out_mv = mv;
            *out_bits = bits;
            return t;
        }
        ++t;
    }
    // Coarse skip: 512 tokens per dual coalesced 128-bit load with direct ctz jump to active tile.
    const bool mask_a16 = ((((ulong)mask_row) & 15ULL) == 0ULL);
    if (mask_a16) {
        while (t + 32U <= tile_end && ((t << 4) + 512U) <= n_kv) {
            const uint4 m0 = *(__global const uint4 *)(mask_row + (ulong)(t << 4) + (ulong)(lane * 8U));
            const uint4 m1 = *(__global const uint4 *)(mask_row + (ulong)(t << 4) + 256UL + (ulong)(lane * 8U));
            const uint a0 = (m0.x != 0xFC00FC00U) | (m0.y != 0xFC00FC00U) |
                            (m0.z != 0xFC00FC00U) | (m0.w != 0xFC00FC00U);
            const uint a1 = (m1.x != 0xFC00FC00U) | (m1.y != 0xFC00FC00U) |
                            (m1.z != 0xFC00FC00U) | (m1.w != 0xFC00FC00U);
            const uint b0 = __builtin_amdgcn_ballot_w32(a0);
            if (b0 != 0U) {
                t += ((uint)ctz(b0) >> 1);
                break;
            }
            const uint b1 = __builtin_amdgcn_ballot_w32(a1);
            if (b1 != 0U) {
                t += 16U + ((uint)ctz(b1) >> 1);
                break;
            }
            t += 32U;
        }
        while (t + 16U <= tile_end && ((t << 4) + 256U) <= n_kv) {
            const uint4 mv4 = *(__global const uint4 *)(mask_row + (ulong)(t << 4) + (ulong)(lane * 8U));
            const uint any = (mv4.x != 0xFC00FC00U) | (mv4.y != 0xFC00FC00U) |
                             (mv4.z != 0xFC00FC00U) | (mv4.w != 0xFC00FC00U);
            const uint b = __builtin_amdgcn_ballot_w32(any);
            if (b != 0U) {
                t += ((uint)ctz(b) >> 1);
                break;
            }
            t += 16U;
        }
    }
    while (t < tile_end) {
        const uint kv = (t << 4) + lane;
        const float mv = (lane < 16U && kv < n_kv) ? (float)as_half((ushort)mask_row[kv]) : -INFINITY;
        const uint bits = __builtin_amdgcn_ballot_w32(lane < 16U && mv != -INFINITY);
        if (bits != 0U) {
            *out_mv = mv;
            *out_bits = bits;
            return t;
        }
        ++t;
    }
    *out_mv = -INFINITY;
    *out_bits = 0U;
    return tile_end;
}

// GQA-shared FlashAttention for head_dim == 128 on gfx1103 (Wave32).
// One 256-thread workgroup (8 waves) serves up to 8 query heads belonging to the
// same (token, kv_head) pair, reading each active K/V tile once into LDS and
// skipping completely masked 16-key tiles without touching uninitialized K/V.
// Zero-barrier 256-token coalesced warp-ballot mask fast-skip for GQA decode attention:
// checks the immediate 16-token tile first (0 extra overhead inside active KV ranges), then
// scans 256 tokens per single coalesced global_load_b128 (32 lanes x 8 FP16, 0 barriers, 0 LDS).
static inline __attribute__((always_inline))
uint mf_attn_find_active_tile16(__global const short *mask_row, uint start_kv, uint n_kv,
                                uint mask_pass, bool mask_a16, uint lane,
                                float *out_mv, uint *out_bits) {
    uint kv = start_kv;
    if ((mask_pass & 1U) == 0U) {
        if (kv < n_kv) {
            const uint rem = n_kv - kv;
            *out_mv = (lane < rem && lane < 16U) ? 0.0f : -INFINITY;
            *out_bits = (rem >= 16U) ? 0xFFFFU : ((1U << rem) - 1U);
        }
        return kv;
    }
    if (kv < n_kv) {
        const float mv = (lane < 16U && kv + lane < n_kv) ? (float)as_half((ushort)mask_row[kv + lane]) : -INFINITY;
        const uint bits = __builtin_amdgcn_ballot_w32(lane < 16U && mv != -INFINITY);
        if (bits != 0U) {
            *out_mv = mv;
            *out_bits = bits;
            return kv;
        }
        kv += 16U;
    }
    if (mask_a16) {
        while (kv + 512U <= n_kv) {
            const uint4 m0 = *(__global const uint4 *)(mask_row + kv + lane * 8U);
            const uint4 m1 = *(__global const uint4 *)(mask_row + kv + 256U + lane * 8U);
            const uint a0 = (m0.x != 0xFC00FC00U) | (m0.y != 0xFC00FC00U) |
                            (m0.z != 0xFC00FC00U) | (m0.w != 0xFC00FC00U);
            const uint a1 = (m1.x != 0xFC00FC00U) | (m1.y != 0xFC00FC00U) |
                            (m1.z != 0xFC00FC00U) | (m1.w != 0xFC00FC00U);
            const uint b0 = __builtin_amdgcn_ballot_w32(a0);
            if (b0 != 0U) {
                kv += ((uint)ctz(b0) >> 1) * 16U;
                break;
            }
            const uint b1 = __builtin_amdgcn_ballot_w32(a1);
            if (b1 != 0U) {
                kv += 256U + ((uint)ctz(b1) >> 1) * 16U;
                break;
            }
            kv += 512U;
        }
        while (kv + 256U <= n_kv) {
            const uint4 mv4 = *(__global const uint4 *)(mask_row + kv + lane * 8U);
            const uint any = (mv4.x != 0xFC00FC00U) | (mv4.y != 0xFC00FC00U) |
                             (mv4.z != 0xFC00FC00U) | (mv4.w != 0xFC00FC00U);
            const uint b = __builtin_amdgcn_ballot_w32(any);
            if (b != 0U) {
                kv += ((uint)ctz(b) >> 1) * 16U;
                break;
            }
            kv += 256U;
        }
    }
    while (kv < n_kv) {
        const float mv = (lane < 16U && kv + lane < n_kv) ? (float)as_half((ushort)mask_row[kv + lane]) : -INFINITY;
        const uint bits = __builtin_amdgcn_ballot_w32(lane < 16U && mv != -INFINITY);
        if (bits != 0U) {
            *out_mv = mv;
            *out_bits = bits;
            return kv;
        }
        kv += 16U;
    }
    return n_kv;
}

// Precompute per-query [first_active_tile16, last_active_tile16_end) from F16 attention mask.
// Runs once per graph (0.02 ms) and is shared across all 28 layers to eliminate dead-zone mask scans
// and balance split-KV partitions across active tokens only.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void attn_mask_ranges_f16(
    __global uint2 *out_ranges,
    __global const short *mask,
    uint n_q,
    uint n_kv,
    uint mask_st_t) {
    const uint q = __builtin_amdgcn_workgroup_id_y();
    if (q >= n_q) return;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    __local uint lds_min[8];
    __local uint lds_max[8];

    __global const short *mask_row = mask + (ulong)q * (ulong)mask_st_t;
    uint my_min = 0xFFFFFFFFU;
    uint my_max = 0U;
    bool my_any = false;

    if ((((ulong)mask_row) & 15UL) == 0UL) {
        const uint n8 = n_kv >> 3;
        __global const uint4 *m4 = (__global const uint4 *)mask_row;
        for (uint i8 = lid; i8 < n8; i8 += 256U) {
            const uint4 v = m4[i8];
            if ((v.x != 0xFC00FC00U) || (v.y != 0xFC00FC00U) ||
                (v.z != 0xFC00FC00U) || (v.w != 0xFC00FC00U)) {
                const uint t = i8 >> 1;
                if (t < my_min) my_min = t;
                if (t > my_max) my_max = t;
                my_any = true;
            }
        }
        for (uint c = (n8 << 3) + lid; c < n_kv; c += 256U) {
            if ((ushort)mask_row[c] != 0xFC00U) {
                const uint t = c >> 4;
                if (t < my_min) my_min = t;
                if (t > my_max) my_max = t;
                my_any = true;
            }
        }
    } else {
        for (uint c = lid; c < n_kv; c += 256U) {
            if ((ushort)mask_row[c] != 0xFC00U) {
                const uint t = c >> 4;
                if (t < my_min) my_min = t;
                if (t > my_max) my_max = t;
                my_any = true;
            }
        }
    }
    if (!my_any) {
        my_min = 0xFFFFFFFFU;
        my_max = 0U;
    }

    // Wave32 min/max reduction via DPP + permlanex16.
    uint w_min = my_min;
    uint w_max = my_any ? (my_max + 1U) : 0U;
    w_min = min(w_min, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_min), 0xB1, 0xF, 0xF, true)));
    w_max = max(w_max, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_max), 0xB1, 0xF, 0xF, true)));
    w_min = min(w_min, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_min), 0x4E, 0xF, 0xF, true)));
    w_max = max(w_max, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_max), 0x4E, 0xF, 0xF, true)));
    w_min = min(w_min, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_min), 0x141, 0xF, 0xF, true)));
    w_max = max(w_max, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_max), 0x141, 0xF, 0xF, true)));
    w_min = min(w_min, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_min), 0x140, 0xF, 0xF, true)));
    w_max = max(w_max, as_uint(__builtin_amdgcn_mov_dpp(as_int(w_max), 0x140, 0xF, 0xF, true)));
    w_min = min(w_min, as_uint(__builtin_amdgcn_permlanex16(as_int(w_min), as_int(w_min), 0x76543210U, 0xFEDCBA98U, false, false)));
    w_max = max(w_max, as_uint(__builtin_amdgcn_permlanex16(as_int(w_max), as_int(w_max), 0x76543210U, 0xFEDCBA98U, false, false)));

    if (lane == 0U) {
        lds_min[wave] = w_min;
        lds_max[wave] = w_max;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0U) {
        uint g_min = lds_min[0];
        uint g_max = lds_max[0];
        #pragma unroll
        for (uint w = 1U; w < 8U; ++w) {
            g_min = min(g_min, lds_min[w]);
            g_max = max(g_max, lds_max[w]);
        }
        out_ranges[q] = (g_max > g_min) ? (uint2)(g_min, g_max) : (uint2)(0U, 0U);
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128(
    __global float *out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    if (dv != 128U) return;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint group = n_head / n_head_kv;
    const uint q_chunks = (group + 7U) >> 3;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint kv_groups = n_head_kv * q_chunks;
    const uint token = wg / kv_groups;
    const uint rem = wg - token * kv_groups;
    const uint kv_head = rem / q_chunks;
    const uint chunk_idx = rem - kv_head * q_chunks;
    const uint head_in_group = chunk_idx * 8U + wave;
    const bool active_wave = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    mf_f16x2 qh0 = (mf_f16x2)(0.0f);
    mf_f16x2 qh1 = (mf_f16x2)(0.0f);
    if (active_wave) {
        __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
        const float4 qv = *(__global const float4 *)(q_row + lane * 4U);
        qh0 = (mf_f16x2)((_Float16)qv.x, (_Float16)qv.y);
        qh1 = (mf_f16x2)((_Float16)qv.z, (_Float16)qv.w);
    }

    __global const short *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    __local ushort lds_k[2][16U * 128U] __attribute__((aligned(16)));
    __local ushort lds_v[2][16U * 128U] __attribute__((aligned(16)));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = (float4)(0.0f);

    const uint load_t = lid >> 4;
    const uint load_d = (lid & 15U) * 8U;
    uint buf = 0U;

    const bool mask_a16 = ((((ulong)mask_row) & 15ULL) == 0ULL);
    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_kv = mf_attn_find_active_tile16(mask_row, 0U, n_kv, mask_pass, mask_a16, lane, &cur_mv, &cur_bits);

    if (cur_kv < n_kv) {
        if ((cur_bits >> load_t) & 1U) {
            const uint kv = cur_kv + load_t;
            *(__local uint4 *)(&lds_k[0][load_t * 128U + load_d]) =
                *(__global const uint4 *)(k_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
            *(__local uint4 *)(&lds_v[0][load_t * 128U + load_d]) =
                *(__global const uint4 *)(v_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    while (cur_kv < n_kv) {
        // Prefetch next active tile's K/V from DRAM into registers while current LDS tile computes.
        float next_mv = -INFINITY;
        uint next_bits = 0U;
        const uint next_kv = mf_attn_find_active_tile16(mask_row, cur_kv + 16U, n_kv, mask_pass, mask_a16, lane, &next_mv, &next_bits);
        uint4 k_pref = (uint4)(0U), v_pref = (uint4)(0U);
        const bool load_next = (next_kv < n_kv) && (((next_bits >> load_t) & 1U) != 0U);
        if (load_next) {
            const uint kv = next_kv + load_t;
            k_pref = *(__global const uint4 *)(k_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
            v_pref = *(__global const uint4 *)(v_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
        }

        if (active_wave) {
            const __local ushort *cur_k = lds_k[buf];
            const __local ushort *cur_v = lds_v[buf];
            float my_score = -INFINITY;
            if (cur_bits == 0xFFFFU) {
                #pragma unroll
                for (uint t = 0U; t < 16U; t += 2U) {
                    const uint2 kp0 = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    const uint2 kp1 = *(__local const uint2 *)(&cur_k[(t + 1U) * 128U + lane * 4U]);
                    float d0 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp0.x), 0.0f, false);
                    float d1 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp1.x), 0.0f, false);
                    d0 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp0.y), d0, false);
                    d1 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp1.y), d1, false);
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0xB1, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0xB1, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x4E, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x4E, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x141, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x141, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x140, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x140, 0xF, 0xF, true));
                    d0 += mf_swap_half16_f32(d0);
                    d1 += mf_swap_half16_f32(d1);
                    if (lane == t) my_score = d0 * scale + cur_mv;
                    if (lane == t + 1U) my_score = d1 * scale + cur_mv;
                }
            } else {
                uint bits = cur_bits;
                while (bits != 0U) {
                    const uint t = (uint)ctz(bits);
                    bits &= bits - 1U;
                    const uint2 kp = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    float dot = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp.x), 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp.y), dot, false);
                    dot = mf_wave_sum_f32(dot);
                    if (lane == t) {
                        my_score = dot * scale + cur_mv;
                    }
                }
            }

            // Only lanes 0..15 hold scores; 4 VALU DPP steps reduce 0..15, then permlanex16 broadcasts to 16..31.
            const float m_tile = mf_broadcast_lo16_f32(mf_half_wave_max_f32(my_score), lane);

            const float m_new = fmax(m_val, m_tile);
            if (m_new != -INFINITY) {
                const float alpha = (m_val == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((m_val - m_new) * 1.4426950408889634f);
                acc *= alpha;
                l_val *= alpha;
                const float my_p = (lane < 16U && ((cur_bits >> lane) & 1U)) ? __builtin_amdgcn_exp2f((my_score - m_new) * 1.4426950408889634f) : 0.0f;
                const float l_tile = mf_broadcast_lo16_f32(mf_half_wave_sum_f32(my_p), lane);
                l_val += l_tile;

                if (cur_bits == 0xFFFFU) {
                    #pragma unroll
                    for (uint t = 0U; t < 16U; t += 2U) {
                        const float p0 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const float p1 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t + 1U));
                        const ushort4 v0 = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        const ushort4 v1 = *(__local const ushort4 *)(&cur_v[(t + 1U) * 128U + lane * 4U]);
                        acc.x = fma(p0, (float)as_half(v0.x), acc.x);
                        acc.y = fma(p0, (float)as_half(v0.y), acc.y);
                        acc.z = fma(p0, (float)as_half(v0.z), acc.z);
                        acc.w = fma(p0, (float)as_half(v0.w), acc.w);
                        acc.x = fma(p1, (float)as_half(v1.x), acc.x);
                        acc.y = fma(p1, (float)as_half(v1.y), acc.y);
                        acc.z = fma(p1, (float)as_half(v1.z), acc.z);
                        acc.w = fma(p1, (float)as_half(v1.w), acc.w);
                    }
                } else {
                    uint bits = cur_bits;
                    while (bits != 0U) {
                        const uint t = (uint)ctz(bits);
                        bits &= bits - 1U;
                        const float p = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const ushort4 vh = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        acc.x = fma(p, (float)as_half(vh.x), acc.x);
                        acc.y = fma(p, (float)as_half(vh.y), acc.y);
                        acc.z = fma(p, (float)as_half(vh.z), acc.z);
                        acc.w = fma(p, (float)as_half(vh.w), acc.w);
                    }
                }
                m_val = m_new;
            }
        }

        buf ^= 1U;
        if (next_kv < n_kv) {
            if (load_next) {
                *(__local uint4 *)(&lds_k[buf][load_t * 128U + load_d]) = k_pref;
                *(__local uint4 *)(&lds_v[buf][load_t * 128U + load_d]) = v_pref;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        cur_kv = next_kv;
        cur_mv = next_mv;
        cur_bits = next_bits;
    }

    if (active_wave) {
        const float inv = (l_val == 0.0f) ? 0.0f : (1.0f / l_val);
        const float4 r = acc * inv;
        const ulong out_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h + (ulong)(lane * 4U);
        if ((mask_pass & 2U) != 0U) {
            *(__global ushort4 *)((__global ushort *)out + out_off) = (ushort4)(
                as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
        } else {
            *(__global float4 *)(out + out_off) = r;
        }
    }
}

// Prefill Multi-Query (16-Query x 16-KV) WMMA FlashAttention-2 for head_dim == 128 on gfx1103.
// One 256-thread workgroup (8 waves) serves 16 query tokens x 2 GQA heads (4 waves per head,
// 32 dims per wave), giving 32x KV reuse per DRAM load and using native v_wmma_f32_16x16x16_f16
// 256-token dual-uint4 ping-pong coarse empty-mask skip for 16-row prefill WMMA kernels:
// 1 barrier per 256 empty KV tokens (4x fewer empty-block barriers than 2 barriers/128t),
// and zero coarse-skip overhead inside active causal ranges.
static inline __attribute__((always_inline))
uint mf_attn_prefill_skip_empty(__global const short *mask, uint kv, uint n_kv,
                                uint q_base, uint n_q, uint mask_st_t, bool mask_a16,
                                uint lid, uint wave, uint lane, __local uint *lds_wave_bits) {
    bool need_barrier = true;
    if (mask_a16) {
        uint c_slot = 8U;
        const uint cmq = lid >> 4;
        const uint cmk = (lid & 15U) * 8U;
        const bool q_ok = (q_base + cmq < n_q);
        __global const short *row_m = mask + (ulong)(q_base + cmq) * (ulong)mask_st_t;
        while (kv + 256U <= n_kv) {
            uint active_c = 0U;
            if (q_ok) {
                const uint4 m0 = *(__global const uint4 *)(row_m + (ulong)(kv + cmk));
                const uint4 m1 = *(__global const uint4 *)(row_m + (ulong)(kv + 128U + cmk));
                active_c = (uint)((m0.x != 0xFC00FC00U) | (m0.y != 0xFC00FC00U) |
                                  (m0.z != 0xFC00FC00U) | (m0.w != 0xFC00FC00U) |
                                  (m1.x != 0xFC00FC00U) | (m1.y != 0xFC00FC00U) |
                                  (m1.z != 0xFC00FC00U) | (m1.w != 0xFC00FC00U));
            }
            const uint cb = __builtin_amdgcn_ballot_w32(active_c != 0U);
            if (lane == 0U) lds_wave_bits[c_slot + wave] = cb;
            barrier(CLK_LOCAL_MEM_FENCE);
            const uint any_c = lds_wave_bits[c_slot + 0U] | lds_wave_bits[c_slot + 1U] |
                               lds_wave_bits[c_slot + 2U] | lds_wave_bits[c_slot + 3U] |
                               lds_wave_bits[c_slot + 4U] | lds_wave_bits[c_slot + 5U] |
                               lds_wave_bits[c_slot + 6U] | lds_wave_bits[c_slot + 7U];
            need_barrier = (c_slot == 0U);
            if (any_c != 0U) break;
            kv += 256U;
            c_slot ^= 8U;
        }
    }
    if (need_barrier && kv < n_kv) barrier(CLK_LOCAL_MEM_FENCE);
    return kv;
}

static inline __attribute__((always_inline)) uint2 mf_attn_prefill_qblock_range(
    __global const uint2 *mask_ranges, uint q_base, uint n_q, uint n_kv, uint lane) {
    if (mask_ranges == 0) return (uint2)(0U, n_kv);
    uint r_lo = 0xFFFFFFFFU;
    uint r_hi = 0U;
    if (lane < 16U) {
        const uint qt = q_base + lane;
        if (qt < n_q) {
            const uint2 tr = mask_ranges[qt];
            if (tr.x < tr.y) {
                r_lo = tr.x;
                r_hi = tr.y;
            }
        }
    }
    r_lo = min(r_lo, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_lo), 0xB1, 0xF, 0xF, true)));
    r_lo = min(r_lo, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_lo), 0x4E, 0xF, 0xF, true)));
    r_lo = min(r_lo, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_lo), 0x141, 0xF, 0xF, true)));
    r_lo = min(r_lo, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_lo), 0x140, 0xF, 0xF, true)));
    r_hi = max(r_hi, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_hi), 0xB1, 0xF, 0xF, true)));
    r_hi = max(r_hi, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_hi), 0x4E, 0xF, 0xF, true)));
    r_hi = max(r_hi, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_hi), 0x141, 0xF, 0xF, true)));
    r_hi = max(r_hi, as_uint(__builtin_amdgcn_mov_dpp(as_int(r_hi), 0x140, 0xF, 0xF, true)));
    const uint lo_sw = mf_swap_half16_u32(r_lo);
    const uint hi_sw = mf_swap_half16_u32(r_hi);
    r_lo = (lane < 16U) ? r_lo : lo_sw;
    r_hi = (lane < 16U) ? r_hi : hi_sw;
    if (r_lo >= r_hi) return (uint2)(n_kv, 0U);
    const uint kv_end = ((r_hi << 4) < n_kv) ? (r_hi << 4) : n_kv;
    return (uint2)(r_lo << 4, kv_end);
}

// for both QK^T and PV while keeping online softmax accumulation strictly in FP32.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_wmma(
    __global float *out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    if (dv != 128U) return;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint h_slot = wave >> 2;
    const uint sub_w = wave & 3U;
    const uint d_base = sub_w << 5;

    const uint group = n_head / n_head_kv;
    const uint h_pairs = (group + 1U) >> 1;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint kv_pairs = n_head_kv * h_pairs;
    const uint q_block = wg / kv_pairs;
    const uint rem = wg - q_block * kv_pairs;
    const uint kv_head = rem / h_pairs;
    const uint pair_idx = rem - kv_head * h_pairs;
    const uint q_base = q_block << 4;
    if (q_base >= n_q) return;

    const uint head_in_group = pair_idx * 2U + h_slot;
    const bool active_head = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint row_base = (lane < 16U) ? 0U : 8U;

    // Load 16x32 Q slice once into FP16 WMMA input fragments (16 VGPRs).
    short16 q_frag0 = (short16)(0);
    short16 q_frag1 = (short16)(0);
    const uint q_tok = q_base + a_sub_row;
    if (active_head && q_tok < n_q) {
        __global const float *qp = q + (ulong)q_tok * (ulong)q_st_t + (ulong)head * (ulong)q_st_h + (ulong)d_base;
        short q_tmp[32];
        #pragma unroll
        for (uint p = 0U; p < 8U; ++p) {
            const float4 qv = *(__global const float4 *)(qp + p * 4U);
            q_tmp[p * 4U + 0U] = as_short((_Float16)qv.x);
            q_tmp[p * 4U + 1U] = as_short((_Float16)qv.y);
            q_tmp[p * 4U + 2U] = as_short((_Float16)qv.z);
            q_tmp[p * 4U + 3U] = as_short((_Float16)qv.w);
        }
        q_frag0 = (short16)(q_tmp[0], q_tmp[1], q_tmp[2], q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6], q_tmp[7],
                            q_tmp[8], q_tmp[9], q_tmp[10], q_tmp[11], q_tmp[12], q_tmp[13], q_tmp[14], q_tmp[15]);
        q_frag1 = (short16)(q_tmp[16], q_tmp[17], q_tmp[18], q_tmp[19], q_tmp[20], q_tmp[21], q_tmp[22], q_tmp[23],
                            q_tmp[24], q_tmp[25], q_tmp[26], q_tmp[27], q_tmp[28], q_tmp[29], q_tmp[30], q_tmp[31]);
    }

    typedef short mf_short16_a4 __attribute__((ext_vector_type(16), aligned(4)));
    const uint fa_k_stride = 136U;
    const uint fa_vt_stride = 18U;
    // Separate lds_k (4,352 B) and lds_vt (4,608 B): total 19,520 B (still 3 WG/CU = 24 waves/CU),
    // cuts barriers per tile from 4 -> 3 and overlaps V (with QK^T), next K (with Softmax), and next mask (with PV).
    __local short lds_k[16U * 136U] __attribute__((aligned(16)));
    __local short lds_vt[128U * 18U] __attribute__((aligned(16)));
    __local float lds_s[2U][4U][256U] __attribute__((aligned(16)));
    __local float lds_mask[256U] __attribute__((aligned(16)));
    __local short lds_p[2U][256U] __attribute__((aligned(16)));
    __local float lds_l[2U][16U];
    __local float lds_alpha[2U][16U] __attribute__((aligned(16)));
    __local uint lds_wave_bits[16U];

    float m_reg0 = -INFINITY, m_reg1 = -INFINITY;
    float l_reg0 = 0.0f, l_reg1 = 0.0f;

    float8 o_acc0 = (float8)(0.0f);
    float8 o_acc1 = (float8)(0.0f);

    __global const short *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *v_base = v + (ulong)kv_head * (ulong)kv_st_g;

    const uint mq = lid >> 4;
    const uint mk = lid & 15U;
    const uint load_t = lid >> 4;
    const uint load_d = (lid & 15U) * 8U;

    const bool mask_a16 = ((((ulong)mask) & 15ULL) == 0ULL) && ((mask_st_t & 7U) == 0U);
    const uint2 kv_rng = mf_attn_prefill_qblock_range(mask_ranges, q_base, n_q, n_kv, lane);
    const uint kv_end = kv_rng.y;
    uint kv_start = kv_rng.x;
    if (kv_start < kv_end) {
        float mval = -INFINITY;
        if (q_base + mq < n_q && kv_start + mk < kv_end) {
            mval = ((mask_pass & 1U) != 0U)
                ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(kv_start + mk)])
                : 0.0f;
        }
        lds_mask[lid] = mval;
        const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
        if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
        *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) =
            (kv_start + load_t < kv_end)
                ? *(__global const uint4 *)(k_base + (ulong)(kv_start + load_t) * (ulong)kv_st_k + (ulong)load_d)
                : (uint4)(0U);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    while (kv_start < kv_end) {
        const uint kv_bits = lds_wave_bits[0] | lds_wave_bits[1] | lds_wave_bits[2] | lds_wave_bits[3] |
                             lds_wave_bits[4] | lds_wave_bits[5] | lds_wave_bits[6] | lds_wave_bits[7];
        if (kv_bits == 0U) {
            kv_start = mf_attn_prefill_skip_empty(mask, kv_start + 16U, kv_end, q_base, n_q,
                                                  mask_st_t, mask_a16 && ((mask_pass & 1U) != 0U),
                                                  lid, wave, lane, lds_wave_bits);
            if (kv_start < kv_end) {
                float mval = -INFINITY;
                if (q_base + mq < n_q && kv_start + mk < kv_end) {
                    mval = ((mask_pass & 1U) != 0U)
                        ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(kv_start + mk)])
                        : 0.0f;
                }
                lds_mask[lid] = mval;
                const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
                if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
                *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) =
                    (kv_start + load_t < kv_end)
                        ? *(__global const uint4 *)(k_base + (ulong)(kv_start + load_t) * (ulong)kv_st_k + (ulong)load_d)
                        : (uint4)(0U);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            continue;
        }

        // Issue global V load now; stays in registers while QK^T executes on lds_k.
        short8 vv = (short8)(0);
        if (((kv_bits >> load_t) & 1U) != 0U) {
            const uint kv = kv_start + load_t;
            vv = *(__global const short8 *)(v_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
        }

        // Phase 1: QK^T partial 16x16 per 32-dim wave via 2 WMMA instructions.
        if (active_head) {
            float8 s_part;
            const short16 k0 = *(__local const short16 *)(&lds_k[b_sub_col * fa_k_stride + d_base + 0U]);
            __asm__ volatile (
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, 0"
                : "=&v"(s_part)
                : "v"(q_frag0), "v"(k0)
            );
            const short16 k1 = *(__local const short16 *)(&lds_k[b_sub_col * fa_k_stride + d_base + 16U]);
            __asm__ volatile (
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                : "+v"(s_part)
                : "v"(q_frag1), "v"(k1)
            );
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                lds_s[h_slot][sub_w][(row_base + e) * 16U + b_sub_col] = s_part[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Barrier #1 done: lds_s is ready, lds_k is dead, lds_vt is free.
        mf_store_vt_prefill_b32(lds_vt, load_d, load_t, vv);
        const uint next_kv_start = kv_start + 16U;
        uint4 k_pref = (uint4)(0U);
        if (next_kv_start + load_t < kv_end) {
            k_pref = *(__global const uint4 *)(k_base + (ulong)(next_kv_start + load_t) * (ulong)kv_st_k + (ulong)load_d);
        }

        // Phase 2: Exact FP32 online softmax (overlaps next_k global load).
        if (active_head) {
            const uint kc = lane & 15U;
            const uint half_w = lane >> 4;
            const float scale_l2 = scale * 1.4426950408889634f;
            #pragma unroll
            for (uint iter = 0U; iter < 2U; ++iter) {
                const uint qr = sub_w * 4U + iter * 2U + half_w;
                const uint idx = qr * 16U + kc;
                const float mv = lds_mask[idx];
                const float dot = lds_s[h_slot][0][idx] + lds_s[h_slot][1][idx] +
                                  lds_s[h_slot][2][idx] + lds_s[h_slot][3][idx];
                const float s = (mv != -INFINITY) ? fma(dot, scale_l2, mv * 1.4426950408889634f) : -INFINITY;
                const float m_tile = mf_half_wave_max_f32(s);

                const float m_old = (iter == 0U) ? m_reg0 : m_reg1;
                const float m_new = fmax(m_old, m_tile);
                const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_old - m_new);
                const float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(s - m_new);

                const float l_tile = mf_half_wave_sum_f32(p);

                lds_p[h_slot][idx] = as_short((_Float16)p);
                if (iter == 0U) {
                    m_reg0 = m_new;
                    if (kc == 0U) {
                        lds_alpha[h_slot][qr] = alpha;
                        l_reg0 = (m_new == -INFINITY) ? 0.0f : (l_reg0 * alpha + l_tile);
                    }
                } else {
                    m_reg1 = m_new;
                    if (kc == 0U) {
                        lds_alpha[h_slot][qr] = alpha;
                        l_reg1 = (m_new == -INFINITY) ? 0.0f : (l_reg1 * alpha + l_tile);
                    }
                }
            }
        }
        if (next_kv_start < kv_end) {
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = k_pref;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Barrier #2 done: lds_vt, lds_p, lds_alpha, lds_k ready; lds_mask dead -> preload next mask!
        if (next_kv_start < kv_end) {
            float mval = -INFINITY;
            if (q_base + mq < n_q && next_kv_start + mk < kv_end) {
                mval = ((mask_pass & 1U) != 0U)
                    ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(next_kv_start + mk)])
                    : 0.0f;
            }
            lds_mask[lid] = mval;
            const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
            if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
        }

        // Phase 3: Rescale O and accumulate O += P * V via 2 WMMA instructions per wave.
        if (active_head) {
            {
                const float4 al0 = *(__local const float4 *)(&lds_alpha[h_slot][row_base + 0U]);
                o_acc0.lo *= al0;
                o_acc1.lo *= al0;
                const float4 al1 = *(__local const float4 *)(&lds_alpha[h_slot][row_base + 4U]);
                o_acc0.hi *= al1;
                o_acc1.hi *= al1;
            }
            const short16 p_frag = *(__local const short16 *)(&lds_p[h_slot][a_sub_row * 16U]);
            const short16 vf0 = (short16)(*(__local const mf_short16_a4 *)(&lds_vt[(d_base + b_sub_col) * fa_vt_stride]));
            __asm__ volatile (
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                : "+v"(o_acc0)
                : "v"(p_frag), "v"(vf0)
            );
            const short16 vf1 = (short16)(*(__local const mf_short16_a4 *)(&lds_vt[(d_base + 16U + b_sub_col) * fa_vt_stride]));
            __asm__ volatile (
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                : "+v"(o_acc1)
                : "v"(p_frag), "v"(vf1)
            );
        }
        kv_start = next_kv_start;
        if (kv_start < kv_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active_head && (lane & 15U) == 0U) {
        const uint half_w = lane >> 4;
        lds_l[h_slot][sub_w * 4U + half_w] = l_reg0;
        lds_l[h_slot][sub_w * 4U + 2U + half_w] = l_reg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (active_head) {
        const bool out_f16 = (mask_pass & 2U) != 0U;
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (q_base + qr < n_q) {
                const float lv = lds_l[h_slot][qr];
                const float inv = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                const ulong row_off = (ulong)(q_base + qr) * (ulong)out_st_t + (ulong)head * (ulong)out_st_h;
                if (out_f16) {
                    __global ushort *out_row = (__global ushort *)out + row_off;
                    out_row[d_base + b_sub_col] = as_ushort((_Float16)(o_acc0[e] * inv));
                    out_row[d_base + 16U + b_sub_col] = as_ushort((_Float16)(o_acc1[e] * inv));
                } else {
                    __global float *out_row = out + row_off;
                    out_row[d_base + b_sub_col] = o_acc0[e] * inv;
                    out_row[d_base + 16U + b_sub_col] = o_acc1[e] * inv;
                }
            }
        }
    }
}

// Split-KV GQA FlashDecoding for long-context small-batch decode on gfx1103:
// partitions KV tiles across workgroup_id_y so all CUs stay busy even when
// n_q * n_head_kv < CU count.
#define MFA_SPLIT_STRIDE 132U

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_split(
    __global float *split_out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint num_splits,
    uint mask_pass) {
    if (dv != 128U) return;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint group = n_head / n_head_kv;
    const uint q_chunks = (group + 7U) >> 3;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint kv_groups = n_head_kv * q_chunks;
    const uint token = wg / kv_groups;
    const uint rem = wg - token * kv_groups;
    const uint kv_head = rem / q_chunks;
    const uint chunk_idx = rem - kv_head * q_chunks;
    const uint head_in_group = chunk_idx * 8U + wave;
    const bool active_wave = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    mf_f16x2 qh0 = (mf_f16x2)(0.0f);
    mf_f16x2 qh1 = (mf_f16x2)(0.0f);
    if (active_wave) {
        __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
        const float4 qv = *(__global const float4 *)(q_row + lane * 4U);
        qh0 = (mf_f16x2)((_Float16)qv.x, (_Float16)qv.y);
        qh1 = (mf_f16x2)((_Float16)qv.z, (_Float16)qv.w);
    }

    __global const short *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    __local ushort lds_k[2][16U * 128U] __attribute__((aligned(16)));
    __local ushort lds_v[2][16U * 128U] __attribute__((aligned(16)));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = (float4)(0.0f);

    uint t_lo = 0U;
    uint t_hi = (n_kv + 15U) >> 4;
    if (mask_ranges != 0) {
        const uint2 tr = mask_ranges[token];
        t_lo = tr.x;
        t_hi = tr.y;
    }
    const uint active_tiles = (t_hi > t_lo) ? (t_hi - t_lo) : 0U;
    const uint tile_begin = t_lo + (active_tiles * split) / num_splits;
    const uint tile_end = t_lo + (active_tiles * (split + 1U)) / num_splits;
    const uint load_t = lid >> 4;
    const uint load_d = (lid & 15U) * 8U;
    uint buf = 0U;

    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_tile = mf_next_active_tile16(mask_row, tile_begin, tile_end, n_kv, mask_pass, lane, &cur_mv, &cur_bits);

    if (cur_tile < tile_end) {
        if ((cur_bits >> load_t) & 1U) {
            const uint kv = (cur_tile << 4) + load_t;
            *(__local uint4 *)(&lds_k[0][load_t * 128U + load_d]) =
                *(__global const uint4 *)(k_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
            *(__local uint4 *)(&lds_v[0][load_t * 128U + load_d]) =
                *(__global const uint4 *)(v_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    while (cur_tile < tile_end) {
        float next_mv = -INFINITY;
        uint next_bits = 0U;
        uint next_tile = mf_next_active_tile16(mask_row, cur_tile + 1U, tile_end, n_kv, mask_pass, lane, &next_mv, &next_bits);
        uint4 k_pref = (uint4)(0U), v_pref = (uint4)(0U);
        const bool load_next = (next_tile < tile_end) && (((next_bits >> load_t) & 1U) != 0U);
        if (load_next) {
            const uint kv = (next_tile << 4) + load_t;
            k_pref = *(__global const uint4 *)(k_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
            v_pref = *(__global const uint4 *)(v_base + (ulong)kv * (ulong)kv_st_k + (ulong)load_d);
        }

        if (active_wave) {
            const __local ushort *cur_k = lds_k[buf];
            const __local ushort *cur_v = lds_v[buf];
            float my_score = -INFINITY;
            if (cur_bits == 0xFFFFU) {
                #pragma unroll
                for (uint t = 0U; t < 16U; t += 2U) {
                    const uint2 kp0 = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    const uint2 kp1 = *(__local const uint2 *)(&cur_k[(t + 1U) * 128U + lane * 4U]);
                    float d0 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp0.x), 0.0f, false);
                    float d1 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp1.x), 0.0f, false);
                    d0 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp0.y), d0, false);
                    d1 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp1.y), d1, false);
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0xB1, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0xB1, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x4E, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x4E, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x141, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x141, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x140, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x140, 0xF, 0xF, true));
                    d0 += mf_swap_half16_f32(d0);
                    d1 += mf_swap_half16_f32(d1);
                    if (lane == t) my_score = d0 * scale + cur_mv;
                    if (lane == t + 1U) my_score = d1 * scale + cur_mv;
                }
            } else {
                uint bits = cur_bits;
                while (bits != 0U) {
                    const uint t = (uint)ctz(bits);
                    bits &= bits - 1U;
                    const uint2 kp = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    float dot = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp.x), 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp.y), dot, false);
                    dot = mf_wave_sum_f32(dot);
                    if (lane == t) {
                        my_score = dot * scale + cur_mv;
                    }
                }
            }

            const float m_tile = mf_broadcast_lo16_f32(mf_half_wave_max_f32(my_score), lane);

            const float m_new = fmax(m_val, m_tile);
            if (m_new != -INFINITY) {
                const float alpha = (m_val == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((m_val - m_new) * 1.4426950408889634f);
                acc *= alpha;
                l_val *= alpha;
                const float my_p = (lane < 16U && ((cur_bits >> lane) & 1U)) ? __builtin_amdgcn_exp2f((my_score - m_new) * 1.4426950408889634f) : 0.0f;
                const float l_tile = mf_broadcast_lo16_f32(mf_half_wave_sum_f32(my_p), lane);
                l_val += l_tile;

                if (cur_bits == 0xFFFFU) {
                    #pragma unroll
                    for (uint t = 0U; t < 16U; t += 2U) {
                        const float p0 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const float p1 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t + 1U));
                        const ushort4 v0 = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        const ushort4 v1 = *(__local const ushort4 *)(&cur_v[(t + 1U) * 128U + lane * 4U]);
                        acc.x = fma(p0, (float)as_half(v0.x), acc.x);
                        acc.y = fma(p0, (float)as_half(v0.y), acc.y);
                        acc.z = fma(p0, (float)as_half(v0.z), acc.z);
                        acc.w = fma(p0, (float)as_half(v0.w), acc.w);
                        acc.x = fma(p1, (float)as_half(v1.x), acc.x);
                        acc.y = fma(p1, (float)as_half(v1.y), acc.y);
                        acc.z = fma(p1, (float)as_half(v1.z), acc.z);
                        acc.w = fma(p1, (float)as_half(v1.w), acc.w);
                    }
                } else {
                    uint bits = cur_bits;
                    while (bits != 0U) {
                        const uint t = (uint)ctz(bits);
                        bits &= bits - 1U;
                        const float p = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const ushort4 vh = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        acc.x = fma(p, (float)as_half(vh.x), acc.x);
                        acc.y = fma(p, (float)as_half(vh.y), acc.y);
                        acc.z = fma(p, (float)as_half(vh.z), acc.z);
                        acc.w = fma(p, (float)as_half(vh.w), acc.w);
                    }
                }
                m_val = m_new;
            }
        }

        buf ^= 1U;
        if (next_tile < tile_end) {
            if (load_next) {
                *(__local uint4 *)(&lds_k[buf][load_t * 128U + load_d]) = k_pref;
                *(__local uint4 *)(&lds_v[buf][load_t * 128U + load_d]) = v_pref;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        cur_tile = next_tile;
        cur_mv = next_mv;
        cur_bits = next_bits;
    }

    if (active_wave) {
        const ulong base_slot = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits + (ulong)split;
        __global float *dst = split_out + base_slot * (ulong)MFA_SPLIT_STRIDE;
        *(__global float4 *)(dst + lane * 4U) = acc;
        if (lane == 0U) {
            dst[128U] = m_val;
            dst[129U] = l_val;
        }
    }
}

// Q8_0 KV-cache GQA-128 FlashAttention (1.88x lower KV DRAM traffic, on-the-fly dequant into FP16 LDS).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_q8_0(
    __global float *out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint group = n_head / n_head_kv;
    const uint q_chunks = (group + 7U) >> 3;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint kv_groups = n_head_kv * q_chunks;
    const uint token = wg / kv_groups;
    const uint rem = wg - token * kv_groups;
    const uint kv_head = rem / q_chunks;
    const uint chunk_idx = rem - kv_head * q_chunks;
    const uint head_in_group = chunk_idx * 8U + wave;
    const bool active_wave = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    mf_f16x2 qh0 = (mf_f16x2)(0.0f);
    mf_f16x2 qh1 = (mf_f16x2)(0.0f);
    if (active_wave) {
        __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
        const float4 qv = *(__global const float4 *)(q_row + lane * 4U);
        qh0 = (mf_f16x2)((_Float16)qv.x, (_Float16)qv.y);
        qh1 = (mf_f16x2)((_Float16)qv.z, (_Float16)qv.w);
    }

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    __local ushort lds_k[2][16U * 128U] __attribute__((aligned(16)));
    __local ushort lds_v[2][16U * 128U] __attribute__((aligned(16)));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = (float4)(0.0f);

    const uint load_t = lid >> 4;
    const uint blk_idx = (lid >> 2) & 3U;
    const uint sub = lid & 3U;
    const uint load_d = (lid & 15U) * 8U;
    const ulong blk_off = (ulong)(blk_idx * 34U);
    const ulong q_off = blk_off + (ulong)(2U + sub * 8U);
    uint buf = 0U;

    const bool mask_a16 = ((((ulong)mask_row) & 15ULL) == 0ULL);
    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_kv = mf_attn_find_active_tile16(mask_row, 0U, n_kv, mask_pass, mask_a16, lane, &cur_mv, &cur_bits);

    if (cur_kv < n_kv) {
        if ((cur_bits >> load_t) & 1U) {
            const uint kv = cur_kv + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
            const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            const ushort vd = *(__global const ushort *)(v_base + row_off + blk_off);
            const uint2 vq = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
            *(__local uint4 *)(&lds_k[0][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(kd, kq);
            *(__local uint4 *)(&lds_v[0][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(vd, vq);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    while (cur_kv < n_kv) {
        float next_mv = -INFINITY;
        uint next_bits = 0U;
        const uint next_kv = mf_attn_find_active_tile16(mask_row, cur_kv + 16U, n_kv, mask_pass, mask_a16, lane, &next_mv, &next_bits);
        ushort kd_pref = 0U, vd_pref = 0U;
        uint2 kq_pref = (uint2)(0U), vq_pref = (uint2)(0U);
        const bool load_next = (next_kv < n_kv) && (((next_bits >> load_t) & 1U) != 0U);
        if (load_next) {
            const uint kv = next_kv + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            kd_pref = *(__global const ushort *)(k_base + row_off + blk_off);
            kq_pref = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            vd_pref = *(__global const ushort *)(v_base + row_off + blk_off);
            vq_pref = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
        }

        if (active_wave) {
            const __local ushort *cur_k = lds_k[buf];
            const __local ushort *cur_v = lds_v[buf];
            float my_score = -INFINITY;
            if (cur_bits == 0xFFFFU) {
                #pragma unroll
                for (uint t = 0U; t < 16U; t += 2U) {
                    const uint2 kp0 = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    const uint2 kp1 = *(__local const uint2 *)(&cur_k[(t + 1U) * 128U + lane * 4U]);
                    float d0 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp0.x), 0.0f, false);
                    float d1 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp1.x), 0.0f, false);
                    d0 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp0.y), d0, false);
                    d1 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp1.y), d1, false);
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0xB1, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0xB1, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x4E, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x4E, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x141, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x141, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x140, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x140, 0xF, 0xF, true));
                    d0 += mf_swap_half16_f32(d0);
                    d1 += mf_swap_half16_f32(d1);
                    if (lane == t) my_score = d0 * scale + cur_mv;
                    if (lane == t + 1U) my_score = d1 * scale + cur_mv;
                }
            } else {
                uint bits = cur_bits;
                while (bits != 0U) {
                    const uint t = (uint)ctz(bits);
                    bits &= bits - 1U;
                    const uint2 kp = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    float dot = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp.x), 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp.y), dot, false);
                    dot = mf_wave_sum_f32(dot);
                    if (lane == t) my_score = dot * scale + cur_mv;
                }
            }

            const float m_tile = mf_broadcast_lo16_f32(mf_half_wave_max_f32(my_score), lane);
            const float m_new = fmax(m_val, m_tile);
            if (m_new != -INFINITY) {
                const float alpha = (m_val == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((m_val - m_new) * 1.4426950408889634f);
                acc *= alpha;
                l_val *= alpha;
                const float my_p = (lane < 16U && ((cur_bits >> lane) & 1U)) ? __builtin_amdgcn_exp2f((my_score - m_new) * 1.4426950408889634f) : 0.0f;
                const float l_tile = mf_broadcast_lo16_f32(mf_half_wave_sum_f32(my_p), lane);
                l_val += l_tile;

                if (cur_bits == 0xFFFFU) {
                    #pragma unroll
                    for (uint t = 0U; t < 16U; t += 2U) {
                        const float p0 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const float p1 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t + 1U));
                        const ushort4 v0 = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        const ushort4 v1 = *(__local const ushort4 *)(&cur_v[(t + 1U) * 128U + lane * 4U]);
                        acc.x = fma(p0, (float)as_half(v0.x), acc.x);
                        acc.y = fma(p0, (float)as_half(v0.y), acc.y);
                        acc.z = fma(p0, (float)as_half(v0.z), acc.z);
                        acc.w = fma(p0, (float)as_half(v0.w), acc.w);
                        acc.x = fma(p1, (float)as_half(v1.x), acc.x);
                        acc.y = fma(p1, (float)as_half(v1.y), acc.y);
                        acc.z = fma(p1, (float)as_half(v1.z), acc.z);
                        acc.w = fma(p1, (float)as_half(v1.w), acc.w);
                    }
                } else {
                    uint bits = cur_bits;
                    while (bits != 0U) {
                        const uint t = (uint)ctz(bits);
                        bits &= bits - 1U;
                        const float p = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const ushort4 vh = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        acc.x = fma(p, (float)as_half(vh.x), acc.x);
                        acc.y = fma(p, (float)as_half(vh.y), acc.y);
                        acc.z = fma(p, (float)as_half(vh.z), acc.z);
                        acc.w = fma(p, (float)as_half(vh.w), acc.w);
                    }
                }
                m_val = m_new;
            }
        }

        buf ^= 1U;
        if (next_kv < n_kv) {
            if (load_next) {
                *(__local uint4 *)(&lds_k[buf][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(kd_pref, kq_pref);
                *(__local uint4 *)(&lds_v[buf][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(vd_pref, vq_pref);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        cur_kv = next_kv;
        cur_mv = next_mv;
        cur_bits = next_bits;
    }

    if (active_wave) {
        const float inv = (l_val == 0.0f) ? 0.0f : (1.0f / l_val);
        const float4 r = acc * inv;
        const ulong out_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h + (ulong)(lane * 4U);
        if ((mask_pass & 2U) != 0U) {
            *(__global ushort4 *)((__global ushort *)out + out_off) = (ushort4)(
                as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
        } else {
            *(__global float4 *)(out + out_off) = r;
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_q8_0_wmma(
    __global float *out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint h_slot = wave >> 2;
    const uint sub_w = wave & 3U;
    const uint d_base = sub_w << 5;

    const uint group = n_head / n_head_kv;
    const uint h_pairs = (group + 1U) >> 1;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint kv_pairs = n_head_kv * h_pairs;
    const uint q_block = wg / kv_pairs;
    const uint rem = wg - q_block * kv_pairs;
    const uint kv_head = rem / h_pairs;
    const uint pair_idx = rem - kv_head * h_pairs;
    const uint q_base = q_block << 4;
    if (q_base >= n_q) return;

    const uint head_in_group = pair_idx * 2U + h_slot;
    const bool active_head = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint row_base = (lane < 16U) ? 0U : 8U;

    short16 q_frag0 = (short16)(0);
    short16 q_frag1 = (short16)(0);
    const uint q_tok = q_base + a_sub_row;
    if (active_head && q_tok < n_q) {
        __global const float *qp = q + (ulong)q_tok * (ulong)q_st_t + (ulong)head * (ulong)q_st_h + (ulong)d_base;
        short q_tmp[32];
        #pragma unroll
        for (uint p = 0U; p < 8U; ++p) {
            const float4 qv = *(__global const float4 *)(qp + p * 4U);
            q_tmp[p * 4U + 0U] = as_short((_Float16)qv.x);
            q_tmp[p * 4U + 1U] = as_short((_Float16)qv.y);
            q_tmp[p * 4U + 2U] = as_short((_Float16)qv.z);
            q_tmp[p * 4U + 3U] = as_short((_Float16)qv.w);
        }
        q_frag0 = (short16)(q_tmp[0], q_tmp[1], q_tmp[2], q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6], q_tmp[7],
                            q_tmp[8], q_tmp[9], q_tmp[10], q_tmp[11], q_tmp[12], q_tmp[13], q_tmp[14], q_tmp[15]);
        q_frag1 = (short16)(q_tmp[16], q_tmp[17], q_tmp[18], q_tmp[19], q_tmp[20], q_tmp[21], q_tmp[22], q_tmp[23],
                            q_tmp[24], q_tmp[25], q_tmp[26], q_tmp[27], q_tmp[28], q_tmp[29], q_tmp[30], q_tmp[31]);
    }

    typedef short mf_short16_a4 __attribute__((ext_vector_type(16), aligned(4)));
    const uint fa_k_stride = 136U;
    const uint fa_vt_stride = 18U;
    __local short lds_k[16U * 136U] __attribute__((aligned(16)));
    __local short lds_vt[128U * 18U] __attribute__((aligned(16)));
    __local float lds_s[2U][4U][256U] __attribute__((aligned(16)));
    __local float lds_mask[256U] __attribute__((aligned(16)));
    __local short lds_p[2U][256U] __attribute__((aligned(16)));
    __local float lds_l[2U][16U];
    __local float lds_alpha[2U][16U] __attribute__((aligned(16)));
    __local uint lds_wave_bits[16U];

    float m_reg0 = -INFINITY, m_reg1 = -INFINITY;
    float l_reg0 = 0.0f, l_reg1 = 0.0f;

    float8 o_acc0 = (float8)(0.0f);
    float8 o_acc1 = (float8)(0.0f);

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;

    const uint mq = lid >> 4;
    const uint mk = lid & 15U;
    const uint load_t = lid >> 4;
    const uint blk_idx = (lid >> 2) & 3U;
    const uint sub = lid & 3U;
    const uint load_d = (lid & 15U) * 8U;
    const uint blk_off = blk_idx * 34U;
    const uint q_off = blk_off + 2U + sub * 8U;

    const bool mask_a16 = ((((ulong)mask) & 15ULL) == 0ULL) && ((mask_st_t & 7U) == 0U);
    const uint2 kv_rng = mf_attn_prefill_qblock_range(mask_ranges, q_base, n_q, n_kv, lane);
    const uint kv_end = kv_rng.y;
    uint kv_start = kv_rng.x;
    if (kv_start < kv_end) {
        float mval = -INFINITY;
        if (q_base + mq < n_q && kv_start + mk < kv_end) {
            mval = ((mask_pass & 1U) != 0U)
                ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(kv_start + mk)])
                : 0.0f;
        }
        lds_mask[lid] = mval;
        const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
        if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
        if (kv_start + load_t < kv_end) {
            const ulong row_off = (ulong)(kv_start + load_t) * (ulong)kv_st_k;
            const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
            const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = mf_dequant_q8_0_8_to_f16(kd, kq);
        } else {
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    while (kv_start < kv_end) {
        const uint kv_bits = lds_wave_bits[0] | lds_wave_bits[1] | lds_wave_bits[2] | lds_wave_bits[3] |
                             lds_wave_bits[4] | lds_wave_bits[5] | lds_wave_bits[6] | lds_wave_bits[7];
        if (kv_bits == 0U) {
            kv_start = mf_attn_prefill_skip_empty(mask, kv_start + 16U, kv_end, q_base, n_q,
                                                  mask_st_t, mask_a16 && ((mask_pass & 1U) != 0U),
                                                  lid, wave, lane, lds_wave_bits);
            if (kv_start < kv_end) {
                float mval = -INFINITY;
                if (q_base + mq < n_q && kv_start + mk < kv_end) {
                    mval = ((mask_pass & 1U) != 0U)
                        ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(kv_start + mk)])
                        : 0.0f;
                }
                lds_mask[lid] = mval;
                const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
                if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
                if (kv_start + load_t < kv_end) {
                    const ulong row_off = (ulong)(kv_start + load_t) * (ulong)kv_st_k;
                    const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
                    const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
                    *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = mf_dequant_q8_0_8_to_f16(kd, kq);
                } else {
                    *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = (uint4)(0U);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            continue;
        }

        ushort vd_pref = 0U;
        uint2 vq_pref = (uint2)(0U);
        const bool active_kv = (((kv_bits >> load_t) & 1U) != 0U);
        if (active_kv) {
            const ulong row_off = (ulong)(kv_start + load_t) * (ulong)kv_st_k;
            vd_pref = *(__global const ushort *)(v_base + row_off + blk_off);
            vq_pref = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
        }

        if (active_head) {
            float8 s_part;
            const short16 k0 = *(__local const short16 *)(&lds_k[b_sub_col * fa_k_stride + d_base + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(s_part) : "v"(q_frag0), "v"(k0));
            const short16 k1 = *(__local const short16 *)(&lds_k[b_sub_col * fa_k_stride + d_base + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(s_part) : "v"(q_frag1), "v"(k1));
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                lds_s[h_slot][sub_w][(row_base + e) * 16U + b_sub_col] = s_part[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const short8 vv = active_kv ? as_short8(mf_dequant_q8_0_8_to_f16(vd_pref, vq_pref)) : (short8)(0);
        mf_store_vt_prefill_b32(lds_vt, load_d, load_t, vv);
        const uint next_kv_start = kv_start + 16U;
        ushort kd_pref = 0U;
        uint2 kq_pref = (uint2)(0U);
        if (next_kv_start + load_t < kv_end) {
            const ulong row_off = (ulong)(next_kv_start + load_t) * (ulong)kv_st_k;
            kd_pref = *(__global const ushort *)(k_base + row_off + blk_off);
            kq_pref = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
        }

        if (active_head) {
            const uint kc = lane & 15U;
            const uint half_w = lane >> 4;
            const float scale_l2 = scale * 1.4426950408889634f;
            #pragma unroll
            for (uint iter = 0U; iter < 2U; ++iter) {
                const uint qr = sub_w * 4U + iter * 2U + half_w;
                const uint idx = qr * 16U + kc;
                const float mv = lds_mask[idx];
                const float dot = lds_s[h_slot][0][idx] + lds_s[h_slot][1][idx] +
                                  lds_s[h_slot][2][idx] + lds_s[h_slot][3][idx];
                const float s = (mv != -INFINITY) ? fma(dot, scale_l2, mv * 1.4426950408889634f) : -INFINITY;
                const float m_tile = mf_half_wave_max_f32(s);
                const float m_old = (iter == 0U) ? m_reg0 : m_reg1;
                const float m_new = fmax(m_old, m_tile);
                const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_old - m_new);
                const float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(s - m_new);
                const float l_tile = mf_half_wave_sum_f32(p);
                lds_p[h_slot][idx] = as_short((_Float16)p);
                if (iter == 0U) {
                    m_reg0 = m_new;
                    if (kc == 0U) {
                        lds_alpha[h_slot][qr] = alpha;
                        l_reg0 = (m_new == -INFINITY) ? 0.0f : (l_reg0 * alpha + l_tile);
                    }
                } else {
                    m_reg1 = m_new;
                    if (kc == 0U) {
                        lds_alpha[h_slot][qr] = alpha;
                        l_reg1 = (m_new == -INFINITY) ? 0.0f : (l_reg1 * alpha + l_tile);
                    }
                }
            }
        }
        if (next_kv_start < kv_end) {
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) =
                (next_kv_start + load_t < kv_end) ? mf_dequant_q8_0_8_to_f16(kd_pref, kq_pref) : (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (next_kv_start < kv_end) {
            float mval = -INFINITY;
            if (q_base + mq < n_q && next_kv_start + mk < kv_end) {
                mval = ((mask_pass & 1U) != 0U)
                    ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(next_kv_start + mk)])
                    : 0.0f;
            }
            lds_mask[lid] = mval;
            const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
            if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
        }

        if (active_head) {
            {
                const float4 al0 = *(__local const float4 *)(&lds_alpha[h_slot][row_base + 0U]);
                o_acc0.lo *= al0;
                o_acc1.lo *= al0;
                const float4 al1 = *(__local const float4 *)(&lds_alpha[h_slot][row_base + 4U]);
                o_acc0.hi *= al1;
                o_acc1.hi *= al1;
            }
            const short16 p_frag = *(__local const short16 *)(&lds_p[h_slot][a_sub_row * 16U]);
            const short16 vf0 = (short16)(*(__local const mf_short16_a4 *)(&lds_vt[(d_base + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc0) : "v"(p_frag), "v"(vf0));
            const short16 vf1 = (short16)(*(__local const mf_short16_a4 *)(&lds_vt[(d_base + 16U + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc1) : "v"(p_frag), "v"(vf1));
        }
        kv_start = next_kv_start;
        if (kv_start < kv_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active_head && (lane & 15U) == 0U) {
        const uint half_w = lane >> 4;
        lds_l[h_slot][sub_w * 4U + half_w] = l_reg0;
        lds_l[h_slot][sub_w * 4U + 2U + half_w] = l_reg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (active_head) {
        const bool out_f16 = (mask_pass & 2U) != 0U;
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (q_base + qr < n_q) {
                const float lv = lds_l[h_slot][qr];
                const float inv = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                const ulong row_off = (ulong)(q_base + qr) * (ulong)out_st_t + (ulong)head * (ulong)out_st_h;
                if (out_f16) {
                    __global ushort *out_row = (__global ushort *)out + row_off;
                    out_row[d_base + b_sub_col] = as_ushort((_Float16)(o_acc0[e] * inv));
                    out_row[d_base + 16U + b_sub_col] = as_ushort((_Float16)(o_acc1[e] * inv));
                } else {
                    __global float *out_row = out + row_off;
                    out_row[d_base + b_sub_col] = o_acc0[e] * inv;
                    out_row[d_base + 16U + b_sub_col] = o_acc1[e] * inv;
                }
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_q8_0_split(
    __global float *split_out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint num_splits,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint group = n_head / n_head_kv;
    const uint q_chunks = (group + 7U) >> 3;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint kv_groups = n_head_kv * q_chunks;
    const uint token = wg / kv_groups;
    const uint rem = wg - token * kv_groups;
    const uint kv_head = rem / q_chunks;
    const uint chunk_idx = rem - kv_head * q_chunks;
    const uint head_in_group = chunk_idx * 8U + wave;
    const bool active_wave = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    mf_f16x2 qh0 = (mf_f16x2)(0.0f);
    mf_f16x2 qh1 = (mf_f16x2)(0.0f);
    if (active_wave) {
        __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
        const float4 qv = *(__global const float4 *)(q_row + lane * 4U);
        qh0 = (mf_f16x2)((_Float16)qv.x, (_Float16)qv.y);
        qh1 = (mf_f16x2)((_Float16)qv.z, (_Float16)qv.w);
    }

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    __local ushort lds_k[2][16U * 128U] __attribute__((aligned(16)));
    __local ushort lds_v[2][16U * 128U] __attribute__((aligned(16)));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = (float4)(0.0f);

    uint t_lo = 0U;
    uint t_hi = (n_kv + 15U) >> 4;
    if (mask_ranges != 0) {
        const uint2 tr = mask_ranges[token];
        t_lo = tr.x;
        t_hi = tr.y;
    }
    const uint active_tiles = (t_hi > t_lo) ? (t_hi - t_lo) : 0U;
    const uint tile_begin = t_lo + (active_tiles * split) / num_splits;
    const uint tile_end = t_lo + (active_tiles * (split + 1U)) / num_splits;
    const uint load_t = lid >> 4;
    const uint blk_idx = (lid >> 2) & 3U;
    const uint sub = lid & 3U;
    const uint load_d = (lid & 15U) * 8U;
    const ulong blk_off = (ulong)(blk_idx * 34U);
    const ulong q_off = blk_off + (ulong)(2U + sub * 8U);
    uint buf = 0U;

    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_tile = mf_next_active_tile16(mask_row, tile_begin, tile_end, n_kv, mask_pass, lane, &cur_mv, &cur_bits);

    if (cur_tile < tile_end) {
        if ((cur_bits >> load_t) & 1U) {
            const uint kv = (cur_tile << 4) + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
            const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            const ushort vd = *(__global const ushort *)(v_base + row_off + blk_off);
            const uint2 vq = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
            *(__local uint4 *)(&lds_k[0][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(kd, kq);
            *(__local uint4 *)(&lds_v[0][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(vd, vq);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    while (cur_tile < tile_end) {
        float next_mv = -INFINITY;
        uint next_bits = 0U;
        uint next_tile = mf_next_active_tile16(mask_row, cur_tile + 1U, tile_end, n_kv, mask_pass, lane, &next_mv, &next_bits);
        ushort kd_pref = 0U, vd_pref = 0U;
        uint2 kq_pref = (uint2)(0U), vq_pref = (uint2)(0U);
        const bool load_next = (next_tile < tile_end) && (((next_bits >> load_t) & 1U) != 0U);
        if (load_next) {
            const uint kv = (next_tile << 4) + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            kd_pref = *(__global const ushort *)(k_base + row_off + blk_off);
            kq_pref = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            vd_pref = *(__global const ushort *)(v_base + row_off + blk_off);
            vq_pref = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
        }

        if (active_wave) {
            const __local ushort *cur_k = lds_k[buf];
            const __local ushort *cur_v = lds_v[buf];
            float my_score = -INFINITY;
            if (cur_bits == 0xFFFFU) {
                #pragma unroll
                for (uint t = 0U; t < 16U; t += 2U) {
                    const uint2 kp0 = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    const uint2 kp1 = *(__local const uint2 *)(&cur_k[(t + 1U) * 128U + lane * 4U]);
                    float d0 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp0.x), 0.0f, false);
                    float d1 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp1.x), 0.0f, false);
                    d0 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp0.y), d0, false);
                    d1 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp1.y), d1, false);
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0xB1, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0xB1, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x4E, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x4E, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x141, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x141, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x140, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x140, 0xF, 0xF, true));
                    d0 += mf_swap_half16_f32(d0);
                    d1 += mf_swap_half16_f32(d1);
                    if (lane == t) my_score = d0 * scale + cur_mv;
                    if (lane == t + 1U) my_score = d1 * scale + cur_mv;
                }
            } else {
                uint bits = cur_bits;
                while (bits != 0U) {
                    const uint t = (uint)ctz(bits);
                    bits &= bits - 1U;
                    const uint2 kp = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    float dot = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp.x), 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp.y), dot, false);
                    dot = mf_wave_sum_f32(dot);
                    if (lane == t) my_score = dot * scale + cur_mv;
                }
            }

            const float m_tile = mf_broadcast_lo16_f32(mf_half_wave_max_f32(my_score), lane);
            const float m_new = fmax(m_val, m_tile);
            if (m_new != -INFINITY) {
                const float alpha = (m_val == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((m_val - m_new) * 1.4426950408889634f);
                acc *= alpha;
                l_val *= alpha;
                const float my_p = (lane < 16U && ((cur_bits >> lane) & 1U)) ? __builtin_amdgcn_exp2f((my_score - m_new) * 1.4426950408889634f) : 0.0f;
                const float l_tile = mf_broadcast_lo16_f32(mf_half_wave_sum_f32(my_p), lane);
                l_val += l_tile;

                if (cur_bits == 0xFFFFU) {
                    #pragma unroll
                    for (uint t = 0U; t < 16U; t += 2U) {
                        const float p0 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const float p1 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t + 1U));
                        const ushort4 v0 = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        const ushort4 v1 = *(__local const ushort4 *)(&cur_v[(t + 1U) * 128U + lane * 4U]);
                        acc.x = fma(p0, (float)as_half(v0.x), acc.x);
                        acc.y = fma(p0, (float)as_half(v0.y), acc.y);
                        acc.z = fma(p0, (float)as_half(v0.z), acc.z);
                        acc.w = fma(p0, (float)as_half(v0.w), acc.w);
                        acc.x = fma(p1, (float)as_half(v1.x), acc.x);
                        acc.y = fma(p1, (float)as_half(v1.y), acc.y);
                        acc.z = fma(p1, (float)as_half(v1.z), acc.z);
                        acc.w = fma(p1, (float)as_half(v1.w), acc.w);
                    }
                } else {
                    uint bits = cur_bits;
                    while (bits != 0U) {
                        const uint t = (uint)ctz(bits);
                        bits &= bits - 1U;
                        const float p = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const ushort4 vh = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        acc.x = fma(p, (float)as_half(vh.x), acc.x);
                        acc.y = fma(p, (float)as_half(vh.y), acc.y);
                        acc.z = fma(p, (float)as_half(vh.z), acc.z);
                        acc.w = fma(p, (float)as_half(vh.w), acc.w);
                    }
                }
                m_val = m_new;
            }
        }

        buf ^= 1U;
        if (next_tile < tile_end) {
            if (load_next) {
                *(__local uint4 *)(&lds_k[buf][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(kd_pref, kq_pref);
                *(__local uint4 *)(&lds_v[buf][load_t * 128U + load_d]) = mf_dequant_q8_0_8_to_f16(vd_pref, vq_pref);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        cur_tile = next_tile;
        cur_mv = next_mv;
        cur_bits = next_bits;
    }

    if (active_wave) {
        const ulong base_slot = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits + (ulong)split;
        __global float *dst = split_out + base_slot * (ulong)MFA_SPLIT_STRIDE;
        *(__global float4 *)(dst + lane * 4U) = acc;
        if (lane == 0U) {
            dst[128U] = m_val;
            dst[129U] = l_val;
        }
    }
}

// Q4_0 KV-cache GQA-128 FlashAttention (3.56x lower KV DRAM traffic, on-the-fly dequant into FP16 LDS).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_q4_0(
    __global float *out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint group = n_head / n_head_kv;
    const uint q_chunks = (group + 7U) >> 3;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint kv_groups = n_head_kv * q_chunks;
    const uint token = wg / kv_groups;
    const uint rem = wg - token * kv_groups;
    const uint kv_head = rem / q_chunks;
    const uint chunk_idx = rem - kv_head * q_chunks;
    const uint head_in_group = chunk_idx * 8U + wave;
    const bool active_wave = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    mf_f16x2 qh0 = (mf_f16x2)(0.0f);
    mf_f16x2 qh1 = (mf_f16x2)(0.0f);
    if (active_wave) {
        __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
        const float4 qv = *(__global const float4 *)(q_row + lane * 4U);
        qh0 = (mf_f16x2)((_Float16)qv.x, (_Float16)qv.y);
        qh1 = (mf_f16x2)((_Float16)qv.z, (_Float16)qv.w);
    }

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    __local ushort lds_k[2][16U * 128U] __attribute__((aligned(16)));
    __local ushort lds_v[2][16U * 128U] __attribute__((aligned(16)));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = (float4)(0.0f);

    const uint load_t = lid >> 4;
    const uint blk_idx = (lid >> 2) & 3U;
    const uint sub = lid & 3U;
    const uint is_hi = sub >> 1;
    const uint load_d = (lid & 15U) * 8U;
    const ulong blk_off = (ulong)(blk_idx * 18U);
    const ulong q_off = blk_off + (ulong)(2U + (sub & 1U) * 8U);
    uint buf = 0U;

    const bool mask_a16 = ((((ulong)mask_row) & 15ULL) == 0ULL);
    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_kv = mf_attn_find_active_tile16(mask_row, 0U, n_kv, mask_pass, mask_a16, lane, &cur_mv, &cur_bits);

    if (cur_kv < n_kv) {
        if ((cur_bits >> load_t) & 1U) {
            const uint kv = cur_kv + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
            const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            const ushort vd = *(__global const ushort *)(v_base + row_off + blk_off);
            const uint2 vq = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
            *(__local uint4 *)(&lds_k[0][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(kd, kq, is_hi);
            *(__local uint4 *)(&lds_v[0][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(vd, vq, is_hi);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    while (cur_kv < n_kv) {
        float next_mv = -INFINITY;
        uint next_bits = 0U;
        const uint next_kv = mf_attn_find_active_tile16(mask_row, cur_kv + 16U, n_kv, mask_pass, mask_a16, lane, &next_mv, &next_bits);
        ushort kd_pref = 0U, vd_pref = 0U;
        uint2 kq_pref = (uint2)(0U), vq_pref = (uint2)(0U);
        const bool load_next = (next_kv < n_kv) && (((next_bits >> load_t) & 1U) != 0U);
        if (load_next) {
            const uint kv = next_kv + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            kd_pref = *(__global const ushort *)(k_base + row_off + blk_off);
            kq_pref = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            vd_pref = *(__global const ushort *)(v_base + row_off + blk_off);
            vq_pref = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
        }

        if (active_wave) {
            const __local ushort *cur_k = lds_k[buf];
            const __local ushort *cur_v = lds_v[buf];
            float my_score = -INFINITY;
            if (cur_bits == 0xFFFFU) {
                #pragma unroll
                for (uint t = 0U; t < 16U; t += 2U) {
                    const uint2 kp0 = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    const uint2 kp1 = *(__local const uint2 *)(&cur_k[(t + 1U) * 128U + lane * 4U]);
                    float d0 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp0.x), 0.0f, false);
                    float d1 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp1.x), 0.0f, false);
                    d0 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp0.y), d0, false);
                    d1 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp1.y), d1, false);
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0xB1, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0xB1, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x4E, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x4E, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x141, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x141, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x140, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x140, 0xF, 0xF, true));
                    d0 += mf_swap_half16_f32(d0);
                    d1 += mf_swap_half16_f32(d1);
                    if (lane == t) my_score = d0 * scale + cur_mv;
                    if (lane == t + 1U) my_score = d1 * scale + cur_mv;
                }
            } else {
                uint bits = cur_bits;
                while (bits != 0U) {
                    const uint t = (uint)ctz(bits);
                    bits &= bits - 1U;
                    const uint2 kp = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    float dot = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp.x), 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp.y), dot, false);
                    dot = mf_wave_sum_f32(dot);
                    if (lane == t) my_score = dot * scale + cur_mv;
                }
            }

            const float m_tile = mf_broadcast_lo16_f32(mf_half_wave_max_f32(my_score), lane);
            const float m_new = fmax(m_val, m_tile);
            if (m_new != -INFINITY) {
                const float alpha = (m_val == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((m_val - m_new) * 1.4426950408889634f);
                acc *= alpha;
                l_val *= alpha;
                const float my_p = (lane < 16U && ((cur_bits >> lane) & 1U)) ? __builtin_amdgcn_exp2f((my_score - m_new) * 1.4426950408889634f) : 0.0f;
                const float l_tile = mf_broadcast_lo16_f32(mf_half_wave_sum_f32(my_p), lane);
                l_val += l_tile;

                if (cur_bits == 0xFFFFU) {
                    #pragma unroll
                    for (uint t = 0U; t < 16U; t += 2U) {
                        const float p0 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const float p1 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t + 1U));
                        const ushort4 v0 = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        const ushort4 v1 = *(__local const ushort4 *)(&cur_v[(t + 1U) * 128U + lane * 4U]);
                        acc.x = fma(p0, (float)as_half(v0.x), acc.x);
                        acc.y = fma(p0, (float)as_half(v0.y), acc.y);
                        acc.z = fma(p0, (float)as_half(v0.z), acc.z);
                        acc.w = fma(p0, (float)as_half(v0.w), acc.w);
                        acc.x = fma(p1, (float)as_half(v1.x), acc.x);
                        acc.y = fma(p1, (float)as_half(v1.y), acc.y);
                        acc.z = fma(p1, (float)as_half(v1.z), acc.z);
                        acc.w = fma(p1, (float)as_half(v1.w), acc.w);
                    }
                } else {
                    uint bits = cur_bits;
                    while (bits != 0U) {
                        const uint t = (uint)ctz(bits);
                        bits &= bits - 1U;
                        const float p = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const ushort4 vh = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        acc.x = fma(p, (float)as_half(vh.x), acc.x);
                        acc.y = fma(p, (float)as_half(vh.y), acc.y);
                        acc.z = fma(p, (float)as_half(vh.z), acc.z);
                        acc.w = fma(p, (float)as_half(vh.w), acc.w);
                    }
                }
                m_val = m_new;
            }
        }

        buf ^= 1U;
        if (next_kv < n_kv) {
            if (load_next) {
                *(__local uint4 *)(&lds_k[buf][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(kd_pref, kq_pref, is_hi);
                *(__local uint4 *)(&lds_v[buf][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(vd_pref, vq_pref, is_hi);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        cur_kv = next_kv;
        cur_mv = next_mv;
        cur_bits = next_bits;
    }

    if (active_wave) {
        const float inv = (l_val == 0.0f) ? 0.0f : (1.0f / l_val);
        const float4 r = acc * inv;
        const ulong out_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h + (ulong)(lane * 4U);
        if ((mask_pass & 2U) != 0U) {
            *(__global ushort4 *)((__global ushort *)out + out_off) = (ushort4)(
                as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
                as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
        } else {
            *(__global float4 *)(out + out_off) = r;
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_q4_0_wmma(
    __global float *out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint h_slot = wave >> 2;
    const uint sub_w = wave & 3U;
    const uint d_base = sub_w << 5;

    const uint group = n_head / n_head_kv;
    const uint h_pairs = (group + 1U) >> 1;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint kv_pairs = n_head_kv * h_pairs;
    const uint q_block = wg / kv_pairs;
    const uint rem = wg - q_block * kv_pairs;
    const uint kv_head = rem / h_pairs;
    const uint pair_idx = rem - kv_head * h_pairs;
    const uint q_base = q_block << 4;
    if (q_base >= n_q) return;

    const uint head_in_group = pair_idx * 2U + h_slot;
    const bool active_head = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint row_base = (lane < 16U) ? 0U : 8U;

    short16 q_frag0 = (short16)(0);
    short16 q_frag1 = (short16)(0);
    const uint q_tok = q_base + a_sub_row;
    if (active_head && q_tok < n_q) {
        __global const float *qp = q + (ulong)q_tok * (ulong)q_st_t + (ulong)head * (ulong)q_st_h + (ulong)d_base;
        short q_tmp[32];
        #pragma unroll
        for (uint p = 0U; p < 8U; ++p) {
            const float4 qv = *(__global const float4 *)(qp + p * 4U);
            q_tmp[p * 4U + 0U] = as_short((_Float16)qv.x);
            q_tmp[p * 4U + 1U] = as_short((_Float16)qv.y);
            q_tmp[p * 4U + 2U] = as_short((_Float16)qv.z);
            q_tmp[p * 4U + 3U] = as_short((_Float16)qv.w);
        }
        q_frag0 = (short16)(q_tmp[0], q_tmp[1], q_tmp[2], q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6], q_tmp[7],
                            q_tmp[8], q_tmp[9], q_tmp[10], q_tmp[11], q_tmp[12], q_tmp[13], q_tmp[14], q_tmp[15]);
        q_frag1 = (short16)(q_tmp[16], q_tmp[17], q_tmp[18], q_tmp[19], q_tmp[20], q_tmp[21], q_tmp[22], q_tmp[23],
                            q_tmp[24], q_tmp[25], q_tmp[26], q_tmp[27], q_tmp[28], q_tmp[29], q_tmp[30], q_tmp[31]);
    }

    typedef short mf_short16_a4 __attribute__((ext_vector_type(16), aligned(4)));
    const uint fa_k_stride = 136U;
    const uint fa_vt_stride = 18U;
    __local short lds_k[16U * 136U] __attribute__((aligned(16)));
    __local short lds_vt[128U * 18U] __attribute__((aligned(16)));
    __local float lds_s[2U][4U][256U] __attribute__((aligned(16)));
    __local float lds_mask[256U] __attribute__((aligned(16)));
    __local short lds_p[2U][256U] __attribute__((aligned(16)));
    __local float lds_l[2U][16U];
    __local float lds_alpha[2U][16U] __attribute__((aligned(16)));
    __local uint lds_wave_bits[16U];

    float m_reg0 = -INFINITY, m_reg1 = -INFINITY;
    float l_reg0 = 0.0f, l_reg1 = 0.0f;

    float8 o_acc0 = (float8)(0.0f);
    float8 o_acc1 = (float8)(0.0f);

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;

    const uint mq = lid >> 4;
    const uint mk = lid & 15U;
    const uint load_t = lid >> 4;
    const uint blk_idx = (lid >> 2) & 3U;
    const uint sub = lid & 3U;
    const uint is_hi = sub >> 1;
    const uint load_d = (lid & 15U) * 8U;
    const uint blk_off = blk_idx * 18U;
    const uint q_delta = 2U;
    const uint q_off = blk_off + 2U + (sub & 1U) * 8U;

    const bool mask_a16 = ((((ulong)mask) & 15ULL) == 0ULL) && ((mask_st_t & 7U) == 0U);
    const uint2 kv_rng = mf_attn_prefill_qblock_range(mask_ranges, q_base, n_q, n_kv, lane);
    const uint kv_end = kv_rng.y;
    uint kv_start = kv_rng.x;
    if (kv_start < kv_end) {
        float mval = -INFINITY;
        if (q_base + mq < n_q && kv_start + mk < kv_end) {
            mval = ((mask_pass & 1U) != 0U)
                ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(kv_start + mk)])
                : 0.0f;
        }
        lds_mask[lid] = mval;
        const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
        if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
        if (kv_start + load_t < kv_end) {
            const ulong row_off = (ulong)(kv_start + load_t) * (ulong)kv_st_k;
            const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
            const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = mf_dequant_q4_0_8_to_f16(kd, kq, is_hi);
        } else {
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    while (kv_start < kv_end) {
        const uint kv_bits = lds_wave_bits[0] | lds_wave_bits[1] | lds_wave_bits[2] | lds_wave_bits[3] |
                             lds_wave_bits[4] | lds_wave_bits[5] | lds_wave_bits[6] | lds_wave_bits[7];
        if (kv_bits == 0U) {
            kv_start = mf_attn_prefill_skip_empty(mask, kv_start + 16U, kv_end, q_base, n_q,
                                                  mask_st_t, mask_a16 && ((mask_pass & 1U) != 0U),
                                                  lid, wave, lane, lds_wave_bits);
            if (kv_start < kv_end) {
                float mval = -INFINITY;
                if (q_base + mq < n_q && kv_start + mk < kv_end) {
                    mval = ((mask_pass & 1U) != 0U)
                        ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(kv_start + mk)])
                        : 0.0f;
                }
                lds_mask[lid] = mval;
                const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
                if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
                if (kv_start + load_t < kv_end) {
                    const ulong row_off = (ulong)(kv_start + load_t) * (ulong)kv_st_k;
                    const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
                    const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
                    *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = mf_dequant_q4_0_8_to_f16(kd, kq, is_hi);
                } else {
                    *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) = (uint4)(0U);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            continue;
        }

        ushort vd_pref = 0U;
        uint2 vq_pref = (uint2)(0U);
        const bool active_kv = (((kv_bits >> load_t) & 1U) != 0U);
        if (active_kv) {
            const ulong row_off = (ulong)(kv_start + load_t) * (ulong)kv_st_k;
            vd_pref = *(__global const ushort *)(v_base + row_off + blk_off);
            vq_pref = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
        }

        if (active_head) {
            float8 s_part;
            const short16 k0 = *(__local const short16 *)(&lds_k[b_sub_col * fa_k_stride + d_base + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(s_part) : "v"(q_frag0), "v"(k0));
            const short16 k1 = *(__local const short16 *)(&lds_k[b_sub_col * fa_k_stride + d_base + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(s_part) : "v"(q_frag1), "v"(k1));
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                lds_s[h_slot][sub_w][(row_base + e) * 16U + b_sub_col] = s_part[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const short8 vv = active_kv ? as_short8(mf_dequant_q4_0_8_to_f16(vd_pref, vq_pref, is_hi)) : (short8)(0);
        mf_store_vt_prefill_b32(lds_vt, load_d, load_t, vv);
        const uint next_kv_start = kv_start + 16U;
        ushort kd_pref = 0U;
        uint2 kq_pref = (uint2)(0U);
        if (next_kv_start + load_t < kv_end) {
            const ulong row_off = (ulong)(next_kv_start + load_t) * (ulong)kv_st_k;
            kd_pref = *(__global const ushort *)(k_base + row_off + blk_off);
            kq_pref = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
        }

        if (active_head) {
            const uint kc = lane & 15U;
            const uint half_w = lane >> 4;
            const float scale_l2 = scale * 1.4426950408889634f;
            #pragma unroll
            for (uint iter = 0U; iter < 2U; ++iter) {
                const uint qr = sub_w * 4U + iter * 2U + half_w;
                const uint idx = qr * 16U + kc;
                const float mv = lds_mask[idx];
                const float dot = lds_s[h_slot][0][idx] + lds_s[h_slot][1][idx] +
                                  lds_s[h_slot][2][idx] + lds_s[h_slot][3][idx];
                const float s = (mv != -INFINITY) ? fma(dot, scale_l2, mv * 1.4426950408889634f) : -INFINITY;
                const float m_tile = mf_half_wave_max_f32(s);
                const float m_old = (iter == 0U) ? m_reg0 : m_reg1;
                const float m_new = fmax(m_old, m_tile);
                const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_old - m_new);
                const float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(s - m_new);
                const float l_tile = mf_half_wave_sum_f32(p);
                lds_p[h_slot][idx] = as_short((_Float16)p);
                if (iter == 0U) {
                    m_reg0 = m_new;
                    if (kc == 0U) {
                        lds_alpha[h_slot][qr] = alpha;
                        l_reg0 = (m_new == -INFINITY) ? 0.0f : (l_reg0 * alpha + l_tile);
                    }
                } else {
                    m_reg1 = m_new;
                    if (kc == 0U) {
                        lds_alpha[h_slot][qr] = alpha;
                        l_reg1 = (m_new == -INFINITY) ? 0.0f : (l_reg1 * alpha + l_tile);
                    }
                }
            }
        }
        if (next_kv_start < kv_end) {
            *(__local uint4 *)(&lds_k[load_t * fa_k_stride + load_d]) =
                (next_kv_start + load_t < kv_end) ? mf_dequant_q4_0_8_to_f16(kd_pref, kq_pref, is_hi) : (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (next_kv_start < kv_end) {
            float mval = -INFINITY;
            if (q_base + mq < n_q && next_kv_start + mk < kv_end) {
                mval = ((mask_pass & 1U) != 0U)
                    ? (float)as_half((ushort)mask[(ulong)(q_base + mq) * (ulong)mask_st_t + (ulong)(next_kv_start + mk)])
                    : 0.0f;
            }
            lds_mask[lid] = mval;
            const uint wballot = __builtin_amdgcn_ballot_w32(mval != -INFINITY);
            if (lane == 0U) lds_wave_bits[wave] = (wballot & 0xFFFFU) | (wballot >> 16);
        }

        if (active_head) {
            {
                const float4 al0 = *(__local const float4 *)(&lds_alpha[h_slot][row_base + 0U]);
                o_acc0.lo *= al0;
                o_acc1.lo *= al0;
                const float4 al1 = *(__local const float4 *)(&lds_alpha[h_slot][row_base + 4U]);
                o_acc0.hi *= al1;
                o_acc1.hi *= al1;
            }
            const short16 p_frag = *(__local const short16 *)(&lds_p[h_slot][a_sub_row * 16U]);
            const short16 vf0 = (short16)(*(__local const mf_short16_a4 *)(&lds_vt[(d_base + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc0) : "v"(p_frag), "v"(vf0));
            const short16 vf1 = (short16)(*(__local const mf_short16_a4 *)(&lds_vt[(d_base + 16U + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc1) : "v"(p_frag), "v"(vf1));
        }
        kv_start = next_kv_start;
        if (kv_start < kv_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active_head && (lane & 15U) == 0U) {
        const uint half_w = lane >> 4;
        lds_l[h_slot][sub_w * 4U + half_w] = l_reg0;
        lds_l[h_slot][sub_w * 4U + 2U + half_w] = l_reg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (active_head) {
        const bool out_f16 = (mask_pass & 2U) != 0U;
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (q_base + qr < n_q) {
                const float lv = lds_l[h_slot][qr];
                const float inv = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                const ulong row_off = (ulong)(q_base + qr) * (ulong)out_st_t + (ulong)head * (ulong)out_st_h;
                if (out_f16) {
                    __global ushort *out_row = (__global ushort *)out + row_off;
                    out_row[d_base + b_sub_col] = as_ushort((_Float16)(o_acc0[e] * inv));
                    out_row[d_base + 16U + b_sub_col] = as_ushort((_Float16)(o_acc1[e] * inv));
                } else {
                    __global float *out_row = out + row_off;
                    out_row[d_base + b_sub_col] = o_acc0[e] * inv;
                    out_row[d_base + 16U + b_sub_col] = o_acc1[e] * inv;
                }
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void flash_attn_f32_gqa128_q4_0_split(
    __global float *split_out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint num_splits,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint group = n_head / n_head_kv;
    const uint q_chunks = (group + 7U) >> 3;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint kv_groups = n_head_kv * q_chunks;
    const uint token = wg / kv_groups;
    const uint rem = wg - token * kv_groups;
    const uint kv_head = rem / q_chunks;
    const uint chunk_idx = rem - kv_head * q_chunks;
    const uint head_in_group = chunk_idx * 8U + wave;
    const bool active_wave = (head_in_group < group);
    const uint head = kv_head * group + head_in_group;

    mf_f16x2 qh0 = (mf_f16x2)(0.0f);
    mf_f16x2 qh1 = (mf_f16x2)(0.0f);
    if (active_wave) {
        __global const float *q_row = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h;
        const float4 qv = *(__global const float4 *)(q_row + lane * 4U);
        qh0 = (mf_f16x2)((_Float16)qv.x, (_Float16)qv.y);
        qh1 = (mf_f16x2)((_Float16)qv.z, (_Float16)qv.w);
    }

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    __local ushort lds_k[2][16U * 128U] __attribute__((aligned(16)));
    __local ushort lds_v[2][16U * 128U] __attribute__((aligned(16)));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = (float4)(0.0f);

    uint t_lo = 0U;
    uint t_hi = (n_kv + 15U) >> 4;
    if (mask_ranges != 0) {
        const uint2 tr = mask_ranges[token];
        t_lo = tr.x;
        t_hi = tr.y;
    }
    const uint active_tiles = (t_hi > t_lo) ? (t_hi - t_lo) : 0U;
    const uint tile_begin = t_lo + (active_tiles * split) / num_splits;
    const uint tile_end = t_lo + (active_tiles * (split + 1U)) / num_splits;
    const uint load_t = lid >> 4;
    const uint blk_idx = (lid >> 2) & 3U;
    const uint sub = lid & 3U;
    const uint is_hi = sub >> 1;
    const uint load_d = (lid & 15U) * 8U;
    const ulong blk_off = (ulong)(blk_idx * 18U);
    const ulong q_off = blk_off + (ulong)(2U + (sub & 1U) * 8U);
    uint buf = 0U;

    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_tile = mf_next_active_tile16(mask_row, tile_begin, tile_end, n_kv, mask_pass, lane, &cur_mv, &cur_bits);

    if (cur_tile < tile_end) {
        if ((cur_bits >> load_t) & 1U) {
            const uint kv = (cur_tile << 4) + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            const ushort kd = *(__global const ushort *)(k_base + row_off + blk_off);
            const uint2 kq = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            const ushort vd = *(__global const ushort *)(v_base + row_off + blk_off);
            const uint2 vq = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
            *(__local uint4 *)(&lds_k[0][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(kd, kq, is_hi);
            *(__local uint4 *)(&lds_v[0][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(vd, vq, is_hi);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    while (cur_tile < tile_end) {
        float next_mv = -INFINITY;
        uint next_bits = 0U;
        uint next_tile = mf_next_active_tile16(mask_row, cur_tile + 1U, tile_end, n_kv, mask_pass, lane, &next_mv, &next_bits);
        ushort kd_pref = 0U, vd_pref = 0U;
        uint2 kq_pref = (uint2)(0U), vq_pref = (uint2)(0U);
        const bool load_next = (next_tile < tile_end) && (((next_bits >> load_t) & 1U) != 0U);
        if (load_next) {
            const uint kv = (next_tile << 4) + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            kd_pref = *(__global const ushort *)(k_base + row_off + blk_off);
            kq_pref = *(__global const mf_u32x2_a2 *)(k_base + row_off + q_off);
            vd_pref = *(__global const ushort *)(v_base + row_off + blk_off);
            vq_pref = *(__global const mf_u32x2_a2 *)(v_base + row_off + q_off);
        }

        if (active_wave) {
            const __local ushort *cur_k = lds_k[buf];
            const __local ushort *cur_v = lds_v[buf];
            float my_score = -INFINITY;
            if (cur_bits == 0xFFFFU) {
                #pragma unroll
                for (uint t = 0U; t < 16U; t += 2U) {
                    const uint2 kp0 = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    const uint2 kp1 = *(__local const uint2 *)(&cur_k[(t + 1U) * 128U + lane * 4U]);
                    float d0 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp0.x), 0.0f, false);
                    float d1 = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp1.x), 0.0f, false);
                    d0 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp0.y), d0, false);
                    d1 = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp1.y), d1, false);
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0xB1, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0xB1, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x4E, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x4E, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x141, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x141, 0xF, 0xF, true));
                    d0 += as_float(__builtin_amdgcn_mov_dpp(as_int(d0), 0x140, 0xF, 0xF, true));
                    d1 += as_float(__builtin_amdgcn_mov_dpp(as_int(d1), 0x140, 0xF, 0xF, true));
                    d0 += mf_swap_half16_f32(d0);
                    d1 += mf_swap_half16_f32(d1);
                    if (lane == t) my_score = d0 * scale + cur_mv;
                    if (lane == t + 1U) my_score = d1 * scale + cur_mv;
                }
            } else {
                uint bits = cur_bits;
                while (bits != 0U) {
                    const uint t = (uint)ctz(bits);
                    bits &= bits - 1U;
                    const uint2 kp = *(__local const uint2 *)(&cur_k[t * 128U + lane * 4U]);
                    float dot = __builtin_amdgcn_fdot2(qh0, mf_u32_to_f16x2(kp.x), 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qh1, mf_u32_to_f16x2(kp.y), dot, false);
                    dot = mf_wave_sum_f32(dot);
                    if (lane == t) my_score = dot * scale + cur_mv;
                }
            }

            const float m_tile = mf_broadcast_lo16_f32(mf_half_wave_max_f32(my_score), lane);
            const float m_new = fmax(m_val, m_tile);
            if (m_new != -INFINITY) {
                const float alpha = (m_val == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((m_val - m_new) * 1.4426950408889634f);
                acc *= alpha;
                l_val *= alpha;
                const float my_p = (lane < 16U && ((cur_bits >> lane) & 1U)) ? __builtin_amdgcn_exp2f((my_score - m_new) * 1.4426950408889634f) : 0.0f;
                const float l_tile = mf_broadcast_lo16_f32(mf_half_wave_sum_f32(my_p), lane);
                l_val += l_tile;

                if (cur_bits == 0xFFFFU) {
                    #pragma unroll
                    for (uint t = 0U; t < 16U; t += 2U) {
                        const float p0 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const float p1 = as_float(__builtin_amdgcn_readlane(as_int(my_p), t + 1U));
                        const ushort4 v0 = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        const ushort4 v1 = *(__local const ushort4 *)(&cur_v[(t + 1U) * 128U + lane * 4U]);
                        acc.x = fma(p0, (float)as_half(v0.x), acc.x);
                        acc.y = fma(p0, (float)as_half(v0.y), acc.y);
                        acc.z = fma(p0, (float)as_half(v0.z), acc.z);
                        acc.w = fma(p0, (float)as_half(v0.w), acc.w);
                        acc.x = fma(p1, (float)as_half(v1.x), acc.x);
                        acc.y = fma(p1, (float)as_half(v1.y), acc.y);
                        acc.z = fma(p1, (float)as_half(v1.z), acc.z);
                        acc.w = fma(p1, (float)as_half(v1.w), acc.w);
                    }
                } else {
                    uint bits = cur_bits;
                    while (bits != 0U) {
                        const uint t = (uint)ctz(bits);
                        bits &= bits - 1U;
                        const float p = as_float(__builtin_amdgcn_readlane(as_int(my_p), t));
                        const ushort4 vh = *(__local const ushort4 *)(&cur_v[t * 128U + lane * 4U]);
                        acc.x = fma(p, (float)as_half(vh.x), acc.x);
                        acc.y = fma(p, (float)as_half(vh.y), acc.y);
                        acc.z = fma(p, (float)as_half(vh.z), acc.z);
                        acc.w = fma(p, (float)as_half(vh.w), acc.w);
                    }
                }
                m_val = m_new;
            }
        }

        buf ^= 1U;
        if (next_tile < tile_end) {
            if (load_next) {
                *(__local uint4 *)(&lds_k[buf][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(kd_pref, kq_pref, is_hi);
                *(__local uint4 *)(&lds_v[buf][load_t * 128U + load_d]) = mf_dequant_q4_0_8_to_f16(vd_pref, vq_pref, is_hi);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        cur_tile = next_tile;
        cur_mv = next_mv;
        cur_bits = next_bits;
    }

    if (active_wave) {
        const ulong base_slot = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits + (ulong)split;
        __global float *dst = split_out + base_slot * (ulong)MFA_SPLIT_STRIDE;
        *(__global float4 *)(dst + lane * 4U) = acc;
        if (lane == 0U) {
            dst[128U] = m_val;
            dst[129U] = l_val;
        }
    }
}

// 128-thread (4-wave) GQA WMMA Decode + Split-KV FlashAttention (Q8_0 KV, group=4..16, dv=128).
// Packs all Q-heads of a KV-head into one 16x16x16 WMMA tile and overlaps K DRAM prefetch with PV WMMA.
__kernel __attribute__((amdgpu_flat_work_group_size(128, 128)))
void flash_attn_f32_gqa128_q8_0_dec_wmma(
    __global float *out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint num_splits,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint d_base = wave << 5;

    const uint group = n_head / n_head_kv;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint token = wg / n_head_kv;
    const uint kv_head = wg - token * n_head_kv;
    if (token >= n_q) return;

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint row_base = (lane < 16U) ? 0U : 8U;

    short16 q_frag0 = (short16)(0);
    short16 q_frag1 = (short16)(0);
    if (a_sub_row < group) {
        const uint head = kv_head * group + a_sub_row;
        __global const float *qp = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h + (ulong)d_base;
        short q_tmp[32];
        #pragma unroll
        for (uint p = 0U; p < 8U; ++p) {
            const float4 qv = *(__global const float4 *)(qp + p * 4U);
            q_tmp[p * 4U + 0U] = as_short((_Float16)qv.x);
            q_tmp[p * 4U + 1U] = as_short((_Float16)qv.y);
            q_tmp[p * 4U + 2U] = as_short((_Float16)qv.z);
            q_tmp[p * 4U + 3U] = as_short((_Float16)qv.w);
        }
        q_frag0 = (short16)(q_tmp[0], q_tmp[1], q_tmp[2], q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6], q_tmp[7],
                            q_tmp[8], q_tmp[9], q_tmp[10], q_tmp[11], q_tmp[12], q_tmp[13], q_tmp[14], q_tmp[15]);
        q_frag1 = (short16)(q_tmp[16], q_tmp[17], q_tmp[18], q_tmp[19], q_tmp[20], q_tmp[21], q_tmp[22], q_tmp[23],
                            q_tmp[24], q_tmp[25], q_tmp[26], q_tmp[27], q_tmp[28], q_tmp[29], q_tmp[30], q_tmp[31]);
    }

    typedef short mf_short16_a4 __attribute__((ext_vector_type(16), aligned(4)));
    const uint fa_k_stride = 136U;
    const uint fa_vt_stride = 18U;
    __local short lds_kv[128U * 18U] __attribute__((aligned(16)));
    __local float lds_s[4U][256U] __attribute__((aligned(16)));
    __local short lds_p[256U] __attribute__((aligned(16)));
    __local float lds_mask[16U];
    __local float lds_m[16U];
    __local float lds_l[16U];
    __local float lds_alpha[16U] __attribute__((aligned(16)));

    float m_reg0 = -INFINITY, m_reg1 = -INFINITY;
    float l_reg0 = 0.0f, l_reg1 = 0.0f;

    float8 o_acc0 = (float8)(0.0f);
    float8 o_acc1 = (float8)(0.0f);

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    uint t_lo = 0U;
    uint t_hi = (n_kv + 15U) >> 4;
    if (mask_ranges != 0) {
        const uint2 tr = mask_ranges[token];
        t_lo = tr.x;
        t_hi = tr.y;
    }
    const uint active_tiles = (t_hi > t_lo) ? (t_hi - t_lo) : 0U;
    const uint tile_begin = t_lo + (active_tiles * split) / num_splits;
    const uint tile_end = t_lo + (active_tiles * (split + 1U)) / num_splits;
    const uint load_t = lid >> 3;
    const uint load_g = lid & 7U;
    const uint blk_idx = load_g >> 1;
    const uint half_blk = load_g & 1U;
    const uint load_d0 = blk_idx * 32U + half_blk * 16U;
    const uint load_d1 = load_d0 + 8U;
    const uint blk_off = blk_idx * 34U;
    const uint q_delta = 2U + half_blk * 16U;

    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_tile = mf_next_active_tile16(mask_row, tile_begin, tile_end, n_kv, mask_pass, lane, &cur_mv, &cur_bits);
    ushort kd_pref = 0U;
    uint2 kq0_pref = (uint2)(0U), kq1_pref = (uint2)(0U);
    if (cur_tile < tile_end && (((cur_bits >> load_t) & 1U) != 0U)) {
        const uint kv = (cur_tile << 4) + load_t;
        const __global uchar *kp = k_base + (ulong)kv * (ulong)kv_st_k + blk_off;
        kd_pref = *(__global const ushort *)kp;
        kq0_pref = *(__global const mf_u32x2_a2 *)(kp + q_delta);
        kq1_pref = *(__global const mf_u32x2_a2 *)(kp + q_delta + 8U);
    }

    while (cur_tile < tile_end) {
        if (wave == 0U && lane < 16U) lds_mask[lane] = cur_mv;
        ushort vd_pref = 0U;
        uint2 vq0_pref = (uint2)(0U), vq1_pref = (uint2)(0U);
        const bool active_kv = (((cur_bits >> load_t) & 1U) != 0U);
        if (active_kv) {
            const uint kv = (cur_tile << 4) + load_t;
            const __global uchar *vp = v_base + (ulong)kv * (ulong)kv_st_k + blk_off;
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d0]) = mf_dequant_q8_0_8_to_f16(kd_pref, kq0_pref);
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d1]) = mf_dequant_q8_0_8_to_f16(kd_pref, kq1_pref);
            vd_pref = *(__global const ushort *)vp;
            vq0_pref = *(__global const mf_u32x2_a2 *)(vp + q_delta);
            vq1_pref = *(__global const mf_u32x2_a2 *)(vp + q_delta + 8U);
        } else {
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d0]) = (uint4)(0U);
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d1]) = (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        {
            float8 s_part;
            const short16 kf0 = *(__local const short16 *)(&lds_kv[b_sub_col * fa_k_stride + d_base + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(s_part) : "v"(q_frag0), "v"(kf0));
            const short16 kf1 = *(__local const short16 *)(&lds_kv[b_sub_col * fa_k_stride + d_base + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(s_part) : "v"(q_frag1), "v"(kf1));
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                lds_s[wave][(row_base + e) * 16U + b_sub_col] = s_part[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const short8 vv0 = active_kv ? as_short8(mf_dequant_q8_0_8_to_f16(vd_pref, vq0_pref)) : (short8)(0);
        const short8 vv1 = active_kv ? as_short8(mf_dequant_q8_0_8_to_f16(vd_pref, vq1_pref)) : (short8)(0);
        mf_store_vt_dec_b32(lds_kv, load_d0, load_t, vv0);
        mf_store_vt_dec_b32(lds_kv, load_d1, load_t, vv1);

        {
            const uint kc = lane & 15U;
            const uint half_w = lane >> 4;
            const float scale_l2 = scale * 1.4426950408889634f;
            const float mv = lds_mask[kc];
            #pragma unroll
            for (uint iter = 0U; iter < 2U; ++iter) {
                const uint qr = wave * 4U + iter * 2U + half_w;
                const uint idx = qr * 16U + kc;
                if (qr < group) {
                    const float dot = lds_s[0][idx] + lds_s[1][idx] + lds_s[2][idx] + lds_s[3][idx];
                    const float s = (mv != -INFINITY) ? fma(dot, scale_l2, mv * 1.4426950408889634f) : -INFINITY;
                    const float m_tile = mf_half_wave_max_f32(s);
                    const float m_old = (iter == 0U) ? m_reg0 : m_reg1;
                    const float m_new = fmax(m_old, m_tile);
                    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_old - m_new);
                    const float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(s - m_new);
                    const float l_tile = mf_half_wave_sum_f32(p);
                    lds_p[idx] = as_short((_Float16)p);
                    if (iter == 0U) {
                        m_reg0 = m_new;
                        if (kc == 0U) {
                            lds_alpha[qr] = alpha;
                            l_reg0 = (m_new == -INFINITY) ? 0.0f : (l_reg0 * alpha + l_tile);
                        }
                    } else {
                        m_reg1 = m_new;
                        if (kc == 0U) {
                            lds_alpha[qr] = alpha;
                            l_reg1 = (m_new == -INFINITY) ? 0.0f : (l_reg1 * alpha + l_tile);
                        }
                    }
                } else {
                    lds_p[idx] = 0;
                    if (kc == 0U) lds_alpha[qr] = 0.0f;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Rescale o_acc before prefetching next tile so lds_alpha does not overlap k_pref VGPRs (<= 96 VGPR -> 8 WG/CU!).
        {
            const float4 al0 = *(__local const float4 *)(&lds_alpha[row_base + 0U]);
            o_acc0.lo *= al0;
            o_acc1.lo *= al0;
            const float4 al1 = *(__local const float4 *)(&lds_alpha[row_base + 4U]);
            o_acc0.hi *= al1;
            o_acc1.hi *= al1;
        }

        float next_mv = -INFINITY;
        uint next_bits = 0U;
        const uint next_tile = mf_next_active_tile16(mask_row, cur_tile + 1U, tile_end, n_kv, mask_pass, lane, &next_mv, &next_bits);
        if (next_tile < tile_end && (((next_bits >> load_t) & 1U) != 0U)) {
            const uint kv = (next_tile << 4) + load_t;
            const __global uchar *kp = k_base + (ulong)kv * (ulong)kv_st_k + blk_off;
            kd_pref = *(__global const ushort *)kp;
            kq0_pref = *(__global const mf_u32x2_a2 *)(kp + q_delta);
            kq1_pref = *(__global const mf_u32x2_a2 *)(kp + q_delta + 8U);
        }

        {
            const short16 p_frag = *(__local const short16 *)(&lds_p[a_sub_row * 16U]);
            const short16 vf0 = (short16)(*(__local const mf_short16_a4 *)(&lds_kv[(d_base + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc0) : "v"(p_frag), "v"(vf0));
            const short16 vf1 = (short16)(*(__local const mf_short16_a4 *)(&lds_kv[(d_base + 16U + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc1) : "v"(p_frag), "v"(vf1));
        }
        cur_tile = next_tile;
        cur_mv = next_mv;
        cur_bits = next_bits;
        if (cur_tile < tile_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if ((lane & 15U) == 0U) {
        const uint half_w = lane >> 4;
        lds_m[wave * 4U + half_w] = m_reg0;
        lds_l[wave * 4U + half_w] = l_reg0;
        lds_m[wave * 4U + 2U + half_w] = m_reg1;
        lds_l[wave * 4U + 2U + half_w] = l_reg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (num_splits > 1U) {
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (qr < group) {
                const uint head = kv_head * group + qr;
                const ulong base_slot = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits + (ulong)split;
                __global float *dst = out + base_slot * (ulong)MFA_SPLIT_STRIDE;
                dst[d_base + b_sub_col] = o_acc0[e];
                dst[d_base + 16U + b_sub_col] = o_acc1[e];
                if (wave == 0U && b_sub_col == 0U) {
                    const float ml = lds_m[qr];
                    dst[128U] = (ml == -INFINITY) ? -INFINITY : (ml * 0.6931471805599453f);
                    dst[129U] = lds_l[qr];
                }
            }
        }
    } else {
        const bool out_f16 = (mask_pass & 2U) != 0U;
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (qr < group) {
                const uint head = kv_head * group + qr;
                const float lv = lds_l[qr];
                const float inv = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                const ulong row_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h;
                if (out_f16) {
                    __global ushort *out_row = (__global ushort *)out + row_off;
                    out_row[d_base + b_sub_col] = as_ushort((_Float16)(o_acc0[e] * inv));
                    out_row[d_base + 16U + b_sub_col] = as_ushort((_Float16)(o_acc1[e] * inv));
                } else {
                    __global float *out_row = out + row_off;
                    out_row[d_base + b_sub_col] = o_acc0[e] * inv;
                    out_row[d_base + 16U + b_sub_col] = o_acc1[e] * inv;
                }
            }
        }
    }
}

// 128-thread (4-wave) GQA WMMA Decode + Split-KV FlashAttention (Q4_0 KV, group=4..16, dv=128).
// Overlaps next active tile K DRAM prefetch with Phase 3 PV WMMA while reusing V-prefetch VGPRs.
__kernel __attribute__((amdgpu_flat_work_group_size(128, 128)))
void flash_attn_f32_gqa128_q4_0_dec_wmma(
    __global float *out,
    __global const float *q,
    __global const uchar *k,
    __global const uchar *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint num_splits,
    uint mask_pass) {
    if (dv != 128U) return;
    typedef uint2 mf_u32x2_a2 __attribute__((aligned(2)));
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint d_base = wave << 5;

    const uint group = n_head / n_head_kv;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint token = wg / n_head_kv;
    const uint kv_head = wg - token * n_head_kv;
    if (token >= n_q) return;

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint row_base = (lane < 16U) ? 0U : 8U;

    short16 q_frag0 = (short16)(0);
    short16 q_frag1 = (short16)(0);
    if (a_sub_row < group) {
        const uint head = kv_head * group + a_sub_row;
        __global const float *qp = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h + (ulong)d_base;
        short q_tmp[32];
        #pragma unroll
        for (uint p = 0U; p < 8U; ++p) {
            const float4 qv = *(__global const float4 *)(qp + p * 4U);
            q_tmp[p * 4U + 0U] = as_short((_Float16)qv.x);
            q_tmp[p * 4U + 1U] = as_short((_Float16)qv.y);
            q_tmp[p * 4U + 2U] = as_short((_Float16)qv.z);
            q_tmp[p * 4U + 3U] = as_short((_Float16)qv.w);
        }
        q_frag0 = (short16)(q_tmp[0], q_tmp[1], q_tmp[2], q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6], q_tmp[7],
                            q_tmp[8], q_tmp[9], q_tmp[10], q_tmp[11], q_tmp[12], q_tmp[13], q_tmp[14], q_tmp[15]);
        q_frag1 = (short16)(q_tmp[16], q_tmp[17], q_tmp[18], q_tmp[19], q_tmp[20], q_tmp[21], q_tmp[22], q_tmp[23],
                            q_tmp[24], q_tmp[25], q_tmp[26], q_tmp[27], q_tmp[28], q_tmp[29], q_tmp[30], q_tmp[31]);
    }

    typedef short mf_short16_a4 __attribute__((ext_vector_type(16), aligned(4)));
    const uint fa_k_stride = 136U;
    const uint fa_vt_stride = 18U;
    __local short lds_kv[128U * 18U] __attribute__((aligned(16)));
    __local float lds_s[4U][256U] __attribute__((aligned(16)));
    __local short lds_p[256U] __attribute__((aligned(16)));
    __local float lds_mask[16U];
    __local float lds_m[16U];
    __local float lds_l[16U];
    __local float lds_alpha[16U] __attribute__((aligned(16)));

    float m_reg0 = -INFINITY, m_reg1 = -INFINITY;
    float l_reg0 = 0.0f, l_reg1 = 0.0f;

    float8 o_acc0 = (float8)(0.0f);
    float8 o_acc1 = (float8)(0.0f);

    __global const uchar *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const uchar *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    uint t_lo = 0U;
    uint t_hi = (n_kv + 15U) >> 4;
    if (mask_ranges != 0) {
        const uint2 tr = mask_ranges[token];
        t_lo = tr.x;
        t_hi = tr.y;
    }
    const uint active_tiles = (t_hi > t_lo) ? (t_hi - t_lo) : 0U;
    const uint tile_begin = t_lo + (active_tiles * split) / num_splits;
    const uint tile_end = t_lo + (active_tiles * (split + 1U)) / num_splits;
    const uint load_t = lid >> 3;
    const uint load_g = lid & 7U;
    const uint blk_idx = load_g >> 1;
    const uint is_hi = load_g & 1U;
    const uint load_d0 = blk_idx * 32U + is_hi * 16U;
    const uint load_d1 = load_d0 + 8U;
    const uint blk_off = blk_idx * 18U;
    const uint q_delta = 2U;

    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_tile = mf_next_active_tile16(mask_row, tile_begin, tile_end, n_kv, mask_pass, lane, &cur_mv, &cur_bits);
    ushort kd_pref = 0U;
    uint2 kq0_pref = (uint2)(0U), kq1_pref = (uint2)(0U);
    if (cur_tile < tile_end && (((cur_bits >> load_t) & 1U) != 0U)) {
        const uint kv = (cur_tile << 4) + load_t;
        const __global uchar *kp = k_base + (ulong)kv * (ulong)kv_st_k + blk_off;
        kd_pref = *(__global const ushort *)kp;
        kq0_pref = *(__global const mf_u32x2_a2 *)(kp + 2U);
        kq1_pref = *(__global const mf_u32x2_a2 *)(kp + 10U);
    }

    while (cur_tile < tile_end) {
        if (wave == 0U && lane < 16U) lds_mask[lane] = cur_mv;
        ushort vd_pref = 0U;
        uint2 vq0_pref = (uint2)(0U), vq1_pref = (uint2)(0U);
        const bool active_kv = (((cur_bits >> load_t) & 1U) != 0U);
        if (active_kv) {
            const uint kv = (cur_tile << 4) + load_t;
            const __global uchar *vp = v_base + (ulong)kv * (ulong)kv_st_k + blk_off;
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d0]) = mf_dequant_q4_0_8_to_f16(kd_pref, kq0_pref, is_hi);
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d1]) = mf_dequant_q4_0_8_to_f16(kd_pref, kq1_pref, is_hi);
            vd_pref = *(__global const ushort *)vp;
            vq0_pref = *(__global const mf_u32x2_a2 *)(vp + 2U);
            vq1_pref = *(__global const mf_u32x2_a2 *)(vp + 10U);
        } else {
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d0]) = (uint4)(0U);
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d1]) = (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        {
            float8 s_part;
            const short16 kf0 = *(__local const short16 *)(&lds_kv[b_sub_col * fa_k_stride + d_base + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(s_part) : "v"(q_frag0), "v"(kf0));
            const short16 kf1 = *(__local const short16 *)(&lds_kv[b_sub_col * fa_k_stride + d_base + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(s_part) : "v"(q_frag1), "v"(kf1));
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                lds_s[wave][(row_base + e) * 16U + b_sub_col] = s_part[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const short8 vv0 = active_kv ? as_short8(mf_dequant_q4_0_8_to_f16(vd_pref, vq0_pref, is_hi)) : (short8)(0);
        const short8 vv1 = active_kv ? as_short8(mf_dequant_q4_0_8_to_f16(vd_pref, vq1_pref, is_hi)) : (short8)(0);
        mf_store_vt_dec_b32(lds_kv, load_d0, load_t, vv0);
        mf_store_vt_dec_b32(lds_kv, load_d1, load_t, vv1);

        {
            const uint kc = lane & 15U;
            const uint half_w = lane >> 4;
            const float scale_l2 = scale * 1.4426950408889634f;
            const float mv = lds_mask[kc];
            #pragma unroll
            for (uint iter = 0U; iter < 2U; ++iter) {
                const uint qr = wave * 4U + iter * 2U + half_w;
                const uint idx = qr * 16U + kc;
                if (qr < group) {
                    const float dot = lds_s[0][idx] + lds_s[1][idx] + lds_s[2][idx] + lds_s[3][idx];
                    const float s = (mv != -INFINITY) ? fma(dot, scale_l2, mv * 1.4426950408889634f) : -INFINITY;
                    const float m_tile = mf_half_wave_max_f32(s);
                    const float m_old = (iter == 0U) ? m_reg0 : m_reg1;
                    const float m_new = fmax(m_old, m_tile);
                    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_old - m_new);
                    const float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(s - m_new);
                    const float l_tile = mf_half_wave_sum_f32(p);
                    lds_p[idx] = as_short((_Float16)p);
                    if (iter == 0U) {
                        m_reg0 = m_new;
                        if (kc == 0U) {
                            lds_alpha[qr] = alpha;
                            l_reg0 = (m_new == -INFINITY) ? 0.0f : (l_reg0 * alpha + l_tile);
                        }
                    } else {
                        m_reg1 = m_new;
                        if (kc == 0U) {
                            lds_alpha[qr] = alpha;
                            l_reg1 = (m_new == -INFINITY) ? 0.0f : (l_reg1 * alpha + l_tile);
                        }
                    }
                } else {
                    lds_p[idx] = 0;
                    if (kc == 0U) lds_alpha[qr] = 0.0f;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Rescale o_acc before prefetching next tile so lds_alpha does not overlap k_pref VGPRs (<= 96 VGPR -> 8 WG/CU!).
        {
            const float4 al0 = *(__local const float4 *)(&lds_alpha[row_base + 0U]);
            o_acc0.lo *= al0;
            o_acc1.lo *= al0;
            const float4 al1 = *(__local const float4 *)(&lds_alpha[row_base + 4U]);
            o_acc0.hi *= al1;
            o_acc1.hi *= al1;
        }

        float next_mv = -INFINITY;
        uint next_bits = 0U;
        const uint next_tile = mf_next_active_tile16(mask_row, cur_tile + 1U, tile_end, n_kv, mask_pass, lane, &next_mv, &next_bits);
        if (next_tile < tile_end && (((next_bits >> load_t) & 1U) != 0U)) {
            const uint kv = (next_tile << 4) + load_t;
            const __global uchar *kp = k_base + (ulong)kv * (ulong)kv_st_k + blk_off;
            kd_pref = *(__global const ushort *)kp;
            kq0_pref = *(__global const mf_u32x2_a2 *)(kp + q_delta);
            kq1_pref = *(__global const mf_u32x2_a2 *)(kp + q_delta + 8U);
        }

        {
            const short16 p_frag = *(__local const short16 *)(&lds_p[a_sub_row * 16U]);
            const short16 vf0 = (short16)(*(__local const mf_short16_a4 *)(&lds_kv[(d_base + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc0) : "v"(p_frag), "v"(vf0));
            const short16 vf1 = (short16)(*(__local const mf_short16_a4 *)(&lds_kv[(d_base + 16U + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc1) : "v"(p_frag), "v"(vf1));
        }
        cur_tile = next_tile;
        cur_mv = next_mv;
        cur_bits = next_bits;
        if (cur_tile < tile_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if ((lane & 15U) == 0U) {
        const uint half_w = lane >> 4;
        lds_m[wave * 4U + half_w] = m_reg0;
        lds_l[wave * 4U + half_w] = l_reg0;
        lds_m[wave * 4U + 2U + half_w] = m_reg1;
        lds_l[wave * 4U + 2U + half_w] = l_reg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (num_splits > 1U) {
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (qr < group) {
                const uint head = kv_head * group + qr;
                const ulong base_slot = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits + (ulong)split;
                __global float *dst = out + base_slot * (ulong)MFA_SPLIT_STRIDE;
                dst[d_base + b_sub_col] = o_acc0[e];
                dst[d_base + 16U + b_sub_col] = o_acc1[e];
                if (wave == 0U && b_sub_col == 0U) {
                    const float ml = lds_m[qr];
                    dst[128U] = (ml == -INFINITY) ? -INFINITY : (ml * 0.6931471805599453f);
                    dst[129U] = lds_l[qr];
                }
            }
        }
    } else {
        const bool out_f16 = (mask_pass & 2U) != 0U;
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (qr < group) {
                const uint head = kv_head * group + qr;
                const float lv = lds_l[qr];
                const float inv = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                const ulong row_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h;
                if (out_f16) {
                    __global ushort *out_row = (__global ushort *)out + row_off;
                    out_row[d_base + b_sub_col] = as_ushort((_Float16)(o_acc0[e] * inv));
                    out_row[d_base + 16U + b_sub_col] = as_ushort((_Float16)(o_acc1[e] * inv));
                } else {
                    __global float *out_row = out + row_off;
                    out_row[d_base + b_sub_col] = o_acc0[e] * inv;
                    out_row[d_base + 16U + b_sub_col] = o_acc1[e] * inv;
                }
            }
        }
    }
}

// 128-thread (4-wave) GQA WMMA Decode + Split-KV FlashAttention (F16 KV, group=4..16, dv=128).
// Packs all GQA query heads of a (token, kv_head) into one 16x16x16 WMMA with zero idle waves,
// 128-bit coalesced F16 K/V loads overlapped across QK^T & PV, and 512-token mask fast-skip.
__kernel __attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(10, 16)))
void flash_attn_f32_gqa128_f16_dec_wmma(
    __global float *out,
    __global const float *q,
    __global const short *k,
    __global const short *v,
    __global const short *mask,
    __global const uint2 *mask_ranges,
    uint dv,
    uint n_kv,
    uint n_head,
    uint n_head_kv,
    uint n_q,
    float scale,
    uint q_st_t,
    uint q_st_h,
    uint kv_st_k,
    uint kv_st_g,
    uint mask_st_t,
    uint out_st_h,
    uint out_st_t,
    uint num_splits,
    uint mask_pass) {
    if (dv != 128U) return;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint d_base = wave << 5;

    const uint group = n_head / n_head_kv;
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint token = wg / n_head_kv;
    const uint kv_head = wg - token * n_head_kv;
    if (token >= n_q) return;

    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_sub_col = lane & 15U;
    const uint row_base = (lane < 16U) ? 0U : 8U;

    short16 q_frag0 = (short16)(0);
    short16 q_frag1 = (short16)(0);
    if (a_sub_row < group) {
        const uint head = kv_head * group + a_sub_row;
        __global const float *qp = q + (ulong)token * (ulong)q_st_t + (ulong)head * (ulong)q_st_h + (ulong)d_base;
        short q_tmp[32];
        #pragma unroll
        for (uint p = 0U; p < 8U; ++p) {
            const float4 qv = *(__global const float4 *)(qp + p * 4U);
            q_tmp[p * 4U + 0U] = as_short((_Float16)qv.x);
            q_tmp[p * 4U + 1U] = as_short((_Float16)qv.y);
            q_tmp[p * 4U + 2U] = as_short((_Float16)qv.z);
            q_tmp[p * 4U + 3U] = as_short((_Float16)qv.w);
        }
        q_frag0 = (short16)(q_tmp[0], q_tmp[1], q_tmp[2], q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6], q_tmp[7],
                            q_tmp[8], q_tmp[9], q_tmp[10], q_tmp[11], q_tmp[12], q_tmp[13], q_tmp[14], q_tmp[15]);
        q_frag1 = (short16)(q_tmp[16], q_tmp[17], q_tmp[18], q_tmp[19], q_tmp[20], q_tmp[21], q_tmp[22], q_tmp[23],
                            q_tmp[24], q_tmp[25], q_tmp[26], q_tmp[27], q_tmp[28], q_tmp[29], q_tmp[30], q_tmp[31]);
    }

    typedef short mf_short16_a4 __attribute__((ext_vector_type(16), aligned(4)));
    const uint fa_k_stride = 136U;
    const uint fa_vt_stride = 18U;
    __local short lds_kv[128U * 18U] __attribute__((aligned(16)));
    __local float lds_s[4U][256U] __attribute__((aligned(16)));
    __local short lds_p[256U] __attribute__((aligned(16)));
    __local float lds_mask[16U];
    __local float lds_m[16U];
    __local float lds_l[16U];
    __local float lds_alpha[16U] __attribute__((aligned(16)));

    if (lid < 16U) {
        lds_m[lid] = -INFINITY;
        lds_l[lid] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o_acc0 = (float8)(0.0f);
    float8 o_acc1 = (float8)(0.0f);

    __global const short *k_base = k + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *v_base = v + (ulong)kv_head * (ulong)kv_st_g;
    __global const short *mask_row = mask + (ulong)token * (ulong)mask_st_t;

    uint t_lo = 0U;
    uint t_hi = (n_kv + 15U) >> 4;
    if (mask_ranges != 0) {
        const uint2 tr = mask_ranges[token];
        t_lo = tr.x;
        t_hi = tr.y;
    }
    const uint active_tiles = (t_hi > t_lo) ? (t_hi - t_lo) : 0U;
    const uint tile_begin = t_lo + (active_tiles * split) / num_splits;
    const uint tile_end = t_lo + (active_tiles * (split + 1U)) / num_splits;
    const uint load_t = lid >> 3;
    const uint load_d0 = (lid & 7U) * 16U;
    const uint load_d1 = load_d0 + 8U;

    float cur_mv = -INFINITY;
    uint cur_bits = 0U;
    uint cur_tile = mf_next_active_tile16(mask_row, tile_begin, tile_end, n_kv, mask_pass, lane, &cur_mv, &cur_bits);
    uint4 k0_pref = (uint4)(0U), k1_pref = (uint4)(0U);
    if (cur_tile < tile_end && (((cur_bits >> load_t) & 1U) != 0U)) {
        const uint kv = (cur_tile << 4) + load_t;
        const ulong row_off = (ulong)kv * (ulong)kv_st_k;
        k0_pref = *(__global const uint4 *)(k_base + row_off + (ulong)load_d0);
        k1_pref = *(__global const uint4 *)(k_base + row_off + (ulong)load_d1);
    }

    while (cur_tile < tile_end) {
        if (wave == 0U && lane < 16U) lds_mask[lane] = cur_mv;
        short8 vv0 = (short8)(0), vv1 = (short8)(0);
        const bool active_kv = (((cur_bits >> load_t) & 1U) != 0U);
        if (active_kv) {
            const uint kv = (cur_tile << 4) + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d0]) = k0_pref;
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d1]) = k1_pref;
            vv0 = *(__global const short8 *)(v_base + row_off + (ulong)load_d0);
            vv1 = *(__global const short8 *)(v_base + row_off + (ulong)load_d1);
        } else {
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d0]) = (uint4)(0U);
            *(__local uint4 *)(&lds_kv[load_t * fa_k_stride + load_d1]) = (uint4)(0U);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        {
            float8 s_part;
            short16 kf = *(__local const short16 *)(&lds_kv[b_sub_col * fa_k_stride + d_base + 0U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(s_part) : "v"(q_frag0), "v"(kf));
            kf = *(__local const short16 *)(&lds_kv[b_sub_col * fa_k_stride + d_base + 16U]);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(s_part) : "v"(q_frag1), "v"(kf));
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                lds_s[wave][(row_base + e) * 16U + b_sub_col] = s_part[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        lds_kv[(load_d0 + 0U) * fa_vt_stride + load_t] = vv0.s0;
        lds_kv[(load_d0 + 1U) * fa_vt_stride + load_t] = vv0.s1;
        lds_kv[(load_d0 + 2U) * fa_vt_stride + load_t] = vv0.s2;
        lds_kv[(load_d0 + 3U) * fa_vt_stride + load_t] = vv0.s3;
        lds_kv[(load_d0 + 4U) * fa_vt_stride + load_t] = vv0.s4;
        lds_kv[(load_d0 + 5U) * fa_vt_stride + load_t] = vv0.s5;
        lds_kv[(load_d0 + 6U) * fa_vt_stride + load_t] = vv0.s6;
        lds_kv[(load_d0 + 7U) * fa_vt_stride + load_t] = vv0.s7;
        lds_kv[(load_d1 + 0U) * fa_vt_stride + load_t] = vv1.s0;
        lds_kv[(load_d1 + 1U) * fa_vt_stride + load_t] = vv1.s1;
        lds_kv[(load_d1 + 2U) * fa_vt_stride + load_t] = vv1.s2;
        lds_kv[(load_d1 + 3U) * fa_vt_stride + load_t] = vv1.s3;
        lds_kv[(load_d1 + 4U) * fa_vt_stride + load_t] = vv1.s4;
        lds_kv[(load_d1 + 5U) * fa_vt_stride + load_t] = vv1.s5;
        lds_kv[(load_d1 + 6U) * fa_vt_stride + load_t] = vv1.s6;
        lds_kv[(load_d1 + 7U) * fa_vt_stride + load_t] = vv1.s7;

        {
            const uint kc = lane & 15U;
            const uint half_w = lane >> 4;
            const float scale_l2 = scale * 1.4426950408889634f;
            const float mv = lds_mask[kc];
            #pragma unroll
            for (uint iter = 0U; iter < 2U; ++iter) {
                const uint qr = wave * 4U + iter * 2U + half_w;
                const uint idx = qr * 16U + kc;
                if (qr < group) {
                    const float dot = lds_s[0][idx] + lds_s[1][idx] + lds_s[2][idx] + lds_s[3][idx];
                    const float s = (mv != -INFINITY) ? fma(dot, scale_l2, mv * 1.4426950408889634f) : -INFINITY;
                    const float m_tile = mf_half_wave_max_f32(s);
                    const float m_old = lds_m[qr];
                    const float m_new = fmax(m_old, m_tile);
                    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_old - m_new);
                    const float p = (s == -INFINITY || m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(s - m_new);
                    const float l_tile = mf_half_wave_sum_f32(p);
                    lds_p[idx] = as_short((_Float16)p);
                    if (kc == 0U) {
                        lds_alpha[qr] = alpha;
                        lds_m[qr] = m_new;
                        lds_l[qr] = (m_new == -INFINITY) ? 0.0f : (lds_l[qr] * alpha + l_tile);
                    }
                } else {
                    lds_p[idx] = 0;
                    if (kc == 0U) lds_alpha[qr] = 0.0f;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Rescale o_acc before prefetching next tile so lds_alpha does not overlap k_pref VGPRs (<= 96 VGPR -> 8 WG/CU!).
        {
            const float4 al0 = *(__local const float4 *)(&lds_alpha[row_base + 0U]);
            o_acc0.lo *= al0;
            o_acc1.lo *= al0;
            const float4 al1 = *(__local const float4 *)(&lds_alpha[row_base + 4U]);
            o_acc0.hi *= al1;
            o_acc1.hi *= al1;
        }

        float next_mv = -INFINITY;
        uint next_bits = 0U;
        const uint next_tile = mf_next_active_tile16(mask_row, cur_tile + 1U, tile_end, n_kv, mask_pass, lane, &next_mv, &next_bits);
        if (next_tile < tile_end && (((next_bits >> load_t) & 1U) != 0U)) {
            const uint kv = (next_tile << 4) + load_t;
            const ulong row_off = (ulong)kv * (ulong)kv_st_k;
            k0_pref = *(__global const uint4 *)(k_base + row_off + (ulong)load_d0);
            k1_pref = *(__global const uint4 *)(k_base + row_off + (ulong)load_d1);
        }

        {
            const short16 p_frag = *(__local const short16 *)(&lds_p[a_sub_row * 16U]);
            short16 vf = (short16)(*(__local const mf_short16_a4 *)(&lds_kv[(d_base + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc0) : "v"(p_frag), "v"(vf));
            vf = (short16)(*(__local const mf_short16_a4 *)(&lds_kv[(d_base + 16U + b_sub_col) * fa_vt_stride]));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(o_acc1) : "v"(p_frag), "v"(vf));
        }
        cur_tile = next_tile;
        cur_mv = next_mv;
        cur_bits = next_bits;
        if (cur_tile < tile_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (num_splits > 1U) {
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (qr < group) {
                const uint head = kv_head * group + qr;
                const ulong base_slot = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits + (ulong)split;
                __global float *dst = out + base_slot * (ulong)MFA_SPLIT_STRIDE;
                dst[d_base + b_sub_col] = o_acc0[e];
                dst[d_base + 16U + b_sub_col] = o_acc1[e];
                if (wave == 0U && b_sub_col == 0U) {
                    const float ml = lds_m[qr];
                    dst[128U] = (ml == -INFINITY) ? -INFINITY : (ml * 0.6931471805599453f);
                    dst[129U] = lds_l[qr];
                }
            }
        }
    } else {
        const bool out_f16 = (mask_pass & 2U) != 0U;
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            const uint qr = row_base + e;
            if (qr < group) {
                const uint head = kv_head * group + qr;
                const float lv = lds_l[qr];
                const float inv = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                const ulong row_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h;
                if (out_f16) {
                    __global ushort *out_row = (__global ushort *)out + row_off;
                    out_row[d_base + b_sub_col] = as_ushort((_Float16)(o_acc0[e] * inv));
                    out_row[d_base + 16U + b_sub_col] = as_ushort((_Float16)(o_acc1[e] * inv));
                } else {
                    __global float *out_row = out + row_off;
                    out_row[d_base + b_sub_col] = o_acc0[e] * inv;
                    out_row[d_base + 16U + b_sub_col] = o_acc1[e] * inv;
                }
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(32, 32)))
void flash_attn_f32_gqa128_combine(
    __global float *out,
    __global const float *split_out,
    uint n_q,
    uint n_head,
    uint num_splits,
    uint out_st_h,
    uint out_st_t,
    uint out_f16) {
    const uint wg = __builtin_amdgcn_workgroup_id_x();
    const uint lane = __builtin_amdgcn_workitem_id_x();
    const uint token = wg / n_head;
    const uint head = wg - token * n_head;
    if (token >= n_q) return;

    const ulong head_base = ((ulong)token * (ulong)n_head + (ulong)head) * (ulong)num_splits;
    float m_global = -INFINITY;
    for (uint s = 0U; s < num_splits; ++s) {
        const float ms = split_out[(head_base + (ulong)s) * (ulong)MFA_SPLIT_STRIDE + 128U];
        m_global = fmax(m_global, ms);
    }

    float4 acc_total = (float4)(0.0f);
    float l_total = 0.0f;
    if (m_global != -INFINITY) {
        for (uint s = 0U; s < num_splits; ++s) {
            __global const float *src = split_out + (head_base + (ulong)s) * (ulong)MFA_SPLIT_STRIDE;
            const float ms = src[128U];
            const float ls = src[129U];
            if (ms != -INFINITY && ls > 0.0f) {
                const float w = exp(ms - m_global);
                l_total = fma(w, ls, l_total);
                acc_total = fma((float4)(w), *(__global const float4 *)(src + lane * 4U), acc_total);
            }
        }
    }
    const float inv = (l_total == 0.0f) ? 0.0f : (1.0f / l_total);
    const float4 r = acc_total * inv;
    const ulong out_off = (ulong)token * (ulong)out_st_t + (ulong)head * (ulong)out_st_h + (ulong)(lane * 4U);
    if (out_f16 != 0U) {
        *(__global ushort4 *)((__global ushort *)out + out_off) = (ushort4)(
            as_ushort((_Float16)r.x), as_ushort((_Float16)r.y),
            as_ushort((_Float16)r.z), as_ushort((_Float16)r.w));
    } else {
        *(__global float4 *)(out + out_off) = r;
    }
}

// 10. Rotary Position Embedding (RoPE)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rope_f32(
    __global float* destination,
    __global const float* source,
    __global const float* cos_table,
    __global const float* sin_table,
    uint seq_len,
    uint head_dim) {
    uint position = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (position >= seq_len || (head_dim & 1U) != 0U) return;

    uint pairs = head_dim / 2U;
    __global const float* row = source + (ulong)position * (ulong)head_dim;
    __global float* out_row = destination + (ulong)position * (ulong)head_dim;
    __global const float* cos_row = cos_table + (ulong)position * (ulong)pairs;
    __global const float* sin_row = sin_table + (ulong)position * (ulong)pairs;

    for (uint j = 0; j < pairs; ++j) {
        float x1 = row[2U * j];
        float x2 = row[2U * j + 1U];
        float c = cos_row[j];
        float s = sin_row[j];
        out_row[2U * j] = x1 * c - x2 * s;
        out_row[2U * j + 1U] = x1 * s + x2 * c;
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rope_f16(
    __global short* destination,
    __global const short* source,
    __global const short* cos_table,
    __global const short* sin_table,
    uint seq_len,
    uint head_dim) {
    uint position = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (position >= seq_len || (head_dim & 1U) != 0U) return;

    uint pairs = head_dim / 2U;
    __global const _Float16* row = (__global const _Float16*)(source + (ulong)position * (ulong)head_dim);
    __global _Float16* out_row = (__global _Float16*)(destination + (ulong)position * (ulong)head_dim);
    __global const _Float16* cos_row = (__global const _Float16*)(cos_table + (ulong)position * (ulong)pairs);
    __global const _Float16* sin_row = (__global const _Float16*)(sin_table + (ulong)position * (ulong)pairs);

    for (uint j = 0; j < pairs; ++j) {
        float x1 = (float)row[2U * j];
        float x2 = (float)row[2U * j + 1U];
        float c = (float)cos_row[j];
        float s = (float)sin_row[j];
        out_row[2U * j] = (_Float16)(x1 * c - x2 * s);
        out_row[2U * j + 1U] = (_Float16)(x1 * s + x2 * c);
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rope_bf16(
    __global ushort* destination,
    __global const ushort* source,
    __global const ushort* cos_table,
    __global const ushort* sin_table,
    uint seq_len,
    uint head_dim) {
    uint position = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (position >= seq_len || (head_dim & 1U) != 0U) return;

    uint pairs = head_dim / 2U;
    __global const ushort* row = source + (ulong)position * (ulong)head_dim;
    __global ushort* out_row = destination + (ulong)position * (ulong)head_dim;
    __global const ushort* cos_row = cos_table + (ulong)position * (ulong)pairs;
    __global const ushort* sin_row = sin_table + (ulong)position * (ulong)pairs;

    for (uint j = 0; j < pairs; ++j) {
        float x1 = bf16_to_f32(row[2U * j]);
        float x2 = bf16_to_f32(row[2U * j + 1U]);
        float c = bf16_to_f32(cos_row[j]);
        float s = bf16_to_f32(sin_row[j]);
        out_row[2U * j] = f32_to_bf16(x1 * c - x2 * s);
        out_row[2U * j + 1U] = f32_to_bf16(x1 * s + x2 * c);
    }
}

#ifndef MAX_GQA_RATIO
#define MAX_GQA_RATIO 16
#endif

#define LDS_K_STRIDE_64 65
#define LDS_K_STRIDE_128 129

// PagedAttention Decoding Kernel with Native GQA Head Broadcasting (HEAD_DIM = 64)
// Workgroup size: (32, gqa_ratio, 1) -> 1 wave in X (32 lanes), G waves in Y.
// Grid size: (32, num_q_heads, batch_size) -> num_groups_y = num_kv_heads, num_groups_z = batch_size.
__kernel __attribute__((amdgpu_flat_work_group_size(32, 256)))
void paged_attention_gqa_f16(
    __global short *out,                  // [batch_size, num_q_heads, 64]
    __global const short *q,              // [batch_size, num_q_heads, 64]
    __global const short *k_cache,        // [num_blocks, num_kv_heads, block_size, 64]
    __global const short *v_cache,        // [num_blocks, num_kv_heads, block_size, 64]
    __global const int *block_tables,     // [batch_size, max_num_blocks_per_seq]
    __global const int *seq_lens,         // [batch_size]
    uint max_num_blocks_per_seq,
    uint num_q_heads,
    uint num_kv_heads,
    uint block_size,
    float scale) {

    const uint lane = __builtin_amdgcn_workitem_id_x();
    const uint wave_id = __builtin_amdgcn_workitem_id_y();
    const uint kv_head_idx = __builtin_amdgcn_workgroup_id_y();
    const uint seq_idx = __builtin_amdgcn_workgroup_id_z();

    const uint gqa_ratio = num_q_heads / num_kv_heads;
    const uint total_threads = gqa_ratio * 32U;
    const uint tid = wave_id * 32U + lane;
    const uint q_head_idx = kv_head_idx * gqa_ratio + wave_id;

    __local _Float16 lds_k[32 * LDS_K_STRIDE_64];
    __local _Float16 lds_v[32 * LDS_K_STRIDE_64];
    __local float lds_scores[MAX_GQA_RATIO][32];

    _Float16 q_reg[64];
    if (q_head_idx < num_q_heads) {
        ulong q_offset = (ulong)seq_idx * ((ulong)num_q_heads * 64UL) + (ulong)q_head_idx * 64UL;
        __global const _Float16 *q_ptr = (__global const _Float16*)(q + q_offset);
        #pragma unroll
        for (int d = 0; d < 64; ++d) {
            q_reg[d] = q_ptr[d];
        }
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc_o[2];
    acc_o[0] = 0.0f;
    acc_o[1] = 0.0f;

    const uint seq_len = (seq_lens != 0) ? (uint)seq_lens[seq_idx] : 0U;
    const uint num_blocks = (seq_len + block_size - 1U) / block_size;

    for (uint b = 0; b < num_blocks; ++b) {
        int phys_block = block_tables[(ulong)seq_idx * (ulong)max_num_blocks_per_seq + (ulong)b];
        if (phys_block >= 0) {
            ulong kv_head_block_offset = (ulong)phys_block * ((ulong)num_kv_heads * (ulong)block_size * 64UL)
                                       + (ulong)kv_head_idx * ((ulong)block_size * 64UL);
            __global const _Float16 *k_block = (__global const _Float16*)(k_cache + kv_head_block_offset);
            __global const _Float16 *v_block = (__global const _Float16*)(v_cache + kv_head_block_offset);
            uint total_block_elems = block_size * 64U;
            for (uint elem = tid; elem < total_block_elems; elem += total_threads) {
                uint t = elem / 64U;
                uint d = elem % 64U;
                lds_k[t * LDS_K_STRIDE_64 + d] = k_block[elem];
                lds_v[t * LDS_K_STRIDE_64 + d] = v_block[elem];
            }
        }
        __builtin_amdgcn_s_barrier();

        if (q_head_idx < num_q_heads) {
            uint block_start_tok = b * block_size;
            uint tokens_in_block = (block_start_tok < seq_len) ? (seq_len - block_start_tok) : 0U;
            if (tokens_in_block > block_size) tokens_in_block = block_size;

            float s = -1e30f;
            if (lane < tokens_in_block) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < 64; ++d) {
                    dot += (float)q_reg[d] * (float)lds_k[lane * LDS_K_STRIDE_64 + d];
                }
                s = dot * scale;
            }
            lds_scores[wave_id][lane] = s;
            __asm__ volatile("" ::: "memory");

            float m_block = -1e30f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float val = lds_scores[wave_id][i];
                if (val > m_block) m_block = val;
            }

            float m_curr = (m_prev > m_block) ? m_prev : m_block;
            float alpha = (m_prev <= -1e20f) ? 0.0f : fast_exp(m_prev - m_curr);
            float l_curr = l_prev * alpha;

            float p = (s <= -1e20f) ? 0.0f : fast_exp(s - m_curr);
            lds_scores[wave_id][lane] = p;
            __asm__ volatile("" ::: "memory");

            float l_block = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                l_block += lds_scores[wave_id][i];
            }
            l_curr += l_block;

            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint d = lane + (uint)k * 32U;
                float v_sum = 0.0f;
                #pragma unroll
                for (uint t = 0; t < tokens_in_block; ++t) {
                    float p_t = lds_scores[wave_id][t];
                    v_sum += p_t * (float)lds_v[t * LDS_K_STRIDE_64 + d];
                }
                acc_o[k] = acc_o[k] * alpha + v_sum;
            }

            m_prev = m_curr;
            l_prev = l_curr;
        }

        __builtin_amdgcn_s_barrier();
    }

    if (q_head_idx < num_q_heads) {
        float inv_l = (l_prev > 0.0f) ? __builtin_amdgcn_rcpf(l_prev) : 0.0f;
        ulong out_offset = (ulong)seq_idx * ((ulong)num_q_heads * 64UL) + (ulong)q_head_idx * 64UL;
        __global _Float16 *out_ptr = (__global _Float16*)(out + out_offset);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint d = lane + (uint)k * 32U;
            out_ptr[d] = (_Float16)(acc_o[k] * inv_l);
        }
    }
}

// PagedAttention Decoding Kernel with Native GQA Head Broadcasting (HEAD_DIM = 128)
__kernel __attribute__((amdgpu_flat_work_group_size(32, 256)))
void paged_attention_gqa_f16_hd128(
    __global short *out,                  // [batch_size, num_q_heads, 128]
    __global const short *q,              // [batch_size, num_q_heads, 128]
    __global const short *k_cache,        // [num_blocks, num_kv_heads, block_size, 128]
    __global const short *v_cache,        // [num_blocks, num_kv_heads, block_size, 128]
    __global const int *block_tables,     // [batch_size, max_num_blocks_per_seq]
    __global const int *seq_lens,         // [batch_size]
    uint max_num_blocks_per_seq,
    uint num_q_heads,
    uint num_kv_heads,
    uint block_size,
    float scale) {

    const uint lane = __builtin_amdgcn_workitem_id_x();
    const uint wave_id = __builtin_amdgcn_workitem_id_y();
    const uint kv_head_idx = __builtin_amdgcn_workgroup_id_y();
    const uint seq_idx = __builtin_amdgcn_workgroup_id_z();

    const uint gqa_ratio = num_q_heads / num_kv_heads;
    const uint total_threads = gqa_ratio * 32U;
    const uint tid = wave_id * 32U + lane;
    const uint q_head_idx = kv_head_idx * gqa_ratio + wave_id;

    __local _Float16 lds_k[32 * LDS_K_STRIDE_128];
    __local _Float16 lds_v[32 * LDS_K_STRIDE_128];
    __local float lds_scores[MAX_GQA_RATIO][32];

    _Float16 q_reg[128];
    if (q_head_idx < num_q_heads) {
        ulong q_offset = (ulong)seq_idx * ((ulong)num_q_heads * 128UL) + (ulong)q_head_idx * 128UL;
        __global const _Float16 *q_ptr = (__global const _Float16*)(q + q_offset);
        #pragma unroll
        for (int d = 0; d < 128; ++d) {
            q_reg[d] = q_ptr[d];
        }
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc_o[4];
    acc_o[0] = 0.0f;
    acc_o[1] = 0.0f;
    acc_o[2] = 0.0f;
    acc_o[3] = 0.0f;

    const uint seq_len = (seq_lens != 0) ? (uint)seq_lens[seq_idx] : 0U;
    const uint num_blocks = (seq_len + block_size - 1U) / block_size;

    for (uint b = 0; b < num_blocks; ++b) {
        int phys_block = block_tables[(ulong)seq_idx * (ulong)max_num_blocks_per_seq + (ulong)b];
        if (phys_block >= 0) {
            ulong kv_head_block_offset = (ulong)phys_block * ((ulong)num_kv_heads * (ulong)block_size * 128UL)
                                       + (ulong)kv_head_idx * ((ulong)block_size * 128UL);
            __global const _Float16 *k_block = (__global const _Float16*)(k_cache + kv_head_block_offset);
            __global const _Float16 *v_block = (__global const _Float16*)(v_cache + kv_head_block_offset);
            uint total_block_elems = block_size * 128U;
            for (uint elem = tid; elem < total_block_elems; elem += total_threads) {
                uint t = elem / 128U;
                uint d = elem % 128U;
                lds_k[t * LDS_K_STRIDE_128 + d] = k_block[elem];
                lds_v[t * LDS_K_STRIDE_128 + d] = v_block[elem];
            }
        }
        __builtin_amdgcn_s_barrier();

        if (q_head_idx < num_q_heads) {
            uint block_start_tok = b * block_size;
            uint tokens_in_block = (block_start_tok < seq_len) ? (seq_len - block_start_tok) : 0U;
            if (tokens_in_block > block_size) tokens_in_block = block_size;

            float s = -1e30f;
            if (lane < tokens_in_block) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < 128; ++d) {
                    dot += (float)q_reg[d] * (float)lds_k[lane * LDS_K_STRIDE_128 + d];
                }
                s = dot * scale;
            }
            lds_scores[wave_id][lane] = s;
            __asm__ volatile("" ::: "memory");

            float m_block = -1e30f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float val = lds_scores[wave_id][i];
                if (val > m_block) m_block = val;
            }

            float m_curr = (m_prev > m_block) ? m_prev : m_block;
            float alpha = (m_prev <= -1e20f) ? 0.0f : fast_exp(m_prev - m_curr);
            float l_curr = l_prev * alpha;

            float p = (s <= -1e20f) ? 0.0f : fast_exp(s - m_curr);
            lds_scores[wave_id][lane] = p;
            __asm__ volatile("" ::: "memory");

            float l_block = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                l_block += lds_scores[wave_id][i];
            }
            l_curr += l_block;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint d = lane + (uint)k * 32U;
                float v_sum = 0.0f;
                #pragma unroll
                for (uint t = 0; t < tokens_in_block; ++t) {
                    float p_t = lds_scores[wave_id][t];
                    v_sum += p_t * (float)lds_v[t * LDS_K_STRIDE_128 + d];
                }
                acc_o[k] = acc_o[k] * alpha + v_sum;
            }

            m_prev = m_curr;
            l_prev = l_curr;
        }

        __builtin_amdgcn_s_barrier();
    }

    if (q_head_idx < num_q_heads) {
        float inv_l = (l_prev > 0.0f) ? __builtin_amdgcn_rcpf(l_prev) : 0.0f;
        ulong out_offset = (ulong)seq_idx * ((ulong)num_q_heads * 128UL) + (ulong)q_head_idx * 128UL;
        __global _Float16 *out_ptr = (__global _Float16*)(out + out_offset);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint d = lane + (uint)k * 32U;
            out_ptr[d] = (_Float16)(acc_o[k] * inv_l);
        }
    }
}

// 19. Native SwiGLU Fused Gate+Up GEMV (FP16 Decode Phase: M=1, K=hidden_dim, N=intermediate_dim)
// Evaluates SiLU(X * W_gate) * (X * W_up) in registers, eliminating G and U from DRAM entirely.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void swiglu_gemv_f16(
    __global short *out,
    __global const short *a,
    __global const short *w_gate,
    __global const short *w_up,
    uint n,
    uint k) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;

    __local _Float16 lds_a[1024];

    float acc_gate = 0.0f;
    float acc_up = 0.0f;

    for (uint chunk_start = 0; chunk_start < k; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k) ? next_chunk : k;
        const uint chunk_len = chunk_end - chunk_start;

        const uint a_base_idx = chunk_start + tid * 4U;
        if (a_base_idx + 3U < k) {
            *(__local short4*)(&lds_a[tid * 4U]) = *(__global const short4*)(a + a_base_idx);
        } else {
            #pragma unroll
            for (uint p = 0; p < 4U; ++p) {
                uint a_idx = a_base_idx + p;
                lds_a[tid * 4U + p] = (a_idx < k) ? *(__global const _Float16*)(a + a_idx) : 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        if (col < n) {
            __global const _Float16 *g_ptr = (__global const _Float16*)w_gate + (ulong)chunk_start * (ulong)n + col;
            __global const _Float16 *u_ptr = (__global const _Float16*)w_up + (ulong)chunk_start * (ulong)n + col;
            #pragma unroll 8
            for (uint i = 0; i < chunk_len; ++i) {
                _Float16 a_val = lds_a[i];
                _Float16 g_val = *g_ptr;
                _Float16 u_val = *u_ptr;
                g_ptr += n;
                u_ptr += n;
                acc_gate += (float)a_val * (float)g_val;
                acc_up += (float)a_val * (float)u_val;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col < n) {
        float silu_g = silu_f32(acc_gate);
        float res = silu_g * acc_up;
        *(__global _Float16*)(out + col) = (_Float16)res;
    }
}

// 20. Native SwiGLU Fused Gate+Up GEMV (BF16 Decode Phase: M=1, K=hidden_dim, N=intermediate_dim)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void swiglu_gemv_bf16(
    __global ushort *out,
    __global const ushort *a,
    __global const ushort *w_gate,
    __global const ushort *w_up,
    uint n,
    uint k) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + tid;

    __local float lds_a[1024];

    float acc_gate = 0.0f;
    float acc_up = 0.0f;

    for (uint chunk_start = 0; chunk_start < k; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k) ? next_chunk : k;
        const uint chunk_len = chunk_end - chunk_start;

        #pragma unroll
        for (uint p = 0; p < 4U; ++p) {
            uint a_idx = chunk_start + tid * 4U + p;
            if (a_idx < k) {
                lds_a[tid * 4U + p] = bf16_to_f32(a[a_idx]);
            } else {
                lds_a[tid * 4U + p] = 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        if (col < n) {
            __global const ushort *g_ptr = w_gate + (ulong)chunk_start * (ulong)n + col;
            __global const ushort *u_ptr = w_up + (ulong)chunk_start * (ulong)n + col;
            #pragma unroll 8
            for (uint i = 0; i < chunk_len; ++i) {
                float a_val = lds_a[i];
                float g_val = bf16_to_f32(*g_ptr);
                float u_val = bf16_to_f32(*u_ptr);
                g_ptr += n;
                u_ptr += n;
                acc_gate += a_val * g_val;
                acc_up += a_val * u_val;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col < n) {
        float silu_g = silu_f32(acc_gate);
        float res = silu_g * acc_up;
        out[col] = f32_to_bf16(res);
    }
}

// 21. Native Macro-Fused SwiGLU FFN Block Kernel (FP16: X -> SiLU(X*W_gate)*(X*W_up) -> Y = A*W_down)
// The intermediate activation A is held entirely in on-chip LDS (lds_act), with ZERO bytes written to DRAM!
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void swiglu_ffn_macro_f16(
    __global short *y,
    __global const short *x,
    __global const short *w_gate,
    __global const short *w_up,
    __global const short *w_down,
    uint n,
    uint k) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col_y = __builtin_amdgcn_workgroup_id_x() * 256U + tid;

    __local _Float16 lds_act[2048];
    __local _Float16 lds_x[1024];

    // Stage 1: Compute intermediate A[0..N-1] into on-chip LDS with staged x vector
    for (uint act_col = tid; act_col < n && act_col < 2048U; act_col += 256U) {
        float g_acc = 0.0f;
        float u_acc = 0.0f;

        for (uint chunk_start = 0; chunk_start < k; chunk_start += 1024U) {
            const uint next_chunk = chunk_start + 1024U;
            const uint chunk_end = (next_chunk < k) ? next_chunk : k;
            const uint chunk_len = chunk_end - chunk_start;

            // Coalesced burst load of x vector into LDS
            const uint x_base_idx = chunk_start + tid * 4U;
            if (x_base_idx + 3U < chunk_end) {
                *(__local short4*)(&lds_x[tid * 4U]) = *(__global const short4*)(x + x_base_idx);
            } else {
                #pragma unroll
                for (uint p = 0; p < 4U; ++p) {
                    uint idx = x_base_idx + p;
                    lds_x[tid * 4U + p] = (idx < chunk_end) ? *(__global const _Float16*)(x + idx) : 0.0f;
                }
            }
            __builtin_amdgcn_s_barrier();

            __global const _Float16 *g_ptr = (__global const _Float16*)w_gate + (ulong)chunk_start * (ulong)n + act_col;
            __global const _Float16 *u_ptr = (__global const _Float16*)w_up + (ulong)chunk_start * (ulong)n + act_col;

            #pragma unroll 8
            for (uint i = 0; i < chunk_len; ++i) {
                float xi = (float)lds_x[i];
                float gi = (float)(*g_ptr);
                float ui = (float)(*u_ptr);
                g_ptr += n;
                u_ptr += n;
                g_acc += xi * gi;
                u_acc += xi * ui;
            }
            __builtin_amdgcn_s_barrier();
        }

        float silu_g = silu_f32(g_acc);
        lds_act[act_col] = (_Float16)(silu_g * u_acc);
    }
    __builtin_amdgcn_s_barrier();

    // Stage 2: Down projection directly from on-chip LDS
    if (col_y < k) {
        float y_acc = 0.0f;
        const uint act_len = (n < 2048U) ? n : 2048U;
        __global const _Float16 *d_ptr = (__global const _Float16*)w_down + col_y;
        for (uint j = 0; j < act_len; ++j) {
            float a_val = (float)lds_act[j];
            float d_val = (float)(*d_ptr);
            d_ptr += k;
            y_acc += a_val * d_val;
        }
        *(__global _Float16*)(y + col_y) = (_Float16)y_acc;
    }
}

// 22. Native Fused GEMV + RoPE Epilogue (FP16 decode phase: M=1, computes Q/K projection and immediately rotates in registers)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_rope_f16(
    __global short *out,
    __global const short *a,
    __global const short *w,
    __global const short *cos_table,
    __global const short *sin_table,
    uint n,
    uint k,
    uint head_dim,
    uint pos) {

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint col_pair = __builtin_amdgcn_workgroup_id_x() * 256U + tid;
    const uint col0 = col_pair * 2U;
    const uint col1 = col0 + 1U;

    __local _Float16 lds_a[1024];

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint chunk_start = 0; chunk_start < k; chunk_start += 1024U) {
        const uint next_chunk = chunk_start + 1024U;
        const uint chunk_end = (next_chunk < k) ? next_chunk : k;
        const uint chunk_len = chunk_end - chunk_start;

        #pragma unroll
        for (uint p = 0; p < 4U; ++p) {
            uint a_idx = chunk_start + tid * 4U + p;
            if (a_idx < k) {
                lds_a[tid * 4U + p] = *(__global const _Float16*)(a + a_idx);
            } else {
                lds_a[tid * 4U + p] = 0.0f;
            }
        }
        __builtin_amdgcn_s_barrier();

        if (col1 < n) {
            __global const _Float16 *w0_ptr = (__global const _Float16*)w + (ulong)chunk_start * (ulong)n + col0;
            __global const _Float16 *w1_ptr = (__global const _Float16*)w + (ulong)chunk_start * (ulong)n + col1;
            #pragma unroll 8
            for (uint i = 0; i < chunk_len; ++i) {
                _Float16 a_val = lds_a[i];
                _Float16 w0_val = *w0_ptr;
                _Float16 w1_val = *w1_ptr;
                w0_ptr += n;
                w1_ptr += n;
                acc0 += (float)a_val * (float)w0_val;
                acc1 += (float)a_val * (float)w1_val;
            }
        } else if (col0 < n) {
            __global const _Float16 *w0_ptr = (__global const _Float16*)w + (ulong)chunk_start * (ulong)n + col0;
            for (uint i = 0; i < chunk_len; ++i) {
                _Float16 a_val = lds_a[i];
                acc0 += (float)a_val * (float)(*w0_ptr);
                w0_ptr += n;
            }
        }
        __builtin_amdgcn_s_barrier();
    }

    if (col1 < n && head_dim > 0U) {
        uint pairs = head_dim / 2U;
        uint pair_idx = (col0 % head_dim) / 2U;
        ulong table_offset = (ulong)pos * (ulong)pairs + (ulong)pair_idx;
        float c = (float)(*(__global const _Float16*)(cos_table + table_offset));
        float s = (float)(*(__global const _Float16*)(sin_table + table_offset));

        float q0_rot = acc0 * c - acc1 * s;
        float q1_rot = acc0 * s + acc1 * c;

        *(__global _Float16*)(out + col0) = (_Float16)q0_rot;
        *(__global _Float16*)(out + col1) = (_Float16)q1_rot;
    } else if (col0 < n) {
        *(__global _Float16*)(out + col0) = (_Float16)acc0;
    }
}
// Original grouped integer weights with F32 activations.

__kernel void gemm_affine_i8_f32(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    const uint col=(__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x())*4;
    const uint row=__builtin_amdgcn_workgroup_id_y(), part=__builtin_amdgcn_workgroup_id_z();
    if (col>=n || row>=m) return;
    float4 accum[1];
    for (uint r=0;r<1;++r) accum[r]=(float4)(0.0f);
    const uint groups=k/16, begin=groups*part/splits, end=groups*(part+1)/splits;
    for (uint g=begin;g<end;++g) {
        const float4 scale=vload4(0,scales+(size_t)g*n+col);
        const float4 offset=offsets?vload4(0,offsets+(size_t)g*n+col):(float4)(0.0f);
        for (uint j=0;j<4;++j) {
            const uint4 word=vload4(0,q+(size_t)(g*4+j)*n+col);
            for (uint lane=0;lane<4;++lane) {
                const int4 code=as_int4(word << (24-lane*8)) >> 24;
                const float4 weight=convert_float4(code)*scale+offset;
                for (uint r=0;r<1;++r) if (row+r<m)
                    accum[r]=fma((float4)(a[(size_t)(row+r)*k+g*16+j*4+lane]),weight,accum[r]);
            }
        }
    }
    for (uint r=0;r<1;++r) if (row+r<m)
        vstore4(accum[r],0,out+((size_t)(row+r)*splits+part)*n+col);
}

__kernel void gemm_affine_i8_f32_m4(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    const uint col=(__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x())*4;
    const uint row=__builtin_amdgcn_workgroup_id_y()*4, part=__builtin_amdgcn_workgroup_id_z();
    if (col>=n || row>=m) return;
    float4 accum[4];
    for (uint r=0;r<4;++r) accum[r]=(float4)(0.0f);
    const uint groups=k/16, begin=groups*part/splits, end=groups*(part+1)/splits;
    for (uint g=begin;g<end;++g) {
        const float4 scale=vload4(0,scales+(size_t)g*n+col);
        const float4 offset=offsets?vload4(0,offsets+(size_t)g*n+col):(float4)(0.0f);
        for (uint j=0;j<4;++j) {
            const uint4 word=vload4(0,q+(size_t)(g*4+j)*n+col);
            for (uint lane=0;lane<4;++lane) {
                const int4 code=as_int4(word << (24-lane*8)) >> 24;
                const float4 weight=convert_float4(code)*scale+offset;
                for (uint r=0;r<4;++r) if (row+r<m)
                    accum[r]=fma((float4)(a[(size_t)(row+r)*k+g*16+j*4+lane]),weight,accum[r]);
            }
        }
    }
    for (uint r=0;r<4;++r) if (row+r<m)
        vstore4(accum[r],0,out+((size_t)(row+r)*splits+part)*n+col);
}

// Exact tile widths share weight decoding without reading or writing padded rows.
static inline __attribute__((always_inline)) void affine_i8_tile(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits, uint tile_rows) {
    const uint col=(__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x())*4;
    const uint row=__builtin_amdgcn_workgroup_id_y()*tile_rows, part=__builtin_amdgcn_workgroup_id_z();
    if (col>=n || row>=m) return;
    float4 accum[8];
    for (uint r=0;r<tile_rows;++r) accum[r]=(float4)(0.0f);
    const uint groups=k/16, begin=groups*part/splits, end=groups*(part+1)/splits;
    for (uint g=begin;g<end;++g) {
        const float4 scale=vload4(0,scales+(size_t)g*n+col);
        const float4 offset=offsets?vload4(0,offsets+(size_t)g*n+col):(float4)(0.0f);
        for (uint j=0;j<4;++j) {
            const uint4 word=vload4(0,q+(size_t)(g*4+j)*n+col);
            for (uint lane=0;lane<4;++lane) {
                const int4 code=as_int4(word << (24-lane*8)) >> 24;
                const float4 weight=convert_float4(code)*scale+offset;
                for (uint r=0;r<tile_rows;++r)
                    accum[r]=fma((float4)(a[(size_t)(row+r)*k+g*16+j*4+lane]),weight,accum[r]);
            }
        }
    }
    for (uint r=0;r<tile_rows;++r)
        vstore4(accum[r],0,out+((size_t)(row+r)*splits+part)*n+col);
}

__kernel void gemm_affine_i8_f32_m5(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    affine_i8_tile(out, a, q, scales, offsets, m, n, k, splits, 5U);
}

__kernel void gemm_affine_i8_f32_m6(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    affine_i8_tile(out, a, q, scales, offsets, m, n, k, splits, 6U);
}

__kernel void gemm_affine_i8_f32_m7(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    affine_i8_tile(out, a, q, scales, offsets, m, n, k, splits, 7U);
}

__kernel void gemm_affine_i8_f32_m8(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    affine_i8_tile(out, a, q, scales, offsets, m, n, k, splits, 8U);
}

// Compact unsigned 4-bit (Q4_K exact, group32) affine GEMM: 0.75 B/weight vs 1.50 B/weight.
static inline __attribute__((always_inline)) void affine_u4_tile(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits, uint tile_rows, bool check_m) {
    const uint col = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    const uint row = __builtin_amdgcn_workgroup_id_y() * tile_rows;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (col >= n || row >= m) return;
    float4 accum[8];
    #pragma unroll
    for (uint r = 0U; r < tile_rows; ++r) accum[r] = (float4)(0.0f);
    const uint groups = k / 32U, begin = groups * part / splits, end = groups * (part + 1U) / splits;
    for (uint g = begin; g < end; ++g) {
        const float4 scale = vload4(0, scales + (size_t)g * n + col);
        const float4 offset = offsets ? vload4(0, offsets + (size_t)g * n + col) : (float4)(0.0f);
        #pragma clang loop unroll(disable)
        for (uint j = 0U; j < 4U; ++j) {
            const uint4 word = vload4(0, q + (size_t)(g * 4U + j) * n + col);
            #pragma clang loop unroll(disable)
            for (uint sub = 0U; sub < 2U; ++sub) {
                const uint4 w_sub = word >> (sub * 16U);
                const uint k_base = g * 32U + j * 8U + sub * 4U;
                #pragma unroll
                for (uint l = 0U; l < 4U; ++l) {
                    const uint4 code = (w_sub >> (l * 4U)) & (uint4)(15U);
                    const float4 weight = convert_float4(code) * scale + offset;
                    #pragma unroll
                    for (uint r = 0U; r < tile_rows; ++r) {
                        if (!check_m || row + r < m)
                            accum[r] = fma((float4)(a[(size_t)(row + r) * k + k_base + l]), weight, accum[r]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0U; r < tile_rows; ++r) {
        if (!check_m || row + r < m)
            vstore4(accum[r], 0, out + ((size_t)(row + r) * splits + part) * n + col);
    }
}

#define DEFINE_AFFINE_U4_KERNEL(SUFFIX, ROWS, CHECK_M) \
__kernel void gemm_affine_u4_f32_##SUFFIX(__global float *out, __global const float *a, \
    __global const uint *q, __global const float *scales, \
    __global const float *offsets, uint m, uint n, uint k, uint splits) { \
    affine_u4_tile(out, a, q, scales, offsets, m, n, k, splits, ROWS, CHECK_M); \
}
DEFINE_AFFINE_U4_KERNEL(m1, 1U, false)
DEFINE_AFFINE_U4_KERNEL(m2, 2U, false)
DEFINE_AFFINE_U4_KERNEL(m3, 3U, false)
DEFINE_AFFINE_U4_KERNEL(m4, 4U, false)
DEFINE_AFFINE_U4_KERNEL(m5, 5U, false)
DEFINE_AFFINE_U4_KERNEL(m6, 6U, false)
DEFINE_AFFINE_U4_KERNEL(m7, 7U, false)
DEFINE_AFFINE_U4_KERNEL(m8, 8U, false)
DEFINE_AFFINE_U4_KERNEL(m4_dyn, 4U, true)
#undef DEFINE_AFFINE_U4_KERNEL

// LDS-staged 16-row exact-FP32 Q4_K affine GEMM: avoids 4-way K-cache set thrashing
// across 16 activation rows and halves weight DRAM traffic for M % 16 == 0.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_u4_f32_m16(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint col = (__builtin_amdgcn_workgroup_id_x() * 256U + lid) * 4U;
    const uint row = __builtin_amdgcn_workgroup_id_y() * 16U;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (row >= m) return;
    const bool valid_col = (col < n);
    __local float lds_a[2][16U * 32U];
    const uint a_r = lid >> 4;
    const uint a_c = (lid & 15U) << 1;
    float4 accum[16];
    #pragma unroll
    for (uint r = 0U; r < 16U; ++r) accum[r] = (float4)(0.0f);
    const uint groups = k / 32U, begin = groups * part / splits, end = groups * (part + 1U) / splits;
    uint buf = 0U;
    for (uint g = begin; g < end; ++g) {
        *(__local float2 *)(&lds_a[buf][a_r * 32U + a_c]) =
            (row + a_r < m) ? vload2(0, a + (size_t)(row + a_r) * k + g * 32U + a_c) : (float2)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_col) {
            const float4 scale = vload4(0, scales + (size_t)g * n + col);
            const float4 offset = offsets ? vload4(0, offsets + (size_t)g * n + col) : (float4)(0.0f);
            #pragma clang loop unroll(disable)
            for (uint j = 0U; j < 4U; ++j) {
                const uint4 word = vload4(0, q + (size_t)(g * 4U + j) * n + col);
                #pragma clang loop unroll(disable)
                for (uint sub = 0U; sub < 2U; ++sub) {
                    const uint4 w_sub = word >> (sub * 16U);
                    const __local float *la_k = &lds_a[buf][j * 8U + sub * 4U];
                    #pragma clang loop unroll(disable)
                    for (uint l = 0U; l < 4U; ++l) {
                        const uint4 code = (w_sub >> (l * 4U)) & (uint4)(15U);
                        const float4 weight = convert_float4(code) * scale + offset;
                        #pragma unroll
                        for (uint r = 0U; r < 16U; ++r) {
                            accum[r] = fma((float4)(la_k[r * 32U + l]), weight, accum[r]);
                        }
                    }
                }
            }
        }
        buf ^= 1U;
    }
    if (valid_col) {
        #pragma unroll
        for (uint r = 0U; r < 16U; ++r) {
            if (row + r < m) {
                vstore4(accum[r], 0, out + ((size_t)(row + r) * splits + part) * n + col);
            }
        }
    }
}

// Compact 6-bit (Q6_K exact, group16) affine GEMM:
// block256=false: F32 scales (1.00 B/weight);
// block256=true: exact int8 sub-scales + F16 super-scale per 256 (0.82 B/weight, bit-identical).
static inline __attribute__((always_inline)) void affine_i6_tile(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits, uint tile_rows, bool check_m, const bool block256) {
    const uint col = (__builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x()) * 4U;
    const uint row = __builtin_amdgcn_workgroup_id_y() * tile_rows;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (col >= n || row >= m) return;
    float4 accum[8];
    #pragma unroll
    for (uint r = 0U; r < tile_rows; ++r) accum[r] = (float4)(0.0f);
    const uint groups = k / 16U, begin = groups * part / splits, end = groups * (part + 1U) / splits;
    __global const signed char *sub_s = (__global const signed char *)scales;
    __global const ushort *super_d = (__global const ushort *)offsets;
    float4 super_s = (float4)(1.0f);
    for (uint g = begin; g < end; ++g) {
        float4 scale;
        if (block256) {
            if (g == begin || (g & 15U) == 0U) {
                const ushort4 dh = *(__global const ushort4 *)(super_d + (size_t)(g >> 4) * n + col);
                super_s = (float4)((float)as_half(dh.x), (float)as_half(dh.y),
                                   (float)as_half(dh.z), (float)as_half(dh.w));
            }
            const uint sp = *(__global const uint *)(sub_s + (size_t)g * n + col);
            scale = convert_float4(as_char4(sp)) * super_s;
        } else {
            (void)offsets;
            scale = vload4(0, scales + (size_t)g * n + col);
        }
        const uint4 w2 = vload4(0, q + (size_t)(g * 3U + 2U) * n + col);
        #pragma clang loop unroll(disable)
        for (uint half_idx = 0U; half_idx < 2U; ++half_idx) {
            const uint4 w = vload4(0, q + (size_t)(g * 3U + half_idx) * n + col);
            const uint4 w2_half = w2 >> (half_idx * 16U);
            #pragma clang loop unroll(disable)
            for (uint sub = 0U; sub < 2U; ++sub) {
                const uint4 w_sub = w >> (sub * 16U);
                const uint4 w2_sub = w2_half >> (sub * 8U);
                const uint k_base = g * 16U + half_idx * 8U + sub * 4U;
                #pragma unroll
                for (uint l = 0U; l < 4U; ++l) {
                    const uint4 u = ((w_sub >> (l * 4U)) & (uint4)(15U)) | (((w2_sub >> (l * 2U)) & (uint4)(3U)) << 4U);
                    const float4 weight = convert_float4(convert_int4(u) - (int4)(32)) * scale;
                    #pragma unroll
                    for (uint r = 0U; r < tile_rows; ++r) {
                        if (!check_m || row + r < m)
                            accum[r] = fma((float4)(a[(size_t)(row + r) * k + k_base + l]), weight, accum[r]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0U; r < tile_rows; ++r) {
        if (!check_m || row + r < m)
            vstore4(accum[r], 0, out + ((size_t)(row + r) * splits + part) * n + col);
    }
}

#define DEFINE_AFFINE_I6_KERNEL(SUFFIX, ROWS, CHECK_M) \
__kernel void gemm_affine_i6_f32_##SUFFIX(__global float *out, __global const float *a, \
    __global const uint *q, __global const float *scales, \
    __global const float *offsets, uint m, uint n, uint k, uint splits) { \
    affine_i6_tile(out, a, q, scales, offsets, m, n, k, splits, ROWS, CHECK_M, false); \
}
DEFINE_AFFINE_I6_KERNEL(m1, 1U, false)
DEFINE_AFFINE_I6_KERNEL(m2, 2U, false)
DEFINE_AFFINE_I6_KERNEL(m3, 3U, false)
DEFINE_AFFINE_I6_KERNEL(m4, 4U, false)
DEFINE_AFFINE_I6_KERNEL(m5, 5U, false)
DEFINE_AFFINE_I6_KERNEL(m6, 6U, false)
DEFINE_AFFINE_I6_KERNEL(m7, 7U, false)
DEFINE_AFFINE_I6_KERNEL(m8, 8U, false)
DEFINE_AFFINE_I6_KERNEL(m4_dyn, 4U, true)
#undef DEFINE_AFFINE_I6_KERNEL

#define DEFINE_AFFINE_I6B_KERNEL(SUFFIX, ROWS) \
__kernel void gemm_affine_i6b_f32_##SUFFIX(__global float *out, __global const float *a, \
    __global const uint *q, __global const float *scales, \
    __global const float *offsets, uint m, uint n, uint k, uint splits) { \
    affine_i6_tile(out, a, q, scales, offsets, m, n, k, splits, ROWS, false, true); \
}
DEFINE_AFFINE_I6B_KERNEL(m1, 1U)
DEFINE_AFFINE_I6B_KERNEL(m2, 2U)
DEFINE_AFFINE_I6B_KERNEL(m3, 3U)
DEFINE_AFFINE_I6B_KERNEL(m4, 4U)
DEFINE_AFFINE_I6B_KERNEL(m5, 5U)
DEFINE_AFFINE_I6B_KERNEL(m6, 6U)
DEFINE_AFFINE_I6B_KERNEL(m7, 7U)
DEFINE_AFFINE_I6B_KERNEL(m8, 8U)
#undef DEFINE_AFFINE_I6B_KERNEL

// LDS-staged 16-row exact-FP32 Q6_K affine GEMM core.
static inline __attribute__((always_inline))
void affine_i6_m16_core(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits,
    __local float *lds_a, const bool block256) {
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint col = (__builtin_amdgcn_workgroup_id_x() * 256U + lid) * 4U;
    const uint row = __builtin_amdgcn_workgroup_id_y() * 16U;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (row >= m) return;
    const bool valid_col = (col < n);
    const uint a_r = lid >> 4;
    const uint a_c = lid & 15U;
    float4 accum[16];
    #pragma unroll
    for (uint r = 0U; r < 16U; ++r) accum[r] = (float4)(0.0f);
    const uint groups = k / 16U, begin = groups * part / splits, end = groups * (part + 1U) / splits;
    __global const signed char *sub_s = (__global const signed char *)scales;
    __global const ushort *super_d = (__global const ushort *)offsets;
    float4 super_s = (float4)(1.0f);
    uint buf = 0U;
    for (uint g = begin; g < end; ++g) {
        __local float *lds_cur = lds_a + buf * 256U;
        lds_cur[a_r * 16U + a_c] = (row + a_r < m) ? a[(size_t)(row + a_r) * k + g * 16U + a_c] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_col) {
            float4 scale;
            if (block256) {
                if (g == begin || (g & 15U) == 0U) {
                    const ushort4 dh = *(__global const ushort4 *)(super_d + (size_t)(g >> 4) * n + col);
                    super_s = (float4)((float)as_half(dh.x), (float)as_half(dh.y),
                                       (float)as_half(dh.z), (float)as_half(dh.w));
                }
                const uint sp = *(__global const uint *)(sub_s + (size_t)g * n + col);
                scale = convert_float4(as_char4(sp)) * super_s;
            } else {
                (void)offsets;
                scale = vload4(0, scales + (size_t)g * n + col);
            }
            const uint4 w2 = vload4(0, q + (size_t)(g * 3U + 2U) * n + col);
            #pragma clang loop unroll(disable)
            for (uint half_idx = 0U; half_idx < 2U; ++half_idx) {
                const uint4 w = vload4(0, q + (size_t)(g * 3U + half_idx) * n + col);
                const uint4 w2_half = w2 >> (half_idx * 16U);
                #pragma clang loop unroll(disable)
                for (uint sub = 0U; sub < 2U; ++sub) {
                    const uint4 w_sub = w >> (sub * 16U);
                    const uint4 w2_sub = w2_half >> (sub * 8U);
                    const __local float *la_k = &lds_cur[half_idx * 8U + sub * 4U];
                    #pragma clang loop unroll(disable)
                    for (uint l = 0U; l < 4U; ++l) {
                        const uint4 u = ((w_sub >> (l * 4U)) & (uint4)(15U)) |
                                        (((w2_sub >> (l * 2U)) & (uint4)(3U)) << 4U);
                        const float4 weight = convert_float4(convert_int4(u) - (int4)(32)) * scale;
                        #pragma unroll
                        for (uint r = 0U; r < 16U; ++r) {
                            accum[r] = fma((float4)(la_k[r * 16U + l]), weight, accum[r]);
                        }
                    }
                }
            }
        }
        buf ^= 1U;
    }
    if (valid_col) {
        #pragma unroll
        for (uint r = 0U; r < 16U; ++r) {
            if (row + r < m) {
                vstore4(accum[r], 0, out + ((size_t)(row + r) * splits + part) * n + col);
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_i6_f32_m16(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local float lds_a[2U * 256U];
    affine_i6_m16_core(out, a, q, scales, offsets, m, n, k, splits, lds_a, false);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_i6b_f32_m16(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local float lds_a[2U * 256U];
    affine_i6_m16_core(out, a, q, scales, offsets, m, n, k, splits, lds_a, true);
}

// Ozaki-2 (FP16 hi+lo activation split, 22-bit mantissa -> ~1e-6 accuracy) RDNA3 WMMA
// 16x128 kernels for exact-FP32 affine u4 (Q4_K) and i6b (Q6_K block256) GEMM (M >= 9).
static inline __attribute__((always_inline)) uint4 mf_unpack_u4_word_u4(uint word) {
    const uint ev = word & 0x0F0F0F0FU;
    const uint od = (word >> 4U) & 0x0F0F0F0FU;
    const mf_f16x2 bias = (mf_f16x2)((_Float16)(-1024.0f), (_Float16)(-1024.0f));
    const uint p0 = __builtin_amdgcn_perm(od, ev, 0x0C040C00U) | 0x64006400U;
    const uint p1 = __builtin_amdgcn_perm(od, ev, 0x0C050C01U) | 0x64006400U;
    const uint p2 = __builtin_amdgcn_perm(od, ev, 0x0C060C02U) | 0x64006400U;
    const uint p3 = __builtin_amdgcn_perm(od, ev, 0x0C070C03U) | 0x64006400U;
    return (uint4)(
        mf_f16x2_to_u32(mf_u32_to_f16x2(p0) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p1) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p2) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p3) + bias));
}

static inline __attribute__((always_inline)) uint4 mf_unpack_i6_word_u4(uint w_lo, uint h16) {
    const uint ev = w_lo & 0x0F0F0F0FU;
    const uint od = (w_lo >> 4U) & 0x0F0F0F0FU;
    const mf_f16x2 bias = (mf_f16x2)((_Float16)(-1056.0f), (_Float16)(-1056.0f));
    const uint h1 = h16 >> 4U;
    const uint h2 = h16 >> 8U;
    const uint h3 = h16 >> 12U;
    const uint p0 = __builtin_amdgcn_perm(od, ev, 0x0C040C00U) | ((h16 & 3U) << 4U) | ((h16 & 12U) << 18U) | 0x64006400U;
    const uint p1 = __builtin_amdgcn_perm(od, ev, 0x0C050C01U) | ((h1 & 3U) << 4U) | ((h1 & 12U) << 18U) | 0x64006400U;
    const uint p2 = __builtin_amdgcn_perm(od, ev, 0x0C060C02U) | ((h2 & 3U) << 4U) | ((h2 & 12U) << 18U) | 0x64006400U;
    const uint p3 = __builtin_amdgcn_perm(od, ev, 0x0C070C03U) | ((h3 & 3U) << 4U) | ((h3 & 12U) << 18U) | 0x64006400U;
    return (uint4)(
        mf_f16x2_to_u32(mf_u32_to_f16x2(p0) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p1) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p2) + bias),
        mf_f16x2_to_u32(mf_u32_to_f16x2(p3) + bias));
}

static inline __attribute__((always_inline))
mf_f16x2 mf_unpack_u4_pair_f16x2(uint word, uint shift) {
    const uint w = word >> shift;
    const uint bits = ((w & 0x0000000FU) | ((w & 0x000000F0U) << 12)) | 0x64006400U;
    return mf_u32_to_f16x2(bits) + (mf_f16x2)((_Float16)(-1024.0f), (_Float16)(-1024.0f));
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_u4_wmma16(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local short lds_ah[16U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_al[16U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));
    __local float lds_asum[16U];

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 16U;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || part >= splits) return;

    const uint groups = k / 32U;
    const uint begin = (groups * part) / splits;
    const uint end = (groups * (part + 1U)) / splits;
    if (begin >= end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint b_sub_col = lane & 15U;
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + b_sub_col, 0U);
    const uint out_col = block_col + warp_n + b_sub_col;
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint row_base = block_row + ((lane < 16U) ? 0U : 8U);

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15U) << 1;
    const bool a_valid = (block_row + a_r < m);
    const ulong a_base = (ulong)(block_row + a_r) * (ulong)k + (ulong)a_c;

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);
    const uint b_wr_off1 = mf_lds_b_swz_off(sub_col + 1U, k_word);
    const ulong n_ul = (ulong)n;

    float8 acc = (float8)(0.0f);

    float2 av = a_valid ? vload2(0, a + a_base + (ulong)(begin * 32U)) : (float2)(0.0f);
    uint2 val = *(__global const uint2 *)(q + (ulong)(begin * 4U + k_word) * n_ul + (ulong)cur_col);
    float sc = (lane < 16U) ? scales[(ulong)begin * n_ul + (ulong)out_col] : 0.0f;
    float off = (offsets && lane < 16U) ? offsets[(ulong)begin * n_ul + (ulong)out_col] : 0.0f;

    for (uint g = begin; g < end; ++g) {
        {
            const _Float16 h0 = (_Float16)av.x;
            const _Float16 h1 = (_Float16)av.y;
            const _Float16 l0 = (_Float16)(av.x - (float)h0);
            const _Float16 l1 = (_Float16)(av.y - (float)h1);
            lds_ah[a_r * LDS_A_STRIDE_128 + a_c + 0U] = as_short(h0);
            lds_ah[a_r * LDS_A_STRIDE_128 + a_c + 1U] = as_short(h1);
            lds_al[a_r * LDS_A_STRIDE_128 + a_c + 0U] = as_short(l0);
            lds_al[a_r * LDS_A_STRIDE_128 + a_c + 1U] = as_short(l1);
            if (offsets != 0) {
                const float s = mf_half_wave_sum_f32(av.x + av.y);
                if ((lane & 15U) == 0U) lds_asum[a_r] = s;
            }
        }
        {
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_u4_word_u4(val.x);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_u4_word_u4(val.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sc_cur = mf_broadcast_lo16_f32(sc, lane);
        const float off_cur = offsets ? mf_broadcast_lo16_f32(off, lane) : 0.0f;
        const uint next_g = g + 1U;
        if (next_g < end) {
            if (a_valid) av = vload2(0, a + a_base + (ulong)(next_g * 32U));
            val = *(__global const uint2 *)(q + (ulong)(next_g * 4U + k_word) * n_ul + (ulong)cur_col);
            if (lane < 16U) {
                sc = scales[(ulong)next_g * n_ul + (ulong)out_col];
                if (offsets != 0) off = offsets[(ulong)next_g * n_ul + (ulong)out_col];
            }
        }

        {
            float8 tile_acc;
            const short16 ah0 = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            const short16 al0 = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            const short16 b0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile_acc) : "v"(ah0), "v"(b0));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile_acc) : "v"(al0), "v"(b0));

            const short16 ah1 = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            const short16 al1 = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            const short16 b1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile_acc) : "v"(ah1), "v"(b1));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile_acc) : "v"(al1), "v"(b1));

            acc = fma(tile_acc, (float8)(sc_cur), acc);
            if (offsets != 0) {
                const uint r0 = (lane < 16U) ? 0U : 8U;
                #pragma unroll
                for (uint e = 0U; e < 8U; ++e) {
                    acc[e] = fma(lds_asum[r0 + e], off_cur, acc[e]);
                }
            }
        }
        if (next_g < end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row_base < m && out_col < n) {
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            if (row_base + e < m) {
                out[((size_t)(row_base + e) * splits + part) * n_ul + (ulong)out_col] = acc[e];
            }
        }
    }
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_i6b_wmma16(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local short lds_ah[16U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_al[16U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 16U;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || part >= splits) return;

    const uint pairs = k / 32U;
    const uint begin = (pairs * part) / splits;
    const uint end = (pairs * (part + 1U)) / splits;
    if (begin >= end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint b_sub_col = lane & 15U;
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + b_sub_col, 0U);
    const uint out_col = block_col + warp_n + b_sub_col;
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint row_base = block_row + ((lane < 16U) ? 0U : 8U);

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15U) << 1;
    const bool a_valid = (block_row + a_r < m);
    const ulong a_base = (ulong)(block_row + a_r) * (ulong)k + (ulong)a_c;

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint g_half = (tid >> 6) & 1U;
    const uint is_hi = tid >> 7;
    const uint chunk = (g_half << 1) | is_hi;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, chunk);
    const uint b_wr_off1 = mf_lds_b_swz_off(sub_col + 1U, chunk);
    const uint w2_shift = is_hi * 16U;
    const ulong n_ul = (ulong)n;

    __global const signed char *sub_s = (__global const signed char *)scales;
    __global const ushort *super_d = (__global const ushort *)offsets;

    float8 acc = (float8)(0.0f);

    float2 av = a_valid ? vload2(0, a + a_base + (ulong)(begin * 32U)) : (float2)(0.0f);
    const uint g0_init = begin * 2U + g_half;
    uint2 w_lo = *(__global const uint2 *)(q + (ulong)(g0_init * 3U + is_hi) * n_ul + (ulong)cur_col);
    uint2 w_hi = *(__global const uint2 *)(q + (ulong)(g0_init * 3U + 2U) * n_ul + (ulong)cur_col);
    ushort super_h = 0U;
    signed char sub0_raw = 0, sub1_raw = 0;
    if (lane < 16U) {
        super_h = super_d[(ulong)(begin >> 3) * n_ul + (ulong)out_col];
        sub0_raw = sub_s[(ulong)(begin * 2U + 0U) * n_ul + (ulong)out_col];
        sub1_raw = sub_s[(ulong)(begin * 2U + 1U) * n_ul + (ulong)out_col];
    }

    for (uint t = begin; t < end; ++t) {
        {
            const _Float16 h0 = (_Float16)av.x;
            const _Float16 h1 = (_Float16)av.y;
            const _Float16 l0 = (_Float16)(av.x - (float)h0);
            const _Float16 l1 = (_Float16)(av.y - (float)h1);
            lds_ah[a_r * LDS_A_STRIDE_128 + a_c + 0U] = as_short(h0);
            lds_ah[a_r * LDS_A_STRIDE_128 + a_c + 1U] = as_short(h1);
            lds_al[a_r * LDS_A_STRIDE_128 + a_c + 0U] = as_short(l0);
            lds_al[a_r * LDS_A_STRIDE_128 + a_c + 1U] = as_short(l1);
        }
        {
            const uint hx = w_hi.x >> w2_shift;
            const uint hy = w_hi.y >> w2_shift;
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_i6_word_u4(w_lo.x, hx);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_i6_word_u4(w_lo.y, hy);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sup_f = (float)as_half(super_h);
        const float s0_cur = mf_broadcast_lo16_f32((float)sub0_raw * sup_f, lane);
        const float s1_cur = mf_broadcast_lo16_f32((float)sub1_raw * sup_f, lane);
        const uint next_t = t + 1U;
        if (next_t < end) {
            if (a_valid) av = vload2(0, a + a_base + (ulong)(next_t * 32U));
            const uint gn = next_t * 2U + g_half;
            w_lo = *(__global const uint2 *)(q + (ulong)(gn * 3U + is_hi) * n_ul + (ulong)cur_col);
            w_hi = *(__global const uint2 *)(q + (ulong)(gn * 3U + 2U) * n_ul + (ulong)cur_col);
            if (lane < 16U) {
                if ((next_t & 7U) == 0U) {
                    super_h = super_d[(ulong)(next_t >> 3) * n_ul + (ulong)out_col];
                }
                sub0_raw = sub_s[(ulong)(next_t * 2U + 0U) * n_ul + (ulong)out_col];
                sub1_raw = sub_s[(ulong)(next_t * 2U + 1U) * n_ul + (ulong)out_col];
            }
        }

        {
            float8 tile0;
            const short16 ah0 = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            const short16 al0 = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 0U]);
            const short16 b0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile0) : "v"(ah0), "v"(b0));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile0) : "v"(al0), "v"(b0));
            acc = fma(tile0, (float8)(s0_cur), acc);

            float8 tile1;
            const short16 ah1 = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            const short16 al1 = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 16U]);
            const short16 b1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(tile1) : "v"(ah1), "v"(b1));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(tile1) : "v"(al1), "v"(b1));
            acc = fma(tile1, (float8)(s1_cur), acc);
        }
        if (next_t < end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row_base < m && out_col < n) {
        #pragma unroll
        for (uint e = 0U; e < 8U; ++e) {
            if (row_base + e < m) {
                out[((size_t)(row_base + e) * splits + part) * n_ul + (ulong)out_col] = acc[e];
            }
        }
    }
}

// Single-pass 32x128 Ozaki-2 WMMA for affine_u4 (M > 16): halves weight traffic vs wmma16.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_u4_wmma32(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local short lds_ah[32U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_al[32U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));
    __local float lds_asum[32U];

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 32U;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || part >= splits) return;

    const uint groups = k / 32U;
    const uint begin = (groups * part) / splits;
    const uint end = (groups * (part + 1U)) / splits;
    if (begin >= end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint b_sub_col = lane & 15U;
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + b_sub_col, 0U);
    const uint out_col = block_col + warp_n + b_sub_col;
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint row_base0 = block_row + ((lane < 16U) ? 0U : 8U);

    const uint a_r = tid >> 3;
    const uint a_c = (tid & 7U) << 2;
    const bool a_valid = (block_row + a_r < m);
    const ulong a_base = (ulong)(block_row + a_r) * (ulong)k + (ulong)a_c;

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);
    const uint b_wr_off1 = mf_lds_b_swz_off(sub_col + 1U, k_word);
    const ulong n_ul = (ulong)n;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);

    float4 av = a_valid ? vload4(0, a + a_base + (ulong)(begin * 32U)) : (float4)(0.0f);
    uint2 val = *(__global const uint2 *)(q + (ulong)(begin * 4U + k_word) * n_ul + (ulong)cur_col);
    float sc = (lane < 16U) ? scales[(ulong)begin * n_ul + (ulong)out_col] : 0.0f;
    float off = (offsets && lane < 16U) ? offsets[(ulong)begin * n_ul + (ulong)out_col] : 0.0f;

    for (uint g = begin; g < end; ++g) {
        {
            const _Float16 h0 = (_Float16)av.x, h1 = (_Float16)av.y;
            const _Float16 h2 = (_Float16)av.z, h3 = (_Float16)av.w;
            const _Float16 l0 = (_Float16)(av.x - (float)h0), l1 = (_Float16)(av.y - (float)h1);
            const _Float16 l2 = (_Float16)(av.z - (float)h2), l3 = (_Float16)(av.w - (float)h3);
            const uint dst_a = a_r * LDS_A_STRIDE_128 + a_c;
            *(__local short4 *)(&lds_ah[dst_a]) = (short4)(as_short(h0), as_short(h1), as_short(h2), as_short(h3));
            *(__local short4 *)(&lds_al[dst_a]) = (short4)(as_short(l0), as_short(l1), as_short(l2), as_short(l3));
            if (offsets != 0) {
                float s = (av.x + av.y) + (av.z + av.w);
                s += as_float(__builtin_amdgcn_mov_dpp(as_int(s), 0xB1, 0xF, 0xF, true));
                s += as_float(__builtin_amdgcn_mov_dpp(as_int(s), 0x4E, 0xF, 0xF, true));
                s += as_float(__builtin_amdgcn_mov_dpp(as_int(s), 0x141, 0xF, 0xF, true));
                if ((lane & 7U) == 0U) lds_asum[a_r] = s;
            }
        }
        {
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_u4_word_u4(val.x);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_u4_word_u4(val.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sc_cur = mf_broadcast_lo16_f32(sc, lane);
        const float off_cur = offsets ? mf_broadcast_lo16_f32(off, lane) : 0.0f;
        const uint next_g = g + 1U;
        if (next_g < end) {
            if (a_valid) av = vload4(0, a + a_base + (ulong)(next_g * 32U));
            val = *(__global const uint2 *)(q + (ulong)(next_g * 4U + k_word) * n_ul + (ulong)cur_col);
            if (lane < 16U) {
                sc = scales[(ulong)next_g * n_ul + (ulong)out_col];
                if (offsets != 0) off = offsets[(ulong)next_g * n_ul + (ulong)out_col];
            }
        }

        {
            float8 t0, t1;
            {
                const short16 b0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
                const short16 ah0 = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 0U]);
                const short16 ah1 = *(__local const short16 *)(&lds_ah[(16U + a_sub_row) * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(ah0), "v"(b0));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t1) : "v"(ah1), "v"(b0));
                const short16 al0 = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 0U]);
                const short16 al1 = *(__local const short16 *)(&lds_al[(16U + a_sub_row) * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(al0), "v"(b0));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t1) : "v"(al1), "v"(b0));
            }
            {
                const short16 b1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
                const short16 ah0 = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 16U]);
                const short16 ah1 = *(__local const short16 *)(&lds_ah[(16U + a_sub_row) * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(ah0), "v"(b1));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t1) : "v"(ah1), "v"(b1));
                const short16 al0 = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 16U]);
                const short16 al1 = *(__local const short16 *)(&lds_al[(16U + a_sub_row) * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(al0), "v"(b1));
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t1) : "v"(al1), "v"(b1));
            }
            acc0 = fma(t0, (float8)(sc_cur), acc0);
            acc1 = fma(t1, (float8)(sc_cur), acc1);
        }
        if (offsets != 0) {
            const uint r0 = (lane < 16U) ? 0U : 8U;
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                acc0[e] = fma(lds_asum[r0 + e], off_cur, acc0[e]);
                acc1[e] = fma(lds_asum[16U + r0 + e], off_cur, acc1[e]);
            }
        }
        if (next_g < end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (out_col < n) {
        if (row_base0 < m) {
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                if (row_base0 + e < m) {
                    out[((size_t)(row_base0 + e) * splits + part) * n_ul + (ulong)out_col] = acc0[e];
                }
            }
        }
        const uint row_base1 = row_base0 + 16U;
        if (row_base1 < m) {
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                if (row_base1 + e < m) {
                    out[((size_t)(row_base1 + e) * splits + part) * n_ul + (ulong)out_col] = acc1[e];
                }
            }
        }
    }
}

// Single-pass 32x128 Ozaki-2 WMMA for affine_i6b (M > 16): halves output.weight traffic vs wmma16.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_i6b_wmma32(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local short lds_ah[32U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_al[32U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN128;
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * 32U;
    const uint part = __builtin_amdgcn_workgroup_id_z();
    if (block_col >= n || block_row >= m || part >= splits) return;

    const uint pairs = k / 32U;
    const uint begin = (pairs * part) / splits;
    const uint end = (pairs * (part + 1U)) / splits;
    if (begin >= end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint b_sub_col = lane & 15U;
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + b_sub_col, 0U);
    const uint out_col = block_col + warp_n + b_sub_col;
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint row_base0 = block_row + ((lane < 16U) ? 0U : 8U);

    const uint a_r = tid >> 3;
    const uint a_c = (tid & 7U) << 2;
    const bool a_valid = (block_row + a_r < m);
    const ulong n_ul = (ulong)n;
    const ulong q_step = (ulong)6U * n_ul;

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint g_half = (tid >> 6) & 1U;
    const uint is_hi = tid >> 7;
    const uint chunk = (g_half << 1) | is_hi;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, chunk);
    const uint b_wr_off1 = mf_lds_b_swz_off(sub_col + 1U, chunk);
    const uint w2_shift = is_hi * 16U;

    const __global float *a_ptr = a + (ulong)(block_row + a_r) * (ulong)k + (ulong)(begin * 32U + a_c);
    const uint g0_init = begin * 2U + g_half;
    const __global uint *q_lo_ptr = q + (ulong)(g0_init * 3U + is_hi) * n_ul + (ulong)cur_col;
    const __global uint *q_hi_ptr = q + (ulong)(g0_init * 3U + 2U) * n_ul + (ulong)cur_col;
    const __global signed char *sub_ptr = (__global const signed char *)scales + (ulong)(begin * 2U) * n_ul + (ulong)out_col;
    __global const ushort *super_d = (__global const ushort *)offsets;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);

    float4 av = a_valid ? vload4(0, a_ptr) : (float4)(0.0f);
    uint2 w_lo = *(__global const uint2 *)q_lo_ptr;
    uint2 w_hi = *(__global const uint2 *)q_hi_ptr;
    ushort super_h = 0U;
    signed char sub0_raw = 0, sub1_raw = 0;
    if (lane < 16U) {
        super_h = super_d[(ulong)(begin >> 3) * n_ul + (ulong)out_col];
        sub0_raw = sub_ptr[0];
        sub1_raw = sub_ptr[n_ul];
    }

    for (uint t = begin; t < end; ++t) {
        {
            const _Float16 h0 = (_Float16)av.x, h1 = (_Float16)av.y;
            const _Float16 h2 = (_Float16)av.z, h3 = (_Float16)av.w;
            const _Float16 l0 = (_Float16)(av.x - (float)h0), l1 = (_Float16)(av.y - (float)h1);
            const _Float16 l2 = (_Float16)(av.z - (float)h2), l3 = (_Float16)(av.w - (float)h3);
            const uint dst_a = a_r * LDS_A_STRIDE_128 + a_c;
            *(__local short4 *)(&lds_ah[dst_a]) = (short4)(as_short(h0), as_short(h1), as_short(h2), as_short(h3));
            *(__local short4 *)(&lds_al[dst_a]) = (short4)(as_short(l0), as_short(l1), as_short(l2), as_short(l3));
        }
        {
            const uint hx = w_hi.x >> w2_shift;
            const uint hy = w_hi.y >> w2_shift;
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_i6_word_u4(w_lo.x, hx);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_i6_word_u4(w_lo.y, hy);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sup_f = (float)as_half(super_h);
        const float s0_cur = mf_broadcast_lo16_f32((float)sub0_raw * sup_f, lane);
        const float s1_cur = mf_broadcast_lo16_f32((float)sub1_raw * sup_f, lane);
        const uint next_t = t + 1U;
        if (next_t < end) {
            a_ptr += 32U;
            if (a_valid) av = vload4(0, a_ptr);
            q_lo_ptr += q_step;
            q_hi_ptr += q_step;
            w_lo = *(__global const uint2 *)q_lo_ptr;
            w_hi = *(__global const uint2 *)q_hi_ptr;
            if (lane < 16U) {
                if ((next_t & 7U) == 0U) {
                    super_h = super_d[(ulong)(next_t >> 3) * n_ul + (ulong)out_col];
                }
                sub_ptr += (ulong)2U * n_ul;
                sub0_raw = sub_ptr[0];
                sub1_raw = sub_ptr[n_ul];
            }
        }

        {
            const short16 b0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            {
                float8 t;
                short16 af = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t) : "v"(af), "v"(b0));
                af = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t) : "v"(af), "v"(b0));
                acc0 = fma(t, (float8)(s0_cur), acc0);
            }
            {
                float8 t;
                short16 af = *(__local const short16 *)(&lds_ah[(16U + a_sub_row) * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t) : "v"(af), "v"(b0));
                af = *(__local const short16 *)(&lds_al[(16U + a_sub_row) * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t) : "v"(af), "v"(b0));
                acc1 = fma(t, (float8)(s0_cur), acc1);
            }
        }
        {
            const short16 b1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            {
                float8 t;
                short16 af = *(__local const short16 *)(&lds_ah[a_sub_row * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t) : "v"(af), "v"(b1));
                af = *(__local const short16 *)(&lds_al[a_sub_row * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t) : "v"(af), "v"(b1));
                acc0 = fma(t, (float8)(s1_cur), acc0);
            }
            {
                float8 t;
                short16 af = *(__local const short16 *)(&lds_ah[(16U + a_sub_row) * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t) : "v"(af), "v"(b1));
                af = *(__local const short16 *)(&lds_al[(16U + a_sub_row) * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t) : "v"(af), "v"(b1));
                acc1 = fma(t, (float8)(s1_cur), acc1);
            }
        }
        if (next_t < end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (out_col < n) {
        if (row_base0 < m) {
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                if (row_base0 + e < m) {
                    out[((size_t)(row_base0 + e) * splits + part) * n_ul + (ulong)out_col] = acc0[e];
                }
            }
        }
        const uint row_base1 = row_base0 + 16U;
        if (row_base1 < m) {
            #pragma unroll
            for (uint e = 0U; e < 8U; ++e) {
                if (row_base1 + e < m) {
                    out[((size_t)(row_base1 + e) * splits + part) * n_ul + (ulong)out_col] = acc1[e];
                }
            }
        }
    }
}

// Single-pass 64x128 Ozaki-2 WMMA for affine_u4 (M > 32): 1x8 balanced warps (64x16/warp),
// halves lds_b reads vs 2x4, adaptive 2D L2 swizzle, <= 120 VGPR (3 WG/CU = 24 waves/CU).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_u4_wmma64(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local short lds_a[2U][64U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));
    __local float lds_asum[64U];

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint part = __builtin_amdgcn_workgroup_id_z();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = (m + 63U) / 64U;
    uint wg_x = raw_wg_x;
    uint wg_y = raw_wg_y;
    if (splits == 1U && num_wg_y >= 2U && num_wg_x > 1U) {
        const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
        const uint TILE_X = (k > n) ? ((num_wg_x < 4U) ? num_wg_x : 4U)
                                    : ((num_wg_x < 16U) ? num_wg_x : 16U);
        const uint full_stripes = num_wg_x / TILE_X;
        const uint rem_x = num_wg_x - full_stripes * TILE_X;
        const uint full_slots = full_stripes * TILE_X * num_wg_y;
        if (linear_wg < full_slots) {
            const uint stripe = linear_wg / (TILE_X * num_wg_y);
            const uint in_s = linear_wg - stripe * (TILE_X * num_wg_y);
            wg_x = stripe * TILE_X + (in_s % TILE_X);
            wg_y = in_s / TILE_X;
        } else {
            const uint lin2 = linear_wg - full_slots;
            wg_x = full_stripes * TILE_X + (lin2 % rem_x);
            wg_y = lin2 / rem_x;
        }
    }
    const uint block_col = wg_x * BN128;
    const uint block_row = wg_y * 64U;
    if (block_col >= n || block_row >= m || part >= splits) return;

    const uint groups = k / 32U;
    const uint begin = (groups * part) / splits;
    const uint end = (groups * (part + 1U)) / splits;
    if (begin >= end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint b_sub_col = lane & 15U;
    const uint out_col = block_col + warp_n + b_sub_col;
    const bool has_row3 = (block_row + 48U < m);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_rd_base = mf_lds_b_swz_off(warp_n + b_sub_col, 0U);

    const uint a_r0 = tid >> 3;
    const uint a_r1 = a_r0 + 32U;
    const uint a_c = (tid & 7U) << 2;
    const bool a_valid0 = (block_row + a_r0 < m);
    const bool a_valid1 = (block_row + a_r1 < m);
    const ulong n_ul = (ulong)n;
    const ulong q_step = (ulong)4U * n_ul;
    const ulong a_half_step = (ulong)32U * (ulong)k;

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint k_word = tid >> 6;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, k_word);

    const __global float *a_ptr0 = a + (ulong)(block_row + a_r0) * (ulong)k + (ulong)(begin * 32U + a_c);
    const __global uint *q_ptr = q + (ulong)(begin * 4U + k_word) * n_ul + (ulong)cur_col;
    const __global float *sc_blk = scales + (ulong)begin * n_ul + (ulong)block_col;
    const __global float *off_blk = (offsets != 0) ? (offsets + (ulong)begin * n_ul + (ulong)block_col) : 0;
    const uint col_in_blk = warp_n + b_sub_col;

    float8 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (float8)(0.0f);

    float4 av0 = a_valid0 ? vload4(0, a_ptr0) : (float4)(0.0f);
    float4 av1 = a_valid1 ? vload4(0, a_ptr0 + a_half_step) : (float4)(0.0f);
    uint2 val = *(__global const uint2 *)q_ptr;
    float sc = (lane < 16U && out_col < n) ? sc_blk[col_in_blk] : 0.0f;
    float off = (off_blk != 0 && lane < 16U && out_col < n) ? off_blk[col_in_blk] : 0.0f;

    for (uint g = begin; g < end; ++g) {
        {
            const _Float16 h0 = (_Float16)av0.x, h1 = (_Float16)av0.y;
            const _Float16 h2 = (_Float16)av0.z, h3 = (_Float16)av0.w;
            const _Float16 l0 = (_Float16)(av0.x - (float)h0), l1 = (_Float16)(av0.y - (float)h1);
            const _Float16 l2 = (_Float16)(av0.z - (float)h2), l3 = (_Float16)(av0.w - (float)h3);
            const uint dst_a0 = a_r0 * LDS_A_STRIDE_128 + a_c;
            *(__local short4 *)(&lds_a[0][dst_a0]) = (short4)(as_short(h0), as_short(h1), as_short(h2), as_short(h3));
            *(__local short4 *)(&lds_a[1][dst_a0]) = (short4)(as_short(l0), as_short(l1), as_short(l2), as_short(l3));

            const _Float16 g0 = (_Float16)av1.x, g1 = (_Float16)av1.y;
            const _Float16 g2 = (_Float16)av1.z, g3 = (_Float16)av1.w;
            const _Float16 m0 = (_Float16)(av1.x - (float)g0), m1 = (_Float16)(av1.y - (float)g1);
            const _Float16 m2 = (_Float16)(av1.z - (float)g2), m3 = (_Float16)(av1.w - (float)g3);
            const uint dst_a1 = a_r1 * LDS_A_STRIDE_128 + a_c;
            *(__local short4 *)(&lds_a[0][dst_a1]) = (short4)(as_short(g0), as_short(g1), as_short(g2), as_short(g3));
            *(__local short4 *)(&lds_a[1][dst_a1]) = (short4)(as_short(m0), as_short(m1), as_short(m2), as_short(m3));

            if (offsets != 0) {
                float s0 = (av0.x + av0.y) + (av0.z + av0.w);
                s0 += as_float(__builtin_amdgcn_mov_dpp(as_int(s0), 0xB1, 0xF, 0xF, true));
                s0 += as_float(__builtin_amdgcn_mov_dpp(as_int(s0), 0x4E, 0xF, 0xF, true));
                s0 += as_float(__builtin_amdgcn_mov_dpp(as_int(s0), 0x141, 0xF, 0xF, true));
                float s1 = (av1.x + av1.y) + (av1.z + av1.w);
                s1 += as_float(__builtin_amdgcn_mov_dpp(as_int(s1), 0xB1, 0xF, 0xF, true));
                s1 += as_float(__builtin_amdgcn_mov_dpp(as_int(s1), 0x4E, 0xF, 0xF, true));
                s1 += as_float(__builtin_amdgcn_mov_dpp(as_int(s1), 0x141, 0xF, 0xF, true));
                if ((lane & 7U) == 0U) {
                    lds_asum[a_r0] = s0;
                    lds_asum[a_r1] = s1;
                }
            }
        }
        {
            const uint b_wr_off1 = (b_wr_off0 + 64U) ^ 16U;
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_u4_word_u4(val.x);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_u4_word_u4(val.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sc_cur = mf_broadcast_lo16_f32(sc, lane);
        const float off_cur = (off_blk != 0) ? mf_broadcast_lo16_f32(off, lane) : 0.0f;
        const uint next_g = g + 1U;
        if (next_g < end) {
            a_ptr0 += 32U;
            if (a_valid0) av0 = vload4(0, a_ptr0);
            if (a_valid1) av1 = vload4(0, a_ptr0 + a_half_step);
            q_ptr += q_step;
            val = *(__global const uint2 *)q_ptr;
            sc_blk += n_ul;
            if (off_blk != 0) off_blk += n_ul;
            if (lane < 16U && out_col < n) {
                sc = sc_blk[col_in_blk];
                if (off_blk != 0) off = off_blk[col_in_blk];
            }
        }

        {
            const short16 b0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                float8 t0;
                const uint r = i * 16U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b0));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b0));
                acc[i] = fma(t0, (float8)(sc_cur), acc[i]);
            }
            if (has_row3) {
                float8 t0;
                const uint r = 48U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b0));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b0));
                acc[3] = fma(t0, (float8)(sc_cur), acc[3]);
            }
        }
        {
            const short16 b1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                float8 t0;
                const uint r = i * 16U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b1));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b1));
                acc[i] = fma(t0, (float8)(sc_cur), acc[i]);
            }
            if (has_row3) {
                float8 t0;
                const uint r = 48U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b1));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b1));
                acc[3] = fma(t0, (float8)(sc_cur), acc[3]);
            }
        }
        if (offsets != 0) {
            const uint r0 = (lane < 16U) ? 0U : 8U;
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                #pragma unroll
                for (uint e = 0U; e < 8U; ++e) {
                    acc[i][e] = fma(lds_asum[i * 16U + r0 + e], off_cur, acc[i][e]);
                }
            }
            if (has_row3) {
                #pragma unroll
                for (uint e = 0U; e < 8U; ++e) {
                    acc[3][e] = fma(lds_asum[48U + r0 + e], off_cur, acc[3][e]);
                }
            }
        }
        if (next_g < end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (out_col < n) {
        const uint lane_row = (lane < 16U) ? 0U : 8U;
        const ulong row_stride = (ulong)splits * n_ul;
        #pragma unroll
        for (uint i = 0U; i < 4U; ++i) {
            const uint rb = block_row + i * 16U + lane_row;
            if (rb < m) {
                __global float *dst = out + ((ulong)rb * (ulong)splits + (ulong)part) * n_ul + (ulong)out_col;
                #pragma unroll
                for (uint e = 0U; e < 8U; ++e) {
                    if (rb + e < m) *dst = acc[i][e];
                    dst += row_stride;
                }
            }
        }
    }
}

// Single-pass 64x128 Ozaki-2 WMMA for affine_i6b (M > 32): 1x8 balanced warps (64x16/warp),
// halves LDS reads vs 2x4, adaptive 2D L2 swizzle, 113 VGPR (2 WG/CU).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_affine_i6b_wmma64(__global float *out, __global const float *a,
    __global const uint *q, __global const float *scales,
    __global const float *offsets, uint m, uint n, uint k, uint splits) {
    __local short lds_a[2U][64U * LDS_A_STRIDE_128] __attribute__((aligned(16)));
    __local short lds_b[BN128 * LDS_B_SWZ_STRIDE] __attribute__((aligned(16)));

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint part = __builtin_amdgcn_workgroup_id_z();
    const uint num_wg_x = n / BN128;
    const uint num_wg_y = (m + 63U) / 64U;
    uint wg_x = raw_wg_x;
    uint wg_y = raw_wg_y;
    if (splits == 1U && num_wg_y >= 2U && num_wg_x > 1U) {
        const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
        const uint TILE_X = (k > n) ? ((num_wg_x < 4U) ? num_wg_x : 4U)
                                    : ((num_wg_x < 16U) ? num_wg_x : 16U);
        const uint full_stripes = num_wg_x / TILE_X;
        const uint rem_x = num_wg_x - full_stripes * TILE_X;
        const uint full_slots = full_stripes * TILE_X * num_wg_y;
        if (linear_wg < full_slots) {
            const uint stripe = linear_wg / (TILE_X * num_wg_y);
            const uint in_s = linear_wg - stripe * (TILE_X * num_wg_y);
            wg_x = stripe * TILE_X + (in_s % TILE_X);
            wg_y = in_s / TILE_X;
        } else {
            const uint lin2 = linear_wg - full_slots;
            wg_x = full_stripes * TILE_X + (lin2 % rem_x);
            wg_y = lin2 / rem_x;
        }
    }
    const uint block_col = wg_x * BN128;
    const uint block_row = wg_y * 64U;
    if (block_col >= n || block_row >= m || part >= splits) return;

    const uint pairs = k / 32U;
    const uint begin = (pairs * part) / splits;
    const uint end = (pairs * (part + 1U)) / splits;
    if (begin >= end) return;

    const uint warp = tid >> 5;
    const uint lane = tid & 31U;
    const uint warp_n = warp * 16U;
    const uint b_sub_col = lane & 15U;
    const uint col_in_blk = warp_n + b_sub_col;
    const uint out_col = block_col + col_in_blk;
    const bool has_row3 = (block_row + 48U < m);
    const uint a_sub_row = (lane < 16U) ? (lane >> 1) : (8U + ((lane - 16U) >> 1));
    const uint b_rd_base = mf_lds_b_swz_off(col_in_blk, 0U);

    const uint a_r0 = tid >> 3;
    const uint a_r1 = a_r0 + 32U;
    const uint a_c = (tid & 7U) << 2;
    const bool a_valid0 = (block_row + a_r0 < m);
    const bool a_valid1 = (block_row + a_r1 < m);
    const ulong n_ul = (ulong)n;
    const ulong q_step = (ulong)6U * n_ul;
    const ulong a_half_step = (ulong)32U * (ulong)k;

    const uint sub_col = (tid & 63U) << 1;
    const uint cur_col = block_col + sub_col;
    const uint g_half = (tid >> 6) & 1U;
    const uint is_hi = tid >> 7;
    const uint chunk = (g_half << 1) | is_hi;
    const uint b_wr_off0 = mf_lds_b_swz_off(sub_col, chunk);
    const uint w2_shift = is_hi * 16U;
    const ulong q_hi_delta = (ulong)(2U - is_hi) * n_ul;

    const __global float *a_ptr0 = a + (ulong)(block_row + a_r0) * (ulong)k + (ulong)(begin * 32U + a_c);
    const uint g0_init = begin * 2U + g_half;
    const __global uint *q_lo_ptr = q + (ulong)(g0_init * 3U + is_hi) * n_ul + (ulong)cur_col;
    const __global signed char *sub_blk = (__global const signed char *)scales + (ulong)(begin * 2U) * n_ul + (ulong)block_col;
    __global const ushort *super_blk = (__global const ushort *)offsets + (ulong)block_col;

    float8 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (float8)(0.0f);

    float4 av0 = a_valid0 ? vload4(0, a_ptr0) : (float4)(0.0f);
    float4 av1 = a_valid1 ? vload4(0, a_ptr0 + a_half_step) : (float4)(0.0f);
    uint2 w_lo = *(__global const uint2 *)q_lo_ptr;
    uint2 w_hi = *(__global const uint2 *)(q_lo_ptr + q_hi_delta);
    ushort super_h = 0U;
    signed char sub0_raw = 0, sub1_raw = 0;
    if (lane < 16U && out_col < n) {
        super_h = (super_blk + (ulong)(begin >> 3) * n_ul)[col_in_blk];
        sub0_raw = sub_blk[col_in_blk];
        sub1_raw = (sub_blk + n_ul)[col_in_blk];
    }

    for (uint t = begin; t < end; ++t) {
        {
            const _Float16 h0 = (_Float16)av0.x, h1 = (_Float16)av0.y;
            const _Float16 h2 = (_Float16)av0.z, h3 = (_Float16)av0.w;
            const _Float16 l0 = (_Float16)(av0.x - (float)h0), l1 = (_Float16)(av0.y - (float)h1);
            const _Float16 l2 = (_Float16)(av0.z - (float)h2), l3 = (_Float16)(av0.w - (float)h3);
            const uint dst_a0 = a_r0 * LDS_A_STRIDE_128 + a_c;
            *(__local short4 *)(&lds_a[0][dst_a0]) = (short4)(as_short(h0), as_short(h1), as_short(h2), as_short(h3));
            *(__local short4 *)(&lds_a[1][dst_a0]) = (short4)(as_short(l0), as_short(l1), as_short(l2), as_short(l3));

            const _Float16 g0 = (_Float16)av1.x, g1 = (_Float16)av1.y;
            const _Float16 g2 = (_Float16)av1.z, g3 = (_Float16)av1.w;
            const _Float16 m0 = (_Float16)(av1.x - (float)g0), m1 = (_Float16)(av1.y - (float)g1);
            const _Float16 m2 = (_Float16)(av1.z - (float)g2), m3 = (_Float16)(av1.w - (float)g3);
            const uint dst_a1 = a_r1 * LDS_A_STRIDE_128 + a_c;
            *(__local short4 *)(&lds_a[0][dst_a1]) = (short4)(as_short(g0), as_short(g1), as_short(g2), as_short(g3));
            *(__local short4 *)(&lds_a[1][dst_a1]) = (short4)(as_short(m0), as_short(m1), as_short(m2), as_short(m3));
        }
        {
            const uint b_wr_off1 = (b_wr_off0 + 64U) ^ 16U;
            const uint hx = w_hi.x >> w2_shift;
            const uint hy = w_hi.y >> w2_shift;
            *(__local uint4 *)(&lds_b[b_wr_off0]) = mf_unpack_i6_word_u4(w_lo.x, hx);
            *(__local uint4 *)(&lds_b[b_wr_off1]) = mf_unpack_i6_word_u4(w_lo.y, hy);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float sup_f = (float)as_half(super_h);
        const float s0_cur = mf_broadcast_lo16_f32((float)sub0_raw * sup_f, lane);
        const float s1_cur = mf_broadcast_lo16_f32((float)sub1_raw * sup_f, lane);

        const uint next_t = t + 1U;
        if (next_t < end) {
            a_ptr0 += 32U;
            if (a_valid0) av0 = vload4(0, a_ptr0);
            if (a_valid1) av1 = vload4(0, a_ptr0 + a_half_step);
            q_lo_ptr += q_step;
            w_lo = *(__global const uint2 *)q_lo_ptr;
            w_hi = *(__global const uint2 *)(q_lo_ptr + q_hi_delta);
            sub_blk += (ulong)2U * n_ul;
            if (lane < 16U && out_col < n) {
                if ((next_t & 7U) == 0U) {
                    super_h = (super_blk + (ulong)(next_t >> 3) * n_ul)[col_in_blk];
                }
                sub0_raw = sub_blk[col_in_blk];
                sub1_raw = (sub_blk + n_ul)[col_in_blk];
            }
        }

        {
            const short16 b0 = mf_lds_b_swz_load16(lds_b, b_rd_base, 0U);
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                float8 t0;
                const uint r = i * 16U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b0));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b0));
                acc[i] = fma(t0, (float8)(s0_cur), acc[i]);
            }
            if (has_row3) {
                float8 t0;
                const uint r = 48U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b0));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 0U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b0));
                acc[3] = fma(t0, (float8)(s0_cur), acc[3]);
            }
        }
        {
            const short16 b1 = mf_lds_b_swz_load16(lds_b, b_rd_base, 2U);
            #pragma unroll
            for (uint i = 0U; i < 3U; ++i) {
                float8 t0;
                const uint r = i * 16U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b1));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b1));
                acc[i] = fma(t0, (float8)(s1_cur), acc[i]);
            }
            if (has_row3) {
                float8 t0;
                const uint r = 48U + a_sub_row;
                short16 af = *(__local const short16 *)(&lds_a[0][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(t0) : "v"(af), "v"(b1));
                af = *(__local const short16 *)(&lds_a[1][r * LDS_A_STRIDE_128 + 16U]);
                __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(t0) : "v"(af), "v"(b1));
                acc[3] = fma(t0, (float8)(s1_cur), acc[3]);
            }
        }
        if (next_t < end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (out_col < n) {
        const uint lane_row = (lane < 16U) ? 0U : 8U;
        const ulong row_stride = (ulong)splits * n_ul;
        #pragma unroll
        for (uint i = 0U; i < 4U; ++i) {
            const uint rb = block_row + i * 16U + lane_row;
            if (rb < m) {
                __global float *dst = out + ((ulong)rb * (ulong)splits + (ulong)part) * n_ul + (ulong)out_col;
                #pragma unroll
                for (uint e = 0U; e < 8U; ++e) {
                    if (rb + e < m) *dst = acc[i][e];
                    dst += row_stride;
                }
            }
        }
    }
}

__kernel void affine_reduce(__global float *out,__global const float *partials,
    uint m,uint n,uint splits,uint pad) {
    uint i=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
    if (i>=m*n) return;
    uint row=i/n,col=i%n;
    float sum=0;
    for (uint s=0;s<splits;++s) sum+=partials[((size_t)row*splits+s)*n+col];
    out[i]=sum;
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void affine_reduce_f4(__global float *out,__global const float *partials,
    uint m,uint n,uint splits,uint pad) {
    (void)pad;
    const uint n4 = n >> 2;
    const uint col4_idx = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col4_idx >= n4 || row >= m) return;
    const uint col4 = col4_idx << 2;
    float4 sum = (float4)(0.0f);
    for (uint s = 0U; s < splits; ++s) {
        sum += vload4(0, partials + ((size_t)row * splits + s) * n + col4);
    }
    vstore4(sum, 0, out + (size_t)row * n + col4);
}
__kernel __attribute__((amdgpu_flat_work_group_size(64, 64)))
void rope_table_f32(__global float *table,__global const int *positions,
    uint tokens,uint dims,float base,float scale,float factor,uint pad) {
    (void)pad;
    const uint pair=__builtin_amdgcn_workgroup_id_x()*64U+__builtin_amdgcn_workitem_id_x();
    const uint token=__builtin_amdgcn_workgroup_id_y();
    const uint pairs=dims>>1;
    if (pair>=pairs || token>=tokens) return;
    const float theta_scale=pow(base,-2.0f/(float)dims);
    float theta=(float)positions[token];
    for (uint p=0U;p<pair;++p) {
        theta*=theta_scale;
    }
    const float angle=scale*theta;
    const float2 cs=(float2)(cos(angle)*factor, sin(angle)*factor);
    vstore2(cs, 0, table + (size_t)token*dims + (size_t)(pair<<1));
}
__kernel void binary_row_f32(__global float *c,__global const float *a,__global const float *b,
    uint n,uint bn,uint multiply,uint pad) {
    const uint i=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
    if (i<n) c[i]=multiply?a[i]*b[i%bn]:a[i]+b[i%bn];
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void binary_row_f32_v4(__global float4 *c,__global const float4 *a,__global const float4 *b,
    uint bn4,uint rows,uint multiply,uint pad) {
    (void)pad;
    const uint col4=__builtin_amdgcn_workgroup_id_x()*256U+__builtin_amdgcn_workitem_id_x();
    const uint row=__builtin_amdgcn_workgroup_id_y();
    if (col4>=bn4 || row>=rows) return;
    const size_t idx=(size_t)row*(size_t)bn4+(size_t)col4;
    c[idx]=multiply ? (a[idx]*b[col4]) : (a[idx]+b[col4]);
}
__kernel void kv_set_rows_f32_f16(__global uchar *dst,__global const uchar *src,
    __global const long *indices,uint columns,uint rows,uint dst_rows,uint pad,
    ulong src_stride,ulong dst_stride) {
    const uint i=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
    if (i>=columns*rows) return;
    const uint row=i/columns,col=i%columns;
    const long target=indices[row];
    if (target<0 || (ulong)target>=dst_rows) return;
    __global const float *input=(__global const float *)(src+(size_t)row*src_stride);
    __global _Float16 *output=(__global _Float16 *)(dst+(size_t)target*dst_stride);
    output[col]=(_Float16)input[col];
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void kv_set_rows_f32_f16_v4(__global uchar *dst,__global const uchar *src,
    __global const long *indices,uint columns,uint rows,uint dst_rows,uint pad,
    ulong src_stride,ulong dst_stride) {
    (void)pad;
    const uint col4=__builtin_amdgcn_workgroup_id_x()*256U+__builtin_amdgcn_workitem_id_x();
    const uint row=__builtin_amdgcn_workgroup_id_y();
    const uint cols4=columns>>2;
    if (col4>=cols4 || row>=rows) return;
    const long target=indices[row];
    if (target<0 || (ulong)target>=dst_rows) return;
    __global const float4 *input=(__global const float4 *)(src+(size_t)row*src_stride);
    __global ushort4 *output=(__global ushort4 *)(dst+(size_t)target*dst_stride);
    const float4 v=input[col4];
    const ushort4 h=(ushort4)(as_ushort((_Float16)v.x), as_ushort((_Float16)v.y),
                              as_ushort((_Float16)v.z), as_ushort((_Float16)v.w));
    output[col4]=h;
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void kv_set_rows_f32_q8_0(__global uchar *dst, __global const uchar *src,
    __global const long *indices, uint columns, uint rows, uint dst_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint blk = __builtin_amdgcn_workgroup_id_x() * 8U + wave;
    const uint row = __builtin_amdgcn_workgroup_id_y();
    const uint blocks = columns >> 5;
    if (blk >= blocks || row >= rows) return;
    const long target = indices[row];
    if (target < 0 || (ulong)target >= dst_rows) return;
    __global const float *input = (__global const float *)(src + (size_t)row * src_stride);
    const float v = input[blk * 32U + lane];
    const float amax = mf_wave_max_f32(fabs(v));
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = clamp((int)round(v * id), -127, 127);
    __global uchar *out_blk = dst + (size_t)target * dst_stride + (size_t)blk * 34U;
    if (lane == 0U) {
        *(__global ushort *)out_blk = as_ushort((_Float16)d);
    }
    ((__global signed char *)(out_blk + 2U))[lane] = (signed char)q;
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void kv_set_rows_f32_q4_0(__global uchar *dst, __global const uchar *src,
    __global const long *indices, uint columns, uint rows, uint dst_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint wave = lid >> 5;
    const uint lane = lid & 31U;
    const uint blk = __builtin_amdgcn_workgroup_id_x() * 8U + wave;
    const uint row = __builtin_amdgcn_workgroup_id_y();
    const uint blocks = columns >> 5;
    if (blk >= blocks || row >= rows) return;
    const long target = indices[row];
    if (target < 0 || (ulong)target >= dst_rows) return;
    __global const float *input = (__global const float *)(src + (size_t)row * src_stride);
    const float v = input[blk * 32U + lane];
    const float av = fabs(v);
    const float amax = mf_wave_max_f32(av);
    const uint w = (uint)ctz(__builtin_amdgcn_ballot_w32(av == amax));
    const float mv = as_float(__builtin_amdgcn_ds_bpermute(w << 2, as_int(v)));
    const float d = mv * (-0.125f);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const uint xi = (uint)clamp((int)(v * id + 8.5f), 0, 15);
    const uint hi = __builtin_amdgcn_permlanex16(xi, xi, 0x76543210U, 0xFEDCBA98U, false, false);
    __global uchar *out_blk = dst + (size_t)target * dst_stride + (size_t)blk * 18U;
    if (lane == 0U) {
        *(__global ushort *)out_blk = as_ushort((_Float16)d);
    }
    if (lane < 16U) {
        out_blk[2U + lane] = (uchar)(xi | (hi << 4U));
    }
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void argmax_f32(__global int *dst, __global const uchar *src,
    uint cols, uint rows, ulong src_stride) {
    __local float lds_val[256U];
    __local uint lds_idx[256U];
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (row >= rows || cols == 0U) return;
    __global const float *row_ptr = (__global const float *)(src + (size_t)row * src_stride);
    float best_val = row_ptr[0];
    uint best_idx = 0U;
    if ((((ulong)row_ptr) & 15UL) == 0UL) {
        const uint cols4 = cols >> 2;
        __global const float4 *p4 = (__global const float4 *)row_ptr;
        for (uint i4 = lid; i4 < cols4; i4 += 256U) {
            const float4 v = p4[i4];
            const uint base = i4 << 2;
            if (v.x > best_val || (v.x == best_val && base + 0U < best_idx)) { best_val = v.x; best_idx = base + 0U; }
            if (v.y > best_val || (v.y == best_val && base + 1U < best_idx)) { best_val = v.y; best_idx = base + 1U; }
            if (v.z > best_val || (v.z == best_val && base + 2U < best_idx)) { best_val = v.z; best_idx = base + 2U; }
            if (v.w > best_val || (v.w == best_val && base + 3U < best_idx)) { best_val = v.w; best_idx = base + 3U; }
        }
        for (uint c = (cols4 << 2) + lid; c < cols; c += 256U) {
            const float v = row_ptr[c];
            if (v > best_val || (v == best_val && c < best_idx)) { best_val = v; best_idx = c; }
        }
    } else {
        for (uint c = lid; c < cols; c += 256U) {
            const float v = row_ptr[c];
            if (v > best_val || (v == best_val && c < best_idx)) { best_val = v; best_idx = c; }
        }
    }
    lds_val[lid] = best_val;
    lds_idx[lid] = best_idx;
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (uint s = 128U; s > 0U; s >>= 1) {
        if (lid < s) {
            const float ov = lds_val[lid + s];
            const uint oi = lds_idx[lid + s];
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
                lds_val[lid] = best_val;
                lds_idx[lid] = best_idx;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0U) {
        dst[row] = (int)best_idx;
    }
}
__kernel void get_rows_f32_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint i = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (i >= columns * rows) return;
    const uint row = i / columns, col = i % columns;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    __global const float *input = (__global const float *)(src + (size_t)source * src_stride);
    __global float *output = (__global float *)(dst + (size_t)row * dst_stride);
    output[col] = input[col];
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void get_rows_f32_i32_v4(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col4 = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    const uint cols4 = columns >> 2;
    if (col4 >= cols4 || row >= rows) return;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    __global const float4 *input = (__global const float4 *)(src + (size_t)source * src_stride);
    __global float4 *output = (__global float4 *)(dst + (size_t)row * dst_stride);
    output[col4] = input[col4];
}
// Small dense F32 x F32 matmul C[m,n] = A[m,k] * B^T[n,k] (k <= 256, k % 4 == 0).
// 1 WG (256 threads) = 1 output row x 32 output cols (8 K-lanes per col, 3-step VALU DPP sum).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_f32_small(__global float *c, __global const float *a, __global const float *b,
                    uint m, uint n, uint k, uint pad) {
    (void)pad;
    __local float lds_a[256U];
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    const uint col_base = __builtin_amdgcn_workgroup_id_x() * 32U;
    if (row >= m || col_base >= n) return;
    if (lid < k) {
        lds_a[lid] = a[(size_t)row * (size_t)k + (size_t)lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint col = col_base + (lid >> 3);
    const uint kl = lid & 7U;
    float acc = 0.0f;
    if (col < n) {
        __global const float *b_row = b + (size_t)col * (size_t)k;
        for (uint kk = kl * 4U; kk < k; kk += 32U) {
            const float4 av = vload4(0, lds_a + kk);
            const float4 bv = vload4(0, b_row + kk);
            acc = fma(av.x, bv.x, acc);
            acc = fma(av.y, bv.y, acc);
            acc = fma(av.z, bv.z, acc);
            acc = fma(av.w, bv.w, acc);
        }
    }
    acc += as_float(__builtin_amdgcn_mov_dpp(as_int(acc), 0xB1, 0xF, 0xF, true));
    acc += as_float(__builtin_amdgcn_mov_dpp(as_int(acc), 0x4E, 0xF, 0xF, true));
    acc += as_float(__builtin_amdgcn_mov_dpp(as_int(acc), 0x141, 0xF, 0xF, true));
    if (kl == 0U && col < n) {
        c[(size_t)row * (size_t)n + (size_t)col] = acc;
    }
}
// 4-row B-reuse variant of gemm_f32_small for M > 16 (prefill / batched Hadamard rotation).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_f32_small_m4(__global float *c, __global const float *a, __global const float *b,
                       uint m, uint n, uint k, uint pad) {
    (void)pad;
    __local float lds_a[4U][256U];
    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint row0 = __builtin_amdgcn_workgroup_id_y() * 4U;
    const uint col_base = __builtin_amdgcn_workgroup_id_x() * 32U;
    if (row0 >= m || col_base >= n) return;
    if (lid < k) {
        #pragma unroll
        for (uint r = 0U; r < 4U; ++r) {
            lds_a[r][lid] = (row0 + r < m) ? a[(size_t)(row0 + r) * (size_t)k + (size_t)lid] : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint col = col_base + (lid >> 3);
    const uint kl = lid & 7U;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (col < n) {
        __global const float *b_row = b + (size_t)col * (size_t)k;
        for (uint kk = kl * 4U; kk < k; kk += 32U) {
            const float4 bv = vload4(0, b_row + kk);
            const float4 a0 = vload4(0, lds_a[0] + kk);
            const float4 a1 = vload4(0, lds_a[1] + kk);
            const float4 a2 = vload4(0, lds_a[2] + kk);
            const float4 a3 = vload4(0, lds_a[3] + kk);
            acc0 = fma(a0.x, bv.x, fma(a0.y, bv.y, fma(a0.z, bv.z, fma(a0.w, bv.w, acc0))));
            acc1 = fma(a1.x, bv.x, fma(a1.y, bv.y, fma(a1.z, bv.z, fma(a1.w, bv.w, acc1))));
            acc2 = fma(a2.x, bv.x, fma(a2.y, bv.y, fma(a2.z, bv.z, fma(a2.w, bv.w, acc2))));
            acc3 = fma(a3.x, bv.x, fma(a3.y, bv.y, fma(a3.z, bv.z, fma(a3.w, bv.w, acc3))));
        }
    }
    acc0 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc0), 0xB1, 0xF, 0xF, true));
    acc1 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc1), 0xB1, 0xF, 0xF, true));
    acc2 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc2), 0xB1, 0xF, 0xF, true));
    acc3 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc3), 0xB1, 0xF, 0xF, true));
    acc0 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc0), 0x4E, 0xF, 0xF, true));
    acc1 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc1), 0x4E, 0xF, 0xF, true));
    acc2 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc2), 0x4E, 0xF, 0xF, true));
    acc3 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc3), 0x4E, 0xF, 0xF, true));
    acc0 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc0), 0x141, 0xF, 0xF, true));
    acc1 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc1), 0x141, 0xF, 0xF, true));
    acc2 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc2), 0x141, 0xF, 0xF, true));
    acc3 += as_float(__builtin_amdgcn_mov_dpp(as_int(acc3), 0x141, 0xF, 0xF, true));
    if (kl == 0U && col < n) {
        if (row0 + 0U < m) c[(size_t)(row0 + 0U) * (size_t)n + (size_t)col] = acc0;
        if (row0 + 1U < m) c[(size_t)(row0 + 1U) * (size_t)n + (size_t)col] = acc1;
        if (row0 + 2U < m) c[(size_t)(row0 + 2U) * (size_t)n + (size_t)col] = acc2;
        if (row0 + 3U < m) c[(size_t)(row0 + 3U) * (size_t)n + (size_t)col] = acc3;
    }
}

// Exact IEEE-754 single-precision division helper (FMA residual refinement, <0.5 ULP).
static inline float mf_exact_div_f32(float a, float b) {
    const float q = a / b;
    const float r = fma(-q, b, a);
    return fma(r, 1.0f / b, q);
}

// GPU weight repack: GGUF block_q4_K (144B / 256 elems) -> MetaFlux W4 [k/8][n] + F16 scales [k/32][n].
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void pack_q4k_to_w4(__global uint *packed, __global ushort *scales_out,
                    __global const uchar *src, uint k, uint n, ulong row_stride) {
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint g = __builtin_amdgcn_workgroup_id_y();
    if (col >= n || g >= (k >> 5)) return;

    const uint blk = g >> 3;
    const uint sub = g & 7U;
    __global const uchar *b = src + (ulong)col * row_stride + (ulong)blk * 144UL;
    const float d = (float)as_half((ushort)((uint)b[0] | ((uint)b[1] << 8)));
    const float dmin = (float)as_half((ushort)((uint)b[2] | ((uint)b[3] << 8)));

    __global const uchar *p = b + 4;
    const uint sc = (sub < 4U) ? (uint)(p[sub] & 63U)
                               : ((uint)(p[sub + 4U] & 15U) | (((uint)p[sub - 4U] >> 6) << 4));
    const uint mn = (sub < 4U) ? (uint)(p[sub + 4U] & 63U)
                               : (((uint)p[sub + 4U] >> 4) | (((uint)p[sub] >> 6) << 4));
    const float d1 = d * (float)sc;
    const float m1 = dmin * (float)mn;

    __global const uchar *qs = b + 16 + (sub >> 1) * 32U;
    const uint shift = (sub & 1U) * 4U;

    float vals[32];
    float max_abs = 0.0f;
    #pragma unroll
    for (uint l = 0U; l < 32U; ++l) {
        const uint q4 = ((uint)qs[l] >> shift) & 15U;
        const float v = d1 * (float)q4 - m1;
        vals[l] = v;
        max_abs = fmax(max_abs, fabs(v));
    }
    const float scale = (max_abs == 0.0f) ? 1.0f : fmin(fmax(mf_exact_div_f32(max_abs, 7.0f), 6e-8f), 65504.0f);
    const _Float16 sc_h = (_Float16)scale;
    const float sc_f16 = (float)sc_h;
    scales_out[(ulong)g * (ulong)n + (ulong)col] = as_ushort(sc_h);

    #pragma unroll
    for (uint w = 0U; w < 4U; ++w) {
        uint word = 0U;
        #pragma unroll
        for (uint p8 = 0U; p8 < 8U; ++p8) {
            const float qf = rint(fmin(fmax(mf_exact_div_f32(vals[w * 8U + p8], sc_f16), -8.0f), 7.0f));
            word |= ((uint)((int)qf + 8) & 15U) << (4U * p8);
        }
        packed[(ulong)(g * 4U + w) * (ulong)n + (ulong)col] = word;
    }
}

// GPU weight repack: GGUF block_q6_K (210B / 256 elems) -> MetaFlux W4 [k/8][n] + F16 scales [k/32][n].
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void pack_q6k_to_w4(__global uint *packed, __global ushort *scales_out,
                    __global const uchar *src, uint k, uint n, ulong row_stride) {
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint g = __builtin_amdgcn_workgroup_id_y();
    if (col >= n || g >= (k >> 5)) return;

    const uint blk = g >> 3;
    const uint h = (g >> 2) & 1U;
    const uint part = g & 3U;
    __global const uchar *b = src + (ulong)col * row_stride + (ulong)blk * 210UL;
    const float d = (float)as_half((ushort)((uint)b[208] | ((uint)b[209] << 8)));
    __global const uchar *ql = b + h * 64U + (part & 1U) * 32U;
    __global const uchar *qh = b + 128U + h * 32U;
    __global const char *sc = (__global const char *)(b + 192U + h * 8U);
    const uint ql_shift = (part >= 2U) ? 4U : 0U;
    const uint qh_shift = part * 2U;
    const float s0 = d * (float)sc[part * 2U + 0U];
    const float s1 = d * (float)sc[part * 2U + 1U];

    float vals[32];
    float max_abs = 0.0f;
    #pragma unroll
    for (uint l = 0U; l < 32U; ++l) {
        const int q6 = (int)((((uint)ql[l] >> ql_shift) & 15U) | ((((uint)qh[l] >> qh_shift) & 3U) << 4)) - 32;
        const float v = ((l < 16U) ? s0 : s1) * (float)q6;
        vals[l] = v;
        max_abs = fmax(max_abs, fabs(v));
    }
    const float scale = (max_abs == 0.0f) ? 1.0f : fmin(fmax(mf_exact_div_f32(max_abs, 7.0f), 6e-8f), 65504.0f);
    const _Float16 sc_h = (_Float16)scale;
    const float sc_f16 = (float)sc_h;
    scales_out[(ulong)g * (ulong)n + (ulong)col] = as_ushort(sc_h);

    #pragma unroll
    for (uint w = 0U; w < 4U; ++w) {
        uint word = 0U;
        #pragma unroll
        for (uint p8 = 0U; p8 < 8U; ++p8) {
            const float qf = rint(fmin(fmax(mf_exact_div_f32(vals[w * 8U + p8], sc_f16), -8.0f), 7.0f));
            word |= ((uint)((int)qf + 8) & 15U) << (4U * p8);
        }
        packed[(ulong)(g * 4U + w) * (ulong)n + (ulong)col] = word;
    }
}

// GPU weight repack: GGUF block_q4_K -> affine U4 [k/8][n] + F32 scales/offsets [k/32][n].
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void pack_q4k_to_affine_u4(__global uint *packed, __global float *scales_out,
                           __global float *offsets_out, __global const uchar *src,
                           uint k, uint n, ulong row_stride) {
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint g = __builtin_amdgcn_workgroup_id_y();
    if (col >= n || g >= (k >> 5)) return;

    const uint blk = g >> 3;
    const uint sub = g & 7U;
    __global const uchar *b = src + (ulong)col * row_stride + (ulong)blk * 144UL;
    const float d = (float)as_half((ushort)((uint)b[0] | ((uint)b[1] << 8)));
    const float dmin = (float)as_half((ushort)((uint)b[2] | ((uint)b[3] << 8)));

    __global const uchar *p = b + 4;
    const uint sc = (sub < 4U) ? (uint)(p[sub] & 63U)
                               : ((uint)(p[sub + 4U] & 15U) | (((uint)p[sub - 4U] >> 6) << 4));
    const uint mn = (sub < 4U) ? (uint)(p[sub + 4U] & 63U)
                               : (((uint)p[sub + 4U] >> 4) | (((uint)p[sub] >> 6) << 4));
    scales_out[(ulong)g * (ulong)n + (ulong)col] = d * (float)sc;
    offsets_out[(ulong)g * (ulong)n + (ulong)col] = -dmin * (float)mn;

    __global const uchar *qs = b + 16 + (sub >> 1) * 32U;
    const uint shift = (sub & 1U) * 4U;
    #pragma unroll
    for (uint w = 0U; w < 4U; ++w) {
        uint word = 0U;
        #pragma unroll
        for (uint p8 = 0U; p8 < 8U; ++p8) {
            const uint q4 = ((uint)qs[w * 8U + p8] >> shift) & 15U;
            word |= q4 << (4U * p8);
        }
        packed[(ulong)(g * 4U + w) * (ulong)n + (ulong)col] = word;
    }
}

// GPU weight repack: GGUF block_q6_K -> affine I6 block256 [k/16*3][n] + i8 sub_s [k/16][n] + F16 super_d [k/256][n].
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void pack_q6k_to_affine_i6b(__global uint *packed, __global char *sub_s_out,
                            __global ushort *super_d_out, __global const uchar *src,
                            uint k, uint n, ulong row_stride) {
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint g16 = __builtin_amdgcn_workgroup_id_y();
    if (col >= n || g16 >= (k >> 4)) return;

    const uint blk = g16 >> 4;
    const uint in_blk = g16 & 15U;
    const uint h = in_blk >> 3;
    const uint in_h = in_blk & 7U;
    const uint part = in_h >> 1;
    const uint l0 = (in_h & 1U) * 16U;

    __global const uchar *b = src + (ulong)col * row_stride + (ulong)blk * 210UL;
    if (in_blk == 0U) {
        super_d_out[(ulong)blk * (ulong)n + (ulong)col] = (ushort)((uint)b[208] | ((uint)b[209] << 8));
    }
    sub_s_out[(ulong)g16 * (ulong)n + (ulong)col] = ((__global const char *)(b + 192U))[in_blk];

    __global const uchar *ql = b + h * 64U + (part & 1U) * 32U + l0;
    __global const uchar *qh = b + 128U + h * 32U + l0;
    const uint ql_shift = (part >= 2U) ? 4U : 0U;
    const uint qh_shift = part * 2U;

    uint w0 = 0U, w1 = 0U, w2 = 0U;
    #pragma unroll
    for (uint lane = 0U; lane < 16U; ++lane) {
        const uint lo = ((uint)ql[lane] >> ql_shift) & 15U;
        const uint hi = ((uint)qh[lane] >> qh_shift) & 3U;
        if (lane < 8U) w0 |= lo << (4U * lane);
        else w1 |= lo << (4U * (lane - 8U));
        w2 |= hi << (2U * lane);
    }
    packed[(ulong)(g16 * 3U + 0U) * (ulong)n + (ulong)col] = w0;
    packed[(ulong)(g16 * 3U + 1U) * (ulong)n + (ulong)col] = w1;
    packed[(ulong)(g16 * 3U + 2U) * (ulong)n + (ulong)col] = w2;
}

// Small decode batches: four columns x up to four rows reuse each weight load.
// Preserve M1's group accumulation and split reduction order per output.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows4(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    const uint col=(__builtin_amdgcn_workgroup_id_x()*256U+
        __builtin_amdgcn_workitem_id_x())*4U;
    const uint split=__builtin_amdgcn_workgroup_id_y();
    const uint row=__builtin_amdgcn_workgroup_id_z()*4U;
    if (col>=n || row>=m) return;
    const uint span=(k+splits-1U)/splits;
    const uint end=min(k,(split+1U)*span);
    float4 acc[4]={(float4)(0),(float4)(0),(float4)(0),(float4)(0)};
    for (uint g=split*span;g<end;g+=group_size) {
        const uint ge=min(g+group_size,end);
        float4 scale=(float4)(1);
        if (scales) {
            __global const _Float16 *s=(__global const _Float16 *)(scales+(ulong)(g/group_size)*n+col);
            scale=(float4)((float)s[0],(float)s[1],(float)s[2],(float)s[3]);
        }
        float4 sum[4]={(float4)(0),(float4)(0),(float4)(0),(float4)(0)};
        for (uint base=g;base<ge;base+=8U) {
            const uint4 weights=*(__global const uint4 *)(packed+(ulong)(base/8U)*n+col);
            uint4 acts[4];
            #pragma unroll
            for (uint r=0;r<4;++r)
                if (row+r<m) acts[r]=*(__global const uint4 *)(a+(ulong)(row+r)*k+base);
            #pragma unroll
            for (uint p = 0U; p < 4U; ++p) {
                const mf_f16x2 q0 = mf_unpack_w4_pair_f16x2(weights.x, 8U * p);
                const mf_f16x2 q1 = mf_unpack_w4_pair_f16x2(weights.y, 8U * p);
                const mf_f16x2 q2 = mf_unpack_w4_pair_f16x2(weights.z, 8U * p);
                const mf_f16x2 q3 = mf_unpack_w4_pair_f16x2(weights.w, 8U * p);
                #pragma unroll
                for (uint r = 0U; r < 4U; ++r) if (row + r < m) {
                    const uint word = p == 0U ? acts[r].x : p == 1U ? acts[r].y : p == 2U ? acts[r].z : acts[r].w;
                    const mf_f16x2 av = mf_u32_to_f16x2(word);
                    sum[r].x = __builtin_amdgcn_fdot2(q0, av, sum[r].x, false);
                    sum[r].y = __builtin_amdgcn_fdot2(q1, av, sum[r].y, false);
                    sum[r].z = __builtin_amdgcn_fdot2(q2, av, sum[r].z, false);
                    sum[r].w = __builtin_amdgcn_fdot2(q3, av, sum[r].w, false);
                }
            }
        }
        #pragma unroll
        for (uint r=0;r<4;++r) acc[r]+=sum[r]*scale;
    }
    #pragma unroll
    for (uint r=0;r<4;++r) if (row+r<m)
        *(__global float4 *)(out+((ulong)split*m+row+r)*n+col)=acc[r];
}

// Each entry point supplies a constant width so unused rows need no loads,
// accumulators or stores. Keep partials tightly packed as [split][row][column].
static inline __attribute__((always_inline))
void gemv_w4a16_row_tile(__global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint tile_rows) {
    const uint col = (__builtin_amdgcn_workgroup_id_x() * 256U +
                      __builtin_amdgcn_workitem_id_x()) * 4U;
    const uint split = __builtin_amdgcn_workgroup_id_y();
    const uint row = __builtin_amdgcn_workgroup_id_z() * tile_rows;
    if (col >= n || row + tile_rows > m) return;

    const uint span = (k + splits - 1U) / splits;
    const uint end = min(k, (split + 1U) * span);
    float4 accumulators[8];
    #pragma unroll
    for (uint r = 0; r < tile_rows; ++r) accumulators[r] = (float4)(0);
    for (uint group = split * span; group < end; group += group_size) {
        const uint group_end = min(group + group_size, end);
        float4 scale = (float4)(1);
        if (scales) {
            const ushort4 sh = *(__global const ushort4 *)(scales + (ulong)(group / group_size) * n + col);
            scale = (float4)((float)as_half(sh.x), (float)as_half(sh.y), (float)as_half(sh.z), (float)as_half(sh.w));
        }
        float4 sums[8];
        #pragma unroll
        for (uint r = 0; r < tile_rows; ++r) sums[r] = (float4)(0);
        for (uint base = group; base < group_end; base += 8U) {
            const uint4 weights = *(__global const uint4 *)(packed + (ulong)(base / 8U) * n + col);
            uint4 activations[8];
            #pragma unroll
            for (uint r = 0; r < tile_rows; ++r)
                activations[r] = *(__global const uint4 *)(a + (ulong)(row + r) * k + base);
            #pragma unroll
            for (uint p = 0U; p < 4U; ++p) {
                const mf_f16x2 q0 = mf_unpack_w4_pair_f16x2(weights.x, 8U * p);
                const mf_f16x2 q1 = mf_unpack_w4_pair_f16x2(weights.y, 8U * p);
                const mf_f16x2 q2 = mf_unpack_w4_pair_f16x2(weights.z, 8U * p);
                const mf_f16x2 q3 = mf_unpack_w4_pair_f16x2(weights.w, 8U * p);
                #pragma unroll
                for (uint r = 0U; r < tile_rows; ++r) {
                    const mf_f16x2 av = mf_u32_to_f16x2(activations[r][p]);
                    sums[r].x = __builtin_amdgcn_fdot2(q0, av, sums[r].x, false);
                    sums[r].y = __builtin_amdgcn_fdot2(q1, av, sums[r].y, false);
                    sums[r].z = __builtin_amdgcn_fdot2(q2, av, sums[r].z, false);
                    sums[r].w = __builtin_amdgcn_fdot2(q3, av, sums[r].w, false);
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < tile_rows; ++r) accumulators[r] += sums[r] * scale;
    }
    #pragma unroll
    for (uint r = 0; r < tile_rows; ++r)
        *(__global float4 *)(out + ((ulong)split * m + row + r) * n + col) = accumulators[r];
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows2(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 2U);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows3(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 3U);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows4_exact(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 4U);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows5(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 5U);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows6(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 6U);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows7(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 7U);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemv_w4a16_rows8(
    __global float *out, __global const short *a,
    __global const uint *packed, __global const short *scales,
    uint n, uint k, uint splits, uint group_size, uint m, uint pad) {
    gemv_w4a16_row_tile(out, a, packed, scales, n, k, splits, group_size, m, 8U);
}

// Gather quantized/F16 embedding rows into F32 destination rows by I32 row indices.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void get_rows_f16_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    __global const ushort *input = (__global const ushort *)(src + (ulong)source * src_stride);
    __global float *output = (__global float *)(dst + (ulong)row * dst_stride);
    output[col] = (float)as_half(input[col]);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void get_rows_q8_0_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    const uint blk = col >> 5;
    const uint l = col & 31U;
    __global const uchar *b = src + (ulong)source * src_stride + (ulong)blk * 34UL;
    const float d = (float)as_half((ushort)((uint)b[0] | ((uint)b[1] << 8)));
    const int q = (int)((__global const signed char *)(b + 2U))[l];
    __global float *output = (__global float *)(dst + (ulong)row * dst_stride);
    output[col] = d * (float)q;
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void get_rows_q4_0_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    const uint blk = col >> 5;
    const uint l = col & 31U;
    __global const uchar *b = src + (ulong)source * src_stride + (ulong)blk * 18UL;
    const float d = (float)as_half((ushort)((uint)b[0] | ((uint)b[1] << 8)));
    const uint q = (l < 16U) ? ((uint)b[2U + l] & 15U) : ((uint)b[2U + l - 16U] >> 4);
    __global float *output = (__global float *)(dst + (ulong)row * dst_stride);
    output[col] = d * (float)((int)q - 8);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void get_rows_q4_k_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    const uint blk = col >> 8;
    const uint in_blk = col & 255U;
    const uint sub = in_blk >> 5;
    const uint l = in_blk & 31U;
    __global const uchar *b = src + (ulong)source * src_stride + (ulong)blk * 144UL;
    const float d = (float)as_half((ushort)((uint)b[0] | ((uint)b[1] << 8)));
    const float dmin = (float)as_half((ushort)((uint)b[2] | ((uint)b[3] << 8)));
    __global const uchar *p = b + 4U;
    const uint sc = (sub < 4U) ? (uint)(p[sub] & 63U)
                               : ((uint)(p[sub + 4U] & 15U) | (((uint)p[sub - 4U] >> 6) << 4));
    const uint mn = (sub < 4U) ? (uint)(p[sub + 4U] & 63U)
                               : (((uint)p[sub + 4U] >> 4) | (((uint)p[sub] >> 6) << 4));
    __global const uchar *qs = b + 16U + (sub >> 1) * 32U;
    const uint q4 = ((uint)qs[l] >> ((sub & 1U) * 4U)) & 15U;
    __global float *output = (__global float *)(dst + (ulong)row * dst_stride);
    output[col] = (d * (float)sc) * (float)q4 - (dmin * (float)mn);
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void get_rows_q6_k_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint src_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const int source = indices[row];
    if (source < 0 || (uint)source >= src_rows) return;
    const uint blk = col >> 8;
    const uint in_blk = col & 255U;
    const uint h = in_blk >> 7;
    const uint in_h = in_blk & 127U;
    const uint part = in_h >> 5;
    const uint l = in_h & 31U;
    __global const uchar *b = src + (ulong)source * src_stride + (ulong)blk * 210UL;
    const float d = (float)as_half((ushort)((uint)b[208] | ((uint)b[209] << 8)));
    __global const uchar *ql = b + h * 64U + (part & 1U) * 32U;
    __global const uchar *qh = b + 128U + h * 32U;
    __global const signed char *sc = (__global const signed char *)(b + 192U + h * 8U);
    const uint ql_shift = (part >= 2U) ? 4U : 0U;
    const uint qh_shift = part * 2U;
    const int q6 = (int)((((uint)ql[l] >> ql_shift) & 15U) | ((((uint)qh[l] >> qh_shift) & 3U) << 4)) - 32;
    const float s = d * (float)sc[part * 2U + (l >> 4)];
    __global float *output = (__global float *)(dst + (ulong)row * dst_stride);
    output[col] = s * (float)q6;
}

// Scatter F32 rows into F32 destination by I32 or I64 row indices.
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void set_rows_f32_i32(__global uchar *dst, __global const uchar *src,
    __global const int *indices, uint columns, uint rows, uint dst_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const int target = indices[row];
    if (target < 0 || (uint)target >= dst_rows) return;
    __global const float *input = (__global const float *)(src + (ulong)row * src_stride);
    __global float *output = (__global float *)(dst + (ulong)target * dst_stride);
    output[col] = input[col];
}

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void set_rows_f32_i64(__global uchar *dst, __global const uchar *src,
    __global const long *indices, uint columns, uint rows, uint dst_rows, uint pad,
    ulong src_stride, ulong dst_stride) {
    (void)pad;
    const uint col = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (col >= columns || row >= rows) return;
    const long target = indices[row];
    if (target < 0 || (ulong)target >= (ulong)dst_rows) return;
    __global const float *input = (__global const float *)(src + (ulong)row * src_stride);
    __global float *output = (__global float *)(dst + (ulong)target * dst_stride);
    output[col] = input[col];
}

// Flat F32 constant fill (float4 vectorized fast path + scalar tail).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fill_f32(__global float *dst, uint n, float value, uint pad0, uint pad1) {
    (void)pad0; (void)pad1;
    const uint idx = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const uint base = idx << 2;
    if (base + 3U < n && (((ulong)dst) & 15UL) == 0UL) {
        ((__global float4 *)dst)[idx] = (float4)(value, value, value, value);
    } else {
        for (uint j = 0U; j < 4U; ++j) {
            if (base + j < n) dst[base + j] = value;
        }
    }
}

// 2D non-circular F32 zero-padding (vectorized float4 fast path for aligned lp0==0).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void pad_f32_2d(__global uchar *dst, __global const uchar *src,
    uint dst_ne0, uint dst_ne1, uint src_ne0, uint src_ne1,
    uint lp0, uint lp1, ulong src_stride, ulong dst_stride) {
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (row >= dst_ne1) return;
    const uint tid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const bool in_y = (row >= lp1) && ((row - lp1) < src_ne1);
    __global float *drow = (__global float *)(dst + (ulong)row * dst_stride);
    if (lp0 == 0U && (dst_ne0 & 3U) == 0U && (src_ne0 & 3U) == 0U &&
        ((((ulong)drow) | ((ulong)src) | src_stride) & 15UL) == 0UL) {
        const uint col4 = tid;
        if (col4 >= (dst_ne0 >> 2)) return;
        if (in_y && col4 < (src_ne0 >> 2)) {
            __global const float4 *srow = (__global const float4 *)(src + (ulong)(row - lp1) * src_stride);
            ((__global float4 *)drow)[col4] = srow[col4];
        } else {
            ((__global float4 *)drow)[col4] = (float4)(0.0f);
        }
        return;
    }
    const uint base = tid << 2;
    __global const float *srow = in_y ? (__global const float *)(src + (ulong)(row - lp1) * src_stride) : 0;
    for (uint j = 0U; j < 4U; ++j) {
        const uint col = base + j;
        if (col >= dst_ne0) break;
        const bool in_x = (col >= lp0) && ((col - lp0) < src_ne0);
        drow[col] = (in_y && in_x) ? srow[col - lp0] : 0.0f;
    }
}

static inline __attribute__((always_inline)) uint mf_f32_sort_key(float v) {
    if (isnan(v)) return 0U;
    if (v == 0.0f) v = 0.0f;
    const uint b = as_uint(v);
    return (b & 0x80000000U) ? (~b) : (b | 0x80000000U);
}

static inline __attribute__((always_inline))
float mf_apply_sparse_bias(float v, uint col, uint n_bias, uint bmin, uint bmax,
                           __local const int *lds_bidx, __local const float *lds_bval) {
    if (n_bias > 0U && col >= bmin && col <= bmax) {
        for (int j = (int)n_bias - 1; j >= 0; --j) {
            if ((uint)lds_bidx[j] == col) {
                return v + lds_bval[j];
            }
        }
    }
    return v;
}

// Exact single-WG (256-thread) row-wise F32 top-k (1 <= k <= 256) with optional sparse
// logit-bias fusion and optional gathered F32 output values. Uses 2048-bin radix-select
// over IEEE-754 sortable keys + 512-element LDS bitonic sort (0 spills, deterministic ties).
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void top_k_f32(
    __global uchar *dst_idx, __global uchar *dst_vals,
    __global const uchar *src,
    __global const float *bias_vals, __global const int *bias_idxs,
    uint cols, uint rows, uint k, uint n_bias,
    uint flags, uint pad,
    ulong src_stride, ulong dst_idx_stride, ulong dst_vals_stride) {
    (void)flags; (void)pad;
    __local uint hist[2048U];
    __local uint lds_key[512U];
    __local uint lds_idx[512U];
    __local uint lds_meta[8U]; /* [0]=cnt, [1]=b_cut, [2]=gt_cnt, [3]=cut_cnt, [4]=bmin, [5]=bmax */
    __local int lds_bidx[64U];
    __local float lds_bval[64U];

    const uint lid = __builtin_amdgcn_workitem_id_x();
    const uint row = __builtin_amdgcn_workgroup_id_y();
    if (row >= rows || cols == 0U || k == 0U || k > 256U || k > cols) return;

    const uint nb = (n_bias > 64U) ? 64U : n_bias;
    if (lid < nb) {
        lds_bidx[lid] = bias_idxs[lid];
        lds_bval[lid] = bias_vals[lid];
    }
    if (lid == 0U) {
        lds_meta[0] = 0U;
        lds_meta[4] = 0xFFFFFFFFU;
        lds_meta[5] = 0U;
    }
    if (nb > 0U) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0U) {
            uint mn = 0xFFFFFFFFU, mx = 0U;
            for (uint j = 0U; j < nb; ++j) {
                const int bi = lds_bidx[j];
                if (bi >= 0 && (uint)bi < cols) {
                    if ((uint)bi < mn) mn = (uint)bi;
                    if ((uint)bi > mx) mx = (uint)bi;
                }
            }
            lds_meta[4] = mn;
            lds_meta[5] = mx;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint bmin = lds_meta[4];
    const uint bmax = lds_meta[5];
    __global const float *row_ptr = (__global const float *)(src + (ulong)row * src_stride);
    const bool a16 = ((((ulong)row_ptr) & 15UL) == 0UL);
    const uint cols4 = cols >> 2;

    // Single-Pass Pigeonhole Top-2 + 3rd-Max Guard (ZERO atomics):
    // Track each thread's top-2 (t0,c0), (t1,c1) and 3rd-largest key t2.
    // The k-th largest of the 256 per-thread maxima t0 is an exact lower bound T_lb.
    // For T_lb > 0 and t2 < T_lb (true for >99.5% of threads), (t0,c0) and (t1,c1) already
    // capture ALL elements >= T_lb in this thread, eliminating the second DRAM read!
    uint t0 = 0U, t1 = 0U, t2 = 0U;
    uint c0 = 0xFFFFFFFFU, c1 = 0xFFFFFFFFU;
#define MF_TOPK_UPD(kv_, ci_) do { \
        const uint _kv = (kv_); \
        if (_kv > t2) { \
            if (_kv > t0) { t2 = t1; t1 = t0; c1 = c0; t0 = _kv; c0 = (ci_); } \
            else if (_kv > t1) { t2 = t1; t1 = _kv; c1 = (ci_); } \
            else { t2 = _kv; } \
        } \
    } while (0)
    if (a16) {
        __global const float4 *p4 = (__global const float4 *)row_ptr;
        for (uint i4 = lid; i4 < cols4; i4 += 256U) {
            const float4 v = p4[i4];
            const uint base = i4 << 2;
            const uint q0 = mf_f32_sort_key(mf_apply_sparse_bias(v.x, base + 0U, nb, bmin, bmax, lds_bidx, lds_bval));
            const uint q1 = mf_f32_sort_key(mf_apply_sparse_bias(v.y, base + 1U, nb, bmin, bmax, lds_bidx, lds_bval));
            const uint q2 = mf_f32_sort_key(mf_apply_sparse_bias(v.z, base + 2U, nb, bmin, bmax, lds_bidx, lds_bval));
            const uint q3 = mf_f32_sort_key(mf_apply_sparse_bias(v.w, base + 3U, nb, bmin, bmax, lds_bidx, lds_bval));
            if (max(max(q0, q1), max(q2, q3)) > t2) {
                MF_TOPK_UPD(q0, base + 0U);
                MF_TOPK_UPD(q1, base + 1U);
                MF_TOPK_UPD(q2, base + 2U);
                MF_TOPK_UPD(q3, base + 3U);
            }
        }
        for (uint c = (cols4 << 2) + lid; c < cols; c += 256U) {
            const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
            MF_TOPK_UPD(kv, c);
        }
    } else {
        for (uint c = lid; c < cols; c += 256U) {
            const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
            MF_TOPK_UPD(kv, c);
        }
    }
#undef MF_TOPK_UPD
    lds_key[lid] = t0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 256-element descending bitonic sort of per-thread maxima to find exact lower bound T_lb = lds_key[k - 1].
    for (uint size = 2U; size <= 256U; size <<= 1) {
        for (uint stride = size >> 1; stride > 0U; stride >>= 1) {
            if (lid < 128U) {
                const uint block = lid / stride;
                const uint pos = (block * 2U) * stride + (lid % stride);
                const uint partner = pos + stride;
                const bool desc = ((pos & size) == 0U);
                const uint ka = lds_key[pos];
                const uint kb = lds_key[partner];
                if (desc ? (ka < kb) : (ka > kb)) {
                    lds_key[pos] = kb;
                    lds_key[partner] = ka;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    const uint t_lb = lds_key[k - 1U];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Collect exact candidates >= t_lb:
    // Fast path (t_lb > 0 && t2 < t_lb): emit directly from registers (zero DRAM traffic!).
    // Rare path (t_lb == 0 || t2 >= t_lb): re-scan only this thread's elements.
    if (t_lb > 0U && t2 < t_lb) {
        if (t0 >= t_lb && c0 != 0xFFFFFFFFU) {
            const uint p = atomic_inc(&lds_meta[0]);
            if (p < 512U) { lds_key[p] = t0; lds_idx[p] = c0; }
        }
        if (t1 >= t_lb && c1 != 0xFFFFFFFFU) {
            const uint p = atomic_inc(&lds_meta[0]);
            if (p < 512U) { lds_key[p] = t1; lds_idx[p] = c1; }
        }
    } else {
        if (a16) {
            __global const float4 *p4 = (__global const float4 *)row_ptr;
            for (uint i4 = lid; i4 < cols4; i4 += 256U) {
                const float4 v = p4[i4];
                const uint base = i4 << 2;
                const uint q0 = mf_f32_sort_key(mf_apply_sparse_bias(v.x, base + 0U, nb, bmin, bmax, lds_bidx, lds_bval));
                if (q0 >= t_lb) { const uint p = atomic_inc(&lds_meta[0]); if (p < 512U) { lds_key[p] = q0; lds_idx[p] = base + 0U; } }
                const uint q1 = mf_f32_sort_key(mf_apply_sparse_bias(v.y, base + 1U, nb, bmin, bmax, lds_bidx, lds_bval));
                if (q1 >= t_lb) { const uint p = atomic_inc(&lds_meta[0]); if (p < 512U) { lds_key[p] = q1; lds_idx[p] = base + 1U; } }
                const uint q2 = mf_f32_sort_key(mf_apply_sparse_bias(v.z, base + 2U, nb, bmin, bmax, lds_bidx, lds_bval));
                if (q2 >= t_lb) { const uint p = atomic_inc(&lds_meta[0]); if (p < 512U) { lds_key[p] = q2; lds_idx[p] = base + 2U; } }
                const uint q3 = mf_f32_sort_key(mf_apply_sparse_bias(v.w, base + 3U, nb, bmin, bmax, lds_bidx, lds_bval));
                if (q3 >= t_lb) { const uint p = atomic_inc(&lds_meta[0]); if (p < 512U) { lds_key[p] = q3; lds_idx[p] = base + 3U; } }
            }
            for (uint c = (cols4 << 2) + lid; c < cols; c += 256U) {
                const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                if (kv >= t_lb) { const uint p = atomic_inc(&lds_meta[0]); if (p < 512U) { lds_key[p] = kv; lds_idx[p] = c; } }
            }
        } else {
            for (uint c = lid; c < cols; c += 256U) {
                const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                if (kv >= t_lb) { const uint p = atomic_inc(&lds_meta[0]); if (p < 512U) { lds_key[p] = kv; lds_idx[p] = c; } }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lds_meta[0] > 512U) {
        // Fallback for degenerate heavy-tie rows (>512 elements >= t_lb): exact 3-stage radix select.
        if (lid == 0U) lds_meta[0] = 0U;
        for (uint i = lid; i < 2048U; i += 256U) hist[i] = 0U;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint c = lid; c < cols; c += 256U) {
            const float v = mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval);
            atomic_inc(&hist[mf_f32_sort_key(v) >> 21]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0U) {
            uint acc = 0U;
            for (int b = 2047; b >= 0; --b) {
                const uint cnt = hist[b];
                if (acc + cnt >= k) {
                    lds_meta[1] = (uint)b;
                    lds_meta[2] = acc;
                    lds_meta[3] = cnt;
                    break;
                }
                acc += cnt;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint b_cut = lds_meta[1];
        const uint gt_cnt = lds_meta[2];
        const uint cut_cnt = lds_meta[3];
        if (gt_cnt + cut_cnt <= 512U) {
            for (uint c = lid; c < cols; c += 256U) {
                const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                if ((kv >> 21) >= b_cut) { const uint p = atomic_inc(&lds_meta[0]); lds_key[p] = kv; lds_idx[p] = c; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        } else {
            for (uint c = lid; c < cols; c += 256U) {
                const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                if ((kv >> 21) > b_cut) {
                    const uint p = atomic_inc(&lds_meta[0]);
                    lds_key[p] = kv;
                    lds_idx[p] = c;
                }
            }
            for (uint i = lid; i < 2048U; i += 256U) hist[i] = 0U;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint c = lid; c < cols; c += 256U) {
                const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                if ((kv >> 21) == b_cut) atomic_inc(&hist[(kv >> 10) & 2047U]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid == 0U) {
                uint acc = lds_meta[0];
                for (int b = 2047; b >= 0; --b) {
                    const uint cnt = hist[b];
                    if (acc + cnt >= k) {
                        lds_meta[1] = (uint)b;
                        lds_meta[2] = acc;
                        lds_meta[3] = cnt;
                        break;
                    }
                    acc += cnt;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const uint m_cut = lds_meta[1];
            const uint m_gt = lds_meta[2];
            const uint m_cnt = lds_meta[3];
            if (m_gt + m_cnt <= 512U) {
                for (uint c = lid; c < cols; c += 256U) {
                    const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                    if ((kv >> 21) == b_cut && ((kv >> 10) & 2047U) >= m_cut) {
                        const uint p = atomic_inc(&lds_meta[0]);
                        lds_key[p] = kv;
                        lds_idx[p] = c;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            } else {
                for (uint c = lid; c < cols; c += 256U) {
                    const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                    if ((kv >> 21) == b_cut && ((kv >> 10) & 2047U) > m_cut) {
                        const uint p = atomic_inc(&lds_meta[0]);
                        lds_key[p] = kv;
                        lds_idx[p] = c;
                    }
                }
                for (uint i = lid; i < 1024U; i += 256U) hist[i] = 0U;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint c = lid; c < cols; c += 256U) {
                    const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                    if ((kv >> 21) == b_cut && ((kv >> 10) & 2047U) == m_cut) atomic_inc(&hist[kv & 1023U]);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid == 0U) {
                    uint acc = lds_meta[0];
                    for (int b = 1023; b >= 0; --b) {
                        const uint cnt = hist[b];
                        if (acc + cnt >= k) {
                            lds_meta[1] = (uint)b;
                            lds_meta[2] = acc;
                            lds_meta[3] = cnt;
                            break;
                        }
                        acc += cnt;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                const uint l_cut = lds_meta[1];
                const uint exact_key = (b_cut << 21) | (m_cut << 10) | l_cut;
                for (uint c = lid; c < cols; c += 256U) {
                    const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                    if ((kv >> 21) == b_cut && ((kv >> 10) & 2047U) == m_cut && (kv & 1023U) > l_cut) {
                        const uint p = atomic_inc(&lds_meta[0]);
                        lds_key[p] = kv;
                        lds_idx[p] = c;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint base = 0U; base < cols && lds_meta[0] < k; base += 256U) {
                    const uint c = base + lid;
                    uint match = 0U;
                    if (c < cols) {
                        const uint kv = mf_f32_sort_key(mf_apply_sparse_bias(row_ptr[c], c, nb, bmin, bmax, lds_bidx, lds_bval));
                        match = (kv == exact_key) ? 1U : 0U;
                    }
                    hist[lid] = match;
                    barrier(CLK_LOCAL_MEM_FENCE);
                    if (lid == 0U) {
                        uint cur_n = lds_meta[0];
                        for (uint j = 0U; j < 256U && cur_n < k; ++j) {
                            if (hist[j]) {
                                lds_key[cur_n] = exact_key;
                                lds_idx[cur_n] = base + j;
                                ++cur_n;
                            }
                        }
                        lds_meta[0] = cur_n;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
        }
    }

    // Pad unused slots up to 512 with sentinels, then 512-element LDS bitonic sort (desc key, asc idx).
    const uint total_n = lds_meta[0];
    if (lid >= total_n) { lds_key[lid] = 0U; lds_idx[lid] = 0xFFFFFFFFU; }
    if (lid + 256U >= total_n) { lds_key[lid + 256U] = 0U; lds_idx[lid + 256U] = 0xFFFFFFFFU; }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint size = 2U; size <= 512U; size <<= 1) {
        for (uint stride = size >> 1; stride > 0U; stride >>= 1) {
            const uint block = lid / stride;
            const uint pos = (block * 2U) * stride + (lid % stride);
            const uint partner = pos + stride;
            const bool desc = ((pos & size) == 0U);
            const uint ka = lds_key[pos], ia = lds_idx[pos];
            const uint kb = lds_key[partner], ib = lds_idx[partner];
            const bool a_better = (ka > kb) || (ka == kb && ia < ib);
            if (desc ? (!a_better) : a_better) {
                lds_key[pos] = kb; lds_idx[pos] = ib;
                lds_key[partner] = ka; lds_idx[partner] = ia;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (lid < k) {
        const uint best_c = lds_idx[lid];
        __global int *out_i = (__global int *)(dst_idx + (ulong)row * dst_idx_stride);
        out_i[lid] = (int)best_c;
        if (dst_vals != 0) {
            __global float *out_v = (__global float *)(dst_vals + (ulong)row * dst_vals_stride);
            out_v[lid] = mf_apply_sparse_bias(row_ptr[best_c], best_c, nb, bmin, bmax, lds_bidx, lds_bval);
        }
    }
}

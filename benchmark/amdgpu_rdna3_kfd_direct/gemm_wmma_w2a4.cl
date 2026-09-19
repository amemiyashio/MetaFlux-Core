/* 256x256x32 Ping-Pong Double-Buffered W2A4 WMMA GEMM for gfx1103 (AMD Radeon 780M APU)
 *
 * Microarchitecture Innovations:
 * 1. Extreme Dual-Quantized (W2A4) Global DRAM Streaming:
 *    - Matrix A is INT4 (Activations: 0.5 bytes/elem) -> 50% DRAM bandwidth of FP16!
 *    - Matrix B is INT2 (Weights: 0.25 bytes/elem)  -> 75% DRAM bandwidth of FP16!
 *    - Total DRAM read traffic is reduced by 81.25% (1.536 GB vs 8.192 GB for 8192^3).
 * 2. On-The-Fly Vector Unpack to FP16 in Register Space:
 *    - Matrix A: uint2 (16 nibbles) unpacked to 2 x short8 (FP16) via unpack_int4_to_fp16.
 *    - Matrix B: uint (16 2-bit weights) unpacked to 2 x short8 (FP16) via unpack_int2_to_fp16.
 *    - Direct staging into 64 KiB Double-Buffered LDS.
 * 3. 64 KiB Double-Buffered (Ping-Pong) LDS Pipeline with 0 Register Spills.
 * 4. Native Hardware Wave32 FP32 WMMA Core:
 *    - v_wmma_f32_16x16x16_f16 with FP32 accumulation preserves 100% numerical stability.
 * 5. L2 Cache Tile Swizzling (TILE_X=32).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef char char16 __attribute__((ext_vector_type(16)));
typedef uint uint8 __attribute__((ext_vector_type(8)));

inline void unpack_int8_to_fp16(char16 raw, short8* out0, short8* out1) {
    half8 h0, h1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h0[i] = (half)raw[i];
        h1[i] = (half)raw[8 + i];
    }
    *out0 = *(short8*)&h0;
    *out1 = *(short8*)&h1;
}

inline void unpack_int2_to_fp16(uint raw, short8* out0, short8* out1) {
    half8 h0, h1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int nib = ((int)(raw << (30 - i * 2))) >> 30;
        h0[i] = (half)nib;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int nib = ((int)(raw << (14 - i * 2))) >> 30;
        h1[i] = (half)nib;
    }
    *out0 = *(short8*)&h0;
    *out1 = *(short8*)&h1;
}

inline void unpack_int4_to_fp16(uint2 raw, short8* out0, short8* out1) {
    half8 h0, h1;
    uint u0 = raw.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int nib = ((int)(u0 << (28 - i * 4))) >> 28;
        h0[i] = (half)nib;
    }
    uint u1 = raw.y;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int nib = ((int)(u1 << (28 - i * 4))) >> 28;
        h1[i] = (half)nib;
    }
    *out0 = *(short8*)&h0;
    *out1 = *(short8*)&h1;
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

#define LDS_A_STRIDE 32
#define LDS_B_STRIDE 256

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 8192 shorts = 16384 bytes
#define LDS_B_SIZE (BK * LDS_B_STRIDE) // 8192 shorts = 16384 bytes

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const uchar *a,
    __global const uchar *b,
    uint m, uint n, uint k) {

    // Total LDS = (16384 + 16384) * 2 = 65,536 bytes (exact 64 KiB WGP capacity)
    __local short lds_mem[32768];

    __local short* lds_a0 = lds_mem;                                  // byte offset 0
    __local short* lds_b0 = lds_mem + LDS_A_SIZE;                     // byte offset 16384
    __local short* lds_a1 = lds_mem + (LDS_A_SIZE + LDS_B_SIZE);        // byte offset 32768
    __local short* lds_b1 = lds_mem + (2 * LDS_A_SIZE + LDS_B_SIZE);    // byte offset 49152

    const uint tid = __builtin_amdgcn_workitem_id_x();

    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;

#ifndef TILE_X_OVERRIDE
#define TILE_X_OVERRIDE 32
#endif
    const uint TILE_X = (num_wg_x < TILE_X_OVERRIDE) ? num_wg_x : TILE_X_OVERRIDE;
    const uint full_stripes = num_wg_x / TILE_X;
    const uint rem_x = num_wg_x - full_stripes * TILE_X;
    const uint full_slots = full_stripes * TILE_X * num_wg_y;
    uint stripe_idx;
    uint x_off;
    uint swizzled_y;
    if (linear_wg < full_slots) {
        stripe_idx = linear_wg / (TILE_X * num_wg_y);
        const uint in_stripe = linear_wg % (TILE_X * num_wg_y);
        swizzled_y = in_stripe / TILE_X;
        const uint in_row = in_stripe % TILE_X;
        x_off = (swizzled_y & 1U) ? (TILE_X - 1U - in_row) : in_row;
    } else {
        stripe_idx = full_stripes;
        const uint lin2 = linear_wg - full_slots;
        swizzled_y = lin2 / rem_x;
        const uint in_row = lin2 % rem_x;
        x_off = (swizzled_y & 1U) ? (rem_x - 1U - in_row) : in_row;
    }
    const uint swizzled_x = stripe_idx * TILE_X + x_off;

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
    const uint a_swiz = (a_sub_row & 2) ? 16 : 0;
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;

    /* Base addresses for B in LDS buffers 0 and 1 */
    const uint lds_b0_base = (uint)(uintptr_t)&lds_b0[warp_n + b_sub_col];
    const uint lds_b1_base = (uint)(uintptr_t)&lds_b1[warp_n + b_sub_col];

    /* Matrix A Staging Setup: 512 threads load 256 rows x 32 cols of INT4 (packed 2 per byte).
     * Each thread loads 16 nibbles = 8 bytes = uint2.
     * tid >> 1: row (0..255), (tid & 1) << 4: col in nibbles (0 or 16).
     */
    const uint a_load_row = tid >> 1;
    const uint a_load_col_nib = (tid & 1) << 4;
    const uint a_load_col_bytes = a_load_col_nib >> 1;
    const uint a_swiz_col = a_load_col_nib ^ ((a_load_row & 2) ? 16 : 0);
    const uint lds_a_off0 = a_load_row * LDS_A_STRIDE + a_swiz_col;
    const uint lds_a_off1 = a_load_row * LDS_A_STRIDE + a_swiz_col + 8;

    const ulong global_a_byte_idx = (ulong)(block_row + a_load_row) * (ulong)(k >> 1) + (ulong)a_load_col_bytes;
    __global const uint2* a_ptr = (__global const uint2*)((__global const uchar*)a + global_a_byte_idx);
    const ulong a_step = 2; // 32 nibbles = 16 bytes = 2 x uint2

    /* Matrix B Staging Setup: 512 threads load 32 rows x 256 cols of INT2 (packed 4 per byte).
     * Each thread loads 16 elements = 4 bytes = 1 uint.
     * tid >> 4: row (0..31), (tid & 15) << 4: col (0, 16..240).
     */
    const uint b_k = tid >> 4;           // 0..31
    const uint b_col = (tid & 15) << 4;  // 0, 16, 32... 240
    const uint lds_b_off0 = b_k * LDS_B_STRIDE + b_col;
    const uint lds_b_off1 = b_k * LDS_B_STRIDE + b_col + 8;

    const ulong global_b_byte_idx = (ulong)b_k * (ulong)(n >> 2) + (ulong)((block_col + b_col) >> 2);
    __global const uint* b_ptr = (__global const uint*)((__global const uchar*)b + global_b_byte_idx);
    const ulong b_step = 2 * (ulong)n;

    /* PROLOGUE:
     * 1. Issue Global Loads for Tile 0 and Tile 1 into registers.
     * 2. Store Tile 0 into Buffer 0.
     * 3. Sync Buffer 0.
     */
    uint2 cur_raw_a = *a_ptr;
    a_ptr += a_step;
    uint cur_raw_b = *b_ptr;
    b_ptr += b_step;

    uint2 next_raw_a = *a_ptr;
    a_ptr += a_step;
    uint next_raw_b = *b_ptr;
    b_ptr += b_step;

    short8 cur_va0, cur_va1;
    unpack_int4_to_fp16(cur_raw_a, &cur_va0, &cur_va1);
    short8 cur_vb0, cur_vb1;
    unpack_int2_to_fp16(cur_raw_b, &cur_vb0, &cur_vb1);

    *(__local short8*)(&lds_a0[lds_a_off0]) = cur_va0;
    *(__local short8*)(&lds_a0[lds_a_off1]) = cur_va1;
    *(__local short8*)(&lds_b0[lds_b_off0]) = cur_vb0;
    *(__local short8*)(&lds_b0[lds_b_off1]) = cur_vb1;

    // Wait for Tile 0 to be established in Buffer 0
    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const uint num_pairs = (ktiles - 2) >> 1;

    /* MAIN UNROLLED PING-PONG LOOP */
    for (uint p = 0; p < num_pairs; ++p) {

        /* =====================================================================
         * SUB-ITERATION 0:
         * Compute WMMA from Buffer 0.
         * Write prefetched next_raw_a/next_raw_b into Buffer 1.
         * Asynchronously load next cur_raw_a/cur_raw_b from global DRAM.
         * ===================================================================== */
        cur_raw_a = *a_ptr;
        a_ptr += a_step;
        cur_raw_b = *b_ptr;
        b_ptr += b_step;

        short8 next_va0, next_va1;
        unpack_int4_to_fp16(next_raw_a, &next_va0, &next_va1);
        short8 next_vb0, next_vb1;
        unpack_int2_to_fp16(next_raw_b, &next_vb0, &next_vb1);

        *(__local short8*)(&lds_a1[lds_a_off0]) = next_va0;
        *(__local short8*)(&lds_a1[lds_a_off1]) = next_va1;
        *(__local short8*)(&lds_b1[lds_b_off0]) = next_vb0;
        *(__local short8*)(&lds_b1[lds_b_off1]) = next_vb1;

        // --- kf = 0 on Buffer 0 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + a_swiz]);
            }

            uint8 b_reg[4];

            // Phase 1 (low halves)
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:1024\n"
                "ds_load_u16_d16 %2, %16 offset:2048\n"
                "ds_load_u16_d16 %3, %16 offset:3072\n"
                "ds_load_u16_d16 %4, %16 offset:4096\n"
                "ds_load_u16_d16 %5, %16 offset:5120\n"
                "ds_load_u16_d16 %6, %16 offset:6144\n"
                "ds_load_u16_d16 %7, %16 offset:7168\n"
                "ds_load_u16_d16 %8, %16 offset:32\n"
                "ds_load_u16_d16 %9, %16 offset:1056\n"
                "ds_load_u16_d16 %10, %16 offset:2080\n"
                "ds_load_u16_d16 %11, %16 offset:3104\n"
                "ds_load_u16_d16 %12, %16 offset:4128\n"
                "ds_load_u16_d16 %13, %16 offset:5152\n"
                "ds_load_u16_d16 %14, %16 offset:6176\n"
                "ds_load_u16_d16 %15, %16 offset:7200\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b0_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:64\n"
                "ds_load_u16_d16 %1, %16 offset:1088\n"
                "ds_load_u16_d16 %2, %16 offset:2112\n"
                "ds_load_u16_d16 %3, %16 offset:3136\n"
                "ds_load_u16_d16 %4, %16 offset:4160\n"
                "ds_load_u16_d16 %5, %16 offset:5184\n"
                "ds_load_u16_d16 %6, %16 offset:6208\n"
                "ds_load_u16_d16 %7, %16 offset:7232\n"
                "ds_load_u16_d16 %8, %16 offset:96\n"
                "ds_load_u16_d16 %9, %16 offset:1120\n"
                "ds_load_u16_d16 %10, %16 offset:2144\n"
                "ds_load_u16_d16 %11, %16 offset:3168\n"
                "ds_load_u16_d16 %12, %16 offset:4192\n"
                "ds_load_u16_d16 %13, %16 offset:5216\n"
                "ds_load_u16_d16 %14, %16 offset:6240\n"
                "ds_load_u16_d16 %15, %16 offset:7264\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b0_base)
            );

            // Phase 2 (high halves)
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:512\n"
                "ds_load_u16_d16_hi %1, %16 offset:1536\n"
                "ds_load_u16_d16_hi %2, %16 offset:2560\n"
                "ds_load_u16_d16_hi %3, %16 offset:3584\n"
                "ds_load_u16_d16_hi %4, %16 offset:4608\n"
                "ds_load_u16_d16_hi %5, %16 offset:5632\n"
                "ds_load_u16_d16_hi %6, %16 offset:6656\n"
                "ds_load_u16_d16_hi %7, %16 offset:7680\n"
                "ds_load_u16_d16_hi %8, %16 offset:544\n"
                "ds_load_u16_d16_hi %9, %16 offset:1568\n"
                "ds_load_u16_d16_hi %10, %16 offset:2592\n"
                "ds_load_u16_d16_hi %11, %16 offset:3616\n"
                "ds_load_u16_d16_hi %12, %16 offset:4640\n"
                "ds_load_u16_d16_hi %13, %16 offset:5664\n"
                "ds_load_u16_d16_hi %14, %16 offset:6688\n"
                "ds_load_u16_d16_hi %15, %16 offset:7712\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b0_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:576\n"
                "ds_load_u16_d16_hi %1, %16 offset:1600\n"
                "ds_load_u16_d16_hi %2, %16 offset:2624\n"
                "ds_load_u16_d16_hi %3, %16 offset:3648\n"
                "ds_load_u16_d16_hi %4, %16 offset:4672\n"
                "ds_load_u16_d16_hi %5, %16 offset:5696\n"
                "ds_load_u16_d16_hi %6, %16 offset:6720\n"
                "ds_load_u16_d16_hi %7, %16 offset:7744\n"
                "ds_load_u16_d16_hi %8, %16 offset:608\n"
                "ds_load_u16_d16_hi %9, %16 offset:1632\n"
                "ds_load_u16_d16_hi %10, %16 offset:2656\n"
                "ds_load_u16_d16_hi %11, %16 offset:3680\n"
                "ds_load_u16_d16_hi %12, %16 offset:4704\n"
                "ds_load_u16_d16_hi %13, %16 offset:5728\n"
                "ds_load_u16_d16_hi %14, %16 offset:6752\n"
                "ds_load_u16_d16_hi %15, %16 offset:7776\n"
                : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
                  "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
                  "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
                  "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
                : "v"(lds_b0_base)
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

        // --- kf = 16 on Buffer 0 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
            }

            uint8 b_reg[4];

            // Phase 1 (low halves, +8192 offset)
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:8192\n"
                "ds_load_u16_d16 %1, %16 offset:9216\n"
                "ds_load_u16_d16 %2, %16 offset:10240\n"
                "ds_load_u16_d16 %3, %16 offset:11264\n"
                "ds_load_u16_d16 %4, %16 offset:12288\n"
                "ds_load_u16_d16 %5, %16 offset:13312\n"
                "ds_load_u16_d16 %6, %16 offset:14336\n"
                "ds_load_u16_d16 %7, %16 offset:15360\n"
                "ds_load_u16_d16 %8, %16 offset:8224\n"
                "ds_load_u16_d16 %9, %16 offset:9248\n"
                "ds_load_u16_d16 %10, %16 offset:10272\n"
                "ds_load_u16_d16 %11, %16 offset:11296\n"
                "ds_load_u16_d16 %12, %16 offset:12320\n"
                "ds_load_u16_d16 %13, %16 offset:13344\n"
                "ds_load_u16_d16 %14, %16 offset:14368\n"
                "ds_load_u16_d16 %15, %16 offset:15392\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b0_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:8256\n"
                "ds_load_u16_d16 %1, %16 offset:9280\n"
                "ds_load_u16_d16 %2, %16 offset:10304\n"
                "ds_load_u16_d16 %3, %16 offset:11328\n"
                "ds_load_u16_d16 %4, %16 offset:12352\n"
                "ds_load_u16_d16 %5, %16 offset:13376\n"
                "ds_load_u16_d16 %6, %16 offset:14400\n"
                "ds_load_u16_d16 %7, %16 offset:15424\n"
                "ds_load_u16_d16 %8, %16 offset:8288\n"
                "ds_load_u16_d16 %9, %16 offset:9312\n"
                "ds_load_u16_d16 %10, %16 offset:10336\n"
                "ds_load_u16_d16 %11, %16 offset:11360\n"
                "ds_load_u16_d16 %12, %16 offset:12384\n"
                "ds_load_u16_d16 %13, %16 offset:13408\n"
                "ds_load_u16_d16 %14, %16 offset:14432\n"
                "ds_load_u16_d16 %15, %16 offset:15456\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b0_base)
            );

            // Phase 2 (high halves, +8704 base)
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:8704\n"
                "ds_load_u16_d16_hi %1, %16 offset:9728\n"
                "ds_load_u16_d16_hi %2, %16 offset:10752\n"
                "ds_load_u16_d16_hi %3, %16 offset:11776\n"
                "ds_load_u16_d16_hi %4, %16 offset:12800\n"
                "ds_load_u16_d16_hi %5, %16 offset:13824\n"
                "ds_load_u16_d16_hi %6, %16 offset:14848\n"
                "ds_load_u16_d16_hi %7, %16 offset:15872\n"
                "ds_load_u16_d16_hi %8, %16 offset:8736\n"
                "ds_load_u16_d16_hi %9, %16 offset:9760\n"
                "ds_load_u16_d16_hi %10, %16 offset:10784\n"
                "ds_load_u16_d16_hi %11, %16 offset:11808\n"
                "ds_load_u16_d16_hi %12, %16 offset:12832\n"
                "ds_load_u16_d16_hi %13, %16 offset:13856\n"
                "ds_load_u16_d16_hi %14, %16 offset:14880\n"
                "ds_load_u16_d16_hi %15, %16 offset:15904\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b0_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:8768\n"
                "ds_load_u16_d16_hi %1, %16 offset:9792\n"
                "ds_load_u16_d16_hi %2, %16 offset:10816\n"
                "ds_load_u16_d16_hi %3, %16 offset:11840\n"
                "ds_load_u16_d16_hi %4, %16 offset:12864\n"
                "ds_load_u16_d16_hi %5, %16 offset:13888\n"
                "ds_load_u16_d16_hi %6, %16 offset:14912\n"
                "ds_load_u16_d16_hi %7, %16 offset:15936\n"
                "ds_load_u16_d16_hi %8, %16 offset:8800\n"
                "ds_load_u16_d16_hi %9, %16 offset:9824\n"
                "ds_load_u16_d16_hi %10, %16 offset:10848\n"
                "ds_load_u16_d16_hi %11, %16 offset:11872\n"
                "ds_load_u16_d16_hi %12, %16 offset:12896\n"
                "ds_load_u16_d16_hi %13, %16 offset:13920\n"
                "ds_load_u16_d16_hi %14, %16 offset:14944\n"
                "ds_load_u16_d16_hi %15, %16 offset:15968\n"
                : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
                  "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
                  "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
                  "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
                : "v"(lds_b0_base)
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

        // Single barrier: Buffer 1 is ready to read, Buffer 0 finished reading
        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");


        /* =====================================================================
         * SUB-ITERATION 1:
         * Compute WMMA from Buffer 1.
         * Write prefetched cur_raw_a/cur_raw_b into Buffer 0.
         * Asynchronously load next next_raw_a/next_raw_b from global DRAM.
         * ===================================================================== */
        next_raw_a = *a_ptr;
        a_ptr += a_step;
        next_raw_b = *b_ptr;
        b_ptr += b_step;

        unpack_int4_to_fp16(cur_raw_a, &cur_va0, &cur_va1);
        unpack_int2_to_fp16(cur_raw_b, &cur_vb0, &cur_vb1);

        *(__local short8*)(&lds_a0[lds_a_off0]) = cur_va0;
        *(__local short8*)(&lds_a0[lds_a_off1]) = cur_va1;
        *(__local short8*)(&lds_b0[lds_b_off0]) = cur_vb0;
        *(__local short8*)(&lds_b0[lds_b_off1]) = cur_vb1;

        // --- kf = 0 on Buffer 1 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + a_swiz]);
            }

            uint8 b_reg[4];

            // Phase 1 (low halves)
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:1024\n"
                "ds_load_u16_d16 %2, %16 offset:2048\n"
                "ds_load_u16_d16 %3, %16 offset:3072\n"
                "ds_load_u16_d16 %4, %16 offset:4096\n"
                "ds_load_u16_d16 %5, %16 offset:5120\n"
                "ds_load_u16_d16 %6, %16 offset:6144\n"
                "ds_load_u16_d16 %7, %16 offset:7168\n"
                "ds_load_u16_d16 %8, %16 offset:32\n"
                "ds_load_u16_d16 %9, %16 offset:1056\n"
                "ds_load_u16_d16 %10, %16 offset:2080\n"
                "ds_load_u16_d16 %11, %16 offset:3104\n"
                "ds_load_u16_d16 %12, %16 offset:4128\n"
                "ds_load_u16_d16 %13, %16 offset:5152\n"
                "ds_load_u16_d16 %14, %16 offset:6176\n"
                "ds_load_u16_d16 %15, %16 offset:7200\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b1_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:64\n"
                "ds_load_u16_d16 %1, %16 offset:1088\n"
                "ds_load_u16_d16 %2, %16 offset:2112\n"
                "ds_load_u16_d16 %3, %16 offset:3136\n"
                "ds_load_u16_d16 %4, %16 offset:4160\n"
                "ds_load_u16_d16 %5, %16 offset:5184\n"
                "ds_load_u16_d16 %6, %16 offset:6208\n"
                "ds_load_u16_d16 %7, %16 offset:7232\n"
                "ds_load_u16_d16 %8, %16 offset:96\n"
                "ds_load_u16_d16 %9, %16 offset:1120\n"
                "ds_load_u16_d16 %10, %16 offset:2144\n"
                "ds_load_u16_d16 %11, %16 offset:3168\n"
                "ds_load_u16_d16 %12, %16 offset:4192\n"
                "ds_load_u16_d16 %13, %16 offset:5216\n"
                "ds_load_u16_d16 %14, %16 offset:6240\n"
                "ds_load_u16_d16 %15, %16 offset:7264\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b1_base)
            );

            // Phase 2 (high halves)
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:512\n"
                "ds_load_u16_d16_hi %1, %16 offset:1536\n"
                "ds_load_u16_d16_hi %2, %16 offset:2560\n"
                "ds_load_u16_d16_hi %3, %16 offset:3584\n"
                "ds_load_u16_d16_hi %4, %16 offset:4608\n"
                "ds_load_u16_d16_hi %5, %16 offset:5632\n"
                "ds_load_u16_d16_hi %6, %16 offset:6656\n"
                "ds_load_u16_d16_hi %7, %16 offset:7680\n"
                "ds_load_u16_d16_hi %8, %16 offset:544\n"
                "ds_load_u16_d16_hi %9, %16 offset:1568\n"
                "ds_load_u16_d16_hi %10, %16 offset:2592\n"
                "ds_load_u16_d16_hi %11, %16 offset:3616\n"
                "ds_load_u16_d16_hi %12, %16 offset:4640\n"
                "ds_load_u16_d16_hi %13, %16 offset:5664\n"
                "ds_load_u16_d16_hi %14, %16 offset:6688\n"
                "ds_load_u16_d16_hi %15, %16 offset:7712\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b1_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:576\n"
                "ds_load_u16_d16_hi %1, %16 offset:1600\n"
                "ds_load_u16_d16_hi %2, %16 offset:2624\n"
                "ds_load_u16_d16_hi %3, %16 offset:3648\n"
                "ds_load_u16_d16_hi %4, %16 offset:4672\n"
                "ds_load_u16_d16_hi %5, %16 offset:5696\n"
                "ds_load_u16_d16_hi %6, %16 offset:6720\n"
                "ds_load_u16_d16_hi %7, %16 offset:7744\n"
                "ds_load_u16_d16_hi %8, %16 offset:608\n"
                "ds_load_u16_d16_hi %9, %16 offset:1632\n"
                "ds_load_u16_d16_hi %10, %16 offset:2656\n"
                "ds_load_u16_d16_hi %11, %16 offset:3680\n"
                "ds_load_u16_d16_hi %12, %16 offset:4704\n"
                "ds_load_u16_d16_hi %13, %16 offset:5728\n"
                "ds_load_u16_d16_hi %14, %16 offset:6752\n"
                "ds_load_u16_d16_hi %15, %16 offset:7776\n"
                : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
                  "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
                  "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
                  "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
                : "v"(lds_b1_base)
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

        // --- kf = 16 on Buffer 1 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
            }

            uint8 b_reg[4];

            // Phase 1 (low halves, +8192 offset)
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:8192\n"
                "ds_load_u16_d16 %1, %16 offset:9216\n"
                "ds_load_u16_d16 %2, %16 offset:10240\n"
                "ds_load_u16_d16 %3, %16 offset:11264\n"
                "ds_load_u16_d16 %4, %16 offset:12288\n"
                "ds_load_u16_d16 %5, %16 offset:13312\n"
                "ds_load_u16_d16 %6, %16 offset:14336\n"
                "ds_load_u16_d16 %7, %16 offset:15360\n"
                "ds_load_u16_d16 %8, %16 offset:8224\n"
                "ds_load_u16_d16 %9, %16 offset:9248\n"
                "ds_load_u16_d16 %10, %16 offset:10272\n"
                "ds_load_u16_d16 %11, %16 offset:11296\n"
                "ds_load_u16_d16 %12, %16 offset:12320\n"
                "ds_load_u16_d16 %13, %16 offset:13344\n"
                "ds_load_u16_d16 %14, %16 offset:14368\n"
                "ds_load_u16_d16 %15, %16 offset:15392\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b1_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:8256\n"
                "ds_load_u16_d16 %1, %16 offset:9280\n"
                "ds_load_u16_d16 %2, %16 offset:10304\n"
                "ds_load_u16_d16 %3, %16 offset:11328\n"
                "ds_load_u16_d16 %4, %16 offset:12352\n"
                "ds_load_u16_d16 %5, %16 offset:13376\n"
                "ds_load_u16_d16 %6, %16 offset:14400\n"
                "ds_load_u16_d16 %7, %16 offset:15424\n"
                "ds_load_u16_d16 %8, %16 offset:8288\n"
                "ds_load_u16_d16 %9, %16 offset:9312\n"
                "ds_load_u16_d16 %10, %16 offset:10336\n"
                "ds_load_u16_d16 %11, %16 offset:11360\n"
                "ds_load_u16_d16 %12, %16 offset:12384\n"
                "ds_load_u16_d16 %13, %16 offset:13408\n"
                "ds_load_u16_d16 %14, %16 offset:14432\n"
                "ds_load_u16_d16 %15, %16 offset:15456\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b1_base)
            );

            // Phase 2 (high halves, +8704 base)
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:8704\n"
                "ds_load_u16_d16_hi %1, %16 offset:9728\n"
                "ds_load_u16_d16_hi %2, %16 offset:10752\n"
                "ds_load_u16_d16_hi %3, %16 offset:11776\n"
                "ds_load_u16_d16_hi %4, %16 offset:12800\n"
                "ds_load_u16_d16_hi %5, %16 offset:13824\n"
                "ds_load_u16_d16_hi %6, %16 offset:14848\n"
                "ds_load_u16_d16_hi %7, %16 offset:15872\n"
                "ds_load_u16_d16_hi %8, %16 offset:8736\n"
                "ds_load_u16_d16_hi %9, %16 offset:9760\n"
                "ds_load_u16_d16_hi %10, %16 offset:10784\n"
                "ds_load_u16_d16_hi %11, %16 offset:11808\n"
                "ds_load_u16_d16_hi %12, %16 offset:12832\n"
                "ds_load_u16_d16_hi %13, %16 offset:13856\n"
                "ds_load_u16_d16_hi %14, %16 offset:14880\n"
                "ds_load_u16_d16_hi %15, %16 offset:15904\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b1_base)
            );
            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:8768\n"
                "ds_load_u16_d16_hi %1, %16 offset:9792\n"
                "ds_load_u16_d16_hi %2, %16 offset:10816\n"
                "ds_load_u16_d16_hi %3, %16 offset:11840\n"
                "ds_load_u16_d16_hi %4, %16 offset:12864\n"
                "ds_load_u16_d16_hi %5, %16 offset:13888\n"
                "ds_load_u16_d16_hi %6, %16 offset:14912\n"
                "ds_load_u16_d16_hi %7, %16 offset:15936\n"
                "ds_load_u16_d16_hi %8, %16 offset:8800\n"
                "ds_load_u16_d16_hi %9, %16 offset:9824\n"
                "ds_load_u16_d16_hi %10, %16 offset:10848\n"
                "ds_load_u16_d16_hi %11, %16 offset:11872\n"
                "ds_load_u16_d16_hi %12, %16 offset:12896\n"
                "ds_load_u16_d16_hi %13, %16 offset:13920\n"
                "ds_load_u16_d16_hi %14, %16 offset:14944\n"
                "ds_load_u16_d16_hi %15, %16 offset:15968\n"
                : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
                  "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
                  "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
                  "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
                : "v"(lds_b1_base)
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

        // Single barrier: Buffer 0 is ready to read, Buffer 1 finished reading
        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
    }

    /* EPILOGUE: Compute the final 2 tiles (Buffer 0 and Buffer 1) */
    // 1. Store the final tile (next_raw_a/next_raw_b) into Buffer 1
    short8 next_va0, next_va1;
    unpack_int4_to_fp16(next_raw_a, &next_va0, &next_va1);
    short8 next_vb0, next_vb1;
    unpack_int2_to_fp16(next_raw_b, &next_vb0, &next_vb1);

    *(__local short8*)(&lds_a1[lds_a_off0]) = next_va0;
    *(__local short8*)(&lds_a1[lds_a_off1]) = next_va1;
    *(__local short8*)(&lds_b1[lds_b_off0]) = next_vb0;
    *(__local short8*)(&lds_b1[lds_b_off1]) = next_vb1;

    // 2. Compute tile ktiles - 2 from Buffer 0
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + a_swiz]);
        }
        uint8 b_reg[4];
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:0\n"
            "ds_load_u16_d16 %1, %16 offset:1024\n"
            "ds_load_u16_d16 %2, %16 offset:2048\n"
            "ds_load_u16_d16 %3, %16 offset:3072\n"
            "ds_load_u16_d16 %4, %16 offset:4096\n"
            "ds_load_u16_d16 %5, %16 offset:5120\n"
            "ds_load_u16_d16 %6, %16 offset:6144\n"
            "ds_load_u16_d16 %7, %16 offset:7168\n"
            "ds_load_u16_d16 %8, %16 offset:32\n"
            "ds_load_u16_d16 %9, %16 offset:1056\n"
            "ds_load_u16_d16 %10, %16 offset:2080\n"
            "ds_load_u16_d16 %11, %16 offset:3104\n"
            "ds_load_u16_d16 %12, %16 offset:4128\n"
            "ds_load_u16_d16 %13, %16 offset:5152\n"
            "ds_load_u16_d16 %14, %16 offset:6176\n"
            "ds_load_u16_d16 %15, %16 offset:7200\n"
            : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
              "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
              "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
              "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
            : "v"(lds_b0_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:64\n"
            "ds_load_u16_d16 %1, %16 offset:1088\n"
            "ds_load_u16_d16 %2, %16 offset:2112\n"
            "ds_load_u16_d16 %3, %16 offset:3136\n"
            "ds_load_u16_d16 %4, %16 offset:4160\n"
            "ds_load_u16_d16 %5, %16 offset:5184\n"
            "ds_load_u16_d16 %6, %16 offset:6208\n"
            "ds_load_u16_d16 %7, %16 offset:7232\n"
            "ds_load_u16_d16 %8, %16 offset:96\n"
            "ds_load_u16_d16 %9, %16 offset:1120\n"
            "ds_load_u16_d16 %10, %16 offset:2144\n"
            "ds_load_u16_d16 %11, %16 offset:3168\n"
            "ds_load_u16_d16 %12, %16 offset:4192\n"
            "ds_load_u16_d16 %13, %16 offset:5216\n"
            "ds_load_u16_d16 %14, %16 offset:6240\n"
            "ds_load_u16_d16 %15, %16 offset:7264\n"
            : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
              "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
              "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
              "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
            : "v"(lds_b0_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:512\n"
            "ds_load_u16_d16_hi %1, %16 offset:1536\n"
            "ds_load_u16_d16_hi %2, %16 offset:2560\n"
            "ds_load_u16_d16_hi %3, %16 offset:3584\n"
            "ds_load_u16_d16_hi %4, %16 offset:4608\n"
            "ds_load_u16_d16_hi %5, %16 offset:5632\n"
            "ds_load_u16_d16_hi %6, %16 offset:6656\n"
            "ds_load_u16_d16_hi %7, %16 offset:7680\n"
            "ds_load_u16_d16_hi %8, %16 offset:544\n"
            "ds_load_u16_d16_hi %9, %16 offset:1568\n"
            "ds_load_u16_d16_hi %10, %16 offset:2592\n"
            "ds_load_u16_d16_hi %11, %16 offset:3616\n"
            "ds_load_u16_d16_hi %12, %16 offset:4640\n"
            "ds_load_u16_d16_hi %13, %16 offset:5664\n"
            "ds_load_u16_d16_hi %14, %16 offset:6688\n"
            "ds_load_u16_d16_hi %15, %16 offset:7712\n"
            : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
              "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
              "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
              "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
            : "v"(lds_b0_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:576\n"
            "ds_load_u16_d16_hi %1, %16 offset:1600\n"
            "ds_load_u16_d16_hi %2, %16 offset:2624\n"
            "ds_load_u16_d16_hi %3, %16 offset:3648\n"
            "ds_load_u16_d16_hi %4, %16 offset:4672\n"
            "ds_load_u16_d16_hi %5, %16 offset:5696\n"
            "ds_load_u16_d16_hi %6, %16 offset:6720\n"
            "ds_load_u16_d16_hi %7, %16 offset:7744\n"
            "ds_load_u16_d16_hi %8, %16 offset:608\n"
            "ds_load_u16_d16_hi %9, %16 offset:1632\n"
            "ds_load_u16_d16_hi %10, %16 offset:2656\n"
            "ds_load_u16_d16_hi %11, %16 offset:3680\n"
            "ds_load_u16_d16_hi %12, %16 offset:4704\n"
            "ds_load_u16_d16_hi %13, %16 offset:5728\n"
            "ds_load_u16_d16_hi %14, %16 offset:6752\n"
            "ds_load_u16_d16_hi %15, %16 offset:7776\n"
            : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
              "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
              "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
              "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
            : "v"(lds_b0_base)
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
        // kf = 16
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
        }
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:8192\n"
            "ds_load_u16_d16 %1, %16 offset:9216\n"
            "ds_load_u16_d16 %2, %16 offset:10240\n"
            "ds_load_u16_d16 %3, %16 offset:11264\n"
            "ds_load_u16_d16 %4, %16 offset:12288\n"
            "ds_load_u16_d16 %5, %16 offset:13312\n"
            "ds_load_u16_d16 %6, %16 offset:14336\n"
            "ds_load_u16_d16 %7, %16 offset:15360\n"
            "ds_load_u16_d16 %8, %16 offset:8224\n"
            "ds_load_u16_d16 %9, %16 offset:9248\n"
            "ds_load_u16_d16 %10, %16 offset:10272\n"
            "ds_load_u16_d16 %11, %16 offset:11296\n"
            "ds_load_u16_d16 %12, %16 offset:12320\n"
            "ds_load_u16_d16 %13, %16 offset:13344\n"
            "ds_load_u16_d16 %14, %16 offset:14368\n"
            "ds_load_u16_d16 %15, %16 offset:15392\n"
            : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
              "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
              "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
              "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
            : "v"(lds_b0_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:8256\n"
            "ds_load_u16_d16 %1, %16 offset:9280\n"
            "ds_load_u16_d16 %2, %16 offset:10304\n"
            "ds_load_u16_d16 %3, %16 offset:11328\n"
            "ds_load_u16_d16 %4, %16 offset:12352\n"
            "ds_load_u16_d16 %5, %16 offset:13376\n"
            "ds_load_u16_d16 %6, %16 offset:14400\n"
            "ds_load_u16_d16 %7, %16 offset:15424\n"
            "ds_load_u16_d16 %8, %16 offset:8288\n"
            "ds_load_u16_d16 %9, %16 offset:9312\n"
            "ds_load_u16_d16 %10, %16 offset:10336\n"
            "ds_load_u16_d16 %11, %16 offset:11360\n"
            "ds_load_u16_d16 %12, %16 offset:12384\n"
            "ds_load_u16_d16 %13, %16 offset:13408\n"
            "ds_load_u16_d16 %14, %16 offset:14432\n"
            "ds_load_u16_d16 %15, %16 offset:15456\n"
            : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
              "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
              "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
              "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
            : "v"(lds_b0_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:8704\n"
            "ds_load_u16_d16_hi %1, %16 offset:9728\n"
            "ds_load_u16_d16_hi %2, %16 offset:10752\n"
            "ds_load_u16_d16_hi %3, %16 offset:11776\n"
            "ds_load_u16_d16_hi %4, %16 offset:12800\n"
            "ds_load_u16_d16_hi %5, %16 offset:13824\n"
            "ds_load_u16_d16_hi %6, %16 offset:14848\n"
            "ds_load_u16_d16_hi %7, %16 offset:15872\n"
            "ds_load_u16_d16_hi %8, %16 offset:8736\n"
            "ds_load_u16_d16_hi %9, %16 offset:9760\n"
            "ds_load_u16_d16_hi %10, %16 offset:10784\n"
            "ds_load_u16_d16_hi %11, %16 offset:11808\n"
            "ds_load_u16_d16_hi %12, %16 offset:12832\n"
            "ds_load_u16_d16_hi %13, %16 offset:13856\n"
            "ds_load_u16_d16_hi %14, %16 offset:14880\n"
            "ds_load_u16_d16_hi %15, %16 offset:15904\n"
            : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
              "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
              "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
              "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
            : "v"(lds_b0_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:8768\n"
            "ds_load_u16_d16_hi %1, %16 offset:9792\n"
            "ds_load_u16_d16_hi %2, %16 offset:10816\n"
            "ds_load_u16_d16_hi %3, %16 offset:11840\n"
            "ds_load_u16_d16_hi %4, %16 offset:12864\n"
            "ds_load_u16_d16_hi %5, %16 offset:13888\n"
            "ds_load_u16_d16_hi %6, %16 offset:14912\n"
            "ds_load_u16_d16_hi %7, %16 offset:15936\n"
            "ds_load_u16_d16_hi %8, %16 offset:8800\n"
            "ds_load_u16_d16_hi %9, %16 offset:9824\n"
            "ds_load_u16_d16_hi %10, %16 offset:10848\n"
            "ds_load_u16_d16_hi %11, %16 offset:11872\n"
            "ds_load_u16_d16_hi %12, %16 offset:12896\n"
            "ds_load_u16_d16_hi %13, %16 offset:13920\n"
            "ds_load_u16_d16_hi %14, %16 offset:14944\n"
            "ds_load_u16_d16_hi %15, %16 offset:15968\n"
            : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
              "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
              "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
              "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
            : "v"(lds_b0_base)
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

    // Sync Buffer 1 for final tile
    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    // 3. Compute final tile ktiles - 1 from Buffer 1
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + a_swiz]);
        }
        uint8 b_reg[4];
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:0\n"
            "ds_load_u16_d16 %1, %16 offset:1024\n"
            "ds_load_u16_d16 %2, %16 offset:2048\n"
            "ds_load_u16_d16 %3, %16 offset:3072\n"
            "ds_load_u16_d16 %4, %16 offset:4096\n"
            "ds_load_u16_d16 %5, %16 offset:5120\n"
            "ds_load_u16_d16 %6, %16 offset:6144\n"
            "ds_load_u16_d16 %7, %16 offset:7168\n"
            "ds_load_u16_d16 %8, %16 offset:32\n"
            "ds_load_u16_d16 %9, %16 offset:1056\n"
            "ds_load_u16_d16 %10, %16 offset:2080\n"
            "ds_load_u16_d16 %11, %16 offset:3104\n"
            "ds_load_u16_d16 %12, %16 offset:4128\n"
            "ds_load_u16_d16 %13, %16 offset:5152\n"
            "ds_load_u16_d16 %14, %16 offset:6176\n"
            "ds_load_u16_d16 %15, %16 offset:7200\n"
            : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
              "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
              "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
              "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
            : "v"(lds_b1_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:64\n"
            "ds_load_u16_d16 %1, %16 offset:1088\n"
            "ds_load_u16_d16 %2, %16 offset:2112\n"
            "ds_load_u16_d16 %3, %16 offset:3136\n"
            "ds_load_u16_d16 %4, %16 offset:4160\n"
            "ds_load_u16_d16 %5, %16 offset:5184\n"
            "ds_load_u16_d16 %6, %16 offset:6208\n"
            "ds_load_u16_d16 %7, %16 offset:7232\n"
            "ds_load_u16_d16 %8, %16 offset:96\n"
            "ds_load_u16_d16 %9, %16 offset:1120\n"
            "ds_load_u16_d16 %10, %16 offset:2144\n"
            "ds_load_u16_d16 %11, %16 offset:3168\n"
            "ds_load_u16_d16 %12, %16 offset:4192\n"
            "ds_load_u16_d16 %13, %16 offset:5216\n"
            "ds_load_u16_d16 %14, %16 offset:6240\n"
            "ds_load_u16_d16 %15, %16 offset:7264\n"
            : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
              "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
              "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
              "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
            : "v"(lds_b1_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:512\n"
            "ds_load_u16_d16_hi %1, %16 offset:1536\n"
            "ds_load_u16_d16_hi %2, %16 offset:2560\n"
            "ds_load_u16_d16_hi %3, %16 offset:3584\n"
            "ds_load_u16_d16_hi %4, %16 offset:4608\n"
            "ds_load_u16_d16_hi %5, %16 offset:5632\n"
            "ds_load_u16_d16_hi %6, %16 offset:6656\n"
            "ds_load_u16_d16_hi %7, %16 offset:7680\n"
            "ds_load_u16_d16_hi %8, %16 offset:544\n"
            "ds_load_u16_d16_hi %9, %16 offset:1568\n"
            "ds_load_u16_d16_hi %10, %16 offset:2592\n"
            "ds_load_u16_d16_hi %11, %16 offset:3616\n"
            "ds_load_u16_d16_hi %12, %16 offset:4640\n"
            "ds_load_u16_d16_hi %13, %16 offset:5664\n"
            "ds_load_u16_d16_hi %14, %16 offset:6688\n"
            "ds_load_u16_d16_hi %15, %16 offset:7712\n"
            : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
              "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
              "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
              "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
            : "v"(lds_b1_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:576\n"
            "ds_load_u16_d16_hi %1, %16 offset:1600\n"
            "ds_load_u16_d16_hi %2, %16 offset:2624\n"
            "ds_load_u16_d16_hi %3, %16 offset:3648\n"
            "ds_load_u16_d16_hi %4, %16 offset:4672\n"
            "ds_load_u16_d16_hi %5, %16 offset:5696\n"
            "ds_load_u16_d16_hi %6, %16 offset:6720\n"
            "ds_load_u16_d16_hi %7, %16 offset:7744\n"
            "ds_load_u16_d16_hi %8, %16 offset:608\n"
            "ds_load_u16_d16_hi %9, %16 offset:1632\n"
            "ds_load_u16_d16_hi %10, %16 offset:2656\n"
            "ds_load_u16_d16_hi %11, %16 offset:3680\n"
            "ds_load_u16_d16_hi %12, %16 offset:4704\n"
            "ds_load_u16_d16_hi %13, %16 offset:5728\n"
            "ds_load_u16_d16_hi %14, %16 offset:6752\n"
            "ds_load_u16_d16_hi %15, %16 offset:7776\n"
            : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
              "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
              "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
              "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
            : "v"(lds_b1_base)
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
        // kf = 16
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
        }
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:8192\n"
            "ds_load_u16_d16 %1, %16 offset:9216\n"
            "ds_load_u16_d16 %2, %16 offset:10240\n"
            "ds_load_u16_d16 %3, %16 offset:11264\n"
            "ds_load_u16_d16 %4, %16 offset:12288\n"
            "ds_load_u16_d16 %5, %16 offset:13312\n"
            "ds_load_u16_d16 %6, %16 offset:14336\n"
            "ds_load_u16_d16 %7, %16 offset:15360\n"
            "ds_load_u16_d16 %8, %16 offset:8224\n"
            "ds_load_u16_d16 %9, %16 offset:9248\n"
            "ds_load_u16_d16 %10, %16 offset:10272\n"
            "ds_load_u16_d16 %11, %16 offset:11296\n"
            "ds_load_u16_d16 %12, %16 offset:12320\n"
            "ds_load_u16_d16 %13, %16 offset:13344\n"
            "ds_load_u16_d16 %14, %16 offset:14368\n"
            "ds_load_u16_d16 %15, %16 offset:15392\n"
            : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
              "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
              "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
              "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
            : "v"(lds_b1_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16 %0, %16 offset:8256\n"
            "ds_load_u16_d16 %1, %16 offset:9280\n"
            "ds_load_u16_d16 %2, %16 offset:10304\n"
            "ds_load_u16_d16 %3, %16 offset:11328\n"
            "ds_load_u16_d16 %4, %16 offset:12352\n"
            "ds_load_u16_d16 %5, %16 offset:13376\n"
            "ds_load_u16_d16 %6, %16 offset:14400\n"
            "ds_load_u16_d16 %7, %16 offset:15424\n"
            "ds_load_u16_d16 %8, %16 offset:8288\n"
            "ds_load_u16_d16 %9, %16 offset:9312\n"
            "ds_load_u16_d16 %10, %16 offset:10336\n"
            "ds_load_u16_d16 %11, %16 offset:11360\n"
            "ds_load_u16_d16 %12, %16 offset:12384\n"
            "ds_load_u16_d16 %13, %16 offset:13408\n"
            "ds_load_u16_d16 %14, %16 offset:14432\n"
            "ds_load_u16_d16 %15, %16 offset:15456\n"
            : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
              "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
              "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
              "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
            : "v"(lds_b1_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:8704\n"
            "ds_load_u16_d16_hi %1, %16 offset:9728\n"
            "ds_load_u16_d16_hi %2, %16 offset:10752\n"
            "ds_load_u16_d16_hi %3, %16 offset:11776\n"
            "ds_load_u16_d16_hi %4, %16 offset:12800\n"
            "ds_load_u16_d16_hi %5, %16 offset:13824\n"
            "ds_load_u16_d16_hi %6, %16 offset:14848\n"
            "ds_load_u16_d16_hi %7, %16 offset:15872\n"
            "ds_load_u16_d16_hi %8, %16 offset:8736\n"
            "ds_load_u16_d16_hi %9, %16 offset:9760\n"
            "ds_load_u16_d16_hi %10, %16 offset:10784\n"
            "ds_load_u16_d16_hi %11, %16 offset:11808\n"
            "ds_load_u16_d16_hi %12, %16 offset:12832\n"
            "ds_load_u16_d16_hi %13, %16 offset:13856\n"
            "ds_load_u16_d16_hi %14, %16 offset:14880\n"
            "ds_load_u16_d16_hi %15, %16 offset:15904\n"
            : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
              "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
              "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
              "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
            : "v"(lds_b1_base)
        );
        __asm__ volatile (
            "ds_load_u16_d16_hi %0, %16 offset:8768\n"
            "ds_load_u16_d16_hi %1, %16 offset:9792\n"
            "ds_load_u16_d16_hi %2, %16 offset:10816\n"
            "ds_load_u16_d16_hi %3, %16 offset:11840\n"
            "ds_load_u16_d16_hi %4, %16 offset:12864\n"
            "ds_load_u16_d16_hi %5, %16 offset:13888\n"
            "ds_load_u16_d16_hi %6, %16 offset:14912\n"
            "ds_load_u16_d16_hi %7, %16 offset:15936\n"
            "ds_load_u16_d16_hi %8, %16 offset:8800\n"
            "ds_load_u16_d16_hi %9, %16 offset:9824\n"
            "ds_load_u16_d16_hi %10, %16 offset:10848\n"
            "ds_load_u16_d16_hi %11, %16 offset:11872\n"
            "ds_load_u16_d16_hi %12, %16 offset:12896\n"
            "ds_load_u16_d16_hi %13, %16 offset:13920\n"
            "ds_load_u16_d16_hi %14, %16 offset:14944\n"
            "ds_load_u16_d16_hi %15, %16 offset:15968\n"
            : "+v"(b_reg[2].s0), "+v"(b_reg[2].s1), "+v"(b_reg[2].s2), "+v"(b_reg[2].s3),
              "+v"(b_reg[2].s4), "+v"(b_reg[2].s5), "+v"(b_reg[2].s6), "+v"(b_reg[2].s7),
              "+v"(b_reg[3].s0), "+v"(b_reg[3].s1), "+v"(b_reg[3].s2), "+v"(b_reg[3].s3),
              "+v"(b_reg[3].s4), "+v"(b_reg[3].s5), "+v"(b_reg[3].s6), "+v"(b_reg[3].s7)
            : "v"(lds_b1_base)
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

    /* HOISTED BRANCH-FREE EPILOGUE */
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
}

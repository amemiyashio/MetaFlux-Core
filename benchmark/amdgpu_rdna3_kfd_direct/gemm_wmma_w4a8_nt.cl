/* 256x256x32 Ping-Pong Double-Buffered W4A8-NT Hardware WMMA GEMM for gfx1103 (AMD Radeon 780M APU)
 *
 * Microarchitecture Innovations:
 * 1. Symmetrical NT Layout:
 *    - Matrix A is INT8 [M, K] (Activations: 1 byte/elem)
 *    - Matrix B is INT4 [N, K] (Weights: 0.5 bytes/elem, contiguous along K)
 *    - Global DRAM bursts on both A and B are 100% contiguous 128-bit / 64-bit vectors.
 * 2. 64 KiB Double-Buffered (Ping-Pong) Conflict-Free LDS:
 *    - LDS_A: 256 rows x 32 cols shorts (16 KiB per buffer)
 *    - LDS_B: 256 rows x 32 cols shorts (16 KiB per buffer)
 *    - Total LDS = (16 KiB + 16 KiB) * 2 = 64 KiB exact WGP capacity.
 * 3. 100% Direct Vector LDS Loads:
 *    - Replaces 128 scalar ds_load_u16_d16 instructions with only 8 vector short16 loads per WMMA step!
 *    - 16x reduction in LDS instruction overhead, completely unstarving the WMMA compute core.
 * 4. Wave32 Hardware WMMA Core:
 *    - v_wmma_f32_16x16x16_f16 with FP32 accumulation preserves 100% numerical stability.
 * 5. TILE_X=32 Serpentine Snake Scan L2 Cache Tile Scheduling.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef char char16 __attribute__((ext_vector_type(16)));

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
#define LDS_B_STRIDE 32

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 8192 shorts = 16384 bytes
#define LDS_B_SIZE (BN * LDS_B_STRIDE) // 8192 shorts = 16384 bytes

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const char *a,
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
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;

    /* Matrix A Staging Setup: 512 threads load 256 rows x 32 cols of INT8.
     * Each thread loads 16 elements = half a row.
     * tid >> 1: row (0..255), (tid & 1) << 4: col (0 or 16).
     */
    const uint a_load_row = tid >> 1;
    const uint a_load_col = (tid & 1) << 4;
    const uint a_swiz_col = a_load_col ^ ((a_load_row & 2) ? 16 : 0);
    const uint lds_a_off0 = a_load_row * LDS_A_STRIDE + a_swiz_col;
    const uint lds_a_off1 = a_load_row * LDS_A_STRIDE + a_swiz_col + 8;

    const ulong global_a_idx = (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    __global const char16* a_ptr = (__global const char16*)(a + global_a_idx);
    const ulong a_step = BK / 16; // 2 char16 vectors per K-tile (32 bytes)

    /* Matrix B Staging Setup (NT Format): 512 threads load 256 rows x 32 cols of packed INT4.
     * Matrix B has rows 0..N-1, cols 0..K-1.
     * tid >> 1: row (0..255), (tid & 1) << 4: col in nibbles (0 or 16).
     */
    const uint b_load_row = tid >> 1;
    const uint b_load_col_nib = (tid & 1) << 4;
    const uint b_swiz_col = b_load_col_nib ^ ((b_load_row & 2) ? 16 : 0);
    const uint lds_b_off0 = b_load_row * LDS_B_STRIDE + b_swiz_col;
    const uint lds_b_off1 = b_load_row * LDS_B_STRIDE + b_swiz_col + 8;

    const ulong global_b_byte_idx = (ulong)(block_col + b_load_row) * (ulong)(k >> 1) + (ulong)(b_load_col_nib >> 1);
    __global const uint2* b_ptr = (__global const uint2*)((__global const uchar*)b + global_b_byte_idx);
    const ulong b_step = 2; // 32 nibbles = 16 bytes = 2 x uint2

    /* PROLOGUE:
     * 1. Issue Global Loads for Tile 0 and Tile 1 into registers.
     * 2. Store Tile 0 into Buffer 0.
     * 3. Sync Buffer 0.
     */
    char16 cur_raw_a = *a_ptr;
    a_ptr += a_step;
    uint2 cur_raw_b = *b_ptr;
    b_ptr += b_step;

    char16 next_raw_a = *a_ptr;
    a_ptr += a_step;
    uint2 next_raw_b = *b_ptr;
    b_ptr += b_step;

    short8 cur_va0, cur_va1;
    unpack_int8_to_fp16(cur_raw_a, &cur_va0, &cur_va1);
    short8 cur_vb0, cur_vb1;
    unpack_int4_to_fp16(cur_raw_b, &cur_vb0, &cur_vb1);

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
        unpack_int8_to_fp16(next_raw_a, &next_va0, &next_va1);
        short8 next_vb0, next_vb1;
        unpack_int4_to_fp16(next_raw_b, &next_vb0, &next_vb1);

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
                const uint swiz = (r & 2) ? 16 : 0;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (0 ^ swiz)]);
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint r = warp_n + j * 16 + b_sub_col;
                const uint swiz = (r & 2) ? 16 : 0;
                b_frag[j] = *(__local const short16*)(&lds_b0[r * LDS_B_STRIDE + (0 ^ swiz)]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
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
                const uint swiz = (r & 2) ? 16 : 0;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (16 ^ swiz)]);
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint r = warp_n + j * 16 + b_sub_col;
                const uint swiz = (r & 2) ? 16 : 0;
                b_frag[j] = *(__local const short16*)(&lds_b0[r * LDS_B_STRIDE + (16 ^ swiz)]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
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

        unpack_int8_to_fp16(cur_raw_a, &cur_va0, &cur_va1);
        unpack_int4_to_fp16(cur_raw_b, &cur_vb0, &cur_vb1);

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
                const uint swiz = (r & 2) ? 16 : 0;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (0 ^ swiz)]);
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint r = warp_n + j * 16 + b_sub_col;
                const uint swiz = (r & 2) ? 16 : 0;
                b_frag[j] = *(__local const short16*)(&lds_b1[r * LDS_B_STRIDE + (0 ^ swiz)]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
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
                const uint swiz = (r & 2) ? 16 : 0;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (16 ^ swiz)]);
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint r = warp_n + j * 16 + b_sub_col;
                const uint swiz = (r & 2) ? 16 : 0;
                b_frag[j] = *(__local const short16*)(&lds_b1[r * LDS_B_STRIDE + (16 ^ swiz)]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
                    );
                }
            }
        }

        // Single barrier: Buffer 0 is ready to read, Buffer 1 finished reading
        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
    }

    /* EPILOGUE: Compute the final 2 tiles (Buffer 0 and Buffer 1) */
    short8 next_va0, next_va1;
    unpack_int8_to_fp16(next_raw_a, &next_va0, &next_va1);
    short8 next_vb0, next_vb1;
    unpack_int4_to_fp16(next_raw_b, &next_vb0, &next_vb1);

    *(__local short8*)(&lds_a1[lds_a_off0]) = next_va0;
    *(__local short8*)(&lds_a1[lds_a_off1]) = next_va1;
    *(__local short8*)(&lds_b1[lds_b_off0]) = next_vb0;
    *(__local short8*)(&lds_b1[lds_b_off1]) = next_vb1;

    // Tile ktiles - 2 from Buffer 0
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            const uint swiz = (r & 2) ? 16 : 0;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (0 ^ swiz)]);
        }
        short16 b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint r = warp_n + j * 16 + b_sub_col;
            const uint swiz = (r & 2) ? 16 : 0;
            b_frag[j] = *(__local const short16*)(&lds_b0[r * LDS_B_STRIDE + (0 ^ swiz)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __asm__ volatile (
                    "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                    : "+v"(acc[i][j])
                    : "v"(a_frag[i]), "v"(b_frag[j])
                );
            }
        }
        // kf = 16
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            const uint swiz = (r & 2) ? 16 : 0;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (16 ^ swiz)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint r = warp_n + j * 16 + b_sub_col;
            const uint swiz = (r & 2) ? 16 : 0;
            b_frag[j] = *(__local const short16*)(&lds_b0[r * LDS_B_STRIDE + (16 ^ swiz)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __asm__ volatile (
                    "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                    : "+v"(acc[i][j])
                    : "v"(a_frag[i]), "v"(b_frag[j])
                );
            }
        }
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    // Tile ktiles - 1 from Buffer 1
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            const uint swiz = (r & 2) ? 16 : 0;
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (0 ^ swiz)]);
        }
        short16 b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint r = warp_n + j * 16 + b_sub_col;
            const uint swiz = (r & 2) ? 16 : 0;
            b_frag[j] = *(__local const short16*)(&lds_b1[r * LDS_B_STRIDE + (0 ^ swiz)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __asm__ volatile (
                    "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                    : "+v"(acc[i][j])
                    : "v"(a_frag[i]), "v"(b_frag[j])
                );
            }
        }
        // kf = 16
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            const uint swiz = (r & 2) ? 16 : 0;
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (16 ^ swiz)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint r = warp_n + j * 16 + b_sub_col;
            const uint swiz = (r & 2) ? 16 : 0;
            b_frag[j] = *(__local const short16*)(&lds_b1[r * LDS_B_STRIDE + (16 ^ swiz)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __asm__ volatile (
                    "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                    : "+v"(acc[i][j])
                    : "v"(a_frag[i]), "v"(b_frag[j])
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

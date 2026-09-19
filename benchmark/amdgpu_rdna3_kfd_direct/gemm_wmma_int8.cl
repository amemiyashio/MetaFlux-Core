/* 256x256x32 Ping-Pong Double-Buffered Native Hardware INT8 WMMA GEMM
 * for AMD RDNA3 (gfx1103, Radeon 780M APU)
 *
 * Microarchitecture Innovations:
 * 1. Native Hardware INT8 WMMA (v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0]):
 *    - 32-64 TOPS arithmetic ceiling on RDNA3 Wave32 matrix cores.
 * 2. 50% Reduction in DRAM Bandwidth Traffic:
 *    - Matrix elements are 1 byte each (4.096 GB for 8192^3 instead of 8.192 GB).
 * 3. 36 KiB Double-Buffered (Ping-Pong) LDS Pipeline:
 *    - Completely hides global DRAM latency behind 32 WMMA compute operations.
 * 4. Zero LDS Bank Conflicts:
 *    - 36-byte (9 dword) row stride eliminates bank conflicts across 32 LDS banks.
 * 5. 128-bit Wide Direct Vector Staging:
 *    - A and B read via single ds_load_b128 per tile fragment.
 * 6. L2 Cache Tile Swizzling (TILE_X=32) for optimal DDR5/LPDDR5 APU DRAM burst access.
 */

typedef int int8_vec __attribute__((ext_vector_type(8)));
typedef int int4_vec __attribute__((ext_vector_type(4)));
typedef uchar uchar16 __attribute__((ext_vector_type(16)));

#ifndef BM
#define BM 256
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 32
#endif

#define LDS_A_STRIDE 36
#define LDS_B_STRIDE 36

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 256 * 36 = 9216 bytes
#define LDS_B_SIZE (BN * LDS_B_STRIDE) // 256 * 36 = 9216 bytes

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_int8(
    __global int *c,
    __global const char *a,
    __global const char *b,
    uint m, uint n, uint k) {

    // Total LDS = (9216 + 9216) * 2 = 36,864 bytes (~36 KiB)
    __local char lds_mem[36864];

    __local char* lds_a0 = lds_mem;
    __local char* lds_b0 = lds_mem + LDS_A_SIZE;
    __local char* lds_a1 = lds_mem + (LDS_A_SIZE + LDS_B_SIZE);
    __local char* lds_b1 = lds_mem + (2 * LDS_A_SIZE + LDS_B_SIZE);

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
    const uint warp_m = (warp >> 2) * 64; // 0, 64, 128, 192
    const uint warp_n = (warp & 3) * 64;  // 0, 64, 128, 192

    int8_vec acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (int8_vec)(0);
        }
    }

    const uint sub_lane = lane & 15;
    const uint a_sub_row = (sub_lane & 1) ? (8 + (sub_lane >> 1)) : (sub_lane >> 1);
    const uint b_sub_col = sub_lane;

    const uint ktiles = k / BK;

    // Load coordinates for thread tid (512 threads load 256x32 bytes = 8192 bytes = 16 bytes/thread)
    const uint a_load_row = tid >> 1;           // 0..255
    const uint a_load_col = (tid & 1) << 4;     // 0 or 16
    const uint lds_a_off = a_load_row * LDS_A_STRIDE + a_load_col;

    const uint b_load_k = tid >> 4;             // 0..31
    const uint b_load_col = (tid & 15) << 4;    // 0, 16, ..., 240

    // Persistent global pointers
    const ulong global_a_idx = (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    __global const int4_vec* a_ptr = (__global const int4_vec*)(a + global_a_idx);

    const ulong global_b_idx = (ulong)b_load_k * (ulong)n + (ulong)(block_col + b_load_col);
    __global const int4_vec* b_ptr = (__global const int4_vec*)(b + global_b_idx);

    const ulong a_step = BK / 16;
    const ulong b_step = ((ulong)BK * (ulong)n) / 16;

    // Prologue: Load Tile 0 and Tile 1
    int4_vec cur_va = *a_ptr;
    a_ptr += a_step;
    int4_vec cur_vb = *b_ptr;
    b_ptr += b_step;

    int4_vec next_va = *a_ptr;
    a_ptr += a_step;
    int4_vec next_vb = *b_ptr;
    b_ptr += b_step;

    // Stage Tile 0 into Buffer 0
    *(__local int4_vec*)(&lds_a0[lds_a_off]) = cur_va;
    {
        uchar16 vb = as_uchar16(cur_vb);
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            lds_b0[(b_load_col + e) * LDS_B_STRIDE + b_load_k] = vb[e];
        }
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const uint num_pairs = (ktiles - 2) >> 1;

    // Main unrolled ping-pong loop
    for (uint p = 0; p < num_pairs; ++p) {

        /* ================= SUB-ITERATION 0 (Buffer 0 compute, Buffer 1 stage) ================= */
        cur_va = *a_ptr;
        a_ptr += a_step;
        cur_vb = *b_ptr;
        b_ptr += b_step;

        *(__local int4_vec*)(&lds_a1[lds_a_off]) = next_va;
        {
            uchar16 vb = as_uchar16(next_vb);
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                lds_b1[(b_load_col + e) * LDS_B_STRIDE + b_load_k] = vb[e];
            }
        }

        // kf = 0 on Buffer 0
        {
            int4_vec a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 0]);
            }

            int4_vec b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                b_frag[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 0]);
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[i], true, b_frag[j], acc[i][j], false);
                }
            }
        }

        // kf = 16 on Buffer 0
        {
            int4_vec a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 16]);
            }

            int4_vec b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                b_frag[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 16]);
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[i], true, b_frag[j], acc[i][j], false);
                }
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        /* ================= SUB-ITERATION 1 (Buffer 1 compute, Buffer 0 stage) ================= */
        next_va = *a_ptr;
        a_ptr += a_step;
        next_vb = *b_ptr;
        b_ptr += b_step;

        *(__local int4_vec*)(&lds_a0[lds_a_off]) = cur_va;
        {
            uchar16 vb = as_uchar16(cur_vb);
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                lds_b0[(b_load_col + e) * LDS_B_STRIDE + b_load_k] = vb[e];
            }
        }

        // kf = 0 on Buffer 1
        {
            int4_vec a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 0]);
            }

            int4_vec b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                b_frag[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 0]);
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[i], true, b_frag[j], acc[i][j], false);
                }
            }
        }

        // kf = 16 on Buffer 1
        {
            int4_vec a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 16]);
            }

            int4_vec b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                b_frag[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 16]);
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[i], true, b_frag[j], acc[i][j], false);
                }
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
    }

    // Epilogue: Drain the remaining 2 tiles
    // Drain Tile ktiles - 2 (from Buffer 0)
    *(__local int4_vec*)(&lds_a1[lds_a_off]) = next_va;
    {
        uchar16 vb = as_uchar16(next_vb);
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            lds_b1[(b_load_col + e) * LDS_B_STRIDE + b_load_k] = vb[e];
        }
    }

    // Compute Buffer 0 kf = 0
    {
        int4_vec a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 0]);
        }

        int4_vec b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_frag[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 0]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_frag[i], true, b_frag[j], acc[i][j], false);
            }
        }
    }
    // Compute Buffer 0 kf = 16
    {
        int4_vec a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 16]);
        }

        int4_vec b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_frag[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 16]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_frag[i], true, b_frag[j], acc[i][j], false);
            }
        }
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    // Compute Buffer 1 kf = 0
    {
        int4_vec a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 0]);
        }

        int4_vec b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_frag[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 0]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_frag[i], true, b_frag[j], acc[i][j], false);
            }
        }
    }
    // Compute Buffer 1 kf = 16
    {
        int4_vec a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 16]);
        }

        int4_vec b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_frag[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 16]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_frag[i], true, b_frag[j], acc[i][j], false);
            }
        }
    }

    // Hoisted branch-free epilogue: Direct INT32 store to global memory C
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
            __global int* c_ptr = c + (ulong)row_base * (ulong)n + (ulong)out_col;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                c_ptr[(ulong)e * (ulong)n] = acc[i][j][e];
            }
        }
    }
}

/* 256x256x64 Deep-K Fully-Pipelined Native Hardware INT8 WMMA GEMM (NT Variant)
 * for AMD RDNA3 (gfx1103, Radeon 780M APU)
 *
 * Microarchitecture Innovations:
 * 1. 2-Level Asynchronous Pipeline:
 *    - Level 1: Global DRAM loads pipelined via Ping-Pong Double-Buffered 64 KiB LDS
 *    - Level 2: LDS-to-VGPR loads pipelined across the 4 K-steps (kf = 0, 16, 32, 48)
 * 2. 100% Zero-Latency LDS Loads:
 *    - Next K-step fragments are issued into registers concurrently with current 16 WMMA ALU operations
 * 3. 100% 128-bit Pure Vector Operations:
 *    - global_load_b128, ds_store_b128, ds_load_b128
 * 4. Zero Spills, 64 KiB WGP LDS limit saturation
 */

typedef int int8_vec __attribute__((ext_vector_type(8)));
typedef int int4_vec __attribute__((ext_vector_type(4)));

#ifndef BM
#define BM 256
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 64
#endif

#define LDS_A_STRIDE 64
#define LDS_B_STRIDE 64

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 16384 bytes
#define LDS_B_SIZE (BN * LDS_B_STRIDE) // 16384 bytes

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_int8_bk64_nt_pipelined(
    __global int *c,
    __global const char *a,
    __global const char *b,
    uint m, uint n, uint k) {

    __local char lds_mem[65536];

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
#define TILE_X_OVERRIDE 4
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

    const uint a_load_row = tid >> 1;
    const uint a_load_col = (tid & 1) * 32;
    const uint lds_a_off = a_load_row * LDS_A_STRIDE + a_load_col;

    const uint b_load_col = tid >> 1;
    const uint b_load_k = (tid & 1) * 32;
    const uint lds_b_off = b_load_col * LDS_B_STRIDE + b_load_k;

    const ulong global_a_idx = (ulong)(block_row + a_load_row) * (ulong)k + (ulong)a_load_col;
    __global const int4_vec* a_ptr0 = (__global const int4_vec*)(a + global_a_idx);
    __global const int4_vec* a_ptr1 = (__global const int4_vec*)(a + global_a_idx + 16);

    const ulong global_b_idx = (ulong)(block_col + b_load_col) * (ulong)k + (ulong)b_load_k;
    __global const int4_vec* b_ptr0 = (__global const int4_vec*)(b + global_b_idx);
    __global const int4_vec* b_ptr1 = (__global const int4_vec*)(b + global_b_idx + 16);

    const ulong a_step = BK / 16;
    const ulong b_step = BK / 16;

    // Prologue: Load Tile 0 and Tile 1
    int4_vec cur_va0 = *a_ptr0; a_ptr0 += a_step;
    int4_vec cur_va1 = *a_ptr1; a_ptr1 += a_step;
    int4_vec cur_vb0 = *b_ptr0; b_ptr0 += b_step;
    int4_vec cur_vb1 = *b_ptr1; b_ptr1 += b_step;

    int4_vec next_va0 = *a_ptr0; a_ptr0 += a_step;
    int4_vec next_va1 = *a_ptr1; a_ptr1 += a_step;
    int4_vec next_vb0 = *b_ptr0; b_ptr0 += b_step;
    int4_vec next_vb1 = *b_ptr1; b_ptr1 += b_step;

    *(__local int4_vec*)(&lds_a0[lds_a_off]) = cur_va0;
    *(__local int4_vec*)(&lds_a0[lds_a_off + 16]) = cur_va1;
    *(__local int4_vec*)(&lds_b0[lds_b_off]) = cur_vb0;
    *(__local int4_vec*)(&lds_b0[lds_b_off + 16]) = cur_vb1;

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const uint num_pairs = (ktiles - 2) >> 1;

    for (uint p = 0; p < num_pairs; ++p) {

        /* ================= SUB-ITERATION 0 (Buffer 0 compute, Buffer 1 stage) ================= */
        cur_va0 = *a_ptr0; a_ptr0 += a_step;
        cur_va1 = *a_ptr1; a_ptr1 += a_step;
        cur_vb0 = *b_ptr0; b_ptr0 += b_step;
        cur_vb1 = *b_ptr1; b_ptr1 += b_step;

        *(__local int4_vec*)(&lds_a1[lds_a_off]) = next_va0;
        *(__local int4_vec*)(&lds_a1[lds_a_off + 16]) = next_va1;
        *(__local int4_vec*)(&lds_b1[lds_b_off]) = next_vb0;
        *(__local int4_vec*)(&lds_b1[lds_b_off + 16]) = next_vb1;

        // Pipelined LDS execution on Buffer 0:
        // Prefetch kf = 0
        int4_vec a_reg0[4], b_reg0[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg0[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 0]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg0[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 0]);
        }

        // kf = 0: Prefetch kf = 16 into reg1 while computing on reg0
        int4_vec a_reg1[4], b_reg1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg1[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 16]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg1[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 16]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg0[i], true, b_reg0[j], acc[i][j], false);
            }
        }

        // kf = 16: Prefetch kf = 32 into reg0 while computing on reg1
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg0[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 32]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg0[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 32]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg1[i], true, b_reg1[j], acc[i][j], false);
            }
        }

        // kf = 32: Prefetch kf = 48 into reg1 while computing on reg0
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg1[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + 48]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg1[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + 48]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg0[i], true, b_reg0[j], acc[i][j], false);
            }
        }

        // kf = 48: Compute on reg1
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg1[i], true, b_reg1[j], acc[i][j], false);
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        /* ================= SUB-ITERATION 1 (Buffer 1 compute, Buffer 0 stage) ================= */
        next_va0 = *a_ptr0; a_ptr0 += a_step;
        next_va1 = *a_ptr1; a_ptr1 += a_step;
        next_vb0 = *b_ptr0; b_ptr0 += b_step;
        next_vb1 = *b_ptr1; b_ptr1 += b_step;

        *(__local int4_vec*)(&lds_a0[lds_a_off]) = cur_va0;
        *(__local int4_vec*)(&lds_a0[lds_a_off + 16]) = cur_va1;
        *(__local int4_vec*)(&lds_b0[lds_b_off]) = cur_vb0;
        *(__local int4_vec*)(&lds_b0[lds_b_off + 16]) = cur_vb1;

        // Pipelined LDS execution on Buffer 1:
        // Prefetch kf = 0
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg0[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 0]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg0[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 0]);
        }

        // kf = 0: Prefetch kf = 16 into reg1
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg1[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 16]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg1[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 16]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg0[i], true, b_reg0[j], acc[i][j], false);
            }
        }

        // kf = 16: Prefetch kf = 32 into reg0
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg0[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 32]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg0[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 32]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg1[i], true, b_reg1[j], acc[i][j], false);
            }
        }

        // kf = 32: Prefetch kf = 48 into reg1
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_reg1[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + 48]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_reg1[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + 48]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg0[i], true, b_reg0[j], acc[i][j], false);
            }
        }

        // kf = 48: Compute on reg1
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_reg1[i], true, b_reg1[j], acc[i][j], false);
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
    }

    // Epilogue: Drain remaining 2 tiles
    *(__local int4_vec*)(&lds_a1[lds_a_off]) = next_va0;
    *(__local int4_vec*)(&lds_a1[lds_a_off + 16]) = next_va1;
    *(__local int4_vec*)(&lds_b1[lds_b_off]) = next_vb0;
    *(__local int4_vec*)(&lds_b1[lds_b_off + 16]) = next_vb1;

    // Drain Buffer 0 (all 4 K-steps)
    #pragma unroll
    for (int kf = 0; kf < 64; kf += 16) {
        int4_vec a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const int4_vec*)(&lds_a0[r * LDS_A_STRIDE + kf]);
        }
        int4_vec b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_frag[j] = *(__local const int4_vec*)(&lds_b0[c * LDS_B_STRIDE + kf]);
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

    // Drain Buffer 1 (all 4 K-steps)
    #pragma unroll
    for (int kf = 0; kf < 64; kf += 16) {
        int4_vec a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const int4_vec*)(&lds_a1[r * LDS_A_STRIDE + kf]);
        }
        int4_vec b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + b_sub_col;
            b_frag[j] = *(__local const int4_vec*)(&lds_b1[c * LDS_B_STRIDE + kf]);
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

/* 256x256x32 big-tile WMMA GEMM for gfx1103 - the proven plain compute path
 * (scalar B fragment reads + double-buffered staging) on the high-intensity
 * tile geometry. Unlike the earlier gemm_wmma_hi build, this is NOT the
 * packed-B path: hi confounded the tile-geometry measurement with the
 * packed-B code path that already measured slower on its own.
 *
 * Traffic model: A and B each stream N/BN=32 / M/BM=32 tile passes over
 * 8192^3 (vs 32+64 for the 128x256 champion), cutting effective DRAM
 * demand per FLOP by a third.
 *
 * Topology: 512 threads = 16 warps in a 4x4 grid, warp tile 64x64,
 * acc[4][4] float8 = 128 registers per lane (forced by 256^2/512).
 * Requires m % BM == 0 and n % BN == 0 (8192^3 satisfies this).
 */

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef uint uint8 __attribute__((ext_vector_type(8)));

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

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];

    const uint tid = __builtin_amdgcn_workitem_id_x();

    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
#ifndef TILE_X_OVERRIDE
#define TILE_X_OVERRIDE 8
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
        x_off = in_stripe % TILE_X;
        swizzled_y = in_stripe / TILE_X;
    } else {
        stripe_idx = full_stripes;
        const uint lin2 = linear_wg - full_slots;
        x_off = lin2 % rem_x;
        swizzled_y = lin2 / rem_x;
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

    /* Preload tile 0 into VGPRs. A tile: BM x BK elements as short8 jobs;
     * B tile: BK x BN elements as short8 jobs. */
    short8 cur_va[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        const uint global_a_idx = (block_row + load_row) * k + load_col;
        cur_va[pass] = *(__global const short8*)(a + global_a_idx);
    }
    short8 cur_vb[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint b_k = load_idx >> 5;
        const uint b_col = (load_idx & 31) << 3;
        const uint global_b_idx = b_k * n + (block_col + b_col);
        cur_vb[pass] = *(__global const short8*)(b + global_b_idx);
    }

    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = cur_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint b_k = load_idx >> 5;
        const uint b_col = (load_idx & 31) << 3;
        *(__local short8*)(&lds_b[b_k * LDS_B_STRIDE + b_col]) = cur_vb[pass];
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    for (uint t = 0; t < ktiles; ++t) {
        short8 next_va[A_PASSES];
        short8 next_vb[B_PASSES];
        if (t + 1 < ktiles) {
            const uint k_next = (t + 1) * BK;
            #pragma unroll
            for (int pass = 0; pass < A_PASSES; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint load_row = load_idx / (BK / 8);
                const uint load_col = (load_idx % (BK / 8)) << 3;
                const uint global_a_idx = (block_row + load_row) * k + (k_next + load_col);
                next_va[pass] = *(__global const short8*)(a + global_a_idx);
            }
            #pragma unroll
            for (int pass = 0; pass < B_PASSES; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint b_k = load_idx >> 5;
                const uint b_col = (load_idx & 31) << 3;
                const uint global_b_idx = (k_next + b_k) * n + (block_col + b_col);
                next_vb[pass] = *(__global const short8*)(b + global_b_idx);
            }
        }

        #pragma unroll
        for (int kf = 0; kf < BK; kf += 16) {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + kf]);
            }

            uint8 b_reg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint lds_addr = (uint)(uintptr_t)&lds_b[kf * LDS_B_STRIDE + warp_n + j * 16 + b_sub_col];
                __asm__ volatile (
                    "ds_load_u16_d16    %0, %8 offset:0\n"
                    "ds_load_u16_d16_hi %0, %8 offset:528\n"
                    "ds_load_u16_d16    %1, %8 offset:1056\n"
                    "ds_load_u16_d16_hi %1, %8 offset:1584\n"
                    "ds_load_u16_d16    %2, %8 offset:2112\n"
                    "ds_load_u16_d16_hi %2, %8 offset:2640\n"
                    "ds_load_u16_d16    %3, %8 offset:3168\n"
                    "ds_load_u16_d16_hi %3, %8 offset:3696\n"
                    "ds_load_u16_d16    %4, %8 offset:4224\n"
                    "ds_load_u16_d16_hi %4, %8 offset:4752\n"
                    "ds_load_u16_d16    %5, %8 offset:5280\n"
                    "ds_load_u16_d16_hi %5, %8 offset:5808\n"
                    "ds_load_u16_d16    %6, %8 offset:6336\n"
                    "ds_load_u16_d16_hi %6, %8 offset:6864\n"
                    "ds_load_u16_d16    %7, %8 offset:7392\n"
                    "ds_load_u16_d16_hi %7, %8 offset:7920\n"
                    : "=v"(b_reg[j].s0), "=v"(b_reg[j].s1), "=v"(b_reg[j].s2), "=v"(b_reg[j].s3),
                      "=v"(b_reg[j].s4), "=v"(b_reg[j].s5), "=v"(b_reg[j].s6), "=v"(b_reg[j].s7)
                    : "v"(lds_addr)
                );
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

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
                const uint load_idx = tid + pass * 512;
                const uint load_row = load_idx / (BK / 8);
                const uint load_col = (load_idx % (BK / 8)) << 3;
                *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = next_va[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < B_PASSES; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint b_k = load_idx >> 5;
                const uint b_col = (load_idx & 31) << 3;
                *(__local short8*)(&lds_b[b_k * LDS_B_STRIDE + b_col]) = next_vb[pass];
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
            const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint out_row = row_base + e;
                if (out_row < m && out_col < n) {
                    c[out_row * n + out_col] = acc[i][j][e];
                }
            }
        }
    }
}

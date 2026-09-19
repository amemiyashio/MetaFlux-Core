/* 256x256x64 big-tile WMMA GEMM for gfx1103 (AMD Radeon 780M APU)
 * Microarchitecture Innovations:
 * 1. Double K-Depth (BK=64):
 *    Halves total loop iterations (128 vs 256) and cuts synchronization barrier
 *    overhead by 50% across the entire execution.
 * 2. 1,024 Compute Cycles per Iteration:
 *    64 WMMA instructions (16 instructions x 4 kf steps) executed per iteration,
 *    completely concealing asynchronous global memory loads in register space.
 * 3. Exact 64 KiB LDS Allocation:
 *    LDS_A (256x64 = 32 KiB) + LDS_B (64x256 = 32 KiB) = exactly 65,536 bytes.
 * 4. Two-Phase Hazard-Free D16 Zero-Overhead LDS Direct Packing.
 * 5. Horizontal Raster Swizzling for Maximum L2 Cache Reuse.
 * 6. Branch-Free Hoisted Epilogue.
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
#define BK 64
#endif

#define LDS_A_STRIDE BK
#define LDS_B_STRIDE BN

#define A_PASSES ((BM * BK / 8) / 512)
#define B_PASSES ((BK * BN / 8) / 512)

static inline uint morton_deinterleave(uint x) {
    x &= 0x55555555U;
    x = (x | (x >> 1U)) & 0x33333333U;
    x = (x | (x >> 2U)) & 0x0F0F0F0FU;
    x = (x | (x >> 4U)) & 0x00FF00FFU;
    x = (x | (x >> 8U)) & 0x0000FFFFU;
    return x;
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(1, 2)))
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

            // PHASE 1: Issue low-half loads
            __asm__ volatile (
                // j = 0 low halves
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:1024\n"
                "ds_load_u16_d16 %2, %16 offset:2048\n"
                "ds_load_u16_d16 %3, %16 offset:3072\n"
                "ds_load_u16_d16 %4, %16 offset:4096\n"
                "ds_load_u16_d16 %5, %16 offset:5120\n"
                "ds_load_u16_d16 %6, %16 offset:6144\n"
                "ds_load_u16_d16 %7, %16 offset:7168\n"
                // j = 1 low halves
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
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 low halves
                "ds_load_u16_d16 %0, %16 offset:64\n"
                "ds_load_u16_d16 %1, %16 offset:1088\n"
                "ds_load_u16_d16 %2, %16 offset:2112\n"
                "ds_load_u16_d16 %3, %16 offset:3136\n"
                "ds_load_u16_d16 %4, %16 offset:4160\n"
                "ds_load_u16_d16 %5, %16 offset:5184\n"
                "ds_load_u16_d16 %6, %16 offset:6208\n"
                "ds_load_u16_d16 %7, %16 offset:7232\n"
                // j = 3 low halves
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
                : "v"(lds_b_base)
            );

            // PHASE 2: Issue high-half loads
            __asm__ volatile (
                // j = 0 high halves
                "ds_load_u16_d16_hi %0, %16 offset:512\n"
                "ds_load_u16_d16_hi %1, %16 offset:1536\n"
                "ds_load_u16_d16_hi %2, %16 offset:2560\n"
                "ds_load_u16_d16_hi %3, %16 offset:3584\n"
                "ds_load_u16_d16_hi %4, %16 offset:4608\n"
                "ds_load_u16_d16_hi %5, %16 offset:5632\n"
                "ds_load_u16_d16_hi %6, %16 offset:6656\n"
                "ds_load_u16_d16_hi %7, %16 offset:7680\n"
                // j = 1 high halves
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
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 high halves
                "ds_load_u16_d16_hi %0, %16 offset:576\n"
                "ds_load_u16_d16_hi %1, %16 offset:1600\n"
                "ds_load_u16_d16_hi %2, %16 offset:2624\n"
                "ds_load_u16_d16_hi %3, %16 offset:3648\n"
                "ds_load_u16_d16_hi %4, %16 offset:4672\n"
                "ds_load_u16_d16_hi %5, %16 offset:5696\n"
                "ds_load_u16_d16_hi %6, %16 offset:6720\n"
                "ds_load_u16_d16_hi %7, %16 offset:7744\n"
                // j = 3 high halves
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

            // PHASE 1: Issue low-half loads
            __asm__ volatile (
                // j = 0 low halves
                "ds_load_u16_d16 %0, %16 offset:8192\n"
                "ds_load_u16_d16 %1, %16 offset:9216\n"
                "ds_load_u16_d16 %2, %16 offset:10240\n"
                "ds_load_u16_d16 %3, %16 offset:11264\n"
                "ds_load_u16_d16 %4, %16 offset:12288\n"
                "ds_load_u16_d16 %5, %16 offset:13312\n"
                "ds_load_u16_d16 %6, %16 offset:14336\n"
                "ds_load_u16_d16 %7, %16 offset:15360\n"
                // j = 1 low halves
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
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 low halves
                "ds_load_u16_d16 %0, %16 offset:8256\n"
                "ds_load_u16_d16 %1, %16 offset:9280\n"
                "ds_load_u16_d16 %2, %16 offset:10304\n"
                "ds_load_u16_d16 %3, %16 offset:11328\n"
                "ds_load_u16_d16 %4, %16 offset:12352\n"
                "ds_load_u16_d16 %5, %16 offset:13376\n"
                "ds_load_u16_d16 %6, %16 offset:14400\n"
                "ds_load_u16_d16 %7, %16 offset:15424\n"
                // j = 3 low halves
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
                : "v"(lds_b_base)
            );

            // PHASE 2: Issue high-half loads
            __asm__ volatile (
                // j = 0 high halves
                "ds_load_u16_d16_hi %0, %16 offset:8704\n"
                "ds_load_u16_d16_hi %1, %16 offset:9728\n"
                "ds_load_u16_d16_hi %2, %16 offset:10752\n"
                "ds_load_u16_d16_hi %3, %16 offset:11776\n"
                "ds_load_u16_d16_hi %4, %16 offset:12800\n"
                "ds_load_u16_d16_hi %5, %16 offset:13824\n"
                "ds_load_u16_d16_hi %6, %16 offset:14848\n"
                "ds_load_u16_d16_hi %7, %16 offset:15872\n"
                // j = 1 high halves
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
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 high halves
                "ds_load_u16_d16_hi %0, %16 offset:8768\n"
                "ds_load_u16_d16_hi %1, %16 offset:9792\n"
                "ds_load_u16_d16_hi %2, %16 offset:10816\n"
                "ds_load_u16_d16_hi %3, %16 offset:11840\n"
                "ds_load_u16_d16_hi %4, %16 offset:12864\n"
                "ds_load_u16_d16_hi %5, %16 offset:13888\n"
                "ds_load_u16_d16_hi %6, %16 offset:14912\n"
                "ds_load_u16_d16_hi %7, %16 offset:15936\n"
                // j = 3 high halves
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

        // --- kf = 32 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + 32]);
            }

            uint8 b_reg[4];

            // PHASE 1: Issue low-half loads
            __asm__ volatile (
                // j = 0 low halves
                "ds_load_u16_d16 %0, %16 offset:16384\n"
                "ds_load_u16_d16 %1, %16 offset:17408\n"
                "ds_load_u16_d16 %2, %16 offset:18432\n"
                "ds_load_u16_d16 %3, %16 offset:19456\n"
                "ds_load_u16_d16 %4, %16 offset:20480\n"
                "ds_load_u16_d16 %5, %16 offset:21504\n"
                "ds_load_u16_d16 %6, %16 offset:22528\n"
                "ds_load_u16_d16 %7, %16 offset:23552\n"
                // j = 1 low halves
                "ds_load_u16_d16 %8, %16 offset:16416\n"
                "ds_load_u16_d16 %9, %16 offset:17440\n"
                "ds_load_u16_d16 %10, %16 offset:18464\n"
                "ds_load_u16_d16 %11, %16 offset:19488\n"
                "ds_load_u16_d16 %12, %16 offset:20512\n"
                "ds_load_u16_d16 %13, %16 offset:21536\n"
                "ds_load_u16_d16 %14, %16 offset:22560\n"
                "ds_load_u16_d16 %15, %16 offset:23584\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 low halves
                "ds_load_u16_d16 %0, %16 offset:16448\n"
                "ds_load_u16_d16 %1, %16 offset:17472\n"
                "ds_load_u16_d16 %2, %16 offset:18496\n"
                "ds_load_u16_d16 %3, %16 offset:19520\n"
                "ds_load_u16_d16 %4, %16 offset:20544\n"
                "ds_load_u16_d16 %5, %16 offset:21568\n"
                "ds_load_u16_d16 %6, %16 offset:22592\n"
                "ds_load_u16_d16 %7, %16 offset:23616\n"
                // j = 3 low halves
                "ds_load_u16_d16 %8, %16 offset:16480\n"
                "ds_load_u16_d16 %9, %16 offset:17504\n"
                "ds_load_u16_d16 %10, %16 offset:18528\n"
                "ds_load_u16_d16 %11, %16 offset:19552\n"
                "ds_load_u16_d16 %12, %16 offset:20576\n"
                "ds_load_u16_d16 %13, %16 offset:21600\n"
                "ds_load_u16_d16 %14, %16 offset:22624\n"
                "ds_load_u16_d16 %15, %16 offset:23648\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b_base)
            );

            // PHASE 2: Issue high-half loads
            __asm__ volatile (
                // j = 0 high halves
                "ds_load_u16_d16_hi %0, %16 offset:16896\n"
                "ds_load_u16_d16_hi %1, %16 offset:17920\n"
                "ds_load_u16_d16_hi %2, %16 offset:18944\n"
                "ds_load_u16_d16_hi %3, %16 offset:19968\n"
                "ds_load_u16_d16_hi %4, %16 offset:20992\n"
                "ds_load_u16_d16_hi %5, %16 offset:22016\n"
                "ds_load_u16_d16_hi %6, %16 offset:23040\n"
                "ds_load_u16_d16_hi %7, %16 offset:24064\n"
                // j = 1 high halves
                "ds_load_u16_d16_hi %8, %16 offset:16928\n"
                "ds_load_u16_d16_hi %9, %16 offset:17952\n"
                "ds_load_u16_d16_hi %10, %16 offset:18976\n"
                "ds_load_u16_d16_hi %11, %16 offset:20000\n"
                "ds_load_u16_d16_hi %12, %16 offset:21024\n"
                "ds_load_u16_d16_hi %13, %16 offset:22048\n"
                "ds_load_u16_d16_hi %14, %16 offset:23072\n"
                "ds_load_u16_d16_hi %15, %16 offset:24096\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 high halves
                "ds_load_u16_d16_hi %0, %16 offset:16960\n"
                "ds_load_u16_d16_hi %1, %16 offset:17984\n"
                "ds_load_u16_d16_hi %2, %16 offset:19008\n"
                "ds_load_u16_d16_hi %3, %16 offset:20032\n"
                "ds_load_u16_d16_hi %4, %16 offset:21056\n"
                "ds_load_u16_d16_hi %5, %16 offset:22080\n"
                "ds_load_u16_d16_hi %6, %16 offset:23104\n"
                "ds_load_u16_d16_hi %7, %16 offset:24128\n"
                // j = 3 high halves
                "ds_load_u16_d16_hi %8, %16 offset:16992\n"
                "ds_load_u16_d16_hi %9, %16 offset:18016\n"
                "ds_load_u16_d16_hi %10, %16 offset:19040\n"
                "ds_load_u16_d16_hi %11, %16 offset:20064\n"
                "ds_load_u16_d16_hi %12, %16 offset:21088\n"
                "ds_load_u16_d16_hi %13, %16 offset:22112\n"
                "ds_load_u16_d16_hi %14, %16 offset:23136\n"
                "ds_load_u16_d16_hi %15, %16 offset:24160\n"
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

        // --- kf = 48 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + 48]);
            }

            uint8 b_reg[4];

            // PHASE 1: Issue low-half loads
            __asm__ volatile (
                // j = 0 low halves
                "ds_load_u16_d16 %0, %16 offset:24576\n"
                "ds_load_u16_d16 %1, %16 offset:25600\n"
                "ds_load_u16_d16 %2, %16 offset:26624\n"
                "ds_load_u16_d16 %3, %16 offset:27648\n"
                "ds_load_u16_d16 %4, %16 offset:28672\n"
                "ds_load_u16_d16 %5, %16 offset:29696\n"
                "ds_load_u16_d16 %6, %16 offset:30720\n"
                "ds_load_u16_d16 %7, %16 offset:31744\n"
                // j = 1 low halves
                "ds_load_u16_d16 %8, %16 offset:24608\n"
                "ds_load_u16_d16 %9, %16 offset:25632\n"
                "ds_load_u16_d16 %10, %16 offset:26656\n"
                "ds_load_u16_d16 %11, %16 offset:27680\n"
                "ds_load_u16_d16 %12, %16 offset:28704\n"
                "ds_load_u16_d16 %13, %16 offset:29728\n"
                "ds_load_u16_d16 %14, %16 offset:30752\n"
                "ds_load_u16_d16 %15, %16 offset:31776\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 low halves
                "ds_load_u16_d16 %0, %16 offset:24640\n"
                "ds_load_u16_d16 %1, %16 offset:25664\n"
                "ds_load_u16_d16 %2, %16 offset:26688\n"
                "ds_load_u16_d16 %3, %16 offset:27712\n"
                "ds_load_u16_d16 %4, %16 offset:28736\n"
                "ds_load_u16_d16 %5, %16 offset:29760\n"
                "ds_load_u16_d16 %6, %16 offset:30784\n"
                "ds_load_u16_d16 %7, %16 offset:31808\n"
                // j = 3 low halves
                "ds_load_u16_d16 %8, %16 offset:24672\n"
                "ds_load_u16_d16 %9, %16 offset:25696\n"
                "ds_load_u16_d16 %10, %16 offset:26720\n"
                "ds_load_u16_d16 %11, %16 offset:27744\n"
                "ds_load_u16_d16 %12, %16 offset:28768\n"
                "ds_load_u16_d16 %13, %16 offset:29792\n"
                "ds_load_u16_d16 %14, %16 offset:30816\n"
                "ds_load_u16_d16 %15, %16 offset:31840\n"
                : "=v"(b_reg[2].s0), "=v"(b_reg[2].s1), "=v"(b_reg[2].s2), "=v"(b_reg[2].s3),
                  "=v"(b_reg[2].s4), "=v"(b_reg[2].s5), "=v"(b_reg[2].s6), "=v"(b_reg[2].s7),
                  "=v"(b_reg[3].s0), "=v"(b_reg[3].s1), "=v"(b_reg[3].s2), "=v"(b_reg[3].s3),
                  "=v"(b_reg[3].s4), "=v"(b_reg[3].s5), "=v"(b_reg[3].s6), "=v"(b_reg[3].s7)
                : "v"(lds_b_base)
            );

            // PHASE 2: Issue high-half loads
            __asm__ volatile (
                // j = 0 high halves
                "ds_load_u16_d16_hi %0, %16 offset:25088\n"
                "ds_load_u16_d16_hi %1, %16 offset:26112\n"
                "ds_load_u16_d16_hi %2, %16 offset:27136\n"
                "ds_load_u16_d16_hi %3, %16 offset:28160\n"
                "ds_load_u16_d16_hi %4, %16 offset:29184\n"
                "ds_load_u16_d16_hi %5, %16 offset:30208\n"
                "ds_load_u16_d16_hi %6, %16 offset:31232\n"
                "ds_load_u16_d16_hi %7, %16 offset:32256\n"
                // j = 1 high halves
                "ds_load_u16_d16_hi %8, %16 offset:25120\n"
                "ds_load_u16_d16_hi %9, %16 offset:26144\n"
                "ds_load_u16_d16_hi %10, %16 offset:27168\n"
                "ds_load_u16_d16_hi %11, %16 offset:28192\n"
                "ds_load_u16_d16_hi %12, %16 offset:29216\n"
                "ds_load_u16_d16_hi %13, %16 offset:30240\n"
                "ds_load_u16_d16_hi %14, %16 offset:31264\n"
                "ds_load_u16_d16_hi %15, %16 offset:32288\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );
            __asm__ volatile (
                // j = 2 high halves
                "ds_load_u16_d16_hi %0, %16 offset:25152\n"
                "ds_load_u16_d16_hi %1, %16 offset:26176\n"
                "ds_load_u16_d16_hi %2, %16 offset:27200\n"
                "ds_load_u16_d16_hi %3, %16 offset:28224\n"
                "ds_load_u16_d16_hi %4, %16 offset:29248\n"
                "ds_load_u16_d16_hi %5, %16 offset:30272\n"
                "ds_load_u16_d16_hi %6, %16 offset:31296\n"
                "ds_load_u16_d16_hi %7, %16 offset:32320\n"
                // j = 3 high halves
                "ds_load_u16_d16_hi %8, %16 offset:25184\n"
                "ds_load_u16_d16_hi %9, %16 offset:26208\n"
                "ds_load_u16_d16_hi %10, %16 offset:27232\n"
                "ds_load_u16_d16_hi %11, %16 offset:28256\n"
                "ds_load_u16_d16_hi %12, %16 offset:29280\n"
                "ds_load_u16_d16_hi %13, %16 offset:30304\n"
                "ds_load_u16_d16_hi %14, %16 offset:31328\n"
                "ds_load_u16_d16_hi %15, %16 offset:32352\n"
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

        __asm__ volatile("s_barrier");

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

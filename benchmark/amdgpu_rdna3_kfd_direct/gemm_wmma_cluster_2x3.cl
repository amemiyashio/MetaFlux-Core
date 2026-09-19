/* 256x256x32 Ping-Pong Double-Buffered WMMA GEMM for gfx1103 (AMD Radeon 780M APU)
 *
 * Microarchitecture Innovations:
 * 1. 64 KiB Double-Buffered (Ping-Pong) LDS Pipeline:
 *    - Fits exactly into the 64 KiB WGP LDS hardware limit of RDNA3.
 *    - Decouples DRAM memory latency from WMMA ALU compute: global loads and LDS staging
 *      execute concurrently with the 32 WMMA instructions of the alternate buffer.
 *    - Completely eliminates DRAM stall cycles (vmcnt) during compute.
 * 2. Unrolled 2-Tile Ping-Pong Execution (Zero Runtime Branching):
 *    - Step A strictly uses Buffer 0 for WMMA, stages Buffer 1.
 *    - Step B strictly uses Buffer 1 for WMMA, stages Buffer 0.
 *    - All LDS base addresses and offsets are 100% immutable compile-time constants.
 * 3. 50% Reduction in Hardware Barriers:
 *    - Exactly 1 hardware barrier per K-tile (256 total instead of 512).
 * 4. Two-Phase Hazard-Free D16 Zero-Overhead LDS Direct Packing:
 *    - Decoupled Phase 1 (32 low-half loads into 32 distinct registers) and
 *      Phase 2 (32 high-half loads) eliminating all WAW/RAW scoreboard stalls.
 * 5. Branch-Free Hoisted Epilogue: zero branch/compare instructions.
 * 6. L2 Cache Tile Swizzling (TILE_X=32).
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

#define LDS_A_STRIDE 32
#define LDS_B_STRIDE 256

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 8192 shorts = 16384 bytes
#define LDS_B_SIZE (BK * LDS_B_STRIDE) // 8192 shorts = 16384 bytes

/* short8 staging jobs per 512-thread workgroup */
#define A_PASSES ((BM * BK / 8) / 512) // 2
#define B_PASSES ((BK * BN / 8) / 512) // 2


inline void cluster_barrier(
    __global volatile uint* sync_buf,
    uint wg_id,
    uint tid,
    __local uint* lds_sense,
    uint* local_sense) {

    __asm__ volatile("s_barrier" ::: "memory");

    if (tid == 0) {
        uint sense = *local_sense;
        uint prev = __atomic_fetch_add((__global uint*)&sync_buf[0], 1, __ATOMIC_SEQ_CST);
        if (prev == 5) {
            sync_buf[0] = 0;
            __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            sync_buf[1] = sense;
        } else {
            while (sync_buf[1] != sense) {
                // tight spin on L2 cache line
            }
        }
        *local_sense = sense ^ 1;
        *lds_sense = sense;
    }

    __asm__ volatile("s_barrier" ::: "memory");
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    __global volatile uint *sync_buf,
    uint m, uint n, uint k) {

    // Total LDS = (16384 + 16384) * 2 = 65,536 bytes (exact 64 KiB WGP capacity)
    __local short lds_mem[32768];

    __local short* lds_a0 = lds_mem;                                  // byte offset 0
    __local short* lds_b0 = lds_mem + LDS_A_SIZE;                     // byte offset 16384
    __local short* lds_a1 = lds_mem + (LDS_A_SIZE + LDS_B_SIZE);        // byte offset 32768
    __local short* lds_b1 = lds_mem + (2 * LDS_A_SIZE + LDS_B_SIZE);    // byte offset 49152

    __local uint lds_sense;
    uint local_sense = 1;

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint wg_id = __builtin_amdgcn_workgroup_id_x();

    const uint warp = tid >> 5;          // 0..15
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64; // 0, 64, 128, 192 (4 warps in M)
    const uint warp_n = (warp & 3) * 64;  // 0, 64, 128, 192 (4 warps in N)

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;

    /* Base addresses for B in LDS buffers 0 and 1 */
    const uint lds_b0_base = (uint)(uintptr_t)&lds_b0[warp_n + b_sub_col];
    const uint lds_b1_base = (uint)(uintptr_t)&lds_b1[warp_n + b_sub_col];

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

    const uint num_pairs = (ktiles - 2) >> 1;
    const uint num_barriers = 1;

    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;
    const uint num_col_blocks = (num_wg_x + 2) / 3;
    const uint num_row_blocks = (num_wg_y + 1) / 2;
    const uint total_cblocks = num_row_blocks * num_col_blocks;

    for (uint cb_idx = 0; cb_idx < total_cblocks; ++cb_idx) {
        const uint rb = cb_idx / num_col_blocks;
        const uint cb_in_r = cb_idx % num_col_blocks;
        const uint cb = (rb & 1U) ? (num_col_blocks - 1U - cb_in_r) : cb_in_r;
        const uint wg_r = wg_id / 3;
        const uint wg_c = wg_id % 3;
        const uint swizzled_y = rb * 2 + wg_r;
        const uint swizzled_x = cb * 3 + wg_c;
        const bool is_active = (swizzled_y < num_wg_y) && (swizzled_x < num_wg_x);

        if (is_active) {
            const uint block_row = swizzled_y * BM;
            const uint block_col = swizzled_x * BN;

            float8 acc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = (float8)(0.0f);
                }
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

    const ulong a_step = BK / 8;
    const ulong b_step = ((ulong)BK * (ulong)n) / 8;

    /* PROLOGUE:
     * 1. Issue Global Loads for Tile 0 and Tile 1 into registers.
     * 2. Store Tile 0 into Buffer 0.
     * 3. Sync Buffer 0.
     */
    short8 cur_va[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        cur_va[pass] = *a_ptr[pass];
        a_ptr[pass] += a_step;
    }
    short8 cur_vb[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        cur_vb[pass] = *b_ptr[pass];
        b_ptr[pass] += b_step;
    }

    short8 next_va[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        next_va[pass] = *a_ptr[pass];
        a_ptr[pass] += a_step;
    }
    short8 next_vb[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        next_vb[pass] = *b_ptr[pass];
        b_ptr[pass] += b_step;
    }

    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        *(__local short8*)(&lds_a0[lds_a_off[pass]]) = cur_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        *(__local short8*)(&lds_b0[lds_b_off[pass]]) = cur_vb[pass];
    }

    // Wait for Tile 0 to be established in Buffer 0
    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const uint num_pairs = (ktiles - 2) >> 1;

    /* MAIN UNROLLED PING-PONG LOOP */
    for (uint p = 0; p < num_pairs; ++p) {

        /* =====================================================================
         * SUB-ITERATION 0:
         * Compute WMMA from Buffer 0.
         * Write prefetched next_va/next_vb into Buffer 1.
         * Asynchronously load next cur_va/cur_vb from global DRAM.
         * ===================================================================== */
        #pragma unroll
        for (int pass = 0; pass < A_PASSES; ++pass) {
            cur_va[pass] = *a_ptr[pass];
            a_ptr[pass] += a_step;
        }
        #pragma unroll
        for (int pass = 0; pass < B_PASSES; ++pass) {
            cur_vb[pass] = *b_ptr[pass];
            b_ptr[pass] += b_step;
        }

        #pragma unroll
        for (int pass = 0; pass < A_PASSES; ++pass) {
            *(__local short8*)(&lds_a1[lds_a_off[pass]]) = next_va[pass];
        }
        #pragma unroll
        for (int pass = 0; pass < B_PASSES; ++pass) {
            *(__local short8*)(&lds_b1[lds_b_off[pass]]) = next_vb[pass];
        }

        // --- kf = 0 on Buffer 0 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + 0]);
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
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + 16]);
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
         * Write prefetched cur_va/cur_vb into Buffer 0.
         * Asynchronously load next next_va/next_vb from global DRAM.
         * ===================================================================== */
        #pragma unroll
        for (int pass = 0; pass < A_PASSES; ++pass) {
            next_va[pass] = *a_ptr[pass];
            a_ptr[pass] += a_step;
        }
        #pragma unroll
        for (int pass = 0; pass < B_PASSES; ++pass) {
            next_vb[pass] = *b_ptr[pass];
            b_ptr[pass] += b_step;
        }

        #pragma unroll
        for (int pass = 0; pass < A_PASSES; ++pass) {
            *(__local short8*)(&lds_a0[lds_a_off[pass]]) = cur_va[pass];
        }
        #pragma unroll
        for (int pass = 0; pass < B_PASSES; ++pass) {
            *(__local short8*)(&lds_b0[lds_b_off[pass]]) = cur_vb[pass];
        }

        // --- kf = 0 on Buffer 1 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + 0]);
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
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + 16]);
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
    // 1. Store the final tile (next_va/next_vb) into Buffer 1
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        *(__local short8*)(&lds_a1[lds_a_off[pass]]) = next_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        *(__local short8*)(&lds_b1[lds_b_off[pass]]) = next_vb[pass];
    }

    // 2. Compute tile ktiles - 2 from Buffer 0
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + 0]);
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
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + 16]);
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
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + 0]);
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
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + 16]);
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

            cluster_barrier(sync_buf, wg_id, tid, &lds_sense, &local_sense);
        } else {
            for (uint b = 0; b < num_barriers; ++b) {
                cluster_barrier(sync_buf, wg_id, tid, &lds_sense, &local_sense);
            }
        }
    }
}

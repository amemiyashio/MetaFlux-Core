/* Persistent-kernel B-stationary WMMA GEMM for gfx1103 — no Mesa, no ROCr.
 *
 * Architecture: 24 persistent workgroups (2 per CU, matching the measured
 * co-residency) lock to row bands of the output matrix and sweep the
 * column-tile epochs in shared order. All workgroups process the same
 * column tile epoch concurrently, so each 2 MiB B column tile is read from
 * DRAM once and shared through L2 by every row band — collapsing the
 * matrix-B DRAM stream from (M/BM) passes to one pass. A streams once per
 * workgroup row band.
 *
 * Inner loop is the proven 128x256x64 WMMA pipeline (A k-major LDS + row-major
 * packed B, 4x2 float8 accumulators, v_wmma_f32_16x16x16_f16).
 *
 * Requires m % 128 == 0 and n % 256 == 0 (the benchmark shapes satisfy
 * this). Launch exactly 24 workgroups of 512 threads.
 */

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));

#define BM 128
#define BN 256
#define BK 64

#define LDS_A_STRIDE 72
#define LDS_B_STRIDE 264

#define NUM_WG 24
/* Row bands strided by NUM_WG: WG w handles bands w, w+24, w+48.
 * K=8192: 64 bands -> WGs 0-15 own 3 bands, WGs 16-23 own 2. */

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_persist(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_a[BM * (BK + 8)];
    __local short lds_b[BK * (BN + 8)];

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint wg = __builtin_amdgcn_workgroup_id_x();

    const uint num_wg_x = n / BN;
    const uint a_tpr = BK / 8;
    const uint a_passes = BM / (512 / a_tpr);
    const uint b_passes = (BK * BN / 8) / 512;  /* short8 jobs / 512 threads */

    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 3) * 64;
    const uint warp_n = (warp & 7) * 32;

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;

    float8 acc[4][2];

    /* Row bands owned by this WG (strided by NUM_WG). */
    for (uint band = wg; band < m / BM; band += NUM_WG) {
        const uint block_row = band * BM;
        c[(block_row) * n] = 100.0f + (float)band; /* canary A */

        /* B-stationary epoch loop: all WGs sweep column tiles in the same
         * order so each B column tile is L2-hot for every row band. */
        for (uint epoch = 0; epoch < num_wg_x; ++epoch) {
            const uint block_col = epoch * BN;
            c[(block_row) * n + 1] = 200.0f + (float)epoch; /* canary B */

            /* Fresh accumulators per (band, epoch): each epoch writes a
             * different 128x256 C tile for the same rows. */
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = (float8)(0.0f);

            /* Preload the first k tile of this (band, epoch) into VGPRs. */
            short8 cur_va[2];
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint load_row = load_idx >> 3;
                const uint load_col = (load_idx & 7) << 3;
                const uint global_a_idx = (block_row + load_row) * k + load_col;
                cur_va[pass] = *(__global const short8*)(a + global_a_idx);
            }
            short8 cur_vb[4];
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint b_k = load_idx >> 5;
                const uint b_col = (load_idx & 31) << 3;
                const uint global_b_idx = b_k * n + (block_col + b_col);
                cur_vb[pass] = *(__global const short8*)(b + global_b_idx);
            }

            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint load_row = load_idx >> 3;
                const uint load_col = (load_idx & 7) << 3;
                *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = cur_va[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint b_k = load_idx >> 5;
                const uint b_col = (load_idx & 31) << 3;
                *(__local short8*)(&lds_b[b_k * LDS_B_STRIDE + b_col]) = cur_vb[pass];
            }
            /* Same initial-staging fence as the proven grid kernel: without
             * it, t=0 fragment reads race the cross-thread LDS stores. */
            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

            for (uint t = 0; t < ktiles; ++t) {
                short8 next_va[2];
                short8 next_vb[4];
                if (t + 1 < ktiles) {
                    const uint k_next = (t + 1) * BK;
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const uint load_idx = tid + pass * 512;
                        const uint load_row = load_idx >> 3;
                        const uint load_col = (load_idx & 7) << 3;
                        const uint global_a_idx = (block_row + load_row) * k + (k_next + load_col);
                        next_va[pass] = *(__global const short8*)(a + global_a_idx);
                    }
                    #pragma unroll
                    for (int pass = 0; pass < 4; ++pass) {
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

                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint c = warp_n + j * 16 + b_sub_col;
                        short b_raw[16];
                        #pragma unroll
                        for (int step = 0; step < 16; ++step) {
                            b_raw[step] = lds_b[(kf + step) * LDS_B_STRIDE + c];
                        }
                        uint b_packed[8];
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            b_packed[s] = (uint)(ushort)b_raw[2 * s] | ((uint)(ushort)b_raw[2 * s + 1] << 16);
                        }
                        short16 b_frag = *(short16*)b_packed;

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
                    for (int pass = 0; pass < 2; ++pass) {
                        const uint load_idx = tid + pass * 512;
                        const uint load_row = load_idx >> 3;
                        const uint load_col = (load_idx & 7) << 3;
                        *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = next_va[pass];
                    }
                    #pragma unroll
                    for (int pass = 0; pass < 4; ++pass) {
                        const uint load_idx = tid + pass * 512;
                        const uint b_k = load_idx >> 5;
                        const uint b_col = (load_idx & 31) << 3;
                        *(__local short8*)(&lds_b[b_k * LDS_B_STRIDE + b_col]) = next_vb[pass];
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
                }
            }

            c[(block_row) * n + 2] = 300.0f; /* canary C */
            /* Epilogue: write this epoch's 128x256 C tile. */
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
                    const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        c[(row_base + e) * n + out_col] = acc[i][j][e];
                    }
                }
            }
        }
    }
}

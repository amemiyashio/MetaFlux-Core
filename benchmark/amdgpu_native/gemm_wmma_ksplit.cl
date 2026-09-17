typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));

#define BM 128
#define BN 256
#define BK 64

#define LDS_A_STRIDE 72
#define LDS_B_STRIDE 264

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];

    const uint tid = __builtin_amdgcn_workitem_id_x();

    // 2D Swizzled Workgroup ID (4x4 tile) for optimal L2 cache locality.
    // The k-split is orthogonal to the tile map: adjacent workgroup rows
    // form a pair, raw_wg_y>>1 selects the m-tile row and raw_wg_y&1 the
    // k half, so the swizzle below always sees m/BM rows.
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;

    const uint linear_wg = (raw_wg_y >> 1) * num_wg_x + raw_wg_x;
    // Stripe width adapts to the grid, and a partial final stripe (when
    // num_wg_x is not a stripe-width multiple, e.g. n = 11008 gives 43
    // columns) decomposes its own linear range against the remaining
    // column count - without this, out-of-range x bands overrun the
    // operand buffers and page-fault the GPU.
    const uint TILE_X = (num_wg_x < 4u) ? num_wg_x : 4u;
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

    /* K-split: workgroup_id_y selects the k half; partial results are
     * atomic-added into the pre-zeroed C. */
    const uint split_id = __builtin_amdgcn_workgroup_id_y() & 1u;
    const uint ktiles_full = k / BK;
    const uint k_lo = split_id * (ktiles_full / 2) * BK;

    const uint warp = tid >> 5;         // tid / 32 (0..15)
    const uint lane = tid & 31;         // tid % 32 (0..31)
    const uint warp_m = (warp >> 3) * 64; // 0, 64 (2 warps in M -> 128 rows)
    const uint warp_n = (warp & 7) * 32;  // 0, 32, 64, 96, 128, 160, 192, 224 (8 warps in N -> 256 cols)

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

    const uint ktiles = (split_id == 0u) ? (ktiles_full / 2)
                                         : (ktiles_full - ktiles_full / 2);

    // Preload tile 0 into VGPRs then write to LDS
    // A tile: 128x64 = 8192 elements. 512 threads -> 2 passes of short8
    short8 cur_va[2];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx >> 3;
        const uint load_col = (load_idx & 7) << 3;
        const uint global_a_idx = (block_row + load_row) * k + (k_lo + load_col);
        cur_va[pass] = *(__global const short8*)(a + global_a_idx);
    }

    // B tile: 64x256 = 16384 elements. 512 threads -> 4 passes of short8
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

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    for (uint t = 0; t < ktiles; ++t) {
        // Asynchronously issue global loads for next tile (t + 1)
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

        // Compute current tile using WMMA while next tile loads are in flight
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

        // Synchronize and write next tile to LDS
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

    // Atomically accumulate partial sums into global C (pre-zeroed by the
    // host). gfx1103's global_atomic_add_f32 retires without effect on this
    // path (micro-probe verified), so accumulate through the b32 cmpswap
    // instead - contention is at most the split count per element.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
            const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint out_row = row_base + e;
                if (out_row < m && out_col < n) {
                    __global uint* slot = (__global uint*)&c[out_row * n + out_col];
                    union { float f; uint u; } o, n1;
                    o.u = *slot;
                    for (;;) {
                        n1.f = o.f + acc[i][j][e];
                        uint assumed = o.u;
                        __atomic_compare_exchange_n(slot, &assumed, n1.u, 0,
                                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                        if (assumed == o.u) break;
                        o.u = assumed;
                    }
                }
            }
        }
    }
}

/* Native RDNA3 (gfx1103) WMMA GEMM kernel — tile-parameterized.
 *
 * Compile-time configuration (overridable via -D):
 *   BM x BN x BK workgroup tile. Supported configurations:
 *     128 x 256 x 64  (default;   warp 64x32, acc[4][2], 2M x 8N warps)
 *     256 x 256 x 32  (high AI;   warp 64x64, acc[4][4], 4M x 4N warps)
 *     128 x 128 x 64  (small;     warp 32x32, acc[2][2], 4M x 4N warps)
 *
 * Matrix B is staged row-pair packed: LDS uint words hold two consecutive
 * k elements (2p, 2p+1) of one column, so the inner-loop B fragment read is
 * 8 uint words (4-byte lane stride, conflict-free) instead of 16 scalar
 * 16-bit loads, and no per-element unpack ALUs are needed — the WMMA
 * fragment consumes the packed 32-bit words directly.
 */

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 64
#endif

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef uint uint8 __attribute__((ext_vector_type(8)));

#if BN == 256 && BM == 128
#define WARP_M_STEP 64
#define WARP_N_STEP 32
#define WARPS_N 8
#define ACC_M 4
#define ACC_N 2
#elif BM == 256 && BN == 256
#define WARP_M_STEP 64
#define WARP_N_STEP 64
#define WARPS_N 4
#define ACC_M 4
#define ACC_N 4
#elif BN == 128 && BM == 128
#define WARP_M_STEP 32
#define WARP_N_STEP 32
#define WARPS_N 4
#define ACC_M 2
#define ACC_N 2
#else
#error "Unsupported BM/BN configuration"
#endif

#define LDS_A_STRIDE (BK + 8)
#define LDS_B_PACKED_STRIDE 264 /* uint words per k-pair row */

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_a[BM * LDS_A_STRIDE];
    /* Row-pair packed B: uint word holds (k = 2p, k = 2p + 1) of a column.
     * (BK / 2) pair rows of BN words. */
    __local uint lds_b_packed[(BK / 2) * LDS_B_PACKED_STRIDE];

    const uint tid = __builtin_amdgcn_workitem_id_x();

    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
    const uint TILE_X = (num_wg_x < 16u) ? num_wg_x : 16u;
    const uint stripe_size = TILE_X * num_wg_y;
    const uint stripe_idx = linear_wg / stripe_size;
    const uint in_stripe = linear_wg % stripe_size;
    const uint swizzled_y = in_stripe / TILE_X;
    const uint swizzled_x = stripe_idx * TILE_X + (in_stripe % TILE_X);

    const uint block_row = swizzled_y * BM;
    const uint block_col = swizzled_x * BN;

    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint warp_m = (warp / WARPS_N) * WARP_M_STEP;
    const uint warp_n = (warp % WARPS_N) * WARP_N_STEP;

    float8 acc[ACC_M][ACC_N];
    #pragma unroll
    for (int i = 0; i < ACC_M; ++i)
        #pragma unroll
        for (int j = 0; j < ACC_N; ++j)
            acc[i][j] = (float8)(0.0f);

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;
    /* A staging: BK/8 short8 columns per row -> BK/32 threads per row. */
    const uint a_tpr = BK / 8;            /* threads per A row */
    const uint a_passes = BM / (512 / a_tpr);

    /* Preload tile 0 into VGPRs. */
    short8 cur_va[2];
    #pragma unroll
    for (int pass = 0; pass < a_passes; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / a_tpr;
        const uint load_col = (load_idx % a_tpr) << 3;
        const uint global_a_idx = (block_row + load_row) * k + load_col;
        cur_va[pass] = *(__global const short8*)(a + global_a_idx);
    }

    /* B staging jobs: one uint8 job = k_pair x 8 columns. */
    const uint b_jobs = (BK / 2) * (BN / 8);
    const uint b_passes = b_jobs / 512;
    uint8 cur_pb[2];
    #pragma unroll
    for (int pass = 0; pass < b_passes; ++pass) {
        const uint job = tid + pass * 512;
        const uint k_pair = job / (BN / 8);
        const uint col = (job % (BN / 8)) << 3;
        const short8 v0 = *(__global const short8*)(b + (k_pair * 2) * n + col);
        const short8 v1 = *(__global const short8*)(b + (k_pair * 2 + 1) * n + col);
        uint8 packed;
        packed.s0 = (uint)(ushort)v0.s0 | ((uint)(ushort)v1.s0 << 16);
        packed.s1 = (uint)(ushort)v0.s1 | ((uint)(ushort)v1.s1 << 16);
        packed.s2 = (uint)(ushort)v0.s2 | ((uint)(ushort)v1.s2 << 16);
        packed.s3 = (uint)(ushort)v0.s3 | ((uint)(ushort)v1.s3 << 16);
        packed.s4 = (uint)(ushort)v0.s4 | ((uint)(ushort)v1.s4 << 16);
        packed.s5 = (uint)(ushort)v0.s5 | ((uint)(ushort)v1.s5 << 16);
        packed.s6 = (uint)(ushort)v0.s6 | ((uint)(ushort)v1.s6 << 16);
        packed.s7 = (uint)(ushort)v0.s7 | ((uint)(ushort)v1.s7 << 16);
        cur_pb[pass] = packed;
    }

    /* A tile to LDS; packed B tile to LDS. */
    #pragma unroll
    for (int pass = 0; pass < a_passes; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / a_tpr;
        const uint load_col = (load_idx % a_tpr) << 3;
        *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = cur_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < b_passes; ++pass) {
        const uint job = tid + pass * 512;
        const uint k_pair = job / (BN / 8);
        const uint col = (job % (BN / 8)) << 3;
        *(__local uint8*)(&lds_b_packed[k_pair * LDS_B_PACKED_STRIDE + col]) = cur_pb[pass];
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    for (uint t = 0; t < ktiles; ++t) {
        /* Prefetch the next k tile into VGPRs while computing. */
        short8 next_va[2];
        uint8 next_pb[2];
        if (t + 1 < ktiles) {
            const uint k_next = (t + 1) * BK;
            #pragma unroll
            for (int pass = 0; pass < a_passes; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint load_row = load_idx / a_tpr;
                const uint load_col = (load_idx % a_tpr) << 3;
                const uint global_a_idx = (block_row + load_row) * k + (k_next + load_col);
                next_va[pass] = *(__global const short8*)(a + global_a_idx);
            }
            #pragma unroll
            for (int pass = 0; pass < b_passes; ++pass) {
                const uint job = tid + pass * 512;
                const uint k_pair = job / (BN / 8) + (k_next / 2);
                const uint col = (job % (BN / 8)) << 3;
                const short8 v0 = *(__global const short8*)(b + (k_pair * 2) * n + col);
                const short8 v1 = *(__global const short8*)(b + (k_pair * 2 + 1) * n + col);
                uint8 packed;
                packed.s0 = (uint)(ushort)v0.s0 | ((uint)(ushort)v1.s0 << 16);
                packed.s1 = (uint)(ushort)v0.s1 | ((uint)(ushort)v1.s1 << 16);
                packed.s2 = (uint)(ushort)v0.s2 | ((uint)(ushort)v1.s2 << 16);
                packed.s3 = (uint)(ushort)v0.s3 | ((uint)(ushort)v1.s3 << 16);
                packed.s4 = (uint)(ushort)v0.s4 | ((uint)(ushort)v1.s4 << 16);
                packed.s5 = (uint)(ushort)v0.s5 | ((uint)(ushort)v1.s5 << 16);
                packed.s6 = (uint)(ushort)v0.s6 | ((uint)(ushort)v1.s6 << 16);
                packed.s7 = (uint)(ushort)v0.s7 | ((uint)(ushort)v1.s7 << 16);
                next_pb[pass] = packed;
            }
        }

        #pragma unroll
        for (int kf = 0; kf < BK; kf += 16) {
            short16 a_frag[ACC_M];
            #pragma unroll
            for (int i = 0; i < ACC_M; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + kf]);
            }

            /* B fragment: 8 consecutive k pairs at column c, packed.
             * WMMA consumes the 32-bit k-pair words directly. */
            const uint k_pair_base = kf >> 1;
            #pragma unroll
            for (int j = 0; j < ACC_N; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                uint b_packed[8];
                #pragma unroll
                for (int s = 0; s < 8; ++s)
                    b_packed[s] = lds_b_packed[(k_pair_base + s) * LDS_B_PACKED_STRIDE + c];
                short16 b_frag = *(short16*)b_packed;

                #pragma unroll
                for (int i = 0; i < ACC_M; ++i) {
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
            for (int pass = 0; pass < a_passes; ++pass) {
                const uint load_idx = tid + pass * 512;
                const uint load_row = load_idx / a_tpr;
                const uint load_col = (load_idx % a_tpr) << 3;
                *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = next_va[pass];
            }
            #pragma unroll
            for (int pass = 0; pass < b_passes; ++pass) {
                const uint job = tid + pass * 512;
                const uint k_pair = job / (BN / 8);
                const uint col = (job % (BN / 8)) << 3;
                *(__local uint8*)(&lds_b_packed[k_pair * LDS_B_PACKED_STRIDE + col]) = next_pb[pass];
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
        }
    }

    /* Write accumulators to global C */
    #pragma unroll
    for (int i = 0; i < ACC_M; ++i) {
        #pragma unroll
        for (int j = 0; j < ACC_N; ++j) {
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

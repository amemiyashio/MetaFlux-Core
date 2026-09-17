typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));

#define BM 128
#define BN 128
#define BK 64

#define LDS_A_STRIDE 64
#define LDS_B_STRIDE 136

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint block_row = __builtin_amdgcn_workgroup_id_y() * BM;
    const uint block_col = __builtin_amdgcn_workgroup_id_x() * BN;

    const uint warp = tid >> 5;         // tid / 32
    const uint lane = tid & 31;         // tid % 32
    const uint warp_m = (warp >> 1) * 32; // 0, 32, 64, 96
    const uint warp_n = (warp & 1) * 64;  // 0, 64

    float8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (float8)(0.0f);
        }
    }

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;
    for (uint t = 0; t < ktiles; ++t) {
        const uint k0 = t * BK;

        // Cooperative load of A: 128 rows x 64 cols = 8192 elements
        // 256 threads -> 32 elements (4 x short8) per thread
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint load_idx = tid + pass * 256;
            const uint load_row = load_idx >> 3; // 0..127
            const uint load_col = (load_idx & 7) << 3; // 0, 8, 16, 24, 32, 40, 48, 56
            const uint global_a_idx = (block_row + load_row) * k + (k0 + load_col);
            short8 va = *(__global const short8*)(a + global_a_idx);
            *(__local short8*)(&lds_a[load_row * LDS_A_STRIDE + load_col]) = va;
        }

        // Cooperative load of B: 64 rows x 128 cols = 8192 elements
        // 256 threads -> 32 elements (4 x short8) per thread
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint load_idx = tid + pass * 256;
            const uint b_k = load_idx >> 4; // 0..63
            const uint b_col = (load_idx & 15) << 3; // 0..120
            const uint global_b_idx = (k0 + b_k) * n + (block_col + b_col);
            short8 vb = *(__global const short8*)(b + global_b_idx);
            *(__local short8*)(&lds_b[b_k * LDS_B_STRIDE + b_col]) = vb;
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        #pragma unroll
        for (int kf = 0; kf < BK; kf += 16) {
            short16 a_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + kf]);
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint c = warp_n + j * 16 + b_sub_col;
                #pragma unroll
                for (int step = 0; step < 16; ++step) {
                    b_frag[j][step] = lds_b[(kf + step) * LDS_B_STRIDE + c];
                }
            }

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
                    );
                }
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
    }

    // Write accumulators to global C
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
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

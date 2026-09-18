// Native AMDGPU compute kernel: 128x128x32 Wave32 WMMA Matrix-Core Engine
// High occupancy for small matrix shapes (M, N <= 1024)

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef uint uint8 __attribute__((ext_vector_type(8)));

#define BM 128
#define BN 128
#define BK 32

#define LDS_A_STRIDE (BK + 8) // 40
#define LDS_B_STRIDE (BN + 8) // 136

#define A_PASSES ((BM * BK / 8) / 256) // 2
#define B_PASSES ((BK * BN / 8) / 256) // 2

__kernel __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(2, 4)))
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
#define TILE_X_OVERRIDE 16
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

    const uint warp = tid >> 5;          // 0..7 (8 warps)
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64; // 0, 64 (2 warps in M)
    const uint warp_n = (warp & 3) * 32;  // 0, 32, 64, 96 (4 warps in N)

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

    const uint ktiles = k / BK;

    const uint lds_b_base = (uint)(uintptr_t)&lds_b[warp_n + b_sub_col];

    uint lds_a_off[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        lds_a_off[pass] = load_row * LDS_A_STRIDE + load_col;
    }

    uint lds_b_off[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint b_k = load_idx / (BN / 8);
        const uint b_col = (load_idx % (BN / 8)) << 3;
        lds_b_off[pass] = b_k * LDS_B_STRIDE + b_col;
    }

    __global const short8* a_ptr[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        const ulong global_a_idx = (ulong)(block_row + load_row) * (ulong)k + (ulong)load_col;
        a_ptr[pass] = (__global const short8*)(a + global_a_idx);
    }

    __global const short8* b_ptr[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 256;
        const uint b_k = load_idx / (BN / 8);
        const uint b_col = (load_idx % (BN / 8)) << 3;
        const ulong global_b_idx = (ulong)b_k * (ulong)n + (ulong)(block_col + b_col);
        b_ptr[pass] = (__global const short8*)(b + global_b_idx);
    }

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

            uint8 b_reg[2];

            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:0\n"
                "ds_load_u16_d16 %1, %16 offset:544\n"
                "ds_load_u16_d16 %2, %16 offset:1088\n"
                "ds_load_u16_d16 %3, %16 offset:1632\n"
                "ds_load_u16_d16 %4, %16 offset:2176\n"
                "ds_load_u16_d16 %5, %16 offset:2720\n"
                "ds_load_u16_d16 %6, %16 offset:3264\n"
                "ds_load_u16_d16 %7, %16 offset:3808\n"
                "ds_load_u16_d16 %8, %16 offset:32\n"
                "ds_load_u16_d16 %9, %16 offset:576\n"
                "ds_load_u16_d16 %10, %16 offset:1120\n"
                "ds_load_u16_d16 %11, %16 offset:1664\n"
                "ds_load_u16_d16 %12, %16 offset:2208\n"
                "ds_load_u16_d16 %13, %16 offset:2752\n"
                "ds_load_u16_d16 %14, %16 offset:3296\n"
                "ds_load_u16_d16 %15, %16 offset:3840\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:272\n"
                "ds_load_u16_d16_hi %1, %16 offset:816\n"
                "ds_load_u16_d16_hi %2, %16 offset:1360\n"
                "ds_load_u16_d16_hi %3, %16 offset:1904\n"
                "ds_load_u16_d16_hi %4, %16 offset:2448\n"
                "ds_load_u16_d16_hi %5, %16 offset:2992\n"
                "ds_load_u16_d16_hi %6, %16 offset:3536\n"
                "ds_load_u16_d16_hi %7, %16 offset:4080\n"
                "ds_load_u16_d16_hi %8, %16 offset:304\n"
                "ds_load_u16_d16_hi %9, %16 offset:848\n"
                "ds_load_u16_d16_hi %10, %16 offset:1392\n"
                "ds_load_u16_d16_hi %11, %16 offset:1936\n"
                "ds_load_u16_d16_hi %12, %16 offset:2480\n"
                "ds_load_u16_d16_hi %13, %16 offset:3024\n"
                "ds_load_u16_d16_hi %14, %16 offset:3568\n"
                "ds_load_u16_d16_hi %15, %16 offset:4112\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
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

        // --- kf = 1 ---
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a[r * LDS_A_STRIDE + 16]);
            }

            uint8 b_reg[2];

            __asm__ volatile (
                "ds_load_u16_d16 %0, %16 offset:4352\n"
                "ds_load_u16_d16 %1, %16 offset:4896\n"
                "ds_load_u16_d16 %2, %16 offset:5440\n"
                "ds_load_u16_d16 %3, %16 offset:5984\n"
                "ds_load_u16_d16 %4, %16 offset:6528\n"
                "ds_load_u16_d16 %5, %16 offset:7072\n"
                "ds_load_u16_d16 %6, %16 offset:7616\n"
                "ds_load_u16_d16 %7, %16 offset:8160\n"
                "ds_load_u16_d16 %8, %16 offset:4384\n"
                "ds_load_u16_d16 %9, %16 offset:4928\n"
                "ds_load_u16_d16 %10, %16 offset:5472\n"
                "ds_load_u16_d16 %11, %16 offset:6016\n"
                "ds_load_u16_d16 %12, %16 offset:6560\n"
                "ds_load_u16_d16 %13, %16 offset:7104\n"
                "ds_load_u16_d16 %14, %16 offset:7648\n"
                "ds_load_u16_d16 %15, %16 offset:8192\n"
                : "=v"(b_reg[0].s0), "=v"(b_reg[0].s1), "=v"(b_reg[0].s2), "=v"(b_reg[0].s3),
                  "=v"(b_reg[0].s4), "=v"(b_reg[0].s5), "=v"(b_reg[0].s6), "=v"(b_reg[0].s7),
                  "=v"(b_reg[1].s0), "=v"(b_reg[1].s1), "=v"(b_reg[1].s2), "=v"(b_reg[1].s3),
                  "=v"(b_reg[1].s4), "=v"(b_reg[1].s5), "=v"(b_reg[1].s6), "=v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            __asm__ volatile (
                "ds_load_u16_d16_hi %0, %16 offset:4624\n"
                "ds_load_u16_d16_hi %1, %16 offset:5168\n"
                "ds_load_u16_d16_hi %2, %16 offset:5712\n"
                "ds_load_u16_d16_hi %3, %16 offset:6256\n"
                "ds_load_u16_d16_hi %4, %16 offset:6800\n"
                "ds_load_u16_d16_hi %5, %16 offset:7344\n"
                "ds_load_u16_d16_hi %6, %16 offset:7888\n"
                "ds_load_u16_d16_hi %7, %16 offset:8432\n"
                "ds_load_u16_d16_hi %8, %16 offset:4656\n"
                "ds_load_u16_d16_hi %9, %16 offset:5200\n"
                "ds_load_u16_d16_hi %10, %16 offset:5744\n"
                "ds_load_u16_d16_hi %11, %16 offset:6288\n"
                "ds_load_u16_d16_hi %12, %16 offset:6832\n"
                "ds_load_u16_d16_hi %13, %16 offset:7376\n"
                "ds_load_u16_d16_hi %14, %16 offset:7920\n"
                "ds_load_u16_d16_hi %15, %16 offset:8464\n"
                : "+v"(b_reg[0].s0), "+v"(b_reg[0].s1), "+v"(b_reg[0].s2), "+v"(b_reg[0].s3),
                  "+v"(b_reg[0].s4), "+v"(b_reg[0].s5), "+v"(b_reg[0].s6), "+v"(b_reg[0].s7),
                  "+v"(b_reg[1].s0), "+v"(b_reg[1].s1), "+v"(b_reg[1].s2), "+v"(b_reg[1].s3),
                  "+v"(b_reg[1].s4), "+v"(b_reg[1].s5), "+v"(b_reg[1].s6), "+v"(b_reg[1].s7)
                : "v"(lds_b_base)
            );

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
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
        for (int j = 0; j < 2; ++j) {
            const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
            __global float* c_ptr = c + (ulong)row_base * (ulong)n + (ulong)out_col;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                c_ptr[(ulong)e * (ulong)n] = acc[i][j][e];
            }
        }
    }
}

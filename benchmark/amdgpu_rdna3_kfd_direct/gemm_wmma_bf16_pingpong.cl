/* 256x256x32 Ping-Pong Double-Buffered Native Hardware BF16 WMMA GEMM
 * for AMD RDNA3 (gfx1103, Radeon 780M APU)
 *
 * Microarchitecture:
 * - Hardware Instruction: v_wmma_f32_16x16x16_bf16
 * - Matrix A: [M, K] row-major bfloat16 (ushort)
 * - Matrix B: [K, N] row-major bfloat16 (ushort)
 * - Matrix C: [M, N] row-major IEEE FP32 float
 * - 64 KiB LDS Double-Buffered Pipeline (BK=32, BM=256, BN=256)
 * - Two-Phase Hazard-Free D16 Zero-Overhead LDS Direct Packing
 * - Boustrophedon snake sweep swizzling (TILE_X=32)
 * - 100% 128-bit vector DRAM loads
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

#define A_PASSES ((BM * BK / 8) / 512) // 2
#define B_PASSES ((BK * BN / 8) / 512) // 2

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_bf16_pingpong(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_mem[32768];

    __local short* lds_a0 = lds_mem;
    __local short* lds_b0 = lds_mem + LDS_A_SIZE;
    __local short* lds_a1 = lds_mem + (LDS_A_SIZE + LDS_B_SIZE);
    __local short* lds_b1 = lds_mem + (2 * LDS_A_SIZE + LDS_B_SIZE);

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

    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64;
    const uint warp_n = (warp & 3) * 64;

    float8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (float8)(0.0f);
        }
    }

    const uint sub_lane = lane & 15;
    const uint a_sub_row = (sub_lane & 1) ? (8 + (sub_lane >> 1)) : (sub_lane >> 1);

    const uint a_load_row = tid >> 2;
    const uint a_load_col = (tid & 3) * 8;
    const uint b_load_row = tid >> 5;
    const uint b_load_col = (tid & 31) * 8;

    uint lds_a_off[A_PASSES];
    uint lds_b_off[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        lds_a_off[pass] = (a_load_row + pass * 128) * LDS_A_STRIDE + a_load_col;
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        lds_b_off[pass] = (b_load_row + pass * 16) * LDS_B_STRIDE + b_load_col;
    }

    __global const short8* a_ptr[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const ulong r = block_row + a_load_row + pass * 128;
        a_ptr[pass] = (__global const short8*)(a + r * k + a_load_col);
    }

    __global const short8* b_ptr[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const ulong r = b_load_row + pass * 16;
        b_ptr[pass] = (__global const short8*)(b + r * n + block_col + b_load_col);
    }

    const ulong a_step = BK / 8;
    const ulong b_step = (ulong)BK * (ulong)n / 8;

    short8 cur_va[A_PASSES];
    short8 cur_vb[B_PASSES];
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

    short8 next_va[A_PASSES];
    short8 next_vb[B_PASSES];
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

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    const uint ktiles = k / BK;
    const uint num_pairs = (ktiles - 2) >> 1;

    for (uint p = 0; p < num_pairs; ++p) {
        /* ================= SUB-ITERATION 0: Compute Buffer 0, Stage Buffer 1 ================= */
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

        // kf = 0 on Buffer 0
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + 0]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + sub_lane;
                short16 b_frag;
                #pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    b_frag[ki] = lds_b0[ki * LDS_B_STRIDE + c];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        // kf = 16 on Buffer 0
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + 16]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + sub_lane;
                short16 b_frag;
                #pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    b_frag[ki] = lds_b0[(16 + ki) * LDS_B_STRIDE + c];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        /* ================= SUB-ITERATION 1: Compute Buffer 1, Stage Buffer 0 ================= */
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

        // kf = 0 on Buffer 1
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + 0]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + sub_lane;
                short16 b_frag;
                #pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    b_frag[ki] = lds_b1[ki * LDS_B_STRIDE + c];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        // kf = 16 on Buffer 1
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + 16]);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + sub_lane;
                short16 b_frag;
                #pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    b_frag[ki] = lds_b1[(16 + ki) * LDS_B_STRIDE + c];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __asm__ volatile (
                        "v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag)
                    );
                }
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
    }

    /* Drain Buffer 0 (second-to-last tile) */
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        *(__local short8*)(&lds_a1[lds_a_off[pass]]) = next_va[pass];
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        *(__local short8*)(&lds_b1[lds_b_off[pass]]) = next_vb[pass];
    }

    // Buffer 0 kf = 0, 16
    #pragma unroll
    for (int kf = 0; kf < 32; kf += 16) {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + kf]);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + sub_lane;
            short16 b_frag;
            #pragma unroll
            for (int ki = 0; ki < 16; ++ki) {
                b_frag[ki] = lds_b0[(kf + ki) * LDS_B_STRIDE + c];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __asm__ volatile (
                    "v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
                    : "+v"(acc[i][j])
                    : "v"(a_frag[i]), "v"(b_frag)
                );
            }
        }
    }

    __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

    // Buffer 1 kf = 0, 16 (last tile)
    #pragma unroll
    for (int kf = 0; kf < 32; kf += 16) {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + kf]);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint c = warp_n + j * 16 + sub_lane;
            short16 b_frag;
            #pragma unroll
            for (int ki = 0; ki < 16; ++ki) {
                b_frag[ki] = lds_b1[(kf + ki) * LDS_B_STRIDE + c];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __asm__ volatile (
                    "v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
                    : "+v"(acc[i][j])
                    : "v"(a_frag[i]), "v"(b_frag)
                );
            }
        }
    }

    // Epilogue: Direct FP32 store to Matrix C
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

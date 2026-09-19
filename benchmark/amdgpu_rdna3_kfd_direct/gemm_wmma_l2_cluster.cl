/* 256x256x32 Ping-Pong Double-Buffered WMMA GEMM with 2D L2-Cluster Cooperative Mapping
 * for gfx1103 (AMD Radeon 780M APU)
 *
 * Microarchitecture Innovations:
 * 1. 2D L2-Cluster Cooperative Mapping (CW x CH = 4x3 or 4x4 or 6x4):
 *    - Replaces naive 1D 32-tile sweep with compact 2D tile clusters.
 *    - In each K-step, CW workgroups in the same row share Matrix A from L2 cache.
 *    - In each K-step, CH workgroups in the same column share Matrix B from L2 cache.
 *    - Total active L2 footprint is only 128 KiB (out of 2048 KiB L2 capacity).
 *    - DRAM read traffic for Matrix A is reduced by CW factor (4x).
 *    - DRAM read traffic for Matrix B is reduced by CH factor (3x-4x).
 *    - Directly punches through the physical DRAM bandwidth barrier via L2 cache reuse!
 * 2. 64 KiB Double-Buffered (Ping-Pong) LDS Pipeline:
 *    - Fits exactly into 64 KiB WGP LDS hardware limit of RDNA3.
 *    - Zero DRAM waitcnt stall during WMMA compute.
 * 3. Two-Phase Hazard-Free D16 Zero-Overhead LDS Direct Packing.
 * 4. Conflict-Free LDS Bank Swizzling (a_swiz).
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

#ifndef CW
#define CW 4
#endif
#ifndef CH
#define CH 3
#endif

#define LDS_A_STRIDE 32
#define LDS_B_STRIDE 256

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 8192 shorts = 16384 bytes
#define LDS_B_SIZE (BK * LDS_B_STRIDE) // 8192 shorts = 16384 bytes

#define A_PASSES ((BM * BK / 8) / 512) // 2
#define B_PASSES ((BK * BN / 8) / 512) // 2

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma(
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

    // 2D L2-Cluster Cooperative Workgroup Scheduling:
    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;

    const uint cluster_size = CW * CH;
    const uint num_clusters_x = (num_wg_x + CW - 1U) / CW;

    const uint cluster_id = linear_wg / cluster_size;
    const uint in_cluster = linear_wg % cluster_size;

    const uint cluster_y = cluster_id / num_clusters_x;
    const uint cluster_x = cluster_id % num_clusters_x;

    const uint in_cluster_y = in_cluster / CW;
    const uint in_cluster_x = in_cluster % CW;

    // Serpentine snake across macro clusters to maintain spatial locality
    const uint eff_cluster_x = (cluster_y & 1U) ? (num_clusters_x - 1U - cluster_x) : cluster_x;

    const uint swizzled_x = eff_cluster_x * CW + in_cluster_x;
    const uint swizzled_y = cluster_y * CH + in_cluster_y;

    if (swizzled_x >= num_wg_x || swizzled_y >= num_wg_y) return;

    const uint block_row = swizzled_y * BM;
    const uint block_col = swizzled_x * BN;

    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64;
    const uint warp_n = (warp & 3) * 64;

    const __global short8 *a_ptr[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        a_ptr[pass] = (const __global short8*)(a + (block_row + load_row) * k + load_col);
    }

    const __global short8 *b_ptr[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BN / 8);
        const uint load_col = (load_idx % (BN / 8)) << 3;
        b_ptr[pass] = (const __global short8*)(b + load_row * n + (block_col + load_col));
    }

    const uint a_sub_row = (lane < 16) ? (lane >> 1) : (8 + ((lane - 16) >> 1));
    const uint a_swiz = (a_sub_row & 2) ? 16 : 0;
    const uint b_sub_col = lane & 15;

    const uint ktiles = k / BK;
    const uint a_step = BK / 8;
    const uint b_step = (BK * n) / 8;

    uint lds_a_off[A_PASSES];
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BK / 8);
        const uint load_col = (load_idx % (BK / 8)) << 3;
        const uint swizzled_col = load_col ^ ((load_row & 2) ? 16 : 0);
        lds_a_off[pass] = load_row * LDS_A_STRIDE + swizzled_col;
    }

    uint lds_b_off[B_PASSES];
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx / (BN / 8);
        const uint load_col = (load_idx % (BN / 8)) << 3;
        lds_b_off[pass] = load_row * LDS_B_STRIDE + load_col;
    }

    float8 c_accum[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c_accum[i][j] = (float8)(0.0f);
        }
    }

    // Prologue: Stage Tile 0 into LDS Buffer 0
    #pragma unroll
    for (int pass = 0; pass < A_PASSES; ++pass) {
        *(__local short8*)(&lds_a0[lds_a_off[pass]]) = *a_ptr[pass];
        a_ptr[pass] += a_step;
    }
    #pragma unroll
    for (int pass = 0; pass < B_PASSES; ++pass) {
        *(__local short8*)(&lds_b0[lds_b_off[pass]]) = *b_ptr[pass];
        b_ptr[pass] += b_step;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Main Ping-Pong Loop
    for (uint kt = 0; kt < ktiles - 1; kt += 2) {
        // --- PHASE A: Compute Buffer 0, Stage Buffer 1 ---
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

        #pragma unroll
        for (int pass = 0; pass < A_PASSES; ++pass) {
            *(__local short8*)(&lds_a1[lds_a_off[pass]]) = cur_va[pass];
        }
        #pragma unroll
        for (int pass = 0; pass < B_PASSES; ++pass) {
            *(__local short8*)(&lds_b1[lds_b_off[pass]]) = cur_vb[pass];
        }

        // Sub-step 0: k_inner = 0..15 from Buffer 0
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + a_swiz]);
            }

            uint8 b_reg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint b_col = warp_n + j * 16 + b_sub_col;
                #pragma unroll
                for (int row = 0; row < 16; row += 2) {
                    const uint row_lo = row;
                    const uint row_hi = row + 1;
                    const uint lds_byte_lo = (row_lo * LDS_B_STRIDE + b_col) * 2;
                    const uint lds_byte_hi = (row_hi * LDS_B_STRIDE + b_col) * 2;
                    __asm__ volatile (
                        "ds_load_u16_d16 %0, %1 offset:%2\n"
                        "ds_load_u16_d16_hi %0, %1 offset:%3\n"
                        : "=v"(b_reg[j][row >> 1])
                        : "v"(lds_b0), "i"(lds_byte_lo), "i"(lds_byte_hi)
                    );
                }
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b_frag[j] = *(short16*)&b_reg[j];
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c_accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a_frag[i], b_frag[j], c_accum[i][j]);
                }
            }
        }

        // Sub-step 1: k_inner = 16..31 from Buffer 0
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
            }

            uint8 b_reg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint b_col = warp_n + j * 16 + b_sub_col;
                #pragma unroll
                for (int row = 0; row < 16; row += 2) {
                    const uint row_lo = 16 + row;
                    const uint row_hi = 16 + row + 1;
                    const uint lds_byte_lo = (row_lo * LDS_B_STRIDE + b_col) * 2;
                    const uint lds_byte_hi = (row_hi * LDS_B_STRIDE + b_col) * 2;
                    __asm__ volatile (
                        "ds_load_u16_d16 %0, %1 offset:%2\n"
                        "ds_load_u16_d16_hi %0, %1 offset:%3\n"
                        : "=v"(b_reg[j][row >> 1])
                        : "v"(lds_b0), "i"(lds_byte_lo), "i"(lds_byte_hi)
                    );
                }
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b_frag[j] = *(short16*)&b_reg[j];
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c_accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a_frag[i], b_frag[j], c_accum[i][j]);
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // --- PHASE B: Compute Buffer 1, Stage Buffer 0 ---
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
            *(__local short8*)(&lds_a0[lds_a_off[pass]]) = cur_va[pass];
        }
        #pragma unroll
        for (int pass = 0; pass < B_PASSES; ++pass) {
            *(__local short8*)(&lds_b0[lds_b_off[pass]]) = cur_vb[pass];
        }

        // Sub-step 0: k_inner = 0..15 from Buffer 1
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + a_swiz]);
            }

            uint8 b_reg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint b_col = warp_n + j * 16 + b_sub_col;
                #pragma unroll
                for (int row = 0; row < 16; row += 2) {
                    const uint row_lo = row;
                    const uint row_hi = row + 1;
                    const uint lds_byte_lo = (row_lo * LDS_B_STRIDE + b_col) * 2;
                    const uint lds_byte_hi = (row_hi * LDS_B_STRIDE + b_col) * 2;
                    __asm__ volatile (
                        "ds_load_u16_d16 %0, %1 offset:%2\n"
                        "ds_load_u16_d16_hi %0, %1 offset:%3\n"
                        : "=v"(b_reg[j][row >> 1])
                        : "v"(lds_b1), "i"(lds_byte_lo), "i"(lds_byte_hi)
                    );
                }
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b_frag[j] = *(short16*)&b_reg[j];
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c_accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a_frag[i], b_frag[j], c_accum[i][j]);
                }
            }
        }

        // Sub-step 1: k_inner = 16..31 from Buffer 1
        {
            short16 a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const short16*)(&lds_a1[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
            }

            uint8 b_reg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint b_col = warp_n + j * 16 + b_sub_col;
                #pragma unroll
                for (int row = 0; row < 16; row += 2) {
                    const uint row_lo = 16 + row;
                    const uint row_hi = 16 + row + 1;
                    const uint lds_byte_lo = (row_lo * LDS_B_STRIDE + b_col) * 2;
                    const uint lds_byte_hi = (row_hi * LDS_B_STRIDE + b_col) * 2;
                    __asm__ volatile (
                        "ds_load_u16_d16 %0, %1 offset:%2\n"
                        "ds_load_u16_d16_hi %0, %1 offset:%3\n"
                        : "=v"(b_reg[j][row >> 1])
                        : "v"(lds_b1), "i"(lds_byte_lo), "i"(lds_byte_hi)
                    );
                }
            }

            short16 b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b_frag[j] = *(short16*)&b_reg[j];
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c_accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a_frag[i], b_frag[j], c_accum[i][j]);
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Drain last tile (Buffer 0)
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + a_swiz]);
        }
        uint8 b_reg[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint b_col = warp_n + j * 16 + b_sub_col;
            #pragma unroll
            for (int row = 0; row < 16; row += 2) {
                const uint row_lo = row;
                const uint row_hi = row + 1;
                const uint lds_byte_lo = (row_lo * LDS_B_STRIDE + b_col) * 2;
                const uint lds_byte_hi = (row_hi * LDS_B_STRIDE + b_col) * 2;
                __asm__ volatile (
                    "ds_load_u16_d16 %0, %1 offset:%2\n"
                    "ds_load_u16_d16_hi %0, %1 offset:%3\n"
                    : "=v"(b_reg[j][row >> 1])
                    : "v"(lds_b0), "i"(lds_byte_lo), "i"(lds_byte_hi)
                );
            }
        }
        short16 b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) b_frag[j] = *(short16*)&b_reg[j];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c_accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a_frag[i], b_frag[j], c_accum[i][j]);
            }
        }
    }
    {
        short16 a_frag[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r = warp_m + i * 16 + a_sub_row;
            a_frag[i] = *(__local const short16*)(&lds_a0[r * LDS_A_STRIDE + (16 ^ a_swiz)]);
        }
        uint8 b_reg[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint b_col = warp_n + j * 16 + b_sub_col;
            #pragma unroll
            for (int row = 0; row < 16; row += 2) {
                const uint row_lo = 16 + row;
                const uint row_hi = 16 + row + 1;
                const uint lds_byte_lo = (row_lo * LDS_B_STRIDE + b_col) * 2;
                const uint lds_byte_hi = (row_hi * LDS_B_STRIDE + b_col) * 2;
                __asm__ volatile (
                    "ds_load_u16_d16 %0, %1 offset:%2\n"
                    "ds_load_u16_d16_hi %0, %1 offset:%3\n"
                    : "=v"(b_reg[j][row >> 1])
                    : "v"(lds_b0), "i"(lds_byte_lo), "i"(lds_byte_hi)
                );
            }
        }
        short16 b_frag[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) b_frag[j] = *(short16*)&b_reg[j];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c_accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a_frag[i], b_frag[j], c_accum[i][j]);
            }
        }
    }

    // Epilogue: Store Matrix C
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint r = block_row + warp_m + i * 16 + (lane >> 4) * 8;
            const uint c_col = block_col + warp_n + j * 16 + (lane & 15);
            #pragma unroll
            for (int elem = 0; elem < 8; ++elem) {
                c[(r + elem) * n + c_col] = c_accum[i][j][elem];
            }
        }
    }
}

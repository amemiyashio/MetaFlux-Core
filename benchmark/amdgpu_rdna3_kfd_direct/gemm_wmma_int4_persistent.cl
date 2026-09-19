/* 256x256x128 Deep-K Persistent Workgroup Native Hardware INT4 WMMA GEMM
 * for AMD RDNA3 (gfx1103, Radeon 780M APU)
 *
 * Microarchitecture Breakthrough:
 * 1. Persistent Workgroup Architecture:
 *    - Dispatches exactly 12 resident workgroups (2 per WGP across 6 WGPs)
 *    - Eliminates MES/CP dispatch overhead, queue latency, and wave draining/refilling bubbles
 *    - Persistent hardware residency maintains warm L2 cache lines and hot register states
 * 2. Atomic Global Work Stealing:
 *    - Workgroups atomically claim tiles from a monotonic counter in global memory
 *    - Perfect dynamic load balancing: no tail workgroup idling or straggler CU starvation
 * 3. 100% 128-Bit Vector Memory Hierarchy:
 *    - 64 KiB Double-Buffered LDS Pipeline (BK=128, 8 K-steps, 128 WMMA/warp)
 *    - v_wmma_i32_16x16x16_iu4 neg_lo:[1,1,0]
 */

typedef int int8_vec __attribute__((ext_vector_type(8)));
typedef int int4_vec __attribute__((ext_vector_type(4)));
typedef int int2_vec __attribute__((ext_vector_type(2)));

#ifndef BM
#define BM 256
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 128
#endif

#define LDS_A_STRIDE 64
#define LDS_B_STRIDE 64

#define LDS_A_SIZE (BM * LDS_A_STRIDE) // 16384 bytes
#define LDS_B_SIZE (BN * LDS_B_STRIDE) // 16384 bytes

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void gemm_wmma_int4_persistent(
    __global int *c,
    __global const char *a,
    __global const char *b,
    __global volatile uint *work_counter,
    uint m, uint n, uint k) {

    __local char lds_mem[65536];

    __local char* lds_a0 = lds_mem;
    __local char* lds_b0 = lds_mem + LDS_A_SIZE;
    __local char* lds_a1 = lds_mem + (LDS_A_SIZE + LDS_B_SIZE);
    __local char* lds_b1 = lds_mem + (2 * LDS_A_SIZE + LDS_B_SIZE);

    __local uint* p_shared_tile_idx = (__local uint*)lds_mem;

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;
    const uint total_tiles = num_wg_x * num_wg_y;

#ifndef TILE_X_OVERRIDE
#define TILE_X_OVERRIDE 32
#endif
    const uint TILE_X = (num_wg_x < TILE_X_OVERRIDE) ? num_wg_x : TILE_X_OVERRIDE;
    const uint full_stripes = num_wg_x / TILE_X;
    const uint rem_x = num_wg_x - full_stripes * TILE_X;
    const uint full_slots = full_stripes * TILE_X * num_wg_y;

    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint warp_m = (warp >> 2) * 64;
    const uint warp_n = (warp & 3) * 64;

    const uint sub_lane = lane & 15;
    const uint a_sub_row = (sub_lane & 1) ? (8 + (sub_lane >> 1)) : (sub_lane >> 1);
    const uint b_sub_col = sub_lane;

    const uint ktiles = k / BK;
    const ulong k_bytes = (ulong)k >> 1;

    const uint a_load_row = tid >> 1;
    const uint a_load_col = (tid & 1) * 32;
    const uint lds_a_off = a_load_row * LDS_A_STRIDE + a_load_col;

    const uint b_load_col = tid >> 1;
    const uint b_load_k = (tid & 1) * 32;
    const uint lds_b_off = b_load_col * LDS_B_STRIDE + b_load_k;

    const ulong a_step = 64 / 16;
    const ulong b_step = 64 / 16;

    // Persistent Work Stealing Loop
    while (true) {
        if (tid == 0) {
            *p_shared_tile_idx = __atomic_fetch_add(work_counter, 1U, __ATOMIC_RELAXED);
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        const uint linear_wg = *p_shared_tile_idx;
        if (linear_wg >= total_tiles) break;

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

        int8_vec acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = (int8_vec)(0);
            }
        }

        const ulong global_a_idx = (ulong)(block_row + a_load_row) * k_bytes + (ulong)a_load_col;
        __global const int4_vec* a_ptr0 = (__global const int4_vec*)(a + global_a_idx);
        __global const int4_vec* a_ptr1 = (__global const int4_vec*)(a + global_a_idx + 16);

        const ulong global_b_idx = (ulong)(block_col + b_load_col) * k_bytes + (ulong)b_load_k;
        __global const int4_vec* b_ptr0 = (__global const int4_vec*)(b + global_b_idx);
        __global const int4_vec* b_ptr1 = (__global const int4_vec*)(b + global_b_idx + 16);

        int4_vec cur_va0 = *a_ptr0; a_ptr0 += a_step;
        int4_vec cur_va1 = *a_ptr1; a_ptr1 += a_step;
        int4_vec cur_vb0 = *b_ptr0; b_ptr0 += b_step;
        int4_vec cur_vb1 = *b_ptr1; b_ptr1 += b_step;

        int4_vec next_va0 = *a_ptr0; a_ptr0 += a_step;
        int4_vec next_va1 = *a_ptr1; a_ptr1 += a_step;
        int4_vec next_vb0 = *b_ptr0; b_ptr0 += b_step;
        int4_vec next_vb1 = *b_ptr1; b_ptr1 += b_step;

        __asm__ volatile("s_barrier" ::: "memory");

        *(__local int4_vec*)(&lds_a0[lds_a_off]) = cur_va0;
        *(__local int4_vec*)(&lds_a0[lds_a_off + 16]) = cur_va1;
        *(__local int4_vec*)(&lds_b0[lds_b_off]) = cur_vb0;
        *(__local int4_vec*)(&lds_b0[lds_b_off + 16]) = cur_vb1;

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        const uint num_pairs = (ktiles - 2) >> 1;

        for (uint p = 0; p < num_pairs; ++p) {
            cur_va0 = *a_ptr0; a_ptr0 += a_step;
            cur_va1 = *a_ptr1; a_ptr1 += a_step;
            cur_vb0 = *b_ptr0; b_ptr0 += b_step;
            cur_vb1 = *b_ptr1; b_ptr1 += b_step;

            *(__local int4_vec*)(&lds_a1[lds_a_off]) = next_va0;
            *(__local int4_vec*)(&lds_a1[lds_a_off + 16]) = next_va1;
            *(__local int4_vec*)(&lds_b1[lds_b_off]) = next_vb0;
            *(__local int4_vec*)(&lds_b1[lds_b_off + 16]) = next_vb1;

            #pragma unroll
            for (int kf = 0; kf < 64; kf += 8) {
                int2_vec a_frag[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint r = warp_m + i * 16 + a_sub_row;
                    a_frag[i] = *(__local const int2_vec*)(&lds_a0[r * LDS_A_STRIDE + kf]);
                }

                int2_vec b_frag[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint c = warp_n + j * 16 + b_sub_col;
                    b_frag[j] = *(__local const int2_vec*)(&lds_b0[c * LDS_B_STRIDE + kf]);
                }

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __asm__ volatile (
                            "v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]"
                            : "+v"(acc[i][j])
                            : "v"(a_frag[i]), "v"(b_frag[j])
                        );
                    }
                }
            }

            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

            next_va0 = *a_ptr0; a_ptr0 += a_step;
            next_va1 = *a_ptr1; a_ptr1 += a_step;
            next_vb0 = *b_ptr0; b_ptr0 += b_step;
            next_vb1 = *b_ptr1; b_ptr1 += b_step;

            *(__local int4_vec*)(&lds_a0[lds_a_off]) = cur_va0;
            *(__local int4_vec*)(&lds_a0[lds_a_off + 16]) = cur_va1;
            *(__local int4_vec*)(&lds_b0[lds_b_off]) = cur_vb0;
            *(__local int4_vec*)(&lds_b0[lds_b_off + 16]) = cur_vb1;

            #pragma unroll
            for (int kf = 0; kf < 64; kf += 8) {
                int2_vec a_frag[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint r = warp_m + i * 16 + a_sub_row;
                    a_frag[i] = *(__local const int2_vec*)(&lds_a1[r * LDS_A_STRIDE + kf]);
                }

                int2_vec b_frag[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint c = warp_n + j * 16 + b_sub_col;
                    b_frag[j] = *(__local const int2_vec*)(&lds_b1[c * LDS_B_STRIDE + kf]);
                }

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __asm__ volatile (
                            "v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]"
                            : "+v"(acc[i][j])
                            : "v"(a_frag[i]), "v"(b_frag[j])
                        );
                    }
                }
            }

            __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
        }

        /* Drain Buffer 0 (second-to-last tile) */
        *(__local int4_vec*)(&lds_a1[lds_a_off]) = next_va0;
        *(__local int4_vec*)(&lds_a1[lds_a_off + 16]) = next_va1;
        *(__local int4_vec*)(&lds_b1[lds_b_off]) = next_vb0;
        *(__local int4_vec*)(&lds_b1[lds_b_off + 16]) = next_vb1;

        #pragma unroll
        for (int kf = 0; kf < 64; kf += 8) {
            int2_vec a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const int2_vec*)(&lds_a0[r * LDS_A_STRIDE + kf]);
            }

            int2_vec b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                b_frag[j] = *(__local const int2_vec*)(&lds_b0[c * LDS_B_STRIDE + kf]);
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __asm__ volatile (
                        "v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
                    );
                }
            }
        }

        __asm__ volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");

        /* Drain Buffer 1 (last tile) */
        #pragma unroll
        for (int kf = 0; kf < 64; kf += 8) {
            int2_vec a_frag[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint r = warp_m + i * 16 + a_sub_row;
                a_frag[i] = *(__local const int2_vec*)(&lds_a1[r * LDS_A_STRIDE + kf]);
            }

            int2_vec b_frag[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint c = warp_n + j * 16 + b_sub_col;
                b_frag[j] = *(__local const int2_vec*)(&lds_b1[c * LDS_B_STRIDE + kf]);
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __asm__ volatile (
                        "v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]"
                        : "+v"(acc[i][j])
                        : "v"(a_frag[i]), "v"(b_frag[j])
                    );
                }
            }
        }

        // Epilogue
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint row_base = block_row + warp_m + i * 16 + ((lane < 16) ? 0 : 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint out_col = block_col + warp_n + j * 16 + (lane & 15);
                __global int* c_ptr = c + (ulong)row_base * (ulong)n + (ulong)out_col;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    c_ptr[(ulong)e * (ulong)n] = acc[i][j][e];
                }
            }
        }
    }
}

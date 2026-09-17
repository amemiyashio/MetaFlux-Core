// Native AMDGPU compute kernels for MetaFlux Core (amdgcn-amd-amdhsa--gfx1103)
// Bypasses Mesa/Vulkan entirely via /dev/kfd and HSA ABI

typedef float float8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef short short8 __attribute__((ext_vector_type(8)));

#define BM 128
#define BN 256
#define BK 64

#define LDS_A_STRIDE 72
#define LDS_B_STRIDE 264

// 1. Hardware Wave32 WMMA GEMM: C (float) = A (half) * B (half)
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512)))
void gemm_wmma(
    __global float *c,
    __global const short *a,
    __global const short *b,
    uint m, uint n, uint k) {

    __local short lds_a[BM * LDS_A_STRIDE];
    __local short lds_b[BK * LDS_B_STRIDE];

    const uint tid = __builtin_amdgcn_workitem_id_x();

    // 2D Swizzled Workgroup ID (4x4 tile) for optimal L2 cache locality
    const uint raw_wg_x = __builtin_amdgcn_workgroup_id_x();
    const uint raw_wg_y = __builtin_amdgcn_workgroup_id_y();
    const uint num_wg_x = n / BN;
    const uint num_wg_y = m / BM;

    const uint linear_wg = raw_wg_y * num_wg_x + raw_wg_x;
    const uint TILE_X = 4;
    const uint stripe_size = TILE_X * num_wg_y;
    const uint stripe_idx = linear_wg / stripe_size;
    const uint in_stripe = linear_wg % stripe_size;
    const uint swizzled_y = in_stripe / TILE_X;
    const uint swizzled_x = stripe_idx * TILE_X + (in_stripe % TILE_X);

    const uint block_row = swizzled_y * BM;
    const uint block_col = swizzled_x * BN;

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

    const uint ktiles = k / BK;

    // Preload tile 0 into VGPRs then write to LDS
    // A tile: 128x64 = 8192 elements. 512 threads -> 2 passes of short8
    short8 cur_va[2];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint load_idx = tid + pass * 512;
        const uint load_row = load_idx >> 3;
        const uint load_col = (load_idx & 7) << 3;
        const uint global_a_idx = (block_row + load_row) * k + load_col;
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

    // Write accumulators to global C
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
                    c[out_row * n + out_col] = acc[i][j][e];
                }
            }
        }
    }
}

// 2. Elementwise Add I32
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_i32(
    __global uint *c,
    __global const uint *a,
    __global const uint *b,
    uint n) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (gid < n) {
        c[gid] = a[gid] + b[gid];
    }
}

// 3. Elementwise Add FP32
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_f32(
    __global float *c,
    __global const float *a,
    __global const float *b,
    uint n) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (gid < n) {
        c[gid] = a[gid] + b[gid];
    }
}

// 3. Elementwise Mul FP32
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_mul_f32(
    __global float *c,
    __global const float *a,
    __global const float *b,
    uint n) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (gid < n) {
        c[gid] = a[gid] * b[gid];
    }
}

// 4. Fill U32
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fill_u32(
    __global uint *out,
    uint val,
    uint n) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (gid < n) {
        out[gid] = val;
    }
}

// 5. Elementwise Add FP16
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_add_f16(
    __global short *c,
    __global const short *a,
    __global const short *b,
    uint n) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (gid < n) {
        _Float16 fa = *(__global const _Float16*)(a + gid);
        _Float16 fb = *(__global const _Float16*)(b + gid);
        *(__global _Float16*)(c + gid) = fa + fb;
    }
}

// 6. Elementwise Mul FP16
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void elementwise_mul_f16(
    __global short *c,
    __global const short *a,
    __global const short *b,
    uint n) {
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    if (gid < n) {
        _Float16 fa = *(__global const _Float16*)(a + gid);
        _Float16 fb = *(__global const _Float16*)(b + gid);
        *(__global _Float16*)(c + gid) = fa * fb;
    }
}

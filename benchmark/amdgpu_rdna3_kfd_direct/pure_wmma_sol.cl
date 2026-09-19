/* Pure ALU Micro-benchmark to measure the speed-of-light rate of v_wmma_i32_16x16x16_iu8
 * Zero DRAM, Zero LDS, 100% In-Register Back-to-Back Independent WMMA Execution
 */

typedef int int8_vec __attribute__((ext_vector_type(8)));
typedef int int4_vec __attribute__((ext_vector_type(4)));

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_speed_of_light(__global int* out, uint iters) {
    int4_vec a0 = (int4_vec)(1, 2, 3, 4);
    int4_vec a1 = (int4_vec)(5, 6, 7, 8);
    int4_vec b0 = (int4_vec)(9, 10, 11, 12);
    int4_vec b1 = (int4_vec)(13, 14, 15, 16);

    int8_vec c0 = (int8_vec)(0);
    int8_vec c1 = (int8_vec)(0);
    int8_vec c2 = (int8_vec)(0);
    int8_vec c3 = (int8_vec)(0);

    for (uint i = 0; i < iters; ++i) {
        #pragma unroll 16
        for (int k = 0; k < 16; ++k) {
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, c1, false);
            c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, c2, false);
            c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c3, false);
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

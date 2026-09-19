/* Comprehensive AMD RDNA3 (gfx1103) Matrix Core Silicon Speed of Light Microkernels
 * Measures raw in-register ALU ceiling for all hardware WMMA precision formats:
 * 1. FP16 WMMA with FP32 Accumulator (v_wmma_f32_16x16x16_f16)
 * 2. FP16 WMMA with FP16 Accumulator (v_wmma_f16_16x16x16_f16)
 * 3. BF16 WMMA with FP32 Accumulator (v_wmma_f32_16x16x16_bf16)
 * 4. BF16 WMMA with BF16 Accumulator (v_wmma_bf16_16x16x16_bf16)
 * 5. INT8 WMMA with INT32 Accumulator (v_wmma_i32_16x16x16_iu8)
 * 6. INT4 WMMA with INT32 Accumulator (v_wmma_i32_16x16x16_iu4)
 */

typedef float float8_vec __attribute__((ext_vector_type(8)));
typedef short short16_vec __attribute__((ext_vector_type(16)));
typedef short short8_vec __attribute__((ext_vector_type(8)));
typedef int int8_vec __attribute__((ext_vector_type(8)));
typedef int int4_vec __attribute__((ext_vector_type(4)));
typedef int int2_vec __attribute__((ext_vector_type(2)));

// 1. FP16 -> FP32 WMMA
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_f32_f16_sol(__global float* out, uint iters) {
    short16_vec a0 = (short16_vec)(0x3c00);
    short16_vec a1 = (short16_vec)(0x4000);
    short16_vec b0 = (short16_vec)(0x3c00);
    short16_vec b1 = (short16_vec)(0x4000);

    float8_vec c0 = (float8_vec)(0.0f);
    float8_vec c1 = (float8_vec)(0.0f);
    float8_vec c2 = (float8_vec)(0.0f);
    float8_vec c3 = (float8_vec)(0.0f);

    for (uint i = 0; i < iters; ++i) {
        #pragma unroll 16
        for (int k = 0; k < 16; ++k) {
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c0) : "v"(a0), "v"(b0));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c1) : "v"(a1), "v"(b0));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c2) : "v"(a0), "v"(b1));
            __asm__ volatile ("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c3) : "v"(a1), "v"(b1));
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

// 2. FP16 -> FP16 WMMA
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_f16_f16_sol(__global short* out, uint iters) {
    short16_vec a0 = (short16_vec)(0x3c00);
    short16_vec a1 = (short16_vec)(0x4000);
    short16_vec b0 = (short16_vec)(0x3c00);
    short16_vec b1 = (short16_vec)(0x4000);

    short16_vec c0 = (short16_vec)(0);
    short16_vec c1 = (short16_vec)(0);
    short16_vec c2 = (short16_vec)(0);
    short16_vec c3 = (short16_vec)(0);

    for (uint i = 0; i < iters; ++i) {
        #pragma unroll 16
        for (int k = 0; k < 16; ++k) {
            __asm__ volatile ("v_wmma_f16_16x16x16_f16 %0, %1, %2, %0" : "+v"(c0) : "v"(a0), "v"(b0));
            __asm__ volatile ("v_wmma_f16_16x16x16_f16 %0, %1, %2, %0" : "+v"(c1) : "v"(a1), "v"(b0));
            __asm__ volatile ("v_wmma_f16_16x16x16_f16 %0, %1, %2, %0" : "+v"(c2) : "v"(a0), "v"(b1));
            __asm__ volatile ("v_wmma_f16_16x16x16_f16 %0, %1, %2, %0" : "+v"(c3) : "v"(a1), "v"(b1));
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

// 3. BF16 -> FP32 WMMA
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_f32_bf16_sol(__global float* out, uint iters) {
    short16_vec a0 = (short16_vec)(0x3f80);
    short16_vec a1 = (short16_vec)(0x4000);
    short16_vec b0 = (short16_vec)(0x3f80);
    short16_vec b1 = (short16_vec)(0x4000);

    float8_vec c0 = (float8_vec)(0.0f);
    float8_vec c1 = (float8_vec)(0.0f);
    float8_vec c2 = (float8_vec)(0.0f);
    float8_vec c3 = (float8_vec)(0.0f);

    for (uint i = 0; i < iters; ++i) {
        #pragma unroll 16
        for (int k = 0; k < 16; ++k) {
            __asm__ volatile ("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c0) : "v"(a0), "v"(b0));
            __asm__ volatile ("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c1) : "v"(a1), "v"(b0));
            __asm__ volatile ("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c2) : "v"(a0), "v"(b1));
            __asm__ volatile ("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c3) : "v"(a1), "v"(b1));
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

// 4. BF16 -> BF16 WMMA
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_bf16_bf16_sol(__global short* out, uint iters) {
    short16_vec a0 = (short16_vec)(0x3f80);
    short16_vec a1 = (short16_vec)(0x4000);
    short16_vec b0 = (short16_vec)(0x3f80);
    short16_vec b1 = (short16_vec)(0x4000);

    short16_vec c0 = (short16_vec)(0);
    short16_vec c1 = (short16_vec)(0);
    short16_vec c2 = (short16_vec)(0);
    short16_vec c3 = (short16_vec)(0);

    for (uint i = 0; i < iters; ++i) {
        #pragma unroll 16
        for (int k = 0; k < 16; ++k) {
            __asm__ volatile ("v_wmma_bf16_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c0) : "v"(a0), "v"(b0));
            __asm__ volatile ("v_wmma_bf16_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c1) : "v"(a1), "v"(b0));
            __asm__ volatile ("v_wmma_bf16_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c2) : "v"(a0), "v"(b1));
            __asm__ volatile ("v_wmma_bf16_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c3) : "v"(a1), "v"(b1));
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

// 5. INT8 -> INT32 WMMA
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_i32_iu8_sol(__global int* out, uint iters) {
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
            __asm__ volatile ("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c0) : "v"(a0), "v"(b0));
            __asm__ volatile ("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c1) : "v"(a1), "v"(b0));
            __asm__ volatile ("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c2) : "v"(a0), "v"(b1));
            __asm__ volatile ("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c3) : "v"(a1), "v"(b1));
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

// 6. INT4 -> INT32 WMMA
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 4)))
void pure_wmma_i32_iu4_sol(__global int* out, uint iters) {
    int2_vec a0 = (int2_vec)(0x12345678, 0x09abcdef);
    int2_vec a1 = (int2_vec)(0x11223344, 0x55667788);
    int2_vec b0 = (int2_vec)(0x01020304, 0x05060708);
    int2_vec b1 = (int2_vec)(0x0a0b0c0d, 0x0e0f1011);

    int8_vec c0 = (int8_vec)(0);
    int8_vec c1 = (int8_vec)(0);
    int8_vec c2 = (int8_vec)(0);
    int8_vec c3 = (int8_vec)(0);

    for (uint i = 0; i < iters; ++i) {
        #pragma unroll 16
        for (int k = 0; k < 16; ++k) {
            __asm__ volatile ("v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c0) : "v"(a0), "v"(b0));
            __asm__ volatile ("v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c1) : "v"(a1), "v"(b0));
            __asm__ volatile ("v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c2) : "v"(a0), "v"(b1));
            __asm__ volatile ("v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(c3) : "v"(a1), "v"(b1));
        }
    }

    uint tid = __builtin_amdgcn_workitem_id_x();
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

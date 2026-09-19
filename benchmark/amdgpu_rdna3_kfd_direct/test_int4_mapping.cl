typedef int int8_vec __attribute__((ext_vector_type(8)));
typedef int int2_vec __attribute__((ext_vector_type(2)));

__kernel __attribute__((amdgpu_flat_work_group_size(32, 32)))
void test_int4_kernel(__global int *out_c, __global const int *in_a, __global const int *in_b) {
    uint lane = __builtin_amdgcn_workitem_id_x();
    int2_vec a = *(__global const int2_vec*)(in_a + lane * 2);
    int2_vec b = *(__global const int2_vec*)(in_b + lane * 2);
    int8_vec c = (int8_vec)(0);

    __asm__ volatile (
        "v_wmma_i32_16x16x16_iu4 %0, %1, %2, %0 neg_lo:[1,1,0]"
        : "+v"(c)
        : "v"(a), "v"(b)
    );

    *(__global int8_vec*)(out_c + lane * 8) = c;
}

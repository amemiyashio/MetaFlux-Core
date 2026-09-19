/* Microbenchmark for 6-WGP Hardware Cluster Barrier on RDNA3 (gfx1103) */

inline void cluster_barrier(
    __global volatile uint* sync_buf,
    uint wg_id,
    uint tid,
    __local uint* lds_sense,
    uint* local_sense) {

    __asm__ volatile("s_barrier" ::: "memory");

    if (tid == 0) {
        uint sense = *local_sense;
        // Atomically increment arrival count
        uint prev = __atomic_fetch_add((__global uint*)&sync_buf[0], 1, __ATOMIC_SEQ_CST);
        if (prev == 5) {
            // 6th workgroup resets counter and flips sense flag
            sync_buf[0] = 0;
            // Memory fence to ensure counter reset is visible before sense
            __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            sync_buf[1] = sense;
        } else {
            // Spin until the 6th workgroup updates sync_buf[1]
            while (sync_buf[1] != sense) {
                // tight spin on L2 cache line
            }
        }
        *local_sense = sense ^ 1;
        *lds_sense = sense;
    }

    __asm__ volatile("s_barrier" ::: "memory");
}

__kernel __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2)))
void test_barrier_kernel(
    __global volatile uint* sync_buf,
    __global uint* out_result,
    uint iterations) {

    __local uint lds_sense;
    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint wg_id = __builtin_amdgcn_workgroup_id_x();

    uint local_sense = 1;

    for (uint i = 0; i < iterations; ++i) {
        cluster_barrier(sync_buf, wg_id, tid, &lds_sense, &local_sense);
    }

    if (tid == 0) {
        out_result[wg_id] = iterations;
    }
}

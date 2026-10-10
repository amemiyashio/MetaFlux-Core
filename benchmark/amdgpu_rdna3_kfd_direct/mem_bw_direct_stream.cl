/* Memory Hierarchy Streaming & Bandwidth Benchmark for AMD RDNA3 (gfx1103)
 * Measures pure physical memory throughput across all cache/DRAM tiers:
 * - L2 Cache Resident (< 2 MB) -> Measures L2 Crossbar Punch-Through Throughput (GB/s)
 *   NOTE: on gfx1103 APUs the GPU L2 does not cache fine-grained (coherent) system
 *   memory; only the coarse-grained VRAM carveout is L2-cacheable. L2-resident
 *   sections therefore MUST use gpu-local buffers or they silently measure DRAM
 *   (measured: ~390 GB/s carveout-resident vs ~90 GB/s GTT at the same size).
 * - DDR5 Physical DRAM (> 16 MB) -> Measures Dual-Channel DDR5 Physical Peak (GB/s)
 *   Placement does not change DRAM streaming; verified equivalent on both pools.
 *
 * Validated winners (challenge variants dropped as equivalent or worse):
 * - Disjoint grid-stride with 4x/8x unrolled 128-bit accesses is optimal.
 *   Per-WG contiguous chunking loses ~10 GB/s (fewer concurrent DRAM bursts).
 * - SLC/GLC cache-policy hints do not move DRAM streaming bandwidth.
 * - Dual-queue concurrent read+write equals a copy kernel (DDR5 turnaround
 *   is a controller property, not a scheduling artifact).
 * - L2-resident reads scale with more workgroups: 48 WGs beat 24 by ~5%.
 *
 * Platform ceiling reference (verified via dmidecode): this system runs
 * dual-channel LPDDR5-7500 = 120 GB/s theoretical. The measured read peak
 * (100.9 GB/s) is 84.1% of theoretical - squarely in the industry-typical
 * ~85% LPDDR5 achievable-efficiency class (refresh + command overhead +
 * read/write turnaround), independently cross-validated by community
 * measurements of ~81.5% on DDR5-5600 variants of the same silicon. The
 * fclk (fabric) already sits at its maximum 1875 MHz state (64 B/cycle
 * = 120 GB/s, matched to DRAM), so no clock state is left on the table.
 *
 * Round-2 direct-bandwidth confrontation (all challengers dropped; the
 * mixed-stream DRAM ceiling is controller-intrinsic at every granularity):
 * - Register-level read/write phase separation (burst-phase copy B=4/8/16 and
 *   triad B=8, loads batched into registers before stores) is equivalent to
 *   the interleaved baseline across three interleaved 50-sample rounds:
 *   waves de-phase under load, so per-thread batching never lengthens the
 *   controller-visible direction trains.
 * - Contiguous per-thread access wider than 16B is pathological on this
 *   compiler path (32B/thread = -76%; 64B/128B variants fault deterministically).
 * - A global-barrier MB-scale phase-separated tile copy (DRAM -> carveout
 *   staging -> DRAM, sense-reversing ISA-atomic barrier) faults at a
 *   synthetic address (0x7fff00000000) independent of argument layout;
 *   root cause is a codegen/protocol interaction left as future work.
 * - Workgroup geometry fully swept: block 256 with 24 WGs (2 per CU) stays
 *   optimal for every DRAM op; true 512-thread workgroups (compiled with a
 *   matching flat_work_group_size) and 48/96-WG configurations measure
 *   equal or worse on read, write, and copy.
 * - Asymmetric pool placement (read-side or write-side carveout, hoping the
 *   L2 write-back would decouple the store stream) is equivalent to GTT
 *   placement over three interleaved 50-sample rounds: with a 128 MiB
 *   destination the 2 MiB L2 is a thin pipeline stage, not a reservoir.
 * - AQL hardware timestamps are not populated by this dispatch path, so
 *   wall-clock min-latency remains the measurement reference.
 *
 * Microarchitecture Design:
 * - 128-bit Vector Transactions (uint4_vec / float4_vec = 16 bytes per thread)
 * - True Disjoint Grid-Stride (lane 0..255 load 256 contiguous 128-bit vectors = 4 KiB bursts)
 * - Zero thread collision, zero bank conflicts, zero remainder race conditions
 * - Hardware waitcnt and register allocation fully managed by LLVM for gfx1103
 * - Strictly 0 private scratch spills
 */

typedef uint uint4_vec __attribute__((ext_vector_type(4)));
typedef float float4_vec __attribute__((ext_vector_type(4)));

// 1. 128-bit Vector Read (4x unrolled grid-stride)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_read_b128(
    __global const uint4_vec* src,
    __global uint* dummy_sink,
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    uint4_vec acc0 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc1 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc2 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc3 = (uint4_vec)(0, 0, 0, 0);

    ulong idx = gid;
    const ulong unroll_step = stride * 4UL;

    while (idx + stride * 3UL < num_vecs) {
        acc0 ^= src[idx];
        acc1 ^= src[idx + stride];
        acc2 ^= src[idx + stride * 2UL];
        acc3 ^= src[idx + stride * 3UL];
        idx += unroll_step;
    }

    while (idx < num_vecs) {
        acc0 ^= src[idx];
        idx += stride;
    }

    uint4_vec final_acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    uint scalar_sum = final_acc.x ^ final_acc.y ^ final_acc.z ^ final_acc.w;

    if (scalar_sum == 0xDEADBEEFU) {
        dummy_sink[__builtin_amdgcn_workgroup_id_x()] = scalar_sum;
    }
}

// 2. 128-bit Vector Write (4x unrolled grid-stride)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_write_b128(
    __global uint4_vec* dst,
    uint val,
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    const uint4_vec vval = (uint4_vec)(val, val + 1, val + 2, val + 3);

    ulong idx = gid;
    const ulong unroll_step = stride * 4UL;

    while (idx + stride * 3UL < num_vecs) {
        dst[idx] = vval;
        dst[idx + stride] = vval;
        dst[idx + stride * 2UL] = vval;
        dst[idx + stride * 3UL] = vval;
        idx += unroll_step;
    }

    while (idx < num_vecs) {
        dst[idx] = vval;
        idx += stride;
    }
}

// 3. 128-bit Vector Copy (4x unrolled grid-stride: Read + Write)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_copy_b128(
    __global uint4_vec* dst,
    __global const uint4_vec* src,
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    ulong idx = gid;
    const ulong unroll_step = stride * 4UL;

    while (idx + stride * 3UL < num_vecs) {
        uint4_vec v0 = src[idx];
        uint4_vec v1 = src[idx + stride];
        uint4_vec v2 = src[idx + stride * 2UL];
        uint4_vec v3 = src[idx + stride * 3UL];

        dst[idx] = v0;
        dst[idx + stride] = v1;
        dst[idx + stride * 2UL] = v2;
        dst[idx + stride * 3UL] = v3;
        idx += unroll_step;
    }

    while (idx < num_vecs) {
        dst[idx] = src[idx];
        idx += stride;
    }
}

// 4. 128-bit Vector Triad (4x unrolled grid-stride: 2 Reads + 1 Write)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_triad_b128(
    __global float4_vec* c,
    __global const float4_vec* a,
    __global const float4_vec* b,
    float alpha,
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    const float4_vec valpha = (float4_vec)(alpha, alpha, alpha, alpha);

    ulong idx = gid;
    const ulong unroll_step = stride * 4UL;

    while (idx + stride * 3UL < num_vecs) {
        float4_vec a0 = a[idx];
        float4_vec b0 = b[idx];
        float4_vec a1 = a[idx + stride];
        float4_vec b1 = b[idx + stride];
        float4_vec a2 = a[idx + stride * 2UL];
        float4_vec b2 = b[idx + stride * 2UL];
        float4_vec a3 = a[idx + stride * 3UL];
        float4_vec b3 = b[idx + stride * 3UL];

        c[idx] = a0 + valpha * b0;
        c[idx + stride] = a1 + valpha * b1;
        c[idx + stride * 2UL] = a2 + valpha * b2;
        c[idx + stride * 3UL] = a3 + valpha * b3;
        idx += unroll_step;
    }

    while (idx < num_vecs) {
        c[idx] = a[idx] + valpha * b[idx];
        idx += stride;
    }
}

// 5. 128-bit Vector Read (8x unrolled grid-stride)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_read_deep8_b128(
    __global const uint4_vec* src,
    __global uint* dummy_sink,
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    uint4_vec acc0 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc1 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc2 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc3 = (uint4_vec)(0, 0, 0, 0);

    ulong idx = gid;
    const ulong unroll_step = stride * 8UL;

    while (idx + stride * 7UL < num_vecs) {
        acc0 ^= src[idx];
        acc1 ^= src[idx + stride];
        acc2 ^= src[idx + stride * 2UL];
        acc3 ^= src[idx + stride * 3UL];
        acc0 ^= src[idx + stride * 4UL];
        acc1 ^= src[idx + stride * 5UL];
        acc2 ^= src[idx + stride * 6UL];
        acc3 ^= src[idx + stride * 7UL];
        idx += unroll_step;
    }

    while (idx < num_vecs) {
        acc0 ^= src[idx];
        idx += stride;
    }

    uint4_vec final_acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    uint scalar_sum = final_acc.x ^ final_acc.y ^ final_acc.z ^ final_acc.w;

    if (scalar_sum == 0xDEADBEEFU) {
        dummy_sink[__builtin_amdgcn_workgroup_id_x()] = scalar_sum;
    }
}

// 6. 128-bit Vector Copy (8x unrolled grid-stride)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_copy_deep8_b128(
    __global uint4_vec* dst,
    __global const uint4_vec* src,
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    ulong idx = gid;
    const ulong unroll_step = stride * 8UL;

    while (idx + stride * 7UL < num_vecs) {
        uint4_vec v0 = src[idx];
        uint4_vec v1 = src[idx + stride];
        uint4_vec v2 = src[idx + stride * 2UL];
        uint4_vec v3 = src[idx + stride * 3UL];
        uint4_vec v4 = src[idx + stride * 4UL];
        uint4_vec v5 = src[idx + stride * 5UL];
        uint4_vec v6 = src[idx + stride * 6UL];
        uint4_vec v7 = src[idx + stride * 7UL];

        dst[idx] = v0;
        dst[idx + stride] = v1;
        dst[idx + stride * 2UL] = v2;
        dst[idx + stride * 3UL] = v3;
        dst[idx + stride * 4UL] = v4;
        dst[idx + stride * 5UL] = v5;
        dst[idx + stride * 6UL] = v6;
        dst[idx + stride * 7UL] = v7;
        idx += unroll_step;
    }

    while (idx < num_vecs) {
        dst[idx] = src[idx];
        idx += stride;
    }
}

// 7. L2 Cache Crossbar Punch-Through (Repeated Read inside L2 resident working set)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_l2_read_punchthrough(
    __global const uint4_vec* src,
    __global uint* dummy_sink,
    ulong num_vecs,
    uint num_wgs,
    uint repeat_count) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    uint4_vec acc0 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc1 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc2 = (uint4_vec)(0, 0, 0, 0);
    uint4_vec acc3 = (uint4_vec)(0, 0, 0, 0);

    const ulong unroll_step = stride * 4UL;

    for (uint rep = 0; rep < repeat_count; ++rep) {
        ulong idx = gid;
        while (idx + stride * 3UL < num_vecs) {
            acc0 ^= src[idx];
            acc1 ^= src[idx + stride];
            acc2 ^= src[idx + stride * 2UL];
            acc3 ^= src[idx + stride * 3UL];
            idx += unroll_step;
        }
        while (idx < num_vecs) {
            acc0 ^= src[idx];
            idx += stride;
        }
    }

    uint4_vec final_acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    uint scalar_sum = final_acc.x ^ final_acc.y ^ final_acc.z ^ final_acc.w;

    if (scalar_sum == 0xDEADBEEFU) {
        dummy_sink[__builtin_amdgcn_workgroup_id_x()] = scalar_sum;
    }
}

// 8. L2 Cache Crossbar Punch-Through (Repeated Triad / FMA inside L2)
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_l2_triad_punchthrough(
    __global float4_vec* c,
    __global const float4_vec* a,
    __global const float4_vec* b,
    float alpha,
    ulong num_vecs,
    uint num_wgs,
    uint repeat_count) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong gid = (ulong)__builtin_amdgcn_workgroup_id_x() * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    const float4_vec valpha = (float4_vec)(alpha, alpha, alpha, alpha);
    const ulong unroll_step = stride * 4UL;

    for (uint rep = 0; rep < repeat_count; ++rep) {
        ulong idx = gid;
        while (idx + stride * 3UL < num_vecs) {
            float4_vec a0 = a[idx];
            float4_vec b0 = b[idx];
            float4_vec a1 = a[idx + stride];
            float4_vec b1 = b[idx + stride];
            float4_vec a2 = a[idx + stride * 2UL];
            float4_vec b2 = b[idx + stride * 2UL];
            float4_vec a3 = a[idx + stride * 3UL];
            float4_vec b3 = b[idx + stride * 3UL];

            c[idx] = a0 + valpha * b0;
            c[idx + stride] = a1 + valpha * b1;
            c[idx + stride * 2UL] = a2 + valpha * b2;
            c[idx + stride * 3UL] = a3 + valpha * b3;
            idx += unroll_step;
        }
        while (idx < num_vecs) {
            c[idx] = a[idx] + valpha * b[idx];
            idx += stride;
        }
    }
}

// Every lane and tail contributes two position-sensitive 64-bit fingerprints.
// Plain XOR misses paired bit flips and reordered elements.
static ulong read_mix(ulong value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9UL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebUL;
    return value ^ (value >> 31);
}
__kernel __attribute__((amdgpu_flat_work_group_size(256, 256)))
void mem_stream_read_verify(
    __global const uint4_vec* src,
    __global ulong* sink,        // [2 * num_wgs], summed by the host
    ulong num_vecs,
    uint num_wgs) {

    const ulong tid = __builtin_amdgcn_workitem_id_x();
    const ulong wg = __builtin_amdgcn_workgroup_id_x();
    const ulong gid = wg * 256UL + tid;
    const ulong stride = (ulong)num_wgs * 256UL;

    ulong sum = 0, indexed = 0;
    for (ulong idx = gid; idx < num_vecs; idx += stride) {
        uint4_vec value = src[idx];
        for (uint component = 0; component < 4; ++component) {
            ulong word = value[component];
            sum += word;
            indexed += read_mix(word ^ read_mix(idx * 4UL + component));
        }
    }
    __local ulong partial[512];
    partial[tid] = sum;
    partial[256UL + tid] = indexed;
    __builtin_amdgcn_s_barrier();
    for (uint step = 128; step; step >>= 1) {
        if (tid < step) {
            partial[tid] += partial[tid + step];
            partial[256UL + tid] += partial[256UL + tid + step];
        }
        __builtin_amdgcn_s_barrier();
    }
    if (tid == 0) {
        sink[wg * 2UL] = partial[0];
        sink[wg * 2UL + 1UL] = partial[256];
    }
}

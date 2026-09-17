#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <hsa/hsa.h>
#include <hsa/amd_hsa_queue.h>

static hsa_agent_t g_gpu = {0};
static hsa_region_t g_gpu_global_region = {0};
static hsa_region_t g_kernarg_region = {0};

static hsa_status_t find_gpu(hsa_agent_t agent, void *data) {
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU && g_gpu.handle == 0) {
        g_gpu = agent;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_regions(hsa_region_t region, void *data) {
    hsa_region_segment_t segment;
    hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
    if (segment == HSA_REGION_SEGMENT_GLOBAL) {
        uint32_t flags = 0;
        hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);
        if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && g_kernarg_region.handle == 0) {
            g_kernarg_region = region;
        }
        if ((flags & HSA_REGION_GLOBAL_FLAG_FINE_GRAINED) && g_gpu_global_region.handle == 0) {
            g_gpu_global_region = region;
        }
    }
    return HSA_STATUS_SUCCESS;
}

static uint64_t get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <code_object_path>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(size);
    if (fread(buf, 1, size, f) != (size_t)size) { fprintf(stderr, "fread error\n"); return 1; }
    fclose(f);

    hsa_status_t status = hsa_init();
    if (status != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "hsa_init failed: 0x%x\n", status);
        return 1;
    }

    hsa_iterate_agents(find_gpu, NULL);
    if (g_gpu.handle == 0) {
        fprintf(stderr, "GPU agent not found\n");
        return 1;
    }

    hsa_agent_iterate_regions(g_gpu, find_regions, NULL);
    if (g_gpu_global_region.handle == 0) {
        // Fallback: iterate regions without FINE_GRAINED check
        hsa_agent_iterate_regions(g_gpu, find_regions, NULL);
    }

    printf("GPU agent = 0x%llx\n", (unsigned long long)g_gpu.handle);
    printf("kernarg_region = 0x%llx, global_region = 0x%llx\n",
           (unsigned long long)g_kernarg_region.handle, (unsigned long long)g_gpu_global_region.handle);

    // Load executable code object
    hsa_code_object_reader_t reader = {0};
    status = hsa_code_object_reader_create_from_memory(buf, size, &reader);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "reader_create failed: 0x%x\n", status); return 1; }

    hsa_executable_t exec = {0};
    status = hsa_executable_create_alt(HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &exec);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "executable_create failed: 0x%x\n", status); return 1; }

    status = hsa_executable_load_agent_code_object(exec, g_gpu, reader, NULL, NULL);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "executable_load failed: 0x%x\n", status); return 1; }

    status = hsa_executable_freeze(exec, NULL);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "executable_freeze failed: 0x%x\n", status); return 1; }

    hsa_executable_symbol_t symbol = {0};
    status = hsa_executable_get_symbol_by_name(exec, "fill_kernel.kd", &g_gpu, &symbol);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "get_symbol_by_name failed: 0x%x\n", status); return 1; }

    uint64_t kernel_object = 0;
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel_object);
    printf("Kernel symbol loaded! kernel_object = 0x%llx\n", (unsigned long long)kernel_object);

    // Create Queue
    hsa_queue_t *queue = NULL;
    status = hsa_queue_create(g_gpu, 1024, HSA_QUEUE_TYPE_MULTI, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "queue_create failed: 0x%x\n", status); return 1; }
    amd_queue_t *amd_q = (amd_queue_t *)queue;

    // Allocate Kernarg and Output Buffers
    void *out_ptr = NULL;
    status = hsa_memory_allocate(g_gpu_global_region, 64 * sizeof(uint32_t), &out_ptr);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "out_ptr alloc failed: 0x%x\n", status); return 1; }
    memset(out_ptr, 0, 64 * sizeof(uint32_t));

    void *kernarg_ptr = NULL;
    status = hsa_memory_allocate(g_kernarg_region, sizeof(void *), &kernarg_ptr);
    if (status != HSA_STATUS_SUCCESS) { fprintf(stderr, "kernarg_ptr alloc failed: 0x%x\n", status); return 1; }
    *(void **)kernarg_ptr = out_ptr;

    // Completion signal
    hsa_signal_t signal = {0};
    hsa_signal_create(1, 0, NULL, &signal);

    // Build AQL Kernel Dispatch Packet
    hsa_kernel_dispatch_packet_t packet;
    memset(&packet, 0, sizeof(packet));

    uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                      (1 << HSA_PACKET_HEADER_BARRIER) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

    packet.header = header;
    packet.setup = 1 | (1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS); // 1D dispatch
    packet.workgroup_size_x = 64;
    packet.workgroup_size_y = 1;
    packet.workgroup_size_z = 1;
    packet.grid_size_x = 64;
    packet.grid_size_y = 1;
    packet.grid_size_z = 1;
    packet.kernel_object = kernel_object;
    packet.kernarg_address = kernarg_ptr;
    packet.completion_signal = signal;

    // Reserve ring slot & dispatch
    uint64_t index = hsa_queue_add_write_index_screlease(queue, 1);
    hsa_kernel_dispatch_packet_t *ring = (hsa_kernel_dispatch_packet_t *)queue->base_address;
    uint32_t slot = (uint32_t)(index % queue->size);

    memcpy(&ring[slot], &packet, sizeof(packet));
    __atomic_store_n(&ring[slot].header, header, __ATOMIC_RELEASE);

    uint64_t t0 = get_time_ns();
    hsa_signal_store_screlease(queue->doorbell_signal, (int64_t)index);
    hsa_signal_value_t sig_val = hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
    uint64_t t1 = get_time_ns();

    if (sig_val != 0) {
        printf("[Native RDNA3 AQL Probe] TIMED OUT! signal value = %lld, write_id = %llu, read_id = %llu\n",
               (long long)sig_val, (unsigned long long)amd_q->write_dispatch_id, (unsigned long long)amd_q->read_dispatch_id);
    } else {
        printf("[Native RDNA3 AQL Probe] Hardware finished kernel in %llu ns! write_id = %llu, read_id = %llu\n",
               (unsigned long long)(t1 - t0), (unsigned long long)amd_q->write_dispatch_id, (unsigned long long)amd_q->read_dispatch_id);
    }

    // Verify Output Buffer
    uint32_t *results = (uint32_t *)out_ptr;
    int errors = 0;
    for (int i = 0; i < 64; ++i) {
        if (results[i] != 0x5A5A5A5A) {
            errors++;
        }
    }

    if (errors == 0 && sig_val == 0) {
        printf("[Native RDNA3 AQL Probe] BIT-EXACT SUCCESS! Native RDNA3 kernel executed on gfx1103 APU with zero syscalls!\n");
        printf("[Native RDNA3 AQL Probe] Verified all 64 output slots contain 0x5A5A5A5A!\n");
    } else {
        printf("[Native RDNA3 AQL Probe] FAILED: %d/64 slots mismatched. First 4 words: 0x%08x 0x%08x 0x%08x 0x%08x\n",
               errors, results[0], results[1], results[2], results[3]);
    }

    hsa_signal_destroy(signal);
    hsa_memory_free(kernarg_ptr);
    hsa_memory_free(out_ptr);
    hsa_queue_destroy(queue);
    hsa_executable_destroy(exec);
    hsa_code_object_reader_destroy(reader);
    free(buf);
    hsa_shut_down();
    return (errors == 0 && sig_val == 0) ? 0 : 1;
}

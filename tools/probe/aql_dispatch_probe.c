#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <hsa/hsa.h>
#include <hsa/amd_hsa_queue.h>

static hsa_status_t find_gpu(hsa_agent_t agent, void *data) {
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU) {
        *(hsa_agent_t *)data = agent;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

static uint64_t get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

int main(void) {
    hsa_status_t status = hsa_init();
    if (status != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "hsa_init failed\n");
        return 1;
    }

    hsa_agent_t gpu = {0};
    hsa_iterate_agents(find_gpu, &gpu);
    if (gpu.handle == 0) {
        fprintf(stderr, "GPU not found\n");
        return 1;
    }

    hsa_queue_t *queue = NULL;
    status = hsa_queue_create(gpu, 1024, HSA_QUEUE_TYPE_MULTI, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue);
    if (status != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "hsa_queue_create failed: 0x%x\n", status);
        return 1;
    }

    amd_queue_t *amd_q = (amd_queue_t *)queue;
    printf("[AQL Probe] Queue created on gfx1103: ring base = %p, size = %u, doorbell = %p\n",
           queue->base_address, queue->size, (void *)queue->doorbell_signal.handle);

    // Create completion signal
    hsa_signal_t signal = {0};
    status = hsa_signal_create(1, 0, NULL, &signal);
    if (status != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "signal_create failed: 0x%x\n", status);
        return 1;
    }

    // Prepare 64-byte Barrier AND packet
    hsa_barrier_and_packet_t packet;
    memset(&packet, 0, sizeof(packet));

    // Barrier packet header:
    // Packet type = HSA_PACKET_TYPE_BARRIER_AND (3)
    // Barrier bit = 1 (bit 8)
    // Acquire scope = Agent (2 << 9)
    // Release scope = Agent (2 << 11)
    uint16_t header = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
                      (1 << HSA_PACKET_HEADER_BARRIER) |
                      (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

    packet.header = header;
    packet.completion_signal = signal;

    // Reserve packet slot in ring
    uint64_t index = hsa_queue_add_write_index_screlease(queue, 1);
    hsa_barrier_and_packet_t *ring = (hsa_barrier_and_packet_t *)queue->base_address;
    uint32_t slot = (uint32_t)(index % queue->size);

    // Write packet payload (except header)
    memcpy(&ring[slot], &packet, sizeof(packet));
    // Atomic release store of header to make packet valid for GPU CP
    __atomic_store_n(&ring[slot].header, header, __ATOMIC_RELEASE);

    uint64_t t0 = get_time_ns();
    // Ring MMIO Doorbell (zero syscall hot-path)
    hsa_signal_store_screlease(queue->doorbell_signal, (int64_t)index);

    // Wait for completion signal to drop to 0
    hsa_signal_value_t value = hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    uint64_t t1 = get_time_ns();

    printf("[AQL Probe] SUCCESS! Hardware completed barrier packet in %llu ns!\n", (unsigned long long)(t1 - t0));
    printf("[AQL Probe] Queue pointers: write_dispatch_id = %llu, read_dispatch_id = %llu\n",
           (unsigned long long)amd_q->write_dispatch_id, (unsigned long long)amd_q->read_dispatch_id);

    hsa_signal_destroy(signal);
    hsa_queue_destroy(queue);
    hsa_shut_down();
    return 0;
}

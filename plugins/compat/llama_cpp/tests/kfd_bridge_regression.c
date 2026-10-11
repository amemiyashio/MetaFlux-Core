/* Exercise registration ownership and packet publication without GPU timing. */
#include "../../cuda/abi/driver/src/kfd_driver_bridge.c"

static unsigned locks, unlocks;
static int published_before_reset;
static AqlKernelDispatchPacket packet;
static hsa_status_t lock_memory(void *host, size_t bytes, hsa_agent_t *agents,
                                int count, void **device) {
    (void)bytes; (void)agents; (void)count;
    ++locks;
    *device = (char *)host + 4096;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t unlock_memory(void *host) {
    (void)host;
    ++unlocks;
    return HSA_STATUS_SUCCESS;
}
static void store_signal(hsa_signal_t signal, hsa_signal_value_t value) {
    if (signal.handle == 7 && value == 1 &&
        (packet.header & 0xff) == AQL_PACKET_TYPE_KERNEL_DISPATCH)
        published_before_reset = 1;
}
static hsa_signal_value_t load_signal(hsa_signal_t signal) {
    (void)signal;
    return 0;
}

int main(void) {
    s_kfd_active = 1;
    s_fn.memory_lock = lock_memory;
    s_fn.memory_unlock = unlock_memory;
    void *host = NULL;
    uint64_t device = 0, view = 0;
    int failures = 0;
    if (mf_kfd_bridge_alloc(8192, &host, &device) != 0) return 1;
    if (mf_kfd_bridge_register_host_range((char *)host + 128, 1024, &view) != 0 ||
        view != device + 128 || locks != 1) {
        fprintf(stderr, "FAIL: an allocated view must reuse its existing device mapping\n");
        ++failures;
    }
    if (mf_kfd_bridge_register_host_range((char *)host + 128, 4096, &view) != 0 ||
        view != device + 128 || locks != 1 || unlocks != 0) {
        fprintf(stderr, "FAIL: growing a view within its allocation must not remap pages\n");
        ++failures;
    }
    if (mf_kfd_bridge_register_host_range((char *)host + 8000, 512, &view) != -1 ||
        mf_kfd_bridge_free((char *)host + 128, 1024) != -1 || unlocks != 0) {
        fprintf(stderr, "FAIL: out-of-range views and partial frees must be rejected\n");
        ++failures;
    }
    if (mf_kfd_bridge_free(host, 8192) != 0 || unlocks != 1 ||
        mf_kfd_bridge_free(host, 8192) != -1) {
        fprintf(stderr, "FAIL: an allocation must unlock once when freed\n");
        ++failures;
    }

    AmdQueueHw queue = {0};
    hsa_queue_t hsa_queue = {0};
    hsa_queue.doorbell_signal.handle = 8;
    s_queue_hw = &queue;
    s_hsa_queue = &hsa_queue;
    s_ring_packet_count = 1;
    s_ring_packets = &packet;
    s_signal_pool_count = 1;
    s_signal_pool[0].handle = 7;
    s_signal_cursor = 0;
    s_fn.signal_store_screlease = store_signal;
    s_fn.signal_load_scacquire = load_signal;
    if (!mf_kfd_bridge_launch_kernel(1, NULL, 0, 256, 1, 1, 256, 1, 1, 0, 1) ||
        published_before_reset) {
        fprintf(stderr, "FAIL: completion signal must be reset before packet publication\n");
        ++failures;
    }
    if (mf_kfd_bridge_alloc(4096, &host, &device) != 0) return 1;
    mf_kfd_bridge_shutdown();
    if (s_owned_count || s_registered_count || unlocks != 2) {
        fprintf(stderr, "FAIL: shutdown must release mappings and clear their cache\n");
        ++failures;
    }
    return failures ? 1 : 0;
}

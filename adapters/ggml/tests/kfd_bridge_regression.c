/* Exercise registration ownership and packet publication without GPU timing. */
#include "../../../platform/gpu/amd-kfd/bridge/src/bridge.c"
#include "../src/metaflux_tensor.h"

/* A host backing buffer and tensor extents supplied by the client API. */
struct ggml_backend_buffer { void * base; size_t size; bool host; };
void * ggml_backend_buffer_get_base(ggml_backend_buffer_t b) { return b->base; }
size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t b) { return b->size; }
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b->host; }
size_t ggml_nbytes(const struct ggml_tensor * t) { return (size_t)t->ne[0] * sizeof(float); }

static unsigned locks, unlocks, allocations, frees;
static int fail_allocation;
static hsa_status_t allocate_memory(hsa_region_t region, size_t size, void **ptr) {
    if (region.handle != 11 || fail_allocation) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    *ptr = aligned_alloc(4096, size);
    if (!*ptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    memset(*ptr, 0xa5, size);
    ++allocations;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t free_memory(void *ptr) {
    ++frees;
    free(ptr);
    return HSA_STATUS_SUCCESS;
}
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
    g_kfd.active = 1;
    g_kfd.session_id = 1;
    g_kfd.fn.memory_lock = lock_memory;
    g_kfd.fn.memory_unlock = unlock_memory;
    g_kfd.fn.memory_allocate = allocate_memory;
    g_kfd.fn.memory_free = free_memory;
    g_kfd.host_region.handle = 11;
    void *host = NULL;
    uint64_t device = 0, view = 0;
    int failures = 0;
    fail_allocation = 1;
    if (mf_kfd_bridge_alloc(8192, &host, &device) != -1 || g_kfd.owned_count != 0 || locks != 0) return 1;
    fail_allocation = 0;
    if (mf_kfd_bridge_alloc(8192, &host, &device) != 0 || device != (uintptr_t)host) return 1;
    for (size_t i = 0; i < 8192; ++i) if (((unsigned char *)host)[i] != 0) return 1;
    if (mf_kfd_bridge_register_host_range((char *)host + 128, 1024, &view) != 0 ||
        view != device + 128 || locks != 0) {
        fprintf(stderr, "FAIL: an allocated view must reuse its existing device mapping\n");
        ++failures;
    }
    if (mf_kfd_bridge_register_host_range((char *)host + 128, 4096, &view) != 0 ||
        view != device + 128 || locks != 0 || unlocks != 0) {
        fprintf(stderr, "FAIL: growing a view within its allocation must not remap pages\n");
        ++failures;
    }
    if (mf_kfd_bridge_lock_fresh((char *)host + 128, 1024, &view) != 0 ||
        view != device + 128 || locks != 0 || g_kfd.fresh_lock_count != 0) {
        fprintf(stderr, "FAIL: a temporary view must preserve its backing allocation mapping\n");
        ++failures;
    }
    mf_kfd_bridge_release_fresh();
    if (unlocks != 0 || mf_kfd_bridge_lock_fresh((char *)host + 8000, 512, &view) != -1) {
        fprintf(stderr, "FAIL: releasing temporary views must not unlock their owner\n");
        ++failures;
    }
    if (mf_kfd_bridge_register_host_range((char *)host + 8000, 512, &view) != -1 ||
        mf_kfd_bridge_free((char *)host + 128, 1024) != -1 || unlocks != 0) {
        fprintf(stderr, "FAIL: out-of-range views and partial frees must be rejected\n");
        ++failures;
    }
    if (mf_kfd_bridge_free(host, 8192) != 0 || unlocks != 0 ||
        mf_kfd_bridge_free(host, 8192) != -1) {
        fprintf(stderr, "FAIL: an allocation must be returned to the runtime once when freed\n");
        ++failures;
    }

    static unsigned char arena[8192] __attribute__((aligned(4096)));
    struct ggml_backend_buffer backing = {arena, sizeof(arena), true};
    struct ggml_tensor tensor = {.buffer = &backing, .data = arena + 128};
    tensor.ne[0] = 256;
    if (!mf_tensor_address(&tensor, &view) || view != (uintptr_t)arena + 4096 + 128 || locks != 1) ++failures;
    tensor.ne[0] = 1024;
    if (!mf_tensor_address(&tensor, &view) || locks != 1 || unlocks != 0) {
        fprintf(stderr, "FAIL: a growing tensor view must reuse its full backing buffer\n");
        ++failures;
    }
    struct ggml_tensor alias = {.data = arena + 4096, .view_src = &tensor};
    alias.ne[0] = 16;
    if (!mf_tensor_address(&alias, &view) || view != (uintptr_t)arena + 8192 || locks != 1) ++failures;
    alias.data = arena + 8160;
    if (mf_tensor_address(&alias, &view) || locks != 1) {
        fprintf(stderr, "FAIL: a view extending past its backing buffer must be rejected\n");
        ++failures;
    }
    alias.data = arena + 4096;
    backing.host = false;
    if (mf_tensor_address(&alias, &view)) ++failures;
    backing.host = true;

    AmdQueueHw queue = {0};
    hsa_queue_t hsa_queue = {0};
    hsa_queue.doorbell_signal.handle = 8;
    g_kfd.queue_hw = &queue;
    g_kfd.hsa_queue = &hsa_queue;
    g_kfd.ring_packet_count = 1;
    g_kfd.ring_packets = &packet;
    g_kfd.signal_pool_count = 1;
    g_kfd.signal_slots[0].signal.handle = 7;
    g_kfd.signal_slots[0].completed_ticket = 0;
    g_kfd.dispatch_ticket = 0;
    g_kfd.highest_submitted_ticket = 0;
    g_kfd.fn.signal_store_screlease = store_signal;
    g_kfd.fn.signal_load_scacquire = load_signal;
    if (!mf_kfd_bridge_launch_kernel(1, NULL, 0, 256, 1, 1, 256, 1, 1, 0, 1) ||
        published_before_reset) {
        fprintf(stderr, "FAIL: completion signal must be reset before packet publication\n");
        ++failures;
    }
    if (mf_kfd_bridge_alloc(4096, &host, &device) != 0) return 1;
    mf_kfd_bridge_shutdown();
    if (g_kfd.owned_count || g_kfd.registered_count || unlocks != 1 || allocations != 2 || frees != 2) {
        fprintf(stderr, "FAIL: shutdown must release mappings and clear their cache\n");
        ++failures;
    }
    return failures ? 1 : 0;
}

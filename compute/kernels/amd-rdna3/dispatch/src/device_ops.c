#include "metaflux/compute/kernels/amd_rdna3/device_ops.h"
#include "metaflux/hal/gpu/amd_kfd/bridge.h"

static const mf_rdna3_device_ops g_default_kfd_device_ops = {
    .generation = mf_kfd_bridge_generation,
    .cu_count = mf_kfd_bridge_cu_count,
    .alloc = mf_kfd_bridge_alloc,
    .alloc_raw = mf_kfd_bridge_alloc_raw,
    .free = mf_kfd_bridge_free,
    .resolve_host = mf_kfd_bridge_resolve_host,
    .get_kernel_object = mf_kfd_bridge_get_kernel_object,
    .get_kernel_group_segment_size = mf_kfd_bridge_get_kernel_group_segment_size,
    .query_kernel_group_segment_size = mf_kfd_bridge_query_kernel_group_segment_size,
};

static const mf_rdna3_device_ops *g_active_device_ops = &g_default_kfd_device_ops;

const mf_rdna3_device_ops *mf_rdna3_default_device_ops(void) {
    return &g_default_kfd_device_ops;
}

const mf_rdna3_device_ops *mf_rdna3_get_device_ops(void) {
    const mf_rdna3_device_ops *ops = __atomic_load_n(&g_active_device_ops, __ATOMIC_ACQUIRE);
    return ops ? ops : &g_default_kfd_device_ops;
}

void mf_rdna3_set_device_ops(const mf_rdna3_device_ops *ops) {
    __atomic_store_n(&g_active_device_ops, ops ? ops : &g_default_kfd_device_ops, __ATOMIC_RELEASE);
}

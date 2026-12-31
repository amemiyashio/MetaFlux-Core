#ifndef METAFLUX_EXECUTION_AMD_KFD_BRIDGE_H
#define METAFLUX_EXECUTION_AMD_KFD_BRIDGE_H

#include "metaflux/contracts/hal/execution.h"
#include "metaflux/contracts/hal/power.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Resource generation; zero means the bridge has no active resource owner. */
uint64_t mf_kfd_bridge_generation(void);
int mf_kfd_bridge_begin_operation(uint64_t generation);
void mf_kfd_bridge_end_operation(void);

/* Borrow this execution owner's ABI only while the captured generation lives. */
mf_backend_status_v1 mf_kfd_bridge_binding(mf_backend_binding_v1* out);
uint64_t mf_kfd_bridge_launch_bound(uint64_t generation,
    uint64_t kernel, const void* args, size_t bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint16_t bx, uint16_t by, uint16_t bz, uint32_t lds, int wait);
uint64_t mf_kfd_bridge_launch_bound_flags(uint64_t generation,
    uint64_t kernel, const void* args, size_t bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint16_t bx, uint16_t by, uint16_t bz, uint32_t lds, int wait, uint32_t flags);
int mf_kfd_bridge_sync_bound(uint64_t generation, uint64_t timeout_ns);

/* Checks whether KFD direct hardware execution is currently initialized and active */
int mf_kfd_bridge_is_active(void);

/* Attempts to initialize direct KFD / HSA queue execution; returns 0 on success, -1 on failure */
int mf_kfd_bridge_init(const void* code, size_t code_size);

/* Shuts down direct KFD / HSA queue execution; returns 0 on clean shutdown, -1 on timeout or failure */
int mf_kfd_bridge_shutdown(void);

/* Zero-copy host-registered memory allocation and freeing for unified APU memory */
int mf_kfd_bridge_alloc(size_t bytes, void** out_cpu_ptr, uint64_t* out_gpu_va);
/* Uninitialized variant for buffers overwritten immediately (e.g. packed weights). */
int mf_kfd_bridge_alloc_raw(size_t bytes, void** out_cpu_ptr, uint64_t* out_gpu_va);
int mf_kfd_bridge_free(void* cpu_ptr, size_t bytes);
/* Compute unit count reported by the active GPU agent (fallback 12). */
uint32_t mf_kfd_bridge_cu_count(void);

/* Model-scoped AMD power policy & telemetry controls (RAII-restored on bridge shutdown). */
mf_backend_status_v1 mf_kfd_bridge_query_power_caps(mf_power_caps_v1* out_caps);
mf_backend_status_v1 mf_kfd_bridge_get_power_policy(mf_power_policy_v1* out_policy);
mf_backend_status_v1 mf_kfd_bridge_set_power_policy(const mf_power_policy_v1* policy,
                                                    mf_power_telemetry_v1* out_telemetry);
mf_backend_status_v1 mf_kfd_bridge_read_power_telemetry(mf_power_telemetry_v1* out_telemetry);
mf_backend_status_v1 mf_kfd_bridge_restore_power(void);
int mf_kfd_bridge_resolve_host(uint64_t generation,uint64_t address,size_t bytes,void** out_host);
/* Loads an additional opaque code object searched after the initial object. */
int mf_kfd_bridge_load_extra_code_object(const char* path);

/* Pins a host range and returns its device address, cached by (pointer, length) */
int mf_kfd_bridge_register_host_range(void* ptr, size_t bytes, uint64_t* out_gpu_va);

/* Locks the range fresh, bypassing the cache (diagnostic) */
int mf_kfd_bridge_lock_fresh(void* ptr, size_t bytes, uint64_t* out_gpu_va);
/* Releases temporary host mappings created by lock_fresh after a fence. */
void mf_kfd_bridge_release_fresh(void);

/* Kernel object symbol resolution */
uint64_t mf_kfd_bridge_get_kernel_object(const char* symbol_name);

/* LDS bytes the kernel reserves per workgroup; AQL packets must carry this value */
uint32_t mf_kfd_bridge_get_kernel_group_segment_size(const char* symbol_name);
/* Distinguish a valid zero-byte group segment from lookup failure. */
int mf_kfd_bridge_query_kernel_group_segment_size(const char* symbol_name, uint32_t* size);

/* Fast-path AQL kernel dispatch with direct MMIO doorbell write (0 syscalls) */
uint64_t mf_kfd_bridge_launch_kernel(
    uint64_t kernel_object,
    const void* kernarg_data, size_t kernarg_size,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t block_x, uint16_t block_y, uint16_t block_z,
    uint32_t group_segment_size,
    int wait_completion);

/* Synchronization with hardware completion fence: waits for the most recently
 * queued dispatch, which proves every earlier queued one finished */
int mf_kfd_bridge_sync(void);

/* Dispatches that may be queued before their completion signals wrap */
uint32_t mf_kfd_bridge_queue_depth(void);

/* Whether a dispatch timed out and the queue is no longer usable */
int mf_kfd_bridge_is_wedged(void);

/* Resets wedged state for recovery or testing */
void mf_kfd_bridge_reset_wedged(void);

/* Diagnostic fault injection: marks queue wedged for error testing */
void mf_kfd_bridge_inject_wedged_for_test(void);

/* Test hooks */
typedef void (*mf_kfd_pre_assign_hook_t)(uint64_t ticket, void* user_data);
void mf_kfd_bridge_set_test_pre_assign_hook(mf_kfd_pre_assign_hook_t hook, void* user_data);

typedef void (*mf_kfd_slot_wait_hook_t)(uint64_t ticket, uint64_t prev_ticket, void* user_data);
void mf_kfd_bridge_set_test_slot_wait_hook(mf_kfd_slot_wait_hook_t hook, void* user_data);

typedef void (*mf_kfd_post_queue_reserve_hook_t)(uint64_t queue_index, void* user_data);
void mf_kfd_bridge_set_test_post_queue_reserve_hook(mf_kfd_post_queue_reserve_hook_t hook, void* user_data);

typedef void (*mf_kfd_producer_pause_hook_t)(void* user_data);
void mf_kfd_bridge_set_test_producer_pause_hook(mf_kfd_producer_pause_hook_t hook, void* user_data);

typedef void (*mf_kfd_bridge_shutdown_wait_hook_t)(void* user_data);
void mf_kfd_bridge_set_test_shutdown_wait_hook(mf_kfd_bridge_shutdown_wait_hook_t hook, void* user_data);
int mf_kfd_bridge_is_shutdown_waiting(void);

typedef void (*mf_kfd_sync_pause_hook_t)(void* user_data);
void mf_kfd_bridge_set_test_sync_pause_hook(mf_kfd_sync_pause_hook_t hook, void* user_data);
uint32_t mf_kfd_bridge_active_syncs(void);

typedef void (*mf_kfd_init_pause_hook_t)(void* user_data);
void mf_kfd_bridge_set_test_init_pause_hook(mf_kfd_init_pause_hook_t hook, void* user_data);
int mf_kfd_bridge_is_initializing(void);

void mf_kfd_bridge_inject_queue_destroy_failure(int enable);
void mf_kfd_bridge_inject_sync_failure(int enable);
void mf_kfd_bridge_set_producer_drain_timeout_ms(uint32_t ms);
uint32_t mf_kfd_bridge_get_producer_drain_timeout_ms(void);

int mf_kfd_bridge_test_has_reclaimed_resources(void);
uint64_t mf_kfd_bridge_current_kernarg_offset(void);
uint32_t mf_kfd_bridge_active_producers(void);

int mf_kfd_bridge_sync_ticket(uint64_t target);

/* Real runtime metrics and capacities */
uint32_t mf_kfd_bridge_aql_queue_capacity(void);
uint32_t mf_kfd_bridge_signal_pool_capacity(void);
uint64_t mf_kfd_bridge_kernarg_allocated_bytes(void);
uint64_t mf_kfd_bridge_kernarg_wrap_events(void);
uint64_t mf_kfd_bridge_completed_dispatches(void);
void mf_kfd_bridge_reset_metrics(void);

/* Session tracking and admission inspection */
uint64_t mf_kfd_bridge_session_id(void);
uint64_t mf_kfd_bridge_lowest_uncompleted_ticket(void);
uint64_t mf_kfd_bridge_highest_submitted_ticket(void);
void mf_kfd_bridge_set_sync_timeout_ms(uint32_t ms);

/* Pre-admission pause hooks: executed after entry checks pass, before active registration */
typedef void (*mf_kfd_pre_admission_pause_hook_t)(void* user_data);
void mf_kfd_bridge_set_test_launch_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data);
void mf_kfd_bridge_set_test_sync_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data);
void mf_kfd_bridge_set_test_sync_outer_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data);

/* Real hardware AQL device barrier gate test control helpers */
int mf_kfd_bridge_test_create_signal(uint32_t initial_value, uint64_t* out_signal_handle);
void mf_kfd_bridge_test_set_signal(uint64_t signal_handle, int64_t value);
int64_t mf_kfd_bridge_test_load_signal(uint64_t signal_handle);
void mf_kfd_bridge_test_destroy_signal(uint64_t signal_handle);
int mf_kfd_bridge_test_submit_barrier_gate(uint64_t gate_signal_handle);

/* Test synchronization state notification: sync entering device wait on signal */
typedef void (*mf_kfd_test_sync_device_wait_hook_t)(uint64_t ticket, void* user_data);
void mf_kfd_bridge_set_test_sync_device_wait_hook(mf_kfd_test_sync_device_wait_hook_t hook, void* user_data);
int mf_kfd_bridge_test_sync_at_device_wait(void);

/* Controlled GPU gate hook: returns 0 if task completed, !=0 if task is held incomplete */
typedef int (*mf_kfd_gpu_gate_hook_t)(uint64_t ticket, void* user_data);
void mf_kfd_bridge_set_test_gpu_gate_hook(mf_kfd_gpu_gate_hook_t hook, void* user_data);

/* Test state simulation helpers for isolated negative regression testing */
void mf_kfd_bridge_test_corrupt_signal_handle(uint32_t slot_idx, uint64_t handle);
uint64_t mf_kfd_bridge_test_get_signal_handle(uint32_t slot_idx);
void mf_kfd_bridge_test_set_signal_slot_tickets(uint32_t slot_idx, uint64_t assigned_ticket, uint64_t completed_ticket);
void mf_kfd_bridge_test_set_signal_pool_count(uint32_t count);
void mf_kfd_bridge_test_set_shutting_down(int shutting_down);
void mf_kfd_bridge_test_set_highest_submitted_ticket(uint64_t ticket);
void mf_kfd_bridge_test_set_lowest_uncompleted_ticket(uint64_t ticket);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CUDA_KFD_DRIVER_BRIDGE_H */

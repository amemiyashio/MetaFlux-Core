/* Pluggable device memory and kernel-symbol operations facade for RDNA3 compute dispatch.
 *
 * By default this binds to the repository's KFD bridge (`ExecutionAmdKfdBridge`).
 * Standalone consumers or unit-test harnesses may install a custom vtable via
 * `mf_rdna3_set_device_ops()` to decouple compute dispatch from a specific driver.
 */
#ifndef METAFLUX_COMPUTE_AMD_RDNA3_DEVICE_OPS_H
#define METAFLUX_COMPUTE_AMD_RDNA3_DEVICE_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mf_rdna3_device_ops {
    uint64_t (*generation)(void);
    uint32_t (*cu_count)(void);
    int (*alloc)(size_t bytes, void **out_cpu, uint64_t *out_gpu_va);
    int (*alloc_raw)(size_t bytes, void **out_cpu, uint64_t *out_gpu_va);
    int (*free)(void *cpu, size_t bytes);
    int (*resolve_host)(uint64_t generation, uint64_t gpu_va, size_t bytes, void **out_host);
    uint64_t (*get_kernel_object)(const char *symbol_name);
    uint32_t (*get_kernel_group_segment_size)(const char *symbol_name);
    int (*query_kernel_group_segment_size)(const char *symbol_name, uint32_t *out_size);
} mf_rdna3_device_ops;

/* Returns the active device operations table (never NULL). */
const mf_rdna3_device_ops *mf_rdna3_get_device_ops(void);

/* Installs custom device operations; passing NULL restores the default KFD bridge table. */
void mf_rdna3_set_device_ops(const mf_rdna3_device_ops *ops);

/* Returns the built-in KFD bridge operations table. */
const mf_rdna3_device_ops *mf_rdna3_default_device_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_COMPUTE_AMD_RDNA3_DEVICE_OPS_H */

#ifndef METAFLUX_EXECUTION_AMD_KFD_CORE_H
#define METAFLUX_EXECUTION_AMD_KFD_CORE_H

#include <hsa/hsa.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime entry points are injected so direct dlopen clients and linked worker
 * wrappers share mechanisms without sharing their resource ownership. */
typedef struct mf_kfd_hsa_api {
  hsa_status_t (*iterate_agents)(hsa_status_t (*)(hsa_agent_t, void *), void *);
  hsa_status_t (*agent_get_info)(hsa_agent_t, hsa_agent_info_t, void *);
  hsa_status_t (*agent_iterate_regions)(hsa_agent_t, hsa_status_t (*)(hsa_region_t, void *), void *);
  hsa_status_t (*region_get_info)(hsa_region_t, hsa_region_info_t, void *);
  hsa_status_t (*memory_allocate)(hsa_region_t, size_t, void **);
  hsa_status_t (*memory_free)(void *);
  hsa_status_t (*code_object_reader_create_from_memory)(const void *, size_t, hsa_code_object_reader_t *);
  hsa_status_t (*code_object_reader_destroy)(hsa_code_object_reader_t);
  hsa_status_t (*executable_create_alt)(hsa_profile_t, hsa_default_float_rounding_mode_t, const char *, hsa_executable_t *);
  hsa_status_t (*executable_destroy)(hsa_executable_t);
  hsa_status_t (*executable_load_agent_code_object)(hsa_executable_t, hsa_agent_t, hsa_code_object_reader_t, const char *, hsa_loaded_code_object_t *);
  hsa_status_t (*executable_freeze)(hsa_executable_t, const char *);
  hsa_signal_value_t (*signal_load_scacquire)(hsa_signal_t);
  hsa_signal_value_t (*signal_wait_scacquire)(hsa_signal_t, hsa_signal_condition_t, hsa_signal_value_t, uint64_t, hsa_wait_state_t);
} mf_kfd_hsa_api;

typedef struct mf_kfd_regions {
  hsa_region_t fine;
  hsa_region_t coarse;
  hsa_region_t kernarg;
  hsa_region_t fine_kernarg;
} mf_kfd_regions;

typedef struct mf_kfd_code_object {
  hsa_code_object_reader_t reader;
  hsa_executable_t executable;
} mf_kfd_code_object;

typedef struct mf_kfd_dispatch {
  uint64_t kernel_object;
  uint64_t kernarg_address;
  uint64_t completion_signal;
  uint32_t grid[3];
  uint16_t block[3];
  uint32_t private_segment_size;
  uint32_t group_segment_size;
} mf_kfd_dispatch;

hsa_status_t mf_kfd_find_gpu(const mf_kfd_hsa_api *, hsa_agent_t *);
hsa_status_t mf_kfd_find_regions(const mf_kfd_hsa_api *, hsa_agent_t, mf_kfd_regions *);
hsa_status_t mf_kfd_allocate(const mf_kfd_hsa_api *, hsa_region_t, size_t, int clear, void **);
hsa_status_t mf_kfd_code_open(const mf_kfd_hsa_api *, hsa_agent_t, const void *, size_t, mf_kfd_code_object *);
void mf_kfd_code_close(const mf_kfd_hsa_api *, mf_kfd_code_object *);

/* Returns false without consuming a queue slot on capacity timeout. */
int mf_kfd_aql_reserve(volatile uint64_t *write, const volatile uint64_t *read,
                       uint32_t capacity, uint32_t spin_limit, uint32_t yield_period, uint64_t *index);
/* prepare leaves the packet invalid; publish happens after signal reset. */
void mf_kfd_aql_prepare(void *packet, const mf_kfd_dispatch *);
void mf_kfd_aql_publish(void *packet, uint16_t header);
hsa_signal_value_t mf_kfd_signal_wait(const mf_kfd_hsa_api *, hsa_signal_t,
    hsa_signal_condition_t, hsa_signal_value_t, uint32_t spins, uint64_t timeout, hsa_wait_state_t);

#ifdef __cplusplus
}
#endif
#endif

#include "metaflux/execution/amd/kfd/core.h"

#include <sched.h>
#include <stdbool.h>
#include <string.h>

typedef struct agent_search {
  const mf_kfd_hsa_api *api;
  hsa_agent_t *agent;
} agent_search;

static hsa_status_t visit_agent(hsa_agent_t agent, void *opaque) {
  agent_search *search = opaque;
  hsa_device_type_t type;
  hsa_status_t status = search->api->agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
  if (type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
  *search->agent = agent;
  return HSA_STATUS_INFO_BREAK;
}

hsa_status_t mf_kfd_find_gpu(const mf_kfd_hsa_api *api, hsa_agent_t *agent) {
  *agent = (hsa_agent_t){0};
  agent_search search = {api, agent};
  hsa_status_t status = api->iterate_agents(visit_agent, &search);
  if (status != HSA_STATUS_SUCCESS && status != HSA_STATUS_INFO_BREAK) return status;
  return agent->handle ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_INVALID_AGENT;
}

typedef struct region_search {
  const mf_kfd_hsa_api *api;
  mf_kfd_regions *regions;
} region_search;

static hsa_status_t visit_region(hsa_region_t region, void *opaque) {
  region_search *search = opaque;
  hsa_region_segment_t segment;
  hsa_status_t status = search->api->region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
  if (status != HSA_STATUS_SUCCESS) return status;
  if (segment != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  bool allowed = false;
  status = search->api->region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &allowed);
  if (status != HSA_STATUS_SUCCESS || !allowed) return status;
  uint32_t flags = 0;
  status = search->api->region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);
  if (status != HSA_STATUS_SUCCESS) return status;
  mf_kfd_regions *regions = search->regions;
  if ((flags & HSA_REGION_GLOBAL_FLAG_FINE_GRAINED) && !regions->fine.handle) regions->fine = region;
  if ((flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED) && !regions->coarse.handle) regions->coarse = region;
  if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && !regions->kernarg.handle) regions->kernarg = region;
  if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && (flags & HSA_REGION_GLOBAL_FLAG_FINE_GRAINED)) regions->fine_kernarg = region;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t mf_kfd_find_regions(const mf_kfd_hsa_api *api, hsa_agent_t agent, mf_kfd_regions *regions) {
  memset(regions, 0, sizeof(*regions));
  region_search search = {api, regions};
  return api->agent_iterate_regions(agent, visit_region, &search);
}

hsa_status_t mf_kfd_allocate(const mf_kfd_hsa_api *api, hsa_region_t region, size_t size,
                             int clear, void **pointer) {
  *pointer = NULL;
  if (!size || !region.handle) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  hsa_status_t status = api->memory_allocate(region, size, pointer);
  if (status != HSA_STATUS_SUCCESS) {
    *pointer = NULL;
    return status;
  }
  if (!*pointer) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  if (clear) memset(*pointer, 0, size);
  return HSA_STATUS_SUCCESS;
}

void mf_kfd_code_close(const mf_kfd_hsa_api *api, mf_kfd_code_object *object) {
  if (object->executable.handle) api->executable_destroy(object->executable);
  if (object->reader.handle) api->code_object_reader_destroy(object->reader);
  memset(object, 0, sizeof(*object));
}

hsa_status_t mf_kfd_code_open(const mf_kfd_hsa_api *api, hsa_agent_t agent,
    const void *data, size_t size, mf_kfd_code_object *object) {
  memset(object, 0, sizeof(*object));
  if (!data || !size || !agent.handle) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  hsa_status_t status = api->code_object_reader_create_from_memory(data, size, &object->reader);
  if (status == HSA_STATUS_SUCCESS)
    status = api->executable_create_alt(HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &object->executable);
  if (status == HSA_STATUS_SUCCESS)
    status = api->executable_load_agent_code_object(object->executable, agent, object->reader, NULL, NULL);
  if (status == HSA_STATUS_SUCCESS) status = api->executable_freeze(object->executable, NULL);
  if (status != HSA_STATUS_SUCCESS) mf_kfd_code_close(api, object);
  return status;
}

static void pause_cpu(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

int mf_kfd_aql_reserve(volatile uint64_t *write, const volatile uint64_t *read,
    uint32_t capacity, uint32_t spin_limit, uint32_t yield_period, uint64_t *index) {
  if (!capacity) return 0;
  uint64_t current = __atomic_load_n(write, __ATOMIC_ACQUIRE);
  uint32_t spins = 0;
  for (;;) {
    if (current - __atomic_load_n(read, __ATOMIC_ACQUIRE) >= capacity) {
      if (++spins > spin_limit) return 0;
      if (yield_period && spins % yield_period == 0) sched_yield();
      else pause_cpu();
      current = __atomic_load_n(write, __ATOMIC_ACQUIRE);
      continue;
    }
    if (__atomic_compare_exchange_n(write, &current, current + 1, 0,
                                     __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
      *index = current;
      return 1;
    }
  }
}

void mf_kfd_aql_prepare(void *packet, const mf_kfd_dispatch *dispatch) {
  hsa_kernel_dispatch_packet_t body;
  memset(&body, 0, sizeof(body));
  body.setup = (uint16_t)(dispatch->grid[2] > 1 ? 3 : dispatch->grid[1] > 1 ? 2 : 1);
  body.workgroup_size_x = dispatch->block[0];
  body.workgroup_size_y = dispatch->block[1];
  body.workgroup_size_z = dispatch->block[2];
  body.grid_size_x = dispatch->grid[0];
  body.grid_size_y = dispatch->grid[1];
  body.grid_size_z = dispatch->grid[2];
  body.private_segment_size = dispatch->private_segment_size;
  body.group_segment_size = dispatch->group_segment_size;
  body.kernel_object = dispatch->kernel_object;
  body.kernarg_address = (void *)(uintptr_t)dispatch->kernarg_address;
  body.completion_signal.handle = dispatch->completion_signal;
  __atomic_store_n((uint16_t *)packet, (uint16_t)HSA_PACKET_TYPE_INVALID, __ATOMIC_RELEASE);
  memcpy((unsigned char *)packet + sizeof(uint16_t), (unsigned char *)&body + sizeof(uint16_t),
         sizeof(body) - sizeof(uint16_t));
}

void mf_kfd_aql_publish(void *packet, uint16_t header) {
  __atomic_store_n((uint16_t *)packet, header, __ATOMIC_RELEASE);
}

static int signal_matches(hsa_signal_value_t observed, hsa_signal_condition_t condition, hsa_signal_value_t expected) {
  switch (condition) {
    case HSA_SIGNAL_CONDITION_EQ: return observed == expected;
    case HSA_SIGNAL_CONDITION_NE: return observed != expected;
    case HSA_SIGNAL_CONDITION_LT: return observed < expected;
    case HSA_SIGNAL_CONDITION_GTE: return observed >= expected;
    default: return 0;
  }
}

hsa_signal_value_t mf_kfd_signal_wait(const mf_kfd_hsa_api *api, hsa_signal_t signal,
    hsa_signal_condition_t condition, hsa_signal_value_t expected, uint32_t spins,
    uint64_t timeout, hsa_wait_state_t state) {
  for (uint32_t i = 0; i <= spins; ++i) {
    hsa_signal_value_t value = api->signal_load_scacquire(signal);
    if (signal_matches(value, condition, expected)) return value;
    pause_cpu();
  }
  return api->signal_wait_scacquire(signal, condition, expected, timeout, state);
}

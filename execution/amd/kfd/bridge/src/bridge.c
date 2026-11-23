#define _GNU_SOURCE
#include "metaflux/execution/amd/kfd/lifetime.h"

#include "kfd_driver_bridge.h"
#include "metaflux/execution/amd/kfd/core.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

/* Standard AMD Queue Hardware Layout expected by CP microcode */
typedef struct AmdQueueHw {
  uint32_t type;
  uint32_t features;
  uint64_t base_address;
  uint64_t doorbell_signal;
  uint32_t size;
  uint32_t reserved1;
  uint64_t id;
  uint32_t caps;
  uint32_t reserved2[3];
  volatile uint64_t write_dispatch_id; /* offset 0x38 */
  uint32_t group_segment_aperture_base_hi;
  uint32_t private_segment_aperture_base_hi;
  uint32_t max_cu_id;
  uint32_t max_wave_id;
  volatile uint64_t max_legacy_doorbell_dispatch_id_plus_1;
  volatile uint32_t legacy_doorbell_lock;
  uint32_t reserved3[9];
  volatile uint64_t read_dispatch_id;  /* offset 0x80 */
} AmdQueueHw;

/* Standard 64-byte AQL Kernel Dispatch Packet */
typedef struct __attribute__((aligned(64))) AqlKernelDispatchPacket {
  uint16_t header;
  uint16_t setup;
  uint16_t workgroup_size_x;
  uint16_t workgroup_size_y;
  uint16_t workgroup_size_z;
  uint16_t reserved0;
  uint32_t grid_size_x;
  uint32_t grid_size_y;
  uint32_t grid_size_z;
  uint32_t private_segment_size;
  uint32_t group_segment_size;
  uint64_t kernel_object;
  uint64_t kernarg_address;
  uint64_t reserved2;
  uint64_t completion_signal;
} AqlKernelDispatchPacket;

/* Standard 64-byte AQL Barrier Packet */
typedef struct __attribute__((aligned(64))) AqlBarrierPacket {
  uint16_t header;
  uint16_t reserved0;
  uint32_t reserved1;
  uint64_t dep_signal[5];
  uint64_t reserved2;
  uint64_t completion_signal;
} AqlBarrierPacket;

#define AQL_PACKET_TYPE_INVALID 1
#define AQL_PACKET_TYPE_KERNEL_DISPATCH 2
#define AQL_PACKET_TYPE_BARRIER_AND 3
#define AQL_HEADER_BARRIER_BIT (1U << 8)
#define AQL_HEADER_SCACQUIRE_AGENT (1U << 9)
#define AQL_HEADER_SCACQUIRE_SYSTEM (2U << 9)
#define AQL_HEADER_SCRELEASE_AGENT (1U << 11)
#define AQL_HEADER_SCRELEASE_SYSTEM (2U << 11)

typedef struct HsaFunctions {
  hsa_status_t (*init)(void);
  hsa_status_t (*shut_down)(void);
  hsa_status_t (*iterate_agents)(hsa_status_t (*callback)(hsa_agent_t agent, void* data), void* data);
  hsa_status_t (*agent_get_info)(hsa_agent_t agent, hsa_agent_info_t attribute, void* value);
  hsa_status_t (*queue_create)(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                               void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                               void* data, uint32_t private_segment_size, uint32_t group_segment_size,
                               hsa_queue_t** queue);
  hsa_status_t (*queue_destroy)(hsa_queue_t* queue);
  hsa_status_t (*signal_create)(hsa_signal_value_t initial_value, uint32_t num_consumers,
                                const hsa_agent_t* consumers, hsa_signal_t* signal);
  hsa_status_t (*signal_destroy)(hsa_signal_t signal);
  hsa_signal_value_t (*signal_load_scacquire)(hsa_signal_t signal);
  void (*signal_store_screlease)(hsa_signal_t signal, hsa_signal_value_t value);
  hsa_signal_value_t (*signal_wait_scacquire)(hsa_signal_t signal, hsa_signal_condition_t condition,
                                             hsa_signal_value_t compare_value, uint64_t timeout_hint,
                                             hsa_wait_state_t wait_state_hint);
  hsa_status_t (*memory_lock)(void* host_ptr, size_t size, hsa_agent_t* agents, int num_agents, void** agent_ptr);
  hsa_status_t (*memory_unlock)(void* host_ptr);
  hsa_status_t (*agent_iterate_regions)(hsa_agent_t agent,
      hsa_status_t (*callback)(hsa_region_t region, void* data), void* data);
  hsa_status_t (*region_get_info)(hsa_region_t region, hsa_region_info_t attribute, void* value);
  hsa_status_t (*memory_allocate)(hsa_region_t region, size_t size, void** ptr);
  hsa_status_t (*memory_free)(void* ptr);
  hsa_status_t (*code_object_reader_create_from_memory)(const void* mem, size_t size, hsa_code_object_reader_t* reader);
  hsa_status_t (*code_object_reader_destroy)(hsa_code_object_reader_t reader);
  hsa_status_t (*executable_create_alt)(hsa_profile_t profile, hsa_default_float_rounding_mode_t default_float_rounding_mode,
                                        const char* options, hsa_executable_t* executable);
  hsa_status_t (*executable_destroy)(hsa_executable_t executable);
  hsa_status_t (*executable_load_agent_code_object)(hsa_executable_t executable, hsa_agent_t agent,
                                                    hsa_code_object_reader_t code_object_reader,
                                                    const char* options, hsa_loaded_code_object_t* loaded_code_object);
  hsa_status_t (*executable_freeze)(hsa_executable_t executable, const char* options);
  hsa_status_t (*executable_get_symbol_by_name)(hsa_executable_t executable, const char* symbol_name,
                                                const hsa_agent_t* agent, hsa_executable_symbol_t* symbol);
  hsa_status_t (*executable_symbol_get_info)(hsa_executable_symbol_t symbol, hsa_executable_symbol_info_t attribute, void* value);
  hsa_status_t (*agent_memory_pool_get_info)(hsa_agent_t agent, hsa_amd_memory_pool_t memory_pool,
                                             hsa_amd_agent_memory_pool_info_t attribute, void* value);
} HsaFunctions;

typedef struct KernelSymbolEntry {
  const char* name;
  uint64_t kernel_object;
  uint32_t group_segment_size;
  int has_group_segment_size;
} KernelSymbolEntry;

static void* s_hsa_lib = NULL;
static HsaFunctions s_fn;

static mf_kfd_hsa_api shared_api(void) {
  const mf_kfd_hsa_api api = {
    s_fn.iterate_agents,
    s_fn.agent_get_info,
    s_fn.agent_iterate_regions,
    s_fn.region_get_info,
    s_fn.memory_allocate,
    s_fn.memory_free,
    s_fn.code_object_reader_create_from_memory,
    s_fn.code_object_reader_destroy,
    s_fn.executable_create_alt,
    s_fn.executable_destroy,
    s_fn.executable_load_agent_code_object,
    s_fn.executable_freeze,
    s_fn.signal_load_scacquire,
    s_fn.signal_wait_scacquire
  };
  return api;
}

static uint64_t bridge_monotonic_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int bridge_signal_matches(hsa_signal_value_t val, hsa_signal_condition_t condition,
                                 hsa_signal_value_t expected) {
  switch (condition) {
    case HSA_SIGNAL_CONDITION_EQ: return val == expected;
    case HSA_SIGNAL_CONDITION_NE: return val != expected;
    case HSA_SIGNAL_CONDITION_LT: return val < expected;
    case HSA_SIGNAL_CONDITION_GTE: return val >= expected;
    default: return 0;
  }
}

static hsa_signal_value_t shared_signal_wait(hsa_signal_t signal, hsa_signal_condition_t condition,
    hsa_signal_value_t expected, uint64_t timeout, hsa_wait_state_t state) {
  const mf_kfd_hsa_api api = shared_api();
  hsa_signal_value_t val = mf_kfd_signal_wait(&api, signal, condition, expected, 0, timeout, state);
  if (state != HSA_WAIT_STATE_BLOCKED || timeout == 0 || bridge_signal_matches(val, condition, expected)) {
    return val;
  }
  const uint64_t start_ns = bridge_monotonic_ns();
  while (!bridge_signal_matches(val, condition, expected)) {
    const uint64_t now_ns = bridge_monotonic_ns();
    const uint64_t elapsed = now_ns > start_ns ? (now_ns - start_ns) : 0ULL;
    if (elapsed >= timeout) {
      break;
    }
    val = mf_kfd_signal_wait(&api, signal, condition, expected, 0, timeout - elapsed, state);
  }
  return val;
}
static int s_kfd_active = 0;
static hsa_agent_t s_gpu_agent = {0};
static uint32_t s_gpu_cu_count = 0;
static hsa_agent_t s_cpu_agent = {0};
static hsa_region_t s_host_region = {0};
static hsa_region_t s_host_fallback_region = {0};
static hsa_region_t s_fine_region = {0};
static hsa_region_t s_kernarg_region = {0};
static int s_need_system_acquire = 0;
static hsa_queue_t* s_hsa_queue = NULL;
static AmdQueueHw* s_queue_hw = NULL;
static AqlKernelDispatchPacket* s_ring_packets = NULL;
static uint32_t s_ring_packet_count = 0;
static hsa_signal_t s_completion_signal = {0};

/* A dispatch whose completion signal never arrives leaves the queue wedged: the
 * only safe thing after that is to stop dispatching. Waiting harder does not
 * help, and writing more packets into a wedged queue is what turns one failed
 * dispatch into a driver-level reset that also blocks the next process. Every
 * launch and sync therefore checks this flag first, and the first timeout sets
 * it for the life of the process. */
static int s_queue_wedged = 0;

/* A dispatch packet signals its own completion, and waiting for a dispatch that
 * shares a signal with others returns as soon as the first of them finishes.
 * A pool therefore gives each queued dispatch a signal of its own, which is what
 * lets a caller queue a whole graph and synchronize once: the last queued
 * dispatch's signal also proves every earlier one finished, because one hardware
 * queue executes packets in order. The pool is large relative to the depth a
 * caller may queue; reusing a signal while its previous dispatch is still in
 * flight is what the flush bound in the caller prevents. */
#define MF_KFD_SIGNAL_POOL 768U
typedef struct {
  hsa_signal_t signal;
  uint64_t assigned_ticket;  /* Ticket currently assigned to this slot (0 if unassigned) */
  uint64_t completed_ticket; /* Highest dispatch ticket completed on this slot */
} SignalPoolSlot;

static SignalPoolSlot s_signal_slots[MF_KFD_SIGNAL_POOL];
static uint32_t s_signal_pool_count = 0;
static uint64_t s_dispatch_ticket = 0;
static uint64_t s_highest_submitted_ticket = 0;
static uint64_t s_last_doorbell_ticket = 0;
static uint64_t s_lowest_uncompleted_ticket = 1;
static pthread_mutex_t s_sync_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Kernarg ring buffer */
#define KFD_KERNARG_RING_SIZE (4ULL * 1024ULL * 1024ULL)
static void* s_kernarg_cpu = NULL;
static uint64_t s_kernarg_gpu_va = 0;
static uint64_t s_kernarg_offset = 0;
static uint64_t s_kernarg_in_flight_allocations = 0;
static pthread_mutex_t s_kernarg_mutex = PTHREAD_MUTEX_INITIALIZER;

static uint64_t s_kfd_session_id = 0;
static mf_kfd_pre_admission_pause_hook_t s_test_launch_pre_admission_pause_hook = NULL;
static void* s_test_launch_pre_admission_user_data = NULL;
static mf_kfd_pre_admission_pause_hook_t s_test_sync_pre_admission_pause_hook = NULL;
static void* s_test_sync_pre_admission_user_data = NULL;
static mf_kfd_pre_admission_pause_hook_t s_test_sync_outer_pre_admission_pause_hook = NULL;
static void* s_test_sync_outer_pre_admission_user_data = NULL;
static mf_kfd_gpu_gate_hook_t s_test_gpu_gate_hook = NULL;
static void* s_test_gpu_gate_user_data = NULL;
static uint64_t s_sync_timeout_ns = 5000000000ULL;

static int s_kfd_shutting_down = 0;
static volatile uint32_t s_active_producers = 0;
static volatile uint32_t s_active_syncs = 0;
static int s_kfd_initializing = 0;
static int s_test_resources_reclaimed = 0;
static mf_kfd_pre_assign_hook_t s_test_pre_assign_hook = NULL;
static void* s_test_pre_assign_user_data = NULL;
static mf_kfd_slot_wait_hook_t s_test_slot_wait_hook = NULL;
static void* s_test_slot_wait_user_data = NULL;
static mf_kfd_post_queue_reserve_hook_t s_test_post_queue_reserve_hook = NULL;
static void* s_test_post_queue_reserve_user_data = NULL;
static mf_kfd_producer_pause_hook_t s_test_producer_pause_hook = NULL;
static void* s_test_producer_pause_user_data = NULL;
static mf_kfd_sync_pause_hook_t s_test_sync_pause_hook = NULL;
static void* s_test_sync_pause_user_data = NULL;
static mf_kfd_init_pause_hook_t s_test_init_pause_hook = NULL;
static void* s_test_init_pause_user_data = NULL;
static mf_kfd_bridge_shutdown_wait_hook_t s_test_shutdown_wait_hook = NULL;
static void* s_test_shutdown_wait_user_data = NULL;
static int s_shutdown_at_drain_wait = 0;
static int s_inject_queue_destroy_failure = 0;
static int s_inject_sync_failure = 0;
static uint32_t s_producer_drain_timeout_ms = 2000;
/* An operator borrows the one direct execution owner across nested allocation,
 * submission and host access. Cold resource APIs may enter this same scope. */
static pthread_mutex_t s_lifecycle_mutex = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;

static int internal_shutdown_locked(void);
static int internal_sync_ticket_locked(uint64_t target);
static int internal_sync_ticket_with_timeout(uint64_t target, uint64_t timeout_ns);

static pthread_mutex_t s_producer_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_producer_cond = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t s_sync_drain_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_sync_cond = PTHREAD_COND_INITIALIZER;

static mf_kfd_test_sync_device_wait_hook_t s_test_sync_device_wait_hook = NULL;
static void* s_test_sync_device_wait_user_data = NULL;
static volatile int s_sync_at_device_wait = 0;

static uint64_t s_kernarg_total_allocated_bytes = 0;
static uint64_t s_kernarg_wrap_events = 0;
static uint64_t s_total_completed_dispatches = 0;

void mf_kfd_bridge_set_test_launch_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data) {
  s_test_launch_pre_admission_pause_hook = hook;
  s_test_launch_pre_admission_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data) {
  s_test_sync_pre_admission_pause_hook = hook;
  s_test_sync_pre_admission_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_outer_pre_admission_pause_hook(mf_kfd_pre_admission_pause_hook_t hook, void* user_data) {
  s_test_sync_outer_pre_admission_pause_hook = hook;
  s_test_sync_outer_pre_admission_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_device_wait_hook(mf_kfd_test_sync_device_wait_hook_t hook, void* user_data) {
  s_test_sync_device_wait_hook = hook;
  s_test_sync_device_wait_user_data = user_data;
}

int mf_kfd_bridge_test_sync_at_device_wait(void) {
  return __atomic_load_n(&s_sync_at_device_wait, __ATOMIC_ACQUIRE);
}

int mf_kfd_bridge_test_create_signal(uint32_t initial_value, uint64_t* out_signal_handle) {
  if (!s_fn.signal_create || !out_signal_handle) return -1;
  hsa_signal_t sig = {0};
  if (s_fn.signal_create((hsa_signal_value_t)initial_value, 0, NULL, &sig) != HSA_STATUS_SUCCESS) {
    return -1;
  }
  *out_signal_handle = sig.handle;
  return 0;
}

void mf_kfd_bridge_test_set_signal(uint64_t signal_handle, int64_t value) {
  if (!s_fn.signal_store_screlease || signal_handle == 0) return;
  hsa_signal_t sig = {signal_handle};
  s_fn.signal_store_screlease(sig, (hsa_signal_value_t)value);
}

int64_t mf_kfd_bridge_test_load_signal(uint64_t signal_handle) {
  if (!s_fn.signal_load_scacquire || signal_handle == 0) return -1;
  hsa_signal_t sig = {signal_handle};
  return (int64_t)s_fn.signal_load_scacquire(sig);
}

void mf_kfd_bridge_test_destroy_signal(uint64_t signal_handle) {
  if (!s_fn.signal_destroy || signal_handle == 0) return;
  hsa_signal_t sig = {signal_handle};
  s_fn.signal_destroy(sig);
}

int mf_kfd_bridge_test_submit_barrier_gate(uint64_t gate_signal_handle) {
  if (gate_signal_handle == 0) {
    return -1;
  }

  uint64_t my_session = __atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE);
  if (my_session == 0 ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_hsa_queue == NULL || s_queue_hw == NULL || s_ring_packets == NULL) {
    return -1;
  }

  __atomic_fetch_add(&s_active_producers, 1U, __ATOMIC_ACQ_REL);

  if (__atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_hsa_queue == NULL || s_queue_hw == NULL || s_ring_packets == NULL) {
    if (__atomic_sub_fetch(&s_active_producers, 1U, __ATOMIC_ACQ_REL) == 0) {
      pthread_mutex_lock(&s_producer_mutex);
      pthread_cond_broadcast(&s_producer_cond);
      pthread_mutex_unlock(&s_producer_mutex);
    }
    return -1;
  }

#define BARRIER_RETURN(ret_val) do { \
  int _b_ret = (ret_val); \
  if (__atomic_sub_fetch(&s_active_producers, 1U, __ATOMIC_ACQ_REL) == 0) { \
    pthread_mutex_lock(&s_producer_mutex); \
    pthread_cond_broadcast(&s_producer_cond); \
    pthread_mutex_unlock(&s_producer_mutex); \
  } \
  return _b_ret; \
} while (0)

  uint64_t current_write = __atomic_load_n(&s_queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
  uint32_t ring_spins = 0;
  uint64_t index = 0;
  while (1) {
    uint64_t current_read = __atomic_load_n(&s_queue_hw->read_dispatch_id, __ATOMIC_ACQUIRE);
    if (current_write - current_read >= (uint64_t)s_ring_packet_count) {
      if (++ring_spins > 20000000) {
        __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
        BARRIER_RETURN(-1);
      }
      if ((ring_spins & 0x7F) == 0) {
        sched_yield();
      } else {
        __builtin_ia32_pause();
      }
      current_write = __atomic_load_n(&s_queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
      continue;
    }
    if (__atomic_compare_exchange_n(&s_queue_hw->write_dispatch_id, &current_write,
                                    current_write + 1U, 0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
      index = current_write;
      break;
    }
  }
  const uint32_t ring_idx = (uint32_t)(index % s_ring_packet_count);
  AqlBarrierPacket* pkt = (AqlBarrierPacket*)&s_ring_packets[ring_idx];
  __atomic_store_n(&pkt->header, (uint16_t)AQL_PACKET_TYPE_INVALID, __ATOMIC_RELEASE);
  pkt->reserved0 = 0;
  pkt->reserved1 = 0;
  pkt->dep_signal[0] = gate_signal_handle;
  pkt->dep_signal[1] = 0;
  pkt->dep_signal[2] = 0;
  pkt->dep_signal[3] = 0;
  pkt->dep_signal[4] = 0;
  pkt->reserved2 = 0;
  pkt->completion_signal = 0;

  const uint16_t header = (uint16_t)((AQL_PACKET_TYPE_BARRIER_AND & 0x00FF) |
                                     AQL_HEADER_BARRIER_BIT |
                                     AQL_HEADER_SCACQUIRE_SYSTEM |
                                     AQL_HEADER_SCRELEASE_SYSTEM);
  mf_kfd_aql_publish(pkt, header);
  s_fn.signal_store_screlease(s_hsa_queue->doorbell_signal, (int64_t)index);

  const uint64_t barrier_ticket = index + 1U;
  if (s_signal_pool_count > 0) {
    const uint32_t slot = (uint32_t)((barrier_ticket - 1U) % s_signal_pool_count);
    __atomic_store_n(&s_signal_slots[slot].assigned_ticket, barrier_ticket, __ATOMIC_RELEASE);
    __atomic_store_n(&s_signal_slots[slot].completed_ticket, barrier_ticket, __ATOMIC_RELEASE);
  }
  uint64_t cur_sub = __atomic_load_n(&s_highest_submitted_ticket, __ATOMIC_ACQUIRE);
  while (barrier_ticket > cur_sub &&
         !__atomic_compare_exchange_n(&s_highest_submitted_ticket, &cur_sub, barrier_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  uint64_t cur_low = barrier_ticket;
  __atomic_compare_exchange_n(&s_lowest_uncompleted_ticket, &cur_low, barrier_ticket + 1U,
                              0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE);
  BARRIER_RETURN(0);
#undef BARRIER_RETURN
}

void mf_kfd_bridge_set_test_gpu_gate_hook(mf_kfd_gpu_gate_hook_t hook, void* user_data) {
  s_test_gpu_gate_hook = hook;
  s_test_gpu_gate_user_data = user_data;
}

uint64_t mf_kfd_bridge_session_id(void) {
  return __atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_lowest_uncompleted_ticket(void) {
  return __atomic_load_n(&s_lowest_uncompleted_ticket, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_highest_submitted_ticket(void) {
  return __atomic_load_n(&s_highest_submitted_ticket, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_set_sync_timeout_ms(uint32_t ms) {
  __atomic_store_n(&s_sync_timeout_ns, (uint64_t)ms * 1000000ULL, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_test_corrupt_signal_handle(uint32_t slot_idx, uint64_t handle) {
  if (slot_idx < MF_KFD_SIGNAL_POOL) {
    s_signal_slots[slot_idx].signal.handle = handle;
  }
}

uint64_t mf_kfd_bridge_test_get_signal_handle(uint32_t slot_idx) {
  if (slot_idx < MF_KFD_SIGNAL_POOL) {
    return s_signal_slots[slot_idx].signal.handle;
  }
  return 0;
}

void mf_kfd_bridge_test_set_signal_slot_tickets(uint32_t slot_idx, uint64_t assigned_ticket, uint64_t completed_ticket) {
  if (slot_idx < MF_KFD_SIGNAL_POOL) {
    __atomic_store_n(&s_signal_slots[slot_idx].assigned_ticket, assigned_ticket, __ATOMIC_RELEASE);
    __atomic_store_n(&s_signal_slots[slot_idx].completed_ticket, completed_ticket, __ATOMIC_RELEASE);
  }
}

void mf_kfd_bridge_test_set_signal_pool_count(uint32_t count) {
  s_signal_pool_count = count;
}

void mf_kfd_bridge_test_set_shutting_down(int shutting_down) {
  __atomic_store_n(&s_kfd_shutting_down, shutting_down, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_test_set_highest_submitted_ticket(uint64_t ticket) {
  __atomic_store_n(&s_highest_submitted_ticket, ticket, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_test_set_lowest_uncompleted_ticket(uint64_t ticket) {
  __atomic_store_n(&s_lowest_uncompleted_ticket, ticket, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_set_test_post_queue_reserve_hook(mf_kfd_post_queue_reserve_hook_t hook, void* user_data) {
  s_test_post_queue_reserve_hook = hook;
  s_test_post_queue_reserve_user_data = user_data;
}

void mf_kfd_bridge_set_test_producer_pause_hook(mf_kfd_producer_pause_hook_t hook, void* user_data) {
  s_test_producer_pause_hook = hook;
  s_test_producer_pause_user_data = user_data;
}

void mf_kfd_bridge_set_test_sync_pause_hook(mf_kfd_sync_pause_hook_t hook, void* user_data) {
  s_test_sync_pause_hook = hook;
  s_test_sync_pause_user_data = user_data;
}

uint32_t mf_kfd_bridge_active_syncs(void) {
  return __atomic_load_n(&s_active_syncs, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_set_test_init_pause_hook(mf_kfd_init_pause_hook_t hook, void* user_data) {
  s_test_init_pause_hook = hook;
  s_test_init_pause_user_data = user_data;
}

int mf_kfd_bridge_is_initializing(void) {
  return __atomic_load_n(&s_kfd_initializing, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_set_test_shutdown_wait_hook(mf_kfd_bridge_shutdown_wait_hook_t hook, void* user_data) {
  s_test_shutdown_wait_hook = hook;
  s_test_shutdown_wait_user_data = user_data;
}

int mf_kfd_bridge_is_shutdown_waiting(void) {
  return __atomic_load_n(&s_shutdown_at_drain_wait, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_inject_queue_destroy_failure(int enable) {
  s_inject_queue_destroy_failure = enable;
}

void mf_kfd_bridge_inject_sync_failure(int enable) {
  s_inject_sync_failure = enable;
}

void mf_kfd_bridge_set_producer_drain_timeout_ms(uint32_t ms) {
  __atomic_store_n(&s_producer_drain_timeout_ms, ms, __ATOMIC_RELEASE);
}

uint32_t mf_kfd_bridge_get_producer_drain_timeout_ms(void) {
  return __atomic_load_n(&s_producer_drain_timeout_ms, __ATOMIC_ACQUIRE);
}

int mf_kfd_bridge_test_has_reclaimed_resources(void) {
  return s_test_resources_reclaimed;
}

uint64_t mf_kfd_bridge_current_kernarg_offset(void) {
  return s_kernarg_offset;
}

uint32_t mf_kfd_bridge_active_producers(void) {
  return __atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE);
}

static hsa_executable_t s_executable = {0};
static hsa_executable_t s_extra_executable = {0};
static hsa_code_object_reader_t s_reader = {0};

#define MAX_CACHED_KERNELS 256
static KernelSymbolEntry s_kernel_cache[MAX_CACHED_KERNELS];
static size_t s_kernel_cache_count = 0;
static uint64_t s_mapping_epoch = 0;

int mf_kfd_bridge_is_active(void) {
  return __atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_generation(void) {
  return __atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE)
      ? __atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE) : 0;
}

static hsa_status_t bridge_find_cpu_agent_cb(hsa_agent_t agent, void* data) {
  hsa_agent_t* out = (hsa_agent_t*)data;
  hsa_device_type_t type = HSA_DEVICE_TYPE_GPU;
  if (s_fn.agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) == HSA_STATUS_SUCCESS &&
      type == HSA_DEVICE_TYPE_CPU) {
    *out = agent;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

typedef struct BridgeCoarseSearch {
  hsa_region_t first_coarse;
  hsa_region_t second_coarse;
} BridgeCoarseSearch;

static hsa_status_t bridge_find_coarse_cb(hsa_region_t region, void* data) {
  BridgeCoarseSearch* s = (BridgeCoarseSearch*)data;
  hsa_region_segment_t seg = HSA_REGION_SEGMENT_GROUP;
  if (s_fn.region_get_info(region, HSA_REGION_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS ||
      seg != HSA_REGION_SEGMENT_GLOBAL) {
    return HSA_STATUS_SUCCESS;
  }
  bool allowed = false;
  if (s_fn.region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &allowed) != HSA_STATUS_SUCCESS ||
      !allowed) {
    return HSA_STATUS_SUCCESS;
  }
  uint32_t flags = 0;
  if (s_fn.region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS ||
      !(flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED)) {
    return HSA_STATUS_SUCCESS;
  }
  if (!s->first_coarse.handle) {
    s->first_coarse = region;
  } else if (!s->second_coarse.handle) {
    s->second_coarse = region;
  }
  return HSA_STATUS_SUCCESS;
}

static int bridge_region_cpu_accessible(hsa_region_t region) {
  if (!region.handle || !s_cpu_agent.handle || !s_fn.agent_memory_pool_get_info) {
    return 0;
  }
  hsa_amd_memory_pool_t pool = {region.handle};
  hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  if (s_fn.agent_memory_pool_get_info(s_cpu_agent, pool,
                                      HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access) != HSA_STATUS_SUCCESS) {
    return 0;
  }
  return access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
}

int mf_kfd_bridge_init(const void* code, size_t code_size) {
  if ((!code && code_size) || (code && !code_size)) return -1;
  if (__atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0 ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_initializing, __ATOMIC_ACQUIRE)) {
    fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior producers still active or shutdown/init in progress\n");
    return -1;
  }

  pthread_mutex_lock(&s_lifecycle_mutex);

  if (__atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0 ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_initializing, __ATOMIC_ACQUIRE)) {
    fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior producers still active or shutdown/init in progress\n");
    pthread_mutex_unlock(&s_lifecycle_mutex);
    return -1;
  }

  __atomic_store_n(&s_kfd_initializing, 1, __ATOMIC_RELEASE);

  if (s_test_init_pause_hook) {
    s_test_init_pause_hook(s_test_init_pause_user_data);
  }

#define INIT_FAIL_RETURN(ret_val) do { \
  __atomic_store_n(&s_kfd_initializing, 0, __ATOMIC_RELEASE); \
  pthread_mutex_unlock(&s_lifecycle_mutex); \
  return (ret_val); \
} while (0)

  if (__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) &&
      !__atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) &&
      s_hsa_queue != NULL) {
    INIT_FAIL_RETURN(0);
  }

  /* Handle ownership of residual resources from prior failed teardown */
  if (s_hsa_queue != NULL || s_executable.handle != 0 || s_extra_executable.handle != 0 ||
      s_reader.handle != 0 || s_kernarg_cpu != NULL) {
    if (__atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0 ||
        __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE)) {
      fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior producers still active or shutdown in progress\n");
      INIT_FAIL_RETURN(-1);
    }
    __atomic_store_n(&s_kfd_active, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&s_queue_wedged, 0, __ATOMIC_RELEASE);
    if (internal_shutdown_locked() != 0) {
      fprintf(stderr, "mf_kfd_bridge_init: cannot reinitialize while prior resources cannot be drained\n");
      INIT_FAIL_RETURN(-1);
    }
  }

  if (__atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0 ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE)) {
    INIT_FAIL_RETURN(-1);
  }

  /* Check device permissions before loading library */
  int kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (kfd_fd < 0) {
    INIT_FAIL_RETURN(-1);
  }
  close(kfd_fd);

  if (!s_hsa_lib) {
    char rocm_candidate_so1[512];
    char rocm_candidate_so[512];
    const char* rocm_path = getenv("ROCM_PATH");
    if (!rocm_path || rocm_path[0] == '\0') {
      rocm_path = getenv("ROCM_HOME");
    }

    /* Try multiple DSO names for ROCm runtime */
    const char* lib_candidates[8];
    size_t n = 0;
    if (rocm_path && rocm_path[0] != '\0') {
      snprintf(rocm_candidate_so1, sizeof(rocm_candidate_so1), "%s/lib/libhsa-runtime64.so.1", rocm_path);
      lib_candidates[n++] = rocm_candidate_so1;
      snprintf(rocm_candidate_so, sizeof(rocm_candidate_so), "%s/lib/libhsa-runtime64.so", rocm_path);
      lib_candidates[n++] = rocm_candidate_so;
    }
    lib_candidates[n++] = "libhsa-runtime64.so.1";
    lib_candidates[n++] = "libhsa-runtime64.so";
    lib_candidates[n++] = "/opt/rocm/lib/libhsa-runtime64.so.1";
    lib_candidates[n++] = "/opt/rocm/lib/libhsa-runtime64.so";
    lib_candidates[n] = NULL;

    void* lib = NULL;
    for (size_t i = 0; lib_candidates[i] != NULL; ++i) {
      lib = dlopen(lib_candidates[i], RTLD_NOW | RTLD_LOCAL);
      if (lib != NULL) break;
    }
    if (!lib) {
      INIT_FAIL_RETURN(-1);
    }

    s_hsa_lib = lib;

    #define LOAD_SYM(name, field) \
      do { \
        *(void**)(&s_fn.field) = dlsym(s_hsa_lib, name); \
        if (!s_fn.field) { \
          dlclose(s_hsa_lib); \
          s_hsa_lib = NULL; \
          INIT_FAIL_RETURN(-1); \
        } \
      } while (0)

    LOAD_SYM("hsa_init", init);
    LOAD_SYM("hsa_shut_down", shut_down);
    LOAD_SYM("hsa_iterate_agents", iterate_agents);
    LOAD_SYM("hsa_agent_get_info", agent_get_info);
    LOAD_SYM("hsa_queue_create", queue_create);
    LOAD_SYM("hsa_queue_destroy", queue_destroy);
    LOAD_SYM("hsa_signal_create", signal_create);
    LOAD_SYM("hsa_signal_destroy", signal_destroy);
    LOAD_SYM("hsa_signal_load_scacquire", signal_load_scacquire);
    LOAD_SYM("hsa_signal_store_screlease", signal_store_screlease);
    LOAD_SYM("hsa_signal_wait_scacquire", signal_wait_scacquire);
    LOAD_SYM("hsa_amd_memory_lock", memory_lock);
    LOAD_SYM("hsa_amd_memory_unlock", memory_unlock);
    LOAD_SYM("hsa_agent_iterate_regions", agent_iterate_regions);
    LOAD_SYM("hsa_region_get_info", region_get_info);
    LOAD_SYM("hsa_memory_allocate", memory_allocate);
    LOAD_SYM("hsa_memory_free", memory_free);
    LOAD_SYM("hsa_code_object_reader_create_from_memory", code_object_reader_create_from_memory);
    LOAD_SYM("hsa_code_object_reader_destroy", code_object_reader_destroy);
    LOAD_SYM("hsa_executable_create_alt", executable_create_alt);
    LOAD_SYM("hsa_executable_destroy", executable_destroy);
    LOAD_SYM("hsa_executable_load_agent_code_object", executable_load_agent_code_object);
    LOAD_SYM("hsa_executable_freeze", executable_freeze);
    LOAD_SYM("hsa_executable_get_symbol_by_name", executable_get_symbol_by_name);
    LOAD_SYM("hsa_executable_symbol_get_info", executable_symbol_get_info);
    #undef LOAD_SYM
    *(void**)(&s_fn.agent_memory_pool_get_info) = dlsym(s_hsa_lib, "hsa_amd_agent_memory_pool_get_info");

    if (s_fn.init() != HSA_STATUS_SUCCESS) {
      dlclose(s_hsa_lib);
      s_hsa_lib = NULL;
      INIT_FAIL_RETURN(-1);
    }
  }

  /* Discover AMD GPU agent */
  s_gpu_agent.handle = 0;
  const mf_kfd_hsa_api api = shared_api();
  (void)mf_kfd_find_gpu(&api, &s_gpu_agent);
  if (s_gpu_agent.handle == 0) {
    fprintf(stderr, "DEBUG: s_gpu_agent.handle == 0\n");
    s_fn.shut_down();
    dlclose(s_hsa_lib);
    s_hsa_lib = NULL;
    INIT_FAIL_RETURN(-1);
  }

  s_cpu_agent.handle = 0;
  (void)s_fn.iterate_agents(bridge_find_cpu_agent_cb, &s_cpu_agent);

  s_host_region.handle = 0;
  s_host_fallback_region.handle = 0;
  s_fine_region.handle = 0;
  s_kernarg_region.handle = 0;
  mf_kfd_regions regions;
  (void)mf_kfd_find_regions(&api, s_gpu_agent, &regions);
  BridgeCoarseSearch coarse_search = {{0}, {0}};
  (void)s_fn.agent_iterate_regions(s_gpu_agent, bridge_find_coarse_cb, &coarse_search);
  const hsa_region_t gpu_coarse = bridge_region_cpu_accessible(coarse_search.first_coarse)
      ? coarse_search.first_coarse : (hsa_region_t){0};
  const hsa_region_t sys_coarse = bridge_region_cpu_accessible(coarse_search.second_coarse)
      ? coarse_search.second_coarse : (hsa_region_t){0};

  s_fine_region = regions.fine;
  const char* mem_region_env = getenv("MF_METAFLUX_MEM_REGION");
  if (mem_region_env && strcmp(mem_region_env, "fine") == 0) {
    s_host_region = regions.fine;
    s_host_fallback_region = (hsa_region_t){0};
  } else if (mem_region_env && strcmp(mem_region_env, "sys-coarse") == 0 && sys_coarse.handle) {
    s_host_region = sys_coarse;
    s_host_fallback_region = regions.fine;
  } else if (gpu_coarse.handle) {
    s_host_region = gpu_coarse;
    s_host_fallback_region = sys_coarse.handle ? sys_coarse : regions.fine;
  } else if (sys_coarse.handle) {
    s_host_region = sys_coarse;
    s_host_fallback_region = regions.fine;
  } else {
    s_host_region = regions.fine;
    s_host_fallback_region = (hsa_region_t){0};
  }
  s_kernarg_region = regions.fine_kernarg;
  __atomic_store_n(&s_need_system_acquire, 1, __ATOMIC_RELEASE);
  if (!s_host_region.handle || !s_kernarg_region.handle) {
    fprintf(stderr, "DEBUG: find_host_region failed\n");
    s_fn.shut_down();
    dlclose(s_hsa_lib);
    s_hsa_lib = NULL;
    INIT_FAIL_RETURN(-1);
  }

  /* Create hardware AQL queue with 1024 packets */
  hsa_queue_t* q = NULL;
  hsa_status_t q_status = s_fn.queue_create(
      s_gpu_agent, 1024, HSA_QUEUE_TYPE_MULTI, NULL, NULL, UINT32_MAX, UINT32_MAX, &q);
  if (q_status != HSA_STATUS_SUCCESS || q == NULL) {
    s_fn.shut_down();
    dlclose(s_hsa_lib);
    s_hsa_lib = NULL;
    INIT_FAIL_RETURN(-1);
  }

  s_hsa_queue = q;
  s_ring_packet_count = q->size;
  s_ring_packets = (AqlKernelDispatchPacket*)q->base_address;
  s_queue_hw = (AmdQueueHw*)q;
  {
    uint32_t cu_count = 0;
    if (s_fn.agent_get_info(s_gpu_agent,
                            (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT,
                            &cu_count) != HSA_STATUS_SUCCESS || cu_count == 0) {
      cu_count = (s_queue_hw && s_queue_hw->max_cu_id > 0) ? (s_queue_hw->max_cu_id + 1U) : 12U;
    }
    __atomic_store_n(&s_gpu_cu_count, cu_count, __ATOMIC_RELEASE);
  }

  /* Create completion signals in pool with explicit ticket tracking */
  for (uint32_t i = 0; i < MF_KFD_SIGNAL_POOL; ++i) {
    hsa_signal_t sig = {0};
    if (s_fn.signal_create(1, 0, NULL, &sig) != HSA_STATUS_SUCCESS) {
      s_signal_pool_count = i;
      break;
    }
    s_signal_slots[i].signal = sig;
    __atomic_store_n(&s_signal_slots[i].assigned_ticket, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&s_signal_slots[i].completed_ticket, 0, __ATOMIC_RELAXED);
    s_signal_pool_count = i + 1U;
  }
  if (s_signal_pool_count == 0) {
    __atomic_store_n(&s_kfd_active, 1, __ATOMIC_RELEASE);
    internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }
  __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_queue_wedged, 0, __ATOMIC_RELEASE);
  s_test_resources_reclaimed = 0;
  __atomic_store_n(&s_kernarg_in_flight_allocations, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_dispatch_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_highest_submitted_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_last_doorbell_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_lowest_uncompleted_ticket, 1, __ATOMIC_RELAXED);
  s_kernel_cache_count = 0;
  if (s_fn.signal_create(1, 0, NULL, &s_completion_signal) != HSA_STATUS_SUCCESS) {
    __atomic_store_n(&s_kfd_active, 1, __ATOMIC_RELEASE);
    internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }

  /* Allocate the argument ring from the runtime's coherent kernarg region. */
  if (s_fn.memory_allocate(s_kernarg_region, (size_t)KFD_KERNARG_RING_SIZE,
                           &s_kernarg_cpu) != HSA_STATUS_SUCCESS || s_kernarg_cpu == NULL) {
    __atomic_store_n(&s_kfd_active, 1, __ATOMIC_RELEASE);
    internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }
  memset(s_kernarg_cpu, 0, (size_t)KFD_KERNARG_RING_SIZE);
  s_kernarg_gpu_va = (uint64_t)(uintptr_t)s_kernarg_cpu;

  /* Load the caller-supplied opaque code object. */
  if (code_size > 0) {
    mf_kfd_code_object object;
    const hsa_status_t status = mf_kfd_code_open(&api, s_gpu_agent,
        code, code_size, &object);
    s_reader = object.reader;
    s_executable = object.executable;
    if (status != HSA_STATUS_SUCCESS) {
      __atomic_store_n(&s_kfd_active, 1, __ATOMIC_RELEASE);
      (void)internal_shutdown_locked();
      INIT_FAIL_RETURN(-1);
    }
  }

  /* Ensure no producers entered during initialization */
  if (__atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0) {
    internal_shutdown_locked();
    INIT_FAIL_RETURN(-1);
  }

  __atomic_fetch_add(&s_kfd_session_id, 1U, __ATOMIC_RELEASE);
  __atomic_fetch_add(&s_mapping_epoch, 1U, __ATOMIC_RELEASE);
  __atomic_store_n(&s_kfd_active, 1, __ATOMIC_RELEASE);
  __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_kfd_initializing, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_queue_wedged, 0, __ATOMIC_RELEASE);
  pthread_mutex_unlock(&s_lifecycle_mutex);
  return 0;
#undef INIT_FAIL_RETURN
}

/* Replaceable supplementary opaque code, fenced before replacement. */
int mf_kfd_bridge_load_extra_code_object(const char* path) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || path == NULL) {
    return -1;
  }
  FILE* stream = fopen(path, "rb");
  if (stream == NULL) {
    return -1;
  }
  if (fseek(stream, 0, SEEK_END) != 0) {
    fclose(stream);
    return -1;
  }
  const long size = ftell(stream);
  if (size <= 0) {
    fclose(stream);
    return -1;
  }
  rewind(stream);
  void* image = malloc((size_t)size);
  if (image == NULL) {
    fclose(stream);
    return -1;
  }
  const size_t read_bytes = fread(image, 1, (size_t)size, stream);
  fclose(stream);
  if (read_bytes != (size_t)size) {
    free(image);
    return -1;
  }

  const mf_kfd_hsa_api api = shared_api();
  mf_kfd_code_object object;
  hsa_status_t status = mf_kfd_code_open(&api, s_gpu_agent, image, (size_t)size, &object);
  if (status == HSA_STATUS_SUCCESS && s_extra_executable.handle && mf_kfd_bridge_sync() != 0) {
    mf_kfd_code_close(&api, &object);
    status = HSA_STATUS_ERROR;
  }
  if (status == HSA_STATUS_SUCCESS) {
    if (s_extra_executable.handle) s_fn.executable_destroy(s_extra_executable);
    s_extra_executable = object.executable;
    s_kernel_cache_count = 0;
    (void)s_fn.code_object_reader_destroy(object.reader);
  }
  free(image);
  return status == HSA_STATUS_SUCCESS ? 0 : -1;
}

static void release_host_ranges(void);

static int internal_shutdown_locked(void) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE)) return 0;
  __atomic_store_n(&s_kfd_shutting_down, 1, __ATOMIC_SEQ_CST);

  /* Drain any in-flight producers currently in launch_kernel */
  int producers_drained = 1;
  pthread_mutex_lock(&s_producer_mutex);
  if (__atomic_load_n(&s_active_producers, __ATOMIC_SEQ_CST) > 0) {
    __atomic_store_n(&s_shutdown_at_drain_wait, 1, __ATOMIC_RELEASE);
    if (s_test_shutdown_wait_hook) {
      s_test_shutdown_wait_hook(s_test_shutdown_wait_user_data);
    }
    uint32_t timeout_ms = __atomic_load_n(&s_producer_drain_timeout_ms, __ATOMIC_ACQUIRE);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
      ts.tv_sec += 1;
      ts.tv_nsec -= 1000000000L;
    }
    while (__atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0) {
      int rc = pthread_cond_timedwait(&s_producer_cond, &s_producer_mutex, &ts);
      if (rc == ETIMEDOUT && __atomic_load_n(&s_active_producers, __ATOMIC_ACQUIRE) > 0) {
        producers_drained = 0;
        break;
      }
    }
    __atomic_store_n(&s_shutdown_at_drain_wait, 0, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&s_producer_mutex);

  if (!producers_drained) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: in-flight producers failed to drain, retaining all resources\n");
    __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
    s_test_resources_reclaimed = 0;
    __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* Drain in-flight external sync callers before destroying queue or freeing signals */
  int syncs_drained = 1;
  pthread_mutex_lock(&s_sync_drain_mutex);
  if (__atomic_load_n(&s_active_syncs, __ATOMIC_SEQ_CST) > 0) {
    __atomic_store_n(&s_shutdown_at_drain_wait, 1, __ATOMIC_RELEASE);
    if (s_test_shutdown_wait_hook) {
      s_test_shutdown_wait_hook(s_test_shutdown_wait_user_data);
    }
    uint32_t timeout_ms = __atomic_load_n(&s_producer_drain_timeout_ms, __ATOMIC_ACQUIRE);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
      ts.tv_sec += 1;
      ts.tv_nsec -= 1000000000L;
    }
    while (__atomic_load_n(&s_active_syncs, __ATOMIC_ACQUIRE) > 0) {
      int rc = pthread_cond_timedwait(&s_sync_cond, &s_sync_drain_mutex, &ts);
      if (rc == ETIMEDOUT && __atomic_load_n(&s_active_syncs, __ATOMIC_ACQUIRE) > 0) {
        syncs_drained = 0;
        break;
      }
    }
    __atomic_store_n(&s_shutdown_at_drain_wait, 0, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&s_sync_drain_mutex);

  if (!syncs_drained) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: in-flight syncs failed to drain, retaining all resources\n");
    __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
    s_test_resources_reclaimed = 0;
    __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* Drain any remaining in-flight dispatch before destroying queue or freeing resources.
   * Explicitly check the return value; do not discard! */
  int sync_rc = 0;
  if (s_inject_sync_failure) {
    sync_rc = -1;
  } else {
    const uint64_t target = __atomic_load_n(&s_highest_submitted_ticket, __ATOMIC_ACQUIRE);
    sync_rc = internal_sync_ticket_locked(target);
  }

  const int gpu_drained = (sync_rc==0 && !__atomic_load_n(&s_queue_wedged,__ATOMIC_ACQUIRE));
  if (!gpu_drained) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: teardown failed (producers_drained=%d, gpu_drained=%d, queue_destroy_ok=1); retaining resources\n",
            producers_drained, gpu_drained);
    __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
    s_test_resources_reclaimed = 0;
    __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* Retire the queue before releasing code, arguments or completion signals. */
  int queue_destroy_ok = 1;
  if (s_inject_queue_destroy_failure) {
    queue_destroy_ok = 0;
  } else if (s_hsa_queue != NULL && s_fn.queue_destroy) {
    hsa_status_t qst = s_fn.queue_destroy(s_hsa_queue);
    if (qst != HSA_STATUS_SUCCESS) {
      queue_destroy_ok = 0;
    } else {
      s_hsa_queue = NULL;
      s_queue_hw = NULL;
      s_ring_packets = NULL;
    }
  }

  if (!queue_destroy_ok) {
    fprintf(stderr, "mf_kfd_bridge_shutdown: teardown failed (producers_drained=%d, gpu_drained=%d, queue_destroy_ok=%d); retaining resources\n",
            producers_drained, gpu_drained, queue_destroy_ok);
    __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
    s_test_resources_reclaimed = 0;
    __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);
    return -1;
  }

  /* All drained and queue destroyed cleanly: reclaim all remaining resources */
  s_ring_packet_count = 0;

  if (s_executable.handle != 0 && s_fn.executable_destroy) {
    s_fn.executable_destroy(s_executable);
    s_executable.handle = 0;
  }
  if (s_extra_executable.handle != 0 && s_fn.executable_destroy) {
    s_fn.executable_destroy(s_extra_executable);
    s_extra_executable.handle = 0;
  }
  if (s_reader.handle != 0 && s_fn.code_object_reader_destroy) {
    s_fn.code_object_reader_destroy(s_reader);
    s_reader.handle = 0;
  }

  if (s_kernarg_cpu != NULL && s_fn.memory_free) {
    s_fn.memory_free(s_kernarg_cpu);
    s_kernarg_cpu = NULL;
    s_kernarg_gpu_va = 0;
  }
  pthread_mutex_lock(&s_sync_mutex);
  if (s_fn.signal_destroy) {
    for (uint32_t i = 0; i < s_signal_pool_count; ++i) {
      if (s_signal_slots[i].signal.handle != 0) {
        s_fn.signal_destroy(s_signal_slots[i].signal);
        s_signal_slots[i].signal.handle = 0;
      }
      __atomic_store_n(&s_signal_slots[i].assigned_ticket, 0, __ATOMIC_RELAXED);
      __atomic_store_n(&s_signal_slots[i].completed_ticket, 0, __ATOMIC_RELAXED);
    }
    s_signal_pool_count = 0;
  }
  if (s_completion_signal.handle != 0 && s_fn.signal_destroy) {
    s_fn.signal_destroy(s_completion_signal);
    s_completion_signal.handle = 0;
  }
  pthread_mutex_unlock(&s_sync_mutex);
  release_host_ranges();
  s_test_resources_reclaimed = 1;
  __atomic_store_n(&s_queue_wedged, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_kfd_active, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_kfd_shutting_down, 0, __ATOMIC_RELEASE);

  s_kernel_cache_count = 0;
  s_kernarg_offset = 0;
  __atomic_store_n(&s_kernarg_in_flight_allocations, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_dispatch_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_highest_submitted_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_last_doorbell_ticket, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_lowest_uncompleted_ticket, 1, __ATOMIC_RELAXED);
  s_host_region.handle = 0;
  s_host_fallback_region.handle = 0;
  s_fine_region.handle = 0;
  s_kernarg_region.handle = 0;
  s_cpu_agent.handle = 0;
  __atomic_store_n(&s_gpu_cu_count, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&s_need_system_acquire, 0, __ATOMIC_RELAXED);
  return 0;
}

int mf_kfd_bridge_shutdown(void) {
  pthread_mutex_lock(&s_lifecycle_mutex);
  int rc = internal_shutdown_locked();
  pthread_mutex_unlock(&s_lifecycle_mutex);
  return rc;
}

typedef struct OwnedAllocation {
  void* cpu;
  size_t span;
  uint64_t gpu;
} OwnedAllocation;
#define MAX_OWNED_ALLOCATIONS 1024U
static OwnedAllocation s_owned[MAX_OWNED_ALLOCATIONS];
static size_t s_owned_count;

typedef struct {
  char* base;
  size_t bytes;
} BridgeZeroSlice;

static void* bridge_zero_worker(void* arg) {
  BridgeZeroSlice* slice = (BridgeZeroSlice*)arg;
  memset(slice->base, 0, slice->bytes);
  return NULL;
}

static void bridge_parallel_zero(void* ptr, size_t bytes) {
  enum { MAX_ZERO_THREADS = 8U };
  const size_t min_parallel_bytes = 64ULL * 1024ULL * 1024ULL;
  if (bytes < min_parallel_bytes) {
    memset(ptr, 0, bytes);
    return;
  }
  long online = sysconf(_SC_NPROCESSORS_ONLN);
  uint32_t n_threads = (online > 1) ? (uint32_t)online : 1U;
  if (n_threads > MAX_ZERO_THREADS) n_threads = MAX_ZERO_THREADS;
  /* Align per-thread chunks to 2 MiB boundaries so THP page faults stay uncontended. */
  const size_t chunk_align = 2ULL * 1024ULL * 1024ULL;
  const size_t raw_chunk = (bytes + n_threads - 1U) / n_threads;
  const size_t chunk = (raw_chunk + chunk_align - 1U) & ~(chunk_align - 1U);
  BridgeZeroSlice slices[MAX_ZERO_THREADS];
  pthread_t tids[MAX_ZERO_THREADS];
  uint32_t active = 0U;
  size_t off = 0;
  for (uint32_t i = 0; i < n_threads && off < bytes; ++i) {
    const size_t len = (off + chunk < bytes) ? chunk : (bytes - off);
    slices[active].base = (char*)ptr + off;
    slices[active].bytes = len;
    off += len;
    ++active;
  }
  if (active <= 1U) {
    memset(ptr, 0, bytes);
    return;
  }
  for (uint32_t i = 1U; i < active; ++i) {
    if (pthread_create(&tids[i], NULL, bridge_zero_worker, &slices[i]) != 0) {
      tids[i] = (pthread_t)0;
      memset(slices[i].base, 0, slices[i].bytes);
    }
  }
  memset(slices[0].base, 0, slices[0].bytes);
  for (uint32_t i = 1U; i < active; ++i) {
    if (tids[i]) {
      (void)pthread_join(tids[i], NULL);
    }
  }
}

static int bridge_alloc_locked_ex(size_t bytes, int clear, void** out_cpu_ptr, uint64_t* out_gpu_va) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || bytes == 0 || bytes > SIZE_MAX - 4095U ||
      s_owned_count == MAX_OWNED_ALLOCATIONS || out_cpu_ptr == NULL || out_gpu_va == NULL) {
    return -1;
  }
  const size_t aligned_bytes = (bytes + (size_t)4095U) & ~(size_t)4095U;
  void* cpu_ptr = NULL;
  const mf_kfd_hsa_api api = shared_api();
  if (!s_host_region.handle || s_fn.memory_allocate == NULL) return -1;
  hsa_status_t st = mf_kfd_allocate(&api, s_host_region, aligned_bytes, 0, &cpu_ptr);
  if (st != HSA_STATUS_SUCCESS && s_host_fallback_region.handle &&
      s_host_fallback_region.handle != s_host_region.handle) {
    st = mf_kfd_allocate(&api, s_host_fallback_region, aligned_bytes, 0, &cpu_ptr);
  }
  if (st != HSA_STATUS_SUCCESS && s_fine_region.handle &&
      s_fine_region.handle != s_host_region.handle &&
      s_fine_region.handle != s_host_fallback_region.handle) {
    st = mf_kfd_allocate(&api, s_fine_region, aligned_bytes, 0, &cpu_ptr);
  }
  if (st != HSA_STATUS_SUCCESS) return -1;
#ifdef MADV_HUGEPAGE
  if (aligned_bytes >= (2U * 1024U * 1024U)) {
    (void)madvise(cpu_ptr, aligned_bytes, MADV_HUGEPAGE);
  }
#endif
  if (clear) {
    bridge_parallel_zero(cpu_ptr, aligned_bytes);
  }
  void* locked_gpu_va = cpu_ptr;
  *out_cpu_ptr = cpu_ptr;
  *out_gpu_va = (uint64_t)(uintptr_t)locked_gpu_va;
  s_owned[s_owned_count++] = (OwnedAllocation){cpu_ptr, aligned_bytes, *out_gpu_va};
  __atomic_fetch_add(&s_mapping_epoch, 1U, __ATOMIC_RELEASE);
  __atomic_store_n(&s_need_system_acquire, 1, __ATOMIC_RELEASE);
  return 0;
}

static int bridge_alloc_locked(size_t bytes, void** out_cpu_ptr, uint64_t* out_gpu_va) {
  return bridge_alloc_locked_ex(bytes, 1, out_cpu_ptr, out_gpu_va);
}


/* ------------------------------------------------------------------------- *
 * Host range registration.
 *
 * A client's tensors are ordinary host allocations, which the device cannot
 * read: dispatching an operator over them faults the queue unless the range is
 * pinned and mapped first. Registration pins the covering pages once and caches
 * the resulting device address by (pointer, length), because the same tensor is
 * reused across every graph execution.
 * ------------------------------------------------------------------------- */
typedef struct RegisteredRange {
  void* host_ptr;   /* the caller's pointer, the cache key */
  void* lock_base;  /* the page-aligned base that was locked */
  size_t locked_span; /* the page-aligned span that was locked */
  uint64_t gpu_base; /* the device address of lock_base */
} RegisteredRange;

#define MAX_REGISTERED_RANGES 1024
static RegisteredRange s_registered[MAX_REGISTERED_RANGES];
static size_t s_registered_count = 0;
#define MAX_FRESH_LOCKS 64U
static void* s_fresh_lock_bases[MAX_FRESH_LOCKS];
static size_t s_fresh_lock_count;

static void release_host_ranges(void) {
  __atomic_fetch_add(&s_mapping_epoch, 1U, __ATOMIC_RELEASE);
  mf_kfd_bridge_release_fresh();
  for (size_t i = 0; i < s_registered_count; ++i) {
    (void)s_fn.memory_unlock(s_registered[i].lock_base);
  }
  s_registered_count = 0;
  for (size_t i = 0; i < s_owned_count; ++i) {
    (void)s_fn.memory_free(s_owned[i].cpu);
  }
  s_owned_count = 0;
}

/* Diagnostic: locks the range without consulting or updating the cache. Used
 * to distinguish a stale cached device address from a kernel fault: if results
 * become correct under fresh locks every time, the cached mapping - not the
 * kernel - was what went stale. */
int mf_kfd_bridge_lock_fresh(void* ptr, size_t bytes, uint64_t* out_gpu_va) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || ptr == NULL || bytes == 0 || out_gpu_va == NULL) {
    return -1;
  }
  /* Allocated tensors already have a mapping owned by their backing buffer.
   * A temporary view must not relock or unlock that owner during attention. */
  const uintptr_t raw = (uintptr_t)ptr;
  for (size_t i = 0; i < s_owned_count; ++i) {
    const uintptr_t owner = (uintptr_t)s_owned[i].cpu;
    if (raw >= owner && raw - owner < s_owned[i].span) {
      const size_t offset = raw - owner;
      if (bytes > s_owned[i].span - offset) return -1;
      *out_gpu_va = s_owned[i].gpu + offset;
      return 0;
    }
  }
  const size_t page = 4096U;
  const uintptr_t base = raw & ~(uintptr_t)(page - 1U);
  const size_t offset = (size_t)(raw - base);
  if (bytes > SIZE_MAX - offset - (page - 1U)) return -1;
  const size_t span = ((offset + bytes + page - 1U) / page) * page;
  volatile const char* fresh_touch = (volatile const char*)base;
  for (size_t off = 0; off < span; off += page) {
    (void)fresh_touch[off];
  }
  void* locked = NULL;
  if (s_fn.memory_lock((void*)base, span, &s_gpu_agent, 1, &locked) != HSA_STATUS_SUCCESS ||
      locked == NULL) {
    return -1;
  }
  if (s_fresh_lock_count == MAX_FRESH_LOCKS) {
    (void)s_fn.memory_unlock((void*)base);
    return -1;
  }
  s_fresh_lock_bases[s_fresh_lock_count++] = (void*)base;
  *out_gpu_va = (uint64_t)(uintptr_t)locked + offset;
  return 0;
}

void mf_kfd_bridge_release_fresh(void) {
  if (s_fn.memory_unlock == NULL) {
    s_fresh_lock_count = 0;
    return;
  }
  for (size_t i = 0; i < s_fresh_lock_count; ++i) {
    (void)s_fn.memory_unlock(s_fresh_lock_bases[i]);
  }
  s_fresh_lock_count = 0;
}

static int bridge_register_host_range_locked(void* ptr, size_t bytes, uint64_t* out_gpu_va,
                                             uintptr_t* out_host_base, size_t* out_span,
                                             uint64_t* out_gpu_base) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || ptr == NULL || bytes == 0 || out_gpu_va == NULL) {
    return -1;
  }

  /* Tensor views inside a bridge allocation already have one live mapping.
   * Relocking their overlapping pages creates registrations whose later growth
   * can unlock storage still referenced by other tensors. */
  for (size_t i = 0; i < s_owned_count; ++i) {
    const uintptr_t base = (uintptr_t)s_owned[i].cpu;
    const uintptr_t raw = (uintptr_t)ptr;
    if (raw >= base && raw - base < s_owned[i].span) {
      const size_t offset = raw - base;
      if (bytes > s_owned[i].span - offset) return -1;
      *out_gpu_va = s_owned[i].gpu + offset;
      if (out_host_base) *out_host_base = base;
      if (out_span) *out_span = s_owned[i].span;
      if (out_gpu_base) *out_gpu_base = s_owned[i].gpu;
      return 0;
    }
  }

  /* A growing tensor - a key/value cache is the everyday case - must not lock
   * its pages again on every growth: the ranges overlap, so repeated locks pile
   * up driver mappings that are never released, and long generations have
   * observed that pressure turning into silent device faults. The cache is
   * therefore keyed by the pointer alone and grows in place: a request that fits
   * inside an already-locked span reuses it, a larger one releases that span and
   * locks the bigger range once. */
  const size_t page = 4096U;
  const uintptr_t raw = (uintptr_t)ptr;
  const uintptr_t base = raw & ~(uintptr_t)(page - 1U);
  const size_t offset = (size_t)(raw - base);
  /* Check if [raw, raw + bytes] is enclosed within an existing locked range */
  for (size_t i = 0; i < s_registered_count; ++i) {
    const uintptr_t reg_base = (uintptr_t)s_registered[i].lock_base;
    const uintptr_t reg_end = reg_base + s_registered[i].locked_span;
    if (raw >= reg_base && (raw + bytes) <= reg_end) {
      const size_t off = (size_t)(raw - reg_base);
      *out_gpu_va = s_registered[i].gpu_base + off;
      if (out_host_base) *out_host_base = reg_base;
      if (out_span) *out_span = s_registered[i].locked_span;
      if (out_gpu_base) *out_gpu_base = s_registered[i].gpu_base;
      return 0;
    }
  }

  const size_t span = ((offset + bytes + page - 1U) / page) * page;

  for (size_t i = 0; i < s_registered_count; ++i) {
    if (s_registered[i].host_ptr == ptr) {
      if (offset + bytes <= s_registered[i].locked_span) {
        *out_gpu_va = s_registered[i].gpu_base + offset;
        if (out_host_base) *out_host_base = (uintptr_t)s_registered[i].lock_base;
        if (out_span) *out_span = s_registered[i].locked_span;
        if (out_gpu_base) *out_gpu_base = s_registered[i].gpu_base;
        return 0;
      }
      /* Regrow without unlocking existing pages to ensure live GPU mappings remain stable */
      void* regrown = NULL;
      if (s_fn.memory_lock((void*)base, span, &s_gpu_agent, 1, &regrown) != HSA_STATUS_SUCCESS ||
          regrown == NULL) {
        return -1;
      }
      s_registered[i].lock_base = (void*)base;
      s_registered[i].locked_span = span;
      s_registered[i].gpu_base = (uint64_t)(uintptr_t)regrown;
      __atomic_fetch_add(&s_mapping_epoch, 1U, __ATOMIC_RELEASE);
      *out_gpu_va = (uint64_t)(uintptr_t)regrown + offset;
      if (out_host_base) *out_host_base = base;
      if (out_span) *out_span = span;
      if (out_gpu_base) *out_gpu_base = s_registered[i].gpu_base;
      return 0;
    }
  }
  if (s_registered_count >= MAX_REGISTERED_RANGES) {
    return -1;
  }

  void* locked_gpu_va = NULL;
  if (s_fn.memory_lock((void*)base, span, &s_gpu_agent, 1, &locked_gpu_va) != HSA_STATUS_SUCCESS ||
      locked_gpu_va == NULL) {
    return -1;
  }

  s_registered[s_registered_count].host_ptr = ptr;
  s_registered[s_registered_count].lock_base = (void*)base;
  s_registered[s_registered_count].locked_span = span;
  s_registered[s_registered_count].gpu_base = (uint64_t)(uintptr_t)locked_gpu_va;
  s_registered_count++;
  *out_gpu_va = (uint64_t)(uintptr_t)locked_gpu_va + offset;
  if (out_host_base) *out_host_base = base;
  if (out_span) *out_span = span;
  if (out_gpu_base) *out_gpu_base = (uint64_t)(uintptr_t)locked_gpu_va;
  return 0;
}

static int bridge_free_locked(void* cpu_ptr, size_t bytes) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || cpu_ptr == NULL || bytes == 0 || bytes > SIZE_MAX - 4095U) {
    return -1;
  }
  const size_t aligned_bytes = (bytes + (size_t)4095U) & ~(size_t)4095U;
  size_t owner = s_owned_count;
  for (size_t i = 0; i < s_owned_count; ++i) {
    if (s_owned[i].cpu == cpu_ptr && s_owned[i].span == aligned_bytes) {
      owner = i;
      break;
    }
  }
  if (owner == s_owned_count) return -1;
  /* Retire physical memory only after registered producers and submitted work
   * have released it. On failure the execution owner retains the allocation. */
  if (__atomic_load_n(&s_active_producers,__ATOMIC_ACQUIRE) ||
      internal_sync_ticket_locked(__atomic_load_n(&s_highest_submitted_ticket,__ATOMIC_ACQUIRE)))
    return -1;


  /* Drop every registration that points into the range being freed. The
   * allocator reuses a just-unmapped address immediately, so a stale entry would
   * hand a later tensor at the same pointer the old, now-unlocked device
   * address: kernels would then read and write through a dead mapping, measured
   * as an abruptly corrupt forward pass that poisons the rest of a conversation,
   * or as a silent stall when the fault lands on an instruction fetch. */
  size_t out = 0;
  for (size_t i = 0; i < s_registered_count; ++i) {
    const uintptr_t range_begin = (uintptr_t)cpu_ptr;
    const uintptr_t range_end = range_begin + aligned_bytes;
    const uintptr_t entry_begin = (uintptr_t)s_registered[i].lock_base;
    const uintptr_t entry_end = entry_begin + s_registered[i].locked_span;
    const bool inside = entry_begin < range_end && range_begin < entry_end;
    if (!inside) {
      s_registered[out++] = s_registered[i];
    }
  }
  s_registered_count = out;

  if (s_fn.memory_free(cpu_ptr) != HSA_STATUS_SUCCESS) return -1;
  s_owned[owner] = s_owned[--s_owned_count];
  __atomic_fetch_add(&s_mapping_epoch, 1U, __ATOMIC_RELEASE);
  return 0;
}

static int resolve_kernel_symbol(const char* symbol_name, hsa_executable_symbol_t* out_symbol) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || symbol_name == NULL || s_executable.handle == 0 || out_symbol == NULL) {
    return -1;
  }

  const char* target_name = symbol_name;

  char kd_name[256];
  if (strstr(target_name, ".kd") == NULL) {
    (void)snprintf(kd_name, sizeof(kd_name), "%s.kd", target_name);
  } else {
    (void)snprintf(kd_name, sizeof(kd_name), "%s", target_name);
  }

  hsa_status_t st = s_fn.executable_get_symbol_by_name(s_executable, kd_name, &s_gpu_agent, out_symbol);
  if (st != HSA_STATUS_SUCCESS) {
    st = s_fn.executable_get_symbol_by_name(s_executable, target_name, &s_gpu_agent, out_symbol);
  }
  if (st != HSA_STATUS_SUCCESS && target_name != symbol_name) {
    st = s_fn.executable_get_symbol_by_name(s_executable, symbol_name, &s_gpu_agent, out_symbol);
  }
  if (st != HSA_STATUS_SUCCESS && s_extra_executable.handle != 0) {
    st = s_fn.executable_get_symbol_by_name(s_extra_executable, kd_name, &s_gpu_agent, out_symbol);
    if (st != HSA_STATUS_SUCCESS) {
      st = s_fn.executable_get_symbol_by_name(s_extra_executable, target_name, &s_gpu_agent, out_symbol);
    }
  }
  return st == HSA_STATUS_SUCCESS ? 0 : -1;
}

uint64_t mf_kfd_bridge_get_kernel_object(const char* symbol_name) {
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || symbol_name == NULL || s_executable.handle == 0) {
    return 0;
  }
  /* Check cache first */
  for (size_t i = 0; i < s_kernel_cache_count; ++i) {
    if (s_kernel_cache[i].name == symbol_name || strcmp(s_kernel_cache[i].name, symbol_name) == 0) {
      return s_kernel_cache[i].kernel_object;
    }
  }

  hsa_executable_symbol_t symbol = {0};
  if (resolve_kernel_symbol(symbol_name, &symbol) != 0) {
    return 0;
  }

  uint64_t kernel_object = 0;
  hsa_status_t st = s_fn.executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel_object);
  if (st != HSA_STATUS_SUCCESS || kernel_object == 0) {
    return 0;
  }

  uint32_t group_segment_size = 0;
  int has_lds = (s_fn.executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_segment_size) == HSA_STATUS_SUCCESS);

  if (s_kernel_cache_count < MAX_CACHED_KERNELS) {
    s_kernel_cache[s_kernel_cache_count].name = symbol_name;
    s_kernel_cache[s_kernel_cache_count].kernel_object = kernel_object;
    s_kernel_cache[s_kernel_cache_count].group_segment_size = group_segment_size;
    s_kernel_cache[s_kernel_cache_count].has_group_segment_size = has_lds;
    s_kernel_cache_count++;
  }

  return kernel_object;
}

uint32_t mf_kfd_bridge_get_kernel_group_segment_size(const char* symbol_name) {
  uint32_t size = 0;
  (void)mf_kfd_bridge_query_kernel_group_segment_size(symbol_name, &size);
  return size;
}

int mf_kfd_bridge_query_kernel_group_segment_size(const char* symbol_name, uint32_t* size) {
  if (!size || !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) || symbol_name == NULL || s_executable.handle == 0) {
    return -1;
  }
  for (size_t i = 0; i < s_kernel_cache_count; ++i) {
    if ((s_kernel_cache[i].name == symbol_name || strcmp(s_kernel_cache[i].name, symbol_name) == 0) &&
        s_kernel_cache[i].has_group_segment_size) {
      *size = s_kernel_cache[i].group_segment_size;
      return 0;
    }
  }
  hsa_executable_symbol_t symbol = {0};
  if (resolve_kernel_symbol(symbol_name, &symbol) != 0) return -1;
  uint32_t group_segment_size = 0;
  hsa_status_t st = s_fn.executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_segment_size);
  if (st != HSA_STATUS_SUCCESS) return -1;
  *size = group_segment_size;
  for (size_t i = 0; i < s_kernel_cache_count; ++i) {
    if (s_kernel_cache[i].name == symbol_name || strcmp(s_kernel_cache[i].name, symbol_name) == 0) {
      s_kernel_cache[i].group_segment_size = group_segment_size;
      s_kernel_cache[i].has_group_segment_size = 1;
      break;
    }
  }
  return 0;
}

uint64_t mf_kfd_bridge_launch_kernel(uint64_t kernel,const void* args,size_t bytes,
    uint32_t gx,uint32_t gy,uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,
    uint32_t lds,int wait) {
  return mf_kfd_bridge_launch_bound(0,kernel,args,bytes,gx,gy,gz,bx,by,bz,lds,wait);
}

uint64_t mf_kfd_bridge_launch_bound(uint64_t expected_generation,
    uint64_t kernel_object,
    const void* kernarg_data, size_t kernarg_size,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t block_x, uint16_t block_y, uint16_t block_z,
    uint32_t group_segment_size,
    int wait_completion) {
  return mf_kfd_bridge_launch_bound_flags(expected_generation, kernel_object,
      kernarg_data, kernarg_size, grid_x, grid_y, grid_z,
      block_x, block_y, block_z, group_segment_size, wait_completion, 0U);
}

uint64_t mf_kfd_bridge_launch_bound_flags(uint64_t expected_generation,
    uint64_t kernel_object,
    const void* kernarg_data, size_t kernarg_size,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t block_x, uint16_t block_y, uint16_t block_z,
    uint32_t group_segment_size,
    int wait_completion, uint32_t launch_flags) {
  /* Fast sanity and bounds validation before admission or registration */
  if (kernel_object == 0) return 0;
  if ((kernarg_data == NULL && kernarg_size > 0) ||
      (kernarg_data != NULL && kernarg_size == 0)) {
    return 0;
  }
  if (kernarg_size > SIZE_MAX - 15U) {
    return 0;
  }
  const uint64_t max_usable_karg = KFD_KERNARG_RING_SIZE - 4096U;
  const size_t aligned_karg = (kernarg_size + 15U) & ~15U;
  if (kernarg_size > max_usable_karg || aligned_karg > max_usable_karg) {
    return 0;
  }

  /* Step 1: Initial admission check & capture session ID */
  uint64_t my_session = __atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE);
  if ((expected_generation && expected_generation != my_session) || my_session == 0 ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_initializing, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_hsa_queue == NULL || s_queue_hw == NULL) {
    return 0;
  }

  /* Pre-admission pause hook: between initial admission pass and active producer registration */
  if (s_test_launch_pre_admission_pause_hook) {
    s_test_launch_pre_admission_pause_hook(s_test_launch_pre_admission_user_data);
  }

  /* Step 2: In-flight registration */
  __atomic_fetch_add(&s_active_producers, 1U, __ATOMIC_ACQ_REL);

#define LAUNCH_RETURN(ret_val) do { \
  if (__atomic_sub_fetch(&s_active_producers, 1U, __ATOMIC_SEQ_CST) == 0 && \
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_SEQ_CST)) { \
    pthread_mutex_lock(&s_producer_mutex); \
    pthread_cond_broadcast(&s_producer_cond); \
    pthread_mutex_unlock(&s_producer_mutex); \
  } \
  return (ret_val); \
} while (0)

  /* Step 3: Atomic re-verification of session identity & lifecycle under registration */
  if (__atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_initializing, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_hsa_queue == NULL || s_queue_hw == NULL) {
    LAUNCH_RETURN(0);
  }

  if (s_test_producer_pause_hook) {
    s_test_producer_pause_hook(s_test_producer_pause_user_data);
  }

  /* Step 1: Allocate slot in kernarg ring BEFORE reserving queue slot.
   * This completely prevents circular wait / deadlock: a thread waiting on
   * kernarg wrap never holds an unwritten hardware queue slot. */
  uint64_t karg_gpu_va = 0;
  const int has_kernarg = (kernarg_data != NULL && kernarg_size > 0 && s_kernarg_cpu != NULL);
  if (has_kernarg) {
    const uint64_t max_off = max_usable_karg;

    pthread_mutex_lock(&s_kernarg_mutex);
    if (s_kernarg_offset + aligned_karg > max_off) {
      /* Kernarg ring full: wait for all prior allocated dispatches to ring their doorbells,
       * then synchronize with the GPU before wrapping to offset 0.
       * All concurrent producers are held by s_kernarg_mutex so none can overwrite
       * the wrapped region until sync succeeds. */
      uint32_t drain_spins = 0;
      while (__atomic_load_n(&s_kernarg_in_flight_allocations, __ATOMIC_ACQUIRE) > 0) {
        if (++drain_spins > 50000000) {
          __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
          pthread_mutex_unlock(&s_kernarg_mutex);
          LAUNCH_RETURN(0);
        }
        if ((drain_spins & 0x7F) == 0) {
          sched_yield();
        } else {
          __builtin_ia32_pause();
        }
      }
      if (mf_kfd_bridge_sync() != 0) {
        __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&s_kernarg_mutex);
        LAUNCH_RETURN(0);
      }
      s_kernarg_offset = 0;
      __atomic_fetch_add(&s_kernarg_wrap_events, 1U, __ATOMIC_RELEASE);
    }
    const uint64_t off = s_kernarg_offset;
    s_kernarg_offset += aligned_karg;
    __atomic_fetch_add(&s_kernarg_total_allocated_bytes, (uint64_t)aligned_karg, __ATOMIC_RELEASE);
    karg_gpu_va = s_kernarg_gpu_va + off;
    __atomic_fetch_add(&s_kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&s_kernarg_mutex);
    memcpy((char*)s_kernarg_cpu + off, kernarg_data, kernarg_size);
  }

  uint64_t index = 0;
  if (!mf_kfd_aql_reserve(&s_queue_hw->write_dispatch_id, &s_queue_hw->read_dispatch_id,
                          s_ring_packet_count, 50000000, 128, &index)) {
    __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
    if (has_kernarg) __atomic_fetch_sub(&s_kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
    LAUNCH_RETURN(0);
  }
  const uint32_t slot = (uint32_t)(index % s_ring_packet_count);

  if (s_test_post_queue_reserve_hook) {
    s_test_post_queue_reserve_hook(index, s_test_post_queue_reserve_user_data);
  }

  /* Ticket is deterministically derived from index + 1U to guarantee
   * strict identical ordering between queue slots and signal tickets. */
  const uint64_t my_ticket = index + 1U;
  __atomic_store_n(&s_dispatch_ticket, my_ticket, __ATOMIC_RELEASE);

  const uint32_t wg_x = block_x > 0 ? (uint32_t)block_x : 1U;
  const uint32_t wg_y = block_y > 0 ? (uint32_t)block_y : 1U;
  const uint32_t wg_z = block_z > 0 ? (uint32_t)block_z : 1U;

  uint32_t aql_grid_x = grid_x > 0 ? grid_x : 1U;
  if (aql_grid_x < wg_x || (aql_grid_x % wg_x != 0)) {
    aql_grid_x *= wg_x;
  }
  uint32_t aql_grid_y = grid_y > 0 ? grid_y : 1U;
  if (block_y > 1 && (aql_grid_y < wg_y || (aql_grid_y % wg_y != 0))) {
    aql_grid_y *= wg_y;
  }
  uint32_t aql_grid_z = grid_z > 0 ? grid_z : 1U;
  if (block_z > 1 && (aql_grid_z < wg_z || (aql_grid_z % wg_z != 0))) {
    aql_grid_z *= wg_z;
  }

  AqlKernelDispatchPacket* pkt = &s_ring_packets[slot];
  mf_kfd_dispatch dispatch = {0};
  dispatch.kernel_object = kernel_object;
  dispatch.kernarg_address = karg_gpu_va;
  dispatch.grid[0] = aql_grid_x; dispatch.grid[1] = aql_grid_y; dispatch.grid[2] = aql_grid_z;
  dispatch.block[0] = (uint16_t)wg_x; dispatch.block[1] = (uint16_t)wg_y; dispatch.block[2] = (uint16_t)wg_z;
  dispatch.group_segment_size = group_segment_size;
  mf_kfd_aql_prepare(pkt, &dispatch);

  const uint32_t slot_idx = (uint32_t)((my_ticket - 1U) % s_signal_pool_count);
  const hsa_signal_t completion = s_signal_slots[slot_idx].signal;

  if (my_ticket > s_signal_pool_count) {
    const uint64_t prev_ticket = my_ticket - s_signal_pool_count;
    const uint64_t db_now = __atomic_load_n(&s_last_doorbell_ticket, __ATOMIC_ACQUIRE);
    if (prev_ticket > db_now) {
      s_fn.signal_store_screlease(s_hsa_queue->doorbell_signal, (int64_t)(prev_ticket - 1U));
      uint64_t cur_db = db_now;
      while (prev_ticket > cur_db &&
             !__atomic_compare_exchange_n(&s_last_doorbell_ticket, &cur_db, prev_ticket,
                                          0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
    }

    if (s_test_slot_wait_hook) {
      s_test_slot_wait_hook(my_ticket, prev_ticket, s_test_slot_wait_user_data);
    }

    /* Step 1: Wait until prev_ticket is genuinely assigned to this slot.
     * Prevents observing an unreset signal (value 0 from a 2-generations-prior dispatch)
     * as proof of prev_ticket completion. */
    uint32_t assign_spins = 0;
    while (__atomic_load_n(&s_signal_slots[slot_idx].assigned_ticket, __ATOMIC_ACQUIRE) < prev_ticket) {
      if (__atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) >= prev_ticket) {
        break;
      }
      if (++assign_spins > 20000000) {
        __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
        if (has_kernarg) {
          __atomic_fetch_sub(&s_kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
        }
        LAUNCH_RETURN(0);
      }
      if ((assign_spins & 0x7F) == 0) {
        sched_yield();
      } else {
        __builtin_ia32_pause();
      }
    }

    /* Step 2: Now that prev_ticket has reset the signal to 1 and assigned the slot,
     * wait for prev_ticket to genuinely finish execution on GPU. */
    uint32_t sig_spins = 0;
    while (__atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) < prev_ticket) {
      if (mf_kfd_completion_verified(1,completion.handle!=0,s_fn.signal_load_scacquire(completion))) {
        uint64_t cur_c = __atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
        while (prev_ticket > cur_c &&
               !__atomic_compare_exchange_n(&s_signal_slots[slot_idx].completed_ticket, &cur_c, prev_ticket,
                                            0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
        break;
      }
      if (++sig_spins > 100000) {
        const hsa_signal_value_t settled = shared_signal_wait(
            completion, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ULL, HSA_WAIT_STATE_ACTIVE);
        if (!mf_kfd_completion_verified(1,completion.handle!=0,settled)) {
          __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
          if (has_kernarg) {
            __atomic_fetch_sub(&s_kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
          }
          LAUNCH_RETURN(0);
        }
        uint64_t cur_c = __atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
        while (prev_ticket > cur_c &&
               !__atomic_compare_exchange_n(&s_signal_slots[slot_idx].completed_ticket, &cur_c, prev_ticket,
                                            0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
        break;
      }
      if ((sig_spins & 0x7F) == 0) {
        sched_yield();
      } else {
        __builtin_ia32_pause();
      }
    }
  }

  pkt->completion_signal = completion.handle;
  if (s_test_pre_assign_hook) {
    s_test_pre_assign_hook(my_ticket, s_test_pre_assign_user_data);
  }
  /* Reset the signal while the packet is still invalid, before publication. */
  s_fn.signal_store_screlease(completion, 1);
  /* Mark slot as assigned to my_ticket AFTER resetting the signal */
  __atomic_store_n(&s_signal_slots[slot_idx].assigned_ticket, my_ticket, __ATOMIC_RELEASE);

  uint16_t scope_bits = (launch_flags & MF_BACKEND_LAUNCH_AGENT_COHERENCE)
      ? (uint16_t)(AQL_HEADER_SCACQUIRE_AGENT | AQL_HEADER_SCRELEASE_AGENT)
      : (uint16_t)(AQL_HEADER_SCACQUIRE_SYSTEM | AQL_HEADER_SCRELEASE_SYSTEM);
  if (__atomic_load_n(&s_need_system_acquire, __ATOMIC_ACQUIRE) &&
      __atomic_exchange_n(&s_need_system_acquire, 0, __ATOMIC_ACQ_REL)) {
    scope_bits = (uint16_t)((scope_bits & ~(uint16_t)(3U << 9)) | AQL_HEADER_SCACQUIRE_SYSTEM);
  }
  const uint16_t barrier_bit = (launch_flags & MF_BACKEND_LAUNCH_NO_BARRIER)
      ? (uint16_t)0U
      : (uint16_t)AQL_HEADER_BARRIER_BIT;
  const uint16_t header = (uint16_t)((AQL_PACKET_TYPE_KERNEL_DISPATCH & 0x00FF) |
                                     barrier_bit |
                                     scope_bits);

  mf_kfd_aql_publish(pkt, header);

  /* Record highest submitted ticket BEFORE doorbell / releasing kernarg reservation. */
  uint64_t cur_sub = __atomic_load_n(&s_highest_submitted_ticket, __ATOMIC_ACQUIRE);
  while (my_ticket > cur_sub &&
         !__atomic_compare_exchange_n(&s_highest_submitted_ticket, &cur_sub, my_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}

  const uint64_t last_db = __atomic_load_n(&s_last_doorbell_ticket, __ATOMIC_ACQUIRE);
  const int defer_db = (launch_flags & MF_BACKEND_LAUNCH_DEFER_DOORBELL) != 0 &&
                       !wait_completion &&
                       last_db > 0 &&
                       (my_ticket > last_db) &&
                       ((my_ticket - last_db) < 16U);
  if (!defer_db) {
    /* Trigger MMIO doorbell write (0 syscalls). */
    s_fn.signal_store_screlease(s_hsa_queue->doorbell_signal, (int64_t)index);
    uint64_t cur_db = last_db;
    while (my_ticket > cur_db &&
           !__atomic_compare_exchange_n(&s_last_doorbell_ticket, &cur_db, my_ticket,
                                        0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  }

  /* This dispatch has recorded its ticket: release kernarg in-flight reservation */
  if (has_kernarg) {
    __atomic_fetch_sub(&s_kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
  }

  if (wait_completion) {
    if (mf_kfd_bridge_sync_ticket(my_ticket) != 0) {
      LAUNCH_RETURN(0);
    }
  }

  LAUNCH_RETURN(index + 1U);
#undef LAUNCH_RETURN
}

/* Internal ticket synchronization under s_sync_mutex.
 * Correctly increments s_total_completed_dispatches by newly completed dispatches. */
static int internal_sync_ticket_locked(uint64_t target) {
  return internal_sync_ticket_with_timeout(target,UINT64_MAX);
}
static int internal_sync_ticket_with_timeout(uint64_t target,uint64_t requested_timeout_ns) {
  if (__atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE)) {
    return -1;
  }
  if (target == 0) {
    return 0;
  }
  pthread_mutex_lock(&s_sync_mutex);
  if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_signal_pool_count == 0) {
    pthread_mutex_unlock(&s_sync_mutex);
    return -1;
  }
  uint64_t start = __atomic_load_n(&s_lowest_uncompleted_ticket, __ATOMIC_ACQUIRE);
  if (target < start) {
    pthread_mutex_unlock(&s_sync_mutex);
    return 0;
  }
  {
    const uint64_t sub_now = __atomic_load_n(&s_highest_submitted_ticket, __ATOMIC_ACQUIRE);
    const uint64_t db_now = __atomic_load_n(&s_last_doorbell_ticket, __ATOMIC_ACQUIRE);
    const uint64_t flush_target = sub_now > target ? sub_now : target;
    if (flush_target > db_now) {
      s_fn.signal_store_screlease(s_hsa_queue->doorbell_signal, (int64_t)(flush_target - 1U));
      uint64_t cur_db = db_now;
      while (flush_target > cur_db &&
             !__atomic_compare_exchange_n(&s_last_doorbell_ticket, &cur_db, flush_target,
                                          0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
    }
  }
  static int sync_wait_blocked = -1;
  if (sync_wait_blocked < 0) {
    const char* w = getenv("MF_KFD_SYNC_WAIT");
    sync_wait_blocked = (w && strcmp(w, "active") == 0) ? 0 : 1;
  }
  const hsa_wait_state_t wait_state =
      (sync_wait_blocked != 0 && !s_test_sync_device_wait_hook)
          ? HSA_WAIT_STATE_BLOCKED : HSA_WAIT_STATE_ACTIVE;
  if (target > start && !s_test_gpu_gate_hook && !s_test_sync_device_wait_hook &&
      s_signal_pool_count > 0) {
    const uint32_t tail_slot = (uint32_t)((target - 1U) % s_signal_pool_count);
    if (__atomic_load_n(&s_signal_slots[tail_slot].completed_ticket, __ATOMIC_ACQUIRE) < target) {
      uint32_t tail_assign_spins = 0;
      while (__atomic_load_n(&s_signal_slots[tail_slot].assigned_ticket, __ATOMIC_ACQUIRE) < target) {
        if (++tail_assign_spins > 20000000) {
          __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
          pthread_mutex_unlock(&s_sync_mutex);
          return -1;
        }
        if ((tail_assign_spins & 0x7F) == 0) {
          sched_yield();
        } else {
          __builtin_ia32_pause();
        }
      }
      if (__atomic_load_n(&s_signal_slots[tail_slot].completed_ticket, __ATOMIC_ACQUIRE) < target) {
        const hsa_signal_t tail_sig = s_signal_slots[tail_slot].signal;
        if (tail_sig.handle != 0 &&
            !mf_kfd_completion_verified(1, 1, s_fn.signal_load_scacquire(tail_sig))) {
          uint64_t wait_timeout = __atomic_load_n(&s_sync_timeout_ns, __ATOMIC_ACQUIRE);
          if (requested_timeout_ns < wait_timeout) wait_timeout = requested_timeout_ns;
          if (wait_timeout == 0) wait_timeout = 5000000000ULL;
          __atomic_store_n(&s_sync_at_device_wait, 1, __ATOMIC_RELEASE);
          hsa_signal_value_t val = shared_signal_wait(
              tail_sig, HSA_SIGNAL_CONDITION_LT, 1, wait_timeout, wait_state);
          __atomic_store_n(&s_sync_at_device_wait, 0, __ATOMIC_RELEASE);
          if (!mf_kfd_completion_verified(1, 1, val)) {
            __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&s_sync_mutex);
            return -1;
          }
        }
      }
    }
  }
  uint64_t newly_completed = 0;
  uint64_t lowest_cursor = start;
  for (uint64_t t = start; t <= target; ++t) {
    if (s_signal_pool_count == 0) {
      if (lowest_cursor > start) {
        __atomic_store_n(&s_lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
      }
      if (newly_completed > 0) {
        __atomic_fetch_add(&s_total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
      }
      pthread_mutex_unlock(&s_sync_mutex);
      return -1;
    }
    const uint32_t slot_idx = (uint32_t)((t - 1U) % s_signal_pool_count);
    if (__atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) >= t) {
      if (t == lowest_cursor) lowest_cursor = t + 1U;
      continue;
    }
    /* Wait until the thread owning ticket t has actually claimed the slot and reset the signal.
     * If this times out, ticket t is stalled/wedged; we MUST NOT fall through to inspect an old signal! */
    uint32_t wait_spins = 0;
    while (__atomic_load_n(&s_signal_slots[slot_idx].assigned_ticket, __ATOMIC_ACQUIRE) < t) {
      if (++wait_spins > 20000000) {
        __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
        if (lowest_cursor > start) {
          __atomic_store_n(&s_lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
        }
        if (newly_completed > 0) {
          __atomic_fetch_add(&s_total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&s_sync_mutex);
        return -1;
      }
      if ((wait_spins & 0x7F) == 0) {
        sched_yield();
      } else {
        __builtin_ia32_pause();
      }
    }
    if (__atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) >= t) {
      if (t == lowest_cursor) lowest_cursor = t + 1U;
      continue;
    }
    const hsa_signal_t sig = s_signal_slots[slot_idx].signal;
    if (sig.handle == 0) {
      if (lowest_cursor > start) {
        __atomic_store_n(&s_lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
      }
      if (newly_completed > 0) {
        __atomic_fetch_add(&s_total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
      }
      pthread_mutex_unlock(&s_sync_mutex);
      return -1;
    }

    if (s_test_gpu_gate_hook) {
      if (s_test_gpu_gate_hook(t, s_test_gpu_gate_user_data) != 0) {
        if (lowest_cursor > start) {
          __atomic_store_n(&s_lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
        }
        if (newly_completed > 0) {
          __atomic_fetch_add(&s_total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&s_sync_mutex);
        return -1;
      }
    }

    if (!mf_kfd_completion_verified(1,sig.handle!=0,s_fn.signal_load_scacquire(sig))) {
      uint64_t wait_timeout = __atomic_load_n(&s_sync_timeout_ns, __ATOMIC_ACQUIRE);
      if (requested_timeout_ns<wait_timeout) wait_timeout=requested_timeout_ns;
      if (wait_timeout == 0) wait_timeout = 5000000000ULL;
      __atomic_store_n(&s_sync_at_device_wait, 1, __ATOMIC_RELEASE);
      if (s_test_sync_device_wait_hook) {
        s_test_sync_device_wait_hook(t, s_test_sync_device_wait_user_data);
      }
      hsa_signal_value_t val = shared_signal_wait(
          sig, HSA_SIGNAL_CONDITION_LT, 1, wait_timeout, wait_state);
      __atomic_store_n(&s_sync_at_device_wait, 0, __ATOMIC_RELEASE);
      if (!mf_kfd_completion_verified(1,sig.handle!=0,val)) {
        __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
        if (lowest_cursor > start) {
          __atomic_store_n(&s_lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
        }
        if (newly_completed > 0) {
          __atomic_fetch_add(&s_total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&s_sync_mutex);
        return -1;
      }
    }
    uint64_t cur_c = __atomic_load_n(&s_signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
    while (t > cur_c &&
           !__atomic_compare_exchange_n(&s_signal_slots[slot_idx].completed_ticket, &cur_c, t,
                                        0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}

    if (t == lowest_cursor) lowest_cursor = t + 1U;
    ++newly_completed;
  }
  if (lowest_cursor > start) {
    uint64_t cur_low = __atomic_load_n(&s_lowest_uncompleted_ticket, __ATOMIC_ACQUIRE);
    while (lowest_cursor > cur_low &&
           !__atomic_compare_exchange_n(&s_lowest_uncompleted_ticket, &cur_low, lowest_cursor,
                                        0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  }
  if (newly_completed > 0) {
    __atomic_fetch_add(&s_total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&s_sync_mutex);
  return 0;
}

/* Public entry point: synchronizes dispatches up to target ticket with in-flight sync tracking */
int mf_kfd_bridge_sync_ticket(uint64_t target) {
  if (target == 0) {
    if (!__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
        s_signal_pool_count == 0) {
      return -1;
    }
    return 0;
  }

  /* Step 1: Initial admission check & capture session ID */
  uint64_t my_session = __atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE);
  if (my_session == 0 ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_signal_pool_count == 0) {
    return -1;
  }

  /* Pre-admission pause hook */
  if (s_test_sync_pre_admission_pause_hook) {
    s_test_sync_pre_admission_pause_hook(s_test_sync_pre_admission_user_data);
  }

  /* Step 2: In-flight registration */
  __atomic_fetch_add(&s_active_syncs, 1U, __ATOMIC_ACQ_REL);

  /* Step 3: Re-verify session identity & lifecycle state under registration */
  if (__atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_signal_pool_count == 0) {
    if (__atomic_sub_fetch(&s_active_syncs, 1U, __ATOMIC_ACQ_REL) == 0) {
      pthread_mutex_lock(&s_sync_drain_mutex);
      pthread_cond_broadcast(&s_sync_cond);
      pthread_mutex_unlock(&s_sync_drain_mutex);
    }
    return -1;
  }

  if (s_test_sync_pause_hook) {
    s_test_sync_pause_hook(s_test_sync_pause_user_data);
  }

  int rc = internal_sync_ticket_locked(target);

  if (__atomic_sub_fetch(&s_active_syncs, 1U, __ATOMIC_SEQ_CST) == 0 &&
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_SEQ_CST)) {
    pthread_mutex_lock(&s_sync_drain_mutex);
    pthread_cond_broadcast(&s_sync_cond);
    pthread_mutex_unlock(&s_sync_drain_mutex);
  }

  return rc;
}

/* Waits for all submitted dispatches across all threads up to the latest submitted ticket.
 * Covers the full calling convention without premature return from out-of-order completions. */
int mf_kfd_bridge_sync(void) { return mf_kfd_bridge_sync_bound(0,UINT64_MAX); }
int mf_kfd_bridge_sync_bound(uint64_t expected_generation,uint64_t timeout_ns) {
  /* Step 1: Pre-admission check and capture session ID & target ticket */
  uint64_t my_session = __atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE);
  if ((expected_generation && expected_generation != my_session) || my_session == 0 ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_signal_pool_count == 0) {
    return -1;
  }
  const uint64_t target = __atomic_load_n(&s_highest_submitted_ticket, __ATOMIC_ACQUIRE);
  if (target == 0) {
    return 0;
  }

  /* Pre-admission pause hook for deterministic testing of pause before registration */
  if (s_test_sync_outer_pre_admission_pause_hook) {
    s_test_sync_outer_pre_admission_pause_hook(s_test_sync_outer_pre_admission_user_data);
  }

  /* Step 2: In-flight registration */
  __atomic_fetch_add(&s_active_syncs, 1U, __ATOMIC_ACQ_REL);

  /* Step 3: Re-verify session identity & lifecycle state under registration */
  if (__atomic_load_n(&s_kfd_session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE) ||
      s_signal_pool_count == 0) {
    if (__atomic_sub_fetch(&s_active_syncs, 1U, __ATOMIC_ACQ_REL) == 0) {
      pthread_mutex_lock(&s_sync_drain_mutex);
      pthread_cond_broadcast(&s_sync_cond);
      pthread_mutex_unlock(&s_sync_drain_mutex);
    }
    return -1;
  }

  if (s_test_sync_pause_hook) {
    s_test_sync_pause_hook(s_test_sync_pause_user_data);
  }

  int rc = internal_sync_ticket_with_timeout(target,timeout_ns);

  if (__atomic_sub_fetch(&s_active_syncs, 1U, __ATOMIC_SEQ_CST) == 0 &&
      __atomic_load_n(&s_kfd_shutting_down, __ATOMIC_SEQ_CST)) {
    pthread_mutex_lock(&s_sync_drain_mutex);
    pthread_cond_broadcast(&s_sync_cond);
    pthread_mutex_unlock(&s_sync_drain_mutex);
  }

  return rc;
}

/* Whether a dispatch has timed out and the queue is no longer usable. A caller
 * that sees this stops dispatching; the process can still exit cleanly, which
 * keeps one failed inference from wedging the driver for everyone after it. */
int mf_kfd_bridge_is_wedged(void) {
  return __atomic_load_n(&s_queue_wedged, __ATOMIC_ACQUIRE);
}

/* How many dispatches may be queued before their signals would wrap. A caller
 * that queues more than this must synchronize in between. */
uint32_t mf_kfd_bridge_queue_depth(void) {
  return s_signal_pool_count > 0 ? s_signal_pool_count : 1;
}

void mf_kfd_bridge_reset_wedged(void) {
  __atomic_store_n(&s_queue_wedged, 0, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_inject_wedged_for_test(void) {
  __atomic_store_n(&s_queue_wedged, 1, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_set_test_pre_assign_hook(mf_kfd_pre_assign_hook_t hook, void* user_data) {
  s_test_pre_assign_hook = hook;
  s_test_pre_assign_user_data = user_data;
}

void mf_kfd_bridge_set_test_slot_wait_hook(mf_kfd_slot_wait_hook_t hook, void* user_data) {
  s_test_slot_wait_hook = hook;
  s_test_slot_wait_user_data = user_data;
}

uint32_t mf_kfd_bridge_aql_queue_capacity(void) {
  return s_ring_packet_count;
}

uint32_t mf_kfd_bridge_signal_pool_capacity(void) {
  return s_signal_pool_count;
}

uint64_t mf_kfd_bridge_kernarg_allocated_bytes(void) {
  return __atomic_load_n(&s_kernarg_total_allocated_bytes, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_kernarg_wrap_events(void) {
  return __atomic_load_n(&s_kernarg_wrap_events, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_completed_dispatches(void) {
  return __atomic_load_n(&s_total_completed_dispatches, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_reset_metrics(void) {
  __atomic_store_n(&s_kernarg_total_allocated_bytes, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_kernarg_wrap_events, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&s_total_completed_dispatches, 0, __ATOMIC_RELEASE);
}

int mf_kfd_bridge_alloc(size_t bytes,void** cpu,uint64_t* gpu) {
  pthread_mutex_lock(&s_lifecycle_mutex);
  const int status=bridge_alloc_locked(bytes,cpu,gpu);
  pthread_mutex_unlock(&s_lifecycle_mutex);
  return status;
}
int mf_kfd_bridge_alloc_raw(size_t bytes,void** cpu,uint64_t* gpu) {
  pthread_mutex_lock(&s_lifecycle_mutex);
  const int status=bridge_alloc_locked_ex(bytes,0,cpu,gpu);
  pthread_mutex_unlock(&s_lifecycle_mutex);
  return status;
}
uint32_t mf_kfd_bridge_cu_count(void) {
  const uint32_t cu = __atomic_load_n(&s_gpu_cu_count, __ATOMIC_ACQUIRE);
  return cu > 0 ? cu : 12U;
}
int mf_kfd_bridge_free(void* cpu,size_t bytes) {
  pthread_mutex_lock(&s_lifecycle_mutex);
  const int status=bridge_free_locked(cpu,bytes);
  pthread_mutex_unlock(&s_lifecycle_mutex);
  return status;
}
typedef struct TlsHostRangeEntry {
  uintptr_t host_base;
  size_t span;
  uint64_t gpu_base;
} TlsHostRangeEntry;

typedef struct TlsResolveEntry {
  uint64_t gpu_base;
  size_t span;
  unsigned char* cpu_base;
} TlsResolveEntry;

#define MF_KFD_TLS_TLB_SLOTS 16U

int mf_kfd_bridge_register_host_range(void* cpu,size_t bytes,uint64_t* gpu) {
  static _Thread_local uint64_t tls_reg_epoch;
  static _Thread_local uint32_t tls_reg_count;
  static _Thread_local uint32_t tls_reg_next;
  static _Thread_local TlsHostRangeEntry tls_reg[MF_KFD_TLS_TLB_SLOTS];

  if (cpu != NULL && bytes != 0U && gpu != NULL &&
      __atomic_load_n(&s_kfd_active, __ATOMIC_ACQUIRE)) {
    const uint64_t epoch = __atomic_load_n(&s_mapping_epoch, __ATOMIC_ACQUIRE);
    if (epoch != 0U) {
      if (tls_reg_epoch == epoch) {
        const uintptr_t raw = (uintptr_t)cpu;
        for (uint32_t i = 0U; i < tls_reg_count; ++i) {
          const uintptr_t base = tls_reg[i].host_base;
          if (raw >= base && raw - base < tls_reg[i].span &&
              bytes <= tls_reg[i].span - (raw - base)) {
            *gpu = tls_reg[i].gpu_base + (raw - base);
            return 0;
          }
        }
      } else {
        tls_reg_epoch = epoch;
        tls_reg_count = 0U;
        tls_reg_next = 0U;
      }
    }
  }

  uintptr_t matched_host = 0;
  size_t matched_span = 0;
  uint64_t matched_gpu = 0;
  pthread_mutex_lock(&s_lifecycle_mutex);
  const int status = bridge_register_host_range_locked(
      cpu, bytes, gpu, &matched_host, &matched_span, &matched_gpu);
  const uint64_t post_epoch = __atomic_load_n(&s_mapping_epoch, __ATOMIC_ACQUIRE);
  pthread_mutex_unlock(&s_lifecycle_mutex);

  if (status == 0 && post_epoch != 0U && matched_span != 0U) {
    if (tls_reg_epoch != post_epoch) {
      tls_reg_epoch = post_epoch;
      tls_reg_count = 0U;
      tls_reg_next = 0U;
    }
    uint32_t slot = tls_reg_count < MF_KFD_TLS_TLB_SLOTS ? tls_reg_count++ : (tls_reg_next++ & (MF_KFD_TLS_TLB_SLOTS - 1U));
    tls_reg[slot] = (TlsHostRangeEntry){matched_host, matched_span, matched_gpu};
  }
  return status;
}
int mf_kfd_bridge_resolve_host(uint64_t generation,uint64_t address,size_t bytes,void** host) {
  static _Thread_local uint64_t tls_res_epoch;
  static _Thread_local uint64_t tls_res_gen;
  static _Thread_local uint32_t tls_res_count;
  static _Thread_local uint32_t tls_res_next;
  static _Thread_local TlsResolveEntry tls_res[MF_KFD_TLS_TLB_SLOTS];

  if (!host || !bytes) return -1;
  if (generation && generation == mf_kfd_bridge_generation()) {
    const uint64_t epoch = __atomic_load_n(&s_mapping_epoch, __ATOMIC_ACQUIRE);
    if (epoch != 0U) {
      if (tls_res_epoch == epoch && tls_res_gen == generation) {
        for (uint32_t i = 0U; i < tls_res_count; ++i) {
          if (address >= tls_res[i].gpu_base && address - tls_res[i].gpu_base < tls_res[i].span) {
            const size_t offset = (size_t)(address - tls_res[i].gpu_base);
            if (bytes <= tls_res[i].span - offset) {
              *host = tls_res[i].cpu_base + offset;
              return 0;
            }
            return -1;
          }
        }
      } else {
        tls_res_epoch = epoch;
        tls_res_gen = generation;
        tls_res_count = 0U;
        tls_res_next = 0U;
      }
    }
  }

  int result = -1;
  uint64_t matched_gpu = 0;
  size_t matched_span = 0;
  unsigned char* matched_cpu = NULL;
  pthread_mutex_lock(&s_lifecycle_mutex);
  if (generation && generation == mf_kfd_bridge_generation()) {
    for (size_t i = 0; i < s_owned_count; ++i) {
      if (address >= s_owned[i].gpu && address - s_owned[i].gpu < s_owned[i].span) {
        const size_t offset = (size_t)(address - s_owned[i].gpu);
        if (bytes <= s_owned[i].span - offset) {
          *host = (unsigned char*)s_owned[i].cpu + offset;
          matched_gpu = s_owned[i].gpu;
          matched_span = s_owned[i].span;
          matched_cpu = (unsigned char*)s_owned[i].cpu;
          result = 0;
        }
        break;
      }
    }
  }
  const uint64_t post_epoch = __atomic_load_n(&s_mapping_epoch, __ATOMIC_ACQUIRE);
  pthread_mutex_unlock(&s_lifecycle_mutex);

  if (result == 0 && post_epoch != 0U && matched_span != 0U) {
    if (tls_res_epoch != post_epoch || tls_res_gen != generation) {
      tls_res_epoch = post_epoch;
      tls_res_gen = generation;
      tls_res_count = 0U;
      tls_res_next = 0U;
    }
    uint32_t slot = tls_res_count < MF_KFD_TLS_TLB_SLOTS ? tls_res_count++ : (tls_res_next++ & (MF_KFD_TLS_TLB_SLOTS - 1U));
    tls_res[slot] = (TlsResolveEntry){matched_gpu, matched_span, matched_cpu};
  }
  return result;
}
int mf_kfd_bridge_begin_operation(uint64_t generation) {
  pthread_mutex_lock(&s_lifecycle_mutex);
  if (!mf_kfd_owner_admits(generation,mf_kfd_bridge_generation(),
      __atomic_load_n(&s_kfd_active,__ATOMIC_ACQUIRE),
      __atomic_load_n(&s_kfd_shutting_down,__ATOMIC_ACQUIRE),
      __atomic_load_n(&s_queue_wedged,__ATOMIC_ACQUIRE))) {
    pthread_mutex_unlock(&s_lifecycle_mutex);return -1;
  }
  return 0;
}
void mf_kfd_bridge_end_operation(void) { pthread_mutex_unlock(&s_lifecycle_mutex); }

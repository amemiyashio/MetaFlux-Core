/* Internal state and cross-module interface for the modular AMD KFD execution bridge. */
#ifndef METAFLUX_EXECUTION_AMD_KFD_INTERNAL_H
#define METAFLUX_EXECUTION_AMD_KFD_INTERNAL_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include "metaflux/hal/gpu/amd_kfd/core.h"
#include "metaflux/hal/gpu/amd_kfd/lifetime.h"
#include "metaflux/hal/power/amd.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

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
  char name[256];
  uint64_t kernel_object;
  uint32_t group_segment_size;
  int has_group_segment_size;
} KernelSymbolEntry;

#define MF_KFD_SIGNAL_POOL 768U
typedef struct SignalPoolSlot {
  hsa_signal_t signal;
  uint64_t assigned_ticket;
  uint64_t completed_ticket;
  uint64_t no_completion_ticket;
  uint64_t no_barrier_ticket;
} SignalPoolSlot;

#define KFD_KERNARG_RING_SIZE (4ULL * 1024ULL * 1024ULL)
#define MAX_CACHED_KERNELS 256U
#define MAX_OWNED_ALLOCATIONS 1024U
#define MAX_REGISTERED_RANGES 1024U
#define MAX_FRESH_LOCKS 64U
#define MF_KFD_TLS_TLB_SLOTS 16U

typedef struct OwnedAllocation {
  void* cpu;
  size_t span;
  uint64_t gpu;
} OwnedAllocation;

typedef struct RegisteredRange {
  void* host_ptr;
  void* lock_base;
  size_t locked_span;
  uint64_t gpu_base;
} RegisteredRange;

/* Consolidated KFD execution engine state (single explicit owner object). */
typedef struct mf_kfd_bridge_state_t {
  /* Dynamic HSA runtime bindings */
  void* hsa_lib;
  HsaFunctions fn;

  /* Agent & memory regions */
  int active;
  hsa_agent_t gpu_agent;
  uint32_t gpu_cu_count;
  hsa_agent_t cpu_agent;
  hsa_region_t host_region;
  hsa_region_t host_fallback_region;
  hsa_region_t fine_region;
  hsa_region_t kernarg_region;
  int need_system_acquire;

  /* Hardware AQL queue & completion signal pool */
  hsa_queue_t* hsa_queue;
  AmdQueueHw* queue_hw;
  AqlKernelDispatchPacket* ring_packets;
  uint32_t ring_packet_count;
  hsa_signal_t completion_signal;
  int queue_wedged;
  SignalPoolSlot signal_slots[MF_KFD_SIGNAL_POOL];
  uint32_t signal_pool_count;
  uint64_t dispatch_ticket;
  uint64_t highest_submitted_ticket;
  uint64_t last_doorbell_ticket;
  uint64_t lowest_uncompleted_ticket;
  pthread_mutex_t sync_mutex;

  /* Kernarg ring buffer */
  void* kernarg_cpu;
  uint64_t kernarg_gpu_va;
  uint64_t kernarg_offset;
  uint64_t kernarg_in_flight_allocations;
  pthread_mutex_t kernarg_mutex;

  /* Session, lifecycle & drain synchronization */
  uint64_t session_id;
  uint64_t sync_timeout_ns;
  int shutting_down;
  volatile uint32_t active_producers;
  volatile uint32_t active_syncs;
  int initializing;
  int shutdown_at_drain_wait;
  uint32_t producer_drain_timeout_ms;
  pthread_mutex_t lifecycle_mutex;
  pthread_mutex_t producer_mutex;
  pthread_cond_t producer_cond;
  pthread_mutex_t sync_drain_mutex;
  pthread_cond_t sync_cond;
  volatile int sync_at_device_wait;

  /* Code objects & symbol cache */
  hsa_executable_t executable;
  hsa_executable_t extra_executable;
  hsa_code_object_reader_t reader;
  KernelSymbolEntry kernel_cache[MAX_CACHED_KERNELS];
  size_t kernel_cache_count;
  pthread_mutex_t symbol_cache_mutex;

  /* Device/host memory ownership & TLB epoch */
  uint64_t mapping_epoch;
  OwnedAllocation owned[MAX_OWNED_ALLOCATIONS];
  size_t owned_count;
  RegisteredRange registered[MAX_REGISTERED_RANGES];
  size_t registered_count;
  void* fresh_lock_bases[MAX_FRESH_LOCKS];
  size_t fresh_lock_count;

  /* Runtime telemetry */
  uint64_t kernarg_total_allocated_bytes;
  uint64_t kernarg_wrap_events;
  uint64_t total_completed_dispatches;

  /* Model-scoped AMD power policy & hot-updatable wait/doorbell tuning */
  mf_amd_power_controller_t* power_ctrl;
  uint32_t wait_active_poll;
  uint32_t wait_spin_iters;
  uint32_t defer_doorbell_limit;

  /* Deterministic test & fault-injection hooks */
  int test_resources_reclaimed;
  int inject_queue_destroy_failure;
  int inject_sync_failure;
  mf_kfd_pre_admission_pause_hook_t test_launch_pre_admission_pause_hook;
  void* test_launch_pre_admission_user_data;
  mf_kfd_pre_admission_pause_hook_t test_sync_pre_admission_pause_hook;
  void* test_sync_pre_admission_user_data;
  mf_kfd_pre_admission_pause_hook_t test_sync_outer_pre_admission_pause_hook;
  void* test_sync_outer_pre_admission_user_data;
  mf_kfd_gpu_gate_hook_t test_gpu_gate_hook;
  void* test_gpu_gate_user_data;
  mf_kfd_pre_assign_hook_t test_pre_assign_hook;
  void* test_pre_assign_user_data;
  mf_kfd_slot_wait_hook_t test_slot_wait_hook;
  void* test_slot_wait_user_data;
  mf_kfd_post_queue_reserve_hook_t test_post_queue_reserve_hook;
  void* test_post_queue_reserve_user_data;
  mf_kfd_producer_pause_hook_t test_producer_pause_hook;
  void* test_producer_pause_user_data;
  mf_kfd_sync_pause_hook_t test_sync_pause_hook;
  void* test_sync_pause_user_data;
  mf_kfd_init_pause_hook_t test_init_pause_hook;
  void* test_init_pause_user_data;
  mf_kfd_bridge_shutdown_wait_hook_t test_shutdown_wait_hook;
  void* test_shutdown_wait_user_data;
  mf_kfd_test_sync_device_wait_hook_t test_sync_device_wait_hook;
  void* test_sync_device_wait_user_data;
} mf_kfd_bridge_state_t;

static mf_kfd_bridge_state_t g_kfd = {
  .lowest_uncompleted_ticket = 1,
  .sync_mutex = PTHREAD_MUTEX_INITIALIZER,
  .kernarg_mutex = PTHREAD_MUTEX_INITIALIZER,
  .sync_timeout_ns = 5000000000ULL,
  .producer_drain_timeout_ms = 2000,
  .lifecycle_mutex = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP,
  .producer_mutex = PTHREAD_MUTEX_INITIALIZER,
  .producer_cond = PTHREAD_COND_INITIALIZER,
  .sync_drain_mutex = PTHREAD_MUTEX_INITIALIZER,
  .sync_cond = PTHREAD_COND_INITIALIZER,
  .symbol_cache_mutex = PTHREAD_MUTEX_INITIALIZER,
  .wait_active_poll = 0,
  .wait_spin_iters = 0,
  .defer_doorbell_limit = 16,
};

/* Cross-module internal helpers */
static mf_kfd_hsa_api mf_kfd_bridge_shared_api(void);
static hsa_signal_value_t mf_kfd_bridge_shared_signal_wait(
    hsa_signal_t signal, hsa_signal_condition_t condition,
    hsa_signal_value_t expected, uint64_t timeout, hsa_wait_state_t state);
static int mf_kfd_bridge_internal_shutdown_locked(void);
static int mf_kfd_bridge_internal_sync_ticket_locked(uint64_t target);
static int mf_kfd_bridge_internal_sync_ticket_with_timeout(uint64_t target, uint64_t requested_timeout_ns);
static void mf_kfd_bridge_release_host_ranges(void);
static int mf_kfd_bridge_completion_ok(int expected_present, int has_signal, hsa_signal_value_t value);
extern void mf_kfd_bridge_publish_power_policy(const mf_power_policy_v1* policy);

#endif /* METAFLUX_EXECUTION_AMD_KFD_INTERNAL_H */

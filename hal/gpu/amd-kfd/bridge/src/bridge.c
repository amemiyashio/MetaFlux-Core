/* Modular AMD KFD execution bridge assembly unit.
 *
 * All bridge state lives in the single explicit `mf_kfd_bridge_state_t g_kfd`
 * owner object (`kfd_internal.h`), and the implementation is partitioned into
 * four cohesive subsystem modules:
 *   - kfd_lifecycle.inc   : HSA discovery, queue/pool setup, teardown drain
 *   - kfd_memory_tlb.inc  : allocator, host range pinning, lock-free TLS TLBs
 *   - kfd_code_object.inc : extra HSACO loading and cached symbol/LDS lookup
 *   - kfd_aql_queue.inc   : kernarg ring, AQL packet publish, ticket sync
 */
#define _GNU_SOURCE
#include "kfd_internal.h"

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static int mf_kfd_bridge_completion_ok(int expected_present, int has_signal, hsa_signal_value_t value) {
  return mf_kfd_completion_verified(expected_present, has_signal, value);
}

#include "kfd_lifecycle.inc"
#include "kfd_memory_tlb.inc"
#include "kfd_code_object.inc"
#include "kfd_aql_queue.inc"

int mf_kfd_bridge_begin_operation(uint64_t generation) {
  pthread_mutex_lock(&g_kfd.lifecycle_mutex);
  if (!mf_kfd_owner_admits(generation, mf_kfd_bridge_generation(),
      __atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE),
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE),
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE))) {
    pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
    return -1;
  }
  return 0;
}

void mf_kfd_bridge_end_operation(void) {
  pthread_mutex_unlock(&g_kfd.lifecycle_mutex);
}

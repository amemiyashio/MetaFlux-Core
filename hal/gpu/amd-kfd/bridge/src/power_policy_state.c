#define _POSIX_C_SOURCE 200809L

/*
 * Isolated translation unit for the KFD bridge active power-policy snapshot.
 * Kept separate from bridge.c so unit tests that stub mf_kfd_bridge_* symbols
 * do not pull bridge.c.o from libmetaflux_execution_amd_kfd_bridge.a.
 */

#include "metaflux/hal/gpu/amd_kfd/bridge.h"

#include <pthread.h>
#include <string.h>

static pthread_mutex_t g_kfd_power_policy_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_kfd_has_power_policy = 0;
static mf_power_policy_v1 g_kfd_active_power_policy;

void mf_kfd_bridge_publish_power_policy(const mf_power_policy_v1* policy) {
  pthread_mutex_lock(&g_kfd_power_policy_mutex);
  if (policy != NULL && policy->struct_size >= sizeof(mf_power_policy_v1)) {
    g_kfd_active_power_policy = *policy;
    g_kfd_has_power_policy = 1;
  } else {
    memset(&g_kfd_active_power_policy, 0, sizeof(g_kfd_active_power_policy));
    g_kfd_has_power_policy = 0;
  }
  pthread_mutex_unlock(&g_kfd_power_policy_mutex);
}

mf_backend_status_v1 mf_kfd_bridge_get_power_policy(mf_power_policy_v1* out_policy) {
  if (out_policy == NULL || out_policy->struct_size < sizeof(mf_power_policy_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&g_kfd_power_policy_mutex);
  if (!g_kfd_has_power_policy) {
    pthread_mutex_unlock(&g_kfd_power_policy_mutex);
    return MF_BACKEND_UNSUPPORTED;
  }
  *out_policy = g_kfd_active_power_policy;
  pthread_mutex_unlock(&g_kfd_power_policy_mutex);
  return MF_BACKEND_SUCCESS;
}

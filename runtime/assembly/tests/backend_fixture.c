#include "metaflux/contracts/hal/api.h"
#include <stdlib.h>
#include <string.h>
typedef struct fixture_instance {
  const mf_backend_host_api_v1* host;
} fixture_instance;
static mf_backend_status_v1 create(const mf_backend_host_api_v1* host,
                                   mf_backend_instance_v1* out) {
  if (host->extensions)
    return MF_BACKEND_OUT_OF_MEMORY;
  fixture_instance* state = malloc(sizeof(*state));
  if (!state)
    return MF_BACKEND_OUT_OF_MEMORY;
  state->host = host;
  *out = (mf_backend_instance_v1)(uintptr_t)state;
  if (host->log)
    host->log(host->host_context, 1, "create", 6);
  return MF_BACKEND_SUCCESS;
}
static void destroy(mf_backend_instance_v1 instance) {
  fixture_instance* state = (fixture_instance*)(uintptr_t)instance;
  if (state->host->log)
    state->host->log(state->host->host_context, 2, "destroy", 7);
  free(state);
}
static mf_backend_status_v1 enumerate(mf_backend_instance_v1 instance, uint32_t* count,
                                      mf_backend_device_info_v1* devices) {
  (void)instance;
  if (!count)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (devices && *count) {
    memset(devices, 0, sizeof(*devices));
    devices->struct_size = sizeof(*devices);
    memcpy(devices->display_name, "fixture", 8);
  }
  *count = 1;
  return MF_BACKEND_SUCCESS;
}
static mf_backend_status_v1 compile(mf_backend_instance_v1 instance,
                                    const mf_backend_compile_request_v1* request, uint8_t* output,
                                    uint64_t* size) {
  (void)instance;
  if (!request || !size || request->input_size != sizeof(uint32_t) || !request->input_bytes)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (!output) {
    *size = sizeof(uint32_t);
    return MF_BACKEND_SUCCESS;
  }
  if (*size < sizeof(uint32_t))
    return MF_BACKEND_INVALID_ARGUMENT;
  uint32_t value;
  memcpy(&value, request->input_bytes, sizeof(value));
  value = value * 3U + 1U;
  memcpy(output, &value, sizeof(value));
  *size = sizeof(value);
  return MF_BACKEND_SUCCESS;
}
#ifndef FIXTURE_VERSION
#define FIXTURE_VERSION MF_BACKEND_ABI_VERSION_1
#endif
#ifdef FIXTURE_MISSING_SYMBOL
const mf_backend_api_v1* fixture_other_entry(void)
#else
const mf_backend_api_v1* mf_backend_get_api_v1(void)
#endif
{
  static const mf_backend_api_v1 table = {.header = {.abi_version = FIXTURE_VERSION,
                                                     .struct_size = sizeof(mf_backend_api_v1),
                                                     .capabilities = MF_BACKEND_CAP_COMPILE},
                                          .create_instance = create,
                                          .destroy_instance = destroy,
                                          .enumerate_devices = enumerate,
                                          .compile = compile};
  return &table;
}

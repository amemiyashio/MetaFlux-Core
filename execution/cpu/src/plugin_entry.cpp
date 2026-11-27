#include "metaflux/backend/cpu.h"

extern "C" const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  return mf_cpu_backend_get_api_v1();
}

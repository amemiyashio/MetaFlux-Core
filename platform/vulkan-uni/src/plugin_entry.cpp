#include "metaflux/platform/vulkan_uni.h"

extern "C" const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  return mf_platform_vulkan_uni_get_api_v1();
}

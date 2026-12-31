#include "metaflux/contracts/hal/api.h"

#include <stddef.h>
#include <stdint.h>

_Static_assert(offsetof(mf_backend_api_header_v1, abi_version) == 0, "version offset");
_Static_assert(offsetof(mf_backend_api_header_v1, capabilities) == 8, "caps offset");
_Static_assert(offsetof(mf_backend_api_v1, create_instance) == 24, "first function offset");
_Static_assert(sizeof(mf_backend_instance_v1) == 8, "handle width");
_Static_assert(offsetof(mf_backend_fastpath_ext_v1, header) == 0, "fastpath header offset");
_Static_assert(offsetof(mf_backend_fastpath_caps_v1, struct_size) == 0, "fastpath caps offset");
_Static_assert(offsetof(mf_backend_comm_ext_v1, header) == 0, "comm header offset");
_Static_assert(offsetof(mf_backend_comm_caps_v1, struct_size) == 0, "comm caps offset");
_Static_assert(offsetof(mf_backend_ipc_handle_v1, fd) == 8, "ipc handle fd offset");
_Static_assert(offsetof(mf_backend_collective_desc_v1, op) == 4, "collective op offset");
_Static_assert(offsetof(mf_backend_watchdog_status_v1, state) == 4, "watchdog state offset");
_Static_assert(offsetof(mf_backend_power_ext_v1, header) == 0, "power ext header offset");
_Static_assert(offsetof(mf_power_policy_v1, struct_size) == 0, "power policy struct_size offset");
_Static_assert(offsetof(mf_power_policy_v1, mode) == 4, "power policy mode offset");
_Static_assert(offsetof(mf_power_caps_v1, vendor_id) == 4, "power caps vendor_id offset");
_Static_assert(offsetof(mf_power_telemetry_v1, effective_mode) == 4, "power telemetry mode offset");

int main(void) {
  const mf_backend_power_ext_v1 power_ext = {
      .header =
          {
              .extension_id = MF_BACKEND_EXT_POWER_V1,
              .struct_size = (uint32_t)sizeof(mf_backend_power_ext_v1),
              .next = 0,
          },
  };
  const mf_backend_comm_ext_v1 comm_ext = {
      .header =
          {
              .extension_id = MF_BACKEND_EXT_COMM_V1,
              .struct_size = (uint32_t)sizeof(mf_backend_comm_ext_v1),
              .next = &power_ext,
          },
  };
  const mf_backend_fastpath_ext_v1 fp_ext = {
      .header =
          {
              .extension_id = MF_BACKEND_EXT_FASTPATH_V1,
              .struct_size = (uint32_t)sizeof(mf_backend_fastpath_ext_v1),
              .next = &comm_ext,
          },
  };
  const mf_backend_descriptor_ext_v1 desc_ext = {
      .header =
          {
              .extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1,
              .struct_size = (uint32_t)sizeof(mf_backend_descriptor_ext_v1),
              .next = &fp_ext,
          },
      .backend_class = MF_BACKEND_CLASS_NATIVE_HARDWARE,
      .argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B,
      .artifact_formats = MF_BACKEND_ARTIFACT_SPIRV,
  };
  const mf_backend_api_v1 api = {
      .header =
          {
              .abi_version = MF_BACKEND_ABI_VERSION_1,
              .struct_size = (uint32_t)sizeof(mf_backend_api_v1),
              .capabilities = MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS,
              .extensions = &desc_ext,
          },
  };

  if (mf_backend_api_validate_v1(&api, (uint32_t)sizeof(mf_backend_api_header_v1),
                                 MF_BACKEND_CAP_COPY) != MF_BACKEND_SUCCESS) {
    return 1;
  }
  if (mf_backend_api_validate_v1(&api, (uint32_t)sizeof(mf_backend_api_v1) + UINT32_C(8),
                                 UINT64_C(0)) != MF_BACKEND_UNSUPPORTED) {
    return 2;
  }
  if (mf_backend_api_validate_v1(&api, (uint32_t)sizeof(mf_backend_api_header_v1),
                                 MF_BACKEND_CAP_POLICY) != MF_BACKEND_UNSUPPORTED) {
    return 3;
  }
  if (mf_backend_find_descriptor_v1(&api) != &desc_ext) {
    return 4;
  }
  if (mf_backend_find_fastpath_ext_v1(&api) != &fp_ext) {
    return 5;
  }
  if (mf_backend_find_comm_ext_v1(&api) != &comm_ext) {
    return 6;
  }
  if (mf_backend_find_power_ext_v1(&api) != &power_ext) {
    return 7;
  }
  if (mf_backend_find_vulkan_uni_ext_v1(&api) != 0) {
    return 8;
  }
  return 0;
}

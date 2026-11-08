#ifndef METAFLUX_EXECUTION_AMD_KFD_HSA_API_HPP
#define METAFLUX_EXECUTION_AMD_KFD_HSA_API_HPP
#include "metaflux/execution/amd/kfd/core.h"

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {
inline const mf_kfd_hsa_api kNativeHsaApi{
  hsa_iterate_agents, hsa_agent_get_info, hsa_agent_iterate_regions, hsa_region_get_info,
  hsa_memory_allocate, hsa_memory_free,
  hsa_code_object_reader_create_from_memory, hsa_code_object_reader_destroy,
  hsa_executable_create_alt, hsa_executable_destroy,
  hsa_executable_load_agent_code_object, hsa_executable_freeze,
  hsa_signal_load_scacquire, hsa_signal_wait_scacquire
};
}
#endif

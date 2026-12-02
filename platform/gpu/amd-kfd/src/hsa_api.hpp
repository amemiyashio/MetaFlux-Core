#ifndef METAFLUX_EXECUTION_AMD_KFD_HSA_API_HPP
#define METAFLUX_EXECUTION_AMD_KFD_HSA_API_HPP

#include "metaflux/execution/amd/kfd/core.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

struct HsaDispatch {
  decltype(&::hsa_init) init = nullptr;
  decltype(&::hsa_shut_down) shut_down = nullptr;
  decltype(&::hsa_iterate_agents) iterate_agents = nullptr;
  decltype(&::hsa_agent_get_info) agent_get_info = nullptr;
  decltype(&::hsa_agent_iterate_regions) agent_iterate_regions = nullptr;
  decltype(&::hsa_region_get_info) region_get_info = nullptr;
  decltype(&::hsa_memory_allocate) memory_allocate = nullptr;
  decltype(&::hsa_memory_free) memory_free = nullptr;
  decltype(&::hsa_memory_copy) memory_copy = nullptr;
  decltype(&::hsa_code_object_reader_create_from_memory) code_object_reader_create_from_memory =
      nullptr;
  decltype(&::hsa_code_object_reader_destroy) code_object_reader_destroy = nullptr;
  decltype(&::hsa_executable_create_alt) executable_create_alt = nullptr;
  decltype(&::hsa_executable_destroy) executable_destroy = nullptr;
  decltype(&::hsa_executable_load_agent_code_object) executable_load_agent_code_object = nullptr;
  decltype(&::hsa_executable_freeze) executable_freeze = nullptr;
  decltype(&::hsa_executable_get_symbol_by_name) executable_get_symbol_by_name = nullptr;
  decltype(&::hsa_executable_symbol_get_info) executable_symbol_get_info = nullptr;
  decltype(&::hsa_signal_create) signal_create = nullptr;
  decltype(&::hsa_signal_destroy) signal_destroy = nullptr;
  decltype(&::hsa_signal_load_scacquire) signal_load_scacquire = nullptr;
  decltype(&::hsa_signal_wait_scacquire) signal_wait_scacquire = nullptr;
  decltype(&::hsa_signal_store_screlease) signal_store_screlease = nullptr;
  decltype(&::hsa_queue_create) queue_create = nullptr;
  decltype(&::hsa_queue_destroy) queue_destroy = nullptr;
  decltype(&::hsa_amd_agent_memory_pool_get_info) amd_agent_memory_pool_get_info = nullptr;
  decltype(&::hsa_amd_pointer_info) amd_pointer_info = nullptr;
  decltype(&::hsa_amd_memory_lock) amd_memory_lock = nullptr;
  decltype(&::hsa_amd_memory_unlock) amd_memory_unlock = nullptr;
  mf_kfd_hsa_api core_api{};
  bool loaded = false;
};

[[nodiscard]] bool ensure_hsa_loaded() noexcept;
[[nodiscard]] const HsaDispatch& hsa_dispatch() noexcept;
[[nodiscard]] const mf_kfd_hsa_api& native_hsa_core_api() noexcept;

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif

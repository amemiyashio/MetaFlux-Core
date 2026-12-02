#include "hsa_api.hpp"

#include <dlfcn.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {
namespace {

std::mutex g_hsa_load_mutex;
std::atomic<bool> g_hsa_ready{false};
void* g_hsa_handle = nullptr;
HsaDispatch g_hsa_dispatch{};

template <typename Fn>
bool load_sym(void* lib, const char* name, Fn& out) noexcept {
  void* raw = ::dlsym(lib, name);
  if (raw == nullptr) {
    return false;
  }
  out = reinterpret_cast<Fn>(raw);
  return true;
}

template <typename Fn>
void load_optional_sym(void* lib, const char* name, Fn& out) noexcept {
  void* raw = ::dlsym(lib, name);
  out = raw != nullptr ? reinterpret_cast<Fn>(raw) : nullptr;
}

} // namespace

bool ensure_hsa_loaded() noexcept {
  if (g_hsa_ready.load(std::memory_order_acquire)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(g_hsa_load_mutex);
  if (g_hsa_ready.load(std::memory_order_relaxed)) {
    return true;
  }

  std::vector<std::string> candidates;
  if (const char* override_path = std::getenv("METAFLUX_HSA_LIBRARY_PATH");
      override_path != nullptr && override_path[0] != '\0') {
    candidates.emplace_back(override_path);
  }
  const char* rocm_path = std::getenv("ROCM_PATH");
  if (rocm_path == nullptr || rocm_path[0] == '\0') {
    rocm_path = std::getenv("ROCM_HOME");
  }
  if (rocm_path != nullptr && rocm_path[0] != '\0') {
    candidates.emplace_back(std::string(rocm_path) + "/lib/libhsa-runtime64.so.1");
    candidates.emplace_back(std::string(rocm_path) + "/lib/libhsa-runtime64.so");
  }
  candidates.emplace_back("libhsa-runtime64.so.1");
  candidates.emplace_back("libhsa-runtime64.so");
  candidates.emplace_back("/opt/rocm/lib/libhsa-runtime64.so.1");
  candidates.emplace_back("/opt/rocm/lib/libhsa-runtime64.so");

  void* lib = nullptr;
  for (const auto& path : candidates) {
    lib = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib != nullptr) {
      break;
    }
  }
  if (lib == nullptr) {
    return false;
  }

  HsaDispatch d{};
  const bool ok =
      load_sym(lib, "hsa_init", d.init) &&
      load_sym(lib, "hsa_shut_down", d.shut_down) &&
      load_sym(lib, "hsa_iterate_agents", d.iterate_agents) &&
      load_sym(lib, "hsa_agent_get_info", d.agent_get_info) &&
      load_sym(lib, "hsa_agent_iterate_regions", d.agent_iterate_regions) &&
      load_sym(lib, "hsa_region_get_info", d.region_get_info) &&
      load_sym(lib, "hsa_memory_allocate", d.memory_allocate) &&
      load_sym(lib, "hsa_memory_free", d.memory_free) &&
      load_sym(lib, "hsa_memory_copy", d.memory_copy) &&
      load_sym(lib, "hsa_code_object_reader_create_from_memory",
               d.code_object_reader_create_from_memory) &&
      load_sym(lib, "hsa_code_object_reader_destroy", d.code_object_reader_destroy) &&
      load_sym(lib, "hsa_executable_create_alt", d.executable_create_alt) &&
      load_sym(lib, "hsa_executable_destroy", d.executable_destroy) &&
      load_sym(lib, "hsa_executable_load_agent_code_object",
               d.executable_load_agent_code_object) &&
      load_sym(lib, "hsa_executable_freeze", d.executable_freeze) &&
      load_sym(lib, "hsa_executable_get_symbol_by_name", d.executable_get_symbol_by_name) &&
      load_sym(lib, "hsa_executable_symbol_get_info", d.executable_symbol_get_info) &&
      load_sym(lib, "hsa_signal_create", d.signal_create) &&
      load_sym(lib, "hsa_signal_destroy", d.signal_destroy) &&
      load_sym(lib, "hsa_signal_load_scacquire", d.signal_load_scacquire) &&
      load_sym(lib, "hsa_signal_wait_scacquire", d.signal_wait_scacquire) &&
      load_sym(lib, "hsa_signal_store_screlease", d.signal_store_screlease) &&
      load_sym(lib, "hsa_queue_create", d.queue_create) &&
      load_sym(lib, "hsa_queue_destroy", d.queue_destroy);
  if (!ok) {
    (void)::dlclose(lib);
    return false;
  }

  load_optional_sym(lib, "hsa_amd_agent_memory_pool_get_info", d.amd_agent_memory_pool_get_info);
  load_optional_sym(lib, "hsa_amd_pointer_info", d.amd_pointer_info);
  load_optional_sym(lib, "hsa_amd_memory_lock", d.amd_memory_lock);
  load_optional_sym(lib, "hsa_amd_memory_unlock", d.amd_memory_unlock);

  d.core_api = mf_kfd_hsa_api{
      d.iterate_agents,
      d.agent_get_info,
      d.agent_iterate_regions,
      d.region_get_info,
      d.memory_allocate,
      d.memory_free,
      d.code_object_reader_create_from_memory,
      d.code_object_reader_destroy,
      d.executable_create_alt,
      d.executable_destroy,
      d.executable_load_agent_code_object,
      d.executable_freeze,
      d.signal_load_scacquire,
      d.signal_wait_scacquire,
  };
  d.loaded = true;

  // Keep ROCr DSO resident for process lifetime to avoid static teardown races.
  g_hsa_handle = lib;
  g_hsa_dispatch = d;
  g_hsa_ready.store(true, std::memory_order_release);
  return true;
}

const HsaDispatch& hsa_dispatch() noexcept {
  return g_hsa_dispatch;
}

const mf_kfd_hsa_api& native_hsa_core_api() noexcept {
  return g_hsa_dispatch.core_api;
}

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

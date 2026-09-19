#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"

#include <hsa/hsa.h>

#include <fstream>
#include <vector>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

struct KfdKernel::Impl {
  hsa_executable_t executable{0};
  hsa_code_object_reader_t reader{0};
  std::uint64_t kernel_object = 0;
  std::uint32_t group_segment_size = 0;
  std::uint32_t private_segment_size = 0;
  std::uint32_t kernarg_segment_size = 0;
  std::string symbol_name;
  bool valid = false;

  void cleanup() noexcept {
    if (executable.handle != 0) {
      hsa_executable_destroy(executable);
      executable = {0};
    }
    if (reader.handle != 0) {
      hsa_code_object_reader_destroy(reader);
      reader = {0};
    }
    kernel_object = 0;
    group_segment_size = 0;
    private_segment_size = 0;
    kernarg_segment_size = 0;
    symbol_name.clear();
    valid = false;
  }
};

KfdKernel::KfdKernel() : impl_(std::make_unique<Impl>()) {}

KfdKernel::~KfdKernel() {
  if (impl_) {
    impl_->cleanup();
  }
}

KfdKernel::KfdKernel(KfdKernel&& other) noexcept = default;
KfdKernel& KfdKernel::operator=(KfdKernel&& other) noexcept = default;

AmdgpuStatus KfdKernel::load_from_memory(
    KfdDevice& device, const void* code_object_data, std::size_t size, std::string_view symbol_name) {
  if (!device.is_valid() || code_object_data == nullptr || size == 0 || symbol_name.empty()) {
    return AmdgpuStatus::ErrorInvalidArg;
  }

  unload();

  hsa_agent_t agent{device.agent_handle()};

  hsa_status_t  status = hsa_code_object_reader_create_from_memory(
      code_object_data, size, &impl_->reader);
  if (status != HSA_STATUS_SUCCESS) {
    impl_->cleanup();
    return AmdgpuStatus::ErrorKernelLoad;
  }

  status = hsa_executable_create_alt(
      HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &impl_->executable);
  if (status != HSA_STATUS_SUCCESS) {
    impl_->cleanup();
    return AmdgpuStatus::ErrorKernelLoad;
  }

  status = hsa_executable_load_agent_code_object(
      impl_->executable, agent, impl_->reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) {
    impl_->cleanup();
    return AmdgpuStatus::ErrorKernelLoad;
  }

  status = hsa_executable_freeze(impl_->executable, nullptr);
  if (status != HSA_STATUS_SUCCESS) {
    impl_->cleanup();
    return AmdgpuStatus::ErrorKernelLoad;
  }

  // Lookup kernel symbol: try ".kd" descriptor name first, then plain name
  hsa_executable_symbol_t symbol{0};
  std::string sym_str(symbol_name);
  std::string sym_kd = (sym_str.size() >= 3 && sym_str.substr(sym_str.size() - 3) == ".kd")
                           ? sym_str
                           : sym_str + ".kd";

  status = hsa_executable_get_symbol_by_name(impl_->executable, sym_kd.c_str(), &agent, &symbol);
  if (status != HSA_STATUS_SUCCESS) {
    status = hsa_executable_get_symbol_by_name(impl_->executable, sym_str.c_str(), &agent, &symbol);
  }

  if (status != HSA_STATUS_SUCCESS) {
    impl_->cleanup();
    return AmdgpuStatus::ErrorKernelNotFound;
  }

  hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &impl_->kernel_object);
  hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &impl_->group_segment_size);
  hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &impl_->private_segment_size);
  hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &impl_->kernarg_segment_size);

  impl_->symbol_name = sym_str;
  impl_->valid = (impl_->kernel_object != 0);

  return impl_->valid ? AmdgpuStatus::Success : AmdgpuStatus::ErrorKernelLoad;
}

AmdgpuStatus KfdKernel::load_from_file(
    KfdDevice& device, const std::string& file_path, std::string_view symbol_name) {
  std::ifstream file(file_path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return AmdgpuStatus::ErrorKernelNotFound;
  }

  auto size = static_cast<std::size_t>(file.tellg());
  file.seekg(0, std::ios::beg);

  std::vector<char> buffer(size);
  if (!file.read(buffer.data(), static_cast<std::streamsize>(size))) {
    return AmdgpuStatus::ErrorKernelLoad;
  }

  return load_from_memory(device, buffer.data(), size, symbol_name);
}

void KfdKernel::unload() noexcept {
  if (impl_) {
    impl_->cleanup();
  }
}

bool KfdKernel::is_valid() const noexcept {
  return impl_ && impl_->valid;
}

std::uint64_t KfdKernel::kernel_object() const noexcept {
  return impl_ ? impl_->kernel_object : 0;
}

std::uint32_t KfdKernel::group_segment_size() const noexcept {
  return impl_ ? impl_->group_segment_size : 0;
}

std::uint32_t KfdKernel::private_segment_size() const noexcept {
  return impl_ ? impl_->private_segment_size : 0;
}

std::uint32_t KfdKernel::kernarg_segment_size() const noexcept {
  return impl_ ? impl_->kernarg_segment_size : 0;
}

const std::string& KfdKernel::symbol_name() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->symbol_name : empty;
}

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

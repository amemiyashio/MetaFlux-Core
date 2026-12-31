#include "metaflux/compute/kernels/amd_rdna3/native_kernels_blob.hpp"
#include "metaflux/compiler/ir/compute.hpp"
#include "metaflux/compiler/frontends/ptx.hpp"
#include "metaflux/compute/engines/amd_rdna3/worker.hpp"
#include "metaflux/hal/gpu/amd_kfd/session.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/session.hpp"

#ifdef METAFLUX_AMD_UPPER_VULKAN_UNI
#include "metaflux/compute/kernels/vulkan/spirv_kernels_blob.hpp"
#endif

#ifdef METAFLUX_AMD_UPPER_MANAGED
#include <cuda.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace rt = metaflux::runtime;
namespace amd = metaflux::compute::amd_rdna3;
namespace backend = metaflux::backend;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t block_size = 64;
constexpr std::uint32_t repeat_count = 256;
constexpr unsigned pair_count = 20;
constexpr auto sentinel = UINT32_MAX;

void require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::int64_t thread_cpu_ns() {
  timespec ts{};
  require(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0, "thread clock unavailable");
  return std::int64_t{ts.tv_sec} * 1000000000 + ts.tv_nsec;
}

struct Buffers {
  std::vector<std::uint32_t> output, left, right;
  std::uint32_t count;

  explicit Buffers(std::uint32_t capacity)
      : output(capacity), left(capacity), right(capacity), count(capacity - 1) {}

  void seed(std::uint32_t batch) {
    std::fill(output.begin(), output.end(), sentinel);
    for (std::uint32_t i = 0; i < output.size(); ++i) {
      left[i] = 3U * i + batch;
      right[i] = 2U * i + 7U;
    }
  }

  void verify() const {
    for (std::uint32_t i = 0; i < count; ++i)
      require(output[i] == left[i] + right[i], "AddU32 output mismatch");
    require(output[count] == sentinel, "AddU32 wrote past the element count");
  }
};

struct Timing {
  std::int64_t wall_ns;
  std::int64_t cpu_ns;
};

template <typename Launch> Timing measure_block(Launch launch) {
  const auto cpu_start = thread_cpu_ns();
  const auto start = Clock::now();
  for (unsigned i = 0; i < repeat_count; ++i)
    require(launch(), "AMD launch failed");
  const auto stop = Clock::now();
  const auto cpu_time = thread_cpu_ns() - cpu_start;
  const auto wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
  return {wall_time, cpu_time};
}

void emit(const char* arm, const Buffers& buffers, unsigned pair, const Timing& timing) {
  std::cout << arm << ',' << buffers.count << ',' << pair << ',' << repeat_count << ','
            << timing.wall_ns << ',' << timing.cpu_ns;
}

template <typename Launch>
void measure(const char* arm, Buffers& buffers, unsigned pair, Launch launch) {
  buffers.seed(pair);
  const auto timing = measure_block(launch);
  buffers.verify();
  emit(arm, buffers, pair, timing);
  std::cout << '\n';
}

#ifdef METAFLUX_AMD_UPPER_MANAGED
void check_cuda(CUresult status, std::string_view action) {
  if (status != CUDA_SUCCESS) {
    const char* error = nullptr;
    (void)cuGetErrorName(status, &error);
    throw std::runtime_error(std::string(action) + ": " + (error ? error : "CUDA failure"));
  }
}

class ManagedAdd {
public:
  ~ManagedAdd() {
    for (const auto address : addresses_)
      if (address)
        (void)cuMemFree(address);
    if (stream_)
      (void)cuStreamDestroy(stream_);
    if (module_)
      (void)cuModuleUnload(module_);
    if (context_)
      (void)cuCtxDestroy(context_);
  }

  void prepare(const char* ptx, const Buffers& buffers) {
    check_cuda(cuInit(0), "cuInit");
    CUdevice device{};
    check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
#if CUDA_VERSION >= 13000
    check_cuda(cuCtxCreate(&context_, nullptr, 0, device), "cuCtxCreate");
#else
    check_cuda(cuCtxCreate(&context_, 0, device), "cuCtxCreate");
#endif
    check_cuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    check_cuda(cuModuleLoadData(&module_, ptx), "cuModuleLoadData");
    check_cuda(cuModuleGetFunction(&function_, module_, "add_u32"), "cuModuleGetFunction");
    bytes_ = buffers.output.size() * sizeof(std::uint32_t);
    for (auto& address : addresses_)
      check_cuda(cuMemAlloc(&address, bytes_), "cuMemAlloc");
  }

  void upload(const Buffers& buffers) {
    check_cuda(cuMemcpyHtoD(addresses_[0], buffers.output.data(), bytes_), "seed output");
    check_cuda(cuMemcpyHtoD(addresses_[1], buffers.left.data(), bytes_), "upload left");
    check_cuda(cuMemcpyHtoD(addresses_[2], buffers.right.data(), bytes_), "upload right");
  }

  void readback(Buffers& buffers) {
    check_cuda(cuMemcpyDtoH(buffers.output.data(), addresses_[0], bytes_), "read output");
  }

  bool launch(std::uint32_t count, std::uint32_t grid_x) {
    std::array<void*, 4> arguments{&addresses_[0], &addresses_[1], &addresses_[2], &count};
    const auto start = Clock::now();
    const auto submit = cuLaunchKernel(function_, grid_x, 1, 1, block_size, 1, 1, 0, stream_,
                                       arguments.data(), nullptr);
    const auto stop = Clock::now();
    enqueue_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    check_cuda(submit, "cuLaunchKernel");
    check_cuda(cuStreamSynchronize(stream_), "cuStreamSynchronize");
    return true;
  }

  std::int64_t enqueue_ns = 0;

private:
  CUcontext context_{};
  CUstream stream_{};
  CUmodule module_{};
  CUfunction function_{};
  std::array<CUdeviceptr, 3> addresses_{};
  std::size_t bytes_{};
};

template <typename NativeLaunch>
void run_managed(const std::string& ptx, Buffers& direct, std::uint32_t capacity, bool reverse,
                 NativeLaunch launch_native) {
  Buffers client(capacity);
  ManagedAdd managed;
  managed.prepare(ptx.c_str(), client);
  const auto launch_managed = [&] { return managed.launch(client.count, capacity / block_size); };

  const auto native_block = [&](unsigned pair) {
    direct.seed(pair);
    const auto timing = measure_block(launch_native);
    direct.verify();
    if (pair) {
      emit("native", direct, pair, timing);
      std::cout << ",0\n";
    }
  };
  const auto managed_block = [&](unsigned pair) {
    client.seed(pair);
    managed.upload(client);
    managed.enqueue_ns = 0;
    const auto timing = measure_block(launch_managed);
    managed.readback(client);
    client.verify();
    if (pair) {
      emit("managed", client, pair, timing);
      std::cout << ',' << managed.enqueue_ns << '\n';
    }
  };
  for (unsigned pair = 0; pair <= pair_count; ++pair) {
    if ((pair % 2 == 0) != reverse) {
      managed_block(pair);
      native_block(pair);
    } else {
      native_block(pair);
      managed_block(pair);
    }
  }
}
#endif

struct PluginBenchOptions {
  std::string library_path;
  std::string artifact = "hsaco";
  bool async_mode = false;
  bool no_barrier = false;
};

std::vector<std::uint8_t> make_hsaco_envelope(const std::string& symbol_name,
                                              const unsigned char* elf_bytes,
                                              std::size_t elf_size) {
  constexpr char kMagic[8] = {'M', 'F', 'H', 'S', 'A', 'C', 'O', '\0'};
  const auto name_len = static_cast<std::uint32_t>(symbol_name.size());
  std::vector<std::uint8_t> out;
  out.reserve(12U + name_len + elf_size);
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(kMagic),
             reinterpret_cast<const std::uint8_t*>(kMagic) + 8U);
  const auto* len_ptr = reinterpret_cast<const std::uint8_t*>(&name_len);
  out.insert(out.end(), len_ptr, len_ptr + sizeof(name_len));
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(symbol_name.data()),
             reinterpret_cast<const std::uint8_t*>(symbol_name.data()) + name_len);
  out.insert(out.end(), elf_bytes, elf_bytes + elf_size);
  return out;
}

template <typename NativeLaunch>
void run_plugin_bench(const metaflux::compiler::Kernel& kernel, Buffers& native_buffers,
                      std::uint32_t capacity, bool reverse, const PluginBenchOptions& opt,
                      NativeLaunch launch_native) {
  const std::uint64_t bytes = static_cast<std::uint64_t>(capacity) * sizeof(std::uint32_t);
  std::string diagnostic;

  rt::PluginProviderOptions spec;
  spec.provider_id = opt.async_mode ? "plugin_async" : "plugin_sync";
  spec.library_path = opt.library_path;
  spec.device_index = 0U;
  if (opt.artifact == "hsaco") {
    spec.artifact_builder = [](const metaflux::compiler::Kernel&,
                               std::uint32_t) -> std::optional<rt::PluginArtifact> {
      return rt::PluginArtifact{
          make_hsaco_envelope("elementwise_add_i32.kd",
                              g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
                              g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size),
          0U};
    };
  }
#ifdef METAFLUX_AMD_UPPER_VULKAN_UNI
  else if (opt.artifact == "spv2") {
    spec.artifact_builder = [](const metaflux::compiler::Kernel&,
                               std::uint32_t) -> std::optional<rt::PluginArtifact> {
      const auto spv = metaflux::compute::vulkan_uni::find_embedded_kernel("elementwise_add_i32");
      if (spv.empty())
        return std::nullopt;
      return rt::PluginArtifact{std::vector<std::uint8_t>(spv.begin(), spv.end()), 0U};
    };
  }
#endif
  else {
    throw std::runtime_error("unsupported --artifact (expected hsaco or spv2)");
  }

  auto reg = rt::make_registry_from_plugins(std::span<const rt::PluginProviderOptions>(&spec, 1U),
                                            diagnostic, false);
  require(reg.has_value(), diagnostic.empty() ? "plugin registry failed" : diagnostic.c_str());

  rt::Session session(*reg);
  auto prepared = session.prepare(kernel, 0, {});
  require(prepared && prepared->preferred_backend() == rt::BackendKind::Plugin,
          "Session did not prepare plugin AddU32");

  auto d_out = session.allocate_buffer(*prepared, bytes, 256U);
  auto d_lhs = session.allocate_buffer(*prepared, bytes, 256U);
  auto d_rhs = session.allocate_buffer(*prepared, bytes, 256U);
  require(d_out.valid() && d_lhs.valid() && d_rhs.valid(),
          "Session::allocate_buffer failed for plugin");

  Buffers plugin_buffers(capacity);
  const std::array<backend::Argument, 4> dev_args{
      d_out.arg(true),
      d_lhs.arg(false),
      d_rhs.arg(false),
      plugin_buffers.count,
  };
  const std::uint32_t elems_per_wg = (opt.artifact == "hsaco") ? 1024U : 256U;
  const std::uint32_t plugin_grid_x = (plugin_buffers.count + elems_per_wg - 1U) / elems_per_wg;
  const backend::LaunchDimensions dims{plugin_grid_x, 256U, 1U, 1U};
  const auto mode = opt.no_barrier ? backend::LaunchMode::AsyncNoBarrier
                                   : backend::LaunchMode::Async;

  const auto upload_all = [&] {
    require(d_out.upload(plugin_buffers.output.data(), bytes) == MF_SHARED_SUCCESS &&
                d_lhs.upload(plugin_buffers.left.data(), bytes) == MF_SHARED_SUCCESS &&
                d_rhs.upload(plugin_buffers.right.data(), bytes) == MF_SHARED_SUCCESS,
            "DeviceBuffer upload failed");
  };
  const auto download_out = [&] {
    require(d_out.download(plugin_buffers.output.data(), bytes) == MF_SHARED_SUCCESS,
            "DeviceBuffer download failed");
  };

  // Warmup both arms.
  native_buffers.seed(0);
  plugin_buffers.seed(0);
  upload_all();
  for (unsigned i = 0; i < repeat_count; ++i) {
    require(launch_native(), "native warmup failed");
    const auto r = opt.async_mode ? session.launch_async(*prepared, dev_args, dims, {}, mode)
                                  : session.launch(*prepared, dev_args, dims, {});
    require(r.ok(), "plugin warmup failed");
  }
  if (opt.async_mode)
    require(session.synchronize() == MF_SHARED_SUCCESS, "plugin warmup sync failed");
  download_out();
  native_buffers.verify();
  plugin_buffers.verify();

  const char* arm_name = opt.async_mode ? (opt.no_barrier ? "plugin_async_nb" : "plugin_async")
                                        : "plugin_sync";
  const auto run_plugin_block = [&](unsigned pair) {
    plugin_buffers.seed(pair);
    upload_all();
    const auto cpu_start = thread_cpu_ns();
    const auto start = Clock::now();
    if (opt.async_mode) {
      for (unsigned i = 0; i < repeat_count; ++i) {
        const auto r = session.launch_async(*prepared, dev_args, dims, {}, mode);
        require(r.ok(), "plugin async launch failed");
      }
      require(session.synchronize() == MF_SHARED_SUCCESS, "plugin sync failed");
    } else {
      for (unsigned i = 0; i < repeat_count; ++i) {
        const auto r = session.launch(*prepared, dev_args, dims, {});
        require(r.ok(), "plugin sync launch failed");
      }
    }
    const auto stop = Clock::now();
    const auto cpu_time = thread_cpu_ns() - cpu_start;
    const auto wall_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    download_out();
    plugin_buffers.verify();
    emit(arm_name, plugin_buffers, pair, Timing{wall_time, cpu_time});
    std::cout << '\n';
  };

  for (unsigned pair = 0; pair < pair_count; ++pair) {
    const auto direct = [&] { measure("native", native_buffers, pair + 1, launch_native); };
    const auto plugin = [&] { run_plugin_block(pair + 1); };
    if ((pair % 2 != 0) != reverse) {
      plugin();
      direct();
    } else {
      direct();
      plugin();
    }
  }
}

void run(const metaflux::compiler::Kernel& kernel, const std::string& ptx, std::uint32_t capacity,
         bool reverse, bool managed, const PluginBenchOptions& plugin_opt) {
  const auto semantic = metaflux::compiler::recognize_compute(kernel);
  require(semantic && semantic->operation == MF_COMPUTE_SEMANTIC_ADD_U32, "PTX is not AddU32");
  Buffers native_buffers(capacity);
  amd::ExecutionRoute route(std::make_shared<metaflux::execution::amd_kfd::Session>());
  require(route.ready(), "native AMD route unavailable");
  std::string diagnostic;
  auto native_module = route.prepare(*semantic, diagnostic);
  require(native_module && native_module->dispatchable() &&
              native_module->entry_point() == "elementwise_add_i32.kd",
          "native AddU32 module unavailable");

  const auto gpu_view = [](std::vector<std::uint32_t>& words, bool writable) -> amd::LaunchBuffer {
    return {reinterpret_cast<std::byte*>(words.data()), words.size() * sizeof(std::uint32_t),
            writable, 0};
  };
  std::array<amd::LaunchBuffer, 4> native{
      gpu_view(native_buffers.output, true), gpu_view(native_buffers.left, false),
      gpu_view(native_buffers.right, false),
      amd::LaunchBuffer{reinterpret_cast<std::byte*>(&native_buffers.count), sizeof(std::uint32_t),
                        false, 0}};
  const auto grid_x = capacity / block_size;
  const auto launch_native = [&] {
    return route.launch(*native_module, native, native_buffers.count, grid_x, 1, 1, block_size, 1,
                        1, diagnostic);
  };
#ifdef METAFLUX_AMD_UPPER_MANAGED
  if (managed) {
    run_managed(ptx, native_buffers, capacity, reverse, launch_native);
    return;
  }
#else
  (void)ptx;
  require(!managed, "managed mode requires the CUDA provider and pinned headers");
#endif
  if (!plugin_opt.library_path.empty()) {
    run_plugin_bench(kernel, native_buffers, capacity, reverse, plugin_opt, launch_native);
    return;
  }
  Buffers session_buffers(capacity);
  rt::ProviderRegistry providers;
  require(providers.add(rt::make_amd_provider(), diagnostic), "AMD Provider registration failed");
  rt::Session session(providers);
  auto session_module = session.prepare(kernel, 0, {});
  require(session_module &&
              session_module->preferred_backend() == rt::BackendKind::AmdgpuRdna3KfdDirect,
          "Session did not prepare AMD native AddU32");
  const std::array<backend::Argument, 4> arguments{
      backend::BufferArgument{session_buffers.output, true},
      backend::BufferArgument{session_buffers.left, false},
      backend::BufferArgument{session_buffers.right, false}, session_buffers.count};
  const auto launch_session = [&] {
    const auto result = session.launch(*session_module, arguments, {grid_x, block_size, 1, 1}, {});
    return result.ok() && result.memory_active &&
           result.backend == rt::BackendKind::AmdgpuRdna3KfdDirect;
  };

  const auto first = [&](const char* arm, Buffers& buffers, auto launch) {
    buffers.seed(0);
    const auto start = Clock::now();
    const bool completed = launch();
    const auto stop = Clock::now();
    require(completed, "first AMD launch failed");
    buffers.verify();
    std::cerr << "first_launch_ns," << arm << ',' << buffers.count << ','
              << std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count() << '\n';
  };
  if (reverse) {
    first("session", session_buffers, launch_session);
    first("native", native_buffers, launch_native);
  } else {
    first("native", native_buffers, launch_native);
    first("session", session_buffers, launch_session);
  }
  for (unsigned i = 0; i < repeat_count; ++i)
    require(launch_native() && launch_session(), "AMD warmup failed");
  native_buffers.verify();
  session_buffers.verify();

  for (unsigned pair = 0; pair < pair_count; ++pair) {
    const auto direct = [&] { measure("native", native_buffers, pair + 1, launch_native); };
    const auto upper = [&] { measure("session", session_buffers, pair + 1, launch_session); };
    if ((pair % 2 != 0) != reverse) {
      upper();
      direct();
    } else {
      direct();
      upper();
    }
  }
}
} // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2,
            "usage: amd-upper-pair ADD_PTX [--reverse] [--managed] "
            "[--plugin LIB_PATH] [--plugin-mode sync|async|async-nb] [--artifact hsaco|spv2]");
    bool reverse = false, managed = false;
    PluginBenchOptions plugin_opt;
    for (int i = 2; i < argc; ++i) {
      const std::string_view flag(argv[i]);
      if (flag == "--reverse") {
        reverse = true;
      } else if (flag == "--managed") {
        managed = true;
      } else if (flag == "--plugin") {
        require(i + 1 < argc, "--plugin requires a library path");
        plugin_opt.library_path = argv[++i];
      } else if (flag == "--plugin-mode") {
        require(i + 1 < argc, "--plugin-mode requires sync|async|async-nb");
        const std::string_view mode(argv[++i]);
        if (mode == "sync") {
          plugin_opt.async_mode = false;
        } else if (mode == "async") {
          plugin_opt.async_mode = true;
          plugin_opt.no_barrier = false;
        } else if (mode == "async-nb") {
          plugin_opt.async_mode = true;
          plugin_opt.no_barrier = true;
        } else {
          throw std::runtime_error("unsupported --plugin-mode");
        }
      } else if (flag == "--artifact") {
        require(i + 1 < argc, "--artifact requires hsaco|spv2");
        plugin_opt.artifact = argv[++i];
      } else {
        throw std::runtime_error("unsupported benchmark flag");
      }
    }
    std::ifstream input(argv[1]);
    require(input.good(), "cannot open PTX fixture");
    const std::string ptx{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    const auto parsed = metaflux::compiler::ptx::parse(ptx);
    require(parsed.ok(), "PTX parsing failed");
    std::cout << "arm,elements,pair,calls,wall_ns,cpu_ns" << (managed ? ",enqueue_ns\n" : "\n");
    run(*parsed.kernel, ptx, reverse ? 4096 : 64, reverse, managed, plugin_opt);
    run(*parsed.kernel, ptx, reverse ? 64 : 4096, reverse, managed, plugin_opt);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

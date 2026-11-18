#include "metaflux/compiler/compute.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"
#include "metaflux/compute/amd/rdna3/worker.hpp"
#include "metaflux/execution/amd/kfd/session.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/session.hpp"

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

void run(const metaflux::compiler::Kernel& kernel, const std::string& ptx, std::uint32_t capacity,
         bool reverse, bool managed) {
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
    require(argc >= 2, "usage: amd-upper-pair ADD_PTX [--reverse] [--managed]");
    bool reverse = false, managed = false;
    for (int i = 2; i < argc; ++i) {
      const std::string_view flag(argv[i]);
      require(flag == "--reverse" || flag == "--managed", "unsupported benchmark flag");
      reverse |= flag == "--reverse";
      managed |= flag == "--managed";
    }
    std::ifstream input(argv[1]);
    require(input.good(), "cannot open PTX fixture");
    const std::string ptx{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    const auto parsed = metaflux::compiler::ptx::parse(ptx);
    require(parsed.ok(), "PTX parsing failed");
    std::cout << "arm,elements,pair,calls,wall_ns,cpu_ns" << (managed ? ",enqueue_ns\n" : "\n");
    run(*parsed.kernel, ptx, reverse ? 4096 : 64, reverse, managed);
    run(*parsed.kernel, ptx, reverse ? 64 : 4096, reverse, managed);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

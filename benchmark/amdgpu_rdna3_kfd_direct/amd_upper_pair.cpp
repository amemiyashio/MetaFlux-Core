#include "metaflux/compiler/compute.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"
#include "metaflux/compute/amd/rdna3/worker.hpp"
#include "metaflux/execution/amd/kfd/session.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/session.hpp"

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

template <typename Launch>
void measure(const char* arm, Buffers& buffers, unsigned pair, Launch launch) {
  buffers.seed(pair);
  const auto cpu_start = thread_cpu_ns();
  const auto start = Clock::now();
  for (unsigned i = 0; i < repeat_count; ++i)
    require(launch(), "AMD launch failed");
  const auto stop = Clock::now();
  const auto cpu_time = thread_cpu_ns() - cpu_start;
  const auto wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
  buffers.verify();
  std::cout << arm << ',' << buffers.count << ',' << pair << ',' << repeat_count << ',' << wall_time
            << ',' << cpu_time << '\n';
}

void run(const metaflux::compiler::Kernel& kernel, std::uint32_t capacity, bool reverse) {
  const auto semantic = metaflux::compiler::recognize_compute(kernel);
  require(semantic && semantic->operation == MF_COMPUTE_SEMANTIC_ADD_U32, "PTX is not AddU32");
  Buffers native_buffers(capacity), session_buffers(capacity);
  amd::ExecutionRoute route(std::make_shared<metaflux::execution::amd_kfd::Session>());
  require(route.ready(), "native AMD route unavailable");
  std::string diagnostic;
  auto native_module = route.prepare(*semantic, diagnostic);
  require(native_module && native_module->dispatchable() &&
              native_module->entry_point() == "elementwise_add_i32.kd",
          "native AddU32 module unavailable");

  rt::ProviderRegistry providers;
  require(providers.add(rt::make_amd_provider(), diagnostic), "AMD Provider registration failed");
  rt::Session session(providers);
  auto session_module = session.prepare(kernel, 0, {});
  require(session_module &&
              session_module->preferred_backend() == rt::BackendKind::AmdgpuRdna3KfdDirect,
          "Session did not prepare AMD native AddU32");

  const auto gpu_view = [](std::vector<std::uint32_t>& words, bool writable) -> amd::LaunchBuffer {
    return {reinterpret_cast<std::byte*>(words.data()), words.size() * sizeof(std::uint32_t),
            writable, 0};
  };
  std::array<amd::LaunchBuffer, 4> native{
      gpu_view(native_buffers.output, true), gpu_view(native_buffers.left, false),
      gpu_view(native_buffers.right, false),
      amd::LaunchBuffer{reinterpret_cast<std::byte*>(&native_buffers.count), sizeof(std::uint32_t),
                        false, 0}};
  const std::array<backend::Argument, 4> arguments{
      backend::BufferArgument{session_buffers.output, true},
      backend::BufferArgument{session_buffers.left, false},
      backend::BufferArgument{session_buffers.right, false}, session_buffers.count};
  const auto grid_x = capacity / block_size;
  const auto launch_native = [&] {
    return route.launch(*native_module, native, native_buffers.count, grid_x, 1, 1, block_size, 1,
                        1, diagnostic);
  };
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
    require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--reverse"),
            "usage: amd-upper-pair ADD_PTX [--reverse]");
    std::ifstream input(argv[1]);
    require(input.good(), "cannot open PTX fixture");
    const std::string ptx{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    const auto parsed = metaflux::compiler::ptx::parse(ptx);
    require(parsed.ok(), "PTX parsing failed");
    const bool reverse = argc == 3;
    std::cout << "arm,elements,pair,calls,wall_ns,cpu_ns\n";
    run(*parsed.kernel, reverse ? 4096 : 64, reverse);
    run(*parsed.kernel, reverse ? 64 : 4096, reverse);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

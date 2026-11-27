#ifndef METAFLUX_BACKEND_LAUNCH_HPP
#define METAFLUX_BACKEND_LAUNCH_HPP
#include <cstdint>
#include <span>
#include <variant>
namespace metaflux::backend {
enum class BackendKind : std::uint32_t { Cpu=1,Vulkan=2,AmdgpuRdna3KfdDirect=3,Plugin=4 };
struct BufferArgument {
  std::span<std::uint32_t> words;
  bool writable = false;
};
struct Float32Argument { std::uint32_t bits = 0; };
struct Float64Argument { std::uint64_t bits = 0; };
using Argument = std::variant<std::uint32_t,Float32Argument,Float64Argument,BufferArgument>;
struct LaunchDimensions {
  std::uint32_t grid_x = 1;
  std::uint32_t block_x = 1;
  std::uint32_t grid_y = 1;
  std::uint32_t block_y = 1;
};
}
#endif

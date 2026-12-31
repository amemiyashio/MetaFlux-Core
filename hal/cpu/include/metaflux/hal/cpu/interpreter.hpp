#ifndef METAFLUX_BACKEND_CPU_INTERPRETER_HPP
#define METAFLUX_BACKEND_CPU_INTERPRETER_HPP

#include "metaflux/contracts/hal/launch.hpp"
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <variant>

namespace metaflux::backend::cpu {

using backend::Argument;
using backend::BufferArgument;
using backend::Float32Argument;
using backend::Float64Argument;
using backend::LaunchDimensions;

enum class ExecutionError : std::uint32_t {
  InvalidArtifact,
  SchemaMismatch,
  UnsupportedOperation,
  InvalidLaunch,
  ArgumentCount,
  ArgumentType,
  AddressOverflow,
  MisalignedAddress,
  OutOfBounds,
  WriteToReadOnly,
  BarrierDivergence,
  UnsupportedFpEnvironment,
  StepLimit,
  PlacementUnavailable,
  PlacementPinLost,
  System,
  Cancelled,
};

[[nodiscard]] std::string_view execution_error_name(ExecutionError error) noexcept;

struct ExecutionDiagnostic {
  ExecutionError error = ExecutionError::InvalidArtifact;
  std::uint32_t operation = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t block_x = 0;
  std::uint32_t block_y = 0;
  std::uint32_t thread_x = 0;
  std::uint32_t thread_y = 0;
};

struct ExecutionResult {
  std::optional<ExecutionDiagnostic> diagnostic;

  [[nodiscard]] bool ok() const noexcept { return !diagnostic.has_value(); }
};

class CpuExecutor;
class PreparedKernel;

struct PreparedKernelResult final {
  std::unique_ptr<PreparedKernel> kernel;
  std::optional<ExecutionDiagnostic> diagnostic;

  [[nodiscard]] bool ok() const noexcept { return kernel != nullptr; }
};

class PreparedKernel final {
public:
  ~PreparedKernel();

  PreparedKernel(PreparedKernel&&) noexcept;
  PreparedKernel& operator=(PreparedKernel&&) noexcept;
  PreparedKernel(const PreparedKernel&) = delete;
  PreparedKernel& operator=(const PreparedKernel&) = delete;

private:
  struct Impl;

  explicit PreparedKernel(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;

  friend PreparedKernelResult prepare_kernel_ir(std::string_view canonical_kernel_ir);
  friend ExecutionResult execute_kernel_ir(CpuExecutor& executor, const PreparedKernel& kernel,
                                           std::span<const Argument> arguments,
                                           LaunchDimensions launch, std::stop_token cancellation);
};

[[nodiscard]] PreparedKernelResult prepare_kernel_ir(std::string_view canonical_kernel_ir);

[[nodiscard]] ExecutionResult execute_kernel_ir(CpuExecutor& executor,
                                                std::string_view canonical_kernel_ir,
                                                std::span<const Argument> arguments,
                                                LaunchDimensions launch);
[[nodiscard]] ExecutionResult execute_kernel_ir(CpuExecutor& executor,
                                                std::string_view canonical_kernel_ir,
                                                std::span<const Argument> arguments,
                                                LaunchDimensions launch,
                                                std::stop_token cancellation);
[[nodiscard]] ExecutionResult execute_kernel_ir(CpuExecutor& executor, const PreparedKernel& kernel,
                                                std::span<const Argument> arguments,
                                                LaunchDimensions launch,
                                                std::stop_token cancellation);

[[nodiscard]] ExecutionResult execute_kernel_ir(std::string_view canonical_kernel_ir,
                                                std::span<const Argument> arguments,
                                                LaunchDimensions launch);
[[nodiscard]] ExecutionResult execute_kernel_ir(std::string_view canonical_kernel_ir,
                                                std::span<const Argument> arguments,
                                                LaunchDimensions launch,
                                                std::stop_token cancellation);

} // namespace metaflux::backend::cpu

#endif

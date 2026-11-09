#ifndef METAFLUX_RUNTIME_SESSION_HPP
#define METAFLUX_RUNTIME_SESSION_HPP
#include "metaflux/backend/launch.hpp"
#include "metaflux/shared/device.h"
#include <memory>
#include <span>
#include <stop_token>
#include <string>
namespace metaflux::compiler { struct Kernel; }
namespace metaflux::runtime {
using backend::BackendKind;
// A validated CPU executable supplied by the host's compilation/cache policy.
// It borrows its prepared artifact; destroy the runtime Kernel before that owner.
struct CpuKernel {
  void* state = nullptr;
  mf_shared_status_v1 (*launch)(void*,std::span<const backend::Argument>,
                               backend::LaunchDimensions,std::stop_token) = nullptr;
  const char* executor_name = "cpu-interpreter";
  bool accesses_global_memory = false;
};
struct LaunchResult {
  mf_shared_status_v1 status = MF_SHARED_SYSTEM_ERROR;
  BackendKind backend = BackendKind::Cpu;
  bool memory_active = false;
  const char* executor_name = "cpu-interpreter";
  std::string diagnostic;
  [[nodiscard]] bool ok() const noexcept { return status==MF_SHARED_SUCCESS; }
};
class Kernel final {
public:
  struct State;
  ~Kernel();
  Kernel(const Kernel&)=delete;
  Kernel& operator=(const Kernel&)=delete;
  [[nodiscard]] BackendKind preferred_backend() const noexcept;
private:
  Kernel();
  std::unique_ptr<State> state_;
  friend class Session;
};
class Session final {
public:
  Session();
  ~Session();
  Session(const Session&)=delete;
  Session& operator=(const Session&)=delete;
  [[nodiscard]] std::unique_ptr<Kernel> prepare(const compiler::Kernel&,std::uint32_t operation,
                                               CpuKernel);
  [[nodiscard]] LaunchResult launch(Kernel&,std::span<const backend::Argument>,
                                    backend::LaunchDimensions,std::stop_token);
private:
  struct State;
  std::unique_ptr<State> state_;
};
}
#endif

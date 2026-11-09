#ifndef METAFLUX_RUNTIME_SESSION_HPP
#define METAFLUX_RUNTIME_SESSION_HPP
#include "metaflux/runtime/provider.hpp"
#include "metaflux/shared/device.h"
#include <memory>
#include <span>
#include <stop_token>
#include <string>
namespace metaflux::compiler {
struct Kernel;
}
namespace metaflux::runtime {
class Kernel final {
public:
  struct State;
  ~Kernel();
  Kernel(const Kernel&) = delete;
  Kernel& operator=(const Kernel&) = delete;
  [[nodiscard]] BackendKind preferred_backend() const noexcept;

private:
  Kernel();
  std::unique_ptr<State> state_;
  friend class Session;
};
class Session final {
public:
  Session(); // CPU-only; no target probing.
  explicit Session(const ProviderRegistry&);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  [[nodiscard]] std::unique_ptr<Kernel> prepare(const compiler::Kernel&, std::uint32_t operation,
                                                CpuKernel);
  [[nodiscard]] LaunchResult launch(Kernel&, std::span<const backend::Argument>,
                                    backend::LaunchDimensions, std::stop_token);

private:
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace metaflux::runtime
#endif

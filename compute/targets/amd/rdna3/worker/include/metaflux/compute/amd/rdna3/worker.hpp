#ifndef METAFLUX_COMPUTE_AMD_RDNA3_WORKER_HPP
#define METAFLUX_COMPUTE_AMD_RDNA3_WORKER_HPP



#include "metaflux/compute/dispatch.h"
#include "metaflux/contracts/operator/semantic.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace metaflux::execution::amd_kfd { class Session; }
namespace metaflux::compute::amd_rdna3 {

// One routed native AMD GPU compute kernel module
class KernelModule final {
public:
  KernelModule();
  ~KernelModule();
  KernelModule(KernelModule&&) noexcept;
  KernelModule& operator=(KernelModule&&) noexcept;
  KernelModule(const KernelModule&) = delete;
  KernelModule& operator=(const KernelModule&) = delete;

  struct State;

  [[nodiscard]] State* state() noexcept { return state_.get(); }
  [[nodiscard]] const State* state() const noexcept { return state_.get(); }
  [[nodiscard]] std::string_view entry_point() const noexcept;
  [[nodiscard]] bool dispatchable() const noexcept;
  [[nodiscard]] std::uint32_t kernel_operation() const noexcept;
  [[nodiscard]] std::uint32_t operation() const noexcept;

private:
  std::unique_ptr<State> state_;
};

// One launch buffer view: host bytes and writability mark
using LaunchBuffer = mf_compute_buffer;

class ExecutionRoute final {
public:
  explicit ExecutionRoute(std::shared_ptr<execution::amd_kfd::Session>);
  ~ExecutionRoute();
  ExecutionRoute(const ExecutionRoute&) = delete;
  ExecutionRoute& operator=(const ExecutionRoute&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] mf_compute_context compute_context() noexcept;
  [[nodiscard]] std::unique_ptr<KernelModule> prepare(const mf_compute_semantic_v1&,std::string&);

  // Prepares a kernel module from Kernel IR and operation opcode
  [[nodiscard]] std::unique_ptr<KernelModule> prepare(std::string_view entry_point,
                                                                         std::uint32_t kernel_operation,
                                                                         std::string& diagnostic);

  // Launches kernel with zero syscalls on hot path
  [[nodiscard]] bool launch(KernelModule& module,
                            std::span<const LaunchBuffer> buffers,
                            std::uint32_t element_count,
                            std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
                            std::uint32_t block_x, std::uint32_t block_y, std::uint32_t block_z,
                            std::string& diagnostic);

  // Launches macro-pipelined SwiGLU FFN block (Gate+Up -> SiLU -> Down) with multi-packet doorbell coalescing
  [[nodiscard]] bool launch_swiglu_pipeline(KernelModule& swiglu_module,
                                            KernelModule& down_module,
                                            std::span<const LaunchBuffer> buffers,
                                            std::uint32_t n, std::uint32_t k,
                                            std::string& diagnostic);

  struct State;

private:
  static mf_backend_status_v1 execute_request(mf_compute_context*,const mf_compute_call*);
  [[nodiscard]] bool execute(KernelModule&,std::span<const LaunchBuffer>,std::uint32_t,
      std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,std::string&);
  [[nodiscard]] bool execute_pipeline(KernelModule&,KernelModule&,
      std::span<const LaunchBuffer>,std::uint32_t,std::uint32_t,std::string&);

  std::unique_ptr<State> state_;

  friend class WorkerTestAccess;
  execution::amd_kfd::Session& execution_session() noexcept;
};

} // namespace metaflux::compute::amd_rdna3

#endif // METAFLUX_COMPUTE_AMD_RDNA3_WORKER_HPP

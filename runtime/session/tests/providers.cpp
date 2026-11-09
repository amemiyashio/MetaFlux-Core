#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/runtime/session.hpp"
#include <array>
#include <cassert>
#include <iostream>
using namespace metaflux;
namespace rt = runtime;
struct Counts {
  int prepared = 0, launched = 0, live_calls = 0, destroyed = 0, cpu = 0;
};
class Call final : public rt::PreparedCall {
  Counts& counts_;
  bool admit_;
  bool fail_;

public:
  Call(Counts& c, bool admit, bool fail) : counts_(c), admit_(admit), fail_(fail) {
    ++counts_.live_calls;
  }
  ~Call() override { --counts_.live_calls; }
  rt::BackendKind backend() const noexcept override { return rt::BackendKind::Vulkan; }
  bool supports(const rt::LaunchRequest& r) const noexcept override {
    return admit_ && r.native_compatible;
  }
  rt::LaunchResult launch(const rt::LaunchRequest& r) override {
    ++counts_.launched;
    assert(r.buffers.size() == r.arguments.size());
    assert(r.buffers[0].writable && r.buffers[1].size_bytes == 4);
    assert(*reinterpret_cast<const std::uint32_t*>(r.buffers[1].bytes) == 17);
    rt::LaunchResult result;
    result.backend = backend();
    result.executor_name = "test-provider";
    result.status = fail_ ? MF_SHARED_DEVICE_LOST : MF_SHARED_SUCCESS;
    if (!fail_) {
      auto output = std::get<backend::BufferArgument>(r.arguments[0]);
      output.words[0] = 17U * 3U + 1U;
    }
    return result;
  }
};
class Probe final : public rt::Provider {
  Counts& counts_;

public:
  rt::ProviderDescriptor identity{"probe", rt::provider_interface_version, rt::Program};
  bool admit = true, fail = false, available = true;
  explicit Probe(Counts& c) : counts_(c) {}
  ~Probe() override {
    assert(counts_.live_calls == 0);
    ++counts_.destroyed;
  }
  rt::ProviderDescriptor descriptor() const override { return identity; }
  std::unique_ptr<rt::PreparedCall> prepare(const rt::PrepareRequest&) override {
    ++counts_.prepared;
    if (!available)
      return {};
    return std::make_unique<Call>(counts_, admit, fail);
  }
};
static mf_shared_status_v1 cpu(void* state, std::span<const backend::Argument> args,
                               backend::LaunchDimensions, std::stop_token) {
  ++static_cast<Counts*>(state)->cpu;
  std::get<backend::BufferArgument>(args[0]).words[0] = 99;
  return MF_SHARED_SUCCESS;
}
int main() {
  compiler::Kernel input{};
  std::array<std::uint32_t, 1> output{};
  const std::array<backend::Argument, 2> args{backend::BufferArgument{output, true},
                                              std::uint32_t{17}};
  std::string diagnostic;
  Counts counts;
  rt::ProviderRegistry registry;
  assert(!registry.add({}, diagnostic) && !diagnostic.empty());
  auto probe = std::make_shared<Probe>(counts);
  probe->identity.interface_version = 99;
  assert(!registry.add(probe, diagnostic));
  probe->identity.interface_version = 1;
  probe->identity.capabilities = 0;
  assert(!registry.add(probe, diagnostic));
  probe->identity.capabilities = rt::Program;
  probe->identity.id.clear();
  assert(!registry.add(probe, diagnostic));
  probe->identity.id = "probe";
  assert(registry.add(probe, diagnostic) && diagnostic.empty());
  assert(!registry.add(probe, diagnostic));
  assert(registry.add(rt::make_cpu_provider(), diagnostic));
  rt::Session session(registry), foreign;
  auto module = session.prepare(input, 0, {&counts, cpu, "cpu", true});
  assert(module && module->preferred_backend() == rt::BackendKind::Vulkan);
  assert(foreign.launch(*module, args, {}, {}).status == MF_SHARED_STALE_HANDLE);
  std::stop_source stop;
  stop.request_stop();
  assert(session.launch(*module, args, {}, stop.get_token()).status == MF_SHARED_STALE_HANDLE);
  assert(counts.launched == 0 && counts.cpu == 0);
  assert(session.launch(*module, args, {}, {}).ok() && output[0] == 52 && counts.cpu == 0);

  probe->fail = true;
  auto failed = session.prepare(input, 0, {&counts, cpu, "cpu", true});
  output[0] = 0;
  assert(session.launch(*failed, args, {}, {}).status == MF_SHARED_DEVICE_LOST);
  assert(output[0] == 0 && counts.cpu == 0); // No retry after attempted execution.

  probe->fail = false;
  probe->admit = false;
  auto rejected = session.prepare(input, 0, {&counts, cpu, "cpu", true});
  assert(session.launch(*rejected, args, {}, {}).ok() && output[0] == 99 && counts.cpu == 1);
  const int prepared = counts.prepared;
  auto math = session.prepare(input, 7, {&counts, cpu, "cpu", true});
  assert(math && counts.prepared == prepared); // Capability filtering precedes prepare.
  assert(session.launch(*math, args, {}, {}).ok());

  probe->admit = true;
  auto wide = session.prepare(input, 0, {&counts, cpu, "cpu", true});
  const std::array<backend::Argument, 2> wide_args{backend::BufferArgument{output, true},
                                                   backend::Float64Argument{0}};
  const int launched = counts.launched;
  assert(session.launch(*wide, wide_args, {}, {}).ok() && counts.launched == launched);
  rt::ProviderRegistry empty;
  rt::Session snapshot(empty);
  assert(empty.add(rt::make_cpu_provider(), diagnostic));
  assert(!snapshot.prepare(input, 0, {&counts, cpu, "cpu", true}));
  rt::Session default_cpu;
  assert(!default_cpu.prepare(input, 0, {}));
  assert(default_cpu.prepare(input, 0, {&counts, cpu, "cpu", true}));
  auto cpu_owner = std::make_shared<Counts>();
  std::weak_ptr<Counts> weak_cpu = cpu_owner;
  auto retained_cpu =
      default_cpu.prepare(input, 0, {cpu_owner.get(), cpu, "owned-cpu", true, cpu_owner});
  cpu_owner.reset();
  assert(!weak_cpu.expired());
  assert(default_cpu.launch(*retained_cpu, args, {}, {}).ok());
  assert(weak_cpu.lock()->cpu == 1);
  retained_cpu.reset();
  assert(weak_cpu.expired());
  Counts lifetime;
  std::unique_ptr<rt::Kernel> retained;
  {
    rt::ProviderRegistry isolated;
    assert(isolated.add(std::make_shared<Probe>(lifetime), diagnostic));
    rt::Session owner(isolated);
    retained = owner.prepare(input, 0, {});
    assert(retained && lifetime.live_calls == 1);
  }
  assert(lifetime.destroyed == 0 && lifetime.live_calls == 1);
  retained.reset();
  assert(lifetime.destroyed == 1 && lifetime.live_calls == 0);
  std::cout << "Provider capability selection, numerical dispatch, no-retry errors, snapshots and "
               "retained owners passed\n";
}

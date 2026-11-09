#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/runtime/backend_plugin.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
using metaflux::runtime::BackendPlugin;
extern "C" const mf_backend_api_v1* mf_backend_get_api_v1(void);
struct Counts {
  int created = 0, destroyed = 0;
};
static void log(void* context, std::uint32_t level, const char*, std::uint64_t) {
  auto& counts = *static_cast<Counts*>(context);
  if (level == 1)
    ++counts.created;
  if (level == 2)
    ++counts.destroyed;
}
int main(int argc, char** argv) {
  assert(argc == 4);
  std::string diagnostic;
  Counts static_counts;
  auto builtin =
      BackendPlugin::builtin(mf_backend_get_api_v1(), MF_BACKEND_CAP_COMPILE, diagnostic);
  assert(builtin);
  mf_backend_host_api_v1 static_host{MF_BACKEND_ABI_VERSION_1, sizeof(static_host), &static_counts,
                                     log, nullptr};
  auto static_instance = builtin->create(static_host, diagnostic);
  assert(static_instance && static_counts.created == 1);
  builtin.reset();
  static_instance.reset();
  assert(static_counts.destroyed == 1);
  assert(!BackendPlugin::load("", 0, diagnostic));
  assert(!BackendPlugin::load(std::string(argv[1]) + ".absent", 0, diagnostic));
  assert(!BackendPlugin::load(argv[2], 0, diagnostic)); // Wrong ABI.
  assert(!BackendPlugin::load(argv[3], 0, diagnostic)); // Missing symbol.
  assert(!BackendPlugin::load(argv[1], MF_BACKEND_CAP_LAUNCH, diagnostic));
  auto plugin = BackendPlugin::load(argv[1], MF_BACKEND_CAP_COMPILE, diagnostic);
  assert(plugin && diagnostic.empty());
  Counts counts;
  mf_backend_host_api_v1 host{MF_BACKEND_ABI_VERSION_1, sizeof(host), &counts, log, nullptr};
  auto invalid = host;
  invalid.abi_version = 99;
  assert(!plugin->create(invalid, diagnostic) && counts.created == 0);
  invalid = host;
  invalid.extensions = &counts;
  assert(!plugin->create(invalid, diagnostic) && counts.destroyed == 0);
  auto first = plugin->create(host, diagnostic);
  auto second = plugin->create(host, diagnostic);
  assert(first && second && first->handle() != second->handle() && counts.created == 2);
  auto broken = first->api();
  broken.compile = nullptr;
  assert(!BackendPlugin::builtin(&broken, 0, diagnostic));
  broken = first->api();
  broken.header.struct_size = sizeof(mf_backend_api_header_v1);
  assert(!BackendPlugin::builtin(&broken, 0, diagnostic));
  assert(!BackendPlugin::builtin(nullptr, 0, diagnostic));
  // Releasing the library handle must not unload code used by live instances.
  std::weak_ptr<BackendPlugin> weak = plugin;
  plugin.reset();
  assert(!weak.expired());
  host = {}; // The instance owns its host table, including the destroy callback.
  second.reset();
  assert(counts.destroyed == 1 && !weak.expired());
  std::uint32_t count = 0;
  assert(first->api().enumerate_devices(first->handle(), &count, nullptr) == MF_BACKEND_SUCCESS &&
         count == 1);
  std::uint32_t input = 17, output = 0;
  mf_backend_compile_request_v1 request{};
  request.struct_size = sizeof(request);
  request.input_bytes = reinterpret_cast<const std::uint8_t*>(&input);
  request.input_size = sizeof(input);
  std::uint64_t bytes = sizeof(output);
  assert(first->api().compile(first->handle(), &request, reinterpret_cast<std::uint8_t*>(&output),
                              &bytes) == MF_BACKEND_SUCCESS);
  assert(output == 52 && bytes == sizeof(output));
  first.reset();
  assert(counts.destroyed == 2 && weak.expired());
  std::cout << "Dynamic backend ABI rejection, actual callback output and instance/library "
               "retention passed\n";
}

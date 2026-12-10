#include "server.hpp"
#include "server_nvme.hpp"

#include "compiler_worker.hpp"
#include "execution.hpp"

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <unistd.h>

#ifndef METAFLUX_PROJECT_VERSION
#error "METAFLUX_PROJECT_VERSION must be supplied by the build"
#endif

namespace {

std::string default_socket_path() {
  if (const char* configured = std::getenv("METAFLUX_SOCKET");
      configured != nullptr && configured[0] != '\0') {
    return configured;
  }
  if (const char* runtime_directory = std::getenv("XDG_RUNTIME_DIR");
      runtime_directory != nullptr && runtime_directory[0] != '\0') {
    return std::string(runtime_directory) + "/metafluxd.sock";
  }
  return "/run/user/" + std::to_string(static_cast<unsigned long long>(geteuid())) +
         "/metafluxd.sock";
}

} // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "--compiler-worker-v1") {
    std::int64_t parent_process_id = -1;
    const std::string_view encoded_parent(argv[2]);
    const auto parsed = std::from_chars(
        encoded_parent.data(), encoded_parent.data() + encoded_parent.size(), parent_process_id);
    if (encoded_parent.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != encoded_parent.data() + encoded_parent.size()) {
      return 64;
    }
    return metaflux::service::run_compiler_worker_process(parent_process_id);
  }
  if (argc == 2 && std::string_view(argv[1]) == "--version") {
    std::cout << "metafluxd " << METAFLUX_PROJECT_VERSION << '\n';
    return 0;
  }
  if (argc == 3 && std::string_view(argv[1]) == "--prewarm-aot") {
    try {
      const auto configuration = metaflux::service::cpu_execution_configuration_from_environment();
      if (!configuration.ok()) {
        std::cerr << "metafluxd: CPU execution configuration failed: " << configuration.diagnostic
                  << '\n';
        return 64;
      }
      const auto result =
          metaflux::service::prewarm_aot_file(*configuration.configuration, argv[2]);
      if (!result.success) {
        std::cerr << "metafluxd: AOT prewarm failed: " << result.diagnostic << '\n';
        return 1;
      }
      std::cout << "metafluxd: AOT prewarm " << (result.compiled ? "compiled" : "hit")
                << " cache-key=" << result.cache_key << '\n';
    } catch (const std::exception& error) {
      std::cerr << "metafluxd: AOT prewarm failed: " << error.what() << '\n';
      return 1;
    }
    return 0;
  }

  std::string socket_path = default_socket_path();
  bool nvme_check_only = false;
  bool nvme_check_json = false;
  auto require_arg = [&](int& i, std::string_view flag) -> const char* {
    if (i + 1 >= argc) {
      std::cerr << "metafluxd: missing value for " << flag << '\n';
      return nullptr;
    }
    return argv[++i];
  };
  auto is_valid_u32 = [](std::string_view sv) -> bool {
    std::uint32_t out = 0U;
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    return !sv.empty() && res.ec == std::errc{} && res.ptr == sv.data() + sv.size();
  };

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--socket") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      socket_path = val;
    } else if (arg == "--power-mode") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      const std::string_view sv(val);
      if (sv != "auto" && sv != "efficiency" && sv != "performance" && sv != "custom") {
        std::cerr << "metafluxd: invalid --power-mode: " << sv << '\n';
        return 64;
      }
      setenv("METAFLUX_POWER_MODE", val, 1);
    } else if (arg == "--power-efficiency-tier") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      const std::string_view sv(val);
      if (sv != "auto" && sv != "sweetspot" && sv != "eco_1100") {
        std::cerr << "metafluxd: invalid --power-efficiency-tier: " << sv << '\n';
        return 64;
      }
      setenv("METAFLUX_POWER_EFFICIENCY_TIER", val, 1);
    } else if (arg == "--power-config") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      setenv("METAFLUX_POWER_CONFIG", val, 1);
    } else if (arg == "--power-ppt-watts") {
      const char* val = require_arg(i, arg);
      if (val == nullptr || !is_valid_u32(val)) {
        std::cerr << "metafluxd: invalid --power-ppt-watts\n";
        return 64;
      }
      setenv("METAFLUX_POWER_PPT_WATTS", val, 1);
    } else if (arg == "--power-max-sclk-mhz") {
      const char* val = require_arg(i, arg);
      if (val == nullptr || !is_valid_u32(val)) {
        std::cerr << "metafluxd: invalid --power-max-sclk-mhz\n";
        return 64;
      }
      setenv("METAFLUX_POWER_SCLK_MAX_MHZ", val, 1);
    } else if (arg == "--power-spin-us") {
      const char* val = require_arg(i, arg);
      if (val == nullptr || !is_valid_u32(val)) {
        std::cerr << "metafluxd: invalid --power-spin-us\n";
        return 64;
      }
      setenv("METAFLUX_POWER_SPIN_US", val, 1);
    } else if (arg == "--power-sysfs") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      const std::string_view sv(val);
      if (sv != "auto" && sv != "off" && sv != "strict") {
        std::cerr << "metafluxd: invalid --power-sysfs: " << sv << '\n';
        return 64;
      }
      setenv("METAFLUX_POWER_SYSFS", val, 1);
    } else if (arg == "--power-allow-platform-profile") {
      setenv("METAFLUX_POWER_ALLOW_PLATFORM_PROFILE", "1", 1);
    } else if (arg == "--power-elevation") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      const std::string_view sv(val);
      if (sv != "auto" && sv != "off" && sv != "helper" && sv != "pkexec" && sv != "bootstrap") {
        std::cerr << "metafluxd: invalid --power-elevation: " << sv << '\n';
        return 64;
      }
      setenv("METAFLUX_POWER_ELEVATION", val, 1);
    } else if (arg == "--nvme-auto") {
      setenv("METAFLUX_NVME_AUTO", "1", 1);
    } else if (arg == "--nvme-check") {
      nvme_check_only = true;
    } else if (arg == "--json") {
      nvme_check_json = true;
    } else if (arg == "--nvme-dir") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      setenv("METAFLUX_NVME_DIR", val, 1);
    } else if (arg == "--nvme-cache-dir") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      setenv("METAFLUX_NVME_CACHE_DIR", val, 1);
    } else if (arg == "--nvme-slot-dir") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      setenv("METAFLUX_NVME_SLOT_DIR", val, 1);
    } else if (arg == "--nvme-http-port") {
      const char* val = require_arg(i, arg);
      if (val == nullptr || !is_valid_u32(val)) {
        std::cerr << "metafluxd: invalid --nvme-http-port\n";
        return 64;
      }
      setenv("METAFLUX_NVME_HTTP_PORT", val, 1);
    } else if (arg == "--nvme-upstream-port") {
      const char* val = require_arg(i, arg);
      if (val == nullptr || !is_valid_u32(val)) {
        std::cerr << "metafluxd: invalid --nvme-upstream-port\n";
        return 64;
      }
      setenv("METAFLUX_NVME_UPSTREAM_PORT", val, 1);
    } else if (arg == "--nvme-model") {
      const char* val = require_arg(i, arg);
      if (val == nullptr) return 64;
      setenv("METAFLUX_NVME_MODEL", val, 1);
    } else {
      std::cerr << "usage: metafluxd [--socket PATH] [--power-mode auto|efficiency|performance|custom] "
                   "[--power-efficiency-tier sweetspot|eco_1100] [--power-config PATH] "
                   "[--power-ppt-watts W] [--power-max-sclk-mhz MHZ] [--power-spin-us US] "
                   "[--power-sysfs auto|off|strict] [--power-elevation auto|off|helper|pkexec|bootstrap] "
                   "[--power-allow-platform-profile] "
                   "[--nvme-auto] [--nvme-dir DIR] [--nvme-cache-dir DIR] [--nvme-slot-dir DIR] "
                   "[--nvme-http-port PORT] [--nvme-upstream-port PORT] [--nvme-model NAME] "
                   "| --nvme-check [--json] | --prewarm-aot PTX | --version\n";
      return 64;
    }
  }
  if (nvme_check_only) {
    return metaflux::service::run_nvme_check_cli(nvme_check_json);
  }
  return metaflux::service::run(socket_path);
}

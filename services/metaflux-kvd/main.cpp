#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "kvd_engine.hpp"
#include "kvd_http.hpp"

static metaflux::kvd::KvHttpServer* g_active_server = nullptr;

static void handle_signal(int /*sig*/) {
  if (g_active_server != nullptr) {
    g_active_server->stop();
  }
}

static void print_usage(void) {
  std::fprintf(
      stderr,
      "Usage: metaflux-kvd <command> [options]\n"
      "Commands:\n"
      "  --check                           Run NVMe self-check & open KV store\n"
      "  --serve                           Run HTTP prefix-caching sidecar proxy\n"
      "  --save-slot MODEL KEY FILE        Persist llama-server slot file\n"
      "  --restore-slot MODEL KEY OUTFILE  Restore persisted slot file\n"
      "Options:\n"
      "  --store-dir DIR                   KV store directory (default: .)\n"
      "  --cache-dir DIR                   Profile cache directory\n"
      "  --slot-cache-dir DIR              Shared llama-server --slot-save-path\n"
      "  --listen-port PORT                HTTP listen port (default: 8090)\n"
      "  --upstream-port PORT              Upstream llama-server port (default: 8080)\n"
      "  --model NAME                      Default model tag (default: default)\n"
      "  --skip-calib                      Static probe only\n"
      "  --json                            Emit JSON report for --check\n");
}

int main(int argc, char** argv) {
  metaflux::kvd::KvDaemonOptions opts;
  opts.store_dir = ".";
  metaflux::kvd::KvHttpServerConfig http_cfg;

  bool cmd_check = false;
  bool cmd_serve = false;
  bool cmd_save = false;
  bool cmd_restore = false;
  bool emit_json = false;
  std::string model_id;
  std::string prefix_key;
  std::string file_path;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--check") == 0) {
      cmd_check = true;
    } else if (std::strcmp(argv[i], "--serve") == 0) {
      cmd_serve = true;
    } else if (std::strcmp(argv[i], "--save-slot") == 0 && i + 3 < argc) {
      cmd_save = true;
      model_id = argv[++i];
      prefix_key = argv[++i];
      file_path = argv[++i];
    } else if (std::strcmp(argv[i], "--restore-slot") == 0 && i + 3 < argc) {
      cmd_restore = true;
      model_id = argv[++i];
      prefix_key = argv[++i];
      file_path = argv[++i];
    } else if (std::strcmp(argv[i], "--store-dir") == 0 && i + 1 < argc) {
      opts.store_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--cache-dir") == 0 && i + 1 < argc) {
      opts.cache_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--slot-cache-dir") == 0 && i + 1 < argc) {
      http_cfg.slot_cache_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--listen-port") == 0 && i + 1 < argc) {
      http_cfg.listen_port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--upstream-port") == 0 && i + 1 < argc) {
      http_cfg.upstream_port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      http_cfg.default_model = argv[++i];
    } else if (std::strcmp(argv[i], "--skip-calib") == 0) {
      opts.skip_calibration = true;
    } else if (std::strcmp(argv[i], "--json") == 0) {
      emit_json = true;
    } else if (std::strcmp(argv[i], "-h") == 0 ||
               std::strcmp(argv[i], "--help") == 0) {
      print_usage();
      return 0;
    } else {
      print_usage();
      return 2;
    }
  }

  if (!cmd_check && !cmd_serve && !cmd_save && !cmd_restore) {
    cmd_check = true;
  }

  metaflux::kvd::KvDaemonEngine engine;
  int rc = engine.initialize(opts);
  if (rc != MF_KV_OK) {
    std::fprintf(stderr, "metaflux-kvd: initialize failed (rc=%d)\n", rc);
    return 1;
  }

  if (cmd_serve) {
    if (http_cfg.slot_cache_dir.empty()) {
      http_cfg.slot_cache_dir = opts.store_dir + "/slots";
    }
    metaflux::kvd::KvHttpServer server(engine, http_cfg);
    int bound = server.start();
    if (bound <= 0) {
      std::fprintf(stderr, "metaflux-kvd: failed to bind HTTP port %u\n",
                   static_cast<unsigned>(http_cfg.listen_port));
      return 1;
    }
    g_active_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::fprintf(stderr,
                 "metaflux-kvd: listening on %s:%d -> upstream %s:%u\n"
                 "metaflux-kvd: %s\n",
                 http_cfg.listen_host.c_str(), bound,
                 http_cfg.upstream_host.c_str(),
                 static_cast<unsigned>(http_cfg.upstream_port),
                 engine.summary_line().c_str());
    std::fflush(stderr);
    server.serve_forever();
    g_active_server = nullptr;
    engine.flush();
    return 0;
  }

  if (cmd_check) {
    if (emit_json) {
      std::printf("%s\n", engine.report_json().c_str());
    } else {
      mf_kvstore_stats_t st = engine.stats();
      std::printf("%s\n", engine.summary_line().c_str());
      std::printf("  kvstore: entries=%llu live_bytes=%llu quota=%.1fGiB\n",
                  static_cast<unsigned long long>(st.entry_count),
                  static_cast<unsigned long long>(st.live_bytes),
                  static_cast<double>(st.disk_quota_bytes) /
                      (1024.0 * 1024.0 * 1024.0));
    }
    return 0;
  }

  if (cmd_save) {
    rc = engine.save_slot_file(model_id, prefix_key, file_path);
    if (rc != MF_KV_OK) {
      std::fprintf(stderr, "metaflux-kvd: save-slot failed (rc=%d)\n", rc);
      return 1;
    }
    std::printf("metaflux-kvd: saved slot (%s/%s)\n", model_id.c_str(),
                prefix_key.c_str());
    return 0;
  }

  if (cmd_restore) {
    rc = engine.restore_slot_file(model_id, prefix_key, file_path);
    if (rc != MF_KV_OK) {
      std::fprintf(stderr, "metaflux-kvd: restore-slot failed (rc=%d)\n", rc);
      return 1;
    }
    std::printf("metaflux-kvd: restored slot (%s/%s) -> %s\n", model_id.c_str(),
                prefix_key.c_str(), file_path.c_str());
    return 0;
  }

  return 0;
}

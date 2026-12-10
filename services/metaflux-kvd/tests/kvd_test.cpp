#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "kvd_engine.hpp"

namespace fs = std::filesystem;

static std::string make_temp_dir(const char* tag) {
  const char* base = std::getenv("TMPDIR");
  if (base == nullptr || base[0] == '\0') base = "/tmp";
  std::string tmpl = std::string(base) + "/mf_kvd_" + tag + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* res = mkdtemp(buf.data());
  assert(res != nullptr);
  return std::string(res);
}

int main() {
  const std::string dir = make_temp_dir("persist");
  const std::string slot_in = dir + "/slot_in.bin";
  const std::string slot_out = dir + "/slot_out.bin";

  std::vector<uint8_t> kv_blob(256U * 1024U);
  for (size_t i = 0; i < kv_blob.size(); ++i) {
    kv_blob[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
  }
  std::vector<uint8_t> slot_blob(96U * 1024U + 37U);
  for (size_t i = 0; i < slot_blob.size(); ++i) {
    slot_blob[i] = static_cast<uint8_t>((i * 41U + 7U) & 0xFFU);
  }
  {
    std::ofstream f(slot_in, std::ios::binary | std::ios::trunc);
    assert(f.is_open());
    f.write(reinterpret_cast<const char*>(slot_blob.data()),
            static_cast<std::streamsize>(slot_blob.size()));
    assert(f.good());
  }

  metaflux::kvd::KvDaemonOptions opts;
  opts.store_dir = dir;
  opts.cache_dir = dir;
  opts.quick_calibrate = true;
  opts.skip_calibration = false;
  opts.override_disk_quota_bytes = 8ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 8ULL * 1024ULL * 1024ULL;

  /* 1. Cold start: runs live NVMe self-check + calibration and saves profile. */
  {
    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(opts) == MF_KV_OK);
    auto rep = engine.selfcheck_report();
    assert(rep.config.chunk_bytes >= 4096U);
    assert(!engine.summary_line().empty());
    std::printf("Cold start: %s\n", engine.summary_line().c_str());

    assert(engine.save_prefix_state("Qwen2.5-7B-Q4_K_M", "sys-prefix-v1",
                                    kv_blob) == MF_KV_OK);
    assert(engine.save_slot_file("Qwen2.5-7B-Q4_K_M", "slot-4k-v1", slot_in) ==
           MF_KV_OK);
    assert(engine.flush() == MF_KV_OK);
    engine.shutdown();
  }

  /* 2. Warm restart: MUST hit fingerprinted profile cache (no re-calibration)
   * and restore both KV prefix and llama-server slot file bit-for-bit. */
  {
    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(opts) == MF_KV_OK);
    auto rep = engine.selfcheck_report();
    assert(rep.from_cache == 1U);
    assert(rep.calibration_ran == 0U);
    std::printf("Warm restart: %s\n", engine.summary_line().c_str());

    assert(engine.has_prefix_state("Qwen2.5-7B-Q4_K_M", "sys-prefix-v1"));
    std::vector<uint8_t> got_kv;
    assert(engine.restore_prefix_state("Qwen2.5-7B-Q4_K_M", "sys-prefix-v1",
                                       got_kv) == MF_KV_OK);
    assert(got_kv == kv_blob);

    assert(engine.restore_slot_file("Qwen2.5-7B-Q4_K_M", "slot-4k-v1",
                                    slot_out) == MF_KV_OK);
    std::ifstream in(slot_out, std::ios::binary);
    assert(in.is_open());
    std::vector<uint8_t> got_slot((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
    assert(got_slot == slot_blob);

    mf_kvstore_stats_t st = engine.stats();
    assert(st.hit_count >= 2);
    engine.shutdown();
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("metaflux.integration.kvd-persist: ALL PASSED\n");
  return 0;
}

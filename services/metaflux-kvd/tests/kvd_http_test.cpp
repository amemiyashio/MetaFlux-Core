#undef NDEBUG
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "kvd_engine.hpp"
#include "kvd_http.hpp"

namespace fs = std::filesystem;

static std::string make_temp_dir(const char* tag) {
  const char* base = std::getenv("TMPDIR");
  if (base == nullptr || base[0] == '\0') base = "/tmp";
  std::string tmpl = std::string(base) + "/mf_kvd_http_" + tag + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* res = mkdtemp(buf.data());
  assert(res != nullptr);
  return std::string(res);
}

static std::string http_request(uint16_t port, const std::string& method,
                                const std::string& path,
                                const std::string& body, int& out_status) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  assert(connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  std::string w = req.str();
  assert(send(fd, w.data(), w.size(), 0) == static_cast<ssize_t>(w.size()));

  std::string raw;
  char buf[4096];
  ssize_t n;
  while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) {
    raw.append(buf, static_cast<size_t>(n));
  }
  close(fd);
  auto sp = raw.find(' ');
  assert(sp != std::string::npos);
  out_status = std::atoi(raw.c_str() + sp + 1U);
  auto sep = raw.find("\r\n\r\n");
  assert(sep != std::string::npos);
  return raw.substr(sep + 4U);
}

/* Minimal mock upstream llama-server supporting /slots/0?action=save|restore
 * and /completion. */
struct MockUpstream {
  std::string slot_dir;
  std::vector<uint8_t> expected_slot;
  int mock_slots = 1;
  int restore_delay_ms = 0;
  int slot0_restore_delay_ms = 0;
  std::atomic<int> save_calls{0};
  std::atomic<int> restore_calls{0};
  std::atomic<int> inflight_restores{0};
  std::atomic<int> max_inflight_restores{0};
  std::atomic<int> restore_completed{0};
  std::atomic<int> restores_done_at_first_completion{-1};
  std::atomic<int> slots_probe_calls{0};
  std::atomic<int> inflight_completions{0};
  std::atomic<int> max_inflight_completions{0};
  std::atomic<int> seen_slot0{0};
  std::atomic<int> seen_slot1{0};
  std::atomic<bool> slot_restored_in_ram{false};
  std::mutex arrival_mu;
  std::vector<int64_t> completion_arrivals_us;
  std::atomic<bool> stop{false};
  int lfd = -1;
  uint16_t port = 0;
  std::thread th;

  void handle_conn(int cfd) {
    std::string req;
    char buf[8192];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0U;
    for (;;) {
      ssize_t n = recv(cfd, buf, sizeof(buf), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        break;
      }
      req.append(buf, static_cast<size_t>(n));
      if (hdr_end == std::string::npos) {
        hdr_end = req.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
          auto cl = req.find("Content-Length:");
          if (cl != std::string::npos && cl < hdr_end) {
            content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl + 15U, nullptr, 10));
          }
        }
      }
      if (hdr_end != std::string::npos && req.size() >= hdr_end + 4U + content_len) {
        break;
      }
    }
    if (req.empty()) {
      close(cfd);
      return;
    }
    std::string resp_body = "{}";
    if (req.find("GET /slots ") != std::string::npos) {
      slots_probe_calls++;
      std::ostringstream sl;
      sl << "[";
      for (int i = 0; i < mock_slots; ++i) {
        if (i > 0) sl << ",";
        sl << "{\"id\":" << i << ",\"is_processing\":false}";
      }
      sl << "]";
      resp_body = sl.str();
    } else if (req.find("POST /slots/") != std::string::npos &&
               req.find("?action=save") != std::string::npos) {
      save_calls++;
      std::string fname = "mf_slot_0.bin";
      auto fpos = req.find("\"filename\":\"");
      if (fpos != std::string::npos) {
        fpos += 12U;
        auto fend = req.find('"', fpos);
        if (fend != std::string::npos) fname = req.substr(fpos, fend - fpos);
      }
      std::ofstream out(slot_dir + "/" + fname,
                        std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(expected_slot.data()),
                static_cast<std::streamsize>(expected_slot.size()));
      out.close();
      resp_body = "{\"id_slot\":0,\"n_saved\":4096}";
    } else if (req.find("POST /slots/") != std::string::npos &&
               req.find("?action=restore") != std::string::npos) {
      restore_calls++;
      int rcur = inflight_restores.fetch_add(1) + 1;
      int rprev = max_inflight_restores.load();
      while (rcur > rprev &&
             !max_inflight_restores.compare_exchange_weak(rprev, rcur)) {}
      std::string fname = "mf_slot_0.bin";
      auto fpos = req.find("\"filename\":\"");
      if (fpos != std::string::npos) {
        fpos += 12U;
        auto fend = req.find('"', fpos);
        if (fend != std::string::npos) fname = req.substr(fpos, fend - fpos);
      }
      std::ifstream in(slot_dir + "/" + fname, std::ios::binary);
      std::vector<uint8_t> got((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
      assert(got == expected_slot);
      int dms = restore_delay_ms;
      if (slot0_restore_delay_ms > 0 &&
          req.find("POST /slots/0?action=restore") != std::string::npos) {
        dms = slot0_restore_delay_ms;
      }
      if (dms > 0) {
        usleep(static_cast<useconds_t>(dms) * 1000U);
      }
      inflight_restores.fetch_sub(1);
      slot_restored_in_ram.store(true);
      restore_completed.fetch_add(1);
      resp_body = "{\"id_slot\":0,\"n_restored\":4096}";
    } else if (req.find("GET /v1/models") != std::string::npos) {
      resp_body = "{\"object\":\"list\",\"data\":[{\"id\":\"Qwen2.5-7B\"}]}";
    } else if (req.find("POST /completion") != std::string::npos ||
               req.find("POST /v1/chat/completions") != std::string::npos) {
      {
        auto now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
        std::lock_guard<std::mutex> lk(arrival_mu);
        completion_arrivals_us.push_back(now_us);
      }
      int expected_unset = -1;
      (void)restores_done_at_first_completion.compare_exchange_strong(
          expected_unset, restore_completed.load());
      int cur = inflight_completions.fetch_add(1) + 1;
      int prev_max = max_inflight_completions.load();
      while (cur > prev_max &&
             !max_inflight_completions.compare_exchange_weak(prev_max, cur)) {}
      if (req.find("\"id_slot\":0") != std::string::npos) seen_slot0++;
      if (req.find("\"id_slot\":1") != std::string::npos) seen_slot1++;
      if (req.find("SLOW_PROBE_250MS") != std::string::npos) {
        usleep(250000);
      }
      if (req.find("\"stream\":true") != std::string::npos) {
        resp_body = slot_restored_in_ram.load()
                        ? "data: {\"choices\":[{\"delta\":{\"content\":\"warm-sse\"}}]}\n\ndata: [DONE]\n\n"
                        : "data: {\"choices\":[{\"delta\":{\"content\":\"cold-sse\"}}]}\n\ndata: [DONE]\n\n";
      } else if (slot_restored_in_ram.load()) {
        resp_body = "{\"content\":\"warm\",\"timings\":{\"prompt_n\":1}}";
      } else {
        resp_body = "{\"content\":\"cold\",\"timings\":{\"prompt_n\":4096}}";
      }
      inflight_completions.fetch_sub(1);
    }
    std::ostringstream resp;
    resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
         << "Content-Length: " << resp_body.size()
         << "\r\nConnection: close\r\n\r\n"
         << resp_body;
    std::string w = resp.str();
    (void)send(cfd, w.data(), w.size(), 0);
    close(cfd);
  }

  void start() {
    lfd = socket(AF_INET, SOCK_STREAM, 0);
    assert(lfd >= 0);
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    assert(listen(lfd, 16) == 0);
    socklen_t len = sizeof(addr);
    assert(getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    port = ntohs(addr.sin_port);

    th = std::thread([this]() {
      while (!stop.load()) {
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) break;
        if (mock_slots >= 2) {
          std::thread([this, cfd]() { handle_conn(cfd); }).detach();
        } else {
          handle_conn(cfd);
        }
      }
    });
  }

  void shutdown() {
    stop.store(true);
    if (lfd >= 0) {
      ::shutdown(lfd, SHUT_RDWR);
      close(lfd);
      lfd = -1;
    }
    if (th.joinable()) th.join();
  }
};

int main() {
  const std::string dir = make_temp_dir("e2e");
  const std::string slot_dir = dir + "/slots";
  fs::create_directories(slot_dir);

  MockUpstream upstream;
  upstream.slot_dir = slot_dir;
  upstream.expected_slot.resize(128U * 1024U);
  for (size_t i = 0; i < upstream.expected_slot.size(); ++i) {
    upstream.expected_slot[i] = static_cast<uint8_t>((i * 29U + 5U) & 0xFFU);
  }
  upstream.start();

  metaflux::kvd::KvDaemonOptions dopts;
  dopts.store_dir = dir;
  dopts.cache_dir = dir;
  dopts.skip_calibration = true;
  dopts.override_disk_quota_bytes = 16ULL * 1024ULL * 1024ULL;
  dopts.segment_cap_bytes = 16ULL * 1024ULL * 1024ULL;

  /* Phase 1: Cold request -> miss -> upstream evaluates 4096 tokens ->
   * metaflux-kvd automatically saves slot to NVMe kvstore! */
  {
    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(dopts) == MF_KV_OK);

    metaflux::kvd::KvHttpServerConfig hcfg;
    hcfg.listen_port = 0;
    hcfg.upstream_port = upstream.port;
    hcfg.slot_cache_dir = slot_dir;
    hcfg.default_model = "Qwen2.5-7B";
    metaflux::kvd::KvHttpServer srv(engine, hcfg);
    int port = srv.start();
    assert(port > 0);
    std::thread srv_th([&]() { srv.serve_forever(); });

    int st = 0;
    std::string health =
        http_request(static_cast<uint16_t>(port), "GET", "/health", "", st);
    assert(st == 200 && health.find("metaflux-kvd") != std::string::npos);

    std::string models =
        http_request(static_cast<uint16_t>(port), "GET", "/v1/models", "", st);
    assert(st == 200 && models.find("Qwen2.5-7B") != std::string::npos);

    (void)http_request(static_cast<uint16_t>(port), "OPTIONS",
                       "/v1/chat/completions", "", st);
    assert(st == 204);

    std::string status = http_request(static_cast<uint16_t>(port), "GET",
                                      "/v1/nvme/status", "", st);
    assert(st == 200 && status.find("optimal_config") != std::string::npos);

    std::string comp1 = http_request(
        static_cast<uint16_t>(port), "POST", "/completion",
        "{\"kv_prefix_key\":\"sys-4k\",\"prompt\":\"hello\",\"n_predict\":1}",
        st);
    assert(st == 200 && comp1.find("\"cold\"") != std::string::npos);
    assert(upstream.save_calls.load() == 1);
    assert(upstream.restore_calls.load() == 0);

    /* Also test automatic /v1/chat/completions system-message prefix caching
     * (zero custom fields required by OpenAI SDK clients!). */
    std::string long_sys(320, 'S');
    std::string chat_body =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"" + long_sys +
        "\"},{\"role\":\"user\",\"content\":\"hi\"}]}";
    std::string chat1 = http_request(static_cast<uint16_t>(port), "POST",
                                     "/v1/chat/completions", chat_body, st);
    assert(st == 200 && chat1.find("\"cold\"") != std::string::npos);
    assert(upstream.save_calls.load() == 2);

    /* Also test automatic long user-message RAG prefix caching (>= 2048B) with
     * a short system prompt (standard OpenAI client layout). */
    std::string long_usr_doc(2400, 'U');
    std::string rag_body1 =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Short helper.\"},"
        "{\"role\":\"user\",\"content\":\"" + long_usr_doc + " Question 1?\"}]}";
    std::string rag1 = http_request(static_cast<uint16_t>(port), "POST",
                                    "/v1/chat/completions", rag_body1, st);
    assert(st == 200 && rag1.find("\"cold\"") != std::string::npos);
    assert(upstream.save_calls.load() == 3);

    /* Multi-tenant disambiguation: a long user doc paired with a 320B shared
     * system prompt MUST NOT collide with chat_body's chat-sys key! */
    std::string long_usr_doc_b(2400, 'V');
    std::string rag_shared_sys =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"" + long_sys +
        "\"},{\"role\":\"user\",\"content\":\"" + long_usr_doc_b + " Q?\"}]}";
    std::string rag_b = http_request(static_cast<uint16_t>(port), "POST",
                                     "/v1/chat/completions", rag_shared_sys, st);
    assert(st == 200 && rag_b.find("\"cold\"") != std::string::npos);
    assert(upstream.save_calls.load() == 4);

    /* Test cold SSE ("stream":true) automatic async slot save + non-blocking
     * concurrent /health & /v1/nvme/status during a 250ms in-flight upstream! */
    std::string sse_cold_body =
        "{\"kv_prefix_key\":\"sse-cold-key\",\"stream\":true,"
        "\"prompt\":\"SLOW_PROBE_250MS\"}";
    std::string sse_resp1;
    int sse_st1 = 0;
    std::thread slow_th([&]() {
      sse_resp1 = http_request(static_cast<uint16_t>(port), "POST",
                               "/completion", sse_cold_body, sse_st1);
    });
    usleep(40000); /* let slow request enter upstream */
    auto t0 = std::chrono::steady_clock::now();
    int hst = 0, sst = 0;
    std::string h_conc =
        http_request(static_cast<uint16_t>(port), "GET", "/health", "", hst);
    std::string s_conc = http_request(static_cast<uint16_t>(port), "GET",
                                      "/v1/nvme/status", "", sst);
    auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    assert(hst == 200 && h_conc.find("metaflux-kvd") != std::string::npos);
    assert(sst == 200 && s_conc.find("optimal_config") != std::string::npos);
    assert(dt_ms < 150); /* MUST NOT block behind the 250ms upstream request! */
    slow_th.join();
    assert(sse_st1 == 200 && sse_resp1.find("cold-sse") != std::string::npos);
    /* Wait briefly for post-shutdown async save_slot_from_upstream to enqueue. */
    for (int w = 0; w < 50 && upstream.save_calls.load() < 5; ++w) usleep(10000);
    assert(upstream.save_calls.load() == 5);

    /* Drain background async persist worker cleanly before shutdown. */
    srv.drain_persist_queue();
    assert(srv.pending_persist_jobs() == 0);

    srv.stop();
    srv_th.join();
    engine.shutdown();
  }

  /* Phase 2: Full restart of metaflux-kvd + reset mock upstream RAM!
   * Same prefix request MUST auto-restore bit-exact slot from NVMe before
   * forwarding /completion and /v1/chat/completions! */
  upstream.slot_restored_in_ram.store(false);
  {
    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(dopts) == MF_KV_OK);

    metaflux::kvd::KvHttpServerConfig hcfg;
    hcfg.listen_port = 0;
    hcfg.upstream_port = upstream.port;
    hcfg.slot_cache_dir = slot_dir;
    hcfg.default_model = "Qwen2.5-7B";
    metaflux::kvd::KvHttpServer srv(engine, hcfg);
    int port = srv.start();
    assert(port > 0);
    std::thread srv_th([&]() { srv.serve_forever(); });

    int st = 0;
    std::string comp2 = http_request(
        static_cast<uint16_t>(port), "POST", "/completion",
        "{\"kv_prefix_key\":\"sys-4k\",\"prompt\":\"hello+q2\",\"n_predict\":1}",
        st);
    assert(st == 200 && comp2.find("\"warm\"") != std::string::npos);
    assert(upstream.restore_calls.load() == 1);

    upstream.slot_restored_in_ram.store(false);
    std::string long_sys(320, 'S');
    std::string chat_body2 =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"" + long_sys +
        "\"},{\"role\":\"user\",\"content\":\"follow-up\"}]}";
    std::string chat2 = http_request(static_cast<uint16_t>(port), "POST",
                                     "/v1/chat/completions", chat_body2, st);
    assert(st == 200 && chat2.find("\"warm\"") != std::string::npos);
    assert(upstream.restore_calls.load() == 2);
    assert(upstream.save_calls.load() == 5); /* no redundant save on hit */

    /* Long user-message RAG cold-restart hit with DIFFERENT trailing question,
     * reversed JSON key order, AND OpenAI SDK content-block array format! */
    upstream.slot_restored_in_ram.store(false);
    std::string long_usr_doc(2400, 'U');
    std::string rag_body2 =
        "{\"messages\":[{\"content\":\"Short helper.\",\"role\":\"system\"},"
        "{\"content\":[{\"type\":\"text\",\"text\":\"" + long_usr_doc +
        "\"},{\"type\":\"text\",\"text\":\" Completely different Question 2!\"}],\"role\":\"user\"}]}";
    std::string rag2 = http_request(static_cast<uint16_t>(port), "POST",
                                    "/v1/chat/completions", rag_body2, st);
    assert(st == 200 && rag2.find("\"warm\"") != std::string::npos);
    assert(upstream.restore_calls.load() == 3);
    assert(upstream.save_calls.load() == 5);

    /* Verify cold-SSE prefix saved in Phase 1 restores cleanly on Phase 2 SSE! */
    upstream.slot_restored_in_ram.store(false);
    std::string sse_warm_body =
        "{\"kv_prefix_key\":\"sse-cold-key\",\"stream\":true,\"prompt\":\"q2\"}";
    std::string sse2 = http_request(static_cast<uint16_t>(port), "POST",
                                    "/completion", sse_warm_body, st);
    assert(st == 200 && sse2.find("warm-sse") != std::string::npos);
    assert(upstream.restore_calls.load() == 4);
    assert(upstream.save_calls.load() == 5);

    /* Repeat same prefix -> slot-residency fast path MUST skip NVMe restore! */
    std::string chat3 = http_request(static_cast<uint16_t>(port), "POST",
                                     "/completion", sse_warm_body, st);
    assert(st == 200 && chat3.find("warm-sse") != std::string::npos);
    assert(upstream.restore_calls.load() == 4);

    std::string status2 = http_request(static_cast<uint16_t>(port), "GET",
                                       "/v1/nvme/status", "", st);
    assert(st == 200 && status2.find("\"ipc_mode\":\"memfd\"") != std::string::npos);
    assert(status2.find("\"slot_resident_skips\":1") != std::string::npos);

    /* Explicit invalidate forces fresh memfd NVMe restore on next turn. */
    std::string inv = http_request(static_cast<uint16_t>(port), "POST",
                                   "/v1/kv/invalidate", "{}", st);
    assert(st == 200 && inv.find("true") != std::string::npos);
    upstream.slot_restored_in_ram.store(false);
    std::string chat4 = http_request(static_cast<uint16_t>(port), "POST",
                                     "/v1/chat/completions", chat_body2, st);
    assert(st == 200 && chat4.find("\"warm\"") != std::string::npos);
    assert(upstream.restore_calls.load() == 5);

    /* Agentic "tools":[...] schema caching & disambiguation: even with a short
     * system+user prompt, a >=2048B tools array caches cleanly and a different
     * tools array does NOT collide! */
    std::string tools_a = "[{\"type\":\"function\",\"function\":{\"name\":\"search\",\"desc\":\"" +
                          std::string(2100, 'A') + "\"}}]";
    std::string tools_b = "[{\"type\":\"function\",\"function\":{\"name\":\"exec\",\"desc\":\"" +
                          std::string(2100, 'B') + "\"}}]";
    std::string tool_req_a =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Helper.\"},"
        "{\"role\":\"user\",\"content\":\"run\"}],\"tools\":" + tools_a + "}";
    std::string tool_req_b =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Helper.\"},"
        "{\"role\":\"user\",\"content\":\"run\"}],\"tools\":" + tools_b + "}";
    upstream.slot_restored_in_ram.store(false);
    std::string tres_a = http_request(static_cast<uint16_t>(port), "POST",
                                      "/v1/chat/completions", tool_req_a, st);
    assert(st == 200 && tres_a.find("\"cold\"") != std::string::npos);
    assert(upstream.save_calls.load() == 6);
    upstream.slot_restored_in_ram.store(false);
    std::string tres_b = http_request(static_cast<uint16_t>(port), "POST",
                                      "/v1/chat/completions", tool_req_b, st);
    assert(st == 200 && tres_b.find("\"cold\"") != std::string::npos);
    assert(upstream.save_calls.load() == 7);
    srv.drain_persist_queue();

    /* Expect: 100-continue instant handshake (zero 1-second curl stall!). */
    upstream.slot_restored_in_ram.store(false);
    {
      int cfd = socket(AF_INET, SOCK_STREAM, 0);
      assert(cfd >= 0);
      sockaddr_in sa;
      std::memset(&sa, 0, sizeof(sa));
      sa.sin_family = AF_INET;
      sa.sin_port = htons(static_cast<uint16_t>(port));
      sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      assert(connect(cfd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
      std::string hdr =
          "POST /v1/chat/completions HTTP/1.1\r\n"
          "Host: 127.0.0.1\r\n"
          "Content-Type: application/json\r\n"
          "Expect: 100-continue\r\n"
          "Content-Length: " + std::to_string(tool_req_a.size()) + "\r\n"
          "Connection: close\r\n\r\n";
      auto t0 = std::chrono::steady_clock::now();
      assert(send(cfd, hdr.data(), hdr.size(), 0) == static_cast<ssize_t>(hdr.size()));
      char cbuf[128];
      ssize_t cn = recv(cfd, cbuf, sizeof(cbuf) - 1U, 0);
      auto cont_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
      assert(cn > 0);
      cbuf[cn] = '\0';
      assert(std::strstr(cbuf, "100 Continue") != nullptr);
      assert(cont_ms < 200);
      assert(send(cfd, tool_req_a.data(), tool_req_a.size(), 0) ==
             static_cast<ssize_t>(tool_req_a.size()));
      std::string resp;
      while ((cn = recv(cfd, cbuf, sizeof(cbuf), 0)) > 0) {
        resp.append(cbuf, static_cast<size_t>(cn));
      }
      close(cfd);
      assert(resp.find("200 OK") != std::string::npos);
      assert(resp.find("\"warm\"") != std::string::npos);
    }

    srv.stop();
    srv_th.join();
    engine.shutdown();
  }

  /* Phase 3: Multi-slot (-np 2) true concurrent SSE streaming, automatic
   * id_slot injection, and resident slot affinity across 2 parallel clients! */
  {
    MockUpstream mp_up;
    mp_up.slot_dir = slot_dir;
    mp_up.expected_slot = upstream.expected_slot;
    mp_up.mock_slots = 2;
    mp_up.restore_delay_ms = 60;
    mp_up.start();

    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(dopts) == MF_KV_OK);

    metaflux::kvd::KvHttpServerConfig hcfg;
    hcfg.listen_port = 0;
    hcfg.upstream_port = mp_up.port;
    hcfg.slot_cache_dir = slot_dir;
    hcfg.default_model = "Qwen2.5-7B";
    metaflux::kvd::KvHttpServer srv(engine, hcfg);
    int port = srv.start();
    assert(port > 0);
    std::thread srv_th([&]() { srv.serve_forever(); });

    std::string req_a =
        "{\"kv_prefix_key\":\"sys-4k\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}";
    std::string req_b =
        "{\"kv_prefix_key\":\"sse-cold-key\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}";
    int st_a = 0, st_b = 0;
    std::string resp_a, resp_b;
    auto t0 = std::chrono::steady_clock::now();
    std::thread th_a([&]() {
      resp_a = http_request(static_cast<uint16_t>(port), "POST", "/completion",
                            req_a, st_a);
    });
    std::thread th_b([&]() {
      resp_b = http_request(static_cast<uint16_t>(port), "POST", "/completion",
                            req_b, st_b);
    });
    th_a.join();
    th_b.join();
    auto conc_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
    assert(st_a == 200 && resp_a.find("warm-sse") != std::string::npos);
    assert(st_b == 200 && resp_b.find("warm-sse") != std::string::npos);
    assert(mp_up.max_inflight_completions.load() == 2);
    assert(mp_up.slots_probe_calls.load() == 1);
    assert(mp_up.restores_done_at_first_completion.load() == 2);
    assert(mp_up.seen_slot0.load() >= 1 && mp_up.seen_slot1.load() >= 1);
    assert(conc_ms < 500); /* 60ms coalesced restore + two 250ms streams overlapped! */

    /* Second round: both prefixes are now resident in slot 0 and slot 1 ->
     * zero additional NVMe restores (slot_resident_skips == 2)! */
    int rest_before = mp_up.restore_calls.load();
    std::string r2_a = http_request(static_cast<uint16_t>(port), "POST",
                                    "/completion", req_a, st_a);
    std::string r2_b = http_request(static_cast<uint16_t>(port), "POST",
                                    "/completion", req_b, st_b);
    assert(st_a == 200 && st_b == 200);
    assert(mp_up.restore_calls.load() == rest_before);

    int sst = 0;
    std::string st_json = http_request(static_cast<uint16_t>(port), "GET",
                                       "/v1/nvme/status", "", sst);
    assert(sst == 200);
    assert(st_json.find("\"num_slots\":2") != std::string::npos);
    assert(st_json.find("\"max_concurrent_slots\":2") != std::string::npos);
    assert(st_json.find("\"slot_resident_skips\":2") != std::string::npos);

    srv.stop();
    srv_th.join();
    engine.shutdown();
    mp_up.shutdown();
  }

  /* Phase 4: 4-slot (-np 4) CV-pooled 4-bank memfd restore concurrency &
   * zero head-of-line blocking under asymmetric slow slot-0 restore! */
  {
    MockUpstream mp4;
    mp4.slot_dir = slot_dir;
    mp4.expected_slot = upstream.expected_slot;
    mp4.mock_slots = 4;
    mp4.restore_delay_ms = 80;
    mp4.slot0_restore_delay_ms = 180;
    mp4.start();

    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(dopts) == MF_KV_OK);

    metaflux::kvd::KvHttpServerConfig hcfg;
    hcfg.listen_port = 0;
    hcfg.upstream_port = mp4.port;
    hcfg.slot_cache_dir = slot_dir;
    hcfg.default_model = "Qwen2.5-7B";
    metaflux::kvd::KvHttpServer srv(engine, hcfg);
    int port = srv.start();
    assert(port > 0);
    std::thread srv_th([&]() { srv.serve_forever(); });

    const std::string reqs[4] = {
        "{\"kv_prefix_key\":\"sys-4k\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}",
        "{\"kv_prefix_key\":\"sse-cold-key\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}",
        "{\"kv_prefix_key\":\"sys-4k\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}",
        "{\"kv_prefix_key\":\"sse-cold-key\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}",
    };
    int sts[4] = {0, 0, 0, 0};
    std::string resps[4];
    auto t0 = std::chrono::steady_clock::now();
    std::thread ths[4];
    for (int i = 0; i < 4; ++i) {
      ths[i] = std::thread([&, i]() {
        resps[i] = http_request(static_cast<uint16_t>(port), "POST",
                                "/completion", reqs[i], sts[i]);
      });
    }
    for (int i = 0; i < 4; ++i) ths[i].join();
    auto conc_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
    for (int i = 0; i < 4; ++i) {
      assert(sts[i] == 200 && resps[i].find("warm-sse") != std::string::npos);
    }
    assert(mp4.max_inflight_restores.load() == 4);
    assert(mp4.restores_done_at_first_completion.load() == 4);
    assert(mp4.max_inflight_completions.load() == 4);
    assert(conc_ms < 750);

    int sst = 0;
    std::string st_json = http_request(static_cast<uint16_t>(port), "GET",
                                       "/v1/nvme/status", "", sst);
    assert(sst == 200);
    assert(st_json.find("\"num_slots\":4") != std::string::npos);
    assert(st_json.find("\"max_concurrent_slots\":4") != std::string::npos);

    srv.stop();
    srv_th.join();
    engine.shutdown();
    mp4.shutdown();
  }

  /* Phase 5: 10-slot (-np 10 > 8) cold-restore drain coalescing: verifies
   * cur_slots > 8 uses the slot-scaled drain gate so all 10 restores finish
   * uncontended before the first /completion enters upstream llama-server. */
  {
    MockUpstream mp10;
    mp10.slot_dir = slot_dir;
    mp10.expected_slot = upstream.expected_slot;
    mp10.mock_slots = 10;
    mp10.restore_delay_ms = 50;
    mp10.start();

    metaflux::kvd::KvDaemonEngine engine;
    assert(engine.initialize(dopts) == MF_KV_OK);

    metaflux::kvd::KvHttpServerConfig hcfg;
    hcfg.listen_port = 0;
    hcfg.upstream_port = mp10.port;
    hcfg.slot_cache_dir = slot_dir;
    hcfg.default_model = "Qwen2.5-7B";
    metaflux::kvd::KvHttpServer srv(engine, hcfg);
    int port = srv.start();
    assert(port > 0);
    std::thread srv_th([&]() { srv.serve_forever(); });

    constexpr int kN = 10;
    int sts[kN] = {};
    std::string resps[kN];
    std::thread ths[kN];
    for (int i = 0; i < kN; ++i) {
      std::string key = (i % 2 == 0) ? "sys-4k" : "sse-cold-key";
      std::string body = "{\"kv_prefix_key\":\"" + key +
                         "\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}";
      ths[i] = std::thread([&, i, body]() {
        resps[i] = http_request(static_cast<uint16_t>(port), "POST",
                                "/completion", body, sts[i]);
      });
    }
    for (int i = 0; i < kN; ++i) ths[i].join();
    for (int i = 0; i < kN; ++i) {
      assert(sts[i] == 200 && resps[i].find("warm-sse") != std::string::npos);
    }
    assert(mp10.restores_done_at_first_completion.load() == kN);
    assert(mp10.max_inflight_completions.load() == kN);

    /* Wave 2 on mp10: 10 simultaneous resident SSE requests (zero NVMe restores)
     * must be coalesced by the 1-byte TCP burst trigger into tight lockstep arrival. */
    {
      int restores_before = mp10.restore_calls.load();
      mp10.max_inflight_completions.store(0);
      {
        std::lock_guard<std::mutex> lk(mp10.arrival_mu);
        mp10.completion_arrivals_us.clear();
      }
      for (int i = 0; i < kN; ++i) {
        std::string key = (i % 2 == 0) ? "sys-4k" : "sse-cold-key";
        std::string body = "{\"kv_prefix_key\":\"" + key +
                           "\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}";
        ths[i] = std::thread([&, i, body]() {
          resps[i] = http_request(static_cast<uint16_t>(port), "POST",
                                  "/completion", body, sts[i]);
        });
      }
      for (int i = 0; i < kN; ++i) ths[i].join();
      for (int i = 0; i < kN; ++i) {
        assert(sts[i] == 200 && resps[i].find("warm-sse") != std::string::npos);
      }
      assert(mp10.restore_calls.load() == restores_before);
      assert(mp10.max_inflight_completions.load() == kN);
      std::lock_guard<std::mutex> lk(mp10.arrival_mu);
      assert(mp10.completion_arrivals_us.size() == static_cast<size_t>(kN));
      int64_t lo = mp10.completion_arrivals_us.front();
      int64_t hi = lo;
      for (int64_t t : mp10.completion_arrivals_us) {
        if (t < lo) lo = t;
        if (t > hi) hi = t;
      }
      assert((hi - lo) < 25000); /* < 25 ms full 10-way lockstep arrival spread */
    }

    /* Wave 3 on mp10: 10 resident SSE requests with a 10 ms client stagger
     * between slot 0 and siblings (exceeds legacy 8 ms fixed window, covered
     * by slot-scaled 16 ms window for cur_slots > 8) must still coalesce. */
    {
      mp10.max_inflight_completions.store(0);
      {
        std::lock_guard<std::mutex> lk(mp10.arrival_mu);
        mp10.completion_arrivals_us.clear();
      }
      for (int i = 0; i < kN; ++i) {
        std::string key = (i % 2 == 0) ? "sys-4k" : "sse-cold-key";
        std::string body = "{\"kv_prefix_key\":\"" + key +
                           "\",\"stream\":true,\"prompt\":\"SLOW_PROBE_250MS\"}";
        ths[i] = std::thread([&, i, body]() {
          if (i > 0) usleep(10000);
          resps[i] = http_request(static_cast<uint16_t>(port), "POST",
                                  "/completion", body, sts[i]);
        });
      }
      for (int i = 0; i < kN; ++i) ths[i].join();
      for (int i = 0; i < kN; ++i) {
        assert(sts[i] == 200 && resps[i].find("warm-sse") != std::string::npos);
      }
      assert(mp10.max_inflight_completions.load() == kN);
      std::lock_guard<std::mutex> lk(mp10.arrival_mu);
      assert(mp10.completion_arrivals_us.size() == static_cast<size_t>(kN));
      int64_t lo = mp10.completion_arrivals_us.front();
      int64_t hi = lo;
      for (int64_t t : mp10.completion_arrivals_us) {
        if (t < lo) lo = t;
        if (t > hi) hi = t;
      }
      assert((hi - lo) < 25000);
    }

    int sst = 0;
    std::string st_json = http_request(static_cast<uint16_t>(port), "GET",
                                       "/v1/nvme/status", "", sst);
    assert(sst == 200);
    assert(st_json.find("\"num_slots\":10") != std::string::npos);
    assert(st_json.find("\"max_concurrent_slots\":10") != std::string::npos);
    assert(st_json.find("\"slot_resident_skips\":20") != std::string::npos);

    srv.stop();
    srv_th.join();
    engine.shutdown();
    mp10.shutdown();
  }

  upstream.shutdown();
  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("metaflux.integration.kvd-http-proxy: ALL PASSED\n");
  return 0;
}

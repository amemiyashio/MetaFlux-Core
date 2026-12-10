#include "kvd_http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>

namespace fs = std::filesystem;

namespace metaflux::kvd {

namespace {

static bool send_all(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, data + off, len - off, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

static bool read_http_message(int fd, std::string& out_head,
                              std::string& out_body) {
  out_head.clear();
  out_body.clear();
  char buf[4096];
  std::string raw;
  size_t header_end = std::string::npos;

  while (header_end == std::string::npos) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    raw.append(buf, static_cast<size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (raw.size() > 64U * 1024U && header_end == std::string::npos) {
      return false;
    }
  }

  out_head = raw.substr(0, header_end);
  out_body = raw.substr(header_end + 4U);

  size_t content_len = 0;
  bool has_content_len = false;
  bool is_chunked = false;
  std::istringstream hs(out_head);
  std::string line;
  std::getline(hs, line);
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = line.substr(0, colon);
    for (char& c : key) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    std::string val = line.substr(colon + 1U);
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
      val.erase(val.begin());
    }
    if (key == "content-length") {
      content_len = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
      has_content_len = true;
    } else if (key == "transfer-encoding" &&
               val.find("chunked") != std::string::npos) {
      is_chunked = true;
    }
  }

  if (has_content_len) {
    while (out_body.size() < content_len) {
      ssize_t n = recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        break;
      }
      out_body.append(buf, static_cast<size_t>(n));
    }
    if (out_body.size() > content_len) {
      out_body.resize(content_len);
    }
  } else if (is_chunked) {
    while (out_body.find("0\r\n\r\n") == std::string::npos) {
      ssize_t n = recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        break;
      }
      out_body.append(buf, static_cast<size_t>(n));
    }
    std::string decoded;
    size_t pos = 0;
    while (pos < out_body.size()) {
      size_t crlf = out_body.find("\r\n", pos);
      if (crlf == std::string::npos) break;
      size_t sz = static_cast<size_t>(
          std::strtoull(out_body.substr(pos, crlf - pos).c_str(), nullptr, 16));
      pos = crlf + 2U;
      if (sz == 0) break;
      if (pos + sz <= out_body.size()) {
        decoded.append(out_body, pos, sz);
      }
      pos += sz + 2U;
    }
    out_body.swap(decoded);
  }
  return true;
}

static bool extract_json_string_from(const std::string& json, size_t start_pos,
                                     const std::string& field,
                                     std::string& out_val) {
  std::string pat = "\"" + field + "\"";
  size_t pos = json.find(pat, start_pos);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  pos++;
  while (pos < json.size() &&
         (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' ||
          json[pos] == '\r')) {
    pos++;
  }
  if (pos >= json.size() || json[pos] != '"') return false;
  pos++;
  out_val.clear();
  while (pos < json.size() && json[pos] != '"') {
    if (json[pos] == '\\' && pos + 1U < json.size()) {
      char esc = json[++pos];
      if (esc == 'n') {
        out_val.push_back('\n');
      } else if (esc == 'r') {
        out_val.push_back('\r');
      } else if (esc == 't') {
        out_val.push_back('\t');
      } else {
        out_val.push_back(esc);
      }
    } else {
      out_val.push_back(json[pos]);
    }
    pos++;
  }
  return true;
}

static bool extract_json_string_field(const std::string& json,
                                      const std::string& field,
                                      std::string& out_val) {
  return extract_json_string_from(json, 0U, field, out_val);
}

static bool extract_json_u64_field(const std::string& json,
                                   const std::string& field,
                                   uint64_t& out_val) {
  std::string pat = "\"" + field + "\"";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  pos++;
  while (pos < json.size() &&
         (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' ||
          json[pos] == '\r')) {
    pos++;
  }
  if (pos >= json.size() || json[pos] < '0' || json[pos] > '9') return false;
  out_val = std::strtoull(json.c_str() + pos, nullptr, 10);
  return true;
}

static bool json_has_stream_true(const std::string& json) {
  size_t pos = json.find("\"stream\"");
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + 8U);
  if (pos == std::string::npos) return false;
  pos++;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) pos++;
  return json.compare(pos, 4U, "true") == 0;
}

/* Extract automatic prefix key from explicit kv_prefix_key, /v1/chat/completions
 * system message (>= 256B), or /completion prompt (>= 512B). */
static bool derive_prefix_key(const std::string& path, const std::string& body,
                              std::string& out_key) {
  if (extract_json_string_field(body, "kv_prefix_key", out_key) &&
      !out_key.empty()) {
    return true;
  }
  if (path == "/v1/chat/completions") {
    size_t sys_pos = body.find("\"system\"");
    if (sys_pos != std::string::npos) {
      std::string sys_content;
      if (extract_json_string_from(body, sys_pos, "content", sys_content) &&
          sys_content.size() >= 256U) {
        uint64_t h = mf_kvstore_hash64(sys_content.data(), sys_content.size());
        out_key = "chat-sys-" + std::to_string(h);
        return true;
      }
    }
  }
  std::string prompt;
  if (extract_json_string_field(body, "prompt", prompt) &&
      prompt.size() >= 512U) {
    uint64_t h = mf_kvstore_hash64(prompt.data(), 512U);
    out_key = "auto-" + std::to_string(h);
    return true;
  }
  return false;
}

static const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 502: return "Bad Gateway";
    default: return "Internal Server Error";
  }
}

static double elapsed_ms(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

KvHttpServer::KvHttpServer(KvDaemonEngine& engine, KvHttpServerConfig cfg)
    : engine_(engine), cfg_(std::move(cfg)) {}

KvHttpServer::~KvHttpServer() { stop(); }

void KvHttpServer::persist_worker_loop() {
  for (;;) {
    PersistJob job;
    {
      std::unique_lock<std::mutex> lk(persist_mu_);
      persist_cv_.wait(lk, [this]() {
        return persist_stop_ || !persist_queue_.empty();
      });
      if (persist_queue_.empty()) {
        if (persist_stop_) break;
        continue;
      }
      job = std::move(persist_queue_.front());
      persist_queue_.pop_front();
      persist_busy_ = true;
    }

    (void)engine_.save_slot_file(job.model, job.prefix_key, job.slot_file_path);
    std::error_code ec;
    fs::remove(job.slot_file_path, ec);

    {
      std::lock_guard<std::mutex> lk(persist_mu_);
      persist_busy_ = false;
      if (persist_queue_.empty()) {
        persist_done_cv_.notify_all();
      }
    }
  }
}

void KvHttpServer::enqueue_persist(std::string model, std::string prefix_key,
                                   std::string slot_file_path) {
  if (!cfg_.async_persist) {
    (void)engine_.save_slot_file(model, prefix_key, slot_file_path);
    std::error_code ec;
    fs::remove(slot_file_path, ec);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(persist_mu_);
    persist_queue_.push_back(
        PersistJob{std::move(model), std::move(prefix_key),
                   std::move(slot_file_path)});
  }
  persist_cv_.notify_one();
}

void KvHttpServer::drain_persist_queue() {
  std::unique_lock<std::mutex> lk(persist_mu_);
  persist_done_cv_.wait(lk, [this]() {
    return !persist_busy_ && persist_queue_.empty();
  });
}

size_t KvHttpServer::pending_persist_jobs() const {
  std::lock_guard<std::mutex> lk(persist_mu_);
  return persist_queue_.size() + (persist_busy_ ? 1U : 0U);
}

int KvHttpServer::start() {
  stop();
  if (!cfg_.slot_cache_dir.empty()) {
    std::error_code ec;
    fs::create_directories(cfg_.slot_cache_dir, ec);
  }

  listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return -1;
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.listen_port);
  if (inet_pton(AF_INET, cfg_.listen_host.c_str(), &addr.sin_addr) != 1) {
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }

  if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }
  if (listen(listen_fd_, 32) != 0) {
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }

  sockaddr_in bound;
  socklen_t blen = sizeof(bound);
  if (getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
    bound_port_ = ntohs(bound.sin_port);
  } else {
    bound_port_ = cfg_.listen_port;
  }

  {
    std::lock_guard<std::mutex> lk(persist_mu_);
    persist_stop_ = false;
  }
  persist_thread_ = std::thread(&KvHttpServer::persist_worker_loop, this);
  running_.store(true);
  return static_cast<int>(bound_port_);
}

void KvHttpServer::stop() {
  running_.store(false);
  if (listen_fd_ >= 0) {
    shutdown(listen_fd_, SHUT_RDWR);
    close(listen_fd_);
    listen_fd_ = -1;
  }
  if (persist_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(persist_mu_);
      persist_stop_ = true;
    }
    persist_cv_.notify_all();
    persist_thread_.join();
  }
}

void KvHttpServer::serve_forever() {
  while (running_.load()) {
    sockaddr_in peer;
    socklen_t plen = sizeof(peer);
    int cfd =
        accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
    if (cfd < 0) {
      if (errno == EINTR && running_.load()) continue;
      break;
    }
    handle_client(cfd);
    close(cfd);
  }
}

bool KvHttpServer::http_post_upstream(const std::string& path,
                                      const std::string& body, int& out_status,
                                      std::string& out_resp_body) {
  out_status = 502;
  out_resp_body.clear();
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;

  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.upstream_port);
  if (inet_pton(AF_INET, cfg_.upstream_host.c_str(), &addr.sin_addr) != 1 ||
      connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return false;
  }

  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: " << cfg_.upstream_host << ":" << cfg_.upstream_port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  std::string wire = req.str();
  if (!send_all(fd, wire.data(), wire.size())) {
    close(fd);
    return false;
  }

  std::string head;
  bool ok = read_http_message(fd, head, out_resp_body);
  close(fd);
  if (!ok) return false;

  auto sp1 = head.find(' ');
  if (sp1 != std::string::npos) {
    out_status = std::atoi(head.c_str() + sp1 + 1U);
  }
  return true;
}

bool KvHttpServer::stream_proxy_upstream(int client_fd, const std::string& path,
                                         const std::string& body) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.upstream_port);
  if (inet_pton(AF_INET, cfg_.upstream_host.c_str(), &addr.sin_addr) != 1 ||
      connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return false;
  }
  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: " << cfg_.upstream_host << ":" << cfg_.upstream_port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  std::string wire = req.str();
  if (!send_all(fd, wire.data(), wire.size())) {
    close(fd);
    return false;
  }
  char buf[4096];
  ssize_t n;
  while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) {
    if (!send_all(client_fd, buf, static_cast<size_t>(n))) break;
  }
  close(fd);
  return true;
}

void KvHttpServer::handle_client(int client_fd) {
  std::string head;
  std::string body;
  if (!read_http_message(client_fd, head, body)) return;

  auto line_end = head.find("\r\n");
  std::string req_line =
      (line_end == std::string::npos) ? head : head.substr(0, line_end);
  std::istringstream rl(req_line);
  std::string method, path;
  rl >> method >> path;

  /* Fast SSE streaming pass-through with transparent NVMe prefix restore. */
  if (method == "POST" &&
      (path == "/completion" || path == "/v1/completions" ||
       path == "/v1/chat/completions") &&
      json_has_stream_true(body)) {
    std::string model = cfg_.default_model;
    std::string prefix_key;
    uint64_t slot_id = cfg_.default_slot_id;
    (void)extract_json_string_field(body, "model", model);
    (void)extract_json_u64_field(body, "id_slot", slot_id);
    if (derive_prefix_key(path, body, prefix_key) &&
        engine_.has_prefix_state(model, prefix_key)) {
      std::string fname = "mf_slot_r_" + std::to_string(slot_id) + ".bin";
      std::string fpath = cfg_.slot_cache_dir.empty()
                              ? fname
                              : (cfg_.slot_cache_dir + "/" + fname);
      if (engine_.restore_slot_file(model, prefix_key, fpath) == MF_KV_OK) {
        int rst = 0;
        std::string rresp;
        (void)http_post_upstream(
            "/slots/" + std::to_string(slot_id) + "?action=restore",
            "{\"filename\":\"" + fname + "\"}", rst, rresp);
        std::error_code ec;
        fs::remove(fpath, ec);
      }
    }
    if (!stream_proxy_upstream(client_fd, path, body)) {
      const char* err =
          "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 31\r\nConnection: "
          "close\r\n\r\n{\"error\":\"upstream unreachable\"}";
      (void)send_all(client_fd, err, std::strlen(err));
    }
    return;
  }

  int status = 200;
  std::string ctype = "application/json";
  std::string resp_body = handle_request(method, path, body, status, ctype);

  std::ostringstream resp;
  resp << "HTTP/1.1 " << status << " " << status_text(status) << "\r\n"
       << "Content-Type: " << ctype << "\r\n"
       << "Content-Length: " << resp_body.size() << "\r\n"
       << "Connection: close\r\n\r\n"
       << resp_body;
  std::string wire = resp.str();
  (void)send_all(client_fd, wire.data(), wire.size());
}

std::string KvHttpServer::handle_request(const std::string& method,
                                         const std::string& path,
                                         const std::string& body,
                                         int& out_status,
                                         std::string& out_content_type) {
  out_content_type = "application/json";

  if (method == "GET" && path == "/health") {
    out_status = 200;
    return "{\"status\":\"ok\",\"service\":\"metaflux-kvd\"}";
  }

  if (method == "GET" && path == "/v1/nvme/status") {
    out_status = 200;
    mf_kvstore_stats_t st = engine_.stats();
    std::ostringstream os;
    os << "{\"nvme_report\":" << engine_.report_json()
       << ",\"kvstore\":{\"entries\":" << st.entry_count
       << ",\"live_bytes\":" << st.live_bytes
       << ",\"disk_quota_bytes\":" << st.disk_quota_bytes
       << ",\"bytes_written_today\":" << st.bytes_written_today
       << ",\"daily_write_budget_bytes\":" << st.daily_write_budget_bytes
       << ",\"hit_count\":" << st.hit_count
       << ",\"miss_count\":" << st.miss_count
       << ",\"put_count\":" << st.put_count
       << ",\"read_only_active\":" << static_cast<int>(st.read_only_active)
       << ",\"pending_persist_jobs\":" << pending_persist_jobs()
       << "}}";
    return os.str();
  }

  if (method == "POST" && (path == "/v1/kv/save" || path == "/v1/kv/restore")) {
    std::string model = cfg_.default_model;
    std::string prefix_key;
    uint64_t slot_id = cfg_.default_slot_id;
    (void)extract_json_string_field(body, "model", model);
    if (!extract_json_string_field(body, "prefix_key", prefix_key) ||
        prefix_key.empty()) {
      out_status = 400;
      return "{\"error\":\"missing prefix_key\"}";
    }
    (void)extract_json_u64_field(body, "slot_id", slot_id);

    std::string fname = "mf_slot_" + std::to_string(slot_id) + ".bin";
    std::string fpath =
        cfg_.slot_cache_dir.empty() ? fname : (cfg_.slot_cache_dir + "/" + fname);
    std::string slot_body = "{\"filename\":\"" + fname + "\"}";

    auto t0 = std::chrono::steady_clock::now();
    if (path == "/v1/kv/save") {
      int up_st = 0;
      std::string up_resp;
      std::string up_path = "/slots/" + std::to_string(slot_id) + "?action=save";
      if (!http_post_upstream(up_path, slot_body, up_st, up_resp) ||
          up_st != 200) {
        out_status = 502;
        return "{\"error\":\"upstream slot save failed\"}";
      }
      auto t1 = std::chrono::steady_clock::now();
      int rc = engine_.save_slot_file(model, prefix_key, fpath);
      auto t2 = std::chrono::steady_clock::now();
      std::error_code ec;
      fs::remove(fpath, ec);
      if (rc != MF_KV_OK) {
        out_status = 500;
        return "{\"error\":\"kvstore save_slot_file failed\",\"rc\":" +
               std::to_string(rc) + "}";
      }
      out_status = 200;
      std::ostringstream os;
      os << "{\"saved\":true,\"model\":\"" << model << "\",\"prefix_key\":\""
         << prefix_key << "\",\"upstream_save_ms\":" << elapsed_ms(t0, t1)
         << ",\"nvme_write_ms\":" << elapsed_ms(t1, t2)
         << ",\"total_ms\":" << elapsed_ms(t0, t2) << "}";
      return os.str();
    } else {
      if (!engine_.has_prefix_state(model, prefix_key)) {
        out_status = 404;
        return "{\"cache_hit\":false}";
      }
      int rc = engine_.restore_slot_file(model, prefix_key, fpath);
      auto t1 = std::chrono::steady_clock::now();
      if (rc != MF_KV_OK) {
        out_status = 500;
        return "{\"error\":\"kvstore restore_slot_file failed\",\"rc\":" +
               std::to_string(rc) + "}";
      }
      int up_st = 0;
      std::string up_resp;
      std::string up_path =
          "/slots/" + std::to_string(slot_id) + "?action=restore";
      bool ok = http_post_upstream(up_path, slot_body, up_st, up_resp);
      auto t2 = std::chrono::steady_clock::now();
      std::error_code ec;
      fs::remove(fpath, ec);
      if (!ok || up_st != 200) {
        out_status = 502;
        return "{\"error\":\"upstream slot restore failed\"}";
      }
      out_status = 200;
      std::ostringstream os;
      os << "{\"cache_hit\":true,\"model\":\"" << model
         << "\",\"prefix_key\":\"" << prefix_key
         << "\",\"nvme_read_ms\":" << elapsed_ms(t0, t1)
         << ",\"upstream_restore_ms\":" << elapsed_ms(t1, t2)
         << ",\"total_ms\":" << elapsed_ms(t0, t2) << "}";
      return os.str();
    }
  }

  /* Transparent prefix-caching proxy for /completion, /v1/completions,
   * /v1/chat/completions with async non-blocking NVMe persistence on miss. */
  if (method == "POST" &&
      (path == "/completion" || path == "/v1/completions" ||
       path == "/v1/chat/completions")) {
    std::string model = cfg_.default_model;
    std::string prefix_key;
    uint64_t slot_id = cfg_.default_slot_id;
    (void)extract_json_string_field(body, "model", model);
    (void)extract_json_u64_field(body, "id_slot", slot_id);
    bool has_key = derive_prefix_key(path, body, prefix_key);

    bool restored_from_nvme = false;
    if (has_key && engine_.has_prefix_state(model, prefix_key)) {
      std::string rname = "mf_slot_r_" + std::to_string(slot_id) + ".bin";
      std::string rpath = cfg_.slot_cache_dir.empty()
                              ? rname
                              : (cfg_.slot_cache_dir + "/" + rname);
      if (engine_.restore_slot_file(model, prefix_key, rpath) == MF_KV_OK) {
        int rst = 0;
        std::string rresp;
        if (http_post_upstream(
                "/slots/" + std::to_string(slot_id) + "?action=restore",
                "{\"filename\":\"" + rname + "\"}", rst, rresp) &&
            rst == 200) {
          restored_from_nvme = true;
        }
        std::error_code ec;
        fs::remove(rpath, ec);
      }
    }

    int up_st = 502;
    std::string up_resp;
    if (!http_post_upstream(path, body, up_st, up_resp)) {
      out_status = 502;
      return "{\"error\":\"upstream unreachable\"}";
    }

    /* Persist newly warmed long prefix to NVMe kvstore asynchronously on miss. */
    if (has_key && !restored_from_nvme && up_st == 200) {
      uint64_t prompt_n = 0;
      (void)extract_json_u64_field(up_resp, "prompt_n", prompt_n);
      if (prompt_n == 0) {
        (void)extract_json_u64_field(up_resp, "prompt_tokens", prompt_n);
      }
      if (prompt_n >= cfg_.auto_save_min_prompt_tokens) {
        uint64_t seq = save_seq_.fetch_add(1U) + 1U;
        std::string sname =
            "mf_slot_bg_" + std::to_string(slot_id) + "_" + std::to_string(seq) + ".bin";
        std::string spath = cfg_.slot_cache_dir.empty()
                                ? sname
                                : (cfg_.slot_cache_dir + "/" + sname);
        int sst = 0;
        std::string sresp;
        if (http_post_upstream(
                "/slots/" + std::to_string(slot_id) + "?action=save",
                "{\"filename\":\"" + sname + "\"}", sst, sresp) &&
            sst == 200) {
          enqueue_persist(model, prefix_key, spath);
        }
      }
    }

    out_status = up_st;
    return up_resp;
  }

  out_status = 404;
  return "{\"error\":\"not found\"}";
}

}  // namespace metaflux::kvd

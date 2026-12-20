#include "kvd_http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string_view>

namespace fs = std::filesystem;

namespace metaflux::kvd {

namespace {

static void set_tcp_nodelay(int fd) {
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static int create_ram_memfd(const char* name) {
#if defined(__linux__)
  return memfd_create(name, 0U);
#else
  (void)name;
  return -1;
#endif
}

static std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

static bool header_has_force_restore(const std::string& head) {
  std::string low = to_lower_ascii(head);
  auto pos = low.find("x-metaflux-force-restore:");
  if (pos == std::string::npos) return false;
  pos += 25U;
  while (pos < low.size() && (low[pos] == ' ' || low[pos] == '\t')) pos++;
  return (pos < low.size() && (low[pos] == '1' || low.compare(pos, 4U, "true") == 0));
}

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

/* Zero-copy two-buffer socket send using sendmsg(MSG_NOSIGNAL) so large 60K+
 * JSON request/response bodies are never duplicated into a header string. */
static bool send_all_pair_len(int fd, const char* head, size_t head_len,
                              const char* body, size_t body_len) {
  size_t h_off = 0U;
  size_t b_off = 0U;
  while (h_off < head_len || b_off < body_len) {
    struct iovec iov[2];
    int iovcnt = 0;
    if (h_off < head_len) {
      iov[iovcnt].iov_base = const_cast<char*>(head + h_off);
      iov[iovcnt].iov_len = head_len - h_off;
      iovcnt++;
    }
    if (b_off < body_len) {
      iov[iovcnt].iov_base = const_cast<char*>(body + b_off);
      iov[iovcnt].iov_len = body_len - b_off;
      iovcnt++;
    }
    struct msghdr msg;
    std::memset(&msg, 0, sizeof(msg));
    msg.msg_iov = iov;
    msg.msg_iovlen = static_cast<size_t>(iovcnt);
    ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    size_t sent = static_cast<size_t>(n);
    if (h_off < head_len) {
      size_t take = head_len - h_off;
      if (sent <= take) {
        h_off += sent;
        continue;
      }
      h_off = head_len;
      sent -= take;
    }
    b_off += sent;
  }
  return true;
}

static bool send_all_pair(int fd, const std::string& head,
                          const std::string& body) {
  return send_all_pair_len(fd, head.data(), head.size(), body.data(),
                           body.size());
}

static bool read_http_message(int fd, std::string& out_head,
                              std::string& out_body,
                              bool* out_peer_keep_alive = nullptr,
                              bool send_100_continue = false) {
  out_head.clear();
  out_body.clear();
  if (out_peer_keep_alive != nullptr) *out_peer_keep_alive = true;
  char buf[65536];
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
  bool peer_close = false;
  bool expects_continue = false;
  std::istringstream hs(out_head);
  std::string line;
  std::getline(hs, line);
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = to_lower_ascii(line.substr(0, colon));
    std::string val = line.substr(colon + 1U);
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
      val.erase(val.begin());
    }
    if (key == "content-length") {
      content_len = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
      has_content_len = true;
    } else if (key == "transfer-encoding" &&
               to_lower_ascii(val).find("chunked") != std::string::npos) {
      is_chunked = true;
    } else if (key == "connection" &&
               to_lower_ascii(val).find("close") != std::string::npos) {
      peer_close = true;
    } else if (key == "expect" &&
               to_lower_ascii(val).find("100-continue") != std::string::npos) {
      expects_continue = true;
    }
  }

  if (send_100_continue && expects_continue &&
      ((has_content_len && out_body.size() < content_len) || is_chunked)) {
    static constexpr char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!send_all(fd, kContinue, sizeof(kContinue) - 1U)) return false;
  }

  if (has_content_len) {
    if (content_len > out_body.capacity()) {
      out_body.reserve(content_len);
    }
    while (out_body.size() < content_len) {
      ssize_t n = recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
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
  } else {
    /* Neither Content-Length nor chunked: read until peer EOF. */
    peer_close = true;
  }
  if (out_peer_keep_alive != nullptr) *out_peer_keep_alive = !peer_close;
  return true;
}

static bool extract_json_string_from_sv(std::string_view json, size_t start_pos,
                                        std::string_view field,
                                        std::string& out_val,
                                        size_t max_chars = std::numeric_limits<size_t>::max()) {
  std::string pat;
  pat.reserve(field.size() + 2U);
  pat.push_back('"');
  pat.append(field.data(), field.size());
  pat.push_back('"');
  size_t pos = json.find(pat, start_pos);
  if (pos == std::string_view::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string_view::npos) return false;
  pos++;
  while (pos < json.size() &&
         (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' ||
          json[pos] == '\r')) {
    pos++;
  }
  if (pos >= json.size() || json[pos] != '"') return false;
  pos++;
  out_val.clear();
  if (max_chars < 65536U && out_val.capacity() < max_chars) {
    out_val.reserve(max_chars);
  }
  while (pos < json.size() && json[pos] != '"' && out_val.size() < max_chars) {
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

static bool extract_json_string_field(std::string_view json,
                                      std::string_view field,
                                      std::string& out_val,
                                      size_t max_chars = std::numeric_limits<size_t>::max()) {
  return extract_json_string_from_sv(json, 0U, field, out_val, max_chars);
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

static std::string strip_query_path(const std::string& path) {
  auto q = path.find('?');
  return (q == std::string::npos) ? path : path.substr(0, q);
}

/* Extract message "content" supporting BOTH plain JSON strings ("content":"...")
 * AND OpenAI SDK content-block arrays ("content":[{"type":"text","text":"..."}])
 * with zero full-object copies and optional bounded max_chars prefix unescaping. */
static bool extract_message_content(std::string_view obj,
                                    std::string& out_content,
                                    size_t max_chars = std::numeric_limits<size_t>::max()) {
  if (extract_json_string_field(obj, "content", out_content, max_chars)) {
    return true;
  }
  size_t pos = obj.find("\"content\"");
  if (pos == std::string_view::npos) return false;
  pos = obj.find(':', pos + 9U);
  if (pos == std::string_view::npos) return false;
  pos++;
  while (pos < obj.size() &&
         (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' ||
          obj[pos] == '\r')) {
    pos++;
  }
  if (pos >= obj.size() || obj[pos] != '[') return false;

  out_content.clear();
  if (max_chars < 65536U && out_content.capacity() < max_chars) {
    out_content.reserve(max_chars);
  }
  bool in_str = false;
  int brace_depth = 0;
  size_t block_start = std::string_view::npos;
  bool found_text = false;
  for (size_t i = pos + 1U; i < obj.size(); ++i) {
    char c = obj[i];
    if (in_str) {
      if (c == '\\' && i + 1U < obj.size()) {
        i++;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      if (brace_depth == 0) block_start = i;
      brace_depth++;
    } else if (c == '}') {
      brace_depth--;
      if (brace_depth == 0 && block_start != std::string_view::npos) {
        std::string_view blk = obj.substr(block_start, i - block_start + 1U);
        std::string txt;
        const size_t rem =
            (out_content.size() < max_chars) ? (max_chars - out_content.size()) : 0U;
        if (rem > 0U && extract_json_string_field(blk, "text", txt, rem)) {
          out_content.append(txt);
          found_text = true;
          if (out_content.size() >= max_chars) {
            break;
          }
        }
        block_start = std::string_view::npos;
      }
    } else if (c == ']' && brace_depth == 0) {
      break;
    }
  }
  return found_text;
}

/* Scan top-level objects inside the "messages":[...] array to find the first
 * message matching `target_role` using zero-copy string_view slices. */
static bool extract_chat_message_by_role(std::string_view json,
                                         std::string_view target_role,
                                         std::string& out_content,
                                         size_t max_chars = std::numeric_limits<size_t>::max()) {
  size_t mpos = json.find("\"messages\"");
  if (mpos == std::string_view::npos) return false;
  size_t arr = json.find('[', mpos + 10U);
  if (arr == std::string_view::npos) return false;

  bool in_str = false;
  int brace_depth = 0;
  size_t obj_start = std::string_view::npos;
  for (size_t i = arr + 1U; i < json.size(); ++i) {
    char c = json[i];
    if (in_str) {
      if (c == '\\' && i + 1U < json.size()) {
        i++;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      if (brace_depth == 0) obj_start = i;
      brace_depth++;
    } else if (c == '}') {
      brace_depth--;
      if (brace_depth == 0 && obj_start != std::string_view::npos) {
        std::string_view obj = json.substr(obj_start, i - obj_start + 1U);
        std::string role;
        if (extract_json_string_field(obj, "role", role, 32U) &&
            role == target_role &&
            extract_message_content(obj, out_content, max_chars)) {
          return true;
        }
        obj_start = std::string_view::npos;
      }
    } else if (c == ']' && brace_depth == 0) {
      break;
    }
  }
  return false;
}

/* Extract raw JSON array slice for top-level `"tools":[...]` so agentic tool
 * schemas participate in prefix cache disambiguation and automatic caching. */
static bool extract_json_array_raw(const std::string& json,
                                   const char* field,
                                   std::string& out_raw) {
  std::string pat = std::string("\"") + field + "\"";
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
  if (pos >= json.size() || json[pos] != '[') return false;
  bool in_str = false;
  int depth = 0;
  for (size_t i = pos; i < json.size(); ++i) {
    char c = json[i];
    if (in_str) {
      if (c == '\\' && i + 1U < json.size()) {
        i++;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '[') {
      depth++;
    } else if (c == ']') {
      depth--;
      if (depth == 0) {
        out_raw = json.substr(pos, i - pos + 1U);
        return out_raw.size() > 2U;
      }
    }
  }
  return false;
}

/* Extract automatic prefix key from explicit kv_prefix_key, /v1/chat/completions
 * system message + optional tools schema, long first user message (>= 2048B),
 * or /completion prompt (>= 512B). */
static bool derive_prefix_key(const std::string& path, const std::string& body,
                              std::string& out_key) {
  if (extract_json_string_field(body, "kv_prefix_key", out_key) &&
      !out_key.empty()) {
    return true;
  }
  if (path == "/v1/chat/completions") {
    std::string sys_content;
    bool has_sys = extract_chat_message_by_role(body, "system", sys_content);
    std::string tools_raw;
    bool has_tools = extract_json_array_raw(body, "tools", tools_raw);
    auto hash_with_tools = [&](const std::string& core) -> uint64_t {
      if (!has_tools) return mf_kvstore_hash64(core.data(), core.size());
      std::string buf;
      buf.reserve(core.size() + 1U + tools_raw.size());
      buf.append(core);
      buf.push_back('\x1e');
      buf.append(tools_raw);
      return mf_kvstore_hash64(buf.data(), buf.size());
    };
    if (has_sys && sys_content.size() >= 2048U) {
      out_key = "chat-sys-" + std::to_string(hash_with_tools(sys_content));
      return true;
    }
    std::string user_content;
    if (extract_chat_message_by_role(body, "user", user_content, 2048U) &&
        user_content.size() >= 2048U) {
      std::string combined;
      combined.reserve(sys_content.size() + 1U + 2048U);
      combined.append(sys_content);
      combined.push_back('\x1f');
      combined.append(user_content.data(), 2048U);
      out_key = "chat-usr-" + std::to_string(hash_with_tools(combined));
      return true;
    }
    if ((has_sys && sys_content.size() >= 256U) ||
        (has_tools && tools_raw.size() >= 2048U)) {
      out_key = "chat-sys-" + std::to_string(hash_with_tools(sys_content));
      return true;
    }
  }
  std::string prompt;
  if (extract_json_string_field(body, "prompt", prompt, 512U) &&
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
    case 204: return "No Content";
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

    if (job.memfd >= 0) {
      (void)engine_.save_slot_fd(job.model, job.prefix_key, job.memfd);
      close(job.memfd);
    } else if (!job.slot_file_path.empty()) {
      (void)engine_.save_slot_file(job.model, job.prefix_key,
                                   job.slot_file_path);
      std::error_code ec;
      fs::remove(job.slot_file_path, ec);
    }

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
                                   std::string slot_file_path, int memfd) {
  if (!cfg_.async_persist) {
    if (memfd >= 0) {
      (void)engine_.save_slot_fd(model, prefix_key, memfd);
      close(memfd);
    } else if (!slot_file_path.empty()) {
      (void)engine_.save_slot_file(model, prefix_key, slot_file_path);
      std::error_code ec;
      fs::remove(slot_file_path, ec);
    }
    return;
  }
  {
    std::lock_guard<std::mutex> lk(persist_mu_);
    persist_queue_.push_back(
        PersistJob{std::move(model), std::move(prefix_key),
                   std::move(slot_file_path), memfd});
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

void KvHttpServer::close_upstream_conn() {
  if (upstream_fd_ >= 0) {
    close(upstream_fd_);
    upstream_fd_ = -1;
  }
}

int KvHttpServer::connect_upstream() {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  set_tcp_nodelay(fd);

  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.upstream_port);
  if (inet_pton(AF_INET, cfg_.upstream_host.c_str(), &addr.sin_addr) != 1 ||
      connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

size_t KvHttpServer::memfd_bucket_index(uint32_t payload_bytes) {
  if (payload_bytes <= 300U * 1024U * 1024U) return 0U;
  if (payload_bytes <= 650U * 1024U * 1024U) return 1U;
  if (payload_bytes <= 1300U * 1024U * 1024U) return 2U;
  return 3U;
}

bool KvHttpServer::has_memfd_ipc() const {
  return memfd_ipc_used_.load(std::memory_order_acquire);
}

bool KvHttpServer::ensure_bucket_ready(size_t bucket_idx, size_t bank) {
  if (bucket_idx >= kNumMemfdBuckets || bank >= kRestoreBanks ||
      cfg_.slot_cache_dir.empty()) {
    return false;
  }
  MemfdBucket& b = memfd_buckets_[bucket_idx][bank];
  if (b.fd < 0) {
    std::string mname = "mf_kv_r" + std::to_string(bucket_idx) + "_" + std::to_string(bank);
    b.fd = create_ram_memfd(mname.c_str());
    if (b.fd < 0) return false;
  }
  if (b.symlink_fname.empty()) {
    std::string fname = (bank == 0U)
                            ? ("mf_slot_rb_" + std::to_string(bucket_idx) + ".bin")
                            : ("mf_slot_rb_" + std::to_string(bucket_idx) + "_" + std::to_string(bank) + ".bin");
    std::string link_path = cfg_.slot_cache_dir + "/" + fname;
    std::string target = "/proc/" +
                         std::to_string(static_cast<long>(getpid())) +
                         "/fd/" + std::to_string(b.fd);
    std::error_code ec;
    fs::remove(link_path, ec);
    if (symlink(target.c_str(), link_path.c_str()) != 0) {
      return false;
    }
    b.symlink_fname = std::move(fname);
  }
  memfd_ipc_used_.store(true, std::memory_order_release);
  return true;
}

size_t KvHttpServer::active_restore_banks_for_bucket(size_t bucket_idx) {
  if (bucket_idx == 0U) return kRestoreBanks;
  return (kRestoreBanks >= 2U) ? 2U : kRestoreBanks;
}

size_t KvHttpServer::acquire_restore_bank(size_t bucket_idx, bool parallel_mode) {
  std::unique_lock<std::mutex> lk(bank_pool_mu_);
  if (!parallel_mode || kRestoreBanks <= 1U) {
    bank_pool_cv_.wait(lk, [&]() { return !memfd_buckets_[bucket_idx][0U].in_use; });
    memfd_buckets_[bucket_idx][0U].in_use = true;
    return 0U;
  }
  const size_t avail = active_restore_banks_for_bucket(bucket_idx);
  size_t chosen = avail;
  bank_pool_cv_.wait(lk, [&]() {
    /* Prefer an already-mapped/prewarmed free bank to avoid cold page faults. */
    for (size_t b = 0U; b < avail; ++b) {
      if (!memfd_buckets_[bucket_idx][b].in_use &&
          memfd_buckets_[bucket_idx][b].map != nullptr) {
        chosen = b;
        return true;
      }
    }
    for (size_t b = 0U; b < avail; ++b) {
      if (!memfd_buckets_[bucket_idx][b].in_use) {
        chosen = b;
        return true;
      }
    }
    return false;
  });
  memfd_buckets_[bucket_idx][chosen].in_use = true;
  return chosen;
}

void KvHttpServer::release_restore_bank(size_t bucket_idx, size_t bank) {
  {
    std::lock_guard<std::mutex> lk(bank_pool_mu_);
    memfd_buckets_[bucket_idx][bank].in_use = false;
  }
  bank_pool_cv_.notify_one();
}

void KvHttpServer::prewarm_restore_bucket_bank(size_t idx, size_t bank,
                                               uint32_t payload_bytes) {
  {
    std::unique_lock<std::mutex> lk(bank_pool_mu_);
    bank_pool_cv_.wait(lk, [&]() { return !memfd_buckets_[idx][bank].in_use; });
    memfd_buckets_[idx][bank].in_use = true;
  }
  struct BankGuard {
    KvHttpServer* srv;
    size_t bidx;
    size_t b;
    ~BankGuard() { srv->release_restore_bank(bidx, b); }
  } guard{this, idx, bank};
  if (!ensure_bucket_ready(idx, bank)) return;
  MemfdBucket& b = memfd_buckets_[idx][bank];
  size_t aligned = (static_cast<size_t>(payload_bytes) + 4095U) & ~size_t(4095U);
  if (b.cap >= aligned && b.map != nullptr) return;
  if (b.map != nullptr && b.cap > 0U) {
    munmap(b.map, b.cap);
    b.map = nullptr;
    b.cap = 0U;
  }
  if (ftruncate(b.fd, static_cast<off_t>(aligned)) != 0) return;
  void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0);
  if (ptr == MAP_FAILED) return;
#if defined(MADV_HUGEPAGE)
  (void)madvise(ptr, aligned, MADV_HUGEPAGE);
#endif
  b.map = ptr;
  b.cap = aligned;
  /* Touch 1 byte per page so shmem pages are faulted before first request. */
  volatile uint8_t* bytes = static_cast<volatile uint8_t*>(ptr);
  for (size_t off = 0U; off < aligned; off += 4096U) {
    bytes[off] = 0U;
  }
}

void KvHttpServer::prewarm_restore_bucket(uint32_t payload_bytes) {
  constexpr uint64_t kMaxPrewarmBytes = 3584ULL * 1024ULL * 1024ULL;    /* 3.5 GiB */
  constexpr uint32_t kMaxDualBankPrewarmBytes = 512U * 1024U * 1024U;   /* 512 MiB */
  constexpr uint32_t kMaxQuadBankPrewarmBytes = 300U * 1024U * 1024U;   /* 300 MiB */
  if (payload_bytes == 0U || static_cast<uint64_t>(payload_bytes) > kMaxPrewarmBytes) return;
  size_t idx = memfd_bucket_index(payload_bytes);
  size_t num_banks = 1U;
  if (payload_bytes <= kMaxQuadBankPrewarmBytes) {
    num_banks = active_restore_banks_for_bucket(idx);
  } else if (payload_bytes <= kMaxDualBankPrewarmBytes) {
    num_banks = (kRestoreBanks >= 2U) ? 2U : kRestoreBanks;
  }
  if (num_banks <= 1U) {
    prewarm_restore_bucket_bank(idx, 0U, payload_bytes);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(num_banks);
  for (size_t bank = 0U; bank < num_banks; ++bank) {
    workers.emplace_back([this, idx, bank, payload_bytes]() {
      prewarm_restore_bucket_bank(idx, bank, payload_bytes);
    });
  }
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }
}

void KvHttpServer::release_memfd_buckets() {
  std::lock_guard<std::mutex> lk(bank_pool_mu_);
  for (size_t i = 0U; i < kNumMemfdBuckets; ++i) {
    for (size_t bank = 0U; bank < kRestoreBanks; ++bank) {
      MemfdBucket& b = memfd_buckets_[i][bank];
      b.in_use = false;
      if (!b.symlink_fname.empty() && !cfg_.slot_cache_dir.empty()) {
        std::error_code ec;
        fs::remove(cfg_.slot_cache_dir + "/" + b.symlink_fname, ec);
      }
      b.symlink_fname.clear();
      if (b.map != nullptr && b.cap > 0U) {
        munmap(b.map, b.cap);
      }
      b.map = nullptr;
      b.cap = 0U;
      if (b.fd >= 0) {
        close(b.fd);
        b.fd = -1;
      }
    }
  }
  memfd_ipc_used_.store(false, std::memory_order_release);
}

bool KvHttpServer::restore_slot_into_upstream(
    const std::string& model, const std::string& prefix_key, uint64_t slot_id,
    double* out_nvme_ms, double* out_upstream_ms, bool* out_used_memfd,
    bool parallel_mode) {
  if (out_nvme_ms != nullptr) *out_nvme_ms = 0.0;
  if (out_upstream_ms != nullptr) *out_upstream_ms = 0.0;
  if (out_used_memfd != nullptr) *out_used_memfd = false;

  uint32_t expected_bytes = engine_.prefix_payload_bytes(model, prefix_key);
  size_t bidx = memfd_bucket_index(expected_bytes);

  /* Acquire any free pre-warmed restore bank from the CV pool: single-slot uses
   * bank 0 only; multi-slot wakes immediately on whichever bank releases first
   * (up to 4 banks for <= 300 MiB slots) so NVMe reads overlap continuously with
   * upstream llama-server slot restores with zero head-of-line blocking. */
  const size_t bank = acquire_restore_bank(bidx, parallel_mode);
  struct RestoreBankGuard {
    KvHttpServer* srv;
    size_t idx;
    size_t b;
    ~RestoreBankGuard() { srv->release_restore_bank(idx, b); }
  } bank_guard{this, bidx, bank};

  auto t0 = std::chrono::steady_clock::now();
  bool use_memfd = ensure_bucket_ready(bidx, bank);
  std::string fname;
  std::string fpath;
  int rc = MF_KV_ERR_IO;

  if (use_memfd) {
    MemfdBucket& b = memfd_buckets_[bidx][bank];
    fname = b.symlink_fname;
    rc = engine_.restore_slot_mapped_fd(model, prefix_key, b.fd, &b.map, &b.cap);
  } else {
    fname = "mf_slot_r_" + std::to_string(slot_id) + ".bin";
    fpath = cfg_.slot_cache_dir.empty() ? fname
                                        : (cfg_.slot_cache_dir + "/" + fname);
    rc = engine_.restore_slot_file(model, prefix_key, fpath);
  }
  auto t1 = std::chrono::steady_clock::now();
  double nvme_ms = elapsed_ms(t0, t1);
  if (out_nvme_ms != nullptr) *out_nvme_ms = nvme_ms;
  if (out_used_memfd != nullptr) *out_used_memfd = use_memfd;
  if (rc != MF_KV_OK) {
    if (!use_memfd && !fpath.empty()) {
      std::error_code ec;
      fs::remove(fpath, ec);
    }
    return false;
  }

  int up_st = 0;
  std::string up_resp;
  std::string up_path = "/slots/" + std::to_string(slot_id) + "?action=restore";
  std::string up_body = "{\"filename\":\"" + fname + "\"}";
  bool ok = (parallel_mode
                 ? http_post_upstream_isolated(up_path, up_body, up_st, up_resp)
                 : http_post_upstream(up_path, up_body, up_st, up_resp)) &&
            up_st == 200;
  auto t2 = std::chrono::steady_clock::now();
  double up_ms = elapsed_ms(t1, t2);
  if (out_upstream_ms != nullptr) *out_upstream_ms = up_ms;
  if (ok) {
    last_restore_nvme_us_.store(static_cast<uint64_t>(nvme_ms * 1000.0),
                                std::memory_order_relaxed);
    last_restore_upstream_us_.store(static_cast<uint64_t>(up_ms * 1000.0),
                                    std::memory_order_relaxed);
  }
  if (!use_memfd && !fpath.empty()) {
    std::error_code ec;
    fs::remove(fpath, ec);
  }
  return ok;
}

/* Multi-slot concurrent cold-restore drain gate (active for all -np >= 2):
 * when a burst of cold restores arrives across parallel slots, let all
 * in-flight /slots/K?action=restore calls finish uncontended across the 4-bank
 * CV memfd pool before forwarding /v1/chat/completions to llama-server so an
 * early stream's GPU decode never starves sibling restores behind the
 * single-threaded upstream slot loop. The bounded slot-scaled cap (600..1600 ms
 * for 2..16 slots) prevents indefinite stalling while eliminating >2 s upstream
 * restore starvation spikes at -np 16; zero wait when active_restores_ == 0 or
 * in single-slot mode. */
uint32_t KvHttpServer::burst_coalesce_ms(uint32_t cur_slots) noexcept {
  static int env_override = -2;
  if (env_override == -2) {
    const char* env = std::getenv("METAFLUX_KVD_BURST_COALESCE_MS");
    if (env != nullptr && env[0] != '\0') {
      int v = std::atoi(env);
      if (v < 0) v = 0;
      if (v > 40) v = 40;
      env_override = v;
    } else {
      env_override = -1;
    }
  }
  if (env_override >= 0) {
    return static_cast<uint32_t>(env_override);
  }
  /* Scale quiet window gently with slot concurrency: 8 ms for -np 2..4 (zero
   * added tail on small bursts), 12 ms for -np 5..8, 16 ms for -np 9..16 so
   * 16-thread waves never split an early straggler ahead of the batch; full
   * cur_slots arrivals still flush immediately in <0.1 ms. */
  if (cur_slots > 8U) return 16U;
  if (cur_slots > 4U) return 12U;
  return 8U;
}

void KvHttpServer::release_ingress_parse_token() {
  bool notify = false;
  {
    std::lock_guard<std::mutex> bk(burst_mu_);
    if (ingress_parsing_ > 0U) {
      ingress_parsing_--;
      notify = (ingress_parsing_ == 0U && burst_restores_in_flight_ == 0U &&
                post_restore_pending_ == 0U && !burst_waiters_.empty());
    }
  }
  if (notify) {
    burst_cv_.notify_all();
  }
}

void KvHttpServer::release_post_restore_token() {
  bool notify = false;
  {
    std::lock_guard<std::mutex> bk(burst_mu_);
    if (post_restore_pending_ > 0U) {
      post_restore_pending_--;
      notify = (ingress_parsing_ == 0U && burst_restores_in_flight_ == 0U &&
                post_restore_pending_ == 0U && !burst_waiters_.empty());
    }
  }
  if (notify) {
    burst_cv_.notify_all();
  }
}

bool KvHttpServer::coalesce_and_send_last_byte(int ufd, char last_byte,
                                               uint32_t cur_slots,
                                               bool* ingress_token,
                                               bool* post_restore_token) {
  const uint32_t quiet_ms = burst_coalesce_ms(cur_slots);
  if (quiet_ms == 0U || cur_slots <= 1U) {
    if (ingress_token != nullptr && *ingress_token) {
      *ingress_token = false;
      release_ingress_parse_token();
    }
    if (post_restore_token != nullptr && *post_restore_token) {
      *post_restore_token = false;
      release_post_restore_token();
    }
    return send_all(ufd, &last_byte, 1U);
  }

  BurstWaiter waiter;
  waiter.fd = ufd;
  waiter.last_byte = last_byte;

  const uint32_t hard_cap_ms =
      (cur_slots * 4U > 40U) ? (cur_slots * 4U) : 40U;
  uint32_t restore_cap_ms = cur_slots * 100U;
  if (restore_cap_ms < 600U) restore_cap_ms = 600U;
  if (restore_cap_ms > 1600U) restore_cap_ms = 1600U;
  const bool wait_for_restores = (post_restore_token != nullptr);
  const auto enter_tp = std::chrono::steady_clock::now();
  const auto hard_deadline = enter_tp + std::chrono::milliseconds(hard_cap_ms);
  const auto restore_deadline =
      enter_tp + std::chrono::milliseconds(restore_cap_ms);
  std::unique_lock<std::mutex> lk(burst_mu_);
  if (ingress_token != nullptr && *ingress_token) {
    *ingress_token = false;
    if (ingress_parsing_ > 0U) ingress_parsing_--;
  }
  if (post_restore_token != nullptr && *post_restore_token) {
    *post_restore_token = false;
    if (post_restore_pending_ > 0U) post_restore_pending_--;
  }
  burst_waiters_.push_back(&waiter);
  burst_activity_seq_++;
  burst_cv_.notify_all();

  auto flush_batch_locked = [&]() {
    std::vector<BurstWaiter*> batch;
    batch.swap(burst_waiters_);
    lk.unlock();
    for (BurstWaiter* w : batch) {
      w->send_ok = send_all(w->fd, &w->last_byte, 1U);
    }
    lk.lock();
    for (BurstWaiter* w : batch) {
      w->released = true;
    }
    burst_cv_.notify_all();
  };

  for (;;) {
    if (waiter.released) {
      return waiter.send_ok;
    }
    if (!running_.load()) {
      auto it = std::find(burst_waiters_.begin(), burst_waiters_.end(), &waiter);
      if (it != burst_waiters_.end()) {
        burst_waiters_.erase(it);
        return false;
      }
      /* Already swapped into another thread's active <15us flush batch; wait until done. */
      burst_cv_.wait(lk, [&]() { return waiter.released; });
      return waiter.send_ok;
    }
    const auto now = std::chrono::steady_clock::now();
    const bool restores_blocking =
        wait_for_restores && (burst_restores_in_flight_ > 0U);
    const auto eff_deadline =
        restores_blocking ? restore_deadline : hard_deadline;
    if (burst_waiters_.size() >= cur_slots || now >= eff_deadline) {
      flush_batch_locked();
      return waiter.send_ok;
    }
    if (restores_blocking || ingress_parsing_ > 0U ||
        post_restore_pending_ > 0U) {
      burst_cv_.wait_until(lk, eff_deadline, [&]() {
        const bool rb = wait_for_restores && (burst_restores_in_flight_ > 0U);
        return waiter.released || !running_.load() ||
               burst_waiters_.size() >= cur_slots ||
               (!rb && ingress_parsing_ == 0U && post_restore_pending_ == 0U);
      });
    } else {
      const uint64_t seq = burst_activity_seq_;
      auto quiet_deadline = now + std::chrono::milliseconds(quiet_ms);
      if (quiet_deadline > hard_deadline) quiet_deadline = hard_deadline;
      const bool woke = burst_cv_.wait_until(lk, quiet_deadline, [&]() {
        const bool rb = wait_for_restores && (burst_restores_in_flight_ > 0U);
        return waiter.released || !running_.load() ||
               burst_waiters_.size() >= cur_slots || rb ||
               ingress_parsing_ > 0U || post_restore_pending_ > 0U ||
               burst_activity_seq_ != seq;
      });
      if (!woke && !waiter.released && running_.load() &&
          !(wait_for_restores && burst_restores_in_flight_ > 0U) &&
          ingress_parsing_ == 0U && post_restore_pending_ == 0U &&
          burst_activity_seq_ == seq) {
        flush_batch_locked();
        return waiter.send_ok;
      }
    }
  }
}

bool KvHttpServer::restore_slot_parallel_coalesced(const std::string& model,
                                                   const std::string& prefix_key,
                                                   uint64_t slot_id,
                                                   const std::string& res_key,
                                                   uint32_t cur_slots,
                                                   bool* ingress_token,
                                                   bool* out_post_restore_token) {
  if (out_post_restore_token != nullptr) *out_post_restore_token = false;
  const bool want_burst = (burst_coalesce_ms(cur_slots) > 0U && cur_slots > 1U &&
                           out_post_restore_token != nullptr);
  {
    std::lock_guard<std::mutex> rg(restore_gate_mu_);
    active_restores_++;
    if (want_burst) {
      std::lock_guard<std::mutex> bk(burst_mu_);
      burst_restores_in_flight_++;
      if (ingress_token != nullptr && *ingress_token) {
        *ingress_token = false;
        if (ingress_parsing_ > 0U) ingress_parsing_--;
      }
      burst_activity_seq_++;
    }
  }
  if (!want_burst && ingress_token != nullptr && *ingress_token) {
    *ingress_token = false;
    release_ingress_parse_token();
  }
  bool ok = restore_slot_into_upstream(model, prefix_key, slot_id, nullptr,
                                       nullptr, nullptr, true);
  if (ok) {
    set_slot_resident_key(slot_id, res_key);
  }
  bool my_handoff = false;
  {
    std::unique_lock<std::mutex> rg(restore_gate_mu_);
    if (active_restores_ > 0U) {
      active_restores_--;
    }
    if (active_restores_ == 0U) {
      if (want_burst) {
        const uint32_t self_add = ok ? 1U : 0U;
        const uint32_t total =
            static_cast<uint32_t>(restore_handoffs_.size()) + self_add;
        {
          std::lock_guard<std::mutex> bk(burst_mu_);
          if (burst_restores_in_flight_ > 0U) burst_restores_in_flight_--;
          if (total > 0U) {
            post_restore_pending_ += total;
          }
          burst_activity_seq_++;
          burst_cv_.notify_all();
        }
        for (bool* h : restore_handoffs_) {
          *h = true;
        }
        restore_handoffs_.clear();
        if (self_add > 0U) {
          my_handoff = true;
        }
      }
      restore_gate_cv_.notify_all();
    } else if (ok) {
      if (want_burst) {
        std::lock_guard<std::mutex> bk(burst_mu_);
        if (burst_restores_in_flight_ > 0U) burst_restores_in_flight_--;
        burst_activity_seq_++;
        if (burst_restores_in_flight_ == 0U) burst_cv_.notify_all();
      }
      const uint64_t my_epoch = restore_gate_epoch_;
      if (want_burst) {
        restore_handoffs_.push_back(&my_handoff);
      }
      uint32_t cap_ms = cur_slots * 100U;
      if (cap_ms < 600U) cap_ms = 600U;
      if (cap_ms > 1600U) cap_ms = 1600U;
      const bool drained = restore_gate_cv_.wait_for(
          rg, std::chrono::milliseconds(cap_ms), [this, my_epoch]() {
            return active_restores_ == 0U || restore_gate_epoch_ != my_epoch ||
                   !running_.load();
          });
      if (!drained && active_restores_ > 0U && restore_gate_epoch_ == my_epoch) {
        restore_gate_epoch_++;
        if (want_burst && !restore_handoffs_.empty()) {
          {
            std::lock_guard<std::mutex> bk(burst_mu_);
            post_restore_pending_ +=
                static_cast<uint32_t>(restore_handoffs_.size());
            burst_activity_seq_++;
          }
          for (bool* h : restore_handoffs_) {
            *h = true;
          }
          restore_handoffs_.clear();
        }
        restore_gate_cv_.notify_all();
      }
      if (want_burst && !my_handoff) {
        auto it = std::find(restore_handoffs_.begin(), restore_handoffs_.end(),
                            &my_handoff);
        if (it != restore_handoffs_.end()) {
          restore_handoffs_.erase(it);
        }
      }
    } else if (want_burst) {
      std::lock_guard<std::mutex> bk(burst_mu_);
      if (burst_restores_in_flight_ > 0U) burst_restores_in_flight_--;
      burst_activity_seq_++;
      if (burst_restores_in_flight_ == 0U) burst_cv_.notify_all();
    }
  }
  if (out_post_restore_token != nullptr) {
    *out_post_restore_token = my_handoff;
  }
  return ok;
}

bool KvHttpServer::save_slot_from_upstream(
    const std::string& model, const std::string& prefix_key, uint64_t slot_id,
    bool async_mode, double* out_upstream_ms, double* out_nvme_ms,
    bool* out_used_memfd, bool parallel_mode) {
  if (out_upstream_ms != nullptr) *out_upstream_ms = 0.0;
  if (out_nvme_ms != nullptr) *out_nvme_ms = 0.0;
  if (out_used_memfd != nullptr) *out_used_memfd = false;

  uint64_t seq = save_seq_.fetch_add(1U) + 1U;
  std::string sname = "mf_slot_s_" + std::to_string(slot_id) + "_" +
                      std::to_string(seq) + ".bin";
  std::string spath = cfg_.slot_cache_dir.empty()
                          ? sname
                          : (cfg_.slot_cache_dir + "/" + sname);

  int save_mfd = -1;
  bool use_memfd = false;
  if (!cfg_.slot_cache_dir.empty()) {
    save_mfd = create_ram_memfd("mf_kv_save");
    if (save_mfd >= 0) {
      std::string target = "/proc/" +
                           std::to_string(static_cast<long>(getpid())) +
                           "/fd/" + std::to_string(save_mfd);
      std::error_code ec;
      fs::remove(spath, ec);
      if (symlink(target.c_str(), spath.c_str()) == 0) {
        use_memfd = true;
      } else {
        close(save_mfd);
        save_mfd = -1;
      }
    }
  }
  if (out_used_memfd != nullptr) *out_used_memfd = use_memfd;

  auto t0 = std::chrono::steady_clock::now();
  int sst = 0;
  std::string sresp;
  std::string up_path = "/slots/" + std::to_string(slot_id) + "?action=save";
  std::string up_body = "{\"filename\":\"" + sname + "\"}";
  bool ok = (parallel_mode
                 ? http_post_upstream_isolated(up_path, up_body, sst, sresp)
                 : http_post_upstream(up_path, up_body, sst, sresp)) &&
            sst == 200;
  auto t1 = std::chrono::steady_clock::now();
  if (out_upstream_ms != nullptr) *out_upstream_ms = elapsed_ms(t0, t1);

  if (use_memfd) {
    /* Remove symlink immediately; save_mfd stays alive in RAM. */
    std::error_code ec;
    fs::remove(spath, ec);
  }

  if (!ok) {
    if (save_mfd >= 0) close(save_mfd);
    if (!use_memfd) {
      std::error_code ec;
      fs::remove(spath, ec);
    }
    return false;
  }

  if (async_mode && cfg_.async_persist) {
    enqueue_persist(model, prefix_key, use_memfd ? std::string{} : spath,
                    save_mfd);
    return true;
  }

  int rc = use_memfd ? engine_.save_slot_fd(model, prefix_key, save_mfd)
                     : engine_.save_slot_file(model, prefix_key, spath);
  auto t2 = std::chrono::steady_clock::now();
  if (out_nvme_ms != nullptr) *out_nvme_ms = elapsed_ms(t1, t2);
  if (save_mfd >= 0) close(save_mfd);
  if (!use_memfd) {
    std::error_code ec;
    fs::remove(spath, ec);
  }
  return rc == MF_KV_OK;
}

int KvHttpServer::start() {
  stop();
  if (!cfg_.slot_cache_dir.empty()) {
    std::error_code ec;
    fs::create_directories(cfg_.slot_cache_dir, ec);
    (void)ensure_bucket_ready(0U);
    uint32_t max_bytes = engine_.max_entry_bytes();
    if (max_bytes > 0U) {
      prewarm_restore_bucket(max_bytes);
    }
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
  restore_gate_cv_.notify_all();
  burst_cv_.notify_all();
  if (listen_fd_ >= 0) {
    shutdown(listen_fd_, SHUT_RDWR);
    close(listen_fd_);
    listen_fd_ = -1;
  }
  {
    std::unique_lock<std::mutex> lk(clients_mu_);
    clients_cv_.wait(lk, [this]() { return active_clients_ == 0U; });
  }
  if (persist_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(persist_mu_);
      persist_stop_ = true;
    }
    persist_cv_.notify_all();
    persist_thread_.join();
  }
  close_upstream_conn();
  release_memfd_buckets();
  {
    std::lock_guard<std::mutex> lk(slots_mu_);
    for (size_t i = 0U; i < kMaxSlots; ++i) {
      slot_states_[i] = SlotState{};
    }
    num_slots_ = 1U;
    slots_detected_ = false;
    slot_clock_ = 0U;
    active_slot_dispatches_ = 0U;
  }
}

namespace {

uint32_t count_slots_in_json_array(const std::string& json) {
  size_t i = 0U;
  while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) {
    ++i;
  }
  if (i >= json.size() || json[i] != '[') return 0U;
  ++i;
  uint32_t count = 0U;
  int depth = 0;
  bool in_str = false;
  bool esc = false;
  for (; i < json.size(); ++i) {
    char c = json[i];
    if (in_str) {
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      if (depth == 0) count++;
      depth++;
    } else if (c == '}') {
      if (depth > 0) depth--;
    } else if (c == ']' && depth == 0) {
      break;
    }
  }
  return count;
}

std::string inject_json_id_slot(const std::string& body, uint64_t slot_id) {
  size_t pos = body.find('{');
  if (pos == std::string::npos) return body;
  std::string out;
  out.reserve(body.size() + 24U);
  out.append(body, 0U, pos + 1U);
  out.append("\"id_slot\":");
  out.append(std::to_string(slot_id));
  size_t next = pos + 1U;
  while (next < body.size() &&
         (body[next] == ' ' || body[next] == '\t' || body[next] == '\r' || body[next] == '\n')) {
    ++next;
  }
  if (next < body.size() && body[next] != '}') {
    out.push_back(',');
  }
  out.append(body, pos + 1U, body.size() - (pos + 1U));
  return out;
}

}  // namespace

void KvHttpServer::ensure_slots_detected() {
  {
    std::lock_guard<std::mutex> lk(slots_mu_);
    if (slots_detected_) return;
  }
  std::lock_guard<std::mutex> probe_lk(slots_probe_mu_);
  {
    std::lock_guard<std::mutex> lk(slots_mu_);
    if (slots_detected_) return;
  }
  int st = 0;
  std::string resp;
  uint32_t detected = 1U;
  if (http_get_upstream("/slots", st, resp) && st == 200) {
    uint32_t n = count_slots_in_json_array(resp);
    if (n >= 1U) {
      detected = (n > kMaxSlots) ? static_cast<uint32_t>(kMaxSlots) : n;
    }
  }
  std::lock_guard<std::mutex> lk(slots_mu_);
  if (!slots_detected_) {
    num_slots_ = detected;
    slots_detected_ = true;
  }
}

uint64_t KvHttpServer::acquire_slot(bool has_explicit_slot,
                                    uint64_t explicit_slot,
                                    const std::string& res_key) {
  ensure_slots_detected();
  std::unique_lock<std::mutex> lk(slots_mu_);
  if (has_explicit_slot) {
    uint64_t sid = (explicit_slot < kMaxSlots) ? explicit_slot : cfg_.default_slot_id;
    slots_cv_.wait(lk, [&]() { return !slot_states_[sid].busy; });
    slot_states_[sid].busy = true;
    slot_states_[sid].last_use = ++slot_clock_;
    active_slot_dispatches_++;
    if (active_slot_dispatches_ > max_concurrent_slots_.load(std::memory_order_relaxed)) {
      max_concurrent_slots_.store(active_slot_dispatches_, std::memory_order_relaxed);
    }
    if (active_slot_dispatches_ >= 2U) {
      concurrent_dispatches_.fetch_add(1U, std::memory_order_relaxed);
    }
    return sid;
  }

  uint32_t limit = (num_slots_ >= 1U && num_slots_ <= kMaxSlots) ? num_slots_ : 1U;
  uint64_t chosen = 0U;
  slots_cv_.wait(lk, [&]() {
    int best_res = -1;
    int best_empty = -1;
    int best_lru = -1;
    uint64_t oldest_use = UINT64_MAX;
    for (uint32_t i = 0U; i < limit; ++i) {
      if (slot_states_[i].busy) continue;
      if (!res_key.empty() && slot_states_[i].resident_key == res_key) {
        best_res = static_cast<int>(i);
        break;
      }
      if (slot_states_[i].resident_key.empty() && best_empty < 0) {
        best_empty = static_cast<int>(i);
      }
      if (slot_states_[i].last_use < oldest_use) {
        oldest_use = slot_states_[i].last_use;
        best_lru = static_cast<int>(i);
      }
    }
    if (best_res >= 0) {
      chosen = static_cast<uint64_t>(best_res);
      return true;
    }
    if (best_empty >= 0) {
      chosen = static_cast<uint64_t>(best_empty);
      return true;
    }
    if (best_lru >= 0) {
      chosen = static_cast<uint64_t>(best_lru);
      return true;
    }
    return false;
  });
  slot_states_[chosen].busy = true;
  slot_states_[chosen].last_use = ++slot_clock_;
  active_slot_dispatches_++;
  if (active_slot_dispatches_ > max_concurrent_slots_.load(std::memory_order_relaxed)) {
    max_concurrent_slots_.store(active_slot_dispatches_, std::memory_order_relaxed);
  }
  if (active_slot_dispatches_ >= 2U) {
    concurrent_dispatches_.fetch_add(1U, std::memory_order_relaxed);
  }
  return chosen;
}

void KvHttpServer::release_slot(uint64_t slot_id) {
  {
    std::lock_guard<std::mutex> lk(slots_mu_);
    if (slot_id < kMaxSlots) {
      slot_states_[slot_id].busy = false;
      slot_states_[slot_id].last_use = ++slot_clock_;
    }
    if (active_slot_dispatches_ > 0U) {
      active_slot_dispatches_--;
    }
  }
  slots_cv_.notify_one();
}

std::string KvHttpServer::get_slot_resident_key(uint64_t slot_id) {
  std::lock_guard<std::mutex> lk(slots_mu_);
  return (slot_id < kMaxSlots) ? slot_states_[slot_id].resident_key : std::string{};
}

void KvHttpServer::set_slot_resident_key(uint64_t slot_id,
                                         const std::string& res_key) {
  std::lock_guard<std::mutex> lk(slots_mu_);
  if (slot_id < kMaxSlots) {
    slot_states_[slot_id].resident_key = res_key;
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
    set_tcp_nodelay(cfd);
    {
      std::lock_guard<std::mutex> bk(burst_mu_);
      ingress_parsing_++;
      burst_activity_seq_++;
    }
    {
      std::lock_guard<std::mutex> lk(clients_mu_);
      active_clients_++;
    }
    std::thread([this, cfd]() {
      handle_client(cfd);
      close(cfd);
      std::lock_guard<std::mutex> lk(clients_mu_);
      if (active_clients_ > 0U) active_clients_--;
      if (active_clients_ == 0U) clients_cv_.notify_all();
    }).detach();
  }
}

bool KvHttpServer::http_post_upstream(const std::string& path,
                                      const std::string& body, int& out_status,
                                      std::string& out_resp_body) {
  out_status = 502;
  out_resp_body.clear();

  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: " << cfg_.upstream_host << ":" << cfg_.upstream_port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: keep-alive\r\n\r\n";
  std::string hdr = req.str();

  for (int attempt = 0; attempt < 2; ++attempt) {
    bool reused = (upstream_fd_ >= 0);
    if (!reused) {
      upstream_fd_ = connect_upstream();
      if (upstream_fd_ < 0) return false;
    }

    if (!send_all_pair(upstream_fd_, hdr, body)) {
      close_upstream_conn();
      if (reused) continue;
      return false;
    }

    std::string head;
    bool keep_alive = false;
    if (!read_http_message(upstream_fd_, head, out_resp_body, &keep_alive)) {
      close_upstream_conn();
      if (reused) continue;
      return false;
    }
    if (!keep_alive) {
      close_upstream_conn();
    }

    auto sp1 = head.find(' ');
    if (sp1 != std::string::npos) {
      out_status = std::atoi(head.c_str() + sp1 + 1U);
    }
    return true;
  }
  return false;
}

bool KvHttpServer::http_post_upstream_isolated(const std::string& path,
                                               const std::string& body,
                                               int& out_status,
                                               std::string& out_resp_body,
                                               uint32_t coalesce_slots,
                                               bool* ingress_token,
                                               bool* post_restore_token) {
  out_status = 502;
  out_resp_body.clear();
  int fd = connect_upstream();
  if (fd < 0) return false;
  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: " << cfg_.upstream_host << ":" << cfg_.upstream_port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  std::string hdr = req.str();
  const bool use_coalesce =
      (coalesce_slots > 1U && burst_coalesce_ms(coalesce_slots) > 0U &&
       !body.empty());
  if (use_coalesce) {
    if (!send_all_pair_len(fd, hdr.data(), hdr.size(), body.data(),
                           body.size() - 1U) ||
        !coalesce_and_send_last_byte(fd, body.back(), coalesce_slots,
                                     ingress_token, post_restore_token)) {
      close(fd);
      return false;
    }
  } else if (!send_all_pair(fd, hdr, body)) {
    close(fd);
    return false;
  }
  std::string head;
  bool ok = read_http_message(fd, head, out_resp_body, nullptr);
  close(fd);
  if (!ok) return false;
  auto sp1 = head.find(' ');
  if (sp1 != std::string::npos) {
    out_status = std::atoi(head.c_str() + sp1 + 1U);
  }
  return true;
}

bool KvHttpServer::http_get_upstream(const std::string& path, int& out_status,
                                     std::string& out_resp_body) {
  out_status = 502;
  out_resp_body.clear();
  int fd = connect_upstream();
  if (fd < 0) return false;
  std::ostringstream req;
  req << "GET " << path << " HTTP/1.1\r\n"
      << "Host: " << cfg_.upstream_host << ":" << cfg_.upstream_port << "\r\n"
      << "Connection: close\r\n\r\n";
  std::string wire = req.str();
  if (!send_all(fd, wire.data(), wire.size())) {
    close(fd);
    return false;
  }
  std::string head;
  bool ok = read_http_message(fd, head, out_resp_body, nullptr);
  close(fd);
  if (!ok) return false;
  auto sp1 = head.find(' ');
  if (sp1 != std::string::npos) {
    out_status = std::atoi(head.c_str() + sp1 + 1U);
  }
  return true;
}

bool KvHttpServer::stream_proxy_upstream(int client_fd, const std::string& path,
                                         const std::string& body,
                                         bool* out_http_ok,
                                         uint32_t coalesce_slots,
                                         bool* ingress_token,
                                         bool* post_restore_token) {
  if (out_http_ok != nullptr) *out_http_ok = false;
  int fd = connect_upstream();
  if (fd < 0) return false;
  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: " << cfg_.upstream_host << ":" << cfg_.upstream_port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  std::string hdr = req.str();
  const bool use_coalesce =
      (coalesce_slots > 1U && burst_coalesce_ms(coalesce_slots) > 0U &&
       !body.empty());
  if (use_coalesce) {
    if (!send_all_pair_len(fd, hdr.data(), hdr.size(), body.data(),
                           body.size() - 1U) ||
        !coalesce_and_send_last_byte(fd, body.back(), coalesce_slots,
                                     ingress_token, post_restore_token)) {
      close(fd);
      return false;
    }
  } else if (!send_all_pair(fd, hdr, body)) {
    close(fd);
    return false;
  }
  char buf[16384];
  bool checked_status = false;
  bool client_ok = true;
  for (;;) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    if (!checked_status) {
      checked_status = true;
      std::string first(buf, static_cast<size_t>(n < 32 ? n : 32));
      if (out_http_ok != nullptr &&
          (first.find(" 200 ") != std::string::npos ||
           first.find(" 200\r") != std::string::npos)) {
        *out_http_ok = true;
      }
    }
    if (!send_all(client_fd, buf, static_cast<size_t>(n))) {
      client_ok = false;
      break;
    }
  }
  close(fd);
  return client_ok;
}

void KvHttpServer::handle_client(int client_fd) {
  bool has_ingress = true;
  struct IngressGuard {
    KvHttpServer* srv;
    bool* flag;
    ~IngressGuard() {
      if (*flag) {
        *flag = false;
        srv->release_ingress_parse_token();
      }
    }
  } ingress_guard{this, &has_ingress};

  std::string head;
  std::string body;
  if (!read_http_message(client_fd, head, body, nullptr, true)) return;

  auto line_end = head.find("\r\n");
  std::string req_line =
      (line_end == std::string::npos) ? head : head.substr(0, line_end);
  std::istringstream rl(req_line);
  std::string method, path;
  rl >> method >> path;
  std::string route_path = strip_query_path(path);

  if (method == "OPTIONS") {
    if (has_ingress) {
      has_ingress = false;
      release_ingress_parse_token();
    }
    const char* cors =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-MetaFlux-Force-Restore\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    (void)send_all(client_fd, cors, std::strlen(cors));
    return;
  }

  /* Fast SSE streaming pass-through with zero-disk memfd NVMe prefix restore,
   * automatic multi-slot (-np N) concurrent scheduling, AND async NVMe persist! */
  if (method == "POST" &&
      (route_path == "/completion" || route_path == "/v1/completions" ||
       route_path == "/v1/chat/completions") &&
      json_has_stream_true(body)) {
    std::string model = cfg_.default_model;
    std::string prefix_key;
    uint64_t explicit_slot = cfg_.default_slot_id;
    (void)extract_json_string_field(body, "model", model);
    bool has_explicit_slot = extract_json_u64_field(body, "id_slot", explicit_slot);
    bool force_restore = header_has_force_restore(head);
    bool has_key = derive_prefix_key(route_path, body, prefix_key);
    std::string res_key = has_key ? (model + "|" + prefix_key) : std::string{};

    uint64_t slot_id = acquire_slot(has_explicit_slot, explicit_slot, res_key);
    struct SlotReleaseGuard {
      KvHttpServer* srv;
      uint64_t sid;
      ~SlotReleaseGuard() { srv->release_slot(sid); }
    } slot_guard{this, slot_id};

    uint32_t cur_slots = 1U;
    {
      std::lock_guard<std::mutex> lk(slots_mu_);
      cur_slots = num_slots_;
    }
    const bool par_slots = (cur_slots > 1U);
    if (!par_slots && has_ingress) {
      has_ingress = false;
      release_ingress_parse_token();
    }

    bool restored_from_nvme = false;
    bool resident_hit = false;
    bool has_post_restore = false;
    struct PostRestoreGuard {
      KvHttpServer* srv;
      bool* flag;
      ~PostRestoreGuard() {
        if (*flag) {
          *flag = false;
          srv->release_post_restore_token();
        }
      }
    } post_restore_guard{this, &has_post_restore};

    if (has_key) {
      std::string cur_res = get_slot_resident_key(slot_id);
      if (!force_restore && !cur_res.empty() && cur_res == res_key) {
        resident_hit = true;
        slot_resident_skips_.fetch_add(1U);
      } else if (engine_.has_prefix_state(model, prefix_key)) {
        if (par_slots) {
          restored_from_nvme = restore_slot_parallel_coalesced(
              model, prefix_key, slot_id, res_key, cur_slots,
              has_ingress ? &has_ingress : nullptr, &has_post_restore);
        } else {
          if (has_ingress) {
            has_ingress = false;
            release_ingress_parse_token();
          }
          std::lock_guard<std::mutex> up_lk(upstream_mu_);
          if (restore_slot_into_upstream(model, prefix_key, slot_id, nullptr,
                                         nullptr, nullptr, false)) {
            restored_from_nvme = true;
            set_slot_resident_key(slot_id, res_key);
          }
        }
      } else {
        set_slot_resident_key(slot_id, std::string{});
      }
    } else {
      set_slot_resident_key(slot_id, std::string{});
    }

    std::string fwd_body =
        (cur_slots > 1U && !has_explicit_slot) ? inject_json_id_slot(body, slot_id) : body;

    bool http_ok = false;
    bool streamed_ok = stream_proxy_upstream(
        client_fd, path, fwd_body, &http_ok, cur_slots,
        has_ingress ? &has_ingress : nullptr,
        has_post_restore ? &has_post_restore : nullptr);
    if (has_ingress) {
      has_ingress = false;
      release_ingress_parse_token();
    }
    if (has_post_restore) {
      has_post_restore = false;
      release_post_restore_token();
    }
    if (!streamed_ok && !http_ok) {
      const char* err =
          "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 31\r\nConnection: "
          "close\r\n\r\n{\"error\":\"upstream unreachable\"}";
      (void)send_all(client_fd, err, std::strlen(err));
      return;
    }
    /* Close client write side immediately so client sees zero added latency,
     * then persist newly warmed cold SSE prefix asynchronously via memfd. */
    shutdown(client_fd, SHUT_WR);
    if (streamed_ok && http_ok && has_key && !restored_from_nvme &&
        !resident_hit) {
      if (par_slots) {
        if (save_slot_from_upstream(model, prefix_key, slot_id, true, nullptr,
                                    nullptr, nullptr, true)) {
          set_slot_resident_key(slot_id, res_key);
        }
      } else {
        std::lock_guard<std::mutex> up_lk(upstream_mu_);
        if (save_slot_from_upstream(model, prefix_key, slot_id, true, nullptr,
                                    nullptr, nullptr, false)) {
          set_slot_resident_key(slot_id, res_key);
        }
      }
    }
    return;
  }

  int status = 200;
  std::string ctype = "application/json";
  std::string resp_body =
      handle_request(method, path, head, body, status, ctype,
                     has_ingress ? &has_ingress : nullptr);

  std::ostringstream resp;
  resp << "HTTP/1.1 " << status << " " << status_text(status) << "\r\n"
       << "Access-Control-Allow-Origin: *\r\n"
       << "Content-Type: " << ctype << "\r\n"
       << "Content-Length: " << resp_body.size() << "\r\n"
       << "Connection: close\r\n\r\n";
  std::string hdr = resp.str();
  (void)send_all_pair(client_fd, hdr, resp_body);
}

std::string KvHttpServer::handle_request(const std::string& method,
                                         const std::string& path,
                                         const std::string& head,
                                         const std::string& body,
                                         int& out_status,
                                         std::string& out_content_type,
                                         bool* ingress_token) {
  out_content_type = "application/json";
  std::string route_path = strip_query_path(path);

  auto release_ing = [&]() {
    if (ingress_token != nullptr && *ingress_token) {
      *ingress_token = false;
      release_ingress_parse_token();
    }
  };

  if (method == "GET" && route_path == "/health") {
    release_ing();
    out_status = 200;
    return "{\"status\":\"ok\",\"service\":\"metaflux-kvd\"}";
  }

  /* Lock-free passthrough for standard OpenAI discovery & llama-server metadata. */
  if (method == "GET" &&
      (route_path == "/v1/models" || route_path == "/models" ||
       route_path == "/props" || route_path == "/slots")) {
    release_ing();
    std::string up_resp;
    if (!http_get_upstream(path, out_status, up_resp)) {
      out_status = 502;
      return "{\"error\":\"upstream unreachable\"}";
    }
    return up_resp;
  }

  if (method == "GET" && route_path == "/v1/nvme/status") {
    release_ing();
    out_status = 200;
    mf_kvstore_stats_t st = engine_.stats();
    uint32_t nslots = 1U;
    {
      std::lock_guard<std::mutex> lk(slots_mu_);
      nslots = num_slots_;
    }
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
       << ",\"ipc_mode\":\"" << (has_memfd_ipc() ? "memfd" : "file") << "\""
       << ",\"slot_resident_skips\":" << slot_resident_skips_.load()
       << ",\"num_slots\":" << nslots
       << ",\"max_concurrent_slots\":"
       << max_concurrent_slots_.load(std::memory_order_relaxed)
       << ",\"concurrent_dispatches\":"
       << concurrent_dispatches_.load(std::memory_order_relaxed)
       << ",\"last_restore_nvme_ms\":"
       << (static_cast<double>(last_restore_nvme_us_.load(std::memory_order_relaxed)) / 1000.0)
       << ",\"last_restore_upstream_ms\":"
       << (static_cast<double>(last_restore_upstream_us_.load(std::memory_order_relaxed)) / 1000.0)
       << "}}";
    return os.str();
  }

  if (method == "POST" && route_path == "/v1/kv/invalidate") {
    release_ing();
    std::lock_guard<std::mutex> lk(slots_mu_);
    for (size_t i = 0U; i < kMaxSlots; ++i) {
      slot_states_[i].resident_key.clear();
    }
    out_status = 200;
    return "{\"invalidated\":true}";
  }

  if (method == "POST" &&
      (route_path == "/v1/kv/save" || route_path == "/v1/kv/restore")) {
    release_ing();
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
    std::lock_guard<std::mutex> up_lk(upstream_mu_);

    if (route_path == "/v1/kv/save") {
      double up_ms = 0.0;
      double nvme_ms = 0.0;
      bool used_memfd = false;
      if (!save_slot_from_upstream(model, prefix_key, slot_id, false, &up_ms,
                                   &nvme_ms, &used_memfd)) {
        out_status = 502;
        return "{\"error\":\"slot save failed\"}";
      }
      set_slot_resident_key(slot_id, model + "|" + prefix_key);
      out_status = 200;
      std::ostringstream os;
      os << "{\"saved\":true,\"model\":\"" << model << "\",\"prefix_key\":\""
         << prefix_key << "\",\"ipc_mode\":\""
         << (used_memfd ? "memfd" : "file")
         << "\",\"upstream_save_ms\":" << up_ms
         << ",\"nvme_write_ms\":" << nvme_ms
         << ",\"total_ms\":" << (up_ms + nvme_ms) << "}";
      return os.str();
    } else {
      if (!engine_.has_prefix_state(model, prefix_key)) {
        out_status = 404;
        return "{\"cache_hit\":false}";
      }
      double nvme_ms = 0.0;
      double up_ms = 0.0;
      bool used_memfd = false;
      if (!restore_slot_into_upstream(model, prefix_key, slot_id, &nvme_ms,
                                      &up_ms, &used_memfd)) {
        out_status = 502;
        return "{\"error\":\"slot restore failed\"}";
      }
      set_slot_resident_key(slot_id, model + "|" + prefix_key);
      out_status = 200;
      std::ostringstream os;
      os << "{\"cache_hit\":true,\"model\":\"" << model
         << "\",\"prefix_key\":\"" << prefix_key << "\",\"ipc_mode\":\""
         << (used_memfd ? "memfd" : "file")
         << "\",\"nvme_read_ms\":" << nvme_ms
         << ",\"upstream_restore_ms\":" << up_ms
         << ",\"total_ms\":" << (nvme_ms + up_ms) << "}";
      return os.str();
    }
  }

  /* Transparent prefix-caching proxy for /completion, /v1/completions,
   * /v1/chat/completions with zero-disk memfd IPC, multi-slot concurrency,
   * and async NVMe persist. */
  if (method == "POST" &&
      (route_path == "/completion" || route_path == "/v1/completions" ||
       route_path == "/v1/chat/completions")) {
    std::string model = cfg_.default_model;
    std::string prefix_key;
    uint64_t explicit_slot = cfg_.default_slot_id;
    (void)extract_json_string_field(body, "model", model);
    bool has_explicit_slot = extract_json_u64_field(body, "id_slot", explicit_slot);
    bool has_key = derive_prefix_key(route_path, body, prefix_key);
    bool force_restore = header_has_force_restore(head);
    std::string res_key = has_key ? (model + "|" + prefix_key) : std::string{};

    uint64_t slot_id = acquire_slot(has_explicit_slot, explicit_slot, res_key);
    struct SlotReleaseGuard {
      KvHttpServer* srv;
      uint64_t sid;
      ~SlotReleaseGuard() { srv->release_slot(sid); }
    } slot_guard{this, slot_id};

    uint32_t cur_slots = 1U;
    {
      std::lock_guard<std::mutex> lk(slots_mu_);
      cur_slots = num_slots_;
    }
    const bool par_slots = (cur_slots > 1U);
    if (!par_slots) {
      release_ing();
    }

    bool restored_from_nvme = false;
    bool resident_hit = false;
    bool has_post_restore = false;
    struct PostRestoreGuard {
      KvHttpServer* srv;
      bool* flag;
      ~PostRestoreGuard() {
        if (*flag) {
          *flag = false;
          srv->release_post_restore_token();
        }
      }
    } post_restore_guard{this, &has_post_restore};

    if (has_key) {
      std::string cur_res = get_slot_resident_key(slot_id);
      if (!force_restore && !cur_res.empty() && cur_res == res_key) {
        resident_hit = true;
        slot_resident_skips_.fetch_add(1U);
      } else if (engine_.has_prefix_state(model, prefix_key)) {
        if (par_slots) {
          restored_from_nvme = restore_slot_parallel_coalesced(
              model, prefix_key, slot_id, res_key, cur_slots, ingress_token,
              &has_post_restore);
        } else {
          release_ing();
          std::lock_guard<std::mutex> up_lk(upstream_mu_);
          if (restore_slot_into_upstream(model, prefix_key, slot_id, nullptr,
                                         nullptr, nullptr, false)) {
            restored_from_nvme = true;
            set_slot_resident_key(slot_id, res_key);
          }
        }
      } else {
        set_slot_resident_key(slot_id, std::string{});
      }
    } else {
      set_slot_resident_key(slot_id, std::string{});
    }

    std::string fwd_body =
        (cur_slots > 1U && !has_explicit_slot) ? inject_json_id_slot(body, slot_id) : body;

    int up_st = 502;
    std::string up_resp;
    bool posted = false;
    if (cur_slots > 1U) {
      posted = http_post_upstream_isolated(
          path, fwd_body, up_st, up_resp, cur_slots, ingress_token,
          has_post_restore ? &has_post_restore : nullptr);
    } else {
      std::lock_guard<std::mutex> up_lk(upstream_mu_);
      posted = http_post_upstream(path, fwd_body, up_st, up_resp);
    }
    release_ing();
    if (has_post_restore) {
      has_post_restore = false;
      release_post_restore_token();
    }
    if (!posted) {
      out_status = 502;
      return "{\"error\":\"upstream unreachable\"}";
    }

    /* Persist newly warmed long prefix to NVMe kvstore asynchronously on miss. */
    if (has_key && !restored_from_nvme && !resident_hit && up_st == 200) {
      uint64_t prompt_n = 0;
      (void)extract_json_u64_field(up_resp, "prompt_n", prompt_n);
      if (prompt_n == 0) {
        (void)extract_json_u64_field(up_resp, "prompt_tokens", prompt_n);
      }
      if (prompt_n >= cfg_.auto_save_min_prompt_tokens) {
        if (par_slots) {
          if (save_slot_from_upstream(model, prefix_key, slot_id, true, nullptr,
                                      nullptr, nullptr, true)) {
            set_slot_resident_key(slot_id, res_key);
          }
        } else {
          std::lock_guard<std::mutex> up_lk(upstream_mu_);
          if (save_slot_from_upstream(model, prefix_key, slot_id, true, nullptr,
                                      nullptr, nullptr, false)) {
            set_slot_resident_key(slot_id, res_key);
          }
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

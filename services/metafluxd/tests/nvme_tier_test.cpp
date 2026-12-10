#undef NDEBUG
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static std::string make_temp_dir(const char* tag) {
  const char* base = std::getenv("TMPDIR");
  if (base == nullptr || base[0] == '\0') base = "/tmp";
  std::string tmpl = std::string(base) + "/mf_daemon_nvme_" + tag + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* res = mkdtemp(buf.data());
  assert(res != nullptr);
  return std::string(res);
}

static uint16_t pick_free_port() {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  assert(bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  socklen_t len = sizeof(addr);
  assert(getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
  uint16_t port = ntohs(addr.sin_port);
  close(fd);
  return port;
}

static bool http_get(uint16_t port, const std::string& path,
                     std::string& out_body) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return false;
  }
  std::ostringstream req;
  req << "GET " << path << " HTTP/1.1\r\nHost: 127.0.0.1:" << port
      << "\r\nConnection: close\r\n\r\n";
  std::string w = req.str();
  (void)send(fd, w.data(), w.size(), 0);
  std::string raw;
  char buf[4096];
  ssize_t n;
  while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) {
    raw.append(buf, static_cast<size_t>(n));
  }
  close(fd);
  auto sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return false;
  out_body = raw.substr(sep + 4U);
  return raw.find("200 OK") != std::string::npos;
}

int main(int argc, char** argv) {
  assert(argc >= 2);
  const std::string daemon_bin = argv[1];
  const std::string dir = make_temp_dir("run");
  const std::string sock =
      "/tmp/mf_nvme_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  unlink(sock.c_str());
  const std::string store = dir + "/store";
  const std::string cache = dir + "/cache";
  const uint16_t http_port = pick_free_port();

  /* 1. Verify `metafluxd --nvme-check --nvme-dir ... --json` runs live self-check. */
  {
    std::string cmd = daemon_bin + " --nvme-check --nvme-dir " + store +
                      " --nvme-cache-dir " + cache + " --json";
    FILE* fp = popen(cmd.c_str(), "r");
    assert(fp != nullptr);
    std::string out;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != nullptr) out += buf;
    int rc = pclose(fp);
    assert(WIFEXITED(rc) && WEXITSTATUS(rc) == 0);
    assert(out.find("\"optimal_config\"") != std::string::npos);
    assert(out.find("\"chunk_bytes\"") != std::string::npos);
  }

  /* 2. Launch full `metafluxd` with embedded NVMe KV HTTP proxy and verify
   *    live /v1/nvme/status reports cache-hit (from_cache: 1) + kvstore! */
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    std::string port_str = std::to_string(http_port);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir",
          cache.c_str(), "--nvme-http-port", port_str.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

  std::string body;
  bool ready = false;
  for (int i = 0; i < 80; ++i) {
    if (http_get(http_port, "/v1/nvme/status", body)) {
      ready = true;
      break;
    }
    usleep(50000);
  }
  assert(ready);
  assert(body.find("\"from_cache\": 1") != std::string::npos);
  assert(body.find("\"kvstore\"") != std::string::npos);
  assert(body.find("\"pending_persist_jobs\":0") != std::string::npos);

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);

  unlink(sock.c_str());
  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("metaflux.integration.daemon-nvme-tier: ALL PASSED\n");
  return 0;
}

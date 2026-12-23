#undef NDEBUG
#include <arpa/inet.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kWireSize = 64U;
constexpr uint32_t kProtoMagic = 0x3143464dU;
constexpr uint16_t kMsgNegotiateReq = 1U;
constexpr uint16_t kMsgNegotiateResp = 2U;
constexpr uint16_t kMsgControlReq = 3U;
constexpr uint16_t kMsgControlResp = 4U;
constexpr uint16_t kControlHostAddrSpaceReg = 15U;
constexpr uint16_t kControlFlagPayloadFd = 1U << 0U;
constexpr uint16_t kControlFlagRead = 1U << 1U;
constexpr uint16_t kControlFlagWrite = 1U << 2U;
constexpr uint64_t kCapSharedDevice = UINT64_C(1) << 0U;
constexpr uint64_t kCapMemfdRing = UINT64_C(1) << 1U;
constexpr uint64_t kCapFutexDoorbell = UINT64_C(1) << 2U;
constexpr uint64_t kCapLiveCtx = UINT64_C(1) << 6U;
constexpr uint64_t kCapDirectHostCopy = UINT64_C(1) << 9U;
constexpr uint32_t kRingOpcodeAlloc = 2U;
constexpr uint32_t kRingOpcodeFree = 3U;
constexpr uint32_t kRingOpcodeCopy = 6U;
constexpr uint32_t kCopyFlagDirectHostSrc = 2U;
constexpr uint32_t kCopyFlagDirectHostDst = 4U;
constexpr int32_t kStatusSuccess = 0;
constexpr int32_t kStatusInvalidArg = 8;

struct alignas(64) RingMetadata {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t header_size;
  uint32_t descriptor_size;
  uint32_t capacity;
  uint32_t flags;
  uint64_t mapping_size;
  uint64_t daemon_incarnation;
  uint64_t view_serial;
  uint64_t queue_id;
  uint64_t queue_generation;
};

struct alignas(64) RingCursor {
  uint64_t position;
  uint64_t reserved[7];
};

struct alignas(64) RingWaitControl {
  uint32_t consumer_wait_state;
  uint32_t consumer_wake_sequence;
  uint32_t producer_wait_state;
  uint32_t producer_wake_sequence;
  uint64_t consumer_doorbell_count;
  uint64_t producer_doorbell_count;
  uint64_t reserved[4];
};

struct alignas(64) RingHeader {
  RingMetadata metadata;
  RingCursor producer;
  RingCursor consumer;
  RingWaitControl wait;
};

struct alignas(64) RingDescriptor {
  uint64_t sequence;
  uint32_t opcode;
  uint32_t flags;
  uint64_t request_id;
  uint64_t target_id;
  uint64_t arguments[4];
};

static_assert(sizeof(RingHeader) == 256U, "RingHeader must be 256 bytes");
static_assert(sizeof(RingDescriptor) == 64U, "RingDescriptor must be 64 bytes");

void store_le16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

void store_le32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
  p[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

void store_le64(uint8_t* p, uint64_t v) {
  store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFU));
  store_le32(p + 4, static_cast<uint32_t>(v >> 32U));
}

uint16_t load_le16(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               (static_cast<uint16_t>(p[1]) << 8U));
}

uint32_t load_le32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

uint64_t load_le64(const uint8_t* p) {
  return static_cast<uint64_t>(load_le32(p)) | (static_cast<uint64_t>(load_le32(p + 4)) << 32U);
}

bool send_wire(int fd, const uint8_t bytes[kWireSize], int send_fd) {
  union {
    cmsghdr align;
    uint8_t buf[CMSG_SPACE(sizeof(int))];
  } ctrl{};
  iovec iov{};
  iov.iov_base = const_cast<uint8_t*>(bytes);
  iov.iov_len = kWireSize;
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1U;
  if (send_fd >= 0) {
    msg.msg_control = ctrl.buf;
    msg.msg_controllen = CMSG_SPACE(sizeof(int));
    cmsghdr* hdr = CMSG_FIRSTHDR(&msg);
    hdr->cmsg_level = SOL_SOCKET;
    hdr->cmsg_type = SCM_RIGHTS;
    hdr->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(hdr), &send_fd, sizeof(int));
  }
  ssize_t n = -1;
  do {
    n = sendmsg(fd, &msg, MSG_NOSIGNAL);
  } while (n < 0 && errno == EINTR);
  return n == static_cast<ssize_t>(kWireSize);
}

bool recv_wire(int fd, uint8_t bytes[kWireSize], int out_fds[3], uint32_t& out_fd_count) {
  union {
    cmsghdr align;
    uint8_t buf[CMSG_SPACE(sizeof(int) * 3U)];
  } ctrl{};
  iovec iov{};
  iov.iov_base = bytes;
  iov.iov_len = kWireSize;
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1U;
  msg.msg_control = ctrl.buf;
  msg.msg_controllen = sizeof(ctrl.buf);
  out_fd_count = 0U;
  for (int i = 0; i < 3; ++i) out_fds[i] = -1;
  ssize_t n = -1;
  do {
    n = recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
  } while (n < 0 && errno == EINTR);
  if (n != static_cast<ssize_t>(kWireSize)) return false;
  for (cmsghdr* hdr = CMSG_FIRSTHDR(&msg); hdr != nullptr; hdr = CMSG_NXTHDR(&msg, hdr)) {
    if (hdr->cmsg_level == SOL_SOCKET && hdr->cmsg_type == SCM_RIGHTS) {
      const size_t payload = hdr->cmsg_len - CMSG_LEN(0);
      const size_t cnt = payload / sizeof(int);
      assert(out_fd_count + cnt <= 3U);
      std::memcpy(out_fds + out_fd_count, CMSG_DATA(hdr), cnt * sizeof(int));
      out_fd_count += static_cast<uint32_t>(cnt);
    }
  }
  return true;
}

struct WireRing {
  int fd = -1;
  void* map = nullptr;
  size_t map_size = 0U;
  RingHeader* hdr = nullptr;
  RingDescriptor* descs = nullptr;
  uint32_t capacity = 0U;

  void attach(int ring_fd) {
    fd = ring_fd;
    struct stat st{};
    assert(fstat(fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(RingHeader)));
    map_size = static_cast<size_t>(st.st_size);
    map = mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(map != MAP_FAILED);
    hdr = reinterpret_cast<RingHeader*>(map);
    capacity = hdr->metadata.capacity;
    assert(capacity > 0U && (capacity & (capacity - 1U)) == 0U);
    descs = reinterpret_cast<RingDescriptor*>(static_cast<uint8_t*>(map) +
                                              hdr->metadata.header_size);
  }

  void close_ring() {
    if (map != nullptr && map_size > 0U) {
      (void)munmap(map, map_size);
    }
    if (fd >= 0) {
      close(fd);
    }
    fd = -1;
    map = nullptr;
    map_size = 0U;
    hdr = nullptr;
    descs = nullptr;
    capacity = 0U;
  }

  void submit(const RingDescriptor& d) {
    const uint64_t mask = static_cast<uint64_t>(capacity - 1U);
    const uint64_t pos = __atomic_load_n(&hdr->producer.position, __ATOMIC_RELAXED);
    RingDescriptor* slot = &descs[pos & mask];
    while (__atomic_load_n(&slot->sequence, __ATOMIC_ACQUIRE) != pos) {
      usleep(100);
    }
    __atomic_store_n(&hdr->producer.position, pos + 1U, __ATOMIC_RELAXED);
    slot->opcode = d.opcode;
    slot->flags = d.flags;
    slot->request_id = d.request_id;
    slot->target_id = d.target_id;
    for (int i = 0; i < 4; ++i) slot->arguments[i] = d.arguments[i];
    __atomic_store_n(&slot->sequence, pos + 1U, __ATOMIC_RELEASE);
    if (__atomic_load_n(&hdr->wait.consumer_wait_state, __ATOMIC_SEQ_CST) != 0U) {
      __atomic_fetch_add(&hdr->wait.consumer_wake_sequence, 1U, __ATOMIC_RELEASE);
      (void)syscall(SYS_futex, &hdr->wait.consumer_wake_sequence, FUTEX_WAKE,
                    std::numeric_limits<int32_t>::max(), nullptr, nullptr, 0);
    }
  }

  RingDescriptor consume() {
    const uint64_t mask = static_cast<uint64_t>(capacity - 1U);
    const uint64_t pos = __atomic_load_n(&hdr->consumer.position, __ATOMIC_RELAXED);
    RingDescriptor* slot = &descs[pos & mask];
    int waited = 0;
    while (__atomic_load_n(&slot->sequence, __ATOMIC_ACQUIRE) != pos + 1U) {
      assert(++waited < 150000); /* 15 s safety bound */
      usleep(100);
    }
    RingDescriptor out{};
    out.sequence = pos;
    out.opcode = slot->opcode;
    out.flags = slot->flags;
    out.request_id = slot->request_id;
    out.target_id = slot->target_id;
    for (int i = 0; i < 4; ++i) out.arguments[i] = slot->arguments[i];
    __atomic_store_n(&hdr->consumer.position, pos + 1U, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->sequence, pos + static_cast<uint64_t>(capacity), __ATOMIC_RELEASE);
    if (__atomic_load_n(&hdr->wait.producer_wait_state, __ATOMIC_SEQ_CST) != 0U) {
      __atomic_fetch_add(&hdr->wait.producer_wake_sequence, 1U, __ATOMIC_RELEASE);
      (void)syscall(SYS_futex, &hdr->wait.producer_wake_sequence, FUTEX_WAKE,
                    std::numeric_limits<int32_t>::max(), nullptr, nullptr, 0);
    }
    return out;
  }
};

struct WireClient {
  int sock_fd = -1;
  int reg_fd = -1;
  WireRing sub;
  WireRing comp;
  uint64_t incarnation = 0U;
  uint64_t view_serial = 0U;
  uint64_t next_req_id = 1U;

  void connect_and_register(const std::string& sock_path) {
    sock_fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    assert(sock_fd >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    assert(sock_path.size() < sizeof(addr.sun_path));
    std::memcpy(addr.sun_path, sock_path.data(), sock_path.size() + 1U);
    bool connected = false;
    for (int i = 0; i < 100; ++i) {
      if (connect(sock_fd, reinterpret_cast<const sockaddr*>(&addr),
                  static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + sock_path.size() + 1U)) ==
          0) {
        connected = true;
        break;
      }
      usleep(20000);
    }
    assert(connected);

    uint8_t req[kWireSize]{};
    store_le32(req + 0, kProtoMagic);
    store_le16(req + 4, kMsgNegotiateReq);
    store_le16(req + 6, static_cast<uint16_t>(kWireSize));
    store_le32(req + 8, kWireSize);
    store_le16(req + 12, 1U);
    store_le16(req + 14, 1U);
    const uint64_t caps =
        kCapSharedDevice | kCapMemfdRing | kCapFutexDoorbell | kCapLiveCtx | kCapDirectHostCopy;
    store_le64(req + 16, caps);
    store_le64(req + 24, 0U);
    assert(send_wire(sock_fd, req, -1));

    uint8_t resp[kWireSize]{};
    int fds[3]{-1, -1, -1};
    uint32_t fd_count = 0U;
    assert(recv_wire(sock_fd, resp, fds, fd_count));
    assert(load_le16(resp + 4) == kMsgNegotiateResp);
    assert(load_le32(resp + 12) == 0U);
    assert((load_le64(resp + 24) & kCapDirectHostCopy) != 0U);
    assert(fd_count == 3U);
    incarnation = load_le64(resp + 40);
    view_serial = load_le64(resp + 48);
    reg_fd = fds[0];
    sub.attach(fds[1]);
    comp.attach(fds[2]);

    int mem_fd = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
    assert(mem_fd >= 0);
    uint8_t creq[kWireSize]{};
    store_le32(creq + 0, kProtoMagic);
    store_le16(creq + 4, kMsgControlReq);
    store_le16(creq + 6, static_cast<uint16_t>(kWireSize));
    store_le32(creq + 8, kWireSize);
    store_le16(creq + 12, kControlHostAddrSpaceReg);
    store_le16(creq + 14, kControlFlagPayloadFd | kControlFlagRead | kControlFlagWrite);
    store_le64(creq + 24, next_req_id++);
    store_le64(creq + 32, incarnation);
    store_le64(creq + 40, view_serial);
    store_le64(creq + 48, 1U);
    store_le64(creq + 56, 0U);
    assert(send_wire(sock_fd, creq, mem_fd));
    close(mem_fd);

    uint8_t cresp[kWireSize]{};
    int rfds[3]{-1, -1, -1};
    uint32_t rfd_count = 0U;
    assert(recv_wire(sock_fd, cresp, rfds, rfd_count));
    assert(load_le16(cresp + 4) == kMsgControlResp);
    assert(load_le32(cresp + 12) == 0U);
  }

  std::pair<uint64_t, uint64_t> alloc_device(uint64_t bytes) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeAlloc;
    d.request_id = next_req_id++;
    d.target_id = 1U;
    d.arguments[0] = bytes;
    d.arguments[1] = 4096U;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
    return {c.target_id, c.arguments[1]};
  }

  void free_device(uint64_t id, uint64_t gen) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeFree;
    d.request_id = next_req_id++;
    d.target_id = id;
    d.arguments[0] = gen;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
  }

  int32_t direct_copy(uint64_t id, uint64_t gen, uint64_t host_va, uint64_t dev_off, uint64_t bytes,
                      bool htod) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeCopy;
    d.flags = htod ? kCopyFlagDirectHostSrc : kCopyFlagDirectHostDst;
    d.request_id = next_req_id++;
    d.target_id = id;
    d.arguments[0] = gen;
    d.arguments[1] = host_va;
    d.arguments[2] = dev_off;
    d.arguments[3] = bytes;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    return static_cast<int32_t>(c.arguments[0]);
  }

  void close_all() {
    if (sock_fd >= 0) {
      close(sock_fd);
      sock_fd = -1;
    }
    comp.close_ring();
    sub.close_ring();
    if (reg_fd >= 0) {
      close(reg_fd);
      reg_fd = -1;
    }
  }
};

void fill_tensor_pattern(uint8_t* p, size_t len, uint8_t seed) {
  for (size_t i = 0U; i < len; ++i) {
    p[i] = static_cast<uint8_t>((seed + (i * 131U) + (i >> 12U)) & 0xFFU);
  }
}

void verify_tensor_pattern(const uint8_t* p, size_t len, uint8_t seed, const char* tag) {
  for (size_t i = 0U; i < len; ++i) {
    const uint8_t expect = static_cast<uint8_t>((seed + (i * 131U) + (i >> 12U)) & 0xFFU);
    if (p[i] != expect) {
      std::fprintf(stderr, "MISMATCH tag=%s offset=%zu got=0x%02x expect=0x%02x seed=0x%02x\n",
                   tag, i, static_cast<unsigned>(p[i]), static_cast<unsigned>(expect),
                   static_cast<unsigned>(seed));
      assert(p[i] == expect);
    }
  }
}

}  // namespace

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

static void test_peer_copy_fast_and_proactive_writeback(const std::string& daemon_bin,
                                                        const std::string& dir,
                                                        const std::string& cache) {
  const std::string store = dir + "/tier_store";
  const std::string sock =
      "/tmp/mf_nvme_tier_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_tier.log";
  unlink(sock.c_str());

  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
    int lfd = open(log_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (lfd >= 0) {
      dup2(lfd, STDERR_FILENO);
      close(lfd);
    }
    setenv("METAFLUX_NVME_TIER_L1_MIB", "8", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

  constexpr size_t kFourMiB = 4U * 1024U * 1024U;
  void* aligned_src_raw = nullptr;
  void* aligned_dst_raw = nullptr;
  assert(posix_memalign(&aligned_src_raw, 4096U, kFourMiB) == 0 && aligned_src_raw != nullptr);
  assert(posix_memalign(&aligned_dst_raw, 4096U, kFourMiB) == 0 && aligned_dst_raw != nullptr);
  auto* aligned_src = static_cast<uint8_t*>(aligned_src_raw);
  auto* aligned_dst = static_cast<uint8_t*>(aligned_dst_raw);
  std::vector<uint8_t> unaligned_src_buf(kFourMiB + 64U, 0U);
  std::vector<uint8_t> unaligned_dst_buf(kFourMiB + 64U, 0U);
  uint8_t* unaligned_src = unaligned_src_buf.data() + 13U;
  uint8_t* unaligned_dst = unaligned_dst_buf.data() + 19U;

  /* Session 1 (before PR_SET_PTRACER): exercises 4 MiB copy_peer_memory_fast Tier 2
   * 4-stripe parallel pread/pwrite under default Yama ptrace_scope (or Tier 1 if unrestricted),
   * including unaligned boundary splits and EFAULT error propagation! */
  {
    WireClient client;
    client.connect_and_register(sock);
    auto [id, gen] = client.alloc_device(kFourMiB);

    fill_tensor_pattern(aligned_src, kFourMiB, 0x21U);
    assert(client.direct_copy(id, gen, reinterpret_cast<uintptr_t>(aligned_src), 0U, kFourMiB,
                              true) == kStatusSuccess);
    std::memset(aligned_dst, 0, kFourMiB);
    assert(client.direct_copy(id, gen, reinterpret_cast<uintptr_t>(aligned_dst), 0U, kFourMiB,
                              false) == kStatusSuccess);
    verify_tensor_pattern(aligned_dst, kFourMiB, 0x21U, "s1_aligned");

    fill_tensor_pattern(unaligned_src, kFourMiB, 0x47U);
    assert(client.direct_copy(id, gen, reinterpret_cast<uintptr_t>(unaligned_src), 0U, kFourMiB,
                              true) == kStatusSuccess);
    std::memset(unaligned_dst, 0, kFourMiB);
    assert(client.direct_copy(id, gen, reinterpret_cast<uintptr_t>(unaligned_dst), 0U, kFourMiB,
                              false) == kStatusSuccess);
    verify_tensor_pattern(unaligned_dst, kFourMiB, 0x47U, "s1_unaligned");

    /* Unmapped peer VA must propagate MF_SHARED_INVALID_ARGUMENT without crashing daemon. */
    assert(client.direct_copy(id, gen, UINT64_C(0x1000), 0U, kFourMiB, true) == kStatusInvalidArg);
    client.free_device(id, gen);
    client.close_all();
  }

  /* Session 2 (with PR_SET_PTRACER -> exercises Tier 1 process_vm_readv/writev AND
   * bulk cold HtoD proactive writeback + promote_borrowed_to_evict + kQueued cancel). */
#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif
  {
    WireClient client;
    client.connect_and_register(sock);

    constexpr size_t kTensorCount = 10U; /* 40 MiB > L1(8 MiB) + L2(16 MiB) */
    std::vector<std::pair<uint64_t, uint64_t>> tensors;
    tensors.reserve(kTensorCount);
    for (size_t i = 0U; i < kTensorCount; ++i) {
      auto ref = client.alloc_device(kFourMiB);
      tensors.push_back(ref);
      const uint8_t seed = static_cast<uint8_t>(0x30U + i * 7U);
      fill_tensor_pattern(aligned_src, kFourMiB, seed);
      assert(client.direct_copy(ref.first, ref.second, reinterpret_cast<uintptr_t>(aligned_src), 0U,
                                kFourMiB, true) == kStatusSuccess);
    }

    /* Immediately overwrite tensor #8 (exercising wait_borrowed_complete / kQueued cancel)
     * and free tensor #9 (exercising release_object wait_borrowed_complete / kQueued cancel). */
    const uint8_t overwritten_seed = 0xE5U;
    fill_tensor_pattern(aligned_src, kFourMiB, overwritten_seed);
    assert(client.direct_copy(tensors[8].first, tensors[8].second,
                              reinterpret_cast<uintptr_t>(aligned_src), 0U, kFourMiB,
                              true) == kStatusSuccess);
    client.free_device(tensors[9].first, tensors[9].second);

    /* Read back all 9 surviving 4 MiB tensors (forcing L3 restores + L2 evictions +
     * promote_borrowed_to_evict) and verify 100% bit-exact integrity! */
    for (size_t i = 0U; i < 9U; ++i) {
      const uint8_t expect_seed =
          (i == 8U) ? overwritten_seed : static_cast<uint8_t>(0x30U + i * 7U);
      std::memset(aligned_dst, 0, kFourMiB);
      assert(client.direct_copy(tensors[i].first, tensors[i].second,
                                reinterpret_cast<uintptr_t>(aligned_dst), 0U, kFourMiB,
                                false) == kStatusSuccess);
      verify_tensor_pattern(aligned_dst, kFourMiB, expect_seed,
                            ("s2_tensor_" + std::to_string(i)).c_str());
    }

    /* Verify invalid address under Tier 1 process_vm_readv also returns MF_SHARED_INVALID_ARGUMENT. */
    assert(client.direct_copy(tensors[0].first, tensors[0].second, UINT64_C(0x1000), 0U, kFourMiB,
                              true) == kStatusInvalidArg);

    for (size_t i = 0U; i < 9U; ++i) {
      client.free_device(tensors[i].first, tensors[i].second);
    }
    client.close_all();
  }

  free(aligned_dst_raw);
  free(aligned_src_raw);

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  /* Verify daemon logged live NVMe tiering activity (L3 spills, async spills, L3 loads). */
  std::ifstream log_in(log_path);
  std::stringstream ss;
  ss << log_in.rdbuf();
  const std::string log_text = ss.str();
  auto sum_metric = [&](const std::string& key) -> uint64_t {
    uint64_t total = 0U;
    size_t pos = 0U;
    while ((pos = log_text.find(key, pos)) != std::string::npos) {
      pos += key.size();
      total += std::strtoull(log_text.c_str() + pos, nullptr, 10);
    }
    return total;
  };
  assert(log_text.find("cuda-nvme-tier") != std::string::npos);
  assert(sum_metric("l3_spills=") > 0U);
  assert(sum_metric("async_spills=") > 0U);
  assert(sum_metric("l3_loads=") > 0U);
}

static void test_write_failure_zero_data_loss(const std::string& daemon_bin,
                                              const std::string& dir,
                                              const std::string& cache) {
  const std::string store = dir + "/fail_store";
  const std::string sock =
      "/tmp/mf_nvme_fail_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  unlink(sock.c_str());

  /* METAFLUX_NVME_QUOTA_GB=0 clamps kvstore disk_quota_bytes to 1 MiB, so every 4 MiB
   * proactive writeback / promote_borrowed_to_evict / async spill deterministically fails
   * with MF_KV_ERR_QUOTA! Daemon MUST retain intact RAM slabs with ZERO DATA LOSS! */
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
    setenv("METAFLUX_NVME_QUOTA_GB", "0", 1);
    setenv("METAFLUX_NVME_TIER_QUOTA_MIB", "64", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "4", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "8", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

  constexpr size_t kFourMiB = 4U * 1024U * 1024U;
  void* src_raw = nullptr;
  void* dst_raw = nullptr;
  assert(posix_memalign(&src_raw, 4096U, kFourMiB) == 0 && src_raw != nullptr);
  assert(posix_memalign(&dst_raw, 4096U, kFourMiB) == 0 && dst_raw != nullptr);
  auto* src = static_cast<uint8_t*>(src_raw);
  auto* dst = static_cast<uint8_t*>(dst_raw);

  {
    WireClient client;
    client.connect_and_register(sock);

    constexpr size_t kCount = 5U; /* 20 MiB > L1(4 MiB) + L2(8 MiB), all spills fail! */
    std::vector<std::pair<uint64_t, uint64_t>> tensors;
    tensors.reserve(kCount);
    for (size_t i = 0U; i < kCount; ++i) {
      auto ref = client.alloc_device(kFourMiB);
      tensors.push_back(ref);
      const uint8_t seed = static_cast<uint8_t>(0xA0U + i * 11U);
      fill_tensor_pattern(src, kFourMiB, seed);
      assert(client.direct_copy(ref.first, ref.second, reinterpret_cast<uintptr_t>(src), 0U,
                                kFourMiB, true) == kStatusSuccess);
    }
    /* Wait briefly for background failing proactive writebacks to finish and be reaped,
     * then verify every single tensor is STILL 100% intact and bit-exact! */
    usleep(50000);
    for (size_t i = 0U; i < kCount; ++i) {
      const uint8_t seed = static_cast<uint8_t>(0xA0U + i * 11U);
      std::memset(dst, 0, kFourMiB);
      assert(client.direct_copy(tensors[i].first, tensors[i].second,
                                reinterpret_cast<uintptr_t>(dst), 0U, kFourMiB,
                                false) == kStatusSuccess);
      verify_tensor_pattern(dst, kFourMiB, seed, ("fail_tensor_" + std::to_string(i)).c_str());
    }
    for (size_t i = 0U; i < kCount; ++i) {
      client.free_device(tensors[i].first, tensors[i].second);
    }
    client.close_all();
  }

  free(dst_raw);
  free(src_raw);

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());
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

  /* 3. Verify 4 MiB copy_peer_memory_fast (Tier 1 & Tier 2 + unaligned + EFAULT)
   *    and proactive writeback / promote_borrowed_to_evict / kQueued cancel. */
  test_peer_copy_fast_and_proactive_writeback(daemon_bin, dir, cache);

  /* 4. Verify deterministic NVMe write-failure safety (zero data loss!). */
  test_write_failure_zero_data_loss(daemon_bin, dir, cache);

  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("metaflux.integration.daemon-nvme-tier: ALL PASSED\n");
  return 0;
}

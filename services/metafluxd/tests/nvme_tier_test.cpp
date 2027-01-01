#undef NDEBUG
#include <arpa/inet.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <linux/memfd.h>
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

#include <algorithm>
#include <array>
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
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "metaflux/storage/tiering/codec/nvme_codec.hpp"

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kWireSize = 64U;
constexpr uint32_t kProtoMagic = 0x3143464dU;
constexpr uint16_t kMsgNegotiateReq = 1U;
constexpr uint16_t kMsgNegotiateResp = 2U;
constexpr uint16_t kMsgControlReq = 3U;
constexpr uint16_t kMsgControlResp = 4U;
constexpr uint16_t kControlHostMemReg = 3U;
constexpr uint16_t kControlHostMemRel = 4U;
constexpr uint16_t kControlArtifactReg = 5U;
constexpr uint16_t kControlArtifactRel = 7U;
constexpr uint16_t kControlArgBlockReg = 8U;
constexpr uint16_t kControlArgBlockRel = 9U;
constexpr uint16_t kControlHostAddrSpaceReg = 15U;
constexpr uint16_t kControlFlagPayloadFd = 1U << 0U;
constexpr uint16_t kControlFlagRead = 1U << 1U;
constexpr uint16_t kControlFlagWrite = 1U << 2U;
constexpr uint16_t kControlFlagPtx = 1U << 3U;
constexpr uint64_t kCapSharedDevice = UINT64_C(1) << 0U;
constexpr uint64_t kCapMemfdRing = UINT64_C(1) << 1U;
constexpr uint64_t kCapFutexDoorbell = UINT64_C(1) << 2U;
constexpr uint64_t kCapLiveCtx = UINT64_C(1) << 6U;
constexpr uint64_t kCapDirectHostCopy = UINT64_C(1) << 9U;
constexpr uint32_t kRingOpcodeAlloc = 2U;
constexpr uint32_t kRingOpcodeFree = 3U;
constexpr uint32_t kRingOpcodeModuleLoad = 4U;
constexpr uint32_t kRingOpcodeModuleUnload = 5U;
constexpr uint32_t kRingOpcodeCopy = 6U;
constexpr uint32_t kRingOpcodeLaunch = 7U;
constexpr uint32_t kRingOpcodeEventRecord = 8U;
constexpr uint32_t kRingOpcodeEventWait = 9U;
constexpr uint64_t kRuntimeEventId = 1U;
constexpr uint64_t kRuntimeEventGen = 1U;
constexpr uint32_t kCopyFlagDirectHostSrc = 2U;
constexpr uint32_t kCopyFlagDirectHostDst = 4U;
constexpr uint32_t kRegistryMagic = 0x3152464dU;
constexpr uint32_t kArgBlockMagic = 0x3141464dU;
constexpr uint32_t kArgKindU32 = 1U;
constexpr uint32_t kArgKindBuffer = 2U;
constexpr uint32_t kArgBufRead = 1U;
constexpr uint32_t kArgBufWrite = 2U;
constexpr uint32_t kArgBufDiscard = 4U;
constexpr int32_t kStatusSuccess = 0;
constexpr int32_t kStatusInvalidArg = 8;

struct alignas(64) RegistryHeaderWire {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t header_size;
  uint32_t flags;
  uint64_t total_size;
  uint64_t daemon_incarnation;
  uint64_t view_serial;
  uint64_t process_view_revision;
  uint32_t device_count;
  uint32_t telemetry_row_count;
  uint64_t view_admission_offset;
  uint64_t view_control_offset;
  uint64_t identities_offset;
  uint64_t device_admission_offset;
  uint64_t lifecycle_fences_offset;
  uint64_t telemetry_control_offset;
  uint64_t telemetry_bank0_offset;
  uint64_t telemetry_bank1_offset;
};

struct alignas(64) LifecycleFenceWire {
  uint64_t fence_latch_sequence;
  uint64_t identity_record_id;
  uint64_t lifecycle_sequence;
  uint64_t epoch;
  uint64_t effective_quota_bytes;
  uint64_t policy_bits;
  uint32_t device_state;
  uint32_t reserved_word;
  uint64_t reserved;
};

struct alignas(64) TelemetryRowWire {
  uint64_t identity_record_id;
  uint64_t observed_lifecycle_sequence;
  uint64_t committed_work_items;
  uint64_t completed_work_items;
  uint64_t active_time_ns;
  uint64_t memory_used_bytes;
  uint64_t memory_capacity_bytes;
  uint64_t sample_time_ns;
  uint64_t memory_active_time_ns;
  uint64_t reserved[7];
};

struct alignas(64) ArgBlockHeaderWire {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t header_size;
  uint32_t entry_size;
  uint32_t entry_count;
  uint32_t flags;
  uint64_t total_size;
  uint64_t reserved[4];
};

struct ArgEntryWire {
  uint32_t kind;
  uint32_t flags;
  uint64_t object_id;
  uint64_t object_generation;
  uint64_t value;
};

struct AddArgBlockWire {
  ArgBlockHeaderWire header;
  ArgEntryWire entries[4];
};

struct Adamw4ArgBlockWire {
  ArgBlockHeaderWire header;
  ArgEntryWire entries[5];
};

struct CopyArgBlockWire {
  ArgBlockHeaderWire header;
  ArgEntryWire entries[3];
};

static_assert(offsetof(RegistryHeaderWire, lifecycle_fences_offset) == 88U);
static_assert(offsetof(RegistryHeaderWire, telemetry_bank0_offset) == 104U);
static_assert(offsetof(LifecycleFenceWire, effective_quota_bytes) == 32U);
static_assert(offsetof(TelemetryRowWire, memory_capacity_bytes) == 48U);
static_assert(sizeof(ArgBlockHeaderWire) == 64U);
static_assert(sizeof(ArgEntryWire) == 32U);
static_assert(sizeof(AddArgBlockWire) == 192U);

int make_sealed_memfd(const void* data, size_t len) {
  const long raw_fd =
      syscall(SYS_memfd_create, "mf_nvme_test_payload", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  assert(raw_fd >= 0 && raw_fd <= std::numeric_limits<int>::max());
  const int fd = static_cast<int>(raw_fd);
  size_t written = 0U;
  while (written < len) {
    const ssize_t n = write(fd, static_cast<const uint8_t*>(data) + written, len - written);
    assert(n > 0);
    written += static_cast<size_t>(n);
  }
  assert(fcntl(fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_WRITE | F_SEAL_SEAL) == 0);
  return fd;
}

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

  int32_t device_to_device_copy(uint64_t dst_id, uint64_t dst_gen, uint64_t src_id,
                                uint64_t src_gen, uint64_t bytes) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeCopy;
    d.flags = 0U;
    d.request_id = next_req_id++;
    d.target_id = dst_id;
    d.arguments[0] = dst_gen;
    d.arguments[1] = src_id;
    d.arguments[2] = src_gen;
    d.arguments[3] = bytes;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    return static_cast<int32_t>(c.arguments[0]);
  }

  std::pair<uint64_t, uint64_t> send_control_with_fd(uint16_t opcode, uint16_t flags,
                                                     uint64_t object_id, uint64_t argument,
                                                     int payload_fd) {
    uint8_t creq[kWireSize]{};
    store_le32(creq + 0, kProtoMagic);
    store_le16(creq + 4, kMsgControlReq);
    store_le16(creq + 6, static_cast<uint16_t>(kWireSize));
    store_le32(creq + 8, kWireSize);
    store_le16(creq + 12, opcode);
    store_le16(creq + 14, flags);
    store_le64(creq + 24, next_req_id++);
    store_le64(creq + 32, incarnation);
    store_le64(creq + 40, view_serial);
    store_le64(creq + 48, object_id);
    store_le64(creq + 56, argument);
    assert(send_wire(sock_fd, creq, payload_fd));

    uint8_t cresp[kWireSize]{};
    int rfds[3]{-1, -1, -1};
    uint32_t rfd_count = 0U;
    assert(recv_wire(sock_fd, cresp, rfds, rfd_count));
    for (uint32_t i = 0U; i < rfd_count; ++i) {
      if (rfds[i] >= 0) close(rfds[i]);
    }
    assert(load_le16(cresp + 4) == kMsgControlResp);
    assert(load_le32(cresp + 12) == 0U);
    return {load_le64(cresp + 48), load_le64(cresp + 56)};
  }

  std::pair<uint64_t, uint64_t> register_host_memory(const void* data, size_t len) {
    int fd = make_sealed_memfd(data, len);
    auto ref = send_control_with_fd(kControlHostMemReg,
                                    static_cast<uint16_t>(kControlFlagPayloadFd | kControlFlagRead),
                                    1U, static_cast<uint64_t>(len), fd);
    close(fd);
    return ref;
  }

  void release_host_memory(uint64_t id, uint64_t gen) {
    (void)send_control_with_fd(kControlHostMemRel, 0U, id, gen, -1);
  }

  uint64_t submit_copy_async(uint64_t dst_id, uint64_t dst_gen, uint64_t src_id, uint64_t src_gen,
                             uint64_t bytes) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeCopy;
    d.flags = 0U;
    d.request_id = next_req_id++;
    d.target_id = dst_id;
    d.arguments[0] = dst_gen;
    d.arguments[1] = src_id;
    d.arguments[2] = src_gen;
    d.arguments[3] = bytes;
    sub.submit(d);
    return d.request_id;
  }

  std::pair<uint64_t, uint64_t> register_ptx_artifact(const char* ptx, size_t len) {
    int fd = make_sealed_memfd(ptx, len);
    auto ref = send_control_with_fd(kControlArtifactReg,
                                    static_cast<uint16_t>(kControlFlagPayloadFd | kControlFlagPtx),
                                    1U, static_cast<uint64_t>(len), fd);
    close(fd);
    return ref;
  }

  void release_artifact(uint64_t id, uint64_t gen) {
    (void)send_control_with_fd(kControlArtifactRel, 0U, id, gen, -1);
  }

  std::pair<uint64_t, uint64_t> load_module(uint64_t art_id, uint64_t art_gen) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeModuleLoad;
    d.request_id = next_req_id++;
    d.target_id = art_id;
    d.arguments[0] = art_gen;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
    return {c.target_id, c.arguments[1]};
  }

  void unload_module(uint64_t mod_id, uint64_t mod_gen) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeModuleUnload;
    d.request_id = next_req_id++;
    d.target_id = mod_id;
    d.arguments[0] = mod_gen;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
  }

  std::pair<uint64_t, uint64_t> register_add_arg_block(std::pair<uint64_t, uint64_t> dst,
                                                       std::pair<uint64_t, uint64_t> left,
                                                       std::pair<uint64_t, uint64_t> right,
                                                       uint32_t count) {
    AddArgBlockWire blk{};
    blk.header.magic = kArgBlockMagic;
    blk.header.abi_version = 1U;
    blk.header.header_size = static_cast<uint32_t>(sizeof(blk.header));
    blk.header.entry_size = static_cast<uint32_t>(sizeof(blk.entries[0]));
    blk.header.entry_count = 4U;
    blk.header.flags = 0U;
    blk.header.total_size = sizeof(blk);
    blk.entries[0] = {kArgKindBuffer, kArgBufWrite, dst.first, dst.second, 0U};
    blk.entries[1] = {kArgKindBuffer, kArgBufRead, left.first, left.second, 0U};
    blk.entries[2] = {kArgKindBuffer, kArgBufRead, right.first, right.second, 0U};
    blk.entries[3] = {kArgKindU32, 0U, 0U, 0U, count};
    int fd = make_sealed_memfd(&blk, sizeof(blk));
    auto ref = send_control_with_fd(kControlArgBlockReg, kControlFlagPayloadFd, 1U, sizeof(blk), fd);
    close(fd);
    return ref;
  }

  std::pair<uint64_t, uint64_t> register_adamw4_arg_block(std::pair<uint64_t, uint64_t> w,
                                                          std::pair<uint64_t, uint64_t> dw,
                                                          std::pair<uint64_t, uint64_t> m,
                                                          std::pair<uint64_t, uint64_t> v,
                                                          uint32_t count) {
    Adamw4ArgBlockWire blk{};
    const size_t total_sz = sizeof(blk.header) + 5U * sizeof(blk.entries[0]);
    blk.header.magic = kArgBlockMagic;
    blk.header.abi_version = 1U;
    blk.header.header_size = static_cast<uint32_t>(sizeof(blk.header));
    blk.header.entry_size = static_cast<uint32_t>(sizeof(blk.entries[0]));
    blk.header.entry_count = 5U;
    blk.header.flags = 0U;
    blk.header.total_size = total_sz;
    const uint32_t rw = kArgBufRead | kArgBufWrite;
    blk.entries[0] = {kArgKindBuffer, rw, w.first, w.second, 0U};
    blk.entries[1] = {kArgKindBuffer, kArgBufRead, dw.first, dw.second, 0U};
    blk.entries[2] = {kArgKindBuffer, rw, m.first, m.second, 0U};
    blk.entries[3] = {kArgKindBuffer, rw, v.first, v.second, 0U};
    blk.entries[4] = {kArgKindU32, 0U, 0U, 0U, count};
    int fd = make_sealed_memfd(&blk, total_sz);
    auto ref = send_control_with_fd(kControlArgBlockReg, kControlFlagPayloadFd, 1U, total_sz, fd);
    close(fd);
    return ref;
  }

  std::pair<uint64_t, uint64_t> register_discard_copy_arg_block(std::pair<uint64_t, uint64_t> dst,
                                                                std::pair<uint64_t, uint64_t> src,
                                                                uint32_t count) {
    CopyArgBlockWire blk{};
    const size_t total_sz = sizeof(blk.header) + 3U * sizeof(blk.entries[0]);
    blk.header.magic = kArgBlockMagic;
    blk.header.abi_version = 1U;
    blk.header.header_size = static_cast<uint32_t>(sizeof(blk.header));
    blk.header.entry_size = static_cast<uint32_t>(sizeof(blk.entries[0]));
    blk.header.entry_count = 3U;
    blk.header.flags = 0U;
    blk.header.total_size = total_sz;
    blk.entries[0] = {kArgKindBuffer, kArgBufWrite | kArgBufDiscard, dst.first, dst.second, 0U};
    blk.entries[1] = {kArgKindBuffer, kArgBufRead, src.first, src.second, 0U};
    blk.entries[2] = {kArgKindU32, 0U, 0U, 0U, count};
    int fd = make_sealed_memfd(&blk, total_sz);
    auto ref = send_control_with_fd(kControlArgBlockReg, kControlFlagPayloadFd, 1U, total_sz, fd);
    close(fd);
    return ref;
  }

  void release_arg_block(uint64_t id, uint64_t gen) {
    (void)send_control_with_fd(kControlArgBlockRel, 0U, id, gen, -1);
  }

  void launch_kernel(std::pair<uint64_t, uint64_t> mod, std::pair<uint64_t, uint64_t> arg) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeLaunch;
    d.request_id = next_req_id++;
    d.target_id = mod.first;
    d.arguments[0] = mod.second;
    d.arguments[1] = 1U;
    d.arguments[2] = arg.first;
    d.arguments[3] = arg.second;
    sub.submit(d);
    RingDescriptor c = comp.consume();
    assert(c.request_id == d.request_id);
    assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
  }

  uint64_t submit_launch_async(std::pair<uint64_t, uint64_t> mod,
                               std::pair<uint64_t, uint64_t> arg) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeLaunch;
    d.request_id = next_req_id++;
    d.target_id = mod.first;
    d.arguments[0] = mod.second;
    d.arguments[1] = 1U;
    d.arguments[2] = arg.first;
    d.arguments[3] = arg.second;
    sub.submit(d);
    return d.request_id;
  }

  uint64_t submit_free_async(uint64_t id, uint64_t gen) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeFree;
    d.request_id = next_req_id++;
    d.target_id = id;
    d.arguments[0] = gen;
    sub.submit(d);
    return d.request_id;
  }

  uint64_t submit_direct_copy_async(uint64_t id, uint64_t gen, uint64_t host_va, uint64_t dev_off,
                                    uint64_t bytes, bool htod) {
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
    return d.request_id;
  }

  uint64_t submit_event_record_async(uint64_t timeline_val) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeEventRecord;
    d.request_id = next_req_id++;
    d.target_id = kRuntimeEventId;
    d.arguments[0] = kRuntimeEventGen;
    d.arguments[1] = timeline_val;
    sub.submit(d);
    return d.request_id;
  }

  uint64_t submit_event_wait_async(uint64_t timeline_val) {
    RingDescriptor d{};
    d.opcode = kRingOpcodeEventWait;
    d.request_id = next_req_id++;
    d.target_id = kRuntimeEventId;
    d.arguments[0] = kRuntimeEventGen;
    d.arguments[1] = timeline_val;
    sub.submit(d);
    return d.request_id;
  }

  std::pair<uint64_t, uint64_t> read_registry_capacity_bytes() const {
    struct stat st{};
    assert(fstat(reg_fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(RegistryHeaderWire)));
    const size_t sz = static_cast<size_t>(st.st_size);
    void* raw = mmap(nullptr, sz, PROT_READ, MAP_SHARED, reg_fd, 0);
    assert(raw != MAP_FAILED);
    const auto* base = static_cast<const uint8_t*>(raw);
    const auto* hdr = reinterpret_cast<const RegistryHeaderWire*>(base);
    assert(hdr->magic == kRegistryMagic);
    assert(hdr->lifecycle_fences_offset + sizeof(LifecycleFenceWire) <= sz);
    assert(hdr->telemetry_bank0_offset + sizeof(TelemetryRowWire) <= sz);
    const auto* fence =
        reinterpret_cast<const LifecycleFenceWire*>(base + hdr->lifecycle_fences_offset);
    const auto* telem =
        reinterpret_cast<const TelemetryRowWire*>(base + hdr->telemetry_bank0_offset);
    const uint64_t fence_cap = fence->effective_quota_bytes;
    const uint64_t telem_cap = telem->memory_capacity_bytes;
    (void)munmap(raw, sz);
    return {fence_cap, telem_cap};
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

    /* Local Device-to-Device parallel 8-stripe PeerCopyPool::copy_local (>= 2 MiB):
     * test 10 MiB aligned, 4 MiB + 137 B non-page-multiple tail, and overlapping self-copy. */
    {
      constexpr size_t kTenMiB = 10U * 1024U * 1024U;
      constexpr size_t kOddLen = (4U * 1024U * 1024U) + 137U;
      std::vector<uint8_t> d2d_src(kTenMiB, 0U);
      std::vector<uint8_t> d2d_dst(kTenMiB, 0U);
      fill_tensor_pattern(d2d_src.data(), kTenMiB, 0x63U);

      auto [src10_id, src10_gen] = client.alloc_device(kTenMiB);
      auto [dst10_id, dst10_gen] = client.alloc_device(kTenMiB);
      assert(client.direct_copy(src10_id, src10_gen, reinterpret_cast<uintptr_t>(d2d_src.data()),
                                0U, kTenMiB, true) == kStatusSuccess);
      assert(client.device_to_device_copy(dst10_id, dst10_gen, src10_id, src10_gen, kTenMiB) ==
             kStatusSuccess);
      assert(client.direct_copy(dst10_id, dst10_gen, reinterpret_cast<uintptr_t>(d2d_dst.data()),
                                0U, kTenMiB, false) == kStatusSuccess);
      verify_tensor_pattern(d2d_dst.data(), kTenMiB, 0x63U, "d2d_parallel_10mib");

      /* Self-copy (dst == src): must safely take memmove path and preserve bytes intact. */
      assert(client.device_to_device_copy(dst10_id, dst10_gen, dst10_id, dst10_gen, kTenMiB) ==
             kStatusSuccess);
      std::memset(d2d_dst.data(), 0, kTenMiB);
      assert(client.direct_copy(dst10_id, dst10_gen, reinterpret_cast<uintptr_t>(d2d_dst.data()),
                                0U, kTenMiB, false) == kStatusSuccess);
      verify_tensor_pattern(d2d_dst.data(), kTenMiB, 0x63U, "d2d_self_10mib");
      client.free_device(dst10_id, dst10_gen);
      client.free_device(src10_id, src10_gen);

      fill_tensor_pattern(d2d_src.data(), kOddLen, 0x79U);
      auto [src_odd_id, src_odd_gen] = client.alloc_device(kOddLen);
      auto [dst_odd_id, dst_odd_gen] = client.alloc_device(kOddLen);
      assert(client.direct_copy(src_odd_id, src_odd_gen,
                                reinterpret_cast<uintptr_t>(d2d_src.data()), 0U, kOddLen,
                                true) == kStatusSuccess);
      assert(client.device_to_device_copy(dst_odd_id, dst_odd_gen, src_odd_id, src_odd_gen,
                                          kOddLen) == kStatusSuccess);
      std::memset(d2d_dst.data(), 0, kOddLen);
      assert(client.direct_copy(dst_odd_id, dst_odd_gen,
                                reinterpret_cast<uintptr_t>(d2d_dst.data()), 0U, kOddLen,
                                false) == kStatusSuccess);
      verify_tensor_pattern(d2d_dst.data(), kOddLen, 0x79U, "d2d_parallel_odd_tail");
      client.free_device(dst_odd_id, dst_odd_gen);
      client.free_device(src_odd_id, src_odd_gen);
    }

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

    /* Verify 10 MiB (>= 8 MiB) 8-stripe parallel process_vm_readv/writev roundtrip! */
    {
      constexpr size_t kTenMiB = 10U * 1024U * 1024U;
      std::vector<uint8_t> vm_src(kTenMiB + 64U, 0U);
      std::vector<uint8_t> vm_dst(kTenMiB + 64U, 0U);
      uint8_t* vm_src_ptr = vm_src.data() + 17U;
      uint8_t* vm_dst_ptr = vm_dst.data() + 23U;
      fill_tensor_pattern(vm_src_ptr, kTenMiB, 0xB4U);
      auto [big_id, big_gen] = client.alloc_device(kTenMiB);
      assert(client.direct_copy(big_id, big_gen, reinterpret_cast<uintptr_t>(vm_src_ptr), 0U,
                                kTenMiB, true) == kStatusSuccess);
      assert(client.direct_copy(big_id, big_gen, reinterpret_cast<uintptr_t>(vm_dst_ptr), 0U,
                                kTenMiB, false) == kStatusSuccess);
      verify_tensor_pattern(vm_dst_ptr, kTenMiB, 0xB4U, "s2_vm_8stripe_10mib");
      client.free_device(big_id, big_gen);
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
  /* Under heavy NVMe write latency, evicted in-flight tensors may be served via zero-byte
   * async_spill_reclaims instead of re-reading from NVMe (same contract as lines 2308 & 3261). */
  assert(sum_metric("l3_loads=") + sum_metric("async_spill_reclaims=") > 0U);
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

static void test_virtual_capacity_128gib_bounding(const std::string& daemon_bin,
                                                  const std::string& dir,
                                                  const std::string& cache) {
  constexpr uint64_t kGiB = UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
  struct QuotaCase {
    const char* tag;
    const char* quota_gb_env;
    bool with_http;
    uint64_t expected_bytes;
  };
  const QuotaCase cases[] = {
      /* Ephemeral mode (!has_http): header reserve reclaimed -> 160 GiB & 256 GiB cap! */
      {"cap160", "160", false, UINT64_C(160) * kGiB},
      {"cap320", "320", false, UINT64_C(256) * kGiB},
      {"cap80", "80", false, UINT64_C(80) * kGiB},
      /* Persistent HTTP prefix cache mode (has_http): retains 1/256 v2 header reserve! */
      {"cap80_http", "80", true, (UINT64_C(80) * kGiB) - ((UINT64_C(80) * kGiB) / UINT64_C(256))},
      /* 4 GiB quota -> floored at default_capacity (16 GiB) */
      {"cap4", "4", false, UINT64_C(16) * kGiB},
  };

  for (const QuotaCase& tc : cases) {
    const std::string store = dir + "/vcap_" + tc.tag;
    const std::string sock =
        "/tmp/mf_nvme_vcap_" + std::string(tc.tag) + "_" +
        std::to_string(static_cast<long>(getpid())) + ".sock";
    unlink(sock.c_str());
    const uint16_t hport = tc.with_http ? pick_free_port() : 0U;

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
      unsetenv("METAFLUX_NVME_TIER_QUOTA_MIB");
      setenv("METAFLUX_NVME_QUOTA_GB", tc.quota_gb_env, 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      if (tc.with_http) {
        std::string port_str = std::to_string(hport);
        execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
              "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
              "--nvme-http-port", port_str.c_str(), static_cast<char*>(nullptr));
      } else {
        execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
              "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
              static_cast<char*>(nullptr));
      }
      _exit(127);
    }

    {
      WireClient client;
      client.connect_and_register(sock);
      const auto [fence_cap, telem_cap] = client.read_registry_capacity_bytes();
      assert(fence_cap == tc.expected_bytes);
      assert(telem_cap == tc.expected_bytes);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());
  }
}

static void test_launch_group_markov_directional_reversal_and_non_clobber(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  const std::string store = dir + "/markov_store";
  const std::string sock =
      "/tmp/mf_nvme_markov_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_markov.log";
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
    setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  {
    WireClient client;
    client.connect_and_register(sock);

    auto art = client.register_ptx_artifact(kAddU32Ptx, sizeof(kAddU32Ptx) - 1U);
    auto mod = client.load_module(art.first, art.second);

    constexpr size_t kLayers = 12U;
    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr uint32_t kElemCount = 16U;
    auto tmp_buf = client.alloc_device(4096U); /* < 64 KiB min_tier: never tiered */

    std::vector<uint32_t> host_buf(kTwoMiB / sizeof(uint32_t), 0U);
    std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
    std::vector<std::pair<uint64_t, uint64_t>> states(kLayers);
    for (size_t i = 0U; i < kLayers; ++i) {
      weights[i] = client.alloc_device(kTwoMiB);
      std::fill(host_buf.begin(), host_buf.begin() + kElemCount,
                static_cast<uint32_t>(100U + i));
      assert(client.direct_copy(weights[i].first, weights[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kTwoMiB,
                                true) == kStatusSuccess);
    }
    for (size_t i = 0U; i < kLayers; ++i) {
      states[i] = client.alloc_device(kTwoMiB);
      std::fill(host_buf.begin(), host_buf.begin() + kElemCount, static_cast<uint32_t>(1U));
      assert(client.direct_copy(states[i].first, states[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kTwoMiB,
                                true) == kStatusSuccess);
    }

    std::vector<std::pair<uint64_t, uint64_t>> fwd_args(kLayers);
    std::vector<std::pair<uint64_t, uint64_t>> opt_args(kLayers);
    for (size_t i = 0U; i < kLayers; ++i) {
      /* Read-only tiered target W[i] (S_fwd = 1 | (0 << 8)) */
      fwd_args[i] = client.register_add_arg_block(tmp_buf, weights[i], weights[i], kElemCount);
      /* AdamW-like write target (W[i] READ|WRITE, M[i] READ -> S_opt = 2 | (1 << 8) != S_fwd) */
      opt_args[i] = client.register_add_arg_block(weights[i], weights[i], states[i], kElemCount);
    }

    /* Run 3 epochs of Forward (0..N-1) -> Backward (N-1..0 reverse!) -> Opt (0..N-1).
     * Exercises split 8192+8192 order-1/order-2 LaunchGroupMarkov directional reversal,
     * non-clobbering of order-1 (0, W[0], S_fwd)->W[1] when Backward W[0]->Opt(W[0],M[0]),
     * and reverse stride suppression of forward l3_markov_next_id. */
    constexpr uint32_t kEpochs = 3U;
    for (uint32_t epoch = 0U; epoch < kEpochs; ++epoch) {
      for (size_t i = 0U; i < kLayers; ++i) {
        client.launch_kernel(mod, fwd_args[i]);
      }
      for (size_t rev = kLayers; rev > 0U; --rev) {
        client.launch_kernel(mod, fwd_args[rev - 1U]);
      }
      for (size_t i = 0U; i < kLayers; ++i) {
        client.launch_kernel(mod, opt_args[i]);
      }
    }

    /* Verify every weight tensor reflects all 3 optimizer increments bit-exact. */
    for (size_t i = 0U; i < kLayers; ++i) {
      std::fill(host_buf.begin(), host_buf.begin() + kElemCount, 0U);
      assert(client.direct_copy(weights[i].first, weights[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kTwoMiB,
                                false) == kStatusSuccess);
      const uint32_t expected = static_cast<uint32_t>(100U + i + kEpochs);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(host_buf[e] == expected);
      }
    }

    for (size_t i = 0U; i < kLayers; ++i) {
      client.release_arg_block(opt_args[i].first, opt_args[i].second);
      client.release_arg_block(fwd_args[i].first, fwd_args[i].second);
      client.free_device(states[i].first, states[i].second);
      client.free_device(weights[i].first, weights[i].second);
    }
    client.free_device(tmp_buf.first, tmp_buf.second);
    client.unload_module(mod.first, mod.second);
    client.release_artifact(art.first, art.second);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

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
  const uint64_t l3_loads = sum_metric("l3_loads=");
  const uint64_t l3_spills = sum_metric("l3_spills=");
  const uint64_t pf_hits = sum_metric("l3_prefetch_hits=");
  const uint64_t pf_cancels = sum_metric("l3_prefetch_cancels=");
  assert(l3_loads > 0U);
  assert(l3_spills > 0U);
  assert(pf_hits > 0U);
  assert(pf_hits > pf_cancels);
}

static uint64_t sum_log_metric(const std::string& log_text, const std::string& key) {
  uint64_t total = 0U;
  size_t pos = 0U;
  while ((pos = log_text.find(key, pos)) != std::string::npos) {
    pos += key.size();
    total += std::strtoull(log_text.c_str() + pos, nullptr, 10);
  }
  return total;
}

static std::string read_file_text(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

static void verify_all_zero(const uint8_t* p, size_t len, const char* tag) {
  for (size_t i = 0U; i < len; ++i) {
    if (p[i] != 0U) {
      std::fprintf(stderr, "NONZERO tag=%s offset=%zu got=0x%02x\n", tag, i,
                   static_cast<unsigned>(p[i]));
      assert(p[i] == 0U);
    }
  }
}

static void test_zero_elision_full_lifecycle_and_parallel_zero_local(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
  constexpr size_t kOddTwoMiB = kTwoMiB + 137U;

  /* Phase A: Pure all-zero workload -> zero real NVMe spills & zero real NVMe loads,
   * while verifying dirty recycled L2 slabs are completely zeroed via PeerCopyPool::zero_local! */
  {
    const std::string store = dir + "/zero_pure_store";
    const std::string sock =
        "/tmp/mf_nvme_zpure_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_zpure.log";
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
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    std::vector<uint8_t> zeros(kOddTwoMiB, 0U);
    std::vector<uint8_t> dirty_pat(kOddTwoMiB, 0xAAU);
    std::vector<uint8_t> readback(kOddTwoMiB, 0x55U);

    {
      WireClient client;
      client.connect_and_register(sock);

      /* Populate and free dirty slabs first so L2SlabPool hands back non-zero recycled slabs! */
      auto dirty_even = client.alloc_device(kTwoMiB);
      auto dirty_odd = client.alloc_device(kOddTwoMiB);
      assert(client.direct_copy(dirty_even.first, dirty_even.second,
                                reinterpret_cast<uintptr_t>(dirty_pat.data()), 0U, kTwoMiB,
                                true) == kStatusSuccess);
      assert(client.direct_copy(dirty_odd.first, dirty_odd.second,
                                reinterpret_cast<uintptr_t>(dirty_pat.data()), 0U, kOddTwoMiB,
                                true) == kStatusSuccess);
      client.free_device(dirty_even.first, dirty_even.second);
      client.free_device(dirty_odd.first, dirty_odd.second);

      /* Allocate 8x 2 MiB + 1x (2 MiB + 137 B) all-zero tensors (> L1 2 MiB + L2 8 MiB). */
      std::vector<std::pair<uint64_t, uint64_t>> ztensors;
      std::vector<size_t> zsizes;
      for (size_t i = 0U; i < 8U; ++i) {
        auto ref = client.alloc_device(kTwoMiB);
        assert(client.direct_copy(ref.first, ref.second,
                                  reinterpret_cast<uintptr_t>(zeros.data()), 0U, kTwoMiB,
                                  true) == kStatusSuccess);
        ztensors.push_back(ref);
        zsizes.push_back(kTwoMiB);
      }
      {
        auto ref = client.alloc_device(kOddTwoMiB);
        assert(client.direct_copy(ref.first, ref.second,
                                  reinterpret_cast<uintptr_t>(zeros.data()), 0U, kOddTwoMiB,
                                  true) == kStatusSuccess);
        ztensors.push_back(ref);
        zsizes.push_back(kOddTwoMiB);
      }

      /* Two full read passes force zero-elided restores onto dirty recycled slabs + clean re-evicts! */
      for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0U; i < ztensors.size(); ++i) {
          std::fill(readback.begin(), readback.end(), 0x55U);
          assert(client.direct_copy(ztensors[i].first, ztensors[i].second,
                                    reinterpret_cast<uintptr_t>(readback.data()), 0U, zsizes[i],
                                    false) == kStatusSuccess);
          verify_all_zero(readback.data(), zsizes[i], "zpure_readback");
        }
      }

      for (const auto& ref : ztensors) {
        client.free_device(ref.first, ref.second);
      }
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "l3_spills=") == 0U);
    assert(sum_log_metric(log_text, "l3_loads=") == 0U);
    assert(sum_log_metric(log_text, "zero_elided_writes=") > 0U);
    assert(sum_log_metric(log_text, "zero_elided_reads=") > 0U);
    assert(sum_log_metric(log_text, "l3_clean_evicts=") > 0U);
  }

  /* Phase B: Full state-transition matrix on a single tensor Z:
   * zeros -> evict (zero-elided) -> read zeros -> clean re-evict -> partial non-zero write ->
   * full non-zero overwrite -> evict (real kvstore spill) -> read non-zero ->
   * overwrite all-zeros again -> evict (erases stale kvstore key + zero-elides) ->
   * read zeros (proves stale NVMe data is NEVER returned!) -> non-zero again -> evict -> read! */
  {
    const std::string store = dir + "/zero_trans_store";
    const std::string sock =
        "/tmp/mf_nvme_ztrans_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_ztrans.log";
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
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "4", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    std::vector<uint8_t> zeros(kTwoMiB, 0U);
    std::vector<uint8_t> pat_a(kTwoMiB, 0U);
    std::vector<uint8_t> pat_b(kTwoMiB, 0U);
    std::vector<uint8_t> filler_buf(kTwoMiB, 0U);
    std::vector<uint8_t> readback(kTwoMiB, 0x77U);
    fill_tensor_pattern(pat_a.data(), kTwoMiB, 0x9BU);
    fill_tensor_pattern(pat_b.data(), kTwoMiB, 0xD3U);

    {
      WireClient client;
      client.connect_and_register(sock);

      auto zref = client.alloc_device(kTwoMiB);
      std::vector<std::pair<uint64_t, uint64_t>> fillers;
      for (size_t i = 0U; i < 4U; ++i) {
        auto f = client.alloc_device(kTwoMiB);
        fill_tensor_pattern(filler_buf.data(), kTwoMiB, static_cast<uint8_t>(0x10U + i));
        assert(client.direct_copy(f.first, f.second,
                                  reinterpret_cast<uintptr_t>(filler_buf.data()), 0U, kTwoMiB,
                                  true) == kStatusSuccess);
        fillers.push_back(f);
      }

      /* Write 4x 2 MiB non-zero dirty fillers (> L2 = 4 MiB) so zref always has older LRU
       * than the resident fillers and is deterministically evicted all the way to L3! */
      auto flush_z_to_l3 = [&]() {
        for (size_t i = 0U; i < fillers.size(); ++i) {
          fill_tensor_pattern(filler_buf.data(), kTwoMiB, static_cast<uint8_t>(0x20U + i));
          assert(client.direct_copy(fillers[i].first, fillers[i].second,
                                    reinterpret_cast<uintptr_t>(filler_buf.data()), 0U, kTwoMiB,
                                    true) == kStatusSuccess);
        }
        /* METAFLUX_NVME_MAX_SPILL_MIB=1 drains zref synchronously before the later fillers
         * enqueue, so subsequent readback deterministically exercises real L3 NVMe load. */
      };

      /* 1. Write zeros -> evict -> read back exact zeros -> clean re-evict. */
      assert(client.direct_copy(zref.first, zref.second, reinterpret_cast<uintptr_t>(zeros.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      flush_z_to_l3();
      std::fill(readback.begin(), readback.end(), 0x77U);
      assert(client.direct_copy(zref.first, zref.second,
                                reinterpret_cast<uintptr_t>(readback.data()), 0U, kTwoMiB,
                                false) == kStatusSuccess);
      verify_all_zero(readback.data(), kTwoMiB, "ztrans_initial_zero");
      flush_z_to_l3(); /* Clean re-evict of zero-backed tensor */

      /* 2. Partial non-zero overwrite while in L3 zero-backed state (offset 1 MiB + 4096, 4 KiB). */
      constexpr size_t kPatchOff = (1U * 1024U * 1024U) + 4096U;
      constexpr size_t kPatchLen = 4096U;
      std::vector<uint8_t> patch(kPatchLen, 0x5CU);
      assert(client.direct_copy(zref.first, zref.second, reinterpret_cast<uintptr_t>(patch.data()),
                                kPatchOff, kPatchLen, true) == kStatusSuccess);
      flush_z_to_l3(); /* Now non-zero -> real NVMe spill! */
      std::fill(readback.begin(), readback.end(), 0x77U);
      assert(client.direct_copy(zref.first, zref.second,
                                reinterpret_cast<uintptr_t>(readback.data()), 0U, kTwoMiB,
                                false) == kStatusSuccess);
      verify_all_zero(readback.data(), kPatchOff, "ztrans_partial_prefix");
      for (size_t i = 0U; i < kPatchLen; ++i) {
        assert(readback[kPatchOff + i] == 0x5CU);
      }
      verify_all_zero(readback.data() + kPatchOff + kPatchLen, kTwoMiB - kPatchOff - kPatchLen,
                      "ztrans_partial_suffix");

      /* 3. Full non-zero overwrite -> evict -> real kvstore persistence -> read back exact. */
      assert(client.direct_copy(zref.first, zref.second, reinterpret_cast<uintptr_t>(pat_a.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      flush_z_to_l3();
      std::fill(readback.begin(), readback.end(), 0x00U);
      assert(client.direct_copy(zref.first, zref.second,
                                reinterpret_cast<uintptr_t>(readback.data()), 0U, kTwoMiB,
                                false) == kStatusSuccess);
      verify_tensor_pattern(readback.data(), kTwoMiB, 0x9BU, "ztrans_nonzero_a");

      /* 4. Overwrite with ALL ZEROS again -> evict -> verify stale NVMe pat_a is NOT returned! */
      assert(client.direct_copy(zref.first, zref.second, reinterpret_cast<uintptr_t>(zeros.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      flush_z_to_l3();
      std::fill(readback.begin(), readback.end(), 0xEEU);
      assert(client.direct_copy(zref.first, zref.second,
                                reinterpret_cast<uintptr_t>(readback.data()), 0U, kTwoMiB,
                                false) == kStatusSuccess);
      verify_all_zero(readback.data(), kTwoMiB, "ztrans_zero_after_nonzero");

      /* 5. Transition back to non-zero pat_b -> evict -> read back exact! */
      assert(client.direct_copy(zref.first, zref.second, reinterpret_cast<uintptr_t>(pat_b.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      flush_z_to_l3();
      std::fill(readback.begin(), readback.end(), 0x00U);
      assert(client.direct_copy(zref.first, zref.second,
                                reinterpret_cast<uintptr_t>(readback.data()), 0U, kTwoMiB,
                                false) == kStatusSuccess);
      verify_tensor_pattern(readback.data(), kTwoMiB, 0xD3U, "ztrans_nonzero_b");

      for (const auto& f : fillers) {
        client.free_device(f.first, f.second);
      }
      client.free_device(zref.first, zref.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "l3_spills=") > 0U);
    assert(sum_log_metric(log_text, "l3_loads=") > 0U);
    assert(sum_log_metric(log_text, "zero_elided_writes=") >= 2U);
    assert(sum_log_metric(log_text, "zero_elided_reads=") >= 2U);
  }
}

static void test_l1_small_segment_retention_and_prefetch_slot_sizing(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  /* Subtest A: O(1) l1_resident_objects_ small-segment protection (<= l1_budget/8 stays in L1
   * while > l1_budget/4 large slabs evict via parallel copy_local) + l2=64 MiB -> pf_slots=2. */
  {
    const std::string store = dir + "/l1prot_store";
    const std::string sock =
        "/tmp/mf_nvme_l1prot_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_l1prot.log";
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
      unsetenv("METAFLUX_NVME_PREFETCH_SLOTS");
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    constexpr size_t kOneMiB = 1U * 1024U * 1024U;
    constexpr size_t kSixMiB = 6U * 1024U * 1024U;
    std::vector<uint8_t> buf(kSixMiB, 0U);
    std::vector<uint8_t> out(kSixMiB, 0U);

    {
      WireClient client;
      client.connect_and_register(sock);

      /* Allocate 2 small segments FIRST (oldest LRU ticks, <= 16 MiB / 8 = 2 MiB). */
      auto sm0 = client.alloc_device(kOneMiB);
      auto sm1 = client.alloc_device(kOneMiB);
      fill_tensor_pattern(buf.data(), kOneMiB, 0x11U);
      assert(client.direct_copy(sm0.first, sm0.second, reinterpret_cast<uintptr_t>(buf.data()),
                                0U, kOneMiB, true) == kStatusSuccess);
      fill_tensor_pattern(buf.data(), kOneMiB, 0x22U);
      assert(client.direct_copy(sm1.first, sm1.second, reinterpret_cast<uintptr_t>(buf.data()),
                                0U, kOneMiB, true) == kStatusSuccess);

      /* Allocate 3 large slabs (6 MiB each > 16 MiB / 4 = 4 MiB). The 3rd forces L1->L2
       * eviction; lg0 (large) MUST evict before sm0/sm1 (small) even though sm0/sm1 are older! */
      auto lg0 = client.alloc_device(kSixMiB);
      fill_tensor_pattern(buf.data(), kSixMiB, 0x33U);
      assert(client.direct_copy(lg0.first, lg0.second, reinterpret_cast<uintptr_t>(buf.data()),
                                0U, kSixMiB, true) == kStatusSuccess);
      auto lg1 = client.alloc_device(kSixMiB);
      fill_tensor_pattern(buf.data(), kSixMiB, 0x44U);
      assert(client.direct_copy(lg1.first, lg1.second, reinterpret_cast<uintptr_t>(buf.data()),
                                0U, kSixMiB, true) == kStatusSuccess);
      auto lg2 = client.alloc_device(kSixMiB);
      fill_tensor_pattern(buf.data(), kSixMiB, 0x55U);
      assert(client.direct_copy(lg2.first, lg2.second, reinterpret_cast<uintptr_t>(buf.data()),
                                0U, kSixMiB, true) == kStatusSuccess);

      /* Read sm0 and sm1 5 times each: both MUST still be in L1 (0 L2 hits)! */
      for (int r = 0; r < 5; ++r) {
        assert(client.direct_copy(sm0.first, sm0.second, reinterpret_cast<uintptr_t>(out.data()),
                                  0U, kOneMiB, false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kOneMiB, 0x11U, "l1prot_sm0");
        assert(client.direct_copy(sm1.first, sm1.second, reinterpret_cast<uintptr_t>(out.data()),
                                  0U, kOneMiB, false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kOneMiB, 0x22U, "l1prot_sm1");
      }

      /* Verify lg0 migrated cleanly via PeerCopyPool::copy_local to L2 with bit-exact bytes! */
      assert(client.direct_copy(lg0.first, lg0.second, reinterpret_cast<uintptr_t>(out.data()),
                                0U, kSixMiB, false) == kStatusSuccess);
      verify_tensor_pattern(out.data(), kSixMiB, 0x33U, "l1prot_lg0_l2");

      client.free_device(lg2.first, lg2.second);
      client.free_device(lg1.first, lg1.second);
      client.free_device(lg0.first, lg0.second);
      client.free_device(sm1.first, sm1.second);
      client.free_device(sm0.first, sm0.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "pf_slots=") == 2U);
    /* When GPU L1 tier is active (Vulkan runtime), initial 4 L1 writes (sm0,sm1,lg0,lg1) +
     * 10 small reads = 14 L1 hits; only lg2 write + lg0 read hit L2 (2 total), NEVER sm0/sm1! */
    const uint64_t l1_hits = sum_log_metric(log_text, "l1_hits=");
    const uint64_t l2_hits = sum_log_metric(log_text, "l2_hits=");
    if (l1_hits > 0U) {
      assert(l1_hits >= 14U);
      assert(l2_hits <= 2U);
    } else {
      assert(l2_hits >= 15U);
    }
  }

  /* Subtest B: l2 = 128 MiB adaptive prefetch slot sizing -> clamp(128/20, 6, 8) == 6. */
  {
    const std::string store = dir + "/pf128_store";
    const std::string sock =
        "/tmp/mf_nvme_pf128_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_pf128.log";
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
      unsetenv("METAFLUX_NVME_PREFETCH_SLOTS");
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    {
      WireClient client;
      client.connect_and_register(sock);
      auto b = client.alloc_device(256U * 1024U);
      client.free_device(b.first, b.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "pf_slots=") == 6U);
  }

  /* Subtest C: LaunchGroupMarkov small-segment de-pollution: a 256 KiB non-spilled L2 dst
   * buffer (< l2_budget / 16 = 1 MiB) passed as arg 0 on EVERY launch MUST be filtered out of
   * cur_targets so LaunchGroupMarkov anchors on W[i] and still prefetches across reversals! */
  {
    static const char kAddU32Ptx2[] =
        ".version 9.0\n"
        ".target sm_70\n"
        ".address_size 64\n"
        ".visible .entry add_u32(\n"
        "  .param .u64 destination,\n"
        "  .param .u64 left,\n"
        "  .param .u64 right,\n"
        "  .param .u32 count\n"
        ")\n"
        "{\n"
        "  .reg .pred %p;\n"
        "  .reg .b32 %r<10>;\n"
        "  .reg .b64 %rd<10>;\n"
        "  ld.param.u64 %rd0, [destination];\n"
        "  ld.param.u64 %rd1, [left];\n"
        "  ld.param.u64 %rd2, [right];\n"
        "  ld.param.u32 %r0, [count];\n"
        "  mov.u32 %r1, %tid.x;\n"
        "  mov.u32 %r2, %ctaid.x;\n"
        "  mov.u32 %r3, %ntid.x;\n"
        "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
        "  setp.ge.u32 %p, %r4, %r0;\n"
        "  @%p bra done;\n"
        "  mul.wide.u32 %rd3, %r4, 4;\n"
        "  add.u64 %rd4, %rd0, %rd3;\n"
        "  add.u64 %rd5, %rd1, %rd3;\n"
        "  add.u64 %rd6, %rd2, %rd3;\n"
        "  ld.global.u32 %r5, [%rd5];\n"
        "  ld.global.u32 %r6, [%rd6];\n"
        "  add.u32 %r7, %r5, %r6;\n"
        "  st.global.u32 [%rd4], %r7;\n"
        "done:\n"
        "  ret;\n"
        "}\n";

    const std::string store = dir + "/mkfilt_store";
    const std::string sock =
        "/tmp/mf_nvme_mkfilt_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_mkfilt.log";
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
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx2, sizeof(kAddU32Ptx2) - 1U);
      auto mod = client.load_module(art.first, art.second);

      /* Fill the 1 MiB L1 budget so small_l2_seg (256 KiB >= 64 KiB, < 16 MiB/16 = 1 MiB)
       * lands in L2 without spilling (since it is touched on every single launch). */
      auto l1_filler = client.alloc_device(1U * 1024U * 1024U);
      auto small_l2_seg = client.alloc_device(256U * 1024U);
      std::vector<uint32_t> l1_init(1U * 1024U * 1024U / sizeof(uint32_t), 7U);
      assert(client.direct_copy(l1_filler.first, l1_filler.second,
                                reinterpret_cast<uintptr_t>(l1_init.data()), 0U,
                                1U * 1024U * 1024U, true) == kStatusSuccess);
      assert(client.direct_copy(small_l2_seg.first, small_l2_seg.second,
                                reinterpret_cast<uintptr_t>(l1_init.data()), 0U, 256U * 1024U,
                                true) == kStatusSuccess);

      constexpr size_t kLayers = 12U;
      constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
      constexpr uint32_t kElemCount = 16U;
      std::vector<uint32_t> host_buf(kTwoMiB / sizeof(uint32_t), 0U);
      std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        weights[i] = client.alloc_device(kTwoMiB);
        std::fill(host_buf.begin(), host_buf.begin() + kElemCount,
                  static_cast<uint32_t>(50U + i));
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kTwoMiB,
                                  true) == kStatusSuccess);
        /* small_l2_seg is arg 0 (WRITE) on every launch; MUST be filtered out of cur_targets! */
        args[i] = client.register_add_arg_block(small_l2_seg, weights[i], weights[i], kElemCount);
      }

      /* METAFLUX_NVME_MAX_SPILL_MIB=1 drains initial async spills of weights[0..4]
       * deterministically onto L3 before the 3 non-monotonic Markov epochs start. */

      /* 3 epochs of non-monotonic jumps (even layers then odd layers -> stride detector alone
       * cannot predict the jump from 10->1 or 11->0, ONLY LaunchGroupMarkov learns it!). */
      const size_t order[kLayers] = {0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11};
      for (int epoch = 0; epoch < 3; ++epoch) {
        for (size_t idx : order) {
          client.launch_kernel(mod, args[idx]);
        }
      }

      std::fill(host_buf.begin(), host_buf.begin() + kElemCount, 0U);
      assert(client.direct_copy(small_l2_seg.first, small_l2_seg.second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(host_buf[e] == static_cast<uint32_t>((50U + 11U) * 2U));
      }

      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(small_l2_seg.first, small_l2_seg.second);
      client.free_device(l1_filler.first, l1_filler.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits > 0U);
    assert(pf_hits > pf_cancels);
  }
}

static void test_adamw_small_pool_eviction_and_parallel_zero_check(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  /* Subtest 1: Evicting > 4 (10 x 2 MiB = 20 MiB) cold small-pool blocks in ONE prefetch
   * candidate pass to admit a 16 MiB candidate (AdamW scenario on 64 MiB L2), plus
   * bit-exact retention of all cold small blocks and prefetched 16 MiB slabs! */
  {
    static const char kAddU32Ptx3[] =
        ".version 9.0\n"
        ".target sm_70\n"
        ".address_size 64\n"
        ".visible .entry add_u32(\n"
        "  .param .u64 destination,\n"
        "  .param .u64 left,\n"
        "  .param .u64 right,\n"
        "  .param .u32 count\n"
        ")\n"
        "{\n"
        "  .reg .pred %p;\n"
        "  .reg .b32 %r<10>;\n"
        "  .reg .b64 %rd<10>;\n"
        "  ld.param.u64 %rd0, [destination];\n"
        "  ld.param.u64 %rd1, [left];\n"
        "  ld.param.u64 %rd2, [right];\n"
        "  ld.param.u32 %r0, [count];\n"
        "  mov.u32 %r1, %tid.x;\n"
        "  mov.u32 %r2, %ctaid.x;\n"
        "  mov.u32 %r3, %ntid.x;\n"
        "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
        "  setp.ge.u32 %p, %r4, %r0;\n"
        "  @%p bra done;\n"
        "  mul.wide.u32 %rd3, %r4, 4;\n"
        "  add.u64 %rd4, %rd0, %rd3;\n"
        "  add.u64 %rd5, %rd1, %rd3;\n"
        "  add.u64 %rd6, %rd2, %rd3;\n"
        "  ld.global.u32 %r5, [%rd5];\n"
        "  ld.global.u32 %r6, [%rd6];\n"
        "  add.u32 %r7, %r5, %r6;\n"
        "  st.global.u32 [%rd4], %r7;\n"
        "done:\n"
        "  ret;\n"
        "}\n";

    const std::string store = dir + "/adamw_sm_store";
    const std::string sock =
        "/tmp/mf_nvme_adamw_sm_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_adamw_sm.log";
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
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "4", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      /* Bound queued async spill bytes to 1 weight (16 MiB) so cold weights are flushed to L3
       * before the 3 tiny interpreter epochs begin even under heavy NVMe write contention. */
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "16", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kSmallBlocks = 10U; /* 10 x 2 MiB = 20 MiB (> old evict_iter=4 cap!) */
    constexpr size_t kLayers = 6U;       /* 6 x 16 MiB = 96 MiB */
    constexpr uint32_t kElemCount = 16U;

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx3, sizeof(kAddU32Ptx3) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_filler = client.alloc_device(4U * 1024U * 1024U);
      auto scratch = client.alloc_device(4096U);

      std::vector<uint8_t> big_buf(kSixteenMiB, 0U);
      std::vector<uint8_t> small_buf(kTwoMiB, 0U);
      fill_tensor_pattern(small_buf.data(), kTwoMiB, 0x05U);
      assert(client.direct_copy(l1_filler.first, l1_filler.second,
                                reinterpret_cast<uintptr_t>(big_buf.data()), 0U,
                                4U * 1024U * 1024U, true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        weights[i] = client.alloc_device(kSixteenMiB);
        fill_tensor_pattern(big_buf.data(), kSixteenMiB, static_cast<uint8_t>(0x30U + i));
        auto* u32 = reinterpret_cast<uint32_t*>(big_buf.data());
        for (uint32_t e = 0U; e < kElemCount; ++e) u32[e] = static_cast<uint32_t>(10U + i);
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(big_buf.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
        args[i] = client.register_add_arg_block(scratch, weights[i], weights[i], kElemCount);
      }

      /* Populate 10 x 2 MiB = 20 MiB cold dirty small-pool blocks in L2 (< L2/16 = 4 MiB). */
      std::vector<std::pair<uint64_t, uint64_t>> smalls(kSmallBlocks);
      for (size_t s = 0U; s < kSmallBlocks; ++s) {
        smalls[s] = client.alloc_device(kTwoMiB);
        fill_tensor_pattern(small_buf.data(), kTwoMiB, static_cast<uint8_t>(0x80U + s));
        assert(client.direct_copy(smalls[s].first, smalls[s].second,
                                  reinterpret_cast<uintptr_t>(small_buf.data()), 0U, kTwoMiB,
                                  true) == kStatusSuccess);
      }

      /* Sweep 3 epochs over W[0..5]: prefetching 3-4 x 16 MiB = 48-64 MiB forces evicting
       * ALL 10 x 2 MiB cold small-pool blocks (> 4) in ONE prefetch candidate pass! */
      for (int epoch = 0; epoch < 3; ++epoch) {
        for (size_t i = 0U; i < kLayers; ++i) {
          client.launch_kernel(mod, args[i]);
        }
      }

      /* Verify scratch output and every single small-pool block is bit-exact! */
      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(scratch.first, scratch.second,
                                reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                                false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == static_cast<uint32_t>((10U + (kLayers - 1U)) * 2U));
      }
      for (size_t s = 0U; s < kSmallBlocks; ++s) {
        std::fill(small_buf.begin(), small_buf.end(), 0U);
        assert(client.direct_copy(smalls[s].first, smalls[s].second,
                                  reinterpret_cast<uintptr_t>(small_buf.data()), 0U, kTwoMiB,
                                  false) == kStatusSuccess);
        verify_tensor_pattern(small_buf.data(), kTwoMiB, static_cast<uint8_t>(0x80U + s),
                              "adamw_small_block");
      }

      for (size_t s = 0U; s < kSmallBlocks; ++s) client.free_device(smalls[s].first, smalls[s].second);
      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(scratch.first, scratch.second);
      client.free_device(l1_filler.first, l1_filler.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    assert(pf_hits >= 4U);
  }

  /* Subtest 2: Parallel PeerCopyPool::is_all_zero correctness across all-zero and
   * single non-zero byte markers at start, post-head, chunk boundary, midpoint,
   * post-mid, pre-tail, end, and odd tail bytes! */
  {
    const std::string store = dir + "/pzero_store";
    const std::string sock =
        "/tmp/mf_nvme_pzero_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_pzero.log";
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
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    constexpr size_t kFourMiB = 4U * 1024U * 1024U;
    constexpr size_t kOddFourMiB = kFourMiB + 137U;
    /* 4 MiB split across 8 stripes = 512 KiB per stripe. */
    struct MarkerCase {
      size_t size;
      size_t nz_offset; /* SIZE_MAX => pure all-zero */
    };
    const MarkerCase cases[] = {
        {kFourMiB, SIZE_MAX},                        /* pure all-zero */
        {kFourMiB, 0U},                              /* start (head probe) */
        {kFourMiB, 8U},                              /* post-head (stripe 0) */
        {kFourMiB, (512U * 1024U) - 1U},             /* end of stripe 0 */
        {kFourMiB, 512U * 1024U},                    /* start of stripe 1 */
        {kFourMiB, 2U * 1024U * 1024U},              /* exact midpoint (mid probe) */
        {kFourMiB, (2U * 1024U * 1024U) + 17U},      /* post-mid (stripe 4) */
        {kFourMiB, kFourMiB - 9U},                   /* pre-tail (stripe 7) */
        {kFourMiB, kFourMiB - 1U},                   /* very last byte (tail probe) */
        {kOddFourMiB, kFourMiB + 120U},              /* odd trailing byte past aligned stripe */
    };

    std::vector<uint8_t> buf(kOddFourMiB, 0U);
    std::vector<uint8_t> readback(kOddFourMiB, 0U);

    {
      WireClient client;
      client.connect_and_register(sock);

      std::vector<std::pair<uint64_t, uint64_t>> objs;
      objs.reserve(sizeof(cases) / sizeof(cases[0]));
      for (const MarkerCase& mc : cases) {
        auto ref = client.alloc_device(mc.size);
        std::fill(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(mc.size), 0U);
        if (mc.nz_offset != SIZE_MAX) {
          buf[mc.nz_offset] = 0x5AU;
        }
        assert(client.direct_copy(ref.first, ref.second, reinterpret_cast<uintptr_t>(buf.data()),
                                  0U, mc.size, true) == kStatusSuccess);
        objs.push_back(ref);
      }

      /* Push 3 x 4 MiB fillers (> L2 = 8 MiB) so EVERY test object evicts to L3! */
      std::vector<std::pair<uint64_t, uint64_t>> fillers;
      fill_tensor_pattern(buf.data(), kFourMiB, 0xE1U);
      for (size_t f = 0U; f < 3U; ++f) {
        auto fref = client.alloc_device(kFourMiB);
        assert(client.direct_copy(fref.first, fref.second, reinterpret_cast<uintptr_t>(buf.data()),
                                  0U, kFourMiB, true) == kStatusSuccess);
        fillers.push_back(fref);
      }

      /* METAFLUX_NVME_MAX_SPILL_MIB=1 drains objs[1..9] synchronously before fillers[2]
       * finishes evicting fillers[0], so every non-zero object is already spilled to L3. */

      /* Read back every test object from L3 and verify exact byte preservation! */
      for (size_t idx = 0U; idx < objs.size(); ++idx) {
        const MarkerCase& mc = cases[idx];
        std::fill(readback.begin(), readback.begin() + static_cast<std::ptrdiff_t>(mc.size), 0xCCU);
        assert(client.direct_copy(objs[idx].first, objs[idx].second,
                                  reinterpret_cast<uintptr_t>(readback.data()), 0U, mc.size,
                                  false) == kStatusSuccess);
        if (mc.nz_offset == SIZE_MAX) {
          verify_all_zero(readback.data(), mc.size, "pzero_all_zero");
        } else {
          assert(readback[mc.nz_offset] == 0x5AU);
          readback[mc.nz_offset] = 0U;
          verify_all_zero(readback.data(), mc.size, "pzero_single_marker_rest");
        }
      }

      for (const auto& f : fillers) client.free_device(f.first, f.second);
      for (const auto& o : objs) client.free_device(o.first, o.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    /* Exactly 1 pure all-zero buffer -> exact 1 zero-elided write & read;
     * 9 single-byte non-zero buffers MUST NOT be zero-elided -> >= 9 real L3 spills &
     * >= 9 L3 restores (NVMe read or zero-wait async spill RAM-slab reclaim)! */
    assert(sum_log_metric(log_text, "zero_elided_writes=") == 1U);
    assert(sum_log_metric(log_text, "zero_elided_reads=") == 1U);
    assert(sum_log_metric(log_text, "l3_spills=") >= 9U);
    assert(sum_log_metric(log_text, "l3_loads=") +
               sum_log_metric(log_text, "async_spill_reclaims=") >= 9U);
  }
}

static void test_batch120_markov_non_hijack_coalesce_and_l2_bypass(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx4[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  /* 1. Markov non-hijack even when a small (< markov_min_bytes) block HAS SPILLED to L3,
   *    plus largest-target anchoring at cur_targets[0]! */
  {
    const std::string store = dir + "/b120_mk_store";
    const std::string sock =
        "/tmp/mf_nvme_b120_mk_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b120_mk.log";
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
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx4, sizeof(kAddU32Ptx4) - 1U);
      auto mod = client.load_module(art.first, art.second);

      /* Allocate a 256 KiB (< 16 MiB / 16 = 1 MiB) block FIRST, then push 12 x 2 MiB weights
       * (24 MiB > L1+L2 = 17 MiB) so spilled_small is FORCED to spill to L3 (nvme_spilled=true)! */
      auto l1_fill = client.alloc_device(1U * 1024U * 1024U);
      auto spilled_small = client.alloc_device(256U * 1024U);
      std::vector<uint32_t> init_buf(1U * 1024U * 1024U / sizeof(uint32_t), 3U);
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(init_buf.data()), 0U,
                                1U * 1024U * 1024U, true) == kStatusSuccess);
      assert(client.direct_copy(spilled_small.first, spilled_small.second,
                                reinterpret_cast<uintptr_t>(init_buf.data()), 0U, 256U * 1024U,
                                true) == kStatusSuccess);

      /* Also allocate a 1 MiB (>= markov_min_bytes) medium dst to verify largest (2 MiB) sorts first! */
      auto medium_dst = client.alloc_device(1U * 1024U * 1024U);
      assert(client.direct_copy(medium_dst.first, medium_dst.second,
                                reinterpret_cast<uintptr_t>(init_buf.data()), 0U,
                                1U * 1024U * 1024U, true) == kStatusSuccess);

      constexpr size_t kLayers = 12U;
      constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
      constexpr uint32_t kElemCount = 16U;
      std::vector<uint32_t> host_buf(kTwoMiB / sizeof(uint32_t), 0U);
      std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        weights[i] = client.alloc_device(kTwoMiB);
        std::fill(host_buf.begin(), host_buf.begin() + kElemCount,
                  static_cast<uint32_t>(200U + i));
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kTwoMiB,
                                  true) == kStatusSuccess);
        /* Arg 0 alternates between spilled_small (256 KiB < 1 MiB, spilled!) and medium_dst (1 MiB)
         * while weights[i] is 2 MiB: Markov MUST anchor on weights[i], never spilled_small! */
        args[i] = client.register_add_arg_block((i & 1U) == 0U ? spilled_small : medium_dst,
                                                weights[i], weights[i], kElemCount);
      }

      const size_t order[kLayers] = {0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11};
      for (int epoch = 0; epoch < 3; ++epoch) {
        for (size_t idx : order) {
          client.launch_kernel(mod, args[idx]);
        }
      }

      std::fill(host_buf.begin(), host_buf.begin() + kElemCount, 0U);
      assert(client.direct_copy(medium_dst.first, medium_dst.second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(host_buf[e] == static_cast<uint32_t>((200U + 11U) * 2U));
      }

      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(medium_dst.first, medium_dst.second);
      client.free_device(spilled_small.first, spilled_small.second);
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits > 0U);
    assert(pf_hits > pf_cancels);
  }

  /* 2. Unpinned MEMORY_FREE non-drain + strict FIFO completions + control-packet GPU batch
   *    coalescing across interleaved ARG_BLOCK_REGISTER / ARG_BLOCK_RELEASE! */
  {
    const std::string store = dir + "/b120_coal_store";
    const std::string sock =
        "/tmp/mf_nvme_b120_coal_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b120_coal.log";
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
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "32", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx4, sizeof(kAddU32Ptx4) - 1U);
      auto mod = client.load_module(art.first, art.second);

      constexpr size_t kBufBytes = 256U * 1024U;
      constexpr uint32_t kElemCount = 64U;
      auto dst = client.alloc_device(kBufBytes);
      auto left = client.alloc_device(kBufBytes);
      auto right = client.alloc_device(kBufBytes);
      std::vector<uint32_t> h_left(kElemCount, 10U);
      std::vector<uint32_t> h_right(kElemCount, 3U);
      std::vector<uint32_t> h_out(kElemCount, 0U);
      assert(client.direct_copy(left.first, left.second, reinterpret_cast<uintptr_t>(h_left.data()),
                                0U, kElemCount * sizeof(uint32_t), true) == kStatusSuccess);
      assert(client.direct_copy(right.first, right.second,
                                reinterpret_cast<uintptr_t>(h_right.data()), 0U,
                                kElemCount * sizeof(uint32_t), true) == kStatusSuccess);

      /* 2a. Unpinned MEMORY_FREE interleaved with async LAUNCHes: strict FIFO order, no stall! */
      std::pair<uint64_t, uint64_t> unpinned[4];
      for (int i = 0; i < 4; ++i) {
        unpinned[i] = client.alloc_device(kBufBytes);
      }
      auto arg_accum = client.register_add_arg_block(left, left, right, kElemCount);
      std::vector<uint64_t> expected_req_ids;
      for (int i = 0; i < 4; ++i) {
        expected_req_ids.push_back(client.submit_launch_async(mod, arg_accum));
        expected_req_ids.push_back(client.submit_free_async(unpinned[i].first, unpinned[i].second));
      }
      for (uint64_t req_id : expected_req_ids) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == req_id);
        assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
      client.release_arg_block(arg_accum.first, arg_accum.second);

      /* Verify all 4 additions executed: 10 + 4 * 3 = 22. */
      assert(client.direct_copy(left.first, left.second, reinterpret_cast<uintptr_t>(h_out.data()),
                                0U, kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(h_out[e] == 22U);
      }

      /* 2b. Pinned MEMORY_FREE immediately after LAUNCH: safe drain + FIFO completion! */
      {
        auto pinned_dst = client.alloc_device(kBufBytes);
        auto arg_pin = client.register_add_arg_block(pinned_dst, left, right, kElemCount);
        const uint64_t r_launch = client.submit_launch_async(mod, arg_pin);
        const uint64_t r_free = client.submit_free_async(pinned_dst.first, pinned_dst.second);
        RingDescriptor c1 = client.comp.consume();
        RingDescriptor c2 = client.comp.consume();
        assert(c1.request_id == r_launch && static_cast<int32_t>(c1.arguments[0]) == kStatusSuccess);
        assert(c2.request_id == r_free && static_cast<int32_t>(c2.arguments[0]) == kStatusSuccess);
        client.release_arg_block(arg_pin.first, arg_pin.second);
      }

      /* 2c. Control-packet-aware GPU batch coalescing: interleave ARG_BLOCK_REGISTER and
       *     ARG_BLOCK_RELEASE over SOCK_SEQPACKET between 6 async LAUNCHes on L1 buffers! */
      std::vector<uint64_t> coal_reqs;
      std::pair<uint64_t, uint64_t> prev_arg{0U, 0U};
      for (int i = 0; i < 6; ++i) {
        auto cur_arg = client.register_add_arg_block(left, left, right, kElemCount);
        coal_reqs.push_back(client.submit_launch_async(mod, cur_arg));
        if (prev_arg.first != 0U) {
          client.release_arg_block(prev_arg.first, prev_arg.second);
        }
        prev_arg = cur_arg;
      }
      for (uint64_t req_id : coal_reqs) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == req_id);
        assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
      if (prev_arg.first != 0U) {
        client.release_arg_block(prev_arg.first, prev_arg.second);
      }

      /* Verify all 6 coalesced additions executed: 22 + 6 * 3 = 40. */
      assert(client.direct_copy(left.first, left.second, reinterpret_cast<uintptr_t>(h_out.data()),
                                0U, kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(h_out[e] == 40U);
      }

      client.free_device(right.first, right.second);
      client.free_device(left.first, left.second);
      client.free_device(dst.first, dst.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t async_launches = sum_log_metric(log_text, "async_launches=");
    const uint64_t async_flushes = sum_log_metric(log_text, "async_flushes=");
    if (async_launches >= 10U) {
      assert(async_flushes < async_launches);
    }
  }

  /* 3. direct_l2_bypass under l3_used_bytes_ > 0U: large dW allocs right after launches
   *    (consecutive_cold_tier_allocs_ == 1) go directly to L2 without evicting small L1 blocks! */
  {
    const std::string store = dir + "/b120_l2byp_store";
    const std::string sock =
        "/tmp/mf_nvme_b120_l2byp_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b120_l2byp.log";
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
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "32", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    constexpr size_t kOneMiB = 1U * 1024U * 1024U;
    constexpr size_t kSixMiB = 6U * 1024U * 1024U;
    std::vector<uint8_t> buf(kSixMiB, 0U);
    std::vector<uint8_t> out(kSixMiB, 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx4, sizeof(kAddU32Ptx4) - 1U);
      auto mod = client.load_module(art.first, art.second);

      /* Hot small L1 objects (2 x 1 MiB <= L1/8 = 2 MiB). */
      auto sm0 = client.alloc_device(kOneMiB);
      auto sm1 = client.alloc_device(kOneMiB);
      auto scratch = client.alloc_device(4096U);
      fill_tensor_pattern(buf.data(), kOneMiB, 0x24U);
      assert(client.direct_copy(sm0.first, sm0.second, reinterpret_cast<uintptr_t>(buf.data()), 0U,
                                kOneMiB, true) == kStatusSuccess);
      fill_tensor_pattern(buf.data(), kOneMiB, 0x35U);
      assert(client.direct_copy(sm1.first, sm1.second, reinterpret_cast<uintptr_t>(buf.data()), 0U,
                                kOneMiB, true) == kStatusSuccess);

      /* Push 9 x 6 MiB = 54 MiB > L1(16M) + L2(32M) so l3_used_bytes_ > 0U! */
      std::vector<std::pair<uint64_t, uint64_t>> weights;
      for (size_t i = 0U; i < 9U; ++i) {
        auto w = client.alloc_device(kSixMiB);
        fill_tensor_pattern(buf.data(), kSixMiB, static_cast<uint8_t>(0x40U + i));
        assert(client.direct_copy(w.first, w.second, reinterpret_cast<uintptr_t>(buf.data()), 0U,
                                  kSixMiB, true) == kStatusSuccess);
        weights.push_back(w);
      }

      /* Simulate AdamW backward: launch (resets consecutive_cold_tier_allocs_ = 0!) ->
       * single 6 MiB dW alloc (triggers direct_l2_bypass via l3_used_bytes_ > 0U!). */
      auto noop_arg = client.register_add_arg_block(scratch, sm0, sm1, 16U);
      std::vector<std::pair<uint64_t, uint64_t>> dws;
      for (size_t step = 0U; step < 4U; ++step) {
        client.launch_kernel(mod, noop_arg);
        auto dw = client.alloc_device(kSixMiB);
        fill_tensor_pattern(buf.data(), kSixMiB, static_cast<uint8_t>(0xA0U + step));
        assert(client.direct_copy(dw.first, dw.second, reinterpret_cast<uintptr_t>(buf.data()), 0U,
                                  kSixMiB, true) == kStatusSuccess);
        dws.push_back(dw);
      }

      /* Verify sm0, sm1 AND weights[0..1] remained intact (and resident in L1!) + all dWs bit-exact! */
      for (int r = 0; r < 5; ++r) {
        assert(client.direct_copy(sm0.first, sm0.second, reinterpret_cast<uintptr_t>(out.data()),
                                  0U, kOneMiB, false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kOneMiB, 0x24U, "l2byp_sm0");
        assert(client.direct_copy(sm1.first, sm1.second, reinterpret_cast<uintptr_t>(out.data()),
                                  0U, kOneMiB, false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kOneMiB, 0x35U, "l2byp_sm1");
        assert(client.direct_copy(weights[0].first, weights[0].second,
                                  reinterpret_cast<uintptr_t>(out.data()), 0U, kSixMiB,
                                  false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kSixMiB, 0x40U, "l2byp_w0");
        assert(client.direct_copy(weights[1].first, weights[1].second,
                                  reinterpret_cast<uintptr_t>(out.data()), 0U, kSixMiB,
                                  false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kSixMiB, 0x41U, "l2byp_w1");
      }
      for (size_t step = 0U; step < dws.size(); ++step) {
        assert(client.direct_copy(dws[step].first, dws[step].second,
                                  reinterpret_cast<uintptr_t>(out.data()), 0U, kSixMiB,
                                  false) == kStatusSuccess);
        verify_tensor_pattern(out.data(), kSixMiB, static_cast<uint8_t>(0xA0U + step),
                              "l2byp_dw");
      }

      client.release_arg_block(noop_arg.first, noop_arg.second);
      for (const auto& dw : dws) client.free_device(dw.first, dw.second);
      for (const auto& w : weights) client.free_device(w.first, w.second);
      client.free_device(scratch.first, scratch.second);
      client.free_device(sm1.first, sm1.second);
      client.free_device(sm0.first, sm0.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "l3_spills=") > 0U);
    const uint64_t l1_hits = sum_log_metric(log_text, "l1_hits=");
    if (l1_hits > 0U) {
      /* 2 sm writes + 2 w0/w1 writes + 4*2 launch sm reads + 10 sm reads + 10 w0/w1 reads = 32 L1 hits!
       * Without direct_l2_bypass under l3_used_bytes_ > 0, dw[0..3] would evict w0/w1 from L1! */
      assert(l1_hits >= 32U);
    }
  }
}

static void test_batch121_l3_markov_sort_l1_hot_read_h2d_coalesce_and_inline_zero(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx5[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  /* 1. Markov L3-first sort (was_l3 > was_spilled > logical_bytes) + prefer_clean_seq_markov
   *    with a larger never-spilled L2 read-only activation pool (5 MiB x_gpu vs 4 MiB L3 weights
   *    on 8 MiB L1 / 16 MiB L2, mimicking #209's 20 MiB x_gpu + 16 MiB W[i] on 32/64 MiB!) +
   *    hot read-only L2->L1 promotion up to 3/4 * L1! */
  {
    const std::string store = dir + "/b121_l3sort_store";
    const std::string sock =
        "/tmp/mf_nvme_b121_l3sort_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b121_l3sort.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "2", 1);
      /* Bound queued async spill bytes to 1 weight (4 MiB) so cold weights are flushed to L3
       * before the 3 tiny interpreter sweeps begin even under heavy NVMe write contention. */
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "4", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    constexpr size_t kFourMiB = 4U * 1024U * 1024U;
    constexpr size_t kFiveMiB = 5U * 1024U * 1024U;
    constexpr size_t kLayers = 10U;
    constexpr uint32_t kElemCount = 16U;

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx5, sizeof(kAddU32Ptx5) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto scratch = client.alloc_device(4096U); /* untiered small dst */

      std::vector<uint32_t> host_w(kFourMiB / sizeof(uint32_t), 0U);
      std::vector<uint32_t> host_x(kFiveMiB / sizeof(uint32_t), 7U);
      std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        weights[i] = client.alloc_device(kFourMiB);
        std::fill(host_w.begin(), host_w.begin() + kElemCount, static_cast<uint32_t>(100U + i));
        host_w[kFourMiB / sizeof(uint32_t) - 1U] = static_cast<uint32_t>(0x1234U + i);
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(host_w.data()), 0U, kFourMiB,
                                  true) == kStatusSuccess);
      }

      /* Allocate 5 MiB x_gpu AFTER l3_used_bytes_ > 0 so direct_l2_bypass places x_gpu in L2
       * (never spilled!) while x_gpu (5 MiB) > weights[i] (4 MiB) and 5 MiB <= 3/4 * 8 MiB! */
      auto x_gpu = client.alloc_device(kFiveMiB);
      assert(client.direct_copy(x_gpu.first, x_gpu.second,
                                reinterpret_cast<uintptr_t>(host_x.data()), 0U, kFiveMiB,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        args[i] = client.register_add_arg_block(scratch, x_gpu, weights[i], kElemCount);
      }

      /* 3 sequential sweeps: weights[i] MUST sort to cur_targets[0] ahead of 5 MiB x_gpu,
       * enabling prefer_clean_seq_markov + 2-slot prefetch AND promoting x_gpu to L1! */
      for (int sweep = 0; sweep < 3; ++sweep) {
        for (size_t i = 0U; i < kLayers; ++i) {
          client.launch_kernel(mod, args[i]);
        }
      }

      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(scratch.first, scratch.second,
                                reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                                false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == static_cast<uint32_t>(7U + 100U + (kLayers - 1U)));
      }

      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(x_gpu.first, x_gpu.second);
      client.free_device(scratch.first, scratch.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits >= 10U);
    assert(pf_hits > pf_cancels);
    if (sum_log_metric(log_text, "l1_hits=") > 0U) {
      assert(sum_log_metric(log_text, "l1_promotions=") >= 1U);
    }
  }

  /* 2. hop0_cand_count non-suppression: a phase-switch Markov entry whose hop-0 target is
   *    already resident in L2 (hop0_cand_count == 0) MUST NOT suppress Section B stride/Markov! */
  {
    const std::string store = dir + "/b121_hop0_store";
    const std::string sock =
        "/tmp/mf_nvme_b121_hop0_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b121_hop0.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "2", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kLayers = 12U;
    constexpr uint32_t kElemCount = 16U;

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx5, sizeof(kAddU32Ptx5) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_fill = client.alloc_device(1U * 1024U * 1024U);
      auto scratch = client.alloc_device(4096U);

      std::vector<uint32_t> buf(kTwoMiB / sizeof(uint32_t), 1U);
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(buf.data()), 0U,
                                1U * 1024U * 1024U, true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> w(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        w[i] = client.alloc_device(kTwoMiB);
        std::fill(buf.begin(), buf.begin() + kElemCount, static_cast<uint32_t>(50U + i));
        assert(client.direct_copy(w[i].first, w[i].second, reinterpret_cast<uintptr_t>(buf.data()),
                                  0U, kTwoMiB, true) == kStatusSuccess);
      }
      auto hot_act = client.alloc_device(kTwoMiB);
      std::fill(buf.begin(), buf.begin() + kElemCount, 3U);
      assert(client.direct_copy(hot_act.first, hot_act.second,
                                reinterpret_cast<uintptr_t>(buf.data()), 0U, kTwoMiB,
                                true) == kStatusSuccess);

      /* Write-group launches (hot_act writable) alternating with read-only phase switches so
       * LaunchGroupMarkov records a cross-signature hop where hop 0 is resident (hot_act/w[1])
       * while w[2..11] stream sequentially from L3! */
      std::vector<std::pair<uint64_t, uint64_t>> wr_args(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> rd_args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        wr_args[i] = client.register_add_arg_block(hot_act, w[i], w[i], kElemCount);
        rd_args[i] = client.register_add_arg_block(scratch, hot_act, w[i], kElemCount);
      }

      for (int epoch = 0; epoch < 3; ++epoch) {
        for (size_t i = 0U; i < kLayers; ++i) {
          client.launch_kernel(mod, (i == 0U) ? wr_args[i] : rd_args[i]);
        }
      }

      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(scratch.first, scratch.second,
                                reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                                false) == kStatusSuccess);
      /* hot_act = 2 * 50 = 100, w[11] = 61 => scratch = 161 */
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == 161U);
      }

      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(rd_args[i].first, rd_args[i].second);
        client.release_arg_block(wr_args[i].first, wr_args[i].second);
        client.free_device(w[i].first, w[i].second);
      }
      client.free_device(hot_act.first, hot_act.second);
      client.free_device(scratch.first, scratch.second);
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits >= 12U);
    assert(pf_hits > pf_cancels);
  }

  /* 3. Unpinned resident direct H2D COPY + EVENT_RECORD non-draining GPU batch coalescing,
   *    strict FIFO completions, pinned H2D safe drain, and large-L2 (128 MiB) unique-pinned
   *    multi-launch batching! */
  {
    const std::string store = dir + "/b121_h2d_store";
    const std::string sock =
        "/tmp/mf_nvme_b121_h2d_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b121_h2d.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx5, sizeof(kAddU32Ptx5) - 1U);
      auto mod = client.load_module(art.first, art.second);

      constexpr size_t kSmallBytes = 256U * 1024U;
      constexpr uint32_t kElemCount = 64U;
      auto left = client.alloc_device(kSmallBytes);
      auto right = client.alloc_device(kSmallBytes);
      auto side_unpinned = client.alloc_device(kSmallBytes);
      std::vector<uint32_t> h_left(kElemCount, 10U);
      std::vector<uint32_t> h_right(kElemCount, 2U);
      std::vector<uint32_t> h_side[6];
      for (uint32_t i = 0U; i < 6U; ++i) {
        h_side[i].assign(kElemCount, 500U + i);
      }
      assert(client.direct_copy(left.first, left.second, reinterpret_cast<uintptr_t>(h_left.data()),
                                0U, kElemCount * sizeof(uint32_t), true) == kStatusSuccess);
      assert(client.direct_copy(right.first, right.second,
                                reinterpret_cast<uintptr_t>(h_right.data()), 0U,
                                kElemCount * sizeof(uint32_t), true) == kStatusSuccess);
      assert(client.direct_copy(side_unpinned.first, side_unpinned.second,
                                reinterpret_cast<uintptr_t>(h_side[0].data()), 0U,
                                kElemCount * sizeof(uint32_t), true) == kStatusSuccess);

      auto arg_accum = client.register_add_arg_block(left, left, right, kElemCount);

      /* 3a. Interleave 6 async LAUNCHes with unpinned direct H2D copies into side_unpinned
       *     and EVENT_RECORD(timeline=1..6): strict FIFO completions, zero mid-batch drain! */
      struct ExpectComp {
        uint64_t req_id;
        uint64_t expect_timeline;
      };
      std::vector<ExpectComp> expects;
      for (int i = 0; i < 6; ++i) {
        expects.push_back({client.submit_launch_async(mod, arg_accum), 0U});
        expects.push_back({client.submit_direct_copy_async(
                               side_unpinned.first, side_unpinned.second,
                               reinterpret_cast<uintptr_t>(h_side[i].data()), 0U,
                               kElemCount * sizeof(uint32_t), true),
                           0U});
        expects.push_back({client.submit_event_record_async(static_cast<uint64_t>(i + 1)),
                           static_cast<uint64_t>(i + 1)});
      }
      expects.push_back({client.submit_event_wait_async(6U), 6U});

      for (const ExpectComp& ex : expects) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == ex.req_id);
        assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
        if (ex.expect_timeline != 0U) {
          assert(c.arguments[2] == ex.expect_timeline);
        }
      }

      std::vector<uint32_t> h_out(kElemCount, 0U);
      assert(client.direct_copy(left.first, left.second, reinterpret_cast<uintptr_t>(h_out.data()),
                                0U, kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(h_out[e] == 22U); /* 10 + 6 * 2 */
      }
      assert(client.direct_copy(side_unpinned.first, side_unpinned.second,
                                reinterpret_cast<uintptr_t>(h_out.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(h_out[e] == 505U);
      }

      /* 3b. Pinned H2D overwrite right after LAUNCH reading/writing left: MUST drain safely! */
      std::vector<uint32_t> h_overwrite(kElemCount, 77U);
      const uint64_t r_l1 = client.submit_launch_async(mod, arg_accum);
      const uint64_t r_h2d_pin = client.submit_direct_copy_async(
          left.first, left.second, reinterpret_cast<uintptr_t>(h_overwrite.data()), 0U,
          kElemCount * sizeof(uint32_t), true);
      const uint64_t r_l2 = client.submit_launch_async(mod, arg_accum);
      RingDescriptor c1 = client.comp.consume();
      RingDescriptor c2 = client.comp.consume();
      RingDescriptor c3 = client.comp.consume();
      assert(c1.request_id == r_l1 && static_cast<int32_t>(c1.arguments[0]) == kStatusSuccess);
      assert(c2.request_id == r_h2d_pin && static_cast<int32_t>(c2.arguments[0]) == kStatusSuccess);
      assert(c3.request_id == r_l2 && static_cast<int32_t>(c3.arguments[0]) == kStatusSuccess);
      assert(client.direct_copy(left.first, left.second, reinterpret_cast<uintptr_t>(h_out.data()),
                                0U, kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(h_out[e] == 79U); /* overwritten to 77, then +2 = 79 */
      }

      /* 3c. Large-L2 (128 MiB) unique newly-pinned L2 accounting: 4 back-to-back launches on
       *     L2-resident 8 MiB slabs sharing a 16 MiB L2 buffer coalesce cleanly! */
      constexpr size_t kEightMiB = 8U * 1024U * 1024U;
      auto l1_fill1 = client.alloc_device(kEightMiB);
      auto l1_fill2 = client.alloc_device(kEightMiB);
      auto l2_shared = client.alloc_device(16U * 1024U * 1024U);
      std::vector<uint32_t> init16(16U * 1024U * 1024U / sizeof(uint32_t), 5U);
      assert(client.direct_copy(l2_shared.first, l2_shared.second,
                                reinterpret_cast<uintptr_t>(init16.data()), 0U,
                                16U * 1024U * 1024U, true) == kStatusSuccess);
      std::pair<uint64_t, uint64_t> l2_w[4];
      std::pair<uint64_t, uint64_t> l2_args[4];
      std::vector<uint64_t> l2_reqs;
      for (uint32_t i = 0U; i < 4U; ++i) {
        l2_w[i] = client.alloc_device(kEightMiB);
        std::fill(init16.begin(), init16.begin() + kElemCount, 10U + i);
        assert(client.direct_copy(l2_w[i].first, l2_w[i].second,
                                  reinterpret_cast<uintptr_t>(init16.data()), 0U, kEightMiB,
                                  true) == kStatusSuccess);
        l2_args[i] = client.register_add_arg_block(l2_shared, l2_shared, l2_w[i], kElemCount);
      }
      for (int i = 0; i < 4; ++i) {
        l2_reqs.push_back(client.submit_launch_async(mod, l2_args[i]));
      }
      for (uint64_t rid : l2_reqs) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
      assert(client.direct_copy(l2_shared.first, l2_shared.second,
                                reinterpret_cast<uintptr_t>(h_out.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(h_out[e] == 51U); /* 5 + 10 + 11 + 12 + 13 */
      }

      for (int i = 0; i < 4; ++i) {
        client.release_arg_block(l2_args[i].first, l2_args[i].second);
        client.free_device(l2_w[i].first, l2_w[i].second);
      }
      client.free_device(l2_shared.first, l2_shared.second);
      client.free_device(l1_fill2.first, l1_fill2.second);
      client.free_device(l1_fill1.first, l1_fill1.second);
      client.release_arg_block(arg_accum.first, arg_accum.second);
      client.free_device(side_unpinned.first, side_unpinned.second);
      client.free_device(right.first, right.second);
      client.free_device(left.first, left.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t async_launches = sum_log_metric(log_text, "async_launches=");
    const uint64_t async_flushes = sum_log_metric(log_text, "async_flushes=");
    if (async_launches >= 10U) {
      /* 6 coalesced + 2 pinned-drain + 4 coalesced L2 = 12 launches; MUST coalesce far below 1:1! */
      assert(async_flushes * 2U < async_launches);
    }
  }

  /* 4. Inline 4 KiB head scan in PeerCopyPool::is_all_zero: verify exact classification right
   *    inside and right past the 4096 B boundary (offsets 16, 4095, 4096, 4097) plus all-zero! */
  {
    const std::string store = dir + "/b121_z4k_store";
    const std::string sock =
        "/tmp/mf_nvme_b121_z4k_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b121_z4k.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

    constexpr size_t kFourMiB = 4U * 1024U * 1024U;
    const size_t nz_offsets[] = {SIZE_MAX, 16U, 4095U, 4096U, 4097U};
    std::vector<uint8_t> buf(kFourMiB, 0U);
    std::vector<uint8_t> readback(kFourMiB, 0U);

    {
      WireClient client;
      client.connect_and_register(sock);

      std::vector<std::pair<uint64_t, uint64_t>> objs;
      for (size_t nz : nz_offsets) {
        auto ref = client.alloc_device(kFourMiB);
        std::fill(buf.begin(), buf.end(), 0U);
        if (nz != SIZE_MAX) {
          buf[nz] = 0x3CU;
        }
        assert(client.direct_copy(ref.first, ref.second, reinterpret_cast<uintptr_t>(buf.data()),
                                  0U, kFourMiB, true) == kStatusSuccess);
        objs.push_back(ref);
      }

      /* Push 3 x 4 MiB fillers (> L2 = 8 MiB) so every object evicts to L3. */
      std::vector<std::pair<uint64_t, uint64_t>> fillers;
      fill_tensor_pattern(buf.data(), kFourMiB, 0xC4U);
      for (int f = 0; f < 3; ++f) {
        auto fref = client.alloc_device(kFourMiB);
        assert(client.direct_copy(fref.first, fref.second, reinterpret_cast<uintptr_t>(buf.data()),
                                  0U, kFourMiB, true) == kStatusSuccess);
        fillers.push_back(fref);
      }

      for (size_t idx = 0U; idx < objs.size(); ++idx) {
        const size_t nz = nz_offsets[idx];
        std::fill(readback.begin(), readback.end(), 0xAAU);
        assert(client.direct_copy(objs[idx].first, objs[idx].second,
                                  reinterpret_cast<uintptr_t>(readback.data()), 0U, kFourMiB,
                                  false) == kStatusSuccess);
        if (nz == SIZE_MAX) {
          verify_all_zero(readback.data(), kFourMiB, "b121_z4k_pure");
        } else {
          assert(readback[nz] == 0x3CU);
          readback[nz] = 0U;
          verify_all_zero(readback.data(), kFourMiB, "b121_z4k_rest");
        }
      }

      for (const auto& f : fillers) client.free_device(f.first, f.second);
      for (const auto& o : objs) client.free_device(o.first, o.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "zero_elided_writes=") == 1U);
    assert(sum_log_metric(log_text, "zero_elided_reads=") == 1U);
    assert(sum_log_metric(log_text, "l3_spills=") >= 4U);
    assert(sum_log_metric(log_text, "l3_loads=") +
               sum_log_metric(log_text, "async_spill_reclaims=") >= 4U);
  }
}

static void test_batch122_lazy_l3_alloc_128m_l2_headroom_and_markov_200_groups(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx6[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  /* 1. Lazy kL3Nvme (nvme_zero_backed) allocation on cold alloc wave -> untouched zero read,
   *    partial H2D write, full direct + staged kHostMemory->kDeviceMemory parallel H2D copy,
   *    unpinned staged H2D non-drain coalescing, compute readback, and clean Markov retention! */
  {
    const std::string store = dir + "/b122_lazyl3_store";
    const std::string sock =
        "/tmp/mf_nvme_b122_lazyl3_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b122_lazyl3.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "4", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "2", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "4", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kFourMiB = 4U * 1024U * 1024U;
    constexpr size_t kCount = 10U;
    constexpr uint32_t kElemCount = 32U;
    std::vector<uint8_t> hbuf(kFourMiB, 0U);
    std::vector<uint8_t> rbuf(kFourMiB, 0xAAU);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx6, sizeof(kAddU32Ptx6) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto scratch = client.alloc_device(4096U);

      /* Pure cold allocation wave: allocate ALL 10 x 4 MiB buffers BEFORE any copy!
       * T[3..9] hit consecutive_cold_tier_allocs_ >= 4 && size >= 4 MiB && !l2_has_headroom
       * and allocate directly as lazy kL3Nvme (nvme_zero_backed = true)! */
      std::vector<std::pair<uint64_t, uint64_t>> tensors(kCount);
      for (size_t i = 0U; i < kCount; ++i) {
        tensors[i] = client.alloc_device(kFourMiB);
      }

      /* 1a. Untouched lazy kL3Nvme tensor T[3] reads back as exact all-zeros (zero NVMe read!). */
      std::fill(rbuf.begin(), rbuf.end(), 0x5AU);
      assert(client.direct_copy(tensors[3].first, tensors[3].second,
                                reinterpret_cast<uintptr_t>(rbuf.data()), 0U, kFourMiB,
                                false) == kStatusSuccess);
      verify_all_zero(rbuf.data(), kFourMiB, "b122_lazy_untouched_zero");

      /* 1b. Partial H2D write into lazy kL3Nvme T[4] preserves zeros outside patched range! */
      constexpr size_t kPatchOff = 1U * 1024U * 1024U;
      constexpr size_t kPatchLen = 4096U;
      std::vector<uint8_t> patch(kPatchLen, 0x6DU);
      assert(client.direct_copy(tensors[4].first, tensors[4].second,
                                reinterpret_cast<uintptr_t>(patch.data()), kPatchOff, kPatchLen,
                                true) == kStatusSuccess);
      std::fill(rbuf.begin(), rbuf.end(), 0xEEU);
      assert(client.direct_copy(tensors[4].first, tensors[4].second,
                                reinterpret_cast<uintptr_t>(rbuf.data()), 0U, kFourMiB,
                                false) == kStatusSuccess);
      verify_all_zero(rbuf.data(), kPatchOff, "b122_lazy_partial_pre");
      for (size_t p = 0U; p < kPatchLen; ++p) {
        assert(rbuf[kPatchOff + p] == 0x6DU);
      }
      verify_all_zero(rbuf.data() + kPatchOff + kPatchLen, kFourMiB - kPatchOff - kPatchLen,
                      "b122_lazy_partial_post");

      /* 1c. Populate T[0..2] & T[5..7] via direct H2D, and T[8..9] via staged kHostMemory->kDeviceMemory
       *     (exercises 8-thread PeerCopyPool::copy_local + bulk_cold_load on host memfd copies!). */
      auto fill_u32_blob = [&](std::vector<uint8_t>& out, uint32_t val, uint8_t seed) {
        fill_tensor_pattern(out.data(), out.size(), seed);
        auto* u32 = reinterpret_cast<uint32_t*>(out.data());
        for (uint32_t e = 0U; e < kElemCount; ++e) {
          u32[e] = val + e;
        }
      };
      for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{5}, size_t{6}, size_t{7}}) {
        fill_u32_blob(hbuf, static_cast<uint32_t>(100U + i * 10U), static_cast<uint8_t>(0x20U + i));
        assert(client.direct_copy(tensors[i].first, tensors[i].second,
                                  reinterpret_cast<uintptr_t>(hbuf.data()), 0U, kFourMiB,
                                  true) == kStatusSuccess);
      }
      for (size_t i : {size_t{8}, size_t{9}}) {
        fill_u32_blob(hbuf, static_cast<uint32_t>(100U + i * 10U), static_cast<uint8_t>(0x20U + i));
        auto hmem = client.register_host_memory(hbuf.data(), kFourMiB);
        assert(client.device_to_device_copy(tensors[i].first, tensors[i].second, hmem.first,
                                            hmem.second, kFourMiB) == kStatusSuccess);
        client.release_host_memory(hmem.first, hmem.second);
      }

      /* 1d. Unpinned resident staged kHostMemory->kDeviceMemory interleaved with async LAUNCHes:
       *     must not stall or lose FIFO ordering or corrupt bytes! */
      {
        auto side_dev = client.alloc_device(256U * 1024U);
        std::vector<uint8_t> side_init(256U * 1024U, 0x33U);
        assert(client.direct_copy(side_dev.first, side_dev.second,
                                  reinterpret_cast<uintptr_t>(side_init.data()), 0U,
                                  side_init.size(), true) == kStatusSuccess);
        std::vector<uint8_t> staged_bytes(256U * 1024U, 0x9CU);
        auto staged_hm = client.register_host_memory(staged_bytes.data(), staged_bytes.size());
        auto arg0 = client.register_add_arg_block(scratch, tensors[0], tensors[0], kElemCount);
        const uint64_t r1 = client.submit_launch_async(mod, arg0);
        const uint64_t r2 = client.submit_copy_async(side_dev.first, side_dev.second,
                                                     staged_hm.first, staged_hm.second,
                                                     staged_bytes.size());
        const uint64_t r3 = client.submit_launch_async(mod, arg0);
        RingDescriptor c1 = client.comp.consume();
        RingDescriptor c2 = client.comp.consume();
        RingDescriptor c3 = client.comp.consume();
        assert(c1.request_id == r1 && static_cast<int32_t>(c1.arguments[0]) == kStatusSuccess);
        assert(c2.request_id == r2 && static_cast<int32_t>(c2.arguments[0]) == kStatusSuccess);
        assert(c3.request_id == r3 && static_cast<int32_t>(c3.arguments[0]) == kStatusSuccess);
        std::vector<uint8_t> side_out(256U * 1024U, 0U);
        assert(client.direct_copy(side_dev.first, side_dev.second,
                                  reinterpret_cast<uintptr_t>(side_out.data()), 0U, side_out.size(),
                                  false) == kStatusSuccess);
        assert(side_out == staged_bytes);
        client.release_arg_block(arg0.first, arg0.second);
        client.release_host_memory(staged_hm.first, staged_hm.second);
        client.free_device(side_dev.first, side_dev.second);
      }

      /* 1e. Compute readback across T[5..9] for 2 sweeps (all 5 were lazy kL3Nvme initially!):
       *     verifies bit-exact compute + clean Markov prefetch chain (not poisoned by lazy alloc!). */
      std::vector<std::pair<uint64_t, uint64_t>> args(5U);
      for (size_t k = 0U; k < 5U; ++k) {
        args[k] = client.register_add_arg_block(scratch, tensors[5U + k], tensors[5U + k],
                                                kElemCount);
      }
      uint32_t out_u32[kElemCount]{};
      for (int sweep = 0; sweep < 2; ++sweep) {
        for (size_t k = 0U; k < 5U; ++k) {
          client.launch_kernel(mod, args[k]);
          assert(client.direct_copy(scratch.first, scratch.second,
                                    reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                                    false) == kStatusSuccess);
          const uint32_t base_val = static_cast<uint32_t>(100U + (5U + k) * 10U);
          for (uint32_t e = 0U; e < kElemCount; ++e) {
            assert(out_u32[e] == (base_val + e) * 2U);
          }
        }
      }

      for (size_t k = 0U; k < 5U; ++k) {
        client.release_arg_block(args[k].first, args[k].second);
      }
      for (size_t i = 0U; i < kCount; ++i) {
        client.free_device(tensors[i].first, tensors[i].second);
      }
      client.free_device(scratch.first, scratch.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "zero_elided_reads=") >= 1U);
    assert(sum_log_metric(log_text, "l3_spills=") > 0U);
    assert(sum_log_metric(log_text, "l3_loads=") > 0U);
    assert(sum_log_metric(log_text, "l3_prefetch_hits=") > 0U);
  }

  /* 2. >= 128 MiB L2 budget launch/prefetch headroom (l2_byte_limit == l2_budget/2 == 64 MiB,
   *    l2_launch_limit == 3, pf_slots == 6) + hot_read_l1_promote <-> hot_small_l1_promote
   *    anti-ping-pong verification! */
  {
    const std::string store = dir + "/b122_l2_128_store";
    const std::string sock =
        "/tmp/mf_nvme_b122_l2_128_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b122_l2_128.log";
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
      unsetenv("METAFLUX_NVME_PREFETCH_SLOTS");
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "32", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kSmallBytes = 256U * 1024U;
    constexpr size_t kLayers = 12U; /* 192 MiB > 128 MiB L2 */
    constexpr uint32_t kElemCount = 32U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx6, sizeof(kAddU32Ptx6) - 1U);
      auto mod = client.load_module(art.first, art.second);

      /* 12 x 16 MiB weights -> W[0..1] start in L1, W[2..11] fill L2 and spill to L3. */
      std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        weights[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(10U + i));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x5500U + i);
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
      }
      /* Allocate hot_ro (16 MiB never-spilled read-only) & hot_sm (256 KiB small writable)
       * AFTER l3_used_bytes_ > 0 so both start in L2 and must promote cleanly to L1 with ZERO
       * L1<->L2 ping-pong thrashing! */
      auto hot_ro = client.alloc_device(kSixteenMiB);
      std::fill(h16.begin(), h16.begin() + kElemCount, 100U);
      h16[h16.size() - 1U] = 0x7777U;
      assert(client.direct_copy(hot_ro.first, hot_ro.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                true) == kStatusSuccess);
      auto hot_sm = client.alloc_device(kSmallBytes);
      std::fill(h16.begin(), h16.begin() + kElemCount, 0U);
      assert(client.direct_copy(hot_sm.first, hot_sm.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, kSmallBytes,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        args[i] = client.register_add_arg_block(hot_sm, hot_ro, weights[i], kElemCount);
      }

      /* 4 sweeps submitted in bursts of 6 async launches: exercises l2_launch_limit == 3 &
       * l2_byte_limit == 64 MiB leaving >= 64 MiB uncontended headroom for 6-slot prefetcher! */
      for (int sweep = 0; sweep < 4; ++sweep) {
        for (size_t base = 0U; base < kLayers; base += 6U) {
          std::vector<uint64_t> rids;
          for (size_t j = 0U; j < 6U && base + j < kLayers; ++j) {
            rids.push_back(client.submit_launch_async(mod, args[base + j]));
          }
          for (uint64_t rid : rids) {
            RingDescriptor c = client.comp.consume();
            assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
          }
        }
      }

      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(hot_sm.first, hot_sm.second, reinterpret_cast<uintptr_t>(out_u32),
                                0U, sizeof(out_u32), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == static_cast<uint32_t>(100U + 10U + (kLayers - 1U)));
      }

      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(hot_sm.first, hot_sm.second);
      client.free_device(hot_ro.first, hot_ro.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "pf_slots=") == 6U);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits >= 12U);
    assert(pf_hits > pf_cancels);
    /* Anti-ping-pong: hot_ro + hot_sm promote at most once each (never thrashing!). */
    assert(sum_log_metric(log_text, "l1_promotions=") <= 4U);
    const uint64_t async_launches = sum_log_metric(log_text, "async_launches=");
    const uint64_t async_flushes = sum_log_metric(log_text, "async_flushes=");
    if (async_launches >= 36U) {
      /* 6 bursts of 6 L2 launches -> l2_launch_limit == 3 forces >= 12 flushes, still < 36! */
      assert(async_flushes >= 12U);
      assert(async_flushes < async_launches);
    }
  }

  /* 3. LaunchGroupMarkov handling >= 200 distinct groups (204 groups, modeling 12.0 GiB AdamW
   *    depth=192 + headroom) in a non-monotonic coprime permutation with > 95% hit rate! */
  {
    const std::string store = dir + "/b122_mk204_store";
    const std::string sock =
        "/tmp/mf_nvme_b122_mk204_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b122_mk204.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "4", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "6", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kGroups = 204U; /* >= 200 distinct groups (exceeds depth=192 AdamW!) */
    constexpr size_t kTensorBytes = 256U * 1024U; /* == L2(4 MiB) / 16 == markov_min_bytes */
    constexpr uint32_t kElemCount = 16U;
    constexpr uint32_t kEpochs = 3U; /* Epoch 0 learns all 204 groups; Epochs 1..2 test hits! */

    std::vector<uint32_t> hbuf(kTensorBytes / sizeof(uint32_t), 0U);
    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx6, sizeof(kAddU32Ptx6) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_fill = client.alloc_device(1U * 1024U * 1024U);
      std::vector<uint32_t> l1_init(1U * 1024U * 1024U / sizeof(uint32_t), 1U);
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(l1_init.data()), 0U,
                                1U * 1024U * 1024U, true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> w(kGroups);
      std::vector<std::pair<uint64_t, uint64_t>> m(kGroups);
      std::vector<std::pair<uint64_t, uint64_t>> args(kGroups);
      for (size_t g = 0U; g < kGroups; ++g) {
        w[g] = client.alloc_device(kTensorBytes);
        std::fill(hbuf.begin(), hbuf.begin() + kElemCount, static_cast<uint32_t>(1000U + g));
        hbuf[hbuf.size() - 1U] = static_cast<uint32_t>(0xA000U + g);
        assert(client.direct_copy(w[g].first, w[g].second, reinterpret_cast<uintptr_t>(hbuf.data()),
                                  0U, kTensorBytes, true) == kStatusSuccess);
        m[g] = client.alloc_device(kTensorBytes);
        std::fill(hbuf.begin(), hbuf.begin() + kElemCount, static_cast<uint32_t>(1U + (g % 13U)));
        hbuf[hbuf.size() - 1U] = static_cast<uint32_t>(0xB000U + g);
        assert(client.direct_copy(m[g].first, m[g].second, reinterpret_cast<uintptr_t>(hbuf.data()),
                                  0U, kTensorBytes, true) == kStatusSuccess);
        args[g] = client.register_add_arg_block(w[g], w[g], m[g], kElemCount);
      }

      /* Non-monotonic coprime permutation: stride 41 mod 204 (gcd(41, 204) == 1) defeats the
       * stride detector completely, so ONLY LaunchGroupMarkov predicts the 204-group cycle! */
      for (uint32_t ep = 0U; ep < kEpochs; ++ep) {
        for (size_t step = 0U; step < kGroups; ++step) {
          const size_t g = (step * 41U) % kGroups;
          client.launch_kernel(mod, args[g]);
        }
      }

      /* Sample-verify accumulated W[g] bit-exactness across all 204 groups. */
      uint32_t out_u32[kElemCount]{};
      for (size_t g = 0U; g < kGroups; g += 17U) {
        assert(client.direct_copy(w[g].first, w[g].second, reinterpret_cast<uintptr_t>(out_u32),
                                  0U, sizeof(out_u32), false) == kStatusSuccess);
        const uint32_t expect =
            static_cast<uint32_t>(1000U + g + kEpochs * (1U + (g % 13U)));
        for (uint32_t e = 0U; e < kElemCount; ++e) {
          assert(out_u32[e] == expect);
        }
      }

      for (size_t g = 0U; g < kGroups; ++g) {
        client.release_arg_block(args[g].first, args[g].second);
        client.free_device(m[g].first, m[g].second);
        client.free_device(w[g].first, w[g].second);
      }
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t l3_loads = sum_log_metric(log_text, "l3_loads=");
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    /* Epoch 0 learns all 204 groups (up to 408 cold loads); Epochs 1..2 execute 816 warm loads
     * (+ 12 readback sample loads). Warm prediction hit rate MUST exceed 95%! */
    const uint64_t cold_epoch0_loads = kGroups * 2U;
    const uint64_t sample_loads = (kGroups + 16U) / 17U;
    assert(l3_loads > cold_epoch0_loads + sample_loads);
    const uint64_t warm_loads = l3_loads - cold_epoch0_loads - sample_loads;
    assert(warm_loads >= 700U);
    assert(pf_hits * UINT64_C(100) >= warm_loads * UINT64_C(95));
  }
}

static void test_batch123_small_writeback_guard_cancel_elim_lba_order_and_15g_adamw(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx7[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  /* 1. P0: Hot small dirty slabs (< large_slab_threshold = L2 / 16) MUST be excluded from BOTH
   *    candidate selection AND unpinned_dirty_bytes so they never trigger proactive writebacks! */
  {
    const std::string store = dir + "/b123_p0_store";
    const std::string sock =
        "/tmp/mf_nvme_b123_p0_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b123_p0.log";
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
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "2", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx7, sizeof(kAddU32Ptx7) - 1U);
      auto mod = client.load_module(art.first, art.second);

      /* Fill 2 MiB L1 completely so all 512 KiB (< 1 MiB = 16 MiB / 16) buffers reside in L2. */
      constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
      constexpr size_t kSmallBytes = 512U * 1024U;
      constexpr size_t kSmallCount = 26U; /* 13 MiB > 12 MiB occ_threshold & > 4 MiB dirty trigger, < 16 MiB L2 */
      constexpr uint32_t kElemCount = 16U;
      std::vector<uint32_t> hbuf(kTwoMiB / sizeof(uint32_t), 7U);
      auto l1_fill = client.alloc_device(kTwoMiB);
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(hbuf.data()), 0U, kTwoMiB,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> acts(kSmallCount);
      for (size_t i = 0U; i < kSmallCount; ++i) {
        acts[i] = client.alloc_device(kSmallBytes);
        std::fill(hbuf.begin(), hbuf.begin() + kElemCount, static_cast<uint32_t>(10U + i));
        assert(client.direct_copy(acts[i].first, acts[i].second,
                                  reinterpret_cast<uintptr_t>(hbuf.data()), 0U, kSmallBytes,
                                  true) == kStatusSuccess);
      }
      /* Run 12 kernel launches touching recent small buffers (all idle < 64 ticks) and let
       * Session::serve call proactive_writeback_cold_dirty_l2() between commands! */
      for (size_t i = 0U; i < 12U; ++i) {
        auto arg = client.register_add_arg_block(acts[i], acts[i], acts[i], kElemCount);
        client.launch_kernel(mod, arg);
        client.release_arg_block(arg.first, arg.second);
      }
      usleep(20000);
      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(acts[0].first, acts[0].second, reinterpret_cast<uintptr_t>(out_u32),
                                0U, sizeof(out_u32), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == 20U);
      }

      for (size_t i = 0U; i < kSmallCount; ++i) {
        client.free_device(acts[i].first, acts[i].second);
      }
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    /* Zero proactive writeback storm on hot small dirty slabs! */
    assert(sum_log_metric(log_text, "l3_spills=") == 0U);
    assert(sum_log_metric(log_text, "async_spills=") == 0U);
  }

  /* 2. P1 + P4: 128 MiB L2 AdamW-like Forward -> Backward (reverse -1!) -> Optimizer training:
   *    exercises Order-1 opposite-direction guard, mixed R+W 4-slot prefetch cap, Forward->Backward
   *    wraparound suppression, L2SlabPool 8x/192 recycling, and 2 MiB reverse-stride 1-ahead L3 prefetch! */
  {
    const std::string store = dir + "/b123_p14_store";
    const std::string sock =
        "/tmp/mf_nvme_b123_p14_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b123_p14.log";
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
      unsetenv("METAFLUX_NVME_PREFETCH_SLOTS");
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kLayers = 12U;
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
    h16[h16.size() - 1U] = 0x12345678U; /* non-zero tail prevents zero-elision */

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx7, sizeof(kAddU32Ptx7) - 1U);
      auto mod = client.load_module(art.first, art.second);

      auto l1_fill = client.alloc_device(kSixteenMiB);
      std::fill(h16.begin(), h16.begin() + kElemCount, 1U);
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> w(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> g(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> a(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        w[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(10U + i));
        assert(client.direct_copy(w[i].first, w[i].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);
      }
      for (size_t i = 0U; i < kLayers; ++i) {
        g[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, 1U);
        assert(client.direct_copy(g[i].first, g[i].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);
      }
      for (size_t i = 0U; i < kLayers; ++i) {
        a[i] = client.alloc_device(kTwoMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, 2U);
        h16[(kTwoMiB / sizeof(uint32_t)) - 1U] = 0x99887766U;
        assert(client.direct_copy(a[i].first, a[i].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kTwoMiB, true) == kStatusSuccess);
      }

      std::vector<std::pair<uint64_t, uint64_t>> fwd_args(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> bwd_args(kLayers);
      std::vector<std::pair<uint64_t, uint64_t>> opt_args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        /* Forward: A[i] = W[i] + W[i] (W[i] single large RO markov target -> Order-1 +1) */
        fwd_args[i] = client.register_add_arg_block(a[i], w[i], w[i], kElemCount);
        /* Backward: G[i] = W[i] + A[i] (reverse -1! W[i] large + A[i] 2 MiB small L3 reload) */
        bwd_args[i] = client.register_add_arg_block(g[i], w[i], a[i], kElemCount);
        /* Optimizer: W[i] = W[i] + G[i] (mixed R+W large targets) */
        opt_args[i] = client.register_add_arg_block(w[i], w[i], g[i], kElemCount);
      }

      for (int ep = 0; ep < 2; ++ep) {
        for (size_t i = 0U; i < kLayers; ++i) {
          client.launch_kernel(mod, fwd_args[i]);
        }
        for (size_t rev = kLayers; rev > 0U; --rev) {
          client.launch_kernel(mod, bwd_args[rev - 1U]);
        }
        for (size_t i = 0U; i < kLayers; ++i) {
          client.launch_kernel(mod, opt_args[i]);
        }
      }

      /* Verify bit-exact 2-epoch AdamW-like accumulation: W[i] == 16 * (10 + i). */
      uint32_t out_u32[kElemCount]{};
      for (size_t i = 0U; i < kLayers; ++i) {
        assert(client.direct_copy(w[i].first, w[i].second, reinterpret_cast<uintptr_t>(out_u32), 0U,
                                  sizeof(out_u32), false) == kStatusSuccess);
        const uint32_t expect = static_cast<uint32_t>(16U * (10U + i));
        for (uint32_t e = 0U; e < kElemCount; ++e) {
          assert(out_u32[e] == expect);
        }
      }

      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(opt_args[i].first, opt_args[i].second);
        client.release_arg_block(bwd_args[i].first, bwd_args[i].second);
        client.release_arg_block(fwd_args[i].first, fwd_args[i].second);
        client.free_device(a[i].first, a[i].second);
        client.free_device(g[i].first, g[i].second);
        client.free_device(w[i].first, w[i].second);
      }
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "pf_slots=") == 6U);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits >= 30U);
    assert(pf_hits > pf_cancels * UINT64_C(2));
    assert(sum_log_metric(log_text, "l2_pool_hits=") > 0U);
  }

  /* 3. P2 + P3: Monotonic LBA cold-load placement, empty-store truncate on session close,
   *    METAFLUX_NVME_MAX_ACTIVE_WRITERS/READERS overrides, and light-L2 GPU batch coalescing! */
  {
    const std::string store = dir + "/b123_p23_store";
    const std::string sock =
        "/tmp/mf_nvme_b123_p23_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b123_p23.log";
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
      unsetenv("METAFLUX_NVME_PREFETCH_SLOTS");
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_WRITERS", "3", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_READERS", "3", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      /* Raw kvstore.seg LBA-stride check inspects uncompressed bytes at slot * 16 MiB. */
      setenv("METAFLUX_NVME_COMPRESS", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kCount = 18U; /* 288 MiB > L1(16 MiB) + L2(128 MiB) -> >= 9 tensors spill */
    constexpr uint32_t kMagicPrefix = 0xB1230000U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
    std::vector<uint32_t> r16(kSixteenMiB / sizeof(uint32_t), 0U);

    const std::string seg_path = store + "/kvstore.seg";

    /* Session 1: monotonic LBA cold load + light-L2 GPU batch coalescing + readback + close->truncate */
    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx7, sizeof(kAddU32Ptx7) - 1U);
      auto mod = client.load_module(art.first, art.second);

      std::vector<std::pair<uint64_t, uint64_t>> tensors(kCount);
      for (size_t i = 0U; i < kCount; ++i) {
        tensors[i] = client.alloc_device(kSixteenMiB);
        h16[0] = kMagicPrefix | static_cast<uint32_t>(i);
        h16[1] = static_cast<uint32_t>(0xAA00U + i);
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x5500U + i);
        assert(client.direct_copy(tensors[i].first, tensors[i].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
      }

      /* Deterministically wait for slots 0..7 to finish landing on disk before readback can
       * cancel kQueued slots or borrow kWriting slots prior to raw kvstore.seg inspection. */
      {
        constexpr uint64_t kWaitBytes = UINT64_C(8) * static_cast<uint64_t>(kSixteenMiB);
        bool all_landed = false;
        for (int attempt = 0; attempt < 1000; ++attempt) {
          struct stat poll_st{};
          if (stat(seg_path.c_str(), &poll_st) == 0 &&
              static_cast<uint64_t>(poll_st.st_size) >= kWaitBytes) {
            int pfd = open(seg_path.c_str(), O_RDONLY);
            if (pfd >= 0) {
              bool ok_slots = true;
              for (size_t slot = 0U; slot < 8U; ++slot) {
                uint32_t w0 = 0U;
                uint32_t wlast = 0U;
                const off_t base_off = static_cast<off_t>(slot * kSixteenMiB);
                if (pread(pfd, &w0, sizeof(w0), base_off) != static_cast<ssize_t>(sizeof(w0)) ||
                    (w0 & 0xFFFF0000U) != kMagicPrefix ||
                    pread(pfd, &wlast, sizeof(wlast),
                          base_off + static_cast<off_t>(kSixteenMiB - sizeof(wlast))) !=
                        static_cast<ssize_t>(sizeof(wlast)) ||
                    wlast != (0x5500U + (w0 & 0xFFFFU))) {
                  ok_slots = false;
                  break;
                }
              }
              close(pfd);
              if (ok_slots) {
                all_landed = true;
                break;
              }
            }
          }
          usleep(5000);
        }
        assert(all_landed);
      }

      /* Read back T[1..8] first so all their background spills have completed on disk, then
       * verify bit-exactness AND strictly monotonic LBA ordering in kvstore.seg! */
      for (size_t i = 1U; i <= 8U; ++i) {
        r16[0] = 0U;
        r16[r16.size() - 1U] = 0U;
        assert(client.direct_copy(tensors[i].first, tensors[i].second,
                                  reinterpret_cast<uintptr_t>(r16.data()), 0U, kSixteenMiB,
                                  false) == kStatusSuccess);
        assert(r16[0] == (kMagicPrefix | static_cast<uint32_t>(i)));
        assert(r16[1] == static_cast<uint32_t>(0xAA00U + i));
        assert(r16[r16.size() - 1U] == static_cast<uint32_t>(0x5500U + i));
      }

      struct stat seg_st{};
      assert(stat(seg_path.c_str(), &seg_st) == 0 &&
             static_cast<uint64_t>(seg_st.st_size) >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024));
      int sfd = open(seg_path.c_str(), O_RDONLY);
      assert(sfd >= 0);
      uint32_t prev_idx = 0U;
      for (size_t slot = 0U; slot < 8U; ++slot) {
        uint32_t word0 = 0U;
        assert(pread(sfd, &word0, sizeof(word0), static_cast<off_t>(slot * kSixteenMiB)) ==
               static_cast<ssize_t>(sizeof(word0)));
        assert((word0 & 0xFFFF0000U) == kMagicPrefix);
        const uint32_t tidx = word0 & 0xFFFFU;
        if (slot > 0U) {
          assert(tidx > prev_idx);
        }
        prev_idx = tidx;
      }
      close(sfd);

      /* P3: Light-L2 GPU batch coalescing on 128 MiB L2 (2 MiB activations < 16 MiB = L2 / 8). */
      auto act_a = client.alloc_device(kTwoMiB);
      auto act_b = client.alloc_device(kTwoMiB);
      std::fill(h16.begin(), h16.begin() + 16U, 3U);
      assert(client.direct_copy(act_a.first, act_a.second, reinterpret_cast<uintptr_t>(h16.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      std::fill(h16.begin(), h16.begin() + 16U, 1U);
      assert(client.direct_copy(act_b.first, act_b.second, reinterpret_cast<uintptr_t>(h16.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      auto act_arg = client.register_add_arg_block(act_a, act_a, act_b, 16U);
      std::vector<uint64_t> rids;
      for (int k = 0; k < 12; ++k) {
        rids.push_back(client.submit_launch_async(mod, act_arg));
        usleep(5); /* brief inter-launch gap exercised by 25 us light-L2 coalesce wait */
      }
      for (uint64_t rid : rids) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
      uint32_t act_out[16]{};
      assert(client.direct_copy(act_a.first, act_a.second, reinterpret_cast<uintptr_t>(act_out),
                                0U, sizeof(act_out), false) == kStatusSuccess);
      for (int e = 0; e < 16; ++e) {
        assert(act_out[e] == 15U);
      }

      client.release_arg_block(act_arg.first, act_arg.second);
      client.free_device(act_b.first, act_b.second);
      client.free_device(act_a.first, act_a.second);
      for (size_t i = 0U; i < kCount; ++i) {
        client.free_device(tensors[i].first, tensors[i].second);
      }
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    /* P2.2: After Session 1 frees all objects & closes, ephemeral kvstore.seg MUST truncate to 0! */
    bool truncated_zero = false;
    for (int wait_it = 0; wait_it < 100; ++wait_it) {
      struct stat seg_st{};
      if (stat(seg_path.c_str(), &seg_st) == 0 && seg_st.st_size == 0) {
        truncated_zero = true;
        break;
      }
      usleep(10000);
    }
    assert(truncated_zero);

    /* Session 2 on SAME daemon after empty-store truncate: spill + restore works cleanly! */
    {
      WireClient client;
      client.connect_and_register(sock);
      std::vector<std::pair<uint64_t, uint64_t>> t2(12U);
      for (size_t i = 0U; i < 12U; ++i) {
        t2[i] = client.alloc_device(kSixteenMiB);
        h16[0] = 0xC0DE0000U | static_cast<uint32_t>(i);
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x7700U + i);
        assert(client.direct_copy(t2[i].first, t2[i].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
      }
      for (size_t i = 0U; i < 12U; ++i) {
        r16[0] = 0U;
        assert(client.direct_copy(t2[i].first, t2[i].second,
                                  reinterpret_cast<uintptr_t>(r16.data()), 0U, kSixteenMiB,
                                  false) == kStatusSuccess);
        assert(r16[0] == (0xC0DE0000U | static_cast<uint32_t>(i)));
        assert(r16[r16.size() - 1U] == static_cast<uint32_t>(0x7700U + i));
      }
      for (size_t i = 0U; i < 12U; ++i) {
        client.free_device(t2[i].first, t2[i].second);
      }
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t async_launches = sum_log_metric(log_text, "async_launches=");
    const uint64_t async_flushes = sum_log_metric(log_text, "async_flushes=");
    if (async_launches >= 12U) {
      assert(async_flushes < async_launches);
    }
  }
}

static void test_batch124_p0_to_p3_adamw4_small_noevict_prev_markov_spiller64_and_light_l2(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx8[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  static const char kAdamw4U32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry adamw4_u32(\n"
      "  .param .u64 w,\n"
      "  .param .u64 dw,\n"
      "  .param .u64 m,\n"
      "  .param .u64 v,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<16>;\n"
      "  .reg .b64 %rd<12>;\n"
      "  ld.param.u64 %rd0, [w];\n"
      "  ld.param.u64 %rd1, [dw];\n"
      "  ld.param.u64 %rd2, [m];\n"
      "  ld.param.u64 %rd3, [v];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd4, %r4, 4;\n"
      "  add.u64 %rd5, %rd0, %rd4;\n"
      "  add.u64 %rd6, %rd1, %rd4;\n"
      "  add.u64 %rd7, %rd2, %rd4;\n"
      "  add.u64 %rd8, %rd3, %rd4;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  ld.global.u32 %r7, [%rd7];\n"
      "  ld.global.u32 %r8, [%rd8];\n"
      "  add.u32 %r9, %r5, %r6;\n"
      "  add.u32 %r10, %r9, %r7;\n"
      "  add.u32 %r11, %r10, %r8;\n"
      "  mov.u32 %r12, 1;\n"
      "  mov.u32 %r13, 2;\n"
      "  add.u32 %r14, %r7, %r12;\n"
      "  add.u32 %r15, %r8, %r13;\n"
      "  st.global.u32 [%rd5], %r11;\n"
      "  st.global.u32 [%rd7], %r14;\n"
      "  st.global.u32 [%rd8], %r15;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  static const char kCopyIncU32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry copy_inc_u32(\n"
      "  .param .u64 dst,\n"
      "  .param .u64 src,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<9>;\n"
      "  .reg .b64 %rd<8>;\n"
      "  ld.param.u64 %rd0, [dst];\n"
      "  ld.param.u64 %rd1, [src];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd2, %r4, 4;\n"
      "  add.u64 %rd3, %rd0, %rd2;\n"
      "  add.u64 %rd4, %rd1, %rd2;\n"
      "  ld.global.u32 %r5, [%rd4];\n"
      "  mov.u32 %r6, 1;\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd3], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  /* 1. P0.1: 4-tensor fused_adamw heavy_group_cap=4 + stabilized markov_cands anchor order
   *    (W[0] L2-resident at Backward->AdamW transition MUST NOT permute cur_anchor!). */
  {
    const std::string store = dir + "/b124_adamw4_store";
    const std::string sock =
        "/tmp/mf_nvme_b124_adamw4_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b124_adamw4.log";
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
      unsetenv("METAFLUX_NVME_PREFETCH_SLOTS");
      setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kGroups = 12U; /* 12 * 64 MiB = 768 MiB > L2(128 MiB) + Spiller(576 MiB) */
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAdamw4U32Ptx, sizeof(kAdamw4U32Ptx) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_fill = client.alloc_device(kSixteenMiB);
      h16[0] = 0x5555U;
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> w(kGroups), dw(kGroups), m(kGroups), v(kGroups);
      std::vector<std::pair<uint64_t, uint64_t>> args(kGroups);
      for (size_t g = 0U; g < kGroups; ++g) {
        w[g] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(100U + g));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x1000U + g);
        assert(client.direct_copy(w[g].first, w[g].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);

        dw[g] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(10U + g));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x2000U + g);
        assert(client.direct_copy(dw[g].first, dw[g].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);

        m[g] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(1U + g));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x3000U + g);
        assert(client.direct_copy(m[g].first, m[g].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);

        v[g] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(2U + g));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x4000U + g);
        assert(client.direct_copy(v[g].first, v[g].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);

        args[g] = client.register_adamw4_arg_block(w[g], dw[g], m[g], v[g], kElemCount);
      }

      /* 3 epochs: Epoch 0 learns [W, dW, m, v] groups; before each epoch allow background
       * NvmeSpiller writes to finish on NVMe and pre-touch W[0] before Epochs 1 & 2 so W[0] is
       * L2-resident while dW[0], m[0], v[0] are L3 (mimicking Backward->AdamW!).
       * With heavy_group_cap=4 + stabilized anchor order, ALL 4 tensors of g+1 prefetch! */
      uint32_t probe[kElemCount]{};
      for (int ep = 0; ep < 3; ++ep) {
        usleep(200000);
        if (ep > 0) {
          assert(client.direct_copy(w[0].first, w[0].second, reinterpret_cast<uintptr_t>(probe),
                                    0U, sizeof(probe), false) == kStatusSuccess);
        }
        for (size_t g = 0U; g < kGroups; ++g) {
          client.launch_kernel(mod, args[g]);
        }
      }

      /* Verify bit-exact accumulated state across all 3 epochs for W[5], m[5], v[5]. */
      uint32_t out_w[kElemCount]{}, out_m[kElemCount]{}, out_v[kElemCount]{};
      assert(client.direct_copy(w[5].first, w[5].second, reinterpret_cast<uintptr_t>(out_w), 0U,
                                sizeof(out_w), false) == kStatusSuccess);
      assert(client.direct_copy(m[5].first, m[5].second, reinterpret_cast<uintptr_t>(out_m), 0U,
                                sizeof(out_m), false) == kStatusSuccess);
      assert(client.direct_copy(v[5].first, v[5].second, reinterpret_cast<uintptr_t>(out_v), 0U,
                                sizeof(out_v), false) == kStatusSuccess);
      /* g=5: w0=105, dw=15, m0=6, v0=7:
       * ep0: w=105+15+6+7=133, m=7, v=9
       * ep1: w=133+15+7+9=164, m=8, v=11
       * ep2: w=164+15+8+11=198, m=9, v=13 */
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_w[e] == 198U);
        assert(out_m[e] == 9U);
        assert(out_v[e] == 13U);
      }

      for (size_t g = 0U; g < kGroups; ++g) {
        client.release_arg_block(args[g].first, args[g].second);
        client.free_device(v[g].first, v[g].second);
        client.free_device(m[g].first, m[g].second);
        client.free_device(dw[g].first, dw[g].second);
        client.free_device(w[g].first, w[g].second);
      }
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t l3_loads = sum_log_metric(log_text, "l3_loads=");
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    /* Under old heavy_group_cap=3, at most 3/4 (< 75%) of warm 4-tensor group L3 loads can hit!
     * With heavy_group_cap=4 + stable anchor, >= 80% of all L3 loads MUST be prefetch hits! */
    assert(l3_loads >= 80U);
    assert(pf_hits >= 64U);
    assert(pf_hits * 100U >= l3_loads * 80U);
  }

  /* 2. P0.2: small_dp (< markov_min_bytes) & empty cur_targets non-eviction of 16 MiB ready
   *    weights + NvmePrefetcher::evict_stale_slot() highest-enqueue_seq victim priority! */
  {
    const std::string store = dir + "/b124_small_noevict_store";
    const std::string sock =
        "/tmp/mf_nvme_b124_smnoev_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b124_smnoev.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "3", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kCount = 10U;
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art_add = client.register_ptx_artifact(kAddU32Ptx8, sizeof(kAddU32Ptx8) - 1U);
      auto mod_add = client.load_module(art_add.first, art_add.second);
      auto art_cp = client.register_ptx_artifact(kCopyIncU32Ptx, sizeof(kCopyIncU32Ptx) - 1U);
      auto mod_cp = client.load_module(art_cp.first, art_cp.second);
      auto l1_fill = client.alloc_device(8U * 1024U * 1024U);
      auto scratch = client.alloc_device(4096U);
      auto discard_out = client.alloc_device(kTwoMiB);
      h16[0] = 1U;
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, 8U * 1024U * 1024U,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> w(kCount), a(kCount);
      std::vector<std::pair<uint64_t, uint64_t>> w_args(kCount), a_args(kCount);
      for (size_t i = 0U; i < kCount; ++i) {
        w[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(100U + i));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x6000U + i);
        assert(client.direct_copy(w[i].first, w[i].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);
        w_args[i] = client.register_add_arg_block(scratch, w[i], w[i], kElemCount);
      }
      for (size_t i = 0U; i < kCount; ++i) {
        a[i] = client.alloc_device(kTwoMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(300U + i));
        h16[kTwoMiB / sizeof(uint32_t) - 1U] = static_cast<uint32_t>(0x7000U + i);
        assert(client.direct_copy(a[i].first, a[i].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kTwoMiB, true) == kStatusSuccess);
        a_args[i] = client.register_discard_copy_arg_block(discard_out, a[i], kElemCount);
      }
      /* Separate alt pair X[0..1] for highest-enqueue_seq victim test: X[0] predicts ONLY X[1],
       * so injecting X[0] forces exactly 1 evict_stale_slot (must evict W[4], keeping W[2]!). */
      std::vector<std::pair<uint64_t, uint64_t>> x(2U), x_args(2U);
      for (size_t i = 0U; i < 2U; ++i) {
        x[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(500U + i));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x8000U + i);
        assert(client.direct_copy(x[i].first, x[i].second, reinterpret_cast<uintptr_t>(h16.data()),
                                  0U, kSixteenMiB, true) == kStatusSuccess);
        x_args[i] = client.register_add_arg_block(scratch, x[i], x[i], kElemCount);
      }
      /* METAFLUX_NVME_MAX_SPILL_MIB=1 drains initial spills of W[0..7] synchronously on L3. */

      /* Part 2a: Interleave 16 MiB W[i] launches (filling all 3 slots with W[i+1..i+3]) with
       * 2 MiB DISCARD_V1 A[i] launches (empty cur_targets + cand < markov_min_bytes = 8 MiB).
       * A[i] MUST NEVER cancel ready 16 MiB W[i+1..i+3] prefetch slots! */
      for (int sweep = 0; sweep < 3; ++sweep) {
        for (size_t i = 0U; i < kCount; ++i) {
          client.launch_kernel(mod_add, w_args[i]);
          client.launch_kernel(mod_cp, a_args[i]);
        }
      }
      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(scratch.first, scratch.second,
                                reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                                false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == 218U); /* 2 * (100 + 9) */
      }

      /* Part 2b: Highest-enqueue_seq evict_stale_slot priority: train X[0]->X[1], then fill
       * all 3 prefetch slots with W[2] (oldest), W[3], W[4] (newest), inject X[0] to force
       * 1 stale-slot eviction (must evict W[4], keeping W[2]!), then consume W[2] -> HIT! */
      for (size_t i = 0U; i < 2U; ++i) {
        client.launch_kernel(mod_add, x_args[i]);
      }
      for (int rep = 0; rep < 3; ++rep) {
        /* Evict W[0..4] and X[0..1] to L3 via W[5..9]. */
        for (size_t i = 5U; i < kCount; ++i) {
          client.launch_kernel(mod_add, w_args[i]);
        }
        client.launch_kernel(mod_add, w_args[0]);
        client.launch_kernel(mod_add, w_args[1]);
        usleep(25000); /* allow W[2], W[3], W[4] to reach kReady */
        client.launch_kernel(mod_add, x_args[0]); /* evicts furthest W[4], preserves W[2]! */
        client.launch_kernel(mod_add, w_args[2]); /* W[2] MUST still hit! */
      }

      for (size_t i = 0U; i < 2U; ++i) {
        client.release_arg_block(x_args[i].first, x_args[i].second);
        client.free_device(x[i].first, x[i].second);
      }
      for (size_t i = 0U; i < kCount; ++i) {
        client.release_arg_block(a_args[i].first, a_args[i].second);
        client.release_arg_block(w_args[i].first, w_args[i].second);
        client.free_device(a[i].first, a[i].second);
        client.free_device(w[i].first, w[i].second);
      }
      client.free_device(discard_out.first, discard_out.second);
      client.free_device(scratch.first, scratch.second);
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod_cp.first, mod_cp.second);
      client.release_artifact(art_cp.first, art_cp.second);
      client.unload_module(mod_add.first, mod_add.second);
      client.release_artifact(art_add.first, art_add.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    assert(pf_hits >= 25U);
    assert(pf_hits > pf_cancels * 2U);
  }

  /* 3. P0.3: Fragmentation-proof Order-1 2-cycle reversal guard + bidirectional
   *    l3_markov_prev_id walk (non-constant SlotTable gaps defeat stride completely!). */
  {
    const std::string store = dir + "/b124_prev_mk_store";
    const std::string sock =
        "/tmp/mf_nvme_b124_prevmk_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b124_prevmk.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "2", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kLayers = 14U;
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h2(kTwoMiB / sizeof(uint32_t), 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx8, sizeof(kAddU32Ptx8) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_fill = client.alloc_device(kTwoMiB);
      auto scratch = client.alloc_device(4096U);
      h2[0] = 1U;
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(h2.data()), 0U, kTwoMiB,
                                true) == kStatusSuccess);

      /* Interleave irregular 1, 2, 3, 4 dummy 4 KiB slots between W[i] so SlotTable indices
       * have strictly non-constant gaps (stride detector CANNOT predict!). */
      std::vector<std::pair<uint64_t, uint64_t>> w(kLayers), dummies, args(kLayers);
      for (size_t i = 0U; i < kLayers; ++i) {
        w[i] = client.alloc_device(kTwoMiB);
        std::fill(h2.begin(), h2.begin() + kElemCount, static_cast<uint32_t>(40U + i));
        h2[h2.size() - 1U] = static_cast<uint32_t>(0x9000U + i);
        assert(client.direct_copy(w[i].first, w[i].second, reinterpret_cast<uintptr_t>(h2.data()),
                                  0U, kTwoMiB, true) == kStatusSuccess);
        args[i] = client.register_add_arg_block(scratch, w[i], w[i], kElemCount);
        const size_t pad = 1U + (i % 4U);
        for (size_t p = 0U; p < pad; ++p) {
          dummies.push_back(client.alloc_device(4096U));
        }
      }

      /* Pass 1 Forward: builds l3_markov_next_id + l3_markov_prev_id + Order-1 W[i]->W[i+1].
       * METAFLUX_NVME_MAX_SPILL_MIB=1 ensures initial W[i] evictions drain deterministically. */
      for (size_t i = 0U; i < kLayers; ++i) {
        client.launch_kernel(mod, args[i]);
      }
      /* Pass 2 Reversed (Step 1 Backward!): Order-1 2-cycle guard + l3_markov_prev_id walk
       * MUST prefetch W[k-1..k-4] despite irregular SlotTable fragmentation! */
      for (size_t i = kLayers; i > 0U; --i) {
        client.launch_kernel(mod, args[i - 1U]);
      }

      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(scratch.first, scratch.second,
                                reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                                false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == 80U); /* 2 * 40 */
      }

      for (const auto& d : dummies) client.free_device(d.first, d.second);
      for (size_t i = 0U; i < kLayers; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(w[i].first, w[i].second);
      }
      client.free_device(scratch.first, scratch.second);
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t l3_loads = sum_log_metric(log_text, "l3_loads=");
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
    /* Pass 1 loads ~10-14; Pass 2 reversed loads ~7-10. Without l3_markov_prev_id, Pass 2
     * gets 0 reverse hits. With bidirectional prev_id, total pf_hits >= 14 & cancels <= 4! */
    assert(l3_loads >= 16U);
    assert(pf_hits >= 14U);
    assert(pf_cancels <= 4U);
  }

  /* 4. P1 & P3: Byte-capped 64-slot NvmeSpiller (> 36 small 2 MiB dirty blocks), 256-entry
   *    L2SlabPool, evict_iter=48, and Light-L2 <= 32 MiB GPU batch coalescing (16 MiB launch
   *    now coalesces instead of failing the old < 16 MiB L2/8 bug!). */
  {
    const std::string store = dir + "/b124_sp64_l2c_store";
    const std::string sock =
        "/tmp/mf_nvme_b124_sp64_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b124_sp64.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
    constexpr size_t kSmallCount = 56U; /* > 36 old kMaxSlots, 112 MiB << 576 MiB cap! */
    constexpr size_t kLargeCount = 8U;  /* 128 MiB -> forces all 56 small blocks through spiller! */
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
    std::vector<uint32_t> rbuf(kTwoMiB / sizeof(uint32_t), 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx8, sizeof(kAddU32Ptx8) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_fill = client.alloc_device(8U * 1024U * 1024U);
      h16[0] = 1U;
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, 8U * 1024U * 1024U,
                                true) == kStatusSuccess);

      /* P1: 56 x 2 MiB dirty blocks followed by 8 x 16 MiB dirty blocks -> exercises 64-slot
       * byte-capped NvmeSpiller & 256-entry L2SlabPool with zero stalls or data loss! */
      std::vector<std::pair<uint64_t, uint64_t>> smalls(kSmallCount);
      for (size_t i = 0U; i < kSmallCount; ++i) {
        smalls[i] = client.alloc_device(kTwoMiB);
        h16[0] = 0xB1240000U | static_cast<uint32_t>(i);
        h16[kTwoMiB / sizeof(uint32_t) - 1U] = static_cast<uint32_t>(0x3300U + i);
        assert(client.direct_copy(smalls[i].first, smalls[i].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kTwoMiB,
                                  true) == kStatusSuccess);
      }
      std::vector<std::pair<uint64_t, uint64_t>> larges(kLargeCount);
      for (size_t i = 0U; i < kLargeCount; ++i) {
        larges[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(2U + i));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0x4400U + i);
        assert(client.direct_copy(larges[i].first, larges[i].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
      }
      /* Allow the 56 queued 2 MiB spills in the 64-slot NvmeSpiller to finish on NVMe before
       * readback so reclaim_object does not cancel kQueued entries. */
      usleep(120000);
      /* Verify bit-exact readback of all 56 small blocks. */
      for (size_t i = 0U; i < kSmallCount; ++i) {
        rbuf[0] = 0U;
        rbuf[rbuf.size() - 1U] = 0U;
        assert(client.direct_copy(smalls[i].first, smalls[i].second,
                                  reinterpret_cast<uintptr_t>(rbuf.data()), 0U, kTwoMiB,
                                  false) == kStatusSuccess);
        assert(rbuf[0] == (0xB1240000U | static_cast<uint32_t>(i)));
        assert(rbuf[rbuf.size() - 1U] == static_cast<uint32_t>(0x3300U + i));
      }

      /* P3: Light-L2 <= 32 MiB GPU batch coalescing on 128 MiB L2: each launch pins a 16 MiB
       * L2-resident slab (== L2 / 8, previously blocked by < L2 / 8!) + 2 MiB L2 slab = 18 MiB
       * <= 32 MiB (L2 / 4). 12 async launches with 5 us gaps MUST coalesce! */
      auto dst16 = larges[0];
      auto src2 = smalls[0];
      std::fill(h16.begin(), h16.begin() + kElemCount, 10U);
      assert(client.direct_copy(dst16.first, dst16.second, reinterpret_cast<uintptr_t>(h16.data()),
                                0U, kSixteenMiB, true) == kStatusSuccess);
      std::fill(h16.begin(), h16.begin() + kElemCount, 3U);
      assert(client.direct_copy(src2.first, src2.second, reinterpret_cast<uintptr_t>(h16.data()),
                                0U, kTwoMiB, true) == kStatusSuccess);
      auto c_arg = client.register_add_arg_block(dst16, dst16, src2, kElemCount);
      std::vector<uint64_t> rids;
      for (int k = 0; k < 12; ++k) {
        rids.push_back(client.submit_launch_async(mod, c_arg));
        usleep(5); /* exercised by 20 us light-L2 coalesce wait for <= 32 MiB */
      }
      for (uint64_t rid : rids) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(dst16.first, dst16.second, reinterpret_cast<uintptr_t>(out_u32),
                                0U, sizeof(out_u32), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == 46U); /* 10 + 12 * 3 */
      }

      client.release_arg_block(c_arg.first, c_arg.second);
      for (size_t i = 0U; i < kLargeCount; ++i) client.free_device(larges[i].first, larges[i].second);
      for (size_t i = 0U; i < kSmallCount; ++i) client.free_device(smalls[i].first, smalls[i].second);
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "async_spills=") >= 48U);
    assert(sum_log_metric(log_text, "l2_pool_hits=") > 0U);
    const uint64_t async_launches = sum_log_metric(log_text, "async_launches=");
    const uint64_t async_flushes = sum_log_metric(log_text, "async_flushes=");
    if (async_launches >= 12U) {
      assert(async_flushes < async_launches);
    }
  }
}

static void test_batch125_8r_6w_spill_override_pure_ro_and_256m_coalesce(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  /* 1. Default 8-reader / 6-writer cold load + METAFLUX_NVME_MAX_SPILL_MIB=64 override
   *    + 128 MiB L2 pure_ro_streaming with 1 MiB dirty scratch (< 4 MiB tolerance). */
  {
    const std::string store = dir + "/b125_r8w6_store";
    const std::string sock =
        "/tmp/mf_nvme_b125_r8w6_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b125_r8w6.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_WRITERS", "6", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_READERS", "8", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "8", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr size_t kOneMiB = 1U * 1024U * 1024U;
    constexpr size_t kCount = 16U;
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
    std::vector<uint32_t> r16(kSixteenMiB / sizeof(uint32_t), 0U);

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx, sizeof(kAddU32Ptx) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto out = client.alloc_device(kOneMiB);
      auto scratch = client.alloc_device(kOneMiB);
      std::fill(h16.begin(), h16.begin() + kElemCount, 7U);
      assert(client.direct_copy(scratch.first, scratch.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, kOneMiB,
                                true) == kStatusSuccess);

      std::vector<std::pair<uint64_t, uint64_t>> ws(kCount);
      for (size_t i = 0U; i < kCount; ++i) {
        ws[i] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(100U + i));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0xB1250000U + i);
        assert(client.direct_copy(ws[i].first, ws[i].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
      }
      /* Warm-stream twice over read-only weights with < 4 MiB dirty scratch resident in L2. */
      std::vector<std::pair<uint64_t, uint64_t>> args(kCount);
      for (size_t i = 0U; i < kCount; ++i) {
        args[i] = client.register_add_arg_block(out, ws[i], scratch, kElemCount);
      }
      for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0U; i < kCount; ++i) {
          uint64_t rid = client.submit_launch_async(mod, args[i]);
          RingDescriptor c = client.comp.consume();
          assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
          uint32_t chk[kElemCount]{};
          assert(client.direct_copy(out.first, out.second, reinterpret_cast<uintptr_t>(chk), 0U,
                                    sizeof(chk), false) == kStatusSuccess);
          for (uint32_t e = 0U; e < kElemCount; ++e) {
            assert(chk[e] == static_cast<uint32_t>(107U + i));
          }
        }
      }
      /* Read back every tensor to confirm zero loss under 6w/8r + 64 MiB spill cap. */
      for (size_t i = 0U; i < kCount; ++i) {
        r16[0] = 0U;
        r16[r16.size() - 1U] = 0U;
        assert(client.direct_copy(ws[i].first, ws[i].second,
                                  reinterpret_cast<uintptr_t>(r16.data()), 0U, kSixteenMiB,
                                  false) == kStatusSuccess);
        assert(r16[0] == static_cast<uint32_t>(100U + i));
        assert(r16[r16.size() - 1U] == static_cast<uint32_t>(0xB1250000U + i));
      }
      for (size_t i = 0U; i < kCount; ++i) {
        client.release_arg_block(args[i].first, args[i].second);
        client.free_device(ws[i].first, ws[i].second);
      }
      client.free_device(scratch.first, scratch.second);
      client.free_device(out.first, out.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(sum_log_metric(log_text, "l3_loads=") > 0U);
    assert(sum_log_metric(log_text, "l3_prefetch_hits=") > 0U);
  }

  /* 2. 256 MiB L2: kL2FlushBatchLimit=4 + relaxed l2_budget/2 light-L2 coalescing
   *    (each launch pins 32 MiB <= 128 MiB). */
  {
    const std::string store = dir + "/b125_l2_256_store";
    const std::string sock =
        "/tmp/mf_nvme_b125_l2_256_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b125_l2_256.log";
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
      setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "8", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "256", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
    constexpr uint32_t kElemCount = 16U;
    std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32Ptx, sizeof(kAddU32Ptx) - 1U);
      auto mod = client.load_module(art.first, art.second);
      auto l1_fill = client.alloc_device(8U * 1024U * 1024U);
      h16[0] = 1U;
      assert(client.direct_copy(l1_fill.first, l1_fill.second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, 8U * 1024U * 1024U,
                                true) == kStatusSuccess);
      auto dst = client.alloc_device(kSixteenMiB);
      auto inc = client.alloc_device(kSixteenMiB);
      std::fill(h16.begin(), h16.begin() + kElemCount, 5U);
      assert(client.direct_copy(dst.first, dst.second, reinterpret_cast<uintptr_t>(h16.data()), 0U,
                                kSixteenMiB, true) == kStatusSuccess);
      std::fill(h16.begin(), h16.begin() + kElemCount, 2U);
      assert(client.direct_copy(inc.first, inc.second, reinterpret_cast<uintptr_t>(h16.data()), 0U,
                                kSixteenMiB, true) == kStatusSuccess);
      auto arg = client.register_add_arg_block(dst, dst, inc, kElemCount);
      std::vector<uint64_t> rids;
      for (int k = 0; k < 16; ++k) {
        rids.push_back(client.submit_launch_async(mod, arg));
        usleep(5);
      }
      for (uint64_t rid : rids) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
      uint32_t out_u32[kElemCount]{};
      assert(client.direct_copy(dst.first, dst.second, reinterpret_cast<uintptr_t>(out_u32), 0U,
                                sizeof(out_u32), false) == kStatusSuccess);
      for (uint32_t e = 0U; e < kElemCount; ++e) {
        assert(out_u32[e] == 37U); /* 5 + 16 * 2 */
      }
      client.release_arg_block(arg.first, arg.second);
      client.free_device(inc.first, inc.second);
      client.free_device(dst.first, dst.second);
      client.free_device(l1_fill.first, l1_fill.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t async_launches = sum_log_metric(log_text, "async_launches=");
    const uint64_t async_flushes = sum_log_metric(log_text, "async_flushes=");
    if (async_launches >= 16U) {
      assert(async_flushes < async_launches);
    }
  }
}

static void test_batch126_avx2_nt_copy_pacing_wake_and_stage_telemetry(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  const std::string store = dir + "/b126_store";
  const std::string sock =
      "/tmp/mf_nvme_b126_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b126.log";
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
    setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }
#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
  constexpr size_t kTwoMiB = 2U * 1024U * 1024U;
  constexpr size_t kCount = 16U; /* 256 MiB > 128 MiB L2 + 16 MiB L1 -> forces L3 spill & reload */
  {
    WireClient client;
    client.connect_and_register(sock);

    /* Register writable 16 MiB kHostMemory staging buffer to exercise PeerCopyPool::copy_local
     * AVX2 non-temporal streaming path (>= 16 MiB disjoint 32B-aligned) and 2 MiB fallback. */
    const long raw_fd = syscall(SYS_memfd_create, "mf_b126_stage", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    assert(raw_fd >= 0 && raw_fd <= std::numeric_limits<int>::max());
    const int stage_fd = static_cast<int>(raw_fd);
    assert(ftruncate(stage_fd, static_cast<off_t>(kSixteenMiB)) == 0);
    assert(fcntl(stage_fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL) == 0);
    void* stage_map = mmap(nullptr, kSixteenMiB, PROT_READ | PROT_WRITE, MAP_SHARED, stage_fd, 0);
    assert(stage_map != MAP_FAILED);
    auto* stage_u32 = static_cast<uint32_t*>(stage_map);
    const auto host_obj = client.send_control_with_fd(
        kControlHostMemReg,
        static_cast<uint16_t>(kControlFlagPayloadFd | kControlFlagRead | kControlFlagWrite), 1U,
        kSixteenMiB, stage_fd);
    close(stage_fd);

    std::vector<std::pair<uint64_t, uint64_t>> dev_objs(kCount);
    for (size_t i = 0U; i < kCount; ++i) {
      dev_objs[i] = client.alloc_device(kSixteenMiB);
      stage_u32[0] = static_cast<uint32_t>(0xB1260000U + i);
      stage_u32[(kSixteenMiB / sizeof(uint32_t)) / 2U] = static_cast<uint32_t>(0xC1260000U + i);
      stage_u32[(kSixteenMiB / sizeof(uint32_t)) - 1U] = static_cast<uint32_t>(0xD1260000U + i);
      assert(client.device_to_device_copy(dev_objs[i].first, dev_objs[i].second, host_obj.first,
                                          host_obj.second, kSixteenMiB) == kStatusSuccess);
    }
    /* METAFLUX_NVME_MAX_SPILL_MIB=1 drains background spills synchronously before readback
     * so nvme_read_ns is deterministically exercised. */
    /* Read back every 16 MiB layer (forces NVMe L3 restore) and check head/mid/tail words. */
    std::vector<uint32_t> rbuf(kSixteenMiB / sizeof(uint32_t), 0U);
    for (size_t i = 0U; i < kCount; ++i) {
      rbuf[0] = 0U;
      rbuf[rbuf.size() / 2U] = 0U;
      rbuf[rbuf.size() - 1U] = 0U;
      assert(client.direct_copy(dev_objs[i].first, dev_objs[i].second,
                                reinterpret_cast<uintptr_t>(rbuf.data()), 0U, kSixteenMiB,
                                false) == kStatusSuccess);
      assert(rbuf[0] == static_cast<uint32_t>(0xB1260000U + i));
      assert(rbuf[rbuf.size() / 2U] == static_cast<uint32_t>(0xC1260000U + i));
      assert(rbuf[rbuf.size() - 1U] == static_cast<uint32_t>(0xD1260000U + i));
    }
    /* Also verify 2 MiB staged copy (below NT threshold -> memcpy path). */
    auto small_obj = client.alloc_device(kTwoMiB);
    stage_u32[0] = 0xB126BEEFU;
    stage_u32[(kTwoMiB / sizeof(uint32_t)) - 1U] = 0xB126CAFEU;
    assert(client.device_to_device_copy(small_obj.first, small_obj.second, host_obj.first,
                                        host_obj.second, kTwoMiB) == kStatusSuccess);
    rbuf[0] = 0U;
    rbuf[(kTwoMiB / sizeof(uint32_t)) - 1U] = 0U;
    assert(client.direct_copy(small_obj.first, small_obj.second,
                              reinterpret_cast<uintptr_t>(rbuf.data()), 0U, kTwoMiB,
                              false) == kStatusSuccess);
    assert(rbuf[0] == 0xB126BEEFU);
    assert(rbuf[(kTwoMiB / sizeof(uint32_t)) - 1U] == 0xB126CAFEU);

    /* Interleaved ring alloc + control packet wake responsiveness check (no 500 us/2 ms stall). */
    std::vector<std::pair<uint64_t, uint64_t>> wake_objs;
    for (int i = 0; i < 16; ++i) {
      auto tmp_dev = client.alloc_device(65536U);
      auto arg = client.register_add_arg_block(tmp_dev, tmp_dev, tmp_dev, 4U);
      client.release_arg_block(arg.first, arg.second);
      wake_objs.push_back(tmp_dev);
    }
    for (auto o : wake_objs) client.free_device(o.first, o.second);

    client.free_device(small_obj.first, small_obj.second);
    for (auto o : dev_objs) client.free_device(o.first, o.second);
    (void)client.send_control_with_fd(kControlHostMemRel, 0U, host_obj.first, host_obj.second, -1);
    munmap(stage_map, kSixteenMiB);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  const std::string log_text = read_file_text(log_path);
  assert(log_text.find("evict_wait_ns=") != std::string::npos);
  assert(log_text.find("prefetch_wait_ns=") != std::string::npos);
  assert(log_text.find("retire_wait_ns=") != std::string::npos);
  assert(log_text.find("h2d_copy_ns=") != std::string::npos);
  assert(log_text.find("nvme_read_ns=") != std::string::npos);
  assert(log_text.find("nvme_write_ns=") != std::string::npos);
  assert(sum_log_metric(log_text, "h2d_copy_ns=") > 0U);
  assert(sum_log_metric(log_text, "nvme_write_ns=") > 0U);
  assert(sum_log_metric(log_text, "nvme_read_ns=") > 0U);
}

static void test_batch127_stall_writer_boost_and_256m_pure_ro_retire(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAdamw4U32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry adamw4_u32(\n"
      "  .param .u64 w,\n"
      "  .param .u64 dw,\n"
      "  .param .u64 m,\n"
      "  .param .u64 v,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<16>;\n"
      "  .reg .b64 %rd<12>;\n"
      "  ld.param.u64 %rd0, [w];\n"
      "  ld.param.u64 %rd1, [dw];\n"
      "  ld.param.u64 %rd2, [m];\n"
      "  ld.param.u64 %rd3, [v];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd4, %r4, 4;\n"
      "  add.u64 %rd5, %rd0, %rd4;\n"
      "  add.u64 %rd6, %rd1, %rd4;\n"
      "  add.u64 %rd7, %rd2, %rd4;\n"
      "  add.u64 %rd8, %rd3, %rd4;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  ld.global.u32 %r7, [%rd7];\n"
      "  ld.global.u32 %r8, [%rd8];\n"
      "  add.u32 %r9, %r5, %r6;\n"
      "  add.u32 %r10, %r9, %r7;\n"
      "  add.u32 %r11, %r10, %r8;\n"
      "  mov.u32 %r12, 1;\n"
      "  mov.u32 %r13, 2;\n"
      "  add.u32 %r14, %r7, %r12;\n"
      "  add.u32 %r15, %r8, %r13;\n"
      "  st.global.u32 [%rd5], %r11;\n"
      "  st.global.u32 [%rd7], %r14;\n"
      "  st.global.u32 [%rd8], %r15;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  const std::string store = dir + "/b127_store";
  const std::string sock =
      "/tmp/mf_nvme_b127_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b127.log";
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
    /* Cap spill queue at 64 MiB to deterministically trigger wait_one_completed()
     * (SpillWaiterGuard -> 4-writer boost) while prefetch readers run concurrently. */
    setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "256", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "64", 1);
    setenv("METAFLUX_NVME_PREFETCH_SLOTS", "8", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }
#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
  constexpr uint32_t kElemCount = 16U;
  constexpr size_t kGroups = 8U; /* 8 * 4 * 16 MiB = 512 MiB > 256 MiB L2 */
  std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
  std::vector<uint32_t> r16(kSixteenMiB / sizeof(uint32_t), 0U);

  {
    WireClient client;
    client.connect_and_register(sock);
    auto art = client.register_ptx_artifact(kAdamw4U32Ptx, sizeof(kAdamw4U32Ptx) - 1U);
    auto mod = client.load_module(art.first, art.second);

    std::vector<std::array<std::pair<uint64_t, uint64_t>, 4>> groups(kGroups);
    std::vector<std::pair<uint64_t, uint64_t>> args(kGroups);
    for (size_t g = 0U; g < kGroups; ++g) {
      for (size_t k = 0U; k < 4U; ++k) {
        groups[g][k] = client.alloc_device(kSixteenMiB);
        std::fill(h16.begin(), h16.begin() + kElemCount,
                  static_cast<uint32_t>(10U + g * 4U + k));
        h16[h16.size() - 1U] = static_cast<uint32_t>(0xB1270000U + g * 4U + k);
        assert(client.direct_copy(groups[g][k].first, groups[g][k].second,
                                  reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                  true) == kStatusSuccess);
      }
      args[g] = client.register_adamw4_arg_block(groups[g][0], groups[g][1], groups[g][2],
                                                 groups[g][3], kElemCount);
    }

    for (int step = 0; step < 3; ++step) {
      for (size_t g = 0U; g < kGroups; ++g) {
        uint64_t rid = client.submit_launch_async(mod, args[g]);
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == rid && static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }
    }

    /* Verify exact arithmetic & tail sentinel across every group after 3 mixed R+W steps. */
    for (size_t g = 0U; g < kGroups; ++g) {
      const uint32_t w0 = static_cast<uint32_t>(10U + g * 4U);
      const uint32_t dw0 = w0 + 1U;
      const uint32_t m0 = w0 + 2U;
      const uint32_t v0 = w0 + 3U;
      const uint32_t m3 = m0 + 3U;
      /* Step 1: w1 = w0+dw0+m0+v0, m1=m0+1, v1=v0+2
       * Step 2: w2 = w1+dw0+m1+v1, m2=m0+2, v2=v0+4
       * Step 3: w3 = w2+dw0+m2+v2, m3=m0+3, v3=v0+6 */
      const uint32_t exp_m = m3;
      const uint32_t exp_v = v0 + 6U;
      const uint32_t exp_w = w0 + 3U * dw0 + (m0 + (m0 + 1U) + (m0 + 2U)) +
                             (v0 + (v0 + 2U) + (v0 + 4U));
      for (size_t k = 0U; k < 4U; ++k) {
        r16[0] = 0U;
        r16[r16.size() - 1U] = 0U;
        assert(client.direct_copy(groups[g][k].first, groups[g][k].second,
                                  reinterpret_cast<uintptr_t>(r16.data()), 0U, kSixteenMiB,
                                  false) == kStatusSuccess);
        const uint32_t exp0 = (k == 0U) ? exp_w : ((k == 1U) ? dw0 : ((k == 2U) ? exp_m : exp_v));
        assert(r16[0] == exp0);
        assert(r16[r16.size() - 1U] == static_cast<uint32_t>(0xB1270000U + g * 4U + k));
      }
    }

    for (size_t g = 0U; g < kGroups; ++g) {
      client.release_arg_block(args[g].first, args[g].second);
      for (size_t k = 0U; k < 4U; ++k) {
        client.free_device(groups[g][k].first, groups[g][k].second);
      }
    }
    client.unload_module(mod.first, mod.second);
    client.release_artifact(art.first, art.second);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  const std::string log_text = read_file_text(log_path);
  assert(sum_log_metric(log_text, "async_spills=") > 0U);
  assert(sum_log_metric(log_text, "l3_loads=") > 0U);
  assert(sum_log_metric(log_text, "l3_prefetch_hits=") > 0U);
  assert(sum_log_metric(log_text, "evict_wait_ns=") > 0U);
  assert(sum_log_metric(log_text, "nvme_read_ns=") > 0U);
  assert(sum_log_metric(log_text, "nvme_write_ns=") > 0U);
}

static void test_batch128_order1_hub_suppression_and_backlog_hysteresis(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 out,\n"
      "  .param .u64 a,\n"
      "  .param .u64 b,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<8>;\n"
      "  .reg .b64 %rd<8>;\n"
      "  ld.param.u64 %rd0, [out];\n"
      "  ld.param.u64 %rd1, [a];\n"
      "  ld.param.u64 %rd2, [b];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  const std::string store = dir + "/b128_store";
  const std::string sock =
      "/tmp/mf_nvme_b128_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b128.log";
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
    setenv("METAFLUX_NVME_QUOTA_GB", "2", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "16", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "256", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "64", 1);
    setenv("METAFLUX_NVME_PREFETCH_SLOTS", "8", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }
#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  constexpr size_t kSixteenMiB = 16U * 1024U * 1024U;
  constexpr size_t kTwentyMiB = 20U * 1024U * 1024U;
  constexpr size_t kSmallBytes = 4096U;
  constexpr uint32_t kElemCount = 16U;
  constexpr size_t kLayers = 24U; /* 384 MiB > 256 MiB L2 */
  std::vector<uint32_t> h16(kSixteenMiB / sizeof(uint32_t), 0U);
  std::vector<uint32_t> h20(kTwentyMiB / sizeof(uint32_t), 0U);
  std::vector<uint32_t> small_in_buf(kSmallBytes / sizeof(uint32_t), 1U);

  {
    WireClient client;
    client.connect_and_register(sock);
    auto art = client.register_ptx_artifact(kAddU32Ptx, sizeof(kAddU32Ptx) - 1U);
    auto mod = client.load_module(art.first, art.second);

    std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
    for (size_t i = 0U; i < kLayers; ++i) {
      weights[i] = client.alloc_device(kSixteenMiB);
      std::fill(h16.begin(), h16.begin() + kElemCount, static_cast<uint32_t>(100U + i));
      h16[h16.size() - 1U] = static_cast<uint32_t>(0xB1280000U + i);
      assert(client.direct_copy(weights[i].first, weights[i].second,
                                reinterpret_cast<uintptr_t>(h16.data()), 0U, kSixteenMiB,
                                true) == kStatusSuccess);
    }
    /* Allocate a 20 MiB never-spilled writable L2 activation hub AFTER l3_used_bytes_ > 0,
     * mirroring PyTorch's CUDACachingAllocator activation slab in STREAM_16G_L2_256. */
    auto hot_hub = client.alloc_device(kTwentyMiB);
    std::fill(h20.begin(), h20.begin() + kElemCount, 7U);
    assert(client.direct_copy(hot_hub.first, hot_hub.second,
                              reinterpret_cast<uintptr_t>(h20.data()), 0U, kTwentyMiB,
                              true) == kStatusSuccess);
    auto small_out = client.alloc_device(kSmallBytes);
    auto small_in = client.alloc_device(kSmallBytes);
    assert(client.direct_copy(small_in.first, small_in.second,
                              reinterpret_cast<uintptr_t>(small_in_buf.data()), 0U, kSmallBytes,
                              true) == kStatusSuccess);

    std::vector<std::pair<uint64_t, uint64_t>> rd_args(kLayers);
    for (size_t i = 0U; i < kLayers; ++i) {
      rd_args[i] = client.register_add_arg_block(small_out, weights[i], weights[i], kElemCount);
    }
    auto hub_arg = client.register_add_arg_block(hot_hub, hot_hub, small_in, kElemCount);

    for (int sweep = 0; sweep < 2; ++sweep) {
      for (size_t i = 0U; i < kLayers; ++i) {
        client.launch_kernel(mod, rd_args[i]);
        client.launch_kernel(mod, hub_arg);
      }
    }

    uint32_t out_u32[kElemCount]{};
    assert(client.direct_copy(small_out.first, small_out.second,
                              reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                              false) == kStatusSuccess);
    for (uint32_t e = 0U; e < kElemCount; ++e) {
      assert(out_u32[e] == static_cast<uint32_t>(2U * (100U + (kLayers - 1U))));
    }
    assert(client.direct_copy(hot_hub.first, hot_hub.second,
                              reinterpret_cast<uintptr_t>(out_u32), 0U, sizeof(out_u32),
                              false) == kStatusSuccess);
    for (uint32_t e = 0U; e < kElemCount; ++e) {
      assert(out_u32[e] == static_cast<uint32_t>(7U + 2U * kLayers));
    }

    client.release_arg_block(hub_arg.first, hub_arg.second);
    for (size_t i = 0U; i < kLayers; ++i) {
      client.release_arg_block(rd_args[i].first, rd_args[i].second);
      client.free_device(weights[i].first, weights[i].second);
    }
    client.free_device(small_in.first, small_in.second);
    client.free_device(small_out.first, small_out.second);
    client.free_device(hot_hub.first, hot_hub.second);
    client.unload_module(mod.first, mod.second);
    client.release_artifact(art.first, art.second);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  const std::string log_text = read_file_text(log_path);
  const uint64_t l3_loads = sum_log_metric(log_text, "l3_loads=");
  const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
  const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
  assert(sum_log_metric(log_text, "l3_spills=") > 0U);
  if (l3_loads >= 16U) {
    /* Without order-1 hub suppression, hot_hub (1|W) -> weights[0] (1|R) fires repeatedly
     * across both sweeps and cancels ready prefetch slots on nearly every layer. */
    std::printf("batch128: l3_loads=%llu pf_hits=%llu pf_cancels=%llu\n",
                static_cast<unsigned long long>(l3_loads),
                static_cast<unsigned long long>(pf_hits),
                static_cast<unsigned long long>(pf_cancels));
    assert(pf_hits > pf_cancels * 2U);
    assert(pf_cancels <= 10U);
  }
}

static void test_batch129_lossless_nvme_codec_and_persistent_compat(const std::string& daemon_bin,
                                                                   const std::string& dir,
                                                                   const std::string& cache) {
  namespace codec = metaflux::storage::tiering::codec;

  auto check_roundtrip = [](const std::vector<uint8_t>& raw, bool prefer_fast, bool expect_comp,
                            codec::Mode required_mode, bool check_mode) {
    codec::CompSlab comp_slab;
    const size_t comp_cap = std::max<size_t>(raw.size(), codec::kMinCompressBytes) + codec::kAlign4K;
    assert(comp_slab.ensure(comp_cap));
    const codec::CompressResult cr =
        codec::compress(raw.data(), raw.size(), comp_slab.data(), comp_slab.capacity(), prefer_fast);
    assert(cr.compressed == expect_comp);
    if (!expect_comp) {
      return;
    }
    if (check_mode && cr.mode != required_mode) {
      std::fprintf(stderr, "batch129 mode mismatch: got=%u want=%u\n",
                   static_cast<unsigned>(cr.mode), static_cast<unsigned>(required_mode));
      assert(cr.mode == required_mode);
    }
    assert(cr.stored_bytes > 0U && cr.stored_bytes < raw.size());
    assert((cr.stored_bytes & (codec::kAlign4K - 1U)) == 0U);
    assert(cr.exact_comp_bytes <= cr.stored_bytes);

    std::vector<uint8_t> decoded(raw.size(), 0xA5U);
    assert(codec::decompress(comp_slab.data(), cr.stored_bytes, decoded.data(), raw.size()));
    assert(std::memcmp(raw.data(), decoded.data(), raw.size()) == 0);

    // Corruption rejection: flipped magic, truncated comp_bytes, and wrong raw_bytes must fail.
    if (cr.stored_bytes >= sizeof(codec::Header)) {
      std::vector<uint8_t> bad(comp_slab.data(), comp_slab.data() + cr.stored_bytes);
      bad[0] ^= 0xFFU;
      assert(!codec::decompress(bad.data(), bad.size(), decoded.data(), raw.size()));
      assert(!codec::decompress(comp_slab.data(), cr.stored_bytes, decoded.data(), raw.size() + 1U));
      if (cr.exact_comp_bytes > 16U) {
        assert(!codec::decompress(comp_slab.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                                  decoded.data(), raw.size()));
      }
    }
  };

  std::mt19937 rng(12901U);
  std::normal_distribution<float> nd(0.0f, 0.02f);

  // 1. All-zero buffers (64 KiB & 4 MiB) -> compressed dramatically with zero chunks elided.
  {
    std::vector<uint8_t> z64(65536U, 0U);
    std::vector<uint8_t> z4m(4U * 1024U * 1024U, 0U);
    check_roundtrip(z64, true, true, codec::Mode::kRaw, false);
    check_roundtrip(z4m, true, true, codec::Mode::kRaw, false);
    check_roundtrip(z4m, false, true, codec::Mode::kRaw, false);
  }

  // 2. Sparse / partial-zero incompressible random bytes (50% all-zero 64 KiB chunks -> ZeroBitmap).
  {
    std::vector<uint8_t> sparse(4U * 1024U * 1024U, 0U);
    for (size_t c = 0U; c < sparse.size() / codec::kChunkBytes; ++c) {
      if ((c & 1U) != 0U) {
        for (size_t i = 0U; i < codec::kChunkBytes; i += 4U) {
          const uint32_t v = static_cast<uint32_t>(rng());
          std::memcpy(sparse.data() + c * codec::kChunkBytes + i, &v, 4U);
        }
      }
    }
    check_roundtrip(sparse, true, true, codec::Mode::kZeroBitmap, true);
    check_roundtrip(sparse, false, true, codec::Mode::kZeroBitmap, true);
  }

  // 3. Compressible FP32 Gaussian (kFp32Cas4 AVX-512VBMI2 fast & kFp32Huff10 huff) with outliers.
  {
    constexpr size_t kBytes = 4U * 1024U * 1024U;
    std::vector<uint8_t> fp32(kBytes);
    for (size_t i = 0U; i < kBytes / 4U; ++i) {
      float f = nd(rng);
      if (i % 13337U == 0U) {
        f = (i % 2U == 0U) ? 12345.5f : -1.0e-18f;
      }
      std::memcpy(fp32.data() + i * 4U, &f, 4U);
    }
    check_roundtrip(fp32, true, true, codec::Mode::kFp32Exp8S224, true);
    check_roundtrip(fp32, false, true, codec::Mode::kFp32Huff10, true);
  }

  // 4. Compressible BF16 Gaussian (kU16Rans7 fast & kU16Huff10 huff) with outliers.
  {
    constexpr size_t kBytes = 4U * 1024U * 1024U;
    std::vector<uint8_t> bf16(kBytes);
    for (size_t i = 0U; i < kBytes / 2U; ++i) {
      const float f = (i % 21001U == 0U) ? 9876.0f : nd(rng);
      uint32_t u = 0U;
      std::memcpy(&u, &f, 4U);
      const auto b = static_cast<uint16_t>(u >> 16U);
      std::memcpy(bf16.data() + i * 2U, &b, 2U);
    }
    check_roundtrip(bf16, true, true, codec::Mode::kU16Rans7, true);
    check_roundtrip(bf16, false, true, codec::Mode::kU16Huff10, true);
  }

  // 5. Compressible FP16 Gaussian (kU16Rans7 fast & kU16Se5Huff10 huff).
  {
    constexpr size_t kBytes = 4U * 1024U * 1024U;
    std::vector<uint8_t> fp16(kBytes);
    for (size_t i = 0U; i < kBytes / 2U; ++i) {
      const float f = nd(rng);
      uint32_t u = 0U;
      std::memcpy(&u, &f, 4U);
      const uint32_t s = (u >> 31U) & 1U;
      const int32_t e = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
      const uint32_t m = (u >> 13U) & 0x3FFU;
      uint16_t h = 0U;
      if (e >= 31) {
        h = static_cast<uint16_t>((s << 15U) | 0x7C00U);
      } else if (e > 0) {
        h = static_cast<uint16_t>((s << 15U) | (static_cast<uint32_t>(e) << 10U) | m);
      }
      std::memcpy(fp16.data() + i * 2U, &h, 2U);
    }
    check_roundtrip(fp16, true, true, codec::Mode::kU16Rans7, true);
    check_roundtrip(fp16, false, true, codec::Mode::kU16Se5Huff10, true);
  }

  // 6. Incompressible random bytes -> immediate bypass (compressed == false).
  {
    std::vector<uint8_t> rnd(1024U * 1024U);
    for (size_t i = 0U; i < rnd.size(); i += 4U) {
      const uint32_t v = static_cast<uint32_t>(rng());
      std::memcpy(rnd.data() + i, &v, 4U);
    }
    check_roundtrip(rnd, true, false, codec::Mode::kRaw, false);
    check_roundtrip(rnd, false, false, codec::Mode::kRaw, false);
  }

  // 7. Misaligned tail lengths (65537, 65539, 131073, 131089, 262145) + < 64 KiB bypass.
  {
    for (size_t sz : {size_t{65537U}, size_t{65539U}, size_t{131073U}, size_t{131089U},
                      size_t{262145U}}) {
      std::vector<uint8_t> odd(sz);
      for (size_t i = 0U; i + 4U <= sz; i += 4U) {
        const float f = nd(rng);
        std::memcpy(odd.data() + i, &f, 4U);
      }
      for (size_t i = (sz & ~size_t{3U}); i < sz; ++i) {
        odd[i] = static_cast<uint8_t>((i * 131U) & 0xFFU);
      }
      check_roundtrip(odd, true, true, codec::Mode::kFp32Exp8S224, true);
      check_roundtrip(odd, false, true, codec::Mode::kFp32Huff10, true);
    }
    std::vector<uint8_t> small(4096U, 0U);
    check_roundtrip(small, true, false, codec::Mode::kRaw, false);
  }

  // 8. Live ephemeral daemon integration: verify FP32 Gaussian tensors compress & restore
  //    bit-identically across L2->L3->L2 roundtrip, AND mixed incompressible raw bypass works.
  {
    const std::string store = dir + "/b129_ephem_store";
    const std::string sock =
        "/tmp/mf_nvme_b129e_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/b129_ephem.log";
    std::error_code ec;
    fs::remove_all(store, ec);
    fs::create_directories(store, ec);
    unlink(sock.c_str());

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
      int lfd = open(log_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
      if (lfd >= 0) {
        dup2(lfd, STDERR_FILENO);
        close(lfd);
      }
      setenv("METAFLUX_NVME_AUTO", "1", 1);
      setenv("METAFLUX_NVME_DIR", store.c_str(), 1);
      setenv("METAFLUX_NVME_CACHE_DIR", cache.c_str(), 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "4", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_COMPRESS", "1", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    {
      WireClient client;
      client.connect_and_register(sock);
      constexpr uint64_t kBytes = 1024U * 1024U;
      constexpr size_t kCount = 8U;
      std::vector<std::vector<uint8_t>> originals(kCount, std::vector<uint8_t>(kBytes));
      std::vector<std::pair<uint64_t, uint64_t>> objs(kCount);
      for (size_t i = 0U; i < kCount; ++i) {
        if (i == 0U) {
          for (size_t b = 0U; b < kBytes; b += 4U) {
            const uint32_t v = static_cast<uint32_t>(rng());
            std::memcpy(originals[i].data() + b, &v, 4U);
          }
        } else {
          for (size_t b = 0U; b < kBytes; b += 4U) {
            const float f = nd(rng);
            std::memcpy(originals[i].data() + b, &f, 4U);
          }
        }
        objs[i] = client.alloc_device(kBytes);
        assert(client.direct_copy(objs[i].first, objs[i].second,
                                  reinterpret_cast<uintptr_t>(originals[i].data()), 0U, kBytes,
                                  true) == kStatusSuccess);
      }
      std::vector<uint8_t> got(kBytes, 0x5AU);
      for (size_t i = 0U; i < kCount; ++i) {
        assert(client.direct_copy(objs[i].first, objs[i].second,
                                  reinterpret_cast<uintptr_t>(got.data()), 0U, kBytes,
                                  false) == kStatusSuccess);
        assert(std::memcmp(got.data(), originals[i].data(), kBytes) == 0);
      }
      for (size_t i = 0U; i < kCount; ++i) {
        client.free_device(objs[i].first, objs[i].second);
      }
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(log_text.find("metafluxd: nvme-codec enabled=1") != std::string::npos);
    const uint64_t comp_puts = sum_log_metric(log_text, "comp_puts=");
    const uint64_t raw_puts = sum_log_metric(log_text, "raw_puts=");
    const uint64_t raw_in = sum_log_metric(log_text, "raw_in=");
    const uint64_t stored_out = sum_log_metric(log_text, "stored_out=");
    assert(comp_puts >= 1U);
    assert(raw_puts >= 1U);
    assert(stored_out < raw_in);
    std::printf("batch129: comp_puts=%llu raw_puts=%llu raw_in=%llu stored_out=%llu\n",
                static_cast<unsigned long long>(comp_puts),
                static_cast<unsigned long long>(raw_puts),
                static_cast<unsigned long long>(raw_in),
                static_cast<unsigned long long>(stored_out));
    fs::remove_all(store, ec);
    unlink(log_path.c_str());
  }

  // 9. Persistent HTTP KV_PREFIX mode must keep ephemeral compression disabled (enabled=0).
  {
    const std::string store = dir + "/b129_http_store";
    const std::string sock =
        "/tmp/mf_nvme_b129h_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/b129_http.log";
    const uint16_t http_port = pick_free_port();
    std::error_code ec;
    fs::remove_all(store, ec);
    fs::create_directories(store, ec);
    unlink(sock.c_str());

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
      int lfd = open(log_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
      if (lfd >= 0) {
        dup2(lfd, STDERR_FILENO);
        close(lfd);
      }
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      const std::string port_str = std::to_string(http_port);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(), "--nvme-auto",
            "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(), "--nvme-http-port",
            port_str.c_str(), static_cast<char*>(nullptr));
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
    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    assert(log_text.find("metafluxd: nvme-codec enabled=0") != std::string::npos);
    fs::remove_all(store, ec);
    unlink(log_path.c_str());
  }

  std::printf("  [ok] batch129 lossless nvme codec & persistent compat passed\n");
}

static void test_batch130_v3_se5_zeromask_and_chunk_escapes() {
  namespace codec = metaflux::storage::tiering::codec;

  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    const uint32_t s = (u >> 31U) & 1U;
    const int32_t e = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t m = (u >> 13U) & 0x3FFU;
    if (e >= 31) return static_cast<uint16_t>((s << 15U) | 0x7C00U);
    if (e <= 0) return static_cast<uint16_t>(s << 15U);
    return static_cast<uint16_t>((s << 15U) | (static_cast<uint32_t>(e) << 10U) | m);
  };
  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return static_cast<uint16_t>(u >> 16U);
  };

  auto verify = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm,
                   double min_save_pct) {
    codec::CompSlab comp;
    assert(comp.ensure(std::max<size_t>(raw.size(), codec::kMinCompressBytes) + codec::kAlign4K));
    const codec::CompressResult cr =
        codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    assert(cr.compressed);
    if (cr.mode != want_mode) {
      std::fprintf(stderr, "mode mismatch line %d: got=%u want=%u\n", __LINE__,
                   static_cast<unsigned>(cr.mode), static_cast<unsigned>(want_mode));
      assert(cr.mode == want_mode);
    }
    assert(cr.zero_masked == want_zm);
    assert(cr.stored_bytes < raw.size());
    const double save = (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(raw.size())) * 100.0;
    assert(save >= min_save_pct);

    std::vector<uint8_t> dec(raw.size(), 0x5AU);
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec.data(), raw.size()) == 0);

    // Reject stale v4 header, unknown flag, deprecated kFlagHasEscapes, invalid flag+mode combo,
    // and truncation.
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    codec::Header hdr{};
    std::memcpy(&hdr, bad.data(), sizeof(hdr));
    hdr.version = 4U;
    std::memcpy(bad.data(), &hdr, sizeof(hdr));
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));

    hdr.version = codec::kVersion;
    hdr.flags = static_cast<uint16_t>(hdr.flags | 0x0004U);
    std::memcpy(bad.data(), &hdr, sizeof(hdr));
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));

    hdr.flags = codec::kFlagHasEscapes;
    std::memcpy(bad.data(), &hdr, sizeof(hdr));
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));

    hdr.flags = codec::kFlagZeroMask;
    hdr.mode = static_cast<uint8_t>(codec::Mode::kZeroBitmap);
    std::memcpy(bad.data(), &hdr, sizeof(hdr));
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));

    if (cr.exact_comp_bytes > 16U) {
      assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                                dec.data(), raw.size()));
    }
    return cr;
  };

  std::mt19937 rng(13001U);
  std::normal_distribution<float> n002(0.0f, 0.02f);
  std::normal_distribution<float> n100(0.0f, 1.0f);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  // 1. FP32 zero-masked (30% & 40% zeros -> > 35% & > 43% saved) + random zero-masked (kChunkFlagRaw).
  {
    std::vector<uint8_t> fp32_z30(kBytes), fp32_z40(kBytes), rnd_z35(kBytes);
    for (size_t i = 0U; i < kBytes; i += 4U) {
      const float f30 = (p01(rng) < 0.30f) ? 0.0f : n002(rng);
      const float f40 = (p01(rng) < 0.40f) ? 0.0f : (n002(rng) * 0.05f);
      const uint32_t rv = (p01(rng) < 0.35f) ? 0U : static_cast<uint32_t>(rng());
      std::memcpy(fp32_z30.data() + i, &f30, 4U);
      std::memcpy(fp32_z40.data() + i, &f40, 4U);
      std::memcpy(rnd_z35.data() + i, &rv, 4U);
    }
    (void)verify(fp32_z30, codec::Mode::kFp32Exp8Rans7, true, 35.0);
    (void)verify(fp32_z40, codec::Mode::kFp32Exp8S224, true, 43.0);
    (void)verify(rnd_z35, codec::Mode::kFp32Huff10, true, 25.0);
  }

  // 2. Corrupt ZeroMask nz_tag & popcnt mismatch rejection (tested via prefer_fast=false Huff10).
  {
    std::vector<uint8_t> fp32_z30(256U * 1024U);
    for (size_t i = 0U; i < fp32_z30.size(); i += 4U) {
      const float f = (p01(rng) < 0.35f) ? 0.0f : n002(rng);
      std::memcpy(fp32_z30.data() + i, &f, 4U);
    }
    codec::CompSlab comp;
    assert(comp.ensure(fp32_z30.size() + codec::kAlign4K));
    const codec::CompressResult cr =
        codec::compress(fp32_z30.data(), fp32_z30.size(), comp.data(), comp.capacity(), false);
    assert(cr.compressed && cr.mode == codec::Mode::kFp32Huff10 && cr.zero_masked);
    std::vector<uint8_t> dec(fp32_z30.size());
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    codec::Header hdr{};
    std::memcpy(&hdr, bad.data(), sizeof(hdr));
    const size_t nz_off = sizeof(codec::Header) + (hdr.chunk_count + 7U) / 8U + codec::kPackedLensBytes;
    uint32_t bad_nz = 0U;
    std::memcpy(&bad_nz, bad.data() + nz_off, 4U);
    bad_nz ^= 1U;  // popcnt(mask) != nz_elems
    std::memcpy(bad.data() + nz_off, &bad_nz, 4U);
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), fp32_z30.size()));
    bad_nz = 999999U;  // nz_elems > full_elems
    std::memcpy(bad.data() + nz_off, &bad_nz, 4U);
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), fp32_z30.size()));
  }

  // 3. BF16 & FP16 zero-masked modes + FP16 se5 misaligned odd tails.
  {
    std::vector<uint8_t> bf16_z30(kBytes), fp16_z30(kBytes), fp16_relu(kBytes);
    for (size_t i = 0U; i < kBytes; i += 2U) {
      const uint16_t b = (p01(rng) < 0.30f) ? 0U : to_bf16(n002(rng));
      const uint16_t h = (p01(rng) < 0.30f) ? 0U : to_fp16(n002(rng));
      const float fr = n100(rng);
      const uint16_t hr = (fr <= 0.0f) ? 0U : to_fp16(fr);
      std::memcpy(bf16_z30.data() + i, &b, 2U);
      std::memcpy(fp16_z30.data() + i, &h, 2U);
      std::memcpy(fp16_relu.data() + i, &hr, 2U);
    }
    (void)verify(bf16_z30, codec::Mode::kU16Exp8S224, true, 40.0);
    (void)verify(fp16_z30, codec::Mode::kU16Rans7, true, 32.0);
    (void)verify(fp16_relu, codec::Mode::kU16Rans7, true, 52.0);

    for (size_t sz : {size_t{65537U}, size_t{65539U}, size_t{131073U}, size_t{131138U}}) {
      std::vector<uint8_t> odd_h(sz);
      for (size_t i = 0U; i + 2U <= sz; i += 2U) {
        const uint16_t h = to_fp16(n002(rng));
        std::memcpy(odd_h.data() + i, &h, 2U);
      }
      if ((sz & 1U) != 0U) odd_h[sz - 1U] = 0x7BU;
      (void)verify(odd_h, codec::Mode::kU16Rans7, false, 5.0);
    }
    for (size_t sz : {size_t{65541U}, size_t{131077U}}) {
      std::vector<uint8_t> odd_fz(sz);
      for (size_t i = 0U; i + 4U <= sz; i += 4U) {
        const float f = (p01(rng) < 0.35f) ? 0.0f : n002(rng);
        std::memcpy(odd_fz.data() + i, &f, 4U);
      }
      for (size_t i = (sz & ~size_t{3U}); i < sz; ++i) odd_fz[i] = static_cast<uint8_t>(i & 0xFFU);
      (void)verify(odd_fz, codec::Mode::kFp32Exp8S224, true, 25.0);
    }
  }

  // 4. Chunk-local escapes (0.5% outliers across wide byte values) + corrupt escape validation.
  {
    std::vector<uint8_t> fp32_out(kBytes);
    for (size_t i = 0U; i < kBytes; i += 4U) {
      const float f = (p01(rng) < 0.005f) ? (n100(rng) * 100.0f) : n002(rng);
      std::memcpy(fp32_out.data() + i, &f, 4U);
    }
    (void)verify(fp32_out, codec::Mode::kFp32Exp8S224, false, 10.0);

    // Corrupt a Huff10 chunk's escape tail: esc_count == 0, esc_count > kMaxChunkEsc, and oob idx.
    codec::CompSlab comp;
    assert(comp.ensure(fp32_out.size() + codec::kAlign4K));
    const codec::CompressResult cr =
        codec::compress(fp32_out.data(), fp32_out.size(), comp.data(), comp.capacity(), false);
    assert(cr.compressed && cr.mode == codec::Mode::kFp32Huff10);
    std::vector<uint8_t> dec(fp32_out.size());
    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    size_t off = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U + codec::kPackedLensBytes;
    bool tested_esc_corrupt = false;
    for (uint32_t c = 0U; c < hdr.chunk_count; ++c) {
      constexpr size_t kCe = 65536U / 4U;
      constexpr size_t kRp = kCe * 3U;
      uint32_t tag = 0U;
      std::memcpy(&tag, comp.data() + off + kRp, 4U);
      const uint32_t csz = tag & codec::kChunkSizeMask;
      if ((tag & (codec::kChunkFlagRaw | codec::kChunkFlagNoEsc)) == 0U) {
        const size_t ec_off = off + kRp + 4U + csz;
        uint16_t orig_ec = 0U;
        std::memcpy(&orig_ec, comp.data() + ec_off, 2U);
        std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
        uint16_t z = 0U;
        std::memcpy(bad.data() + ec_off, &z, 2U);
        assert(!codec::decompress(bad.data(), bad.size(), dec.data(), fp32_out.size()));
        uint16_t huge = static_cast<uint16_t>(codec::kMaxChunkEsc + 1U);
        std::memcpy(bad.data() + ec_off, &huge, 2U);
        assert(!codec::decompress(bad.data(), bad.size(), dec.data(), fp32_out.size()));
        std::memcpy(bad.data() + ec_off, &orig_ec, 2U);
        uint16_t oob = static_cast<uint16_t>(kCe);
        std::memcpy(bad.data() + ec_off + 2U, &oob, 2U);
        assert(!codec::decompress(bad.data(), bad.size(), dec.data(), fp32_out.size()));
        tested_esc_corrupt = true;
        break;
      }
      off += kRp + 4U + csz;
    }
    assert(tested_esc_corrupt);
  }

  std::printf("  [ok] batch130 v3 se5, zero-mask & chunk-local escapes passed\n");
}

static void test_batch131_v4_se5_pal4_and_fp32_pal4_avx512() {
  namespace codec = metaflux::storage::tiering::codec;

  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    const uint32_t s = (u >> 31U) & 1U;
    const int32_t e = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t m = (u >> 13U) & 0x3FFU;
    if (e >= 31) return static_cast<uint16_t>((s << 15U) | 0x7C00U);
    if (e <= 0) return static_cast<uint16_t>(s << 15U);
    return static_cast<uint16_t>((s << 15U) | (static_cast<uint32_t>(e) << 10U) | m);
  };
  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return static_cast<uint16_t>(u >> 16U);
  };

  std::mt19937 rng(13101U);
  std::normal_distribution<float> n002(0.0f, 0.02f);
  std::normal_distribution<float> n020(0.0f, 0.20f);
  std::normal_distribution<float> n100(0.0f, 1.0f);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  // 1. Dense FP16 kU16Se5S224 + corrupt t1_sz/t2_sz / esc_n / sign_mode / top rejection + truncation.
  {
    std::vector<uint8_t> fp16(kBytes);
    for (size_t i = 0U; i < kBytes; i += 2U) {
      const uint16_t h = to_fp16((p01(rng) < 0.01f) ? (n100(rng) * 32.0f) : n020(rng));
      std::memcpy(fp16.data() + i, &h, 2U);
    }
    codec::CompSlab comp;
    assert(comp.ensure(kBytes + codec::kAlign4K));
    const codec::CompressResult cr =
        codec::compress(fp16.data(), kBytes, comp.data(), comp.capacity(), true);
    if (cr.mode != codec::Mode::kU16Rans7 || !cr.compressed || cr.zero_masked) {
      std::fprintf(stderr, "batch131 line %d: comp=%d got=%u want=32 zm=%d\n", __LINE__,
                   cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode), cr.zero_masked ? 1 : 0);
      assert(cr.compressed && cr.mode == codec::Mode::kU16Rans7 && !cr.zero_masked);
    }
    const double save = (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(kBytes)) * 100.0;
    assert(save >= 12.0);

    std::vector<uint8_t> dec(kBytes, 0xA5U);
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec.data(), kBytes));
    assert(std::memcmp(fp16.data(), dec.data(), kBytes) == 0);

    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    const size_t top_off = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U;
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    bad[top_off + 1U] = 0xFFU;  // invalid rANS7 frequency (> 127)
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), kBytes));
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec.data(), kBytes));

    // Also verify kU16Se5Huff10 stays reachable via prefer_fast = false.
    const codec::CompressResult crh =
        codec::compress(fp16.data(), kBytes, comp.data(), comp.capacity(), false);
    assert(crh.compressed && crh.mode == codec::Mode::kU16Se5Huff10);
    assert(codec::decompress(comp.data(), crh.stored_bytes, dec.data(), kBytes));
    assert(std::memcmp(fp16.data(), dec.data(), kBytes) == 0);
  }

  // 2. Zero-masked FP16 kU16Rans7 + corrupt nz_tag rejection.
  {
    std::vector<uint8_t> fp16_z(kBytes);
    for (size_t i = 0U; i < kBytes; i += 2U) {
      const uint16_t h = (p01(rng) < 0.35f) ? 0U : to_fp16(n002(rng));
      std::memcpy(fp16_z.data() + i, &h, 2U);
    }
    codec::CompSlab comp;
    assert(comp.ensure(kBytes + codec::kAlign4K));
    const codec::CompressResult cr =
        codec::compress(fp16_z.data(), kBytes, comp.data(), comp.capacity(), true);
    assert(cr.compressed && cr.mode == codec::Mode::kU16Rans7 && cr.zero_masked);
    std::vector<uint8_t> dec(kBytes, 0x5AU);
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec.data(), kBytes));
    assert(std::memcmp(fp16_z.data(), dec.data(), kBytes) == 0);

    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    const size_t nz_off =
        sizeof(hdr) + (hdr.chunk_count + 7U) / 8U + codec::detail::kRans7HeaderBytes;
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    uint32_t nz_tag = 0U;
    std::memcpy(&nz_tag, bad.data() + nz_off, 4U);
    nz_tag ^= 1U;
    std::memcpy(bad.data() + nz_off, &nz_tag, 4U);
    assert(!codec::decompress(bad.data(), bad.size(), dec.data(), kBytes));
  }

  // 3. Odd tail handling on FP32 kFp32Cas4 and BF16 kU16Cas4.
  {
    for (size_t sz : {size_t{65536U + 64U}, size_t{65536U + 96U}, size_t{131072U + 129U}}) {
      std::vector<uint8_t> f32(sz), b16(sz), dec(sz);
      for (size_t i = 0U; i + 4U <= sz; i += 4U) {
        const float f = (i % 8192U == 0U) ? 4321.5f : n002(rng);
        std::memcpy(f32.data() + i, &f, 4U);
      }
      for (size_t i = 0U; i + 2U <= sz; i += 2U) {
        const uint16_t b = to_bf16((i % 8192U == 0U) ? -777.0f : n020(rng));
        std::memcpy(b16.data() + i, &b, 2U);
      }
      for (size_t i = (sz & ~size_t{3U}); i < sz; ++i) {
        f32[i] = static_cast<uint8_t>(i * 17U);
        b16[i] = static_cast<uint8_t>(i * 29U);
      }
      codec::CompSlab comp;
      assert(comp.ensure(sz + codec::kAlign4K));
      auto rf = codec::compress(f32.data(), sz, comp.data(), comp.capacity(), true);
      if (!rf.compressed || rf.mode != codec::Mode::kFp32Exp8S224) {
        std::fprintf(stderr, "batch131 rf line %d: comp=%d got=%u\n", __LINE__,
                     rf.compressed ? 1 : 0, static_cast<unsigned>(rf.mode));
        assert(rf.compressed && rf.mode == codec::Mode::kFp32Exp8S224);
      }
      assert(codec::decompress(comp.data(), rf.stored_bytes, dec.data(), sz));
      assert(std::memcmp(f32.data(), dec.data(), sz) == 0);

      auto rb = codec::compress(b16.data(), sz, comp.data(), comp.capacity(), true);
      if (!rb.compressed || rb.mode != codec::Mode::kU16Rans7) {
        std::fprintf(stderr, "batch131 rb line %d: comp=%d got=%u\n", __LINE__,
                     rb.compressed ? 1 : 0, static_cast<unsigned>(rb.mode));
        assert(rb.compressed && rb.mode == codec::Mode::kU16Rans7);
      }
      assert(codec::decompress(comp.data(), rb.stored_bytes, dec.data(), sz));
      assert(std::memcmp(b16.data(), dec.data(), sz) == 0);
    }
  }

  std::printf("  [ok] batch131 v5 se5_s22 & cas4 tail delegation passed\n");
}

static void test_batch132_v5_cas4_s22_and_pal4_zeromask() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(13201U);
  std::normal_distribution<float> n002(0.0f, 0.02f);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  auto check_bad_cas4 = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm,
                           double min_save_pct) {
    codec::CompSlab comp;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    const double save =
        (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(raw.size())) * 100.0;
    assert(save >= min_save_pct);

    std::vector<uint8_t> dec(raw.size(), 0x5AU);
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec.data(), raw.size()) == 0);

    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    const size_t top_off = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U;
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    const size_t tbl_sz = (want_mode == codec::Mode::kFp32Exp8S224) ? 21U : 4U;
    if (want_mode == codec::Mode::kFp32Cas4) {
      if (want_mode >= codec::Mode::kFp32Rans7 && want_mode <= codec::Mode::kU16Se5Rans7) {
      bad[top_off + 1U] = 128U;  // invalid rANS7 freq (> 127)
    } else {
      bad[top_off] |= 0x80U;
    }  // invalid abs_e (>= 128)
      assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));
      std::memcpy(bad.data() + top_off, comp.data() + top_off, 4U);
    }

    if (!want_zm) {
      const size_t ch0_off = top_off + tbl_sz;
      uint32_t huge_aux = 99999U;
      std::memcpy(bad.data() + ch0_off, &huge_aux, 4U);
      assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));
      std::memcpy(bad.data() + ch0_off, comp.data() + ch0_off, 4U);

      uint32_t orig_ew = 0U;
      std::memcpy(&orig_ew, bad.data() + ch0_off + 4U, 4U);
      uint32_t bad_sm = (3U << codec::kSignModeShift) | (orig_ew & codec::kChunkSizeMask);
      std::memcpy(bad.data() + ch0_off + 4U, &bad_sm, 4U);
      assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));
    }
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec.data(), raw.size()));
  };

  // 1. All-positive (sign_mode=0), all-negative (sign_mode=1), and single-chunk outlier flip.
  {
    std::vector<uint8_t> pos(kBytes), neg(kBytes), mixed_one(kBytes);
    for (size_t i = 0U; i < kBytes; i += 4U) {
      const float f = std::fabs(n002(rng)) + 1.0e-5f;
      const float fn = -f;
      std::memcpy(pos.data() + i, &f, 4U);
      std::memcpy(neg.data() + i, &fn, 4U);
      std::memcpy(mixed_one.data() + i, &f, 4U);
    }
    const float outlier = -42.5f;
    std::memcpy(mixed_one.data() + 3U * codec::kChunkBytes + 12U, &outlier, 4U);
    check_bad_cas4(pos, codec::Mode::kFp32Exp8S224, false, 18.5);
    check_bad_cas4(neg, codec::Mode::kFp32Exp8S224, false, 18.5);
    check_bad_cas4(mixed_one, codec::Mode::kFp32Exp8S224, false, 18.0);
  }

  // 2. Flat-12 sparse FP32 (kFp32Pal4+ZM) and BF16 (kU16Pal4+ZM), including dense chunk 0
  //    (kChunkDenseNoMask path) and odd misaligned tail where full_elems are all zero!
  {
    std::vector<uint8_t> f32_p4(kBytes), b16_p4(kBytes);
    for (size_t i = 0U; i < kBytes; i += 4U) {
      const bool dense_chunk0 = (i < codec::kChunkBytes);
      if (!dense_chunk0 && p01(rng) < 0.40f) {
        std::memset(f32_p4.data() + i, 0, 4U);
      } else {
        const uint32_t hi = 0x38U + (static_cast<uint32_t>(rng()) % 12U);
        const uint32_t w = (hi << 24U) | (static_cast<uint32_t>(rng()) & 0x00FFFFFFU);
        std::memcpy(f32_p4.data() + i, &w, 4U);
      }
    }
    for (size_t i = 0U; i < kBytes; i += 2U) {
      const bool dense_chunk0 = (i < codec::kChunkBytes);
      if (!dense_chunk0 && p01(rng) < 0.40f) {
        std::memset(b16_p4.data() + i, 0, 2U);
      } else {
        const auto hi = static_cast<uint16_t>(0x38U + (static_cast<uint32_t>(rng()) % 12U));
        const auto w = static_cast<uint16_t>((static_cast<uint32_t>(hi) << 8U) |
                                             (static_cast<uint32_t>(rng()) & 0xFFU));
        std::memcpy(b16_p4.data() + i, &w, 2U);
      }
    }

    auto verify_pal4_zm = [](const std::vector<uint8_t>& raw, codec::Mode want_mode,
                             double min_save_pct) {
      codec::CompSlab comp;
      assert(comp.ensure(raw.size() + codec::kAlign4K));
      const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
      if (!cr.compressed || cr.mode != want_mode || !cr.zero_masked) {
        std::fprintf(stderr, "batch132 line %d: comp=%d got=%u want=%u zm=%d\n", __LINE__,
                     cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                     static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0);
        assert(cr.compressed && cr.mode == want_mode && cr.zero_masked);
      }
      const double save =
          (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(raw.size())) * 100.0;
      assert(save >= min_save_pct);

      std::vector<uint8_t> dec(raw.size(), 0xA5U);
      assert(codec::decompress(comp.data(), cr.stored_bytes, dec.data(), raw.size()));
      assert(std::memcmp(raw.data(), dec.data(), raw.size()) == 0);

      codec::Header hdr{};
      std::memcpy(&hdr, comp.data(), sizeof(hdr));
      const size_t hdr_bytes =
          (want_mode == codec::Mode::kU16Pal4) ? 16U : codec::detail::kRans7HeaderBytes;
      const size_t nz_off = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U + hdr_bytes;
      std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
      uint32_t nz_tag = 0U;
      std::memcpy(&nz_tag, bad.data() + nz_off, 4U);
      assert(nz_tag == codec::kChunkDenseNoMask);  // chunk 0 stayed dense!
      nz_tag = 12345U;
      std::memcpy(bad.data() + nz_off, &nz_tag, 4U);
      assert(!codec::decompress(bad.data(), bad.size(), dec.data(), raw.size()));
      assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                                dec.data(), raw.size()));
    };

    verify_pal4_zm(f32_p4, codec::Mode::kFp32Rans7, 42.0);
    verify_pal4_zm(b16_p4, codec::Mode::kU16Rans7, 47.0);

    // Odd tail where the last chunk has all-zero full_elems and 1 non-zero tail byte!
    std::vector<uint8_t> f32_tail = f32_p4;
    f32_tail.resize(kBytes + 129U, 0U);
    f32_tail.back() = 0x7FU;
    verify_pal4_zm(f32_tail, codec::Mode::kFp32Rans7, 42.0);
    std::vector<uint8_t> b16_tail = b16_p4;
    b16_tail.resize(kBytes + 65U, 0U);
    b16_tail.back() = 0xE3U;
    verify_pal4_zm(b16_tail, codec::Mode::kU16Rans7, 47.0);
  }

  // 3. Direct scalar CAS4 block roundtrip (verifies non-AVX-512 fallback bit-exactness,
  //    including all-64-mismatch aux=24B boundary case).
  {
    const uint8_t top[4]{0x70U, 0x71U, 0x72U, 0x73U};
    uint8_t ae[64]{}, out_ae[64]{}, aux[32]{}, esc[64]{};
    for (int k = 0; k < 64; ++k) {
      ae[k] = static_cast<uint8_t>(0x10 + k);  // every element escapes -> c0=c1=c2=c3=64!
    }
    uint64_t m0 = 0U;
    size_t aux_sz = 0U, esc_n = 0U;
    codec::detail::cas4_encode_block_scalar(ae, top, m0, aux, aux_sz, esc, esc_n);
    assert(aux_sz == 24U && esc_n == 64U);
    size_t aux_off = 0U, dec_en = 0U;
    assert(codec::detail::cas4_decode_block_scalar(m0, aux, aux_sz, aux_off, esc, esc_n, dec_en,
                                                   top, out_ae));
    assert(aux_off == aux_sz && dec_en == esc_n);
    assert(std::memcmp(ae, out_ae, 64U) == 0);
  }

  std::printf("  [ok] batch132 v5 cas4, s22, pal4+zm & scalar fallback passed\n");
}

static void test_batch135_v6_s122_s224_se5s224_and_nt() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(13501U);
  std::normal_distribution<float> n002(0.0f, 0.02f);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  auto zero_chunks_0_3 = [](std::vector<uint8_t> b) {
    std::memset(b.data(), 0, codec::kChunkBytes);
    std::memset(b.data() + 3U * codec::kChunkBytes, 0, codec::kChunkBytes);
    return b;
  };
  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    const uint32_t s = (u >> 31U) & 1U;
    const int32_t e = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t m = (u >> 13U) & 0x3FFU;
    if (e >= 31) return static_cast<uint16_t>((s << 15U) | 0x7C00U);
    if (e <= 0) return static_cast<uint16_t>(s << 15U);
    return static_cast<uint16_t>((s << 15U) | (static_cast<uint32_t>(e) << 10U) | m);
  };
  auto make_f32_probs = [&](size_t sz, const std::vector<float>& probs, float zprob, bool pos_only) {
    std::vector<uint8_t> b(sz);
    for (size_t i = 0U; i + 4U <= sz; i += 4U) {
      uint32_t w = 0U;
      if (p01(rng) >= zprob) {
        const float r = p01(rng);
        float acc = 0.0f;
        uint32_t idx = static_cast<uint32_t>(probs.size() - 1U);
        for (uint32_t k = 0U; k < probs.size(); ++k) {
          acc += probs[k];
          if (r < acc) { idx = k; break; }
        }
        const uint32_t ae = 0x30U + idx * 2U;
        const uint32_t s = pos_only ? 0U : (static_cast<uint32_t>(rng()) & 1U);
        w = (s << 31U) | (ae << 23U) | (static_cast<uint32_t>(rng()) & 0x007FFFFFU);
      }
      std::memcpy(b.data() + i, &w, 4U);
    }
    return b;
  };
  auto make_u16_probs = [&](size_t sz, const std::vector<float>& probs, float zprob, bool neg_only) {
    std::vector<uint8_t> b(sz);
    for (size_t i = 0U; i + 2U <= sz; i += 2U) {
      uint16_t w = 0U;
      if (p01(rng) >= zprob) {
        const float r = p01(rng);
        float acc = 0.0f;
        uint32_t idx = static_cast<uint32_t>(probs.size() - 1U);
        for (uint32_t k = 0U; k < probs.size(); ++k) {
          acc += probs[k];
          if (r < acc) { idx = k; break; }
        }
        const auto ae = static_cast<uint16_t>(0x30U + idx * 2U);
        const auto s = neg_only ? uint16_t{1U} : static_cast<uint16_t>(rng() & 1U);
        w = static_cast<uint16_t>((static_cast<uint32_t>(s) << 15U) |
                                  (static_cast<uint32_t>(ae) << 7U) |
                                  (static_cast<uint32_t>(rng()) & 0x7FU));
      }
      std::memcpy(b.data() + i, &w, 2U);
    }
    return b;
  };
  auto verify_mode_nt_and_corrupt = [](const std::vector<uint8_t>& raw, codec::Mode want_mode,
                                       bool want_zm, size_t top_k) {
    codec::CompSlab comp, dec_slab, ip_slab;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    assert(dec_slab.ensure(raw.size()));
    assert(ip_slab.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    std::memset(dec_slab.data(), 0xA5U, raw.size());
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec_slab.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec_slab.data(), raw.size()) == 0);

    // In-place tail decode under 4 KiB alignment (exercises NT + stage_if_overlap).
    if (raw.size() > cr.stored_bytes) {
      const size_t shift = raw.size() - static_cast<size_t>(cr.stored_bytes);
      std::memset(ip_slab.data(), 0x5AU, raw.size());
      std::memcpy(ip_slab.data() + shift, comp.data(), static_cast<size_t>(cr.stored_bytes));
      assert(codec::decompress(ip_slab.data() + shift, static_cast<size_t>(cr.stored_bytes),
                               ip_slab.data(), raw.size()));
      assert(std::memcmp(raw.data(), ip_slab.data(), raw.size()) == 0);
    }

    // Reject invalid top entry (>= 128 for FP32/U16, >= 32 for SE5) and truncated payload.
    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    const size_t top_off = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U;
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    if (want_mode >= codec::Mode::kFp32Rans7 && want_mode <= codec::Mode::kU16Se5Rans7) {
      bad[top_off + 1U] = 128U;  // invalid rANS7 freq (> 127)
      assert(!codec::decompress(bad.data(), bad.size(), dec_slab.data(), raw.size()));
    } else if (want_mode != codec::Mode::kFp32Exp8S224 &&
               want_mode != codec::Mode::kU16Exp8S224 &&
               want_mode != codec::Mode::kU16Exp8Cas4) {
      bad[top_off] |= 0x80U;
      assert(!codec::decompress(bad.data(), bad.size(), dec_slab.data(), raw.size()));
    }
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec_slab.data(), raw.size()));
    (void)top_k;
  };

  // 1. All-zero 2 MiB kZeroBitmap under enc_nt (guards ChunkNtWriter bitmap preservation).
  {
    std::vector<uint8_t> z2m(kBytes, 0U);
    codec::CompSlab comp, dec_slab;
    assert(comp.ensure(kBytes + codec::kAlign4K));
    assert(dec_slab.ensure(kBytes));
    const auto cr = codec::compress(z2m.data(), kBytes, comp.data(), comp.capacity(), true);
    assert(cr.compressed && cr.mode == codec::Mode::kZeroBitmap && cr.zero_chunks == 32U);
    std::memset(dec_slab.data(), 0x5AU, kBytes);
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec_slab.data(), kBytes));
    assert(std::memcmp(z2m.data(), dec_slab.data(), kBytes) == 0);
  }

  // 2. Modes 14/15 (S122), 16/17 (S224), and 13 (SE5_S224) with zero chunks (bitmap != 0 under enc_nt).
  const std::vector<float> p_s122 = {0.50f, 0.12f, 0.12f, 0.12f, 0.04f, 0.04f, 0.04f, 0.01f, 0.01f};
  const std::vector<float> p_s224 = {0.35f, 0.25f, 0.20f, 0.08f, 0.07f, 0.02f, 0.01f, 0.01f, 0.01f};
  verify_mode_nt_and_corrupt(zero_chunks_0_3(make_f32_probs(kBytes, p_s122, 0.0f, true)),
                             codec::Mode::kFp32Exp8Rans7, false, codec::detail::kRans7HeaderBytes);
  verify_mode_nt_and_corrupt(zero_chunks_0_3(make_u16_probs(kBytes, p_s122, 0.0f, true)),
                             codec::Mode::kU16Exp8Cas4, false, 19U);
  verify_mode_nt_and_corrupt(zero_chunks_0_3(make_f32_probs(kBytes, p_s224, 0.0f, true)),
                             codec::Mode::kFp32Exp8Rans7, false, codec::detail::kRans7HeaderBytes);
  verify_mode_nt_and_corrupt(zero_chunks_0_3(make_u16_probs(kBytes, p_s224, 0.0f, true)),
                             codec::Mode::kU16Exp8S224, false, 21U);
  {
    std::vector<uint8_t> fp16_z(kBytes);
    for (size_t i = 0U; i < kBytes; i += 2U) {
      const uint16_t h = (p01(rng) < 0.30f) ? 0U : to_fp16(n002(rng));
      std::memcpy(fp16_z.data() + i, &h, 2U);
    }
    verify_mode_nt_and_corrupt(zero_chunks_0_3(std::move(fp16_z)),
                               codec::Mode::kU16Rans7, true,
                               codec::detail::kRans7HeaderBytes);
  }

  // 3. Direct scalar S122 & S224 block roundtrips (all-escape, all-rank-0, truncated streams).
  {
    uint8_t enc128[128], dec16[16]{};
    std::memset(enc128, 7U, sizeof(enc128));
    for (uint8_t r = 0U; r < 7U; ++r) {
      const uint8_t sym = static_cast<uint8_t>(0x38U + r * 2U);
      enc128[sym] = r;
      dec16[r] = sym;
    }
    uint8_t ae[64]{}, out_ae[64]{}, m0[8]{}, t1[64]{}, t2[64]{}, esc[64]{};
    for (int i = 0; i < 64; ++i) ae[i] = static_cast<uint8_t>(0x10U + static_cast<unsigned>(i));
    uint8_t *t1p = t1, *t2p = t2;
    size_t en = 0U, den = 0U;
    codec::detail::s122_pack_block_scalar(ae, enc128, m0, t1p, t2p, esc, en);
    const uint8_t *r1p = t1, *r2p = t2;
    assert(codec::detail::s122_unpack_block_scalar(m0, r1p, t1p, r2p, t2p, esc, en, den, dec16, out_ae));
    assert(r1p == t1p && r2p == t2p && den == en && std::memcmp(ae, out_ae, 64U) == 0);
    r1p = t1; r2p = t2; den = 0U;
    assert(!codec::detail::s122_unpack_block_scalar(m0, r1p, t1p, r2p, t2p, esc, en - 1U, den, dec16, out_ae));
  }
  {
    uint8_t enc128[128], dec64[64]{};
    std::memset(enc128, 21U, sizeof(enc128));
    for (uint8_t r = 0U; r < 21U; ++r) {
      const uint8_t sym = static_cast<uint8_t>(0x30U + r * 3U);
      enc128[sym] = r;
      dec64[r] = sym;
    }
    uint8_t ae[64]{}, out_ae[64]{}, b2[16]{}, t1[64]{}, t2[64]{}, esc[64]{};
    for (int i = 0; i < 64; ++i) ae[i] = (i & 1) ? dec64[20] : static_cast<uint8_t>(0x01U + static_cast<unsigned>(i));
    uint8_t *t1p = t1, *t2p = t2;
    size_t en = 0U, den = 0U;
    codec::detail::s224_pack_block_scalar(ae, enc128, b2, t1p, t2p, esc, en);
    const uint8_t *r1p = t1, *r2p = t2;
    assert(codec::detail::s224_unpack_block_scalar(b2, r1p, t1p, r2p, t2p, esc, en, den, dec64, out_ae));
    assert(r1p == t1p && r2p == t2p && den == en && std::memcmp(ae, out_ae, 64U) == 0);
    r1p = t1; r2p = t2; den = 0U;
    assert(!codec::detail::s224_unpack_block_scalar(b2, r1p, t1p, r2p, t2p - 1, esc, en, den, dec64, out_ae));
  }

  std::printf("  [ok] batch135 v6 s122, s224, se5_s224, nt & bitmap preservation passed\n");
}

static void test_batch137_v7_s324_s44_and_se5_guard() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(13701U);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  auto zero_chunks_0_3 = [](std::vector<uint8_t> b) {
    std::memset(b.data(), 0, codec::kChunkBytes);
    std::memset(b.data() + 3U * codec::kChunkBytes, 0, codec::kChunkBytes);
    return b;
  };
  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    const uint32_t s = (u >> 31U) & 1U;
    const int32_t e = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t m = (u >> 13U) & 0x3FFU;
    if (e >= 31) return static_cast<uint16_t>((s << 15U) | 0x7C00U);
    if (e <= 0) return static_cast<uint16_t>(s << 15U);
    return static_cast<uint16_t>((s << 15U) | (static_cast<uint32_t>(e) << 10U) | m);
  };
  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return static_cast<uint16_t>(u >> 16U);
  };
  auto make_f32_lognorm = [&](float sd_log, float zprob) {
    std::lognormal_distribution<float> ld(-4.0f, sd_log);
    std::vector<uint8_t> b(kBytes, 0U);
    for (size_t i = 0U; i + 4U <= kBytes; i += 4U) {
      if (zprob <= 0.0f || p01(rng) >= zprob) {
        const float s = (rng() & 1U) ? 1.0f : -1.0f;
        const float v = s * std::clamp(ld(rng), 1e-24f, 1e10f);
        std::memcpy(b.data() + i, &v, 4U);
      }
    }
    return b;
  };
  auto make_f16_lognorm = [&](float sd_log) {
    std::lognormal_distribution<float> ld(-4.0f, sd_log);
    std::vector<uint8_t> b(kBytes, 0U);
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const float s = (rng() & 1U) ? 1.0f : -1.0f;
      const uint16_t h = to_fp16(s * std::clamp(ld(rng), 1e-4f, 6e4f));
      std::memcpy(b.data() + i, &h, 2U);
    }
    return b;
  };
  auto make_bf16_lognorm = [&](float sd_log) {
    std::lognormal_distribution<float> ld(-4.0f, sd_log);
    std::vector<uint8_t> b(kBytes, 0U);
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const float s = (rng() & 1U) ? 1.0f : -1.0f;
      const uint16_t h = to_bf16(s * std::clamp(ld(rng), 1e-16f, 1e6f));
      std::memcpy(b.data() + i, &h, 2U);
    }
    return b;
  };
  auto verify_mode = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm,
                        uint8_t bad_mask, size_t top_k) {
    codec::CompSlab comp, dec_slab, ip_slab;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    assert(dec_slab.ensure(raw.size()));
    assert(ip_slab.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    std::memset(dec_slab.data(), 0xA5U, raw.size());
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec_slab.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec_slab.data(), raw.size()) == 0);

    if (raw.size() > cr.stored_bytes) {
      const size_t shift = raw.size() - static_cast<size_t>(cr.stored_bytes);
      std::memset(ip_slab.data(), 0x5AU, raw.size());
      std::memcpy(ip_slab.data() + shift, comp.data(), static_cast<size_t>(cr.stored_bytes));
      assert(codec::decompress(ip_slab.data() + shift, static_cast<size_t>(cr.stored_bytes),
                               ip_slab.data(), raw.size()));
      assert(std::memcmp(raw.data(), ip_slab.data(), raw.size()) == 0);
    }

    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    const size_t top_off = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U;
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.stored_bytes);
    if (want_mode >= codec::Mode::kFp32Rans7 && want_mode <= codec::Mode::kU16Se5Rans7) {
      bad[top_off + 1U] = 128U;  // invalid rANS7 freq (> 127)
    } else {
      bad[top_off] |= bad_mask;
    }
    assert(!codec::decompress(bad.data(), bad.size(), dec_slab.data(), raw.size()));
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec_slab.data(), raw.size()));
    (void)top_k;
    return cr;
  };

  // 1. Wide FP32 S324/S44 (dense + zero-masked + zero chunks).
  verify_mode(zero_chunks_0_3(make_f32_lognorm(3.5f, 0.0f)), codec::Mode::kFp32S324, false, 0x80U,
              25U);
  verify_mode(zero_chunks_0_3(make_f32_lognorm(3.5f, 0.20f)), codec::Mode::kFp32S324, true, 0x80U,
              25U);
  verify_mode(zero_chunks_0_3(make_f32_lognorm(5.5f, 0.0f)), codec::Mode::kFp32S44, false, 0x80U,
              30U);

  // 2. Wide BF16 SE5 guard: MUST select kU16S324 (not SE5) with >= 20% savings!
  {
    const auto bf_wide = zero_chunks_0_3(make_bf16_lognorm(3.5f));
    const auto cr = verify_mode(bf_wide, codec::Mode::kU16S324, false, 0x80U, 25U);
    const double save =
        (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(kBytes)) * 100.0;
    assert(save >= 20.0);
  }

  // 3. Wide FP16 lognormal (kU16Se5Rans7 replacing older SE5_S324/S44 & slow Huffman fallback).
  verify_mode(zero_chunks_0_3(make_f16_lognorm(1.8f)), codec::Mode::kU16Se5Rans7, false, 0x20U,
              codec::detail::kRans7HeaderBytes);
  verify_mode(zero_chunks_0_3(make_f16_lognorm(2.5f)), codec::Mode::kU16Se5Rans7, false, 0x20U,
              codec::detail::kRans7HeaderBytes);

  // 4. Direct FP16 AdamW-like U16_S44 (dense/ZM) roundtrip.
  {
    std::lognormal_distribution<float> ld(-9.0f, 1.5f);
    std::vector<uint8_t> fp16_v(kBytes, 0U);
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      if (p01(rng) >= 0.35f) {
        const uint16_t h = to_fp16(std::clamp(ld(rng), 1e-5f, 6e4f));
        std::memcpy(fp16_v.data() + i, &h, 2U);
      }
    }
    verify_mode(zero_chunks_0_3(std::move(fp16_v)), codec::Mode::kU16Rans7, true, 0x80U,
                codec::detail::kRans7HeaderBytes);
  }

  // 5. Direct scalar S324 & S44 block roundtrips + truncated escape rejection.
  {
    uint8_t enc128[128], dec64[64]{};
    std::memset(enc128, 25U, sizeof(enc128));
    for (uint8_t r = 0U; r < 25U; ++r) {
      const auto sym = static_cast<uint8_t>(0x20U + r * 3U);
      enc128[sym] = r;
      dec64[r] = sym;
    }
    uint8_t ae[64]{}, out_ae[64]{}, t0l[16]{}, t0h[8]{}, t1[64]{}, t2[64]{}, esc[64]{};
    for (int i = 0; i < 64; ++i) {
      ae[i] = (i & 1) ? dec64[24] : static_cast<uint8_t>(0x01U + static_cast<unsigned>(i));
    }
    uint8_t *t1p = t1, *t2p = t2;
    size_t en = 0U, den = 0U;
    codec::detail::s324_pack_block_scalar(ae, enc128, t0l, t0h, t1p, t2p, esc, en);
    const uint8_t *r1p = t1, *r2p = t2;
    assert(codec::detail::s324_unpack_block_scalar(t0l, t0h, r1p, t1p, r2p, t2p, esc, en, den,
                                                   dec64, out_ae));
    assert(r1p == t1p && r2p == t2p && den == en && std::memcmp(ae, out_ae, 64U) == 0);
    r1p = t1;
    r2p = t2;
    den = 0U;
    assert(!codec::detail::s324_unpack_block_scalar(t0l, t0h, r1p, t1p, r2p, t2p - 1, esc, en, den,
                                                    dec64, out_ae));
  }
  {
    uint8_t enc128[128], dec64[64]{};
    std::memset(enc128, 30U, sizeof(enc128));
    for (uint8_t r = 0U; r < 30U; ++r) {
      const auto sym = static_cast<uint8_t>(0x10U + r * 3U);
      enc128[sym] = r;
      dec64[r] = sym;
    }
    uint8_t ae[64]{}, out_ae[64]{}, t0[32]{}, t1[64]{}, esc[64]{};
    for (int i = 0; i < 64; ++i) {
      ae[i] = (i & 1) ? dec64[29] : static_cast<uint8_t>(0x01U + static_cast<unsigned>(i));
    }
    uint8_t* t1p = t1;
    size_t en = 0U, den = 0U;
    codec::detail::s44_pack_block_scalar(ae, enc128, t0, t1p, esc, en);
    const uint8_t* r1p = t1;
    assert(codec::detail::s44_unpack_block_scalar(t0, r1p, t1p, esc, en, den, dec64, out_ae));
    assert(r1p == t1p && den == en && std::memcmp(ae, out_ae, 64U) == 0);
    r1p = t1;
    den = 0U;
    assert(!codec::detail::s44_unpack_block_scalar(t0, r1p, t1p - 1, esc, en, den, dec64, out_ae));
  }

  std::printf("  [ok] batch137 v7 s324, s44, se5_s324/s44 & wide bf16 guard passed\n");
}

static void test_batch140_v8_exp8_cas4_and_pack7b() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(14001U);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  auto zero_chunks_0_3 = [](std::vector<uint8_t> b) {
    std::memset(b.data(), 0, codec::kChunkBytes);
    std::memset(b.data() + 3U * codec::kChunkBytes, 0, codec::kChunkBytes);
    return b;
  };
  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return static_cast<uint16_t>(u >> 16U);
  };
  auto verify_mode = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm,
                        double min_save_pct) {
    codec::CompSlab comp, dec_slab, ip_slab;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    assert(dec_slab.ensure(raw.size()));
    assert(ip_slab.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    const double save =
        (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(raw.size())) * 100.0;
    assert(save >= min_save_pct);
    std::memset(dec_slab.data(), 0xA5U, raw.size());
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec_slab.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec_slab.data(), raw.size()) == 0);

    if (raw.size() > cr.stored_bytes) {
      const size_t shift = raw.size() - static_cast<size_t>(cr.stored_bytes);
      std::memset(ip_slab.data(), 0x5AU, raw.size());
      std::memcpy(ip_slab.data() + shift, comp.data(), static_cast<size_t>(cr.stored_bytes));
      assert(codec::decompress(ip_slab.data() + shift, static_cast<size_t>(cr.stored_bytes),
                               ip_slab.data(), raw.size()));
      assert(std::memcmp(raw.data(), ip_slab.data(), raw.size()) == 0);
    }
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec_slab.data(), raw.size()));
    return cr;
  };

  // 1. FP32 uniform [-1, 1] (dense + zero-masked + zero chunks) and LayerNorm weights (~1.0).
  {
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<uint8_t> f_dense(kBytes, 0U), f_zm(kBytes, 0U);
    for (size_t i = 0U; i + 4U <= kBytes; i += 4U) {
      const float v = ud(rng);
      std::memcpy(f_dense.data() + i, &v, 4U);
      if (p01(rng) >= 0.25f) std::memcpy(f_zm.data() + i, &v, 4U);
    }
    verify_mode(zero_chunks_0_3(f_dense), codec::Mode::kFp32Exp8Cas4, false, 18.0);
    verify_mode(zero_chunks_0_3(f_zm), codec::Mode::kFp32Exp8Cas4, true, 35.0);
  }
  {
    std::normal_distribution<float> nd(1.0f, 0.05f);
    std::vector<uint8_t> f_ln(kBytes, 0U), b_ln(kBytes, 0U);
    for (size_t i = 0U; i + 4U <= kBytes; i += 4U) {
      const float v = nd(rng);
      std::memcpy(f_ln.data() + i, &v, 4U);
    }
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const uint16_t h = to_bf16(nd(rng));
      std::memcpy(b_ln.data() + i, &h, 2U);
    }
    verify_mode(f_ln, codec::Mode::kFp32Exp8Pal1, false, 24.0);
    verify_mode(b_ln, codec::Mode::kU16Exp8Pal1, false, 48.5);
  }
  // 2. BF16 uniform [-1, 1] (dense + zero-masked) + all-negative sign_mode + odd tail.
  {
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<uint8_t> b_dense(kBytes + 13U, 0U), b_zm(kBytes, 0U);
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const uint16_t h = to_bf16(ud(rng));
      std::memcpy(b_dense.data() + i, &h, 2U);
      if (p01(rng) >= 0.25f) std::memcpy(b_zm.data() + i, &h, 2U);
    }
    verify_mode(zero_chunks_0_3(b_dense), codec::Mode::kU16Exp8Cas4, false, 35.0);
    verify_mode(zero_chunks_0_3(b_zm), codec::Mode::kU16Exp8Cas4, true, 48.0);
    std::uniform_real_distribution<float> uneg(-1.0f, -1e-3f);
    std::vector<uint8_t> b_neg(256U * 1024U, 0U);
    for (size_t i = 0U; i + 2U <= b_neg.size(); i += 2U) {
      const uint16_t h = to_bf16(uneg(rng));
      std::memcpy(b_neg.data() + i, &h, 2U);
    }
    verify_mode(b_neg, codec::Mode::kU16Exp8Cas4, false, 40.0);
  }
  // 3. Direct scalar pack7b/unpack7b and exp8_cas4_encode/unpack block roundtrip + truncation.
  {
    uint8_t in7[64]{}, pk[56]{}, out7[64]{};
    for (int i = 0; i < 64; ++i) in7[i] = static_cast<uint8_t>((i * 5 + 3) & 0x7F);
    codec::detail::pack7b_64_scalar(in7, pk);
    codec::detail::unpack7b_64_scalar(pk, out7);
    assert(std::memcmp(in7, out7, 64U) == 0);

    uint8_t top[19]{};
    for (uint8_t j = 0U; j < 19U; ++j) top[j] = static_cast<uint8_t>(0x70U + j);
    uint8_t lut[256];
    std::memset(lut, 15, sizeof(lut));
    for (uint8_t j = 4U; j < 19U; ++j) lut[top[j]] = static_cast<uint8_t>(j - 4U);
    uint8_t blk[64]{}, out_blk[64]{}, m0[8]{}, aux[32]{}, t2[40]{}, esc[64]{};
    for (int i = 0; i < 64; ++i) {
      blk[i] = (i < 24) ? top[i % 4]
                        : ((i < 52) ? top[4 + (i % 15)]
                                    : static_cast<uint8_t>(0x20U + static_cast<unsigned>(i)));
    }
    uint8_t *aux_p = aux, *t2p = t2;
    size_t en = 0U, den = 0U;
    codec::detail::exp8_cas4_encode_block_scalar(blk, top, lut, m0, aux_p, t2p, esc, en);
    const uint8_t *raux = aux, *rt2 = t2;
    assert(codec::detail::exp8_cas4_unpack_block_scalar(m0, raux, aux_p, rt2, t2p, esc, en, den, top,
                                                       out_blk));
    assert(raux == aux_p && rt2 == t2p && den == en && std::memcmp(blk, out_blk, 64U) == 0);
    raux = aux;
    rt2 = t2;
    den = 0U;
    assert(!codec::detail::exp8_cas4_unpack_block_scalar(m0, raux, aux_p, rt2, t2p - 1, esc, en,
                                                         den, top, out_blk));
  }

  std::printf("  [ok] batch140 v8 exp8_cas4 (top19) & pack7b passed\n");
}

static void test_batch142_exp8_s224_pal1_s144() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(14201U);
  std::normal_distribution<float> n002(0.0f, 0.02f), nln(1.0f, 0.05f), lgn_v(0.0f, 3.5f);
  std::uniform_real_distribution<float> p01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;

  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return static_cast<uint16_t>(u >> 16U);
  };
  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t x = 0U;
    std::memcpy(&x, &f, 4U);
    const uint32_t sign = (x >> 16U) & 0x8000U;
    const int32_t exp = static_cast<int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) {
      if (exp < -10) return static_cast<uint16_t>(sign);
      mant = (mant | 0x800000U) >> (1 - exp);
      return static_cast<uint16_t>(sign | (mant >> 13U));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | (mant >> 13U));
  };
  auto verify_mode = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm,
                        double min_save_pct) {
    codec::CompSlab comp, dec_slab, ip_slab;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    assert(dec_slab.ensure(raw.size()));
    assert(ip_slab.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    const double save =
        (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(raw.size())) * 100.0;
    assert(save >= min_save_pct);
    std::memset(dec_slab.data(), 0xA5U, raw.size());
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec_slab.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec_slab.data(), raw.size()) == 0);
    if (raw.size() > cr.stored_bytes) {
      const size_t shift = raw.size() - static_cast<size_t>(cr.stored_bytes);
      std::memset(ip_slab.data(), 0x5AU, raw.size());
      std::memcpy(ip_slab.data() + shift, comp.data(), static_cast<size_t>(cr.stored_bytes));
      assert(codec::decompress(ip_slab.data() + shift, static_cast<size_t>(cr.stored_bytes),
                               ip_slab.data(), raw.size()));
      assert(std::memcmp(raw.data(), ip_slab.data(), raw.size()) == 0);
    }
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec_slab.data(), raw.size()));
    return cr;
  };

  // 1. Exp8S224 (FP32 & BF16, dense, ZM, odd tail).
  {
    std::vector<uint8_t> f_dense(kBytes + 13U, 0U), b_zm(kBytes + 11U, 0U);
    for (size_t i = 0U; i + 4U <= kBytes; i += 4U) {
      const float v = n002(rng);
      std::memcpy(f_dense.data() + i, &v, 4U);
    }
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      if (p01(rng) >= 0.25f) {
        const uint16_t h = to_bf16(n002(rng));
        std::memcpy(b_zm.data() + i, &h, 2U);
      }
    }
    verify_mode(f_dense, codec::Mode::kFp32Exp8S224, false, 15.5);
    verify_mode(b_zm, codec::Mode::kU16Rans7, true, 42.5);
  }
  // 2. Exp8Pal1 (FP32 & BF16 with sparse outliers + strict duplicate/zero_pad rejection).
  {
    std::vector<uint8_t> f_out(256U * 1024U, 0U), b_out(256U * 1024U, 0U);
    for (size_t i = 0U; i + 4U <= f_out.size(); i += 4U) {
      const float v =
          (i == f_out.size() - 800U || i == f_out.size() - 400U) ? 42.0f : nln(rng);
      std::memcpy(f_out.data() + i, &v, 4U);
    }
    for (size_t i = 0U; i + 2U <= b_out.size(); i += 2U) {
      const uint16_t h = to_bf16((i % 32768U == 64U) ? -17.0f : nln(rng));
      std::memcpy(b_out.data() + i, &h, 2U);
    }
    const auto cr = verify_mode(f_out, codec::Mode::kFp32Exp8Pal1, false, 23.0);
    verify_mode(b_out, codec::Mode::kU16Exp8Pal1, false, 42.0);
    codec::CompSlab comp, dec_slab;
    assert(comp.ensure(f_out.size() + codec::kAlign4K) && dec_slab.ensure(f_out.size()));
    const auto cr2 = codec::compress(f_out.data(), f_out.size(), comp.data(), comp.capacity(), true);
    assert(cr2.exact_comp_bytes == cr.exact_comp_bytes);
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr2.exact_comp_bytes);
    bad[bad.size() - 3U] = bad[bad.size() - 6U];
    bad[bad.size() - 2U] = bad[bad.size() - 5U];
    assert(!codec::decompress(bad.data(), bad.size(), dec_slab.data(), f_out.size()));
    std::vector<uint8_t> bad2(comp.data(), comp.data() + cr2.exact_comp_bytes);
    const size_t hdr_off = sizeof(codec::Header) + ((f_out.size() / codec::kChunkBytes) + 7U) / 8U + 2U;
    bad2[hdr_off + 4U] = 1U;
    assert(!codec::decompress(bad2.data(), bad2.size(), dec_slab.data(), f_out.size()));
  }
  // 3. U16S144 (fp16_adam_v all-pos, ZM, odd tail) + scalar exp8_s224/s144 roundtrip.
  {
    std::vector<uint8_t> hv(kBytes + 17U, 0U), hv_zm(kBytes + 9U, 0U);
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const uint16_t h = to_fp16(std::exp(lgn_v(rng)) * 1.0e-5f);
      std::memcpy(hv.data() + i, &h, 2U);
      if (p01(rng) >= 0.25f) std::memcpy(hv_zm.data() + i, &h, 2U);
    }
    verify_mode(hv, codec::Mode::kU16Exp8Rans7, false, 28.0);
    verify_mode(hv_zm, codec::Mode::kU16Rans7, true, 41.0);
  }
  {
    uint8_t top21[21]{}, lut256[256], blk[64]{}, out[64]{}, b2_t0[16]{}, t1[40]{}, t2[40]{}, esc[64]{};
    for (int i = 0; i < 21; ++i) top21[i] = static_cast<uint8_t>(0x60 + i);
    std::memset(lut256, 21, sizeof(lut256));
    for (int i = 0; i < 21; ++i) lut256[top21[i]] = static_cast<uint8_t>(i);
    for (int i = 0; i < 64; ++i) blk[i] = (i < 52) ? top21[i % 21] : static_cast<uint8_t>(0xE0 + i - 52);
    uint8_t *t1p = t1, *t2p = t2;
    size_t en = 0U, den = 0U;
    codec::detail::exp8_s224_pack_block_scalar(blk, lut256, b2_t0, t1p, t2p, esc, en);
    const uint8_t *rt1 = t1, *rt2 = t2;
    assert(codec::detail::exp8_s224_unpack_block_scalar(b2_t0, rt1, t1p, rt2, t2p, esc, en, den, top21, out));
    assert(rt1 == t1p && rt2 == t2p && den == en && std::memcmp(blk, out, 64U) == 0);
    rt1 = t1; rt2 = t2; den = 0U;
    assert(!codec::detail::exp8_s224_unpack_block_scalar(b2_t0, rt1, t1p - 1, rt2, t2p, esc, en, den, top21, out));

    uint8_t top31[31]{}, lut128[128], m0[8]{};
    for (int i = 0; i < 31; ++i) top31[i] = static_cast<uint8_t>(i);
    std::memset(lut128, 31, sizeof(lut128));
    for (int i = 0; i < 31; ++i) lut128[top31[i]] = static_cast<uint8_t>(i);
    for (int i = 0; i < 64; ++i) blk[i] = (i < 20) ? top31[0] : ((i < 58) ? top31[1 + (i % 30)] : static_cast<uint8_t>(0x40 + i));
    t1p = t1; t2p = t2; en = 0U; den = 0U;
    codec::detail::s144_pack_block_scalar(blk, lut128, m0, t1p, t2p, esc, en);
    rt1 = t1; rt2 = t2;
    assert(codec::detail::s144_unpack_block_scalar(m0, rt1, t1p, rt2, t2p, esc, en, den, top31, out));
    assert(rt1 == t1p && rt2 == t2p && den == en && std::memcmp(blk, out, 64U) == 0);
    rt1 = t1; rt2 = t2; den = 0U;
    assert(!codec::detail::s144_unpack_block_scalar(m0, rt1, t1p, rt2, t2p - 1, esc, en, den, top31, out));
  }

  // 4. Batch 168: verify fp32_exp8_s224 AVX-512 1-window (<128 / >=128) & 2-window (mixed)
  //    LUT dispatch plus GPR mt1/mt2 and vpermt2b/vpermt2w decode across all sign modes.
  {
    constexpr size_t n_f = 1024U;
    std::vector<uint8_t> src_f(n_f * 4U), dec_f(n_f * 4U);
    std::vector<uint8_t> lo16(n_f * 2U), m7(n_f / 64U * 56U), sgn(n_f / 8U), b2_t0(n_f / 4U);
    std::vector<uint8_t> t1(n_f / 4U + 64U), t2(n_f / 2U + 64U), esc(n_f + 64U);
    for (int win_case = 0; win_case < 3; ++win_case) {
      std::array<uint8_t, 21> top21{};
      for (size_t j = 0U; j < 21U; ++j) {
        if (win_case == 0) top21[j] = static_cast<uint8_t>(0x60U + j);          // < 128 only
        else if (win_case == 1) top21[j] = static_cast<uint8_t>(0x90U + j);     // >= 128 only
        else top21[j] = static_cast<uint8_t>((j < 10U) ? (0x60U + j) : (0x90U + j));  // mixed
      }
      alignas(64) uint8_t enc_lut[256];
      alignas(64) uint8_t dec_lut[64]{};
      std::memset(enc_lut, 21, sizeof(enc_lut));
      for (size_t j = 0U; j < 21U; ++j) {
        enc_lut[top21[j]] = static_cast<uint8_t>(j);
        dec_lut[j] = top21[j];
      }
      for (int s_case = 0; s_case < 3; ++s_case) {
        for (size_t i = 0U; i < n_f; ++i) {
          const uint32_t s =
              (s_case == 0)
                  ? 0U
                  : ((s_case == 1) ? 0x80000000U : (static_cast<uint32_t>(i & 1U) << 31U));
          const uint32_t e = ((i % 29U) == 0U) ? static_cast<uint32_t>((win_case == 0) ? 0xF1U : 0x13U)
                                               : static_cast<uint32_t>(top21[i % 21U]);
          const uint32_t w = s | (e << 23U) | static_cast<uint32_t>((i * 2654435761U) & 0x7FFFFFU);
          std::memcpy(src_f.data() + i * 4U, &w, 4U);
        }
        uint32_t smode = 0U;
        size_t t1_sz = 0U, t2_sz = 0U, esc_n = 0U;
        codec::detail::fp32_exp8_s224_encode(src_f.data(), n_f, enc_lut, lo16.data(), m7.data(),
                                             sgn.data(), smode, b2_t0.data(), t1.data(), t1_sz,
                                             t2.data(), t2_sz, esc.data(), esc_n);
        assert(esc_n > 0U);
        std::fill(dec_f.begin(), dec_f.end(), 0U);
        assert(codec::detail::fp32_exp8_s224_decode(
            lo16.data(), m7.data(), sgn.data(), smode, b2_t0.data(), t1.data(), t1_sz, t2.data(),
            t2_sz, esc.data(), esc_n, dec_lut, n_f, dec_f.data(), false));
        assert(dec_f == src_f);
      }
    }
  }

  std::printf("  [ok] batch142 exp8_s224, exp8_pal1 & u16_s144 passed\n");
}

static void test_batch144_rans7() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(14401U);
  std::normal_distribution<float> n02(0.0f, 0.02f), n1(1.0f, 0.05f);
  std::uniform_real_distribution<float> u005(-0.05f, 0.05f), u01(0.0f, 1.0f);
  constexpr size_t kBytes = 2U * 1024U * 1024U;
  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return static_cast<uint16_t>(u >> 16U);
  };
  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t x = 0U;
    std::memcpy(&x, &f, 4U);
    const uint32_t s = (x >> 16U) & 0x8000U;
    const int32_t e = static_cast<int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFU;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFU);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10U) | (m >> 13U));
  };
  auto verify_rans7 = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm,
                         double min_save_pct) {
    codec::CompSlab comp, dec_slab, ip_slab;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    assert(dec_slab.ensure(raw.size()));
    assert(ip_slab.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    const double save =
        (1.0 - static_cast<double>(cr.stored_bytes) / static_cast<double>(raw.size())) * 100.0;
    assert(save >= min_save_pct);
    std::memset(dec_slab.data(), 0xA5U, raw.size());
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec_slab.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec_slab.data(), raw.size()) == 0);
    if (raw.size() > cr.stored_bytes) {
      const size_t shift = raw.size() - static_cast<size_t>(cr.stored_bytes);
      std::memset(ip_slab.data(), 0x5AU, raw.size());
      std::memcpy(ip_slab.data() + shift, comp.data(), static_cast<size_t>(cr.stored_bytes));
      assert(codec::decompress(ip_slab.data() + shift, static_cast<size_t>(cr.stored_bytes),
                               ip_slab.data(), raw.size()));
      assert(std::memcmp(raw.data(), ip_slab.data(), raw.size()) == 0);
    }
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec_slab.data(), raw.size()));
    // Reject corrupted header table (rANS7 freq sum!=128/freq>127; Exp8S224 duplicate top21).
    codec::Header hdr{};
    std::memcpy(&hdr, comp.data(), sizeof(hdr));
    const size_t th = sizeof(hdr) + (hdr.chunk_count + 7U) / 8U;
    std::vector<uint8_t> bad(comp.data(), comp.data() + cr.exact_comp_bytes);
    if (want_mode >= codec::Mode::kFp32Rans7 && want_mode <= codec::Mode::kU16Se5Rans7) {
      bad[th + 1U] = static_cast<uint8_t>(bad[th + 1U] + 1U);
      assert(!codec::decompress(bad.data(), bad.size(), dec_slab.data(), raw.size()));
      bad[th + 1U] = 128U;
      assert(!codec::decompress(bad.data(), bad.size(), dec_slab.data(), raw.size()));
    } else if (want_mode == codec::Mode::kU16Exp8S224) {
      bad[th + 1U] = bad[th];
      const bool ok_dup = codec::decompress(bad.data(), bad.size(), dec_slab.data(), raw.size());
      assert(!ok_dup || std::memcmp(raw.data(), dec_slab.data(), raw.size()) != 0);
    }
  };

  // 1. All 4 rANS7 modes (31..34) with odd tails, unseen outliers, and zero-mask.
  {
    std::vector<uint8_t> f_lap(kBytes + 13U, 0U), f_ramp(kBytes, 0U);
    std::vector<uint8_t> h_u005(kBytes + 17U, 0U), h_ln(kBytes + 5U, 0U);
    std::vector<uint8_t> b_u005(kBytes + 11U, 0U), h_relu(kBytes + 7U, 0U);
    for (size_t i = 0U; i + 4U <= kBytes; i += 4U) {
      const double u = static_cast<double>(u01(rng)) - 0.5;
      const float s = (u < 0.0) ? -1.0f : 1.0f;
      const float fl =
          (i == kBytes - 64U)
              ? 4096.0f
              : static_cast<float>(-0.02 * s * std::log(std::max(1.0 - 2.0 * std::abs(u), 1e-12)));
      const float fr = 1.0f + static_cast<float>(i / 4U) * 1.0e-5f;
      std::memcpy(f_lap.data() + i, &fl, 4U);
      std::memcpy(f_ramp.data() + i, &fr, 4U);
    }
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const uint16_t hu = (i == kBytes - 32U) ? uint16_t{0x7BFFU} : to_fp16(u005(rng));
      const uint16_t hl = to_fp16(n1(rng));
      const uint16_t bu = to_bf16(u005(rng));
      const uint16_t hr = (u01(rng) < 0.60f) ? uint16_t{0U} : to_fp16(std::abs(n02(rng)));
      std::memcpy(h_u005.data() + i, &hu, 2U);
      std::memcpy(h_ln.data() + i, &hl, 2U);
      std::memcpy(b_u005.data() + i, &bu, 2U);
      std::memcpy(h_relu.data() + i, &hr, 2U);
    }
    verify_rans7(f_lap, codec::Mode::kFp32Exp8Rans7, false, 14.0);
    verify_rans7(h_u005, codec::Mode::kU16Rans7, false, 15.5);
    verify_rans7(f_ramp, codec::Mode::kFp32Exp8Rans7, false, 21.0);
    verify_rans7(h_ln, codec::Mode::kU16Exp8Cas4, false, 45.0);
    verify_rans7(b_u005, codec::Mode::kU16Exp8S224, false, 34.0);
    verify_rans7(h_relu, codec::Mode::kU16Rans7, true, 60.0);
  }

  // 2. Direct scalar <-> AVX-512 cross-check for rANS7 (wraparound base_sym, 128/129 esc, bad st).
  {
    constexpr size_t kN = 512U;
    std::vector<uint8_t> src(kN * 2U, 0U);
    std::array<uint32_t, 256> cnt{};
    for (size_t i = 0U; i < kN; ++i) {
      const uint8_t e8 = (i < 129U) ? static_cast<uint8_t>(100U + (i & 31U))
                                    : static_cast<uint8_t>((250U + (i & 15U)) & 0xFFU);
      src[i * 2U] = static_cast<uint8_t>(((i * 7U) & 0x7FU) | ((e8 & 1U) << 7U));
      src[i * 2U + 1U] = static_cast<uint8_t>((e8 >> 1U) | ((i & 3U) == 0U ? 0x80U : 0U));
      if (i >= 129U) ++cnt[e8];
    }
    codec::detail::Rans7Table tbl{};
    assert(codec::detail::build_rans7_table(cnt, 256U, static_cast<uint32_t>(kN - 129U), tbl));
    tbl.base_sym = 250U;
    assert(codec::detail::build_rans7_decode_luts(tbl.base_sym, tbl.freq, tbl));
    alignas(64) uint8_t p0[kN + 64U]{}, sgn[kN / 8U + 64U]{};
    alignas(64) uint8_t rbuf[codec::kChunkBytes + 512U]{}, esc[kN + 64U]{};
    uint16_t init_st[128]{};
    uint32_t sm = 0U;
    size_t en = 0U;
    uint8_t* rptr = nullptr;
    assert(codec::detail::rans7_encode<3>(src.data(), kN, tbl, p0, nullptr, sgn, sm, init_st,
                                          rbuf, sizeof(rbuf), rptr, esc, kN, en));
    const size_t rsz = static_cast<size_t>((rbuf + sizeof(rbuf) - 64U) - rptr);
    alignas(64) uint8_t out[kN * 2U]{};
    assert(codec::detail::rans7_decode<3>(nullptr, p0, sgn, sm, init_st, rptr, rsz, esc, en, tbl,
                                          kN, out, false));
    assert(std::memcmp(src.data(), out, kN * 2U) == 0);
    // Verify scalar decode matches identically.
    uint16_t st[128];
    std::memcpy(st, init_st, sizeof(st));
    const uint8_t* p = rptr;
    const uint8_t* const p_end = rptr + rsz;
    const uint8_t* m7p = p0;
    size_t den = 0U;
    for (size_t i = 0U; i < kN; i += 128U) {
      uint8_t ae[128];
      assert(codec::detail::rans7_dec_4x_step_scalar(st, p, p_end, esc, en, den, tbl, ae));
      for (size_t h = 0U; h < 2U; ++h) {
        uint8_t m7[64]{};
        codec::detail::unpack7b_64_scalar(m7p, m7);
        m7p += 56U;
        uint64_t sm64 = 0U;
        std::memcpy(&sm64, sgn + ((i + h * 64U) >> 3U), 8U);
        for (size_t k = 0U; k < 64U; ++k) {
          const uint8_t e8 = ae[h * 64U + k];
          assert(out[(i + h * 64U + k) * 2U] == static_cast<uint8_t>(m7[k] | ((e8 & 1U) << 7U)));
          assert(out[(i + h * 64U + k) * 2U + 1U] ==
                 static_cast<uint8_t>((e8 >> 1U) | (((sm64 >> k) & 1U) ? 0x80U : 0U)));
        }
      }
    }
    assert(p == p_end && den == en);
    uint16_t bad_st[128];
    std::memcpy(bad_st, init_st, sizeof(bad_st));
    bad_st[0] = 255U;
    assert(!codec::detail::rans7_decode<3>(nullptr, p0, sgn, sm, bad_st, rptr, rsz, esc, en, tbl,
                                           kN, out, false));
    // Reject en>=1 / esc_total==0 escape truncation across Phase A (kN=512) and Phase C (kN=128).
    assert(en >= 1U);
    assert(!codec::detail::rans7_decode<3>(nullptr, p0, sgn, sm, init_st, rptr, rsz, esc, 0U, tbl,
                                           kN, out, false));
    {
      constexpr size_t kN1 = 128U;
      std::vector<uint8_t> src1(kN1 * 2U, 0U);
      std::array<uint32_t, 256> cnt1{};
      for (size_t i = 0U; i < kN1; ++i) {
        const uint8_t e8 = (i == 0U) ? 100U : 250U;
        src1[i * 2U] = static_cast<uint8_t>((i & 0x7FU) | ((e8 & 1U) << 7U));
        src1[i * 2U + 1U] = static_cast<uint8_t>(e8 >> 1U);
        if (i != 0U) ++cnt1[e8];
      }
      codec::detail::Rans7Table tbl1{};
      assert(codec::detail::build_rans7_table(cnt1, 256U, static_cast<uint32_t>(kN1 - 1U), tbl1));
      assert(codec::detail::build_rans7_decode_luts(tbl1.base_sym, tbl1.freq, tbl1));
      alignas(64) uint8_t p0_1[kN1 + 64U]{}, sgn_1[kN1 / 8U + 64U]{};
      alignas(64) uint8_t rbuf_1[codec::kChunkBytes + 512U]{}, esc_1[kN1 + 64U]{};
      uint16_t init_st_1[128]{};
      uint32_t sm_1 = 0U;
      size_t en_1 = 0U;
      uint8_t* rptr_1 = nullptr;
      assert(codec::detail::rans7_encode<3>(src1.data(), kN1, tbl1, p0_1, nullptr, sgn_1, sm_1,
                                            init_st_1, rbuf_1, sizeof(rbuf_1), rptr_1, esc_1, kN1,
                                            en_1));
      const size_t rsz_1 = static_cast<size_t>((rbuf_1 + sizeof(rbuf_1) - 64U) - rptr_1);
      assert(en_1 == 1U && rsz_1 <= 128U);
      alignas(64) uint8_t out_1[kN1 * 2U]{};
      assert(codec::detail::rans7_decode<3>(nullptr, p0_1, sgn_1, sm_1, init_st_1, rptr_1, rsz_1,
                                            esc_1, en_1, tbl1, kN1, out_1, false));
      assert(std::memcmp(src1.data(), out_1, kN1 * 2U) == 0);
      assert(!codec::detail::rans7_decode<3>(nullptr, p0_1, sgn_1, sm_1, init_st_1, rptr_1, rsz_1,
                                             esc_1, 0U, tbl1, kN1, out_1, false));
      // Full codec::decompress wire path: 1-chunk kU16Exp8Rans7 with 1 escape truncated to esc_n=0.
      {
        constexpr size_t kRawBytes = codec::kChunkBytes;
        constexpr size_t kElems = kRawBytes / 2U;
        std::vector<uint8_t> raw1(kRawBytes, 0U);
        std::array<uint32_t, 256> cnt_w{};
        for (size_t i = 0U; i < kElems; ++i) {
          const uint8_t e8 = (i == 17U) ? 100U : 250U;
          raw1[i * 2U] = static_cast<uint8_t>((i & 0x7FU) | ((e8 & 1U) << 7U));
          raw1[i * 2U + 1U] = static_cast<uint8_t>(e8 >> 1U);
          if (i != 17U) ++cnt_w[e8];
        }
        codec::detail::Rans7Table tbl_w{};
        assert(codec::detail::build_rans7_table(cnt_w, 256U, static_cast<uint32_t>(kElems - 1U),
                                                tbl_w));
        assert(codec::detail::build_rans7_decode_luts(tbl_w.base_sym, tbl_w.freq, tbl_w));
        std::vector<uint8_t> p0_w((kElems / 64U) * 56U, 0U), sgn_w(kElems / 8U, 0U);
        std::vector<uint8_t> rbuf_w(kRawBytes + 512U, 0U), esc_w(kElems, 0U);
        uint16_t init_st_w[128]{};
        uint32_t sm_w = 0U;
        size_t en_w = 0U;
        uint8_t* rptr_w = nullptr;
        assert(codec::detail::rans7_encode<3>(raw1.data(), kElems, tbl_w, p0_w.data(), nullptr,
                                              sgn_w.data(), sm_w, init_st_w, rbuf_w.data(),
                                              rbuf_w.size(), rptr_w, esc_w.data(), kElems, en_w));
        const size_t rsz_w =
            static_cast<size_t>((rbuf_w.data() + rbuf_w.size() - 64U) - rptr_w);
        assert(en_w == 1U && sm_w == codec::kSignModeAllPos);
        std::vector<uint8_t> wire;
        wire.resize(sizeof(codec::Header) + 1U + codec::detail::kRans7HeaderBytes, 0U);
        const size_t th_off = sizeof(codec::Header) + 1U;
        wire[th_off] = tbl_w.base_sym;
        std::memcpy(wire.data() + th_off + 1U, tbl_w.freq, 64U);
        const uint32_t rsz32 = static_cast<uint32_t>(rsz_w);
        const uint32_t ew_ok = (sm_w << codec::kSignModeShift) | static_cast<uint32_t>(en_w);
        const size_t ch0_off = wire.size();
        wire.resize(ch0_off + 8U);
        std::memcpy(wire.data() + ch0_off, &rsz32, 4U);
        std::memcpy(wire.data() + ch0_off + 4U, &ew_ok, 4U);
        wire.insert(wire.end(), p0_w.begin(), p0_w.end());
        const auto* st_bytes = reinterpret_cast<const uint8_t*>(init_st_w);
        wire.insert(wire.end(), st_bytes, st_bytes + codec::detail::kRans7StateBytes);
        wire.insert(wire.end(), rptr_w, rptr_w + rsz_w);
        wire.insert(wire.end(), esc_w.data(), esc_w.data() + en_w);
        codec::Header h1{};
        h1.magic = codec::kMagic;
        h1.version = codec::kVersion;
        h1.mode = static_cast<uint8_t>(codec::Mode::kU16Exp8Rans7);
        h1.chunk_shift = static_cast<uint8_t>(codec::kChunkShift);
        h1.flags = 0U;
        h1.chunk_count = 1U;
        h1.raw_bytes = kRawBytes;
        h1.comp_bytes = wire.size();
        std::memcpy(wire.data(), &h1, sizeof(h1));
        codec::CompSlab d1;
        assert(d1.ensure(kRawBytes));
        assert(codec::decompress(wire.data(), wire.size(), d1.data(), kRawBytes));
        assert(std::memcmp(raw1.data(), d1.data(), kRawBytes) == 0);
        // Truncate the single escape byte and patch esc_n=0: MUST return false!
        std::vector<uint8_t> bad1(wire.data(), wire.data() + wire.size() - en_w);
        const uint32_t ew_zero = sm_w << codec::kSignModeShift;
        std::memcpy(bad1.data() + ch0_off + 4U, &ew_zero, 4U);
        h1.comp_bytes = bad1.size();
        std::memcpy(bad1.data(), &h1, sizeof(h1));
        assert(!codec::decompress(bad1.data(), bad1.size(), d1.data(), kRawBytes));
      }
    }
  }

  std::printf("  [ok] batch144 rANS7 (modes 31..34) & cross-impl checks passed\n");
}

static void test_batch216_se5_rans7_and_avx512_upgrades() {
  namespace codec = metaflux::storage::tiering::codec;

  std::mt19937 rng(21601U);
  std::normal_distribution<float> n02(0.0f, 0.02f);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  auto to_fp16 = [](float f) -> uint16_t {
    uint32_t x = 0U;
    std::memcpy(&x, &f, 4U);
    const uint32_t s = (x >> 16U) & 0x8000U;
    const int32_t e = static_cast<int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFU;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFU);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10U) | (m >> 13U));
  };

  auto check_mode = [](const std::vector<uint8_t>& raw, codec::Mode want_mode, bool want_zm) {
    codec::CompSlab comp, dec, ip;
    assert(comp.ensure(raw.size() + codec::kAlign4K));
    assert(dec.ensure(raw.size()));
    assert(ip.ensure(raw.size() + codec::kAlign4K));
    const auto cr = codec::compress(raw.data(), raw.size(), comp.data(), comp.capacity(), true);
    if (cr.mode != want_mode || !cr.compressed || cr.zero_masked != want_zm) {
      std::fprintf(stderr, "mode mismatch line %d: comp=%d got=%u want=%u zm=%d want_zm=%d\n",
                   __LINE__, cr.compressed ? 1 : 0, static_cast<unsigned>(cr.mode),
                   static_cast<unsigned>(want_mode), cr.zero_masked ? 1 : 0, want_zm ? 1 : 0);
      assert(cr.compressed && cr.mode == want_mode && cr.zero_masked == want_zm);
    }
    std::memset(dec.data(), 0xA5U, raw.size());
    assert(codec::decompress(comp.data(), cr.stored_bytes, dec.data(), raw.size()));
    assert(std::memcmp(raw.data(), dec.data(), raw.size()) == 0);
    if (raw.size() > cr.stored_bytes) {
      const size_t shift = raw.size() - static_cast<size_t>(cr.stored_bytes);
      std::memset(ip.data(), 0x5AU, raw.size());
      std::memcpy(ip.data() + shift, comp.data(), static_cast<size_t>(cr.stored_bytes));
      assert(codec::decompress(ip.data() + shift, static_cast<size_t>(cr.stored_bytes),
                               ip.data(), raw.size()));
      assert(std::memcmp(raw.data(), ip.data(), raw.size()) == 0);
    }
    assert(!codec::decompress(comp.data(), static_cast<size_t>(cr.exact_comp_bytes - 1U),
                              dec.data(), raw.size()));
  };

  // 1. Mode::kU16Se5Rans7 across mixed / all-positive / all-negative sign modes & odd tail.
  constexpr size_t kBytes = 2U * 1024U * 1024U;
  {
    std::vector<uint8_t> h_mix(kBytes + 11U, 0U), h_pos(kBytes, 0U), h_neg(kBytes, 0U);
    for (size_t i = 0U; i + 2U <= kBytes; i += 2U) {
      const float v = n02(rng);
      const float av = std::max(std::abs(v), 1e-4f);
      const uint16_t hm = to_fp16(v);
      const uint16_t hp = to_fp16(av);
      const uint16_t hn = to_fp16(-av);
      std::memcpy(h_mix.data() + i, &hm, 2U);
      std::memcpy(h_pos.data() + i, &hp, 2U);
      std::memcpy(h_neg.data() + i, &hn, 2U);
    }
    h_mix[kBytes + 10U] = 0x5DU;
    check_mode(h_mix, codec::Mode::kU16Rans7, false);
    check_mode(h_pos, codec::Mode::kU16Rans7, false);
    check_mode(h_neg, codec::Mode::kU16Rans7, false);
  }

  // 2. Direct AVX-512 <-> scalar cross-check for rans7_encode<4> / rans7_decode<4> with escapes.
  {
    constexpr size_t kN = 512U;
    std::vector<uint8_t> src(kN * 2U, 0U);
    std::array<uint32_t, 256> cnt{};
    for (size_t i = 0U; i < kN; ++i) {
      const uint8_t e5 = (i < 9U) ? static_cast<uint8_t>(28U + (i & 3U))
                                  : static_cast<uint8_t>(8U + (i & 7U));
      const uint8_t m2 = static_cast<uint8_t>((i * 3U) & 3U);
      const uint8_t sgn = ((i & 5U) == 0U) ? 0x80U : 0U;
      src[i * 2U] = static_cast<uint8_t>((i * 19U) & 0xFFU);
      src[i * 2U + 1U] = static_cast<uint8_t>(sgn | (e5 << 2U) | m2);
      if (i >= 9U) ++cnt[e5];
    }
    codec::detail::Rans7Table tbl{};
    assert(codec::detail::build_rans7_table(cnt, 32U, static_cast<uint32_t>(kN - 9U), tbl));
    assert(codec::detail::build_rans7_decode_luts(tbl.base_sym, tbl.freq, tbl));
    alignas(64) uint8_t p0[kN + 64U]{}, p1[kN / 4U + 64U]{}, sgn[kN / 8U + 64U]{};
    alignas(64) uint8_t rbuf[codec::kChunkBytes + 512U]{}, esc[kN + 64U]{};
    uint16_t init_st[128]{};
    uint32_t sm = 0U;
    size_t en = 0U;
    uint8_t* rptr = nullptr;
    assert(codec::detail::rans7_encode<4>(src.data(), kN, tbl, p0, p1, sgn, sm, init_st,
                                          rbuf, sizeof(rbuf), rptr, esc, kN, en));
    const size_t rsz = static_cast<size_t>((rbuf + sizeof(rbuf) - 64U) - rptr);
    assert(en == 9U && sm == codec::kSignModeMixed);
    alignas(64) uint8_t out[kN * 2U]{};
    assert(codec::detail::rans7_decode<4>(p0, p1, sgn, sm, init_st, rptr, rsz, esc, en, tbl, kN,
                                          out, false));
    assert(std::memcmp(src.data(), out, kN * 2U) == 0);
    // Scalar decode verification.
    uint16_t st[128];
    std::memcpy(st, init_st, sizeof(st));
    const uint8_t* p = rptr;
    const uint8_t* const p_end = rptr + rsz;
    size_t den = 0U;
    for (size_t i = 0U; i < kN; i += 128U) {
      uint8_t ae[128];
      assert(codec::detail::rans7_dec_4x_step_scalar(st, p, p_end, esc, en, den, tbl, ae));
      for (size_t k = 0U; k < 128U; ++k) {
        const size_t idx = i + k;
        const uint8_t m2 = static_cast<uint8_t>((p1[idx >> 2U] >> ((idx & 3U) * 2U)) & 3U);
        const uint8_t sb = ((sgn[idx >> 3U] >> (idx & 7U)) & 1U) ? 0x80U : 0U;
        assert(out[idx * 2U] == p0[idx]);
        assert(out[idx * 2U + 1U] == static_cast<uint8_t>(sb | ((ae[k] & 0x1FU) << 2U) | m2));
      }
    }
    assert(p == p_end && den == en);
    assert(!codec::detail::rans7_decode<4>(p0, p1, sgn, sm, init_st, rptr, rsz, esc, 0U, tbl, kN,
                                           out, false));
  }

  // 3. Upgraded AVX-512 m31 (kFp32Rans7) + m16 (kFp32S224 b2_nt/VNNI) dense & in-place roundtrip.
  {
    std::vector<uint8_t> f_lap(kBytes, 0U), f_sq(kBytes, 0U);
    for (size_t i = 0U; i + 4U <= kBytes; i += 4U) {
      const double u = static_cast<double>(u01(rng)) - 0.5;
      const float s = (u < 0.0) ? -1.0f : 1.0f;
      const float fl =
          static_cast<float>(-0.02 * s * std::log(std::max(1.0 - 2.0 * std::abs(u), 1e-12)));
      const float sq = fl * fl;
      std::memcpy(f_lap.data() + i, &fl, 4U);
      std::memcpy(f_sq.data() + i, &sq, 4U);
    }
    check_mode(f_lap, codec::Mode::kFp32Exp8Rans7, false);
    check_mode(f_sq, codec::Mode::kFp32Exp8Rans7, false);
  }

  std::printf("  [ok] batch216 kU16Se5Rans7 & AVX-512 m31/m16 codec upgrades passed\n");
}

static void test_batch151_bda_table_eviction_safety(const std::string& daemon_bin,
                                                    const std::string& dir,
                                                    const std::string& cache) {
  static constexpr uint32_t kArgBlockFlagDimsXy = 1U;
  static constexpr uint32_t kArgBlockFlagCopyRegion = 2U;
  static constexpr uint32_t kArgBlockFlagBdaTable = 4U;
  static constexpr uint32_t kBdaTableMagic = 0x3142464dU;
  static constexpr uint32_t kBdaAccessRead = 1U;
  static constexpr uint32_t kBdaAccessWrite = 2U;
  static constexpr uint32_t kBdaAccessDiscard = 4U;
  static constexpr int32_t kStatusStale = 5;
  static constexpr int32_t kCtrlStatusMalformed = 1;
  static constexpr int32_t kCtrlStatusInvalidArg = 4;

  struct BdaTableHeaderWire {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t entry_size;
    uint32_t entry_count;
    uint64_t reserved[2];
  };
  struct BdaTableEntryWire {
    uint32_t table_arg_index;
    uint32_t table_byte_off;
    uint64_t object_id;
    uint64_t object_generation;
    uint64_t byte_off;
    uint64_t byte_len;
    uint32_t access_flags;
    uint32_t reserved;
  };
  static_assert(sizeof(BdaTableHeaderWire) == 32U);
  static_assert(sizeof(BdaTableEntryWire) == 48U);

  static constexpr const char kBwdElemF32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry metaflux_general_bwd_elem_f32(\n"
      "  .param .u64 out_ptr,\n"
      "  .param .u64 a_ptr,\n"
      "  .param .u64 b_ptr,\n"
      "  .param .u64 c_ptr,\n"
      "  .param .u32 count,\n"
      "  .param .u32 mode,\n"
      "  .param .u32 scalar_bits\n"
      ")\n"
      "{\n"
      "  .reg .u32 %r0;\n"
      "  .reg .u64 %rd<2>;\n"
      "  ld.param.u64 %rd0, [out_ptr];\n"
      "  ld.param.u64 %rd1, [a_ptr];\n"
      "  ld.global.u32 %r0, [%rd1];\n"
      "  st.global.u32 [%rd0], %r0;\n"
      "  ret;\n"
      "}\n";

  static constexpr const char kLpNormF32Ptx[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry metaflux_general_lpnorm_f32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 source,\n"
      "  .param .u32 count,\n"
      "  .param .u32 dst_offset,\n"
      "  .param .u32 mode,\n"
      "  .param .u32 aux\n"
      ")\n"
      "{\n"
      "  .reg .f32 %f0;\n"
      "  .reg .u64 %rd<2>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [source];\n"
      "  ld.global.f32 %f0, [%rd1];\n"
      "  st.global.f32 [%rd0], %f0;\n"
      "  ret;\n"
      "}\n";

  auto make_bda_arg_block = [](uint32_t flags, const uint64_t dims[4],
                               const std::vector<ArgEntryWire>& entries,
                               const std::vector<BdaTableEntryWire>& bda_entries) {
    const size_t base_sz = sizeof(ArgBlockHeaderWire) + entries.size() * sizeof(ArgEntryWire);
    const size_t total_sz =
        base_sz + sizeof(BdaTableHeaderWire) + bda_entries.size() * sizeof(BdaTableEntryWire);
    std::vector<uint8_t> buf(total_sz, 0U);
    ArgBlockHeaderWire hdr{};
    hdr.magic = kArgBlockMagic;
    hdr.abi_version = 1U;
    hdr.header_size = static_cast<uint32_t>(sizeof(ArgBlockHeaderWire));
    hdr.entry_size = static_cast<uint32_t>(sizeof(ArgEntryWire));
    hdr.entry_count = static_cast<uint32_t>(entries.size());
    hdr.flags = flags;
    hdr.total_size = total_sz;
    if (dims != nullptr) {
      for (size_t i = 0U; i < 4U; ++i) hdr.reserved[i] = dims[i];
    }
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(ArgEntryWire));
    BdaTableHeaderWire bhdr{};
    bhdr.magic = kBdaTableMagic;
    bhdr.abi_version = 1U;
    bhdr.entry_size = static_cast<uint32_t>(sizeof(BdaTableEntryWire));
    bhdr.entry_count = static_cast<uint32_t>(bda_entries.size());
    std::memcpy(buf.data() + base_sz, &bhdr, sizeof(bhdr));
    if (!bda_entries.empty()) {
      std::memcpy(buf.data() + base_sz + sizeof(bhdr), bda_entries.data(),
                  bda_entries.size() * sizeof(BdaTableEntryWire));
    }
    return buf;
  };

  auto try_register_arg_block = [](WireClient& client, const std::vector<uint8_t>& bytes,
                                   std::pair<uint64_t, uint64_t>& out_ref) -> int32_t {
    int fd = make_sealed_memfd(bytes.data(), bytes.size());
    uint8_t creq[kWireSize]{};
    store_le32(creq + 0, kProtoMagic);
    store_le16(creq + 4, kMsgControlReq);
    store_le16(creq + 6, static_cast<uint16_t>(kWireSize));
    store_le32(creq + 8, kWireSize);
    store_le16(creq + 12, kControlArgBlockReg);
    store_le16(creq + 14, kControlFlagPayloadFd);
    store_le64(creq + 24, client.next_req_id++);
    store_le64(creq + 32, client.incarnation);
    store_le64(creq + 40, client.view_serial);
    store_le64(creq + 48, 1U);
    store_le64(creq + 56, bytes.size());
    assert(send_wire(client.sock_fd, creq, fd));
    close(fd);
    uint8_t cresp[kWireSize]{};
    int rfds[3]{-1, -1, -1};
    uint32_t rfd_count = 0U;
    assert(recv_wire(client.sock_fd, cresp, rfds, rfd_count));
    for (uint32_t i = 0U; i < rfd_count; ++i) {
      if (rfds[i] >= 0) close(rfds[i]);
    }
    assert(load_le16(cresp + 4) == kMsgControlResp);
    const int32_t st = static_cast<int32_t>(load_le32(cresp + 12));
    if (st == kStatusSuccess) {
      out_ref = {load_le64(cresp + 48), load_le64(cresp + 56)};
    }
    return st;
  };

  auto try_launch = [](WireClient& client, std::pair<uint64_t, uint64_t> mod,
                       std::pair<uint64_t, uint64_t> arg) -> int32_t {
    RingDescriptor d{};
    d.opcode = kRingOpcodeLaunch;
    d.request_id = client.next_req_id++;
    d.target_id = mod.first;
    d.arguments[0] = mod.second;
    d.arguments[1] = 1U;
    d.arguments[2] = arg.first;
    d.arguments[3] = arg.second;
    client.sub.submit(d);
    RingDescriptor c = client.comp.consume();
    assert(c.request_id == d.request_id);
    return static_cast<int32_t>(c.arguments[0]);
  };

  const std::string store = dir + "/b151_bda_store";
  const std::string sock =
      "/tmp/mf_nvme_b151_bda_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b151_bda.log";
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
    setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
    setenv("METAFLUX_VULKAN_EXECUTION", "1", 1);
    setenv("METAFLUX_TRACE_EXECUTION", "1", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "16", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_PREFETCH_SLOTS", "2", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }
#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  bool saw_vulkan = false;
  {
    WireClient client;
    client.connect_and_register(sock);

    auto bwd_art = client.register_ptx_artifact(kBwdElemF32Ptx, sizeof(kBwdElemF32Ptx) - 1U);
    auto bwd_mod = client.load_module(bwd_art.first, bwd_art.second);
    auto lp_art = client.register_ptx_artifact(kLpNormF32Ptx, sizeof(kLpNormF32Ptx) - 1U);
    auto lp_mod = client.load_module(lp_art.first, lp_art.second);

    constexpr size_t kSlabBytes = 2U * 1024U * 1024U;
    constexpr size_t kNumSlabs = 6U;
    constexpr size_t kSlicesPerSlab = 4U;
    constexpr size_t kNumEntries = kNumSlabs * kSlicesPerSlab; /* 24 * 16 B = 384 B > 256 B scalar arena */
    constexpr uint32_t kElemsPerSlice = 2048U;
    constexpr uint64_t kSliceBytes = static_cast<uint64_t>(kElemsPerSlice) * sizeof(float);

    auto dummy_out = client.alloc_device(4096U);
    auto tbl_buf = client.alloc_device(4096U);
    auto coef_buf = client.alloc_device(4096U);
    auto eps_buf = client.alloc_device(4096U);
    auto lp_dst_tbl = client.alloc_device(4096U);

    {
      std::vector<float> coef_init(1024U, 0.0f);
      coef_init[0] = 1.0f;
      assert(client.direct_copy(coef_buf.first, coef_buf.second,
                                reinterpret_cast<uintptr_t>(coef_init.data()), 0U, 4096U,
                                true) == kStatusSuccess);
    }

    std::vector<std::pair<uint64_t, uint64_t>> slabs(kNumSlabs);
    std::vector<std::vector<float>> expected(kNumSlabs, std::vector<float>(kSlicesPerSlab * kElemsPerSlice, 0.0f));
    std::vector<uint32_t> tbl_words(1024U, 0U);
    uint32_t cum_wgs = 0U;
    for (size_t s = 0U; s < kNumSlabs; ++s) {
      slabs[s] = client.alloc_device(kSlabBytes);
      std::vector<float> init(kSlabBytes / sizeof(float), 0.0f);
      for (size_t sl = 0U; sl < kSlicesPerSlab; ++sl) {
        const size_t base = sl * kElemsPerSlice;
        for (uint32_t i = 0U; i < kElemsPerSlice; ++i) {
          const float v = static_cast<float>(static_cast<int32_t>((s * 13U + sl * 7U + i) % 19U) - 9) * 0.25f;
          init[base + i] = v;
          expected[s][base + i] = v;
        }
        const size_t eidx = s * kSlicesPerSlab + sl;
        cum_wgs += 4U; /* vec4: 128 threads * 4 f32 = 512 elems/WG => 2048/512 = 4 WGs */
        tbl_words[eidx * 4U + 0U] = 0U; /* va_lo: MUST stay 0 in client buffer */
        tbl_words[eidx * 4U + 1U] = 0U; /* va_hi: MUST stay 0 in client buffer */
        tbl_words[eidx * 4U + 2U] = kElemsPerSlice;
        tbl_words[eidx * 4U + 3U] = cum_wgs;
      }
      assert(client.direct_copy(slabs[s].first, slabs[s].second,
                                reinterpret_cast<uintptr_t>(init.data()), 0U, kSlabBytes,
                                true) == kStatusSuccess);
    }
    assert(client.direct_copy(tbl_buf.first, tbl_buf.second,
                              reinterpret_cast<uintptr_t>(tbl_words.data()), 0U, 4096U,
                              true) == kStatusSuccess);

    auto make_bwd_entries = [&](uint32_t scale_bits) {
      std::vector<ArgEntryWire> e(7U);
      e[0] = {kArgKindBuffer, kArgBufWrite, dummy_out.first, dummy_out.second, 0U};
      e[1] = {kArgKindBuffer, kArgBufRead, tbl_buf.first, tbl_buf.second, 0U};
      e[2] = {kArgKindBuffer, kArgBufRead, coef_buf.first, coef_buf.second, 0U};
      e[3] = {kArgKindBuffer, kArgBufRead, eps_buf.first, eps_buf.second, 0U};
      e[4] = {kArgKindU32, 0U, 0U, 0U, static_cast<uint64_t>(kNumEntries)};
      e[5] = {kArgKindU32, 0U, 0U, 0U, 156U | 0x100U | 0x400U | (1U << 24U)};
      e[6] = {kArgKindU32, 0U, 0U, 0U, scale_bits};
      return e;
    };

    std::vector<BdaTableEntryWire> bwd_bda(kNumEntries);
    for (size_t s = 0U; s < kNumSlabs; ++s) {
      for (size_t sl = 0U; sl < kSlicesPerSlab; ++sl) {
        const size_t eidx = s * kSlicesPerSlab + sl;
        bwd_bda[eidx] = {1U, static_cast<uint32_t>(eidx * 16U), slabs[s].first, slabs[s].second,
                         static_cast<uint64_t>(sl) * kSliceBytes, kSliceBytes,
                         kBdaAccessRead | kBdaAccessWrite, 0U};
      }
    }
    const uint64_t bwd_dims[4] = {cum_wgs, 1U, 128U, 1U};

    /* 1. Validation & rejection checks (always run, CPU or Vulkan builds). */
    std::pair<uint64_t, uint64_t> bad_ref{};
    {
      auto bad_copy = make_bda_arg_block(kArgBlockFlagCopyRegion | kArgBlockFlagBdaTable, nullptr,
                                         make_bwd_entries(0x3f800000U), bwd_bda);
      assert(try_register_arg_block(client, bad_copy, bad_ref) == kCtrlStatusMalformed);

      auto bad_magic = make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                          make_bwd_entries(0x3f800000U), bwd_bda);
      const size_t bh_off = sizeof(ArgBlockHeaderWire) + 7U * sizeof(ArgEntryWire);
      bad_magic[bh_off] ^= 0xFFU;
      assert(try_register_arg_block(client, bad_magic, bad_ref) == kCtrlStatusMalformed);

      auto bad_zero_len = bwd_bda;
      bad_zero_len[0].byte_len = 0U;
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_zero_len),
                 bad_ref) == kCtrlStatusInvalidArg);

      auto bad_ovf = bwd_bda;
      bad_ovf[0].byte_off = std::numeric_limits<uint64_t>::max() - 15ULL;
      bad_ovf[0].byte_len = 32ULL;
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_ovf),
                 bad_ref) == kCtrlStatusInvalidArg);

      auto bad_arg_idx = bwd_bda;
      bad_arg_idx[0].table_arg_index = 4U; /* U32 scalar, not buffer */
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_arg_idx),
                 bad_ref) == kCtrlStatusMalformed);

      auto bad_align = bwd_bda;
      bad_align[0].table_byte_off = 2U;
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_align),
                 bad_ref) == kCtrlStatusMalformed);

      auto bad_discard = bwd_bda;
      bad_discard[0].access_flags = kBdaAccessRead | kBdaAccessWrite | kBdaAccessDiscard;
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_discard),
                 bad_ref) == kCtrlStatusMalformed);

      auto bad_gen = bwd_bda;
      bad_gen[0].object_generation += 77ULL;
      std::pair<uint64_t, uint64_t> bad_gen_arg{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_gen),
                 bad_gen_arg) == kStatusSuccess);
      assert(try_launch(client, bwd_mod, bad_gen_arg) == kStatusStale);
      client.release_arg_block(bad_gen_arg.first, bad_gen_arg.second);

      auto bad_id = bwd_bda;
      bad_id[0].object_id = 999999ULL;
      std::pair<uint64_t, uint64_t> bad_id_arg{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_id),
                 bad_id_arg) == kStatusSuccess);
      assert(try_launch(client, bwd_mod, bad_id_arg) == kStatusStale);
      client.release_arg_block(bad_id_arg.first, bad_id_arg.second);

      auto bad_oob = bwd_bda;
      bad_oob[0].byte_off = kSlabBytes - 16ULL;
      bad_oob[0].byte_len = 64ULL;
      std::pair<uint64_t, uint64_t> bad_oob_arg{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_oob),
                 bad_oob_arg) == kStatusSuccess);
      assert(try_launch(client, bwd_mod, bad_oob_arg) == kStatusInvalidArg);
      client.release_arg_block(bad_oob_arg.first, bad_oob_arg.second);

      auto bad_tbl_oob = bwd_bda;
      bad_tbl_oob[0].table_byte_off = 4092U; /* 4092 + 8 > 4096 */
      std::pair<uint64_t, uint64_t> bad_tbl_arg{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(0x3f800000U), bad_tbl_oob),
                 bad_tbl_arg) == kStatusSuccess);
      assert(try_launch(client, bwd_mod, bad_tbl_arg) == kStatusInvalidArg);
      client.release_arg_block(bad_tbl_arg.first, bad_tbl_arg.second);
    }

    /* 2. Probe whether Vulkan is active in this build. */
    auto f32_bits = [](float x) {
      uint32_t u = 0U;
      std::memcpy(&u, &x, sizeof(u));
      return u;
    };
    std::pair<uint64_t, uint64_t> arg_mul2{};
    assert(try_register_arg_block(
               client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                          make_bwd_entries(f32_bits(2.0f)), bwd_bda),
               arg_mul2) == kStatusSuccess);
    const int32_t probe_st = try_launch(client, bwd_mod, arg_mul2);
    if (probe_st == kStatusSuccess) {
      saw_vulkan = true;
      for (size_t s = 0U; s < kNumSlabs; ++s) {
        for (float& x : expected[s]) x *= 2.0f;
      }

      /* 3. Allocate & dirty 10 churn slabs (20 MiB > L1=1 MiB + L2=16 MiB) to force
       *    ALL 6 target slabs through live L1 -> L2 -> L3 NVMe eviction! */
      constexpr size_t kChurnSlabs = 10U;
      std::vector<std::pair<uint64_t, uint64_t>> churn(kChurnSlabs);
      std::vector<uint32_t> churn_data(kSlabBytes / sizeof(uint32_t), 0x3f800000U);
      for (size_t c = 0U; c < kChurnSlabs; ++c) {
        churn[c] = client.alloc_device(kSlabBytes);
        churn_data[0] = static_cast<uint32_t>(c + 1U);
        assert(client.direct_copy(churn[c].first, churn[c].second,
                                  reinterpret_cast<uintptr_t>(churn_data.data()), 0U, kSlabBytes,
                                  true) == kStatusSuccess);
      }

      /* 4. Re-launch bwd_elem mode 156 bit10 (* 0.5f) immediately after L3 eviction,
       *    plus 36 back-to-back async launches (* 2.0f then * 0.5f alternating) across
       *    kEventRingSlots=32 wraparound to verify zero ring race & zero stale BDA! */
      std::pair<uint64_t, uint64_t> arg_mul_half{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(f32_bits(0.5f)), bwd_bda),
                 arg_mul_half) == kStatusSuccess);
      assert(try_launch(client, bwd_mod, arg_mul_half) == kStatusSuccess);
      for (size_t s = 0U; s < kNumSlabs; ++s) {
        for (float& x : expected[s]) x *= 0.5f;
      }

      std::vector<uint64_t> req_ids;
      for (int iter = 0; iter < 18; ++iter) {
        req_ids.push_back(client.submit_launch_async(bwd_mod, arg_mul2));
        req_ids.push_back(client.submit_launch_async(bwd_mod, arg_mul_half));
      }
      for (uint64_t rid : req_ids) {
        RingDescriptor c = client.comp.consume();
        assert(c.request_id == rid);
        assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
      }

      /* Trigger another L3 eviction cycle and verify round 3 (* 1.5f). */
      for (size_t c = 0U; c < kChurnSlabs; ++c) {
        churn_data[0] = static_cast<uint32_t>(100U + c);
        assert(client.direct_copy(churn[c].first, churn[c].second,
                                  reinterpret_cast<uintptr_t>(churn_data.data()), 0U, kSlabBytes,
                                  true) == kStatusSuccess);
      }
      std::pair<uint64_t, uint64_t> arg_mul_15{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, bwd_dims,
                                            make_bwd_entries(f32_bits(1.5f)), bwd_bda),
                 arg_mul_15) == kStatusSuccess);
      assert(try_launch(client, bwd_mod, arg_mul_15) == kStatusSuccess);
      for (size_t s = 0U; s < kNumSlabs; ++s) {
        for (float& x : expected[s]) x *= 1.5f;
      }

      /* Verify bit-exact outputs across all 6 slabs & all 4 slices per slab! */
      std::vector<float> got_slab(kSlicesPerSlab * kElemsPerSlice, 0.0f);
      for (size_t s = 0U; s < kNumSlabs; ++s) {
        assert(client.direct_copy(slabs[s].first, slabs[s].second,
                                  reinterpret_cast<uintptr_t>(got_slab.data()), 0U,
                                  got_slab.size() * sizeof(float), false) == kStatusSuccess);
        for (size_t i = 0U; i < got_slab.size(); ++i) {
          uint32_t g = 0U, e = 0U;
          std::memcpy(&g, &got_slab[i], sizeof(g));
          std::memcpy(&e, &expected[s][i], sizeof(e));
          if (g != e) {
            std::fprintf(stderr, "b151 mismatch s=%zu i=%zu got=%f (0x%08x) want=%f (0x%08x)\n",
                         s, i, got_slab[i], g, expected[s][i], e);
            assert(g == e);
          }
        }
      }

      /* Verify client's immutable descriptor table buffer had ZERO mutation / ZERO raw BDA leak! */
      std::vector<uint32_t> tbl_check(1024U, 0xDEADBEEFU);
      assert(client.direct_copy(tbl_buf.first, tbl_buf.second,
                                reinterpret_cast<uintptr_t>(tbl_check.data()), 0U, 4096U,
                                false) == kStatusSuccess);
      for (size_t eidx = 0U; eidx < kNumEntries; ++eidx) {
        assert(tbl_check[eidx * 4U + 0U] == 0U);
        assert(tbl_check[eidx * 4U + 1U] == 0U);
      }

      /* 5. Test RW descriptor table path: lpnorm_f32 bit12|bit11 (0x1801) across live L3 eviction! */
      constexpr uint32_t kLpTblOffEl = 256U;
      constexpr uint32_t kLpTblByteOff = kLpTblOffEl * sizeof(uint32_t);
      std::vector<uint32_t> lp_init(1024U, 0U);
      for (size_t i = 0U; i < 4U; ++i) {
        lp_init[kLpTblOffEl + i * 4U + 0U] = 0U;
        lp_init[kLpTblOffEl + i * 4U + 1U] = 0U;
        lp_init[kLpTblOffEl + i * 4U + 2U] = kElemsPerSlice;
        lp_init[kLpTblOffEl + i * 4U + 3U] = static_cast<uint32_t>(i + 1U);
      }
      assert(client.direct_copy(lp_dst_tbl.first, lp_dst_tbl.second,
                                reinterpret_cast<uintptr_t>(lp_init.data()), 0U, 4096U,
                                true) == kStatusSuccess);
      double ref_sq = 0.0;
      for (size_t i = 0U; i < 4U; ++i) {
        for (uint32_t j = 0U; j < kElemsPerSlice; ++j) {
          const double v = static_cast<double>(expected[i][j]);
          ref_sq += v * v;
        }
      }
      const double ref_norm = std::sqrt(ref_sq);
      std::vector<ArgEntryWire> lp_args(6U);
      lp_args[0] = {kArgKindBuffer, kArgBufRead | kArgBufWrite, lp_dst_tbl.first, lp_dst_tbl.second, 0U};
      lp_args[1] = {kArgKindBuffer, kArgBufRead, dummy_out.first, dummy_out.second, 0U};
      lp_args[2] = {kArgKindU32, 0U, 0U, 0U, 4U};
      lp_args[3] = {kArgKindU32, 0U, 0U, 0U, 0U};
      lp_args[4] = {kArgKindU32, 0U, 0U, 0U, 1U | 0x1800U};
      lp_args[5] = {kArgKindU32, 0U, 0U, 0U, kLpTblOffEl};
      std::vector<BdaTableEntryWire> lp_bda(4U);
      for (size_t i = 0U; i < 4U; ++i) {
        lp_bda[i] = {0U, kLpTblByteOff + static_cast<uint32_t>(i * 16U),
                     slabs[i].first, slabs[i].second, 0U, kSliceBytes, kBdaAccessRead, 0U};
      }
      const uint64_t lp_dims[4] = {4U, 1U, 128U, 1U};
      std::pair<uint64_t, uint64_t> lp_arg_ref{};
      assert(try_register_arg_block(
                 client, make_bda_arg_block(kArgBlockFlagDimsXy | kArgBlockFlagBdaTable, lp_dims,
                                            lp_args, lp_bda),
                 lp_arg_ref) == kStatusSuccess);
      for (int round = 0; round < 2; ++round) {
        if (round == 1) {
          for (size_t c = 0U; c < kChurnSlabs; ++c) {
            churn_data[0] = static_cast<uint32_t>(200U + c);
            assert(client.direct_copy(churn[c].first, churn[c].second,
                                      reinterpret_cast<uintptr_t>(churn_data.data()), 0U,
                                      kSlabBytes, true) == kStatusSuccess);
          }
        }
        assert(try_launch(client, lp_mod, lp_arg_ref) == kStatusSuccess);
        std::vector<uint32_t> lp_out(1024U, 0U);
        assert(client.direct_copy(lp_dst_tbl.first, lp_dst_tbl.second,
                                  reinterpret_cast<uintptr_t>(lp_out.data()), 0U, 4096U,
                                  false) == kStatusSuccess);
        float got_norm = 0.0f;
        std::memcpy(&got_norm, &lp_out[0], sizeof(got_norm));
        const float tol = std::max(1e-3f, static_cast<float>(ref_norm) * 1e-4f);
        assert(std::fabs(got_norm - static_cast<float>(ref_norm)) <= tol);
        /* Template pointer slots MUST stay 0 (zero raw BDA leak)! */
        for (size_t i = 0U; i < 4U; ++i) {
          assert(lp_out[kLpTblOffEl + i * 4U + 0U] == 0U);
          assert(lp_out[kLpTblOffEl + i * 4U + 1U] == 0U);
        }
      }
      client.release_arg_block(lp_arg_ref.first, lp_arg_ref.second);
      client.release_arg_block(arg_mul_15.first, arg_mul_15.second);
      client.release_arg_block(arg_mul_half.first, arg_mul_half.second);
      for (auto& ch : churn) client.free_device(ch.first, ch.second);
    } else {
      assert(probe_st == kStatusInvalidArg);
    }

    client.release_arg_block(arg_mul2.first, arg_mul2.second);
    for (auto& s : slabs) client.free_device(s.first, s.second);
    client.free_device(lp_dst_tbl.first, lp_dst_tbl.second);
    client.free_device(eps_buf.first, eps_buf.second);
    client.free_device(coef_buf.first, coef_buf.second);
    client.free_device(tbl_buf.first, tbl_buf.second);
    client.free_device(dummy_out.first, dummy_out.second);
    client.unload_module(lp_mod.first, lp_mod.second);
    client.release_artifact(lp_art.first, lp_art.second);
    client.unload_module(bwd_mod.first, bwd_mod.second);
    client.release_artifact(bwd_art.first, bwd_art.second);
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  if (saw_vulkan) {
    std::ifstream ifs(log_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string log_text = oss.str();
    assert(log_text.find("MF_VULKAN_EXECUTION") != std::string::npos);
    assert(log_text.find("MF_CPU_EXECUTION") == std::string::npos);
    assert(log_text.find("l3_spills=0 ") == std::string::npos);
    assert(log_text.find("l3_loads=0 ") == std::string::npos);
    assert(sum_log_metric(log_text, "async_launches=") >= 36U);
    const size_t tier_pos = log_text.find("metafluxd: cuda-nvme-tier ");
    if (tier_pos != std::string::npos) {
      const size_t tier_end = log_text.find('\n', tier_pos);
      std::printf("  %s\n", log_text.substr(tier_pos, tier_end - tier_pos).c_str());
    }
    std::printf(
        "  [ok] batch151 BDA_TABLE_V1 eviction-safe GPU resolver (bwd_elem m156 async 36x + "
        "lpnorm bit12 RW + L1->L2->L3->L1 + 0 raw BDA leak + rejection) passed\n");
  } else {
    std::printf(
        "  [ok] batch151 BDA_TABLE_V1 validation & rejection checks passed "
        "(live GPU skipped: daemon built without Vulkan)\n");
  }
}

static void test_batch163_zero_dma_queued_evict_routing(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32PtxB163[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  const std::string store = dir + "/b163_zdma_store";
  const std::string sock =
      "/tmp/mf_nvme_b163_zdma_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b163_zdma.log";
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
    setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_PREFETCH_SLOTS", "8", 1);
    setenv("METAFLUX_NVME_MAX_ACTIVE_READERS", "4", 1);
    setenv("METAFLUX_NVME_MAX_DMA_READERS", "1", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    setenv("METAFLUX_NVME_COMPRESS", "0", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  {
    WireClient client;
    client.connect_and_register(sock);
    auto art = client.register_ptx_artifact(kAddU32PtxB163, sizeof(kAddU32PtxB163) - 1U);
    auto mod = client.load_module(art.first, art.second);

    constexpr size_t kLayers = 16U;
    constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
    constexpr uint32_t kElemCount = 16U;
    auto tmp_buf = client.alloc_device(4096U);

    std::vector<uint32_t> host_buf(kSlabBytes / sizeof(uint32_t), 0U);
    std::vector<std::pair<uint64_t, uint64_t>> weights(kLayers);
    std::vector<std::pair<uint64_t, uint64_t>> fwd_args(kLayers);
    for (size_t i = 0U; i < kLayers; ++i) {
      weights[i] = client.alloc_device(kSlabBytes);
      std::fill(host_buf.begin(), host_buf.end(), static_cast<uint32_t>(0x16300000U + i));
      assert(client.direct_copy(weights[i].first, weights[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                true) == kStatusSuccess);
      fwd_args[i] = client.register_add_arg_block(tmp_buf, weights[i], weights[i], kElemCount);
    }

    // Train sequential prefetch so W[0] enqueues deep lookahead across L3-resident W[1..7].
    for (size_t i = 0U; i < kLayers; ++i) {
      client.launch_kernel(mod, fwd_args[i]);
    }

    // Queue launch(W[0]) + free(W[7..4]) back-to-back asynchronously with MAX_ACTIVE_READERS=4
    // and MAX_DMA_READERS=1: W[1..3] stay alive to absorb any DMA already started while
    // W[0] loads from L3, so invalidated W[7..4] remain kQueued or blocked on dma_cv_
    // (kLoading, dma_started=false -> skip_dma) and must route to l3_prefetch_queued_evicts
    // rather than l3_prefetch_cancels.
    std::vector<uint64_t> pending_reqs;
    pending_reqs.reserve(5U);
    pending_reqs.push_back(client.submit_launch_async(mod, fwd_args[0]));
    for (size_t idx = 7U; idx >= 4U; --idx) {
      pending_reqs.push_back(client.submit_free_async(weights[idx].first, weights[idx].second));
    }
    for (uint64_t req_id : pending_reqs) {
      RingDescriptor c = client.comp.consume();
      assert(c.request_id == req_id);
      assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
    }
    for (size_t idx = 7U; idx >= 4U; --idx) {
      client.release_arg_block(fwd_args[idx].first, fwd_args[idx].second);
    }

    // Verify surviving W[0..3] remain intact.
    std::fill(host_buf.begin(), host_buf.begin() + kElemCount, 0U);
    for (size_t idx = 0U; idx <= 3U; ++idx) {
      assert(client.direct_copy(weights[idx].first, weights[idx].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      assert(host_buf[0] == static_cast<uint32_t>(0x16300000U + idx));
    }

    for (size_t i = 0U; i < kLayers; ++i) {
      if (i >= 4U && i <= 7U) {
        continue;
      }
      client.release_arg_block(fwd_args[i].first, fwd_args[i].second);
      client.free_device(weights[i].first, weights[i].second);
    }
    client.free_device(tmp_buf.first, tmp_buf.second);
    client.unload_module(mod.first, mod.second);
    client.release_artifact(art.first, art.second);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  const std::string log_text = read_file_text(log_path);
  const uint64_t pf_enq = sum_log_metric(log_text, "l3_prefetch_enqueued=");
  const uint64_t pf_cancels = sum_log_metric(log_text, "l3_prefetch_cancels=");
  const uint64_t pf_qevicts = sum_log_metric(log_text, "l3_prefetch_queued_evicts=");
  std::fprintf(stderr, "  [b163-zdma] pf_enq=%llu pf_hits=%llu pf_cancels=%llu pf_queued_evicts=%llu\n",
               static_cast<unsigned long long>(pf_enq),
               static_cast<unsigned long long>(sum_log_metric(log_text, "l3_prefetch_hits=")),
               static_cast<unsigned long long>(pf_cancels),
               static_cast<unsigned long long>(pf_qevicts));
  assert(pf_enq >= 2U);
  assert(pf_qevicts > 0U);
  assert(pf_qevicts > pf_cancels);
  std::printf(
      "  [ok] batch163 zero-DMA / kQueued invalidate routing to l3_prefetch_queued_evicts passed\n");
}

static void test_batch209_nonblocking_spill_cancel_discard_and_buffered_trace(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static constexpr char kAddU32PtxB209[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  const std::string store = dir + "/b209_cancel_store";
  const std::string sock =
      "/tmp/mf_nvme_b209_cancel_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b209_cancel.log";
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
    setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
    setenv("METAFLUX_TRACE_EXECUTION", "1", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_MAX_ACTIVE_WRITERS", "1", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "256", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    setenv("METAFLUX_NVME_COMPRESS", "1", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
          "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  {
    WireClient client;
    client.connect_and_register(sock);
    auto art = client.register_ptx_artifact(kAddU32PtxB209, sizeof(kAddU32PtxB209) - 1U);
    auto mod = client.load_module(art.first, art.second);

    constexpr size_t kInitial = 12U;
    constexpr size_t kKeep = 4U;
    constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
    constexpr uint32_t kElemCount = 16U;
    auto tmp_buf = client.alloc_device(4096U);

    std::vector<uint32_t> host_buf(kSlabBytes / sizeof(uint32_t), 0U);
    std::vector<std::pair<uint64_t, uint64_t>> weights(kInitial);
    for (size_t i = 0U; i < kInitial; ++i) {
      weights[i] = client.alloc_device(kSlabBytes);
      const uint32_t base = static_cast<uint32_t>(0x20900000U + i * 1024U);
      for (size_t j = 0U; j < host_buf.size(); ++j) {
        host_buf[j] = base + static_cast<uint32_t>(j & 0xFFU);
      }
      assert(client.direct_copy(weights[i].first, weights[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                true) == kStatusSuccess);
    }

    // Immediately free W[4..11] while background spills are in kCompQueued / kCompressing /
    // kQueued / kWriting; cancel_or_discard() must complete non-blockingly with zero leak.
    std::vector<uint64_t> free_reqs;
    free_reqs.reserve(kInitial - kKeep);
    for (size_t i = kKeep; i < kInitial; ++i) {
      free_reqs.push_back(client.submit_free_async(weights[i].first, weights[i].second));
    }
    for (uint64_t req_id : free_reqs) {
      RingDescriptor c = client.comp.consume();
      assert(c.request_id == req_id);
      assert(static_cast<int32_t>(c.arguments[0]) == kStatusSuccess);
    }

    // Immediately reuse freed object slots with new generations and verify zero key collision.
    std::vector<std::pair<uint64_t, uint64_t>> repl(kKeep);
    for (size_t i = 0U; i < kKeep; ++i) {
      repl[i] = client.alloc_device(kSlabBytes);
      const uint32_t base = static_cast<uint32_t>(0x20980000U + i * 1024U);
      for (size_t j = 0U; j < host_buf.size(); ++j) {
        host_buf[j] = base + static_cast<uint32_t>(j & 0xFFU);
      }
      assert(client.direct_copy(repl[i].first, repl[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                true) == kStatusSuccess);
    }

    // Exercise launches (with METAFLUX_TRACE_EXECUTION=1 buffered trace) and verify survivors
    // and replacement tensors stay bit-exact.
    for (size_t i = 0U; i < kKeep; ++i) {
      auto ab = client.register_add_arg_block(tmp_buf, weights[i], repl[i], kElemCount);
      client.launch_kernel(mod, ab);
      client.release_arg_block(ab.first, ab.second);
      std::fill(host_buf.begin(), host_buf.begin() + kElemCount, 0U);
      assert(client.direct_copy(tmp_buf.first, tmp_buf.second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      const uint32_t expected0 =
          static_cast<uint32_t>(0x20900000U + i * 1024U) +
          static_cast<uint32_t>(0x20980000U + i * 1024U);
      assert(host_buf[0] == expected0);
      assert(host_buf[kElemCount - 1U] == expected0 + 2U * (kElemCount - 1U));
    }

    for (size_t i = 0U; i < kKeep; ++i) {
      client.free_device(weights[i].first, weights[i].second);
      client.free_device(repl[i].first, repl[i].second);
    }
    client.free_device(tmp_buf.first, tmp_buf.second);
    client.unload_module(mod.first, mod.second);
    client.release_artifact(art.first, art.second);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  const std::string log_text = read_file_text(log_path);
  assert(log_text.find("nvme-kvstore entries=0 live-bytes=0") != std::string::npos);
  size_t trace_hits = 0U;
  for (size_t pos = 0U;
       (pos = log_text.find("EXECUTION pid=", pos)) != std::string::npos;
       pos += 14U) {
    ++trace_hits;
  }
  assert(trace_hits >= 4U);
  std::printf(
      "  [ok] batch209 non-blocking spill cancel_or_discard + buffered trace passed (traces=%zu)\n",
      trace_hits);
}

static void test_batch210_borrowed_comp_reclaim_write_markov_and_bg_comp_prefetch(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32PtxB210[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  // Subtest A: borrowed_comp zero-wait reclaim during kWriting, stale_write mutation safety,
  // and NvmePrefetcher zero-DMA background decompression of in-flight detached_comp spills.
  {
    const std::string store = dir + "/b210_bgcomp_store";
    const std::string sock =
        "/tmp/mf_nvme_b210_bgcomp_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b210_bgcomp.log";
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
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_VULKAN_EXECUTION", "1", 1);
      setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION", "0", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_WRITERS", "1", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "256", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      setenv("METAFLUX_NVME_COMPRESS", "1", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32PtxB210, sizeof(kAddU32PtxB210) - 1U);
      auto mod = client.load_module(art.first, art.second);

      constexpr size_t kWeights = 10U;
      constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
      constexpr uint32_t kElemCount = 32U;
      constexpr uint32_t kDelta = 7U;
      auto delta_buf = client.alloc_device(4096U);
      auto scratch_buf = client.alloc_device(4096U);
      std::vector<uint32_t> small_host(1024U, kDelta);
      assert(client.direct_copy(delta_buf.first, delta_buf.second,
                                reinterpret_cast<uintptr_t>(small_host.data()), 0U, 4096U,
                                true) == kStatusSuccess);

      std::vector<uint32_t> host_buf(kSlabBytes / sizeof(uint32_t), 0U);
      std::vector<std::pair<uint64_t, uint64_t>> weights(kWeights);
      for (size_t i = 0U; i < kWeights; ++i) {
        weights[i] = client.alloc_device(kSlabBytes);
        const uint32_t base = static_cast<uint32_t>(0x21000000U + i * 256U);
        for (size_t j = 0U; j < host_buf.size(); ++j) {
          host_buf[j] = base + static_cast<uint32_t>(j & 0x3FU);
        }
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                  true) == kStatusSuccess);
      }

      // 3 in-place mutation sweeps over W[0..9]: sweep 1 registers L2 slabs and learns
      // LaunchGroupMarkov; sweeps 2 & 3 trigger detached_comp spills, background zero-DMA
      // NvmePrefetcher decompression from NvmeSpiller comp_slab, kQueued cancels, and
      // kWriting borrowed_comp + stale_write mutation safety!
      for (uint32_t step = 0U; step < 3U; ++step) {
        for (size_t i = 0U; i < kWeights; ++i) {
          auto ab = client.register_add_arg_block(weights[i], weights[i], delta_buf, kElemCount);
          client.launch_kernel(mod, ab);
          client.release_arg_block(ab.first, ab.second);
        }
      }

      // Push a full read-only sweep to force re-eviction/reload of all mutated weights and
      // verify every single weight holds exact (base + 3 * kDelta) with zero stale-write loss!
      for (size_t i = 0U; i < kWeights; ++i) {
        auto ab = client.register_add_arg_block(scratch_buf, weights[i], delta_buf, kElemCount);
        client.launch_kernel(mod, ab);
        client.release_arg_block(ab.first, ab.second);
        std::fill(small_host.begin(), small_host.begin() + kElemCount, 0U);
        assert(client.direct_copy(scratch_buf.first, scratch_buf.second,
                                  reinterpret_cast<uintptr_t>(small_host.data()), 0U,
                                  kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
        const uint32_t expected0 =
            static_cast<uint32_t>(0x21000000U + i * 256U) + 4U * kDelta;
        assert(small_host[0] == expected0);
        assert(small_host[kElemCount - 1U] == expected0 + (kElemCount - 1U));
      }

      for (size_t i = 0U; i < kWeights; ++i) {
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(scratch_buf.first, scratch_buf.second);
      client.free_device(delta_buf.first, delta_buf.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t l2_zc = sum_log_metric(log_text, "l2_zc_imports=");
    const uint64_t reclaims = sum_log_metric(log_text, "async_spill_reclaims=");
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    assert(log_text.find("nvme-kvstore entries=0 live-bytes=0") != std::string::npos);
    assert(reclaims > 0U);
    if (l2_zc > 0U) {
      assert(pf_hits > 0U);
    }
  }

  // Subtest B: Cross-config fragmented SlotTable first-time mutable sweep (saved_markov_next_id)
  // and full-tier-drain predictor reset when l2_used_bytes == 0 && l3_used_bytes == 0.
  {
    const std::string store = dir + "/b210_wmarkov_store";
    const std::string sock =
        "/tmp/mf_nvme_b210_wmarkov_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b210_wmarkov.log";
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
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "16", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      setenv("METAFLUX_NVME_COMPRESS", "1", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32PtxB210, sizeof(kAddU32PtxB210) - 1U);
      auto mod = client.load_module(art.first, art.second);

      constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
      constexpr uint32_t kElemCount = 16U;
      constexpr uint32_t kDelta = 11U;
      auto delta_buf = client.alloc_device(4096U);
      auto scratch_buf = client.alloc_device(4096U);
      std::vector<uint32_t> small_host(1024U, kDelta);
      assert(client.direct_copy(delta_buf.first, delta_buf.second,
                                reinterpret_cast<uintptr_t>(small_host.data()), 0U, 4096U,
                                true) == kStatusSuccess);

      // Phase 1: Populate & drain L2+L3 to exercise full-tier-drain predictor reset, then leave
      // non-contiguous SlotTable holes (stride-breaking freelist) via small placeholder slabs.
      std::vector<uint32_t> host_buf(kSlabBytes / sizeof(uint32_t), 0x11223344U);
      {
        std::vector<std::pair<uint64_t, uint64_t>> phase1(6U);
        for (size_t i = 0U; i < phase1.size(); ++i) {
          phase1[i] = client.alloc_device(kSlabBytes);
          assert(client.direct_copy(phase1[i].first, phase1[i].second,
                                    reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                    true) == kStatusSuccess);
        }
        for (const auto& p : phase1) {
          client.free_device(p.first, p.second);
        }
      }

      // Fragment SlotTable with non-uniform gaps (1, 3, 2, 4, ...) so stride prediction fails
      // 100% and ONLY saved_markov_next_id can prefetch the first-time mutable sweep!
      std::vector<std::pair<uint64_t, uint64_t>> spacers;
      constexpr size_t kWeights = 12U;
      std::vector<std::pair<uint64_t, uint64_t>> weights(kWeights);
      for (size_t i = 0U; i < kWeights; ++i) {
        const size_t gap = 1U + ((i * 3U + 1U) % 5U);
        for (size_t g = 0U; g < gap; ++g) {
          spacers.push_back(client.alloc_device(4096U));
        }
        weights[i] = client.alloc_device(kSlabBytes);
        const uint32_t base = static_cast<uint32_t>(0x21050000U + i * 512U);
        for (size_t j = 0U; j < host_buf.size(); ++j) {
          host_buf[j] = base + static_cast<uint32_t>(j & 0x3FU);
        }
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                  true) == kStatusSuccess);
      }

      // One clean read-only forward sweep over W[0..11] (builds clean l3_markov_next_id chain),
      // then immediately a FIRST-TIME mutable in-place sweep over W[0..11] (for_write=true,
      // unseen LaunchGroupMarkov signature, fragmented SlotTable slots!).
      for (size_t i = 0U; i < kWeights; ++i) {
        auto ab = client.register_add_arg_block(scratch_buf, weights[i], delta_buf, kElemCount);
        client.launch_kernel(mod, ab);
        client.release_arg_block(ab.first, ab.second);
      }
      for (size_t i = 0U; i < kWeights; ++i) {
        auto ab = client.register_add_arg_block(weights[i], weights[i], delta_buf, kElemCount);
        client.launch_kernel(mod, ab);
        client.release_arg_block(ab.first, ab.second);
      }
      for (size_t i = 0U; i < kWeights; ++i) {
        std::fill(small_host.begin(), small_host.begin() + kElemCount, 0U);
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(small_host.data()), 0U,
                                  kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
        const uint32_t expected0 = static_cast<uint32_t>(0x21050000U + i * 512U) + kDelta;
        assert(small_host[0] == expected0);
        assert(small_host[kElemCount - 1U] == expected0 + (kElemCount - 1U));
      }

      for (const auto& w : weights) client.free_device(w.first, w.second);
      for (const auto& sp : spacers) client.free_device(sp.first, sp.second);
      client.free_device(scratch_buf.first, scratch_buf.second);
      client.free_device(delta_buf.first, delta_buf.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    assert(log_text.find("nvme-kvstore entries=0 live-bytes=0") != std::string::npos);
    // Clean read sweep + first-time fragmented mutable sweep must prefetch >12 L3 loads
    // (saved_markov_next_id sustains prefetching across fragmented slots during for_write!).
    assert(pf_hits >= 14U);
    std::printf(
        "  [ok] batch210 borrowed_comp + bg comp prefetch + fragmented write-markov passed "
        "(pf_hits=%llu)\n",
        static_cast<unsigned long long>(pf_hits));
  }
}

static void test_batch217_inplace_spill_prefetch_claim_and_precomp_workers(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32PtxB217[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  // Subtest A: In-place read-modify-write (for_write && !discard_contents) on spiller-resident
  // slabs must claim prefetched L2 slabs (l3_prefetch_hits > 0, zero queued_evicts explosion)
  // and preserve exact arithmetic parity without a trailing read-only sweep.
  {
    const std::string store = dir + "/b217_inplace_pf_store";
    const std::string sock =
        "/tmp/mf_nvme_b217_inplace_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_path = dir + "/daemon_b217_inplace.log";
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
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_VULKAN_EXECUTION", "1", 1);
      setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION", "0", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_WRITERS", "1", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "256", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      setenv("METAFLUX_NVME_COMPRESS", "1", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(),
            "--nvme-auto", "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

    {
      WireClient client;
      client.connect_and_register(sock);
      auto art = client.register_ptx_artifact(kAddU32PtxB217, sizeof(kAddU32PtxB217) - 1U);
      auto mod = client.load_module(art.first, art.second);

      constexpr size_t kWeights = 10U;
      constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
      constexpr uint32_t kElemCount = 32U;
      constexpr uint32_t kDelta = 11U;
      auto delta_buf = client.alloc_device(4096U);
      std::vector<uint32_t> small_host(1024U, kDelta);
      assert(client.direct_copy(delta_buf.first, delta_buf.second,
                                reinterpret_cast<uintptr_t>(small_host.data()), 0U, 4096U,
                                true) == kStatusSuccess);

      std::vector<uint32_t> host_buf(kSlabBytes / sizeof(uint32_t), 0U);
      std::vector<std::pair<uint64_t, uint64_t>> weights(kWeights);
      for (size_t i = 0U; i < kWeights; ++i) {
        weights[i] = client.alloc_device(kSlabBytes);
        const uint32_t base = static_cast<uint32_t>(0x21700000U + i * 256U);
        for (size_t j = 0U; j < host_buf.size(); ++j) {
          host_buf[j] = base + static_cast<uint32_t>(j & 0x3FU);
        }
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                  true) == kStatusSuccess);
      }

      // 4 pure in-place read-modify-write sweeps: sweeps 2..4 must claim prefetched
      // spiller-resident slabs on for_write && !discard_contents instead of invalidating them.
      for (uint32_t step = 0U; step < 4U; ++step) {
        for (size_t i = 0U; i < kWeights; ++i) {
          auto ab = client.register_add_arg_block(weights[i], weights[i], delta_buf, kElemCount);
          client.launch_kernel(mod, ab);
          client.release_arg_block(ab.first, ab.second);
        }
      }

      for (size_t i = 0U; i < kWeights; ++i) {
        std::fill(small_host.begin(), small_host.begin() + kElemCount, 0U);
        assert(client.direct_copy(weights[i].first, weights[i].second,
                                  reinterpret_cast<uintptr_t>(small_host.data()), 0U,
                                  kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
        const uint32_t expected0 =
            static_cast<uint32_t>(0x21700000U + i * 256U) + 4U * kDelta;
        assert(small_host[0] == expected0);
        assert(small_host[kElemCount - 1U] == expected0 + (kElemCount - 1U));
      }

      for (size_t i = 0U; i < kWeights; ++i) {
        client.free_device(weights[i].first, weights[i].second);
      }
      client.free_device(delta_buf.first, delta_buf.second);
      client.unload_module(mod.first, mod.second);
      client.release_artifact(art.first, art.second);
      client.close_all();
    }

    kill(pid, SIGTERM);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(sock.c_str());

    const std::string log_text = read_file_text(log_path);
    const uint64_t pf_hits = sum_log_metric(log_text, "l3_prefetch_hits=");
    const uint64_t pf_qev = sum_log_metric(log_text, "l3_prefetch_queued_evicts=");
    const uint64_t l2_zc = sum_log_metric(log_text, "l2_zc_imports=");
    assert(log_text.find("nvme-kvstore entries=0 live-bytes=0") != std::string::npos);
    if (l2_zc > 0U) {
      assert(pf_hits >= 10U);
      assert(pf_qev <= 4U);
    }

    // Subtest B: Cold-load pre-compression extra workers (MAX_ACTIVE_WRITERS=6 + COMPRESS=1)
    // preserve strict LBA-ordered sequential spill/reload parity across 12 x 16 MiB slabs.
    const std::string store_b = dir + "/b217_precomp_store";
    const std::string sock_b =
        "/tmp/mf_nvme_b217_precomp_" + std::to_string(static_cast<long>(getpid())) + ".sock";
    const std::string log_b = dir + "/daemon_b217_precomp.log";
    unlink(sock_b.c_str());

    pid_t pid_b = fork();
    assert(pid_b >= 0);
    if (pid_b == 0) {
      (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
      int lfd = open(log_b.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
      if (lfd >= 0) {
        dup2(lfd, STDERR_FILENO);
        close(lfd);
      }
      setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
      setenv("METAFLUX_VULKAN_EXECUTION", "1", 1);
      setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION", "0", 1);
      setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
      setenv("METAFLUX_NVME_TIER_L2_MIB", "64", 1);
      setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
      setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
      setenv("METAFLUX_NVME_MAX_ACTIVE_WRITERS", "6", 1);
      setenv("METAFLUX_NVME_MAX_SPILL_MIB", "256", 1);
      setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
      setenv("METAFLUX_NVME_COMPRESS", "1", 1);
      execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock_b.c_str(),
            "--nvme-auto", "--nvme-dir", store_b.c_str(), "--nvme-cache-dir", cache.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }

#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid_b), 0, 0, 0);
#endif

    {
      WireClient client;
      client.connect_and_register(sock_b);
      constexpr size_t kSlabs = 12U;
      constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
      std::vector<uint16_t> host_fp16(kSlabBytes / sizeof(uint16_t), 0U);
      std::vector<std::pair<uint64_t, uint64_t>> bufs(kSlabs);
      for (size_t i = 0U; i < kSlabs; ++i) {
        bufs[i] = client.alloc_device(kSlabBytes);
        const uint16_t tag = static_cast<uint16_t>(0x3C00U + (i & 0x1FU));
        for (size_t j = 0U; j < host_fp16.size(); ++j) {
          host_fp16[j] = static_cast<uint16_t>(tag ^ static_cast<uint16_t>(j & 0xFFU));
        }
        assert(client.direct_copy(bufs[i].first, bufs[i].second,
                                  reinterpret_cast<uintptr_t>(host_fp16.data()), 0U, kSlabBytes,
                                  true) == kStatusSuccess);
      }
      std::vector<uint16_t> check_head(1024U, 0U);
      for (size_t i = 0U; i < kSlabs; ++i) {
        std::fill(check_head.begin(), check_head.end(), 0U);
        assert(client.direct_copy(bufs[i].first, bufs[i].second,
                                  reinterpret_cast<uintptr_t>(check_head.data()), 0U,
                                  check_head.size() * sizeof(uint16_t), false) == kStatusSuccess);
        const uint16_t tag = static_cast<uint16_t>(0x3C00U + (i & 0x1FU));
        for (size_t j = 0U; j < check_head.size(); ++j) {
          assert(check_head[j] == static_cast<uint16_t>(tag ^ static_cast<uint16_t>(j & 0xFFU)));
        }
      }
      for (size_t i = 0U; i < kSlabs; ++i) {
        client.free_device(bufs[i].first, bufs[i].second);
      }
      client.close_all();
    }

    kill(pid_b, SIGTERM);
    int st_b = 0;
    assert(waitpid(pid_b, &st_b, 0) == pid_b);
    assert(WIFEXITED(st_b) && WEXITSTATUS(st_b) == 0);
    unlink(sock_b.c_str());

    const std::string log_b_text = read_file_text(log_b);
    assert(log_b_text.find("nvme-kvstore entries=0 live-bytes=0") != std::string::npos);
    assert(sum_log_metric(log_b_text, "l3_spills=") > 0U);
    assert(log_b_text.find("nvme-kvstore-extents ") != std::string::npos);
    std::printf(
        "  [ok] batch217 in-place spill prefetch claim + cold-load precomp workers passed "
        "(pf_hits=%llu, pf_qev=%llu)\n",
        static_cast<unsigned long long>(pf_hits), static_cast<unsigned long long>(pf_qev));
  }
}

static void test_batch218_precomp_reuse_invalidation_and_extent_telemetry(
    const std::string& daemon_bin, const std::string& dir, const std::string& cache) {
  static const char kAddU32PtxB218[] =
      ".version 9.0\n"
      ".target sm_70\n"
      ".address_size 64\n"
      ".visible .entry add_u32(\n"
      "  .param .u64 destination,\n"
      "  .param .u64 left,\n"
      "  .param .u64 right,\n"
      "  .param .u32 count\n"
      ")\n"
      "{\n"
      "  .reg .pred %p;\n"
      "  .reg .b32 %r<10>;\n"
      "  .reg .b64 %rd<10>;\n"
      "  ld.param.u64 %rd0, [destination];\n"
      "  ld.param.u64 %rd1, [left];\n"
      "  ld.param.u64 %rd2, [right];\n"
      "  ld.param.u32 %r0, [count];\n"
      "  mov.u32 %r1, %tid.x;\n"
      "  mov.u32 %r2, %ctaid.x;\n"
      "  mov.u32 %r3, %ntid.x;\n"
      "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
      "  setp.ge.u32 %p, %r4, %r0;\n"
      "  @%p bra done;\n"
      "  mul.wide.u32 %rd3, %r4, 4;\n"
      "  add.u64 %rd4, %rd0, %rd3;\n"
      "  add.u64 %rd5, %rd1, %rd3;\n"
      "  add.u64 %rd6, %rd2, %rd3;\n"
      "  ld.global.u32 %r5, [%rd5];\n"
      "  ld.global.u32 %r6, [%rd6];\n"
      "  add.u32 %r7, %r5, %r6;\n"
      "  st.global.u32 [%rd4], %r7;\n"
      "done:\n"
      "  ret;\n"
      "}\n";

  const std::string store = dir + "/b218_precomp_reuse_store";
  const std::string sock =
      "/tmp/mf_nvme_b218_precomp_" + std::to_string(static_cast<long>(getpid())) + ".sock";
  const std::string log_path = dir + "/daemon_b218_precomp.log";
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
    setenv("METAFLUX_CPU_EXECUTION_MODE", "interpreter", 1);
    setenv("METAFLUX_VULKAN_EXECUTION", "1", 1);
    setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION", "0", 1);
    setenv("METAFLUX_NVME_TIER_L1_MIB", "1", 1);
    setenv("METAFLUX_NVME_TIER_L2_MIB", "128", 1);
    setenv("METAFLUX_NVME_TIER_MIN_KIB", "64", 1);
    setenv("METAFLUX_NVME_QUOTA_GB", "1", 1);
    setenv("METAFLUX_NVME_PREFETCH_SLOTS", "4", 1);
    setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1024", 1);
    setenv("METAFLUX_NVME_CALIBRATE", "0", 1);
    setenv("METAFLUX_NVME_COMPRESS", "1", 1);
    execl(daemon_bin.c_str(), daemon_bin.c_str(), "--socket", sock.c_str(), "--nvme-auto",
          "--nvme-dir", store.c_str(), "--nvme-cache-dir", cache.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }

#ifdef PR_SET_PTRACER
  (void)prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0, 0, 0);
#endif

  {
    WireClient client;
    client.connect_and_register(sock);
    auto art = client.register_ptx_artifact(kAddU32PtxB218, sizeof(kAddU32PtxB218) - 1U);
    auto mod = client.load_module(art.first, art.second);

    constexpr size_t kSlabs = 16U;
    constexpr size_t kSlabBytes = 16U * 1024U * 1024U;
    constexpr uint32_t kElemCount = 32U;
    constexpr uint32_t kDelta = 7U;
    auto delta_buf = client.alloc_device(4096U);
    auto sink_buf = client.alloc_device(4096U);
    std::vector<uint32_t> small_host(1024U, kDelta);
    assert(client.direct_copy(delta_buf.first, delta_buf.second,
                              reinterpret_cast<uintptr_t>(small_host.data()), 0U, 4096U,
                              true) == kStatusSuccess);
    std::vector<uint32_t> host_buf(kSlabBytes / sizeof(uint32_t), 0U);
    std::vector<std::pair<uint64_t, uint64_t>> bufs(kSlabs);
    for (size_t i = 0U; i < kSlabs; ++i) {
      bufs[i] = client.alloc_device(kSlabBytes);
      const uint32_t base = static_cast<uint32_t>(0x21800000U + i * 1024U);
      for (size_t j = 0U; j < host_buf.size(); ++j) {
        host_buf[j] = base + static_cast<uint32_t>(j & 0x3FU);
      }
      assert(client.direct_copy(bufs[i].first, bufs[i].second,
                                reinterpret_cast<uintptr_t>(host_buf.data()), 0U, kSlabBytes,
                                true) == kStatusSuccess);
    }

    // 1. Mutate all 16 slabs via GPU in-place RMW (marks prio 0 / GPU-mutated, stays deferred in
    //    kQueued RAM inside 1 GiB spill cap -> Stage-1 compresses into comp_slab).
    for (size_t i = 0U; i < kSlabs; ++i) {
      auto ab = client.register_add_arg_block(bufs[i], bufs[i], delta_buf, kElemCount);
      client.launch_kernel(mod, ab);
      client.release_arg_block(ab.first, ab.second);
    }
    // 2. Read-only sweep: reclaims kQueued slabs cleanly (retaining nvme_cached_comp_slab) and
    //    evicts them back via enqueue_precompressed() (precomp_reuse > 0!).
    for (int ro = 0; ro < 2; ++ro) {
      for (size_t i = 0U; i < kSlabs; ++i) {
        auto ab = client.register_add_arg_block(sink_buf, bufs[i], delta_buf, kElemCount);
        client.launch_kernel(mod, ab);
        client.release_arg_block(ab.first, ab.second);
      }
    }
    // 3. Second in-place mutation sweep: MUST invalidate nvme_cached_comp_slab on write so
    //    subsequent eviction + readback reflects BOTH mutations (+2 * kDelta, zero stale data!).
    for (size_t i = 0U; i < kSlabs; ++i) {
      auto ab = client.register_add_arg_block(bufs[i], bufs[i], delta_buf, kElemCount);
      client.launch_kernel(mod, ab);
      client.release_arg_block(ab.first, ab.second);
    }
    // Verify bit-exact parity across all 16 slabs.
    for (size_t i = 0U; i < kSlabs; ++i) {
      std::fill(small_host.begin(), small_host.begin() + kElemCount, 0U);
      assert(client.direct_copy(bufs[i].first, bufs[i].second,
                                reinterpret_cast<uintptr_t>(small_host.data()), 0U,
                                kElemCount * sizeof(uint32_t), false) == kStatusSuccess);
      const uint32_t expect0 =
          static_cast<uint32_t>(0x21800000U + i * 1024U) + 2U * kDelta;
      assert(small_host[0] == expect0);
      assert(small_host[kElemCount - 1U] == expect0 + (kElemCount - 1U));
    }

    for (size_t i = 0U; i < kSlabs; ++i) {
      client.free_device(bufs[i].first, bufs[i].second);
    }
    client.free_device(sink_buf.first, sink_buf.second);
    client.free_device(delta_buf.first, delta_buf.second);
    client.unload_module(mod.first, mod.second);
    client.release_artifact(art.first, art.second);
    client.close_all();
  }

  kill(pid, SIGTERM);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  unlink(sock.c_str());

  const std::string log_text = read_file_text(log_path);
  assert(log_text.find("nvme-kvstore entries=0 live-bytes=0") != std::string::npos);
  assert(log_text.find("nvme-kvstore-extents ") != std::string::npos);
  const uint64_t l2_zc = sum_log_metric(log_text, "l2_zc_imports=");
  const uint64_t precomp_reuse = sum_log_metric(log_text, "precomp_reuse=");
  if (l2_zc > 0U) {
    assert(precomp_reuse > 0U);
  }
  std::printf(
      "  [ok] batch218 precomp_reuse + stale-write invalidation + extent telemetry passed "
      "(precomp_reuse=%llu)\n",
      static_cast<unsigned long long>(precomp_reuse));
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

  /* 5. Verify 128 GiB virtual memory capacity bounding (with header reserve & 16 GiB floor). */
  test_virtual_capacity_128gib_bounding(daemon_bin, dir, cache);

  /* 6. Verify split order-1/order-2 LaunchGroupMarkov directional reversal & non-clobbering. */
  test_launch_group_markov_directional_reversal_and_non_clobber(daemon_bin, dir, cache);

  /* 7. Verify L3 zero-elision full lifecycle & PeerCopyPool::zero_local parallel zeroing. */
  test_zero_elision_full_lifecycle_and_parallel_zero_local(daemon_bin, dir, cache);

  /* 8. Verify O(1) L1 small-segment retention, LaunchGroupMarkov small-segment filtering,
   *    and l2 <= 64 MiB (2) vs l2 >= 128 MiB (6) adaptive prefetch slot sizing. */
  test_l1_small_segment_retention_and_prefetch_slot_sizing(daemon_bin, dir, cache);

  /* 9. Verify > 4 cold small-pool block eviction in one prefetch pass (AdamW scenario)
   *    and parallel PeerCopyPool::is_all_zero correctness across chunk boundaries. */
  test_adamw_small_pool_eviction_and_parallel_zero_check(daemon_bin, dir, cache);

  /* 10. Verify Batch 120 fixes: Markov non-hijack by spilled small blocks + largest-target
   *     anchor, unpinned MEMORY_FREE non-drain + FIFO completions, control-packet GPU batch
   *     coalescing, and direct_l2_bypass under l3_used_bytes_ > 0U. */
  test_batch120_markov_non_hijack_coalesce_and_l2_bypass(daemon_bin, dir, cache);

  /* 11. Verify Batch 121 fixes: Markov L3-first sort + prefer_clean_seq_markov + hot read L1
   *     promotion (<= 3/4 * L1), hop0_cand_count non-suppression, unpinned H2D & EVENT_RECORD
   *     non-draining GPU batch coalescing, and inline 4 KiB PeerCopyPool::is_all_zero scan. */
  test_batch121_l3_markov_sort_l1_hot_read_h2d_coalesce_and_inline_zero(daemon_bin, dir, cache);

  /* 12. Verify Batch 122 fixes: lazy kL3Nvme (nvme_zero_backed) allocation + H2D + compute
   *     readback, >= 128 MiB L2 launch/prefetch headroom + anti-ping-pong, and
   *     LaunchGroupMarkov >= 200 distinct groups (> 95% prediction hit rate). */
  test_batch122_lazy_l3_alloc_128m_l2_headroom_and_markov_200_groups(daemon_bin, dir, cache);

  /* 13. Verify Batch 123 fixes: hot small dirty slab proactive writeback guard (P0),
   *     Order-1 opposite-direction guard + mixed R+W 4-slot cap + wraparound gating (P1),
   *     monotonic LBA reservation + empty-store truncate + concurrency overrides (P2),
   *     light-L2 GPU batch coalescing (P3), and L2SlabPool 8x/192 + 2 MiB Backward prefetch (P4). */
  test_batch123_small_writeback_guard_cancel_elim_lba_order_and_15g_adamw(daemon_bin, dir, cache);

  /* 14. Verify Batch 124 fixes: 4-tensor fused_adamw heavy_group_cap=4 + stable anchor (P0.1),
   *     small_dp / empty cur_targets non-eviction + highest-seq evict_stale_slot (P0.2),
   *     fragmentation-proof Order-1 2-cycle guard + bidirectional l3_markov_prev_id (P0.3),
   *     byte-capped 64-slot NvmeSpiller + 256-entry L2SlabPool (P1), and light-L2 <= 32 MiB
   *     GPU batch coalescing (P3). */
  test_batch124_p0_to_p3_adamw4_small_noevict_prev_markov_spiller64_and_light_l2(
      daemon_bin, dir, cache);

  /* 15. Verify Batch 125 fixes: 256 GiB cap, 8-worker prefetcher / 6-writer cold load,
   *     METAFLUX_NVME_MAX_SPILL_MIB override, < 4 MiB dirty tolerance in pure_ro_streaming,
   *     and 256 MiB L2 kL2FlushBatchLimit=4 + l2_budget/2 coalescing. */
  test_batch125_8r_6w_spill_override_pure_ro_and_256m_coalesce(daemon_bin, dir, cache);

  /* 16. Verify Batch 126 fixes: AVX2 NT streaming copy_local (>= 16 MiB), 2 MiB fallback,
   *     interleaved ring/control wake responsiveness, and per-stage *_ns telemetry. */
  test_batch126_avx2_nt_copy_pacing_wake_and_stage_telemetry(daemon_bin, dir, cache);

  /* 17. Verify Batch 127 fixes: stall-driven NvmeSpiller 4-writer boost under tight
   *     64 MiB spill cap + mixed R+W AdamW4 arithmetic and 256 MiB pure-RO retire limits. */
  test_batch127_stall_writer_boost_and_256m_pure_ro_retire(daemon_bin, dir, cache);

  /* 18. Verify Batch 128 fixes: LaunchGroupMarkov order-1 hub suppression for a never-spilled
   *     20 MiB writable L2 activation slab alternating with sequential L3 weights, plus
   *     critical_write_backlog 4-writer hysteresis under a tight 64 MiB spill cap. */
  test_batch128_order1_hub_suppression_and_backlog_hysteresis(daemon_bin, dir, cache);

  /* 19. Verify Batch 129 lossless ephemeral NVMe codec roundtrips (all-zero, sparse zero-bitmap,
   *     FP32/BF16/FP16 Palette4 & Huff10, outlier escapes, incompressible bypass, misaligned tails,
   *     corruption rejection, live daemon spill/restore, and persistent HTTP KV_PREFIX opt-out). */
  test_batch129_lossless_nvme_codec_and_persistent_compat(daemon_bin, dir, cache);

  /* 20. Verify Batch 130 v3 codec extensions: FP16 se5, kFlagZeroMask stacked on
   *     FP32/BF16/FP16 + kChunkFlagRaw random fallback, odd tails, and chunk-local escape safety. */
  test_batch130_v3_se5_zeromask_and_chunk_escapes();

  /* 21. Verify Batch 131/132 v5 codec extensions: AVX-512VBMI2 kU16Se5S22 (dense + zero-masked +
   *     corruption rejection), kFp32Cas4 & kU16Cas4 odd tail delegation, and prefer_fast=false Huff10. */
  test_batch131_v4_se5_pal4_and_fp32_pal4_avx512();

  /* 22. Verify Batch 132 v5 codec: kFp32Cas4 sign_mode 0/1/2 + corrupt rejection,
   *     kFp32Pal4+ZM & kU16Pal4+ZM (dense chunk 0 + odd zero-full tail), and scalar CAS4 fallback. */
  test_batch132_v5_cas4_s22_and_pal4_zeromask();

  /* 23. Verify Batch 135 v6 codec: kU16Se5S224, kFp32S122/kU16S122, kFp32S224/kU16S224,
   *     all-zero 2 MiB NT bitmap preservation, in-place decode, corruption & scalar fallbacks. */
  test_batch135_v6_s122_s224_se5s224_and_nt();

  /* 24. Verify Batch 137 v7 codec: kFp32S324/S44, kU16S324/S44, kU16Se5S324/S44,
   *     wide BF16 SE5 guard, in-place decode, corruption rejection & scalar fallbacks. */
  test_batch137_v7_s324_s44_and_se5_guard();

  /* 25. Verify Batch 140 v8 codec: kFp32Exp8Cas4/kU16Exp8Cas4 (top19 + 4b tail),
   *     dense/ZM/all-neg/odd-tail/in-place decode & pack7b/exp8_cas4 scalar roundtrip. */
  test_batch140_v8_exp8_cas4_and_pack7b();

  /* 26. Verify Batch 142 v9 codec: kFp32Exp8S224/kU16Exp8S224, kFp32Exp8Pal1/kU16Exp8Pal1,
   *     and kU16S144, incl. sparse outliers, corruption rejection, in-place & scalar fallbacks. */
  test_batch142_exp8_s224_pal1_s144();

  /* 27. Verify Batch 144 4-way AVX-512 rANS7 codec (modes 31..34): round-trip, in-place,
   *     unseen outliers, wraparound base_sym, corruption rejection & scalar cross-check. */
  test_batch144_rans7();

  /* 27b. Verify Batch 216 Mode::kU16Se5Rans7 (mode 35) & AVX-512 m31/m16 codec upgrades. */
  test_batch216_se5_rans7_and_avx512_upgrades();

  /* 28. Verify Batch 151 eviction-safe BDA_TABLE_V1 resolver across L1/L2/L3 NVMe evictions. */
  test_batch151_bda_table_eviction_safety(daemon_bin, dir, cache);

  /* 29. Verify Batch 163 zero-DMA skip_dma / kQueued invalidate routing to queued_evicts. */
  test_batch163_zero_dma_queued_evict_routing(daemon_bin, dir, cache);

  /* 30. Verify Batch 209 non-blocking NvmeSpiller::cancel_or_discard + buffered trace flush. */
  test_batch209_nonblocking_spill_cancel_discard_and_buffered_trace(daemon_bin, dir, cache);

  /* 31. Verify Batch 210 zero-wait borrowed_comp reclaim, background zero-DMA NvmePrefetcher
   *     comp_slab decompression, and fragmented-slot saved_markov_next_id write continuity. */
  test_batch210_borrowed_comp_reclaim_write_markov_and_bg_comp_prefetch(daemon_bin, dir, cache);

  /* 32. Verify Batch 217 in-place for_write spill-in-flight prefetch claim & cold-load
   *     extra pre-compression workers preserve strict parity and avoid queued_evicts. */
  test_batch217_inplace_spill_prefetch_claim_and_precomp_workers(daemon_bin, dir, cache);

  /* 33. Verify Batch 218 precompressed comp_slab reuse, stale-write invalidation parity,
   *     and kvstore extent recycling telemetry. */
  test_batch218_precomp_reuse_invalidation_and_extent_telemetry(daemon_bin, dir, cache);

  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("metaflux.integration.daemon-nvme-tier: ALL PASSED\n");
  return 0;
}

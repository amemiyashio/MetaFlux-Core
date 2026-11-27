#include "server_internal.hpp"

namespace metaflux::service::detail {

volatile std::sig_atomic_t shutdown_requested = 0;

[[nodiscard]] std::uint64_t monotonic_time_ns() noexcept {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  const auto nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
  return nanoseconds <= 0 ? UINT64_C(0) : static_cast<std::uint64_t>(nanoseconds);
}

void signal_handler(int signal_number) {
  if (signal_number == SIGINT || signal_number == SIGTERM) {
    shutdown_requested = 1;
  }
}

[[nodiscard]] bool is_peer_memory_descriptor(int fd, pid_t peer_pid) noexcept {
  std::array<char, 64> path{};
  struct stat descriptor_attributes{};
  struct stat path_attributes{};
  struct statfs filesystem_attributes{};
  const int length =
      std::snprintf(path.data(), path.size(), "/proc/%ld/mem", static_cast<long>(peer_pid));
  const int descriptor_flags = fcntl(fd, F_GETFL);
  return fd >= 0 && peer_pid > 0 && length > 0 && static_cast<std::size_t>(length) < path.size() &&
         descriptor_flags >= 0 && (descriptor_flags & O_ACCMODE) == O_RDWR &&
         fstat(fd, &descriptor_attributes) == 0 && stat(path.data(), &path_attributes) == 0 &&
         fstatfs(fd, &filesystem_attributes) == 0 &&
         filesystem_attributes.f_type == PROC_SUPER_MAGIC &&
         descriptor_attributes.st_dev == path_attributes.st_dev &&
         descriptor_attributes.st_ino == path_attributes.st_ino;
}

[[nodiscard]] mf_shared_status_v1 copy_peer_memory(int fd, std::uint64_t address,
                                                   std::uint8_t* bytes, std::uint64_t byte_count,
                                                   bool read_from_peer) noexcept {
  const auto maximum_offset = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  const auto maximum_transfer = static_cast<std::uint64_t>(std::numeric_limits<ssize_t>::max());
  std::uint64_t completed = 0U;
  if (fd < 0 || address == 0U || bytes == nullptr || byte_count == 0U || address > maximum_offset ||
      byte_count > maximum_offset - address) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  while (completed < byte_count) {
    const auto transfer_size =
        static_cast<std::size_t>(std::min(byte_count - completed, maximum_transfer));
    const auto offset = static_cast<off_t>(address + completed);
    ssize_t transferred = -1;
    do {
      transferred =
          read_from_peer
              ? pread(fd, bytes + static_cast<std::size_t>(completed), transfer_size, offset)
              : pwrite(fd, bytes + static_cast<std::size_t>(completed), transfer_size, offset);
    } while (transferred < 0 && errno == EINTR);
    if (transferred <= 0) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    completed += static_cast<std::uint64_t>(transferred);
  }
  return MF_SHARED_SUCCESS;
}

[[nodiscard]] PacketStatus receive_packet(int socket_fd, std::uint32_t maximum_descriptors,
                                          ReceivedPacket& out_packet) noexcept {
  union {
    cmsghdr alignment;
    std::array<std::uint8_t, CMSG_SPACE(sizeof(int) * 3U)> bytes;
  } control{};
  iovec vector{};
  msghdr message{};
  ssize_t received = -1;
  std::array<int, 3> raw_descriptors{-1, -1, -1};
  std::uint32_t descriptor_count = 0;

  if (socket_fd < 0 || maximum_descriptors > raw_descriptors.size()) {
    return PacketStatus::kMalformed;
  }
  out_packet = ReceivedPacket{};
  for (;;) {
    control = {};
    message = {};
    vector.iov_base = out_packet.bytes.data();
    vector.iov_len = out_packet.bytes.size();
    message.msg_iov = &vector;
    message.msg_iovlen = 1;
    message.msg_control = control.bytes.data();
    message.msg_controllen = control.bytes.size();
    received = recvmsg(socket_fd, &message, MSG_CMSG_CLOEXEC);
    if (received < 0 && errno == EINTR && shutdown_requested == 0) {
      continue;
    }
    break;
  }
  if (received == 0) {
    return PacketStatus::kEof;
  }
  if (received < 0) {
    return PacketStatus::kSystemError;
  }

  for (cmsghdr* header = CMSG_FIRSTHDR(&message); header != nullptr;
       header = CMSG_NXTHDR(&message, header)) {
    if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
        header->cmsg_len < CMSG_LEN(0)) {
      for (std::uint32_t index = 0; index < descriptor_count; ++index) {
        (void)close(raw_descriptors[index]);
      }
      return PacketStatus::kMalformed;
    }
    const std::size_t payload_size = header->cmsg_len - CMSG_LEN(0);
    if (payload_size % sizeof(int) != 0U ||
        payload_size / sizeof(int) > raw_descriptors.size() - descriptor_count) {
      std::array<int, 3> incoming_descriptors{-1, -1, -1};
      const std::size_t incoming_count =
          std::min(payload_size / sizeof(int), incoming_descriptors.size());
      std::memcpy(incoming_descriptors.data(), CMSG_DATA(header), incoming_count * sizeof(int));
      for (std::size_t index = 0; index < incoming_count; ++index) {
        (void)close(incoming_descriptors[index]);
      }
      for (std::uint32_t index = 0; index < descriptor_count; ++index) {
        (void)close(raw_descriptors[index]);
      }
      return PacketStatus::kMalformed;
    }
    const auto incoming = static_cast<std::uint32_t>(payload_size / sizeof(int));
    std::memcpy(raw_descriptors.data() + descriptor_count, CMSG_DATA(header), payload_size);
    descriptor_count += incoming;
  }
  if ((message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0 ||
      received != static_cast<ssize_t>(out_packet.bytes.size()) ||
      descriptor_count > maximum_descriptors) {
    for (std::uint32_t index = 0; index < descriptor_count; ++index) {
      (void)close(raw_descriptors[index]);
    }
    return PacketStatus::kMalformed;
  }
  for (std::uint32_t index = 0; index < descriptor_count; ++index) {
    out_packet.descriptors[index].reset(raw_descriptors[index]);
  }
  out_packet.descriptor_count = descriptor_count;
  return PacketStatus::kOk;
}

[[nodiscard]] bool send_packet(int socket_fd, std::span<const std::uint8_t> bytes,
                               std::span<const int> descriptors) noexcept {
  union {
    cmsghdr alignment;
    std::array<std::uint8_t, CMSG_SPACE(sizeof(int) * 3U)> bytes;
  } control{};
  iovec vector{};
  msghdr message{};
  ssize_t sent = -1;
  if (socket_fd < 0 || bytes.empty() || descriptors.size() > 3U) {
    return false;
  }
  vector.iov_base = const_cast<std::uint8_t*>(bytes.data());
  vector.iov_len = bytes.size();
  message.msg_iov = &vector;
  message.msg_iovlen = 1;
  if (!descriptors.empty()) {
    auto* header = reinterpret_cast<cmsghdr*>(control.bytes.data());
    message.msg_control = control.bytes.data();
    message.msg_controllen = CMSG_SPACE(sizeof(int) * descriptors.size());
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int) * descriptors.size());
    std::memcpy(CMSG_DATA(header), descriptors.data(), sizeof(int) * descriptors.size());
  }
  do {
    sent = sendmsg(socket_fd, &message, MSG_NOSIGNAL);
  } while (sent < 0 && errno == EINTR && shutdown_requested == 0);
  return sent == static_cast<ssize_t>(bytes.size());
}

mf_shared_status_v1 PayloadMapping::map(UniqueFd fd, std::uint64_t expected_size,
                                        bool writable, bool immutable,
                                        PayloadMapping& out_mapping) noexcept {
  struct stat attributes{};
  if (!fd.valid() || expected_size == 0U || expected_size > kMaximumObjectSize ||
      expected_size > std::numeric_limits<std::size_t>::max() ||
      fstat(fd.get(), &attributes) != 0 || !S_ISREG(attributes.st_mode) ||
      attributes.st_size < 0 || static_cast<std::uint64_t>(attributes.st_size) != expected_size) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const int seals = fcntl(fd.get(), F_GET_SEALS);
  const int required_seals = F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
  if (seals < 0 || (seals & required_seals) != required_seals ||
      (immutable && (seals & F_SEAL_WRITE) == 0) || (writable && (seals & F_SEAL_WRITE) != 0)) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const int protection = writable ? PROT_READ | PROT_WRITE : PROT_READ;
  void* mapping =
      mmap(nullptr, static_cast<std::size_t>(expected_size), protection, MAP_SHARED, fd.get(), 0);
  if (mapping == MAP_FAILED) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  out_mapping.reset();
  out_mapping.fd_ = std::move(fd);
  out_mapping.mapping_ = mapping;
  out_mapping.size_ = expected_size;
  out_mapping.writable_ = writable;
  return MF_SHARED_SUCCESS;
}

void PayloadMapping::reset() noexcept {
  if (mapping_ != nullptr && size_ <= std::numeric_limits<std::size_t>::max()) {
    (void)munmap(mapping_, static_cast<std::size_t>(size_));
  }
  mapping_ = nullptr;
  size_ = 0;
  writable_ = false;
  fd_.reset();
}

[[nodiscard]] std::optional<std::uint64_t> process_start_time(std::uint32_t pid) noexcept {
  std::array<char, 4096> bytes{};
  std::array<char, 64> path{};
  const int length = std::snprintf(path.data(), path.size(), "/proc/%u/stat", pid);
  if (length <= 0 || static_cast<std::size_t>(length) >= path.size()) {
    return std::nullopt;
  }
  UniqueFd fd(open(path.data(), O_RDONLY | O_CLOEXEC));
  if (!fd.valid()) {
    return std::nullopt;
  }
  ssize_t count = -1;
  do {
    count = read(fd.get(), bytes.data(), bytes.size() - 1U);
  } while (count < 0 && errno == EINTR);
  if (count <= 0) {
    return std::nullopt;
  }
  const std::string_view text(bytes.data(), static_cast<std::size_t>(count));
  const std::size_t close = text.rfind(')');
  if (close == std::string_view::npos || close + 2U >= text.size()) {
    return std::nullopt;
  }
  std::size_t cursor = close + 2U;
  for (std::uint32_t field = 3U; field <= 22U; ++field) {
    const std::size_t end = text.find(' ', cursor);
    const std::size_t token_end = end == std::string_view::npos ? text.size() : end;
    if (token_end <= cursor) {
      return std::nullopt;
    }
    if (field == 22U) {
      std::uint64_t value = 0;
      const char* begin = text.data() + cursor;
      const char* finish = text.data() + token_end;
      const auto [position, error] = std::from_chars(begin, finish, value);
      if (error != std::errc{} || position != finish || value == 0U) {
        return std::nullopt;
      }
      return value;
    }
    if (end == std::string_view::npos) {
      return std::nullopt;
    }
    cursor = end + 1U;
  }
  return std::nullopt;
}

[[nodiscard]] bool process_name(std::uint32_t pid,
                                std::array<std::uint8_t, MF_CLIENT_PROCESS_NAME_SIZE_V1>& out_name,
                                std::uint32_t& out_length) noexcept {
  std::array<char, 4096> target{};
  std::array<char, 64> path{};
  int length = std::snprintf(path.data(), path.size(), "/proc/%u/exe", pid);
  if (length <= 0 || static_cast<std::size_t>(length) >= path.size()) {
    return false;
  }
  ssize_t target_length = readlink(path.data(), target.data(), target.size() - 1U);
  std::string_view name;
  if (target_length > 0) {
    const std::string_view full(target.data(), static_cast<std::size_t>(target_length));
    const std::size_t slash = full.rfind('/');
    name = slash == std::string_view::npos ? full : full.substr(slash + 1U);
  } else {
    length = std::snprintf(path.data(), path.size(), "/proc/%u/comm", pid);
    if (length <= 0 || static_cast<std::size_t>(length) >= path.size()) {
      return false;
    }
    UniqueFd fd(open(path.data(), O_RDONLY | O_CLOEXEC));
    if (!fd.valid()) {
      return false;
    }
    do {
      target_length = read(fd.get(), target.data(), target.size() - 1U);
    } while (target_length < 0 && errno == EINTR);
    if (target_length <= 0) {
      return false;
    }
    name = std::string_view(target.data(), static_cast<std::size_t>(target_length));
    while (!name.empty() && (name.back() == '\n' || name.back() == '\r')) {
      name.remove_suffix(1U);
    }
  }
  if (name.empty()) {
    return false;
  }
  const std::size_t copied =
      std::min(name.size(), static_cast<std::size_t>(MF_CLIENT_PROCESS_NAME_SIZE_V1 - 1U));
  std::fill(out_name.begin(), out_name.end(), UINT8_C(0));
  std::memcpy(out_name.data(), name.data(), copied);
  out_length = static_cast<std::uint32_t>(copied);
  return true;
}

} // namespace metaflux::service::detail

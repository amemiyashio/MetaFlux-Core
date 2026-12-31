#include "metaflux/runtime/vulkan_spirv_cache.hpp"

#include "metaflux/runtime/assembly.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

#if METAFLUX_RUNTIME_VULKAN
#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compute/engines/vulkan/worker.hpp"
#include "metaflux/compiler/ir/cache.hpp"
#include "metaflux/compiler/ir/kernel_ir.hpp"
#include "metaflux/hal/binding/execution.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <iomanip>
#include <new>
#include <sstream>
#include <sys/stat.h>
#include <system_error>
#include <type_traits>
#include <unistd.h>
#include <unordered_set>
#include <vector>
#include <zlib.h>
#endif

namespace metaflux::runtime {

namespace {

thread_local std::uint32_t g_tls_launch_grid_z = 1U;
thread_local std::uint32_t g_tls_launch_block_z = 1U;

#if METAFLUX_RUNTIME_VULKAN
thread_local AsyncLaunchCaptureInfo* g_tls_async_launch_capture = nullptr;
[[nodiscard]] inline std::uint32_t active_launch_grid_z() noexcept { return g_tls_launch_grid_z; }
[[nodiscard]] inline std::uint32_t active_launch_block_z() noexcept { return g_tls_launch_block_z; }
#endif

} // namespace

ScopedLaunchDimZ::ScopedLaunchDimZ(std::uint32_t grid_z, std::uint32_t block_z) noexcept {
  if (__builtin_expect(grid_z != 1U || block_z != 1U, 0)) {
    prev_grid_z = g_tls_launch_grid_z;
    prev_block_z = g_tls_launch_block_z;
    g_tls_launch_grid_z = grid_z;
    g_tls_launch_block_z = block_z;
    active = true;
  }
}

ScopedLaunchDimZ::~ScopedLaunchDimZ() noexcept {
  if (__builtin_expect(active, 0)) {
    g_tls_launch_grid_z = prev_grid_z;
    g_tls_launch_block_z = prev_block_z;
  }
}

ScopedAsyncLaunchCapture::ScopedAsyncLaunchCapture() noexcept
#if METAFLUX_RUNTIME_VULKAN
    : prev(g_tls_async_launch_capture) {
  g_tls_async_launch_capture = &info;
}
#else
{
}
#endif

ScopedAsyncLaunchCapture::~ScopedAsyncLaunchCapture() noexcept {
#if METAFLUX_RUNTIME_VULKAN
  g_tls_async_launch_capture = prev;
#endif
}

#if METAFLUX_RUNTIME_VULKAN
struct SharedBackendRuntime::Impl final {
  static constexpr std::size_t kMaxCachedModules = 512U;

  struct CachedModuleEntry final {
    std::shared_ptr<backend::vulkan::VulkanKernelModule> module;
    bool elementwise_count_bound = false;
    bool uses_y_axis = false;
    bool accepts_f64_scalars = false;
    std::uint32_t binding_count = 0U;
    std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments> binding_sources{};
    std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments> binding_roles{};
  };

  std::mutex route_mutex;
  std::atomic<bool> route_initialized{false};
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route;

  mutable std::shared_mutex module_mutex;
  std::unordered_map<std::string, std::shared_ptr<const CachedModuleEntry>> module_cache;
  std::mutex inflight_mutex;
  std::condition_variable inflight_cv;
  std::unordered_set<std::string> inflight_keys;

  std::atomic<std::uint64_t> route_reuses{0U};
  std::atomic<std::uint64_t> pipeline_hits{0U};
  std::atomic<std::uint64_t> pipeline_misses{0U};

  struct InflightGuard final {
    Impl* owner = nullptr;
    std::string key;
    ~InflightGuard() {
      if (owner != nullptr && !key.empty()) {
        {
          std::lock_guard<std::mutex> lk(owner->inflight_mutex);
          owner->inflight_keys.erase(key);
        }
        owner->inflight_cv.notify_all();
      }
    }
  };

  [[nodiscard]] std::shared_ptr<backend::vulkan::VulkanExecutionRoute> get_or_create_route() {
    if (__builtin_expect(route_initialized.load(std::memory_order_acquire), 1)) {
      if (route) {
        route_reuses.fetch_add(1U, std::memory_order_relaxed);
      }
      return route;
    }
    std::lock_guard<std::mutex> lock(route_mutex);
    if (!route_initialized.load(std::memory_order_relaxed)) {
      route = backend::vulkan::create_vulkan_execution_route();
      route_initialized.store(true, std::memory_order_release);
    } else if (route) {
      route_reuses.fetch_add(1U, std::memory_order_relaxed);
    }
    return route;
  }

  [[nodiscard]] std::shared_ptr<const CachedModuleEntry>
  lookup_or_claim_module(const std::string& key_hex, InflightGuard& out_guard) {
    {
      std::shared_lock<std::shared_mutex> lock(module_mutex);
      const auto it = module_cache.find(key_hex);
      if (it != module_cache.end() && it->second != nullptr) {
        pipeline_hits.fetch_add(1U, std::memory_order_relaxed);
        return it->second;
      }
    }
    std::unique_lock<std::mutex> ilk(inflight_mutex);
    for (;;) {
      {
        std::shared_lock<std::shared_mutex> lock(module_mutex);
        const auto it = module_cache.find(key_hex);
        if (it != module_cache.end() && it->second != nullptr) {
          pipeline_hits.fetch_add(1U, std::memory_order_relaxed);
          return it->second;
        }
      }
      if (!inflight_keys.contains(key_hex)) {
        inflight_keys.insert(key_hex);
        out_guard.owner = this;
        out_guard.key = key_hex;
        pipeline_misses.fetch_add(1U, std::memory_order_relaxed);
        return nullptr;
      }
      inflight_cv.wait(ilk, [&]() { return !inflight_keys.contains(key_hex); });
    }
  }

  void store_module(const std::string& key_hex, std::shared_ptr<const CachedModuleEntry> entry) {
    if (key_hex.empty() || entry == nullptr) {
      return;
    }
    std::unique_lock<std::shared_mutex> lock(module_mutex);
    if (module_cache.size() >= kMaxCachedModules && !module_cache.contains(key_hex)) {
      module_cache.erase(module_cache.begin());
    }
    module_cache.try_emplace(key_hex, std::move(entry));
  }

  void reset() noexcept {
    {
      std::unique_lock<std::shared_mutex> mlock(module_mutex);
      module_cache.clear();
    }
    {
      std::lock_guard<std::mutex> rlock(route_mutex);
      route.reset();
      route_initialized.store(false, std::memory_order_release);
    }
  }
};

SharedBackendRuntime::SharedBackendRuntime() : impl_(std::make_unique<Impl>()) {}
SharedBackendRuntime::~SharedBackendRuntime() { reset(); }
void SharedBackendRuntime::reset() noexcept {
  if (impl_) {
    impl_->reset();
  }
}
SharedBackendRuntime::Stats SharedBackendRuntime::stats() const noexcept {
  if (!impl_) {
    return {};
  }
  return Stats{
      .route_reuses = impl_->route_reuses.load(std::memory_order_relaxed),
      .pipeline_hits = impl_->pipeline_hits.load(std::memory_order_relaxed),
      .pipeline_misses = impl_->pipeline_misses.load(std::memory_order_relaxed),
  };
}

bool shared_backend_runtime_env_enabled() noexcept {
  const char* val = std::getenv("METAFLUX_SHARED_VULKAN_ROUTE");
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  return !(val[0] == '0' || val[0] == 'n' || val[0] == 'N' || val[0] == 'f' || val[0] == 'F');
}

struct FastDispatchPlan::PreparedState final {
  backend::vulkan::VulkanPreparedFastDispatch vk{};
};

FastDispatchPlan::FastDispatchPlan() = default;
FastDispatchPlan::~FastDispatchPlan() = default;

void FastDispatchPlan::reset() noexcept {
  direct_ready_ = false;
  prepared_valid_ = false;
  prepared_attempted_ = false;
  if (prepared_) {
    prepared_->vk.valid = false;
  }
  route_.reset();
  module_.reset();
  dispatch_threads_ = 0U;
  view_count_ = 0U;
}

bool FastDispatchPlan::try_capture(const AsyncLaunchCaptureInfo& info,
                                   std::span<const backend::Argument> arguments) noexcept {
  reset();
  if (!info.captured || info.route == nullptr || info.module == nullptr ||
      arguments.size() > kMaxDirectViews) {
    return false;
  }
  for (std::size_t vi = 0U; vi < arguments.size(); ++vi) {
    const auto& arg = arguments[vi];
    if (const auto* buf = std::get_if<backend::BufferArgument>(&arg)) {
      views_[vi] = mf_buffer_view_v1{
          reinterpret_cast<std::byte*>(buf->words.data()),
          buf->words.size_bytes(),
          buf->writable,
          0,
      };
    } else if (const auto* u32v = std::get_if<std::uint32_t>(&arg)) {
      scalar_storage_[vi] = static_cast<std::uint64_t>(*u32v);
      views_[vi] = mf_buffer_view_v1{
          reinterpret_cast<std::byte*>(&scalar_storage_[vi]),
          sizeof(std::uint32_t),
          false,
          0,
      };
    } else if (const auto* f32v = std::get_if<backend::Float32Argument>(&arg)) {
      scalar_storage_[vi] = static_cast<std::uint64_t>(f32v->bits);
      views_[vi] = mf_buffer_view_v1{
          reinterpret_cast<std::byte*>(&scalar_storage_[vi]),
          sizeof(std::uint32_t),
          false,
          0,
      };
    } else if (const auto* f64v = std::get_if<backend::Float64Argument>(&arg)) {
      scalar_storage_[vi] = f64v->bits;
      views_[vi] = mf_buffer_view_v1{
          reinterpret_cast<std::byte*>(&scalar_storage_[vi]),
          sizeof(std::uint64_t),
          false,
          0,
      };
    } else {
      return false;
    }
  }
  route_ = info.route;
  module_ = info.module;
  dispatch_threads_ = info.dispatch_threads;
  view_count_ = static_cast<std::uint8_t>(arguments.size());
  direct_ready_ = true;
  prepared_attempted_ = false;
  return true;
}

bool FastDispatchPlan::submit_prepared_async(std::uint64_t& out_ticket,
                                             bool flush_now) const noexcept {
  if (__builtin_expect(!prepared_valid_ || prepared_ == nullptr || route_ == nullptr, 0)) {
    return false;
  }
  auto* route = static_cast<backend::vulkan::VulkanExecutionRoute*>(route_.get());
  backend::vulkan::VulkanAsyncTicket ticket{};
  if (__builtin_expect(route->submit_prepared_async(prepared_->vk, ticket, flush_now), 1)) {
    out_ticket = ticket.event_handle;
    return true;
  }
  return false;
}

bool FastDispatchPlan::prepare_and_submit_async(std::uint32_t grid_y, std::uint32_t grid_z,
                                                std::uint64_t& out_ticket,
                                                std::string& out_diagnostic) {
  if (__builtin_expect(!direct_ready_ || route_ == nullptr || module_ == nullptr, 0)) {
    return false;
  }
  auto* route = static_cast<backend::vulkan::VulkanExecutionRoute*>(route_.get());
  auto* mod = static_cast<backend::vulkan::VulkanKernelModule*>(module_.get());
  backend::vulkan::VulkanAsyncTicket ticket{};
  if (__builtin_expect(prepared_valid_ && prepared_ != nullptr &&
                           route->submit_prepared_async(prepared_->vk, ticket),
                       1)) {
    out_ticket = ticket.event_handle;
    return true;
  }
  const auto view_span = std::span<const backend::vulkan::VulkanLaunchBuffer>(views_.data(), view_count_);
  if (prepared_valid_ || !prepared_attempted_) {
    prepared_attempted_ = true;
    if (!prepared_) {
      prepared_ = std::make_unique<PreparedState>();
    }
    if (route->prepare_fast_dispatch(*mod, view_span, dispatch_threads_, 0U, prepared_->vk, grid_y,
                                     grid_z)) {
      prepared_valid_ = prepared_->vk.valid;
      if (prepared_valid_ && route->submit_prepared_async(prepared_->vk, ticket)) {
        out_ticket = ticket.event_handle;
        return true;
      }
    }
  }
  if (__builtin_expect(route->submit_async(*mod, view_span, dispatch_threads_, 0U, ticket,
                                           out_diagnostic, grid_y, grid_z),
                       1)) {
    out_ticket = ticket.event_handle;
    return true;
  }
  return false;
}

bool fast_ticket_timeline_u32(std::uint64_t ticket_handle, std::uint32_t& out_tl32) noexcept {
  return backend::vulkan::VulkanExecutionRoute::fast_ticket_timeline_u32(ticket_handle, out_tl32);
}

void poll_and_preopen_route_slot(void* opaque_route) noexcept {
  if (opaque_route != nullptr) {
    static_cast<backend::vulkan::VulkanExecutionRoute*>(opaque_route)->poll_and_preopen_next_slot();
  }
}

ScopedActiveRouteBatch::ScopedActiveRouteBatch(bool enable) noexcept {
  if (enable) {
    token = backend::vulkan::VulkanExecutionRoute::begin_active_thread_batch();
  }
}

void ScopedActiveRouteBatch::release() noexcept {
  if (token != nullptr) {
    void* t = token;
    token = nullptr;
    backend::vulkan::VulkanExecutionRoute::end_active_thread_batch(t);
  }
}

ScopedActiveRouteBatch::~ScopedActiveRouteBatch() noexcept { release(); }

SpirvCacheSummary shared_spirv_cache_summary() noexcept {
  return shared_vulkan_spirv_cache().stats();
}

namespace {

constexpr char kCacheFormatTag[] = "mf-spirv-disk-cache-v1";
constexpr char kDiskMagic[8] = {'M', 'F', 'S', 'P', 'V', 'C', '0', '1'};
constexpr std::uint32_t kDiskFormatVersion = 1U;
constexpr std::uint32_t kSpirvMagicWord = UINT32_C(0x07230203);
constexpr std::uint32_t kMaxEntryPointLength = 256U;
constexpr std::size_t kKeyHexLength = 64U;
constexpr std::uint64_t kPruneIntervalWrites = 64U;

struct DiskRecordHeader final {
  char magic[8];
  std::uint32_t version;
  std::uint32_t header_bytes;
  std::uint64_t payload_bytes;
  std::uint32_t entry_point_len;
  std::uint32_t refl_entry_point_len;
  std::uint32_t spirv_word_count;
  std::uint32_t reserved0;

  std::uint8_t req_target_digest[32];
  std::uint32_t req_required_features;
  std::uint32_t req_workgroup_size[3];
  std::uint32_t req_subgroup_width;
  std::uint32_t req_address_space_flags;
  std::uint8_t req_requires_bda;
  std::uint8_t req_pad[3];

  std::uint32_t refl_execution_model;
  std::uint32_t refl_workgroup_size[3];
  std::uint32_t refl_required_features;
  std::uint32_t refl_address_space_flags;
  std::uint32_t refl_builtin_flags;
  std::uint32_t refl_argument_count;
  std::uint32_t refl_argument_block_size;
  std::uint8_t refl_argument_target_digest[32];
  std::uint8_t refl_has_workgroup_storage;
  std::uint8_t refl_pad[3];
  std::uint8_t refl_argument_roles[backend::vulkan::kMaxBindingArguments];
  std::uint8_t refl_argument_sources[backend::vulkan::kMaxBindingArguments];
  std::uint32_t refl_push_constant_bytes;
  std::uint32_t refl_ssbo_binding_count;
  std::uint32_t refl_push_constant_mask;
  std::uint8_t refl_push_constant_offsets[backend::vulkan::kMaxBindingArguments];
  std::uint8_t refl_push_constant_sizes[backend::vulkan::kMaxBindingArguments];

  char key_hex[kKeyHexLength];
};
static_assert(std::is_trivially_copyable_v<DiskRecordHeader>);

std::atomic<std::uint64_t> g_tmp_sequence{1U};

bool pread_exact(int fd, void* dst, std::size_t count, std::uint64_t offset) noexcept {
  auto* out = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0U;
  while (done < count) {
    const ssize_t n =
        ::pread(fd, out + done, count - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    done += static_cast<std::size_t>(n);
  }
  return true;
}

bool write_all(int fd, const void* src, std::size_t count) noexcept {
  const auto* in = static_cast<const std::uint8_t*>(src);
  std::size_t done = 0U;
  while (done < count) {
    const ssize_t n = ::write(fd, in + done, count - done);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    done += static_cast<std::size_t>(n);
  }
  return true;
}

std::string bytes_to_hex(const std::uint8_t* data, std::size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.resize(len * 2U);
  for (std::size_t i = 0U; i < len; ++i) {
    out[i * 2U] = kHex[(data[i] >> 4U) & 0xFU];
    out[i * 2U + 1U] = kHex[data[i] & 0xFU];
  }
  return out;
}

std::size_t align_up(std::size_t value, std::size_t align) noexcept {
  return (value + align - 1U) & ~(align - 1U);
}

bool extract_elf_gnu_build_id(int fd, std::uint64_t file_size, std::string& out_hex) {
  Elf64_Ehdr ehdr{};
  if (file_size < sizeof(ehdr) || !pread_exact(fd, &ehdr, sizeof(ehdr), 0U)) {
    return false;
  }
  if (ehdr.e_ident[EI_MAG0] != ELFMAG0 || ehdr.e_ident[EI_MAG1] != ELFMAG1 ||
      ehdr.e_ident[EI_MAG2] != ELFMAG2 || ehdr.e_ident[EI_MAG3] != ELFMAG3 ||
      ehdr.e_ident[EI_CLASS] != ELFCLASS64 || ehdr.e_phentsize != sizeof(Elf64_Phdr) ||
      ehdr.e_phnum == 0U || ehdr.e_phnum > 256U) {
    return false;
  }
  const std::uint64_t ph_bytes =
      static_cast<std::uint64_t>(ehdr.e_phnum) * static_cast<std::uint64_t>(sizeof(Elf64_Phdr));
  if (ehdr.e_phoff > file_size || ph_bytes > file_size - ehdr.e_phoff) {
    return false;
  }
  std::vector<Elf64_Phdr> phdrs(ehdr.e_phnum);
  if (!pread_exact(fd, phdrs.data(), static_cast<std::size_t>(ph_bytes), ehdr.e_phoff)) {
    return false;
  }
  for (const auto& phdr : phdrs) {
    if (phdr.p_type != PT_NOTE || phdr.p_filesz < sizeof(Elf64_Nhdr) ||
        phdr.p_filesz > UINT64_C(65536) || phdr.p_offset > file_size ||
        phdr.p_filesz > file_size - phdr.p_offset) {
      continue;
    }
    std::vector<std::uint8_t> note_bytes(static_cast<std::size_t>(phdr.p_filesz));
    if (!pread_exact(fd, note_bytes.data(), note_bytes.size(), phdr.p_offset)) {
      continue;
    }
    const std::size_t align = (phdr.p_align == 8U) ? 8U : 4U;
    std::size_t pos = 0U;
    while (pos + sizeof(Elf64_Nhdr) <= note_bytes.size()) {
      Elf64_Nhdr nhdr{};
      std::memcpy(&nhdr, note_bytes.data() + pos, sizeof(nhdr));
      pos += sizeof(nhdr);
      const std::size_t name_sz = nhdr.n_namesz;
      const std::size_t desc_sz = nhdr.n_descsz;
      if (name_sz > note_bytes.size() - pos) {
        break;
      }
      const std::size_t name_off = pos;
      const std::size_t name_padded = align_up(name_sz, align);
      if (name_padded > note_bytes.size() - pos) {
        break;
      }
      pos += name_padded;
      if (desc_sz > note_bytes.size() - pos) {
        break;
      }
      const std::size_t desc_off = pos;
      const std::size_t desc_padded = align_up(desc_sz, align);
      if (nhdr.n_type == NT_GNU_BUILD_ID && name_sz == 4U &&
          std::memcmp(note_bytes.data() + name_off, "GNU\0", 4U) == 0 && desc_sz > 0U &&
          desc_sz <= 64U) {
        out_hex = bytes_to_hex(note_bytes.data() + desc_off, desc_sz);
        return true;
      }
      if (desc_padded > note_bytes.size() - pos) {
        break;
      }
      pos += desc_padded;
    }
  }
  return false;
}

template <typename T>
void append_pod(std::vector<std::byte>& buf, const T& value) {
  static_assert(std::is_trivially_copyable_v<T>);
  const auto* p = reinterpret_cast<const std::byte*>(&value);
  buf.insert(buf.end(), p, p + sizeof(T));
}

void append_bytes(std::vector<std::byte>& buf, std::string_view sv) {
  const auto* p = reinterpret_cast<const std::byte*>(sv.data());
  buf.insert(buf.end(), p, p + sv.size());
}

bool valid_key_hex(std::string_view key) noexcept {
  if (key.size() != kKeyHexLength) {
    return false;
  }
  for (char c : key) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) {
      return false;
    }
  }
  return true;
}

std::uint32_t compute_crc32(const std::uint8_t* data, std::size_t len) noexcept {
  uLong crc = ::crc32(0L, Z_NULL, 0U);
  std::size_t off = 0U;
  while (off < len) {
    const std::size_t chunk = std::min<std::size_t>(len - off, UINT32_C(0x40000000));
    crc = ::crc32(crc, data + off, static_cast<uInt>(chunk));
    off += chunk;
  }
  return static_cast<std::uint32_t>(crc);
}

bool env_dump_mlir_enabled() noexcept {
  const char* v = std::getenv("METAFLUX_VULKAN_DUMP_MLIR");
  return v != nullptr && v[0] != '\0' && v[0] != '0';
}

class CachedVulkanCall final : public runtime::PreparedCall {
  static constexpr std::size_t kStackViews = 16U;
  static_assert(std::is_trivially_destructible_v<backend::vulkan::VulkanLaunchBuffer>);
  static_assert(std::is_trivially_destructible_v<backend::vulkan::VulkanBdaTablePatch>);
  struct alignas(backend::vulkan::VulkanLaunchBuffer) RawLaunchViewSlot {
    std::byte bytes[sizeof(backend::vulkan::VulkanLaunchBuffer)];
  };
  struct alignas(backend::vulkan::VulkanBdaTablePatch) RawBdaPatchSlot {
    std::byte bytes[sizeof(backend::vulkan::VulkanBdaTablePatch)];
  };

  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route_;
  std::shared_ptr<backend::vulkan::VulkanKernelModule> module_;
  bool elementwise_count_bound_ = false;
  bool uses_y_axis_ = false;
  bool accepts_f64_scalars_ = false;
  std::uint32_t binding_count_ = 0U;
  std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments> binding_sources_{};
  std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments> binding_roles_{};
  std::array<std::uint32_t, 3> max_wg_{65535U, 65535U, 65535U};

  static constexpr std::size_t kResolvedCacheSlots = 8U;
  struct ResolvedDeviceCacheEntry final {
    std::uint64_t epoch = 0U;
    std::uint32_t arg_count = 0U;
    std::uint32_t dev_mask = 0U;
    std::array<std::uint64_t, kStackViews> handles{};
    std::array<void*, kStackViews> ptrs{};
    std::array<std::uint64_t, kStackViews> sizes{};
  };
  mutable std::array<ResolvedDeviceCacheEntry, kResolvedCacheSlots> resolved_cache_{};
  mutable std::size_t resolved_mru_ = 0U;

  [[nodiscard]] const ResolvedDeviceCacheEntry*
  resolve_cached_device_buffers(const runtime::LaunchRequest& request) const noexcept {
    const std::size_t arg_count = request.arguments.size();
    if (arg_count > kStackViews || !route_) {
      return nullptr;
    }
    const std::uint64_t epoch = route_->buffer_map_epoch();
    if (epoch == 0U) {
      return nullptr;
    }
    std::uint32_t dev_mask = 0U;
    std::array<std::uint64_t, kStackViews> handles;
    for (std::size_t i = 0U; i < arg_count; ++i) {
      if (const auto* dev_buf =
              std::get_if<backend::DeviceBufferArgument>(&request.arguments[i])) {
        if (dev_buf->handle == 0U) {
          return nullptr;
        }
        dev_mask |= (UINT32_C(1) << i);
        handles[i] = dev_buf->handle;
      } else {
        handles[i] = 0U;
      }
    }
    const auto matches_entry = [&](const ResolvedDeviceCacheEntry& e) noexcept -> bool {
      if (e.epoch != epoch || e.arg_count != arg_count || e.dev_mask != dev_mask) {
        return false;
      }
      std::uint32_t m = dev_mask;
      while (m != 0U) {
        const auto bit = static_cast<std::size_t>(__builtin_ctz(m));
        m &= (m - 1U);
        if (e.handles[bit] != handles[bit]) {
          return false;
        }
      }
      return true;
    };
    const std::size_t first = resolved_mru_;
    if (__builtin_expect(matches_entry(resolved_cache_[first]), 1)) {
      return &resolved_cache_[first];
    }
    for (std::size_t s = 0U; s < kResolvedCacheSlots; ++s) {
      if (s != first && matches_entry(resolved_cache_[s])) {
        resolved_mru_ = s;
        return &resolved_cache_[s];
      }
    }
    const std::size_t victim = (first + 1U) & (kResolvedCacheSlots - 1U);
    auto& dst = resolved_cache_[victim];
    std::uint64_t locked_epoch = 0U;
    if (!route_->lookup_device_buffers_batch(handles.data(), arg_count, dst.ptrs.data(),
                                             dst.sizes.data(), &locked_epoch)) {
      dst.epoch = 0U;
      return nullptr;
    }
    dst.epoch = locked_epoch;
    dst.arg_count = static_cast<std::uint32_t>(arg_count);
    dst.dev_mask = dev_mask;
    std::memcpy(dst.handles.data(), handles.data(), arg_count * sizeof(std::uint64_t));
    resolved_mru_ = victim;
    return &dst;
  }

  runtime::LaunchResult make_result(mf_shared_status_v1 status = MF_SHARED_SYSTEM_ERROR) const {
    return runtime::LaunchResult{
        .status = status,
        .backend = backend(),
        .memory_active = false,
        .executor_name = "vulkan-native",
        .diagnostic = {},
        .async_ticket = 0U,
    };
  }

  static std::uint32_t dispatch_threads_for(const runtime::LaunchRequest& request) noexcept {
    const auto d = request.dimensions;
    const std::uint64_t threads = static_cast<std::uint64_t>(d.grid_x) * d.block_x;
    return threads > 0U ? static_cast<std::uint32_t>(threads) : request.element_count;
  }

  bool resolve_launch_views(const runtime::LaunchRequest& request,
                            std::array<RawLaunchViewSlot, kStackViews>& stack_views,
                            std::vector<backend::vulkan::VulkanLaunchBuffer>& heap_views,
                            std::span<const backend::vulkan::VulkanLaunchBuffer>& out_views,
                            std::string& out_diagnostic) const {
    out_views = request.buffers;
    if (!request.has_device_buffers) {
      return true;
    }
    const std::size_t arg_count = request.arguments.size();
    auto* dst_views = reinterpret_cast<backend::vulkan::VulkanLaunchBuffer*>(stack_views.data());
    if (__builtin_expect(arg_count <= kStackViews, 1)) {
      const ResolvedDeviceCacheEntry* cached = resolve_cached_device_buffers(request);
      if (__builtin_expect(cached == nullptr, 0)) {
        out_diagnostic = "vulkan launch: invalid device buffer argument";
        return false;
      }
      for (std::size_t i = 0U; i < arg_count; ++i) {
        if ((cached->dev_mask & (UINT32_C(1) << i)) != 0U) {
          const auto& dev_buf = std::get<backend::DeviceBufferArgument>(request.arguments[i]);
          void* ptr = cached->ptrs[i];
          const std::uint64_t total_bytes = cached->sizes[i];
          if (__builtin_expect(ptr == nullptr || dev_buf.byte_count == 0U ||
                                   dev_buf.offset_bytes > total_bytes ||
                                   dev_buf.byte_count > total_bytes - dev_buf.offset_bytes,
                               0)) {
            out_diagnostic = "vulkan launch: invalid device buffer argument";
            return false;
          }
          ::new (static_cast<void*>(&dst_views[i])) backend::vulkan::VulkanLaunchBuffer{
              static_cast<std::byte*>(ptr) + dev_buf.offset_bytes,
              static_cast<std::size_t>(dev_buf.byte_count), dev_buf.writable, 0};
        } else {
          ::new (static_cast<void*>(&dst_views[i]))
              backend::vulkan::VulkanLaunchBuffer(request.buffers[i]);
        }
      }
      out_views = std::span<const backend::vulkan::VulkanLaunchBuffer>(dst_views, arg_count);
      return true;
    }
    heap_views.resize(arg_count);
    dst_views = heap_views.data();
    for (std::size_t i = 0U; i < arg_count; ++i) {
      if (const auto* dev_buf =
              std::get_if<backend::DeviceBufferArgument>(&request.arguments[i])) {
        void* ptr = nullptr;
        std::uint64_t total_bytes = 0U;
        if (!route_->lookup_device_buffer(dev_buf->handle, ptr, total_bytes) || ptr == nullptr ||
            dev_buf->byte_count == 0U || dev_buf->offset_bytes > total_bytes ||
            dev_buf->byte_count > total_bytes - dev_buf->offset_bytes) {
          out_diagnostic = "vulkan launch: invalid device buffer argument";
          return false;
        }
        ::new (static_cast<void*>(&dst_views[i])) backend::vulkan::VulkanLaunchBuffer{
            static_cast<std::byte*>(ptr) + dev_buf->offset_bytes,
            static_cast<std::size_t>(dev_buf->byte_count), dev_buf->writable, 0};
      } else {
        ::new (static_cast<void*>(&dst_views[i]))
            backend::vulkan::VulkanLaunchBuffer(request.buffers[i]);
      }
    }
    out_views = std::span<const backend::vulkan::VulkanLaunchBuffer>(dst_views, arg_count);
    return true;
  }

public:
  CachedVulkanCall(
      std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route,
      std::shared_ptr<backend::vulkan::VulkanKernelModule> module, bool elementwise_count_bound,
      bool uses_y_axis, bool accepts_f64_scalars, std::uint32_t binding_count,
      const std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments>& binding_sources,
      const std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments>& binding_roles)
      : route_(std::move(route)),
        module_(std::move(module)),
        elementwise_count_bound_(elementwise_count_bound),
        uses_y_axis_(uses_y_axis),
        accepts_f64_scalars_(accepts_f64_scalars),
        binding_count_(binding_count),
        binding_sources_(binding_sources),
        binding_roles_(binding_roles),
        max_wg_(route_ ? route_->max_workgroup_count()
                       : std::array<std::uint32_t, 3>{65535U, 65535U, 65535U}) {}

  runtime::BackendKind backend() const noexcept override { return runtime::BackendKind::Vulkan; }

  bool supports(const runtime::LaunchRequest& request) const noexcept override {
    const auto d = request.dimensions;
    const std::uint32_t grid_z = active_launch_grid_z();
    const std::uint32_t block_z = active_launch_block_z();
    if (__builtin_expect(d.grid_x == 0U || d.block_x == 0U || d.grid_y == 0U || d.block_y == 0U ||
                             grid_z == 0U || block_z != 1U,
                         0)) {
      return false;
    }
    if (__builtin_expect(uses_y_axis_ && (d.grid_y != 1U || d.block_y != 1U || grid_z != 1U), 0)) {
      return false;
    }
    const std::uint64_t threads = static_cast<std::uint64_t>(d.grid_x) * d.block_x;
    if (__builtin_expect(threads > UINT32_MAX, 0)) {
      return false;
    }
    if (__builtin_expect(
            elementwise_count_bound_ && request.element_count > 0U && threads < request.element_count,
            0)) {
      return false;
    }
    const std::uint32_t dispatch_threads =
        threads > 0U ? static_cast<std::uint32_t>(threads) : request.element_count;
    const std::uint32_t gx =
        (dispatch_threads == 0U) ? 1U : ((dispatch_threads - 1U) / 128U + 1U);
    if (__builtin_expect(gx > max_wg_[0] || d.grid_y > max_wg_[1] || grid_z > max_wg_[2], 0)) {
      return false;
    }
    if (request.has_device_buffers) {
      if (__builtin_expect(!route_ || !route_->ready(), 0)) {
        return false;
      }
      const std::size_t arg_count = request.arguments.size();
      if (__builtin_expect(arg_count <= kStackViews, 1)) {
        const ResolvedDeviceCacheEntry* cached = resolve_cached_device_buffers(request);
        if (__builtin_expect(cached == nullptr, 0)) {
          return false;
        }
        for (std::size_t i = 0U; i < arg_count; ++i) {
          if ((cached->dev_mask & (UINT32_C(1) << i)) != 0U) {
            const auto& dev_buf = std::get<backend::DeviceBufferArgument>(request.arguments[i]);
            const std::uint64_t total_bytes = cached->sizes[i];
            if (__builtin_expect(cached->ptrs[i] == nullptr || dev_buf.byte_count == 0U ||
                                     dev_buf.offset_bytes > total_bytes ||
                                     dev_buf.byte_count > total_bytes - dev_buf.offset_bytes,
                                 0)) {
              return false;
            }
          } else if (__builtin_expect(
                         !accepts_f64_scalars_ &&
                             std::holds_alternative<backend::Float64Argument>(request.arguments[i]),
                         0)) {
            return false;
          }
        }
        return true;
      }
      for (const auto& arg : request.arguments) {
        if (const auto* dev_buf = std::get_if<backend::DeviceBufferArgument>(&arg)) {
          void* ptr = nullptr;
          std::uint64_t total_bytes = 0U;
          if (!route_->lookup_device_buffer(dev_buf->handle, ptr, total_bytes) || ptr == nullptr ||
              dev_buf->byte_count == 0U || dev_buf->offset_bytes > total_bytes ||
              dev_buf->byte_count > total_bytes - dev_buf->offset_bytes) {
            return false;
          }
        } else if (!accepts_f64_scalars_ &&
                   std::holds_alternative<backend::Float64Argument>(arg)) {
          return false;
        }
      }
    } else if (!request.native_compatible && !accepts_f64_scalars_) {
      return false;
    }
    return true;
  }

  bool supports_bda_table_patches() const noexcept override {
    return route_ && route_->ready() && binding_count_ > 0U &&
           binding_count_ <= backend::vulkan::kMaxBindingArguments;
  }

  runtime::LaunchResult launch(const runtime::LaunchRequest& request) override {
    runtime::LaunchResult result = make_result();
    const std::uint32_t dispatch_threads = dispatch_threads_for(request);
    const std::uint32_t grid_y = request.dimensions.grid_y;
    const std::uint32_t grid_z = active_launch_grid_z();

    std::array<RawLaunchViewSlot, kStackViews> stack_views;
    std::vector<backend::vulkan::VulkanLaunchBuffer> heap_views;
    std::span<const backend::vulkan::VulkanLaunchBuffer> launch_views;
    if (!resolve_launch_views(request, stack_views, heap_views, launch_views, result.diagnostic)) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      return result;
    }

    if (request.mode == backend::LaunchMode::Async ||
        request.mode == backend::LaunchMode::AsyncNoBarrier ||
        request.mode == backend::LaunchMode::AsyncBarrierAll) {
      const std::uint32_t launch_flags =
          (request.mode == backend::LaunchMode::AsyncBarrierAll)
              ? MF_BACKEND_LAUNCH_BARRIER_ALL
              : ((request.mode == backend::LaunchMode::AsyncNoBarrier)
                     ? MF_BACKEND_LAUNCH_NO_BARRIER
                     : 0U);
      backend::vulkan::VulkanAsyncTicket ticket{};
      if (route_->submit_async(*module_, launch_views, dispatch_threads, launch_flags, ticket,
                               result.diagnostic, grid_y, grid_z)) {
        if (__builtin_expect(g_tls_async_launch_capture != nullptr && launch_flags == 0U, 0)) {
          g_tls_async_launch_capture->route = route_;
          g_tls_async_launch_capture->module = module_;
          g_tls_async_launch_capture->host_fence_ptr = route_->host_fence_ptr();
          g_tls_async_launch_capture->dispatch_threads = dispatch_threads;
          g_tls_async_launch_capture->captured = true;
        }
        result.async_ticket = ticket.event_handle;
        result.status = MF_SHARED_SUCCESS;
        result.memory_active = true;
        return result;
      }
      result.diagnostic.clear();
    }

    auto frame = route_->prepare_launch(*module_, launch_views, dispatch_threads, result.diagnostic,
                                        grid_y, grid_z);
    mf_runtime_execution execution{};
    const auto binding = frame ? frame->binding() : mf_backend_binding_v1{};
    const auto launch_req = frame ? frame->request() : mf_backend_launch_v1{};
    const bool completed =
        frame && mf_runtime_execution_bind(&execution, &binding) == MF_BACKEND_SUCCESS &&
        mf_runtime_submit(&execution, &launch_req, frame->event()) == MF_BACKEND_SUCCESS &&
        mf_runtime_wait(&execution, frame->event(), UINT64_C(10000000000)) == MF_BACKEND_SUCCESS &&
        frame->complete(result.diagnostic);
    result.status = completed ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
    result.memory_active = completed;
    return result;
  }

  runtime::LaunchResult
  launch_with_bda_patches(const runtime::LaunchRequest& request,
                          std::span<const runtime::BdaTablePatch> bda_patches) override {
    if (bda_patches.empty()) {
      return launch(request);
    }
    runtime::LaunchResult result = make_result();
    if (request.mode != backend::LaunchMode::Async &&
        request.mode != backend::LaunchMode::AsyncNoBarrier &&
        request.mode != backend::LaunchMode::AsyncBarrierAll) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      result.diagnostic = "vulkan bda launch: async mode required";
      return result;
    }
    if (!route_ || !route_->ready() || binding_count_ == 0U ||
        binding_count_ > backend::vulkan::kMaxBindingArguments) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      result.diagnostic = "vulkan bda launch: execution route or reflection unavailable";
      return result;
    }

    constexpr std::size_t kStackPatches = 64U;
    std::array<RawBdaPatchSlot, kStackPatches> stack_patches;
    std::size_t stack_patch_count = 0U;
    std::vector<backend::vulkan::VulkanBdaTablePatch> heap_patches;
    auto append_patch = [&](const backend::vulkan::VulkanBdaTablePatch& patch) {
      if (heap_patches.empty() && stack_patch_count < kStackPatches) {
        auto* dst = reinterpret_cast<backend::vulkan::VulkanBdaTablePatch*>(
            stack_patches[stack_patch_count++].bytes);
        ::new (static_cast<void*>(dst)) backend::vulkan::VulkanBdaTablePatch(patch);
        return;
      }
      if (heap_patches.empty()) {
        heap_patches.reserve(stack_patch_count + 16U);
        const auto* base = reinterpret_cast<const backend::vulkan::VulkanBdaTablePatch*>(
            stack_patches.data());
        heap_patches.insert(heap_patches.end(), base, base + stack_patch_count);
      }
      heap_patches.push_back(patch);
    };

    for (const auto& patch : bda_patches) {
      if (patch.device_address == 0U || (patch.byte_offset % 4U) != 0U ||
          patch.arg_index >= request.buffers.size() ||
          patch.arg_index >= request.arguments.size() ||
          (!std::holds_alternative<backend::BufferArgument>(request.arguments[patch.arg_index]) &&
           !std::holds_alternative<backend::DeviceBufferArgument>(
               request.arguments[patch.arg_index]))) {
        result.status = MF_SHARED_INVALID_ARGUMENT;
        result.diagnostic = "vulkan bda launch: invalid BDA table patch";
        return result;
      }
      bool matched = false;
      for (std::uint32_t binding = 0U; binding < binding_count_; ++binding) {
        if (binding_sources_[binding] != patch.arg_index) {
          continue;
        }
        if (binding_roles_[binding] == backend::vulkan::kBindingRoleWrite) {
          result.status = MF_SHARED_INVALID_ARGUMENT;
          result.diagnostic = "vulkan bda launch: writable BDA table patch unsupported";
          return result;
        }
        append_patch(
            backend::vulkan::VulkanBdaTablePatch{binding, patch.byte_offset, patch.device_address});
        matched = true;
      }
      if (!matched) {
        result.status = MF_SHARED_INVALID_ARGUMENT;
        result.diagnostic = "vulkan bda launch: BDA table arg_index has no kernel binding";
        return result;
      }
    }

    std::array<RawLaunchViewSlot, kStackViews> stack_views;
    std::vector<backend::vulkan::VulkanLaunchBuffer> heap_views;
    std::span<const backend::vulkan::VulkanLaunchBuffer> launch_views;
    if (!resolve_launch_views(request, stack_views, heap_views, launch_views, result.diagnostic)) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      return result;
    }

    const std::span<const backend::vulkan::VulkanBdaTablePatch> translated_patches =
        heap_patches.empty()
            ? std::span<const backend::vulkan::VulkanBdaTablePatch>(
                  reinterpret_cast<const backend::vulkan::VulkanBdaTablePatch*>(
                      stack_patches.data()),
                  stack_patch_count)
            : std::span<const backend::vulkan::VulkanBdaTablePatch>(heap_patches);
    const std::uint32_t launch_flags =
        (request.mode == backend::LaunchMode::AsyncBarrierAll)
            ? MF_BACKEND_LAUNCH_BARRIER_ALL
            : ((request.mode == backend::LaunchMode::AsyncNoBarrier)
                   ? MF_BACKEND_LAUNCH_NO_BARRIER
                   : 0U);
    const std::uint32_t grid_y = request.dimensions.grid_y;
    const std::uint32_t grid_z = active_launch_grid_z();
    backend::vulkan::VulkanAsyncTicket ticket{};
    if (route_->submit_async_with_bda_table(*module_, launch_views, dispatch_threads_for(request),
                                            launch_flags, translated_patches, ticket,
                                            result.diagnostic, grid_y, grid_z)) {
      result.async_ticket = ticket.event_handle;
      result.status = MF_SHARED_SUCCESS;
      result.memory_active = true;
      return result;
    }
    result.status = MF_SHARED_DEVICE_LOST;
    return result;
  }
};

class CachedVulkanProvider final : public runtime::Provider {
  SpirvArtifactDiskCache* cache_ = nullptr;
  std::shared_ptr<SharedBackendRuntime> shared_runtime_;
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route_;

  void ensure_route() {
    if (!route_) {
      if (shared_runtime_ != nullptr && shared_runtime_->impl() != nullptr) {
        route_ = shared_runtime_->impl()->get_or_create_route();
      } else {
        route_ = backend::vulkan::create_vulkan_execution_route();
      }
    }
  }

public:
  explicit CachedVulkanProvider(SpirvArtifactDiskCache* cache,
                                std::shared_ptr<SharedBackendRuntime> shared_runtime = {}) noexcept
      : cache_(cache != nullptr ? cache : &shared_vulkan_spirv_cache()),
        shared_runtime_(std::move(shared_runtime)) {}

  runtime::ProviderDescriptor descriptor() const override {
    return {"vulkan", runtime::provider_interface_version,
            runtime::Program | runtime::MathematicalOperation};
  }

  mf_shared_status_v1 allocate_device_buffer(std::uint64_t byte_count, std::uint64_t alignment,
                                             std::uint32_t memory_flags,
                                             backend::DeviceBufferInfo& out_info) override {
    (void)memory_flags;
    out_info = {};
    if (byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    ensure_route();
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    std::uint64_t handle = 0U;
    void* mapped_ptr = nullptr;
    std::uint64_t device_addr = 0U;
    if (!route_->allocate_device_buffer(byte_count, alignment, handle, mapped_ptr, device_addr)) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    out_info.handle = handle;
    out_info.byte_count = byte_count;
    out_info.mapped_ptr = mapped_ptr;
    out_info.device_address = device_addr;
    return MF_SHARED_SUCCESS;
  }

  void free_device_buffer(std::uint64_t handle) noexcept override {
    if (route_) {
      route_->free_device_buffer(handle);
    }
  }

  mf_shared_status_v1 register_host_buffer(void* host_ptr, std::uint64_t byte_count,
                                           backend::DeviceBufferInfo& out_info) override {
    out_info = {};
    if (host_ptr == nullptr || byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    ensure_route();
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    std::uint64_t handle = 0U;
    std::uint64_t device_addr = 0U;
    if (!route_->register_host_buffer(host_ptr, byte_count, handle, device_addr)) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    out_info.handle = handle;
    out_info.byte_count = byte_count;
    out_info.mapped_ptr = host_ptr;
    out_info.device_address = device_addr;
    return MF_SHARED_SUCCESS;
  }

  void unregister_host_buffer(std::uint64_t handle) noexcept override {
    if (route_) {
      route_->unregister_host_buffer(handle);
    }
  }

  mf_shared_status_v1 upload_device_buffer(std::uint64_t dst_handle, std::uint64_t dst_offset,
                                           const void* src_host,
                                           std::uint64_t byte_count) override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    if (dst_handle == 0U || src_host == nullptr || byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    void* mapped = nullptr;
    std::uint64_t total_bytes = 0U;
    if (!route_->lookup_device_buffer(dst_handle, mapped, total_bytes) || mapped == nullptr ||
        dst_offset > total_bytes || byte_count > total_bytes - dst_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (!route_->synchronize()) {
      return MF_SHARED_DEVICE_LOST;
    }
    std::memcpy(static_cast<std::uint8_t*>(mapped) + dst_offset, src_host,
                static_cast<std::size_t>(byte_count));
    return MF_SHARED_SUCCESS;
  }

  mf_shared_status_v1 download_device_buffer(std::uint64_t src_handle, std::uint64_t src_offset,
                                             void* dst_host,
                                             std::uint64_t byte_count) override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    if (src_handle == 0U || dst_host == nullptr || byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    void* mapped = nullptr;
    std::uint64_t total_bytes = 0U;
    if (!route_->lookup_device_buffer(src_handle, mapped, total_bytes) || mapped == nullptr ||
        src_offset > total_bytes || byte_count > total_bytes - src_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (!route_->synchronize()) {
      return MF_SHARED_DEVICE_LOST;
    }
    std::memcpy(dst_host, static_cast<const std::uint8_t*>(mapped) + src_offset,
                static_cast<std::size_t>(byte_count));
    return MF_SHARED_SUCCESS;
  }

  mf_shared_status_v1 flush_provider() override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_SUCCESS;
    }
    std::string diagnostic;
    return route_->flush_async(diagnostic) ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
  }

  mf_shared_status_v1 synchronize_provider() override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_SUCCESS;
    }
    return route_->synchronize() ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
  }

  mf_shared_status_v1 poll_async_ticket(std::uint64_t ticket_handle,
                                        bool& out_complete) override {
    out_complete = true;
    if (!route_ || !route_->ready() || ticket_handle == 0U) {
      return MF_SHARED_SUCCESS;
    }
    const backend::vulkan::VulkanAsyncTicket ticket{ticket_handle, 0U};
    return route_->poll_ticket(ticket, out_complete) ? MF_SHARED_SUCCESS
                                                     : MF_SHARED_INVALID_ARGUMENT;
  }

  mf_shared_status_v1 wait_async_ticket(std::uint64_t ticket_handle,
                                        std::uint64_t timeout_ns) override {
    if (!route_ || !route_->ready() || ticket_handle == 0U) {
      return MF_SHARED_SUCCESS;
    }
    const backend::vulkan::VulkanAsyncTicket ticket{ticket_handle, 0U};
    return route_->wait_ticket(ticket, timeout_ns) ? MF_SHARED_SUCCESS : MF_SHARED_TIMEOUT;
  }

  std::unique_ptr<runtime::PreparedCall> prepare(const runtime::PrepareRequest& request) override {
    ensure_route();
    if (!route_) {
      return {};
    }

    const std::string_view kname = request.program.name;
    const bool wave32_d1024 =
        kname == "metaflux_general_layernorm_f32_d1024" ||
        kname == "metaflux_general_layernorm_f16_d1024" ||
        kname == "metaflux_general_layernorm_bf16_d1024" ||
        kname == "metaflux_general_norm_bwd_f32_d1024" ||
        kname == "metaflux_general_norm_bwd_f16_d1024" ||
        kname == "metaflux_general_norm_bwd_bf16_d1024";
    const std::array<std::uint32_t, 3> wg_size =
        wave32_d1024 ? std::array<std::uint32_t, 3>{32U, 1U, 1U}
                     : std::array<std::uint32_t, 3>{128U, 1U, 1U};

    const bool bypass_cache = env_dump_mlir_enabled();
    std::string cache_key;
    backend::vulkan::VulkanProgram program{};
    bool cache_hit = false;
    auto* shared_impl = shared_runtime_ ? shared_runtime_->impl() : nullptr;
    SharedBackendRuntime::Impl::InflightGuard inflight_guard{};

    if (!bypass_cache && cache_ != nullptr) {
      const compiler::SerializationResult serialized = compiler::serialize_kernel(request.program);
      if (serialized.ok()) {
        cache_key = cache_->compute_key(route_->profile(), wg_size, serialized.text);
        if (shared_impl != nullptr) {
          if (auto cached_mod = shared_impl->lookup_or_claim_module(cache_key, inflight_guard);
              cached_mod != nullptr) {
            return std::make_unique<CachedVulkanCall>(
                route_, cached_mod->module, cached_mod->elementwise_count_bound,
                cached_mod->uses_y_axis, cached_mod->accepts_f64_scalars,
                cached_mod->binding_count, cached_mod->binding_sources, cached_mod->binding_roles);
          }
        }
        cache_hit = cache_->lookup(cache_key, program);
      }
    }

    if (!cache_hit) {
      backend::vulkan::SpirvLoweredModule lowered;
      const auto status =
          backend::vulkan::lower_kernel(request.program, route_->profile(), wg_size, &lowered);
      if (status.status != backend::vulkan::LoweringStatus::success) {
        return {};
      }
      program = backend::vulkan::VulkanProgram{std::move(lowered.entry_point), lowered.requirements,
                                               std::move(lowered.reflection),
                                               std::move(lowered.spirv_binary)};
      if (!bypass_cache && cache_ != nullptr && !cache_key.empty()) {
        cache_->store(cache_key, program);
      }
    }

    const bool elementwise_count_bound =
        program.reflection.argument_count == 4U &&
        program.reflection.argument_roles[2] == backend::vulkan::kBindingRoleWrite &&
        program.reflection.argument_roles[3] == backend::vulkan::kBindingRoleScalar &&
        program.reflection.argument_sources[3] == 3U;
    bool uses_y_axis = false;
    for (const auto& op : request.program.operations) {
      if (op.opcode == compiler::Opcode::MoveSpecialU32) {
        const auto sp = static_cast<compiler::SpecialRegister>(op.attribute);
        if (sp == compiler::SpecialRegister::ThreadIdY ||
            sp == compiler::SpecialRegister::BlockIdY ||
            sp == compiler::SpecialRegister::BlockDimY ||
            sp == compiler::SpecialRegister::GridDimY) {
          uses_y_axis = true;
          break;
        }
      }
    }
    bool accepts_f64_scalars = false;
    for (const auto& param : request.program.parameters) {
      if (param.kind == compiler::ParameterKind::ScalarF64) {
        accepts_f64_scalars = true;
        break;
      }
    }
    const std::uint32_t binding_count = program.reflection.argument_count;
    const auto binding_sources = program.reflection.argument_sources;
    const auto binding_roles = program.reflection.argument_roles;

    std::string diagnostic;
    auto unique_module = route_->prepare(program, diagnostic);
    if (!unique_module) {
      return {};
    }
    std::shared_ptr<backend::vulkan::VulkanKernelModule> shared_module(std::move(unique_module));
    if (shared_impl != nullptr && !bypass_cache && !cache_key.empty()) {
      auto entry = std::make_shared<SharedBackendRuntime::Impl::CachedModuleEntry>();
      entry->module = shared_module;
      entry->elementwise_count_bound = elementwise_count_bound;
      entry->uses_y_axis = uses_y_axis;
      entry->accepts_f64_scalars = accepts_f64_scalars;
      entry->binding_count = binding_count;
      entry->binding_sources = binding_sources;
      entry->binding_roles = binding_roles;
      shared_impl->store_module(cache_key, std::move(entry));
    }
    return std::make_unique<CachedVulkanCall>(route_, std::move(shared_module),
                                              elementwise_count_bound, uses_y_axis,
                                              accepts_f64_scalars, binding_count, binding_sources,
                                              binding_roles);
  }
};

} // namespace

bool spirv_disk_cache_env_enabled() noexcept {
  const char* val = std::getenv("METAFLUX_SPIRV_DISK_CACHE");
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  return !(val[0] == '0' || val[0] == 'n' || val[0] == 'N' || val[0] == 'f' || val[0] == 'F');
}

std::filesystem::path resolve_default_spirv_cache_dir() {
  if (const char* override_dir = std::getenv("METAFLUX_SPIRV_CACHE_DIR");
      override_dir != nullptr && override_dir[0] != '\0') {
    return std::filesystem::path(override_dir);
  }
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "metaflux" / "spirv-cache";
  }
  if (const char* tmp = std::getenv("TMPDIR"); tmp != nullptr && tmp[0] != '\0') {
    return std::filesystem::path(tmp) / "metaflux-spirv-cache";
  }
  return {};
}

std::string detect_elf_binary_fingerprint(const std::filesystem::path& binary_path) {
  const int fd = ::open(binary_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return std::string("fallback:") + METAFLUX_PROJECT_VERSION;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return std::string("fallback:") + METAFLUX_PROJECT_VERSION;
  }
  std::string build_id_hex;
  const bool has_build_id =
      extract_elf_gnu_build_id(fd, static_cast<std::uint64_t>(st.st_size), build_id_hex);
  ::close(fd);

  std::ostringstream oss;
  if (has_build_id) {
    oss << "elf-gnu-build-id:" << build_id_hex << ":size=" << st.st_size;
  } else {
    oss << "stat:" << st.st_dev << ":" << st.st_ino << ":" << st.st_size << ":"
        << st.st_mtim.tv_sec << "." << st.st_mtim.tv_nsec << ":" << METAFLUX_PROJECT_VERSION;
  }
  return oss.str();
}

std::string detect_current_binary_fingerprint() {
  static const std::string cached = detect_elf_binary_fingerprint("/proc/self/exe");
  return cached;
}

SpirvArtifactDiskCache::SpirvArtifactDiskCache(SpirvDiskCacheOptions options)
    : cache_dir_(options.cache_dir.empty() ? resolve_default_spirv_cache_dir()
                                           : std::move(options.cache_dir)),
      compiler_fingerprint_(options.compiler_fingerprint.empty()
                                ? detect_current_binary_fingerprint()
                                : std::move(options.compiler_fingerprint)),
      max_memory_entries_(options.max_memory_entries),
      max_disk_entries_(options.max_disk_entries),
      max_disk_bytes_(options.max_disk_bytes),
      max_entry_bytes_(options.max_entry_bytes),
      disk_enabled_(options.enable_disk && !cache_dir_.empty()) {}

std::string SpirvArtifactDiskCache::compute_key(const mf_vulkan_capability_profile_v1& profile,
                                                std::array<std::uint32_t, 3> wg_size,
                                                std::string_view canonical_kernel_ir) const {
  std::vector<std::byte> payload;
  payload.reserve(256U + compiler_fingerprint_.size() + canonical_kernel_ir.size());
  append_bytes(payload, kCacheFormatTag);
  append_pod(payload, static_cast<std::uint32_t>(compiler_fingerprint_.size()));
  append_bytes(payload, compiler_fingerprint_);
  append_pod(payload, profile.abi_version);
  append_pod(payload, profile.api_version);
  append_pod(payload, profile.vendor_id);
  append_pod(payload, profile.device_id);
  append_pod(payload, profile.feature_flags);
  append_pod(payload, profile.subgroup_size_min);
  append_pod(payload, profile.subgroup_size_max);
  append_pod(payload, profile.max_compute_workgroup_size[0]);
  append_pod(payload, profile.max_compute_workgroup_size[1]);
  append_pod(payload, profile.max_compute_workgroup_size[2]);
  append_pod(payload, profile.max_compute_workgroup_invocations);
  append_pod(payload, profile.max_storage_buffer_range);
  append_pod(payload, profile.max_uniform_buffer_range);
  const std::size_t env_len = ::strnlen(profile.target_environment, sizeof(profile.target_environment));
  append_pod(payload, static_cast<std::uint32_t>(env_len));
  append_bytes(payload, std::string_view(profile.target_environment, env_len));
  append_pod(payload, profile.target_digest);
  append_pod(payload, wg_size[0]);
  append_pod(payload, wg_size[1]);
  append_pod(payload, wg_size[2]);
  append_pod(payload, static_cast<std::uint64_t>(canonical_kernel_ir.size()));
  append_bytes(payload, canonical_kernel_ir);
  return compiler::sha256_hex(std::span<const std::byte>(payload.data(), payload.size()));
}

std::filesystem::path SpirvArtifactDiskCache::entry_path_for(const std::string& key_hex) const {
  return cache_dir_ / (key_hex + ".mfspvc");
}

bool SpirvArtifactDiskCache::lookup(const std::string& key_hex,
                                    backend::vulkan::VulkanProgram& out_program) {
  if (!valid_key_hex(key_hex)) {
    misses_.fetch_add(1U, std::memory_order_relaxed);
    return false;
  }

  if (max_memory_entries_ > 0U) {
    std::shared_lock lock(mem_mutex_);
    const auto it = mem_entries_.find(key_hex);
    if (it != mem_entries_.end() && it->second != nullptr) {
      out_program = *it->second;
      memory_hits_.fetch_add(1U, std::memory_order_relaxed);
      return true;
    }
  }

  if (disk_enabled_ && read_from_disk(key_hex, out_program)) {
    disk_hits_.fetch_add(1U, std::memory_order_relaxed);
    if (max_memory_entries_ > 0U) {
      auto copy = std::make_shared<const backend::vulkan::VulkanProgram>(out_program);
      std::unique_lock lock(mem_mutex_);
      if (mem_entries_.size() >= max_memory_entries_ && !mem_entries_.contains(key_hex)) {
        mem_entries_.erase(mem_entries_.begin());
      }
      mem_entries_.insert_or_assign(key_hex, std::move(copy));
    }
    return true;
  }

  misses_.fetch_add(1U, std::memory_order_relaxed);
  return false;
}

void SpirvArtifactDiskCache::store(const std::string& key_hex,
                                   const backend::vulkan::VulkanProgram& program) {
  if (!valid_key_hex(key_hex) || program.spirv_binary.size() < 5U ||
      program.spirv_binary[0] != kSpirvMagicWord || program.entry_point.empty() ||
      program.entry_point.size() > kMaxEntryPointLength ||
      program.reflection.entry_point.size() > kMaxEntryPointLength ||
      program.reflection.argument_count > backend::vulkan::kMaxBindingArguments) {
    return;
  }

  if (max_memory_entries_ > 0U) {
    auto copy = std::make_shared<const backend::vulkan::VulkanProgram>(program);
    std::unique_lock lock(mem_mutex_);
    if (mem_entries_.size() >= max_memory_entries_ && !mem_entries_.contains(key_hex)) {
      mem_entries_.erase(mem_entries_.begin());
    }
    mem_entries_.insert_or_assign(key_hex, std::move(copy));
  }

  if (disk_enabled_) {
    write_to_disk(key_hex, program);
  }
}

void SpirvArtifactDiskCache::clear_memory_cache() {
  std::unique_lock lock(mem_mutex_);
  mem_entries_.clear();
}

SpirvDiskCacheStats SpirvArtifactDiskCache::stats() const noexcept {
  return SpirvDiskCacheStats{
      .memory_hits = memory_hits_.load(std::memory_order_relaxed),
      .disk_hits = disk_hits_.load(std::memory_order_relaxed),
      .misses = misses_.load(std::memory_order_relaxed),
      .disk_writes = disk_writes_.load(std::memory_order_relaxed),
      .corrupt_rejections = corrupt_rejections_.load(std::memory_order_relaxed),
      .evictions = evictions_.load(std::memory_order_relaxed),
  };
}

bool SpirvArtifactDiskCache::read_from_disk(const std::string& key_hex,
                                            backend::vulkan::VulkanProgram& out_program) {
  const std::filesystem::path path = entry_path_for(key_hex);
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    return false;
  }

  const auto file_size = static_cast<std::uint64_t>(st.st_size);
  constexpr std::uint64_t kMinBytes = sizeof(DiskRecordHeader) + sizeof(std::uint32_t);
  if (file_size < kMinBytes || file_size > max_entry_bytes_) {
    ::close(fd);
    corrupt_rejections_.fetch_add(1U, std::memory_order_relaxed);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return false;
  }

  std::vector<std::uint8_t> raw(static_cast<std::size_t>(file_size));
  const bool read_ok = pread_exact(fd, raw.data(), raw.size(), 0U);
  ::close(fd);
  if (!read_ok) {
    return false;
  }

  std::uint32_t stored_crc = 0U;
  std::memcpy(&stored_crc, raw.data() + raw.size() - sizeof(std::uint32_t), sizeof(stored_crc));
  const std::uint32_t actual_crc = compute_crc32(raw.data(), raw.size() - sizeof(std::uint32_t));
  if (stored_crc != actual_crc) {
    corrupt_rejections_.fetch_add(1U, std::memory_order_relaxed);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return false;
  }

  DiskRecordHeader hdr{};
  std::memcpy(&hdr, raw.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 ||
      hdr.version != kDiskFormatVersion || hdr.header_bytes != sizeof(DiskRecordHeader) ||
      std::memcmp(hdr.key_hex, key_hex.data(), kKeyHexLength) != 0 || hdr.entry_point_len == 0U ||
      hdr.entry_point_len > kMaxEntryPointLength ||
      hdr.refl_entry_point_len > kMaxEntryPointLength || hdr.spirv_word_count < 5U ||
      hdr.refl_argument_count > backend::vulkan::kMaxBindingArguments ||
      hdr.refl_push_constant_bytes > 128U || (hdr.refl_push_constant_bytes & 3U) != 0U ||
      hdr.refl_ssbo_binding_count > backend::vulkan::kMaxBindingArguments) {
    corrupt_rejections_.fetch_add(1U, std::memory_order_relaxed);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return false;
  }

  const std::uint64_t spv_bytes =
      static_cast<std::uint64_t>(hdr.spirv_word_count) * sizeof(std::uint32_t);
  const std::uint64_t expected_payload =
      static_cast<std::uint64_t>(hdr.entry_point_len) +
      static_cast<std::uint64_t>(hdr.refl_entry_point_len) + spv_bytes;
  if (hdr.payload_bytes != expected_payload ||
      sizeof(DiskRecordHeader) + expected_payload + sizeof(std::uint32_t) != file_size) {
    corrupt_rejections_.fetch_add(1U, std::memory_order_relaxed);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return false;
  }

  const std::uint8_t* cursor = raw.data() + sizeof(DiskRecordHeader);
  backend::vulkan::VulkanProgram loaded{};
  loaded.entry_point.assign(reinterpret_cast<const char*>(cursor), hdr.entry_point_len);
  cursor += hdr.entry_point_len;
  loaded.reflection.entry_point.assign(reinterpret_cast<const char*>(cursor),
                                       hdr.refl_entry_point_len);
  cursor += hdr.refl_entry_point_len;
  loaded.spirv_binary.resize(hdr.spirv_word_count);
  std::memcpy(loaded.spirv_binary.data(), cursor, static_cast<std::size_t>(spv_bytes));
  if (loaded.spirv_binary[0] != kSpirvMagicWord) {
    corrupt_rejections_.fetch_add(1U, std::memory_order_relaxed);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return false;
  }

  std::memcpy(loaded.requirements.target_digest.data(), hdr.req_target_digest, 32U);
  loaded.requirements.required_features = hdr.req_required_features;
  loaded.requirements.workgroup_size = {hdr.req_workgroup_size[0], hdr.req_workgroup_size[1],
                                        hdr.req_workgroup_size[2]};
  loaded.requirements.subgroup_width = hdr.req_subgroup_width;
  loaded.requirements.address_space_flags = hdr.req_address_space_flags;
  loaded.requirements.requires_buffer_device_address = (hdr.req_requires_bda != 0U);

  loaded.reflection.execution_model = hdr.refl_execution_model;
  loaded.reflection.workgroup_size = {hdr.refl_workgroup_size[0], hdr.refl_workgroup_size[1],
                                      hdr.refl_workgroup_size[2]};
  loaded.reflection.required_features = hdr.refl_required_features;
  loaded.reflection.address_space_flags = hdr.refl_address_space_flags;
  loaded.reflection.builtin_flags = hdr.refl_builtin_flags;
  loaded.reflection.argument_count = hdr.refl_argument_count;
  loaded.reflection.argument_block_size = hdr.refl_argument_block_size;
  std::memcpy(loaded.reflection.argument_target_digest.data(), hdr.refl_argument_target_digest,
              32U);
  loaded.reflection.has_workgroup_storage = (hdr.refl_has_workgroup_storage != 0U);
  std::memcpy(loaded.reflection.argument_roles.data(), hdr.refl_argument_roles,
              backend::vulkan::kMaxBindingArguments);
  std::memcpy(loaded.reflection.argument_sources.data(), hdr.refl_argument_sources,
              backend::vulkan::kMaxBindingArguments);
  loaded.reflection.push_constant_bytes = hdr.refl_push_constant_bytes;
  loaded.reflection.ssbo_binding_count = hdr.refl_ssbo_binding_count;
  loaded.reflection.push_constant_mask = hdr.refl_push_constant_mask;
  std::memcpy(loaded.reflection.push_constant_offsets.data(), hdr.refl_push_constant_offsets,
              backend::vulkan::kMaxBindingArguments);
  std::memcpy(loaded.reflection.push_constant_sizes.data(), hdr.refl_push_constant_sizes,
              backend::vulkan::kMaxBindingArguments);

  out_program = std::move(loaded);
  return true;
}

void SpirvArtifactDiskCache::write_to_disk(const std::string& key_hex,
                                           const backend::vulkan::VulkanProgram& program) {
  try {
    const std::uint64_t spv_bytes =
        static_cast<std::uint64_t>(program.spirv_binary.size()) * sizeof(std::uint32_t);
    const std::uint64_t payload_bytes =
        static_cast<std::uint64_t>(program.entry_point.size()) +
        static_cast<std::uint64_t>(program.reflection.entry_point.size()) + spv_bytes;
    const std::uint64_t total_bytes =
        sizeof(DiskRecordHeader) + payload_bytes + sizeof(std::uint32_t);
    if (total_bytes > max_entry_bytes_) {
      return;
    }

    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
    if (ec) {
      return;
    }

    DiskRecordHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
    hdr.version = kDiskFormatVersion;
    hdr.header_bytes = sizeof(DiskRecordHeader);
    hdr.payload_bytes = payload_bytes;
    hdr.entry_point_len = static_cast<std::uint32_t>(program.entry_point.size());
    hdr.refl_entry_point_len = static_cast<std::uint32_t>(program.reflection.entry_point.size());
    hdr.spirv_word_count = static_cast<std::uint32_t>(program.spirv_binary.size());
    hdr.reserved0 = 0U;

    std::memcpy(hdr.req_target_digest, program.requirements.target_digest.data(), 32U);
    hdr.req_required_features = program.requirements.required_features;
    hdr.req_workgroup_size[0] = program.requirements.workgroup_size[0];
    hdr.req_workgroup_size[1] = program.requirements.workgroup_size[1];
    hdr.req_workgroup_size[2] = program.requirements.workgroup_size[2];
    hdr.req_subgroup_width = program.requirements.subgroup_width;
    hdr.req_address_space_flags = program.requirements.address_space_flags;
    hdr.req_requires_bda = program.requirements.requires_buffer_device_address ? 1U : 0U;

    hdr.refl_execution_model = program.reflection.execution_model;
    hdr.refl_workgroup_size[0] = program.reflection.workgroup_size[0];
    hdr.refl_workgroup_size[1] = program.reflection.workgroup_size[1];
    hdr.refl_workgroup_size[2] = program.reflection.workgroup_size[2];
    hdr.refl_required_features = program.reflection.required_features;
    hdr.refl_address_space_flags = program.reflection.address_space_flags;
    hdr.refl_builtin_flags = program.reflection.builtin_flags;
    hdr.refl_argument_count = program.reflection.argument_count;
    hdr.refl_argument_block_size = program.reflection.argument_block_size;
    std::memcpy(hdr.refl_argument_target_digest, program.reflection.argument_target_digest.data(),
                32U);
    hdr.refl_has_workgroup_storage = program.reflection.has_workgroup_storage ? 1U : 0U;
    std::memcpy(hdr.refl_argument_roles, program.reflection.argument_roles.data(),
                backend::vulkan::kMaxBindingArguments);
    std::memcpy(hdr.refl_argument_sources, program.reflection.argument_sources.data(),
                backend::vulkan::kMaxBindingArguments);
    hdr.refl_push_constant_bytes = program.reflection.push_constant_bytes;
    hdr.refl_ssbo_binding_count = program.reflection.ssbo_binding_count;
    hdr.refl_push_constant_mask = program.reflection.push_constant_mask;
    std::memcpy(hdr.refl_push_constant_offsets, program.reflection.push_constant_offsets.data(),
                backend::vulkan::kMaxBindingArguments);
    std::memcpy(hdr.refl_push_constant_sizes, program.reflection.push_constant_sizes.data(),
                backend::vulkan::kMaxBindingArguments);
    std::memcpy(hdr.key_hex, key_hex.data(), kKeyHexLength);

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(total_bytes));
    std::uint8_t* cursor = raw.data();
    std::memcpy(cursor, &hdr, sizeof(hdr));
    cursor += sizeof(hdr);
    std::memcpy(cursor, program.entry_point.data(), program.entry_point.size());
    cursor += program.entry_point.size();
    if (!program.reflection.entry_point.empty()) {
      std::memcpy(cursor, program.reflection.entry_point.data(),
                  program.reflection.entry_point.size());
      cursor += program.reflection.entry_point.size();
    }
    std::memcpy(cursor, program.spirv_binary.data(), static_cast<std::size_t>(spv_bytes));
    cursor += spv_bytes;
    const std::uint32_t crc = compute_crc32(raw.data(), raw.size() - sizeof(std::uint32_t));
    std::memcpy(cursor, &crc, sizeof(crc));

    const std::uint64_t seq = g_tmp_sequence.fetch_add(1U, std::memory_order_relaxed);
    const std::filesystem::path tmp_path =
        cache_dir_ / (".tmp." + key_hex.substr(0U, 12U) + "." + std::to_string(::getpid()) + "." +
                      std::to_string(seq));
    const int fd =
        ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0) {
      return;
    }
    const bool ok = write_all(fd, raw.data(), raw.size());
    const int close_rc = ::close(fd);
    if (!ok || close_rc != 0) {
      std::filesystem::remove(tmp_path, ec);
      return;
    }

    const std::filesystem::path final_path = entry_path_for(key_hex);
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
      std::filesystem::remove(tmp_path, ec);
      return;
    }
    disk_writes_.fetch_add(1U, std::memory_order_relaxed);
    const std::uint64_t w = writes_since_prune_.fetch_add(1U, std::memory_order_relaxed) + 1U;
    if (max_disk_entries_ < kPruneIntervalWrites || (w % kPruneIntervalWrites) == 0U) {
      maybe_prune_disk_cache();
    }
  } catch (...) {
    // Best-effort persistent cache; never fail kernel preparation.
  }
}

void SpirvArtifactDiskCache::maybe_prune_disk_cache() {
  std::unique_lock lock(prune_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    return;
  }
  try {
    struct EntryMeta {
      std::filesystem::path path;
      std::uint64_t size;
      std::filesystem::file_time_type mtime;
    };
    std::vector<EntryMeta> entries;
    std::uint64_t total_bytes = 0U;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(cache_dir_, ec)) {
      if (ec) {
        break;
      }
      if (!de.is_regular_file(ec) || ec) {
        ec.clear();
        continue;
      }
      const auto p = de.path();
      if (p.extension() != ".mfspvc") {
        continue;
      }
      const std::uint64_t sz = de.file_size(ec);
      if (ec) {
        ec.clear();
        continue;
      }
      const auto mt = de.last_write_time(ec);
      if (ec) {
        ec.clear();
        continue;
      }
      total_bytes += sz;
      entries.push_back(EntryMeta{p, sz, mt});
    }
    if (entries.size() <= max_disk_entries_ && total_bytes <= max_disk_bytes_) {
      return;
    }
    std::sort(entries.begin(), entries.end(),
              [](const EntryMeta& a, const EntryMeta& b) { return a.mtime < b.mtime; });
    std::size_t remaining = entries.size();
    for (const auto& e : entries) {
      if (remaining <= max_disk_entries_ && total_bytes <= max_disk_bytes_) {
        break;
      }
      std::filesystem::remove(e.path, ec);
      if (!ec) {
        --remaining;
        total_bytes = (total_bytes >= e.size) ? (total_bytes - e.size) : 0U;
        evictions_.fetch_add(1U, std::memory_order_relaxed);
      }
      ec.clear();
    }
  } catch (...) {
    // Best-effort pruning only.
  }
}

SpirvArtifactDiskCache& shared_vulkan_spirv_cache() {
  static SpirvArtifactDiskCache instance([]() {
    SpirvDiskCacheOptions opt;
    opt.enable_disk = spirv_disk_cache_env_enabled();
    return opt;
  }());
  return instance;
}

std::shared_ptr<Provider>
make_cached_vulkan_provider(SpirvArtifactDiskCache* cache,
                            std::shared_ptr<SharedBackendRuntime> shared_runtime) {
  return std::make_shared<CachedVulkanProvider>(cache, std::move(shared_runtime));
}
#else
struct SharedBackendRuntime::Impl final {};
SharedBackendRuntime::SharedBackendRuntime() = default;
SharedBackendRuntime::~SharedBackendRuntime() = default;
void SharedBackendRuntime::reset() noexcept {}
SharedBackendRuntime::Stats SharedBackendRuntime::stats() const noexcept { return {}; }
bool shared_backend_runtime_env_enabled() noexcept { return false; }

struct FastDispatchPlan::PreparedState final {};
FastDispatchPlan::FastDispatchPlan() = default;
FastDispatchPlan::~FastDispatchPlan() = default;
void FastDispatchPlan::reset() noexcept {
  direct_ready_ = false;
  prepared_valid_ = false;
  prepared_attempted_ = false;
  dispatch_threads_ = 0U;
  view_count_ = 0U;
  scalar_storage_.fill(0U);
}
bool FastDispatchPlan::try_capture(const AsyncLaunchCaptureInfo&,
                                   std::span<const backend::Argument>) noexcept {
  return false;
}
bool FastDispatchPlan::submit_prepared_async(std::uint64_t&, bool) const noexcept { return false; }
bool FastDispatchPlan::prepare_and_submit_async(std::uint32_t, std::uint32_t, std::uint64_t&,
                                                std::string&) {
  return false;
}
bool fast_ticket_timeline_u32(std::uint64_t, std::uint32_t&) noexcept { return false; }
void poll_and_preopen_route_slot(void*) noexcept {}
ScopedActiveRouteBatch::ScopedActiveRouteBatch(bool) noexcept {}
void ScopedActiveRouteBatch::release() noexcept {}
ScopedActiveRouteBatch::~ScopedActiveRouteBatch() noexcept = default;
SpirvCacheSummary shared_spirv_cache_summary() noexcept { return {}; }
#endif

ProviderRegistry make_default_registry(std::shared_ptr<SharedBackendRuntime> shared_runtime) {
#if METAFLUX_RUNTIME_VULKAN
  const char* plugin_list = std::getenv("METAFLUX_BACKEND_PLUGINS");
  if (plugin_list != nullptr && plugin_list[0] != '\0') {
    return make_default_registry();
  }
  ProviderRegistry registry;
  std::string diagnostic;
  auto add = [&](std::shared_ptr<Provider> provider) {
    if (!registry.add(std::move(provider), diagnostic)) {
      throw std::logic_error(diagnostic);
    }
  };
  if (auto amd = make_amd_provider()) {
    add(std::move(amd));
  }
  add(make_cached_vulkan_provider(nullptr, std::move(shared_runtime)));
  add(make_cpu_provider());
  return registry;
#else
  static_cast<void>(shared_runtime);
  return make_default_registry();
#endif
}

} // namespace metaflux::runtime

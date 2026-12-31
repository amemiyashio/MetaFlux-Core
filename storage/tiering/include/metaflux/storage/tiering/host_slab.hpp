#ifndef METAFLUX_STORAGE_TIERING_HOST_SLAB_HPP
#define METAFLUX_STORAGE_TIERING_HOST_SLAB_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <sys/mman.h>
#include <utility>

namespace metaflux::storage::tiering {

enum class MemoryTier : std::uint8_t {
  kNone = 0U,
  kL1Gpu = 1U,
  kL2ZeroCopy = 2U,
  kL3Nvme = 3U,
};

// Page-aligned (4 KiB or 2 MiB THP-aligned) anonymous host memory slab for
// O_DIRECT NVMe DMA and zero-copy GPU host-pointer registration.
class AnonymousHostSlab final {
 public:
  AnonymousHostSlab() = default;
  ~AnonymousHostSlab() { reset(); }
  AnonymousHostSlab(const AnonymousHostSlab&) = delete;
  AnonymousHostSlab& operator=(const AnonymousHostSlab&) = delete;

  AnonymousHostSlab(AnonymousHostSlab&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        mapped_size_(std::exchange(other.mapped_size_, 0U)),
        huge_aligned_(std::exchange(other.huge_aligned_, false)) {}

  AnonymousHostSlab& operator=(AnonymousHostSlab&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      mapped_size_ = std::exchange(other.mapped_size_, 0U);
      huge_aligned_ = std::exchange(other.huge_aligned_, false);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::uint64_t byte_count, bool huge_align = false) noexcept {
    reset();
    if (byte_count == 0U || byte_count > std::numeric_limits<std::uint64_t>::max() - 4095U) {
      return false;
    }
    const std::uint64_t aligned = (byte_count + UINT64_C(4095)) & ~UINT64_C(4095);
    if (aligned == 0U || aligned > std::numeric_limits<std::size_t>::max()) {
      return false;
    }
#ifdef MADV_HUGEPAGE
    if (huge_align && aligned >= UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024)) {
      constexpr std::size_t kHugeAlign = std::size_t{2U} * 1024U * 1024U;
      if (aligned <= std::numeric_limits<std::size_t>::max() - kHugeAlign) {
        const std::size_t alloc_sz = static_cast<std::size_t>(aligned) + kHugeAlign;
        void* raw = mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
          const auto raw_addr = reinterpret_cast<std::uintptr_t>(raw);
          const auto aligned_addr = (raw_addr + (kHugeAlign - 1U)) & ~(kHugeAlign - 1U);
          const std::size_t lead = static_cast<std::size_t>(aligned_addr - raw_addr);
          const std::size_t trail = kHugeAlign - lead;
          if (lead > 0U) {
            (void)munmap(raw, lead);
          }
          if (trail > 0U) {
            (void)munmap(reinterpret_cast<void*>(aligned_addr + static_cast<std::size_t>(aligned)),
                         trail);
          }
          void* p = reinterpret_cast<void*>(aligned_addr);
          (void)madvise(p, static_cast<std::size_t>(aligned), MADV_HUGEPAGE);
          ptr_ = p;
          mapped_size_ = static_cast<std::size_t>(aligned);
          huge_aligned_ = true;
          return true;
        }
      }
    }
#else
    (void)huge_align;
#endif
    void* p = mmap(nullptr, static_cast<std::size_t>(aligned), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      return false;
    }
    ptr_ = p;
    mapped_size_ = static_cast<std::size_t>(aligned);
    huge_aligned_ = false;
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr && mapped_size_ != 0U) {
      (void)munmap(ptr_, mapped_size_);
    }
    ptr_ = nullptr;
    mapped_size_ = 0U;
    huge_aligned_ = false;
  }

  [[nodiscard]] void* data() const noexcept { return ptr_; }
  [[nodiscard]] std::uint64_t mapped_size() const noexcept {
    return static_cast<std::uint64_t>(mapped_size_);
  }
  [[nodiscard]] bool valid() const noexcept { return ptr_ != nullptr; }
  [[nodiscard]] bool is_huge_aligned() const noexcept { return huge_aligned_; }

 private:
  void* ptr_ = nullptr;
  std::size_t mapped_size_ = 0U;
  bool huge_aligned_ = false;
};

}  // namespace metaflux::storage::tiering

#endif  // METAFLUX_STORAGE_TIERING_HOST_SLAB_HPP

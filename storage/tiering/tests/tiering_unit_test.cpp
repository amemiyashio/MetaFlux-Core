#include "metaflux/storage/tiering/codec/nvme_codec.hpp"
#include "metaflux/storage/tiering/host_slab.hpp"
#include "metaflux/storage/tiering/nvme_spiller.hpp"
#include "metaflux/storage/tiering/slab_pool.hpp"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace metaflux::storage::tiering {
const char* active_codec_isa() noexcept;
}

namespace {

struct FakeDeviceHandle final {
  void* host_ptr = nullptr;
  std::uint64_t size = 0U;
  int* reset_counter = nullptr;

  FakeDeviceHandle() = default;
  FakeDeviceHandle(void* p, std::uint64_t sz, int* counter)
      : host_ptr(p), size(sz), reset_counter(counter) {}
  ~FakeDeviceHandle() { reset(); }
  FakeDeviceHandle(const FakeDeviceHandle&) = delete;
  FakeDeviceHandle& operator=(const FakeDeviceHandle&) = delete;
  FakeDeviceHandle(FakeDeviceHandle&& other) noexcept
      : host_ptr(std::exchange(other.host_ptr, nullptr)),
        size(std::exchange(other.size, 0U)),
        reset_counter(std::exchange(other.reset_counter, nullptr)) {}
  FakeDeviceHandle& operator=(FakeDeviceHandle&& other) noexcept {
    if (this != &other) {
      reset();
      host_ptr = std::exchange(other.host_ptr, nullptr);
      size = std::exchange(other.size, 0U);
      reset_counter = std::exchange(other.reset_counter, nullptr);
    }
    return *this;
  }

  [[nodiscard]] bool valid() const noexcept { return host_ptr != nullptr; }
  void reset() noexcept {
    if (host_ptr != nullptr) {
      // Touch the first byte of the backing slab to prove host_ptr is STILL mapped
      // strictly before AnonymousHostSlab::reset() calls munmap().
      const volatile std::uint8_t probe = *static_cast<const std::uint8_t*>(host_ptr);
      (void)probe;
      if (reset_counter != nullptr) {
        ++(*reset_counter);
      }
      host_ptr = nullptr;
      size = 0U;
    }
  }
};

struct FakeSupervisor final {
  static constexpr std::uint64_t kTensorChunkBytes = UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024);

  std::mutex mu;
  std::unordered_map<std::uint64_t, std::vector<std::uint8_t>> store;
  bool compress_on = true;

  [[nodiscard]] bool compress_enabled() const noexcept { return compress_on; }

  const void* try_compress_chunk(const void*, std::uint64_t,
                                 std::uint32_t& out_stored_bytes) noexcept {
    out_stored_bytes = 0U;
    return nullptr;
  }

  bool compress_chunk_into(const void* data, std::uint64_t byte_count, void* dst,
                           std::size_t dst_cap, std::uint32_t& out_stored_bytes) noexcept {
    const auto cr = metaflux::storage::tiering::codec::compress(
        data, byte_count, static_cast<std::uint8_t*>(dst), dst_cap, /*prefer_fast=*/true);
    if (!cr.compressed || cr.stored_bytes == 0U || cr.stored_bytes > UINT32_MAX) {
      out_stored_bytes = 0U;
      return false;
    }
    out_stored_bytes = static_cast<std::uint32_t>(cr.stored_bytes);
    return true;
  }

  bool put_tensor_ordered(std::uint64_t, std::uint64_t, std::uint64_t object_id, std::uint32_t,
                          const void* data, std::uint64_t byte_count, void (*on_reserved)(void*),
                          void* on_reserved_ctx, const void* precomp_data,
                          std::uint32_t precomp_bytes, std::uint32_t* out_stored_bytes,
                          bool) noexcept {
    if (on_reserved != nullptr) {
      on_reserved(on_reserved_ctx);
    }
    std::lock_guard<std::mutex> lock(mu);
    const std::uint8_t* src =
        (precomp_data != nullptr && precomp_bytes > 0U)
            ? static_cast<const std::uint8_t*>(precomp_data)
            : static_cast<const std::uint8_t*>(data);
    const std::size_t sz =
        (precomp_data != nullptr && precomp_bytes > 0U) ? precomp_bytes : byte_count;
    store[object_id].assign(src, src + sz);
    if (out_stored_bytes != nullptr) {
      *out_stored_bytes = static_cast<std::uint32_t>(sz);
    }
    return true;
  }

  void erase_tensor(std::uint64_t, std::uint64_t, std::uint64_t object_id, std::uint32_t,
                    std::uint64_t) noexcept {
    std::lock_guard<std::mutex> lock(mu);
    store.erase(object_id);
  }
};

void test_slab_pool_ordering_and_recycle() {
  using Pool = metaflux::storage::tiering::L2SlabPool<FakeDeviceHandle>;
  int resets = 0;
  Pool pool;
  pool.configure(UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024), 4U,
                 UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024), 2U);
  {
    Pool::Entry entry;
    assert(entry.slab.allocate(65536U));
    std::memset(entry.slab.data(), 0x5A, 65536U);
    entry.device_buffer = FakeDeviceHandle(entry.slab.data(), entry.slab.mapped_size(), &resets);
    assert(pool.recycle(std::move(entry)));
    assert(pool.cached_entries() == 1U);
    assert(pool.registered_bytes() == 65536U);
  }
  Pool::Entry reused;
  assert(pool.acquire(65536U, reused, /*prefer_registered=*/true));
  assert(reused.slab.valid() && reused.device_buffer.valid());
  assert(static_cast<const std::uint8_t*>(reused.slab.data())[0] == 0x5AU);
  // Reset destroys device_buffer strictly BEFORE munmap() of slab (verified by probe read).
  reused.reset();
  assert(resets == 1);
  pool.clear();
}

void test_codec_roundtrip() {
  namespace codec = metaflux::storage::tiering::codec;
  const std::size_t n_floats = 65536U;
  std::vector<float> src(n_floats);
  for (std::size_t i = 0; i < n_floats; ++i) {
    src[i] = static_cast<float>((i % 257U) - 128) * 0.015625f;
  }
  const std::size_t raw_bytes = n_floats * sizeof(float);
  codec::CompSlab comp_slab;
  assert(comp_slab.ensure(raw_bytes + 8192U));
  const auto cr = codec::compress(src.data(), raw_bytes, comp_slab.data(), comp_slab.capacity(),
                                  /*prefer_fast=*/true);
  assert(cr.compressed);
  assert(cr.stored_bytes < raw_bytes);

  std::vector<float> dst(n_floats, 0.0f);
  assert(codec::decompress(comp_slab.data(), cr.stored_bytes, dst.data(), raw_bytes));
  assert(std::memcmp(src.data(), dst.data(), raw_bytes) == 0);
}

void test_spiller_async_lifecycle() {
  using Spiller = metaflux::storage::tiering::NvmeSpiller<FakeDeviceHandle, FakeSupervisor>;
  FakeSupervisor sup;
  Spiller spiller;
  spiller.start(&sup, 1U, 1U, 16U);
  assert(spiller.enabled());

  int resets = 0;
  Spiller::Entry entry;
  assert(entry.slab.allocate(131072U));
  float* floats = static_cast<float*>(entry.slab.data());
  for (std::size_t i = 0; i < 131072U / sizeof(float); ++i) {
    floats[i] = static_cast<float>(i % 64U) * 0.25f;
  }
  entry.device_buffer = FakeDeviceHandle(entry.slab.data(), entry.slab.mapped_size(), &resets);
  assert(spiller.enqueue(42U, 1U, 131072U, entry, /*keep_device_buffer=*/false,
                         /*detach_after_compress=*/true));
  Spiller::Entry detached;
  assert(spiller.wait_one_detached_entry(detached));
  assert(detached.slab.valid() && detached.device_buffer.valid());
  detached.reset();
  assert(resets == 1);

  Spiller::Completed done;
  assert(spiller.wait_one_completed(done));
  assert(done.object_id == 42U && done.succeeded && done.stored_bytes > 0U);
  spiller.shutdown();
}

}  // namespace

int main() {
  const char* isa = metaflux::storage::tiering::active_codec_isa();
  assert(isa != nullptr && isa[0] != '\0');
  test_slab_pool_ordering_and_recycle();
  test_codec_roundtrip();
  test_spiller_async_lifecycle();
  std::printf("[PASS] metaflux.storage.tiering.unit (isa=%s)\n", isa);
  return 0;
}

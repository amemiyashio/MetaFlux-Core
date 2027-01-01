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

void test_spiller_precompressed_and_working_set_prio() {
  using Spiller = metaflux::storage::tiering::NvmeSpiller<FakeDeviceHandle, FakeSupervisor>;
  setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1024", 1);
  FakeSupervisor sup;
  std::atomic<std::uint64_t> last_read_ns{0U};
  std::atomic<std::size_t> pf_in_flight{1U};
  std::atomic<std::size_t> demand_wait{0U};
  Spiller spiller;
  spiller.start(&sup, 1U, 1U, 16U, &last_read_ns, &pf_in_flight, &demand_wait,
                /*allow_read_deferral=*/true);
  assert(spiller.enabled());
  spiller.set_l3_working_set_bytes(UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024));

  const std::size_t kRawBytes = 131072U;
  std::vector<float> src_p2(kRawBytes / sizeof(float));
  std::vector<float> src_p0(kRawBytes / sizeof(float));
  for (std::size_t i = 0; i < src_p2.size(); ++i) {
    src_p2[i] = static_cast<float>((i % 97U) - 48) * 0.125f;
    src_p0[i] = static_cast<float>((i % 61U) - 30) * 0.25f;
  }

  metaflux::storage::tiering::AnonymousHostSlab comp_p2;
  assert(comp_p2.allocate(kRawBytes, /*huge_align=*/false));
  std::uint32_t comp_p2_bytes = 0U;
  assert(sup.compress_chunk_into(src_p2.data(), kRawBytes, comp_p2.data(), comp_p2.mapped_size(),
                                 comp_p2_bytes));
  assert(comp_p2_bytes > 0U && comp_p2_bytes < kRawBytes);

  // 1. Enqueue precompressed P3 (GPU transient dW) while prefetch reader is active: stays
  //    deferred in kQueued and accounts compressed bytes.
  assert(spiller.enqueue_precompressed(100U, 1U, kRawBytes, comp_p2, comp_p2_bytes,
                                       /*precomp_ready=*/true, /*spill_prio=*/3U));
  assert(!comp_p2.valid());
  assert(spiller.precomp_reuse_count() == 1U);
  assert(spiller.active_bytes() == comp_p2_bytes);

  // 2. handle_prefetched_reclaim() cancels kQueued P2 and returns intact precompressed slab.
  bool still_in_flight = false;
  bool wrote_ok = false;
  std::uint32_t stored_bytes = 0U;
  std::uint32_t got_comp_bytes = 0U;
  bool got_detached = false;
  bool got_precomp = false;
  metaflux::storage::tiering::AnonymousHostSlab reclaimed_comp;
  assert(spiller.handle_prefetched_reclaim(100U, 1U, /*for_write=*/false, still_in_flight, wrote_ok,
                                           stored_bytes, reclaimed_comp, &got_comp_bytes,
                                           &got_detached, &got_precomp));
  assert(!still_in_flight && !wrote_ok && reclaimed_comp.valid());
  assert(got_detached && got_precomp && got_comp_bytes == comp_p2_bytes);
  assert(spiller.active_slot_count() == 0U && spiller.active_bytes() == 0U);

  // 3. Re-enqueue P3 (precompressed transient dW) + P0 (working set > 1.5x spill cap -> defer_p0 == 0):
  //    P0 must drain immediately to disk while P3 remains protected in RAM!
  assert(spiller.enqueue_precompressed(100U, 1U, kRawBytes, reclaimed_comp, got_comp_bytes,
                                       got_precomp, /*spill_prio=*/3U));
  metaflux::storage::tiering::AnonymousHostSlab comp_p0;
  assert(comp_p0.allocate(kRawBytes, /*huge_align=*/false));
  std::uint32_t comp_p0_bytes = 0U;
  assert(sup.compress_chunk_into(src_p0.data(), kRawBytes, comp_p0.data(), comp_p0.mapped_size(),
                                 comp_p0_bytes));
  assert(spiller.enqueue_precompressed(200U, 1U, kRawBytes, comp_p0, comp_p0_bytes,
                                       /*precomp_ready=*/true, /*spill_prio=*/0U));

  // Poll without entering wait_one_completed() (which intentionally asserts spill_waiter
  // to flush all priorities when the queue is full): P0 must drain asynchronously while
  // P2 remains deferred in RAM!
  for (int iter = 0; iter < 200 && spiller.completed_slot_count() == 0U; ++iter) {
    usleep(5000);
  }
  assert(spiller.completed_slot_count() == 1U);
  std::array<Spiller::Completed, 4U> done_arr{};
  std::size_t done_n = 0U;
  spiller.reap_completed(done_arr, done_n);
  assert(done_n == 1U);
  assert(done_arr[0].object_id == 200U && done_arr[0].succeeded &&
         done_arr[0].stored_bytes == comp_p0_bytes);
  // Give worker a brief window to confirm P3 stays deferred rather than immediately draining.
  usleep(20000);
  assert(spiller.prio_spill_count(0U) == 1U);
  assert(spiller.prio_spill_count(3U) == 0U);
  assert(spiller.active_slot_count() == 1U);
  assert(spiller.completed_slot_count() == 0U);

  // Verify P0 payload bit-exactness in backing store and reclaim P2 cleanly from RAM.
  {
    std::lock_guard<std::mutex> lock(sup.mu);
    assert(sup.store.count(200U) == 1U);
    assert(sup.store.count(100U) == 0U);
    std::vector<float> dec_p0(kRawBytes / sizeof(float), 0.0f);
    assert(metaflux::storage::tiering::codec::decompress(sup.store[200U].data(),
                                                         sup.store[200U].size(), dec_p0.data(),
                                                         kRawBytes));
    assert(std::memcmp(src_p0.data(), dec_p0.data(), kRawBytes) == 0);
  }
  Spiller::Entry unused_entry;
  metaflux::storage::tiering::ReclaimedCompData rdata;
  bool r_wrote = false;
  bool r_borrowed = false;
  assert(spiller.reclaim_object(100U, 1U, unused_entry, r_wrote, /*allow_borrow=*/true, r_borrowed,
                                nullptr, nullptr, nullptr, &rdata));
  assert(!r_wrote && !r_borrowed && rdata.detached_comp && rdata.precomp_ready &&
         rdata.comp_slab.valid() && rdata.comp_bytes == comp_p2_bytes);
  std::vector<float> dec_p2(kRawBytes / sizeof(float), 0.0f);
  assert(metaflux::storage::tiering::codec::decompress(rdata.comp_slab.data(), rdata.comp_bytes,
                                                       dec_p2.data(), kRawBytes));
  assert(std::memcmp(src_p2.data(), dec_p2.data(), kRawBytes) == 0);

  spiller.shutdown();
  unsetenv("METAFLUX_NVME_MAX_SPILL_MIB");
}

}  // namespace

int main() {
  const char* isa = metaflux::storage::tiering::active_codec_isa();
  assert(isa != nullptr && isa[0] != '\0');
  test_slab_pool_ordering_and_recycle();
  test_codec_roundtrip();
  test_spiller_async_lifecycle();
  test_spiller_precompressed_and_working_set_prio();
  std::printf("[PASS] metaflux.storage.tiering.unit (isa=%s)\n", isa);
  return 0;
}

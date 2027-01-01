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

struct BatchFakeSupervisor final {
  static constexpr std::uint64_t kTensorChunkBytes = UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024);

  struct BatchPutItem final {
    std::uint64_t object_id = 0U;
    std::uint32_t generation = 0U;
    const void* data = nullptr;
    std::uint64_t byte_count = 0U;
    const void* precomp_data = nullptr;
    std::uint32_t precomp_bytes = 0U;
    bool precomp_attempted = false;
    std::uint32_t out_stored_bytes = 0U;
  };

  std::mutex mu;
  std::unordered_map<std::uint64_t, std::vector<std::uint8_t>> store;
  std::atomic<int> active_batches{0};
  std::atomic<std::uint64_t> batch_calls{0U};
  std::atomic<std::size_t> max_batch_seen{0U};
  std::atomic<bool> saw_overlap{false};
  std::atomic<std::uint64_t> try_comp_calls{0U};

  [[nodiscard]] bool compress_enabled() const noexcept { return true; }

  const void* try_compress_chunk(const void* data, std::uint64_t byte_count,
                                 std::uint32_t& out_stored_bytes) noexcept {
    try_comp_calls.fetch_add(1U, std::memory_order_relaxed);
    thread_local metaflux::storage::tiering::codec::CompSlab slab;
    if (!slab.ensure(static_cast<std::size_t>(byte_count))) {
      out_stored_bytes = 0U;
      return nullptr;
    }
    const auto cr = metaflux::storage::tiering::codec::compress(
        data, byte_count, slab.data(), slab.capacity(), /*prefer_fast=*/true);
    if (!cr.compressed || cr.stored_bytes == 0U || cr.stored_bytes >= byte_count) {
      out_stored_bytes = 0U;
      return nullptr;
    }
    out_stored_bytes = static_cast<std::uint32_t>(cr.stored_bytes);
    return slab.data();
  }

  bool compress_chunk_into(const void* data, std::uint64_t byte_count, void* dst,
                           std::size_t dst_cap, std::uint32_t& out_stored_bytes) noexcept {
    const auto cr = metaflux::storage::tiering::codec::compress(
        data, byte_count, static_cast<std::uint8_t*>(dst), dst_cap, /*prefer_fast=*/true);
    if (!cr.compressed || cr.stored_bytes == 0U || cr.stored_bytes >= byte_count) {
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
    const bool use_pc = (precomp_data != nullptr && precomp_bytes > 0U);
    const std::uint8_t* src = static_cast<const std::uint8_t*>(use_pc ? precomp_data : data);
    const std::size_t sz = use_pc ? precomp_bytes : static_cast<std::size_t>(byte_count);
    store[object_id].assign(src, src + sz);
    if (out_stored_bytes != nullptr) {
      *out_stored_bytes = use_pc ? precomp_bytes : 0U;
    }
    return true;
  }

  bool put_tensors_batch(std::uint64_t, std::uint64_t, BatchPutItem* items,
                         std::size_t count) noexcept {
    if (active_batches.fetch_add(1, std::memory_order_acq_rel) != 0) {
      saw_overlap.store(true, std::memory_order_release);
    }
    batch_calls.fetch_add(1U, std::memory_order_relaxed);
    std::size_t prev_max = max_batch_seen.load(std::memory_order_relaxed);
    while (count > prev_max && !max_batch_seen.compare_exchange_weak(prev_max, count)) {
    }
    usleep(1000);
    {
      std::lock_guard<std::mutex> lock(mu);
      for (std::size_t i = 0U; i < count; ++i) {
        const bool use_pc = (items[i].precomp_data != nullptr && items[i].precomp_bytes > 0U);
        const auto* src =
            static_cast<const std::uint8_t*>(use_pc ? items[i].precomp_data : items[i].data);
        const std::size_t sz =
            use_pc ? items[i].precomp_bytes : static_cast<std::size_t>(items[i].byte_count);
        store[items[i].object_id].assign(src, src + sz);
        items[i].out_stored_bytes = use_pc ? items[i].precomp_bytes : 0U;
      }
    }
    active_batches.fetch_sub(1, std::memory_order_release);
    return true;
  }

  void erase_tensor(std::uint64_t, std::uint64_t, std::uint64_t object_id, std::uint32_t,
                    std::uint64_t) noexcept {
    std::lock_guard<std::mutex> lock(mu);
    store.erase(object_id);
  }
};

void test_codec_rans7_parallel_roundtrip() {
  namespace codec = metaflux::storage::tiering::codec;
  // 4 MiB FP16 normal-like weights (64 chunks of 64 KiB) -> exercises m35 kU16Se5Rans7 parallel decode.
  constexpr std::size_t kRawBytes = std::size_t{4U} * 1024U * 1024U;
  constexpr std::size_t kElems = kRawBytes / sizeof(std::uint16_t);
  std::vector<std::uint16_t> src(kElems);
  std::uint32_t rng = 0x13579BDFU;
  for (std::size_t i = 0U; i < kElems; ++i) {
    rng = rng * 1664525U + 1013904223U;
    const std::uint16_t sign = static_cast<std::uint16_t>((rng >> 31U) << 15U);
    const std::uint16_t exp = static_cast<std::uint16_t>((10U + ((rng >> 24U) & 3U)) << 10U);
    const std::uint16_t mant = static_cast<std::uint16_t>((rng >> 10U) & 0x3FFU);
    src[i] = static_cast<std::uint16_t>(sign | exp | mant);
  }
  codec::CompSlab comp_slab;
  assert(comp_slab.ensure(kRawBytes + 8192U));
  const auto cr = codec::compress(src.data(), kRawBytes, comp_slab.data(), comp_slab.capacity(),
                                  /*prefer_fast=*/true);
  assert(cr.compressed && cr.stored_bytes < kRawBytes);
  assert(cr.mode == codec::Mode::kU16Se5Rans7);

  codec::CompSlab dst_slab;
  assert(dst_slab.ensure(kRawBytes));
  std::memset(dst_slab.data(), 0xAA, kRawBytes);
  auto run_threads = [](std::size_t n_shards, std::size_t n_chunks,
                        auto&& decode_range) noexcept -> bool {
    std::vector<std::thread> threads;
    std::vector<int> shard_ok(n_shards, 0);
    threads.reserve(n_shards - 1U);
    for (std::size_t s = 1U; s < n_shards; ++s) {
      const std::size_t b = (n_chunks * s) / n_shards;
      const std::size_t e = (n_chunks * (s + 1U)) / n_shards;
      threads.emplace_back([&, s, b, e]() { shard_ok[s] = decode_range(b, e) ? 1 : 0; });
    }
    shard_ok[0] = decode_range(0U, n_chunks / n_shards) ? 1 : 0;
    for (auto& t : threads) {
      t.join();
    }
    for (int ok : shard_ok) {
      if (ok == 0) return false;
    }
    return true;
  };
  const int rc = codec::try_decompress_rans7_parallel(comp_slab.data(), cr.stored_bytes,
                                                      dst_slab.data(), kRawBytes, 3U, run_threads);
  assert(rc == 1);
  assert(std::memcmp(src.data(), dst_slab.data(), kRawBytes) == 0);

  // Overlapping (in-place) buffers must return -1 (clean single-thread fallback).
  const int overlap_rc = codec::try_decompress_rans7_parallel(
      comp_slab.data(), cr.stored_bytes, comp_slab.data(), kRawBytes, 3U, run_threads);
  assert(overlap_rc == -1);
}

void test_codec_s224_parallel_roundtrip() {
  namespace codec = metaflux::storage::tiering::codec;
  constexpr std::size_t kRawBytes = std::size_t{4U} * 1024U * 1024U;
  constexpr std::size_t kElems = kRawBytes / sizeof(float);
  auto run_threads = [](std::size_t n_shards, std::size_t n_chunks,
                        auto&& decode_range) noexcept -> bool {
    std::vector<std::thread> threads;
    std::vector<int> shard_ok(n_shards, 0);
    threads.reserve(n_shards - 1U);
    for (std::size_t s = 1U; s < n_shards; ++s) {
      const std::size_t b = (n_chunks * s) / n_shards;
      const std::size_t e = (n_chunks * (s + 1U)) / n_shards;
      threads.emplace_back([&, s, b, e]() { shard_ok[s] = decode_range(b, e) ? 1 : 0; });
    }
    shard_ok[0] = decode_range(0U, n_chunks / n_shards) ? 1 : 0;
    for (auto& t : threads) {
      t.join();
    }
    for (int ok : shard_ok) {
      if (ok == 0) return false;
    }
    return true;
  };
  codec::CompSlab comp_slab;
  codec::CompSlab dst_slab;
  assert(comp_slab.ensure(kRawBytes + 8192U));
  assert(dst_slab.ensure(kRawBytes));
  std::uint32_t rng = 0x2468ACE1U;
  for (int variant = 0; variant < 2; ++variant) {
    std::vector<float> src(kElems, 0.0f);
    for (std::size_t i = 0U; i < kElems; ++i) {
      rng = rng * 1664525U + 1013904223U;
      if (variant == 1 && (rng & 3U) == 0U) {
        src[i] = 0.0f;
        continue;
      }
      // Uniform [-0.02, 0.02] FP32 deterministically selects m26 kFp32Exp8S224.
      const float u = static_cast<float>(rng >> 8U) * (1.0f / 16777216.0f);
      src[i] = (u * 2.0f - 1.0f) * 0.02f;
    }
    const auto cr = codec::compress(src.data(), kRawBytes, comp_slab.data(), comp_slab.capacity(),
                                    /*prefer_fast=*/true);
    assert(cr.compressed && cr.stored_bytes < kRawBytes);
    assert(cr.mode == codec::Mode::kFp32Exp8S224);
    std::memset(dst_slab.data(), 0x55, kRawBytes);
    const int rc = codec::try_decompress_s224_parallel(comp_slab.data(), cr.stored_bytes,
                                                       dst_slab.data(), kRawBytes, 3U, run_threads);
    assert(rc == 1);
    assert(std::memcmp(src.data(), dst_slab.data(), kRawBytes) == 0);
    // Overlap must fall back (-1).
    assert(codec::try_decompress_s224_parallel(comp_slab.data(), cr.stored_bytes, comp_slab.data(),
                                               kRawBytes, 3U, run_threads) == -1);
    // Truncated comp_cap must report corrupt (0).
    assert(codec::try_decompress_s224_parallel(comp_slab.data(), cr.exact_comp_bytes - 1U,
                                               dst_slab.data(), kRawBytes, 3U, run_threads) == 0);
  }
}

void test_spiller_seq_batch_and_lazy_ram_compress() {
  using Spiller = metaflux::storage::tiering::NvmeSpiller<FakeDeviceHandle, BatchFakeSupervisor>;
  setenv("METAFLUX_NVME_MAX_SPILL_MIB", "1024", 1);
  BatchFakeSupervisor sup;
  Spiller spiller;
  spiller.start(&sup, 1U, 1U, 32U, nullptr, nullptr, nullptr, /*allow_read_deferral=*/true);
  assert(spiller.enabled());

  // 1. Enqueue 8 x 128 KiB p1_cold slabs -> strictly-sequential batching with zero overlap.
  constexpr std::size_t kSlabs = 8U;
  constexpr std::size_t kRawBytes = 131072U;
  std::vector<std::vector<float>> orig(kSlabs, std::vector<float>(kRawBytes / sizeof(float)));
  for (std::size_t s = 0U; s < kSlabs; ++s) {
    Spiller::Entry entry;
    assert(entry.slab.allocate(kRawBytes));
    float* p = static_cast<float*>(entry.slab.data());
    for (std::size_t i = 0U; i < orig[s].size(); ++i) {
      orig[s][i] = static_cast<float>((i + s * 13U) % 97U) * 0.125f;
      p[i] = orig[s][i];
    }
    assert(spiller.enqueue(500U + s, 1U, kRawBytes, entry, /*keep_device_buffer=*/false,
                           /*detach_after_compress=*/false, nullptr, /*spill_prio=*/1U));
  }
  std::size_t reaped = 0U;
  while (reaped < kSlabs) {
    Spiller::Completed done;
    assert(spiller.wait_one_completed(done));
    assert(done.succeeded && done.stored_bytes > 0U && done.stored_bytes < kRawBytes);
    ++reaped;
  }
  assert(!sup.saw_overlap.load(std::memory_order_acquire));
  assert(sup.batch_calls.load(std::memory_order_acquire) > 0U);
  assert(sup.max_batch_seen.load(std::memory_order_acquire) >= 2U);
  for (std::size_t s = 0U; s < kSlabs; ++s) {
    std::lock_guard<std::mutex> lock(sup.mu);
    assert(sup.store.count(500U + s) == 1U);
    std::vector<float> dec(orig[s].size(), 0.0f);
    assert(metaflux::storage::tiering::codec::decompress(
        sup.store[500U + s].data(), sup.store[500U + s].size(), dec.data(), kRawBytes));
    assert(std::memcmp(orig[s].data(), dec.data(), kRawBytes) == 0);
  }

  // 2. Small working set Stage-1 detach skips RAM compression (precomp_ready=false, raw memcpy)
  //    while still compressing lazily if later flushed to NVMe.
  spiller.set_l3_working_set_bytes(UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024));
  int resets = 0;
  Spiller::Entry det_entry;
  assert(det_entry.slab.allocate(kRawBytes));
  std::memcpy(det_entry.slab.data(), orig[0].data(), kRawBytes);
  det_entry.device_buffer =
      FakeDeviceHandle(det_entry.slab.data(), det_entry.slab.mapped_size(), &resets);
  assert(spiller.enqueue(900U, 1U, kRawBytes, det_entry, /*keep_device_buffer=*/true,
                         /*detach_after_compress=*/true, nullptr, /*spill_prio=*/2U));
  Spiller::Entry detached;
  assert(spiller.wait_one_detached_entry(detached));
  detached.reset();
  assert(resets == 1);

  Spiller::Entry unused;
  metaflux::storage::tiering::ReclaimedCompData rdata;
  bool wrote_ok = false;
  bool borrowed = false;
  assert(spiller.reclaim_object(900U, 1U, unused, wrote_ok, /*allow_borrow=*/true, borrowed,
                                nullptr, nullptr, nullptr, &rdata));
  assert(!wrote_ok && !borrowed && rdata.detached_comp && !rdata.precomp_ready &&
         rdata.comp_slab.valid() &&
         std::memcmp(rdata.comp_slab.data(), orig[0].data(), kRawBytes) == 0);

  // Re-enqueue via enqueue_precompressed(..., precomp_ready=false) and grow working set so it
  // actually spills: worker_loop must compress lazily via try_compress_chunk before storing!
  spiller.set_l3_working_set_bytes(UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024));
  const std::uint64_t tc_before = sup.try_comp_calls.load(std::memory_order_relaxed);
  assert(spiller.enqueue_precompressed(901U, 1U, kRawBytes, rdata.comp_slab, 0U,
                                       /*precomp_ready=*/false, /*spill_prio=*/0U));
  Spiller::Completed done901;
  assert(spiller.wait_one_completed(done901));
  assert(done901.object_id == 901U && done901.succeeded && done901.stored_bytes > 0U &&
         done901.stored_bytes < kRawBytes);
  assert(sup.try_comp_calls.load(std::memory_order_relaxed) > tc_before);

  spiller.shutdown();
  unsetenv("METAFLUX_NVME_MAX_SPILL_MIB");
}

}  // namespace

int main() {
  const char* isa = metaflux::storage::tiering::active_codec_isa();
  assert(isa != nullptr && isa[0] != '\0');
  test_slab_pool_ordering_and_recycle();
  test_codec_roundtrip();
  test_codec_rans7_parallel_roundtrip();
  test_codec_s224_parallel_roundtrip();
  test_spiller_async_lifecycle();
  test_spiller_precompressed_and_working_set_prio();
  test_spiller_seq_batch_and_lazy_ram_compress();
  std::printf("[PASS] metaflux.storage.tiering.unit (isa=%s)\n", isa);
  return 0;
}

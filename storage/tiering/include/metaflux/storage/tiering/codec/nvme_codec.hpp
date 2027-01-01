#ifndef METAFLUX_STORAGE_TIERING_CODEC_NVME_CODEC_HPP
#define METAFLUX_STORAGE_TIERING_CODEC_NVME_CODEC_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <sys/mman.h>
#include <utility>
#include <vector>

#include "metaflux/storage/tiering/codec/isa_dispatch.hpp"

namespace metaflux::storage::tiering::codec {

inline constexpr std::uint32_t kMagic = 0x43464D4EU;  // "NMFC"
inline constexpr std::uint32_t kVersion = 5U;
inline constexpr std::uint32_t kChunkShift = 16U;
inline constexpr std::size_t kChunkBytes = std::size_t{1U} << kChunkShift;  // 64 KiB
inline constexpr std::uint64_t kMinCompressBytes = UINT64_C(65536);
inline constexpr std::uint32_t kHuffMaxBits = 10U;
inline constexpr std::uint32_t kHuffTableSize = 1U << kHuffMaxBits;  // 1024
inline constexpr std::uint32_t kHuffDec6Bits = 11U;
inline constexpr std::uint32_t kHuffDec6Size = 1U << kHuffDec6Bits;  // 2048 x 8B = 16 KiB (L1D)
inline constexpr std::size_t kMaxChunkEsc = 1024U;
inline constexpr std::size_t kPackedLensBytes = 128U;
inline constexpr std::size_t kPackedLens64Bytes = 32U;
inline constexpr std::size_t kAlign4K = 4096U;
inline constexpr std::uint64_t kReuseBucketBytes = UINT64_C(128) * UINT64_C(1024);
inline constexpr std::uint64_t kReuseBucketMinBytes = UINT64_C(1024) * UINT64_C(1024);
inline constexpr std::uint16_t kFlagHasEscapes = 1U;
inline constexpr std::uint16_t kFlagZeroMask = 2U;
inline constexpr std::uint32_t kChunkFlagNoEsc = 0x80000000U;
inline constexpr std::uint32_t kChunkFlagRaw = 0x40000000U;
inline constexpr std::uint32_t kChunkSizeMask = 0x3FFFFFFFU;
inline constexpr std::uint32_t kChunkDenseNoMask = 0xFFFFFFFFU;
inline constexpr std::uint32_t kSignModeAllPos = 0U;
inline constexpr std::uint32_t kSignModeAllNeg = 1U;
inline constexpr std::uint32_t kSignModeMixed = 2U;
inline constexpr std::uint32_t kSignModeShift = 30U;

enum class Mode : std::uint8_t {
  kRaw = 0U,
  kZeroBitmap = 1U,
  kFp32Huff10 = 2U,
  kU16Huff10 = 3U,
  kFp32Pal4 = 4U,
  kU16Pal4 = 5U,
  kU16Se5Huff10 = 6U,
  kU16Se5Pal4 = 7U,
  kFp32Cas4 = 8U,
  kU16Cas4 = 9U,
  kU16Se5S22 = 10U,
  kFp32S24 = 11U,
  kU16S24 = 12U,
  kU16Se5S224 = 13U,
  kFp32S122 = 14U,
  kU16S122 = 15U,
  kFp32S224 = 16U,
  kU16S224 = 17U,
  kFp32S324 = 18U,
  kU16S324 = 19U,
  kU16Se5S324 = 20U,
  kFp32S44 = 21U,
  kU16S44 = 22U,
  kU16Se5S44 = 23U,
  kFp32Exp8Cas4 = 24U,
  kU16Exp8Cas4 = 25U,
  kFp32Exp8S224 = 26U,
  kU16Exp8S224 = 27U,
  kFp32Exp8Pal1 = 28U,
  kU16Exp8Pal1 = 29U,
  kU16S144 = 30U,
  kFp32Rans7 = 31U,
  kU16Rans7 = 32U,
  kFp32Exp8Rans7 = 33U,
  kU16Exp8Rans7 = 34U,
  kU16Se5Rans7 = 35U,
};

struct Header final {
  std::uint32_t magic = 0U;
  std::uint32_t version = 0U;
  std::uint8_t mode = 0U;
  std::uint8_t chunk_shift = 0U;
  std::uint16_t flags = 0U;
  std::uint32_t chunk_count = 0U;
  std::uint64_t raw_bytes = 0U;
  std::uint64_t comp_bytes = 0U;
  std::uint64_t zero_chunks = 0U;
  std::uint64_t reserved[3]{};
};
static_assert(sizeof(Header) == 64U, "nvme_codec::Header must be 64 bytes");

struct CompressResult final {
  bool compressed = false;
  Mode mode = Mode::kRaw;
  bool zero_masked = false;
  std::uint64_t exact_comp_bytes = 0U;
  std::uint64_t stored_bytes = 0U;
  std::uint64_t zero_chunks = 0U;
};

// Reusable 4 KiB-aligned anonymous slab for thread-local compression / decompression buffers.
class CompSlab final {
 public:
  CompSlab() = default;
  ~CompSlab() { reset(); }
  CompSlab(const CompSlab&) = delete;
  CompSlab& operator=(const CompSlab&) = delete;

  [[nodiscard]] bool ensure(std::size_t min_bytes) noexcept {
    if (min_bytes <= cap_) {
      return ptr_ != nullptr;
    }
    if (min_bytes > std::numeric_limits<std::size_t>::max() - (kAlign4K - 1U)) {
      return false;
    }
    const std::size_t new_cap = (min_bytes + (kAlign4K - 1U)) & ~(kAlign4K - 1U);
    void* p = mmap(nullptr, new_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      return false;
    }
#ifdef MADV_HUGEPAGE
    if (new_cap >= (std::size_t{2U} * 1024U * 1024U)) {
      (void)madvise(p, new_cap, MADV_HUGEPAGE);
    }
#endif
    reset();
    ptr_ = static_cast<std::uint8_t*>(p);
    cap_ = new_cap;
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr && cap_ != 0U) {
      (void)munmap(ptr_, cap_);
    }
    ptr_ = nullptr;
    cap_ = 0U;
  }

  [[nodiscard]] std::uint8_t* data() const noexcept { return ptr_; }
  [[nodiscard]] std::size_t capacity() const noexcept { return cap_; }

 private:
  std::uint8_t* ptr_ = nullptr;
  std::size_t cap_ = 0U;
};

namespace detail {

[[nodiscard]] inline std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
  return (v + (a - 1U)) & ~(a - 1U);
}

[[nodiscard]] inline std::uint16_t reverse_bits(std::uint16_t v, std::uint32_t n) noexcept {
  std::uint16_t r = 0U;
  for (std::uint32_t i = 0U; i < n; ++i) {
    r = static_cast<std::uint16_t>((static_cast<std::uint32_t>(r) << 1U) |
                                   (static_cast<std::uint32_t>(v) & 1U));
    v = static_cast<std::uint16_t>(v >> 1U);
  }
  return r;
}

struct HuffTables final {
  std::array<std::uint16_t, 256> code{};
  std::array<std::uint8_t, 256> len{};
  std::array<std::uint16_t, kHuffTableSize> dec{};
  std::uint8_t dummy_sym = 0U;
};

struct ChunkEsc final {
  std::uint16_t idx = 0U;
  std::uint8_t val = 0U;
};

// Build 11-bit up-to-6-symbol LUT (2048 x 8B = 16 KiB, L1D-resident, 2x faster build than 12b dec3).
// Entry layout: [s0..s5:48][bits:8][cnt:8] (valid iff kraft == 1024 with zero escapes).
inline void build_dec6_table(const HuffTables& tbl,
                             std::array<std::uint64_t, kHuffDec6Size>& dec6) noexcept {
  for (std::uint32_t x = 0U; x < kHuffDec6Size; ++x) {
    std::uint64_t syms = 0U;
    std::uint32_t used = 0U;
    std::uint32_t cnt = 0U;
    std::uint32_t rem_x = x;
    while (cnt < 6U) {
      const std::uint16_t e = tbl.dec[rem_x & (kHuffTableSize - 1U)];
      const std::uint32_t l = static_cast<std::uint32_t>(e) >> 8U;
      if (l == 0U || used + l > kHuffDec6Bits) {
        break;
      }
      syms |= static_cast<std::uint64_t>(e & 0xFFU) << (cnt * 8U);
      used += l;
      rem_x >>= l;
      ++cnt;
      if (used >= kHuffDec6Bits) {
        break;
      }
    }
    if (cnt == 0U) {
      const std::uint16_t e = tbl.dec[x & (kHuffTableSize - 1U)];
      syms = static_cast<std::uint64_t>(e & 0xFFU);
      used = static_cast<std::uint32_t>(e) >> 8U;
      cnt = 1U;
    }
    dec6[x] = syms | (static_cast<std::uint64_t>(used) << 48U) |
              (static_cast<std::uint64_t>(cnt) << 56U);
  }
}

inline void build_cl_table(const HuffTables& tbl, std::array<std::uint32_t, 256>& cl) noexcept {
  for (std::size_t s = 0U; s < 256U; ++s) {
    cl[s] = static_cast<std::uint32_t>(tbl.code[s]) | (static_cast<std::uint32_t>(tbl.len[s]) << 16U);
  }
}

inline bool populate_canonical_codes(HuffTables& tbl, std::size_t n_syms, bool build_dec) noexcept {
  std::array<std::uint32_t, kHuffMaxBits + 1U> bl_count{};
  std::uint32_t kraft = 0U;
  for (std::size_t s = 0U; s < n_syms; ++s) {
    const std::uint8_t l = tbl.len[s];
    if (l == 0U) {
      continue;
    }
    if (l > kHuffMaxBits) {
      return false;
    }
    ++bl_count[l];
    kraft += 1U << (kHuffMaxBits - l);
  }
  if (kraft != kHuffTableSize) {
    return false;
  }
  std::array<std::uint32_t, kHuffMaxBits + 1U> next_code{};
  std::uint32_t code = 0U;
  for (std::uint32_t bits = 1U; bits <= kHuffMaxBits; ++bits) {
    code = (code + bl_count[bits - 1U]) << 1U;
    next_code[bits] = code;
  }
  if (build_dec) {
    tbl.dec.fill(0U);
  }
  tbl.code.fill(0U);
  for (std::size_t s = 0U; s < n_syms; ++s) {
    const std::uint8_t l = tbl.len[s];
    if (l == 0U) {
      continue;
    }
    const std::uint16_t msb = static_cast<std::uint16_t>(next_code[l]++);
    const std::uint16_t lsb = reverse_bits(msb, l);
    tbl.code[s] = lsb;
    if (build_dec) {
      const std::uint16_t entry =
          static_cast<std::uint16_t>((static_cast<std::uint16_t>(l) << 8U) |
                                     static_cast<std::uint16_t>(s & 0xFFU));
      const std::uint32_t step = 1U << l;
      for (std::uint32_t idx = lsb; idx < kHuffTableSize; idx += step) {
        tbl.dec[idx] = entry;
      }
    }
  }
  return true;
}

inline void build_huff_tables(const std::array<std::uint32_t, 256>& counts, std::size_t n_alpha,
                              bool fill_all_syms, HuffTables& tbl) noexcept {
  tbl.code.fill(0U);
  tbl.len.fill(0U);
  tbl.dummy_sym = 0U;
  struct Node final {
    std::uint64_t freq;
    int left;
    int right;
    int sym;
  };
  std::array<Node, 514> nodes{};
  std::size_t node_count = 0U;
  using PQItem = std::pair<std::uint64_t, int>;
  std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
  std::uint32_t best_freq = 0U;
  for (std::uint32_t s = 0U; s < static_cast<std::uint32_t>(n_alpha); ++s) {
    if (counts[s] > best_freq) {
      best_freq = counts[s];
      tbl.dummy_sym = static_cast<std::uint8_t>(s);
    }
    const std::uint32_t freq = fill_all_syms ? std::max<std::uint32_t>(1U, counts[s]) : counts[s];
    if (freq > 0U) {
      const int id = static_cast<int>(node_count++);
      nodes[static_cast<std::size_t>(id)] = Node{freq, -1, -1, static_cast<int>(s)};
      pq.push(PQItem{freq, id});
    }
  }
  if (pq.empty()) {
    tbl.len[0] = 1U;
    tbl.len[1] = 1U;
    (void)populate_canonical_codes(tbl, n_alpha, /*build_dec=*/false);
    return;
  }
  if (pq.size() == 1U) {
    const auto only = static_cast<std::size_t>(nodes[0].sym);
    tbl.len[only] = 1U;
    tbl.len[(only + 1U) % n_alpha] = 1U;
    (void)populate_canonical_codes(tbl, n_alpha, /*build_dec=*/false);
    return;
  }
  while (pq.size() > 1U) {
    const PQItem a = pq.top();
    pq.pop();
    const PQItem b = pq.top();
    pq.pop();
    const int id = static_cast<int>(node_count++);
    nodes[static_cast<std::size_t>(id)] = Node{a.first + b.first, a.second, b.second, -1};
    pq.push(PQItem{a.first + b.first, id});
  }
  std::array<std::pair<int, std::uint32_t>, 514> stk{};
  std::size_t sp = 0U;
  stk[sp++] = {pq.top().second, 0U};
  while (sp > 0U) {
    const auto [nid, d] = stk[--sp];
    const Node& nd = nodes[static_cast<std::size_t>(nid)];
    if (nd.sym >= 0) {
      tbl.len[static_cast<std::size_t>(nd.sym)] =
          static_cast<std::uint8_t>(std::max<std::uint32_t>(1U, d));
    } else {
      stk[sp++] = {nd.left, d + 1U};
      stk[sp++] = {nd.right, d + 1U};
    }
  }
  for (std::uint32_t s = 0U; s < static_cast<std::uint32_t>(n_alpha); ++s) {
    if (tbl.len[s] > kHuffMaxBits) {
      tbl.len[s] = fill_all_syms ? static_cast<std::uint8_t>(kHuffMaxBits) : 0U;
    }
  }
  auto kraft_sum = [&tbl, n_alpha]() noexcept -> std::uint32_t {
    std::uint32_t sum = 0U;
    for (std::size_t s = 0U; s < n_alpha; ++s) {
      if (tbl.len[s] > 0U) {
        sum += 1U << (kHuffMaxBits - tbl.len[s]);
      }
    }
    return sum;
  };
  while (kraft_sum() > kHuffTableSize) {
    int drop_sym = -1;
    std::uint64_t drop_freq = std::numeric_limits<std::uint64_t>::max();
    if (!fill_all_syms) {
      for (std::uint32_t s = 0U; s < static_cast<std::uint32_t>(n_alpha); ++s) {
        if (tbl.len[s] > 0U && counts[s] < drop_freq) {
          drop_freq = counts[s];
          drop_sym = static_cast<int>(s);
        }
      }
      if (drop_sym >= 0) {
        tbl.len[static_cast<std::size_t>(drop_sym)] = 0U;
      } else {
        break;
      }
    } else {
      for (std::uint32_t s = 0U; s < static_cast<std::uint32_t>(n_alpha); ++s) {
        const std::uint64_t f = std::max<std::uint32_t>(1U, counts[s]);
        if (tbl.len[s] > 0U && tbl.len[s] < kHuffMaxBits && f < drop_freq) {
          drop_freq = f;
          drop_sym = static_cast<int>(s);
        }
      }
      if (drop_sym >= 0) {
        ++tbl.len[static_cast<std::size_t>(drop_sym)];
      } else {
        break;
      }
    }
  }
  std::uint32_t ks = kraft_sum();
  while (ks < kHuffTableSize) {
    int best = -1;
    std::uint64_t best_gain = 0U;
    for (std::size_t s = 0U; s < n_alpha; ++s) {
      const std::uint8_t l = tbl.len[s];
      if (l > 1U) {
        const std::uint32_t need = 1U << (kHuffMaxBits - l);
        if (ks + need <= kHuffTableSize) {
          const std::uint64_t f =
              fill_all_syms ? std::max<std::uint32_t>(1U, counts[s]) : counts[s];
          if (f >= best_gain) {
            best_gain = f;
            best = static_cast<int>(s);
          }
        }
      }
    }
    if (best < 0) {
      break;
    }
    ks += 1U << (kHuffMaxBits - tbl.len[static_cast<std::size_t>(best)]);
    --tbl.len[static_cast<std::size_t>(best)];
  }
  if (tbl.len[tbl.dummy_sym] == 0U) {
    for (std::size_t s = 0U; s < n_alpha; ++s) {
      if (tbl.len[s] > 0U) {
        tbl.dummy_sym = static_cast<std::uint8_t>(s);
        break;
      }
    }
  }
  (void)populate_canonical_codes(tbl, n_alpha, /*build_dec=*/false);
}

inline void pack_lens(const std::array<std::uint8_t, 256>& len, std::uint8_t* out) noexcept {
  for (std::size_t i = 0U; i < 128U; ++i) {
    out[i] = static_cast<std::uint8_t>((len[i * 2U] & 0x0FU) | ((len[i * 2U + 1U] & 0x0FU) << 4U));
  }
}

inline bool unpack_lens(const std::uint8_t* in, std::array<std::uint8_t, 256>& len) noexcept {
  for (std::size_t i = 0U; i < 128U; ++i) {
    len[i * 2U] = static_cast<std::uint8_t>(in[i] & 0x0FU);
    len[i * 2U + 1U] = static_cast<std::uint8_t>((in[i] >> 4U) & 0x0FU);
  }
  return true;
}

inline void pack_lens64(const std::array<std::uint8_t, 256>& len, std::uint8_t* out) noexcept {
  for (std::size_t i = 0U; i < 32U; ++i) {
    out[i] = static_cast<std::uint8_t>((len[i * 2U] & 0x0FU) | ((len[i * 2U + 1U] & 0x0FU) << 4U));
  }
}

inline bool unpack_lens64(const std::uint8_t* in, std::array<std::uint8_t, 256>& len) noexcept {
  len.fill(0U);
  for (std::size_t i = 0U; i < 32U; ++i) {
    len[i * 2U] = static_cast<std::uint8_t>(in[i] & 0x0FU);
    len[i * 2U + 1U] = static_cast<std::uint8_t>((in[i] >> 4U) & 0x0FU);
  }
  return true;
}

[[nodiscard]] inline double estimate_entropy_bits(const std::array<std::uint32_t, 256>& counts,
                                                  std::size_t n_syms,
                                                  std::uint32_t total) noexcept {
  if (total == 0U) {
    return 8.0;
  }
  const double inv = 1.0 / static_cast<double>(total);
  double h = 0.0;
  for (std::size_t i = 0U; i < n_syms; ++i) {
    const std::uint32_t c = counts[i];
    if (c != 0U) {
      const double p = static_cast<double>(c) * inv;
      h -= p * std::log2(p);
    }
  }
  return h;
}

[[nodiscard]] inline double top_k_coverage(const std::array<std::uint32_t, 256>& counts,
                                           std::size_t n_syms, std::uint32_t total,
                                           std::size_t k) noexcept {
  if (total == 0U) {
    return 0.0;
  }
  std::array<std::uint32_t, 256> tmp{};
  for (std::size_t i = 0U; i < n_syms; ++i) {
    tmp[i] = counts[i];
  }
  const std::size_t take = std::min<std::size_t>(k, n_syms);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_syms),
                    std::greater<std::uint32_t>{});
  std::uint64_t sum = 0U;
  for (std::size_t i = 0U; i < take; ++i) {
    sum += tmp[i];
  }
  return static_cast<double>(sum) / static_cast<double>(total);
}

inline void fold_abs_counts(const std::array<std::uint32_t, 256>& counts, std::size_t n_syms,
                            std::uint32_t sign_bit, std::array<std::uint32_t, 128>& abs_counts,
                            std::uint32_t& pos_cnt, std::uint32_t& neg_cnt) noexcept {
  abs_counts.fill(0U);
  pos_cnt = 0U;
  neg_cnt = 0U;
  const std::uint32_t mag_mask = sign_bit - 1U;
  for (std::size_t s = 0U; s < n_syms; ++s) {
    const std::uint32_t c = counts[s];
    if (c == 0U) continue;
    abs_counts[s & mag_mask] += c;
    if ((s & sign_bit) != 0U) {
      neg_cnt += c;
    } else {
      pos_cnt += c;
    }
  }
}

[[nodiscard]] inline std::size_t build_top_abs(const std::array<std::uint32_t, 128>& abs_counts,
                                               std::size_t n_abs, std::size_t k,
                                               std::uint8_t* top_out) noexcept {
  std::array<std::pair<std::uint32_t, std::uint8_t>, 128> items{};
  std::size_t m = 0U;
  for (std::size_t s = 0U; s < n_abs; ++s) {
    if (abs_counts[s] > 0U) {
      items[m++] = {abs_counts[s], static_cast<std::uint8_t>(s)};
    }
  }
  std::sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(m),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  const std::size_t used = std::min<std::size_t>(k, m);
  for (std::size_t i = 0U; i < k; ++i) {
    top_out[i] = (i < used) ? items[i].second : 0U;
  }
  return used;
}

[[nodiscard]] inline double estimate_cas4_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                               std::size_t n_abs, std::uint32_t total,
                                               bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(4U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  const double inv = 1.0 / static_cast<double>(total);
  const double p0 = static_cast<double>(tmp[0]) * inv;
  const double p1 = static_cast<double>(tmp[1]) * inv;
  const double p2 = static_cast<double>(tmp[2]) * inv;
  const double p3 = static_cast<double>(tmp[3]) * inv;
  const double r0 = std::max(0.0, 1.0 - p0);
  const double r1 = std::max(0.0, r0 - p1);
  const double r2 = std::max(0.0, r1 - p2);
  const double r3 = std::max(0.0, r2 - p3);
  return (mixed_sign ? 1.0 : 0.0) + 1.0 + r0 + r1 + r2 + r3 * 8.0 + 0.08;
}

[[nodiscard]] inline double estimate_cas4_bits_u8(const std::array<std::uint32_t, 256>& counts,
                                                  std::uint32_t total,
                                                  bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 256> tmp = counts;
  std::partial_sort(tmp.begin(), tmp.begin() + 19, tmp.end(), std::greater<std::uint32_t>{});
  const double inv = 1.0 / static_cast<double>(total);
  const double p0 = static_cast<double>(tmp[0]) * inv;
  const double p1 = static_cast<double>(tmp[1]) * inv;
  const double p2 = static_cast<double>(tmp[2]) * inv;
  const double p3 = static_cast<double>(tmp[3]) * inv;
  std::uint64_t s19 = 0U;
  for (std::size_t i = 0U; i < 19U; ++i) s19 += tmp[i];
  const double r0 = std::max(0.0, 1.0 - p0);
  const double r1 = std::max(0.0, r0 - p1);
  const double r2 = std::max(0.0, r1 - p2);
  const double r3 = std::max(0.0, r2 - p3);
  const double resc = std::max(0.0, 1.0 - static_cast<double>(s19) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 1.0 + r0 + r1 + r2 + r3 * 4.0 + resc * 8.0 + 0.08;
}

[[nodiscard]] inline std::size_t build_top_u8(const std::array<std::uint32_t, 256>& counts,
                                              std::size_t k, std::uint8_t* top_out) noexcept {
  std::array<std::pair<std::uint32_t, std::uint8_t>, 256> items{};
  std::size_t m = 0U;
  for (std::size_t s = 0U; s < 256U; ++s) {
    if (counts[s] > 0U) {
      items[m++] = {counts[s], static_cast<std::uint8_t>(s)};
    }
  }
  std::sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(m),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  const std::size_t used = std::min<std::size_t>(k, m);
  for (std::size_t i = 0U; i < k; ++i) {
    top_out[i] = (i < used) ? items[i].second : 0U;
  }
  return used;
}

[[nodiscard]] inline double estimate_s22_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                              std::size_t n_abs, std::uint32_t total,
                                              bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(6U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s3 = 0U;
  std::uint64_t s6 = 0U;
  for (std::size_t i = 0U; i < 3U && i < n_abs; ++i) s3 += tmp[i];
  for (std::size_t i = 0U; i < 6U && i < n_abs; ++i) s6 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r3 = std::max(0.0, 1.0 - static_cast<double>(s3) * inv);
  const double r6 = std::max(0.0, 1.0 - static_cast<double>(s6) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 2.0 + r3 * 2.0 + r6 * 8.0 + 0.05;
}

[[nodiscard]] inline double estimate_s24_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                              std::size_t n_abs, std::uint32_t total,
                                              bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(18U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s3 = 0U;
  std::uint64_t s18 = 0U;
  for (std::size_t i = 0U; i < 3U && i < n_abs; ++i) s3 += tmp[i];
  for (std::size_t i = 0U; i < 18U && i < n_abs; ++i) s18 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r3 = std::max(0.0, 1.0 - static_cast<double>(s3) * inv);
  const double r18 = std::max(0.0, 1.0 - static_cast<double>(s18) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 2.0 + r3 * 4.0 + r18 * 8.0 + 0.05;
}

[[nodiscard]] inline double estimate_s122_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                               std::size_t n_abs, std::uint32_t total,
                                               bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(7U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s1 = (n_abs > 0U) ? tmp[0] : 0U;
  std::uint64_t s4 = 0U;
  std::uint64_t s7 = 0U;
  for (std::size_t i = 0U; i < 4U && i < n_abs; ++i) s4 += tmp[i];
  for (std::size_t i = 0U; i < 7U && i < n_abs; ++i) s7 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r1 = std::max(0.0, 1.0 - static_cast<double>(s1) * inv);
  const double r4 = std::max(0.0, 1.0 - static_cast<double>(s4) * inv);
  const double r7 = std::max(0.0, 1.0 - static_cast<double>(s7) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 1.0 + r1 * 2.0 + r4 * 2.0 + r7 * 8.0 + 0.05;
}

[[nodiscard]] inline double estimate_s224_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                               std::size_t n_abs, std::uint32_t total,
                                               bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(21U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s3 = 0U;
  std::uint64_t s6 = 0U;
  std::uint64_t s21 = 0U;
  for (std::size_t i = 0U; i < 3U && i < n_abs; ++i) s3 += tmp[i];
  for (std::size_t i = 0U; i < 6U && i < n_abs; ++i) s6 += tmp[i];
  for (std::size_t i = 0U; i < 21U && i < n_abs; ++i) s21 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r3 = std::max(0.0, 1.0 - static_cast<double>(s3) * inv);
  const double r6 = std::max(0.0, 1.0 - static_cast<double>(s6) * inv);
  const double r21 = std::max(0.0, 1.0 - static_cast<double>(s21) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 2.0 + r3 * 2.0 + r6 * 4.0 + r21 * 8.0 + 0.06;
}

[[nodiscard]] inline double estimate_s224_bits_u8(const std::array<std::uint32_t, 256>& counts,
                                                  std::uint32_t total,
                                                  bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 256> tmp = counts;
  std::partial_sort(tmp.begin(), tmp.begin() + 21, tmp.end(), std::greater<std::uint32_t>{});
  std::uint64_t s3 = 0U;
  std::uint64_t s6 = 0U;
  std::uint64_t s21 = 0U;
  for (std::size_t i = 0U; i < 3U; ++i) s3 += tmp[i];
  for (std::size_t i = 0U; i < 6U; ++i) s6 += tmp[i];
  for (std::size_t i = 0U; i < 21U; ++i) s21 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r3 = std::max(0.0, 1.0 - static_cast<double>(s3) * inv);
  const double r6 = std::max(0.0, 1.0 - static_cast<double>(s6) * inv);
  const double r21 = std::max(0.0, 1.0 - static_cast<double>(s21) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 2.0 + r3 * 2.0 + r6 * 4.0 + r21 * 8.0 + 0.06;
}

[[nodiscard]] inline double estimate_s144_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                               std::size_t n_abs, std::uint32_t total,
                                               bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(31U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s1 = (n_abs > 0U) ? tmp[0] : 0U;
  std::uint64_t s16 = 0U;
  std::uint64_t s31 = 0U;
  for (std::size_t i = 0U; i < 16U && i < n_abs; ++i) s16 += tmp[i];
  for (std::size_t i = 0U; i < 31U && i < n_abs; ++i) s31 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r1 = std::max(0.0, 1.0 - static_cast<double>(s1) * inv);
  const double r16 = std::max(0.0, 1.0 - static_cast<double>(s16) * inv);
  const double r31 = std::max(0.0, 1.0 - static_cast<double>(s31) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 1.0 + r1 * 4.0 + r16 * 4.0 + r31 * 8.0 + 0.06;
}

[[nodiscard]] inline double estimate_s324_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                               std::size_t n_abs, std::uint32_t total,
                                               bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(25U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s7 = 0U;
  std::uint64_t s10 = 0U;
  std::uint64_t s25 = 0U;
  for (std::size_t i = 0U; i < 7U && i < n_abs; ++i) s7 += tmp[i];
  for (std::size_t i = 0U; i < 10U && i < n_abs; ++i) s10 += tmp[i];
  for (std::size_t i = 0U; i < 25U && i < n_abs; ++i) s25 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r7 = std::max(0.0, 1.0 - static_cast<double>(s7) * inv);
  const double r10 = std::max(0.0, 1.0 - static_cast<double>(s10) * inv);
  const double r25 = std::max(0.0, 1.0 - static_cast<double>(s25) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 3.0 + r7 * 2.0 + r10 * 4.0 + r25 * 8.0 + 0.06;
}

[[nodiscard]] inline double estimate_s44_bits(const std::array<std::uint32_t, 128>& abs_counts,
                                              std::size_t n_abs, std::uint32_t total,
                                              bool mixed_sign) noexcept {
  if (total == 0U) return 8.0;
  std::array<std::uint32_t, 128> tmp = abs_counts;
  const std::size_t take = std::min<std::size_t>(30U, n_abs);
  std::partial_sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(take),
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_abs),
                    std::greater<std::uint32_t>{});
  std::uint64_t s15 = 0U;
  std::uint64_t s30 = 0U;
  for (std::size_t i = 0U; i < 15U && i < n_abs; ++i) s15 += tmp[i];
  for (std::size_t i = 0U; i < 30U && i < n_abs; ++i) s30 += tmp[i];
  const double inv = 1.0 / static_cast<double>(total);
  const double r15 = std::max(0.0, 1.0 - static_cast<double>(s15) * inv);
  const double r30 = std::max(0.0, 1.0 - static_cast<double>(s30) * inv);
  return (mixed_sign ? 1.0 : 0.0) + 4.0 + r15 * 4.0 + r30 * 8.0 + 0.05;
}

inline void build_top_palette(const std::array<std::uint32_t, 256>& counts, std::size_t n_syms,
                              std::size_t k, std::uint8_t* sym_to_code,
                              std::uint8_t* code_to_sym) noexcept {
  std::array<std::pair<std::uint32_t, std::uint8_t>, 256> items{};
  std::size_t m = 0U;
  for (std::size_t s = 0U; s < n_syms; ++s) {
    if (counts[s] > 0U) {
      items[m++] = {counts[s], static_cast<std::uint8_t>(s)};
    }
  }
  std::sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(m),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  std::memset(sym_to_code, static_cast<int>(k), n_syms);
  std::memset(code_to_sym, 0, k + 1U);
  const std::size_t used = std::min<std::size_t>(k, m);
  for (std::size_t i = 0U; i < used; ++i) {
    sym_to_code[items[i].second] = static_cast<std::uint8_t>(i);
    code_to_sym[i] = items[i].second;
  }
}

[[nodiscard]] inline bool has_avx2() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported = __builtin_cpu_supports("avx2") != 0;
  return supported;
#else
  return false;
#endif
}

[[nodiscard]] inline bool has_avx512bw() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported =
      (__builtin_cpu_supports("avx512f") != 0) && (__builtin_cpu_supports("avx512bw") != 0);
  return supported;
#else
  return false;
#endif
}

[[nodiscard]] inline bool has_avx512vbmi() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported = (__builtin_cpu_supports("avx512f") != 0) &&
                                (__builtin_cpu_supports("avx512bw") != 0) &&
                                (__builtin_cpu_supports("avx512vbmi") != 0);
  return supported;
#else
  return false;
#endif
}

[[nodiscard]] inline bool has_avx512vbmi2() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported = (__builtin_cpu_supports("avx512f") != 0) &&
                                (__builtin_cpu_supports("avx512bw") != 0) &&
                                (__builtin_cpu_supports("avx512vbmi2") != 0);
  return supported;
#else
  return false;
#endif
}

[[nodiscard]] inline bool has_cas_simd() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported = (__builtin_cpu_supports("avx512f") != 0) &&
                                (__builtin_cpu_supports("avx512bw") != 0) &&
                                (__builtin_cpu_supports("avx512vbmi") != 0) &&
                                (__builtin_cpu_supports("avx512vbmi2") != 0) &&
                                (__builtin_cpu_supports("bmi2") != 0);
  return supported;
#else
  return false;
#endif
}

[[nodiscard]] inline bool has_rans7_simd() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported = has_cas_simd() && (__builtin_cpu_supports("avx512vl") != 0);
  return supported;
#else
  return false;
#endif
}

[[nodiscard]] inline bool has_avx512vnni() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  static const bool supported = has_cas_simd() && (__builtin_cpu_supports("avx512vnni") != 0);
  return supported;
#else
  return false;
#endif
}

#if METAFLUX_NVME_CODEC_X86_SIMD
__attribute__((target("avx512f,avx512bw"))) inline bool is_all_zero_avx512(
    const std::uint8_t* ptr, std::size_t bytes) noexcept {
  std::size_t i = 0U;
  for (; i + 256U <= bytes; i += 256U) {
    const __m512i v0 = _mm512_loadu_si512(ptr + i);
    const __m512i v1 = _mm512_loadu_si512(ptr + i + 64U);
    const __m512i v2 = _mm512_loadu_si512(ptr + i + 128U);
    const __m512i v3 = _mm512_loadu_si512(ptr + i + 192U);
    const __m512i o = _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3));
    if (_mm512_test_epi64_mask(o, o) != 0U) {
      return false;
    }
  }
  for (; i + 64U <= bytes; i += 64U) {
    const __m512i v = _mm512_loadu_si512(ptr + i);
    if (_mm512_test_epi64_mask(v, v) != 0U) {
      return false;
    }
  }
  for (; i < bytes; ++i) {
    if (ptr[i] != 0U) {
      return false;
    }
  }
  return true;
}

__attribute__((target("avx2"))) inline bool is_all_zero_avx2(const std::uint8_t* ptr,
                                                             std::size_t bytes) noexcept {
  std::size_t i = 0U;
  for (; i + 64U <= bytes; i += 64U) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 32U));
    const __m256i o = _mm256_or_si256(v0, v1);
    if (!_mm256_testz_si256(o, o)) {
      return false;
    }
  }
  for (; i < bytes; ++i) {
    if (ptr[i] != 0U) {
      return false;
    }
  }
  return true;
}

__attribute__((target("avx512f,avx512bw"))) inline std::size_t fp32_zero_compress_avx512(
    const std::uint8_t* src, std::size_t n_floats, std::uint8_t* mask_out,
    std::uint8_t* nz_out) noexcept {
  const __m512i z = _mm512_setzero_si512();
  std::size_t nz = 0U;
  std::size_t i = 0U;
  for (; i + 32U <= n_floats; i += 32U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __mmask16 m0 = _mm512_cmpneq_epi32_mask(v0, z);
    const __mmask16 m1 = _mm512_cmpneq_epi32_mask(v1, z);
    const std::uint32_t m32 =
        static_cast<std::uint32_t>(m0) | (static_cast<std::uint32_t>(m1) << 16U);
    std::memcpy(mask_out + (i >> 3U), &m32, 4U);
    if (__builtin_expect(m0 != 0U, 1)) {
      _mm512_storeu_si512(nz_out + nz * 4U, _mm512_maskz_compress_epi32(m0, v0));
      nz += static_cast<std::size_t>(__builtin_popcount(m0));
    }
    if (__builtin_expect(m1 != 0U, 1)) {
      _mm512_storeu_si512(nz_out + nz * 4U, _mm512_maskz_compress_epi32(m1, v1));
      nz += static_cast<std::size_t>(__builtin_popcount(m1));
    }
  }
  for (; i + 16U <= n_floats; i += 16U) {
    const __m512i v = _mm512_loadu_si512(src + i * 4U);
    const __mmask16 m = _mm512_cmpneq_epi32_mask(v, z);
    std::memcpy(mask_out + (i >> 3U), &m, 2U);
    const __m512i c = _mm512_maskz_compress_epi32(m, v);
    _mm512_storeu_si512(nz_out + nz * 4U, c);
    nz += static_cast<std::size_t>(__builtin_popcount(m));
  }
  return nz;
}

__attribute__((target("avx512f,avx512bw"))) inline __m128i pack2b_avx512(__m512i x) noexcept {
  const __m512i p1 = _mm512_maddubs_epi16(x, _mm512_set1_epi16(0x0401));
  const __m512i p2 = _mm512_madd_epi16(p1, _mm512_set1_epi32(0x00100001));
  return _mm512_cvtepi32_epi8(p2);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vnni"))) inline __m128i
pack2b_vnni_avx512(__m512i x) noexcept {
  return _mm512_cvtepi32_epi8(
      _mm512_dpbusd_epi32(_mm512_setzero_si512(), x, _mm512_set1_epi32(0x40100401)));
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline __m512i unpack2b_avx512(
    __m128i cb) noexcept {
  const __m512i cb32 = _mm512_cvtepu8_epi32(cb);
  const __m512i ctrl = _mm512_set1_epi64(0x2624222006040200LL);
  return _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, cb32), _mm512_set1_epi8(0x03));
}

struct NtSfenceGuard final {
  bool active = false;
  ~NtSfenceGuard() noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
    if (active) {
      _mm_sfence();
    }
#endif
  }
};

template <bool kNt>
__attribute__((target("avx512f"))) inline void store512_opt(void* dst, __m512i v) noexcept {
  if constexpr (kNt) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
  } else {
    _mm512_storeu_si512(dst, v);
  }
}

__attribute__((target("avx512f"))) inline void nt_stream_bytes(std::uint8_t* __restrict dst,
                                                               const std::uint8_t* __restrict src,
                                                               std::size_t n) noexcept {
  std::size_t i = 0U;
  for (; i + 256U <= n; i += 256U) {
    const __m512i v0 = _mm512_loadu_si512(src + i);
    const __m512i v1 = _mm512_loadu_si512(src + i + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i + 192U);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64U), v1);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128U), v2);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192U), v3);
  }
  for (; i + 64U <= n; i += 64U) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_loadu_si512(src + i));
  }
}

__attribute__((target("avx512f"))) inline void nt_zero_bytes(std::uint8_t* __restrict dst,
                                                             std::size_t n) noexcept {
  const __m512i z = _mm512_setzero_si512();
  std::size_t i = 0U;
  for (; i + 256U <= n; i += 256U) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), z);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64U), z);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128U), z);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192U), z);
  }
  for (; i + 64U <= n; i += 64U) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), z);
  }
}

// Coalescing 64-byte-aligned non-temporal writer for sequential compressed output streams.
struct ChunkNtWriter final {
  std::uint8_t* dst = nullptr;
  std::size_t cap = 0U;
  std::size_t out_off = 0U;
  alignas(64) std::uint8_t carry[64]{};
  std::size_t carry_len = 0U;
  std::size_t align_rem = 0U;
  bool use_nt = false;

  void init(std::uint8_t* out_buf, std::size_t cap_limit, std::size_t start_off, bool nt) noexcept {
    dst = out_buf;
    cap = cap_limit;
    out_off = start_off;
    carry_len = 0U;
    align_rem = 0U;
    use_nt = false;
    if (nt) {
      const std::size_t mis = (reinterpret_cast<std::uintptr_t>(out_buf) + start_off) & 63U;
      align_rem = (mis == 0U) ? 0U : (64U - mis);
      use_nt = true;
    }
  }

  [[nodiscard]] std::size_t pos() const noexcept { return out_off + carry_len; }

  [[nodiscard]] bool write(const std::uint8_t* data, std::size_t n) noexcept {
    if (n == 0U) return true;
    if (out_off + carry_len + n > cap) return false;
    if (use_nt) {
      std::size_t p = 0U;
      if (align_rem > 0U) {
        const std::size_t take = std::min<std::size_t>(align_rem, n);
        std::memcpy(dst + out_off, data, take);
        out_off += take;
        align_rem -= take;
        p += take;
        if (p == n) return true;
      }
      if (carry_len > 0U) {
        const std::size_t take = std::min<std::size_t>(64U - carry_len, n - p);
        std::memcpy(carry + carry_len, data + p, take);
        carry_len += take;
        p += take;
        if (carry_len == 64U) {
          nt_stream_bytes(dst + out_off, carry, 64U);
          out_off += 64U;
          carry_len = 0U;
        }
      }
      const std::size_t bulk = (n - p) & ~std::size_t{63U};
      if (bulk > 0U) {
        nt_stream_bytes(dst + out_off, data + p, bulk);
        out_off += bulk;
        p += bulk;
      }
      if (p < n) {
        carry_len = n - p;
        std::memcpy(carry, data + p, carry_len);
      }
      return true;
    }
    std::memcpy(dst + out_off, data, n);
    out_off += n;
    return true;
  }

  [[nodiscard]] std::size_t finalize() noexcept {
    if (carry_len > 0U) {
      std::memcpy(dst + out_off, carry, carry_len);
      out_off += carry_len;
      carry_len = 0U;
    }
    return out_off;
  }
};

// Direct register-to-64B-aligned-NT streamer: eliminates L1 cbuf write + re-read bounce on lo/lo16.
struct ZmmNtStreamer final {
  std::uint8_t* stream_dst = nullptr;
  std::size_t written = 0U;
  std::size_t lead = 0U;
  __m512i prev{};
  __m512i shift_idx{};
  bool first = true;
  alignas(64) std::uint8_t head_buf[64]{};
  alignas(64) std::uint8_t tail_buf[64]{};

  __attribute__((target("avx512f,avx512bw,avx512vbmi"))) void init(
      std::uint8_t* out_buf, std::size_t lo_start) noexcept {
    lead = (64U - (lo_start & 63U)) & 63U;
    stream_dst = out_buf + lo_start + lead;
    written = 0U;
    first = true;
    const __m512i ramp = _mm512_set_epi8(
        63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
        47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32,
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    shift_idx = _mm512_add_epi8(ramp, _mm512_set1_epi8(static_cast<char>(lead)));
  }

  __attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void push(__m512i v) noexcept {
    if (__builtin_expect(first, 0)) {
      first = false;
      prev = v;
      if (lead > 0U) {
        _mm512_store_si512(head_buf, v);
      }
      return;
    }
    const __m512i aligned =
        (lead == 0U) ? prev : _mm512_permutex2var_epi8(prev, shift_idx, v);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(stream_dst + written), aligned);
    written += 64U;
    prev = v;
  }

  __attribute__((target("avx512f,avx512bw,avx512vbmi"))) void finish(
      ChunkNtWriter& cwr, const std::uint8_t* hdr8) noexcept {
    _mm512_store_si512(tail_buf, prev);
    (void)cwr.write(hdr8, 8U);
    if (lead > 0U) {
      (void)cwr.write(head_buf, lead);
    }
    // Invariant: cwr.carry_len == 0 && cwr.out_off == (stream_dst - cwr.dst)
    cwr.out_off += written;
    (void)cwr.write(tail_buf + lead, 64U - lead);
  }

  __attribute__((target("avx512f,avx512bw,avx512vbmi"))) void finish_mid(
      ChunkNtWriter& cwr) noexcept {
    _mm512_store_si512(tail_buf, prev);
    if (lead > 0U) {
      (void)cwr.write(head_buf, lead);
    }
    // Invariant: cwr.carry_len == 0 && cwr.out_off == (stream_dst - cwr.dst)
    cwr.out_off += written;
    (void)cwr.write(tail_buf + lead, 64U - lead);
  }

  __attribute__((target("avx512f,avx512bw,avx512vbmi"))) void finish_bwd(
      ChunkNtWriter& cwr, const std::uint8_t* hdr8) noexcept {
    (void)cwr.write(hdr8, 8U);
    if (lead > 0U) {
      (void)cwr.write(head_buf, lead);
      cwr.out_off += written;
      (void)cwr.write(tail_buf + lead, 64U - lead);
    } else {
      cwr.out_off += written;
    }
  }
};

__attribute__((target("avx512f,avx512bw"))) inline std::size_t fp32_zero_expand_avx512(
    const std::uint8_t* mask_in, const std::uint8_t* nz_in, std::size_t nz_total,
    std::size_t n_floats, std::uint8_t* dst, bool use_nt = false) noexcept {
  const __m512i z = _mm512_setzero_si512();
  std::size_t nz = 0U;
  std::size_t i = 0U;
  for (; i + 32U <= n_floats; i += 32U) {
    __mmask16 m0 = 0U;
    __mmask16 m1 = 0U;
    std::memcpy(&m0, mask_in + (i >> 3U), 2U);
    std::memcpy(&m1, mask_in + (i >> 3U) + 2U, 2U);
    const std::size_t s0 = static_cast<std::size_t>(__builtin_popcount(m0));
    const std::size_t s1 = static_cast<std::size_t>(__builtin_popcount(m1));
    if (s0 > nz_total - nz || s1 > nz_total - nz - s0) {
      return std::numeric_limits<std::size_t>::max();
    }
    const __m512i v0 = (m0 == 0U)
                           ? z
                           : ((m0 == 0xFFFFU) ? _mm512_loadu_si512(nz_in + nz * 4U)
                                              : _mm512_maskz_expand_epi32(
                                                    m0, _mm512_loadu_si512(nz_in + nz * 4U)));
    const __m512i v1 =
        (m1 == 0U)
            ? z
            : ((m1 == 0xFFFFU) ? _mm512_loadu_si512(nz_in + (nz + s0) * 4U)
                               : _mm512_maskz_expand_epi32(
                                     m1, _mm512_loadu_si512(nz_in + (nz + s0) * 4U)));
    if (use_nt) {
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i * 4U), v0);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i * 4U + 64U), v1);
    } else {
      _mm512_storeu_si512(dst + i * 4U, v0);
      _mm512_storeu_si512(dst + i * 4U + 64U, v1);
    }
    nz += s0 + s1;
  }
  for (; i + 16U <= n_floats; i += 16U) {
    __mmask16 m = 0U;
    std::memcpy(&m, mask_in + (i >> 3U), 2U);
    const std::size_t step = static_cast<std::size_t>(__builtin_popcount(m));
    if (step > nz_total - nz) {
      return std::numeric_limits<std::size_t>::max();
    }
    const __m512i v = _mm512_maskz_expand_epi32(m, _mm512_loadu_si512(nz_in + nz * 4U));
    _mm512_storeu_si512(dst + i * 4U, v);
    nz += step;
  }
  return nz;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi2"))) inline std::size_t u16_zero_compress_avx512(
    const std::uint8_t* src, std::size_t n_elems, std::uint8_t* mask_out,
    std::uint8_t* nz_out) noexcept {
  const __m512i z = _mm512_setzero_si512();
  std::size_t nz = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __mmask32 m0 = _mm512_cmpneq_epi16_mask(v0, z);
    const __mmask32 m1 = _mm512_cmpneq_epi16_mask(v1, z);
    const std::uint64_t m64 = static_cast<std::uint64_t>(m0) |
                              (static_cast<std::uint64_t>(m1) << 32U);
    std::memcpy(mask_out + (i >> 3U), &m64, 8U);
    if (__builtin_expect(m0 != 0U, 1)) {
      _mm512_storeu_si512(nz_out + nz * 2U, _mm512_maskz_compress_epi16(m0, v0));
      nz += static_cast<std::size_t>(__builtin_popcount(m0));
    }
    if (__builtin_expect(m1 != 0U, 1)) {
      _mm512_storeu_si512(nz_out + nz * 2U, _mm512_maskz_compress_epi16(m1, v1));
      nz += static_cast<std::size_t>(__builtin_popcount(m1));
    }
  }
  for (; i + 32U <= n_elems; i += 32U) {
    const __m512i v = _mm512_loadu_si512(src + i * 2U);
    const __mmask32 m = _mm512_cmpneq_epi16_mask(v, z);
    std::memcpy(mask_out + (i >> 3U), &m, 4U);
    const __m512i c = _mm512_maskz_compress_epi16(m, v);
    _mm512_storeu_si512(nz_out + nz * 2U, c);
    nz += static_cast<std::size_t>(__builtin_popcount(m));
  }
  return nz;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi2"))) inline std::size_t u16_zero_expand_avx512(
    const std::uint8_t* mask_in, const std::uint8_t* nz_in, std::size_t nz_total,
    std::size_t n_elems, std::uint8_t* dst, bool use_nt = false) noexcept {
  const __m512i z = _mm512_setzero_si512();
  std::size_t nz = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    __mmask32 m0 = 0U;
    __mmask32 m1 = 0U;
    std::memcpy(&m0, mask_in + (i >> 3U), 4U);
    std::memcpy(&m1, mask_in + (i >> 3U) + 4U, 4U);
    const std::size_t s0 = static_cast<std::size_t>(__builtin_popcount(m0));
    const std::size_t s1 = static_cast<std::size_t>(__builtin_popcount(m1));
    if (s0 > nz_total - nz || s1 > nz_total - nz - s0) {
      return std::numeric_limits<std::size_t>::max();
    }
    const __m512i v0 = (m0 == 0U)
                           ? z
                           : ((m0 == 0xFFFFFFFFU)
                                  ? _mm512_loadu_si512(nz_in + nz * 2U)
                                  : _mm512_maskz_expand_epi16(
                                        m0, _mm512_loadu_si512(nz_in + nz * 2U)));
    const __m512i v1 =
        (m1 == 0U)
            ? z
            : ((m1 == 0xFFFFFFFFU)
                   ? _mm512_loadu_si512(nz_in + (nz + s0) * 2U)
                   : _mm512_maskz_expand_epi16(
                         m1, _mm512_loadu_si512(nz_in + (nz + s0) * 2U)));
    if (use_nt) {
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i * 2U), v0);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i * 2U + 64U), v1);
    } else {
      _mm512_storeu_si512(dst + i * 2U, v0);
      _mm512_storeu_si512(dst + i * 2U + 64U, v1);
    }
    nz += s0 + s1;
  }
  for (; i + 32U <= n_elems; i += 32U) {
    __mmask32 m = 0U;
    std::memcpy(&m, mask_in + (i >> 3U), 4U);
    const std::size_t step = static_cast<std::size_t>(__builtin_popcount(m));
    if (step > nz_total - nz) {
      return std::numeric_limits<std::size_t>::max();
    }
    const __m512i v = _mm512_maskz_expand_epi16(m, _mm512_loadu_si512(nz_in + nz * 2U));
    _mm512_storeu_si512(dst + i * 2U, v);
    nz += step;
  }
  return nz;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void split_u16_avx512(
    const std::uint8_t* src, std::size_t n_elems, std::uint8_t* lo, std::uint8_t* hi) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 94, 92, 90, 88,
      86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42,
      40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    _mm512_storeu_si512(lo + i, _mm512_permutex2var_epi8(v0, idx_lo, v1));
    _mm512_storeu_si512(hi + i, _mm512_permutex2var_epi8(v0, idx_hi, v1));
  }
  for (; i < n_elems; ++i) {
    lo[i] = src[i * 2U];
    hi[i] = src[i * 2U + 1U];
  }
}

template <bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_u16_avx512_impl(
    const std::uint8_t* lo, const std::uint8_t* hi, std::size_t n_elems,
    std::uint8_t* dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo + i);
    const __m512i h = _mm512_loadu_si512(hi + i);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  for (; i < n_elems; ++i) {
    dst[i * 2U] = lo[i];
    dst[i * 2U + 1U] = hi[i];
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_u16_avx512(
    const std::uint8_t* lo, const std::uint8_t* hi, std::size_t n_elems,
    std::uint8_t* dst, bool use_nt = false) noexcept {
  if (use_nt) {
    join_u16_avx512_impl<true>(lo, hi, n_elems, dst);
    return;
  }
  join_u16_avx512_impl<false>(lo, hi, n_elems, dst);
}

template <bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_fp32_avx512_impl(
    const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* b3,
    std::size_t n_floats, std::uint8_t* dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  std::size_t i = 0U;
  for (; i + 64U <= n_floats; i += 64U) {
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i x3 = _mm512_loadu_si512(b3 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, x3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, x3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  for (; i < n_floats; ++i) {
    dst[i * 4U] = lo16[i * 2U];
    dst[i * 4U + 1U] = lo16[i * 2U + 1U];
    dst[i * 4U + 2U] = b2[i];
    dst[i * 4U + 3U] = b3[i];
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_fp32_avx512(
    const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* b3,
    std::size_t n_floats, std::uint8_t* dst, bool use_nt = false) noexcept {
  if (use_nt) {
    join_fp32_avx512_impl<true>(lo16, b2, b3, n_floats, dst);
    return;
  }
  join_fp32_avx512_impl<false>(lo16, b2, b3, n_floats, dst);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void split_fp16_se5_avx512(
    const std::uint8_t* src, std::size_t n_elems, std::uint8_t* lo, std::uint8_t* m2,
    std::uint8_t* se5) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 94, 92, 90, 88,
      86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42,
      40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i m3f = _mm512_set1_epi8(0x3F);
  const __m512i m03 = _mm512_set1_epi8(0x03);
  const __m512i mb0 = _mm512_set1_epi32(0x00000003);
  const __m512i mb1 = _mm512_set1_epi32(0x0000000C);
  const __m512i mb2 = _mm512_set1_epi32(0x00000030);
  const __m512i mb3 = _mm512_set1_epi32(0x000000C0);
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i l = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    _mm512_storeu_si512(lo + i, l);
    _mm512_storeu_si512(se5 + i, _mm512_and_si512(_mm512_srli_epi16(h, 2), m3f));
    const __m512i h2 = _mm512_and_si512(h, m03);
    const __m512i p = _mm512_or_si512(
        _mm512_or_si512(_mm512_and_si512(h2, mb0),
                        _mm512_and_si512(_mm512_srli_epi32(h2, 6), mb1)),
        _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(h2, 12), mb2),
                        _mm512_and_si512(_mm512_srli_epi32(h2, 18), mb3)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(m2 + i / 4U), _mm512_cvtepi32_epi8(p));
  }
  for (; i + 4U <= n_elems; i += 4U) {
    std::uint8_t pk = 0U;
    for (std::size_t k = 0U; k < 4U; ++k) {
      lo[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      se5[i + k] = static_cast<std::uint8_t>(h >> 2U);
      pk = static_cast<std::uint8_t>(pk | ((h & 0x03U) << (k * 2U)));
    }
    m2[i / 4U] = pk;
  }
}

template <bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_fp16_se5_avx512_impl(
    const std::uint8_t* lo, const std::uint8_t* m2, const std::uint8_t* se5, std::size_t n_elems,
    std::uint8_t* dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m03 = _mm512_set1_epi32(0x03);
  const __m512i mfc = _mm512_set1_epi8(static_cast<char>(0xFC));
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo + i);
    const __m512i s = _mm512_loadu_si512(se5 + i);
    const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2 + i / 4U));
    const __m512i c32 = _mm512_cvtepu8_epi32(c);
    const __m512i b0 = _mm512_and_si512(c32, m03);
    const __m512i b1 = _mm512_and_si512(_mm512_srli_epi32(c32, 2), m03);
    const __m512i b2 = _mm512_and_si512(_mm512_srli_epi32(c32, 4), m03);
    const __m512i b3 = _mm512_and_si512(_mm512_srli_epi32(c32, 6), m03);
    const __m512i mm = _mm512_or_si512(
        _mm512_or_si512(b0, _mm512_slli_epi32(b1, 8)),
        _mm512_or_si512(_mm512_slli_epi32(b2, 16), _mm512_slli_epi32(b3, 24)));
    const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(s, 2), mfc), mm);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  for (; i + 4U <= n_elems; i += 4U) {
    const std::uint8_t pk = m2[i / 4U];
    for (std::size_t k = 0U; k < 4U; ++k) {
      dst[(i + k) * 2U] = lo[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(
          (static_cast<std::uint32_t>(se5[i + k]) << 2U) | ((pk >> (k * 2U)) & 0x03U));
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_fp16_se5_avx512(
    const std::uint8_t* lo, const std::uint8_t* m2, const std::uint8_t* se5, std::size_t n_elems,
    std::uint8_t* dst, bool use_nt = false) noexcept {
  if (use_nt) {
    join_fp16_se5_avx512_impl<true>(lo, m2, se5, n_elems, dst);
    return;
  }
  join_fp16_se5_avx512_impl<false>(lo, m2, se5, n_elems, dst);
}

__attribute__((target("avx2"))) inline void split_fp32_avx2(const std::uint8_t* src,
                                                            std::size_t n_floats,
                                                            std::uint8_t* lo16, std::uint8_t* b2,
                                                            std::uint8_t* b3) noexcept {
  const __m256i shuf_lo16 = _mm256_setr_epi8(
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1, -1,
      -1, -1, -1, -1, -1, -1);
  const __m256i shuf_hi = _mm256_setr_epi8(
      2, 6, 10, 14, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, 2, 6, 10, 14, 3, 7, 11, 15, -1,
      -1, -1, -1, -1, -1, -1, -1);
  const __m256i idx_b23 = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  std::size_t i = 0U;
  for (; i + 16U <= n_floats; i += 16U) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 4U));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 4U + 32U));
    const __m256i l0p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v0, shuf_lo16), 0xD8);
    const __m256i l1p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v1, shuf_lo16), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo16 + i * 2U),
                        _mm256_permute2x128_si256(l0p, l1p, 0x20));
    const __m256i h0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v0, shuf_hi), 0xD8);
    const __m256i h1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v1, shuf_hi), 0xD8);
    const __m256i b23 =
        _mm256_permutevar8x32_epi32(_mm256_permute2x128_si256(h0, h1, 0x20), idx_b23);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b2 + i), _mm256_castsi256_si128(b23));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b3 + i), _mm256_extracti128_si256(b23, 1));
  }
  for (; i < n_floats; ++i) {
    lo16[i * 2U] = src[i * 4U];
    lo16[i * 2U + 1U] = src[i * 4U + 1U];
    b2[i] = src[i * 4U + 2U];
    b3[i] = src[i * 4U + 3U];
  }
}

__attribute__((target("avx2"))) inline void join_fp32_avx2(const std::uint8_t* lo16,
                                                           const std::uint8_t* b2,
                                                           const std::uint8_t* b3,
                                                           std::size_t n_floats,
                                                           std::uint8_t* dst) noexcept {
  std::size_t i = 0U;
  for (; i + 16U <= n_floats; i += 16U) {
    const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo16 + i * 2U));
    const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + i));
    const __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + i));
    const __m256i h = _mm256_set_m128i(_mm_unpackhi_epi8(x2, x3), _mm_unpacklo_epi8(x2, x3));
    const __m256i out0 = _mm256_unpacklo_epi16(l, h);
    const __m256i out1 = _mm256_unpackhi_epi16(l, h);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 4U),
                        _mm256_permute2x128_si256(out0, out1, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 4U + 32U),
                        _mm256_permute2x128_si256(out0, out1, 0x31));
  }
  for (; i < n_floats; ++i) {
    dst[i * 4U] = lo16[i * 2U];
    dst[i * 4U + 1U] = lo16[i * 2U + 1U];
    dst[i * 4U + 2U] = b2[i];
    dst[i * 4U + 3U] = b3[i];
  }
}

__attribute__((target("avx2"))) inline std::size_t fp32_pal4_encode_avx2(
    const std::uint8_t* __restrict src, std::size_t n_floats, const std::uint8_t sym_to_code[256],
    std::uint8_t* __restrict dst_lo16, std::uint8_t* __restrict dst_b2,
    std::uint8_t* __restrict dst_nib, std::uint8_t* __restrict esc_out) noexcept {
  const __m256i shuf_lo16 = _mm256_setr_epi8(
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1, -1,
      -1, -1, -1, -1, -1, -1);
  const __m256i shuf_hi = _mm256_setr_epi8(
      2, 6, 10, 14, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, 2, 6, 10, 14, 3, 7, 11, 15, -1,
      -1, -1, -1, -1, -1, -1, -1);
  const __m256i idx_b23 = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  alignas(16) std::uint8_t b3_tmp[16];
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i + 16U <= n_floats; i += 16U) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 4U));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 4U + 32U));
    const __m256i l0p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v0, shuf_lo16), 0xD8);
    const __m256i l1p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v1, shuf_lo16), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lo16 + i * 2U),
                        _mm256_permute2x128_si256(l0p, l1p, 0x20));
    const __m256i h0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v0, shuf_hi), 0xD8);
    const __m256i h1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v1, shuf_hi), 0xD8);
    const __m256i b23 =
        _mm256_permutevar8x32_epi32(_mm256_permute2x128_si256(h0, h1, 0x20), idx_b23);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_b2 + i), _mm256_castsi256_si128(b23));
    _mm_store_si128(reinterpret_cast<__m128i*>(b3_tmp), _mm256_extracti128_si256(b23, 1));
    std::uint64_t packed = 0U;
    for (std::size_t k = 0U; k < 8U; ++k) {
      const std::uint8_t s0 = b3_tmp[k * 2U];
      const std::uint8_t s1 = b3_tmp[k * 2U + 1U];
      const std::uint8_t c0 = sym_to_code[s0];
      const std::uint8_t c1 = sym_to_code[s1];
      if (__builtin_expect(c0 == 15U || c1 == 15U, 0)) {
        if (c0 == 15U) esc_out[esc_n++] = s0;
        if (c1 == 15U) esc_out[esc_n++] = s1;
      }
      packed |= static_cast<std::uint64_t>(static_cast<std::uint32_t>(c0) |
                                           (static_cast<std::uint32_t>(c1) << 4U))
                << (k * 8U);
    }
    std::memcpy(dst_nib + i / 2U, &packed, 8U);
  }
  return esc_n;
}

__attribute__((target("avx2"))) inline bool fp32_pal4_decode_avx2(
    const std::uint8_t* __restrict lo16, const std::uint8_t* __restrict b2,
    const std::uint8_t* __restrict nib, const std::uint8_t* __restrict esc_in,
    std::size_t esc_total, const std::uint8_t code_to_sym[16], std::size_t n_floats,
    std::uint8_t* __restrict dst) noexcept {
  const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m128i c15 = _mm_set1_epi8(15);
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i + 16U <= n_floats; i += 16U) {
    const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo16 + i * 2U));
    const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + i));
    const __m128i pk = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + i / 2U));
    const __m128i codes = _mm_unpacklo_epi8(_mm_and_si128(pk, mask0f),
                                            _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f));
    __m128i x3 = _mm_shuffle_epi8(lut128, codes);
    const unsigned em = static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(codes, c15)));
    if (__builtin_expect(em != 0U, 0)) {
      alignas(16) std::uint8_t b3_tmp[16];
      _mm_store_si128(reinterpret_cast<__m128i*>(b3_tmp), x3);
      unsigned m = em;
      while (m != 0U) {
        const unsigned bit = static_cast<unsigned>(__builtin_ctz(m));
        if (esc_n >= esc_total) return false;
        b3_tmp[bit] = esc_in[esc_n++];
        m &= m - 1U;
      }
      x3 = _mm_load_si128(reinterpret_cast<const __m128i*>(b3_tmp));
    }
    const __m256i h = _mm256_set_m128i(_mm_unpackhi_epi8(x2, x3), _mm_unpacklo_epi8(x2, x3));
    const __m256i out0 = _mm256_unpacklo_epi16(l, h);
    const __m256i out1 = _mm256_unpackhi_epi16(l, h);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 4U),
                        _mm256_permute2x128_si256(out0, out1, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 4U + 32U),
                        _mm256_permute2x128_si256(out0, out1, 0x31));
  }
  return esc_n == esc_total;
}

__attribute__((target("avx2"))) inline std::size_t u16_pal4_encode_avx2(
    const std::uint8_t* __restrict src, std::size_t n_elems, const std::uint8_t sym_to_code[256],
    std::uint8_t* __restrict dst_lo, std::uint8_t* __restrict dst_nib,
    std::uint8_t* __restrict esc_out) noexcept {
  const __m256i shuf = _mm256_setr_epi8(
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7,
      9, 11, 13, 15);
  alignas(16) std::uint8_t hi_tmp[16];
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i + 16U <= n_elems; i += 16U) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2U));
    const __m256i p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, shuf), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lo + i), _mm256_castsi256_si128(p));
    _mm_store_si128(reinterpret_cast<__m128i*>(hi_tmp), _mm256_extracti128_si256(p, 1));
    std::uint64_t packed = 0U;
    for (std::size_t k = 0U; k < 8U; ++k) {
      const std::uint8_t s0 = hi_tmp[k * 2U];
      const std::uint8_t s1 = hi_tmp[k * 2U + 1U];
      const std::uint8_t c0 = sym_to_code[s0];
      const std::uint8_t c1 = sym_to_code[s1];
      if (__builtin_expect(c0 == 15U || c1 == 15U, 0)) {
        if (c0 == 15U) esc_out[esc_n++] = s0;
        if (c1 == 15U) esc_out[esc_n++] = s1;
      }
      packed |= static_cast<std::uint64_t>(static_cast<std::uint32_t>(c0) |
                                           (static_cast<std::uint32_t>(c1) << 4U))
                << (k * 8U);
    }
    std::memcpy(dst_nib + i / 2U, &packed, 8U);
  }
  return esc_n;
}

__attribute__((target("avx2"))) inline bool u16_pal4_decode_avx2(
    const std::uint8_t* __restrict lo, const std::uint8_t* __restrict nib,
    const std::uint8_t* __restrict esc_in, std::size_t esc_total,
    const std::uint8_t code_to_sym[16], std::size_t n_elems,
    std::uint8_t* __restrict dst) noexcept {
  const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m128i c15 = _mm_set1_epi8(15);
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i + 16U <= n_elems; i += 16U) {
    const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
    const __m128i pk = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + i / 2U));
    const __m128i codes = _mm_unpacklo_epi8(_mm_and_si128(pk, mask0f),
                                            _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f));
    __m128i h = _mm_shuffle_epi8(lut128, codes);
    const unsigned em = static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(codes, c15)));
    if (__builtin_expect(em != 0U, 0)) {
      alignas(16) std::uint8_t hi_tmp[16];
      _mm_store_si128(reinterpret_cast<__m128i*>(hi_tmp), h);
      unsigned m = em;
      while (m != 0U) {
        const unsigned bit = static_cast<unsigned>(__builtin_ctz(m));
        if (esc_n >= esc_total) return false;
        hi_tmp[bit] = esc_in[esc_n++];
        m &= m - 1U;
      }
      h = _mm_load_si128(reinterpret_cast<const __m128i*>(hi_tmp));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 2U),
                        _mm256_set_m128i(_mm_unpackhi_epi8(l, h), _mm_unpacklo_epi8(l, h)));
  }
  return esc_n == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline std::size_t
fp32_pal4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                        const std::uint8_t sym_to_code[256], std::uint8_t* __restrict dst_lo16,
                        std::uint8_t* __restrict dst_b2, std::uint8_t* __restrict dst_nib,
                        std::uint8_t* __restrict esc_out) noexcept {
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_b2_0 = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78, 74, 70, 66,
      62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2);
  const __m512i idx_b3_0 = _mm512_add_epi8(idx_b2_0, _mm512_set1_epi8(1));
  const __m512i t0 = _mm512_loadu_si512(sym_to_code);
  const __m512i t1 = _mm512_loadu_si512(sym_to_code + 64);
  const __m512i t2 = _mm512_loadu_si512(sym_to_code + 128);
  const __m512i t3 = _mm512_loadu_si512(sym_to_code + 192);
  const __m512i m63 = _mm512_set1_epi8(0x3F);
  const __m512i c64 = _mm512_set1_epi8(64);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i ev_idx = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i od_idx = _mm512_add_epi8(ev_idx, _mm512_set1_epi8(1));
  std::size_t esc_n = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_floats; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
    _mm512_storeu_si512(dst_lo16 + i * 2U, _mm512_permutex2var_epi16(v0, idx_lo0, v1));
    _mm512_storeu_si512(dst_lo16 + i * 2U + 64U, _mm512_permutex2var_epi16(v2, idx_lo0, v3));
    const __m512i b2_lo = _mm512_permutex2var_epi8(v0, idx_b2_0, v1);
    const __m512i b2_hi = _mm512_permutex2var_epi8(v2, idx_b2_0, v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_b2 + i), _mm512_castsi512_si256(b2_lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_b2 + i + 32U),
                        _mm512_castsi512_si256(b2_hi));
    const __m512i b3_lo = _mm512_permutex2var_epi8(v0, idx_b3_0, v1);
    const __m512i b3_hi = _mm512_permutex2var_epi8(v2, idx_b3_0, v3);
    const __m512i b3 = _mm512_inserti64x4(b3_lo, _mm512_castsi512_si256(b3_hi), 1);
    const __m512i h_lo = _mm512_and_si512(b3, m63);
    const __m512i r0 = _mm512_permutexvar_epi8(h_lo, t0);
    const __m512i r1 = _mm512_permutexvar_epi8(h_lo, t1);
    const __m512i r2 = _mm512_permutexvar_epi8(h_lo, t2);
    const __m512i r3 = _mm512_permutexvar_epi8(h_lo, t3);
    const __mmask64 m_hi = _mm512_test_epi8_mask(b3, c64);
    const __mmask64 m_sg = _mm512_cmplt_epi8_mask(b3, zero);
    const __m512i codes = _mm512_mask_blend_epi8(
        m_sg, _mm512_mask_blend_epi8(m_hi, r0, r1), _mm512_mask_blend_epi8(m_hi, r2, r3));
    const __mmask64 em = _mm512_cmpeq_epi8_mask(codes, c15);
    const __m512i comp = _mm512_maskz_compress_epi8(em, b3);
    _mm512_storeu_si512(esc_out + esc_n, comp);
    esc_n += static_cast<std::size_t>(__builtin_popcountll(em));
    const __m512i ev = _mm512_permutexvar_epi8(ev_idx, codes);
    const __m512i od = _mm512_permutexvar_epi8(od_idx, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_nib + i / 2U),
                        _mm512_castsi512_si256(_mm512_or_si512(ev, _mm512_slli_epi16(od, 4))));
  }
  if (i < n_floats) {
    esc_n += fp32_pal4_encode_avx2(src + i * 4U, n_floats - i, sym_to_code, dst_lo16 + i * 2U,
                                   dst_b2 + i, dst_nib + i / 2U, esc_out + esc_n);
  }
  return esc_n;
}

template <bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
fp32_pal4_decode_avx512_impl(const std::uint8_t* __restrict lo16, const std::uint8_t* __restrict b2,
                             const std::uint8_t* __restrict nib,
                             const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                             const std::uint8_t code_to_sym[16], std::size_t n_floats,
                             std::uint8_t* __restrict dst) noexcept {
  const __m512i dlut =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym)));
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  std::size_t esc_n = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_floats; i += 64U) {
    const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nib + i / 2U));
    const __m512i pk_w = _mm512_cvtepu8_epi16(pk);
    const __m512i codes =
        _mm512_and_si512(_mm512_or_si512(pk_w, _mm512_slli_epi16(pk_w, 4)), m0f);
    __m512i b3 = _mm512_shuffle_epi8(dlut, codes);
    const __mmask64 em = _mm512_cmpeq_epi8_mask(codes, c15);
    if (em != 0U) {
      const std::size_t cnt = static_cast<std::size_t>(__builtin_popcountll(em));
      const std::size_t rem = esc_total - esc_n;
      if (cnt > rem) return false;
      __m512i ev = _mm512_setzero_si512();
      if (cnt <= 8U && rem >= 8U) {
        std::uint64_t w = 0U;
        std::memcpy(&w, esc_in + esc_n, 8U);
        ev = _mm512_castsi128_si512(_mm_cvtsi64_si128(static_cast<long long>(w)));
      } else if (rem >= 64U) {
        ev = _mm512_loadu_si512(esc_in + esc_n);
      } else {
        alignas(64) std::uint8_t tmp[64]{};
        std::memcpy(tmp, esc_in + esc_n, cnt);
        ev = _mm512_load_si512(tmp);
      }
      b3 = _mm512_mask_expand_epi8(b3, em, ev);
      esc_n += cnt;
    }
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  if (i < n_floats) {
    return fp32_pal4_decode_avx2(lo16 + i * 2U, b2 + i, nib + i / 2U, esc_in + esc_n,
                                 esc_total - esc_n, code_to_sym, n_floats - i, dst + i * 4U);
  }
  return esc_n == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
fp32_pal4_decode_avx512(const std::uint8_t* __restrict lo16, const std::uint8_t* __restrict b2,
                        const std::uint8_t* __restrict nib, const std::uint8_t* __restrict esc_in,
                        std::size_t esc_total, const std::uint8_t code_to_sym[16],
                        std::size_t n_floats, std::uint8_t* __restrict dst,
                        bool use_nt = false) noexcept {
  if (use_nt) {
    return fp32_pal4_decode_avx512_impl<true>(lo16, b2, nib, esc_in, esc_total, code_to_sym,
                                              n_floats, dst);
  }
  return fp32_pal4_decode_avx512_impl<false>(lo16, b2, nib, esc_in, esc_total, code_to_sym,
                                             n_floats, dst);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline std::size_t
u16_pal4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                       const std::uint8_t sym_to_code[256], std::uint8_t* __restrict dst_lo,
                       std::uint8_t* __restrict dst_nib,
                       std::uint8_t* __restrict esc_out) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i t0 = _mm512_loadu_si512(sym_to_code);
  const __m512i t1 = _mm512_loadu_si512(sym_to_code + 64);
  const __m512i t2 = _mm512_loadu_si512(sym_to_code + 128);
  const __m512i t3 = _mm512_loadu_si512(sym_to_code + 192);
  const __m512i m63 = _mm512_set1_epi8(0x3F);
  const __m512i c64 = _mm512_set1_epi8(64);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i ev_idx = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i od_idx = _mm512_add_epi8(ev_idx, _mm512_set1_epi8(1));
  std::size_t esc_n = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i l = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    _mm512_storeu_si512(dst_lo + i, l);
    const __m512i h_lo = _mm512_and_si512(h, m63);
    const __m512i r0 = _mm512_permutexvar_epi8(h_lo, t0);
    const __m512i r1 = _mm512_permutexvar_epi8(h_lo, t1);
    const __m512i r2 = _mm512_permutexvar_epi8(h_lo, t2);
    const __m512i r3 = _mm512_permutexvar_epi8(h_lo, t3);
    const __mmask64 m_hi = _mm512_test_epi8_mask(h, c64);
    const __mmask64 m_sg = _mm512_cmplt_epi8_mask(h, zero);
    const __m512i codes = _mm512_mask_blend_epi8(
        m_sg, _mm512_mask_blend_epi8(m_hi, r0, r1), _mm512_mask_blend_epi8(m_hi, r2, r3));
    const __mmask64 em = _mm512_cmpeq_epi8_mask(codes, c15);
    const __m512i comp = _mm512_maskz_compress_epi8(em, h);
    _mm512_storeu_si512(esc_out + esc_n, comp);
    esc_n += static_cast<std::size_t>(__builtin_popcountll(em));
    const __m512i ev = _mm512_permutexvar_epi8(ev_idx, codes);
    const __m512i od = _mm512_permutexvar_epi8(od_idx, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_nib + i / 2U),
                        _mm512_castsi512_si256(_mm512_or_si512(ev, _mm512_slli_epi16(od, 4))));
  }
  if (i < n_elems) {
    esc_n += u16_pal4_encode_avx2(src + i * 2U, n_elems - i, sym_to_code, dst_lo + i,
                                  dst_nib + i / 2U, esc_out + esc_n);
  }
  return esc_n;
}

template <bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
u16_pal4_decode_avx512_impl(const std::uint8_t* __restrict lo, const std::uint8_t* __restrict nib,
                            const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                            const std::uint8_t code_to_sym[16], std::size_t n_elems,
                            std::uint8_t* __restrict dst) noexcept {
  const __m512i dlut =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym)));
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  std::size_t esc_n = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo + i);
    const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nib + i / 2U));
    const __m512i pk_w = _mm512_cvtepu8_epi16(pk);
    const __m512i codes =
        _mm512_and_si512(_mm512_or_si512(pk_w, _mm512_slli_epi16(pk_w, 4)), m0f);
    __m512i h = _mm512_shuffle_epi8(dlut, codes);
    const __mmask64 em = _mm512_cmpeq_epi8_mask(codes, c15);
    if (em != 0U) {
      const std::size_t cnt = static_cast<std::size_t>(__builtin_popcountll(em));
      const std::size_t rem = esc_total - esc_n;
      if (cnt > rem) return false;
      __m512i ev = _mm512_setzero_si512();
      if (cnt <= 8U && rem >= 8U) {
        std::uint64_t w = 0U;
        std::memcpy(&w, esc_in + esc_n, 8U);
        ev = _mm512_castsi128_si512(_mm_cvtsi64_si128(static_cast<long long>(w)));
      } else if (rem >= 64U) {
        ev = _mm512_loadu_si512(esc_in + esc_n);
      } else {
        alignas(64) std::uint8_t tmp[64]{};
        std::memcpy(tmp, esc_in + esc_n, cnt);
        ev = _mm512_load_si512(tmp);
      }
      h = _mm512_mask_expand_epi8(h, em, ev);
      esc_n += cnt;
    }
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  if (i < n_elems) {
    return u16_pal4_decode_avx2(lo + i, nib + i / 2U, esc_in + esc_n, esc_total - esc_n,
                                code_to_sym, n_elems - i, dst + i * 2U);
  }
  return esc_n == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
u16_pal4_decode_avx512(const std::uint8_t* __restrict lo, const std::uint8_t* __restrict nib,
                       const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                       const std::uint8_t code_to_sym[16], std::size_t n_elems,
                       std::uint8_t* __restrict dst, bool use_nt = false) noexcept {
  if (use_nt) {
    return u16_pal4_decode_avx512_impl<true>(lo, nib, esc_in, esc_total, code_to_sym, n_elems, dst);
  }
  return u16_pal4_decode_avx512_impl<false>(lo, nib, esc_in, esc_total, code_to_sym, n_elems, dst);
}

__attribute__((target("bmi2"))) inline std::uint64_t get_bits_bmi2(const std::uint8_t* in,
                                                                   unsigned bit,
                                                                   unsigned n) noexcept {
  if (n == 0U) return 0U;
  const unsigned bi = bit >> 3U;
  const unsigned bo = bit & 7U;
  std::uint64_t w = 0U;
  std::memcpy(&w, in + bi, 8U);
  std::uint64_t r = w >> bo;
  if (__builtin_expect(bo + n > 64U, 0)) {
    r |= static_cast<std::uint64_t>(in[bi + 8U]) << (64U - bo);
  }
  return _bzhi_u64(r, n);
}

inline unsigned pack_masks3(const std::uint64_t m[4], const unsigned c[4],
                            std::uint8_t* out) noexcept {
  const unsigned b2 = c[0] + c[1];
  const unsigned tot = b2 + c[2];
  unsigned __int128 lo = static_cast<unsigned __int128>(m[1]) |
                         (static_cast<unsigned __int128>(m[2]) << c[0]);
  std::uint64_t hi = 0U;
  if (__builtin_expect(b2 < 128U, 1)) {
    lo |= static_cast<unsigned __int128>(m[3]) << b2;
    hi = (b2 > 64U) ? (m[3] >> (128U - b2)) : 0U;
  } else {
    hi = m[3];
  }
  std::memcpy(out, &lo, 16U);
  std::memcpy(out + 16U, &hi, 8U);
  return (tot + 7U) >> 3U;
}

__attribute__((target("bmi2"))) inline unsigned unpack_masks3_bmi2(const std::uint8_t* in,
                                                                   unsigned c0, std::uint64_t m[4],
                                                                   unsigned c[4]) noexcept {
  std::uint64_t w0 = 0U, w1 = 0U, w2 = 0U;
  std::memcpy(&w0, in, 8U);
  std::memcpy(&w1, in + 8U, 8U);
  std::memcpy(&w2, in + 16U, 8U);
  const unsigned __int128 w01 =
      static_cast<unsigned __int128>(w0) | (static_cast<unsigned __int128>(w1) << 64U);
  c[0] = c0;
  m[1] = _bzhi_u64(w0, c0);
  c[1] = static_cast<unsigned>(__builtin_popcountll(m[1]));
  m[2] = _bzhi_u64(static_cast<std::uint64_t>(w01 >> c0), c[1]);
  c[2] = static_cast<unsigned>(__builtin_popcountll(m[2]));
  const unsigned b2 = c0 + c[1];
  if (__builtin_expect(b2 <= 64U, 1)) {
    m[3] = _bzhi_u64(static_cast<std::uint64_t>(w01 >> b2), c[2]);
  } else {
    const unsigned __int128 w12 =
        static_cast<unsigned __int128>(w1) | (static_cast<unsigned __int128>(w2) << 64U);
    m[3] = _bzhi_u64(static_cast<std::uint64_t>(w12 >> (b2 - 64U)), c[2]);
  }
  c[3] = static_cast<unsigned>(__builtin_popcountll(m[3]));
  return (b2 + c[2] + 7U) >> 3U;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
fp32_cas4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                        const std::uint8_t top[4], std::uint8_t* __restrict lo16,
                        std::uint8_t* __restrict b2, std::uint8_t* __restrict sgn_out,
                        std::uint32_t& sign_mode, std::uint8_t* __restrict m0_out,
                        std::uint8_t* __restrict aux_out, std::size_t& aux_sz,
                        std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                        ZmmNtStreamer* lo_nt = nullptr) noexcept {
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_b2_0 = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78, 74, 70, 66,
      62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2);
  const __m512i idx_b3_0 = _mm512_add_epi8(idx_b2_0, _mm512_set1_epi8(1));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  std::uint8_t* aux_p = aux_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);
    if (lo_nt != nullptr) {
      lo_nt->push(l0);
      lo_nt->push(l1);
    } else {
      _mm512_storeu_si512(lo16 + i * 2U, l0);
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);
    }
    const __m512i b2_lo = _mm512_permutex2var_epi8(v0, idx_b2_0, v1);
    const __m512i b2_hi = _mm512_permutex2var_epi8(v2, idx_b2_0, v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i), _mm512_castsi512_si256(b2_lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i + 32U), _mm512_castsi512_si256(b2_hi));
    const __m512i b3_lo = _mm512_permutex2var_epi8(v0, idx_b3_0, v1);
    const __m512i b3_hi = _mm512_permutex2var_epi8(v2, idx_b3_0, v3);
    const __m512i b3 = _mm512_inserti64x4(b3_lo, _mm512_castsi512_si256(b3_hi), 1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(b3));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    __m512i r = _mm512_and_si512(b3, m7f);
    const std::uint64_t nm0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve0));
    const std::uint64_t nm1 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve1));
    const std::uint64_t nm2 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve2));
    const std::uint64_t nm3 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve3));
    const std::uint64_t s1 = nm0;
    const std::uint64_t s2 = s1 & nm1;
    const std::uint64_t s3 = s2 & nm2;
    const std::uint64_t s4 = s3 & nm3;
    std::uint64_t m[4]{nm0, _pext_u64(nm1, s1), _pext_u64(nm2, s2), _pext_u64(nm3, s3)};
    unsigned c[4]{
        static_cast<unsigned>(__builtin_popcountll(m[0])),
        static_cast<unsigned>(__builtin_popcountll(m[1])),
        static_cast<unsigned>(__builtin_popcountll(m[2])),
        static_cast<unsigned>(__builtin_popcountll(m[3])),
    };
    std::memcpy(m0_out + (i >> 3U), &m[0], 8U);
    aux_p += pack_masks3(m, c, aux_p);
    if (__builtin_expect(s4 != 0U, 0)) {
      _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(s4, r));
      en += c[3];
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  aux_sz = static_cast<std::size_t>(aux_p - aux_out);
  esc_n = en;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_cas4_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                             const std::uint8_t* __restrict b2,
                             const std::uint8_t* __restrict sgn_in,
                             const std::uint8_t* __restrict m0_in,
                             const std::uint8_t* __restrict aux_in, std::size_t aux_sz,
                             const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                             const std::uint8_t top[4], std::size_t n_floats,
                             std::uint8_t* __restrict dst) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const std::uint8_t* aux_p = aux_in;
  const std::uint8_t* const aux_end = aux_in + aux_sz;
  const std::uint8_t* const aux_fast = (aux_sz >= 24U) ? (aux_end - 24U) : aux_in;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (aux_sz >= 24U) {
    for (; i + 64U <= n_floats && aux_p <= aux_fast; i += 64U) {
      std::uint64_t m[4]{};
      unsigned c[4]{};
      std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
      const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
      aux_p += unpack_masks3_bmi2(aux_p, c0, m, c);
      const std::uint64_t s1 = m[0];
      const std::uint64_t s2 = _pdep_u64(m[1], s1);
      const std::uint64_t s3 = _pdep_u64(m[2], s2);
      const std::uint64_t s4 = _pdep_u64(m[3], s3);
      __m512i ae = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
      ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s2), ve2);
      ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s3), ve3);
      if (__builtin_expect(c[3] != 0U, 0)) {
        const std::size_t rem_esc = esc_total - en;
        __m512i ev = _mm512_setzero_si512();
        if (__builtin_expect(rem_esc >= 64U, 1)) {
          ev = _mm512_loadu_si512(esc_in + en);
        } else {
          if (c[3] > rem_esc) return false;
          alignas(64) std::uint8_t etmp[64]{};
          std::memcpy(etmp, esc_in + en, c[3]);
          ev = _mm512_load_si512(etmp);
        }
        en += c[3];
        ae = _mm512_mask_expand_epi8(ae, static_cast<__mmask64>(s4), ev);
      }
      __m512i b3 = ae;
      if constexpr (kSignMode == kSignModeMixed) {
        std::uint64_t sm = 0U;
        std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
        b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
      } else if constexpr (kSignMode == kSignModeAllNeg) {
        b3 = _mm512_or_si512(ae, m80);
      }
      const __m512i x2 = _mm512_loadu_si512(b2 + i);
      const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
      const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
      const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
      const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
      const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
      const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
      const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
      const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
      store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
      store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
      const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
      const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
      store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
      store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
    }
  }
  for (; i + 64U <= n_floats; i += 64U) {
    std::uint64_t m[4]{};
    unsigned c[4]{};
    std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
    const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
    const std::size_t rem_aux = static_cast<std::size_t>(aux_end - aux_p);
    unsigned used = 0U;
    if (__builtin_expect(rem_aux >= 24U, 1)) {
      used = unpack_masks3_bmi2(aux_p, c0, m, c);
    } else {
      std::uint8_t atmp[32]{};
      if (rem_aux > 0U) std::memcpy(atmp, aux_p, rem_aux);
      used = unpack_masks3_bmi2(atmp, c0, m, c);
      if (used > rem_aux) return false;
    }
    aux_p += used;
    const std::uint64_t s1 = m[0];
    const std::uint64_t s2 = _pdep_u64(m[1], s1);
    const std::uint64_t s3 = _pdep_u64(m[2], s2);
    const std::uint64_t s4 = _pdep_u64(m[3], s3);
    __m512i ae = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
    ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s2), ve2);
    ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s3), ve3);
    if (__builtin_expect(c[3] != 0U, 0)) {
      const std::size_t rem_esc = esc_total - en;
      __m512i ev = _mm512_setzero_si512();
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        ev = _mm512_loadu_si512(esc_in + en);
      } else {
        if (c[3] > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, c[3]);
        ev = _mm512_load_si512(etmp);
      }
      en += c[3];
      ae = _mm512_mask_expand_epi8(ae, static_cast<__mmask64>(s4), ev);
    }
    __m512i b3 = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_or_si512(ae, m80);
    }
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  return aux_p == aux_end && en == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_cas4_decode_avx512(const std::uint8_t* __restrict lo16, const std::uint8_t* __restrict b2,
                        const std::uint8_t* __restrict sgn_in, std::uint32_t sign_mode,
                        const std::uint8_t* __restrict m0_in, const std::uint8_t* __restrict aux_in,
                        std::size_t aux_sz, const std::uint8_t* __restrict esc_in,
                        std::size_t esc_total, const std::uint8_t top[4], std::size_t n_floats,
                        std::uint8_t* __restrict dst, bool use_nt = false) noexcept {
  if (sign_mode == kSignModeMixed) {
    return use_nt ? fp32_cas4_decode_avx512_impl<kSignModeMixed, true>(
                        lo16, b2, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_floats, dst)
                  : fp32_cas4_decode_avx512_impl<kSignModeMixed, false>(
                        lo16, b2, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_floats, dst);
  }
  if (sign_mode == kSignModeAllPos) {
    return use_nt ? fp32_cas4_decode_avx512_impl<kSignModeAllPos, true>(
                        lo16, b2, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_floats, dst)
                  : fp32_cas4_decode_avx512_impl<kSignModeAllPos, false>(
                        lo16, b2, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_floats, dst);
  }
  return use_nt ? fp32_cas4_decode_avx512_impl<kSignModeAllNeg, true>(
                      lo16, b2, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_floats, dst)
                : fp32_cas4_decode_avx512_impl<kSignModeAllNeg, false>(
                      lo16, b2, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_floats, dst);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
u16_cas4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                       const std::uint8_t top[4], std::uint8_t* __restrict lo,
                       std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                       std::uint8_t* __restrict m0_out, std::uint8_t* __restrict aux_out,
                       std::size_t& aux_sz, std::uint8_t* __restrict esc_out,
                       std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  std::uint8_t* aux_p = aux_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    if (lo_nt != nullptr) {
      lo_nt->push(lv);
    } else {
      _mm512_storeu_si512(lo + i, lv);
    }
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    __m512i r = _mm512_and_si512(h, m7f);
    const std::uint64_t nm0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve0));
    const std::uint64_t nm1 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve1));
    const std::uint64_t nm2 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve2));
    const std::uint64_t nm3 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(r, ve3));
    const std::uint64_t s1 = nm0;
    const std::uint64_t s2 = s1 & nm1;
    const std::uint64_t s3 = s2 & nm2;
    const std::uint64_t s4 = s3 & nm3;
    std::uint64_t m[4]{nm0, _pext_u64(nm1, s1), _pext_u64(nm2, s2), _pext_u64(nm3, s3)};
    unsigned c[4]{
        static_cast<unsigned>(__builtin_popcountll(m[0])),
        static_cast<unsigned>(__builtin_popcountll(m[1])),
        static_cast<unsigned>(__builtin_popcountll(m[2])),
        static_cast<unsigned>(__builtin_popcountll(m[3])),
    };
    std::memcpy(m0_out + (i >> 3U), &m[0], 8U);
    aux_p += pack_masks3(m, c, aux_p);
    if (__builtin_expect(s4 != 0U, 0)) {
      _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(s4, r));
      en += c[3];
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  aux_sz = static_cast<std::size_t>(aux_p - aux_out);
  esc_n = en;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_cas4_decode_avx512_impl(const std::uint8_t* __restrict lo,
                            const std::uint8_t* __restrict sgn_in,
                            const std::uint8_t* __restrict m0_in,
                            const std::uint8_t* __restrict aux_in, std::size_t aux_sz,
                            const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                            const std::uint8_t top[4], std::size_t n_elems,
                            std::uint8_t* __restrict dst) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const std::uint8_t* aux_p = aux_in;
  const std::uint8_t* const aux_end = aux_in + aux_sz;
  const std::uint8_t* const aux_fast = (aux_sz >= 24U) ? (aux_end - 24U) : aux_in;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (aux_sz >= 24U) {
    for (; i + 64U <= n_elems && aux_p <= aux_fast; i += 64U) {
      std::uint64_t m[4]{};
      unsigned c[4]{};
      std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
      const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
      aux_p += unpack_masks3_bmi2(aux_p, c0, m, c);
      const std::uint64_t s1 = m[0];
      const std::uint64_t s2 = _pdep_u64(m[1], s1);
      const std::uint64_t s3 = _pdep_u64(m[2], s2);
      const std::uint64_t s4 = _pdep_u64(m[3], s3);
      __m512i ae = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
      ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s2), ve2);
      ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s3), ve3);
      if (__builtin_expect(c[3] != 0U, 0)) {
        const std::size_t rem_esc = esc_total - en;
        __m512i ev = _mm512_setzero_si512();
        if (__builtin_expect(rem_esc >= 64U, 1)) {
          ev = _mm512_loadu_si512(esc_in + en);
        } else {
          if (c[3] > rem_esc) return false;
          alignas(64) std::uint8_t etmp[64]{};
          std::memcpy(etmp, esc_in + en, c[3]);
          ev = _mm512_load_si512(etmp);
        }
        en += c[3];
        ae = _mm512_mask_expand_epi8(ae, static_cast<__mmask64>(s4), ev);
      }
      __m512i h = ae;
      if constexpr (kSignMode == kSignModeMixed) {
        std::uint64_t sm = 0U;
        std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
        h = _mm512_mask_add_epi8(ae, sm, ae, m80);
      } else if constexpr (kSignMode == kSignModeAllNeg) {
        h = _mm512_or_si512(ae, m80);
      }
      const __m512i l = _mm512_loadu_si512(lo + i);
      const __m512i u0 = _mm512_unpacklo_epi8(l, h);
      const __m512i u1 = _mm512_unpackhi_epi8(l, h);
      store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
      store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    std::uint64_t m[4]{};
    unsigned c[4]{};
    std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
    const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
    const std::size_t rem_aux = static_cast<std::size_t>(aux_end - aux_p);
    unsigned used = 0U;
    if (__builtin_expect(rem_aux >= 24U, 1)) {
      used = unpack_masks3_bmi2(aux_p, c0, m, c);
    } else {
      std::uint8_t atmp[32]{};
      if (rem_aux > 0U) std::memcpy(atmp, aux_p, rem_aux);
      used = unpack_masks3_bmi2(atmp, c0, m, c);
      if (used > rem_aux) return false;
    }
    aux_p += used;
    const std::uint64_t s1 = m[0];
    const std::uint64_t s2 = _pdep_u64(m[1], s1);
    const std::uint64_t s3 = _pdep_u64(m[2], s2);
    const std::uint64_t s4 = _pdep_u64(m[3], s3);
    __m512i ae = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
    ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s2), ve2);
    ae = _mm512_mask_mov_epi8(ae, static_cast<__mmask64>(s3), ve3);
    if (__builtin_expect(c[3] != 0U, 0)) {
      const std::size_t rem_esc = esc_total - en;
      __m512i ev = _mm512_setzero_si512();
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        ev = _mm512_loadu_si512(esc_in + en);
      } else {
        if (c[3] > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, c[3]);
        ev = _mm512_load_si512(etmp);
      }
      en += c[3];
      ae = _mm512_mask_expand_epi8(ae, static_cast<__mmask64>(s4), ev);
    }
    __m512i h = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      h = _mm512_mask_add_epi8(ae, sm, ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(ae, m80);
    }
    const __m512i l = _mm512_loadu_si512(lo + i);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return aux_p == aux_end && en == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_cas4_decode_avx512(const std::uint8_t* __restrict lo, const std::uint8_t* __restrict sgn_in,
                       std::uint32_t sign_mode, const std::uint8_t* __restrict m0_in,
                       const std::uint8_t* __restrict aux_in, std::size_t aux_sz,
                       const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                       const std::uint8_t top[4], std::size_t n_elems,
                       std::uint8_t* __restrict dst, bool use_nt = false) noexcept {
  if (sign_mode == kSignModeMixed) {
    return use_nt ? u16_cas4_decode_avx512_impl<kSignModeMixed, true>(
                        lo, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_elems, dst)
                  : u16_cas4_decode_avx512_impl<kSignModeMixed, false>(
                        lo, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_elems, dst);
  }
  if (sign_mode == kSignModeAllPos) {
    return use_nt ? u16_cas4_decode_avx512_impl<kSignModeAllPos, true>(
                        lo, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_elems, dst)
                  : u16_cas4_decode_avx512_impl<kSignModeAllPos, false>(
                        lo, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_elems, dst);
  }
  return use_nt ? u16_cas4_decode_avx512_impl<kSignModeAllNeg, true>(
                      lo, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_elems, dst)
                : u16_cas4_decode_avx512_impl<kSignModeAllNeg, false>(
                      lo, sgn_in, m0_in, aux_in, aux_sz, esc_in, esc_total, top, n_elems, dst);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
se5_s22_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                      const std::uint8_t enc_lut64[64], std::uint8_t* __restrict lo_out,
                      std::uint8_t* __restrict m2_out, std::uint8_t* __restrict b2_out,
                      std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                      std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                      std::uint8_t* __restrict esc_out, std::size_t& esc_n) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut = _mm512_loadu_si512(enc_lut64);
  const __m512i m1f = _mm512_set1_epi8(0x1F);
  const __m512i m03 = _mm512_set1_epi8(0x03);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c6 = _mm512_set1_epi8(6);
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    _mm512_storeu_si512(lo_out + i, _mm512_permutex2var_epi8(v0, idx_lo, v1));
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const __m512i se5 = _mm512_srli_epi16(h, 2);
    const __m512i h2 = _mm512_and_si512(h, m03);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(m2_out + i / 4U), pack2b_avx512(h2));
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(se5, m1f);
    const __m512i rank = _mm512_permutexvar_epi8(ae, lut);
    const __m512i base = _mm512_min_epu8(rank, c3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b2_out + i / 4U), pack2b_avx512(base));
    const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
    if (mt != 0U) {
      const unsigned ct = static_cast<unsigned>(__builtin_popcountll(mt));
      const __m512i rt =
          _mm512_and_si512(_mm512_sub_epi8(_mm512_maskz_compress_epi8(mt, rank), c3), m03);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t2p), pack2b_avx512(rt));
      t2p += (ct + 3U) >> 2U;
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c6);
      if (me != 0U) {
        _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(me, ae));
        en += static_cast<std::size_t>(__builtin_popcountll(me));
      }
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
fp32_s24_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                       const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo16,
                       std::uint8_t* __restrict b2, std::uint8_t* __restrict b2_t1,
                       std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                       std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                       std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                       ZmmNtStreamer* lo_nt = nullptr) noexcept {
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_b2_0 = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78, 74, 70, 66,
      62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2);
  const __m512i idx_b3_0 = _mm512_add_epi8(idx_b2_0, _mm512_set1_epi8(1));
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c18 = _mm512_set1_epi8(18);
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);
    if (lo_nt != nullptr) {
      lo_nt->push(l0);
      lo_nt->push(l1);
    } else {
      _mm512_storeu_si512(lo16 + i * 2U, l0);
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);
    }
    const __m512i b2_lo = _mm512_permutex2var_epi8(v0, idx_b2_0, v1);
    const __m512i b2_hi = _mm512_permutex2var_epi8(v2, idx_b2_0, v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i), _mm512_castsi512_si256(b2_lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i + 32U), _mm512_castsi512_si256(b2_hi));
    const __m512i b3_lo = _mm512_permutex2var_epi8(v0, idx_b3_0, v1);
    const __m512i b3_hi = _mm512_permutex2var_epi8(v2, idx_b3_0, v3);
    const __m512i b3 = _mm512_inserti64x4(b3_lo, _mm512_castsi512_si256(b3_hi), 1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(b3));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(b3, m7f);
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);
    const __m512i base = _mm512_min_epu8(rank, c3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b2_t1 + i / 4U), pack2b_avx512(base));
    const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
    if (mt != 0U) {
      const unsigned ct = static_cast<unsigned>(__builtin_popcountll(mt));
      const __m512i rt = _mm512_sub_epi8(_mm512_maskz_compress_epi8(mt, rank), c3);
      const __m512i pk16 = _mm512_or_si512(rt, _mm512_srli_epi16(rt, 4));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk16));
      t2p += (ct + 1U) >> 1U;
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c18);
      if (me != 0U) {
        _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(me, ae));
        en += static_cast<std::size_t>(__builtin_popcountll(me));
      }
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
fp32_s24_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                            const std::uint8_t* __restrict b2,
                            const std::uint8_t* __restrict b2_t1,
                            const std::uint8_t* __restrict sgn_in,
                            const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                            const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                            const std::uint8_t dec_lut64[64], std::size_t n_floats,
                            std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m0f16 = _mm512_set1_epi16(0x000F);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c18 = _mm512_set1_epi8(18);
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (t2_sz >= 32U) {
    const std::uint8_t* const t2_fast = t2_end - 32U;
    for (; i + 64U <= n_floats && t2p <= t2_fast; i += 64U) {
      const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_t1 + i / 4U));
      const __m512i base = unpack2b_avx512(cb);
      const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
      const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      t2p += (static_cast<unsigned>(__builtin_popcountll(mt)) + 1U) >> 1U;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i t2_u = _mm512_and_si512(
          _mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), _mm512_set1_epi16(0x0F0F));
      const __m512i rank = _mm512_mask_expand_epi8(base, mt, _mm512_add_epi8(t2_u, c3));
      __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c18);
      const std::size_t rem_esc = esc_total - en;
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        const __m512i ev = _mm512_loadu_si512(esc_in + en);
        en += static_cast<std::size_t>(__builtin_popcountll(me));
        ae = _mm512_mask_expand_epi8(ae, me, ev);
      } else if (__builtin_expect(me != 0U, 0)) {
        const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
        if (ce > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, ce);
        en += ce;
        ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
      }
      __m512i b3 = ae;
      if constexpr (kSignMode == kSignModeMixed) {
        std::uint64_t sm = 0U;
        std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
        b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
      } else if constexpr (kSignMode == kSignModeAllNeg) {
        b3 = _mm512_or_si512(ae, m80);
      }
      const __m512i x2 = _mm512_loadu_si512(b2 + i);
      const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
      const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
      const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
      const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
      const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
      const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
      const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
      const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
      store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
      store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
      const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
      const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
      store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
      store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
    }
  }
  for (; i + 64U <= n_floats; i += 64U) {
    const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_t1 + i / 4U));
    const __m512i base = unpack2b_avx512(cb);
    const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
    const unsigned ct = static_cast<unsigned>(__builtin_popcountll(mt));
    const std::size_t need_t2 = (ct + 1U) >> 1U;
    const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
    __m256i tr;
    if (__builtin_expect(rem_t2 >= 32U, 1)) {
      tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
    } else {
      if (need_t2 > rem_t2) return false;
      std::uint8_t ttmp[32]{};
      if (rem_t2 > 0U) std::memcpy(ttmp, t2p, rem_t2);
      tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ttmp));
    }
    t2p += need_t2;
    const __m512i t16 = _mm512_cvtepu8_epi16(tr);
    const __m512i t2_u = _mm512_or_si512(_mm512_and_si512(t16, m0f16),
                                         _mm512_slli_epi16(_mm512_srli_epi16(t16, 4), 8));
    const __m512i rank = _mm512_mask_expand_epi8(base, mt, _mm512_add_epi8(t2_u, c3));
    __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
    const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c18);
    if (me != 0U) {
      const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
      const std::size_t rem_esc = esc_total - en;
      __m512i ev = _mm512_setzero_si512();
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        ev = _mm512_loadu_si512(esc_in + en);
      } else {
        if (ce > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, ce);
        ev = _mm512_load_si512(etmp);
      }
      en += ce;
      ae = _mm512_mask_expand_epi8(ae, me, ev);
    }
    __m512i b3 = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_or_si512(ae, m80);
    }
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  return t2p == t2_end && en == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
fp32_s24_decode_avx512(const std::uint8_t* __restrict lo16, const std::uint8_t* __restrict b2,
                       const std::uint8_t* __restrict b2_t1, const std::uint8_t* __restrict sgn_in,
                       std::uint32_t sign_mode, const std::uint8_t* __restrict t2_in,
                       std::size_t t2_sz, const std::uint8_t* __restrict esc_in,
                       std::size_t esc_total, const std::uint8_t dec_lut64[64],
                       std::size_t n_floats, std::uint8_t* __restrict dst,
                       bool use_nt = false) noexcept {
  if (sign_mode == kSignModeMixed) {
    return use_nt ? fp32_s24_decode_avx512_impl<kSignModeMixed, true>(
                        lo16, b2, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                  : fp32_s24_decode_avx512_impl<kSignModeMixed, false>(
                        lo16, b2, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
  }
  if (sign_mode == kSignModeAllPos) {
    return use_nt ? fp32_s24_decode_avx512_impl<kSignModeAllPos, true>(
                        lo16, b2, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                  : fp32_s24_decode_avx512_impl<kSignModeAllPos, false>(
                        lo16, b2, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
  }
  return use_nt ? fp32_s24_decode_avx512_impl<kSignModeAllNeg, true>(
                      lo16, b2, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                : fp32_s24_decode_avx512_impl<kSignModeAllNeg, false>(
                      lo16, b2, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_s24_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                      const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo_out,
                      std::uint8_t* __restrict b2_t1, std::uint8_t* __restrict sgn_out,
                      std::uint32_t& sign_mode, std::uint8_t* __restrict t2_out,
                      std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                      std::size_t& esc_n) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c18 = _mm512_set1_epi8(18);
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    _mm512_storeu_si512(lo_out + i, _mm512_permutex2var_epi8(v0, idx_lo, v1));
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(h, m7f);
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);
    const __m512i base = _mm512_min_epu8(rank, c3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b2_t1 + i / 4U), pack2b_avx512(base));
    const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
    if (mt != 0U) {
      const unsigned ct = static_cast<unsigned>(__builtin_popcountll(mt));
      const __m512i rt = _mm512_sub_epi8(_mm512_maskz_compress_epi8(mt, rank), c3);
      const __m512i pk16 = _mm512_or_si512(rt, _mm512_srli_epi16(rt, 4));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk16));
      t2p += (ct + 1U) >> 1U;
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c18);
      if (me != 0U) {
        _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(me, ae));
        en += static_cast<std::size_t>(__builtin_popcountll(me));
      }
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
u16_s24_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                           const std::uint8_t* __restrict b2_t1,
                           const std::uint8_t* __restrict sgn_in,
                           const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                           const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                           const std::uint8_t dec_lut64[64], std::size_t n_elems,
                           std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m0f16 = _mm512_set1_epi16(0x000F);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c18 = _mm512_set1_epi8(18);
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (t2_sz >= 32U) {
    const std::uint8_t* const t2_fast = t2_end - 32U;
    for (; i + 64U <= n_elems && t2p <= t2_fast; i += 64U) {
      const __m512i l = _mm512_loadu_si512(lo_in + i);
      const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_t1 + i / 4U));
      const __m512i base = unpack2b_avx512(cb);
      const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
      const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      t2p += (static_cast<unsigned>(__builtin_popcountll(mt)) + 1U) >> 1U;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i t2_u = _mm512_and_si512(
          _mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), _mm512_set1_epi16(0x0F0F));
      const __m512i rank = _mm512_mask_expand_epi8(base, mt, _mm512_add_epi8(t2_u, c3));
      __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c18);
      const std::size_t rem_esc = esc_total - en;
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        const __m512i ev = _mm512_loadu_si512(esc_in + en);
        en += static_cast<std::size_t>(__builtin_popcountll(me));
        ae = _mm512_mask_expand_epi8(ae, me, ev);
      } else if (__builtin_expect(me != 0U, 0)) {
        const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
        if (ce > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, ce);
        en += ce;
        ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
      }
      __m512i h = ae;
      if constexpr (kSignMode == kSignModeMixed) {
        std::uint64_t sm = 0U;
        std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
        h = _mm512_mask_add_epi8(ae, sm, ae, m80);
      } else if constexpr (kSignMode == kSignModeAllNeg) {
        h = _mm512_or_si512(ae, m80);
      }
      const __m512i u0 = _mm512_unpacklo_epi8(l, h);
      const __m512i u1 = _mm512_unpackhi_epi8(l, h);
      store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
      store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_t1 + i / 4U));
    const __m512i base = unpack2b_avx512(cb);
    const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
    const unsigned ct = static_cast<unsigned>(__builtin_popcountll(mt));
    const std::size_t need_t2 = (ct + 1U) >> 1U;
    const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
    __m256i tr;
    if (__builtin_expect(rem_t2 >= 32U, 1)) {
      tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
    } else {
      if (need_t2 > rem_t2) return false;
      std::uint8_t ttmp[32]{};
      if (rem_t2 > 0U) std::memcpy(ttmp, t2p, rem_t2);
      tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ttmp));
    }
    t2p += need_t2;
    const __m512i t16 = _mm512_cvtepu8_epi16(tr);
    const __m512i t2_u = _mm512_or_si512(_mm512_and_si512(t16, m0f16),
                                         _mm512_slli_epi16(_mm512_srli_epi16(t16, 4), 8));
    const __m512i rank = _mm512_mask_expand_epi8(base, mt, _mm512_add_epi8(t2_u, c3));
    __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
    const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c18);
    if (me != 0U) {
      const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
      const std::size_t rem_esc = esc_total - en;
      __m512i ev = _mm512_setzero_si512();
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        ev = _mm512_loadu_si512(esc_in + en);
      } else {
        if (ce > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, ce);
        ev = _mm512_load_si512(etmp);
      }
      en += ce;
      ae = _mm512_mask_expand_epi8(ae, me, ev);
    }
    __m512i h = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      h = _mm512_mask_add_epi8(ae, sm, ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(ae, m80);
    }
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t2p == t2_end && en == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
u16_s24_decode_avx512(const std::uint8_t* __restrict lo_in, const std::uint8_t* __restrict b2_t1,
                      const std::uint8_t* __restrict sgn_in, std::uint32_t sign_mode,
                      const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                      const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                      const std::uint8_t dec_lut64[64], std::size_t n_elems,
                      std::uint8_t* __restrict dst, bool use_nt = false) noexcept {
  if (sign_mode == kSignModeMixed) {
    return use_nt ? u16_s24_decode_avx512_impl<kSignModeMixed, true>(
                        lo_in, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                  : u16_s24_decode_avx512_impl<kSignModeMixed, false>(
                        lo_in, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
  }
  if (sign_mode == kSignModeAllPos) {
    return use_nt ? u16_s24_decode_avx512_impl<kSignModeAllPos, true>(
                        lo_in, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                  : u16_s24_decode_avx512_impl<kSignModeAllPos, false>(
                        lo_in, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
  }
  return use_nt ? u16_s24_decode_avx512_impl<kSignModeAllNeg, true>(
                      lo_in, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                : u16_s24_decode_avx512_impl<kSignModeAllNeg, false>(
                      lo_in, b2_t1, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
se5_s22_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                           const std::uint8_t* __restrict m2_in,
                           const std::uint8_t* __restrict b2_in,
                           const std::uint8_t* __restrict sgn_in,
                           const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                           const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                           const std::uint8_t dec_lut16[16], std::size_t n_elems,
                           std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i mfc = _mm512_set1_epi8(static_cast<char>(0xFC));
  const __m512i m20 = _mm512_set1_epi8(0x20);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c6 = _mm512_set1_epi8(6);
  const __m512i dlut =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_lut16)));
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (t2_sz >= 16U) {
    const std::uint8_t* const t2_fast = t2_end - 16U;
    for (; i + 64U <= n_elems && t2p <= t2_fast; i += 64U) {
      const __m512i l = _mm512_loadu_si512(lo_in + i);
      const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_in + i / 4U));
      const __m512i base = unpack2b_avx512(cb);
      const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
      const __m128i ct_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t2p));
      t2p += (static_cast<unsigned>(__builtin_popcountll(mt)) + 3U) >> 2U;
      const __m512i t2_u = unpack2b_avx512(ct_raw);
      const __m512i rank = _mm512_mask_expand_epi8(base, mt, _mm512_add_epi8(t2_u, c3));
      __m512i ae = _mm512_shuffle_epi8(dlut, rank);
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c6);
      if (__builtin_expect(me != 0U, 0)) {
        const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
        const std::size_t rem_esc = esc_total - en;
        __m512i ev = _mm512_setzero_si512();
        if (__builtin_expect(rem_esc >= 64U, 1)) {
          ev = _mm512_loadu_si512(esc_in + en);
        } else {
          if (ce > rem_esc) return false;
          alignas(64) std::uint8_t etmp[64]{};
          std::memcpy(etmp, esc_in + en, ce);
          ev = _mm512_load_si512(etmp);
        }
        en += ce;
        ae = _mm512_mask_expand_epi8(ae, me, ev);
      }
      if constexpr (kSignMode == kSignModeMixed) {
        std::uint64_t sm = 0U;
        std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
        ae = _mm512_mask_add_epi8(ae, sm, ae, m20);
      } else if constexpr (kSignMode == kSignModeAllNeg) {
        ae = _mm512_or_si512(ae, m20);
      }
      const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2_in + i / 4U));
      const __m512i mm = unpack2b_avx512(c);
      const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(ae, 2), mfc), mm);
      const __m512i u0 = _mm512_unpacklo_epi8(l, h);
      const __m512i u1 = _mm512_unpackhi_epi8(l, h);
      store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
      store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_in + i / 4U));
    const __m512i base = unpack2b_avx512(cb);
    const __mmask64 mt = _mm512_cmpeq_epi8_mask(base, c3);
    const unsigned ct = static_cast<unsigned>(__builtin_popcountll(mt));
    const std::size_t need_t2 = (ct + 3U) >> 2U;
    const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
    __m128i ct_raw;
    if (__builtin_expect(rem_t2 >= 16U, 1)) {
      ct_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t2p));
    } else {
      if (need_t2 > rem_t2) return false;
      std::uint8_t ttmp[16]{};
      if (rem_t2 > 0U) std::memcpy(ttmp, t2p, rem_t2);
      ct_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ttmp));
    }
    t2p += need_t2;
    const __m512i t2_u = unpack2b_avx512(ct_raw);
    const __m512i rank = _mm512_mask_expand_epi8(base, mt, _mm512_add_epi8(t2_u, c3));
    __m512i ae = _mm512_shuffle_epi8(dlut, rank);
    const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c6);
    if (me != 0U) {
      const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
      const std::size_t rem_esc = esc_total - en;
      __m512i ev = _mm512_setzero_si512();
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        ev = _mm512_loadu_si512(esc_in + en);
      } else {
        if (ce > rem_esc) return false;
        alignas(64) std::uint8_t etmp[64]{};
        std::memcpy(etmp, esc_in + en, ce);
        ev = _mm512_load_si512(etmp);
      }
      en += ce;
      ae = _mm512_mask_expand_epi8(ae, me, ev);
    }
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      ae = _mm512_mask_add_epi8(ae, sm, ae, m20);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      ae = _mm512_or_si512(ae, m20);
    }
    const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2_in + i / 4U));
    const __m512i mm = unpack2b_avx512(c);
    const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(ae, 2), mfc), mm);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t2p == t2_end && en == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
se5_s22_decode_avx512(const std::uint8_t* __restrict lo_in, const std::uint8_t* __restrict m2_in,
                      const std::uint8_t* __restrict b2_in, const std::uint8_t* __restrict sgn_in,
                      std::uint32_t sign_mode, const std::uint8_t* __restrict t2_in,
                      std::size_t t2_sz, const std::uint8_t* __restrict esc_in,
                      std::size_t esc_total, const std::uint8_t dec_lut16[16], std::size_t n_elems,
                      std::uint8_t* __restrict dst, bool use_nt = false) noexcept {
  if (sign_mode == kSignModeMixed) {
    return use_nt ? se5_s22_decode_avx512_impl<kSignModeMixed, true>(
                        lo_in, m2_in, b2_in, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut16, n_elems, dst)
                  : se5_s22_decode_avx512_impl<kSignModeMixed, false>(
                        lo_in, m2_in, b2_in, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut16, n_elems, dst);
  }
  if (sign_mode == kSignModeAllPos) {
    return use_nt ? se5_s22_decode_avx512_impl<kSignModeAllPos, true>(
                        lo_in, m2_in, b2_in, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut16, n_elems, dst)
                  : se5_s22_decode_avx512_impl<kSignModeAllPos, false>(
                        lo_in, m2_in, b2_in, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut16, n_elems, dst);
  }
  return use_nt ? se5_s22_decode_avx512_impl<kSignModeAllNeg, true>(
                      lo_in, m2_in, b2_in, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut16, n_elems, dst)
                : se5_s22_decode_avx512_impl<kSignModeAllNeg, false>(
                      lo_in, m2_in, b2_in, sgn_in, t2_in, t2_sz, esc_in, esc_total, dec_lut16, n_elems, dst);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline std::size_t
se5_pal4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                       const std::uint8_t enc_lut64[64], std::uint8_t* __restrict lo_out,
                       std::uint8_t* __restrict m2_out, std::uint8_t* __restrict nib_out,
                       std::uint8_t* __restrict esc_out) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut = _mm512_loadu_si512(enc_lut64);
  const __m512i m3f = _mm512_set1_epi8(0x3F);
  const __m512i m03 = _mm512_set1_epi8(0x03);
  const __m512i mb0 = _mm512_set1_epi32(0x00000003);
  const __m512i mb1 = _mm512_set1_epi32(0x0000000C);
  const __m512i mb2 = _mm512_set1_epi32(0x00000030);
  const __m512i mb3 = _mm512_set1_epi32(0x000000C0);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i ev_idx = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i od_idx = _mm512_add_epi8(ev_idx, _mm512_set1_epi8(1));
  std::size_t esc_n = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    _mm512_storeu_si512(lo_out + i, _mm512_permutex2var_epi8(v0, idx_lo, v1));
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const __m512i se5 = _mm512_and_si512(_mm512_srli_epi16(h, 2), m3f);
    const __m512i h2 = _mm512_and_si512(h, m03);
    const __m512i p = _mm512_or_si512(
        _mm512_or_si512(_mm512_and_si512(h2, mb0),
                        _mm512_and_si512(_mm512_srli_epi32(h2, 6), mb1)),
        _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(h2, 12), mb2),
                        _mm512_and_si512(_mm512_srli_epi32(h2, 18), mb3)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(m2_out + i / 4U), _mm512_cvtepi32_epi8(p));
    const __m512i codes = _mm512_permutexvar_epi8(se5, lut);
    const __mmask64 em = _mm512_cmpeq_epi8_mask(codes, c15);
    if (em != 0U) {
      const __m512i comp = _mm512_maskz_compress_epi8(em, se5);
      const std::size_t cnt = static_cast<std::size_t>(__builtin_popcountll(em));
      if (cnt <= 8U) {
        std::memcpy(esc_out + esc_n, &comp, 8U);
      } else {
        _mm512_storeu_si512(esc_out + esc_n, comp);
      }
      esc_n += cnt;
    }
    const __m512i ev = _mm512_permutexvar_epi8(ev_idx, codes);
    const __m512i od = _mm512_permutexvar_epi8(od_idx, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(nib_out + i / 2U),
                        _mm512_castsi512_si256(_mm512_or_si512(ev, _mm512_slli_epi16(od, 4))));
  }
  for (; i + 4U <= n_elems; i += 4U) {
    std::uint8_t pk_m2 = 0U;
    std::uint16_t pk_nib = 0U;
    for (std::size_t k = 0U; k < 4U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      const std::uint8_t se5 = static_cast<std::uint8_t>(h >> 2U);
      const std::uint8_t code = enc_lut64[se5];
      if (code == 15U) {
        esc_out[esc_n++] = se5;
      }
      pk_m2 = static_cast<std::uint8_t>(pk_m2 | ((h & 0x03U) << (k * 2U)));
      pk_nib = static_cast<std::uint16_t>(pk_nib | (static_cast<std::uint16_t>(code) << (k * 4U)));
    }
    m2_out[i / 4U] = pk_m2;
    std::memcpy(nib_out + i / 2U, &pk_nib, 2U);
  }
  return esc_n;
}

template <bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
se5_pal4_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                            const std::uint8_t* __restrict m2_in,
                            const std::uint8_t* __restrict nib_in,
                            const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                            const std::uint8_t dec_lut16[16], std::size_t n_elems,
                            std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  const __m512i mfc = _mm512_set1_epi8(static_cast<char>(0xFC));
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i dlut =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_lut16)));
  std::size_t esc_n = 0U;
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nib_in + i / 2U));
    const __m512i pk_w = _mm512_cvtepu8_epi16(pk);
    const __m512i codes =
        _mm512_and_si512(_mm512_or_si512(pk_w, _mm512_slli_epi16(pk_w, 4)), m0f);
    __m512i se5 = _mm512_shuffle_epi8(dlut, codes);
    const __mmask64 em = _mm512_cmpeq_epi8_mask(codes, c15);
    if (em != 0U) {
      const std::size_t cnt = static_cast<std::size_t>(__builtin_popcountll(em));
      if (cnt > esc_total - esc_n) {
        return false;
      }
      __m512i ev = _mm512_setzero_si512();
      if (cnt <= 8U && esc_total - esc_n >= 8U) {
        std::uint64_t w = 0U;
        std::memcpy(&w, esc_in + esc_n, 8U);
        ev = _mm512_castsi128_si512(_mm_cvtsi64_si128(static_cast<long long>(w)));
      } else if (esc_total - esc_n >= 64U) {
        ev = _mm512_loadu_si512(esc_in + esc_n);
      } else {
        alignas(64) std::uint8_t tmp[64]{};
        std::memcpy(tmp, esc_in + esc_n, cnt);
        ev = _mm512_load_si512(tmp);
      }
      se5 = _mm512_mask_expand_epi8(se5, em, ev);
      esc_n += cnt;
    }
    const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2_in + i / 4U));
    const __m512i mm = unpack2b_avx512(c);
    const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(se5, 2), mfc), mm);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  for (; i + 4U <= n_elems; i += 4U) {
    const std::uint8_t pk_m2 = m2_in[i / 4U];
    std::uint16_t pk_nib = 0U;
    std::memcpy(&pk_nib, nib_in + i / 2U, 2U);
    for (std::size_t k = 0U; k < 4U; ++k) {
      const auto code = static_cast<std::uint8_t>((pk_nib >> (k * 4U)) & 0x0FU);
      std::uint8_t se5 = 0U;
      if (code == 15U) {
        if (esc_n >= esc_total) return false;
        se5 = esc_in[esc_n++];
      } else {
        se5 = dec_lut16[code];
      }
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] =
          static_cast<std::uint8_t>((static_cast<std::uint32_t>(se5) << 2U) |
                                    ((pk_m2 >> (k * 2U)) & 0x03U));
    }
  }
  return esc_n == esc_total;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
se5_pal4_decode_avx512(const std::uint8_t* __restrict lo_in, const std::uint8_t* __restrict m2_in,
                       const std::uint8_t* __restrict nib_in, const std::uint8_t* __restrict esc_in,
                       std::size_t esc_total, const std::uint8_t dec_lut16[16],
                       std::size_t n_elems, std::uint8_t* __restrict dst,
                       bool use_nt = false) noexcept {
  if (use_nt) {
    return se5_pal4_decode_avx512_impl<true>(lo_in, m2_in, nib_in, esc_in, esc_total, dec_lut16,
                                             n_elems, dst);
  }
  return se5_pal4_decode_avx512_impl<false>(lo_in, m2_in, nib_in, esc_in, esc_total, dec_lut16,
                                            n_elems, dst);
}

__attribute__((target("avx2"))) inline void split_u16_avx2(const std::uint8_t* src,
                                                           std::size_t n_elems, std::uint8_t* lo,
                                                           std::uint8_t* hi) noexcept {
  const __m256i shuf = _mm256_setr_epi8(
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7,
      9, 11, 13, 15);
  std::size_t i = 0U;
  for (; i + 16U <= n_elems; i += 16U) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2U));
    const __m256i p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, shuf), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(lo + i), _mm256_castsi256_si128(p));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(hi + i), _mm256_extracti128_si256(p, 1));
  }
  for (; i < n_elems; ++i) {
    lo[i] = src[i * 2U];
    hi[i] = src[i * 2U + 1U];
  }
}

__attribute__((target("avx2"))) inline void join_u16_avx2(const std::uint8_t* lo,
                                                          const std::uint8_t* hi,
                                                          std::size_t n_elems,
                                                          std::uint8_t* dst) noexcept {
  std::size_t i = 0U;
  for (; i + 16U <= n_elems; i += 16U) {
    const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 2U),
                        _mm256_set_m128i(_mm_unpackhi_epi8(l, h), _mm_unpacklo_epi8(l, h)));
  }
  for (; i < n_elems; ++i) {
    dst[i * 2U] = lo[i];
    dst[i * 2U + 1U] = hi[i];
  }
}
#endif  // METAFLUX_NVME_CODEC_X86_SIMD

[[nodiscard]] inline bool is_all_zero_chunk(const std::uint8_t* ptr, std::size_t bytes) noexcept {
  const std::size_t probe = std::min<std::size_t>(bytes, 64U);
  std::uint64_t acc = 0U;
  std::size_t p = 0U;
  for (; p + 8U <= probe; p += 8U) {
    std::uint64_t w = 0U;
    std::memcpy(&w, ptr + p, 8U);
    acc |= w;
  }
  for (; p < probe; ++p) {
    acc |= ptr[p];
  }
  if (acc != 0U) {
    return false;
  }
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (bytes >= 256U && has_avx512bw()) {
    return is_all_zero_avx512(ptr, bytes);
  }
  if (has_avx2()) {
    return is_all_zero_avx2(ptr, bytes);
  }
#endif
  std::size_t i = 0U;
  for (; i + 8U <= bytes; i += 8U) {
    std::uint64_t w = 0U;
    std::memcpy(&w, ptr + i, 8U);
    if (w != 0U) {
      return false;
    }
  }
  for (; i < bytes; ++i) {
    if (ptr[i] != 0U) {
      return false;
    }
  }
  return true;
}

// Compress exact-zero 32-bit elements. n_floats must be a multiple of 32.
// nz_out must have at least n_floats * 4 + 64 bytes slack for AVX-512 register store.
[[nodiscard]] inline std::size_t fp32_zero_compress(const std::uint8_t* src, std::size_t n_floats,
                                                    std::uint8_t* mask_out,
                                                    std::uint8_t* nz_out) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512bw()) {
    return fp32_zero_compress_avx512(src, n_floats, mask_out, nz_out);
  }
#endif
  std::size_t nz = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 8U) {
    std::uint8_t m = 0U;
    for (std::size_t k = 0U; k < 8U; ++k) {
      std::uint32_t v = 0U;
      std::memcpy(&v, src + (i + k) * 4U, 4U);
      if (v != 0U) {
        m = static_cast<std::uint8_t>(m | (1U << k));
        std::memcpy(nz_out + nz * 4U, &v, 4U);
        ++nz;
      }
    }
    mask_out[i >> 3U] = m;
  }
  return nz;
}

[[nodiscard]] inline bool fp32_zero_expand(const std::uint8_t* mask_in, const std::uint8_t* nz_in,
                                           std::size_t nz_total, std::size_t n_floats,
                                           std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512bw()) {
    return fp32_zero_expand_avx512(mask_in, nz_in, nz_total, n_floats, dst, use_nt) == nz_total;
  }
#endif
  std::size_t nz = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 8U) {
    const std::uint8_t m = mask_in[i >> 3U];
    for (std::size_t k = 0U; k < 8U; ++k) {
      std::uint32_t v = 0U;
      if ((m & (1U << k)) != 0U) {
        if (nz >= nz_total) return false;
        std::memcpy(&v, nz_in + nz * 4U, 4U);
        ++nz;
      }
      std::memcpy(dst + (i + k) * 4U, &v, 4U);
    }
  }
  return nz == nz_total;
}

// Compress exact-zero 16-bit elements. n_elems must be a multiple of 32.
// nz_out must have at least n_elems * 2 + 64 bytes slack for AVX-512 register store.
[[nodiscard]] inline std::size_t u16_zero_compress(const std::uint8_t* src, std::size_t n_elems,
                                                   std::uint8_t* mask_out,
                                                   std::uint8_t* nz_out) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return u16_zero_compress_avx512(src, n_elems, mask_out, nz_out);
  }
#endif
  std::size_t nz = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 8U) {
    std::uint8_t m = 0U;
    for (std::size_t k = 0U; k < 8U; ++k) {
      std::uint16_t v = 0U;
      std::memcpy(&v, src + (i + k) * 2U, 2U);
      if (v != 0U) {
        m = static_cast<std::uint8_t>(m | (1U << k));
        std::memcpy(nz_out + nz * 2U, &v, 2U);
        ++nz;
      }
    }
    mask_out[i >> 3U] = m;
  }
  return nz;
}

[[nodiscard]] inline bool u16_zero_expand(const std::uint8_t* mask_in, const std::uint8_t* nz_in,
                                          std::size_t nz_total, std::size_t n_elems,
                                          std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return u16_zero_expand_avx512(mask_in, nz_in, nz_total, n_elems, dst, use_nt) == nz_total;
  }
#endif
  std::size_t nz = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 8U) {
    const std::uint8_t m = mask_in[i >> 3U];
    for (std::size_t k = 0U; k < 8U; ++k) {
      std::uint16_t v = 0U;
      if ((m & (1U << k)) != 0U) {
        if (nz >= nz_total) return false;
        std::memcpy(&v, nz_in + nz * 2U, 2U);
        ++nz;
      }
      std::memcpy(dst + (i + k) * 2U, &v, 2U);
    }
  }
  return nz == nz_total;
}

inline void split_fp32(const std::uint8_t* src, std::size_t n_floats, std::uint8_t* lo16,
                       std::uint8_t* b2, std::uint8_t* b3) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx2()) {
    split_fp32_avx2(src, n_floats, lo16, b2, b3);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_floats; ++i) {
    lo16[i * 2U] = src[i * 4U];
    lo16[i * 2U + 1U] = src[i * 4U + 1U];
    b2[i] = src[i * 4U + 2U];
    b3[i] = src[i * 4U + 3U];
  }
}

inline void join_fp32(const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* b3,
                      std::size_t n_floats, std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    join_fp32_avx512(lo16, b2, b3, n_floats, dst, use_nt);
    return;
  }
  if (has_avx2()) {
    join_fp32_avx2(lo16, b2, b3, n_floats, dst);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_floats; ++i) {
    dst[i * 4U] = lo16[i * 2U];
    dst[i * 4U + 1U] = lo16[i * 2U + 1U];
    dst[i * 4U + 2U] = b2[i];
    dst[i * 4U + 3U] = b3[i];
  }
}

inline void split_u16(const std::uint8_t* src, std::size_t n_elems, std::uint8_t* lo,
                      std::uint8_t* hi) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    split_u16_avx512(src, n_elems, lo, hi);
    return;
  }
  if (has_avx2()) {
    split_u16_avx2(src, n_elems, lo, hi);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_elems; ++i) {
    lo[i] = src[i * 2U];
    hi[i] = src[i * 2U + 1U];
  }
}

inline void join_u16(const std::uint8_t* lo, const std::uint8_t* hi, std::size_t n_elems,
                     std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    join_u16_avx512(lo, hi, n_elems, dst, use_nt);
    return;
  }
  if (has_avx2()) {
    join_u16_avx2(lo, hi, n_elems, dst);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_elems; ++i) {
    dst[i * 2U] = lo[i];
    dst[i * 2U + 1U] = hi[i];
  }
}

// n_elems must be a multiple of 4.
inline void split_fp16_se5(const std::uint8_t* src, std::size_t n_elems, std::uint8_t* lo,
                           std::uint8_t* m2, std::uint8_t* se5) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    split_fp16_se5_avx512(src, n_elems, lo, m2, se5);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_elems; i += 4U) {
    std::uint8_t pk = 0U;
    for (std::size_t k = 0U; k < 4U; ++k) {
      lo[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      se5[i + k] = static_cast<std::uint8_t>(h >> 2U);
      pk = static_cast<std::uint8_t>(pk | ((h & 0x03U) << (k * 2U)));
    }
    m2[i / 4U] = pk;
  }
}

inline void join_fp16_se5(const std::uint8_t* lo, const std::uint8_t* m2, const std::uint8_t* se5,
                          std::size_t n_elems, std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    join_fp16_se5_avx512(lo, m2, se5, n_elems, dst, use_nt);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_elems; i += 4U) {
    const std::uint8_t pk = m2[i / 4U];
    for (std::size_t k = 0U; k < 4U; ++k) {
      dst[(i + k) * 2U] = lo[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(
          (static_cast<std::uint32_t>(se5[i + k]) << 2U) | ((pk >> (k * 2U)) & 0x03U));
    }
  }
}

// esc_out must have n_floats + 64 bytes slack for register-form vpcompressb 64B store.
[[nodiscard]] inline std::size_t fp32_pal4_encode(const std::uint8_t* src, std::size_t n_floats,
                                                  const std::uint8_t sym_to_code[256],
                                                  std::uint8_t* dst_lo16, std::uint8_t* dst_b2,
                                                  std::uint8_t* dst_nib,
                                                  std::uint8_t* esc_out) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2() && has_avx512vbmi()) {
    return fp32_pal4_encode_avx512(src, n_floats, sym_to_code, dst_lo16, dst_b2, dst_nib, esc_out);
  }
  if (has_avx2()) {
    return fp32_pal4_encode_avx2(src, n_floats, sym_to_code, dst_lo16, dst_b2, dst_nib, esc_out);
  }
#endif
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 2U) {
    dst_lo16[i * 2U] = src[i * 4U];
    dst_lo16[i * 2U + 1U] = src[i * 4U + 1U];
    dst_lo16[i * 2U + 2U] = src[i * 4U + 4U];
    dst_lo16[i * 2U + 3U] = src[i * 4U + 5U];
    dst_b2[i] = src[i * 4U + 2U];
    dst_b2[i + 1U] = src[i * 4U + 6U];
    const std::uint8_t s0 = src[i * 4U + 3U];
    const std::uint8_t s1 = src[i * 4U + 7U];
    const std::uint8_t c0 = sym_to_code[s0];
    const std::uint8_t c1 = sym_to_code[s1];
    if (c0 == 15U) esc_out[esc_n++] = s0;
    if (c1 == 15U) esc_out[esc_n++] = s1;
    dst_nib[i / 2U] = static_cast<std::uint8_t>(c0 | (static_cast<std::uint32_t>(c1) << 4U));
  }
  return esc_n;
}

[[nodiscard]] inline bool fp32_pal4_decode(const std::uint8_t* lo16, const std::uint8_t* b2,
                                           const std::uint8_t* nib, const std::uint8_t* esc_in,
                                           std::size_t esc_total,
                                           const std::uint8_t code_to_sym[16],
                                           std::size_t n_floats, std::uint8_t* dst,
                                           bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2() && has_avx512vbmi()) {
    return fp32_pal4_decode_avx512(lo16, b2, nib, esc_in, esc_total, code_to_sym, n_floats, dst,
                                   use_nt);
  }
  if (has_avx2()) {
    return fp32_pal4_decode_avx2(lo16, b2, nib, esc_in, esc_total, code_to_sym, n_floats, dst);
  }
#endif
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 2U) {
    const std::uint8_t pk = nib[i / 2U];
    const auto c0 = static_cast<std::uint8_t>(pk & 0x0FU);
    const auto c1 = static_cast<std::uint8_t>((pk >> 4U) & 0x0FU);
    std::uint8_t b3_0 = 0U;
    std::uint8_t b3_1 = 0U;
    if (c0 == 15U) {
      if (esc_n >= esc_total) return false;
      b3_0 = esc_in[esc_n++];
    } else {
      b3_0 = code_to_sym[c0];
    }
    if (c1 == 15U) {
      if (esc_n >= esc_total) return false;
      b3_1 = esc_in[esc_n++];
    } else {
      b3_1 = code_to_sym[c1];
    }
    dst[i * 4U] = lo16[i * 2U];
    dst[i * 4U + 1U] = lo16[i * 2U + 1U];
    dst[i * 4U + 2U] = b2[i];
    dst[i * 4U + 3U] = b3_0;
    dst[i * 4U + 4U] = lo16[i * 2U + 2U];
    dst[i * 4U + 5U] = lo16[i * 2U + 3U];
    dst[i * 4U + 6U] = b2[i + 1U];
    dst[i * 4U + 7U] = b3_1;
  }
  return esc_n == esc_total;
}

// esc_out must have n_elems + 64 bytes slack for register-form vpcompressb 64B store.
[[nodiscard]] inline std::size_t u16_pal4_encode(const std::uint8_t* src, std::size_t n_elems,
                                                 const std::uint8_t sym_to_code[256],
                                                 std::uint8_t* dst_lo, std::uint8_t* dst_nib,
                                                 std::uint8_t* esc_out) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2() && has_avx512vbmi()) {
    return u16_pal4_encode_avx512(src, n_elems, sym_to_code, dst_lo, dst_nib, esc_out);
  }
  if (has_avx2()) {
    return u16_pal4_encode_avx2(src, n_elems, sym_to_code, dst_lo, dst_nib, esc_out);
  }
#endif
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 2U) {
    dst_lo[i] = src[i * 2U];
    dst_lo[i + 1U] = src[i * 2U + 2U];
    const std::uint8_t s0 = src[i * 2U + 1U];
    const std::uint8_t s1 = src[i * 2U + 3U];
    const std::uint8_t c0 = sym_to_code[s0];
    const std::uint8_t c1 = sym_to_code[s1];
    if (c0 == 15U) esc_out[esc_n++] = s0;
    if (c1 == 15U) esc_out[esc_n++] = s1;
    dst_nib[i / 2U] = static_cast<std::uint8_t>(c0 | (static_cast<std::uint32_t>(c1) << 4U));
  }
  return esc_n;
}

[[nodiscard]] inline bool u16_pal4_decode(const std::uint8_t* lo, const std::uint8_t* nib,
                                          const std::uint8_t* esc_in, std::size_t esc_total,
                                          const std::uint8_t code_to_sym[16], std::size_t n_elems,
                                          std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2() && has_avx512vbmi()) {
    return u16_pal4_decode_avx512(lo, nib, esc_in, esc_total, code_to_sym, n_elems, dst, use_nt);
  }
  if (has_avx2()) {
    return u16_pal4_decode_avx2(lo, nib, esc_in, esc_total, code_to_sym, n_elems, dst);
  }
#endif
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 2U) {
    const std::uint8_t pk = nib[i / 2U];
    const auto c0 = static_cast<std::uint8_t>(pk & 0x0FU);
    const auto c1 = static_cast<std::uint8_t>((pk >> 4U) & 0x0FU);
    std::uint8_t h0 = 0U;
    std::uint8_t h1 = 0U;
    if (c0 == 15U) {
      if (esc_n >= esc_total) return false;
      h0 = esc_in[esc_n++];
    } else {
      h0 = code_to_sym[c0];
    }
    if (c1 == 15U) {
      if (esc_n >= esc_total) return false;
      h1 = esc_in[esc_n++];
    } else {
      h1 = code_to_sym[c1];
    }
    dst[i * 2U] = lo[i];
    dst[i * 2U + 1U] = h0;
    dst[i * 2U + 2U] = lo[i + 1U];
    dst[i * 2U + 3U] = h1;
  }
  return esc_n == esc_total;
}

inline void cas4_encode_block_scalar(const std::uint8_t ae_blk[64], const std::uint8_t top[4],
                                     std::uint64_t& m0_out, std::uint8_t* aux_p,
                                     std::size_t& aux_off, std::uint8_t* esc_out,
                                     std::size_t& esc_n) noexcept {
  std::uint8_t buf[4][64]{};
  std::uint64_t m[4]{};
  unsigned c[4]{};
  for (unsigned k = 0U; k < 64U; ++k) {
    if (ae_blk[k] != top[0]) {
      m[0] |= UINT64_C(1) << k;
      buf[0][c[0]++] = ae_blk[k];
    }
  }
  for (unsigned k = 0U; k < c[0]; ++k) {
    if (buf[0][k] != top[1]) {
      m[1] |= UINT64_C(1) << k;
      buf[1][c[1]++] = buf[0][k];
    }
  }
  for (unsigned k = 0U; k < c[1]; ++k) {
    if (buf[1][k] != top[2]) {
      m[2] |= UINT64_C(1) << k;
      buf[2][c[2]++] = buf[1][k];
    }
  }
  for (unsigned k = 0U; k < c[2]; ++k) {
    if (buf[2][k] != top[3]) {
      m[3] |= UINT64_C(1) << k;
      esc_out[esc_n++] = buf[2][k];
      ++c[3];
    }
  }
  m0_out = m[0];
  std::uint64_t w[4]{};
  unsigned bit = 0U;
  for (int j = 1; j < 4; ++j) {
    const unsigned n = c[j - 1];
    if (n != 0U) {
      const unsigned wi = bit >> 6U;
      const unsigned bo = bit & 63U;
      w[wi] |= m[j] << bo;
      if (bo + n > 64U) w[wi + 1U] |= m[j] >> (64U - bo);
      bit += n;
    }
  }
  const unsigned nb = (bit + 7U) >> 3U;
  if (nb > 0U) {
    std::memcpy(aux_p + aux_off, w, nb);
    aux_off += nb;
  }
}

[[nodiscard]] inline bool cas4_decode_block_scalar(std::uint64_t m0, const std::uint8_t* aux_in,
                                                   std::size_t aux_sz, std::size_t& aux_off,
                                                   const std::uint8_t* esc_in,
                                                   std::size_t esc_total, std::size_t& esc_n,
                                                   const std::uint8_t top[4],
                                                   std::uint8_t ae_out[64]) noexcept {
  auto get_bits_sc = [&](unsigned bit, unsigned n, std::uint64_t& val) noexcept -> bool {
    val = 0U;
    if (n == 0U) return true;
    const unsigned total_bytes = (bit + n + 7U) >> 3U;
    if (total_bytes > aux_sz - aux_off) return false;
    const unsigned bi = bit >> 3U;
    const unsigned bo = bit & 7U;
    std::uint8_t tmp[9]{};
    const std::size_t avail = aux_sz - aux_off - bi;
    const std::size_t copy_n = std::min<std::size_t>(avail, 9U);
    std::memcpy(tmp, aux_in + aux_off + bi, copy_n);
    std::uint64_t lo = 0U;
    std::memcpy(&lo, tmp, 8U);
    std::uint64_t r = lo >> bo;
    if (bo + n > 64U) r |= static_cast<std::uint64_t>(tmp[8]) << (64U - bo);
    val = (n == 64U) ? r : (r & ((UINT64_C(1) << n) - 1U));
    return true;
  };
  std::uint64_t m[4]{m0, 0U, 0U, 0U};
  unsigned c[4]{static_cast<unsigned>(__builtin_popcountll(m0)), 0U, 0U, 0U};
  unsigned bit = 0U;
  for (int j = 1; j < 4; ++j) {
    if (!get_bits_sc(bit, c[j - 1], m[j])) return false;
    c[j] = static_cast<unsigned>(__builtin_popcountll(m[j]));
    bit += c[j - 1];
  }
  const std::size_t used = (bit + 7U) >> 3U;
  if (used > aux_sz - aux_off) return false;
  aux_off += used;
  if (c[3] > esc_total - esc_n) return false;
  std::uint8_t r3[64]{};
  unsigned ep = 0U;
  for (unsigned k = 0U; k < c[2]; ++k) {
    r3[k] = ((m[3] & (UINT64_C(1) << k)) != 0U) ? esc_in[esc_n + ep++] : top[3];
  }
  esc_n += ep;
  std::uint8_t r2[64]{};
  unsigned p = 0U;
  for (unsigned k = 0U; k < c[1]; ++k) {
    r2[k] = ((m[2] & (UINT64_C(1) << k)) != 0U) ? r3[p++] : top[2];
  }
  std::uint8_t r1[64]{};
  p = 0U;
  for (unsigned k = 0U; k < c[0]; ++k) {
    r1[k] = ((m[1] & (UINT64_C(1) << k)) != 0U) ? r2[p++] : top[1];
  }
  p = 0U;
  for (unsigned k = 0U; k < 64U; ++k) {
    ae_out[k] = ((m[0] & (UINT64_C(1) << k)) != 0U) ? r1[p++] : top[0];
  }
  return true;
}

inline void fp32_cas4_encode(const std::uint8_t* src, std::size_t n_floats,
                             const std::uint8_t top[4], std::uint8_t* lo16, std::uint8_t* b2,
                             std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                             std::uint8_t* m0_out, std::uint8_t* aux_out, std::size_t& aux_sz,
                             std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    fp32_cas4_encode_avx512(src, n_floats, top, lo16, b2, sgn_out, sign_mode, m0_out, aux_out,
                            aux_sz, esc_out, esc_n);
    return;
  }
#endif
  aux_sz = 0U;
  esc_n = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo16[(i + k) * 2U] = src[(i + k) * 4U];
      lo16[(i + k) * 2U + 1U] = src[(i + k) * 4U + 1U];
      b2[i + k] = src[(i + k) * 4U + 2U];
      const std::uint8_t h = src[(i + k) * 4U + 3U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    std::uint64_t m0 = 0U;
    cas4_encode_block_scalar(ae, top, m0, aux_out, aux_sz, esc_out, esc_n);
    std::memcpy(m0_out + (i >> 3U), &m0, 8U);
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
}

[[nodiscard]] inline bool fp32_cas4_decode(const std::uint8_t* lo16, const std::uint8_t* b2,
                                           const std::uint8_t* sgn_in, std::uint32_t sign_mode,
                                           const std::uint8_t* m0_in, const std::uint8_t* aux_in,
                                           std::size_t aux_sz, const std::uint8_t* esc_in,
                                           std::size_t esc_total, const std::uint8_t top[4],
                                           std::size_t n_floats, std::uint8_t* dst,
                                           bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    return fp32_cas4_decode_avx512(lo16, b2, sgn_in, sign_mode, m0_in, aux_in, aux_sz, esc_in,
                                   esc_total, top, n_floats, dst, use_nt);
  }
#endif
  std::size_t aux_off = 0U;
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint64_t m0 = 0U;
    std::memcpy(&m0, m0_in + (i >> 3U), 8U);
    std::uint8_t ae[64]{};
    if (!cas4_decode_block_scalar(m0, aux_in, aux_sz, aux_off, esc_in, esc_total, esc_n, top, ae)) {
      return false;
    }
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) {
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    } else if (sign_mode == kSignModeAllNeg) {
      sm = ~UINT64_C(0);
    }
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 4U] = lo16[(i + k) * 2U];
      dst[(i + k) * 4U + 1U] = lo16[(i + k) * 2U + 1U];
      dst[(i + k) * 4U + 2U] = b2[i + k];
      dst[(i + k) * 4U + 3U] =
          static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return aux_off == aux_sz && esc_n == esc_total;
}

inline void u16_cas4_encode(const std::uint8_t* src, std::size_t n_elems, const std::uint8_t top[4],
                            std::uint8_t* lo, std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                            std::uint8_t* m0_out, std::uint8_t* aux_out, std::size_t& aux_sz,
                            std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    u16_cas4_encode_avx512(src, n_elems, top, lo, sgn_out, sign_mode, m0_out, aux_out, aux_sz,
                           esc_out, esc_n);
    return;
  }
#endif
  aux_sz = 0U;
  esc_n = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    std::uint64_t m0 = 0U;
    cas4_encode_block_scalar(ae, top, m0, aux_out, aux_sz, esc_out, esc_n);
    std::memcpy(m0_out + (i >> 3U), &m0, 8U);
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
}

[[nodiscard]] inline bool u16_cas4_decode(const std::uint8_t* lo, const std::uint8_t* sgn_in,
                                          std::uint32_t sign_mode, const std::uint8_t* m0_in,
                                          const std::uint8_t* aux_in, std::size_t aux_sz,
                                          const std::uint8_t* esc_in, std::size_t esc_total,
                                          const std::uint8_t top[4], std::size_t n_elems,
                                          std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    return u16_cas4_decode_avx512(lo, sgn_in, sign_mode, m0_in, aux_in, aux_sz, esc_in, esc_total,
                                  top, n_elems, dst, use_nt);
  }
#endif
  std::size_t aux_off = 0U;
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint64_t m0 = 0U;
    std::memcpy(&m0, m0_in + (i >> 3U), 8U);
    std::uint8_t ae[64]{};
    if (!cas4_decode_block_scalar(m0, aux_in, aux_sz, aux_off, esc_in, esc_total, esc_n, top, ae)) {
      return false;
    }
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) {
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    } else if (sign_mode == kSignModeAllNeg) {
      sm = ~UINT64_C(0);
    }
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 2U] = lo[i + k];
      dst[(i + k) * 2U + 1U] =
          static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return aux_off == aux_sz && esc_n == esc_total;
}

inline void se5_s22_encode(const std::uint8_t* src, std::size_t n_elems,
                           const std::uint8_t enc_lut64[64], std::uint8_t* lo_out,
                           std::uint8_t* m2_out, std::uint8_t* b2_out, std::uint8_t* sgn_out,
                           std::uint32_t& sign_mode, std::uint8_t* t2_out, std::size_t& t2_sz,
                           std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    se5_s22_encode_avx512(src, n_elems, enc_lut64, lo_out, m2_out, b2_out, sgn_out, sign_mode,
                          t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint64_t sm = 0U;
    std::uint8_t t2_buf[16]{};
    unsigned ct = 0U;
    for (std::size_t g = 0U; g < 16U; ++g) {
      std::uint8_t pm2 = 0U;
      std::uint8_t pb = 0U;
      for (std::size_t b = 0U; b < 4U; ++b) {
        const std::size_t idx = i + g * 4U + b;
        lo_out[idx] = src[idx * 2U];
        const std::uint8_t h = src[idx * 2U + 1U];
        pm2 = static_cast<std::uint8_t>(pm2 | ((h & 0x03U) << (b * 2U)));
        const std::uint8_t se5 = static_cast<std::uint8_t>(h >> 2U);
        if ((se5 & 0x20U) != 0U) sm |= UINT64_C(1) << (g * 4U + b);
        const auto ae = static_cast<std::uint8_t>(se5 & 0x1FU);
        const std::uint8_t rank = enc_lut64[ae];
        const std::uint8_t base = (rank < 3U) ? rank : 3U;
        pb = static_cast<std::uint8_t>(pb | (base << (b * 2U)));
        if (rank >= 3U) {
          const auto tv = static_cast<std::uint8_t>(rank - 3U);
          t2_buf[ct >> 2U] = static_cast<std::uint8_t>(t2_buf[ct >> 2U] | (tv << ((ct & 3U) * 2U)));
          ++ct;
          if (rank == 6U) esc_out[en++] = ae;
        }
      }
      m2_out[i / 4U + g] = pm2;
      b2_out[i / 4U + g] = pb;
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const std::size_t n_t2 = (ct + 3U) >> 2U;
    if (n_t2 > 0U) {
      std::memcpy(t2p, t2_buf, n_t2);
      t2p += n_t2;
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

[[nodiscard]] inline bool se5_s22_decode(const std::uint8_t* lo_in, const std::uint8_t* m2_in,
                                         const std::uint8_t* b2_in, const std::uint8_t* sgn_in,
                                         std::uint32_t sign_mode, const std::uint8_t* t2_in,
                                         std::size_t t2_sz, const std::uint8_t* esc_in,
                                         std::size_t esc_total, const std::uint8_t dec_lut16[16],
                                         std::size_t n_elems, std::uint8_t* dst,
                                         bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    return se5_s22_decode_avx512(lo_in, m2_in, b2_in, sgn_in, sign_mode, t2_in, t2_sz, esc_in,
                                 esc_total, dec_lut16, n_elems, dst, use_nt);
  }
#endif
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    unsigned ct = 0U;
    std::uint8_t ranks[64]{};
    for (std::size_t g = 0U; g < 16U; ++g) {
      const std::uint8_t pb = b2_in[i / 4U + g];
      for (std::size_t b = 0U; b < 4U; ++b) {
        const auto base = static_cast<std::uint8_t>((pb >> (b * 2U)) & 0x03U);
        ranks[g * 4U + b] = base;
        if (base == 3U) ++ct;
      }
    }
    const std::size_t need_t2 = (ct + 3U) >> 2U;
    if (need_t2 > static_cast<std::size_t>(t2_end - t2p)) return false;
    unsigned ti = 0U;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) {
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    } else if (sign_mode == kSignModeAllNeg) {
      sm = ~UINT64_C(0);
    }
    for (std::size_t g = 0U; g < 16U; ++g) {
      const std::uint8_t pm2 = m2_in[i / 4U + g];
      for (std::size_t b = 0U; b < 4U; ++b) {
        const std::size_t j = g * 4U + b;
        std::uint8_t rank = ranks[j];
        if (rank == 3U) {
          const auto tv = static_cast<std::uint8_t>((t2p[ti >> 2U] >> ((ti & 3U) * 2U)) & 0x03U);
          rank = static_cast<std::uint8_t>(3U + tv);
          ++ti;
        }
        std::uint8_t ae = 0U;
        if (rank == 6U) {
          if (en >= esc_total) return false;
          ae = esc_in[en++];
        } else {
          ae = dec_lut16[rank];
        }
        const auto se5 = static_cast<std::uint8_t>(ae | (((sm >> j) & 1U) != 0U ? 0x20U : 0U));
        const std::size_t idx = i + j;
        dst[idx * 2U] = lo_in[idx];
        dst[idx * 2U + 1U] =
            static_cast<std::uint8_t>((static_cast<std::uint32_t>(se5) << 2U) |
                                      ((pm2 >> (b * 2U)) & 0x03U));
      }
    }
    t2p += need_t2;
  }
  return t2p == t2_end && en == esc_total;
}

// esc_out must have n_elems + 64 bytes slack for register-form vpcompressb 64B store.
inline void s24_encode_block_scalar(const std::uint8_t ae_blk[64],
                                    const std::uint8_t enc_lut128[128], std::uint8_t b2_out[16],
                                    std::uint8_t* t2_out, std::size_t& t2_sz,
                                    std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
  std::uint8_t t2v[64]{};
  unsigned ct = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t ae = ae_blk[k];
    const std::uint8_t r = enc_lut128[ae & 0x7FU];
    const std::uint8_t b = (r < 3U) ? r : 3U;
    if ((k & 3U) == 0U) b2_out[k >> 2U] = b;
    else b2_out[k >> 2U] = static_cast<std::uint8_t>(b2_out[k >> 2U] | (b << ((k & 3U) * 2U)));
    if (b == 3U) {
      t2v[ct++] = static_cast<std::uint8_t>(r - 3U);
      if (r == 18U) esc_out[esc_n++] = ae;
    }
  }
  for (unsigned k = 0U; k < ct; k += 2U) {
    t2_out[t2_sz++] = static_cast<std::uint8_t>(
        (t2v[k] & 0x0FU) | (static_cast<unsigned>(t2v[k + 1U] & 0x0FU) << 4U));
  }
}

[[nodiscard]] inline bool s24_decode_block_scalar(const std::uint8_t b2_in[16],
                                                  const std::uint8_t* t2_in, std::size_t t2_sz,
                                                  std::size_t& t2_off, const std::uint8_t* esc_in,
                                                  std::size_t esc_total, std::size_t& esc_n,
                                                  const std::uint8_t dec_lut64[64],
                                                  std::uint8_t ae_out[64]) noexcept {
  std::uint8_t base[64]{};
  unsigned ct = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    base[k] = static_cast<std::uint8_t>((b2_in[k >> 2U] >> ((k & 3U) * 2U)) & 3U);
    if (base[k] == 3U) ++ct;
  }
  const std::size_t need_t2 = (ct + 1U) >> 1U;
  if (need_t2 > t2_sz - t2_off) return false;
  unsigned tp = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    std::uint8_t r = base[k];
    if (r == 3U) {
      const std::uint8_t byte = t2_in[t2_off + (tp >> 1U)];
      const std::uint8_t nib = ((tp & 1U) == 0U) ? (byte & 0x0FU) : (byte >> 4U);
      r = static_cast<std::uint8_t>(3U + nib);
      ++tp;
    }
    if (r == 18U) {
      if (esc_n >= esc_total) return false;
      ae_out[k] = esc_in[esc_n++];
    } else if (r < 18U) {
      ae_out[k] = dec_lut64[r];
    } else {
      return false;
    }
  }
  t2_off += need_t2;
  return true;
}

inline void fp32_s24_encode(const std::uint8_t* src, std::size_t n_floats,
                            const std::uint8_t enc_lut128[128], std::uint8_t* lo16,
                            std::uint8_t* b2, std::uint8_t* b2_t1, std::uint8_t* sgn_out,
                            std::uint32_t& sign_mode, std::uint8_t* t2_out, std::size_t& t2_sz,
                            std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    fp32_s24_encode_avx512(src, n_floats, enc_lut128, lo16, b2, b2_t1, sgn_out, sign_mode, t2_out,
                           t2_sz, esc_out, esc_n);
    return;
  }
#endif
  t2_sz = 0U;
  esc_n = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo16[(i + k) * 2U] = src[(i + k) * 4U];
      lo16[(i + k) * 2U + 1U] = src[(i + k) * 4U + 1U];
      b2[i + k] = src[(i + k) * 4U + 2U];
      const std::uint8_t h = src[(i + k) * 4U + 3U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    s24_encode_block_scalar(ae, enc_lut128, b2_t1 + i / 4U, t2_out, t2_sz, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
}

[[nodiscard]] inline bool fp32_s24_decode(const std::uint8_t* lo16, const std::uint8_t* b2,
                                          const std::uint8_t* b2_t1, const std::uint8_t* sgn_in,
                                          std::uint32_t sign_mode, const std::uint8_t* t2_in,
                                          std::size_t t2_sz, const std::uint8_t* esc_in,
                                          std::size_t esc_total, const std::uint8_t dec_lut64[64],
                                          std::size_t n_floats, std::uint8_t* dst,
                                          bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return fp32_s24_decode_avx512(lo16, b2, b2_t1, sgn_in, sign_mode, t2_in, t2_sz, esc_in,
                                  esc_total, dec_lut64, n_floats, dst, use_nt);
  }
#endif
  std::size_t t2_off = 0U;
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    if (!s24_decode_block_scalar(b2_t1 + i / 4U, t2_in, t2_sz, t2_off, esc_in, esc_total, esc_n,
                                 dec_lut64, ae)) {
      return false;
    }
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 4U] = lo16[(i + k) * 2U];
      dst[(i + k) * 4U + 1U] = lo16[(i + k) * 2U + 1U];
      dst[(i + k) * 4U + 2U] = b2[i + k];
      dst[(i + k) * 4U + 3U] =
          static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t2_off == t2_sz && esc_n == esc_total;
}

inline void u16_s24_encode(const std::uint8_t* src, std::size_t n_elems,
                           const std::uint8_t enc_lut128[128], std::uint8_t* lo_out,
                           std::uint8_t* b2_t1, std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                           std::uint8_t* t2_out, std::size_t& t2_sz, std::uint8_t* esc_out,
                           std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    u16_s24_encode_avx512(src, n_elems, enc_lut128, lo_out, b2_t1, sgn_out, sign_mode, t2_out,
                          t2_sz, esc_out, esc_n);
    return;
  }
#endif
  t2_sz = 0U;
  esc_n = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    s24_encode_block_scalar(ae, enc_lut128, b2_t1 + i / 4U, t2_out, t2_sz, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
}

[[nodiscard]] inline bool u16_s24_decode(const std::uint8_t* lo_in, const std::uint8_t* b2_t1,
                                         const std::uint8_t* sgn_in, std::uint32_t sign_mode,
                                         const std::uint8_t* t2_in, std::size_t t2_sz,
                                         const std::uint8_t* esc_in, std::size_t esc_total,
                                         const std::uint8_t dec_lut64[64], std::size_t n_elems,
                                         std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return u16_s24_decode_avx512(lo_in, b2_t1, sgn_in, sign_mode, t2_in, t2_sz, esc_in, esc_total,
                                 dec_lut64, n_elems, dst, use_nt);
  }
#endif
  std::size_t t2_off = 0U;
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    if (!s24_decode_block_scalar(b2_t1 + i / 4U, t2_in, t2_sz, t2_off, esc_in, esc_total, esc_n,
                                 dec_lut64, ae)) {
      return false;
    }
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] =
          static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t2_off == t2_sz && esc_n == esc_total;
}

[[nodiscard]] inline std::size_t se5_pal4_encode(const std::uint8_t* src, std::size_t n_elems,
                                                 const std::uint8_t enc_lut64[64],
                                                 std::uint8_t* lo_out, std::uint8_t* m2_out,
                                                 std::uint8_t* nib_out,
                                                 std::uint8_t* esc_out) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return se5_pal4_encode_avx512(src, n_elems, enc_lut64, lo_out, m2_out, nib_out, esc_out);
  }
#endif
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 4U) {
    std::uint8_t pk_m2 = 0U;
    std::uint16_t pk_nib = 0U;
    for (std::size_t k = 0U; k < 4U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      const std::uint8_t se5 = static_cast<std::uint8_t>(h >> 2U);
      const std::uint8_t code = enc_lut64[se5];
      if (code == 15U) {
        esc_out[esc_n++] = se5;
      }
      pk_m2 = static_cast<std::uint8_t>(pk_m2 | ((h & 0x03U) << (k * 2U)));
      pk_nib = static_cast<std::uint16_t>(pk_nib | (static_cast<std::uint16_t>(code) << (k * 4U)));
    }
    m2_out[i / 4U] = pk_m2;
    std::memcpy(nib_out + i / 2U, &pk_nib, 2U);
  }
  return esc_n;
}

[[nodiscard]] inline bool se5_pal4_decode(const std::uint8_t* lo_in, const std::uint8_t* m2_in,
                                          const std::uint8_t* nib_in, const std::uint8_t* esc_in,
                                          std::size_t esc_total, const std::uint8_t dec_lut16[16],
                                          std::size_t n_elems, std::uint8_t* dst,
                                          bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return se5_pal4_decode_avx512(lo_in, m2_in, nib_in, esc_in, esc_total, dec_lut16, n_elems, dst,
                                  use_nt);
  }
#endif
  std::size_t esc_n = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 4U) {
    const std::uint8_t pk_m2 = m2_in[i / 4U];
    std::uint16_t pk_nib = 0U;
    std::memcpy(&pk_nib, nib_in + i / 2U, 2U);
    for (std::size_t k = 0U; k < 4U; ++k) {
      const auto code = static_cast<std::uint8_t>((pk_nib >> (k * 4U)) & 0x0FU);
      std::uint8_t se5 = 0U;
      if (code == 15U) {
        if (esc_n >= esc_total) return false;
        se5 = esc_in[esc_n++];
      } else {
        se5 = dec_lut16[code];
      }
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] =
          static_cast<std::uint8_t>((static_cast<std::uint32_t>(se5) << 2U) |
                                    ((pk_m2 >> (k * 2U)) & 0x03U));
    }
  }
  return esc_n == esc_total;
}

// Branchless single-LUT 5-sym/flush encoder (nb <= 7 + 5*10 = 57 <= 64).
// Zero conditional flush branches (eliminates random-entropy branch mispredicts!).
[[nodiscard]] inline std::size_t huff_encode_block_noesc(const std::uint8_t* __restrict in,
                                                         std::size_t n,
                                                         const std::uint32_t* __restrict cl,
                                                         std::uint8_t* __restrict out,
                                                         std::size_t out_cap) noexcept {
  std::uint64_t bitbuf = 0U;
  std::uint32_t nbits = 0U;
  std::uint8_t* ptr = out;
  std::uint8_t* const limit = out + out_cap;
  std::size_t i = 0U;
  for (; i + 5U <= n; i += 5U) {
    if (__builtin_expect(ptr + 8U > limit, 0)) {
      return 0U;
    }
    const std::uint32_t v0 = cl[in[i]];
    const std::uint32_t v1 = cl[in[i + 1U]];
    const std::uint32_t v2 = cl[in[i + 2U]];
    const std::uint32_t v3 = cl[in[i + 3U]];
    const std::uint32_t v4 = cl[in[i + 4U]];
    bitbuf |= static_cast<std::uint64_t>(v0 & 0xFFFFU) << nbits;
    nbits += v0 >> 16U;
    bitbuf |= static_cast<std::uint64_t>(v1 & 0xFFFFU) << nbits;
    nbits += v1 >> 16U;
    bitbuf |= static_cast<std::uint64_t>(v2 & 0xFFFFU) << nbits;
    nbits += v2 >> 16U;
    bitbuf |= static_cast<std::uint64_t>(v3 & 0xFFFFU) << nbits;
    nbits += v3 >> 16U;
    bitbuf |= static_cast<std::uint64_t>(v4 & 0xFFFFU) << nbits;
    nbits += v4 >> 16U;
    std::memcpy(ptr, &bitbuf, 8U);
    const std::uint32_t bytes = nbits >> 3U;
    ptr += bytes;
    bitbuf >>= (bytes << 3U);
    nbits &= 7U;
  }
  for (; i < n; ++i) {
    if (ptr + 8U > limit) {
      return 0U;
    }
    const std::uint32_t v = cl[in[i]];
    bitbuf |= static_cast<std::uint64_t>(v & 0xFFFFU) << nbits;
    nbits += v >> 16U;
    std::memcpy(ptr, &bitbuf, 8U);
    const std::uint32_t bytes = nbits >> 3U;
    ptr += bytes;
    bitbuf >>= (bytes << 3U);
    nbits &= 7U;
  }
  if (nbits > 0U) {
    if (ptr >= limit) {
      return 0U;
    }
    *ptr++ = static_cast<std::uint8_t>(bitbuf);
  }
  return static_cast<std::size_t>(ptr - out);
}

[[nodiscard]] inline std::size_t huff_encode_block(const std::uint8_t* __restrict in, std::size_t n,
                                                   std::size_t base_idx, const HuffTables& tbl,
                                                   const std::uint32_t* __restrict cl,
                                                   std::uint8_t* __restrict out,
                                                   std::size_t out_cap, ChunkEsc* esc_out,
                                                   std::size_t& esc_count) noexcept {
  std::uint64_t bitbuf = 0U;
  std::uint32_t nbits = 0U;
  std::uint8_t* ptr = out;
  std::uint8_t* const limit = out + out_cap;
  const std::uint8_t dummy = tbl.dummy_sym;
  const std::uint32_t dummy_cl = cl[dummy];
  const std::uint64_t dummy_code = static_cast<std::uint64_t>(dummy_cl & 0xFFFFU);
  const std::uint32_t dummy_len = dummy_cl >> 16U;
  std::size_t i = 0U;
  for (; i + 5U <= n; i += 5U) {
    if (__builtin_expect(ptr + 24U > limit, 0)) {
      return 0U;
    }
    const std::uint32_t v0 = cl[in[i]];
    const std::uint32_t v1 = cl[in[i + 1U]];
    const std::uint32_t v2 = cl[in[i + 2U]];
    const std::uint32_t v3 = cl[in[i + 3U]];
    const std::uint32_t v4 = cl[in[i + 4U]];
    const std::uint32_t l0 = v0 >> 16U;
    const std::uint32_t l1 = v1 >> 16U;
    const std::uint32_t l2 = v2 >> 16U;
    const std::uint32_t l3 = v3 >> 16U;
    const std::uint32_t l4 = v4 >> 16U;
    if (__builtin_expect((((l0 - 1U) | (l1 - 1U) | (l2 - 1U) | (l3 - 1U) | (l4 - 1U)) < 16U), 1)) {
      bitbuf |= static_cast<std::uint64_t>(v0 & 0xFFFFU) << nbits;
      nbits += l0;
      bitbuf |= static_cast<std::uint64_t>(v1 & 0xFFFFU) << nbits;
      nbits += l1;
      bitbuf |= static_cast<std::uint64_t>(v2 & 0xFFFFU) << nbits;
      nbits += l2;
      bitbuf |= static_cast<std::uint64_t>(v3 & 0xFFFFU) << nbits;
      nbits += l3;
      bitbuf |= static_cast<std::uint64_t>(v4 & 0xFFFFU) << nbits;
      nbits += l4;
    } else {
      for (std::size_t k = 0U; k < 5U; ++k) {
        const std::uint8_t sym = in[i + k];
        const std::uint32_t v = cl[sym];
        const std::uint32_t l = v >> 16U;
        if (l != 0U) {
          bitbuf |= static_cast<std::uint64_t>(v & 0xFFFFU) << nbits;
          nbits += l;
        } else {
          if (esc_count >= kMaxChunkEsc) {
            return 0U;
          }
          esc_out[esc_count++] = ChunkEsc{static_cast<std::uint16_t>(base_idx + i + k), sym};
          bitbuf |= dummy_code << nbits;
          nbits += dummy_len;
        }
      }
    }
    std::memcpy(ptr, &bitbuf, 8U);
    const std::uint32_t bytes = nbits >> 3U;
    ptr += bytes;
    bitbuf >>= (bytes << 3U);
    nbits &= 7U;
  }
  for (; i < n; ++i) {
    if (ptr + 8U > limit) {
      return 0U;
    }
    const std::uint8_t sym = in[i];
    const std::uint32_t v = cl[sym];
    const std::uint32_t l = v >> 16U;
    if (__builtin_expect(l != 0U, 1)) {
      bitbuf |= static_cast<std::uint64_t>(v & 0xFFFFU) << nbits;
      nbits += l;
    } else {
      if (esc_count >= kMaxChunkEsc) {
        return 0U;
      }
      esc_out[esc_count++] = ChunkEsc{static_cast<std::uint16_t>(base_idx + i), sym};
      bitbuf |= dummy_code << nbits;
      nbits += dummy_len;
    }
    std::memcpy(ptr, &bitbuf, 8U);
    const std::uint32_t bytes = nbits >> 3U;
    ptr += bytes;
    bitbuf >>= (bytes << 3U);
    nbits &= 7U;
  }
  if (nbits > 0U) {
    if (ptr >= limit) {
      return 0U;
    }
    *ptr++ = static_cast<std::uint8_t>(bitbuf);
  }
  return static_cast<std::size_t>(ptr - out);
}

[[nodiscard]] inline std::size_t huff4_encode(const std::uint8_t* in, std::size_t n,
                                              const HuffTables& tbl,
                                              const std::uint32_t* cl, bool no_esc_table,
                                              std::uint8_t* out, std::size_t out_cap,
                                              ChunkEsc* esc_out,
                                              std::size_t& esc_count) noexcept {
  esc_count = 0U;
  if (out_cap < 16U) {
    return 0U;
  }
  const std::size_t q = n / 4U;
  std::uint32_t lens[4]{};
  std::size_t off = 16U;
  for (std::size_t s = 0U; s < 4U; ++s) {
    const std::size_t start = s * q;
    const std::size_t cnt = (s == 3U) ? (n - start) : q;
    const std::size_t sz =
        no_esc_table ? huff_encode_block_noesc(in + start, cnt, cl, out + off, out_cap - off)
                     : huff_encode_block(in + start, cnt, start, tbl, cl, out + off, out_cap - off,
                                         esc_out, esc_count);
    if (sz == 0U) {
      return 0U;
    }
    lens[s] = static_cast<std::uint32_t>(sz);
    off += sz;
  }
  std::memcpy(out, lens, 16U);
  return off;
}

// Fast 4-stream interleaved 11-bit up-to-6-symbol LUT decoder (zero escape branches in hot loop!).
[[nodiscard]] __attribute__((noinline)) inline bool huff4_decode_noesc(
    const std::uint8_t* __restrict in, std::size_t in_size, const HuffTables& tbl,
    const std::array<std::uint64_t, kHuffDec6Size>& dec6, std::uint8_t* __restrict out,
    std::size_t n) noexcept {
  if (in_size < 16U) {
    return false;
  }
  std::uint32_t lens[4]{};
  std::memcpy(lens, in, 16U);
  const std::uint8_t* p0 = in + 16U;
  if (lens[0] > in_size - 16U) return false;
  const std::uint8_t* p1 = p0 + lens[0];
  if (lens[1] > in_size - (16U + lens[0])) return false;
  const std::uint8_t* p2 = p1 + lens[1];
  const std::size_t used2 = 16U + lens[0] + lens[1];
  if (lens[2] > in_size - used2) return false;
  const std::uint8_t* p3 = p2 + lens[2];
  const std::size_t used3 = used2 + lens[2];
  if (lens[3] > in_size - used3) return false;

  const std::uint8_t* const e0 = p1;
  const std::uint8_t* const e1 = p2;
  const std::uint8_t* const e2 = p3;
  const std::uint8_t* const e3 = p3 + lens[3];

  const std::size_t q = n / 4U;
  std::uint8_t* d0 = out;
  std::uint8_t* d1 = out + q;
  std::uint8_t* d2 = out + 2U * q;
  std::uint8_t* d3 = out + 3U * q;
  std::uint8_t* const de0 = d1;
  std::uint8_t* const de1 = d2;
  std::uint8_t* const de2 = d3;
  std::uint8_t* const de3 = out + n;

  std::uint64_t b0 = 0U, b1 = 0U, b2 = 0U, b3 = 0U;
  std::uint64_t n0 = 0U, n1 = 0U, n2 = 0U, n3 = 0U;
  const std::uint64_t* __restrict dtbl = dec6.data();
  constexpr std::uint32_t kMask11 = kHuffDec6Size - 1U;
  constexpr std::size_t kGuard = 5U * 6U + 8U;

  if (lens[0] >= 8U && lens[1] >= 8U && lens[2] >= 8U && lens[3] >= 8U && q >= kGuard) {
    const std::uint8_t* const pe0 = e0 - 8U;
    const std::uint8_t* const pe1 = e1 - 8U;
    const std::uint8_t* const pe2 = e2 - 8U;
    const std::uint8_t* const pe3 = e3 - 8U;
    std::uint8_t* const dl0 = de0 - kGuard;
    std::uint8_t* const dl1 = de1 - kGuard;
    std::uint8_t* const dl2 = de2 - kGuard;
    std::uint8_t* const dl3 = de3 - kGuard;

    while (p0 <= pe0 && p1 <= pe1 && p2 <= pe2 && p3 <= pe3 && d0 <= dl0 && d1 <= dl1 && d2 <= dl2 &&
           d3 <= dl3) {
      std::uint64_t r0 = 0U, r1 = 0U, r2 = 0U, r3 = 0U;
      std::memcpy(&r0, p0, 8U);
      std::memcpy(&r1, p1, 8U);
      std::memcpy(&r2, p2, 8U);
      std::memcpy(&r3, p3, 8U);
      b0 |= r0 << n0;
      p0 += (63U - n0) >> 3U;
      n0 |= 56U;
      b1 |= r1 << n1;
      p1 += (63U - n1) >> 3U;
      n1 |= 56U;
      b2 |= r2 << n2;
      p2 += (63U - n2) >> 3U;
      n2 |= 56U;
      b3 |= r3 << n3;
      p3 += (63U - n3) >> 3U;
      n3 |= 56U;

      std::uint64_t c0 = 0U, c1 = 0U, c2 = 0U, c3 = 0U;
      for (int k = 0; k < 5; ++k) {
        const std::uint64_t v0 = dtbl[b0 & kMask11];
        const std::uint64_t v1 = dtbl[b1 & kMask11];
        const std::uint64_t v2 = dtbl[b2 & kMask11];
        const std::uint64_t v3 = dtbl[b3 & kMask11];
        const std::uint32_t k0 = static_cast<std::uint32_t>(v0 >> 48U) & 0xFFU;
        const std::uint32_t k1 = static_cast<std::uint32_t>(v1 >> 48U) & 0xFFU;
        const std::uint32_t k2 = static_cast<std::uint32_t>(v2 >> 48U) & 0xFFU;
        const std::uint32_t k3 = static_cast<std::uint32_t>(v3 >> 48U) & 0xFFU;
        std::memcpy(d0, &v0, 8U);
        d0 += v0 >> 56U;
        b0 >>= k0;
        c0 += k0;
        std::memcpy(d1, &v1, 8U);
        d1 += v1 >> 56U;
        b1 >>= k1;
        c1 += k1;
        std::memcpy(d2, &v2, 8U);
        d2 += v2 >> 56U;
        b2 >>= k2;
        c2 += k2;
        std::memcpy(d3, &v3, 8U);
        d3 += v3 >> 56U;
        b3 >>= k3;
        c3 += k3;
      }
      n0 -= c0;
      n1 -= c1;
      n2 -= c2;
      n3 -= c3;
    }
  }

  constexpr std::uint32_t kMask10 = kHuffTableSize - 1U;
  auto finish_stream = [&](const std::uint8_t* p, const std::uint8_t* end, std::uint8_t* d,
                           std::uint8_t* dend, std::uint64_t bb, std::uint64_t nb) noexcept -> bool {
    while (d < dend) {
      while (nb <= 55U && p < end) {
        bb |= static_cast<std::uint64_t>(*p++) << nb;
        nb += 8U;
      }
      const std::uint16_t e = tbl.dec[bb & kMask10];
      const std::uint32_t l = static_cast<std::uint32_t>(e) >> 8U;
      if (l == 0U || nb < l) {
        return false;
      }
      bb >>= l;
      nb -= l;
      *d++ = static_cast<std::uint8_t>(e);
    }
    return true;
  };
  return finish_stream(p0, e0, d0, de0, b0, n0) && finish_stream(p1, e1, d1, de1, b1, n1) &&
         finish_stream(p2, e2, d2, de2, b2, n2) && finish_stream(p3, e3, d3, de3, b3, n3);
}

#if METAFLUX_NVME_CODEC_X86_SIMD
// Shared 1+2+2 (top 7, rank 7=esc) rank compressor: writes m0 (8B), t1 (pack2b), t2 (pack2b), esc.
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
s122_pack_rank_avx512(__m512i ae, __m512i rank, std::uint8_t* __restrict m0_out,
                      std::uint8_t*& t1p, std::uint8_t*& t2p, std::uint8_t* __restrict esc_out,
                      std::size_t& en) noexcept {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i c1 = _mm512_set1_epi8(1);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c7 = _mm512_set1_epi8(7);
  const std::uint64_t m0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(rank, zero));
  std::memcpy(m0_out, &m0, 8U);
  if (m0 != 0U) {
    const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
    const __m512i r1 = _mm512_subs_epu8(_mm512_maskz_compress_epi8(m0, rank), c1);
    const __m512i b1 = _mm512_min_epu8(r1, c3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(t1p), pack2b_avx512(b1));
    t1p += (ct1 + 3U) >> 2U;
    const __mmask64 mt2 = _mm512_cmpge_epu8_mask(rank, _mm512_set1_epi8(4));
    const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c7);
    if (mt2 != 0U) {
      const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
      const __m512i r2 =
          _mm512_maskz_compress_epi8(mt2, _mm512_subs_epu8(rank, _mm512_set1_epi8(4)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t2p), pack2b_avx512(_mm512_min_epu8(r2, c3)));
      t2p += (ct2 + 3U) >> 2U;
      if (me != 0U) {
        _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(me, ae));
        en += static_cast<std::size_t>(__builtin_popcountll(me));
      }
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
s122_unpack_rank_avx512(std::uint64_t m0, const std::uint8_t*& t1p,
                        const std::uint8_t* t1_end, const std::uint8_t*& t2p,
                        const std::uint8_t* t2_end, const std::uint8_t* esc_in,
                        std::size_t esc_total, std::size_t& en, __m512i dlut,
                        __m512i& ae_out) noexcept {
  const __m512i c1 = _mm512_set1_epi8(1);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c7 = _mm512_set1_epi8(7);
  __m512i rank = _mm512_setzero_si512();
  if (__builtin_expect(m0 != 0U, 1)) {
    const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
    const std::size_t need_t1 = (ct1 + 3U) >> 2U;
    const std::size_t rem_t1 = static_cast<std::size_t>(t1_end - t1p);
    __m128i t1_raw;
    if (__builtin_expect(rem_t1 >= 16U, 1)) {
      t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t1p));
    } else {
      if (need_t1 > rem_t1) return false;
      std::uint8_t tmp[16]{};
      std::memcpy(tmp, t1p, rem_t1);
      t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
    }
    t1p += need_t1;
    __m512i b1 = unpack2b_avx512(t1_raw);
    const __mmask64 valid_t1 = _bzhi_u64(~UINT64_C(0), ct1);
    const __mmask64 mt2 = _mm512_mask_cmpeq_epi8_mask(valid_t1, b1, c3);
    if (__builtin_expect(mt2 != 0U, 0)) {
      const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
      const std::size_t need_t2 = (ct2 + 3U) >> 2U;
      const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
      __m128i t2_raw;
      if (__builtin_expect(rem_t2 >= 16U, 1)) {
        t2_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t2p));
      } else {
        if (need_t2 > rem_t2) return false;
        std::uint8_t tmp[16]{};
        std::memcpy(tmp, t2p, rem_t2);
        t2_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
      }
      t2p += need_t2;
      const __m512i t2_u = unpack2b_avx512(t2_raw);
      b1 = _mm512_mask_expand_epi8(b1, mt2, _mm512_add_epi8(t2_u, c3));
    }
    rank = _mm512_mask_expand_epi8(rank, m0, _mm512_add_epi8(b1, c1));
  }
  __m512i ae = _mm512_shuffle_epi8(dlut, rank);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c7);
  const std::size_t rem_esc = esc_total - en;
  if (__builtin_expect(rem_esc >= 64U, 1)) {
    const __m512i ev = _mm512_loadu_si512(esc_in + en);
    en += static_cast<std::size_t>(__builtin_popcountll(me));
    ae = _mm512_mask_expand_epi8(ae, me, ev);
  } else if (__builtin_expect(me != 0U, 0)) {
    const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
    if (ce > rem_esc) return false;
    alignas(64) std::uint8_t etmp[64]{};
    std::memcpy(etmp, esc_in + en, ce);
    en += ce;
    ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
  }
  ae_out = ae;
  return true;
}

// Shared 2+2+4 (top 21, rank 21=esc) rank compressor: writes b2_t0 (16B), t1 (pack2b), t2 (nib), esc.
// Unconditional 16B/32B stores avoid n1/n2<=8 branches & movq hops while staying strictly within
// exact worst-case bounds (t1: n_elems/4 bytes, t2: n_elems/2 bytes; callers also add +64U slack).
#define MF_S224_PACK_RANK_RET_BODY(PACK2B_FN, MASK_AE_1F)                                        \
  const __m512i c3 = _mm512_set1_epi8(3);                                                        \
  const __m512i c6 = _mm512_set1_epi8(6);                                                        \
  const __m512i c21 = _mm512_set1_epi8(21);                                                      \
  const __m512i base = _mm512_min_epu8(rank, c3);                                                \
  const __mmask64 mt1 = _mm512_cmpge_epu8_mask(rank, c3);                                        \
  const __mmask64 mt2 = _mm512_cmpge_epu8_mask(rank, c6);                                        \
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c21);                                        \
  const __m128i p0 = PACK2B_FN(base);                                                            \
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1));                         \
  const unsigned n1 = (ct1 + 3U) >> 2U;                                                          \
  const __m512i r1 =                                                                             \
      _mm512_maskz_compress_epi8(mt1, _mm512_min_epu8(_mm512_subs_epu8(rank, c3), c3));          \
  const __m128i p1 = PACK2B_FN(r1);                                                              \
  _mm_storeu_si128(reinterpret_cast<__m128i*>(t1p), p1);                                         \
  t1p += n1;                                                                                     \
  const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));                         \
  const unsigned n2 = (ct2 + 1U) >> 1U;                                                          \
  const __m512i r2 = _mm512_maskz_compress_epi8(mt2, _mm512_sub_epi8(rank, c6));                 \
  const __m512i pk16 = _mm512_maddubs_epi16(r2, _mm512_set1_epi16(0x1001));                      \
  const __m256i p2 = _mm512_cvtepi16_epi8(pk16);                                                 \
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), p2);                                      \
  t2p += n2;                                                                                     \
  if (__builtin_expect(me != 0U, 0)) {                                                           \
    const unsigned ce = static_cast<unsigned>(__builtin_popcountll(me));                         \
    const __m512i ae_v = MASK_AE_1F ? _mm512_and_si512(ae, _mm512_set1_epi8(0x1F)) : ae;         \
    const __m512i ev = _mm512_maskz_compress_epi8(me, ae_v);                                     \
    const auto w =                                                                               \
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(ev)));               \
    std::memcpy(esc_out + en, &w, 8U);                                                           \
    if (__builtin_expect(ce > 8U, 0)) {                                                          \
      _mm512_storeu_si512(esc_out + en, ev);                                                     \
    }                                                                                            \
    en += ce;                                                                                    \
  }                                                                                              \
  return p0;

template <bool kMaskAe1F = false>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline __m128i
s224_pack_rank_ret_avx512(__m512i ae, __m512i rank, std::uint8_t*& t1p, std::uint8_t*& t2p,
                          std::uint8_t* __restrict esc_out, std::size_t& en) noexcept {
  MF_S224_PACK_RANK_RET_BODY(pack2b_avx512, kMaskAe1F)
}

template <bool kMaskAe1F = false>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni")))
inline __m128i s224_pack_rank_ret_vnni_avx512(__m512i ae, __m512i rank, std::uint8_t*& t1p,
                                              std::uint8_t*& t2p, std::uint8_t* __restrict esc_out,
                                              std::size_t& en) noexcept {
  MF_S224_PACK_RANK_RET_BODY(pack2b_vnni_avx512, kMaskAe1F)
}
#undef MF_S224_PACK_RANK_RET_BODY

template <bool kMaskAe1F = false>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
s224_pack_rank_avx512(__m512i ae, __m512i rank, std::uint8_t* __restrict b2_t0_out,
                      std::uint8_t*& t1p, std::uint8_t*& t2p, std::uint8_t* __restrict esc_out,
                      std::size_t& en) noexcept {
  _mm_storeu_si128(reinterpret_cast<__m128i*>(b2_t0_out),
                   s224_pack_rank_ret_avx512<kMaskAe1F>(ae, rank, t1p, t2p, esc_out, en));
}

template <bool kMaskAe1F = false>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni")))
inline void s224_pack_rank_vnni_avx512(__m512i ae, __m512i rank,
                                       std::uint8_t* __restrict b2_t0_out, std::uint8_t*& t1p,
                                       std::uint8_t*& t2p, std::uint8_t* __restrict esc_out,
                                       std::size_t& en) noexcept {
  _mm_storeu_si128(reinterpret_cast<__m128i*>(b2_t0_out),
                   s224_pack_rank_ret_vnni_avx512<kMaskAe1F>(ae, rank, t1p, t2p, esc_out, en));
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline __m512i
s224_expand_esc_slow_avx512(__m512i exp8, __mmask64 me, const std::uint8_t* esc_in,
                            std::size_t esc_total, std::size_t& en, bool& ok) noexcept {
  const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
  if (ce > esc_total - en) {
    ok = false;
    return exp8;
  }
  alignas(64) std::uint8_t etmp[64]{};
  for (std::size_t j = 0U; j < ce; ++j) etmp[j] = esc_in[en + j];
  en += ce;
  return _mm512_mask_expand_epi8(exp8, me, _mm512_load_si512(etmp));
}

template <bool kHasEsc = true>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
s224_unpack_rank_vpermb_fast_avx512(const std::uint8_t* b2_t0_in, const std::uint8_t*& t1p,
                                    const std::uint8_t*& t2p, const std::uint8_t* esc_in,
                                    std::size_t esc_total, std::size_t& en, __m512i dlut,
                                    __m512i& ae_out, __mmask64* bad_esc = nullptr) noexcept {
  constexpr std::uint64_t kEvenBits = UINT64_C(0x5555555555555555);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c6 = _mm512_set1_epi8(6);
  const __m512i c21 = _mm512_set1_epi8(21);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  std::uint64_t b0 = 0U;
  std::uint64_t b1_w = 0U;
  std::memcpy(&b0, b2_t0_in, 8U);
  std::memcpy(&b1_w, b2_t0_in + 8U, 8U);
  const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_t0_in));
  // Compute mt1/ct1 in GPR in parallel with unpack2b to break the SIMD->kmov->popcnt chain.
  const std::uint64_t mt1_u64 = _pext_u64(b0 & (b0 >> 1U), kEvenBits) |
                                (_pext_u64(b1_w & (b1_w >> 1U), kEvenBits) << 32U);
  const __mmask64 mt1 = static_cast<__mmask64>(mt1_u64);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1_u64));
  const __m512i base = unpack2b_avx512(cb);
  std::uint64_t t1_lo = 0U;
  std::uint64_t t1_hi = 0U;
  std::memcpy(&t1_lo, t1p, 8U);
  std::memcpy(&t1_hi, t1p + 8U, 8U);
  const __m128i t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t1p));
  t1p += (ct1 + 3U) >> 2U;
  const __mmask64 valid_t1 = _bzhi_u64(~UINT64_C(0), ct1);
  // Compute raw_mt2/ct2 in GPR in parallel with unpack2b(t1_raw); _pdep_u64 consumes only ct1 bits.
  const std::uint64_t raw_mt2 = _pext_u64(t1_lo & (t1_lo >> 1U), kEvenBits) |
                                (_pext_u64(t1_hi & (t1_hi >> 1U), kEvenBits) << 32U);
  const unsigned ct2 =
      static_cast<unsigned>(__builtin_popcountll(raw_mt2 & static_cast<std::uint64_t>(valid_t1)));
  const __m512i b1 = unpack2b_avx512(t1_raw);
  const __m512i rank_t1 = _mm512_mask_expand_epi8(base, mt1, _mm512_add_epi8(b1, c3));
  const __mmask64 mt2_full = static_cast<__mmask64>(_pdep_u64(raw_mt2, mt1_u64));
  const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
  t2p += (ct2 + 1U) >> 1U;
  const __m512i t16 = _mm512_cvtepu8_epi16(tr);
  const __m512i t2_u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
  const __m512i rank = _mm512_mask_expand_epi8(rank_t1, mt2_full, _mm512_add_epi8(t2_u, c6));
  __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c21);
  if constexpr (kHasEsc) {
    if (__builtin_expect(me != 0U, 0)) {
      const std::size_t rem_esc = esc_total - en;
      if (__builtin_expect(rem_esc >= 64U, 1)) {
        const __m512i ev = _mm512_loadu_si512(esc_in + en);
        en += static_cast<std::size_t>(__builtin_popcountll(me));
        ae = _mm512_mask_expand_epi8(ae, me, ev);
      } else if (__builtin_expect((me & (me - 1U)) == 0U && rem_esc >= 1U, 1)) {
        ae = _mm512_mask_set1_epi8(ae, me, static_cast<char>(esc_in[en]));
        ++en;
      } else {
        bool ok = true;
        ae = s224_expand_esc_slow_avx512(ae, me, esc_in, esc_total, en, ok);
        if (!ok) return false;
      }
    }
  } else {
    (void)esc_in;
    (void)esc_total;
    (void)en;
    *bad_esc |= me;
  }
  ae_out = ae;
  return true;
}

template <bool kHasEsc = true, int kEscMode = 0>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline __m512i
s224_unpack_rank1_pad_avx512(const std::uint8_t* p0, const std::uint8_t*& t1p,
                             const std::uint8_t*& t2p, const std::uint8_t*& ep, __m512i dlut,
                             __mmask64* bad_esc = nullptr) noexcept {
  constexpr std::uint64_t kEvenBits = UINT64_C(0x5555555555555555);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c6 = _mm512_set1_epi8(6);
  const __m512i c21 = _mm512_set1_epi8(21);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  std::uint64_t b0 = 0U;
  std::uint64_t b1_w = 0U;
  std::memcpy(&b0, p0, 8U);
  std::memcpy(&b1_w, p0 + 8U, 8U);
  const std::uint64_t mt1_u64 = _pext_u64(b0 & (b0 >> 1U), kEvenBits) |
                                (_pext_u64(b1_w & (b1_w >> 1U), kEvenBits) << 32U);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1_u64));
  const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0));
  const __m512i base = unpack2b_avx512(cb);
  std::uint64_t t1_lo = 0U;
  std::uint64_t t1_hi = 0U;
  std::memcpy(&t1_lo, t1p, 8U);
  std::memcpy(&t1_hi, t1p + 8U, 8U);
  const __m128i t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t1p));
  t1p += (ct1 + 3U) >> 2U;
  const std::uint64_t raw_mt2 = _pext_u64(t1_lo & (t1_lo >> 1U), kEvenBits) |
                                (_pext_u64(t1_hi & (t1_hi >> 1U), kEvenBits) << 32U);
  const std::uint64_t valid_t1 = _bzhi_u64(~UINT64_C(0), ct1);
  const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(raw_mt2 & valid_t1));
  const __m512i b1 = unpack2b_avx512(t1_raw);
  const __m512i rank_t1 =
      _mm512_mask_expand_epi8(base, static_cast<__mmask64>(mt1_u64), _mm512_add_epi8(b1, c3));
  const __mmask64 mt2_full = static_cast<__mmask64>(_pdep_u64(raw_mt2, mt1_u64));
  const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
  t2p += (ct2 + 1U) >> 1U;
  const __m512i t16 = _mm512_cvtepu8_epi16(tr);
  const __m512i t2_u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
  const __m512i rank = _mm512_mask_expand_epi8(rank_t1, mt2_full, _mm512_add_epi8(t2_u, c6));
  __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c21);
  if constexpr (kHasEsc) {
    // kEscMode == 0: branchless vpexpandb; == 1: branch on me != 0 with 1-byte broadcast fast path
    // (0-cycle not-taken branch on sparse blocks; avoids vpexpandb+popcntq stalls on <=1 esc/block).
    if constexpr (kEscMode == 1) {
      if (__builtin_expect(me != 0U, 0)) {
        if (__builtin_expect((me & (me - 1U)) == 0U, 1)) {
          ae = _mm512_mask_set1_epi8(ae, me, static_cast<char>(*ep));
          ++ep;
        } else {
          const __m512i ev = _mm512_loadu_si512(ep);
          ep += static_cast<std::size_t>(__builtin_popcountll(me));
          ae = _mm512_mask_expand_epi8(ae, me, ev);
        }
      }
    } else {
      const __m512i ev = _mm512_loadu_si512(ep);
      ep += static_cast<std::size_t>(__builtin_popcountll(me));
      ae = _mm512_mask_expand_epi8(ae, me, ev);
    }
  } else {
    (void)ep;
    *bad_esc |= me;
  }
  return ae;
}

template <bool kHasEsc = true, int kEscMode = 0>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
s224_unpack_rank2_pad_avx512(const std::uint8_t* p0a, const std::uint8_t*& t1p,
                             const std::uint8_t*& t2p, const std::uint8_t*& ep, __m512i dlut,
                             __m512i& ae0, __m512i& ae1, __mmask64* bad_esc = nullptr) noexcept {
  // 2-block ILP breaks the serial b0->mt1->ct1->t1p->raw_mt2->ct2->t2p dependency chain
  // (callers guarantee t1p <= t1_end - 32U, t2p <= t2_end - 64U, and >= 128B escape slack).
  constexpr std::uint64_t kEvenBits = UINT64_C(0x5555555555555555);
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c6 = _mm512_set1_epi8(6);
  const __m512i c21 = _mm512_set1_epi8(21);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const std::uint8_t* p0b = p0a + 16U;
  std::uint64_t a0 = 0U, a1 = 0U, b0 = 0U, b1_w = 0U;
  std::memcpy(&a0, p0a, 8U);
  std::memcpy(&a1, p0a + 8U, 8U);
  std::memcpy(&b0, p0b, 8U);
  std::memcpy(&b1_w, p0b + 8U, 8U);
  const std::uint64_t mt1a = _pext_u64(a0 & (a0 >> 1U), kEvenBits) |
                             (_pext_u64(a1 & (a1 >> 1U), kEvenBits) << 32U);
  const std::uint64_t mt1b = _pext_u64(b0 & (b0 >> 1U), kEvenBits) |
                             (_pext_u64(b1_w & (b1_w >> 1U), kEvenBits) << 32U);
  const unsigned ct1a = static_cast<unsigned>(__builtin_popcountll(mt1a));
  const unsigned ct1b = static_cast<unsigned>(__builtin_popcountll(mt1b));
  const std::uint8_t* t1a = t1p;
  const std::uint8_t* t1b = t1p + ((ct1a + 3U) >> 2U);
  t1p = t1b + ((ct1b + 3U) >> 2U);
  std::uint64_t t1a0 = 0U, t1a1 = 0U, t1b0 = 0U, t1b1 = 0U;
  std::memcpy(&t1a0, t1a, 8U);
  std::memcpy(&t1a1, t1a + 8U, 8U);
  std::memcpy(&t1b0, t1b, 8U);
  std::memcpy(&t1b1, t1b + 8U, 8U);
  const std::uint64_t rmt2a = _pext_u64(t1a0 & (t1a0 >> 1U), kEvenBits) |
                              (_pext_u64(t1a1 & (t1a1 >> 1U), kEvenBits) << 32U);
  const std::uint64_t rmt2b = _pext_u64(t1b0 & (t1b0 >> 1U), kEvenBits) |
                              (_pext_u64(t1b1 & (t1b1 >> 1U), kEvenBits) << 32U);
  const unsigned ct2a =
      static_cast<unsigned>(__builtin_popcountll(rmt2a & _bzhi_u64(~UINT64_C(0), ct1a)));
  const unsigned ct2b =
      static_cast<unsigned>(__builtin_popcountll(rmt2b & _bzhi_u64(~UINT64_C(0), ct1b)));
  const std::uint8_t* t2a = t2p;
  const std::uint8_t* t2b = t2p + ((ct2a + 1U) >> 1U);
  t2p = t2b + ((ct2b + 1U) >> 1U);
  auto finish = [&](const std::uint8_t* pk, const std::uint8_t* t1k, const std::uint8_t* t2k,
                    std::uint64_t mt1k, std::uint64_t rmt2k, unsigned ct2k)
      __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) noexcept
      -> __m512i {
    const __m512i base = unpack2b_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
    const __m512i bv = unpack2b_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t1k)));
    const __m512i rt1 =
        _mm512_mask_expand_epi8(base, static_cast<__mmask64>(mt1k), _mm512_add_epi8(bv, c3));
    const __mmask64 mt2f = static_cast<__mmask64>(_pdep_u64(rmt2k, mt1k));
    // >92% of #212 m13/m26 blocks have t2 <= 2 B (ct2 <= 4); 8B load avoids 32B cross-line splits.
    const __m512i t16 =
        __builtin_expect(ct2k <= 16U, 1)
            ? _mm512_cvtepu8_epi16(
                  _mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2k))))
            : _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2k)));
    const __m512i t2u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
    const __m512i rank = _mm512_mask_expand_epi8(rt1, mt2f, _mm512_add_epi8(t2u, c6));
    __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
    const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c21);
    if constexpr (kHasEsc) {
      if constexpr (kEscMode == 1) {
        if (__builtin_expect(me != 0U, 0)) {
          if (__builtin_expect((me & (me - 1U)) == 0U, 1)) {
            ae = _mm512_mask_set1_epi8(ae, me, static_cast<char>(*ep));
            ++ep;
          } else {
            const __m512i ev = _mm512_loadu_si512(ep);
            ep += static_cast<std::size_t>(__builtin_popcountll(me));
            ae = _mm512_mask_expand_epi8(ae, me, ev);
          }
        }
      } else {
        const __m512i ev = _mm512_loadu_si512(ep);
        ep += static_cast<std::size_t>(__builtin_popcountll(me));
        ae = _mm512_mask_expand_epi8(ae, me, ev);
      }
    } else {
      (void)ep;
      *bad_esc |= me;
    }
    return ae;
  };
  ae0 = finish(p0a, t1a, t2a, mt1a, rmt2a, ct2a);
  ae1 = finish(p0b, t1b, t2b, mt1b, rmt2b, ct2b);
}

template <bool kHasEsc = true, bool kBranchEsc = true>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
s224_unpack_rank4_pad_avx512(const std::uint8_t* b2_t0_in, const std::uint8_t*& t1p,
                             const std::uint8_t*& t2p, const std::uint8_t*& ep, __m512i dlut,
                             __m512i ae_out[4], __mmask64* bad_esc = nullptr) noexcept {
  // Sequential 1-block padded unpack eliminates the 3-stage GPR array spills (174->98 in m13).
  for (int k = 0; k < 4; ++k) {
    ae_out[k] = s224_unpack_rank1_pad_avx512<kHasEsc, kBranchEsc ? 1 : 0>(
        b2_t0_in + k * 16, t1p, t2p, ep, dlut, bad_esc);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
s224_unpack_rank_avx512(const std::uint8_t* b2_t0_in, const std::uint8_t*& t1p,
                        const std::uint8_t* t1_end, const std::uint8_t*& t2p,
                        const std::uint8_t* t2_end, const std::uint8_t* esc_in,
                        std::size_t esc_total, std::size_t& en, __m512i dlut,
                        __m512i& ae_out) noexcept {
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c21 = _mm512_set1_epi8(21);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2_t0_in));
  const __m512i base = unpack2b_avx512(cb);
  __m512i rank = base;
  const __mmask64 mt1 = _mm512_cmpeq_epi8_mask(base, c3);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1));
  const std::size_t need_t1 = (ct1 + 3U) >> 2U;
  const std::size_t rem_t1 = static_cast<std::size_t>(t1_end - t1p);
  __m128i t1_raw = _mm_setzero_si128();
  bool have_t1 = false;
  if (__builtin_expect(rem_t1 >= 16U, 1)) {
    t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t1p));
    have_t1 = true;
  } else if (mt1 != 0U) {
    if (need_t1 > rem_t1) return false;
    std::uint8_t tmp[16]{};
    std::memcpy(tmp, t1p, rem_t1);
    t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
    have_t1 = true;
  }
  if (__builtin_expect(have_t1, 1)) {
    t1p += need_t1;
    __m512i b1 = unpack2b_avx512(t1_raw);
    const __mmask64 valid_t1 = _bzhi_u64(~UINT64_C(0), ct1);
    const __mmask64 mt2 = _mm512_mask_cmpeq_epi8_mask(valid_t1, b1, c3);
    const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
    const std::size_t need_t2 = (ct2 + 1U) >> 1U;
    const __m512i c6 = _mm512_set1_epi8(6);
    const __m512i rank_t1 = _mm512_mask_expand_epi8(base, mt1, _mm512_add_epi8(b1, c3));
    const __mmask64 mt2_full = _mm512_cmpeq_epi8_mask(rank_t1, c6);
    rank = rank_t1;
    const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
    if (__builtin_expect(rem_t2 >= 32U, 1)) {
      const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      t2p += need_t2;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i t2_u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
      rank = _mm512_mask_expand_epi8(rank_t1, mt2_full, _mm512_add_epi8(t2_u, c6));
    } else if (mt2 != 0U) {
      if (need_t2 > rem_t2) return false;
      std::uint8_t tmp[32]{};
      if (rem_t2 > 0U) std::memcpy(tmp, t2p, rem_t2);
      const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp));
      t2p += need_t2;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i t2_u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
      rank = _mm512_mask_expand_epi8(rank_t1, mt2_full, _mm512_add_epi8(t2_u, c6));
    }
  }
  __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c21);
  const std::size_t rem_esc = esc_total - en;
  if (__builtin_expect(rem_esc >= 64U, 1)) {
    const __m512i ev = _mm512_loadu_si512(esc_in + en);
    en += static_cast<std::size_t>(__builtin_popcountll(me));
    ae = _mm512_mask_expand_epi8(ae, me, ev);
  } else if (__builtin_expect(me != 0U, 0)) {
    const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
    if (ce > rem_esc) return false;
    alignas(64) std::uint8_t etmp[64]{};
    std::memcpy(etmp, esc_in + en, ce);
    en += ce;
    ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
  }
  ae_out = ae;
  return true;
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
zmm_nt_emit_local(__m512i v, std::uint8_t* lo_dst, std::size_t& lo_written, std::size_t lo_lead,
                  __m512i& lo_prev, __m512i lo_shift, bool& lo_first,
                  std::uint8_t* head_buf) noexcept {
  if (__builtin_expect(lo_first, 0)) {
    lo_first = false;
    lo_prev = v;
    if (lo_lead > 0U) {
      _mm512_store_si512(head_buf, v);
    }
  } else {
    const __m512i aligned =
        (lo_lead == 0U) ? lo_prev : _mm512_permutex2var_epi8(lo_prev, lo_shift, v);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(lo_dst + lo_written), aligned);
    lo_written += 64U;
    lo_prev = v;
  }
}

#define MF_FP32_S122_S224_ENC_BODY(S224_PACK_FN)                                                 \
  const __m512i idx_lo0 = _mm512_set_epi16(                                                      \
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,                            \
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);                                \
  const __m512i idx_hi16 = _mm512_set_epi16(                                                     \
      63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33,                            \
      31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);                                \
  const __m512i idx_even = _mm512_set_epi8(                                                      \
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,              \
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,                            \
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,                            \
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);                                \
  const __m512i idx_odd = _mm512_add_epi8(idx_even, _mm512_set1_epi8(1));                        \
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);                                         \
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);                                   \
  const __m512i m7f = _mm512_set1_epi8(0x7F);                                                    \
  std::uint8_t* t1p = t1_out;                                                                    \
  std::uint8_t* t2p = t2_out;                                                                    \
  std::size_t en = 0U;                                                                           \
  std::uint64_t any_neg = 0U;                                                                    \
  std::uint64_t all_neg = ~UINT64_C(0);                                                          \
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;                                 \
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;                                       \
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : _mm512_setzero_si512();                             \
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : _mm512_setzero_si512();                 \
  bool lo_first = kHasLoNt ? lo_nt->first : true;                                                \
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;                                  \
  const bool has_b2_nt = kHasLoNt && (b2_nt != nullptr);                                         \
  std::uint8_t* b2_dst = has_b2_nt ? b2_nt->stream_dst : nullptr;                                \
  std::size_t b2_written = has_b2_nt ? b2_nt->written : 0U;                                      \
  __m512i b2_prev = has_b2_nt ? b2_nt->prev : _mm512_setzero_si512();                            \
  bool b2_first = has_b2_nt ? b2_nt->first : true;                                               \
  std::uint8_t* b2_head = has_b2_nt ? b2_nt->head_buf : nullptr;                                 \
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {                                      \
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);                                         \
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);                                   \
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);                                  \
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);                                  \
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);                               \
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);                               \
    if constexpr (kHasLoNt) {                                                                    \
      zmm_nt_emit_local(l0, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,          \
                        lo_first, lo_head);                                                      \
      zmm_nt_emit_local(l1, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,          \
                        lo_first, lo_head);                                                      \
    } else {                                                                                     \
      _mm512_storeu_si512(lo16 + i * 2U, l0);                                                    \
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);                                              \
    }                                                                                            \
    const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);                              \
    const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);                              \
    const __m512i b2v = _mm512_permutex2var_epi8(h0, idx_even, h1);                              \
    if constexpr (kHasLoNt) {                                                                    \
      if (has_b2_nt) {                                                                           \
        zmm_nt_emit_local(b2v, b2_dst, b2_written, kLeadZero ? 0U : 1U, b2_prev, lo_shift,       \
                          b2_first, b2_head);                                                    \
      } else {                                                                                   \
        _mm512_storeu_si512(b2 + i, b2v);                                                        \
      }                                                                                          \
    } else {                                                                                     \
      _mm512_storeu_si512(b2 + i, b2v);                                                          \
    }                                                                                            \
    const __m512i b3 = _mm512_permutex2var_epi8(h0, idx_odd, h1);                                \
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(b3));                \
    any_neg |= sm;                                                                               \
    all_neg &= sm;                                                                               \
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);                                                   \
    const __m512i ae = _mm512_and_si512(b3, m7f);                                                \
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);                           \
    if constexpr (kIsS224) {                                                                     \
      S224_PACK_FN(ae, rank, t0_out + i / 4U, t1p, t2p, esc_out, en);                            \
    } else {                                                                                     \
      s122_pack_rank_avx512(ae, rank, t0_out + (i >> 3U), t1p, t2p, esc_out, en);                \
    }                                                                                            \
  }                                                                                              \
  if constexpr (kHasLoNt) {                                                                      \
    lo_nt->prev = lo_prev;                                                                       \
    lo_nt->written = lo_written;                                                                 \
    lo_nt->first = lo_first;                                                                     \
    if (has_b2_nt) {                                                                             \
      b2_nt->prev = b2_prev;                                                                     \
      b2_nt->written = b2_written;                                                               \
      b2_nt->first = b2_first;                                                                   \
    }                                                                                            \
  }                                                                                              \
  sign_mode = (any_neg == 0U)                                                                    \
                  ? kSignModeAllPos                                                              \
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);              \
  t1_sz = static_cast<std::size_t>(t1p - t1_out);                                                \
  t2_sz = static_cast<std::size_t>(t2p - t2_out);                                                \
  esc_n = en;

template <bool kIsS224, bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
fp32_s122_or_s224_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_floats,
                                     const std::uint8_t enc_lut128[128],
                                     std::uint8_t* __restrict lo16, std::uint8_t* __restrict b2,
                                     std::uint8_t* __restrict t0_out,
                                     std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                     std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                     std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                     std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                     ZmmNtStreamer* lo_nt,
                                     ZmmNtStreamer* b2_nt = nullptr) noexcept {
  MF_FP32_S122_S224_ENC_BODY(s224_pack_rank_avx512)
}

template <bool kIsS224, bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni"))) inline void
fp32_s122_or_s224_encode_vnni_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_floats,
                                          const std::uint8_t enc_lut128[128],
                                          std::uint8_t* __restrict lo16,
                                          std::uint8_t* __restrict b2,
                                          std::uint8_t* __restrict t0_out,
                                          std::uint8_t* __restrict sgn_out,
                                          std::uint32_t& sign_mode,
                                          std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                          std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                          std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                          ZmmNtStreamer* lo_nt,
                                          ZmmNtStreamer* b2_nt = nullptr) noexcept {
  MF_FP32_S122_S224_ENC_BODY(s224_pack_rank_vnni_avx512)
}
#undef MF_FP32_S122_S224_ENC_BODY

template <bool kIsS224>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
fp32_s122_or_s224_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                                const std::uint8_t enc_lut128[128],
                                std::uint8_t* __restrict lo16, std::uint8_t* __restrict b2,
                                std::uint8_t* __restrict t0_out, std::uint8_t* __restrict sgn_out,
                                std::uint32_t& sign_mode, std::uint8_t* __restrict t1_out,
                                std::size_t& t1_sz, std::uint8_t* __restrict t2_out,
                                std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                                std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr,
                                ZmmNtStreamer* b2_nt = nullptr) noexcept {
  const bool use_vnni = kIsS224 && has_avx512vnni();
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      if (use_vnni) {
        fp32_s122_or_s224_encode_vnni_avx512_impl<kIsS224, true, true>(
            src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
            t2_sz, esc_out, esc_n, lo_nt, b2_nt);
      } else {
        fp32_s122_or_s224_encode_avx512_impl<kIsS224, true, true>(
            src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
            t2_sz, esc_out, esc_n, lo_nt, b2_nt);
      }
    } else {
      if (use_vnni) {
        fp32_s122_or_s224_encode_vnni_avx512_impl<kIsS224, true, false>(
            src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
            t2_sz, esc_out, esc_n, lo_nt, b2_nt);
      } else {
        fp32_s122_or_s224_encode_avx512_impl<kIsS224, true, false>(
            src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
            t2_sz, esc_out, esc_n, lo_nt, b2_nt);
      }
    }
    return;
  }
  if (use_vnni) {
    fp32_s122_or_s224_encode_vnni_avx512_impl<kIsS224, false, false>(
        src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
        t2_sz, esc_out, esc_n, nullptr, nullptr);
    return;
  }
  fp32_s122_or_s224_encode_avx512_impl<kIsS224, false, false>(
      src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
      t2_sz, esc_out, esc_n, nullptr, nullptr);
}

template <bool kIsS224, std::uint32_t kSignMode, bool kNt, bool kHasEsc = true>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_s122_or_s224_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                                     const std::uint8_t* __restrict b2,
                                     const std::uint8_t* __restrict t0_in,
                                     const std::uint8_t* __restrict sgn_in,
                                     const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                     const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                     const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                     const std::uint8_t dec_lut64[64], std::size_t n_floats,
                                     std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i dlut =
      kIsS224 ? _mm512_loadu_si512(dec_lut64)
              : _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_lut64)));
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  __mmask64 bad_esc = 0U;
  std::size_t i = 0U;
  if constexpr (kIsS224) {
    if (t1_sz >= 16U && t2_sz >= 32U && n_floats >= 128U) {
      const __m512i pb0 = _mm512_set_epi8(
          95, 31, 94, 30, 93, 29, 92, 28, 91, 27, 90, 26, 89, 25, 88, 24,
          87, 23, 86, 22, 85, 21, 84, 20, 83, 19, 82, 18, 81, 17, 80, 16,
          79, 15, 78, 14, 77, 13, 76, 12, 75, 11, 74, 10, 73, 9, 72, 8,
          71, 7, 70, 6, 69, 5, 68, 4, 67, 3, 66, 2, 65, 1, 64, 0);
      const __m512i pb1 = _mm512_add_epi8(pb0, _mm512_set1_epi8(32));
      const __m512i pw0 = _mm512_set_epi16(
          47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8,
          39, 7, 38, 6, 37, 5, 36, 4, 35, 3, 34, 2, 33, 1, 32, 0);
      const __m512i pw1 = _mm512_add_epi16(pw0, _mm512_set1_epi16(16));
      const std::uint8_t* const t1_safe = t1_end - 16U;
      const std::uint8_t* const t2_safe = t2_end - 32U;
      if (t1_sz >= 32U && t2_sz >= 64U && n_floats >= 256U) {
        const std::uint8_t* const t1_safe2 = t1_end - 32U;
        const std::uint8_t* const t2_safe2 = t2_end - 64U;
        auto emit1 = [&](__m512i ae, std::size_t idx)
            __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) noexcept {
              __m512i b3 = ae;
              if constexpr (kSignMode == kSignModeMixed) {
                std::uint64_t sm = 0U;
                std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
                b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
              } else if constexpr (kSignMode == kSignModeAllNeg) {
                b3 = _mm512_or_si512(ae, m80);
              }
              const __m512i x2 = _mm512_loadu_si512(b2 + idx);
              const __m512i h0 = _mm512_permutex2var_epi8(x2, pb0, b3);
              const __m512i h1 = _mm512_permutex2var_epi8(x2, pb1, b3);
              const __m512i l0 = _mm512_loadu_si512(lo16 + idx * 2U);
              const __m512i l1 = _mm512_loadu_si512(lo16 + idx * 2U + 64U);
              store512_opt<kNt>(dst + idx * 4U, _mm512_permutex2var_epi16(l0, pw0, h0));
              store512_opt<kNt>(dst + idx * 4U + 64U, _mm512_permutex2var_epi16(l0, pw1, h0));
              store512_opt<kNt>(dst + idx * 4U + 128U, _mm512_permutex2var_epi16(l1, pw0, h1));
              store512_opt<kNt>(dst + idx * 4U + 192U, _mm512_permutex2var_epi16(l1, pw1, h1));
            };
        auto pf_m16 = [&](std::size_t idx) __attribute__((always_inline)) noexcept {
          if constexpr (kNt) {
            _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1024U), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1088U), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1152U), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1216U), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(b2 + idx + 512U), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(b2 + idx + 576U), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(t0_in + idx / 4U + 128U), _MM_HINT_NTA);
          }
        };
        if constexpr (kHasEsc) {
          alignas(64) std::uint8_t esc_pad[256];
          const std::size_t n_blocks = n_floats >> 6U;
          const bool use_branch_esc = (esc_total * 16U <= n_blocks);
          const std::uint8_t* ep = esc_in;
          if (esc_total > 128U) {
            const std::uint8_t* const ep_lim2 = esc_in + (esc_total - 128U);
            if (use_branch_esc) {
              for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2;
                   i += 128U) {
                pf_m16(i);
                __m512i ae0{}, ae1{};
                s224_unpack_rank2_pad_avx512<true, 1>(t0_in + i / 4U, t1p, t2p, ep, dlut, ae0,
                                                       ae1);
                emit1(ae0, i);
                emit1(ae1, i + 64U);
              }
            } else {
              for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2;
                   i += 128U) {
                pf_m16(i);
                __m512i ae0{}, ae1{};
                s224_unpack_rank2_pad_avx512<true, 0>(t0_in + i / 4U, t1p, t2p, ep, dlut, ae0,
                                                       ae1);
                emit1(ae0, i);
                emit1(ae1, i + 64U);
              }
            }
            en = static_cast<std::size_t>(ep - esc_in);
          }
          const std::size_t rem_esc = esc_total - en;
          if (i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && rem_esc <= 128U) {
            if (rem_esc > 0U) std::memcpy(esc_pad, esc_in + en, rem_esc);
            std::memset(esc_pad + rem_esc, 0, 128U);
            ep = esc_pad;
            const std::uint8_t* const ep_lim2_b = esc_pad + rem_esc;
            if (use_branch_esc) {
              for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2_b;
                   i += 128U) {
                pf_m16(i);
                __m512i ae0{}, ae1{};
                s224_unpack_rank2_pad_avx512<true, 1>(t0_in + i / 4U, t1p, t2p, ep, dlut, ae0,
                                                       ae1);
                emit1(ae0, i);
                emit1(ae1, i + 64U);
              }
            } else {
              for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2_b;
                   i += 128U) {
                pf_m16(i);
                __m512i ae0{}, ae1{};
                s224_unpack_rank2_pad_avx512<true, 0>(t0_in + i / 4U, t1p, t2p, ep, dlut, ae0,
                                                       ae1);
                emit1(ae0, i);
                emit1(ae1, i + 64U);
              }
            }
            const std::size_t used_esc = static_cast<std::size_t>(ep - esc_pad);
            if (__builtin_expect(used_esc > rem_esc, 0)) return false;
            en += used_esc;
          }
        } else {
          const std::uint8_t* ep_unused = nullptr;
          for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2; i += 128U) {
            pf_m16(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<false, 0>(t0_in + i / 4U, t1p, t2p, ep_unused, dlut, ae0,
                                                    ae1, &bad_esc);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        }
      }
      for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
        __m512i ae{};
        if (!s224_unpack_rank_vpermb_fast_avx512<kHasEsc>(t0_in + i / 4U, t1p, t2p, esc_in,
                                                          esc_total, en, dlut, ae, &bad_esc)) {
          return false;
        }
        __m512i b3 = ae;
        if constexpr (kSignMode == kSignModeMixed) {
          std::uint64_t sm = 0U;
          std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
          b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
        } else if constexpr (kSignMode == kSignModeAllNeg) {
          b3 = _mm512_or_si512(ae, m80);
        }
        const __m512i x2 = _mm512_loadu_si512(b2 + i);
        const __m512i h0 = _mm512_permutex2var_epi8(x2, pb0, b3);
        const __m512i h1 = _mm512_permutex2var_epi8(x2, pb1, b3);
        const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
        const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
        store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi16(l0, pw0, h0));
        store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi16(l0, pw1, h0));
        store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi16(l1, pw0, h1));
        store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi16(l1, pw1, h1));
      }
      if constexpr (!kHasEsc) {
        if (__builtin_expect(bad_esc != 0U, 0)) return false;
      }
    }
  }
  for (; i + 64U <= n_floats; i += 64U) {
    __m512i ae{};
    if constexpr (kIsS224) {
      if (!s224_unpack_rank_avx512(t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
                                   dlut, ae)) {
        return false;
      }
    } else {
      std::uint64_t m0 = 0U;
      std::memcpy(&m0, t0_in + (i >> 3U), 8U);
      if (!s122_unpack_rank_avx512(m0, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    }
    __m512i b3 = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(ae, sm, ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_or_si512(ae, m80);
    }
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <bool kIsS224, bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_s122_or_s224_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                                    const std::uint8_t enc_lut128[128],
                                    std::uint8_t* __restrict lo_out,
                                    std::uint8_t* __restrict t0_out,
                                    std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                    std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                    std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                    std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                    ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : _mm512_setzero_si512();
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : _mm512_setzero_si512();
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    if constexpr (kHasLoNt) {
      zmm_nt_emit_local(lv, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
    } else {
      _mm512_storeu_si512(lo_out + i, lv);
    }
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(h, m7f);
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);
    if constexpr (kIsS224) {
      s224_pack_rank_avx512(ae, rank, t0_out + i / 4U, t1p, t2p, esc_out, en);
    } else {
      s122_pack_rank_avx512(ae, rank, t0_out + (i >> 3U), t1p, t2p, esc_out, en);
    }
  }
  if constexpr (kHasLoNt) {
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

template <bool kIsS224>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_s122_or_s224_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                               const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo_out,
                               std::uint8_t* __restrict t0_out, std::uint8_t* __restrict sgn_out,
                               std::uint32_t& sign_mode, std::uint8_t* __restrict t1_out,
                               std::size_t& t1_sz, std::uint8_t* __restrict t2_out,
                               std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                               std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      u16_s122_or_s224_encode_avx512_impl<kIsS224, true, true>(
          src, n_elems, enc_lut128, lo_out, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
          t2_sz, esc_out, esc_n, lo_nt);
    } else {
      u16_s122_or_s224_encode_avx512_impl<kIsS224, true, false>(
          src, n_elems, enc_lut128, lo_out, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out,
          t2_sz, esc_out, esc_n, lo_nt);
    }
    return;
  }
  u16_s122_or_s224_encode_avx512_impl<kIsS224, false, false>(
      src, n_elems, enc_lut128, lo_out, t0_out, sgn_out, sign_mode, t1_out, t1_sz, t2_out, t2_sz,
      esc_out, esc_n, nullptr);
}

template <bool kIsS224, std::uint32_t kSignMode, bool kNt>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_s122_or_s224_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                                    const std::uint8_t* __restrict t0_in,
                                    const std::uint8_t* __restrict sgn_in,
                                    const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                    const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                    const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                    const std::uint8_t dec_lut64[64], std::size_t n_elems,
                                    std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i dlut =
      kIsS224 ? _mm512_loadu_si512(dec_lut64)
              : _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_lut64)));
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if constexpr (kIsS224) {
    if (t1_sz >= 16U && t2_sz >= 32U && n_elems >= 128U) {
      const std::uint8_t* const t1_safe = t1_end - 16U;
      const std::uint8_t* const t2_safe = t2_end - 32U;
      for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
        __m512i ae{};
        if (!s224_unpack_rank_vpermb_fast_avx512(t0_in + i / 4U, t1p, t2p, esc_in, esc_total, en,
                                                 dlut, ae)) {
          return false;
        }
        __m512i h = ae;
        if constexpr (kSignMode == kSignModeMixed) {
          std::uint64_t sm = 0U;
          std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
          h = _mm512_mask_add_epi8(ae, sm, ae, m80);
        } else if constexpr (kSignMode == kSignModeAllNeg) {
          h = _mm512_or_si512(ae, m80);
        }
        const __m512i l = _mm512_loadu_si512(lo_in + i);
        const __m512i u0 = _mm512_unpacklo_epi8(l, h);
        const __m512i u1 = _mm512_unpackhi_epi8(l, h);
        store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
        store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
      }
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    __m512i ae{};
    if constexpr (kIsS224) {
      if (!s224_unpack_rank_avx512(t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
                                   dlut, ae)) {
        return false;
      }
    } else {
      std::uint64_t m0 = 0U;
      std::memcpy(&m0, t0_in + (i >> 3U), 8U);
      if (!s122_unpack_rank_avx512(m0, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    }
    __m512i h = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      h = _mm512_mask_add_epi8(ae, sm, ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(ae, m80);
    }
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

#define MF_SE5_S224_ENC_BODY(PACK2B_FN, PACK_RANK_FN, PACK_RANK_RET_FN, TGT_STR)                 \
  const __m512i idx_lo = _mm512_set_epi8(                                                        \
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,              \
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,                            \
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,                            \
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);                                \
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));                           \
  const __m512i lut_raw = _mm512_loadu_si512(enc_lut64);                                         \
  /* Mirror enc_lut64[0..31] into [32..63]; vpermb ignores index bits [7:6], so se5 indexes */   \
  /* lut directly without masking by 0x1F on the hot path (mask only inside rare escape). */     \
  const __m512i lut = _mm512_shuffle_i64x2(lut_raw, lut_raw, 0x44);                              \
  const __m512i m03 = _mm512_set1_epi8(0x03);                                                    \
  std::uint8_t* t1p = t1_out;                                                                    \
  std::uint8_t* t2p = t2_out;                                                                    \
  std::size_t en = 0U;                                                                           \
  std::uint64_t any_neg = 0U;                                                                    \
  std::uint64_t all_neg = ~UINT64_C(0);                                                          \
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;                                 \
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;                                       \
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : _mm512_setzero_si512();                             \
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : _mm512_setzero_si512();                 \
  bool lo_first = kHasLoNt ? lo_nt->first : true;                                                \
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;                                  \
  if constexpr (kHasLoNt) {                                                                      \
    if (m2_nt != nullptr && t0_nt != nullptr && n_elems >= 256U) {                               \
      alignas(64) std::uint8_t ae_stg[256];                                                      \
      std::uint8_t* m2_dst = m2_nt->stream_dst;                                                  \
      std::size_t m2_written = m2_nt->written;                                                   \
      __m512i m2_prev = m2_nt->prev;                                                             \
      const bool m2_lz = (m2_nt->lead == 0U);                                                    \
      const __m512i m2_shift = m2_nt->shift_idx;                                                 \
      bool m2_first = m2_nt->first;                                                              \
      std::uint8_t* m2_head = m2_nt->head_buf;                                                   \
      std::uint8_t* t0_dst = t0_nt->stream_dst;                                                  \
      std::size_t t0_written = t0_nt->written;                                                   \
      __m512i t0_prev = t0_nt->prev;                                                             \
      const bool t0_lz = (t0_nt->lead == 0U);                                                    \
      const __m512i t0_shift = t0_nt->shift_idx;                                                 \
      bool t0_first = t0_nt->first;                                                              \
      std::uint8_t* t0_head = t0_nt->head_buf;                                                   \
      auto emit_nt_next = [&](__m512i v, std::uint8_t* __restrict dst_p, std::size_t& wr,        \
                              __m512i& prev_r, bool is_lz, __m512i sh_r)                         \
                              __attribute__((always_inline, target(TGT_STR))) noexcept {         \
        const __m512i aligned =                                                                  \
            (kLeadZero && is_lz) ? prev_r : _mm512_permutex2var_epi8(prev_r, sh_r, v);           \
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + wr), aligned);                    \
        wr += 64U;                                                                               \
        prev_r = v;                                                                              \
      };                                                                                         \
      auto emit_nt_first = [&](__m512i v, __m512i& prev_r, bool is_lz, std::uint8_t* head_p)     \
                               __attribute__((always_inline, target(TGT_STR))) noexcept {        \
        prev_r = v;                                                                              \
        if (!(kLeadZero && is_lz)) {                                                             \
          _mm512_store_si512(head_p, v);                                                         \
        }                                                                                        \
      };                                                                                         \
      const std::size_t main_elems = n_elems & ~std::size_t{255U};                               \
      auto mp1_one_ex =                                                                          \
          [&](std::size_t idx, std::size_t k, bool is_first_lo, std::uint64_t& sm_out)           \
              __attribute__((always_inline, target(TGT_STR))) noexcept -> __m128i {              \
        const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);                                   \
        const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);                             \
        const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);                             \
        if (is_first_lo) {                                                                       \
          emit_nt_first(lv, lo_prev, true, lo_head);                                             \
        } else {                                                                                 \
          emit_nt_next(lv, lo_dst, lo_written, lo_prev, true, lo_shift);                         \
        }                                                                                        \
        const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);                              \
        const __m512i se5 = _mm512_srli_epi16(h, 2);                                             \
        const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));             \
        any_neg |= sm;                                                                           \
        all_neg &= sm;                                                                           \
        sm_out = sm;                                                                             \
        _mm512_store_si512(ae_stg + k * 64U, se5);                                               \
        return PACK2B_FN(_mm512_and_si512(h, m03));                                              \
      };                                                                                         \
      auto mp2_one = [&](std::size_t k)                                                          \
                         __attribute__((always_inline, target(TGT_STR))) noexcept -> __m128i {   \
        const __m512i se5 = _mm512_load_si512(ae_stg + k * 64U);                                 \
        const __m512i rank = _mm512_permutexvar_epi8(se5, lut);                                  \
        return PACK_RANK_RET_FN<true>(se5, rank, t1p, t2p, esc_out, en);                         \
      };                                                                                         \
      std::size_t i = 0U;                                                                        \
      if (lo_first && m2_first && t0_first) {                                                    \
        std::uint64_t s0 = 0U, s1 = 0U, s2 = 0U, s3 = 0U;                                        \
        __m512i m2_acc0 = _mm512_castsi128_si512(mp1_one_ex(0U, 0U, true, s0));                  \
        m2_acc0 = _mm512_inserti32x4(m2_acc0, mp1_one_ex(64U, 1U, false, s1), 1);                \
        m2_acc0 = _mm512_inserti32x4(m2_acc0, mp1_one_ex(128U, 2U, false, s2), 2);               \
        m2_acc0 = _mm512_inserti32x4(m2_acc0, mp1_one_ex(192U, 3U, false, s3), 3);               \
        const __m256i sv0 = _mm256_set_epi64x(static_cast<long long>(s3),                        \
                                              static_cast<long long>(s2),                        \
                                              static_cast<long long>(s1),                        \
                                              static_cast<long long>(s0));                       \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sgn_out), sv0);                           \
        emit_nt_first(m2_acc0, m2_prev, m2_lz, m2_head);                                         \
        __m512i t0_acc0 = _mm512_castsi128_si512(mp2_one(0U));                                   \
        t0_acc0 = _mm512_inserti32x4(t0_acc0, mp2_one(1U), 1);                                   \
        t0_acc0 = _mm512_inserti32x4(t0_acc0, mp2_one(2U), 2);                                   \
        t0_acc0 = _mm512_inserti32x4(t0_acc0, mp2_one(3U), 3);                                   \
        emit_nt_first(t0_acc0, t0_prev, t0_lz, t0_head);                                         \
        lo_first = false;                                                                        \
        m2_first = false;                                                                        \
        t0_first = false;                                                                        \
        i = 256U;                                                                                \
      }                                                                                          \
      for (; i + 256U <= main_elems; i += 256U) {                                                \
        std::uint64_t s0 = 0U, s1 = 0U, s2 = 0U, s3 = 0U;                                        \
        __m512i m2_acc = _mm512_castsi128_si512(mp1_one_ex(i, 0U, false, s0));                   \
        m2_acc = _mm512_inserti32x4(m2_acc, mp1_one_ex(i + 64U, 1U, false, s1), 1);              \
        m2_acc = _mm512_inserti32x4(m2_acc, mp1_one_ex(i + 128U, 2U, false, s2), 2);             \
        m2_acc = _mm512_inserti32x4(m2_acc, mp1_one_ex(i + 192U, 3U, false, s3), 3);             \
        const __m256i sv = _mm256_set_epi64x(static_cast<long long>(s3),                         \
                                             static_cast<long long>(s2),                         \
                                             static_cast<long long>(s1),                         \
                                             static_cast<long long>(s0));                        \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sgn_out + (i >> 3U)), sv);                \
        emit_nt_next(m2_acc, m2_dst, m2_written, m2_prev, m2_lz, m2_shift);                      \
        __m512i t0_acc = _mm512_castsi128_si512(mp2_one(0U));                                    \
        t0_acc = _mm512_inserti32x4(t0_acc, mp2_one(1U), 1);                                     \
        t0_acc = _mm512_inserti32x4(t0_acc, mp2_one(2U), 2);                                     \
        t0_acc = _mm512_inserti32x4(t0_acc, mp2_one(3U), 3);                                     \
        emit_nt_next(t0_acc, t0_dst, t0_written, t0_prev, t0_lz, t0_shift);                      \
      }                                                                                          \
      m2_nt->prev = m2_prev;                                                                     \
      m2_nt->written = m2_written;                                                               \
      m2_nt->first = m2_first;                                                                   \
      t0_nt->prev = t0_prev;                                                                     \
      t0_nt->written = t0_written;                                                               \
      t0_nt->first = t0_first;                                                                   \
      for (; i + 64U <= n_elems; i += 64U) {                                                     \
        const __m512i v0 = _mm512_loadu_si512(src + i * 2U);                                     \
        const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);                               \
        const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);                             \
        zmm_nt_emit_local(lv, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,        \
                          lo_first, lo_head);                                                    \
        const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);                              \
        const __m512i se5 = _mm512_srli_epi16(h, 2);                                             \
        const __m512i h2 = _mm512_and_si512(h, m03);                                             \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(m2_out + i / 4U), PACK2B_FN(h2));            \
        const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));             \
        any_neg |= sm;                                                                           \
        all_neg &= sm;                                                                           \
        std::memcpy(sgn_out + (i >> 3U), &sm, 8U);                                               \
        const __m512i rank = _mm512_permutexvar_epi8(se5, lut);                                  \
        PACK_RANK_FN<true>(se5, rank, b2_t0 + i / 4U, t1p, t2p, esc_out, en);                    \
      }                                                                                          \
      lo_nt->prev = lo_prev;                                                                     \
      lo_nt->written = lo_written;                                                               \
      lo_nt->first = lo_first;                                                                   \
      sign_mode = (any_neg == 0U)                                                                \
                      ? kSignModeAllPos                                                          \
                      : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);          \
      t1_sz = static_cast<std::size_t>(t1p - t1_out);                                            \
      t2_sz = static_cast<std::size_t>(t2p - t2_out);                                            \
      esc_n = en;                                                                                \
      return;                                                                                    \
    }                                                                                            \
  }                                                                                              \
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {                                       \
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);                                         \
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);                                   \
    const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);                                 \
    if constexpr (kHasLoNt) {                                                                    \
      zmm_nt_emit_local(lv, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,          \
                        lo_first, lo_head);                                                      \
    } else {                                                                                     \
      _mm512_storeu_si512(lo_out + i, lv);                                                       \
    }                                                                                            \
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);                                  \
    const __m512i se5 = _mm512_srli_epi16(h, 2);                                                 \
    const __m512i h2 = _mm512_and_si512(h, m03);                                                 \
    _mm_storeu_si128(reinterpret_cast<__m128i*>(m2_out + i / 4U), PACK2B_FN(h2));                \
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));                 \
    any_neg |= sm;                                                                               \
    all_neg &= sm;                                                                               \
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);                                                   \
    const __m512i rank = _mm512_permutexvar_epi8(se5, lut);                                      \
    PACK_RANK_FN<true>(se5, rank, b2_t0 + i / 4U, t1p, t2p, esc_out, en);                        \
  }                                                                                              \
  if constexpr (kHasLoNt) {                                                                      \
    lo_nt->prev = lo_prev;                                                                       \
    lo_nt->written = lo_written;                                                                 \
    lo_nt->first = lo_first;                                                                     \
  }                                                                                              \
  sign_mode = (any_neg == 0U)                                                                    \
                  ? kSignModeAllPos                                                              \
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);              \
  t1_sz = static_cast<std::size_t>(t1p - t1_out);                                                \
  t2_sz = static_cast<std::size_t>(t2p - t2_out);                                                \
  esc_n = en;

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
se5_s224_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                            const std::uint8_t enc_lut64[64], std::uint8_t* __restrict lo_out,
                            std::uint8_t* __restrict m2_out, std::uint8_t* __restrict b2_t0,
                            std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                            std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                            std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                            std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                            ZmmNtStreamer* lo_nt, ZmmNtStreamer* m2_nt,
                            ZmmNtStreamer* t0_nt) noexcept {
  MF_SE5_S224_ENC_BODY(pack2b_avx512, s224_pack_rank_avx512, s224_pack_rank_ret_avx512,
                       "avx512f,avx512bw,avx512vbmi,avx512vbmi2")
}

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni"))) inline void
se5_s224_encode_vnni_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                                 const std::uint8_t enc_lut64[64], std::uint8_t* __restrict lo_out,
                                 std::uint8_t* __restrict m2_out, std::uint8_t* __restrict b2_t0,
                                 std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                 std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                 std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                 std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                 ZmmNtStreamer* lo_nt, ZmmNtStreamer* m2_nt,
                                 ZmmNtStreamer* t0_nt) noexcept {
  MF_SE5_S224_ENC_BODY(pack2b_vnni_avx512, s224_pack_rank_vnni_avx512,
                       s224_pack_rank_ret_vnni_avx512,
                       "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni")
}
#undef MF_SE5_S224_ENC_BODY

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
se5_s224_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                       const std::uint8_t enc_lut64[64], std::uint8_t* __restrict lo_out,
                       std::uint8_t* __restrict m2_out, std::uint8_t* __restrict b2_t0,
                       std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                       std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                       std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                       std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                       ZmmNtStreamer* lo_nt = nullptr, ZmmNtStreamer* m2_nt = nullptr,
                       ZmmNtStreamer* t0_nt = nullptr) noexcept {
  const bool use_vnni = has_avx512vnni();
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      if (use_vnni) {
        se5_s224_encode_vnni_avx512_impl<true, true>(src, n_elems, enc_lut64, lo_out, m2_out,
                                                     b2_t0, sgn_out, sign_mode, t1_out, t1_sz,
                                                     t2_out, t2_sz, esc_out, esc_n, lo_nt, m2_nt,
                                                     t0_nt);
      } else {
        se5_s224_encode_avx512_impl<true, true>(src, n_elems, enc_lut64, lo_out, m2_out, b2_t0,
                                                sgn_out, sign_mode, t1_out, t1_sz, t2_out, t2_sz,
                                                esc_out, esc_n, lo_nt, m2_nt, t0_nt);
      }
    } else {
      if (use_vnni) {
        se5_s224_encode_vnni_avx512_impl<true, false>(src, n_elems, enc_lut64, lo_out, m2_out,
                                                      b2_t0, sgn_out, sign_mode, t1_out, t1_sz,
                                                      t2_out, t2_sz, esc_out, esc_n, lo_nt, m2_nt,
                                                      t0_nt);
      } else {
        se5_s224_encode_avx512_impl<true, false>(src, n_elems, enc_lut64, lo_out, m2_out, b2_t0,
                                                 sgn_out, sign_mode, t1_out, t1_sz, t2_out, t2_sz,
                                                 esc_out, esc_n, lo_nt, m2_nt, t0_nt);
      }
    }
    return;
  }
  if (use_vnni) {
    se5_s224_encode_vnni_avx512_impl<false, false>(src, n_elems, enc_lut64, lo_out, m2_out, b2_t0,
                                                   sgn_out, sign_mode, t1_out, t1_sz, t2_out,
                                                   t2_sz, esc_out, esc_n, nullptr, nullptr,
                                                   nullptr);
    return;
  }
  se5_s224_encode_avx512_impl<false, false>(src, n_elems, enc_lut64, lo_out, m2_out, b2_t0,
                                            sgn_out, sign_mode, t1_out, t1_sz, t2_out, t2_sz,
                                            esc_out, esc_n, nullptr, nullptr, nullptr);
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
se5_s224_decode_tail_avx512_impl(const std::uint8_t* __restrict lo_in,
                                 const std::uint8_t* __restrict m2_in,
                                 const std::uint8_t* __restrict b2_t0,
                                 const std::uint8_t* __restrict sgn_in,
                                 const std::uint8_t* t1p, const std::uint8_t* t1_end,
                                 const std::uint8_t* t2p, const std::uint8_t* t2_end,
                                 const std::uint8_t* esc_in, std::size_t esc_total,
                                 std::size_t en, __m512i dlut, std::size_t i,
                                 std::size_t n_elems, std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i mfc = _mm512_set1_epi8(static_cast<char>(0xFC));
  const __m512i m20 = _mm512_set1_epi8(0x20);
  for (; i + 64U <= n_elems; i += 64U) {
    __m512i ae{};
    if (!s224_unpack_rank_avx512(b2_t0 + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
                                 dlut, ae)) {
      return false;
    }
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      ae = _mm512_mask_add_epi8(ae, sm, ae, m20);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      ae = _mm512_or_si512(ae, m20);
    }
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2_in + i / 4U));
    const __m512i mm = unpack2b_avx512(c);
    const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(ae, 2), mfc), mm);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <std::uint32_t kSignMode, bool kNt, bool kHasEsc = true>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
se5_s224_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                            const std::uint8_t* __restrict m2_in,
                            const std::uint8_t* __restrict b2_t0,
                            const std::uint8_t* __restrict sgn_in,
                            const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                            const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                            const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                            const std::uint8_t dec_lut64[64], std::size_t n_elems,
                            std::uint8_t* __restrict dst) noexcept {
  const __m512i pq0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i pq1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i mfc = _mm512_set1_epi8(static_cast<char>(0xFC));
  const __m512i m20 = _mm512_set1_epi8(0x20);
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  __mmask64 bad_esc = 0U;
  std::size_t i = 0U;
  if (t1_sz >= 16U && t2_sz >= 32U && n_elems >= 128U) {
    const std::uint8_t* const t1_safe = t1_end - 16U;
    const std::uint8_t* const t2_safe = t2_end - 32U;
    const std::uint8_t* const t1_safe2 = (t1_sz >= 32U) ? (t1_end - 32U) : nullptr;
    const std::uint8_t* const t2_safe2 = (t2_sz >= 64U) ? (t2_end - 64U) : nullptr;
    auto emit1 = [&](__m512i ae, std::size_t idx)
        __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) noexcept {
          if constexpr (kSignMode == kSignModeMixed) {
            std::uint64_t sm = 0U;
            std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
            ae = _mm512_mask_add_epi8(ae, sm, ae, m20);
          } else if constexpr (kSignMode == kSignModeAllNeg) {
            ae = _mm512_or_si512(ae, m20);
          }
          const __m512i l = _mm512_loadu_si512(lo_in + idx);
          const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2_in + idx / 4U));
          const __m512i mm = unpack2b_avx512(c);
          const __m512i h = _mm512_ternarylogic_epi32(mm, _mm512_slli_epi16(ae, 2), mfc, 0xD8);
          const __m512i u0 = _mm512_unpacklo_epi8(l, h);
          const __m512i u1 = _mm512_unpackhi_epi8(l, h);
          store512_opt<kNt>(dst + idx * 2U, _mm512_permutex2var_epi64(u0, pq0, u1));
          store512_opt<kNt>(dst + idx * 2U + 64U, _mm512_permutex2var_epi64(u0, pq1, u1));
        };
    auto pf_m13 = [&](std::size_t idx) __attribute__((always_inline)) noexcept {
      if constexpr (kNt) {
        _mm_prefetch(reinterpret_cast<const char*>(lo_in + idx + 1024U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(lo_in + idx + 1088U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(m2_in + idx / 4U + 256U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(b2_t0 + idx / 4U + 256U), _MM_HINT_NTA);
      }
    };
    if constexpr (kHasEsc) {
      alignas(64) std::uint8_t esc_pad[256];
      const std::size_t n_blocks = n_elems >> 6U;
      const bool use_branch_esc = (esc_total * 16U <= n_blocks);
      const std::uint8_t* ep = esc_in;
      if (t1_safe2 != nullptr && t2_safe2 != nullptr && esc_total > 128U) {
        const std::uint8_t* const ep_lim2 = esc_in + (esc_total - 128U);
        if (use_branch_esc) {
          for (; i + 256U <= n_elems && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2;
               i += 128U) {
            pf_m13(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 1>(b2_t0 + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        } else {
          for (; i + 256U <= n_elems && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2;
               i += 128U) {
            pf_m13(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 0>(b2_t0 + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        }
        en = static_cast<std::size_t>(ep - esc_in);
      }
      std::size_t rem_esc = esc_total - en;
      if (t1_safe2 != nullptr && t2_safe2 != nullptr && i + 256U <= n_elems && t1p <= t1_safe2 &&
          t2p <= t2_safe2 && rem_esc <= 128U) {
        if (rem_esc > 0U) std::memcpy(esc_pad, esc_in + en, rem_esc);
        std::memset(esc_pad + rem_esc, 0, 128U);
        ep = esc_pad;
        const std::uint8_t* const ep_lim2_b = esc_pad + rem_esc;
        if (use_branch_esc) {
          for (; i + 256U <= n_elems && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2_b;
               i += 128U) {
            pf_m13(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 1>(b2_t0 + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        } else {
          for (; i + 256U <= n_elems && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2_b;
               i += 128U) {
            pf_m13(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 0>(b2_t0 + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        }
        const std::size_t used_esc = static_cast<std::size_t>(ep - esc_pad);
        if (__builtin_expect(used_esc > rem_esc, 0)) return false;
        en += used_esc;
        ep = esc_in + en;
        rem_esc = esc_total - en;
      }
      if (esc_total > 64U && rem_esc > 64U) {
        const std::uint8_t* const ep_lim = esc_in + (esc_total - 64U);
        if (use_branch_esc) {
          for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 1>(b2_t0 + i / 4U, t1p, t2p, ep, dlut), i);
          }
        } else {
          for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 0>(b2_t0 + i / 4U, t1p, t2p, ep, dlut), i);
          }
        }
        en = static_cast<std::size_t>(ep - esc_in);
        rem_esc = esc_total - en;
      }
      if (i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && rem_esc <= 64U) {
        if (rem_esc > 0U) std::memcpy(esc_pad, esc_in + en, rem_esc);
        std::memset(esc_pad + rem_esc, 0, 64U);
        ep = esc_pad;
        const std::uint8_t* const ep_lim_b = esc_pad + rem_esc;
        if (use_branch_esc) {
          for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim_b;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 1>(b2_t0 + i / 4U, t1p, t2p, ep, dlut), i);
          }
        } else {
          for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim_b;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 0>(b2_t0 + i / 4U, t1p, t2p, ep, dlut), i);
          }
        }
        const std::size_t used_esc = static_cast<std::size_t>(ep - esc_pad);
        if (__builtin_expect(used_esc > rem_esc, 0)) return false;
        en += used_esc;
      }
    } else {
      const std::uint8_t* ep_unused = nullptr;
      if (t1_safe2 != nullptr && t2_safe2 != nullptr) {
        for (; i + 256U <= n_elems && t1p <= t1_safe2 && t2p <= t2_safe2; i += 128U) {
          pf_m13(i);
          __m512i ae0{}, ae1{};
          s224_unpack_rank2_pad_avx512<false, 0>(b2_t0 + i / 4U, t1p, t2p, ep_unused, dlut, ae0,
                                                 ae1, &bad_esc);
          emit1(ae0, i);
          emit1(ae1, i + 64U);
        }
      }
      for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
        emit1(s224_unpack_rank1_pad_avx512<false, 0>(b2_t0 + i / 4U, t1p, t2p, ep_unused, dlut,
                                                     &bad_esc),
              i);
      }
    }
    for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
      __m512i ae{};
      if (!s224_unpack_rank_vpermb_fast_avx512<kHasEsc>(b2_t0 + i / 4U, t1p, t2p, esc_in,
                                                        esc_total, en, dlut, ae, &bad_esc)) {
        return false;
      }
      emit1(ae, i);
    }
    if constexpr (!kHasEsc) {
      if (__builtin_expect(bad_esc != 0U, 0)) return false;
    }
  }
  if (__builtin_expect(i + 64U <= n_elems, 1)) {
    return se5_s224_decode_tail_avx512_impl<kSignMode, kNt>(
        lo_in, m2_in, b2_t0, sgn_in, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dlut, i,
        n_elems, dst);
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}
#endif

inline void s122_pack_block_scalar(const std::uint8_t ae[64], const std::uint8_t enc_lut128[128],
                                   std::uint8_t m0_out[8], std::uint8_t*& t1p, std::uint8_t*& t2p,
                                   std::uint8_t* esc_out, std::size_t& en) noexcept {
  std::uint64_t m0 = 0U;
  std::uint8_t t1b[16]{};
  std::uint8_t t2b[16]{};
  unsigned ct1 = 0U;
  unsigned ct2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t r = enc_lut128[ae[k] & 0x7FU];
    if (r == 0U) continue;
    m0 |= UINT64_C(1) << k;
    const std::uint8_t r1 = static_cast<std::uint8_t>(r - 1U);
    const std::uint8_t b1 = (r1 < 3U) ? r1 : 3U;
    t1b[ct1 >> 2U] = static_cast<std::uint8_t>(t1b[ct1 >> 2U] | (b1 << ((ct1 & 3U) * 2U)));
    ++ct1;
    if (b1 == 3U) {
      const std::uint8_t r2 = static_cast<std::uint8_t>(r1 - 3U);
      const std::uint8_t b2 = (r2 < 3U) ? r2 : 3U;
      t2b[ct2 >> 2U] = static_cast<std::uint8_t>(t2b[ct2 >> 2U] | (b2 << ((ct2 & 3U) * 2U)));
      ++ct2;
      if (r == 7U) esc_out[en++] = ae[k];
    }
  }
  std::memcpy(m0_out, &m0, 8U);
  const std::size_t n1 = (ct1 + 3U) >> 2U;
  const std::size_t n2 = (ct2 + 3U) >> 2U;
  if (n1 > 0U) { std::memcpy(t1p, t1b, n1); t1p += n1; }
  if (n2 > 0U) { std::memcpy(t2p, t2b, n2); t2p += n2; }
}

[[nodiscard]] inline bool s122_unpack_block_scalar(const std::uint8_t m0_in[8],
                                                   const std::uint8_t*& t1p,
                                                   const std::uint8_t* t1_end,
                                                   const std::uint8_t*& t2p,
                                                   const std::uint8_t* t2_end,
                                                   const std::uint8_t* esc_in,
                                                   std::size_t esc_total, std::size_t& en,
                                                   const std::uint8_t dec_lut16[16],
                                                   std::uint8_t ae[64]) noexcept {
  std::uint64_t m0 = 0U;
  std::memcpy(&m0, m0_in, 8U);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
  const std::size_t need_t1 = (ct1 + 3U) >> 2U;
  if (need_t1 > static_cast<std::size_t>(t1_end - t1p)) return false;
  unsigned ct2 = 0U;
  std::uint8_t r1s[64]{};
  for (unsigned j = 0U; j < ct1; ++j) {
    const auto b = static_cast<std::uint8_t>((t1p[j >> 2U] >> ((j & 3U) * 2U)) & 3U);
    r1s[j] = b;
    if (b == 3U) ++ct2;
  }
  const std::size_t need_t2 = (ct2 + 3U) >> 2U;
  if (need_t2 > static_cast<std::size_t>(t2_end - t2p)) return false;
  unsigned i1 = 0U, i2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    std::uint8_t r = 0U;
    if (((m0 >> k) & 1U) != 0U) {
      r = r1s[i1++];
      if (r == 3U) {
        r = static_cast<std::uint8_t>(3U + ((t2p[i2 >> 2U] >> ((i2 & 3U) * 2U)) & 3U));
        ++i2;
      }
      r = static_cast<std::uint8_t>(r + 1U);
    }
    if (r == 7U) {
      if (en >= esc_total) return false;
      ae[k] = esc_in[en++];
    } else {
      ae[k] = dec_lut16[r];
    }
  }
  t1p += need_t1;
  t2p += need_t2;
  return true;
}

inline void s224_pack_block_scalar(const std::uint8_t ae[64], const std::uint8_t enc_lut[128],
                                   std::uint8_t b2_t0[16], std::uint8_t*& t1p, std::uint8_t*& t2p,
                                   std::uint8_t* esc_out, std::size_t& en) noexcept {
  std::uint8_t t1b[16]{};
  std::uint8_t t2v[64]{};
  unsigned ct1 = 0U, ct2 = 0U;
  std::memset(b2_t0, 0, 16U);
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t r = enc_lut[ae[k] & 0x7FU];
    const std::uint8_t b0 = (r < 3U) ? r : 3U;
    b2_t0[k >> 2U] = static_cast<std::uint8_t>(b2_t0[k >> 2U] | (b0 << ((k & 3U) * 2U)));
    if (b0 == 3U) {
      const std::uint8_t r1 = static_cast<std::uint8_t>(r - 3U);
      const std::uint8_t b1 = (r1 < 3U) ? r1 : 3U;
      t1b[ct1 >> 2U] = static_cast<std::uint8_t>(t1b[ct1 >> 2U] | (b1 << ((ct1 & 3U) * 2U)));
      ++ct1;
      if (b1 == 3U) {
        t2v[ct2++] = static_cast<std::uint8_t>(r1 - 3U);
        if (r == 21U) esc_out[en++] = ae[k];
      }
    }
  }
  const std::size_t n1 = (ct1 + 3U) >> 2U;
  if (n1 > 0U) { std::memcpy(t1p, t1b, n1); t1p += n1; }
  for (unsigned k = 0U; k < ct2; k += 2U) {
    *t2p++ = static_cast<std::uint8_t>((t2v[k] & 0x0FU) | ((t2v[k + 1U] & 0x0FU) << 4U));
  }
}

[[nodiscard]] inline bool s224_unpack_block_scalar(const std::uint8_t b2_t0[16],
                                                   const std::uint8_t*& t1p,
                                                   const std::uint8_t* t1_end,
                                                   const std::uint8_t*& t2p,
                                                   const std::uint8_t* t2_end,
                                                   const std::uint8_t* esc_in,
                                                   std::size_t esc_total, std::size_t& en,
                                                   const std::uint8_t dec_lut64[64],
                                                   std::uint8_t ae[64]) noexcept {
  unsigned ct1 = 0U;
  std::uint8_t b0s[64]{};
  for (std::size_t k = 0U; k < 64U; ++k) {
    const auto b = static_cast<std::uint8_t>((b2_t0[k >> 2U] >> ((k & 3U) * 2U)) & 3U);
    b0s[k] = b;
    if (b == 3U) ++ct1;
  }
  const std::size_t need_t1 = (ct1 + 3U) >> 2U;
  if (need_t1 > static_cast<std::size_t>(t1_end - t1p)) return false;
  unsigned ct2 = 0U;
  std::uint8_t r1s[64]{};
  for (unsigned j = 0U; j < ct1; ++j) {
    const auto b = static_cast<std::uint8_t>((t1p[j >> 2U] >> ((j & 3U) * 2U)) & 3U);
    r1s[j] = b;
    if (b == 3U) ++ct2;
  }
  const std::size_t need_t2 = (ct2 + 1U) >> 1U;
  if (need_t2 > static_cast<std::size_t>(t2_end - t2p)) return false;
  unsigned i1 = 0U, i2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    std::uint8_t r = b0s[k];
    if (r == 3U) {
      std::uint8_t r1 = r1s[i1++];
      if (r1 == 3U) {
        const std::uint8_t byte = t2p[i2 >> 1U];
        const std::uint8_t nib = ((i2 & 1U) == 0U) ? (byte & 0x0FU) : (byte >> 4U);
        r1 = static_cast<std::uint8_t>(3U + nib);
        ++i2;
      }
      r = static_cast<std::uint8_t>(3U + r1);
    }
    if (r == 21U) {
      if (en >= esc_total) return false;
      ae[k] = esc_in[en++];
    } else if (r < 21U) {
      ae[k] = dec_lut64[r];
    } else {
      return false;
    }
  }
  t1p += need_t1;
  t2p += need_t2;
  return true;
}

template <bool kIsS224>
inline void fp32_s122_or_s224_encode(const std::uint8_t* src, std::size_t n_floats,
                                     const std::uint8_t enc_lut128[128], std::uint8_t* lo16,
                                     std::uint8_t* b2, std::uint8_t* t0_out, std::uint8_t* sgn_out,
                                     std::uint32_t& sign_mode, std::uint8_t* t1_out,
                                     std::size_t& t1_sz, std::uint8_t* t2_out, std::size_t& t2_sz,
                                     std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    fp32_s122_or_s224_encode_avx512<kIsS224>(src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out,
                                             sign_mode, t1_out, t1_sz, t2_out, t2_sz, esc_out,
                                             esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo16[(i + k) * 2U] = src[(i + k) * 4U];
      lo16[(i + k) * 2U + 1U] = src[(i + k) * 4U + 1U];
      b2[i + k] = src[(i + k) * 4U + 2U];
      const std::uint8_t h = src[(i + k) * 4U + 3U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm; all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kIsS224) s224_pack_block_scalar(ae, enc_lut128, t0_out + i / 4U, t1p, t2p, esc_out, esc_n);
    else s122_pack_block_scalar(ae, enc_lut128, t0_out + (i >> 3U), t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

template <bool kIsS224>
[[nodiscard]] inline bool fp32_s122_or_s224_decode(
    const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* t0_in,
    const std::uint8_t* sgn_in, std::uint32_t sign_mode, const std::uint8_t* t1_in,
    std::size_t t1_sz, const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_floats,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    const bool has_esc = (esc_total != 0U);
    if (sign_mode == kSignModeMixed) {
      if (has_esc) {
        return use_nt ? fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeMixed, true, true>(
                            lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                      : fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeMixed, false, true>(
                            lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
      }
      return use_nt ? fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeMixed, true, false>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                    : fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeMixed, false, false>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      if (has_esc) {
        return use_nt ? fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllPos, true, true>(
                            lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                      : fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllPos, false, true>(
                            lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
      }
      return use_nt ? fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllPos, true, false>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                    : fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllPos, false, false>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
    }
    if (has_esc) {
      return use_nt ? fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllNeg, true, true>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                    : fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllNeg, false, true>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
    }
    return use_nt ? fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllNeg, true, false>(
                        lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                  : fp32_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllNeg, false, false>(
                        lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    const bool ok = kIsS224
                        ? s224_unpack_block_scalar(t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae)
                        : s122_unpack_block_scalar(t0_in + (i >> 3U), t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae);
    if (!ok) return false;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 4U] = lo16[(i + k) * 2U];
      dst[(i + k) * 4U + 1U] = lo16[(i + k) * 2U + 1U];
      dst[(i + k) * 4U + 2U] = b2[i + k];
      dst[(i + k) * 4U + 3U] = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <bool kIsS224>
inline void u16_s122_or_s224_encode(const std::uint8_t* src, std::size_t n_elems,
                                    const std::uint8_t enc_lut128[128], std::uint8_t* lo_out,
                                    std::uint8_t* t0_out, std::uint8_t* sgn_out,
                                    std::uint32_t& sign_mode, std::uint8_t* t1_out,
                                    std::size_t& t1_sz, std::uint8_t* t2_out, std::size_t& t2_sz,
                                    std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    u16_s122_or_s224_encode_avx512<kIsS224>(src, n_elems, enc_lut128, lo_out, t0_out, sgn_out,
                                            sign_mode, t1_out, t1_sz, t2_out, t2_sz, esc_out,
                                            esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm; all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kIsS224) s224_pack_block_scalar(ae, enc_lut128, t0_out + i / 4U, t1p, t2p, esc_out, esc_n);
    else s122_pack_block_scalar(ae, enc_lut128, t0_out + (i >> 3U), t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

template <bool kIsS224>
[[nodiscard]] inline bool u16_s122_or_s224_decode(
    const std::uint8_t* lo_in, const std::uint8_t* t0_in, const std::uint8_t* sgn_in,
    std::uint32_t sign_mode, const std::uint8_t* t1_in, std::size_t t1_sz,
    const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in, std::size_t esc_total,
    const std::uint8_t dec_lut64[64], std::size_t n_elems, std::uint8_t* dst,
    bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? u16_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeMixed, true>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : u16_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeMixed, false>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? u16_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllPos, true>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : u16_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllPos, false>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    return use_nt ? u16_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllNeg, true>(
                        lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                  : u16_s122_or_s224_decode_avx512_impl<kIsS224, kSignModeAllNeg, false>(
                        lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    const bool ok = kIsS224
                        ? s224_unpack_block_scalar(t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae)
                        : s122_unpack_block_scalar(t0_in + (i >> 3U), t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae);
    if (!ok) return false;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

inline void se5_s224_encode(const std::uint8_t* src, std::size_t n_elems,
                            const std::uint8_t enc_lut64[64], std::uint8_t* lo_out,
                            std::uint8_t* m2_out, std::uint8_t* b2_t0, std::uint8_t* sgn_out,
                            std::uint32_t& sign_mode, std::uint8_t* t1_out, std::size_t& t1_sz,
                            std::uint8_t* t2_out, std::size_t& t2_sz, std::uint8_t* esc_out,
                            std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    se5_s224_encode_avx512(src, n_elems, enc_lut64, lo_out, m2_out, b2_t0, sgn_out, sign_mode,
                           t1_out, t1_sz, t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t enc_lut128[128]{};
  std::memcpy(enc_lut128, enc_lut64, 64U);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    std::memset(m2_out + i / 4U, 0, 16U);
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      m2_out[i / 4U + (k >> 2U)] = static_cast<std::uint8_t>(
          m2_out[i / 4U + (k >> 2U)] | ((h & 0x03U) << ((k & 3U) * 2U)));
      const auto se5 = static_cast<std::uint8_t>(h >> 2U);
      if ((se5 & 0x20U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(se5 & 0x1FU);
    }
    any_neg |= sm; all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    s224_pack_block_scalar(ae, enc_lut128, b2_t0 + i / 4U, t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

[[nodiscard]] inline bool se5_s224_decode(
    const std::uint8_t* lo_in, const std::uint8_t* m2_in, const std::uint8_t* b2_t0,
    const std::uint8_t* sgn_in, std::uint32_t sign_mode, const std::uint8_t* t1_in,
    std::size_t t1_sz, const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_elems,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    const bool has_esc = (esc_total != 0U);
    if (sign_mode == kSignModeMixed) {
      if (has_esc) {
        return use_nt ? se5_s224_decode_avx512_impl<kSignModeMixed, true, true>(
                            lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                      : se5_s224_decode_avx512_impl<kSignModeMixed, false, true>(
                            lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
      }
      return use_nt ? se5_s224_decode_avx512_impl<kSignModeMixed, true, false>(
                          lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : se5_s224_decode_avx512_impl<kSignModeMixed, false, false>(
                          lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      if (has_esc) {
        return use_nt ? se5_s224_decode_avx512_impl<kSignModeAllPos, true, true>(
                            lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                      : se5_s224_decode_avx512_impl<kSignModeAllPos, false, true>(
                            lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
      }
      return use_nt ? se5_s224_decode_avx512_impl<kSignModeAllPos, true, false>(
                          lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : se5_s224_decode_avx512_impl<kSignModeAllPos, false, false>(
                          lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    if (has_esc) {
      return use_nt ? se5_s224_decode_avx512_impl<kSignModeAllNeg, true, true>(
                          lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : se5_s224_decode_avx512_impl<kSignModeAllNeg, false, true>(
                          lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    return use_nt ? se5_s224_decode_avx512_impl<kSignModeAllNeg, true, false>(
                        lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                  : se5_s224_decode_avx512_impl<kSignModeAllNeg, false, false>(
                        lo_in, m2_in, b2_t0, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    if (!s224_unpack_block_scalar(b2_t0 + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
                                  dec_lut64, ae)) {
      return false;
    }
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      const auto se5 = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x20U : 0U));
      const std::uint8_t pm2 = m2_in[i / 4U + (k >> 2U)];
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(
          (static_cast<std::uint32_t>(se5) << 2U) | ((pm2 >> ((k & 3U) * 2U)) & 0x03U));
    }
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

#if METAFLUX_NVME_CODEC_X86_SIMD
// Shared 3+2+4 (top 25, rank 25=esc) rank compressor: writes t0_lo (16B), t0_hi (8B), t1, t2, esc.
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
s324_pack_rank_avx512(__m512i ae, __m512i rank, std::uint8_t* __restrict t0_lo_out,
                      std::uint8_t* __restrict t0_hi_out, std::uint8_t*& t1p, std::uint8_t*& t2p,
                      std::uint8_t* __restrict esc_out, std::size_t& en) noexcept {
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c4 = _mm512_set1_epi8(4);
  const __m512i c7 = _mm512_set1_epi8(7);
  const __m512i c10 = _mm512_set1_epi8(10);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c25 = _mm512_set1_epi8(25);
  const __m512i base = _mm512_min_epu8(rank, c7);
  const std::uint64_t m_hi = static_cast<std::uint64_t>(_mm512_test_epi8_mask(base, c4));
  const __mmask64 mt1 = _mm512_cmpge_epu8_mask(rank, c7);
  const __mmask64 mt2 = _mm512_cmpge_epu8_mask(rank, c10);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c25);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(t0_lo_out),
                   pack2b_avx512(_mm512_and_si512(base, c3)));
  std::memcpy(t0_hi_out, &m_hi, 8U);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1));
  const __m512i r1 = _mm512_maskz_compress_epi8(mt1, _mm512_subs_epu8(rank, c7));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(t1p), pack2b_avx512(_mm512_min_epu8(r1, c3)));
  t1p += (ct1 + 3U) >> 2U;
  const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
  const __m512i r2 =
      _mm512_min_epu8(_mm512_maskz_compress_epi8(mt2, _mm512_subs_epu8(rank, c10)), c15);
  const __m512i pk16 = _mm512_or_si512(r2, _mm512_srli_epi16(r2, 4));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk16));
  t2p += (ct2 + 1U) >> 1U;
  if (__builtin_expect(me != 0U, 0)) {
    const unsigned ce = static_cast<unsigned>(__builtin_popcountll(me));
    const __m512i ev = _mm512_maskz_compress_epi8(me, ae);
    const std::uint64_t w =
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(ev)));
    std::memcpy(esc_out + en, &w, 8U);
    if (__builtin_expect(ce > 8U, 0)) {
      _mm512_storeu_si512(esc_out + en, ev);
    }
    en += ce;
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
s324_unpack_rank_avx512(const std::uint8_t* t0_lo_in, const std::uint8_t* t0_hi_in,
                        const std::uint8_t*& t1p, const std::uint8_t* t1_end,
                        const std::uint8_t*& t2p, const std::uint8_t* t2_end,
                        const std::uint8_t* esc_in, std::size_t esc_total, std::size_t& en,
                        __m512i dlut, __m512i& ae_out) noexcept {
  const __m512i c3 = _mm512_set1_epi8(3);
  const __m512i c4 = _mm512_set1_epi8(4);
  const __m512i c7 = _mm512_set1_epi8(7);
  const __m512i c25 = _mm512_set1_epi8(25);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t0_lo_in));
  std::uint64_t m_hi = 0U;
  std::memcpy(&m_hi, t0_hi_in, 8U);
  const __m512i lo2 = unpack2b_avx512(cb);
  const __m512i base = _mm512_mask_add_epi8(lo2, static_cast<__mmask64>(m_hi), lo2, c4);
  __m512i rank = base;
  const __mmask64 mt1 = _mm512_cmpeq_epi8_mask(base, c7);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1));
  const std::size_t need_t1 = (ct1 + 3U) >> 2U;
  const std::size_t rem_t1 = static_cast<std::size_t>(t1_end - t1p);
  __m128i t1_raw = _mm_setzero_si128();
  bool have_t1 = false;
  if (__builtin_expect(rem_t1 >= 16U, 1)) {
    t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t1p));
    have_t1 = true;
  } else if (mt1 != 0U) {
    if (need_t1 > rem_t1) return false;
    std::uint8_t tmp[16]{};
    std::memcpy(tmp, t1p, rem_t1);
    t1_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
    have_t1 = true;
  }
  if (__builtin_expect(have_t1, 1)) {
    t1p += need_t1;
    __m512i b1 = unpack2b_avx512(t1_raw);
    const __mmask64 valid_t1 = _bzhi_u64(~UINT64_C(0), ct1);
    const __mmask64 mt2 = _mm512_mask_cmpeq_epi8_mask(valid_t1, b1, c3);
    const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
    const std::size_t need_t2 = (ct2 + 1U) >> 1U;
    const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
    if (__builtin_expect(rem_t2 >= 32U, 1)) {
      const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      t2p += need_t2;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i t2_u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
      b1 = _mm512_mask_expand_epi8(b1, mt2, _mm512_add_epi8(t2_u, c3));
    } else if (mt2 != 0U) {
      if (need_t2 > rem_t2) return false;
      std::uint8_t tmp[32]{};
      if (rem_t2 > 0U) std::memcpy(tmp, t2p, rem_t2);
      const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp));
      t2p += need_t2;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i t2_u = _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
      b1 = _mm512_mask_expand_epi8(b1, mt2, _mm512_add_epi8(t2_u, c3));
    }
    rank = _mm512_mask_expand_epi8(base, mt1, _mm512_add_epi8(b1, c7));
  }
  __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c25);
  const std::size_t rem_esc = esc_total - en;
  if (__builtin_expect(rem_esc >= 64U, 1)) {
    const __m512i ev = _mm512_loadu_si512(esc_in + en);
    en += static_cast<std::size_t>(__builtin_popcountll(me));
    ae = _mm512_mask_expand_epi8(ae, me, ev);
  } else if (__builtin_expect(me != 0U, 0)) {
    const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
    if (ce > rem_esc) return false;
    alignas(64) std::uint8_t etmp[64]{};
    std::memcpy(etmp, esc_in + en, ce);
    en += ce;
    ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
  }
  ae_out = ae;
  return true;
}

// Shared 4+4 (top 30, rank 30=esc) rank compressor: writes t0 (32B nibbles), t1 (nibbles), esc.
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
s44_pack_rank_avx512(__m512i ae, __m512i rank, std::uint8_t* __restrict t0_out,
                     std::uint8_t*& t1p, std::uint8_t* __restrict esc_out,
                     std::size_t& en) noexcept {
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c30 = _mm512_set1_epi8(30);
  const __m512i base = _mm512_min_epu8(rank, c15);
  const __m512i pk0 = _mm512_or_si512(base, _mm512_srli_epi16(base, 4));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(t0_out), _mm512_cvtepi16_epi8(pk0));
  const __mmask64 mt1 = _mm512_cmpge_epu8_mask(rank, c15);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1));
  const __m512i r1 =
      _mm512_min_epu8(_mm512_maskz_compress_epi8(mt1, _mm512_subs_epu8(rank, c15)), c15);
  const __m512i pk1 = _mm512_or_si512(r1, _mm512_srli_epi16(r1, 4));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(t1p), _mm512_cvtepi16_epi8(pk1));
  t1p += (ct1 + 1U) >> 1U;
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c30);
  if (__builtin_expect(me != 0U, 0)) {
    const unsigned ce = static_cast<unsigned>(__builtin_popcountll(me));
    const __m512i ev = _mm512_maskz_compress_epi8(me, ae);
    const std::uint64_t w =
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(ev)));
    std::memcpy(esc_out + en, &w, 8U);
    if (__builtin_expect(ce > 8U, 0)) {
      _mm512_storeu_si512(esc_out + en, ev);
    }
    en += ce;
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
s44_unpack_rank_avx512(const std::uint8_t* t0_in, const std::uint8_t*& t1p,
                       const std::uint8_t* t1_end, const std::uint8_t* esc_in,
                       std::size_t esc_total, std::size_t& en, __m512i dlut,
                       __m512i& ae_out) noexcept {
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c30 = _mm512_set1_epi8(30);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m256i tr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t0_in));
  const __m512i t016 = _mm512_cvtepu8_epi16(tr0);
  const __m512i base = _mm512_and_si512(_mm512_or_si512(t016, _mm512_slli_epi16(t016, 4)), m0f0f);
  __m512i rank = base;
  const __mmask64 mt1 = _mm512_cmpeq_epi8_mask(base, c15);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(mt1));
  const std::size_t need_t1 = (ct1 + 1U) >> 1U;
  const std::size_t rem_t1 = static_cast<std::size_t>(t1_end - t1p);
  if (__builtin_expect(rem_t1 >= 32U, 1)) {
    const __m256i tr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t1p));
    t1p += need_t1;
    const __m512i t116 = _mm512_cvtepu8_epi16(tr1);
    const __m512i b1 = _mm512_and_si512(_mm512_or_si512(t116, _mm512_slli_epi16(t116, 4)), m0f0f);
    rank = _mm512_mask_expand_epi8(base, mt1, _mm512_add_epi8(b1, c15));
  } else if (mt1 != 0U) {
    if (need_t1 > rem_t1) return false;
    std::uint8_t tmp[32]{};
    if (rem_t1 > 0U) std::memcpy(tmp, t1p, rem_t1);
    const __m256i tr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp));
    t1p += need_t1;
    const __m512i t116 = _mm512_cvtepu8_epi16(tr1);
    const __m512i b1 = _mm512_and_si512(_mm512_or_si512(t116, _mm512_slli_epi16(t116, 4)), m0f0f);
    rank = _mm512_mask_expand_epi8(base, mt1, _mm512_add_epi8(b1, c15));
  }
  __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c30);
  const std::size_t rem_esc = esc_total - en;
  if (__builtin_expect(rem_esc >= 64U, 1)) {
    const __m512i ev = _mm512_loadu_si512(esc_in + en);
    en += static_cast<std::size_t>(__builtin_popcountll(me));
    ae = _mm512_mask_expand_epi8(ae, me, ev);
  } else if (__builtin_expect(me != 0U, 0)) {
    const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
    if (ce > rem_esc) return false;
    alignas(64) std::uint8_t etmp[64]{};
    std::memcpy(etmp, esc_in + en, ce);
    en += ce;
    ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
  }
  ae_out = ae;
  return true;
}

template <bool kIsS44>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
fp32_s324_or_s44_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                               const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo16,
                               std::uint8_t* __restrict b2, std::uint8_t* __restrict t0_out,
                               std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                               std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                               std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                               std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                               ZmmNtStreamer* lo_nt = nullptr) noexcept {
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_b2_0 = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78, 74, 70, 66,
      62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2);
  const __m512i idx_b3_0 = _mm512_add_epi8(idx_b2_0, _mm512_set1_epi8(1));
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);
    if (lo_nt != nullptr) {
      lo_nt->push(l0);
      lo_nt->push(l1);
    } else {
      _mm512_storeu_si512(lo16 + i * 2U, l0);
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);
    }
    const __m512i b2_lo = _mm512_permutex2var_epi8(v0, idx_b2_0, v1);
    const __m512i b2_hi = _mm512_permutex2var_epi8(v2, idx_b2_0, v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i), _mm512_castsi512_si256(b2_lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i + 32U), _mm512_castsi512_si256(b2_hi));
    const __m512i b3_lo = _mm512_permutex2var_epi8(v0, idx_b3_0, v1);
    const __m512i b3_hi = _mm512_permutex2var_epi8(v2, idx_b3_0, v3);
    const __m512i b3 = _mm512_inserti64x4(b3_lo, _mm512_castsi512_si256(b3_hi), 1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(b3));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(b3, m7f);
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);
    if constexpr (kIsS44) {
      s44_pack_rank_avx512(ae, rank, t0_out + i / 2U, t1p, esc_out, en);
    } else {
      s324_pack_rank_avx512(ae, rank, t0_out + i / 4U, t0_out + n_floats / 4U + (i >> 3U), t1p,
                            t2p, esc_out, en);
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = kIsS44 ? 0U : static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

template <bool kIsS44, std::uint32_t kSignMode, bool kNt>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_s324_or_s44_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                                    const std::uint8_t* __restrict b2,
                                    const std::uint8_t* __restrict t0_in,
                                    const std::uint8_t* __restrict sgn_in,
                                    const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                    const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                    const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                    const std::uint8_t dec_lut64[64], std::size_t n_floats,
                                    std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    __m512i ae{};
    if constexpr (kIsS44) {
      if (!s44_unpack_rank_avx512(t0_in + i / 2U, t1p, t1_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    } else {
      if (!s324_unpack_rank_avx512(t0_in + i / 4U, t0_in + n_floats / 4U + (i >> 3U), t1p, t1_end,
                                   t2p, t2_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    }
    __m512i b3 = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(ae, static_cast<__mmask64>(sm), ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_or_si512(ae, m80);
    }
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i v0 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i v1 = _mm512_unpackhi_epi16(l0, h0);
    const __m512i v2 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i v3 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(v0, p_idx0, v1));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(v0, p_idx1, v1));
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(v2, p_idx0, v3));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(v2, p_idx1, v3));
  }
  return t1p == t1_end && (kIsS44 || t2p == t2_end) && en == esc_total;
}

template <bool kIsS44>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_s324_or_s44_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                              const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo_out,
                              std::uint8_t* __restrict t0_out, std::uint8_t* __restrict sgn_out,
                              std::uint32_t& sign_mode, std::uint8_t* __restrict t1_out,
                              std::size_t& t1_sz, std::uint8_t* __restrict t2_out,
                              std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                              std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    if (lo_nt != nullptr) {
      lo_nt->push(lv);
    } else {
      _mm512_storeu_si512(lo_out + i, lv);
    }
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(h, m7f);
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);
    if constexpr (kIsS44) {
      s44_pack_rank_avx512(ae, rank, t0_out + i / 2U, t1p, esc_out, en);
    } else {
      s324_pack_rank_avx512(ae, rank, t0_out + i / 4U, t0_out + n_elems / 4U + (i >> 3U), t1p,
                            t2p, esc_out, en);
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = kIsS44 ? 0U : static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

template <bool kIsS44, std::uint32_t kSignMode, bool kNt>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_s324_or_s44_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                                   const std::uint8_t* __restrict t0_in,
                                   const std::uint8_t* __restrict sgn_in,
                                   const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                   const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                   const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                   const std::uint8_t dec_lut64[64], std::size_t n_elems,
                                   std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    __m512i ae{};
    if constexpr (kIsS44) {
      if (!s44_unpack_rank_avx512(t0_in + i / 2U, t1p, t1_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    } else {
      if (!s324_unpack_rank_avx512(t0_in + i / 4U, t0_in + n_elems / 4U + (i >> 3U), t1p, t1_end,
                                   t2p, t2_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    }
    __m512i h = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      h = _mm512_mask_add_epi8(ae, static_cast<__mmask64>(sm), ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(ae, m80);
    }
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t1p == t1_end && (kIsS44 || t2p == t2_end) && en == esc_total;
}

template <bool kIsS44>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
se5_s324_or_s44_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                              const std::uint8_t enc_lut64[64], std::uint8_t* __restrict lo_out,
                              std::uint8_t* __restrict m2_out, std::uint8_t* __restrict t0_out,
                              std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                              std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                              std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                              std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                              ZmmNtStreamer* lo_nt = nullptr) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut = _mm512_loadu_si512(enc_lut64);
  const __m512i m1f = _mm512_set1_epi8(0x1F);
  const __m512i m03 = _mm512_set1_epi8(0x03);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i lv = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    if (lo_nt != nullptr) {
      lo_nt->push(lv);
    } else {
      _mm512_storeu_si512(lo_out + i, lv);
    }
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const __m512i se5 = _mm512_srli_epi16(h, 2);
    const __m512i h2 = _mm512_and_si512(h, m03);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(m2_out + i / 4U), pack2b_avx512(h2));
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(se5, m1f);
    const __m512i rank = _mm512_permutexvar_epi8(ae, lut);
    if constexpr (kIsS44) {
      s44_pack_rank_avx512(ae, rank, t0_out + i / 2U, t1p, esc_out, en);
    } else {
      s324_pack_rank_avx512(ae, rank, t0_out + i / 4U, t0_out + n_elems / 4U + (i >> 3U), t1p,
                            t2p, esc_out, en);
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = kIsS44 ? 0U : static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

template <bool kIsS44, std::uint32_t kSignMode, bool kNt>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
se5_s324_or_s44_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                                   const std::uint8_t* __restrict m2_in,
                                   const std::uint8_t* __restrict t0_in,
                                   const std::uint8_t* __restrict sgn_in,
                                   const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                   const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                   const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                   const std::uint8_t dec_lut64[64], std::size_t n_elems,
                                   std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i mfc = _mm512_set1_epi8(static_cast<char>(0xFC));
  const __m512i m20 = _mm512_set1_epi8(0x20);
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    __m512i ae{};
    if constexpr (kIsS44) {
      if (!s44_unpack_rank_avx512(t0_in + i / 2U, t1p, t1_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    } else {
      if (!s324_unpack_rank_avx512(t0_in + i / 4U, t0_in + n_elems / 4U + (i >> 3U), t1p, t1_end,
                                   t2p, t2_end, esc_in, esc_total, en, dlut, ae)) {
        return false;
      }
    }
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      ae = _mm512_mask_add_epi8(ae, static_cast<__mmask64>(sm), ae, m20);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      ae = _mm512_or_si512(ae, m20);
    }
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m2_in + i / 4U));
    const __m512i mm = unpack2b_avx512(c);
    const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(ae, 2), mfc), mm);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t1p == t1_end && (kIsS44 || t2p == t2_end) && en == esc_total;
}
#endif

inline void s324_pack_block_scalar(const std::uint8_t ae[64], const std::uint8_t enc_lut[128],
                                   std::uint8_t t0_lo[16], std::uint8_t t0_hi[8],
                                   std::uint8_t*& t1p, std::uint8_t*& t2p,
                                   std::uint8_t* esc_out, std::size_t& en) noexcept {
  std::uint8_t t1b[16]{};
  std::uint8_t t2v[64]{};
  unsigned ct1 = 0U, ct2 = 0U;
  std::memset(t0_lo, 0, 16U);
  std::uint64_t m_hi = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t r = enc_lut[ae[k] & 0x7FU];
    const std::uint8_t b0 = (r < 7U) ? r : 7U;
    t0_lo[k >> 2U] = static_cast<std::uint8_t>(t0_lo[k >> 2U] | ((b0 & 3U) << ((k & 3U) * 2U)));
    if ((b0 & 4U) != 0U) m_hi |= UINT64_C(1) << k;
    if (b0 == 7U) {
      const std::uint8_t r1 = static_cast<std::uint8_t>(r - 7U);
      const std::uint8_t b1 = (r1 < 3U) ? r1 : 3U;
      t1b[ct1 >> 2U] = static_cast<std::uint8_t>(t1b[ct1 >> 2U] | (b1 << ((ct1 & 3U) * 2U)));
      ++ct1;
      if (b1 == 3U) {
        t2v[ct2++] = static_cast<std::uint8_t>(r1 - 3U);
        if (r == 25U) esc_out[en++] = ae[k];
      }
    }
  }
  std::memcpy(t0_hi, &m_hi, 8U);
  const std::size_t n1 = (ct1 + 3U) >> 2U;
  if (n1 > 0U) { std::memcpy(t1p, t1b, n1); t1p += n1; }
  for (unsigned k = 0U; k < ct2; k += 2U) {
    *t2p++ = static_cast<std::uint8_t>((t2v[k] & 0x0FU) | ((t2v[k + 1U] & 0x0FU) << 4U));
  }
}

[[nodiscard]] inline bool s324_unpack_block_scalar(const std::uint8_t t0_lo[16],
                                                   const std::uint8_t t0_hi[8],
                                                   const std::uint8_t*& t1p,
                                                   const std::uint8_t* t1_end,
                                                   const std::uint8_t*& t2p,
                                                   const std::uint8_t* t2_end,
                                                   const std::uint8_t* esc_in,
                                                   std::size_t esc_total, std::size_t& en,
                                                   const std::uint8_t dec_lut64[64],
                                                   std::uint8_t ae[64]) noexcept {
  std::uint64_t m_hi = 0U;
  std::memcpy(&m_hi, t0_hi, 8U);
  unsigned ct1 = 0U;
  std::uint8_t b0s[64]{};
  for (std::size_t k = 0U; k < 64U; ++k) {
    const auto b = static_cast<std::uint8_t>(
        ((t0_lo[k >> 2U] >> ((k & 3U) * 2U)) & 3U) | ((((m_hi >> k) & 1U) != 0U) ? 4U : 0U));
    b0s[k] = b;
    if (b == 7U) ++ct1;
  }
  const std::size_t need_t1 = (ct1 + 3U) >> 2U;
  if (need_t1 > static_cast<std::size_t>(t1_end - t1p)) return false;
  unsigned ct2 = 0U;
  std::uint8_t r1s[64]{};
  for (unsigned j = 0U; j < ct1; ++j) {
    const auto b = static_cast<std::uint8_t>((t1p[j >> 2U] >> ((j & 3U) * 2U)) & 3U);
    r1s[j] = b;
    if (b == 3U) ++ct2;
  }
  const std::size_t need_t2 = (ct2 + 1U) >> 1U;
  if (need_t2 > static_cast<std::size_t>(t2_end - t2p)) return false;
  unsigned i1 = 0U, i2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    std::uint8_t r = b0s[k];
    if (r == 7U) {
      std::uint8_t r1 = r1s[i1++];
      if (r1 == 3U) {
        const std::uint8_t byte = t2p[i2 >> 1U];
        const std::uint8_t nib = ((i2 & 1U) == 0U) ? (byte & 0x0FU) : (byte >> 4U);
        r1 = static_cast<std::uint8_t>(3U + nib);
        ++i2;
      }
      r = static_cast<std::uint8_t>(7U + r1);
    }
    if (r == 25U) {
      if (en >= esc_total) return false;
      ae[k] = esc_in[en++];
    } else if (r < 25U) {
      ae[k] = dec_lut64[r];
    } else {
      return false;
    }
  }
  t1p += need_t1;
  t2p += need_t2;
  return true;
}

inline void s44_pack_block_scalar(const std::uint8_t ae[64], const std::uint8_t enc_lut[128],
                                  std::uint8_t t0_out[32], std::uint8_t*& t1p,
                                  std::uint8_t* esc_out, std::size_t& en) noexcept {
  std::uint8_t t1v[64]{};
  unsigned ct1 = 0U;
  for (std::size_t k = 0U; k < 64U; k += 2U) {
    const std::uint8_t r0 = enc_lut[ae[k] & 0x7FU];
    const std::uint8_t r1 = enc_lut[ae[k + 1U] & 0x7FU];
    const std::uint8_t b0 = (r0 < 15U) ? r0 : 15U;
    const std::uint8_t b1 = (r1 < 15U) ? r1 : 15U;
    t0_out[k >> 1U] = static_cast<std::uint8_t>(b0 | (b1 << 4U));
    if (b0 == 15U) {
      t1v[ct1++] = static_cast<std::uint8_t>(r0 - 15U);
      if (r0 == 30U) esc_out[en++] = ae[k];
    }
    if (b1 == 15U) {
      t1v[ct1++] = static_cast<std::uint8_t>(r1 - 15U);
      if (r1 == 30U) esc_out[en++] = ae[k + 1U];
    }
  }
  for (unsigned k = 0U; k < ct1; k += 2U) {
    *t1p++ = static_cast<std::uint8_t>((t1v[k] & 0x0FU) | ((t1v[k + 1U] & 0x0FU) << 4U));
  }
}

[[nodiscard]] inline bool s44_unpack_block_scalar(const std::uint8_t t0_in[32],
                                                  const std::uint8_t*& t1p,
                                                  const std::uint8_t* t1_end,
                                                  const std::uint8_t* esc_in,
                                                  std::size_t esc_total, std::size_t& en,
                                                  const std::uint8_t dec_lut64[64],
                                                  std::uint8_t ae[64]) noexcept {
  unsigned ct1 = 0U;
  std::uint8_t b0s[64]{};
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t byte = t0_in[k >> 1U];
    const std::uint8_t b = ((k & 1U) == 0U) ? (byte & 0x0FU) : (byte >> 4U);
    b0s[k] = b;
    if (b == 15U) ++ct1;
  }
  const std::size_t need_t1 = (ct1 + 1U) >> 1U;
  if (need_t1 > static_cast<std::size_t>(t1_end - t1p)) return false;
  unsigned i1 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    std::uint8_t r = b0s[k];
    if (r == 15U) {
      const std::uint8_t byte = t1p[i1 >> 1U];
      const std::uint8_t nib = ((i1 & 1U) == 0U) ? (byte & 0x0FU) : (byte >> 4U);
      r = static_cast<std::uint8_t>(15U + nib);
      ++i1;
    }
    if (r == 30U) {
      if (en >= esc_total) return false;
      ae[k] = esc_in[en++];
    } else if (r < 30U) {
      ae[k] = dec_lut64[r];
    } else {
      return false;
    }
  }
  t1p += need_t1;
  return true;
}

template <bool kIsS44>
inline void fp32_s324_or_s44_encode(const std::uint8_t* src, std::size_t n_floats,
                                    const std::uint8_t enc_lut128[128], std::uint8_t* lo16,
                                    std::uint8_t* b2, std::uint8_t* t0_out, std::uint8_t* sgn_out,
                                    std::uint32_t& sign_mode, std::uint8_t* t1_out,
                                    std::size_t& t1_sz, std::uint8_t* t2_out, std::size_t& t2_sz,
                                    std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    fp32_s324_or_s44_encode_avx512<kIsS44>(src, n_floats, enc_lut128, lo16, b2, t0_out, sgn_out,
                                           sign_mode, t1_out, t1_sz, t2_out, t2_sz, esc_out,
                                           esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo16[(i + k) * 2U] = src[(i + k) * 4U];
      lo16[(i + k) * 2U + 1U] = src[(i + k) * 4U + 1U];
      b2[i + k] = src[(i + k) * 4U + 2U];
      const std::uint8_t h = src[(i + k) * 4U + 3U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm; all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kIsS44) s44_pack_block_scalar(ae, enc_lut128, t0_out + i / 2U, t1p, esc_out, esc_n);
    else s324_pack_block_scalar(ae, enc_lut128, t0_out + i / 4U, t0_out + n_floats / 4U + (i >> 3U), t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = kIsS44 ? 0U : static_cast<std::size_t>(t2p - t2_out);
}

template <bool kIsS44>
[[nodiscard]] inline bool fp32_s324_or_s44_decode(
    const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* t0_in,
    const std::uint8_t* sgn_in, std::uint32_t sign_mode, const std::uint8_t* t1_in,
    std::size_t t1_sz, const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_floats,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? fp32_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeMixed, true>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                    : fp32_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeMixed, false>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? fp32_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllPos, true>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                    : fp32_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllPos, false>(
                          lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
    }
    return use_nt ? fp32_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllNeg, true>(
                        lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst)
                  : fp32_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllNeg, false>(
                        lo16, b2, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_floats, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t ae[64]{};
    const bool ok = kIsS44
                        ? s44_unpack_block_scalar(t0_in + i / 2U, t1p, t1_end, esc_in, esc_total, en, dec_lut64, ae)
                        : s324_unpack_block_scalar(t0_in + i / 4U, t0_in + n_floats / 4U + (i >> 3U), t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae);
    if (!ok) return false;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 4U] = lo16[(i + k) * 2U];
      dst[(i + k) * 4U + 1U] = lo16[(i + k) * 2U + 1U];
      dst[(i + k) * 4U + 2U] = b2[i + k];
      dst[(i + k) * 4U + 3U] = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && (kIsS44 || t2p == t2_end) && en == esc_total;
}

template <bool kIsS44>
inline void u16_s324_or_s44_encode(const std::uint8_t* src, std::size_t n_elems,
                                   const std::uint8_t enc_lut128[128], std::uint8_t* lo_out,
                                   std::uint8_t* t0_out, std::uint8_t* sgn_out,
                                   std::uint32_t& sign_mode, std::uint8_t* t1_out,
                                   std::size_t& t1_sz, std::uint8_t* t2_out, std::size_t& t2_sz,
                                   std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    u16_s324_or_s44_encode_avx512<kIsS44>(src, n_elems, enc_lut128, lo_out, t0_out, sgn_out,
                                          sign_mode, t1_out, t1_sz, t2_out, t2_sz, esc_out,
                                          esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      if ((h & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(h & 0x7FU);
    }
    any_neg |= sm; all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kIsS44) s44_pack_block_scalar(ae, enc_lut128, t0_out + i / 2U, t1p, esc_out, esc_n);
    else s324_pack_block_scalar(ae, enc_lut128, t0_out + i / 4U, t0_out + n_elems / 4U + (i >> 3U), t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = kIsS44 ? 0U : static_cast<std::size_t>(t2p - t2_out);
}

template <bool kIsS44>
[[nodiscard]] inline bool u16_s324_or_s44_decode(
    const std::uint8_t* lo_in, const std::uint8_t* t0_in, const std::uint8_t* sgn_in,
    std::uint32_t sign_mode, const std::uint8_t* t1_in, std::size_t t1_sz,
    const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in, std::size_t esc_total,
    const std::uint8_t dec_lut64[64], std::size_t n_elems, std::uint8_t* dst,
    bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? u16_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeMixed, true>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : u16_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeMixed, false>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? u16_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllPos, true>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : u16_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllPos, false>(
                          lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    return use_nt ? u16_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllNeg, true>(
                        lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                  : u16_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllNeg, false>(
                        lo_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    const bool ok = kIsS44
                        ? s44_unpack_block_scalar(t0_in + i / 2U, t1p, t1_end, esc_in, esc_total, en, dec_lut64, ae)
                        : s324_unpack_block_scalar(t0_in + i / 4U, t0_in + n_elems / 4U + (i >> 3U), t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae);
    if (!ok) return false;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && (kIsS44 || t2p == t2_end) && en == esc_total;
}

template <bool kIsS44>
inline void se5_s324_or_s44_encode(const std::uint8_t* src, std::size_t n_elems,
                                   const std::uint8_t enc_lut64[64], std::uint8_t* lo_out,
                                   std::uint8_t* m2_out, std::uint8_t* t0_out,
                                   std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                                   std::uint8_t* t1_out, std::size_t& t1_sz,
                                   std::uint8_t* t2_out, std::size_t& t2_sz,
                                   std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    se5_s324_or_s44_encode_avx512<kIsS44>(src, n_elems, enc_lut64, lo_out, m2_out, t0_out, sgn_out,
                                          sign_mode, t1_out, t1_sz, t2_out, t2_sz, esc_out,
                                          esc_n);
    return;
  }
#endif
  std::uint8_t enc_lut128[128]{};
  std::memcpy(enc_lut128, enc_lut64, 64U);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    std::uint64_t sm = 0U;
    std::memset(m2_out + i / 4U, 0, 16U);
    for (std::size_t k = 0U; k < 64U; ++k) {
      lo_out[i + k] = src[(i + k) * 2U];
      const std::uint8_t h = src[(i + k) * 2U + 1U];
      m2_out[i / 4U + (k >> 2U)] = static_cast<std::uint8_t>(
          m2_out[i / 4U + (k >> 2U)] | ((h & 0x03U) << ((k & 3U) * 2U)));
      const auto se5 = static_cast<std::uint8_t>(h >> 2U);
      if ((se5 & 0x20U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(se5 & 0x1FU);
    }
    any_neg |= sm; all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kIsS44) s44_pack_block_scalar(ae, enc_lut128, t0_out + i / 2U, t1p, esc_out, esc_n);
    else s324_pack_block_scalar(ae, enc_lut128, t0_out + i / 4U, t0_out + n_elems / 4U + (i >> 3U), t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = kIsS44 ? 0U : static_cast<std::size_t>(t2p - t2_out);
}

template <bool kIsS44>
[[nodiscard]] inline bool se5_s324_or_s44_decode(
    const std::uint8_t* lo_in, const std::uint8_t* m2_in, const std::uint8_t* t0_in,
    const std::uint8_t* sgn_in, std::uint32_t sign_mode, const std::uint8_t* t1_in,
    std::size_t t1_sz, const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_elems,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? se5_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeMixed, true>(
                          lo_in, m2_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : se5_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeMixed, false>(
                          lo_in, m2_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? se5_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllPos, true>(
                          lo_in, m2_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                    : se5_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllPos, false>(
                          lo_in, m2_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
    }
    return use_nt ? se5_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllNeg, true>(
                        lo_in, m2_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst)
                  : se5_s324_or_s44_decode_avx512_impl<kIsS44, kSignModeAllNeg, false>(
                        lo_in, m2_in, t0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total, dec_lut64, n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    const bool ok = kIsS44
                        ? s44_unpack_block_scalar(t0_in + i / 2U, t1p, t1_end, esc_in, esc_total, en, dec_lut64, ae)
                        : s324_unpack_block_scalar(t0_in + i / 4U, t0_in + n_elems / 4U + (i >> 3U), t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dec_lut64, ae);
    if (!ok) return false;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      const auto se5 = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x20U : 0U));
      const std::uint8_t pm2 = m2_in[i / 4U + (k >> 2U)];
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(
          (static_cast<std::uint32_t>(se5) << 2U) | ((pm2 >> ((k & 3U) * 2U)) & 0x03U));
    }
  }
  return t1p == t1_end && (kIsS44 || t2p == t2_end) && en == esc_total;
}

inline void pack7b_64_scalar(const std::uint8_t in[64], std::uint8_t out[56]) noexcept {
  for (std::size_t g = 0U; g < 8U; ++g) {
    std::uint64_t v = 0U;
    for (std::size_t k = 0U; k < 8U; ++k) {
      v |= static_cast<std::uint64_t>(in[g * 8U + k] & 0x7FU) << (k * 7U);
    }
    std::memcpy(out + g * 7U, &v, 7U);
  }
}

inline void unpack7b_64_scalar(const std::uint8_t in[56], std::uint8_t out[64]) noexcept {
  for (std::size_t g = 0U; g < 8U; ++g) {
    std::uint64_t v = 0U;
    std::memcpy(&v, in + g * 7U, 7U);
    for (std::size_t k = 0U; k < 8U; ++k) {
      out[g * 8U + k] = static_cast<std::uint8_t>((v >> (k * 7U)) & 0x7FU);
    }
  }
}

#if METAFLUX_NVME_CODEC_X86_SIMD
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline __m512i
pack7b_reg_avx512(__m512i x) noexcept {
  const __m512i m007f = _mm512_set1_epi16(0x007F);
  const __m512i mul14 = _mm512_set1_epi32(0x40000001);
  const __m512i m_lo28 = _mm512_set1_epi64(0x0FFFFFFFLL);
  const __m512i pack_idx = _mm512_set_epi8(
      0, 0, 0, 0, 0, 0, 0, 0,
      62, 61, 60, 59, 58, 57, 56,
      54, 53, 52, 51, 50, 49, 48,
      46, 45, 44, 43, 42, 41, 40,
      38, 37, 36, 35, 34, 33, 32,
      30, 29, 28, 27, 26, 25, 24,
      22, 21, 20, 19, 18, 17, 16,
      14, 13, 12, 11, 10, 9, 8,
      6, 5, 4, 3, 2, 1, 0);
  const __m512i p16 = _mm512_ternarylogic_epi32(x, _mm512_srli_epi16(x, 1), m007f, 0xE4);
  const __m512i p32 = _mm512_madd_epi16(p16, mul14);
  const __m512i p64 = _mm512_ternarylogic_epi64(p32, _mm512_srli_epi64(p32, 4), m_lo28, 0xE4);
  return _mm512_permutexvar_epi8(pack_idx, p64);
}

template <bool kUnmasked = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void pack7b_64_avx512(
    __m512i x, std::uint8_t* __restrict dst56) noexcept {
  const __m512i pk = pack7b_reg_avx512(x);
  if constexpr (kUnmasked) {
    _mm512_storeu_si512(dst56, pk);
  } else {
    _mm512_mask_storeu_epi8(dst56, static_cast<__mmask64>(0x00FFFFFFFFFFFFFFULL), pk);
  }
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline __m512i
unpack7b_64_raw_avx512(const std::uint8_t* __restrict src56, std::size_t rem_bytes) noexcept {
  const __m512i unpack_idx = _mm512_set_epi8(
      0, 55, 54, 53, 52, 51, 50, 49,
      0, 48, 47, 46, 45, 44, 43, 42,
      0, 41, 40, 39, 38, 37, 36, 35,
      0, 34, 33, 32, 31, 30, 29, 28,
      0, 27, 26, 25, 24, 23, 22, 21,
      0, 20, 19, 18, 17, 16, 15, 14,
      0, 13, 12, 11, 10, 9, 8, 7,
      0, 6, 5, 4, 3, 2, 1, 0);
  const __m512i ctrl = _mm512_set1_epi64(0x312A231C150E0700LL);
  __m512i raw;
  if (__builtin_expect(rem_bytes >= 64U, 1)) {
    raw = _mm512_loadu_si512(src56);
  } else {
    alignas(64) std::uint8_t tmp[64]{};
    std::memcpy(tmp, src56, 56U);
    raw = _mm512_load_si512(tmp);
  }
  const __m512i q56 = _mm512_permutexvar_epi8(unpack_idx, raw);
  return _mm512_multishift_epi64_epi8(ctrl, q56);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline __m512i unpack7b_64_avx512(
    const std::uint8_t* __restrict src56, std::size_t rem_bytes) noexcept {
  return _mm512_and_si512(unpack7b_64_raw_avx512(src56, rem_bytes), _mm512_set1_epi8(0x7F));
}

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
fp32_exp8_cas4_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_floats,
                                  const std::uint8_t top[4], const std::uint8_t enc_lut256[256],
                                  std::uint8_t* __restrict lo16, std::uint8_t* __restrict m7_out,
                                  std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                  std::uint8_t* __restrict m0_out,
                                  std::uint8_t* __restrict aux_out, std::size_t& aux_sz,
                                  std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                  std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                  ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi16 = _mm512_set_epi16(
      63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33,
      31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
  const __m512i idx_even = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  const __m512i lut0 = _mm512_loadu_si512(enc_lut256);
  const __m512i lut1 = _mm512_loadu_si512(enc_lut256 + 64U);
  const __m512i lut2 = _mm512_loadu_si512(enc_lut256 + 128U);
  const __m512i lut3 = _mm512_loadu_si512(enc_lut256 + 192U);
  std::uint8_t* aux_p = aux_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : zero;
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);
    if constexpr (kHasLoNt) {
      zmm_nt_emit_local(l0, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
      zmm_nt_emit_local(l1, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
    } else {
      _mm512_storeu_si512(lo16 + i * 2U, l0);
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);
    }
    const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);
    const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);
    const std::uint64_t sm =
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))
         << 32U);
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);
    if (__builtin_expect(i + 128U <= n_floats, 1)) {
      pack7b_64_avx512<true>(_mm512_and_si512(b2, m7f), m7_p);
    } else {
      pack7b_64_avx512<false>(_mm512_and_si512(b2, m7f), m7_p);
    }
    m7_p += 56U;
    const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,
                                                  _mm512_srli_epi16(h1, 7));
    const std::uint64_t nm0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve0));
    const std::uint64_t nm1 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve1));
    const std::uint64_t nm2 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve2));
    const std::uint64_t nm3 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve3));
    const std::uint64_t s1 = nm0;
    const std::uint64_t s2 = s1 & nm1;
    const std::uint64_t s3 = s2 & nm2;
    const std::uint64_t s4 = s3 & nm3;
    std::uint64_t m[4]{nm0, _pext_u64(nm1, s1), _pext_u64(nm2, s2), _pext_u64(nm3, s3)};
    unsigned c[4]{
        static_cast<unsigned>(__builtin_popcountll(m[0])),
        static_cast<unsigned>(__builtin_popcountll(m[1])),
        static_cast<unsigned>(__builtin_popcountll(m[2])),
        static_cast<unsigned>(__builtin_popcountll(m[3])),
    };
    std::memcpy(m0_out + (i >> 3U), &m[0], 8U);
    aux_p += pack_masks3(m, c, aux_p);
    const __m512i exp_t2 = _mm512_maskz_compress_epi8(s4, exp8);
    const __m512i r_lo = _mm512_permutex2var_epi8(lut0, exp_t2, lut1);
    const __m512i r_hi = _mm512_permutex2var_epi8(lut2, exp_t2, lut3);
    const __m512i r2 = _mm512_mask_blend_epi8(_mm512_movepi8_mask(exp_t2), r_lo, r_hi);
    const __mmask64 me =
        _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), r2, c15);
    const unsigned ce = static_cast<unsigned>(__builtin_popcountll(me));
    _mm512_mask_storeu_epi8(esc_out + en, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), ce)),
                            _mm512_maskz_compress_epi8(me, exp_t2));
    en += ce;
    const __m512i pk16 = _mm512_or_si512(r2, _mm512_srli_epi16(r2, 4));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk16));
    t2p += (c[3] + 1U) >> 1U;
  }
  if constexpr (kHasLoNt) {
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  aux_sz = static_cast<std::size_t>(aux_p - aux_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
fp32_exp8_cas4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                             const std::uint8_t top[4], const std::uint8_t enc_lut256[256],
                             std::uint8_t* __restrict lo16, std::uint8_t* __restrict m7_out,
                             std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                             std::uint8_t* __restrict m0_out, std::uint8_t* __restrict aux_out,
                             std::size_t& aux_sz, std::uint8_t* __restrict t2_out,
                             std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                             std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      fp32_exp8_cas4_encode_avx512_impl<true, true>(src, n_floats, top, enc_lut256, lo16, m7_out,
                                                    sgn_out, sign_mode, m0_out, aux_out, aux_sz,
                                                    t2_out, t2_sz, esc_out, esc_n, lo_nt);
    } else {
      fp32_exp8_cas4_encode_avx512_impl<true, false>(src, n_floats, top, enc_lut256, lo16, m7_out,
                                                     sgn_out, sign_mode, m0_out, aux_out, aux_sz,
                                                     t2_out, t2_sz, esc_out, esc_n, lo_nt);
    }
    return;
  }
  fp32_exp8_cas4_encode_avx512_impl<false, false>(src, n_floats, top, enc_lut256, lo16, m7_out,
                                                  sgn_out, sign_mode, m0_out, aux_out, aux_sz,
                                                  t2_out, t2_sz, esc_out, esc_n, nullptr);
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_exp8_cas4_decode_tail_avx512_impl(const std::uint8_t* __restrict lo16,
                                       const std::uint8_t* m7_p, const std::uint8_t* m7_end,
                                       const std::uint8_t* __restrict sgn_in,
                                       const std::uint8_t* __restrict m0_in,
                                       const std::uint8_t* aux_p, const std::uint8_t* aux_end,
                                       const std::uint8_t* t2p, const std::uint8_t* t2_end,
                                       const std::uint8_t* esc_in, std::size_t esc_total,
                                       std::size_t en, const std::uint8_t top[19], std::size_t i,
                                       std::size_t n_floats,
                                       std::uint8_t* __restrict dst) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  alignas(16) std::uint8_t dlut_arr[16]{};
  std::memcpy(dlut_arr, top + 4U, 15U);
  const __m512i dlut16 =
      _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(dlut_arr)));
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  for (; i + 64U <= n_floats; i += 64U) {
    std::uint64_t m[4]{};
    unsigned c[4]{};
    std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
    const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
    const std::size_t rem_aux = static_cast<std::size_t>(aux_end - aux_p);
    unsigned used = 0U;
    if (__builtin_expect(rem_aux >= 24U, 1)) {
      used = unpack_masks3_bmi2(aux_p, c0, m, c);
    } else {
      std::uint8_t atmp[32]{};
      if (rem_aux > 0U) std::memcpy(atmp, aux_p, rem_aux);
      used = unpack_masks3_bmi2(atmp, c0, m, c);
      if (used > rem_aux) return false;
    }
    aux_p += used;
    const std::uint64_t s1 = m[0];
    const std::uint64_t s2 = _pdep_u64(m[1], s1);
    const std::uint64_t s3 = _pdep_u64(m[2], s2);
    const std::uint64_t s4 = _pdep_u64(m[3], s3);
    __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
    exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s2), ve2);
    exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s3), ve3);
    if (__builtin_expect(c[3] != 0U, 0)) {
      const std::size_t need_t2 = (c[3] + 1U) >> 1U;
      const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
      __m256i tr;
      if (__builtin_expect(rem_t2 >= 32U, 1)) {
        tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      } else {
        if (need_t2 > rem_t2) return false;
        std::uint8_t ttmp[32]{};
        std::memcpy(ttmp, t2p, rem_t2);
        tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ttmp));
      }
      t2p += need_t2;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i codes =
          _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
      __m512i vals = _mm512_shuffle_epi8(dlut16, codes);
      const __mmask64 me =
          _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), codes, c15);
      if (__builtin_expect(me != 0U, 0)) {
        const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
        const std::size_t rem_esc = esc_total - en;
        __m512i ev = _mm512_setzero_si512();
        if (__builtin_expect(rem_esc >= 64U, 1)) {
          ev = _mm512_loadu_si512(esc_in + en);
        } else {
          if (ce > rem_esc) return false;
          alignas(64) std::uint8_t etmp[64]{};
          std::memcpy(etmp, esc_in + en, ce);
          ev = _mm512_load_si512(etmp);
        }
        en += ce;
        vals = _mm512_mask_expand_epi8(vals, me, ev);
      }
      exp8 = _mm512_mask_expand_epi8(exp8, static_cast<__mmask64>(s4), vals);
    }
    const std::size_t m7_rem =
        __builtin_expect(i + 128U <= n_floats, 1) ? 64U : static_cast<std::size_t>(m7_end - m7_p);
    const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, m7_rem);
    m7_p += 56U;
    const __m512i b2_dec =
        _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
    const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
    __m512i b3{};
    if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
    } else if constexpr (kSignMode == kSignModeMixed) {
      const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
    } else {
      b3 = _mm512_and_si512(e_shr, m7f);
    }
    const __m512i h_lo = _mm512_unpacklo_epi8(b2_dec, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(b2_dec, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  return aux_p == aux_end && t2p == t2_end && en == esc_total;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_exp8_cas4_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                                  const std::uint8_t* __restrict m7_in,
                                  const std::uint8_t* __restrict sgn_in,
                                  const std::uint8_t* __restrict m0_in,
                                  const std::uint8_t* __restrict aux_in, std::size_t aux_sz,
                                  const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                  const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                  const std::uint8_t top[19], std::size_t n_floats,
                                  std::uint8_t* __restrict dst) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  alignas(16) std::uint8_t dlut_arr[16]{};
  std::memcpy(dlut_arr, top + 4U, 15U);
  const __m512i dlut16 =
      _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(dlut_arr)));
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const std::uint8_t* aux_p = aux_in;
  const std::uint8_t* const aux_end = aux_in + aux_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* m7_p = m7_in;
  const std::uint8_t* const m7_end = m7_in + (n_floats / 64U) * 56U;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (aux_sz >= 24U && t2_sz >= 32U && n_floats >= 128U) {
    const std::uint8_t* const aux_safe = aux_end - 24U;
    const std::uint8_t* const t2_safe = t2_end - 32U;
    if (esc_total >= 64U) {
      const std::size_t esc_safe = esc_total - 64U;
      for (; i + 128U <= n_floats && aux_p <= aux_safe && t2p <= t2_safe && en <= esc_safe;
           i += 64U) {
        const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, 64U);
        m7_p += 56U;
        std::uint64_t m[4]{};
        unsigned c[4]{};
        std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
        const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
        aux_p += unpack_masks3_bmi2(aux_p, c0, m, c);
        const std::uint64_t s1 = m[0];
        const std::uint64_t s2 = _pdep_u64(m[1], s1);
        const std::uint64_t s3 = _pdep_u64(m[2], s2);
        const std::uint64_t s4 = _pdep_u64(m[3], s3);
        __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s2), ve2);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s3), ve3);
        const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
        t2p += (c[3] + 1U) >> 1U;
        const __m512i t16 = _mm512_cvtepu8_epi16(tr);
        const __m512i codes =
            _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
        __m512i vals = _mm512_shuffle_epi8(dlut16, codes);
        const __mmask64 me =
            _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), codes, c15);
        vals = _mm512_mask_expandloadu_epi8(vals, me, esc_in + en);
        en += static_cast<std::size_t>(__builtin_popcountll(me));
        exp8 = _mm512_mask_expand_epi8(exp8, static_cast<__mmask64>(s4), vals);
        const __m512i b2_dec =
            _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
        const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
        __m512i b3{};
        if constexpr (kSignMode == kSignModeAllNeg) {
          b3 = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
        } else if constexpr (kSignMode == kSignModeMixed) {
          const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
          std::uint64_t sm = 0U;
          std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
          b3 = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
        } else {
          b3 = _mm512_and_si512(e_shr, m7f);
        }
        const __m512i h_lo = _mm512_unpacklo_epi8(b2_dec, b3);
        const __m512i h_hi = _mm512_unpackhi_epi8(b2_dec, b3);
        const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
        const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
        const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
        const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
        const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
        const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
        store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
        store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
        const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
        const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
        store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
        store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
      }
    } else {
      for (; i + 128U <= n_floats && aux_p <= aux_safe && t2p <= t2_safe; i += 64U) {
        const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, 64U);
        m7_p += 56U;
        std::uint64_t m[4]{};
        unsigned c[4]{};
        std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
        const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
        aux_p += unpack_masks3_bmi2(aux_p, c0, m, c);
        const std::uint64_t s1 = m[0];
        const std::uint64_t s2 = _pdep_u64(m[1], s1);
        const std::uint64_t s3 = _pdep_u64(m[2], s2);
        const std::uint64_t s4 = _pdep_u64(m[3], s3);
        __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s2), ve2);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s3), ve3);
        const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
        t2p += (c[3] + 1U) >> 1U;
        const __m512i t16 = _mm512_cvtepu8_epi16(tr);
        const __m512i codes =
            _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
        __m512i vals = _mm512_shuffle_epi8(dlut16, codes);
        const __mmask64 me =
            _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), codes, c15);
        if (__builtin_expect(me != 0U, 0)) {
          bool ok = true;
          vals = s224_expand_esc_slow_avx512(vals, me, esc_in, esc_total, en, ok);
          if (!ok) return false;
        }
        exp8 = _mm512_mask_expand_epi8(exp8, static_cast<__mmask64>(s4), vals);
        const __m512i b2_dec =
            _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
        const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
        __m512i b3{};
        if constexpr (kSignMode == kSignModeAllNeg) {
          b3 = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
        } else if constexpr (kSignMode == kSignModeMixed) {
          const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
          std::uint64_t sm = 0U;
          std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
          b3 = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
        } else {
          b3 = _mm512_and_si512(e_shr, m7f);
        }
        const __m512i h_lo = _mm512_unpacklo_epi8(b2_dec, b3);
        const __m512i h_hi = _mm512_unpackhi_epi8(b2_dec, b3);
        const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
        const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
        const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
        const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
        const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
        const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
        store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
        store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
        const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
        const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
        store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
        store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
      }
    }
  }
  if (__builtin_expect(i + 64U <= n_floats, 1)) {
    return fp32_exp8_cas4_decode_tail_avx512_impl<kSignMode, kNt>(
        lo16, m7_p, m7_end, sgn_in, m0_in, aux_p, aux_end, t2p, t2_end, esc_in, esc_total, en, top,
        i, n_floats, dst);
  }
  return aux_p == aux_end && t2p == t2_end && en == esc_total;
}

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
u16_exp8_cas4_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                                 const std::uint8_t top[4], const std::uint8_t enc_lut256[256],
                                 std::uint8_t* __restrict m7_out, std::uint8_t* __restrict sgn_out,
                                 std::uint32_t& sign_mode, std::uint8_t* __restrict m0_out,
                                 std::uint8_t* __restrict aux_out, std::size_t& aux_sz,
                                 std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                 std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                 ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  const __m512i lut0 = _mm512_loadu_si512(enc_lut256);
  const __m512i lut1 = _mm512_loadu_si512(enc_lut256 + 64U);
  const __m512i lut2 = _mm512_loadu_si512(enc_lut256 + 128U);
  const __m512i lut3 = _mm512_loadu_si512(enc_lut256 + 192U);
  std::uint8_t* aux_p = aux_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  alignas(64) std::uint8_t stg[512];
  std::size_t m7_fill = 0U;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : zero;
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  auto emit_cas4_exp8 =
      [&](std::size_t idx, __m512i exp8)
          __attribute__((always_inline,
                         target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) noexcept {
        const std::uint64_t nm0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve0));
        const std::uint64_t nm1 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve1));
        const std::uint64_t nm2 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve2));
        const std::uint64_t nm3 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(exp8, ve3));
        const std::uint64_t s1 = nm0;
        const std::uint64_t s2 = s1 & nm1;
        const std::uint64_t s3 = s2 & nm2;
        const std::uint64_t s4 = s3 & nm3;
        std::uint64_t m[4]{nm0, _pext_u64(nm1, s1), _pext_u64(nm2, s2), _pext_u64(nm3, s3)};
        unsigned c[4]{
            static_cast<unsigned>(__builtin_popcountll(m[0])),
            static_cast<unsigned>(__builtin_popcountll(m[1])),
            static_cast<unsigned>(__builtin_popcountll(m[2])),
            static_cast<unsigned>(__builtin_popcountll(m[3])),
        };
        std::memcpy(m0_out + (idx >> 3U), &m[0], 8U);
        aux_p += pack_masks3(m, c, aux_p);
        const __m512i exp_t2 = _mm512_maskz_compress_epi8(s4, exp8);
        const __m512i r_lo = _mm512_permutex2var_epi8(lut0, exp_t2, lut1);
        const __m512i r_hi = _mm512_permutex2var_epi8(lut2, exp_t2, lut3);
        const __m512i r2 = _mm512_mask_blend_epi8(_mm512_movepi8_mask(exp_t2), r_lo, r_hi);
        const __mmask64 me =
            _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), r2, c15);
        const unsigned ce = static_cast<unsigned>(__builtin_popcountll(me));
        _mm512_mask_storeu_epi8(esc_out + en, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), ce)),
                                _mm512_maskz_compress_epi8(me, exp_t2));
        en += ce;
        const __m512i pk16 = _mm512_or_si512(r2, _mm512_srli_epi16(r2, 4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk16));
        t2p += (c[3] + 1U) >> 1U;
      };
  std::size_t i = 0U;
  if constexpr (kHasLoNt) {
    // Compact 2-pass 512-element batch: Pass 1 packs 8x56 B -> 7x64 B purely in ZMM registers
    // (zero m7_stg STLF stalls) while writing aligned exp8 -> stg[512]; Pass 2 encodes masks/ranks
    // with disjoint register pressure (no spills).
    const __m512i align_init = _mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1);
    const __m512i c1_q = _mm512_set1_epi64(1);
    for (; i + 512U <= n_elems; i += 512U) {
      auto mp1_blk =
          [&](std::size_t k)
              __attribute__((always_inline,
                             target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) noexcept
          -> __m512i {
        const std::size_t idx = i + k * 64U;
        const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);
        const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);
        const std::uint64_t sm =
            static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
            (static_cast<std::uint64_t>(
                 static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
             << 32U);
        any_neg |= sm;
        all_neg &= sm;
        std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
        const __m512i lo = _mm512_permutex2var_epi8(v0, idx_lo, v1);
        const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_lo,
                                                      _mm512_srli_epi16(v1, 7));
        _mm512_store_si512(stg + k * 64U, exp8);
        return pack7b_reg_avx512(_mm512_and_si512(lo, m7f));
      };
      __m512i prev_p = mp1_blk(0U);
      __m512i align_idx = align_init;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (std::size_t k = 1U; k < 8U; ++k) {
        const __m512i cur_p = mp1_blk(k);
        const __m512i ps = _mm512_alignr_epi64(prev_p, prev_p, 7);
        const __m512i out64 = _mm512_permutex2var_epi64(ps, align_idx, cur_p);
        zmm_nt_emit_local(out64, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,
                          lo_first, lo_head);
        prev_p = cur_p;
        align_idx = _mm512_add_epi64(align_idx, c1_q);
      }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (std::size_t k = 0U; k < 8U; ++k) {
        emit_cas4_exp8(i + k * 64U, _mm512_load_si512(stg + k * 64U));
      }
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i lo = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    const std::uint64_t sm =
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
         << 32U);
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kHasLoNt) {
      // At most 7 tail blocks remain after the 512-element loop (m7_fill <= 392 < 448).
      pack7b_64_avx512<true>(_mm512_and_si512(lo, m7f), stg + m7_fill);
      m7_fill += 56U;
    } else {
      if (__builtin_expect(i + 128U <= n_elems, 1)) {
        pack7b_64_avx512<true>(_mm512_and_si512(lo, m7f), m7_p);
      } else {
        pack7b_64_avx512<false>(_mm512_and_si512(lo, m7f), m7_p);
      }
      m7_p += 56U;
    }
    const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_lo,
                                                  _mm512_srli_epi16(v1, 7));
    emit_cas4_exp8(i, exp8);
  }
  if constexpr (kHasLoNt) {
    if (m7_fill > 0U) {
      std::size_t fl = 0U;
      for (; fl + 64U <= m7_fill; fl += 64U) {
        zmm_nt_emit_local(_mm512_load_si512(stg + fl), lo_dst, lo_written,
                          kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
      }
      if (fl < m7_fill) {
        std::memcpy(m7_out, stg + fl, m7_fill - fl);
      }
    }
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  aux_sz = static_cast<std::size_t>(aux_p - aux_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
u16_exp8_cas4_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                            const std::uint8_t top[4], const std::uint8_t enc_lut256[256],
                            std::uint8_t* __restrict m7_out, std::uint8_t* __restrict sgn_out,
                            std::uint32_t& sign_mode, std::uint8_t* __restrict m0_out,
                            std::uint8_t* __restrict aux_out, std::size_t& aux_sz,
                            std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                            std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                            ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      u16_exp8_cas4_encode_avx512_impl<true, true>(src, n_elems, top, enc_lut256, m7_out, sgn_out,
                                                   sign_mode, m0_out, aux_out, aux_sz, t2_out,
                                                   t2_sz, esc_out, esc_n, lo_nt);
    } else {
      u16_exp8_cas4_encode_avx512_impl<true, false>(src, n_elems, top, enc_lut256, m7_out, sgn_out,
                                                    sign_mode, m0_out, aux_out, aux_sz, t2_out,
                                                    t2_sz, esc_out, esc_n, lo_nt);
    }
    return;
  }
  u16_exp8_cas4_encode_avx512_impl<false, false>(src, n_elems, top, enc_lut256, m7_out, sgn_out,
                                                 sign_mode, m0_out, aux_out, aux_sz, t2_out, t2_sz,
                                                 esc_out, esc_n, nullptr);
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_exp8_cas4_decode_tail_avx512_impl(const std::uint8_t* m7_p, const std::uint8_t* m7_end,
                                      const std::uint8_t* __restrict sgn_in,
                                      const std::uint8_t* __restrict m0_in,
                                      const std::uint8_t* aux_p, const std::uint8_t* aux_end,
                                      const std::uint8_t* t2p, const std::uint8_t* t2_end,
                                      const std::uint8_t* esc_in, std::size_t esc_total,
                                      std::size_t en, const std::uint8_t top[19], std::size_t i,
                                      std::size_t n_elems,
                                      std::uint8_t* __restrict dst) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  alignas(16) std::uint8_t dlut_arr[16]{};
  std::memcpy(dlut_arr, top + 4U, 15U);
  const __m512i dlut16 =
      _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(dlut_arr)));
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  for (; i + 64U <= n_elems; i += 64U) {
    std::uint64_t m[4]{};
    unsigned c[4]{};
    std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
    const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
    const std::size_t rem_aux = static_cast<std::size_t>(aux_end - aux_p);
    unsigned used = 0U;
    if (__builtin_expect(rem_aux >= 24U, 1)) {
      used = unpack_masks3_bmi2(aux_p, c0, m, c);
    } else {
      std::uint8_t atmp[32]{};
      if (rem_aux > 0U) std::memcpy(atmp, aux_p, rem_aux);
      used = unpack_masks3_bmi2(atmp, c0, m, c);
      if (used > rem_aux) return false;
    }
    aux_p += used;
    const std::uint64_t s1 = m[0];
    const std::uint64_t s2 = _pdep_u64(m[1], s1);
    const std::uint64_t s3 = _pdep_u64(m[2], s2);
    const std::uint64_t s4 = _pdep_u64(m[3], s3);
    __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
    exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s2), ve2);
    exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s3), ve3);
    if (__builtin_expect(c[3] != 0U, 0)) {
      const std::size_t need_t2 = (c[3] + 1U) >> 1U;
      const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
      __m256i tr;
      if (__builtin_expect(rem_t2 >= 32U, 1)) {
        tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      } else {
        if (need_t2 > rem_t2) return false;
        std::uint8_t ttmp[32]{};
        std::memcpy(ttmp, t2p, rem_t2);
        tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ttmp));
      }
      t2p += need_t2;
      const __m512i t16 = _mm512_cvtepu8_epi16(tr);
      const __m512i codes =
          _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
      __m512i vals = _mm512_shuffle_epi8(dlut16, codes);
      const __mmask64 me =
          _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), codes, c15);
      if (__builtin_expect(me != 0U, 0)) {
        const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
        const std::size_t rem_esc = esc_total - en;
        __m512i ev = _mm512_setzero_si512();
        if (__builtin_expect(rem_esc >= 64U, 1)) {
          ev = _mm512_loadu_si512(esc_in + en);
        } else {
          if (ce > rem_esc) return false;
          alignas(64) std::uint8_t etmp[64]{};
          std::memcpy(etmp, esc_in + en, ce);
          ev = _mm512_load_si512(etmp);
        }
        en += ce;
        vals = _mm512_mask_expand_epi8(vals, me, ev);
      }
      exp8 = _mm512_mask_expand_epi8(exp8, static_cast<__mmask64>(s4), vals);
    }
    const std::size_t m7_rem =
        __builtin_expect(i + 128U <= n_elems, 1) ? 64U : static_cast<std::size_t>(m7_end - m7_p);
    const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, m7_rem);
    m7_p += 56U;
    const __m512i lo =
        _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
    const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
    __m512i hi{};
    if constexpr (kSignMode == kSignModeAllNeg) {
      hi = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
    } else if constexpr (kSignMode == kSignModeMixed) {
      const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      hi = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
    } else {
      hi = _mm512_and_si512(e_shr, m7f);
    }
    const __m512i u0 = _mm512_unpacklo_epi8(lo, hi);
    const __m512i u1 = _mm512_unpackhi_epi8(lo, hi);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return aux_p == aux_end && t2p == t2_end && en == esc_total;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_exp8_cas4_decode_avx512_impl(const std::uint8_t* __restrict m7_in,
                                 const std::uint8_t* __restrict sgn_in,
                                 const std::uint8_t* __restrict m0_in,
                                 const std::uint8_t* __restrict aux_in, std::size_t aux_sz,
                                 const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                 const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                 const std::uint8_t top[19], std::size_t n_elems,
                                 std::uint8_t* __restrict dst) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i ve2 = _mm512_set1_epi8(static_cast<char>(top[2]));
  const __m512i ve3 = _mm512_set1_epi8(static_cast<char>(top[3]));
  alignas(16) std::uint8_t dlut_arr[16]{};
  std::memcpy(dlut_arr, top + 4U, 15U);
  const __m512i dlut16 =
      _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(dlut_arr)));
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const std::uint8_t* aux_p = aux_in;
  const std::uint8_t* const aux_end = aux_in + aux_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* m7_p = m7_in;
  const std::uint8_t* const m7_end = m7_in + (n_elems / 64U) * 56U;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (aux_sz >= 24U && t2_sz >= 32U && n_elems >= 128U) {
    const std::uint8_t* const aux_safe = aux_end - 24U;
    const std::uint8_t* const t2_safe = t2_end - 32U;
    if (esc_total >= 64U) {
      const std::size_t esc_safe = esc_total - 64U;
      for (; i + 128U <= n_elems && aux_p <= aux_safe && t2p <= t2_safe && en <= esc_safe;
           i += 64U) {
        const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, 64U);
        m7_p += 56U;
        std::uint64_t m[4]{};
        unsigned c[4]{};
        std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
        const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
        aux_p += unpack_masks3_bmi2(aux_p, c0, m, c);
        const std::uint64_t s1 = m[0];
        const std::uint64_t s2 = _pdep_u64(m[1], s1);
        const std::uint64_t s3 = _pdep_u64(m[2], s2);
        const std::uint64_t s4 = _pdep_u64(m[3], s3);
        __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s2), ve2);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s3), ve3);
        const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
        t2p += (c[3] + 1U) >> 1U;
        const __m512i t16 = _mm512_cvtepu8_epi16(tr);
        const __m512i codes =
            _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
        __m512i vals = _mm512_shuffle_epi8(dlut16, codes);
        const __mmask64 me =
            _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), codes, c15);
        vals = _mm512_mask_expandloadu_epi8(vals, me, esc_in + en);
        en += static_cast<std::size_t>(__builtin_popcountll(me));
        exp8 = _mm512_mask_expand_epi8(exp8, static_cast<__mmask64>(s4), vals);
        const __m512i lo =
            _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
        const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
        __m512i hi{};
        if constexpr (kSignMode == kSignModeAllNeg) {
          hi = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
        } else if constexpr (kSignMode == kSignModeMixed) {
          const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
          std::uint64_t sm = 0U;
          std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
          hi = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
        } else {
          hi = _mm512_and_si512(e_shr, m7f);
        }
        const __m512i u0 = _mm512_unpacklo_epi8(lo, hi);
        const __m512i u1 = _mm512_unpackhi_epi8(lo, hi);
        store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
        store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
      }
    } else {
      for (; i + 128U <= n_elems && aux_p <= aux_safe && t2p <= t2_safe; i += 64U) {
        const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, 64U);
        m7_p += 56U;
        std::uint64_t m[4]{};
        unsigned c[4]{};
        std::memcpy(&m[0], m0_in + (i >> 3U), 8U);
        const unsigned c0 = static_cast<unsigned>(__builtin_popcountll(m[0]));
        aux_p += unpack_masks3_bmi2(aux_p, c0, m, c);
        const std::uint64_t s1 = m[0];
        const std::uint64_t s2 = _pdep_u64(m[1], s1);
        const std::uint64_t s3 = _pdep_u64(m[2], s2);
        const std::uint64_t s4 = _pdep_u64(m[3], s3);
        __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(s1), ve1);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s2), ve2);
        exp8 = _mm512_mask_mov_epi8(exp8, static_cast<__mmask64>(s3), ve3);
        const __m256i tr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
        t2p += (c[3] + 1U) >> 1U;
        const __m512i t16 = _mm512_cvtepu8_epi16(tr);
        const __m512i codes =
            _mm512_and_si512(_mm512_or_si512(t16, _mm512_slli_epi16(t16, 4)), m0f0f);
        __m512i vals = _mm512_shuffle_epi8(dlut16, codes);
        const __mmask64 me =
            _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), c[3]), codes, c15);
        if (__builtin_expect(me != 0U, 0)) {
          bool ok = true;
          vals = s224_expand_esc_slow_avx512(vals, me, esc_in, esc_total, en, ok);
          if (!ok) return false;
        }
        exp8 = _mm512_mask_expand_epi8(exp8, static_cast<__mmask64>(s4), vals);
        const __m512i lo =
            _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
        const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
        __m512i hi{};
        if constexpr (kSignMode == kSignModeAllNeg) {
          hi = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
        } else if constexpr (kSignMode == kSignModeMixed) {
          const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
          std::uint64_t sm = 0U;
          std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
          hi = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
        } else {
          hi = _mm512_and_si512(e_shr, m7f);
        }
        const __m512i u0 = _mm512_unpacklo_epi8(lo, hi);
        const __m512i u1 = _mm512_unpackhi_epi8(lo, hi);
        store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
        store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
      }
    }
  }
  if (__builtin_expect(i + 64U <= n_elems, 1)) {
    return u16_exp8_cas4_decode_tail_avx512_impl<kSignMode, kNt>(
        m7_p, m7_end, sgn_in, m0_in, aux_p, aux_end, t2p, t2_end, esc_in, esc_total, en, top, i,
        n_elems, dst);
  }
  return aux_p == aux_end && t2p == t2_end && en == esc_total;
}
#endif

inline void exp8_cas4_encode_block_scalar(const std::uint8_t exp_blk[64],
                                          const std::uint8_t top[4],
                                          const std::uint8_t enc_lut256[256],
                                          std::uint8_t m0_out[8], std::uint8_t*& aux_p,
                                          std::uint8_t*& t2p, std::uint8_t* esc_out,
                                          std::size_t& en) noexcept {
  std::uint64_t m[4]{};
  unsigned c[4]{};
  std::uint8_t buf[64];
  std::memcpy(buf, exp_blk, 64U);
  unsigned cur_n = 64U;
  for (int j = 0; j < 4; ++j) {
    unsigned next_n = 0U;
    std::uint64_t mask = 0U;
    for (unsigned k = 0U; k < cur_n; ++k) {
      if (buf[k] != top[j]) {
        mask |= UINT64_C(1) << k;
        buf[next_n++] = buf[k];
      }
    }
    m[j] = mask;
    c[j] = next_n;
    cur_n = next_n;
  }
  std::memcpy(m0_out, &m[0], 8U);
  const unsigned tot = c[0] + c[1] + c[2];
  std::uint64_t pk[4]{};
  unsigned bit = 0U;
  for (int j = 1; j < 4; ++j) {
    const unsigned n = c[j - 1];
    if (n != 0U) {
      const unsigned wi = bit >> 6U;
      const unsigned bo = bit & 63U;
      pk[wi] |= m[j] << bo;
      if (bo + n > 64U) pk[wi + 1U] |= m[j] >> (64U - bo);
      bit += n;
    }
  }
  const unsigned nb = (tot + 7U) >> 3U;
  std::memcpy(aux_p, pk, nb);
  aux_p += nb;
  if (cur_n > 0U) {
    const unsigned t2_nb = (cur_n + 1U) >> 1U;
    std::memset(t2p, 0, t2_nb);
    for (unsigned k = 0U; k < cur_n; ++k) {
      const std::uint8_t code = enc_lut256[buf[k]];
      t2p[k >> 1U] = static_cast<std::uint8_t>(t2p[k >> 1U] | (code << ((k & 1U) * 4U)));
      if (code == 15U) esc_out[en++] = buf[k];
    }
    t2p += t2_nb;
  }
}

[[nodiscard]] inline bool exp8_cas4_unpack_block_scalar(
    const std::uint8_t m0_in[8], const std::uint8_t*& aux_p, const std::uint8_t* aux_end,
    const std::uint8_t*& t2p, const std::uint8_t* t2_end, const std::uint8_t* esc_in,
    std::size_t esc_total, std::size_t& en, const std::uint8_t top[19],
    std::uint8_t out[64]) noexcept {
  std::uint64_t m[4]{};
  unsigned c[4]{};
  std::memcpy(&m[0], m0_in, 8U);
  c[0] = static_cast<unsigned>(__builtin_popcountll(m[0]));
  auto read_bits = [&](unsigned bit, unsigned n, std::uint64_t& dst_m) noexcept -> bool {
    dst_m = 0U;
    if (n == 0U) return true;
    const unsigned bi = bit >> 3U;
    const unsigned bo = bit & 7U;
    const std::size_t need = (static_cast<std::size_t>(bo) + n + 7U) >> 3U;
    if (bi + need > static_cast<std::size_t>(aux_end - aux_p)) return false;
    std::uint64_t w = 0U;
    for (std::size_t k = 0U; k < need && k < 8U; ++k) {
      w |= static_cast<std::uint64_t>(aux_p[bi + k]) << (k * 8U);
    }
    w >>= bo;
    if (need == 9U) w |= static_cast<std::uint64_t>(aux_p[bi + 8U]) << (64U - bo);
    dst_m = (n == 64U) ? w : (w & ((UINT64_C(1) << n) - 1U));
    return true;
  };
  unsigned bit = 0U;
  if (!read_bits(bit, c[0], m[1])) return false;
  c[1] = static_cast<unsigned>(__builtin_popcountll(m[1]));
  bit += c[0];
  if (!read_bits(bit, c[1], m[2])) return false;
  c[2] = static_cast<unsigned>(__builtin_popcountll(m[2]));
  bit += c[1];
  if (!read_bits(bit, c[2], m[3])) return false;
  c[3] = static_cast<unsigned>(__builtin_popcountll(m[3]));
  bit += c[2];
  const unsigned nb = (bit + 7U) >> 3U;
  if (static_cast<std::size_t>(aux_end - aux_p) < nb) return false;
  aux_p += nb;
  std::uint8_t buf[64]{};
  if (c[3] > 0U) {
    const std::size_t t2_nb = (c[3] + 1U) >> 1U;
    if (static_cast<std::size_t>(t2_end - t2p) < t2_nb) return false;
    for (unsigned k = 0U; k < c[3]; ++k) {
      const auto code = static_cast<std::uint8_t>((t2p[k >> 1U] >> ((k & 1U) * 4U)) & 0x0FU);
      if (code == 15U) {
        if (en >= esc_total) return false;
        buf[k] = esc_in[en++];
      } else {
        buf[k] = top[4U + code];
      }
    }
    t2p += t2_nb;
  }
  for (int j = 3; j >= 0; --j) {
    const unsigned n = (j == 0) ? 64U : c[j - 1];
    std::uint8_t nxt[64];
    unsigned src_i = 0U;
    for (unsigned k = 0U; k < n; ++k) {
      nxt[k] = ((m[j] >> k) & 1U) != 0U ? buf[src_i++] : top[j];
    }
    std::memcpy(buf, nxt, n);
  }
  std::memcpy(out, buf, 64U);
  return true;
}

inline void fp32_exp8_cas4_encode(const std::uint8_t* src, std::size_t n_floats,
                                  const std::uint8_t top[4], const std::uint8_t enc_lut256[256],
                                  std::uint8_t* lo16, std::uint8_t* m7_out, std::uint8_t* sgn_out,
                                  std::uint32_t& sign_mode, std::uint8_t* m0_out,
                                  std::uint8_t* aux_out, std::size_t& aux_sz, std::uint8_t* t2_out,
                                  std::size_t& t2_sz, std::uint8_t* esc_out,
                                  std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    fp32_exp8_cas4_encode_avx512(src, n_floats, top, enc_lut256, lo16, m7_out, sgn_out, sign_mode,
                                 m0_out, aux_out, aux_sz, t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t* aux_p = aux_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t m7[64], exp8[64];
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 4U;
      lo16[(i + k) * 2U] = p[0];
      lo16[(i + k) * 2U + 1U] = p[1];
      m7[k] = static_cast<std::uint8_t>(p[2] & 0x7FU);
      if ((p[3] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      exp8[k] = static_cast<std::uint8_t>(((p[3] & 0x7FU) << 1U) | (p[2] >> 7U));
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    pack7b_64_scalar(m7, m7_p);
    m7_p += 56U;
    exp8_cas4_encode_block_scalar(exp8, top, enc_lut256, m0_out + (i >> 3U), aux_p, t2p, esc_out,
                                  esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  aux_sz = static_cast<std::size_t>(aux_p - aux_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

[[nodiscard]] inline bool fp32_exp8_cas4_decode(
    const std::uint8_t* lo16, const std::uint8_t* m7_in, const std::uint8_t* sgn_in,
    std::uint32_t sign_mode, const std::uint8_t* m0_in, const std::uint8_t* aux_in,
    std::size_t aux_sz, const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t top[19], std::size_t n_floats, std::uint8_t* dst,
    bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt
                 ? fp32_exp8_cas4_decode_avx512_impl<kSignModeMixed, true>(
                       lo16, m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in,
                       esc_total, top, n_floats, dst)
                 : fp32_exp8_cas4_decode_avx512_impl<kSignModeMixed, false>(
                       lo16, m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in,
                       esc_total, top, n_floats, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt
                 ? fp32_exp8_cas4_decode_avx512_impl<kSignModeAllPos, true>(
                       lo16, m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in,
                       esc_total, top, n_floats, dst)
                 : fp32_exp8_cas4_decode_avx512_impl<kSignModeAllPos, false>(
                       lo16, m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in,
                       esc_total, top, n_floats, dst);
    }
    return use_nt
               ? fp32_exp8_cas4_decode_avx512_impl<kSignModeAllNeg, true>(
                     lo16, m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total,
                     top, n_floats, dst)
               : fp32_exp8_cas4_decode_avx512_impl<kSignModeAllNeg, false>(
                     lo16, m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total,
                     top, n_floats, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* aux_p = aux_in;
  const std::uint8_t* const aux_end = aux_in + aux_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* m7_p = m7_in;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t exp8[64], m7[64];
    if (!exp8_cas4_unpack_block_scalar(m0_in + (i >> 3U), aux_p, aux_end, t2p, t2_end, esc_in,
                                       esc_total, en, top, exp8)) {
      return false;
    }
    unpack7b_64_scalar(m7_p, m7);
    m7_p += 56U;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      std::uint8_t* p = dst + (i + k) * 4U;
      p[0] = lo16[(i + k) * 2U];
      p[1] = lo16[(i + k) * 2U + 1U];
      p[2] = static_cast<std::uint8_t>(m7[k] | ((exp8[k] & 1U) << 7U));
      p[3] = static_cast<std::uint8_t>((exp8[k] >> 1U) | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return aux_p == aux_end && t2p == t2_end && en == esc_total;
}

inline void u16_exp8_cas4_encode(const std::uint8_t* src, std::size_t n_elems,
                                 const std::uint8_t top[4], const std::uint8_t enc_lut256[256],
                                 std::uint8_t* m7_out, std::uint8_t* sgn_out,
                                 std::uint32_t& sign_mode, std::uint8_t* m0_out,
                                 std::uint8_t* aux_out, std::size_t& aux_sz, std::uint8_t* t2_out,
                                 std::size_t& t2_sz, std::uint8_t* esc_out,
                                 std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    u16_exp8_cas4_encode_avx512(src, n_elems, top, enc_lut256, m7_out, sgn_out, sign_mode, m0_out,
                                aux_out, aux_sz, t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t* aux_p = aux_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t m7[64], exp8[64];
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 2U;
      m7[k] = static_cast<std::uint8_t>(p[0] & 0x7FU);
      if ((p[1] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      exp8[k] = static_cast<std::uint8_t>(((p[1] & 0x7FU) << 1U) | (p[0] >> 7U));
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    pack7b_64_scalar(m7, m7_p);
    m7_p += 56U;
    exp8_cas4_encode_block_scalar(exp8, top, enc_lut256, m0_out + (i >> 3U), aux_p, t2p, esc_out,
                                  esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  aux_sz = static_cast<std::size_t>(aux_p - aux_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

[[nodiscard]] inline bool u16_exp8_cas4_decode(
    const std::uint8_t* m7_in, const std::uint8_t* sgn_in, std::uint32_t sign_mode,
    const std::uint8_t* m0_in, const std::uint8_t* aux_in, std::size_t aux_sz,
    const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t top[19], std::size_t n_elems, std::uint8_t* dst,
    bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt
                 ? u16_exp8_cas4_decode_avx512_impl<kSignModeMixed, true>(
                       m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total, top,
                       n_elems, dst)
                 : u16_exp8_cas4_decode_avx512_impl<kSignModeMixed, false>(
                       m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total, top,
                       n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt
                 ? u16_exp8_cas4_decode_avx512_impl<kSignModeAllPos, true>(
                       m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total, top,
                       n_elems, dst)
                 : u16_exp8_cas4_decode_avx512_impl<kSignModeAllPos, false>(
                       m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total, top,
                       n_elems, dst);
    }
    return use_nt
               ? u16_exp8_cas4_decode_avx512_impl<kSignModeAllNeg, true>(
                     m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total, top,
                     n_elems, dst)
               : u16_exp8_cas4_decode_avx512_impl<kSignModeAllNeg, false>(
                     m7_in, sgn_in, m0_in, aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_total, top,
                     n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* aux_p = aux_in;
  const std::uint8_t* const aux_end = aux_in + aux_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* m7_p = m7_in;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t exp8[64], m7[64];
    if (!exp8_cas4_unpack_block_scalar(m0_in + (i >> 3U), aux_p, aux_end, t2p, t2_end, esc_in,
                                       esc_total, en, top, exp8)) {
      return false;
    }
    unpack7b_64_scalar(m7_p, m7);
    m7_p += 56U;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      std::uint8_t* p = dst + (i + k) * 2U;
      p[0] = static_cast<std::uint8_t>(m7[k] | ((exp8[k] & 1U) << 7U));
      p[1] = static_cast<std::uint8_t>((exp8[k] >> 1U) | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return aux_p == aux_end && t2p == t2_end && en == esc_total;
}

inline constexpr std::size_t kMaxPal1Esc = 4096U;

inline void exp8_s224_pack_block_scalar(const std::uint8_t exp8[64],
                                        const std::uint8_t enc_lut256[256],
                                        std::uint8_t b2_t0_out[16], std::uint8_t*& t1p,
                                        std::uint8_t*& t2p, std::uint8_t* esc_out,
                                        std::size_t& en) noexcept {
  std::memset(b2_t0_out, 0, 16U);
  std::uint8_t t1v[64]{};
  std::uint8_t t2v[64]{};
  unsigned ct1 = 0U, ct2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t r = enc_lut256[exp8[k]];
    const std::uint8_t b = (r < 3U) ? r : 3U;
    b2_t0_out[k >> 2U] =
        static_cast<std::uint8_t>(b2_t0_out[k >> 2U] | (b << ((k & 3U) * 2U)));
    if (b == 3U) {
      const auto r1 = static_cast<std::uint8_t>(r - 3U);
      const std::uint8_t b1 = (r1 < 3U) ? r1 : 3U;
      t1v[ct1++] = b1;
      if (b1 == 3U) {
        const auto r2 = static_cast<std::uint8_t>(r - 6U);
        const std::uint8_t b2 = (r2 < 15U) ? r2 : 15U;
        t2v[ct2++] = b2;
        if (b2 == 15U) esc_out[en++] = exp8[k];
      }
    }
  }
  const unsigned nb1 = (ct1 + 3U) >> 2U;
  std::memset(t1p, 0, nb1);
  for (unsigned k = 0U; k < ct1; ++k) {
    t1p[k >> 2U] = static_cast<std::uint8_t>(t1p[k >> 2U] | (t1v[k] << ((k & 3U) * 2U)));
  }
  t1p += nb1;
  const unsigned nb2 = (ct2 + 1U) >> 1U;
  std::memset(t2p, 0, nb2);
  for (unsigned k = 0U; k < ct2; ++k) {
    t2p[k >> 1U] = static_cast<std::uint8_t>(t2p[k >> 1U] | (t2v[k] << ((k & 1U) * 4U)));
  }
  t2p += nb2;
}

[[nodiscard]] inline bool exp8_s224_unpack_block_scalar(
    const std::uint8_t b2_t0_in[16], const std::uint8_t*& t1p, const std::uint8_t* t1_end,
    const std::uint8_t*& t2p, const std::uint8_t* t2_end, const std::uint8_t* esc_in,
    std::size_t esc_total, std::size_t& en, const std::uint8_t dec_lut64[64],
    std::uint8_t exp8[64]) noexcept {
  unsigned ct1 = 0U;
  std::uint8_t bs[64]{};
  for (std::size_t k = 0U; k < 64U; ++k) {
    const auto b = static_cast<std::uint8_t>((b2_t0_in[k >> 2U] >> ((k & 3U) * 2U)) & 0x03U);
    bs[k] = b;
    if (b == 3U) ++ct1;
  }
  const std::size_t need_t1 = (ct1 + 3U) >> 2U;
  if (need_t1 > static_cast<std::size_t>(t1_end - t1p)) return false;
  std::uint8_t b1s[64]{};
  unsigned ct2 = 0U;
  for (unsigned k = 0U; k < ct1; ++k) {
    const auto b1 = static_cast<std::uint8_t>((t1p[k >> 2U] >> ((k & 3U) * 2U)) & 0x03U);
    b1s[k] = b1;
    if (b1 == 3U) ++ct2;
  }
  t1p += need_t1;
  const std::size_t need_t2 = (ct2 + 1U) >> 1U;
  if (need_t2 > static_cast<std::size_t>(t2_end - t2p)) return false;
  unsigned i1 = 0U, i2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    std::uint8_t r = bs[k];
    if (r == 3U) {
      const std::uint8_t b1 = b1s[i1++];
      if (b1 == 3U) {
        const auto b2 = static_cast<std::uint8_t>((t2p[i2 >> 1U] >> ((i2 & 1U) * 4U)) & 0x0FU);
        ++i2;
        r = static_cast<std::uint8_t>(6U + b2);
      } else {
        r = static_cast<std::uint8_t>(3U + b1);
      }
    }
    if (r == 21U) {
      if (en >= esc_total) return false;
      exp8[k] = esc_in[en++];
    } else if (r < 21U) {
      exp8[k] = dec_lut64[r];
    } else {
      return false;
    }
  }
  t2p += need_t2;
  return true;
}

inline void s144_pack_block_scalar(const std::uint8_t ae[64], const std::uint8_t enc_lut[128],
                                   std::uint8_t m0_out[8], std::uint8_t*& t1p, std::uint8_t*& t2p,
                                   std::uint8_t* esc_out, std::size_t& en) noexcept {
  std::uint64_t m0 = 0U;
  std::uint8_t t1v[64]{};
  std::uint8_t t2v[64]{};
  unsigned ct1 = 0U, ct2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    const std::uint8_t r = enc_lut[ae[k] & 0x7FU];
    if (r != 0U) {
      m0 |= UINT64_C(1) << k;
      const auto r1 = static_cast<std::uint8_t>(r - 1U);
      const std::uint8_t b1 = (r1 < 15U) ? r1 : 15U;
      t1v[ct1++] = b1;
      if (b1 == 15U) {
        const auto r2 = static_cast<std::uint8_t>(r - 16U);
        const std::uint8_t b2 = (r2 < 15U) ? r2 : 15U;
        t2v[ct2++] = b2;
        if (b2 == 15U) esc_out[en++] = ae[k];
      }
    }
  }
  std::memcpy(m0_out, &m0, 8U);
  const unsigned nb1 = (ct1 + 1U) >> 1U;
  for (unsigned k = 0U; k < ct1; k += 2U) {
    *t1p++ = static_cast<std::uint8_t>((t1v[k] & 0x0FU) | ((t1v[k + 1U] & 0x0FU) << 4U));
  }
  (void)nb1;
  for (unsigned k = 0U; k < ct2; k += 2U) {
    *t2p++ = static_cast<std::uint8_t>((t2v[k] & 0x0FU) | ((t2v[k + 1U] & 0x0FU) << 4U));
  }
}

[[nodiscard]] inline bool s144_unpack_block_scalar(
    const std::uint8_t m0_in[8], const std::uint8_t*& t1p, const std::uint8_t* t1_end,
    const std::uint8_t*& t2p, const std::uint8_t* t2_end, const std::uint8_t* esc_in,
    std::size_t esc_total, std::size_t& en, const std::uint8_t dec_lut64[64],
    std::uint8_t ae[64]) noexcept {
  std::uint64_t m0 = 0U;
  std::memcpy(&m0, m0_in, 8U);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
  const std::size_t need_t1 = (ct1 + 1U) >> 1U;
  if (need_t1 > static_cast<std::size_t>(t1_end - t1p)) return false;
  std::uint8_t b1s[64]{};
  unsigned ct2 = 0U;
  for (unsigned k = 0U; k < ct1; ++k) {
    const auto b1 = static_cast<std::uint8_t>((t1p[k >> 1U] >> ((k & 1U) * 4U)) & 0x0FU);
    b1s[k] = b1;
    if (b1 == 15U) ++ct2;
  }
  t1p += need_t1;
  const std::size_t need_t2 = (ct2 + 1U) >> 1U;
  if (need_t2 > static_cast<std::size_t>(t2_end - t2p)) return false;
  unsigned i1 = 0U, i2 = 0U;
  for (std::size_t k = 0U; k < 64U; ++k) {
    if (((m0 >> k) & 1U) == 0U) {
      ae[k] = dec_lut64[0];
      continue;
    }
    const std::uint8_t b1 = b1s[i1++];
    std::uint8_t r = static_cast<std::uint8_t>(1U + b1);
    if (b1 == 15U) {
      const auto b2 = static_cast<std::uint8_t>((t2p[i2 >> 1U] >> ((i2 & 1U) * 4U)) & 0x0FU);
      ++i2;
      r = static_cast<std::uint8_t>(16U + b2);
    }
    if (r == 31U) {
      if (en >= esc_total) return false;
      ae[k] = esc_in[en++];
    } else if (r < 31U) {
      ae[k] = dec_lut64[r];
    } else {
      return false;
    }
  }
  t2p += need_t2;
  return true;
}

#if METAFLUX_NVME_CODEC_X86_SIMD
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
s144_pack_rank_avx512(__m512i ae, __m512i rank, std::uint8_t* __restrict m0_out,
                      std::uint8_t*& t1p, std::uint8_t*& t2p, std::uint8_t* __restrict esc_out,
                      std::size_t& en) noexcept {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i c1 = _mm512_set1_epi8(1);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c16 = _mm512_set1_epi8(16);
  const __m512i c31 = _mm512_set1_epi8(31);
  const std::uint64_t m0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(rank, zero));
  std::memcpy(m0_out, &m0, 8U);
  if (m0 != 0U) {
    const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
    const __m512i r1 = _mm512_subs_epu8(_mm512_maskz_compress_epi8(m0, rank), c1);
    const __m512i b1 = _mm512_min_epu8(r1, c15);
    const __m512i pk1 = _mm512_or_si512(b1, _mm512_srli_epi16(b1, 4));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t1p), _mm512_cvtepi16_epi8(pk1));
    t1p += (ct1 + 1U) >> 1U;
    const __mmask64 mt2 = _mm512_cmpge_epu8_mask(rank, c16);
    if (mt2 != 0U) {
      const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
      const __m512i r2 =
          _mm512_min_epu8(_mm512_maskz_compress_epi8(mt2, _mm512_subs_epu8(rank, c16)), c15);
      const __m512i pk2 = _mm512_or_si512(r2, _mm512_srli_epi16(r2, 4));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk2));
      t2p += (ct2 + 1U) >> 1U;
      const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c31);
      _mm512_storeu_si512(esc_out + en, _mm512_maskz_compress_epi8(me, ae));
      en += static_cast<std::size_t>(__builtin_popcountll(me));
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
s144_unpack_rank_avx512(std::uint64_t m0, const std::uint8_t*& t1p, const std::uint8_t* t1_end,
                        const std::uint8_t*& t2p, const std::uint8_t* t2_end,
                        const std::uint8_t* esc_in, std::size_t esc_total, std::size_t& en,
                        __m512i dlut, __m512i& ae_out) noexcept {
  const __m512i c1 = _mm512_set1_epi8(1);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c31 = _mm512_set1_epi8(31);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  __m512i rank = _mm512_setzero_si512();
  if (__builtin_expect(m0 != 0U, 1)) {
    const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
    const std::size_t need_t1 = (ct1 + 1U) >> 1U;
    const std::size_t rem_t1 = static_cast<std::size_t>(t1_end - t1p);
    __m256i tr1;
    if (__builtin_expect(rem_t1 >= 32U, 1)) {
      tr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t1p));
    } else {
      if (need_t1 > rem_t1) return false;
      std::uint8_t tmp[32]{};
      for (std::size_t j = 0U; j < rem_t1; ++j) tmp[j] = t1p[j];
      tr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp));
    }
    t1p += need_t1;
    const __m512i t116 = _mm512_cvtepu8_epi16(tr1);
    __m512i b1 = _mm512_and_si512(_mm512_or_si512(t116, _mm512_slli_epi16(t116, 4)), m0f0f);
    const __mmask64 valid_t1 = _bzhi_u64(~UINT64_C(0), ct1);
    const __mmask64 mt2 = _mm512_mask_cmpeq_epi8_mask(valid_t1, b1, c15);
    const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
    const std::size_t need_t2 = (ct2 + 1U) >> 1U;
    const std::size_t rem_t2 = static_cast<std::size_t>(t2_end - t2p);
    if (__builtin_expect(rem_t2 >= 32U, 1)) {
      const __m256i tr2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
      t2p += need_t2;
      const __m512i t216 = _mm512_cvtepu8_epi16(tr2);
      const __m512i b2 =
          _mm512_and_si512(_mm512_or_si512(t216, _mm512_slli_epi16(t216, 4)), m0f0f);
      b1 = _mm512_mask_expand_epi8(b1, mt2, _mm512_add_epi8(b2, c15));
    } else if (mt2 != 0U) {
      if (need_t2 > rem_t2) return false;
      std::uint8_t tmp[32]{};
      for (std::size_t j = 0U; j < rem_t2; ++j) tmp[j] = t2p[j];
      const __m256i tr2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp));
      t2p += need_t2;
      const __m512i t216 = _mm512_cvtepu8_epi16(tr2);
      const __m512i b2 =
          _mm512_and_si512(_mm512_or_si512(t216, _mm512_slli_epi16(t216, 4)), m0f0f);
      b1 = _mm512_mask_expand_epi8(b1, mt2, _mm512_add_epi8(b2, c15));
    }
    rank = _mm512_mask_expand_epi8(rank, m0, _mm512_add_epi8(b1, c1));
  }
  __m512i ae = _mm512_permutexvar_epi8(rank, dlut);
  const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c31);
  const std::size_t rem_esc = esc_total - en;
  if (__builtin_expect(rem_esc >= 64U, 1)) {
    const __m512i ev = _mm512_loadu_si512(esc_in + en);
    en += static_cast<std::size_t>(__builtin_popcountll(me));
    ae = _mm512_mask_expand_epi8(ae, me, ev);
  } else if (__builtin_expect(me != 0U, 0)) {
    const std::size_t ce = static_cast<std::size_t>(__builtin_popcountll(me));
    if (ce > rem_esc) return false;
    alignas(64) std::uint8_t etmp[64]{};
    for (std::size_t j = 0U; j < ce; ++j) etmp[j] = esc_in[en + j];
    en += ce;
    ae = _mm512_mask_expand_epi8(ae, me, _mm512_load_si512(etmp));
  }
  ae_out = ae;
  return true;
}

#define MF_FP32_EXP8_S224_ENC_BODY(PACK_RANK_FN, TGT_STR)                                        \
  const __m512i idx_lo0 = _mm512_set_epi16(                                                      \
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,                            \
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);                                \
  const __m512i idx_hi16 = _mm512_set_epi16(                                                     \
      63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33,                            \
      31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);                                \
  const __m512i idx_even = _mm512_set_epi8(                                                      \
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,              \
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,                            \
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,                            \
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);                                \
  const __m512i zero = _mm512_setzero_si512();                                                   \
  const __m512i m7f = _mm512_set1_epi8(0x7F);                                                    \
  const __m512i c21 = _mm512_set1_epi8(21);                                                      \
  const __m512i lut0 = _mm512_loadu_si512(enc_lut256 + ((kLutWin == 2) ? 128U : 0U));            \
  const __m512i lut1 = _mm512_loadu_si512(enc_lut256 + ((kLutWin == 2) ? 192U : 64U));           \
  const __m512i lut2 = (kLutWin == 0) ? _mm512_loadu_si512(enc_lut256 + 128U) : zero;            \
  const __m512i lut3 = (kLutWin == 0) ? _mm512_loadu_si512(enc_lut256 + 192U) : zero;            \
  std::uint8_t* t1p = t1_out;                                                                    \
  std::uint8_t* t2p = t2_out;                                                                    \
  std::uint8_t* m7_p = m7_out;                                                                   \
  std::size_t en = 0U;                                                                           \
  std::uint64_t any_neg = 0U;                                                                    \
  std::uint64_t all_neg = ~UINT64_C(0);                                                          \
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;                                 \
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;                                       \
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : zero;                                               \
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;                                   \
  bool lo_first = kHasLoNt ? lo_nt->first : true;                                                \
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;                                  \
  if constexpr (kHasLoNt) {                                                                      \
    if (m7_nt != nullptr && n_floats >= 512U) {                                                  \
      alignas(64) std::uint8_t exp_stg[512];                                                     \
      std::uint8_t* m7_dst = m7_nt->stream_dst;                                                  \
      std::size_t m7_written = m7_nt->written;                                                   \
      __m512i m7_prev = m7_nt->prev;                                                             \
      bool m7_first = m7_nt->first;                                                              \
      std::uint8_t* m7_head = m7_nt->head_buf;                                                   \
      const __m512i align_init = _mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1);                       \
      const __m512i c1_q = _mm512_set1_epi64(1);                                                 \
      const std::size_t main_floats = n_floats & ~std::size_t{511U};                             \
      auto emit_nt_fast = [&](__m512i v, std::uint8_t* __restrict dst_p, std::size_t& wr,        \
                              __m512i& prev_r, bool is_f, std::uint8_t* head_p)                  \
                              __attribute__((always_inline, target(TGT_STR))) noexcept {         \
        if (is_f) {                                                                              \
          prev_r = v;                                                                            \
          if constexpr (!kLeadZero) {                                                            \
            _mm512_store_si512(head_p, v);                                                       \
          }                                                                                      \
        } else {                                                                                 \
          const __m512i aligned =                                                                \
              kLeadZero ? prev_r : _mm512_permutex2var_epi8(prev_r, lo_shift, v);                \
          _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_p + wr), aligned);                  \
          wr += 64U;                                                                             \
          prev_r = v;                                                                            \
        }                                                                                        \
      };                                                                                         \
      auto run_grp = [&](std::size_t gi, bool is_f)                                              \
                         __attribute__((always_inline, target(TGT_STR))) noexcept {              \
        auto mp1_blk = [&](std::size_t k, bool f_lo)                                             \
                           __attribute__((always_inline, target(TGT_STR))) noexcept -> __m512i { \
          const std::size_t idx = gi + k * 64U;                                                  \
          const __m512i v0 = _mm512_loadu_si512(src + idx * 4U);                                 \
          const __m512i v1 = _mm512_loadu_si512(src + idx * 4U + 64U);                           \
          const __m512i v2 = _mm512_loadu_si512(src + idx * 4U + 128U);                          \
          const __m512i v3 = _mm512_loadu_si512(src + idx * 4U + 192U);                          \
          emit_nt_fast(_mm512_permutex2var_epi16(v0, idx_lo0, v1), lo_dst, lo_written, lo_prev,  \
                       f_lo, lo_head);                                                           \
          emit_nt_fast(_mm512_permutex2var_epi16(v2, idx_lo0, v3), lo_dst, lo_written, lo_prev,  \
                       false, lo_head);                                                          \
          const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);                        \
          const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);                        \
          const std::uint64_t sm =                                                               \
              static_cast<std::uint64_t>(                                                        \
                  static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) |               \
              (static_cast<std::uint64_t>(                                                       \
                   static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))                \
               << 32U);                                                                          \
          any_neg |= sm;                                                                         \
          all_neg &= sm;                                                                         \
          std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);                                           \
          const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);                         \
          const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,      \
                                                        _mm512_srli_epi16(h1, 7));               \
          _mm512_store_si512(exp_stg + k * 64U, exp8);                                           \
          return pack7b_reg_avx512(_mm512_and_si512(b2, m7f));                                   \
        };                                                                                       \
        __m512i prev_p = mp1_blk(0U, is_f);                                                      \
        __m512i align_idx = align_init;                                                          \
        for (std::size_t k = 1U; k < 8U; ++k) {                                                  \
          const __m512i cur_p = mp1_blk(k, false);                                               \
          const __m512i ps = _mm512_alignr_epi64(prev_p, prev_p, 7);                             \
          const __m512i out64 = _mm512_permutex2var_epi64(ps, align_idx, cur_p);                 \
          emit_nt_fast(out64, m7_dst, m7_written, m7_prev, is_f && k == 1U, m7_head);            \
          prev_p = cur_p;                                                                        \
          align_idx = _mm512_add_epi64(align_idx, c1_q);                                         \
        }                                                                                        \
        for (std::size_t k = 0U; k < 8U; ++k) {                                                  \
          const __m512i exp8 = _mm512_load_si512(exp_stg + k * 64U);                             \
          __m512i rank;                                                                          \
          if constexpr (kLutWin == 1) {                                                          \
            rank = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(lut0, exp8, lut1),              \
                                        _mm512_movepi8_mask(exp8), c21);                         \
          } else if constexpr (kLutWin == 2) {                                                   \
            rank = _mm512_mask_mov_epi8(c21, _mm512_movepi8_mask(exp8),                          \
                                        _mm512_permutex2var_epi8(lut0, exp8, lut1));             \
          } else {                                                                               \
            const __m512i r_lo = _mm512_permutex2var_epi8(lut0, exp8, lut1);                     \
            const __m512i r_hi = _mm512_permutex2var_epi8(lut2, exp8, lut3);                     \
            rank = _mm512_mask_blend_epi8(_mm512_movepi8_mask(exp8), r_lo, r_hi);                \
          }                                                                                      \
          PACK_RANK_FN(exp8, rank, b2_t0_out + (gi + k * 64U) / 4U, t1p, t2p, esc_out, en);      \
        }                                                                                        \
      };                                                                                         \
      std::size_t i = 0U;                                                                        \
      if (lo_first && m7_first) {                                                                \
        run_grp(0U, true);                                                                       \
        lo_first = false;                                                                        \
        m7_first = false;                                                                        \
        i = 512U;                                                                                \
      }                                                                                          \
      for (; i + 512U <= main_floats; i += 512U) {                                               \
        run_grp(i, false);                                                                       \
      }                                                                                          \
      m7_nt->prev = m7_prev;                                                                     \
      m7_nt->written = m7_written;                                                               \
      m7_nt->first = m7_first;                                                                   \
      m7_p = m7_out + (i >> 3U) * 7U;                                                            \
      for (; i + 64U <= n_floats; i += 64U) {                                                    \
        const __m512i v0 = _mm512_loadu_si512(src + i * 4U);                                     \
        const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);                               \
        const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);                              \
        const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);                              \
        const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);                           \
        const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);                           \
        zmm_nt_emit_local(l0, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,        \
                          lo_first, lo_head);                                                    \
        zmm_nt_emit_local(l1, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,        \
                          lo_first, lo_head);                                                    \
        const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);                          \
        const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);                          \
        const std::uint64_t sm =                                                                 \
            static_cast<std::uint64_t>(                                                          \
                static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) |                 \
            (static_cast<std::uint64_t>(                                                         \
                 static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))                  \
             << 32U);                                                                            \
        any_neg |= sm;                                                                           \
        all_neg &= sm;                                                                           \
        std::memcpy(sgn_out + (i >> 3U), &sm, 8U);                                               \
        const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);                           \
        if (__builtin_expect(i + 128U <= n_floats, 1)) {                                         \
          pack7b_64_avx512<true>(_mm512_and_si512(b2, m7f), m7_p);                               \
        } else {                                                                                 \
          pack7b_64_avx512<false>(_mm512_and_si512(b2, m7f), m7_p);                              \
        }                                                                                        \
        m7_p += 56U;                                                                             \
        const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,        \
                                                      _mm512_srli_epi16(h1, 7));                 \
        __m512i rank;                                                                            \
        if constexpr (kLutWin == 1) {                                                            \
          rank = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(lut0, exp8, lut1),                \
                                      _mm512_movepi8_mask(exp8), c21);                           \
        } else if constexpr (kLutWin == 2) {                                                     \
          rank = _mm512_mask_mov_epi8(c21, _mm512_movepi8_mask(exp8),                            \
                                      _mm512_permutex2var_epi8(lut0, exp8, lut1));               \
        } else {                                                                                 \
          const __m512i r_lo = _mm512_permutex2var_epi8(lut0, exp8, lut1);                       \
          const __m512i r_hi = _mm512_permutex2var_epi8(lut2, exp8, lut3);                       \
          rank = _mm512_mask_blend_epi8(_mm512_movepi8_mask(exp8), r_lo, r_hi);                  \
        }                                                                                        \
        PACK_RANK_FN(exp8, rank, b2_t0_out + i / 4U, t1p, t2p, esc_out, en);                     \
      }                                                                                          \
      lo_nt->prev = lo_prev;                                                                     \
      lo_nt->written = lo_written;                                                               \
      lo_nt->first = lo_first;                                                                   \
      sign_mode = (any_neg == 0U)                                                                \
                      ? kSignModeAllPos                                                          \
                      : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);          \
      t1_sz = static_cast<std::size_t>(t1p - t1_out);                                            \
      t2_sz = static_cast<std::size_t>(t2p - t2_out);                                            \
      esc_n = en;                                                                                \
      return;                                                                                    \
    }                                                                                            \
  }                                                                                              \
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {                                      \
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);                                         \
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);                                   \
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);                                  \
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);                                  \
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);                               \
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);                               \
    if constexpr (kHasLoNt) {                                                                    \
      zmm_nt_emit_local(l0, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,          \
                        lo_first, lo_head);                                                      \
      zmm_nt_emit_local(l1, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,          \
                        lo_first, lo_head);                                                      \
    } else {                                                                                     \
      _mm512_storeu_si512(lo16 + i * 2U, l0);                                                    \
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);                                              \
    }                                                                                            \
    const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);                              \
    const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);                              \
    const std::uint64_t sm =                                                                     \
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) | \
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))  \
         << 32U);                                                                                \
    any_neg |= sm;                                                                               \
    all_neg &= sm;                                                                               \
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);                                                   \
    const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);                               \
    if (__builtin_expect(i + 128U <= n_floats, 1)) {                                             \
      pack7b_64_avx512<true>(_mm512_and_si512(b2, m7f), m7_p);                                   \
    } else {                                                                                     \
      pack7b_64_avx512<false>(_mm512_and_si512(b2, m7f), m7_p);                                  \
    }                                                                                            \
    m7_p += 56U;                                                                                 \
    const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,            \
                                                  _mm512_srli_epi16(h1, 7));                     \
    __m512i rank;                                                                                \
    if constexpr (kLutWin == 1) {                                                                \
      rank = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(lut0, exp8, lut1),                    \
                                  _mm512_movepi8_mask(exp8), c21);                               \
    } else if constexpr (kLutWin == 2) {                                                         \
      rank = _mm512_mask_mov_epi8(c21, _mm512_movepi8_mask(exp8),                                \
                                  _mm512_permutex2var_epi8(lut0, exp8, lut1));                   \
    } else {                                                                                     \
      const __m512i r_lo = _mm512_permutex2var_epi8(lut0, exp8, lut1);                           \
      const __m512i r_hi = _mm512_permutex2var_epi8(lut2, exp8, lut3);                           \
      rank = _mm512_mask_blend_epi8(_mm512_movepi8_mask(exp8), r_lo, r_hi);                      \
    }                                                                                            \
    PACK_RANK_FN(exp8, rank, b2_t0_out + i / 4U, t1p, t2p, esc_out, en);                         \
  }                                                                                              \
  if constexpr (kHasLoNt) {                                                                      \
    lo_nt->prev = lo_prev;                                                                       \
    lo_nt->written = lo_written;                                                                 \
    lo_nt->first = lo_first;                                                                     \
  }                                                                                              \
  sign_mode = (any_neg == 0U)                                                                    \
                  ? kSignModeAllPos                                                              \
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);              \
  t1_sz = static_cast<std::size_t>(t1p - t1_out);                                                \
  t2_sz = static_cast<std::size_t>(t2p - t2_out);                                                \
  esc_n = en;

template <bool kHasLoNt, bool kLeadZero, int kLutWin = 0>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
fp32_exp8_s224_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_floats,
                                  const std::uint8_t enc_lut256[256],
                                  std::uint8_t* __restrict lo16, std::uint8_t* __restrict m7_out,
                                  std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                  std::uint8_t* __restrict b2_t0_out,
                                  std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                  std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                  std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                  ZmmNtStreamer* lo_nt, ZmmNtStreamer* m7_nt) noexcept {
  MF_FP32_EXP8_S224_ENC_BODY(s224_pack_rank_avx512, "avx512f,avx512bw,avx512vbmi,avx512vbmi2")
}

template <bool kHasLoNt, bool kLeadZero, int kLutWin = 0>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni"))) inline void
fp32_exp8_s224_encode_vnni_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_floats,
                                       const std::uint8_t enc_lut256[256],
                                       std::uint8_t* __restrict lo16,
                                       std::uint8_t* __restrict m7_out,
                                       std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                       std::uint8_t* __restrict b2_t0_out,
                                       std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                       std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                       std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                       ZmmNtStreamer* lo_nt, ZmmNtStreamer* m7_nt) noexcept {
  MF_FP32_EXP8_S224_ENC_BODY(s224_pack_rank_vnni_avx512,
                             "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni")
}
#undef MF_FP32_EXP8_S224_ENC_BODY

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
fp32_exp8_s224_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                             const std::uint8_t enc_lut256[256], std::uint8_t* __restrict lo16,
                             std::uint8_t* __restrict m7_out, std::uint8_t* __restrict sgn_out,
                             std::uint32_t& sign_mode, std::uint8_t* __restrict b2_t0_out,
                             std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                             std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                             std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                             ZmmNtStreamer* lo_nt = nullptr, ZmmNtStreamer* m7_nt = nullptr,
                             int lut_win = -1) noexcept {
  if (lut_win < 0) {
    bool has_lo = false;
    bool has_hi = false;
    for (std::size_t j = 0U; j < 128U; ++j) {
      has_lo = has_lo || (enc_lut256[j] != 21U);
      has_hi = has_hi || (enc_lut256[j + 128U] != 21U);
    }
    lut_win = !has_hi ? 1 : (!has_lo ? 2 : 0);
  }
  const bool use_vnni = has_avx512vnni();
  auto dispatch = [&]<bool kHasLoNt, bool kLeadZero>() {
    if (use_vnni) {
      if (lut_win == 1) {
        fp32_exp8_s224_encode_vnni_avx512_impl<kHasLoNt, kLeadZero, 1>(
            src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode, b2_t0_out, t1_out, t1_sz,
            t2_out, t2_sz, esc_out, esc_n, lo_nt, m7_nt);
      } else if (lut_win == 2) {
        fp32_exp8_s224_encode_vnni_avx512_impl<kHasLoNt, kLeadZero, 2>(
            src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode, b2_t0_out, t1_out, t1_sz,
            t2_out, t2_sz, esc_out, esc_n, lo_nt, m7_nt);
      } else {
        fp32_exp8_s224_encode_vnni_avx512_impl<kHasLoNt, kLeadZero, 0>(
            src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode, b2_t0_out, t1_out, t1_sz,
            t2_out, t2_sz, esc_out, esc_n, lo_nt, m7_nt);
      }
    } else {
      if (lut_win == 1) {
        fp32_exp8_s224_encode_avx512_impl<kHasLoNt, kLeadZero, 1>(
            src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode, b2_t0_out, t1_out, t1_sz,
            t2_out, t2_sz, esc_out, esc_n, lo_nt, m7_nt);
      } else if (lut_win == 2) {
        fp32_exp8_s224_encode_avx512_impl<kHasLoNt, kLeadZero, 2>(
            src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode, b2_t0_out, t1_out, t1_sz,
            t2_out, t2_sz, esc_out, esc_n, lo_nt, m7_nt);
      } else {
        fp32_exp8_s224_encode_avx512_impl<kHasLoNt, kLeadZero, 0>(
            src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode, b2_t0_out, t1_out, t1_sz,
            t2_out, t2_sz, esc_out, esc_n, lo_nt, m7_nt);
      }
    }
  };
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      dispatch.template operator()<true, true>();
    } else {
      dispatch.template operator()<true, false>();
    }
    return;
  }
  dispatch.template operator()<false, false>();
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
fp32_exp8_emit_block_raw_avx512(std::size_t idx, __m512i exp8, __m512i m7_raw,
                                const std::uint8_t* __restrict lo16,
                                const std::uint8_t* __restrict sgn_in,
                                std::uint8_t* __restrict dst, __m512i m80, __m512i m7f,
                                __m512i p_idx0, __m512i p_idx1) noexcept {
  // Fuse (& 0x7F) | ((exp8 & 1) << 7) into 1 vpsllw + 1 vpternlogd (0xD8: C ? B : A).
  const __m512i b2_dec =
      _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
  const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
  __m512i b3{};
  if constexpr (kSignMode == kSignModeAllNeg) {
    b3 = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
  } else if constexpr (kSignMode == kSignModeMixed) {
    const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
    std::uint64_t sm = 0U;
    std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
    // e_hi in [0, 127]: subtracting 0x80 mod 256 sets bit 7 in 1 masked vpsubb (avoids or+blend).
    b3 = _mm512_mask_sub_epi8(e_hi, sm, e_hi, m80);
  } else {
    b3 = _mm512_and_si512(e_shr, m7f);
  }
  const __m512i h_lo = _mm512_unpacklo_epi8(b2_dec, b3);
  const __m512i h_hi = _mm512_unpackhi_epi8(b2_dec, b3);
  const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
  const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
  const __m512i l0 = _mm512_loadu_si512(lo16 + idx * 2U);
  const __m512i l1 = _mm512_loadu_si512(lo16 + idx * 2U + 64U);
  const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
  const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
  store512_opt<kNt>(dst + idx * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
  store512_opt<kNt>(dst + idx * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
  const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
  const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
  store512_opt<kNt>(dst + idx * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
  store512_opt<kNt>(dst + idx * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
fp32_exp8_emit_block_avx512(std::size_t idx, __m512i exp8, const std::uint8_t*& m7_p,
                            std::size_t m7_rem, const std::uint8_t* __restrict lo16,
                            const std::uint8_t* __restrict sgn_in, std::uint8_t* __restrict dst,
                            __m512i m80, __m512i m7f, __m512i m01, __m512i p_idx0,
                            __m512i p_idx1) noexcept {
  (void)m01;
  const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, m7_rem);
  m7_p += 56U;
  fp32_exp8_emit_block_raw_avx512<kSignMode, kNt>(idx, exp8, m7_raw, lo16, sgn_in, dst, m80, m7f,
                                                  p_idx0, p_idx1);
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_exp8_s224_decode_tail_avx512_impl(const std::uint8_t* __restrict lo16,
                                       const std::uint8_t* m7_p, const std::uint8_t* m7_end,
                                       const std::uint8_t* __restrict sgn_in,
                                       const std::uint8_t* __restrict b2_t0_in,
                                       const std::uint8_t* t1p, const std::uint8_t* t1_end,
                                       const std::uint8_t* t2p, const std::uint8_t* t2_end,
                                       const std::uint8_t* esc_in, std::size_t esc_total,
                                       std::size_t en, __m512i dlut, std::size_t i,
                                       std::size_t n_floats,
                                       std::uint8_t* __restrict dst) noexcept {
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i m01 = _mm512_set1_epi8(0x01);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  for (; i + 64U <= n_floats; i += 64U) {
    __m512i exp8{};
    if (!s224_unpack_rank_avx512(b2_t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
                                 dlut, exp8)) {
      return false;
    }
    fp32_exp8_emit_block_avx512<kSignMode, kNt>(i, exp8, m7_p, static_cast<std::size_t>(m7_end - m7_p),
                                                lo16, sgn_in, dst, m80, m7f, m01, p_idx0, p_idx1);
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
fp32_exp8_emit_block_raw_vpermt2_avx512(std::size_t idx, __m512i exp8, __m512i m7_raw,
                                        const std::uint8_t* __restrict lo16,
                                        const std::uint8_t* __restrict sgn_in,
                                        std::uint8_t* __restrict dst, __m512i m80, __m512i m7f,
                                        __m512i pb0, __m512i pb1, __m512i pw0,
                                        __m512i pw1) noexcept {
  // Fuse (& 0x7F) | ((exp8 & 1) << 7) into 1 vpsllw + 1 vpternlogd (0xD8: C ? B : A).
  const __m512i b2_dec =
      _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
  const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
  __m512i b3{};
  if constexpr (kSignMode == kSignModeAllNeg) {
    b3 = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
  } else if constexpr (kSignMode == kSignModeMixed) {
    const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
    std::uint64_t sm = 0U;
    std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
    // e_hi in [0, 127]: subtracting 0x80 mod 256 sets bit 7 in 1 masked vpsubb (avoids or+blend).
    b3 = _mm512_mask_sub_epi8(e_hi, sm, e_hi, m80);
  } else {
    b3 = _mm512_and_si512(e_shr, m7f);
  }
  const __m512i pq0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i pq1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i hu0 = _mm512_unpacklo_epi8(b2_dec, b3);
  const __m512i hu1 = _mm512_unpackhi_epi8(b2_dec, b3);
  const __m512i h0 = _mm512_permutex2var_epi64(hu0, pq0, hu1);
  const __m512i h1 = _mm512_permutex2var_epi64(hu0, pq1, hu1);
  (void)pb0;
  (void)pb1;
  const __m512i l0 = _mm512_loadu_si512(lo16 + idx * 2U);
  const __m512i l1 = _mm512_loadu_si512(lo16 + idx * 2U + 64U);
  store512_opt<kNt>(dst + idx * 4U, _mm512_permutex2var_epi16(l0, pw0, h0));
  store512_opt<kNt>(dst + idx * 4U + 64U, _mm512_permutex2var_epi16(l0, pw1, h0));
  store512_opt<kNt>(dst + idx * 4U + 128U, _mm512_permutex2var_epi16(l1, pw0, h1));
  store512_opt<kNt>(dst + idx * 4U + 192U, _mm512_permutex2var_epi16(l1, pw1, h1));
}

template <std::uint32_t kSignMode, bool kNt = false, bool kHasEsc = true>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
fp32_exp8_s224_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                                  const std::uint8_t* __restrict m7_in,
                                  const std::uint8_t* __restrict sgn_in,
                                  const std::uint8_t* __restrict b2_t0_in,
                                  const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                  const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                  const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                  const std::uint8_t dec_lut64[64], std::size_t n_floats,
                                  std::uint8_t* __restrict dst) noexcept {
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i pb0 = _mm512_set_epi8(
      95, 31, 94, 30, 93, 29, 92, 28, 91, 27, 90, 26, 89, 25, 88, 24,
      87, 23, 86, 22, 85, 21, 84, 20, 83, 19, 82, 18, 81, 17, 80, 16,
      79, 15, 78, 14, 77, 13, 76, 12, 75, 11, 74, 10, 73, 9, 72, 8,
      71, 7, 70, 6, 69, 5, 68, 4, 67, 3, 66, 2, 65, 1, 64, 0);
  const __m512i pb1 = _mm512_add_epi8(pb0, _mm512_set1_epi8(32));
  const __m512i pw0 = _mm512_set_epi16(
      47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8,
      39, 7, 38, 6, 37, 5, 36, 4, 35, 3, 34, 2, 33, 1, 32, 0);
  const __m512i pw1 = _mm512_add_epi16(pw0, _mm512_set1_epi16(16));
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  __mmask64 bad_esc = 0U;
  const std::uint8_t* m7_p = m7_in;
  const std::uint8_t* const m7_end = m7_in + (n_floats / 64U) * 56U;
  std::size_t i = 0U;
  if (t1_sz >= 16U && t2_sz >= 32U && n_floats >= 128U) {
    const std::uint8_t* const t1_safe = t1_end - 16U;
    const std::uint8_t* const t2_safe = t2_end - 32U;
    const std::uint8_t* const t1_safe2 = (t1_sz >= 32U) ? (t1_end - 32U) : nullptr;
    const std::uint8_t* const t2_safe2 = (t2_sz >= 64U) ? (t2_end - 64U) : nullptr;
    auto emit1 = [&](__m512i ae, std::size_t idx)
        __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) noexcept {
          const __m512i m7_raw = unpack7b_64_raw_avx512(m7_in + (idx >> 3U) * 7U, 64U);
          fp32_exp8_emit_block_raw_vpermt2_avx512<kSignMode, kNt>(
              idx, ae, m7_raw, lo16, sgn_in, dst, m80, m7f, pb0, pb1, pw0, pw1);
        };
    auto pf_m26 = [&](std::size_t idx) __attribute__((always_inline)) noexcept {
      if constexpr (kNt) {
        _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1024U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1088U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1152U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(lo16 + idx * 2U + 1216U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(m7_in + (idx >> 3U) * 7U + 448U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(m7_in + (idx >> 3U) * 7U + 512U), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(b2_t0_in + idx / 4U + 128U), _MM_HINT_NTA);
      }
    };
    if constexpr (kHasEsc) {
      alignas(64) std::uint8_t esc_pad[256];
      const std::size_t n_blocks = n_floats >> 6U;
      const bool use_branch_esc = (esc_total * 16U <= n_blocks);
      const std::uint8_t* ep = esc_in;
      if (t1_safe2 != nullptr && t2_safe2 != nullptr && esc_total > 128U) {
        const std::uint8_t* const ep_lim2 = esc_in + (esc_total - 128U);
        if (use_branch_esc) {
          for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2;
               i += 128U) {
            pf_m26(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 1>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        } else {
          for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2;
               i += 128U) {
            pf_m26(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 0>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        }
        en = static_cast<std::size_t>(ep - esc_in);
      }
      std::size_t rem_esc = esc_total - en;
      if (t1_safe2 != nullptr && t2_safe2 != nullptr && i + 256U <= n_floats && t1p <= t1_safe2 &&
          t2p <= t2_safe2 && rem_esc <= 128U) {
        if (rem_esc > 0U) std::memcpy(esc_pad, esc_in + en, rem_esc);
        std::memset(esc_pad + rem_esc, 0, 128U);
        ep = esc_pad;
        const std::uint8_t* const ep_lim2_b = esc_pad + rem_esc;
        if (use_branch_esc) {
          for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2_b;
               i += 128U) {
            pf_m26(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 1>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        } else {
          for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2 && ep <= ep_lim2_b;
               i += 128U) {
            pf_m26(i);
            __m512i ae0{}, ae1{};
            s224_unpack_rank2_pad_avx512<true, 0>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut, ae0, ae1);
            emit1(ae0, i);
            emit1(ae1, i + 64U);
          }
        }
        const std::size_t used_esc = static_cast<std::size_t>(ep - esc_pad);
        if (__builtin_expect(used_esc > rem_esc, 0)) return false;
        en += used_esc;
        ep = esc_in + en;
        rem_esc = esc_total - en;
      }
      if (esc_total > 64U && rem_esc > 64U) {
        const std::uint8_t* const ep_lim = esc_in + (esc_total - 64U);
        if (use_branch_esc) {
          for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 1>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut), i);
          }
        } else {
          for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 0>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut), i);
          }
        }
        en = static_cast<std::size_t>(ep - esc_in);
        rem_esc = esc_total - en;
      }
      if (i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe && rem_esc <= 64U) {
        if (rem_esc > 0U) std::memcpy(esc_pad, esc_in + en, rem_esc);
        std::memset(esc_pad + rem_esc, 0, 64U);
        ep = esc_pad;
        const std::uint8_t* const ep_lim_b = esc_pad + rem_esc;
        if (use_branch_esc) {
          for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim_b;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 1>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut), i);
          }
        } else {
          for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim_b;
               i += 64U) {
            emit1(s224_unpack_rank1_pad_avx512<true, 0>(b2_t0_in + i / 4U, t1p, t2p, ep, dlut), i);
          }
        }
        const std::size_t used_esc = static_cast<std::size_t>(ep - esc_pad);
        if (__builtin_expect(used_esc > rem_esc, 0)) return false;
        en += used_esc;
      }
    } else {
      const std::uint8_t* ep_unused = nullptr;
      if (t1_safe2 != nullptr && t2_safe2 != nullptr) {
        for (; i + 256U <= n_floats && t1p <= t1_safe2 && t2p <= t2_safe2; i += 128U) {
          pf_m26(i);
          __m512i ae0{}, ae1{};
          s224_unpack_rank2_pad_avx512<false, 0>(b2_t0_in + i / 4U, t1p, t2p, ep_unused, dlut, ae0,
                                                 ae1, &bad_esc);
          emit1(ae0, i);
          emit1(ae1, i + 64U);
        }
      }
      for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
        emit1(s224_unpack_rank1_pad_avx512<false, 0>(b2_t0_in + i / 4U, t1p, t2p, ep_unused, dlut,
                                                     &bad_esc),
              i);
      }
    }
    m7_p = m7_in + (i >> 3U) * 7U;
    for (; i + 128U <= n_floats && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
      const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, 64U);
      m7_p += 56U;
      __m512i exp8{};
      if (!s224_unpack_rank_vpermb_fast_avx512<kHasEsc>(b2_t0_in + i / 4U, t1p, t2p, esc_in,
                                                        esc_total, en, dlut, exp8, &bad_esc)) {
        return false;
      }
      fp32_exp8_emit_block_raw_vpermt2_avx512<kSignMode, kNt>(i, exp8, m7_raw, lo16, sgn_in, dst,
                                                              m80, m7f, pb0, pb1, pw0, pw1);
    }
    if constexpr (!kHasEsc) {
      if (__builtin_expect(bad_esc != 0U, 0)) return false;
    }
  }
  if (__builtin_expect(i + 64U <= n_floats, 1)) {
    return fp32_exp8_s224_decode_tail_avx512_impl<kSignMode, kNt>(
        lo16, m7_p, m7_end, sgn_in, b2_t0_in, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
        dlut, i, n_floats, dst);
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_exp8_s224_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                                 const std::uint8_t enc_lut256[256],
                                 std::uint8_t* __restrict m7_out, std::uint8_t* __restrict sgn_out,
                                 std::uint32_t& sign_mode, std::uint8_t* __restrict b2_t0_out,
                                 std::uint8_t* __restrict t1_out, std::size_t& t1_sz,
                                 std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                                 std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                 ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i lut0 = _mm512_loadu_si512(enc_lut256);
  const __m512i lut1 = _mm512_loadu_si512(enc_lut256 + 64U);
  const __m512i lut2 = _mm512_loadu_si512(enc_lut256 + 128U);
  const __m512i lut3 = _mm512_loadu_si512(enc_lut256 + 192U);
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  alignas(64) std::uint8_t stg[512];
  std::size_t m7_fill = 0U;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : zero;
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  auto emit_s224_exp8 =
      [&](std::size_t idx, __m512i exp8)
          __attribute__((always_inline,
                         target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) noexcept {
        const __m512i r_lo = _mm512_permutex2var_epi8(lut0, exp8, lut1);
        const __m512i r_hi = _mm512_permutex2var_epi8(lut2, exp8, lut3);
        const __m512i rank = _mm512_mask_blend_epi8(_mm512_movepi8_mask(exp8), r_lo, r_hi);
        s224_pack_rank_avx512(exp8, rank, b2_t0_out + idx / 4U, t1p, t2p, esc_out, en);
      };
  std::size_t i = 0U;
  if constexpr (kHasLoNt) {
    // Compact 2-pass 512-element batch: Pass 1 packs 8x56 B -> 7x64 B purely in ZMM registers
    // (zero m7_stg STLF stalls) while writing aligned exp8 -> stg[512]; Pass 2 encodes ranks
    // with disjoint register pressure (no spills).
    const __m512i align_init = _mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1);
    const __m512i c1_q = _mm512_set1_epi64(1);
    for (; i + 512U <= n_elems; i += 512U) {
      auto mp1_blk =
          [&](std::size_t k)
              __attribute__((always_inline,
                             target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) noexcept
          -> __m512i {
        const std::size_t idx = i + k * 64U;
        const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);
        const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);
        const std::uint64_t sm =
            static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
            (static_cast<std::uint64_t>(
                 static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
             << 32U);
        any_neg |= sm;
        all_neg &= sm;
        std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
        const __m512i lo = _mm512_permutex2var_epi8(v0, idx_lo, v1);
        const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_lo,
                                                      _mm512_srli_epi16(v1, 7));
        _mm512_store_si512(stg + k * 64U, exp8);
        return pack7b_reg_avx512(_mm512_and_si512(lo, m7f));
      };
      __m512i prev_p = mp1_blk(0U);
      __m512i align_idx = align_init;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (std::size_t k = 1U; k < 8U; ++k) {
        const __m512i cur_p = mp1_blk(k);
        const __m512i ps = _mm512_alignr_epi64(prev_p, prev_p, 7);
        const __m512i out64 = _mm512_permutex2var_epi64(ps, align_idx, cur_p);
        zmm_nt_emit_local(out64, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,
                          lo_first, lo_head);
        prev_p = cur_p;
        align_idx = _mm512_add_epi64(align_idx, c1_q);
      }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (std::size_t k = 0U; k < 8U; ++k) {
        emit_s224_exp8(i + k * 64U, _mm512_load_si512(stg + k * 64U));
      }
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i lo = _mm512_permutex2var_epi8(v0, idx_lo, v1);
    const std::uint64_t sm =
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
         << 32U);
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kHasLoNt) {
      // At most 7 tail blocks remain after the 512-element loop (m7_fill <= 392 < 448).
      pack7b_64_avx512<true>(_mm512_and_si512(lo, m7f), stg + m7_fill);
      m7_fill += 56U;
    } else {
      if (__builtin_expect(i + 128U <= n_elems, 1)) {
        pack7b_64_avx512<true>(_mm512_and_si512(lo, m7f), m7_p);
      } else {
        pack7b_64_avx512<false>(_mm512_and_si512(lo, m7f), m7_p);
      }
      m7_p += 56U;
    }
    const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_lo,
                                                  _mm512_srli_epi16(v1, 7));
    emit_s224_exp8(i, exp8);
  }
  if constexpr (kHasLoNt) {
    if (m7_fill > 0U) {
      std::size_t fl = 0U;
      for (; fl + 64U <= m7_fill; fl += 64U) {
        zmm_nt_emit_local(_mm512_load_si512(stg + fl), lo_dst, lo_written,
                          kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
      }
      if (fl < m7_fill) {
        std::memcpy(m7_out, stg + fl, m7_fill - fl);
      }
    }
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = en;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_exp8_s224_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                            const std::uint8_t enc_lut256[256], std::uint8_t* __restrict m7_out,
                            std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                            std::uint8_t* __restrict b2_t0_out, std::uint8_t* __restrict t1_out,
                            std::size_t& t1_sz, std::uint8_t* __restrict t2_out,
                            std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                            std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      u16_exp8_s224_encode_avx512_impl<true, true>(src, n_elems, enc_lut256, m7_out, sgn_out,
                                                   sign_mode, b2_t0_out, t1_out, t1_sz, t2_out,
                                                   t2_sz, esc_out, esc_n, lo_nt);
    } else {
      u16_exp8_s224_encode_avx512_impl<true, false>(src, n_elems, enc_lut256, m7_out, sgn_out,
                                                    sign_mode, b2_t0_out, t1_out, t1_sz, t2_out,
                                                    t2_sz, esc_out, esc_n, lo_nt);
    }
    return;
  }
  u16_exp8_s224_encode_avx512_impl<false, false>(src, n_elems, enc_lut256, m7_out, sgn_out,
                                                 sign_mode, b2_t0_out, t1_out, t1_sz, t2_out,
                                                 t2_sz, esc_out, esc_n, nullptr);
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
u16_exp8_emit_block_raw_avx512(std::size_t idx, __m512i exp8, __m512i m7_raw,
                               const std::uint8_t* __restrict sgn_in,
                               std::uint8_t* __restrict dst, __m512i m80, __m512i m7f,
                               __m512i p_idx0, __m512i p_idx1) noexcept {
  const __m512i lo =
      _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
  const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
  __m512i hi{};
  if constexpr (kSignMode == kSignModeAllNeg) {
    hi = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
  } else if constexpr (kSignMode == kSignModeMixed) {
    const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
    std::uint64_t sm = 0U;
    std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
    hi = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
  } else {
    hi = _mm512_and_si512(e_shr, m7f);
  }
  const __m512i u0 = _mm512_unpacklo_epi8(lo, hi);
  const __m512i u1 = _mm512_unpackhi_epi8(lo, hi);
  store512_opt<kNt>(dst + idx * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
  store512_opt<kNt>(dst + idx * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
u16_exp8_emit_block_avx512(std::size_t idx, __m512i exp8, const std::uint8_t*& m7_p,
                           std::size_t m7_rem, const std::uint8_t* __restrict sgn_in,
                           std::uint8_t* __restrict dst, __m512i m80, __m512i m7f, __m512i m01,
                           __m512i p_idx0, __m512i p_idx1) noexcept {
  (void)m01;
  const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, m7_rem);
  m7_p += 56U;
  u16_exp8_emit_block_raw_avx512<kSignMode, kNt>(idx, exp8, m7_raw, sgn_in, dst, m80, m7f, p_idx0,
                                                 p_idx1);
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_exp8_s224_decode_tail_avx512_impl(const std::uint8_t* m7_p, const std::uint8_t* m7_end,
                                      const std::uint8_t* __restrict sgn_in,
                                      const std::uint8_t* __restrict b2_t0_in,
                                      const std::uint8_t* t1p, const std::uint8_t* t1_end,
                                      const std::uint8_t* t2p, const std::uint8_t* t2_end,
                                      const std::uint8_t* esc_in, std::size_t esc_total,
                                      std::size_t en, __m512i dlut, std::size_t i,
                                      std::size_t n_elems,
                                      std::uint8_t* __restrict dst) noexcept {
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i m01 = _mm512_set1_epi8(0x01);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  for (; i + 64U <= n_elems; i += 64U) {
    __m512i exp8{};
    if (!s224_unpack_rank_avx512(b2_t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en,
                                 dlut, exp8)) {
      return false;
    }
    u16_exp8_emit_block_avx512<kSignMode, kNt>(i, exp8, m7_p, static_cast<std::size_t>(m7_end - m7_p),
                                               sgn_in, dst, m80, m7f, m01, p_idx0, p_idx1);
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_exp8_s224_decode_avx512_impl(const std::uint8_t* __restrict m7_in,
                                 const std::uint8_t* __restrict sgn_in,
                                 const std::uint8_t* __restrict b2_t0_in,
                                 const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                                 const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                                 const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                                 const std::uint8_t dec_lut64[64], std::size_t n_elems,
                                 std::uint8_t* __restrict dst) noexcept {
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  const std::uint8_t* m7_p = m7_in;
  const std::uint8_t* const m7_end = m7_in + (n_elems / 64U) * 56U;
  std::size_t i = 0U;
  if (t1_sz >= 16U && t2_sz >= 32U && n_elems >= 128U) {
    const std::uint8_t* const t1_safe = t1_end - 16U;
    const std::uint8_t* const t2_safe = t2_end - 32U;
    for (; i + 128U <= n_elems && t1p <= t1_safe && t2p <= t2_safe; i += 64U) {
      const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, 64U);
      m7_p += 56U;
      __m512i exp8{};
      if (!s224_unpack_rank_vpermb_fast_avx512(b2_t0_in + i / 4U, t1p, t2p, esc_in, esc_total, en,
                                               dlut, exp8)) {
        return false;
      }
      u16_exp8_emit_block_raw_avx512<kSignMode, kNt>(i, exp8, m7_raw, sgn_in, dst, m80, m7f,
                                                     p_idx0, p_idx1);
    }
  }
  if (__builtin_expect(i + 64U <= n_elems, 1)) {
    return u16_exp8_s224_decode_tail_avx512_impl<kSignMode, kNt>(
        m7_p, m7_end, sgn_in, b2_t0_in, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dlut, i,
        n_elems, dst);
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
fp32_exp8_pal1_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_floats,
                                  const std::uint8_t top[2], std::uint8_t* __restrict lo16,
                                  std::uint8_t* __restrict m7_out, std::uint8_t* __restrict sgn_out,
                                  std::uint32_t& sign_mode, std::uint8_t* __restrict m0_out,
                                  std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                                  ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi16 = _mm512_set_epi16(
      63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33,
      31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
  const __m512i idx_even = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  std::uint8_t* m7_p = m7_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : zero;
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
    const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
    const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
    const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);
    const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);
    if constexpr (kHasLoNt) {
      zmm_nt_emit_local(l0, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
      zmm_nt_emit_local(l1, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
    } else {
      _mm512_storeu_si512(lo16 + i * 2U, l0);
      _mm512_storeu_si512(lo16 + i * 2U + 64U, l1);
    }
    const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);
    const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);
    const std::uint64_t sm =
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))
         << 32U);
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);
    if (__builtin_expect(i + 128U <= n_floats, 1)) {
      pack7b_64_avx512<true>(_mm512_and_si512(b2, m7f), m7_p);
    } else {
      pack7b_64_avx512<false>(_mm512_and_si512(b2, m7f), m7_p);
    }
    m7_p += 56U;
    const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,
                                                  _mm512_srli_epi16(h1, 7));
    const std::uint64_t m1 = static_cast<std::uint64_t>(_mm512_cmpeq_epi8_mask(exp8, ve1));
    const std::uint64_t m_ok =
        static_cast<std::uint64_t>(_mm512_cmpeq_epi8_mask(exp8, ve0)) | m1;
    std::memcpy(m0_out + (i >> 3U), &m1, 8U);
    if (__builtin_expect(m_ok != ~UINT64_C(0), 0)) {
      alignas(64) std::uint8_t exp_arr[64];
      _mm512_store_si512(exp_arr, exp8);
      std::uint64_t me = ~m_ok;
      while (me != 0U) {
        if (en >= kMaxPal1Esc) return false;
        const unsigned k = static_cast<unsigned>(__builtin_ctzll(me));
        me &= me - 1U;
        const auto eidx = static_cast<std::uint16_t>(i + k);
        std::memcpy(esc_out + en * 3U, &eidx, 2U);
        esc_out[en * 3U + 2U] = exp_arr[k];
        ++en;
      }
    }
  }
  if constexpr (kHasLoNt) {
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  esc_n = en;
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
fp32_exp8_pal1_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_floats,
                             const std::uint8_t top[2], std::uint8_t* __restrict lo16,
                             std::uint8_t* __restrict m7_out, std::uint8_t* __restrict sgn_out,
                             std::uint32_t& sign_mode, std::uint8_t* __restrict m0_out,
                             std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                             ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      return fp32_exp8_pal1_encode_avx512_impl<true, true>(src, n_floats, top, lo16, m7_out,
                                                           sgn_out, sign_mode, m0_out, esc_out,
                                                           esc_n, lo_nt);
    }
    return fp32_exp8_pal1_encode_avx512_impl<true, false>(src, n_floats, top, lo16, m7_out, sgn_out,
                                                          sign_mode, m0_out, esc_out, esc_n, lo_nt);
  }
  return fp32_exp8_pal1_encode_avx512_impl<false, false>(src, n_floats, top, lo16, m7_out, sgn_out,
                                                         sign_mode, m0_out, esc_out, esc_n,
                                                         nullptr);
}

template <std::uint32_t kSignMode, bool kNt = false, bool kHasEsc = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void
fp32_exp8_pal1_decode_avx512_impl(const std::uint8_t* __restrict lo16,
                                  const std::uint8_t* __restrict m7_in,
                                  const std::uint8_t* __restrict sgn_in,
                                  const std::uint8_t* __restrict m0_in,
                                  const std::uint8_t top[2], std::size_t n_floats,
                                  std::uint8_t* __restrict dst,
                                  const std::uint8_t* __restrict esc_in = nullptr,
                                  std::size_t esc_total = 0U) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const std::uint8_t* m7_p = m7_in;
  const std::uint8_t* const m7_end = m7_in + (n_floats / 64U) * 56U;
  std::size_t esc_pos = 0U;
  std::size_t next_esc = n_floats;
  if constexpr (kHasEsc) {
    if (esc_total > 0U) {
      std::uint16_t ni = 0U;
      std::memcpy(&ni, esc_in, 2U);
      next_esc = static_cast<std::size_t>(ni);
    }
  }
  for (std::size_t i = 0U; i + 64U <= n_floats; i += 64U) {
    std::uint64_t m1 = 0U;
    std::memcpy(&m1, m0_in + (i >> 3U), 8U);
    __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(m1), ve1);
    if constexpr (kHasEsc) {
      if (__builtin_expect(next_esc < i + 64U, 0)) {
        do {
          exp8 = _mm512_mask_set1_epi8(
              exp8, static_cast<__mmask64>(UINT64_C(1) << (next_esc - i)),
              static_cast<char>(esc_in[esc_pos * 3U + 2U]));
          ++esc_pos;
          if (esc_pos < esc_total) {
            std::uint16_t ni = 0U;
            std::memcpy(&ni, esc_in + esc_pos * 3U, 2U);
            next_esc = static_cast<std::size_t>(ni);
          } else {
            next_esc = n_floats;
          }
        } while (next_esc < i + 64U);
      }
    }
    const std::size_t m7_rem =
        __builtin_expect(i + 128U <= n_floats, 1) ? 64U : static_cast<std::size_t>(m7_end - m7_p);
    const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, m7_rem);
    m7_p += 56U;
    const __m512i b2_dec =
        _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
    const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
    __m512i b3{};
    if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
    } else if constexpr (kSignMode == kSignModeMixed) {
      const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
    } else {
      b3 = _mm512_and_si512(e_shr, m7f);
    }
    const __m512i h_lo = _mm512_unpacklo_epi8(b2_dec, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(b2_dec, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
}

template <bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
u16_exp8_pal1_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                                 const std::uint8_t top[2], std::uint8_t* __restrict m7_out,
                                 std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                                 std::uint8_t* __restrict m0_out, std::uint8_t* __restrict esc_out,
                                 std::size_t& esc_n, ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  std::uint8_t* m7_p = m7_out;
  alignas(64) std::uint8_t m7_stg[512];
  std::size_t m7_fill = 0U;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_written = kHasLoNt ? lo_nt->written : 0U;
  __m512i lo_prev = kHasLoNt ? lo_nt->prev : zero;
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  auto enc_pal1_blk =
      [&](std::size_t idx, bool emit_reg, __m512i& out_pk)
          __attribute__((always_inline,
                         target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) noexcept -> bool {
        const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);
        const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);
        const __m512i lo = _mm512_permutex2var_epi8(v0, idx_lo, v1);
        const std::uint64_t sm =
            static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
            (static_cast<std::uint64_t>(
                 static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
             << 32U);
        any_neg |= sm;
        all_neg &= sm;
        std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
        if (emit_reg) {
          out_pk = pack7b_reg_avx512(_mm512_and_si512(lo, m7f));
        } else if constexpr (kHasLoNt) {
          pack7b_64_avx512<true>(_mm512_and_si512(lo, m7f), m7_stg + m7_fill);
          m7_fill += 56U;
        } else {
          if (__builtin_expect(idx + 128U <= n_elems, 1)) {
            pack7b_64_avx512<true>(_mm512_and_si512(lo, m7f), m7_p);
          } else {
            pack7b_64_avx512<false>(_mm512_and_si512(lo, m7f), m7_p);
          }
          m7_p += 56U;
        }
        const __m512i exp8 = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_lo,
                                                      _mm512_srli_epi16(v1, 7));
        const std::uint64_t m1 = static_cast<std::uint64_t>(_mm512_cmpeq_epi8_mask(exp8, ve1));
        const std::uint64_t m_ok =
            static_cast<std::uint64_t>(_mm512_cmpeq_epi8_mask(exp8, ve0)) | m1;
        std::memcpy(m0_out + (idx >> 3U), &m1, 8U);
        if (__builtin_expect(m_ok != ~UINT64_C(0), 0)) {
          alignas(64) std::uint8_t exp_arr[64];
          _mm512_store_si512(exp_arr, exp8);
          std::uint64_t me = ~m_ok;
          while (me != 0U) {
            if (en >= kMaxPal1Esc) return false;
            const unsigned lane = static_cast<unsigned>(__builtin_ctzll(me));
            me &= me - 1U;
            const auto eidx = static_cast<std::uint16_t>(idx + lane);
            std::memcpy(esc_out + en * 3U, &eidx, 2U);
            esc_out[en * 3U + 2U] = exp_arr[lane];
            ++en;
          }
        }
        return true;
      };
  std::size_t i = 0U;
  if constexpr (kHasLoNt) {
    // Single-pass 512-element batch: pack 8x56 B -> 7x64 B purely in ZMM registers via
    // valignq + vpermt2q (zero m7_stg STLF stalls, zero exp8 stack roundtrip).
    // Peel k=1 to avoid alignr+vpermt2q on the first merge (vpblendmq of prev[0..6] and cur[0]).
    const __m512i align_init = _mm512_set_epi64(9, 8, 7, 6, 5, 4, 3, 2);
    const __m512i c1_q = _mm512_set1_epi64(1);
    for (; i + 512U <= n_elems; i += 512U) {
      __m512i prev_p{};
      if (__builtin_expect(!enc_pal1_blk(i, true, prev_p), 0)) return false;
      __m512i cur_p{};
      if (__builtin_expect(!enc_pal1_blk(i + 64U, true, cur_p), 0)) return false;
      const __m512i out64_1 =
          _mm512_mask_blend_epi64(0x80U, prev_p, _mm512_alignr_epi64(cur_p, cur_p, 1));
      zmm_nt_emit_local(out64_1, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,
                        lo_first, lo_head);
      prev_p = cur_p;
      __m512i align_idx = align_init;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (std::size_t k = 2U; k < 8U; ++k) {
        if (__builtin_expect(!enc_pal1_blk(i + k * 64U, true, cur_p), 0)) return false;
        const __m512i ps = _mm512_alignr_epi64(prev_p, prev_p, 7);
        const __m512i out64 = _mm512_permutex2var_epi64(ps, align_idx, cur_p);
        zmm_nt_emit_local(out64, lo_dst, lo_written, kLeadZero ? 0U : 1U, lo_prev, lo_shift,
                          lo_first, lo_head);
        prev_p = cur_p;
        align_idx = _mm512_add_epi64(align_idx, c1_q);
      }
    }
  }
  for (; i + 64U <= n_elems; i += 64U) {
    __m512i unused_pk{};
    if (__builtin_expect(!enc_pal1_blk(i, false, unused_pk), 0)) return false;
  }
  if constexpr (kHasLoNt) {
    if (m7_fill > 0U) {
      std::size_t fl = 0U;
      for (; fl + 64U <= m7_fill; fl += 64U) {
        zmm_nt_emit_local(_mm512_load_si512(m7_stg + fl), lo_dst, lo_written,
                          kLeadZero ? 0U : 1U, lo_prev, lo_shift, lo_first, lo_head);
      }
      if (fl < m7_fill) {
        std::memcpy(m7_out, m7_stg + fl, m7_fill - fl);
      }
    }
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  esc_n = en;
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline bool
u16_exp8_pal1_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                            const std::uint8_t top[2], std::uint8_t* __restrict m7_out,
                            std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                            std::uint8_t* __restrict m0_out, std::uint8_t* __restrict esc_out,
                            std::size_t& esc_n, ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      return u16_exp8_pal1_encode_avx512_impl<true, true>(src, n_elems, top, m7_out, sgn_out,
                                                          sign_mode, m0_out, esc_out, esc_n, lo_nt);
    }
    return u16_exp8_pal1_encode_avx512_impl<true, false>(src, n_elems, top, m7_out, sgn_out,
                                                         sign_mode, m0_out, esc_out, esc_n, lo_nt);
  }
  return u16_exp8_pal1_encode_avx512_impl<false, false>(src, n_elems, top, m7_out, sgn_out,
                                                        sign_mode, m0_out, esc_out, esc_n, nullptr);
}

template <std::uint32_t kSignMode, bool kNt = false, bool kHasEsc = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void
u16_exp8_pal1_decode_avx512_impl(const std::uint8_t* __restrict m7_in,
                                 const std::uint8_t* __restrict sgn_in,
                                 const std::uint8_t* __restrict m0_in,
                                 const std::uint8_t top[2], std::size_t n_elems,
                                 std::uint8_t* __restrict dst,
                                 const std::uint8_t* __restrict esc_in = nullptr,
                                 std::size_t esc_total = 0U) noexcept {
  const __m512i ve0 = _mm512_set1_epi8(static_cast<char>(top[0]));
  const __m512i ve1 = _mm512_set1_epi8(static_cast<char>(top[1]));
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const std::uint8_t* m7_p = m7_in;
  const std::uint8_t* const m7_end = m7_in + (n_elems / 64U) * 56U;
  std::size_t esc_pos = 0U;
  std::size_t next_esc = n_elems;
  if constexpr (kHasEsc) {
    if (esc_total > 0U) {
      std::uint16_t ni = 0U;
      std::memcpy(&ni, esc_in, 2U);
      next_esc = static_cast<std::size_t>(ni);
    }
  }
  for (std::size_t i = 0U; i + 64U <= n_elems; i += 64U) {
    std::uint64_t m1 = 0U;
    std::memcpy(&m1, m0_in + (i >> 3U), 8U);
    __m512i exp8 = _mm512_mask_mov_epi8(ve0, static_cast<__mmask64>(m1), ve1);
    if constexpr (kHasEsc) {
      if (__builtin_expect(next_esc < i + 64U, 0)) {
        do {
          exp8 = _mm512_mask_set1_epi8(
              exp8, static_cast<__mmask64>(UINT64_C(1) << (next_esc - i)),
              static_cast<char>(esc_in[esc_pos * 3U + 2U]));
          ++esc_pos;
          if (esc_pos < esc_total) {
            std::uint16_t ni = 0U;
            std::memcpy(&ni, esc_in + esc_pos * 3U, 2U);
            next_esc = static_cast<std::size_t>(ni);
          } else {
            next_esc = n_elems;
          }
        } while (next_esc < i + 64U);
      }
    }
    const std::size_t m7_rem =
        __builtin_expect(i + 128U <= n_elems, 1) ? 64U : static_cast<std::size_t>(m7_end - m7_p);
    const __m512i m7_raw = unpack7b_64_raw_avx512(m7_p, m7_rem);
    m7_p += 56U;
    const __m512i lo =
        _mm512_ternarylogic_epi32(m7_raw, _mm512_slli_epi16(exp8, 7), m80, 0xD8);
    const __m512i e_shr = _mm512_srli_epi16(exp8, 1);
    __m512i hi{};
    if constexpr (kSignMode == kSignModeAllNeg) {
      hi = _mm512_ternarylogic_epi32(e_shr, m7f, m80, 0xEA);
    } else if constexpr (kSignMode == kSignModeMixed) {
      const __m512i e_hi = _mm512_and_si512(e_shr, m7f);
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      hi = _mm512_mask_add_epi8(e_hi, sm, e_hi, m80);
    } else {
      hi = _mm512_and_si512(e_shr, m7f);
    }
    const __m512i u0 = _mm512_unpacklo_epi8(lo, hi);
    const __m512i u1 = _mm512_unpackhi_epi8(lo, hi);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
}

template <bool kHasLoNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) inline void
s144_emit_lo_avx512(std::size_t idx, __m512i lv, std::uint8_t* __restrict lo_out,
                    ZmmNtStreamer* lo_nt, std::uint8_t* lo_dst, std::size_t& lo_written,
                    std::size_t lo_lead, __m512i& lo_prev, __m512i lo_shift,
                    bool& lo_first) noexcept {
  if constexpr (kHasLoNt) {
    if (__builtin_expect(lo_first, 0)) {
      lo_first = false;
      lo_prev = lv;
      if (lo_lead > 0U) {
        _mm512_store_si512(lo_nt->head_buf, lv);
      }
    } else {
      const __m512i aligned =
          (lo_lead == 0U) ? lo_prev : _mm512_permutex2var_epi8(lo_prev, lo_shift, lv);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(lo_dst + lo_written), aligned);
      lo_written += 64U;
      lo_prev = lv;
    }
  } else {
    (void)lo_nt;
    (void)lo_dst;
    (void)lo_written;
    (void)lo_lead;
    (void)lo_prev;
    (void)lo_shift;
    (void)lo_first;
    _mm512_storeu_si512(lo_out + idx, lv);
  }
}

template <bool kHasLoNt>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_s144_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                            const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo_out,
                            std::uint8_t* __restrict m0_out, std::uint8_t* __restrict sgn_out,
                            std::uint32_t& sign_mode, std::uint8_t* __restrict t1_out,
                            std::size_t& t1_sz, std::uint8_t* __restrict t2_out,
                            std::size_t& t2_sz, std::uint8_t* __restrict esc_out,
                            std::size_t& esc_n, ZmmNtStreamer* lo_nt) noexcept {
  const __m512i idx_lo = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi = _mm512_add_epi8(idx_lo, _mm512_set1_epi8(1));
  const __m512i lut_lo = _mm512_loadu_si512(enc_lut128);
  const __m512i lut_hi = _mm512_loadu_si512(enc_lut128 + 64U);
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i c1 = _mm512_set1_epi8(1);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c16 = _mm512_set1_epi8(16);
  const __m512i c31 = _mm512_set1_epi8(31);
  const __m512i zero = _mm512_setzero_si512();
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* escp = esc_out;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  std::uint8_t* lo_dst = nullptr;
  std::size_t lo_written = 0U;
  std::size_t lo_lead = 0U;
  __m512i lo_prev = zero;
  __m512i lo_shift = zero;
  bool lo_first = true;
  if constexpr (kHasLoNt) {
    lo_dst = lo_nt->stream_dst;
    lo_written = lo_nt->written;
    lo_lead = lo_nt->lead;
    lo_shift = lo_nt->shift_idx;
  }
  std::size_t i = 0U;
  for (; i + 128U <= n_elems; i += 128U) {
    const __m512i v0a = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1a = _mm512_loadu_si512(src + i * 2U + 64U);
    const __m512i v0b = _mm512_loadu_si512(src + i * 2U + 128U);
    const __m512i v1b = _mm512_loadu_si512(src + i * 2U + 192U);
    s144_emit_lo_avx512<kHasLoNt>(i, _mm512_permutex2var_epi8(v0a, idx_lo, v1a), lo_out, lo_nt,
                                  lo_dst, lo_written, lo_lead, lo_prev, lo_shift, lo_first);
    s144_emit_lo_avx512<kHasLoNt>(i + 64U, _mm512_permutex2var_epi8(v0b, idx_lo, v1b), lo_out,
                                  lo_nt, lo_dst, lo_written, lo_lead, lo_prev, lo_shift, lo_first);
    const __m512i ha = _mm512_permutex2var_epi8(v0a, idx_hi, v1a);
    const __m512i hb = _mm512_permutex2var_epi8(v0b, idx_hi, v1b);
    const std::uint64_t sma = static_cast<std::uint64_t>(_mm512_movepi8_mask(ha));
    const std::uint64_t smb = static_cast<std::uint64_t>(_mm512_movepi8_mask(hb));
    any_neg |= sma | smb;
    all_neg &= sma & smb;
    std::memcpy(sgn_out + (i >> 3U), &sma, 8U);
    std::memcpy(sgn_out + (i >> 3U) + 8U, &smb, 8U);
    const __m512i aea = _mm512_and_si512(ha, m7f);
    const __m512i aeb = _mm512_and_si512(hb, m7f);
    const __m512i ra = _mm512_permutex2var_epi8(lut_lo, aea, lut_hi);
    const __m512i rb = _mm512_permutex2var_epi8(lut_lo, aeb, lut_hi);
    const std::uint64_t m0a = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(ra, zero));
    const std::uint64_t m0b = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(rb, zero));
    const __mmask64 mt2a = _mm512_cmpge_epu8_mask(ra, c16);
    const __mmask64 mt2b = _mm512_cmpge_epu8_mask(rb, c16);
    const __mmask64 mea = _mm512_cmpeq_epi8_mask(ra, c31);
    const __mmask64 meb = _mm512_cmpeq_epi8_mask(rb, c31);
    std::memcpy(m0_out + (i >> 3U), &m0a, 8U);
    std::memcpy(m0_out + (i >> 3U) + 8U, &m0b, 8U);
    const unsigned nt1a = (static_cast<unsigned>(__builtin_popcountll(m0a)) + 1U) >> 1U;
    const unsigned nt1b = (static_cast<unsigned>(__builtin_popcountll(m0b)) + 1U) >> 1U;
    const __m512i r1a =
        _mm512_maskz_compress_epi8(m0a, _mm512_min_epu8(_mm512_subs_epu8(ra, c1), c15));
    const __m512i r1b =
        _mm512_maskz_compress_epi8(m0b, _mm512_min_epu8(_mm512_subs_epu8(rb, c1), c15));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t1p),
                        _mm512_cvtepi16_epi8(_mm512_or_si512(r1a, _mm512_srli_epi16(r1a, 4))));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t1p + nt1a),
                        _mm512_cvtepi16_epi8(_mm512_or_si512(r1b, _mm512_srli_epi16(r1b, 4))));
    t1p += nt1a + nt1b;
    const unsigned nt2a = (static_cast<unsigned>(__builtin_popcountll(mt2a)) + 1U) >> 1U;
    const unsigned nt2b = (static_cast<unsigned>(__builtin_popcountll(mt2b)) + 1U) >> 1U;
    const __m512i r2a =
        _mm512_maskz_compress_epi8(mt2a, _mm512_min_epu8(_mm512_subs_epu8(ra, c16), c15));
    const __m512i r2b =
        _mm512_maskz_compress_epi8(mt2b, _mm512_min_epu8(_mm512_subs_epu8(rb, c16), c15));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p),
                        _mm512_cvtepi16_epi8(_mm512_or_si512(r2a, _mm512_srli_epi16(r2a, 4))));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p + nt2a),
                        _mm512_cvtepi16_epi8(_mm512_or_si512(r2b, _mm512_srli_epi16(r2b, 4))));
    t2p += nt2a + nt2b;
    const unsigned cea = static_cast<unsigned>(__builtin_popcountll(mea));
    const unsigned ceb = static_cast<unsigned>(__builtin_popcountll(meb));
    const __m512i eva = _mm512_maskz_compress_epi8(mea, aea);
    const __m512i evb = _mm512_maskz_compress_epi8(meb, aeb);
    const std::uint64_t wa =
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(eva)));
    const std::uint64_t wb =
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(evb)));
    std::memcpy(escp, &wa, 8U);
    if (__builtin_expect(cea > 8U, 0)) _mm512_storeu_si512(escp, eva);
    std::memcpy(escp + cea, &wb, 8U);
    if (__builtin_expect(ceb > 8U, 0)) _mm512_storeu_si512(escp + cea, evb);
    escp += cea + ceb;
  }
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
    const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
    s144_emit_lo_avx512<kHasLoNt>(i, _mm512_permutex2var_epi8(v0, idx_lo, v1), lo_out, lo_nt,
                                  lo_dst, lo_written, lo_lead, lo_prev, lo_shift, lo_first);
    const __m512i h = _mm512_permutex2var_epi8(v0, idx_hi, v1);
    const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    const __m512i ae = _mm512_and_si512(h, m7f);
    const __m512i rank = _mm512_permutex2var_epi8(lut_lo, ae, lut_hi);
    const std::uint64_t m0 = static_cast<std::uint64_t>(_mm512_cmpneq_epi8_mask(rank, zero));
    const __mmask64 mt2 = _mm512_cmpge_epu8_mask(rank, c16);
    const __mmask64 me = _mm512_cmpeq_epi8_mask(rank, c31);
    std::memcpy(m0_out + (i >> 3U), &m0, 8U);
    const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
    const __m512i r1 =
        _mm512_maskz_compress_epi8(m0, _mm512_min_epu8(_mm512_subs_epu8(rank, c1), c15));
    const __m512i pk1 = _mm512_or_si512(r1, _mm512_srli_epi16(r1, 4));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t1p), _mm512_cvtepi16_epi8(pk1));
    t1p += (ct1 + 1U) >> 1U;
    const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
    const __m512i r2 =
        _mm512_maskz_compress_epi8(mt2, _mm512_min_epu8(_mm512_subs_epu8(rank, c16), c15));
    const __m512i pk2 = _mm512_or_si512(r2, _mm512_srli_epi16(r2, 4));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(t2p), _mm512_cvtepi16_epi8(pk2));
    t2p += (ct2 + 1U) >> 1U;
    const unsigned ce = static_cast<unsigned>(__builtin_popcountll(me));
    const __m512i ev = _mm512_maskz_compress_epi8(me, ae);
    const std::uint64_t w =
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(ev)));
    std::memcpy(escp, &w, 8U);
    if (__builtin_expect(ce > 8U, 0)) _mm512_storeu_si512(escp, ev);
    escp += ce;
  }
  if constexpr (kHasLoNt) {
    lo_nt->prev = lo_prev;
    lo_nt->written = lo_written;
    lo_nt->first = lo_first;
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
  esc_n = static_cast<std::size_t>(escp - esc_out);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
u16_s144_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems,
                       const std::uint8_t enc_lut128[128], std::uint8_t* __restrict lo_out,
                       std::uint8_t* __restrict m0_out, std::uint8_t* __restrict sgn_out,
                       std::uint32_t& sign_mode, std::uint8_t* __restrict t1_out,
                       std::size_t& t1_sz, std::uint8_t* __restrict t2_out, std::size_t& t2_sz,
                       std::uint8_t* __restrict esc_out, std::size_t& esc_n,
                       ZmmNtStreamer* lo_nt = nullptr) noexcept {
  if (lo_nt != nullptr) {
    u16_s144_encode_avx512_impl<true>(src, n_elems, enc_lut128, lo_out, m0_out, sgn_out, sign_mode,
                                      t1_out, t1_sz, t2_out, t2_sz, esc_out, esc_n, lo_nt);
  } else {
    u16_s144_encode_avx512_impl<false>(src, n_elems, enc_lut128, lo_out, m0_out, sgn_out, sign_mode,
                                       t1_out, t1_sz, t2_out, t2_sz, esc_out, esc_n, nullptr);
  }
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((noinline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_s144_decode_tail_avx512_impl(const std::uint8_t* __restrict lo_in,
                                 const std::uint8_t* __restrict m0_in,
                                 const std::uint8_t* __restrict sgn_in,
                                 const std::uint8_t* t1p, const std::uint8_t* t1_end,
                                 const std::uint8_t* t2p, const std::uint8_t* t2_end,
                                 const std::uint8_t* esc_in, std::size_t esc_total,
                                 std::size_t en, __m512i dlut, std::size_t i,
                                 std::size_t n_elems, std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  for (; i + 64U <= n_elems; i += 64U) {
    std::uint64_t m0 = 0U;
    std::memcpy(&m0, m0_in + (i >> 3U), 8U);
    __m512i ae{};
    if (!s144_unpack_rank_avx512(m0, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dlut, ae)) {
      return false;
    }
    __m512i h = ae;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      h = _mm512_mask_add_epi8(ae, static_cast<__mmask64>(sm), ae, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(ae, m80);
    }
    const __m512i l = _mm512_loadu_si512(lo_in + i);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

template <std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline void
u16_s144_decode_block_fast_avx512(std::size_t i, const std::uint8_t* __restrict lo_in,
                                  const std::uint8_t* __restrict m0_in,
                                  const std::uint8_t* __restrict sgn_in, const std::uint8_t*& t1p,
                                  const std::uint8_t*& t2p, const std::uint8_t*& escp,
                                  __m512i ae0, __m512i dlut1, __m512i dlut2, __m512i c15,
                                  __m512i m0f0f, __m512i m80, __m512i p_idx0, __m512i p_idx1,
                                  std::uint8_t* __restrict dst) noexcept {
  std::uint64_t m0 = 0U;
  std::memcpy(&m0, m0_in + (i >> 3U), 8U);
  const unsigned ct1 = static_cast<unsigned>(__builtin_popcountll(m0));
  const __m256i tr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t1p));
  t1p += (ct1 + 1U) >> 1U;
  const __m512i t116 = _mm512_cvtepu8_epi16(tr1);
  const __m512i b1 = _mm512_and_si512(_mm512_or_si512(t116, _mm512_slli_epi16(t116, 4)), m0f0f);
  const __mmask64 mt2 = _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), ct1), b1, c15);
  const unsigned ct2 = static_cast<unsigned>(__builtin_popcountll(mt2));
  const __m256i tr2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t2p));
  t2p += (ct2 + 1U) >> 1U;
  const __m512i ae_t1 = _mm512_mask_expand_epi8(ae0, m0, _mm512_shuffle_epi8(dlut1, b1));
  const __m512i t216 = _mm512_cvtepu8_epi16(tr2);
  const __m512i b2 = _mm512_and_si512(_mm512_or_si512(t216, _mm512_slli_epi16(t216, 4)), m0f0f);
  const __mmask64 me2 = _mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~UINT64_C(0), ct2), b2, c15);
  const __m512i ae2 = _mm512_mask_expandloadu_epi8(_mm512_shuffle_epi8(dlut2, b2), me2, escp);
  escp += static_cast<std::size_t>(__builtin_popcountll(me2));
  const __m512i ae =
      _mm512_mask_expand_epi8(ae_t1, static_cast<__mmask64>(_pdep_u64(mt2, m0)), ae2);
  __m512i h = ae;
  if constexpr (kSignMode == kSignModeMixed) {
    std::uint64_t sm = 0U;
    std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    h = _mm512_mask_add_epi8(ae, static_cast<__mmask64>(sm), ae, m80);
  } else if constexpr (kSignMode == kSignModeAllNeg) {
    h = _mm512_or_si512(ae, m80);
  }
  const __m512i l = _mm512_loadu_si512(lo_in + i);
  const __m512i u0 = _mm512_unpacklo_epi8(l, h);
  const __m512i u1 = _mm512_unpackhi_epi8(l, h);
  store512_opt<kNt>(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
  store512_opt<kNt>(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
}

template <std::uint32_t kSignMode, bool kNt = false>
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
u16_s144_decode_avx512_impl(const std::uint8_t* __restrict lo_in,
                            const std::uint8_t* __restrict m0_in,
                            const std::uint8_t* __restrict sgn_in,
                            const std::uint8_t* __restrict t1_in, std::size_t t1_sz,
                            const std::uint8_t* __restrict t2_in, std::size_t t2_sz,
                            const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                            const std::uint8_t dec_lut64[64], std::size_t n_elems,
                            std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i dlut = _mm512_loadu_si512(dec_lut64);
  const __m512i ae0 = _mm512_set1_epi8(static_cast<char>(dec_lut64[0]));
  const __m512i dlut1 =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_lut64 + 1)));
  const __m512i dlut2 =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_lut64 + 16)));
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* escp = esc_in;
  std::size_t en = 0U;
  std::size_t i = 0U;
  if (t1_sz >= 32U && t2_sz >= 32U) {
    const std::uint8_t* const t1_safe = t1_end - 32U;
    const std::uint8_t* const t2_safe = t2_end - 32U;
    if (esc_total >= 64U) {
      const std::uint8_t* const esc_safe = esc_in + esc_total - 64U;
      for (; i + 64U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && escp <= esc_safe; i += 64U) {
        u16_s144_decode_block_fast_avx512<kSignMode, kNt>(i, lo_in, m0_in, sgn_in, t1p, t2p, escp,
                                                          ae0, dlut1, dlut2, c15, m0f0f, m80,
                                                          p_idx0, p_idx1, dst);
      }
      en = static_cast<std::size_t>(escp - esc_in);
    }
    const std::size_t rem_esc = esc_total - en;
    if (rem_esc < 64U && i + 64U <= n_elems && t1p <= t1_safe && t2p <= t2_safe) {
      alignas(64) std::uint8_t esc_pad[128]{};
      if (rem_esc > 0U) {
        std::memcpy(esc_pad, esc_in + en, rem_esc);
      }
      const std::uint8_t* ep = esc_pad;
      const std::uint8_t* const ep_lim = esc_pad + rem_esc;
      for (; i + 64U <= n_elems && t1p <= t1_safe && t2p <= t2_safe && ep <= ep_lim; i += 64U) {
        u16_s144_decode_block_fast_avx512<kSignMode, kNt>(i, lo_in, m0_in, sgn_in, t1p, t2p, ep,
                                                          ae0, dlut1, dlut2, c15, m0f0f, m80,
                                                          p_idx0, p_idx1, dst);
      }
      const std::size_t used = static_cast<std::size_t>(ep - esc_pad);
      if (used > rem_esc) return false;
      en += used;
    }
  }
  if (__builtin_expect(i + 64U <= n_elems, 1)) {
    return u16_s144_decode_tail_avx512_impl<kSignMode, kNt>(
        lo_in, m0_in, sgn_in, t1p, t1_end, t2p, t2_end, esc_in, esc_total, en, dlut, i, n_elems,
        dst);
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}
#endif

inline void fp32_exp8_s224_encode(const std::uint8_t* src, std::size_t n_floats,
                                  const std::uint8_t enc_lut256[256], std::uint8_t* lo16,
                                  std::uint8_t* m7_out, std::uint8_t* sgn_out,
                                  std::uint32_t& sign_mode, std::uint8_t* b2_t0_out,
                                  std::uint8_t* t1_out, std::size_t& t1_sz, std::uint8_t* t2_out,
                                  std::size_t& t2_sz, std::uint8_t* esc_out,
                                  std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    fp32_exp8_s224_encode_avx512(src, n_floats, enc_lut256, lo16, m7_out, sgn_out, sign_mode,
                                 b2_t0_out, t1_out, t1_sz, t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t m7[64], exp8[64];
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 4U;
      lo16[(i + k) * 2U] = p[0];
      lo16[(i + k) * 2U + 1U] = p[1];
      m7[k] = static_cast<std::uint8_t>(p[2] & 0x7FU);
      if ((p[3] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      exp8[k] = static_cast<std::uint8_t>(((p[3] & 0x7FU) << 1U) | (p[2] >> 7U));
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    pack7b_64_scalar(m7, m7_p);
    m7_p += 56U;
    exp8_s224_pack_block_scalar(exp8, enc_lut256, b2_t0_out + i / 4U, t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

[[nodiscard]] inline bool fp32_exp8_s224_decode(
    const std::uint8_t* lo16, const std::uint8_t* m7_in, const std::uint8_t* sgn_in,
    std::uint32_t sign_mode, const std::uint8_t* b2_t0_in, const std::uint8_t* t1_in,
    std::size_t t1_sz, const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_floats,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    const bool has_esc = (esc_total != 0U);
    if (sign_mode == kSignModeMixed) {
      if (has_esc) {
        return use_nt ? fp32_exp8_s224_decode_avx512_impl<kSignModeMixed, true, true>(
                            lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                            esc_total, dec_lut64, n_floats, dst)
                      : fp32_exp8_s224_decode_avx512_impl<kSignModeMixed, false, true>(
                            lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                            esc_total, dec_lut64, n_floats, dst);
      }
      return use_nt ? fp32_exp8_s224_decode_avx512_impl<kSignModeMixed, true, false>(
                          lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                          esc_total, dec_lut64, n_floats, dst)
                    : fp32_exp8_s224_decode_avx512_impl<kSignModeMixed, false, false>(
                          lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                          esc_total, dec_lut64, n_floats, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      if (has_esc) {
        return use_nt ? fp32_exp8_s224_decode_avx512_impl<kSignModeAllPos, true, true>(
                            lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                            esc_total, dec_lut64, n_floats, dst)
                      : fp32_exp8_s224_decode_avx512_impl<kSignModeAllPos, false, true>(
                            lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                            esc_total, dec_lut64, n_floats, dst);
      }
      return use_nt ? fp32_exp8_s224_decode_avx512_impl<kSignModeAllPos, true, false>(
                          lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                          esc_total, dec_lut64, n_floats, dst)
                    : fp32_exp8_s224_decode_avx512_impl<kSignModeAllPos, false, false>(
                          lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                          esc_total, dec_lut64, n_floats, dst);
    }
    if (has_esc) {
      return use_nt ? fp32_exp8_s224_decode_avx512_impl<kSignModeAllNeg, true, true>(
                          lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                          esc_total, dec_lut64, n_floats, dst)
                    : fp32_exp8_s224_decode_avx512_impl<kSignModeAllNeg, false, true>(
                          lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                          esc_total, dec_lut64, n_floats, dst);
    }
    return use_nt ? fp32_exp8_s224_decode_avx512_impl<kSignModeAllNeg, true, false>(
                        lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                        esc_total, dec_lut64, n_floats, dst)
                  : fp32_exp8_s224_decode_avx512_impl<kSignModeAllNeg, false, false>(
                        lo16, m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                        esc_total, dec_lut64, n_floats, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* m7_p = m7_in;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t exp8[64], m7[64];
    if (!exp8_s224_unpack_block_scalar(b2_t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in,
                                       esc_total, en, dec_lut64, exp8)) {
      return false;
    }
    unpack7b_64_scalar(m7_p, m7);
    m7_p += 56U;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      std::uint8_t* p = dst + (i + k) * 4U;
      p[0] = lo16[(i + k) * 2U];
      p[1] = lo16[(i + k) * 2U + 1U];
      p[2] = static_cast<std::uint8_t>(m7[k] | ((exp8[k] & 1U) << 7U));
      p[3] = static_cast<std::uint8_t>((exp8[k] >> 1U) | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

inline void u16_exp8_s224_encode(const std::uint8_t* src, std::size_t n_elems,
                                 const std::uint8_t enc_lut256[256], std::uint8_t* m7_out,
                                 std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                                 std::uint8_t* b2_t0_out, std::uint8_t* t1_out, std::size_t& t1_sz,
                                 std::uint8_t* t2_out, std::size_t& t2_sz, std::uint8_t* esc_out,
                                 std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    u16_exp8_s224_encode_avx512(src, n_elems, enc_lut256, m7_out, sgn_out, sign_mode, b2_t0_out,
                                t1_out, t1_sz, t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  std::uint8_t* m7_p = m7_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t m7[64], exp8[64];
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 2U;
      m7[k] = static_cast<std::uint8_t>(p[0] & 0x7FU);
      if ((p[1] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      exp8[k] = static_cast<std::uint8_t>(((p[1] & 0x7FU) << 1U) | (p[0] >> 7U));
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    pack7b_64_scalar(m7, m7_p);
    m7_p += 56U;
    exp8_s224_pack_block_scalar(exp8, enc_lut256, b2_t0_out + i / 4U, t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

[[nodiscard]] inline bool u16_exp8_s224_decode(
    const std::uint8_t* m7_in, const std::uint8_t* sgn_in, std::uint32_t sign_mode,
    const std::uint8_t* b2_t0_in, const std::uint8_t* t1_in, std::size_t t1_sz,
    const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_elems,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? u16_exp8_s224_decode_avx512_impl<kSignModeMixed, true>(
                          m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst)
                    : u16_exp8_s224_decode_avx512_impl<kSignModeMixed, false>(
                          m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? u16_exp8_s224_decode_avx512_impl<kSignModeAllPos, true>(
                          m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst)
                    : u16_exp8_s224_decode_avx512_impl<kSignModeAllPos, false>(
                          m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst);
    }
    return use_nt ? u16_exp8_s224_decode_avx512_impl<kSignModeAllNeg, true>(
                        m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                        dec_lut64, n_elems, dst)
                  : u16_exp8_s224_decode_avx512_impl<kSignModeAllNeg, false>(
                        m7_in, sgn_in, b2_t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                        dec_lut64, n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  const std::uint8_t* m7_p = m7_in;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t exp8[64], m7[64];
    if (!exp8_s224_unpack_block_scalar(b2_t0_in + i / 4U, t1p, t1_end, t2p, t2_end, esc_in,
                                       esc_total, en, dec_lut64, exp8)) {
      return false;
    }
    unpack7b_64_scalar(m7_p, m7);
    m7_p += 56U;
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      std::uint8_t* p = dst + (i + k) * 2U;
      p[0] = static_cast<std::uint8_t>(m7[k] | ((exp8[k] & 1U) << 7U));
      p[1] = static_cast<std::uint8_t>((exp8[k] >> 1U) | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

inline bool fp32_exp8_pal1_encode(const std::uint8_t* src, std::size_t n_floats,
                                  const std::uint8_t top[2], std::uint8_t* lo16,
                                  std::uint8_t* m7_out, std::uint8_t* sgn_out,
                                  std::uint32_t& sign_mode, std::uint8_t* m0_out,
                                  std::uint8_t* esc_out, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    return fp32_exp8_pal1_encode_avx512(src, n_floats, top, lo16, m7_out, sgn_out, sign_mode,
                                        m0_out, esc_out, esc_n);
  }
#endif
  std::uint8_t* m7_p = m7_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_floats; i += 64U) {
    std::uint8_t m7[64];
    std::uint64_t sm = 0U, m1 = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 4U;
      lo16[(i + k) * 2U] = p[0];
      lo16[(i + k) * 2U + 1U] = p[1];
      m7[k] = static_cast<std::uint8_t>(p[2] & 0x7FU);
      if ((p[3] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      const auto e8 = static_cast<std::uint8_t>(((p[3] & 0x7FU) << 1U) | (p[2] >> 7U));
      if (e8 == top[1]) {
        m1 |= UINT64_C(1) << k;
      } else if (e8 != top[0]) {
        if (en >= kMaxPal1Esc) return false;
        const auto eidx = static_cast<std::uint16_t>(i + k);
        std::memcpy(esc_out + en * 3U, &eidx, 2U);
        esc_out[en * 3U + 2U] = e8;
        ++en;
      }
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    std::memcpy(m0_out + (i >> 3U), &m1, 8U);
    pack7b_64_scalar(m7, m7_p);
    m7_p += 56U;
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  esc_n = en;
  return true;
}

[[nodiscard]] inline bool fp32_exp8_pal1_decode(
    const std::uint8_t* lo16, const std::uint8_t* m7_in, const std::uint8_t* sgn_in,
    std::uint32_t sign_mode, const std::uint8_t* m0_in, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t top[2], std::size_t n_floats, std::uint8_t* dst,
    bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (__builtin_expect(esc_total > 0U, 0)) {
      std::uint16_t prev_idx = 0U;
      for (std::size_t e = 0U; e < esc_total; ++e) {
        std::uint16_t idx = 0U;
        std::memcpy(&idx, esc_in + e * 3U, 2U);
        if (static_cast<std::size_t>(idx) >= n_floats || (e > 0U && idx <= prev_idx)) return false;
        prev_idx = idx;
      }
      if (sign_mode == kSignModeMixed) {
        if (use_nt) fp32_exp8_pal1_decode_avx512_impl<kSignModeMixed, true, true>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst, esc_in, esc_total);
        else fp32_exp8_pal1_decode_avx512_impl<kSignModeMixed, false, true>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst, esc_in, esc_total);
      } else if (sign_mode == kSignModeAllPos) {
        if (use_nt) fp32_exp8_pal1_decode_avx512_impl<kSignModeAllPos, true, true>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst, esc_in, esc_total);
        else fp32_exp8_pal1_decode_avx512_impl<kSignModeAllPos, false, true>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst, esc_in, esc_total);
      } else {
        if (use_nt) fp32_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, true, true>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst, esc_in, esc_total);
        else fp32_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, false, true>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst, esc_in, esc_total);
      }
      return true;
    }
    if (sign_mode == kSignModeMixed) {
      if (use_nt) fp32_exp8_pal1_decode_avx512_impl<kSignModeMixed, true, false>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst);
      else fp32_exp8_pal1_decode_avx512_impl<kSignModeMixed, false, false>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst);
    } else if (sign_mode == kSignModeAllPos) {
      if (use_nt) fp32_exp8_pal1_decode_avx512_impl<kSignModeAllPos, true, false>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst);
      else fp32_exp8_pal1_decode_avx512_impl<kSignModeAllPos, false, false>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst);
    } else {
      if (use_nt) fp32_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, true, false>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst);
      else fp32_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, false, false>(lo16, m7_in, sgn_in, m0_in, top, n_floats, dst);
    }
    return true;
  }
#endif
  {
    (void)use_nt;
    const std::uint8_t* m7_p = m7_in;
    for (std::size_t i = 0U; i < n_floats; i += 64U) {
      std::uint8_t m7[64];
      unpack7b_64_scalar(m7_p, m7);
      m7_p += 56U;
      std::uint64_t m1 = 0U, sm = 0U;
      std::memcpy(&m1, m0_in + (i >> 3U), 8U);
      if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
      for (std::size_t k = 0U; k < 64U; ++k) {
        const std::uint8_t e8 = (((m1 >> k) & 1U) != 0U) ? top[1] : top[0];
        std::uint8_t* p = dst + (i + k) * 4U;
        p[0] = lo16[(i + k) * 2U];
        p[1] = lo16[(i + k) * 2U + 1U];
        p[2] = static_cast<std::uint8_t>(m7[k] | ((e8 & 1U) << 7U));
        p[3] = static_cast<std::uint8_t>((e8 >> 1U) | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
      }
    }
  }
  if (__builtin_expect(esc_total > 0U, 0)) {
    std::uint16_t prev_idx = 0U;
    for (std::size_t e = 0U; e < esc_total; ++e) {
      std::uint16_t idx = 0U;
      std::memcpy(&idx, esc_in + e * 3U, 2U);
      if (static_cast<std::size_t>(idx) >= n_floats || (e > 0U && idx <= prev_idx)) return false;
      prev_idx = idx;
      const std::uint8_t val = esc_in[e * 3U + 2U];
      std::uint8_t* p = dst + static_cast<std::size_t>(idx) * 4U;
      p[2] = static_cast<std::uint8_t>((p[2] & 0x7FU) | ((val & 1U) << 7U));
      p[3] = static_cast<std::uint8_t>((p[3] & 0x80U) | (val >> 1U));
    }
  }
  return true;
}

inline bool u16_exp8_pal1_encode(const std::uint8_t* src, std::size_t n_elems,
                                 const std::uint8_t top[2], std::uint8_t* m7_out,
                                 std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                                 std::uint8_t* m0_out, std::uint8_t* esc_out,
                                 std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    return u16_exp8_pal1_encode_avx512(src, n_elems, top, m7_out, sgn_out, sign_mode, m0_out,
                                       esc_out, esc_n);
  }
#endif
  std::uint8_t* m7_p = m7_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t m7[64];
    std::uint64_t sm = 0U, m1 = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 2U;
      m7[k] = static_cast<std::uint8_t>(p[0] & 0x7FU);
      if ((p[1] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      const auto e8 = static_cast<std::uint8_t>(((p[1] & 0x7FU) << 1U) | (p[0] >> 7U));
      if (e8 == top[1]) {
        m1 |= UINT64_C(1) << k;
      } else if (e8 != top[0]) {
        if (en >= kMaxPal1Esc) return false;
        const auto eidx = static_cast<std::uint16_t>(i + k);
        std::memcpy(esc_out + en * 3U, &eidx, 2U);
        esc_out[en * 3U + 2U] = e8;
        ++en;
      }
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    std::memcpy(m0_out + (i >> 3U), &m1, 8U);
    pack7b_64_scalar(m7, m7_p);
    m7_p += 56U;
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  esc_n = en;
  return true;
}

[[nodiscard]] inline bool u16_exp8_pal1_decode(
    const std::uint8_t* m7_in, const std::uint8_t* sgn_in, std::uint32_t sign_mode,
    const std::uint8_t* m0_in, const std::uint8_t* esc_in, std::size_t esc_total,
    const std::uint8_t top[2], std::size_t n_elems, std::uint8_t* dst,
    bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (__builtin_expect(esc_total > 0U, 0)) {
      std::uint16_t prev_idx = 0U;
      for (std::size_t e = 0U; e < esc_total; ++e) {
        std::uint16_t idx = 0U;
        std::memcpy(&idx, esc_in + e * 3U, 2U);
        if (static_cast<std::size_t>(idx) >= n_elems || (e > 0U && idx <= prev_idx)) return false;
        prev_idx = idx;
      }
      if (sign_mode == kSignModeMixed) {
        if (use_nt) u16_exp8_pal1_decode_avx512_impl<kSignModeMixed, true, true>(m7_in, sgn_in, m0_in, top, n_elems, dst, esc_in, esc_total);
        else u16_exp8_pal1_decode_avx512_impl<kSignModeMixed, false, true>(m7_in, sgn_in, m0_in, top, n_elems, dst, esc_in, esc_total);
      } else if (sign_mode == kSignModeAllPos) {
        if (use_nt) u16_exp8_pal1_decode_avx512_impl<kSignModeAllPos, true, true>(m7_in, sgn_in, m0_in, top, n_elems, dst, esc_in, esc_total);
        else u16_exp8_pal1_decode_avx512_impl<kSignModeAllPos, false, true>(m7_in, sgn_in, m0_in, top, n_elems, dst, esc_in, esc_total);
      } else {
        if (use_nt) u16_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, true, true>(m7_in, sgn_in, m0_in, top, n_elems, dst, esc_in, esc_total);
        else u16_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, false, true>(m7_in, sgn_in, m0_in, top, n_elems, dst, esc_in, esc_total);
      }
      return true;
    }
    if (sign_mode == kSignModeMixed) {
      if (use_nt) u16_exp8_pal1_decode_avx512_impl<kSignModeMixed, true, false>(m7_in, sgn_in, m0_in, top, n_elems, dst);
      else u16_exp8_pal1_decode_avx512_impl<kSignModeMixed, false, false>(m7_in, sgn_in, m0_in, top, n_elems, dst);
    } else if (sign_mode == kSignModeAllPos) {
      if (use_nt) u16_exp8_pal1_decode_avx512_impl<kSignModeAllPos, true, false>(m7_in, sgn_in, m0_in, top, n_elems, dst);
      else u16_exp8_pal1_decode_avx512_impl<kSignModeAllPos, false, false>(m7_in, sgn_in, m0_in, top, n_elems, dst);
    } else {
      if (use_nt) u16_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, true, false>(m7_in, sgn_in, m0_in, top, n_elems, dst);
      else u16_exp8_pal1_decode_avx512_impl<kSignModeAllNeg, false, false>(m7_in, sgn_in, m0_in, top, n_elems, dst);
    }
    return true;
  }
#endif
  {
    (void)use_nt;
    const std::uint8_t* m7_p = m7_in;
    for (std::size_t i = 0U; i < n_elems; i += 64U) {
      std::uint8_t m7[64];
      unpack7b_64_scalar(m7_p, m7);
      m7_p += 56U;
      std::uint64_t m1 = 0U, sm = 0U;
      std::memcpy(&m1, m0_in + (i >> 3U), 8U);
      if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
      else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
      for (std::size_t k = 0U; k < 64U; ++k) {
        const std::uint8_t e8 = (((m1 >> k) & 1U) != 0U) ? top[1] : top[0];
        std::uint8_t* p = dst + (i + k) * 2U;
        p[0] = static_cast<std::uint8_t>(m7[k] | ((e8 & 1U) << 7U));
        p[1] = static_cast<std::uint8_t>((e8 >> 1U) | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
      }
    }
  }
  if (__builtin_expect(esc_total > 0U, 0)) {
    std::uint16_t prev_idx = 0U;
    for (std::size_t e = 0U; e < esc_total; ++e) {
      std::uint16_t idx = 0U;
      std::memcpy(&idx, esc_in + e * 3U, 2U);
      if (static_cast<std::size_t>(idx) >= n_elems || (e > 0U && idx <= prev_idx)) return false;
      prev_idx = idx;
      const std::uint8_t val = esc_in[e * 3U + 2U];
      std::uint8_t* p = dst + static_cast<std::size_t>(idx) * 2U;
      p[0] = static_cast<std::uint8_t>((p[0] & 0x7FU) | ((val & 1U) << 7U));
      p[1] = static_cast<std::uint8_t>((p[1] & 0x80U) | (val >> 1U));
    }
  }
  return true;
}

inline void u16_s144_encode(const std::uint8_t* src, std::size_t n_elems,
                            const std::uint8_t enc_lut128[128], std::uint8_t* lo_out,
                            std::uint8_t* m0_out, std::uint8_t* sgn_out, std::uint32_t& sign_mode,
                            std::uint8_t* t1_out, std::size_t& t1_sz, std::uint8_t* t2_out,
                            std::size_t& t2_sz, std::uint8_t* esc_out,
                            std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    u16_s144_encode_avx512(src, n_elems, enc_lut128, lo_out, m0_out, sgn_out, sign_mode, t1_out,
                           t1_sz, t2_out, t2_sz, esc_out, esc_n);
    return;
  }
#endif
  std::uint8_t* t1p = t1_out;
  std::uint8_t* t2p = t2_out;
  esc_n = 0U;
  std::uint64_t any_neg = 0U, all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64];
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      const std::uint8_t* p = src + (i + k) * 2U;
      lo_out[i + k] = p[0];
      if ((p[1] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
      ae[k] = static_cast<std::uint8_t>(p[1] & 0x7FU);
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    s144_pack_block_scalar(ae, enc_lut128, m0_out + (i >> 3U), t1p, t2p, esc_out, esc_n);
  }
  sign_mode = (any_neg == 0U) ? kSignModeAllPos
                              : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  t1_sz = static_cast<std::size_t>(t1p - t1_out);
  t2_sz = static_cast<std::size_t>(t2p - t2_out);
}

[[nodiscard]] inline bool u16_s144_decode(
    const std::uint8_t* lo_in, const std::uint8_t* m0_in, const std::uint8_t* sgn_in,
    std::uint32_t sign_mode, const std::uint8_t* t1_in, std::size_t t1_sz,
    const std::uint8_t* t2_in, std::size_t t2_sz, const std::uint8_t* esc_in,
    std::size_t esc_total, const std::uint8_t dec_lut64[64], std::size_t n_elems,
    std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_cas_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? u16_s144_decode_avx512_impl<kSignModeMixed, true>(
                          lo_in, m0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst)
                    : u16_s144_decode_avx512_impl<kSignModeMixed, false>(
                          lo_in, m0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? u16_s144_decode_avx512_impl<kSignModeAllPos, true>(
                          lo_in, m0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst)
                    : u16_s144_decode_avx512_impl<kSignModeAllPos, false>(
                          lo_in, m0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                          dec_lut64, n_elems, dst);
    }
    return use_nt ? u16_s144_decode_avx512_impl<kSignModeAllNeg, true>(
                        lo_in, m0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                        dec_lut64, n_elems, dst)
                  : u16_s144_decode_avx512_impl<kSignModeAllNeg, false>(
                        lo_in, m0_in, sgn_in, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_total,
                        dec_lut64, n_elems, dst);
  }
#endif
  (void)use_nt;
  const std::uint8_t* t1p = t1_in;
  const std::uint8_t* const t1_end = t1_in + t1_sz;
  const std::uint8_t* t2p = t2_in;
  const std::uint8_t* const t2_end = t2_in + t2_sz;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t ae[64]{};
    if (!s144_unpack_block_scalar(m0_in + (i >> 3U), t1p, t1_end, t2p, t2_end, esc_in, esc_total,
                                  en, dec_lut64, ae)) {
      return false;
    }
    std::uint64_t sm = 0U;
    if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (i >> 3U), 8U);
    else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
    for (std::size_t k = 0U; k < 64U; ++k) {
      dst[(i + k) * 2U] = lo_in[i + k];
      dst[(i + k) * 2U + 1U] = static_cast<std::uint8_t>(ae[k] | (((sm >> k) & 1U) != 0U ? 0x80U : 0U));
    }
  }
  return t1p == t1_end && t2p == t2_end && en == esc_total;
}

inline constexpr std::uint32_t kRans7TableSum = 128U;
inline constexpr std::size_t kRans7Alpha = 64U;
inline constexpr std::uint8_t kRans7EscSym = 63U;
inline constexpr std::size_t kRans7Lanes = 128U;
inline constexpr std::size_t kRans7StateBytes = kRans7Lanes * sizeof(std::uint16_t);
inline constexpr std::size_t kRans7HeaderBytes = 1U + kRans7Alpha;

struct alignas(64) Rans7Table final {
  alignas(64) std::uint8_t freq[64]{};
  alignas(64) std::uint8_t cum[64]{};
  alignas(64) std::uint16_t gm_m16[64]{};
  alignas(64) std::uint16_t gm_csh[64]{};
  alignas(64) std::uint16_t rcp[64]{};
  alignas(64) std::uint8_t sym_lut[128]{};
  alignas(64) std::uint8_t freq_lut[128]{};
  alignas(64) std::uint8_t off_lut[128]{};
  std::uint8_t base_sym = 0U;
};

struct Rans7Log2Tables final {
  std::array<double, 128> inv128{};
  std::array<double, 128> down{};
  std::array<double, 128> up{};
};

[[nodiscard]] inline const Rans7Log2Tables& rans7_log2_tables() noexcept {
  static const Rans7Log2Tables tbl = []() noexcept {
    Rans7Log2Tables r{};
    for (std::size_t f = 1U; f < 128U; ++f) {
      r.inv128[f] = std::log2(128.0 / static_cast<double>(f));
      if (f > 1U) {
        r.down[f] = std::log2(static_cast<double>(f) / static_cast<double>(f - 1U));
      }
      if (f < 127U) {
        r.up[f] = std::log2(static_cast<double>(f + 1U) / static_cast<double>(f));
      }
    }
    return r;
  }();
  return tbl;
}

inline constexpr std::array<std::uint16_t, 128> kRans7GmM0 = {
    0U, 0U, 0U, 21842U, 0U, 39318U, 21842U, 9359U, 0U, 50969U, 39318U, 29786U, 21842U, 15120U, 9359U, 4366U,
    0U, 57822U, 50969U, 44837U, 39318U, 34325U, 29786U, 25641U, 21842U, 18347U, 15120U, 12133U, 9359U, 6776U, 4366U, 2111U,
    0U, 61561U, 57823U, 54298U, 50969U, 47821U, 44838U, 42007U, 39319U, 36761U, 34326U, 32003U, 29787U, 27668U, 25642U, 23702U,
    21843U, 20060U, 18348U, 16703U, 15122U, 13600U, 12134U, 10722U, 9360U, 8047U, 6778U, 5552U, 4367U, 3221U, 2112U, 1039U,
    0U, 63518U, 61563U, 59666U, 57824U, 56037U, 54300U, 52612U, 50971U, 49375U, 47822U, 46311U, 44839U, 43406U, 42009U, 40648U,
    39320U, 38026U, 36763U, 35531U, 34327U, 33152U, 32005U, 30884U, 29788U, 28717U, 27670U, 26646U, 25644U, 24663U, 23704U, 22764U,
    21844U, 20944U, 20061U, 19197U, 18349U, 17519U, 16704U, 15906U, 15123U, 14355U, 13601U, 12862U, 12136U, 11423U, 10723U, 10036U,
    9362U, 8699U, 8048U, 7408U, 6779U, 6161U, 5553U, 4956U, 4368U, 3791U, 3223U, 2664U, 2114U, 1572U, 1040U, 516U,
};

inline constexpr std::array<std::uint8_t, 128> kRans7GmSh = {
    0U, 0U, 1U, 1U, 2U, 2U, 2U, 2U, 3U, 3U, 3U, 3U, 3U, 3U, 3U, 3U,
    4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 4U,
    5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U,
    5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U,
    6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U,
    6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U,
    6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U,
    6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U, 6U,
};

[[nodiscard]] inline std::uint8_t pick_rans7_window(const std::array<std::uint32_t, 256>& counts,
                                                    std::size_t domain_sz) noexcept {
  if (domain_sz <= 63U) {
    return 0U;
  }
  std::uint64_t cur = 0U;
  for (std::size_t k = 0U; k < 63U; ++k) {
    cur += counts[k];
  }
  std::uint64_t best = cur;
  std::size_t best_base = 0U;
  for (std::size_t b = 1U; b < domain_sz; ++b) {
    cur -= counts[b - 1U];
    cur += counts[(b + 62U) % domain_sz];
    if (cur > best) {
      best = cur;
      best_base = b;
    }
  }
  return static_cast<std::uint8_t>(best_base);
}

inline bool build_rans7_decode_luts(std::uint8_t base_sym, const std::uint8_t freq_in[64],
                                    Rans7Table& t) noexcept {
  t.base_sym = base_sym;
  std::uint32_t sum = 0U;
  std::uint8_t cur = 0U;
  for (std::size_t s = 0U; s < 64U; ++s) {
    const std::uint8_t f = freq_in[s];
    if (f > 127U) {
      return false;
    }
    t.freq[s] = f;
    t.cum[s] = cur;
    sum += f;
    if (sum > 128U) {
      return false;
    }
    for (std::uint8_t k = 0U; k < f; ++k) {
      t.sym_lut[cur + k] = static_cast<std::uint8_t>(s);
      t.freq_lut[cur + k] = f;
      t.off_lut[cur + k] = k;
    }
    cur = static_cast<std::uint8_t>(cur + f);
  }
  return sum == 128U;
}

inline bool build_rans7_table(const std::array<std::uint32_t, 256>& counts, std::size_t domain_sz,
                              std::uint32_t total, Rans7Table& t,
                              bool build_dec_luts = true,
                              bool build_enc_luts = true) noexcept {
  if (build_dec_luts) {
    std::memset(&t, 0, sizeof(t));
  } else {
    std::memset(t.freq, 0, sizeof(t.freq));
    std::memset(t.cum, 0, sizeof(t.cum));
    if (build_enc_luts) {
      std::memset(t.rcp, 0, sizeof(t.rcp));
      std::memset(t.gm_m16, 0, sizeof(t.gm_m16));
      std::memset(t.gm_csh, 0, sizeof(t.gm_csh));
    }
  }
  if (total == 0U) {
    return false;
  }
  const Rans7Log2Tables& l2 = rans7_log2_tables();
  const std::uint8_t base_sym = pick_rans7_window(counts, domain_sz);
  t.base_sym = base_sym;
  std::array<std::uint32_t, 63> win_cnt{};
  std::uint64_t in_win = 0U;
  for (std::size_t s = 0U; s < 63U; ++s) {
    const std::size_t raw = (static_cast<std::size_t>(base_sym) + s) & 0xFFU;
    if (raw < domain_sz) {
      win_cnt[s] = counts[raw];
      in_win += counts[raw];
    }
  }
  std::uint64_t esc_mass = (total > in_win) ? (static_cast<std::uint64_t>(total) - in_win) : 0U;
  std::array<std::uint8_t, 64> f{};
  std::array<std::uint64_t, 64> w{};
  std::uint32_t assigned = 0U;
  // ALWAYS reserve at least 1 slot for escape symbol 63 so unseen chunk outliers are 100% lossless!
  const double inv_tot = 128.0 / static_cast<double>(total);
  for (std::size_t s = 0U; s < 63U; ++s) {
    if (win_cnt[s] == 0U) {
      continue;
    }
    const double ideal = static_cast<double>(win_cnt[s]) * inv_tot;
    if (ideal < 0.25) {
      esc_mass += win_cnt[s];
      continue;
    }
    const std::uint32_t fs =
        static_cast<std::uint32_t>(std::clamp<long long>(std::llround(ideal), 1LL, 127LL));
    f[s] = static_cast<std::uint8_t>(fs);
    w[s] = win_cnt[s];
    assigned += fs;
  }
  const std::uint32_t f_esc = static_cast<std::uint32_t>(
      std::clamp<long long>(std::llround(static_cast<double>(esc_mass) * inv_tot), 1LL, 127LL));
  f[63] = static_cast<std::uint8_t>(f_esc);
  w[63] = std::max<std::uint64_t>(esc_mass, 1U);
  assigned += f_esc;

  while (assigned > 128U) {
    int best = -1;
    double best_cost = std::numeric_limits<double>::max();
    for (std::size_t s = 0U; s < 64U; ++s) {
      const std::uint8_t fs = f[s];
      if (fs <= 1U) continue;
      const double cost = static_cast<double>(w[s]) * l2.down[fs];
      if (cost < best_cost) {
        best_cost = cost;
        best = static_cast<int>(s);
      }
    }
    if (best < 0) return false;
    --f[static_cast<std::size_t>(best)];
    --assigned;
  }
  while (assigned < 128U) {
    int best = -1;
    double best_gain = -1.0;
    for (std::size_t s = 0U; s < 64U; ++s) {
      const std::uint8_t fs = f[s];
      if (fs == 0U || fs >= 127U) continue;
      const double gain = static_cast<double>(w[s]) * l2.up[fs];
      if (gain > best_gain) {
        best_gain = gain;
        best = static_cast<int>(s);
      }
    }
    if (best < 0) return false;
    ++f[static_cast<std::size_t>(best)];
    ++assigned;
  }
  if (build_dec_luts) {
    if (!build_rans7_decode_luts(base_sym, f.data(), t)) {
      return false;
    }
  } else {
    std::uint32_t sum = 0U;
    std::uint8_t cur = 0U;
    for (std::size_t s = 0U; s < 64U; ++s) {
      const std::uint8_t fs = f[s];
      if (fs > 127U) return false;
      t.freq[s] = fs;
      t.cum[s] = cur;
      sum += fs;
      cur = static_cast<std::uint8_t>(cur + fs);
    }
    if (sum != 128U) return false;
  }
  if (build_enc_luts) {
    for (std::size_t s = 0U; s < 64U; ++s) {
      const std::uint32_t fs = t.freq[s];
      t.rcp[s] = (fs > 0U) ? static_cast<std::uint16_t>(65535U / fs) : 0U;
      const std::uint8_t sh = kRans7GmSh[fs];
      const std::uint16_t np2 = (fs > 0U && (fs & (fs - 1U)) != 0U) ? 1U : 0U;
      t.gm_m16[s] = kRans7GmM0[fs];
      t.gm_csh[s] = static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(t.cum[s]) |
          static_cast<std::uint16_t>(static_cast<std::uint16_t>(sh) << 12U) |
          static_cast<std::uint16_t>(np2 << 15U));
    }
  }
  return true;
}

inline void fill_rans7_enc_luts(Rans7Table& t) noexcept {
  for (std::size_t s = 0U; s < 64U; ++s) {
    const std::uint32_t fs = t.freq[s];
    t.rcp[s] = (fs > 0U) ? static_cast<std::uint16_t>(65535U / fs) : 0U;
    const std::uint8_t sh = kRans7GmSh[fs];
    const std::uint16_t np2 = (fs > 0U && (fs & (fs - 1U)) != 0U) ? 1U : 0U;
    t.gm_m16[s] = kRans7GmM0[fs];
    t.gm_csh[s] = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(t.cum[s]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(sh) << 12U) |
        static_cast<std::uint16_t>(np2 << 15U));
  }
}

inline void build_rans7_enc_sym_lut(const Rans7Table& t, std::uint8_t* out_lut,
                                    std::size_t domain_sz) noexcept {
  for (std::size_t rv = 0U; rv < domain_sz; ++rv) {
    const std::uint8_t sh = static_cast<std::uint8_t>(rv - t.base_sym);
    out_lut[rv] = (sh < 63U && t.freq[sh] > 0U) ? sh : kRans7EscSym;
  }
}

[[nodiscard]] inline double estimate_rans7_bits(const std::array<std::uint32_t, 256>& counts,
                                                std::size_t domain_sz, std::uint32_t total,
                                                bool mixed_sign, bool is_fp32,
                                                Rans7Table* out_tbl = nullptr) noexcept {
  Rans7Table local_tbl{};
  Rans7Table& tbl = (out_tbl != nullptr) ? *out_tbl : local_tbl;
  if (!build_rans7_table(counts, domain_sz, total, tbl, false, false)) {
    return 8.0;
  }
  const Rans7Log2Tables& l2 = rans7_log2_tables();
  const double inv_tot = 1.0 / static_cast<double>(total);
  double bits = 0.0;
  std::uint64_t esc_cnt = 0U;
  for (std::size_t raw = 0U; raw < domain_sz; ++raw) {
    const std::uint32_t c = counts[raw];
    if (c == 0U) continue;
    const std::uint32_t shifted =
        (static_cast<std::uint32_t>(raw) - static_cast<std::uint32_t>(tbl.base_sym)) & 0xFFU;
    if (shifted < 63U && tbl.freq[shifted] > 0U) {
      bits += static_cast<double>(c) * inv_tot * l2.inv128[tbl.freq[shifted]];
    } else {
      esc_cnt += c;
    }
  }
  if (esc_cnt > 0U) {
    bits += static_cast<double>(esc_cnt) * inv_tot * (l2.inv128[tbl.freq[63]] + 8.0);
  }
  // Account for per-chunk 256B init_st[128] (0.125 b/elem FP32, 0.0625 b/elem U16) + 0.05 slack.
  return (mixed_sign ? 1.0 : 0.0) + bits + (is_fp32 ? 0.125 : 0.0625) + 0.05;
}

[[nodiscard]] inline double estimate_rans7_abs_bits(const std::array<std::uint32_t, 128>& counts,
                                                    std::size_t domain_sz, std::uint32_t total,
                                                    bool mixed_sign, bool is_fp32,
                                                    Rans7Table* out_tbl = nullptr) noexcept {
  std::array<std::uint32_t, 256> c256{};
  const std::size_t copy_n = std::min<std::size_t>(domain_sz, 128U);
  for (std::size_t i = 0U; i < copy_n; ++i) c256[i] = counts[i];
  return estimate_rans7_bits(c256, copy_n, total, mixed_sign, is_fp32, out_tbl);
}

inline bool rans7_enc_4x_scalar(const std::uint8_t* sym_in, std::size_t n_elems,
                                const Rans7Table& t, std::uint8_t* buf_base,
                                std::uint8_t* buf_end, std::uint8_t*& out_ptr,
                                std::uint16_t init_st[128]) noexcept {
  std::uint16_t st[128];
  for (std::size_t k = 0U; k < 128U; ++k) st[k] = 256U;
  std::uint8_t* ptr = buf_end;
  for (std::size_t off = n_elems; off >= 128U; off -= 128U) {
    if (ptr < buf_base + 192U) {
      return false;
    }
    for (int g = 3; g >= 0; --g) {
      const std::uint8_t* sy = sym_in + off - 128U + static_cast<std::size_t>(g) * 32U;
      std::uint8_t tmp[32];
      std::size_t cnt = 0U;
      for (std::size_t k = 0U; k < 32U; ++k) {
        const std::uint8_t s = sy[k] & 63U;
        const std::uint16_t f = t.freq[s];
        const std::size_t lane = static_cast<std::size_t>(g) * 32U + k;
        if (f == 0U) return false;
        if (st[lane] >= static_cast<std::uint16_t>(f << 9U)) {
          tmp[cnt++] = static_cast<std::uint8_t>(st[lane] & 0xFFU);
          st[lane] = static_cast<std::uint16_t>(st[lane] >> 8U);
        }
      }
      ptr -= cnt;
      if (cnt > 0U) {
        std::memcpy(ptr, tmp, cnt);
      }
      for (std::size_t k = 0U; k < 32U; ++k) {
        const std::uint8_t s = sy[k] & 63U;
        const std::uint16_t f = t.freq[s];
        const std::size_t lane = static_cast<std::size_t>(g) * 32U + k;
        const std::uint16_t q = static_cast<std::uint16_t>(st[lane] / f);
        const std::uint16_t r = static_cast<std::uint16_t>(st[lane] - q * f);
        st[lane] = static_cast<std::uint16_t>((q << 7U) + t.cum[s] + r);
      }
    }
  }
  out_ptr = ptr;
  std::memcpy(init_st, st, sizeof(st));
  return true;
}

inline bool rans7_dec_4x_step_scalar(std::uint16_t st[128], const std::uint8_t*& p,
                                     const std::uint8_t* p_end, const std::uint8_t* esc_in,
                                     std::size_t esc_total, std::size_t& en,
                                     const Rans7Table& t, std::uint8_t ae_out[128]) noexcept {
  for (std::size_t g = 0U; g < 4U; ++g) {
    for (std::size_t k = 0U; k < 32U; ++k) {
      const std::size_t lane = g * 32U + k;
      const std::uint32_t slot = st[lane] & 127U;
      const std::uint8_t s = t.sym_lut[slot];
      const std::uint16_t f = t.freq_lut[slot];
      const std::uint16_t o = t.off_lut[slot];
      if (s == kRans7EscSym) {
        if (en >= esc_total) return false;
        ae_out[lane] = esc_in[en++];
      } else {
        ae_out[lane] = static_cast<std::uint8_t>(s + t.base_sym);
      }
      st[lane] = static_cast<std::uint16_t>((st[lane] >> 7U) * f + o);
    }
    for (std::size_t k = 0U; k < 32U; ++k) {
      const std::size_t lane = g * 32U + k;
      if (st[lane] < 256U) {
        if (p >= p_end) return false;
        st[lane] = static_cast<std::uint16_t>((static_cast<std::uint32_t>(st[lane]) << 8U) |
                                              static_cast<std::uint32_t>(*p++));
      }
    }
  }
  return true;
}

#if METAFLUX_NVME_CODEC_X86_SIMD
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
rans7_enc_4x_avx512(const std::uint8_t* __restrict sym_in, std::size_t n_elems,
                    const Rans7Table& t, std::uint8_t* buf_base, std::uint8_t* buf_end,
                    std::uint8_t*& out_ptr, std::uint16_t init_st[128]) noexcept {
  const __m512i fl0 = _mm512_load_si512(t.freq);
  const __m512i f0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(fl0));
  const __m512i f1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(fl0, 1));
  const __m512i m0 = _mm512_load_si512(t.gm_m16);
  const __m512i m1 = _mm512_load_si512(t.gm_m16 + 32U);
  const __m512i cs0 = _mm512_load_si512(t.gm_csh);
  const __m512i cs1 = _mm512_load_si512(t.gm_csh + 32U);
  const __m512i c7f = _mm512_set1_epi16(0x7F);
  const __m512i zero = _mm512_setzero_si512();
  __m512i st0 = _mm512_set1_epi16(256);
  __m512i st1 = st0;
  __m512i st2 = st0;
  __m512i st3 = st0;
  std::uint8_t* ptr = buf_end;
  for (std::size_t off = n_elems; off >= 128U; off -= 128U) {
    if (__builtin_expect(ptr < buf_base + 192U, 0)) {
      return false;
    }
    const __m512i sy3 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sym_in + off - 32U)));
    const __m512i sy2 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sym_in + off - 64U)));
    const __m512i sy1 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sym_in + off - 96U)));
    const __m512i sy0 = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sym_in + off - 128U)));
    const __m512i fv3 = _mm512_permutex2var_epi16(f0, sy3, f1);
    const __m512i fv2 = _mm512_permutex2var_epi16(f0, sy2, f1);
    const __m512i fv1 = _mm512_permutex2var_epi16(f0, sy1, f1);
    const __m512i fv0 = _mm512_permutex2var_epi16(f0, sy0, f1);
    const __mmask32 e3 = _mm512_cmpge_epu16_mask(st3, _mm512_slli_epi16(fv3, 9));
    const __mmask32 e2 = _mm512_cmpge_epu16_mask(st2, _mm512_slli_epi16(fv2, 9));
    const __mmask32 e1 = _mm512_cmpge_epu16_mask(st1, _mm512_slli_epi16(fv1, 9));
    const __mmask32 e0 = _mm512_cmpge_epu16_mask(st0, _mm512_slli_epi16(fv0, 9));
    const __mmask64 e23 = static_cast<__mmask64>(e2) | (static_cast<__mmask64>(e3) << 32U);
    const __mmask64 e01 = static_cast<__mmask64>(e0) | (static_cast<__mmask64>(e1) << 32U);
    const __m512i b23 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm512_cvtepi16_epi8(st2)), _mm512_cvtepi16_epi8(st3), 1);
    const __m512i b01 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm512_cvtepi16_epi8(st0)), _mm512_cvtepi16_epi8(st1), 1);
    const unsigned n23 = static_cast<unsigned>(__builtin_popcountll(e23));
    const unsigned n01 = static_cast<unsigned>(__builtin_popcountll(e01));
    ptr -= n23;
    _mm512_mask_storeu_epi8(ptr, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), n23)),
                            _mm512_maskz_compress_epi8(e23, b23));
    ptr -= n01;
    _mm512_mask_storeu_epi8(ptr, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), n01)),
                            _mm512_maskz_compress_epi8(e01, b01));

    const __m512i x3 = _mm512_mask_srli_epi16(st3, e3, st3, 8);
    const __m512i x2 = _mm512_mask_srli_epi16(st2, e2, st2, 8);
    const __m512i x1 = _mm512_mask_srli_epi16(st1, e1, st1, 8);
    const __m512i x0 = _mm512_mask_srli_epi16(st0, e0, st0, 8);
    const __m512i mv3 = _mm512_permutex2var_epi16(m0, sy3, m1);
    const __m512i mv2 = _mm512_permutex2var_epi16(m0, sy2, m1);
    const __m512i mv1 = _mm512_permutex2var_epi16(m0, sy1, m1);
    const __m512i mv0 = _mm512_permutex2var_epi16(m0, sy0, m1);
    const __m512i csv3 = _mm512_permutex2var_epi16(cs0, sy3, cs1);
    const __m512i csv2 = _mm512_permutex2var_epi16(cs0, sy2, cs1);
    const __m512i csv1 = _mm512_permutex2var_epi16(cs0, sy1, cs1);
    const __m512i csv0 = _mm512_permutex2var_epi16(cs0, sy0, cs1);
    const __m512i mh3 = _mm512_mulhi_epu16(x3, mv3);
    const __m512i mh2 = _mm512_mulhi_epu16(x2, mv2);
    const __m512i mh1 = _mm512_mulhi_epu16(x1, mv1);
    const __m512i mh0 = _mm512_mulhi_epu16(x0, mv0);
    const __m512i tv3 = _mm512_mask_avg_epu16(x3, _mm512_cmplt_epi16_mask(csv3, zero), x3, mh3);
    const __m512i tv2 = _mm512_mask_avg_epu16(x2, _mm512_cmplt_epi16_mask(csv2, zero), x2, mh2);
    const __m512i tv1 = _mm512_mask_avg_epu16(x1, _mm512_cmplt_epi16_mask(csv1, zero), x1, mh1);
    const __m512i tv0 = _mm512_mask_avg_epu16(x0, _mm512_cmplt_epi16_mask(csv0, zero), x0, mh0);
    const __m512i q3 = _mm512_srlv_epi16(tv3, _mm512_srli_epi16(_mm512_slli_epi16(csv3, 1), 13));
    const __m512i q2 = _mm512_srlv_epi16(tv2, _mm512_srli_epi16(_mm512_slli_epi16(csv2, 1), 13));
    const __m512i q1 = _mm512_srlv_epi16(tv1, _mm512_srli_epi16(_mm512_slli_epi16(csv1, 1), 13));
    const __m512i q0 = _mm512_srlv_epi16(tv0, _mm512_srli_epi16(_mm512_slli_epi16(csv0, 1), 13));
    st3 = _mm512_add_epi16(_mm512_add_epi16(x3, _mm512_and_si512(csv3, c7f)),
                           _mm512_sub_epi16(_mm512_slli_epi16(q3, 7), _mm512_mullo_epi16(q3, fv3)));
    st2 = _mm512_add_epi16(_mm512_add_epi16(x2, _mm512_and_si512(csv2, c7f)),
                           _mm512_sub_epi16(_mm512_slli_epi16(q2, 7), _mm512_mullo_epi16(q2, fv2)));
    st1 = _mm512_add_epi16(_mm512_add_epi16(x1, _mm512_and_si512(csv1, c7f)),
                           _mm512_sub_epi16(_mm512_slli_epi16(q1, 7), _mm512_mullo_epi16(q1, fv1)));
    st0 = _mm512_add_epi16(_mm512_add_epi16(x0, _mm512_and_si512(csv0, c7f)),
                           _mm512_sub_epi16(_mm512_slli_epi16(q0, 7), _mm512_mullo_epi16(q0, fv0)));
  }
  _mm512_storeu_si512(init_st, st0);
  _mm512_storeu_si512(init_st + 32U, st1);
  _mm512_storeu_si512(init_st + 64U, st2);
  _mm512_storeu_si512(init_st + 96U, st3);
  out_ptr = ptr;
  return true;
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline void
rans7_emit_esc_bwd_unchecked_avx512(bool is_exp8, __m512i sym, __m512i raw_val, __m512i m7f,
                                    __m512i c63, std::uint8_t*& esc_ptr) noexcept {
  const __mmask64 is_esc = _mm512_cmpeq_epi8_mask(sym, c63);
  const unsigned ce = static_cast<unsigned>(__builtin_popcountll(is_esc));
  esc_ptr -= ce;
  const __m512i ev =
      _mm512_maskz_compress_epi8(is_esc, is_exp8 ? raw_val : _mm512_and_si512(raw_val, m7f));
  _mm512_mask_storeu_epi8(esc_ptr, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), ce)), ev);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
rans7_emit_esc_bwd_avx512(bool is_exp8, __m512i sym, __m512i raw_val, __m512i m7f, __m512i c63,
                          std::uint8_t*& esc_ptr, const std::uint8_t* esc_base) noexcept {
  const __mmask64 is_esc = _mm512_cmpeq_epi8_mask(sym, c63);
  const unsigned ce = static_cast<unsigned>(__builtin_popcountll(is_esc));
  if (__builtin_expect(ce > static_cast<std::size_t>(esc_ptr - esc_base), 0)) return false;
  esc_ptr -= ce;
  const __m512i ev =
      _mm512_maskz_compress_epi8(is_esc, is_exp8 ? raw_val : _mm512_and_si512(raw_val, m7f));
  _mm512_mask_storeu_epi8(esc_ptr, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), ce)), ev);
  return true;
}

template <int kKind, bool kHasLoNt, bool kLeadZero>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
rans7_encode_avx512_impl(const std::uint8_t* __restrict src, std::size_t n_elems,
                         const Rans7Table& t, const std::uint8_t* __restrict enc_sym_lut,
                         std::uint8_t* __restrict p0_out, std::uint8_t* __restrict p1_out,
                         std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                         std::uint16_t init_st[128], std::uint8_t* __restrict rans_buf,
                         std::size_t rans_cap, std::uint8_t*& rans_ptr,
                         std::uint8_t* __restrict esc_out, std::size_t esc_cap, std::size_t& esc_n,
                         ZmmNtStreamer* lo_nt, std::uint8_t** out_esc_ptr,
                         ZmmNtStreamer* p1_nt = nullptr) noexcept {
  // Single-pass fused backward encoder (zero sym_buf[32 KiB] L1/L2 bounce, bit-identical wire!).
  // kKind: 0=fp32_abs, 1=u16_abs, 2=fp32_exp8, 3=u16_exp8, 4=u16_se5
  constexpr bool kIsExp8 = (kKind == 2 || kKind == 3);
  constexpr bool kUseShiftLut = (kKind == 0 || kKind == 1 || kKind == 2 || kKind == 4);
  const __m512i idx_lo0 = _mm512_set_epi16(
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_hi16 = _mm512_set_epi16(
      63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33,
      31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
  const __m512i idx_even = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i idx_odd = _mm512_add_epi8(idx_even, _mm512_set1_epi8(1));
  const __m512i zero = _mm512_setzero_si512();
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i c63 = _mm512_set1_epi8(63);
  const __m512i fl0 = _mm512_load_si512(t.freq);
  const __m512i f0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(fl0));
  const __m512i f1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(fl0, 1));
  // Reload enc_sym_lut from L1 in kKind == 3 to free 4 ZMMs across rans7_step128.
  // In kKind == 0/2/4 build branchless 64B shifted sym LUT straight from t.freq (eliminates L1 reloads).
  const __m512i v_base = kUseShiftLut ? _mm512_set1_epi8(static_cast<char>(t.base_sym)) : zero;
  const __m512i lut0 = (kKind == 3)
                           ? zero
                           : (kUseShiftLut
                                  ? _mm512_mask_mov_epi8(
                                        _mm512_set_epi8(
                                            63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50,
                                            49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36,
                                            35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22,
                                            21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8,
                                            7, 6, 5, 4, 3, 2, 1, 0),
                                        _mm512_cmpeq_epi8_mask(fl0, zero), c63)
                                  : _mm512_loadu_si512(enc_sym_lut));
  const __m512i lut1 = (kKind == 3 || kUseShiftLut) ? zero : _mm512_loadu_si512(enc_sym_lut + 64U);

  // rANS7 4x state constants (hoisted across the fused loop).
  const __m512i m0 = _mm512_load_si512(t.gm_m16);
  const __m512i m1 = _mm512_load_si512(t.gm_m16 + 32U);
  const __m512i cs0 = _mm512_load_si512(t.gm_csh);
  const __m512i cs1 = _mm512_load_si512(t.gm_csh + 32U);
  const __m512i c7f = _mm512_set1_epi16(0x7F);
  const __m512i c128 = _mm512_set1_epi16(128);
  __m512i st0 = _mm512_set1_epi16(256);
  __m512i st1 = st0;
  __m512i st2 = st0;
  __m512i st3 = st0;
  std::uint8_t* ptr = rans_buf + rans_cap - 64U;
  std::uint8_t* const rans_min = rans_buf + 192U;

  std::uint8_t* esc_ptr = esc_out + esc_cap;
  std::uint8_t* const esc_end = esc_ptr;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);

  const std::size_t lo_bytes =
      (kKind == 0 || kKind == 2) ? (n_elems * 2U)
                                 : ((kKind == 1 || kKind == 4) ? n_elems : ((n_elems / 64U) * 56U));
  const std::size_t lo_aligned_bytes = lo_bytes & ~std::size_t{63U};
  std::uint8_t* lo_dst = kHasLoNt ? lo_nt->stream_dst : nullptr;
  std::size_t lo_bwd_off =
      kHasLoNt ? (kLeadZero ? lo_aligned_bytes : (lo_aligned_bytes - 64U)) : 0U;
  __m512i lo_next = zero;
  const __m512i lo_shift = kHasLoNt ? lo_nt->shift_idx : zero;
  bool lo_first = kHasLoNt ? lo_nt->first : true;
  std::uint8_t* lo_tail = kHasLoNt ? lo_nt->tail_buf : nullptr;
  std::uint8_t* lo_head = kHasLoNt ? lo_nt->head_buf : nullptr;
  const bool has_p1_nt = kHasLoNt && (kKind == 0 || kKind == 2 || kKind == 4) && (p1_nt != nullptr);
  const std::size_t p1_bytes =
      (kKind == 0) ? n_elems
                   : ((kKind == 2) ? ((n_elems / 64U) * 56U)
                                   : ((kKind == 4) ? (n_elems / 4U) : 0U));
  std::uint8_t* p1_dst = has_p1_nt ? p1_nt->stream_dst : nullptr;
  std::size_t p1_bwd_off = has_p1_nt ? (kLeadZero ? p1_bytes : (p1_bytes - 64U)) : 0U;
  __m512i p1_next = zero;
  bool p1_first = has_p1_nt ? p1_nt->first : true;
  std::uint8_t* p1_tail = has_p1_nt ? p1_nt->tail_buf : nullptr;
  std::uint8_t* p1_head = has_p1_nt ? p1_nt->head_buf : nullptr;
  auto emit_lo_bwd =
      [&](__m512i v) __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) noexcept {
        if constexpr (kHasLoNt) {
          if constexpr (kLeadZero) {
            lo_bwd_off -= 64U;
            _mm512_stream_si512(reinterpret_cast<__m512i*>(lo_dst + lo_bwd_off), v);
          } else if (__builtin_expect(lo_first, 0)) {
            lo_first = false;
            lo_next = v;
            _mm512_store_si512(lo_tail, v);
          } else {
            const __m512i aligned = _mm512_permutex2var_epi8(v, lo_shift, lo_next);
            lo_bwd_off -= 64U;
            _mm512_stream_si512(reinterpret_cast<__m512i*>(lo_dst + lo_bwd_off), aligned);
            lo_next = v;
          }
        }
      };
  auto emit_p1_bwd =
      [&](__m512i v) __attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi"))) noexcept {
        if constexpr (kHasLoNt && (kKind == 0 || kKind == 2 || kKind == 4)) {
          if constexpr (kLeadZero) {
            p1_bwd_off -= 64U;
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p1_dst + p1_bwd_off), v);
          } else if (__builtin_expect(p1_first, 0)) {
            p1_first = false;
            p1_next = v;
            _mm512_store_si512(p1_tail, v);
          } else {
            const __m512i aligned = _mm512_permutex2var_epi8(v, lo_shift, p1_next);
            p1_bwd_off -= 64U;
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p1_dst + p1_bwd_off), aligned);
            p1_next = v;
          }
        }
      };

  // For kKind == 3 && kHasLoNt: lcm(112, 64) = 448 B. Peel (n_pairs & 3) highest pairs so the
  // main loop processes 512-element batches with register-only pack7b + valignq (zero m7_stg,
  // zero STLF stalls), register-resident enc_sym_lut[0..255], and 2-lane rANS7 (zero spills).
  alignas(64) std::uint8_t val_stg[512];

  auto process_block64 =
      [&](std::size_t i, std::uint8_t* m7_slot)
          __attribute__((always_inline,
                         target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) noexcept
      -> __m512i {
        __m512i raw_val{};
        std::uint64_t sm = 0U;
        if constexpr (kKind == 0 || kKind == 2) {
          const __m512i v0 = _mm512_loadu_si512(src + i * 4U);
          const __m512i v1 = _mm512_loadu_si512(src + i * 4U + 64U);
          const __m512i v2 = _mm512_loadu_si512(src + i * 4U + 128U);
          const __m512i v3 = _mm512_loadu_si512(src + i * 4U + 192U);
          const __m512i l0 = _mm512_permutex2var_epi16(v0, idx_lo0, v1);
          const __m512i l1 = _mm512_permutex2var_epi16(v2, idx_lo0, v3);
          if constexpr (kHasLoNt) {
            emit_lo_bwd(l1);
            emit_lo_bwd(l0);
          } else {
            _mm512_storeu_si512(p0_out + i * 2U + 64U, l1);
            _mm512_storeu_si512(p0_out + i * 2U, l0);
          }
          const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);
          const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);
          const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);
          if constexpr (kKind == 0) {
            if constexpr (kHasLoNt) {
              if (has_p1_nt) {
                emit_p1_bwd(b2);
              } else {
                _mm512_storeu_si512(p1_out + i, b2);
              }
            } else {
              _mm512_storeu_si512(p1_out + i, b2);
            }
            raw_val = _mm512_permutex2var_epi8(h0, idx_odd, h1);
            sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(raw_val));
          } else {
            sm = static_cast<std::uint64_t>(
                     static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) |
                 (static_cast<std::uint64_t>(
                      static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))
                  << 32U);
            pack7b_64_avx512<false>(_mm512_and_si512(b2, m7f), p1_out + (i / 64U) * 56U);
            raw_val = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,
                                               _mm512_srli_epi16(h1, 7));
          }
        } else if constexpr (kKind == 4) {
          const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
          const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
          const __m512i lo = _mm512_permutex2var_epi8(v0, idx_even, v1);
          if constexpr (kHasLoNt) {
            emit_lo_bwd(lo);
          } else {
            _mm512_storeu_si512(p0_out + i, lo);
          }
          const __m512i h = _mm512_permutex2var_epi8(v0, idx_odd, v1);
          sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(p1_out + i / 4U),
                           pack2b_avx512(_mm512_and_si512(h, _mm512_set1_epi8(0x03))));
          raw_val = _mm512_and_si512(_mm512_srli_epi16(h, 2), _mm512_set1_epi8(0x1F));
        } else {
          const __m512i v0 = _mm512_loadu_si512(src + i * 2U);
          const __m512i v1 = _mm512_loadu_si512(src + i * 2U + 64U);
          const __m512i lo = _mm512_permutex2var_epi8(v0, idx_even, v1);
          if constexpr (kKind == 1) {
            if constexpr (kHasLoNt) {
              emit_lo_bwd(lo);
            } else {
              _mm512_storeu_si512(p0_out + i, lo);
            }
            raw_val = _mm512_permutex2var_epi8(v0, idx_odd, v1);
            sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(raw_val));
          } else {
            sm = static_cast<std::uint64_t>(
                     static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
                 (static_cast<std::uint64_t>(
                      static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
                  << 32U);
            pack7b_64_avx512<false>(_mm512_and_si512(lo, m7f), m7_slot);
            raw_val = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_even,
                                               _mm512_srli_epi16(v1, 7));
          }
        }
        any_neg |= sm;
        all_neg &= sm;
        std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
        __m512i sym;
        if constexpr (kKind == 3) {
          sym = _mm512_permutex2var_epi8(_mm512_loadu_si512(enc_sym_lut), raw_val,
                                         _mm512_loadu_si512(enc_sym_lut + 64U));
          const __mmask64 hi_m = _mm512_movepi8_mask(raw_val);
          if (__builtin_expect(hi_m != 0U, 0)) {
            const __m512i r_hi = _mm512_permutex2var_epi8(
                _mm512_loadu_si512(enc_sym_lut + 128U), raw_val,
                _mm512_loadu_si512(enc_sym_lut + 192U));
            sym = _mm512_mask_blend_epi8(hi_m, sym, r_hi);
          }
        } else if constexpr (kUseShiftLut) {
          const __m512i rv = (kKind == 0 || kKind == 1) ? _mm512_and_si512(raw_val, m7f) : raw_val;
          sym = _mm512_permutexvar_epi8(
              _mm512_min_epu8(_mm512_sub_epi8(rv, v_base), c63), lut0);
        } else {
          sym = _mm512_permutex2var_epi8(lut0, raw_val, lut1);
        }
        if (__builtin_expect(!rans7_emit_esc_bwd_avx512(kIsExp8 || kKind == 4, sym, raw_val, m7f,
                                                        c63, esc_ptr, esc_out),
                             0)) {
          esc_ptr = nullptr;
        }
        return sym;
      };

  auto rans7_step_pair =
      [&](__m512i sy_pair, __m512i& st_lo, __m512i& st_hi)
          __attribute__((always_inline,
                         target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) noexcept {
        // 2-lane rANS7 update keeps peak ZMM demand well below 32 (eliminates spills).
        const __m512i fb = _mm512_permutexvar_epi8(sy_pair, fl0);
        const __m512i fv_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(fb));
        const __m512i fv_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(fb, 1));
        const __mmask32 e_hi = _mm512_cmpge_epu16_mask(st_hi, _mm512_slli_epi16(fv_hi, 9));
        const __mmask32 e_lo = _mm512_cmpge_epu16_mask(st_lo, _mm512_slli_epi16(fv_lo, 9));
        const __mmask64 e_both =
            static_cast<__mmask64>(e_lo) | (static_cast<__mmask64>(e_hi) << 32U);
        const __m512i b_both = _mm512_permutex2var_epi8(st_lo, idx_even, st_hi);
        const unsigned n_both = static_cast<unsigned>(__builtin_popcountll(e_both));
        ptr -= n_both;
        _mm512_mask_storeu_epi8(ptr, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), n_both)),
                                _mm512_maskz_compress_epi8(e_both, b_both));
        const __m512i sy_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sy_pair));
        const __m512i sy_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(sy_pair, 1));
        const __m512i x_hi = _mm512_mask_srli_epi16(st_hi, e_hi, st_hi, 8);
        const __m512i x_lo = _mm512_mask_srli_epi16(st_lo, e_lo, st_lo, 8);
        const __m512i mv_hi = _mm512_permutex2var_epi16(m0, sy_hi, m1);
        const __m512i mv_lo = _mm512_permutex2var_epi16(m0, sy_lo, m1);
        const __m512i csv_hi = _mm512_permutex2var_epi16(cs0, sy_hi, cs1);
        const __m512i csv_lo = _mm512_permutex2var_epi16(cs0, sy_lo, cs1);
        const __m512i mh_hi = _mm512_mulhi_epu16(x_hi, mv_hi);
        const __m512i mh_lo = _mm512_mulhi_epu16(x_lo, mv_lo);
        const __m512i tv_hi =
            _mm512_mask_avg_epu16(x_hi, _mm512_cmplt_epi16_mask(csv_hi, zero), x_hi, mh_hi);
        const __m512i tv_lo =
            _mm512_mask_avg_epu16(x_lo, _mm512_cmplt_epi16_mask(csv_lo, zero), x_lo, mh_lo);
        const __m512i q_hi =
            _mm512_srlv_epi16(tv_hi, _mm512_srli_epi16(_mm512_slli_epi16(csv_hi, 1), 13));
        const __m512i q_lo =
            _mm512_srlv_epi16(tv_lo, _mm512_srli_epi16(_mm512_slli_epi16(csv_lo, 1), 13));
        if constexpr (kKind != 3) {
          st_hi = _mm512_add_epi16(_mm512_add_epi16(x_hi, _mm512_and_si512(csv_hi, c7f)),
                                   _mm512_mullo_epi16(q_hi, _mm512_sub_epi16(c128, fv_hi)));
          st_lo = _mm512_add_epi16(_mm512_add_epi16(x_lo, _mm512_and_si512(csv_lo, c7f)),
                                   _mm512_mullo_epi16(q_lo, _mm512_sub_epi16(c128, fv_lo)));
        } else {
          (void)c128;
          st_hi = _mm512_add_epi16(
              _mm512_add_epi16(x_hi, _mm512_and_si512(csv_hi, c7f)),
              _mm512_sub_epi16(_mm512_slli_epi16(q_hi, 7), _mm512_mullo_epi16(q_hi, fv_hi)));
          st_lo = _mm512_add_epi16(
              _mm512_add_epi16(x_lo, _mm512_and_si512(csv_lo, c7f)),
              _mm512_sub_epi16(_mm512_slli_epi16(q_lo, 7), _mm512_mullo_epi16(q_lo, fv_lo)));
        }
      };

  auto rans7_step128 =
      [&](__m512i sy23, __m512i sy01)
          __attribute__((always_inline,
                         target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) noexcept {
        if constexpr (kKind == 3) {
          rans7_step_pair(sy23, st2, st3);
          rans7_step_pair(sy01, st0, st1);
          return;
        }
        // 4-way rANS7 state update directly from ZMM sym registers (freq16 vpermt2w saves 4 shuffles).
        const __m512i sy2 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sy23));
        const __m512i sy3 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(sy23, 1));
        const __m512i sy0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(sy01));
        const __m512i sy1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(sy01, 1));
        const __m512i fv2 = _mm512_permutex2var_epi16(f0, sy2, f1);
        const __m512i fv3 = _mm512_permutex2var_epi16(f0, sy3, f1);
        const __m512i fv0 = _mm512_permutex2var_epi16(f0, sy0, f1);
        const __m512i fv1 = _mm512_permutex2var_epi16(f0, sy1, f1);
        const __mmask32 e3 = _mm512_cmpge_epu16_mask(st3, _mm512_slli_epi16(fv3, 9));
        const __mmask32 e2 = _mm512_cmpge_epu16_mask(st2, _mm512_slli_epi16(fv2, 9));
        const __mmask32 e1 = _mm512_cmpge_epu16_mask(st1, _mm512_slli_epi16(fv1, 9));
        const __mmask32 e0 = _mm512_cmpge_epu16_mask(st0, _mm512_slli_epi16(fv0, 9));
        const __mmask64 e23 = static_cast<__mmask64>(e2) | (static_cast<__mmask64>(e3) << 32U);
        const __mmask64 e01 = static_cast<__mmask64>(e0) | (static_cast<__mmask64>(e1) << 32U);
        const __m512i b23 = _mm512_permutex2var_epi8(st2, idx_even, st3);
        const __m512i b01 = _mm512_permutex2var_epi8(st0, idx_even, st1);
        const unsigned n23 = static_cast<unsigned>(__builtin_popcountll(e23));
        const unsigned n01 = static_cast<unsigned>(__builtin_popcountll(e01));
        std::uint8_t* const p23 = ptr - n23;
        std::uint8_t* const p01 = p23 - n01;
        ptr = p01;
        _mm512_mask_storeu_epi8(p23, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), n23)),
                                _mm512_maskz_compress_epi8(e23, b23));
        _mm512_mask_storeu_epi8(p01, static_cast<__mmask64>(_bzhi_u64(~UINT64_C(0), n01)),
                                _mm512_maskz_compress_epi8(e01, b01));

        const __m512i x3 = _mm512_mask_srli_epi16(st3, e3, st3, 8);
        const __m512i x2 = _mm512_mask_srli_epi16(st2, e2, st2, 8);
        const __m512i x1 = _mm512_mask_srli_epi16(st1, e1, st1, 8);
        const __m512i x0 = _mm512_mask_srli_epi16(st0, e0, st0, 8);
        const __m512i mv3 = _mm512_permutex2var_epi16(m0, sy3, m1);
        const __m512i mv2 = _mm512_permutex2var_epi16(m0, sy2, m1);
        const __m512i mv1 = _mm512_permutex2var_epi16(m0, sy1, m1);
        const __m512i mv0 = _mm512_permutex2var_epi16(m0, sy0, m1);
        const __m512i csv3 = _mm512_permutex2var_epi16(cs0, sy3, cs1);
        const __m512i csv2 = _mm512_permutex2var_epi16(cs0, sy2, cs1);
        const __m512i csv1 = _mm512_permutex2var_epi16(cs0, sy1, cs1);
        const __m512i csv0 = _mm512_permutex2var_epi16(cs0, sy0, cs1);
        const __m512i mh3 = _mm512_mulhi_epu16(x3, mv3);
        const __m512i mh2 = _mm512_mulhi_epu16(x2, mv2);
        const __m512i mh1 = _mm512_mulhi_epu16(x1, mv1);
        const __m512i mh0 = _mm512_mulhi_epu16(x0, mv0);
        const __m512i tv3 = _mm512_mask_avg_epu16(x3, _mm512_cmplt_epi16_mask(csv3, zero), x3, mh3);
        const __m512i tv2 = _mm512_mask_avg_epu16(x2, _mm512_cmplt_epi16_mask(csv2, zero), x2, mh2);
        const __m512i tv1 = _mm512_mask_avg_epu16(x1, _mm512_cmplt_epi16_mask(csv1, zero), x1, mh1);
        const __m512i tv0 = _mm512_mask_avg_epu16(x0, _mm512_cmplt_epi16_mask(csv0, zero), x0, mh0);
        const __m512i q3 = _mm512_srlv_epi16(tv3, _mm512_srli_epi16(_mm512_slli_epi16(csv3, 1), 13));
        const __m512i q2 = _mm512_srlv_epi16(tv2, _mm512_srli_epi16(_mm512_slli_epi16(csv2, 1), 13));
        const __m512i q1 = _mm512_srlv_epi16(tv1, _mm512_srli_epi16(_mm512_slli_epi16(csv1, 1), 13));
        const __m512i q0 = _mm512_srlv_epi16(tv0, _mm512_srli_epi16(_mm512_slli_epi16(csv0, 1), 13));
        st3 = _mm512_add_epi16(_mm512_add_epi16(x3, _mm512_and_si512(csv3, c7f)),
                               _mm512_mullo_epi16(q3, _mm512_sub_epi16(c128, fv3)));
        st2 = _mm512_add_epi16(_mm512_add_epi16(x2, _mm512_and_si512(csv2, c7f)),
                               _mm512_mullo_epi16(q2, _mm512_sub_epi16(c128, fv2)));
        st1 = _mm512_add_epi16(_mm512_add_epi16(x1, _mm512_and_si512(csv1, c7f)),
                               _mm512_mullo_epi16(q1, _mm512_sub_epi16(c128, fv1)));
        st0 = _mm512_add_epi16(_mm512_add_epi16(x0, _mm512_and_si512(csv0, c7f)),
                               _mm512_mullo_epi16(q0, _mm512_sub_epi16(c128, fv0)));
      };

  std::size_t off = n_elems;
  if constexpr (kKind == 3 && kHasLoNt) {
    const std::size_t peel = (n_elems / 128U) & std::size_t{3U};
    if (__builtin_expect(peel != 0U, 0)) {
      alignas(64) std::uint8_t m7_peel[384];
      std::size_t mp = 384U;
      for (std::size_t p = 0U; p < peel; ++p) {
        if (__builtin_expect(ptr < rans_min, 0)) return false;
        mp -= 56U;
        const __m512i sy23 = process_block64(off - 64U, m7_peel + mp);
        if (__builtin_expect(esc_ptr == nullptr, 0)) return false;
        mp -= 56U;
        const __m512i sy01 = process_block64(off - 128U, m7_peel + mp);
        if (__builtin_expect(esc_ptr == nullptr, 0)) return false;
        rans7_step128(sy23, sy01);
        off -= 128U;
      }
      const std::size_t lo_rem = lo_bytes & 63U;
      std::memcpy(p0_out, m7_peel + 384U - lo_rem, lo_rem);
      std::size_t end_p = 384U - lo_rem;
      while (end_p > mp) {
        end_p -= 64U;
        emit_lo_bwd(_mm512_loadu_si512(m7_peel + end_p));
      }
    }
  }

  if constexpr (kKind == 3 && kHasLoNt) {
    const __m512i m007f = _mm512_set1_epi16(0x007F);
    const __m512i mul14 = _mm512_set1_epi32(0x40000001);
    const __m512i m_lo28 = _mm512_set1_epi64(0x0FFFFFFFLL);
    const __m512i pack_idx = _mm512_set_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,
        62, 61, 60, 59, 58, 57, 56,
        54, 53, 52, 51, 50, 49, 48,
        46, 45, 44, 43, 42, 41, 40,
        38, 37, 36, 35, 34, 33, 32,
        30, 29, 28, 27, 26, 25, 24,
        22, 21, 20, 19, 18, 17, 16,
        14, 13, 12, 11, 10, 9, 8,
        6, 5, 4, 3, 2, 1, 0);
    auto pack7b_reg =
        [&](__m512i x) __attribute__((always_inline,
                                      target("avx512f,avx512bw,avx512vl,avx512vbmi"))) noexcept
        -> __m512i {
      const __m512i p16 = _mm512_ternarylogic_epi32(x, _mm512_srli_epi16(x, 1), m007f, 0xE4);
      const __m512i p32 = _mm512_madd_epi16(p16, mul14);
      const __m512i p64 = _mm512_ternarylogic_epi64(p32, _mm512_srli_epi64(p32, 4), m_lo28, 0xE4);
      return _mm512_permutexvar_epi8(pack_idx, p64);
    };
    for (; off >= 512U; off -= 512U) {
      const std::size_t base = off - 512U;
      // Micro-pass 1: read src once, extract signs + raw exp8 -> val_stg[512], and pack/align
      // 8x56 B -> 7x64 B purely in ZMM registers via valignq (zero m7_stg, zero STLF stalls).
      auto mp1_blk =
          [&](std::size_t k)
              __attribute__((always_inline,
                             target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) noexcept
          -> __m512i {
        const std::size_t idx = base + k * 64U;
        const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);
        const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);
        const __m512i lo = _mm512_permutex2var_epi8(v0, idx_even, v1);
        const std::uint64_t sm =
            static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v0, zero))) |
            (static_cast<std::uint64_t>(
                 static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(v1, zero)))
             << 32U);
        any_neg |= sm;
        all_neg &= sm;
        std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
        const __m512i raw_val = _mm512_permutex2var_epi8(_mm512_srli_epi16(v0, 7), idx_even,
                                                         _mm512_srli_epi16(v1, 7));
        _mm512_store_si512(val_stg + k * 64U, raw_val);
        return pack7b_reg(_mm512_and_si512(lo, m7f));
      };
      const __m512i c7 = mp1_blk(7U);
      const __m512i c6 = mp1_blk(6U);
      emit_lo_bwd(_mm512_alignr_epi64(c7, _mm512_alignr_epi64(c6, c6, 7), 7));
      const __m512i c5 = mp1_blk(5U);
      emit_lo_bwd(_mm512_alignr_epi64(c6, _mm512_alignr_epi64(c5, c5, 7), 6));
      const __m512i c4 = mp1_blk(4U);
      emit_lo_bwd(_mm512_alignr_epi64(c5, _mm512_alignr_epi64(c4, c4, 7), 5));
      const __m512i c3 = mp1_blk(3U);
      emit_lo_bwd(_mm512_alignr_epi64(c4, _mm512_alignr_epi64(c3, c3, 7), 4));
      const __m512i c2 = mp1_blk(2U);
      emit_lo_bwd(_mm512_alignr_epi64(c3, _mm512_alignr_epi64(c2, c2, 7), 3));
      const __m512i c1 = mp1_blk(1U);
      emit_lo_bwd(_mm512_alignr_epi64(c2, _mm512_alignr_epi64(c1, c1, 7), 2));
      const __m512i c0 = mp1_blk(0U);
      emit_lo_bwd(_mm512_alignr_epi64(c1, _mm512_alignr_epi64(c0, c0, 7), 1));
      // Micro-pass 2: branchless register-resident enc_sym_lut[0..255] + backward escape emit.
      const __m512i lut0_l = _mm512_loadu_si512(enc_sym_lut);
      const __m512i lut1_l = _mm512_loadu_si512(enc_sym_lut + 64U);
      const __m512i lut2_l = _mm512_loadu_si512(enc_sym_lut + 128U);
      const __m512i lut3_l = _mm512_loadu_si512(enc_sym_lut + 192U);
      for (std::size_t k = 8U; k-- > 0U;) {
        const __m512i raw_val = _mm512_load_si512(val_stg + k * 64U);
        const __m512i r_lo = _mm512_permutex2var_epi8(lut0_l, raw_val, lut1_l);
        const __m512i r_hi = _mm512_permutex2var_epi8(lut2_l, raw_val, lut3_l);
        const __m512i sym = _mm512_mask_blend_epi8(_mm512_movepi8_mask(raw_val), r_lo, r_hi);
        if (__builtin_expect(!rans7_emit_esc_bwd_avx512(true, sym, raw_val, m7f, c63, esc_ptr,
                                                        esc_out),
                             0)) {
          return false;
        }
        _mm512_store_si512(val_stg + k * 64U, sym);
      }
      // Micro-pass 3: 4x 2-lane rANS7 steps straight out of L1-resident val_stg[512].
      for (std::size_t p = 4U; p-- > 0U;) {
        if (__builtin_expect(ptr < rans_min, 0)) {
          return false;
        }
        const __m512i sy23 = _mm512_load_si512(val_stg + (p * 2U + 1U) * 64U);
        const __m512i sy01 = _mm512_load_si512(val_stg + (p * 2U) * 64U);
        rans7_step128(sy23, sy01);
      }
    }
  } else if constexpr (kKind == 0 && kHasLoNt) {
    if (has_p1_nt && off >= 512U) {
      for (; off >= 512U; off -= 512U) {
        if (__builtin_expect(static_cast<std::size_t>(esc_ptr - esc_out) < 512U ||
                                 ptr < rans_min ||
                                 static_cast<std::size_t>(ptr - rans_min) < 512U,
                             0)) {
          break;
        }
        const std::size_t base = off - 512U;
        for (std::size_t k = 8U; k-- > 0U;) {
          const std::size_t idx = base + k * 64U;
          const __m512i v0 = _mm512_loadu_si512(src + idx * 4U);
          const __m512i v1 = _mm512_loadu_si512(src + idx * 4U + 64U);
          const __m512i v2 = _mm512_loadu_si512(src + idx * 4U + 128U);
          const __m512i v3 = _mm512_loadu_si512(src + idx * 4U + 192U);
          emit_lo_bwd(_mm512_permutex2var_epi16(v2, idx_lo0, v3));
          emit_lo_bwd(_mm512_permutex2var_epi16(v0, idx_lo0, v1));
          const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);
          const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);
          emit_p1_bwd(_mm512_permutex2var_epi8(h0, idx_even, h1));
          const __m512i b3 = _mm512_permutex2var_epi8(h0, idx_odd, h1);
          const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(b3));
          any_neg |= sm;
          all_neg &= sm;
          std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
          _mm512_store_si512(val_stg + k * 64U, _mm512_and_si512(b3, m7f));
        }
        // Micro-pass 2: 1-register shifted LUT + backward escape emit (eliminates 38-ZMM spills).
        for (std::size_t k = 8U; k-- > 0U;) {
          const __m512i raw_val = _mm512_load_si512(val_stg + k * 64U);
          const __m512i sym = _mm512_permutexvar_epi8(
              _mm512_min_epu8(_mm512_sub_epi8(raw_val, v_base), c63), lut0);
          rans7_emit_esc_bwd_unchecked_avx512(true, sym, raw_val, m7f, c63, esc_ptr);
          _mm512_store_si512(val_stg + k * 64U, sym);
        }
        // Micro-pass 3: 4x 4-way rANS7 steps from L1-resident val_stg[512].
        for (std::size_t p = 4U; p-- > 0U;) {
          const __m512i sy23 = _mm512_load_si512(val_stg + (p * 2U + 1U) * 64U);
          const __m512i sy01 = _mm512_load_si512(val_stg + (p * 2U) * 64U);
          rans7_step128(sy23, sy01);
        }
      }
    }
    for (; off >= 128U; off -= 128U) {
      if (__builtin_expect(ptr < rans_min, 0)) {
        return false;
      }
      const __m512i sy23 = process_block64(off - 64U, nullptr);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      const __m512i sy01 = process_block64(off - 128U, nullptr);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      rans7_step128(sy23, sy01);
    }
  } else if constexpr (kKind == 4 && kHasLoNt) {
    if (has_p1_nt && off >= 512U && (off & 511U) == 0U) {
      const __m512i m03 = _mm512_set1_epi8(0x03);
      const __m512i m1f = _mm512_set1_epi8(0x1F);
      auto mp1_se5 =
          [&](std::size_t base, std::size_t k)
              __attribute__((always_inline,
                             target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) noexcept
          -> __m128i {
        const std::size_t idx = base + k * 64U;
        const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);
        const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);
        emit_lo_bwd(_mm512_permutex2var_epi8(v0, idx_even, v1));
        const __m512i h = _mm512_permutex2var_epi8(v0, idx_odd, v1);
        const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
        any_neg |= sm;
        all_neg &= sm;
        std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
        _mm512_store_si512(val_stg + k * 64U, _mm512_and_si512(_mm512_srli_epi16(h, 2), m1f));
        return pack2b_avx512(_mm512_and_si512(h, m03));
      };
      for (; off >= 512U; off -= 512U) {
        if (__builtin_expect(static_cast<std::size_t>(esc_ptr - esc_out) < 512U ||
                                 ptr < rans_min ||
                                 static_cast<std::size_t>(ptr - rans_min) < 512U,
                             0)) {
          break;
        }
        const std::size_t base = off - 512U;
        const __m128i m7 = mp1_se5(base, 7U);
        const __m128i m6 = mp1_se5(base, 6U);
        const __m128i m5 = mp1_se5(base, 5U);
        const __m128i m4 = mp1_se5(base, 4U);
        __m512i m2_hi = _mm512_castsi128_si512(m4);
        m2_hi = _mm512_inserti32x4(m2_hi, m5, 1);
        m2_hi = _mm512_inserti32x4(m2_hi, m6, 2);
        m2_hi = _mm512_inserti32x4(m2_hi, m7, 3);
        emit_p1_bwd(m2_hi);
        const __m128i m3 = mp1_se5(base, 3U);
        const __m128i m2 = mp1_se5(base, 2U);
        const __m128i m1v = mp1_se5(base, 1U);
        const __m128i m0v = mp1_se5(base, 0U);
        __m512i m2_lo = _mm512_castsi128_si512(m0v);
        m2_lo = _mm512_inserti32x4(m2_lo, m1v, 1);
        m2_lo = _mm512_inserti32x4(m2_lo, m2, 2);
        m2_lo = _mm512_inserti32x4(m2_lo, m3, 3);
        emit_p1_bwd(m2_lo);
        for (std::size_t k = 8U; k-- > 0U;) {
          const __m512i raw_val = _mm512_load_si512(val_stg + k * 64U);
          const __m512i sym = _mm512_permutexvar_epi8(
              _mm512_min_epu8(_mm512_sub_epi8(raw_val, v_base), c63), lut0);
          rans7_emit_esc_bwd_unchecked_avx512(true, sym, raw_val, m7f, c63, esc_ptr);
          _mm512_store_si512(val_stg + k * 64U, sym);
        }
        for (std::size_t p = 4U; p-- > 0U;) {
          const __m512i sy23 = _mm512_load_si512(val_stg + (p * 2U + 1U) * 64U);
          const __m512i sy01 = _mm512_load_si512(val_stg + (p * 2U) * 64U);
          rans7_step128(sy23, sy01);
        }
      }
    }
    for (; off >= 128U; off -= 128U) {
      if (__builtin_expect(ptr < rans_min, 0)) {
        return false;
      }
      const __m512i sy23 = process_block64(off - 64U, nullptr);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      const __m512i sy01 = process_block64(off - 128U, nullptr);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      rans7_step128(sy23, sy01);
    }
  } else if constexpr (kKind == 2 && kHasLoNt) {
    if (has_p1_nt && off >= 512U && (off & 511U) == 0U) {
      const __m512i m007f = _mm512_set1_epi16(0x007F);
      const __m512i mul14 = _mm512_set1_epi32(0x40000001);
      const __m512i m_lo28 = _mm512_set1_epi64(0x0FFFFFFFLL);
      const __m512i pack_idx = _mm512_set_epi8(
          0, 0, 0, 0, 0, 0, 0, 0,
          62, 61, 60, 59, 58, 57, 56,
          54, 53, 52, 51, 50, 49, 48,
          46, 45, 44, 43, 42, 41, 40,
          38, 37, 36, 35, 34, 33, 32,
          30, 29, 28, 27, 26, 25, 24,
          22, 21, 20, 19, 18, 17, 16,
          14, 13, 12, 11, 10, 9, 8,
          6, 5, 4, 3, 2, 1, 0);
      auto pack7b_reg =
          [&](__m512i x) __attribute__((always_inline,
                                        target("avx512f,avx512bw,avx512vl,avx512vbmi"))) noexcept
          -> __m512i {
        const __m512i p16 = _mm512_ternarylogic_epi32(x, _mm512_srli_epi16(x, 1), m007f, 0xE4);
        const __m512i p32 = _mm512_madd_epi16(p16, mul14);
        const __m512i p64 = _mm512_ternarylogic_epi64(p32, _mm512_srli_epi64(p32, 4), m_lo28, 0xE4);
        return _mm512_permutexvar_epi8(pack_idx, p64);
      };
      for (; off >= 512U; off -= 512U) {
        const std::size_t base = off - 512U;
        auto mp1_blk2 =
            [&](std::size_t k)
                __attribute__((always_inline,
                               target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) noexcept
            -> __m512i {
          const std::size_t idx = base + k * 64U;
          const __m512i v0 = _mm512_loadu_si512(src + idx * 4U);
          const __m512i v1 = _mm512_loadu_si512(src + idx * 4U + 64U);
          const __m512i v2 = _mm512_loadu_si512(src + idx * 4U + 128U);
          const __m512i v3 = _mm512_loadu_si512(src + idx * 4U + 192U);
          emit_lo_bwd(_mm512_permutex2var_epi16(v2, idx_lo0, v3));
          emit_lo_bwd(_mm512_permutex2var_epi16(v0, idx_lo0, v1));
          const __m512i h0 = _mm512_permutex2var_epi16(v0, idx_hi16, v1);
          const __m512i h1 = _mm512_permutex2var_epi16(v2, idx_hi16, v3);
          const __m512i b2 = _mm512_permutex2var_epi8(h0, idx_even, h1);
          const std::uint64_t sm =
              static_cast<std::uint64_t>(
                  static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h0, zero))) |
              (static_cast<std::uint64_t>(
                   static_cast<std::uint32_t>(_mm512_cmplt_epi16_mask(h1, zero)))
               << 32U);
          any_neg |= sm;
          all_neg &= sm;
          std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
          const __m512i raw_val = _mm512_permutex2var_epi8(_mm512_srli_epi16(h0, 7), idx_even,
                                                           _mm512_srli_epi16(h1, 7));
          _mm512_store_si512(val_stg + k * 64U, raw_val);
          return pack7b_reg(_mm512_and_si512(b2, m7f));
        };
        const __m512i c7 = mp1_blk2(7U);
        const __m512i c6 = mp1_blk2(6U);
        emit_p1_bwd(_mm512_alignr_epi64(c7, _mm512_alignr_epi64(c6, c6, 7), 7));
        const __m512i c5 = mp1_blk2(5U);
        emit_p1_bwd(_mm512_alignr_epi64(c6, _mm512_alignr_epi64(c5, c5, 7), 6));
        const __m512i c4 = mp1_blk2(4U);
        emit_p1_bwd(_mm512_alignr_epi64(c5, _mm512_alignr_epi64(c4, c4, 7), 5));
        const __m512i c3 = mp1_blk2(3U);
        emit_p1_bwd(_mm512_alignr_epi64(c4, _mm512_alignr_epi64(c3, c3, 7), 4));
        const __m512i c2 = mp1_blk2(2U);
        emit_p1_bwd(_mm512_alignr_epi64(c3, _mm512_alignr_epi64(c2, c2, 7), 3));
        const __m512i c1 = mp1_blk2(1U);
        emit_p1_bwd(_mm512_alignr_epi64(c2, _mm512_alignr_epi64(c1, c1, 7), 2));
        const __m512i c0 = mp1_blk2(0U);
        emit_p1_bwd(_mm512_alignr_epi64(c1, _mm512_alignr_epi64(c0, c0, 7), 1));
        for (std::size_t k = 8U; k-- > 0U;) {
          const __m512i raw_val = _mm512_load_si512(val_stg + k * 64U);
          const __m512i sym = _mm512_permutexvar_epi8(
              _mm512_min_epu8(_mm512_sub_epi8(raw_val, v_base), c63), lut0);
          if (__builtin_expect(!rans7_emit_esc_bwd_avx512(true, sym, raw_val, m7f, c63, esc_ptr,
                                                          esc_out),
                               0)) {
            return false;
          }
          _mm512_store_si512(val_stg + k * 64U, sym);
        }
        for (std::size_t p = 4U; p-- > 0U;) {
          if (__builtin_expect(ptr < rans_min, 0)) {
            return false;
          }
          const __m512i sy23 = _mm512_load_si512(val_stg + (p * 2U + 1U) * 64U);
          const __m512i sy01 = _mm512_load_si512(val_stg + (p * 2U) * 64U);
          rans7_step128(sy23, sy01);
        }
      }
    } else {
      for (; off >= 128U; off -= 128U) {
        if (__builtin_expect(ptr < rans_min, 0)) {
          return false;
        }
        const __m512i sy23 = process_block64(off - 64U, nullptr);
        if (__builtin_expect(esc_ptr == nullptr, 0)) {
          return false;
        }
        const __m512i sy01 = process_block64(off - 128U, nullptr);
        if (__builtin_expect(esc_ptr == nullptr, 0)) {
          return false;
        }
        rans7_step128(sy23, sy01);
      }
    }
  } else if constexpr (kKind == 1 && kHasLoNt) {
    if (off >= 512U && (off & 511U) == 0U) {
      for (; off >= 512U; off -= 512U) {
        if (__builtin_expect(static_cast<std::size_t>(esc_ptr - esc_out) < 512U ||
                                 ptr < rans_min ||
                                 static_cast<std::size_t>(ptr - rans_min) < 512U,
                             0)) {
          break;
        }
        const std::size_t base = off - 512U;
        for (std::size_t k = 8U; k-- > 0U;) {
          const std::size_t idx = base + k * 64U;
          const __m512i v0 = _mm512_loadu_si512(src + idx * 2U);
          const __m512i v1 = _mm512_loadu_si512(src + idx * 2U + 64U);
          emit_lo_bwd(_mm512_permutex2var_epi8(v0, idx_even, v1));
          const __m512i h = _mm512_permutex2var_epi8(v0, idx_odd, v1);
          const std::uint64_t sm = static_cast<std::uint64_t>(_mm512_movepi8_mask(h));
          any_neg |= sm;
          all_neg &= sm;
          std::memcpy(sgn_out + (idx >> 3U), &sm, 8U);
          _mm512_store_si512(val_stg + k * 64U, _mm512_and_si512(h, m7f));
        }
        for (std::size_t k = 8U; k-- > 0U;) {
          const __m512i raw_val = _mm512_load_si512(val_stg + k * 64U);
          const __m512i sym = _mm512_permutexvar_epi8(
              _mm512_min_epu8(_mm512_sub_epi8(raw_val, v_base), c63), lut0);
          rans7_emit_esc_bwd_unchecked_avx512(true, sym, raw_val, m7f, c63, esc_ptr);
          _mm512_store_si512(val_stg + k * 64U, sym);
        }
        for (std::size_t p = 4U; p-- > 0U;) {
          const __m512i sy23 = _mm512_load_si512(val_stg + (p * 2U + 1U) * 64U);
          const __m512i sy01 = _mm512_load_si512(val_stg + (p * 2U) * 64U);
          rans7_step128(sy23, sy01);
        }
      }
    }
    for (; off >= 128U; off -= 128U) {
      if (__builtin_expect(ptr < rans_min, 0)) {
        return false;
      }
      const __m512i sy23 = process_block64(off - 64U, nullptr);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      const __m512i sy01 = process_block64(off - 128U, nullptr);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      rans7_step128(sy23, sy01);
    }
  } else {
    for (; off >= 128U; off -= 128U) {
      if (__builtin_expect(ptr < rans_min, 0)) {
        return false;
      }
      std::uint8_t* slot_hi = nullptr;
      std::uint8_t* slot_lo = nullptr;
      if constexpr (kKind == 3) {
        slot_hi = p0_out + ((off - 64U) / 64U) * 56U;
        slot_lo = p0_out + ((off - 128U) / 64U) * 56U;
      }
      const __m512i sy23 = process_block64(off - 64U, slot_hi);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      const __m512i sy01 = process_block64(off - 128U, slot_lo);
      if (__builtin_expect(esc_ptr == nullptr, 0)) {
        return false;
      }
      rans7_step128(sy23, sy01);
    }
  }

  if constexpr (kHasLoNt) {
    if constexpr (!kLeadZero) {
      if (!lo_first) {
        _mm512_store_si512(lo_head, lo_next);
      }
      lo_nt->written = (lo_aligned_bytes >= 64U) ? (lo_aligned_bytes - 64U) : 0U;
    } else {
      lo_nt->written = lo_aligned_bytes;
    }
    lo_nt->first = lo_first;
    if constexpr (kKind == 0 || kKind == 2 || kKind == 4) {
      if (has_p1_nt) {
        if constexpr (!kLeadZero) {
          if (!p1_first) {
            _mm512_store_si512(p1_head, p1_next);
          }
          p1_nt->written = (p1_bytes >= 64U) ? (p1_bytes - 64U) : 0U;
        } else {
          p1_nt->written = p1_bytes;
        }
        p1_nt->first = p1_first;
      }
    }
  }
  const std::size_t en = static_cast<std::size_t>(esc_end - esc_ptr);
  if (out_esc_ptr != nullptr) {
    *out_esc_ptr = esc_ptr;
  } else if (esc_out != nullptr && en > 0U) {
    std::memmove(esc_out, esc_ptr, en);
  }
  _mm512_storeu_si512(init_st, st0);
  _mm512_storeu_si512(init_st + 32U, st1);
  _mm512_storeu_si512(init_st + 64U, st2);
  _mm512_storeu_si512(init_st + 96U, st3);
  rans_ptr = ptr;
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  esc_n = en;
  return true;
}

template <int kKind>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
rans7_encode_avx512(const std::uint8_t* __restrict src, std::size_t n_elems, const Rans7Table& t,
                    std::uint8_t* __restrict p0_out, std::uint8_t* __restrict p1_out,
                    std::uint8_t* __restrict sgn_out, std::uint32_t& sign_mode,
                    std::uint16_t init_st[128], std::uint8_t* __restrict rans_buf,
                    std::size_t rans_cap, std::uint8_t*& rans_ptr,
                    std::uint8_t* __restrict esc_out, std::size_t esc_cap, std::size_t& esc_n,
                    ZmmNtStreamer* lo_nt = nullptr,
                    const std::uint8_t* enc_sym_lut = nullptr,
                    std::uint8_t** out_esc_ptr = nullptr,
                    ZmmNtStreamer* p1_nt = nullptr) noexcept {
  alignas(64) std::uint8_t local_lut[256];
  const std::uint8_t* lut_ptr = enc_sym_lut;
  if constexpr (kKind == 3) {
    if (lut_ptr == nullptr) {
      build_rans7_enc_sym_lut(t, local_lut, 256U);
      lut_ptr = local_lut;
    }
  }
  if (lo_nt != nullptr) {
    if (lo_nt->lead == 0U) {
      return rans7_encode_avx512_impl<kKind, true, true>(
          src, n_elems, t, lut_ptr, p0_out, p1_out, sgn_out, sign_mode, init_st, rans_buf,
          rans_cap, rans_ptr, esc_out, esc_cap, esc_n, lo_nt, out_esc_ptr, p1_nt);
    }
    return rans7_encode_avx512_impl<kKind, true, false>(
        src, n_elems, t, lut_ptr, p0_out, p1_out, sgn_out, sign_mode, init_st, rans_buf, rans_cap,
        rans_ptr, esc_out, esc_cap, esc_n, lo_nt, out_esc_ptr, p1_nt);
  }
  return rans7_encode_avx512_impl<kKind, false, false>(
      src, n_elems, t, lut_ptr, p0_out, p1_out, sgn_out, sign_mode, init_st, rans_buf, rans_cap,
      rans_ptr, esc_out, esc_cap, esc_n, nullptr, out_esc_ptr, nullptr);
}

template <int kKind, std::uint32_t kSignMode, bool kNt>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline void
rans7_emit64_avx512(std::size_t idx, __m512i val, const std::uint8_t* __restrict p0_in,
                    const std::uint8_t*& p1_p, const std::uint8_t* __restrict sgn_in,
                    std::uint8_t* __restrict dst, __m512i m80, __m512i m7f, __m512i m01,
                    __m512i p_idx0, __m512i p_idx1) noexcept {
  if constexpr (kKind == 0) {
    __m512i b3 = val;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
      b3 = _mm512_mask_add_epi8(val, static_cast<__mmask64>(sm), val, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      b3 = _mm512_or_si512(val, m80);
    }
    const __m512i x2 = _mm512_loadu_si512(p1_p);
    p1_p += 64U;
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(p0_in + idx * 2U);
    const __m512i l1 = _mm512_loadu_si512(p0_in + idx * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    store512_opt<kNt>(dst + idx * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    store512_opt<kNt>(dst + idx * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    store512_opt<kNt>(dst + idx * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    store512_opt<kNt>(dst + idx * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  } else if constexpr (kKind == 1) {
    __m512i h = val;
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
      h = _mm512_mask_add_epi8(val, static_cast<__mmask64>(sm), val, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(val, m80);
    }
    const __m512i l = _mm512_loadu_si512(p0_in + idx);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + idx * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + idx * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  } else if constexpr (kKind == 2) {
    fp32_exp8_emit_block_avx512<kSignMode, kNt>(idx, val, p1_p, 64U, p0_in, sgn_in, dst, m80, m7f,
                                                m01, p_idx0, p_idx1);
  } else if constexpr (kKind == 4) {
    const __m128i m2b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1_p));
    p1_p += 16U;
    const __m512i m2 = unpack2b_avx512(m2b);
    const __m512i e5_sh = _mm512_and_si512(_mm512_slli_epi16(val, 2), _mm512_set1_epi8(0x7C));
    __m512i h = _mm512_or_si512(e5_sh, m2);
    if constexpr (kSignMode == kSignModeMixed) {
      std::uint64_t sm = 0U;
      std::memcpy(&sm, sgn_in + (idx >> 3U), 8U);
      h = _mm512_mask_add_epi8(h, static_cast<__mmask64>(sm), h, m80);
    } else if constexpr (kSignMode == kSignModeAllNeg) {
      h = _mm512_or_si512(h, m80);
    }
    const __m512i l = _mm512_loadu_si512(p0_in + idx);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    store512_opt<kNt>(dst + idx * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    store512_opt<kNt>(dst + idx * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  } else {
    u16_exp8_emit_block_avx512<kSignMode, kNt>(idx, val, p1_p, 64U, sgn_in, dst, m80, m7f, m01,
                                               p_idx0, p_idx1);
  }
}

template <int kKind, std::uint32_t kSignMode, bool kNt, bool kHasEsc>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
rans7_decode_avx512_impl_t(const std::uint8_t* __restrict p0_in,
                           const std::uint8_t* __restrict p1_in,
                           const std::uint8_t* __restrict sgn_in, const std::uint16_t init_st[128],
                           const std::uint8_t* __restrict rans_in, std::size_t rans_sz,
                           const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                           const Rans7Table& t, std::size_t n_elems,
                           std::uint8_t* __restrict dst) noexcept {
  const __m512i v_base = _mm512_set1_epi8(static_cast<char>(t.base_sym));
  // Pre-bias sym_lut by +base_sym mod 256 (valid non-escape symbols are [0..62], so (63+base_sym)&0xFF is unique).
  const __m512i sl0 = _mm512_add_epi8(_mm512_loadu_si512(t.sym_lut), v_base);
  const __m512i sl1 = _mm512_add_epi8(_mm512_loadu_si512(t.sym_lut + 64U), v_base);
  const __m512i fl0 = _mm512_loadu_si512(t.freq_lut);
  const __m512i fl1 = _mm512_loadu_si512(t.freq_lut + 64U);
  const __m512i ol0 = _mm512_loadu_si512(t.off_lut);
  const __m512i ol1 = _mm512_loadu_si512(t.off_lut + 64U);
  const __m512i c256 = _mm512_set1_epi16(256);
  const __m512i idx_even = _mm512_set_epi8(
      126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
      94, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i c63 = _mm512_set1_epi8(static_cast<char>((63U + t.base_sym) & 0xFFU));
  const __m512i m80 = _mm512_set1_epi8(static_cast<char>(0x80));
  const __m512i m7f = _mm512_set1_epi8(0x7F);
  const __m512i m01 = _mm512_set1_epi8(0x01);
  (void)m7f;
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);

  __m512i st0 = _mm512_loadu_si512(init_st);
  __m512i st1 = _mm512_loadu_si512(init_st + 32U);
  __m512i st2 = _mm512_loadu_si512(init_st + 64U);
  __m512i st3 = _mm512_loadu_si512(init_st + 96U);
  const std::uint8_t* p = rans_in;
  const std::uint8_t* const p_end = rans_in + rans_sz;
  const std::uint8_t* escp = esc_in;
  std::size_t en = 0U;
  const std::uint8_t* p1_p = p1_in;
  std::size_t i = 0U;
  __mmask64 bad_esc = 0U;
  (void)bad_esc;

  // Fast AVX-512 decode across ALL 3 phases (main zero-copy -> padded tiny-esc tail ->
  // padded final <= 128B rans/esc tail) so valid streams execute ~99.6%-100% in AVX-512.
#define MF_RANS7_DEC_BODY(IDX_BASE, EP_VAR, P_VAR, M7_REM_A, M7_REM_B)                        \
  do {                                                                                        \
    const __m512i raw_p_pre = _mm512_loadu_si512(P_VAR);                                      \
    /* VPERMT2B reads only index bits [6:0]; bit 7 is ignored in hardware (no vpand). */      \
    const __m512i slot01 = _mm512_permutex2var_epi8(st0, idx_even, st1);                      \
    const __m512i slot23 = _mm512_permutex2var_epi8(st2, idx_even, st3);                      \
    const __m512i freq01 = _mm512_permutex2var_epi8(fl0, slot01, fl1);                        \
    const __m512i freq23 = _mm512_permutex2var_epi8(fl0, slot23, fl1);                        \
    const __m512i off01 = _mm512_permutex2var_epi8(ol0, slot01, ol1);                         \
    const __m512i off23 = _mm512_permutex2var_epi8(ol0, slot23, ol1);                         \
    const __m512i f0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(freq01));                  \
    const __m512i f1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(freq01, 1));            \
    const __m512i f2 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(freq23));                  \
    const __m512i f3 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(freq23, 1));            \
    const __m512i o0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(off01));                   \
    const __m512i o1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(off01, 1));             \
    const __m512i o2 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(off23));                   \
    const __m512i o3 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(off23, 1));             \
    st0 = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_srli_epi16(st0, 7), f0), o0);            \
    st1 = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_srli_epi16(st1, 7), f1), o1);            \
    st2 = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_srli_epi16(st2, 7), f2), o2);            \
    st3 = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_srli_epi16(st3, 7), f3), o3);            \
    const __mmask32 nd0 = _mm512_cmplt_epu16_mask(st0, c256);                                 \
    const __mmask32 nd1 = _mm512_cmplt_epu16_mask(st1, c256);                                 \
    const __mmask32 nd2 = _mm512_cmplt_epu16_mask(st2, c256);                                 \
    const __mmask32 nd3 = _mm512_cmplt_epu16_mask(st3, c256);                                 \
    const __mmask64 nd01 =                                                                    \
        static_cast<__mmask64>(nd0) | (static_cast<__mmask64>(nd1) << 32U);                   \
    const __mmask64 nd23 =                                                                    \
        static_cast<__mmask64>(nd2) | (static_cast<__mmask64>(nd3) << 32U);                   \
    const unsigned c01 = static_cast<unsigned>(__builtin_popcountll(nd01));                   \
    const unsigned c23 = static_cast<unsigned>(__builtin_popcountll(nd23));                   \
    const __m512i raw1 = _mm512_loadu_si512((P_VAR) + c01);                                   \
    (P_VAR) += c01 + c23;                                                                     \
    const __m512i nb01 = _mm512_maskz_expand_epi8(nd01, raw_p_pre);                           \
    const __m512i nb23 = _mm512_maskz_expand_epi8(nd23, raw1);                                \
    st0 = _mm512_mask_add_epi16(                                                              \
        st0, nd0, _mm512_slli_epi16(st0, 8),                                                  \
        _mm512_cvtepu8_epi16(_mm512_castsi512_si256(nb01)));                                  \
    st1 = _mm512_mask_add_epi16(                                                              \
        st1, nd1, _mm512_slli_epi16(st1, 8),                                                  \
        _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(nb01, 1)));                            \
    st2 = _mm512_mask_add_epi16(                                                              \
        st2, nd2, _mm512_slli_epi16(st2, 8),                                                  \
        _mm512_cvtepu8_epi16(_mm512_castsi512_si256(nb23)));                                  \
    st3 = _mm512_mask_add_epi16(                                                              \
        st3, nd3, _mm512_slli_epi16(st3, 8),                                                  \
        _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(nb23, 1)));                            \
    __m512i val_a = _mm512_permutex2var_epi8(sl0, slot01, sl1);                               \
    __m512i val_b = _mm512_permutex2var_epi8(sl0, slot23, sl1);                               \
    if constexpr (kHasEsc) {                                                                  \
      const __m512i ea_raw = _mm512_loadu_si512((EP_VAR));                                    \
      const __mmask64 me_a = _mm512_cmpeq_epi8_mask(val_a, c63);                              \
      const __mmask64 me_b = _mm512_cmpeq_epi8_mask(val_b, c63);                              \
      const std::size_t ce_a = static_cast<std::size_t>(__builtin_popcountll(me_a));          \
      const __m512i eb_raw = _mm512_loadu_si512((EP_VAR) + ce_a);                             \
      (EP_VAR) += ce_a + static_cast<std::size_t>(__builtin_popcountll(me_b));                \
      val_a = _mm512_mask_expand_epi8(val_a, me_a, ea_raw);                                   \
      val_b = _mm512_mask_expand_epi8(val_b, me_b, eb_raw);                                   \
    } else {                                                                                  \
      bad_esc |= _mm512_cmpeq_epi8_mask(val_a, c63) | _mm512_cmpeq_epi8_mask(val_b, c63);     \
    }                                                                                         \
    if constexpr (kKind == 2) {                                                               \
      fp32_exp8_emit_block_avx512<kSignMode, kNt>((IDX_BASE), val_a, p1_p, (M7_REM_A), p0_in, \
                                                  sgn_in, dst, m80, m7f, m01, p_idx0, p_idx1);\
      fp32_exp8_emit_block_avx512<kSignMode, kNt>((IDX_BASE) + 64U, val_b, p1_p, (M7_REM_B),  \
                                                  p0_in, sgn_in, dst, m80, m7f, m01, p_idx0,  \
                                                  p_idx1);                                    \
    } else if constexpr (kKind == 3) {                                                        \
      u16_exp8_emit_block_avx512<kSignMode, kNt>((IDX_BASE), val_a, p1_p, (M7_REM_A), sgn_in, \
                                                 dst, m80, m7f, m01, p_idx0, p_idx1);         \
      u16_exp8_emit_block_avx512<kSignMode, kNt>((IDX_BASE) + 64U, val_b, p1_p, (M7_REM_B),   \
                                                 sgn_in, dst, m80, m7f, m01, p_idx0, p_idx1); \
    } else {                                                                                  \
      rans7_emit64_avx512<kKind, kSignMode, kNt>((IDX_BASE), val_a, p0_in, p1_p, sgn_in, dst, \
                                                 m80, m7f, m01, p_idx0, p_idx1);              \
      rans7_emit64_avx512<kKind, kSignMode, kNt>((IDX_BASE) + 64U, val_b, p0_in, p1_p,        \
                                                 sgn_in, dst, m80, m7f, m01, p_idx0, p_idx1); \
    }                                                                                         \
  } while (0)

  const std::size_t m7_limit =
      (kKind == 2 || kKind == 3) && n_elems >= 256U ? (n_elems - 128U) : n_elems;
  // Phase A: zero-copy hot loop (2x unrolled while >= 256B remain, then 1x down to 128B).
  // When 0 < esc_total < 128, copy once into zero-padded esc_pad_small[384] so Phase A stays 2x unrolled.
  if constexpr (kHasEsc) {
    alignas(64) std::uint8_t esc_pad_small[384];
    const bool use_pad = (esc_total < 128U);
    if (use_pad) {
      if (esc_total > 0U) {
        std::memcpy(esc_pad_small, esc_in, esc_total);
      }
      std::memset(esc_pad_small + esc_total, 0, sizeof(esc_pad_small) - esc_total);
    }
    const std::uint8_t* const ep_base = use_pad ? esc_pad_small : esc_in;
    const std::uint8_t* ep = ep_base;
    const std::uint8_t* const ep_lim = ep_base + (use_pad ? esc_total : (esc_total - 128U));
    const std::uint8_t* const ep_lim2 =
        use_pad ? ep_lim : ((esc_total >= 256U) ? (esc_in + esc_total - 256U) : ep_base);
    if (rans_sz >= 128U) {
      const std::uint8_t* const p_safe = p_end - 128U;
      if (rans_sz >= 256U && (use_pad || esc_total >= 256U)) {
        const std::uint8_t* const p_safe2 = p_end - 256U;
        for (; i + 256U <= m7_limit && p <= p_safe2 && ep <= ep_lim2; i += 256U) {
          MF_RANS7_DEC_BODY(i, ep, p, 64U, 64U);
          MF_RANS7_DEC_BODY(i + 128U, ep, p, 64U, 64U);
        }
      }
      for (; i + 128U <= m7_limit && p <= p_safe && ep <= ep_lim; i += 128U) {
        MF_RANS7_DEC_BODY(i, ep, p, 64U, 64U);
      }
      en = static_cast<std::size_t>(ep - ep_base);
      if (en > esc_total) return false;
      escp = esc_in + en;
    }
  } else if (rans_sz >= 128U) {
    const std::uint8_t* const p_safe = p_end - 128U;
    if (rans_sz >= 256U) {
      const std::uint8_t* const p_safe2 = p_end - 256U;
      for (; i + 256U <= m7_limit && p <= p_safe2; i += 256U) {
        MF_RANS7_DEC_BODY(i, escp, p, 64U, 64U);
        MF_RANS7_DEC_BODY(i + 128U, escp, p, 64U, 64U);
      }
    }
    for (; i + 128U <= m7_limit && p <= p_safe; i += 128U) {
      MF_RANS7_DEC_BODY(i, escp, p, 64U, 64U);
    }
    if (__builtin_expect(bad_esc != 0U, 0)) return false;
  }
  // Phase B: continue zero-copy on rans_in with padded esc_pad[256] once rem_esc < 128B.
  if constexpr (kHasEsc) {
    if (i + 128U <= m7_limit && static_cast<std::size_t>(p_end - p) >= 128U &&
        (esc_total - en) < 128U) {
      const std::size_t rem_esc = esc_total - en;
      alignas(64) std::uint8_t esc_pad[256]{};
      if (rem_esc > 0U) {
        std::memcpy(esc_pad, esc_in + en, rem_esc);
      }
      const std::uint8_t* ep = esc_pad;
      const std::uint8_t* const ep_lim = esc_pad + rem_esc;
      const std::uint8_t* const p_safe = p_end - 128U;
      for (; i + 128U <= m7_limit && p <= p_safe && ep <= ep_lim; i += 128U) {
        MF_RANS7_DEC_BODY(i, ep, p, 64U, 64U);
      }
      const std::size_t used_esc = static_cast<std::size_t>(ep - esc_pad);
      if (used_esc > rem_esc) return false;
      en += used_esc;
    }
  }
  // Phase C: drain final <= 128B of rans_in and <= 128B of esc_in in pure AVX-512 (zero scalar).
  if (i + 128U <= n_elems && static_cast<std::size_t>(p_end - p) <= 128U &&
      (!kHasEsc || (esc_total - en) <= 128U)) {
    const std::size_t rem_rans = static_cast<std::size_t>(p_end - p);
    const std::size_t rem_esc = kHasEsc ? (esc_total - en) : 0U;
    alignas(64) std::uint8_t rans_pad[256]{};
    alignas(64) std::uint8_t esc_pad[256]{};
    if (rem_rans > 0U) {
      std::memcpy(rans_pad, p, rem_rans);
    }
    if constexpr (kHasEsc) {
      if (rem_esc > 0U) {
        std::memcpy(esc_pad, esc_in + en, rem_esc);
      }
    }
    const std::uint8_t* pp = rans_pad;
    const std::uint8_t* const pp_lim = rans_pad + rem_rans;
    const std::uint8_t* ep = esc_pad;
    const std::uint8_t* const ep_lim = esc_pad + rem_esc;
    for (; i + 128U <= n_elems && pp <= pp_lim && (!kHasEsc || ep <= ep_lim); i += 128U) {
      const std::size_t m7_a = ((n_elems - i) / 64U) * 56U;
      const std::size_t m7_b = ((n_elems - (i + 64U)) / 64U) * 56U;
      MF_RANS7_DEC_BODY(i, ep, pp, m7_a, m7_b);
    }
    const std::size_t used_rans = static_cast<std::size_t>(pp - rans_pad);
    const std::size_t used_esc = kHasEsc ? static_cast<std::size_t>(ep - esc_pad) : 0U;
    if (used_rans > rem_rans || (kHasEsc && used_esc > rem_esc)) return false;
    if constexpr (!kHasEsc) {
      if (__builtin_expect(bad_esc != 0U, 0)) return false;
    }
    p += used_rans;
    if constexpr (kHasEsc) {
      en += used_esc;
    }
  }
#undef MF_RANS7_DEC_BODY

  // Exact bounds-checked tail for final <= 128..256 elements (typically 1-2 iters).
  std::uint16_t st_arr[128];
  _mm512_storeu_si512(st_arr, st0);
  _mm512_storeu_si512(st_arr + 32U, st1);
  _mm512_storeu_si512(st_arr + 64U, st2);
  _mm512_storeu_si512(st_arr + 96U, st3);
  for (; i + 128U <= n_elems; i += 128U) {
    alignas(64) std::uint8_t ae[128];
    if (!rans7_dec_4x_step_scalar(st_arr, p, p_end, esc_in, esc_total, en, t, ae)) {
      return false;
    }
    for (std::size_t h = 0U; h < 2U; ++h) {
      const std::size_t idx = i + h * 64U;
      const __m512i val = _mm512_load_si512(ae + h * 64U);
      if constexpr (kKind == 2) {
        fp32_exp8_emit_block_avx512<kSignMode, kNt>(
            idx, val, p1_p, ((n_elems - idx) / 64U) * 56U, p0_in, sgn_in, dst, m80, m7f, m01,
            p_idx0, p_idx1);
      } else if constexpr (kKind == 3) {
        u16_exp8_emit_block_avx512<kSignMode, kNt>(
            idx, val, p1_p, ((n_elems - idx) / 64U) * 56U, sgn_in, dst, m80, m7f, m01, p_idx0,
            p_idx1);
      } else {
        rans7_emit64_avx512<kKind, kSignMode, kNt>(idx, val, p0_in, p1_p, sgn_in, dst, m80, m7f,
                                                   m01, p_idx0, p_idx1);
      }
    }
  }
  return p == p_end && en == esc_total;
}

template <int kKind, std::uint32_t kSignMode, bool kNt>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2"))) inline bool
rans7_decode_avx512_impl(const std::uint8_t* __restrict p0_in, const std::uint8_t* __restrict p1_in,
                         const std::uint8_t* __restrict sgn_in, const std::uint16_t init_st[128],
                         const std::uint8_t* __restrict rans_in, std::size_t rans_sz,
                         const std::uint8_t* __restrict esc_in, std::size_t esc_total,
                         const Rans7Table& t, std::size_t n_elems,
                         std::uint8_t* __restrict dst) noexcept {
  for (std::size_t k = 0U; k < 128U; ++k) {
    if (init_st[k] < 256U) return false;
  }
  if (esc_total == 0U) {
    return rans7_decode_avx512_impl_t<kKind, kSignMode, kNt, false>(
        p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, 0U, t, n_elems, dst);
  }
  return rans7_decode_avx512_impl_t<kKind, kSignMode, kNt, true>(
      p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t, n_elems, dst);
}
#endif

template <int kKind>
inline bool rans7_encode(const std::uint8_t* src, std::size_t n_elems, const Rans7Table& t,
                         std::uint8_t* p0_out, std::uint8_t* p1_out, std::uint8_t* sgn_out,
                         std::uint32_t& sign_mode, std::uint16_t init_st[128],
                         std::uint8_t* rans_buf, std::size_t rans_cap, std::uint8_t*& rans_ptr,
                         std::uint8_t* esc_out, std::size_t esc_cap, std::size_t& esc_n) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_rans7_simd()) {
    return rans7_encode_avx512<kKind>(src, n_elems, t, p0_out, p1_out, sgn_out, sign_mode, init_st,
                                      rans_buf, rans_cap, rans_ptr, esc_out, esc_cap, esc_n,
                                      nullptr);
  }
#endif
  alignas(64) std::uint8_t sym_buf[kChunkBytes / 2U];
  std::uint8_t* p1_cur = p1_out;
  std::size_t en = 0U;
  std::uint64_t any_neg = 0U;
  std::uint64_t all_neg = ~UINT64_C(0);
  for (std::size_t i = 0U; i < n_elems; i += 64U) {
    std::uint8_t m7[64]{};
    std::uint64_t sm = 0U;
    for (std::size_t k = 0U; k < 64U; ++k) {
      std::uint8_t raw_val = 0U;
      if constexpr (kKind == 0 || kKind == 2) {
        const std::uint8_t* sp = src + (i + k) * 4U;
        p0_out[(i + k) * 2U] = sp[0];
        p0_out[(i + k) * 2U + 1U] = sp[1];
        if ((sp[3] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
        if constexpr (kKind == 0) {
          p1_cur[k] = sp[2];
          raw_val = static_cast<std::uint8_t>(sp[3] & 0x7FU);
        } else {
          m7[k] = static_cast<std::uint8_t>(sp[2] & 0x7FU);
          raw_val = static_cast<std::uint8_t>(((sp[3] & 0x7FU) << 1U) | (sp[2] >> 7U));
        }
      } else {
        const std::uint8_t* sp = src + (i + k) * 2U;
        if ((sp[1] & 0x80U) != 0U) sm |= UINT64_C(1) << k;
        if constexpr (kKind == 1) {
          p0_out[i + k] = sp[0];
          raw_val = static_cast<std::uint8_t>(sp[1] & 0x7FU);
        } else if constexpr (kKind == 4) {
          p0_out[i + k] = sp[0];
          const std::size_t m2_idx = (i + k) >> 2U;
          const unsigned shift = static_cast<unsigned>(((i + k) & 3U) * 2U);
          if (shift == 0U) p1_out[m2_idx] = 0U;
          p1_out[m2_idx] = static_cast<std::uint8_t>(p1_out[m2_idx] | ((sp[1] & 0x03U) << shift));
          raw_val = static_cast<std::uint8_t>((sp[1] >> 2U) & 0x1FU);
        } else {
          m7[k] = static_cast<std::uint8_t>(sp[0] & 0x7FU);
          raw_val = static_cast<std::uint8_t>(((sp[1] & 0x7FU) << 1U) | (sp[0] >> 7U));
        }
      }
      const std::uint8_t shifted = static_cast<std::uint8_t>(raw_val - t.base_sym);
      if (shifted < 63U && t.freq[shifted] > 0U) {
        sym_buf[i + k] = shifted;
      } else {
        if (en >= esc_cap) return false;
        sym_buf[i + k] = kRans7EscSym;
        esc_out[en++] = raw_val;
      }
    }
    any_neg |= sm;
    all_neg &= sm;
    std::memcpy(sgn_out + (i >> 3U), &sm, 8U);
    if constexpr (kKind == 0) {
      p1_cur += 64U;
    } else if constexpr (kKind == 2) {
      pack7b_64_scalar(m7, p1_cur);
      p1_cur += 56U;
    } else if constexpr (kKind == 3) {
      pack7b_64_scalar(m7, p0_out + (i / 64U) * 56U);
    }
  }
  sign_mode = (any_neg == 0U)
                  ? kSignModeAllPos
                  : ((all_neg == ~UINT64_C(0)) ? kSignModeAllNeg : kSignModeMixed);
  esc_n = en;
  return rans7_enc_4x_scalar(sym_buf, n_elems, t, rans_buf, rans_buf + rans_cap - 64U, rans_ptr,
                             init_st);
}

template <int kKind>
[[nodiscard]] inline bool rans7_decode(const std::uint8_t* p0_in, const std::uint8_t* p1_in,
                                       const std::uint8_t* sgn_in, std::uint32_t sign_mode,
                                       const std::uint16_t init_st[128],
                                       const std::uint8_t* rans_in, std::size_t rans_sz,
                                       const std::uint8_t* esc_in, std::size_t esc_total,
                                       const Rans7Table& t, std::size_t n_elems,
                                       std::uint8_t* dst, bool use_nt = false) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_rans7_simd()) {
    if (sign_mode == kSignModeMixed) {
      return use_nt ? rans7_decode_avx512_impl<kKind, kSignModeMixed, true>(
                          p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t,
                          n_elems, dst)
                    : rans7_decode_avx512_impl<kKind, kSignModeMixed, false>(
                          p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t,
                          n_elems, dst);
    }
    if (sign_mode == kSignModeAllPos) {
      return use_nt ? rans7_decode_avx512_impl<kKind, kSignModeAllPos, true>(
                          p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t,
                          n_elems, dst)
                    : rans7_decode_avx512_impl<kKind, kSignModeAllPos, false>(
                          p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t,
                          n_elems, dst);
    }
    return use_nt ? rans7_decode_avx512_impl<kKind, kSignModeAllNeg, true>(
                        p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t,
                        n_elems, dst)
                  : rans7_decode_avx512_impl<kKind, kSignModeAllNeg, false>(
                        p0_in, p1_in, sgn_in, init_st, rans_in, rans_sz, esc_in, esc_total, t,
                        n_elems, dst);
  }
#endif
  (void)use_nt;
  std::uint16_t st[128];
  std::memcpy(st, init_st, sizeof(st));
  for (std::size_t k = 0U; k < 128U; ++k) {
    if (st[k] < 256U) return false;
  }
  const std::uint8_t* p = rans_in;
  const std::uint8_t* const p_end = rans_in + rans_sz;
  const std::uint8_t* p1_p = p1_in;
  std::size_t en = 0U;
  for (std::size_t i = 0U; i < n_elems; i += 128U) {
    std::uint8_t ae[128];
    if (!rans7_dec_4x_step_scalar(st, p, p_end, esc_in, esc_total, en, t, ae)) {
      return false;
    }
    for (std::size_t h = 0U; h < 2U; ++h) {
      const std::size_t base = i + h * 64U;
      std::uint64_t sm = 0U;
      if (sign_mode == kSignModeMixed) std::memcpy(&sm, sgn_in + (base >> 3U), 8U);
      else if (sign_mode == kSignModeAllNeg) sm = ~UINT64_C(0);
      std::uint8_t m7[64]{};
      if constexpr (kKind == 2 || kKind == 3) {
        unpack7b_64_scalar(p1_p, m7);
        p1_p += 56U;
      }
      for (std::size_t k = 0U; k < 64U; ++k) {
        const std::uint8_t sbit = ((sm & (UINT64_C(1) << k)) != 0U) ? 0x80U : 0x00U;
        if constexpr (kKind == 0) {
          std::uint8_t* dp = dst + (base + k) * 4U;
          dp[0] = p0_in[(base + k) * 2U];
          dp[1] = p0_in[(base + k) * 2U + 1U];
          dp[2] = p1_p[k];
          dp[3] = static_cast<std::uint8_t>(ae[h * 64U + k] | sbit);
        } else if constexpr (kKind == 1) {
          std::uint8_t* dp = dst + (base + k) * 2U;
          dp[0] = p0_in[base + k];
          dp[1] = static_cast<std::uint8_t>(ae[h * 64U + k] | sbit);
        } else if constexpr (kKind == 2) {
          const std::uint8_t e8 = ae[h * 64U + k];
          std::uint8_t* dp = dst + (base + k) * 4U;
          dp[0] = p0_in[(base + k) * 2U];
          dp[1] = p0_in[(base + k) * 2U + 1U];
          dp[2] = static_cast<std::uint8_t>(m7[k] | ((e8 & 1U) << 7U));
          dp[3] = static_cast<std::uint8_t>((e8 >> 1U) | sbit);
        } else if constexpr (kKind == 4) {
          const std::uint8_t m2v =
              static_cast<std::uint8_t>((p1_in[(base + k) >> 2U] >> (((base + k) & 3U) * 2U)) & 3U);
          const std::uint8_t e5 = static_cast<std::uint8_t>(ae[h * 64U + k] & 0x1FU);
          std::uint8_t* dp = dst + (base + k) * 2U;
          dp[0] = p0_in[base + k];
          dp[1] = static_cast<std::uint8_t>((e5 << 2U) | m2v | sbit);
        } else {
          const std::uint8_t e8 = ae[h * 64U + k];
          std::uint8_t* dp = dst + (base + k) * 2U;
          dp[0] = static_cast<std::uint8_t>(m7[k] | ((e8 & 1U) << 7U));
          dp[1] = static_cast<std::uint8_t>((e8 >> 1U) | sbit);
        }
      }
      if constexpr (kKind == 0) {
        p1_p += 64U;
      }
    }
  }
  return p == p_end && en == esc_total;
}

}  // namespace detail

// Compresses src[0..raw_bytes) into out_buf[0..out_cap) (4 KiB-aligned O_DIRECT ready).
// v3 speed-first codec:
// - kFp32Huff10 / kU16Huff10 use branchless 5-sym/flush encode + 4-stream interleaved 12-bit
//   3-symbol LUT decode (~3x-3.4x faster than v2, beats Pal4 on both ratio and outliers!).
// - kU16Se5Huff10 splits FP16 into [lo8, m2, se5(6-bit)] -> 0 escapes, 32B table, ~3x faster!
// - kFlagZeroMask stacks exact-zero element elision (AVX-512 compress/expand) when zeros >= 10%
//   (FP32) or >= 14% (U16), jumping AdamW/grad/ReLU savings from ~12-20% to ~38-56%!
[[nodiscard]] inline CompressResult compress(const void* src, std::uint64_t raw_bytes,
                                             std::uint8_t* out_buf, std::size_t out_cap,
                                             bool prefer_fast = true) noexcept {
  CompressResult res{};
  if (src == nullptr || out_buf == nullptr || raw_bytes < kMinCompressBytes ||
      raw_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return res;
  }
  const auto* in = static_cast<const std::uint8_t*>(src);
  const std::size_t n = static_cast<std::size_t>(raw_bytes);
  const std::size_t n_chunks = (n + kChunkBytes - 1U) / kChunkBytes;
  const std::size_t bitmap_bytes = (n_chunks + 7U) / 8U;
  if (n_chunks > std::numeric_limits<std::uint32_t>::max() ||
      out_cap < sizeof(Header) + bitmap_bytes + kPackedLensBytes + kAlign4K) {
    return res;
  }

  // Fast sample probe (< 6 us): collect high-byte & exact-zero distributions for FP32 and U16
  // (plus 6-bit FP16 sign+exp), ignoring all-zero 64 KiB chunks.
  std::array<std::uint32_t, 256> cnt_fp32{};
  std::array<std::uint32_t, 256> cnt_fp32_nz{};
  std::array<std::uint32_t, 256> cnt_u16{};
  std::array<std::uint32_t, 256> cnt_u16_nz{};
  std::array<std::uint32_t, 256> cnt_se5{};
  std::array<std::uint32_t, 256> cnt_se5_nz{};
  std::array<std::uint32_t, 256> cnt_exp_f32{};
  std::array<std::uint32_t, 256> cnt_exp_f32_nz{};
  std::array<std::uint32_t, 256> cnt_exp_u16{};
  std::array<std::uint32_t, 256> cnt_exp_u16_nz{};
  const std::size_t n_u32 = n / 4U;
  const std::size_t sample_u32 = std::min<std::size_t>(n_u32, 4096U);
  std::size_t step_u32 = (sample_u32 > 0U) ? (n_u32 / sample_u32) : 1U;
  if (step_u32 > 4U) {
    if ((step_u32 & 1U) == 0U) --step_u32;
    if ((step_u32 % 3U) == 0U && step_u32 > 3U) step_u32 -= 2U;
  }
  std::uint32_t nz_u32_chunks = 0U;
  std::uint32_t zero_f32 = 0U;
  std::uint32_t zero_u16 = 0U;
  std::size_t last_chunk_off = std::numeric_limits<std::size_t>::max();
  bool last_chunk_zero = false;
  for (std::size_t s = 0U; s < sample_u32; ++s) {
    const std::size_t base = s * step_u32 * 4U;
    const std::size_t chunk_off = base & ~(kChunkBytes - 1U);
    if (chunk_off != last_chunk_off) {
      last_chunk_off = chunk_off;
      last_chunk_zero = detail::is_all_zero_chunk(
          in + chunk_off, std::min<std::size_t>(kChunkBytes, n - chunk_off));
    }
    if (last_chunk_zero) {
      continue;
    }
    ++nz_u32_chunks;
    std::uint32_t w = 0U;
    std::memcpy(&w, in + base, 4U);
    const std::uint8_t b1 = static_cast<std::uint8_t>(w >> 8U);
    const std::uint8_t b3 = static_cast<std::uint8_t>(w >> 24U);
    const std::uint8_t e_lo = static_cast<std::uint8_t>((w >> 7U) & 0xFFU);
    const std::uint8_t e_hi = static_cast<std::uint8_t>((w >> 23U) & 0xFFU);
    ++cnt_fp32[b3];
    ++cnt_u16[b1];
    ++cnt_u16[b3];
    ++cnt_se5[b1 >> 2U];
    ++cnt_se5[b3 >> 2U];
    ++cnt_exp_f32[e_hi];
    ++cnt_exp_u16[e_lo];
    ++cnt_exp_u16[e_hi];
    if (w == 0U) {
      ++zero_f32;
    } else {
      ++cnt_fp32_nz[b3];
      ++cnt_exp_f32_nz[e_hi];
    }
    if ((w & 0xFFFFU) == 0U) {
      ++zero_u16;
    } else {
      ++cnt_u16_nz[b1];
      ++cnt_exp_u16_nz[e_lo];
    }
    if ((w >> 16U) == 0U) {
      ++zero_u16;
    } else {
      ++cnt_u16_nz[b3];
      ++cnt_exp_u16_nz[e_hi];
    }
  }
  // Correct cnt_se5_nz cleanly without cluttering the loop above:
  const std::uint32_t total_u32 = nz_u32_chunks;
  const std::uint32_t total_u16 = nz_u32_chunks * 2U;
  if (zero_u16 > 0U) {
    cnt_se5_nz.fill(0U);
    for (std::size_t s = 0U; s < 256U; ++s) {
      cnt_se5_nz[s >> 2U] += cnt_u16_nz[s];
    }
  } else {
    cnt_se5_nz = cnt_se5;
  }
  const std::uint32_t nz_f32_cnt = total_u32 - zero_f32;
  const std::uint32_t nz_u16_cnt = total_u16 - zero_u16;

  Mode mode = Mode::kRaw;
  bool use_zero_mask = false;
  detail::Rans7Table cached_r7_abs{};
  detail::Rans7Table cached_r7_exp{};
  detail::Rans7Table cached_r7_se5{};
  bool has_cached_r7_abs = false;
  bool has_cached_r7_exp = false;
  bool has_cached_r7_se5 = false;
  if (nz_u32_chunks >= 64U) {
    const double zrate_f32 = static_cast<double>(zero_f32) / static_cast<double>(total_u32);
    const double zrate_u16 = static_cast<double>(zero_u16) / static_cast<double>(total_u16);
    const bool zmask_f32 = (zrate_f32 >= 0.10) && (nz_f32_cnt >= 32U);
    const bool zmask_u16 = (zrate_u16 >= 0.14) && (nz_u16_cnt >= 64U);

    const auto& eff_f32 = zmask_f32 ? cnt_fp32_nz : cnt_fp32;
    const auto& eff_u16 = zmask_u16 ? cnt_u16_nz : cnt_u16;
    const auto& eff_se5 = zmask_u16 ? cnt_se5_nz : cnt_se5;
    const auto& eff_exp_f32 = zmask_f32 ? cnt_exp_f32_nz : cnt_exp_f32;
    const auto& eff_exp_u16 = zmask_u16 ? cnt_exp_u16_nz : cnt_exp_u16;
    const std::uint32_t tot_f32 = zmask_f32 ? nz_f32_cnt : total_u32;
    const std::uint32_t tot_u16 = zmask_u16 ? nz_u16_cnt : total_u16;

    auto top_k_sum = [](const std::uint32_t* sorted, std::size_t m, std::size_t k) noexcept
        -> double {
      const std::size_t lim = std::min<std::size_t>(k, m);
      std::uint64_t s = 0U;
      for (std::size_t j = 0U; j < lim; ++j) s += sorted[j];
      return static_cast<double>(s);
    };
    auto sort_top_nz = [](const std::uint32_t* counts, std::size_t n_syms, std::size_t k,
                          std::uint32_t* out) noexcept -> std::size_t {
      std::size_t m = 0U;
      for (std::size_t j = 0U; j < n_syms; ++j) {
        if (counts[j] != 0U) out[m++] = counts[j];
      }
      const std::size_t take = std::min<std::size_t>(k, m);
      if (take < m) {
        std::partial_sort(out, out + static_cast<std::ptrdiff_t>(take),
                          out + static_cast<std::ptrdiff_t>(m),
                          std::greater<std::uint32_t>{});
      } else if (m > 1U) {
        std::sort(out, out + static_cast<std::ptrdiff_t>(m), std::greater<std::uint32_t>{});
      }
      return take;
    };
    std::array<std::uint32_t, 256> f32_s{}, u16_s{}, se5_s{};
    const std::size_t f32_m = sort_top_nz(eff_f32.data(), 256U, 15U, f32_s.data());
    const std::size_t u16_m = sort_top_nz(eff_u16.data(), 256U, 15U, u16_s.data());
    const std::size_t se5_m = sort_top_nz(eff_se5.data(), 64U, 15U, se5_s.data());
    const double h_fp32 = detail::estimate_entropy_bits(eff_f32, 256U, tot_f32);
    const double h_u16 = detail::estimate_entropy_bits(eff_u16, 256U, tot_u16);
    const double h_se5 = detail::estimate_entropy_bits(eff_se5, 64U, tot_u16);
    const double cov_f32_15 =
        static_cast<double>(top_k_sum(f32_s.data(), f32_m, 15U)) / static_cast<double>(tot_f32);
    const double cov_u16_15 =
        static_cast<double>(top_k_sum(u16_s.data(), u16_m, 15U)) / static_cast<double>(tot_u16);
    const double cov_se5_15 =
        static_cast<double>(top_k_sum(se5_s.data(), se5_m, 15U)) / static_cast<double>(tot_u16);

    const double ratio_fp32 =
        zmask_f32 ? ((1.0 + (1.0 - zrate_f32) * (24.0 + h_fp32)) / 32.0) : ((24.0 + h_fp32) / 32.0);
    const double ratio_u16 =
        zmask_u16 ? ((1.0 + (1.0 - zrate_u16) * (8.0 + h_u16)) / 16.0) : ((8.0 + h_u16) / 16.0);
    const double ratio_se5 =
        zmask_u16 ? ((1.0 + (1.0 - zrate_u16) * (10.0 + h_se5)) / 16.0) : ((10.0 + h_se5) / 16.0);

    // FP16 detection: high byte has ~2 uniform mantissa bits at [1:0] (h_u16 - h_se5 >= 1.60)
    // and doesn't collapse into a 15-entry BF16 palette.
    const bool prefer_se5 = (cov_u16_15 < 0.96) && ((h_u16 - h_se5) >= 1.60);
    const double best_u16_ratio = prefer_se5 ? ratio_se5 : ratio_u16;
    constexpr double kMaxDenseRatio = 0.94;
    const bool has_cas = detail::has_cas_simd();
    const bool has_rans7 = detail::has_rans7_simd();

    auto pick_fp32_fast = [&]() noexcept -> Mode {
      Mode chosen = (cov_f32_15 >= 0.96) ? Mode::kFp32Pal4 : Mode::kFp32Huff10;
      double chosen_b = (cov_f32_15 >= 0.96) ? (4.0 + (1.0 - cov_f32_15) * 8.0) : (h_fp32 + 0.10);
      if (has_cas) {
        std::array<std::uint32_t, 128> abs_f32{}, as{};
        std::array<std::uint32_t, 256> es{};
        std::uint32_t pos = 0U, neg = 0U;
        detail::fold_abs_counts(eff_f32, 256U, 0x80U, abs_f32, pos, neg);
        const bool mixed = (pos > 0U && neg > 0U);
        const double sgn_b = mixed ? 1.0 : 0.0;
        const double inv = 1.0 / static_cast<double>(tot_f32);
        const std::size_t am = sort_top_nz(abs_f32.data(), 128U, 30U, as.data());
        const std::size_t em = sort_top_nz(eff_exp_f32.data(), 256U, 21U, es.data());
        const double p0 = (am > 0U ? as[0] : 0U) * inv;
        const double p1 = (am > 1U ? as[1] : 0U) * inv;
        const double p2 = (am > 2U ? as[2] : 0U) * inv;
        const double p3 = (am > 3U ? as[3] : 0U) * inv;
        const double r0 = std::max(0.0, 1.0 - p0);
        const double r1 = std::max(0.0, r0 - p1);
        const double r2 = std::max(0.0, r1 - p2);
        const double r3 = std::max(0.0, r2 - p3);
        const double cas4_b = sgn_b + 1.0 + r0 + r1 + r2 + r3 * 8.0 + 0.08;
        const double a1 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 1U) * inv);
        const double a3 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 3U) * inv);
        const double a4 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 4U) * inv);
        const double a6 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 6U) * inv);
        const double a7 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 7U) * inv);
        const double a10 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 10U) * inv);
        const double a15 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 15U) * inv);
        const double a18 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 18U) * inv);
        const double a21 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 21U) * inv);
        const double a25 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 25U) * inv);
        const double a30 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 30U) * inv);
        const double s24_b = sgn_b + 2.0 + a3 * 4.0 + a18 * 8.0 + 0.05;
        const double s122_b = sgn_b + 1.0 + a1 * 2.0 + a4 * 2.0 + a7 * 8.0 + 0.05;
        const double s224_b = sgn_b + 2.0 + a3 * 2.0 + a6 * 4.0 + a21 * 8.0 + 0.06;
        const double s324_b = sgn_b + 3.0 + a7 * 2.0 + a10 * 4.0 + a25 * 8.0 + 0.06;
        const double s44_b = sgn_b + 4.0 + a15 * 4.0 + a30 * 8.0 + 0.05;
        const double er0 = std::max(0.0, 1.0 - (em > 0U ? es[0] : 0U) * inv);
        const double er1 = std::max(0.0, er0 - (em > 1U ? es[1] : 0U) * inv);
        const double er2 = std::max(0.0, er1 - (em > 2U ? es[2] : 0U) * inv);
        const double er3 = std::max(0.0, er2 - (em > 3U ? es[3] : 0U) * inv);
        const double e3 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 3U) * inv);
        const double e6 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 6U) * inv);
        const double e19 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 19U) * inv);
        const double e21 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 21U) * inv);
        const double exp8_cas4_b =
            (sgn_b + 1.0 + er0 + er1 + er2 + er3 * 4.0 + e19 * 8.0 + 0.08) - 1.0;
        const double exp8_s224_b = (sgn_b + 2.0 + e3 * 2.0 + e6 * 4.0 + e21 * 8.0 + 0.06) - 1.0;
        const double rans7_abs_b =
            has_rans7 ? detail::estimate_rans7_abs_bits(abs_f32, 128U, tot_f32, mixed, true,
                                                        &cached_r7_abs)
                      : 8.0;
        const double exp8_rans7_b =
            has_rans7 ? (detail::estimate_rans7_bits(eff_exp_f32, 256U, tot_f32, mixed, true,
                                                     &cached_r7_exp) -
                         1.0)
                      : 8.0;
        has_cached_r7_abs = has_rans7 && (rans7_abs_b < 8.0);
        has_cached_r7_exp = has_rans7 && (exp8_rans7_b < 7.0);
        const double pal4_b = 4.0 + (1.0 - cov_f32_15) * 8.0;
        const double best_s = std::min({s224_b, s122_b, s24_b, cas4_b, s324_b, s44_b});
        if (best_s <= pal4_b - 0.12 && best_s <= 6.40) {
          const double best_prev = std::min({s224_b, s122_b, s24_b, cas4_b});
          if (s44_b <= s324_b - 0.08 && s44_b <= best_prev - 0.12) {
            chosen = Mode::kFp32S44;
            chosen_b = s44_b;
          } else if (s324_b <= best_prev - 0.12) {
            chosen = Mode::kFp32S324;
            chosen_b = s324_b;
          } else if (best_prev <= pal4_b - 0.15 && best_prev <= 6.20) {
            if (s224_b <= cas4_b - 0.25 && s224_b <= s24_b - 0.20 && s224_b <= s122_b) {
              chosen = Mode::kFp32S224;
              chosen_b = s224_b;
            } else if (s122_b <= cas4_b - 0.15 && s122_b <= s24_b - 0.05) {
              chosen = Mode::kFp32S122;
              chosen_b = s122_b;
            } else if (s24_b <= cas4_b - 0.25 && s24_b <= pal4_b - 0.15 && s24_b <= 6.20) {
              chosen = Mode::kFp32S24;
              chosen_b = s24_b;
            } else {
              chosen = Mode::kFp32Cas4;
              chosen_b = cas4_b;
            }
          }
        }
        if (has_rans7 && rans7_abs_b <= chosen_b - 0.08 && rans7_abs_b <= 6.40) {
          chosen = Mode::kFp32Rans7;
          chosen_b = rans7_abs_b;
        }
        bool has_split_exp = false;
        const std::uint32_t split_thr = tot_f32 / 16U;
        for (std::size_t b = 0U; b < 128U; ++b) {
          if (eff_exp_f32[b * 2U] > split_thr && eff_exp_f32[b * 2U + 1U] > split_thr) {
            has_split_exp = true;
            break;
          }
        }
        const double cov_e8_2_f32 = static_cast<double>(top_k_sum(es.data(), em, 2U)) * inv;
        const double exp8_pal1_b =
            (cov_e8_2_f32 >= 0.99)
                ? (sgn_b + (1.0 - cov_e8_2_f32) * 24.0 + 0.02)
                : 8.0;
        const double best_e8 = std::min({exp8_pal1_b, exp8_rans7_b, exp8_s224_b, exp8_cas4_b});
        if ((has_split_exp && best_e8 <= chosen_b - 0.08 && best_e8 <= 5.50) ||
            (cov_e8_2_f32 >= 0.99 && exp8_pal1_b <= chosen_b + 0.05) ||
            (cov_e8_2_f32 >= 0.98 && best_e8 <= chosen_b - 0.50) ||
            (has_rans7 && exp8_rans7_b <= chosen_b - 0.04 && exp8_rans7_b <= 5.50)) {
          if (cov_e8_2_f32 >= 0.99 &&
              exp8_pal1_b <= std::min({exp8_cas4_b, exp8_s224_b, exp8_rans7_b}) + 0.05) {
            chosen = Mode::kFp32Exp8Pal1;
          } else if (has_rans7 && exp8_rans7_b <= std::min(exp8_s224_b, exp8_cas4_b) - 0.04) {
            chosen = Mode::kFp32Exp8Rans7;
          } else if (exp8_s224_b <= exp8_cas4_b) {
            chosen = Mode::kFp32Exp8S224;
          } else {
            chosen = Mode::kFp32Exp8Cas4;
          }
        }
      }
      return chosen;
    };

    auto pick_u16_fast = [&]() noexcept -> Mode {
      Mode u16_mode = (cov_u16_15 >= 0.96) ? Mode::kU16Pal4 : Mode::kU16Huff10;
      double u16_bits = (cov_u16_15 >= 0.96) ? (4.0 + (1.0 - cov_u16_15) * 8.0) : (h_u16 + 0.10);
      if (has_cas) {
        std::array<std::uint32_t, 128> abs_u16{}, as{};
        std::array<std::uint32_t, 256> es{};
        std::uint32_t pos = 0U, neg = 0U;
        detail::fold_abs_counts(eff_u16, 256U, 0x80U, abs_u16, pos, neg);
        const bool mixed = (pos > 0U && neg > 0U);
        const double sgn_b = mixed ? 1.0 : 0.0;
        const double inv = 1.0 / static_cast<double>(tot_u16);
        const std::size_t am = sort_top_nz(abs_u16.data(), 128U, 31U, as.data());
        const std::size_t em = sort_top_nz(eff_exp_u16.data(), 256U, 21U, es.data());
        const double p0 = (am > 0U ? as[0] : 0U) * inv;
        const double p1 = (am > 1U ? as[1] : 0U) * inv;
        const double p2 = (am > 2U ? as[2] : 0U) * inv;
        const double p3 = (am > 3U ? as[3] : 0U) * inv;
        const double r0 = std::max(0.0, 1.0 - p0);
        const double r1 = std::max(0.0, r0 - p1);
        const double r2 = std::max(0.0, r1 - p2);
        const double r3 = std::max(0.0, r2 - p3);
        const double cas4_b = sgn_b + 1.0 + r0 + r1 + r2 + r3 * 8.0 + 0.08;
        const double a1 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 1U) * inv);
        const double a3 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 3U) * inv);
        const double a4 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 4U) * inv);
        const double a6 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 6U) * inv);
        const double a7 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 7U) * inv);
        const double a10 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 10U) * inv);
        const double a15 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 15U) * inv);
        const double a16 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 16U) * inv);
        const double a18 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 18U) * inv);
        const double a21 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 21U) * inv);
        const double a25 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 25U) * inv);
        const double a30 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 30U) * inv);
        const double a31 = std::max(0.0, 1.0 - top_k_sum(as.data(), am, 31U) * inv);
        const double s24_b = sgn_b + 2.0 + a3 * 4.0 + a18 * 8.0 + 0.05;
        const double s122_b = sgn_b + 1.0 + a1 * 2.0 + a4 * 2.0 + a7 * 8.0 + 0.05;
        const double s224_b = sgn_b + 2.0 + a3 * 2.0 + a6 * 4.0 + a21 * 8.0 + 0.06;
        const double s324_b = sgn_b + 3.0 + a7 * 2.0 + a10 * 4.0 + a25 * 8.0 + 0.06;
        const double s44_b = sgn_b + 4.0 + a15 * 4.0 + a30 * 8.0 + 0.05;
        const double s144_b = sgn_b + 1.0 + a1 * 4.0 + a16 * 4.0 + a31 * 8.0 + 0.06;
        const double er0 = std::max(0.0, 1.0 - (em > 0U ? es[0] : 0U) * inv);
        const double er1 = std::max(0.0, er0 - (em > 1U ? es[1] : 0U) * inv);
        const double er2 = std::max(0.0, er1 - (em > 2U ? es[2] : 0U) * inv);
        const double er3 = std::max(0.0, er2 - (em > 3U ? es[3] : 0U) * inv);
        const double e3 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 3U) * inv);
        const double e6 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 6U) * inv);
        const double e19 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 19U) * inv);
        const double e21 = std::max(0.0, 1.0 - top_k_sum(es.data(), em, 21U) * inv);
        const double exp8_cas4_b =
            (sgn_b + 1.0 + er0 + er1 + er2 + er3 * 4.0 + e19 * 8.0 + 0.08) - 1.0;
        const double exp8_s224_b = (sgn_b + 2.0 + e3 * 2.0 + e6 * 4.0 + e21 * 8.0 + 0.06) - 1.0;
        const double rans7_abs_b =
            has_rans7 ? detail::estimate_rans7_abs_bits(abs_u16, 128U, tot_u16, mixed, false,
                                                        &cached_r7_abs)
                      : 8.0;
        const double exp8_rans7_b =
            has_rans7 ? (detail::estimate_rans7_bits(eff_exp_u16, 256U, tot_u16, mixed, false,
                                                     &cached_r7_exp) -
                         1.0)
                      : 8.0;
        has_cached_r7_abs = has_rans7 && (rans7_abs_b < 8.0);
        has_cached_r7_exp = has_rans7 && (exp8_rans7_b < 7.0);
        const double pal4_b = 4.0 + (1.0 - cov_u16_15) * 8.0;
        const double best_prev = std::min({s224_b, s122_b, s24_b, cas4_b});
        const double best_s = std::min({best_prev, s324_b, s44_b, s144_b});
        if ((best_s <= pal4_b - 0.12 || (cov_u16_15 < 0.96 && best_s <= pal4_b + 0.15)) &&
            best_s <= 6.20) {
          if (s144_b <= std::min({best_prev, s324_b, s44_b}) - 0.12) {
            u16_mode = Mode::kU16S144;
            u16_bits = s144_b;
          } else if (s44_b <= s324_b - 0.08 && s44_b <= best_prev - 0.12) {
            u16_mode = Mode::kU16S44;
            u16_bits = s44_b;
          } else if (s324_b <= best_prev - 0.12) {
            u16_mode = Mode::kU16S324;
            u16_bits = s324_b;
          } else if (best_prev <= pal4_b - 0.15 && best_prev <= 5.5) {
            if (s224_b <= cas4_b - 0.25 && s224_b <= s24_b - 0.20 && s224_b <= s122_b) {
              u16_mode = Mode::kU16S224;
              u16_bits = s224_b;
            } else if (s122_b <= cas4_b - 0.15 && s122_b <= s24_b - 0.05) {
              u16_mode = Mode::kU16S122;
              u16_bits = s122_b;
            } else if (s24_b <= cas4_b - 0.25 && s24_b <= pal4_b - 0.15 && s24_b <= 5.0) {
              u16_mode = Mode::kU16S24;
              u16_bits = s24_b;
            } else {
              u16_mode = Mode::kU16Cas4;
              u16_bits = cas4_b;
            }
          } else if (cov_u16_15 < 0.96) {
            u16_mode = (s44_b <= s324_b + 0.10) ? Mode::kU16S44 : Mode::kU16S324;
            u16_bits = (u16_mode == Mode::kU16S44) ? s44_b : s324_b;
          }
        }
        // kU16Rans7 uses the branchless 64B shifted LUT + 512-elem 3-micro-pass loop, beating
        // kU16Se5Rans7 on encode, decode, and ratio for FP16 Gaussian/uniform tensors.
        if (has_rans7 && rans7_abs_b <= u16_bits - 0.08 && rans7_abs_b <= 6.20) {
          u16_mode = Mode::kU16Rans7;
          u16_bits = rans7_abs_b;
        }
        bool has_split_exp = false;
        const std::uint32_t split_thr = tot_u16 / 16U;
        for (std::size_t b = 0U; b < 128U; ++b) {
          if (eff_exp_u16[b * 2U] > split_thr && eff_exp_u16[b * 2U + 1U] > split_thr) {
            has_split_exp = true;
            break;
          }
        }
        const double cov_e8_2_u16 = static_cast<double>(top_k_sum(es.data(), em, 2U)) * inv;
        const double exp8_pal1_b =
            (cov_e8_2_u16 >= 0.99)
                ? (sgn_b + (1.0 - cov_e8_2_u16) * 24.0 + 0.02)
                : 8.0;
        const double best_e8 = std::min({exp8_pal1_b, exp8_rans7_b, exp8_s224_b, exp8_cas4_b});
        if ((has_split_exp && best_e8 <= u16_bits - 0.12 && best_e8 <= 5.50) ||
            (!prefer_se5 && cov_e8_2_u16 >= 0.99 && exp8_pal1_b <= u16_bits + 0.05) ||
            (!prefer_se5 && cov_e8_2_u16 >= 0.98 && best_e8 <= u16_bits - 0.50) ||
            (has_rans7 && exp8_rans7_b <= u16_bits - 0.45 && exp8_rans7_b <= 5.50)) {
          if (cov_e8_2_u16 >= 0.99 &&
              exp8_pal1_b <= std::min({exp8_cas4_b, exp8_s224_b, exp8_rans7_b}) + 0.05) {
            u16_mode = Mode::kU16Exp8Pal1;
            u16_bits = exp8_pal1_b;
          } else if (has_rans7 && exp8_rans7_b <= exp8_s224_b - 0.45 &&
                     exp8_rans7_b <= exp8_cas4_b - 0.45) {
            u16_mode = Mode::kU16Exp8Rans7;
            u16_bits = exp8_rans7_b;
          } else if (exp8_s224_b <= exp8_cas4_b &&
                     exp8_s224_b <= u16_bits + ((u16_mode == Mode::kU16Rans7) ? 0.12 : 0.0)) {
            u16_mode = Mode::kU16Exp8S224;
            u16_bits = exp8_s224_b;
          } else if (exp8_cas4_b <= u16_bits) {
            u16_mode = Mode::kU16Exp8Cas4;
            u16_bits = exp8_cas4_b;
          }
        }
      }
      if (prefer_se5) {
        Mode se5_mode = (cov_se5_15 >= 0.965) ? Mode::kU16Se5Pal4 : Mode::kU16Se5Huff10;
        double se5_bits =
            (cov_se5_15 >= 0.965) ? (4.0 + (1.0 - cov_se5_15) * 8.0) : (h_se5 + 0.10);
        if (has_cas) {
          std::array<std::uint32_t, 128> abs_se5{};
          std::array<std::uint32_t, 32> ss{};
          std::uint32_t pos = 0U, neg = 0U;
          detail::fold_abs_counts(eff_se5, 64U, 0x20U, abs_se5, pos, neg);
          const bool mixed = (pos > 0U && neg > 0U);
          const double sgn_b = mixed ? 1.0 : 0.0;
          const double inv = 1.0 / static_cast<double>(tot_u16);
          const std::size_t sm = sort_top_nz(abs_se5.data(), 32U, 30U, ss.data());
          const double x3 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 3U) * inv);
          const double x6 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 6U) * inv);
          const double x7 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 7U) * inv);
          const double x10 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 10U) * inv);
          const double x15 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 15U) * inv);
          const double x21 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 21U) * inv);
          const double x25 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 25U) * inv);
          const double x30 = std::max(0.0, 1.0 - top_k_sum(ss.data(), sm, 30U) * inv);
          const double s22_b = sgn_b + 2.0 + x3 * 2.0 + x6 * 8.0 + 0.05;
          const double s224_b = sgn_b + 2.0 + x3 * 2.0 + x6 * 4.0 + x21 * 8.0 + 0.06;
          const double s324_b = sgn_b + 3.0 + x7 * 2.0 + x10 * 4.0 + x25 * 8.0 + 0.06;
          const double s44_b = sgn_b + 4.0 + x15 * 4.0 + x30 * 8.0 + 0.05;
          const double pal4_b = 4.0 + (1.0 - cov_se5_15) * 8.0;
          const double best_prev = std::min(s224_b, s22_b);
          if (s44_b <= pal4_b - 0.08 && s44_b <= 5.5 &&
              s44_b <= s324_b - 0.08 && s44_b <= best_prev - 0.12) {
            se5_mode = Mode::kU16Se5S44;
            se5_bits = s44_b;
          } else if (s324_b <= pal4_b - 0.08 && s324_b <= 5.5 && s324_b <= best_prev - 0.12) {
            se5_mode = Mode::kU16Se5S324;
            se5_bits = s324_b;
          } else if (s224_b <= pal4_b - 0.08 && s224_b <= 5.5 && s224_b <= s22_b - 0.04) {
            se5_mode = Mode::kU16Se5S224;
            se5_bits = s224_b;
          } else if (s22_b <= pal4_b - 0.08 && s22_b <= 5.5) {
            se5_mode = Mode::kU16Se5S22;
            se5_bits = s22_b;
          }
          if (has_rans7) {
            const double se5_r7_b = detail::estimate_rans7_abs_bits(
                abs_se5, 32U, tot_u16, mixed, false, &cached_r7_se5);
            has_cached_r7_se5 = (se5_r7_b < 8.0);
            if (se5_r7_b <= se5_bits - 0.06 && se5_r7_b <= 5.5) {
              se5_mode = Mode::kU16Se5Rans7;
              se5_bits = se5_r7_b;
            }
          }
        }
        // Only choose SE5 when its actual chosen mode beats U16's chosen mode
        // (prevents wide BF16 whose exp[1:0] looks uniform from losing ~3.8 pt),
        // and never let slow scalar u16_h10 beat an AVX-512 SE5 mode.
        const bool u16_is_huff = (u16_mode == Mode::kU16Huff10);
        const bool se5_is_huff = (se5_mode == Mode::kU16Se5Huff10);
        const double se5_margin =
            (u16_mode == Mode::kU16Exp8Rans7)
                ? 0.35
                : ((u16_mode == Mode::kU16S44) ? 0.12 : 0.02);
        if ((!se5_is_huff && u16_is_huff) ||
            ((se5_is_huff == u16_is_huff) && (se5_bits + 2.0) <= (u16_bits + se5_margin))) {
          return se5_mode;
        }
      }
      return u16_mode;
    };

    if (prefer_fast) {
      if (best_u16_ratio <= kMaxDenseRatio && best_u16_ratio + 0.02 < ratio_fp32) {
        mode = pick_u16_fast();
        use_zero_mask = zmask_u16;
      } else if (ratio_fp32 <= kMaxDenseRatio) {
        mode = pick_fp32_fast();
        use_zero_mask = zmask_f32;
      } else if (best_u16_ratio <= kMaxDenseRatio) {
        mode = pick_u16_fast();
        use_zero_mask = zmask_u16;
      }
    } else {
      if (ratio_fp32 <= kMaxDenseRatio && ratio_fp32 <= best_u16_ratio + 0.02) {
        mode = Mode::kFp32Huff10;
        use_zero_mask = zmask_f32;
      } else if (best_u16_ratio <= kMaxDenseRatio) {
        mode = prefer_se5 ? Mode::kU16Se5Huff10 : Mode::kU16Huff10;
        use_zero_mask = zmask_u16;
      }
    }
  }

  const std::size_t cap_limit = std::min<std::size_t>(out_cap, n);
  std::uint8_t* const bitmap = out_buf + sizeof(Header);
  std::size_t out_off = sizeof(Header) + bitmap_bytes;
  std::uint64_t zero_chunks = 0U;
  std::uint16_t hdr_flags = use_zero_mask ? kFlagZeroMask : 0U;
  const bool enc_nt =
#if METAFLUX_NVME_CODEC_X86_SIMD
      (n >= (std::size_t{2U} * 1024U * 1024U)) &&
      ((reinterpret_cast<std::uintptr_t>(out_buf) & 63U) == 0U) && detail::has_avx512bw();
#else
      false;
#endif
  detail::NtSfenceGuard enc_nt_guard{enc_nt};
  detail::ChunkNtWriter cwr;

  if (mode == Mode::kRaw) {
    bool found_zero = false;
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        if (!found_zero) {
          found_zero = true;
          mode = Mode::kZeroBitmap;
          std::memset(bitmap, 0, bitmap_bytes);
          cwr.init(out_buf, cap_limit, out_off, enc_nt);
          if (off > 0U && !cwr.write(in, off)) {
            return res;
          }
        }
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      if (found_zero && !cwr.write(in + off, cbytes)) {
        return res;
      }
    }
    if (!found_zero) {
      return res;
    }
    out_off = cwr.finalize();
  } else {
    std::memset(bitmap, 0, bitmap_bytes);
  }

  if (mode == Mode::kZeroBitmap) {
    // Already encoded in the single-pass scan above.
  } else if (mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4) {
    const std::size_t elem_size = (mode == Mode::kFp32Pal4) ? 4U : 2U;
    constexpr std::size_t kPalSize = 16U;
    if (out_off + kPalSize > cap_limit) {
      return res;
    }
    std::uint8_t sym_to_code[256]{};
    std::uint8_t code_to_sym[16]{};
    const auto& src_cnt =
        (mode == Mode::kFp32Pal4) ? (use_zero_mask ? cnt_fp32_nz : cnt_fp32)
                                  : (use_zero_mask ? cnt_u16_nz : cnt_u16);
    detail::build_top_palette(src_cnt, 256U, kPalSize - 1U, sym_to_code, code_to_sym);
    std::memcpy(out_buf + out_off, code_to_sym, kPalSize);
    out_off += kPalSize;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t pal_elems = work_elems & ~std::size_t{15U};
      const std::size_t rem_bytes = (work_elems - pal_elems) * elem_size;
      if (pal_elems < 16U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t fixed_sz = (elem_size == 4U)
                                       ? (pal_elems * 2U + pal_elems + pal_elems / 2U)
                                       : (pal_elems + pal_elems / 2U);
      if (cwr.pos() + 4U + fixed_sz + rem_bytes + tail_bytes > cap_limit) return res;
      const std::size_t esc_n =
          (mode == Mode::kFp32Pal4)
              ? detail::fp32_pal4_encode(work_ptr, pal_elems, sym_to_code, cbuf + 4U,
                                         cbuf + 4U + pal_elems * 2U, cbuf + 4U + pal_elems * 3U,
                                         esc_tmp)
              : detail::u16_pal4_encode(work_ptr, pal_elems, sym_to_code, cbuf + 4U,
                                        cbuf + 4U + pal_elems, esc_tmp);
      if (cwr.pos() + 4U + fixed_sz + esc_n + rem_bytes + tail_bytes > cap_limit) return res;
      const auto ec32 = static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &ec32, 4U);
      if (!cwr.write(cbuf, 4U + fixed_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + pal_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32Exp8Cas4 || mode == Mode::kU16Exp8Cas4) {
    const bool is_fp32 = (mode == Mode::kFp32Exp8Cas4);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (19U > cap_limit - out_off) return res;
    const auto& src_cnt =
        is_fp32 ? (use_zero_mask ? cnt_exp_f32_nz : cnt_exp_f32)
                : (use_zero_mask ? cnt_exp_u16_nz : cnt_exp_u16);
    std::uint8_t top[19]{};
    const std::size_t used = detail::build_top_u8(src_cnt, 19U, top);
    alignas(64) std::uint8_t enc_lut256[256];
    std::memset(enc_lut256, 15, sizeof(enc_lut256));
    for (std::size_t j = 4U; j < used; ++j) {
      enc_lut256[top[j]] = static_cast<std::uint8_t>(j - 4U);
    }
    std::memcpy(out_buf + out_off, top, 19U);
    out_off += 19U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t m0_tmp[kChunkBytes / 16U + 64U];
    alignas(64) std::uint8_t aux_tmp[(kChunkBytes / 128U) * 24U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : 0U;
      const std::size_t m7_bytes = (cas_elems / 64U) * 56U;
      const std::size_t plane_sz = lo_bytes + m7_bytes;
      const std::size_t m_bytes = cas_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t aux_sz = 0U;
      std::size_t t2_sz = 0U;
      std::size_t esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo =
          enc_nt && (cwr.align_rem == 0U) && (is_fp32 || cas_elems >= 128U) &&
          detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (is_fp32) {
          detail::fp32_exp8_cas4_encode_avx512(work_ptr, cas_elems, top, enc_lut256, cbuf + 8U,
                                               cbuf + 8U + lo_bytes, sgn_dst, sign_mode, m0_tmp,
                                               aux_tmp, aux_sz, t2_tmp, t2_sz, esc_tmp, esc_n,
                                               &lo_nt);
        } else {
          detail::u16_exp8_cas4_encode_avx512(work_ptr, cas_elems, top, enc_lut256, cbuf + 8U,
                                              sgn_dst, sign_mode, m0_tmp, aux_tmp, aux_sz, t2_tmp,
                                              t2_sz, esc_tmp, esc_n, &lo_nt);
        }
      } else
#endif
      if (is_fp32) {
        detail::fp32_exp8_cas4_encode(work_ptr, cas_elems, top, enc_lut256, cbuf + 8U,
                                      cbuf + 8U + lo_bytes, sgn_dst, sign_mode, m0_tmp, aux_tmp,
                                      aux_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
      } else {
        detail::u16_exp8_cas4_encode(work_ptr, cas_elems, top, enc_lut256, cbuf + 8U, sgn_dst,
                                     sign_mode, m0_tmp, aux_tmp, aux_sz, t2_tmp, t2_sz, esc_tmp,
                                     esc_n);
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + m_bytes + aux_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto aux_t2 = static_cast<std::uint32_t>(aux_sz | (t2_sz << 16U));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &aux_t2, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish(cwr, cbuf);
        const bool ok_mid =
            is_fp32 ? cwr.write(cbuf + 8U + lo_bytes, m7_bytes + sgn_bytes)
                    : (cwr.write(cbuf + 8U, m7_bytes & 63U) && cwr.write(sgn_dst, sgn_bytes));
        if (!ok_mid || !cwr.write(m0_tmp, m_bytes) || !cwr.write(aux_tmp, aux_sz) ||
            !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(m0_tmp, m_bytes) ||
          !cwr.write(aux_tmp, aux_sz) || !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32Exp8S224 || mode == Mode::kU16Exp8S224) {
    const bool is_fp32 = (mode == Mode::kFp32Exp8S224);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (21U > cap_limit - out_off) return res;
    const auto& src_cnt =
        is_fp32 ? (use_zero_mask ? cnt_exp_f32_nz : cnt_exp_f32)
                : (use_zero_mask ? cnt_exp_u16_nz : cnt_exp_u16);
    std::uint8_t top[21]{};
    const std::size_t used = detail::build_top_u8(src_cnt, 21U, top);
    alignas(64) std::uint8_t enc_lut256[256];
    std::memset(enc_lut256, 21, sizeof(enc_lut256));
    for (std::size_t j = 0U; j < used; ++j) {
      enc_lut256[top[j]] = static_cast<std::uint8_t>(j);
    }
    bool lut_has_lo = false;
    bool lut_has_hi = false;
    for (std::size_t j = 0U; j < 128U; ++j) {
      lut_has_lo = lut_has_lo || (enc_lut256[j] != 21U);
      lut_has_hi = lut_has_hi || (enc_lut256[j + 128U] != 21U);
    }
    const int enc_lut_win = !lut_has_hi ? 1 : (!lut_has_lo ? 2 : 0);
    std::memcpy(out_buf + out_off, top, 21U);
    out_off += 21U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t b2_t0_tmp[kChunkBytes / 8U + 64U];
    alignas(64) std::uint8_t t1_tmp[kChunkBytes / 8U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : 0U;
      const std::size_t m7_bytes = (cas_elems / 64U) * 56U;
      const std::size_t plane_sz = lo_bytes + m7_bytes;
      const std::size_t m_bytes = cas_elems / 8U;
      const std::size_t b2_t0_bytes = cas_elems / 4U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t1_sz = 0U;
      std::size_t t2_sz = 0U;
      std::size_t esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo =
          enc_nt && (cwr.align_rem == 0U) && (is_fp32 || cas_elems >= 128U) &&
          detail::has_cas_simd();
      const bool use_direct_m7 = use_direct_lo && is_fp32 && cas_elems >= 512U;
      detail::ZmmNtStreamer lo_nt;
      detail::ZmmNtStreamer m7_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (use_direct_m7) {
          m7_nt.init(out_buf, cwr.pos() + 8U + lo_bytes);
          sgn_dst = cbuf + 8U;
        }
        if (is_fp32) {
          detail::fp32_exp8_s224_encode_avx512(work_ptr, cas_elems, enc_lut256, cbuf + 8U,
                                               cbuf + 8U + lo_bytes, sgn_dst, sign_mode, b2_t0_tmp,
                                               t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n,
                                               &lo_nt, use_direct_m7 ? &m7_nt : nullptr,
                                               enc_lut_win);
        } else {
          detail::u16_exp8_s224_encode_avx512(work_ptr, cas_elems, enc_lut256, cbuf + 8U, sgn_dst,
                                              sign_mode, b2_t0_tmp, t1_tmp, t1_sz, t2_tmp, t2_sz,
                                              esc_tmp, esc_n, &lo_nt);
        }
      } else
#endif
      if (is_fp32) {
        detail::fp32_exp8_s224_encode(work_ptr, cas_elems, enc_lut256, cbuf + 8U,
                                      cbuf + 8U + lo_bytes, sgn_dst, sign_mode, b2_t0_tmp, t1_tmp,
                                      t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
      } else {
        detail::u16_exp8_s224_encode(work_ptr, cas_elems, enc_lut256, cbuf + 8U, sgn_dst,
                                     sign_mode, b2_t0_tmp, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
                                     esc_n);
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + b2_t0_bytes + t1_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t1_t2 = static_cast<std::uint32_t>(t1_sz | (t2_sz << 16U));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t1_t2, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish(cwr, cbuf);
        bool ok_mid = false;
        if (use_direct_m7) {
          const std::size_t main_floats = cas_elems & ~std::size_t{511U};
          const std::size_t main_m7_bytes = (main_floats >> 3U) * 7U;
          m7_nt.finish_mid(cwr);
          ok_mid = cwr.write(cbuf + 8U + lo_bytes + main_m7_bytes, m7_bytes - main_m7_bytes) &&
                   cwr.write(sgn_dst, sgn_bytes);
        } else {
          ok_mid = is_fp32
                       ? cwr.write(cbuf + 8U + lo_bytes, m7_bytes + sgn_bytes)
                       : (cwr.write(cbuf + 8U, m7_bytes & 63U) && cwr.write(sgn_dst, sgn_bytes));
        }
        if (!ok_mid || !cwr.write(b2_t0_tmp, b2_t0_bytes) || !cwr.write(t1_tmp, t1_sz) ||
            !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(b2_t0_tmp, b2_t0_bytes) ||
          !cwr.write(t1_tmp, t1_sz) || !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32Exp8Pal1 || mode == Mode::kU16Exp8Pal1) {
    const bool is_fp32 = (mode == Mode::kFp32Exp8Pal1);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (2U > cap_limit - out_off) return res;
    const auto& src_cnt =
        is_fp32 ? (use_zero_mask ? cnt_exp_f32_nz : cnt_exp_f32)
                : (use_zero_mask ? cnt_exp_u16_nz : cnt_exp_u16);
    std::uint8_t top[2]{};
    const std::size_t used = detail::build_top_u8(src_cnt, 2U, top);
    if (used == 1U) top[1] = top[0];
    std::memcpy(out_buf + out_off, top, 2U);
    out_off += 2U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t m0_tmp[kChunkBytes / 16U + 64U];
    alignas(64) std::uint8_t esc_tmp[detail::kMaxPal1Esc * 3U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : 0U;
      const std::size_t m7_bytes = (cas_elems / 64U) * 56U;
      const std::size_t plane_sz = lo_bytes + m7_bytes;
      const std::size_t m_bytes = cas_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t esc_n = 0U;
      bool enc_ok = false;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo =
          enc_nt && (cwr.align_rem == 0U) && (is_fp32 || cas_elems >= 128U) &&
          detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        enc_ok = is_fp32 ? detail::fp32_exp8_pal1_encode_avx512(
                               work_ptr, cas_elems, top, cbuf + 8U, cbuf + 8U + lo_bytes, sgn_dst,
                               sign_mode, m0_tmp, esc_tmp, esc_n, &lo_nt)
                         : detail::u16_exp8_pal1_encode_avx512(work_ptr, cas_elems, top, cbuf + 8U,
                                                               sgn_dst, sign_mode, m0_tmp, esc_tmp,
                                                               esc_n, &lo_nt);
      } else
#endif
      if (is_fp32) {
        enc_ok = detail::fp32_exp8_pal1_encode(work_ptr, cas_elems, top, cbuf + 8U,
                                               cbuf + 8U + lo_bytes, sgn_dst, sign_mode, m0_tmp,
                                               esc_tmp, esc_n);
      } else {
        enc_ok = detail::u16_exp8_pal1_encode(work_ptr, cas_elems, top, cbuf + 8U, sgn_dst,
                                              sign_mode, m0_tmp, esc_tmp, esc_n);
      }
      if (!enc_ok) return res;
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
      const std::size_t esc_bytes = esc_n * 3U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + m_bytes + esc_bytes + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      const std::uint32_t zero_pad = 0U;
      std::memcpy(cbuf, &esc_word, 4U);
      std::memcpy(cbuf + 4U, &zero_pad, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish(cwr, cbuf);
        const bool ok_mid =
            is_fp32 ? cwr.write(cbuf + 8U + lo_bytes, m7_bytes + sgn_bytes)
                    : (cwr.write(cbuf + 8U, m7_bytes & 63U) && cwr.write(sgn_dst, sgn_bytes));
        if (!ok_mid || !cwr.write(m0_tmp, m_bytes) || !cwr.write(esc_tmp, esc_bytes) ||
            !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(m0_tmp, m_bytes) ||
          !cwr.write(esc_tmp, esc_bytes) ||
          !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kU16S144) {
    constexpr std::size_t elem_size = 2U;
    if (31U > cap_limit - out_off) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    detail::fold_abs_counts(use_zero_mask ? cnt_u16_nz : cnt_u16, 256U, 0x80U, abs_cnt, pos_d,
                            neg_d);
    std::uint8_t top[31]{};
    const std::size_t used = detail::build_top_abs(abs_cnt, 128U, 31U, top);
    alignas(64) std::uint8_t enc_lut128[128];
    std::memset(enc_lut128, 31, sizeof(enc_lut128));
    for (std::size_t j = 0U; j < used; ++j) {
      enc_lut128[top[j]] = static_cast<std::uint8_t>(j);
    }
    std::memcpy(out_buf + out_off, top, 31U);
    out_off += 31U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t m0_tmp[kChunkBytes / 16U + 64U];
    alignas(64) std::uint8_t t1_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems = detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t plane_sz = cas_elems;
      const std::size_t m_bytes = cas_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t1_sz = 0U;
      std::size_t t2_sz = 0U;
      std::size_t esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        detail::u16_s144_encode_avx512(work_ptr, cas_elems, enc_lut128, cbuf + 8U, m0_tmp, sgn_dst,
                                       sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n,
                                       &lo_nt);
      } else
#endif
      {
        detail::u16_s144_encode(work_ptr, cas_elems, enc_lut128, cbuf + 8U, m0_tmp, sgn_dst,
                                sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + m_bytes + t1_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t1_t2 = static_cast<std::uint32_t>(t1_sz | (t2_sz << 16U));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t1_t2, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish(cwr, cbuf);
        if (!cwr.write(sgn_dst, sgn_bytes) || !cwr.write(m0_tmp, m_bytes) ||
            !cwr.write(t1_tmp, t1_sz) || !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(m0_tmp, m_bytes) ||
          !cwr.write(t1_tmp, t1_sz) || !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32Rans7 || mode == Mode::kU16Rans7 ||
             mode == Mode::kFp32Exp8Rans7 || mode == Mode::kU16Exp8Rans7 ||
             mode == Mode::kU16Se5Rans7) {
    const bool is_fp32 = (mode == Mode::kFp32Rans7 || mode == Mode::kFp32Exp8Rans7);
    const bool is_exp8 = (mode == Mode::kFp32Exp8Rans7 || mode == Mode::kU16Exp8Rans7);
    const bool is_se5 = (mode == Mode::kU16Se5Rans7);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (detail::kRans7HeaderBytes > cap_limit - out_off) return res;
    detail::Rans7Table tbl{};
    bool tbl_ok = false;
    if (is_se5) {
      if (has_cached_r7_se5) {
        tbl = cached_r7_se5;
        detail::fill_rans7_enc_luts(tbl);
        tbl_ok = true;
      } else {
        std::array<std::uint32_t, 128> abs_cnt{};
        std::array<std::uint32_t, 256> abs256{};
        std::uint32_t pos_d = 0U, neg_d = 0U;
        detail::fold_abs_counts(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U, 0x20U, abs_cnt, pos_d,
                                neg_d);
        for (std::size_t j = 0U; j < 32U; ++j) abs256[j] = abs_cnt[j];
        tbl_ok = detail::build_rans7_table(abs256, 32U, use_zero_mask ? nz_u16_cnt : total_u16,
                                           tbl, false);
      }
    } else if (is_exp8) {
      if (has_cached_r7_exp) {
        tbl = cached_r7_exp;
        detail::fill_rans7_enc_luts(tbl);
        tbl_ok = true;
      } else {
        const auto& src_cnt =
            is_fp32 ? (use_zero_mask ? cnt_exp_f32_nz : cnt_exp_f32)
                    : (use_zero_mask ? cnt_exp_u16_nz : cnt_exp_u16);
        const std::uint32_t tot =
            is_fp32 ? (use_zero_mask ? nz_f32_cnt : total_u32)
                    : (use_zero_mask ? nz_u16_cnt : total_u16);
        tbl_ok = detail::build_rans7_table(src_cnt, 256U, tot, tbl, false);
      }
    } else if (has_cached_r7_abs) {
      tbl = cached_r7_abs;
      detail::fill_rans7_enc_luts(tbl);
      tbl_ok = true;
    } else {
      std::array<std::uint32_t, 128> abs_cnt{};
      std::array<std::uint32_t, 256> abs256{};
      std::uint32_t pos_d = 0U, neg_d = 0U;
      const auto& src_cnt =
          is_fp32 ? (use_zero_mask ? cnt_fp32_nz : cnt_fp32)
                  : (use_zero_mask ? cnt_u16_nz : cnt_u16);
      const std::uint32_t tot =
          is_fp32 ? (use_zero_mask ? nz_f32_cnt : total_u32)
                  : (use_zero_mask ? nz_u16_cnt : total_u16);
      detail::fold_abs_counts(src_cnt, 256U, 0x80U, abs_cnt, pos_d, neg_d);
      for (std::size_t j = 0U; j < 128U; ++j) abs256[j] = abs_cnt[j];
      tbl_ok = detail::build_rans7_table(abs256, 128U, tot, tbl, false);
    }
    if (!tbl_ok) return res;
    out_buf[out_off] = tbl.base_sym;
    std::memcpy(out_buf + out_off + 1U, tbl.freq, detail::kRans7Alpha);
    out_off += detail::kRans7HeaderBytes;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);
    alignas(64) std::uint8_t rans_enc_sym_lut[256];
#if METAFLUX_NVME_CODEC_X86_SIMD
    const bool skip_enc_lut =
        (mode == Mode::kFp32Rans7 || mode == Mode::kU16Rans7 || mode == Mode::kFp32Exp8Rans7 ||
         mode == Mode::kU16Se5Rans7) &&
        enc_nt && detail::has_rans7_simd();
#else
    const bool skip_enc_lut = false;
#endif
    if (!skip_enc_lut) {
      detail::build_rans7_enc_sym_lut(tbl, rans_enc_sym_lut,
                                      is_exp8 ? 256U : (is_se5 ? 32U : 128U));
    }

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t rans_tmp[kChunkBytes / 2U + 512U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];
    std::uint16_t init_st[detail::kRans7Lanes];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{127U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 128U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : (is_exp8 ? 0U : cas_elems);
      const std::size_t p1_bytes = is_exp8 ? ((cas_elems / 64U) * 56U)
                                           : (is_fp32 ? cas_elems
                                                      : (is_se5 ? (cas_elems / 4U) : 0U));
      const std::size_t plane_sz = lo_bytes + p1_bytes;
      const std::size_t m_bytes = cas_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::uint8_t* rans_ptr = nullptr;
      std::uint8_t* esc_write_ptr = esc_tmp;
      std::size_t esc_n = 0U;
      bool enc_ok = false;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_rans7_simd();
      const bool use_direct_p1 =
          use_direct_lo &&
          ((mode == Mode::kFp32Rans7) ||
           ((mode == Mode::kFp32Exp8Rans7 || mode == Mode::kU16Se5Rans7) &&
            cas_elems >= 512U && (cas_elems & 511U) == 0U));
      detail::ZmmNtStreamer lo_nt;
      detail::ZmmNtStreamer p1_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (use_direct_p1) {
          p1_nt.init(out_buf, cwr.pos() + 8U + lo_bytes);
        }
        std::uint8_t* const p1_dst =
            (mode == Mode::kU16Exp8Rans7 || use_direct_p1) ? nullptr : (cbuf + 8U);
        sgn_dst = (mode == Mode::kU16Exp8Rans7)
                      ? (cbuf + 72U)
                      : (use_direct_p1 ? (cbuf + 8U) : (cbuf + 8U + p1_bytes));
        if (mode == Mode::kFp32Rans7) {
          enc_ok = detail::rans7_encode_avx512<0>(
              work_ptr, cas_elems, tbl, cbuf + 8U, p1_dst, sgn_dst, sign_mode, init_st, rans_tmp,
              sizeof(rans_tmp), rans_ptr, esc_tmp, kChunkBytes / 2U, esc_n, &lo_nt,
              rans_enc_sym_lut, &esc_write_ptr, use_direct_p1 ? &p1_nt : nullptr);
        } else if (mode == Mode::kU16Rans7) {
          enc_ok = detail::rans7_encode_avx512<1>(
              work_ptr, cas_elems, tbl, cbuf + 8U, nullptr, sgn_dst, sign_mode, init_st, rans_tmp,
              sizeof(rans_tmp), rans_ptr, esc_tmp, kChunkBytes / 2U, esc_n, &lo_nt,
              rans_enc_sym_lut, &esc_write_ptr);
        } else if (mode == Mode::kFp32Exp8Rans7) {
          enc_ok = detail::rans7_encode_avx512<2>(
              work_ptr, cas_elems, tbl, cbuf + 8U, p1_dst, sgn_dst, sign_mode, init_st, rans_tmp,
              sizeof(rans_tmp), rans_ptr, esc_tmp, kChunkBytes / 2U, esc_n, &lo_nt,
              rans_enc_sym_lut, &esc_write_ptr, use_direct_p1 ? &p1_nt : nullptr);
        } else if (mode == Mode::kU16Se5Rans7) {
          enc_ok = detail::rans7_encode_avx512<4>(
              work_ptr, cas_elems, tbl, cbuf + 8U, p1_dst, sgn_dst, sign_mode, init_st, rans_tmp,
              sizeof(rans_tmp), rans_ptr, esc_tmp, kChunkBytes / 2U, esc_n, &lo_nt,
              rans_enc_sym_lut, &esc_write_ptr, use_direct_p1 ? &p1_nt : nullptr);
        } else {
          enc_ok = detail::rans7_encode_avx512<3>(
              work_ptr, cas_elems, tbl, cbuf + 8U, nullptr, sgn_dst, sign_mode, init_st, rans_tmp,
              sizeof(rans_tmp), rans_ptr, esc_tmp, kChunkBytes / 2U, esc_n, &lo_nt,
              rans_enc_sym_lut, &esc_write_ptr);
        }
      } else
#endif
      {
        if (mode == Mode::kFp32Rans7) {
          enc_ok = detail::rans7_encode<0>(work_ptr, cas_elems, tbl, cbuf + 8U,
                                           cbuf + 8U + lo_bytes, sgn_dst, sign_mode, init_st,
                                           rans_tmp, sizeof(rans_tmp), rans_ptr, esc_tmp,
                                           kChunkBytes / 2U, esc_n);
        } else if (mode == Mode::kU16Rans7) {
          enc_ok = detail::rans7_encode<1>(work_ptr, cas_elems, tbl, cbuf + 8U, nullptr, sgn_dst,
                                           sign_mode, init_st, rans_tmp, sizeof(rans_tmp), rans_ptr,
                                           esc_tmp, kChunkBytes / 2U, esc_n);
        } else if (mode == Mode::kFp32Exp8Rans7) {
          enc_ok = detail::rans7_encode<2>(work_ptr, cas_elems, tbl, cbuf + 8U,
                                           cbuf + 8U + lo_bytes, sgn_dst, sign_mode, init_st,
                                           rans_tmp, sizeof(rans_tmp), rans_ptr, esc_tmp,
                                           kChunkBytes / 2U, esc_n);
        } else if (mode == Mode::kU16Se5Rans7) {
          enc_ok = detail::rans7_encode<4>(work_ptr, cas_elems, tbl, cbuf + 8U,
                                           cbuf + 8U + lo_bytes, sgn_dst, sign_mode, init_st,
                                           rans_tmp, sizeof(rans_tmp), rans_ptr, esc_tmp,
                                           kChunkBytes / 2U, esc_n);
        } else {
          enc_ok = detail::rans7_encode<3>(work_ptr, cas_elems, tbl, cbuf + 8U, nullptr, sgn_dst,
                                           sign_mode, init_st, rans_tmp, sizeof(rans_tmp), rans_ptr,
                                           esc_tmp, kChunkBytes / 2U, esc_n);
        }
      }
      if (!enc_ok) return res;
      std::uint8_t* const rans_end = rans_tmp + sizeof(rans_tmp) - 64U;
      const std::size_t rans_sz = static_cast<std::size_t>(rans_end - rans_ptr);
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
      const std::size_t total_chunk = 8U + plane_sz + sgn_bytes + detail::kRans7StateBytes +
                                      rans_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto rsz32 = static_cast<std::uint32_t>(rans_sz);
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &rsz32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish_bwd(cwr, cbuf);
        bool ok_mid = false;
        if (use_direct_p1) {
          if (p1_nt.lead > 0U) {
            ok_mid = cwr.write(p1_nt.head_buf, p1_nt.lead);
            cwr.out_off += p1_nt.written;
            ok_mid = ok_mid && cwr.write(p1_nt.tail_buf + p1_nt.lead, 64U - p1_nt.lead) &&
                     cwr.write(sgn_dst, sgn_bytes);
          } else {
            cwr.out_off += p1_nt.written;
            ok_mid = cwr.write(sgn_dst, sgn_bytes);
          }
        } else {
          ok_mid = (mode == Mode::kU16Exp8Rans7)
                       ? (cwr.write(cbuf + 8U, p1_bytes & 63U) && cwr.write(sgn_dst, sgn_bytes))
                       : cwr.write(cbuf + 8U, p1_bytes + sgn_bytes);
        }
        if (!ok_mid ||
            !cwr.write(reinterpret_cast<const std::uint8_t*>(init_st), detail::kRans7StateBytes) ||
            !cwr.write(rans_ptr, rans_sz) || !cwr.write(esc_write_ptr, esc_n) ||
            !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) ||
          !cwr.write(reinterpret_cast<const std::uint8_t*>(init_st), detail::kRans7StateBytes) ||
          !cwr.write(rans_ptr, rans_sz) || !cwr.write(esc_write_ptr, esc_n) ||
          !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32Cas4 || mode == Mode::kU16Cas4) {
    const std::size_t elem_size = (mode == Mode::kFp32Cas4) ? 4U : 2U;
    if (out_off + 4U > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    const auto& src_cnt =
        (mode == Mode::kFp32Cas4) ? (use_zero_mask ? cnt_fp32_nz : cnt_fp32)
                                  : (use_zero_mask ? cnt_u16_nz : cnt_u16);
    detail::fold_abs_counts(src_cnt, 256U, 0x80U, abs_cnt, pos_d, neg_d);
    std::uint8_t top[4]{};
    (void)detail::build_top_abs(abs_cnt, 128U, 4U, top);
    std::memcpy(out_buf + out_off, top, 4U);
    out_off += 4U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t m0_tmp[kChunkBytes / 16U + 64U];
    alignas(64) std::uint8_t aux_tmp[(kChunkBytes / 128U) * 24U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t plane_sz = (elem_size == 4U) ? (cas_elems * 3U) : cas_elems;
      const std::size_t m_bytes = cas_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t aux_sz = 0U;
      std::size_t esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (mode == Mode::kFp32Cas4) {
          detail::fp32_cas4_encode_avx512(work_ptr, cas_elems, top, cbuf + 8U,
                                          cbuf + 8U + cas_elems * 2U, sgn_dst, sign_mode, m0_tmp,
                                          aux_tmp, aux_sz, esc_tmp, esc_n, &lo_nt);
        } else {
          detail::u16_cas4_encode_avx512(work_ptr, cas_elems, top, cbuf + 8U, sgn_dst, sign_mode,
                                         m0_tmp, aux_tmp, aux_sz, esc_tmp, esc_n, &lo_nt);
        }
      } else
#endif
      {
        if (mode == Mode::kFp32Cas4) {
          detail::fp32_cas4_encode(work_ptr, cas_elems, top, cbuf + 8U, cbuf + 8U + cas_elems * 2U,
                                   sgn_dst, sign_mode, m0_tmp, aux_tmp, aux_sz, esc_tmp, esc_n);
        } else {
          detail::u16_cas4_encode(work_ptr, cas_elems, top, cbuf + 8U, sgn_dst, sign_mode, m0_tmp,
                                  aux_tmp, aux_sz, esc_tmp, esc_n);
        }
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + m_bytes + aux_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto aux_u32 = static_cast<std::uint32_t>(aux_sz);
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &aux_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        const std::size_t lo_bytes = (mode == Mode::kFp32Cas4) ? (cas_elems * 2U) : cas_elems;
        lo_nt.finish(cwr, cbuf);
        if (!cwr.write(cbuf + 8U + lo_bytes, (plane_sz - lo_bytes) + sgn_bytes) ||
            !cwr.write(m0_tmp, m_bytes) || !cwr.write(aux_tmp, aux_sz) ||
            !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(m0_tmp, m_bytes) ||
          !cwr.write(aux_tmp, aux_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + cas_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32S24 || mode == Mode::kU16S24) {
    const std::size_t elem_size = (mode == Mode::kFp32S24) ? 4U : 2U;
    if (out_off + 18U > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    const auto& src_cnt =
        (mode == Mode::kFp32S24) ? (use_zero_mask ? cnt_fp32_nz : cnt_fp32)
                                 : (use_zero_mask ? cnt_u16_nz : cnt_u16);
    detail::fold_abs_counts(src_cnt, 256U, 0x80U, abs_cnt, pos_d, neg_d);
    std::uint8_t top[18]{};
    const std::size_t used = detail::build_top_abs(abs_cnt, 128U, 18U, top);
    std::memcpy(out_buf + out_off, top, 18U);
    out_off += 18U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);
    alignas(64) std::uint8_t enc_lut128[128];
    std::memset(enc_lut128, 18, 128U);
    for (std::size_t k = 0U; k < used; ++k) enc_lut128[top[k]] = static_cast<std::uint8_t>(k);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t s24_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - s24_elems) * elem_size;
      if (s24_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t raw_plane = (elem_size == 4U) ? (s24_elems * 3U) : s24_elems;
      const std::size_t b2_bytes = s24_elems / 4U;
      const std::size_t sgn_max = s24_elems / 8U;
      if (cwr.pos() + 8U + raw_plane + b2_bytes + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + raw_plane + b2_bytes;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t2_sz = 0U;
      std::size_t esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo =
          enc_nt && (cwr.align_rem == 0U) && (mode == Mode::kFp32S24) && detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        detail::fp32_s24_encode_avx512(work_ptr, s24_elems, enc_lut128, cbuf + 8U,
                                       cbuf + 8U + s24_elems * 2U, cbuf + 8U + raw_plane, sgn_dst,
                                       sign_mode, t2_tmp, t2_sz, esc_tmp, esc_n, &lo_nt);
      } else
#endif
      if (mode == Mode::kFp32S24) {
        detail::fp32_s24_encode(work_ptr, s24_elems, enc_lut128, cbuf + 8U,
                                cbuf + 8U + s24_elems * 2U, cbuf + 8U + raw_plane, sgn_dst,
                                sign_mode, t2_tmp, t2_sz, esc_tmp, esc_n);
      } else {
        detail::u16_s24_encode(work_ptr, s24_elems, enc_lut128, cbuf + 8U, cbuf + 8U + raw_plane,
                               sgn_dst, sign_mode, t2_tmp, t2_sz, esc_tmp, esc_n);
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? sgn_max : 0U;
      const std::size_t total_chunk =
          8U + raw_plane + b2_bytes + sgn_bytes + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t2_u32 = static_cast<std::uint32_t>(t2_sz);
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t2_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        const std::size_t lo_bytes = s24_elems * 2U;
        lo_nt.finish(cwr, cbuf);
        if (!cwr.write(cbuf + 8U + lo_bytes, (raw_plane - lo_bytes) + b2_bytes + sgn_bytes) ||
            !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + s24_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + raw_plane + b2_bytes + sgn_bytes) ||
          !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + s24_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kU16Se5S22) {
    if (out_off + 6U > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    detail::fold_abs_counts(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U, 0x20U, abs_cnt, pos_d,
                            neg_d);
    std::uint8_t top[6]{};
    const std::size_t used_top = detail::build_top_abs(abs_cnt, 32U, 6U, top);
    std::uint8_t enc_lut64[64];
    std::memset(enc_lut64, 6, sizeof(enc_lut64));
    for (std::size_t j = 0U; j < used_top; ++j) {
      enc_lut64[top[j] & 0x1FU] = static_cast<std::uint8_t>(j);
    }
    std::memcpy(out_buf + out_off, top, 6U);
    out_off += 6U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 8U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - work_elems * 2U;
      const std::uint8_t* tail_src = in + off + work_elems * 2U;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * 2U;
        tail_src = in + off + full_elems * 2U;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * 2U > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t s22_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - s22_elems) * 2U;
      if (s22_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * 2U)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t plane_sz = s22_elems + s22_elems / 4U + s22_elems / 4U;
      const std::size_t sgn_max = s22_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t2_sz = 0U;
      std::size_t esc_n = 0U;
      detail::se5_s22_encode(work_ptr, s22_elems, enc_lut64, cbuf + 8U, cbuf + 8U + s22_elems,
                             cbuf + 8U + s22_elems + s22_elems / 4U, sgn_dst, sign_mode, t2_tmp,
                             t2_sz, esc_tmp, esc_n);
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? sgn_max : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t2_u32 = static_cast<std::uint32_t>(t2_sz);
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t2_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(t2_tmp, t2_sz) ||
          !cwr.write(esc_tmp, esc_n) || !cwr.write(work_ptr + s22_elems * 2U, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32S122 || mode == Mode::kU16S122 ||
             mode == Mode::kFp32S224 || mode == Mode::kU16S224) {
    const bool is_fp32 = (mode == Mode::kFp32S122 || mode == Mode::kFp32S224);
    const bool is_s224 = (mode == Mode::kFp32S224 || mode == Mode::kU16S224);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    const std::size_t top_k = is_s224 ? 21U : 7U;
    if (out_off + top_k > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    const auto& src_cnt =
        is_fp32 ? (use_zero_mask ? cnt_fp32_nz : cnt_fp32)
                : (use_zero_mask ? cnt_u16_nz : cnt_u16);
    detail::fold_abs_counts(src_cnt, 256U, 0x80U, abs_cnt, pos_d, neg_d);
    std::uint8_t top[21]{};
    const std::size_t used = detail::build_top_abs(abs_cnt, 128U, top_k, top);
    std::memcpy(out_buf + out_off, top, top_k);
    out_off += top_k;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);
    alignas(64) std::uint8_t enc_lut128[128];
    std::memset(enc_lut128, static_cast<int>(top_k), 128U);
    for (std::size_t k = 0U; k < used; ++k) enc_lut128[top[k]] = static_cast<std::uint8_t>(k);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t t1_tmp[kChunkBytes / 8U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * elem_size;
      if (blk_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t raw_plane = is_fp32 ? (blk_elems * 3U) : blk_elems;
      const std::size_t t0_bytes = is_s224 ? (blk_elems / 4U) : (blk_elems / 8U);
      const std::size_t sgn_max = blk_elems / 8U;
      if (cwr.pos() + 8U + raw_plane + t0_bytes + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + raw_plane + t0_bytes;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t1_sz = 0U, t2_sz = 0U, esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_cas_simd();
      const bool use_direct_b2 = use_direct_lo && is_fp32;
      detail::ZmmNtStreamer lo_nt;
      detail::ZmmNtStreamer b2_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (use_direct_b2) {
          b2_nt.init(out_buf, cwr.pos() + 8U + blk_elems * 2U);
        }
        if (is_fp32) {
          if (is_s224) {
            detail::fp32_s122_or_s224_encode_avx512<true>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + blk_elems * 2U,
                cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
                esc_n, &lo_nt, use_direct_b2 ? &b2_nt : nullptr);
          } else {
            detail::fp32_s122_or_s224_encode_avx512<false>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + blk_elems * 2U,
                cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
                esc_n, &lo_nt, use_direct_b2 ? &b2_nt : nullptr);
          }
        } else {
          if (is_s224) {
            detail::u16_s122_or_s224_encode_avx512<true>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + raw_plane, sgn_dst,
                sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n, &lo_nt);
          } else {
            detail::u16_s122_or_s224_encode_avx512<false>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + raw_plane, sgn_dst,
                sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n, &lo_nt);
          }
        }
      } else
#endif
      if (is_fp32) {
        if (is_s224) {
          detail::fp32_s122_or_s224_encode<true>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                 cbuf + 8U + blk_elems * 2U, cbuf + 8U + raw_plane,
                                                 sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz,
                                                 esc_tmp, esc_n);
        } else {
          detail::fp32_s122_or_s224_encode<false>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                  cbuf + 8U + blk_elems * 2U, cbuf + 8U + raw_plane,
                                                  sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz,
                                                  esc_tmp, esc_n);
        }
      } else {
        if (is_s224) {
          detail::u16_s122_or_s224_encode<true>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp,
                                                t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
        } else {
          detail::u16_s122_or_s224_encode<false>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                 cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp,
                                                 t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
        }
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? sgn_max : 0U;
      const std::size_t total_chunk =
          8U + raw_plane + t0_bytes + sgn_bytes + t1_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t12_u32 = static_cast<std::uint32_t>(t1_sz | (t2_sz << 16U));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t12_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        const std::size_t lo_bytes = is_fp32 ? (blk_elems * 2U) : blk_elems;
        lo_nt.finish(cwr, cbuf);
        bool ok_mid = false;
        if (use_direct_b2) {
          b2_nt.finish_mid(cwr);
          ok_mid = cwr.write(cbuf + 8U + raw_plane, t0_bytes + sgn_bytes);
        } else {
          ok_mid = cwr.write(cbuf + 8U + lo_bytes, (raw_plane - lo_bytes) + t0_bytes + sgn_bytes);
        }
        if (!ok_mid || !cwr.write(t1_tmp, t1_sz) || !cwr.write(t2_tmp, t2_sz) ||
            !cwr.write(esc_tmp, esc_n) || !cwr.write(work_ptr + blk_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + raw_plane + t0_bytes + sgn_bytes) ||
          !cwr.write(t1_tmp, t1_sz) || !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + blk_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kU16Se5S224) {
    if (out_off + 21U > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    detail::fold_abs_counts(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U, 0x20U, abs_cnt, pos_d,
                            neg_d);
    std::uint8_t top[21]{};
    const std::size_t used_top = detail::build_top_abs(abs_cnt, 32U, 21U, top);
    std::uint8_t enc_lut64[64];
    std::memset(enc_lut64, 21, sizeof(enc_lut64));
    for (std::size_t j = 0U; j < used_top; ++j) {
      enc_lut64[top[j] & 0x1FU] = static_cast<std::uint8_t>(j);
    }
    std::memcpy(out_buf + out_off, top, 21U);
    out_off += 21U;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t t1_tmp[kChunkBytes / 8U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - work_elems * 2U;
      const std::uint8_t* tail_src = in + off + work_elems * 2U;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * 2U;
        tail_src = in + off + full_elems * 2U;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * 2U > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * 2U;
      if (blk_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * 2U)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t plane_sz = blk_elems + blk_elems / 4U + blk_elems / 4U;
      const std::size_t sgn_max = blk_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t1_sz = 0U, t2_sz = 0U, esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_cas_simd();
      const bool use_direct_aux = use_direct_lo && blk_elems >= 256U;
      detail::ZmmNtStreamer lo_nt;
      detail::ZmmNtStreamer m2_nt;
      detail::ZmmNtStreamer t0_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (use_direct_aux) {
          m2_nt.init(out_buf, cwr.pos() + 8U + blk_elems);
          t0_nt.init(out_buf, cwr.pos() + 8U + blk_elems + blk_elems / 4U);
          sgn_dst = cbuf + 8U;
        }
        detail::se5_s224_encode_avx512(work_ptr, blk_elems, enc_lut64, cbuf + 8U,
                                       cbuf + 8U + blk_elems,
                                       cbuf + 8U + blk_elems + blk_elems / 4U, sgn_dst, sign_mode,
                                       t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n, &lo_nt,
                                       use_direct_aux ? &m2_nt : nullptr,
                                       use_direct_aux ? &t0_nt : nullptr);
      } else
#endif
      {
        detail::se5_s224_encode(work_ptr, blk_elems, enc_lut64, cbuf + 8U, cbuf + 8U + blk_elems,
                                cbuf + 8U + blk_elems + blk_elems / 4U, sgn_dst, sign_mode, t1_tmp,
                                t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? sgn_max : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + t1_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t12_u32 = static_cast<std::uint32_t>(t1_sz | (t2_sz << 16U));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t12_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish(cwr, cbuf);
        bool ok_mid = false;
        if (use_direct_aux) {
          const std::size_t main_elems = blk_elems & ~std::size_t{255U};
          const std::size_t main_aux = main_elems / 4U;
          const std::size_t rem_aux = blk_elems / 4U - main_aux;
          m2_nt.finish_mid(cwr);
          ok_mid = cwr.write(cbuf + 8U + blk_elems + main_aux, rem_aux);
          if (ok_mid) {
            t0_nt.finish_mid(cwr);
            ok_mid = cwr.write(cbuf + 8U + blk_elems + blk_elems / 4U + main_aux, rem_aux) &&
                     cwr.write(sgn_dst, sgn_bytes);
          }
        } else {
          ok_mid = cwr.write(cbuf + 8U + blk_elems, (plane_sz - blk_elems) + sgn_bytes);
        }
        if (!ok_mid || !cwr.write(t1_tmp, t1_sz) || !cwr.write(t2_tmp, t2_sz) ||
            !cwr.write(esc_tmp, esc_n) || !cwr.write(work_ptr + blk_elems * 2U, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(t1_tmp, t1_sz) ||
          !cwr.write(t2_tmp, t2_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + blk_elems * 2U, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kFp32S324 || mode == Mode::kU16S324 ||
             mode == Mode::kFp32S44 || mode == Mode::kU16S44) {
    const bool is_fp32 = (mode == Mode::kFp32S324 || mode == Mode::kFp32S44);
    const bool is_s44 = (mode == Mode::kFp32S44 || mode == Mode::kU16S44);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    const std::size_t top_k = is_s44 ? 30U : 25U;
    if (out_off + top_k > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    const auto& src_cnt =
        is_fp32 ? (use_zero_mask ? cnt_fp32_nz : cnt_fp32)
                : (use_zero_mask ? cnt_u16_nz : cnt_u16);
    detail::fold_abs_counts(src_cnt, 256U, 0x80U, abs_cnt, pos_d, neg_d);
    std::uint8_t top[30]{};
    const std::size_t used = detail::build_top_abs(abs_cnt, 128U, top_k, top);
    std::memcpy(out_buf + out_off, top, top_k);
    out_off += top_k;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);
    alignas(64) std::uint8_t enc_lut128[128];
    std::memset(enc_lut128, static_cast<int>(top_k), 128U);
    for (std::size_t k = 0U; k < used; ++k) enc_lut128[top[k]] = static_cast<std::uint8_t>(k);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t t1_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * elem_size > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * elem_size;
      if (blk_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t raw_plane = is_fp32 ? (blk_elems * 3U) : blk_elems;
      const std::size_t t0_bytes = is_s44 ? (blk_elems / 2U) : (blk_elems / 4U + blk_elems / 8U);
      const std::size_t sgn_max = blk_elems / 8U;
      if (cwr.pos() + 8U + raw_plane + t0_bytes + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + raw_plane + t0_bytes;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t1_sz = 0U, t2_sz = 0U, esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (is_fp32) {
          if (is_s44) {
            detail::fp32_s324_or_s44_encode_avx512<true>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + blk_elems * 2U,
                cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
                esc_n, &lo_nt);
          } else {
            detail::fp32_s324_or_s44_encode_avx512<false>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + blk_elems * 2U,
                cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
                esc_n, &lo_nt);
          }
        } else {
          if (is_s44) {
            detail::u16_s324_or_s44_encode_avx512<true>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + raw_plane, sgn_dst,
                sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n, &lo_nt);
          } else {
            detail::u16_s324_or_s44_encode_avx512<false>(
                work_ptr, blk_elems, enc_lut128, cbuf + 8U, cbuf + 8U + raw_plane, sgn_dst,
                sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n, &lo_nt);
          }
        }
      } else
#endif
      if (is_fp32) {
        if (is_s44) {
          detail::fp32_s324_or_s44_encode<true>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                cbuf + 8U + blk_elems * 2U, cbuf + 8U + raw_plane,
                                                sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz,
                                                esc_tmp, esc_n);
        } else {
          detail::fp32_s324_or_s44_encode<false>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                 cbuf + 8U + blk_elems * 2U, cbuf + 8U + raw_plane,
                                                 sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz,
                                                 esc_tmp, esc_n);
        }
      } else {
        if (is_s44) {
          detail::u16_s324_or_s44_encode<true>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                               cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp,
                                               t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
        } else {
          detail::u16_s324_or_s44_encode<false>(work_ptr, blk_elems, enc_lut128, cbuf + 8U,
                                                cbuf + 8U + raw_plane, sgn_dst, sign_mode, t1_tmp,
                                                t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
        }
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? sgn_max : 0U;
      const std::size_t total_chunk =
          8U + raw_plane + t0_bytes + sgn_bytes + t1_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t12_u32 = static_cast<std::uint32_t>(is_s44 ? t1_sz : (t1_sz | (t2_sz << 16U)));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t12_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        const std::size_t lo_bytes = is_fp32 ? (blk_elems * 2U) : blk_elems;
        lo_nt.finish(cwr, cbuf);
        if (!cwr.write(cbuf + 8U + lo_bytes, (raw_plane - lo_bytes) + t0_bytes + sgn_bytes) ||
            !cwr.write(t1_tmp, t1_sz) || (!is_s44 && !cwr.write(t2_tmp, t2_sz)) ||
            !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + blk_elems * elem_size, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + raw_plane + t0_bytes + sgn_bytes) ||
          !cwr.write(t1_tmp, t1_sz) || (!is_s44 && !cwr.write(t2_tmp, t2_sz)) ||
          !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + blk_elems * elem_size, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kU16Se5S324 || mode == Mode::kU16Se5S44) {
    const bool is_s44 = (mode == Mode::kU16Se5S44);
    const std::size_t top_k = is_s44 ? 30U : 25U;
    if (out_off + top_k > cap_limit) return res;
    std::array<std::uint32_t, 128> abs_cnt{};
    std::uint32_t pos_d = 0U, neg_d = 0U;
    detail::fold_abs_counts(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U, 0x20U, abs_cnt, pos_d,
                            neg_d);
    std::uint8_t top[30]{};
    const std::size_t used_top = detail::build_top_abs(abs_cnt, 32U, top_k, top);
    std::uint8_t enc_lut64[64];
    std::memset(enc_lut64, static_cast<int>(top_k), sizeof(enc_lut64));
    for (std::size_t j = 0U; j < used_top; ++j) {
      enc_lut64[top[j] & 0x1FU] = static_cast<std::uint8_t>(j);
    }
    std::memcpy(out_buf + out_off, top, top_k);
    out_off += top_k;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t t1_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t t2_tmp[kChunkBytes / 4U + 64U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - work_elems * 2U;
      const std::uint8_t* tail_src = in + off + work_elems * 2U;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * 2U;
        tail_src = in + off + full_elems * 2U;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * 2U > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * 2U;
      if (blk_elems < 64U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * 2U)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t raw_m2 = blk_elems + blk_elems / 4U;
      const std::size_t t0_bytes = is_s44 ? (blk_elems / 2U) : (blk_elems / 4U + blk_elems / 8U);
      const std::size_t plane_sz = raw_m2 + t0_bytes;
      const std::size_t sgn_max = blk_elems / 8U;
      if (cwr.pos() + 8U + plane_sz + rem_bytes + tail_bytes > cap_limit) return res;
      std::uint8_t* const sgn_dst = cbuf + 8U + plane_sz;
      std::uint32_t sign_mode = kSignModeMixed;
      std::size_t t1_sz = 0U, t2_sz = 0U, esc_n = 0U;
#if METAFLUX_NVME_CODEC_X86_SIMD
      const bool use_direct_lo = enc_nt && (cwr.align_rem == 0U) && detail::has_cas_simd();
      detail::ZmmNtStreamer lo_nt;
      if (use_direct_lo) {
        lo_nt.init(out_buf, cwr.pos() + 8U);
        if (is_s44) {
          detail::se5_s324_or_s44_encode_avx512<true>(
              work_ptr, blk_elems, enc_lut64, cbuf + 8U, cbuf + 8U + blk_elems,
              cbuf + 8U + raw_m2, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
              esc_n, &lo_nt);
        } else {
          detail::se5_s324_or_s44_encode_avx512<false>(
              work_ptr, blk_elems, enc_lut64, cbuf + 8U, cbuf + 8U + blk_elems,
              cbuf + 8U + raw_m2, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp,
              esc_n, &lo_nt);
        }
      } else
#endif
      if (is_s44) {
        detail::se5_s324_or_s44_encode<true>(
            work_ptr, blk_elems, enc_lut64, cbuf + 8U, cbuf + 8U + blk_elems,
            cbuf + 8U + raw_m2, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
      } else {
        detail::se5_s324_or_s44_encode<false>(
            work_ptr, blk_elems, enc_lut64, cbuf + 8U, cbuf + 8U + blk_elems,
            cbuf + 8U + raw_m2, sgn_dst, sign_mode, t1_tmp, t1_sz, t2_tmp, t2_sz, esc_tmp, esc_n);
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? sgn_max : 0U;
      const std::size_t total_chunk =
          8U + plane_sz + sgn_bytes + t1_sz + t2_sz + esc_n + rem_bytes + tail_bytes;
      if (cwr.pos() + total_chunk > cap_limit) return res;
      const auto t12_u32 = static_cast<std::uint32_t>(is_s44 ? t1_sz : (t1_sz | (t2_sz << 16U)));
      const std::uint32_t esc_word =
          (sign_mode << kSignModeShift) | static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &t12_u32, 4U);
      std::memcpy(cbuf + 4U, &esc_word, 4U);
#if METAFLUX_NVME_CODEC_X86_SIMD
      if (use_direct_lo) {
        lo_nt.finish(cwr, cbuf);
        if (!cwr.write(cbuf + 8U + blk_elems, (plane_sz - blk_elems) + sgn_bytes) ||
            !cwr.write(t1_tmp, t1_sz) || (!is_s44 && !cwr.write(t2_tmp, t2_sz)) ||
            !cwr.write(esc_tmp, esc_n) ||
            !cwr.write(work_ptr + blk_elems * 2U, rem_bytes) ||
            !cwr.write(tail_src, tail_bytes)) {
          return res;
        }
      } else
#endif
      if (!cwr.write(cbuf, 8U + plane_sz + sgn_bytes) || !cwr.write(t1_tmp, t1_sz) ||
          (!is_s44 && !cwr.write(t2_tmp, t2_sz)) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + blk_elems * 2U, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else if (mode == Mode::kU16Se5Pal4) {
    constexpr std::size_t kPalSize = 16U;
    if (out_off + kPalSize > cap_limit) return res;
    std::uint8_t sym_to_code[256]{};
    std::uint8_t code_to_sym[16]{};
    detail::build_top_palette(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U, kPalSize - 1U,
                              sym_to_code, code_to_sym);
    std::memcpy(out_buf + out_off, code_to_sym, kPalSize);
    out_off += kPalSize;
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    alignas(64) std::uint8_t esc_tmp[kChunkBytes / 2U + 64U];
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - work_elems * 2U;
      const std::uint8_t* tail_src = in + off + work_elems * 2U;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * 2U;
        tail_src = in + off + full_elems * 2U;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * 2U > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t pal_elems = work_elems & ~std::size_t{3U};
      const std::size_t rem_bytes = (work_elems - pal_elems) * 2U;
      if (pal_elems < 16U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * 2U)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }
      const std::size_t fixed_sz = pal_elems + pal_elems / 4U + pal_elems / 2U;
      if (cwr.pos() + 4U + fixed_sz + rem_bytes + tail_bytes > cap_limit) return res;
      const std::size_t esc_n = detail::se5_pal4_encode(
          work_ptr, pal_elems, sym_to_code, cbuf + 4U, cbuf + 4U + pal_elems,
          cbuf + 4U + pal_elems + pal_elems / 4U, esc_tmp);
      if (cwr.pos() + 4U + fixed_sz + esc_n + rem_bytes + tail_bytes > cap_limit) return res;
      const auto ec32 = static_cast<std::uint32_t>(esc_n);
      std::memcpy(cbuf, &ec32, 4U);
      if (!cwr.write(cbuf, 4U + fixed_sz) || !cwr.write(esc_tmp, esc_n) ||
          !cwr.write(work_ptr + pal_elems * 2U, rem_bytes) ||
          !cwr.write(tail_src, tail_bytes)) {
        return res;
      }
    }
    out_off = cwr.finalize();
  } else {
    const bool is_se5 = (mode == Mode::kU16Se5Huff10);
    const std::size_t elem_size = (mode == Mode::kFp32Huff10) ? 4U : 2U;
    detail::HuffTables tbl{};
    if (mode == Mode::kFp32Huff10) {
      detail::build_huff_tables(use_zero_mask ? cnt_fp32_nz : cnt_fp32, 256U,
                                /*fill_all_syms=*/false, tbl);
      if (out_off + kPackedLensBytes > cap_limit) return res;
      detail::pack_lens(tbl.len, out_buf + out_off);
      out_off += kPackedLensBytes;
    } else if (is_se5) {
      detail::build_huff_tables(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U,
                                /*fill_all_syms=*/true, tbl);
      if (out_off + kPackedLens64Bytes > cap_limit) return res;
      detail::pack_lens64(tbl.len, out_buf + out_off);
      out_off += kPackedLens64Bytes;
    } else {
      detail::build_huff_tables(use_zero_mask ? cnt_u16_nz : cnt_u16, 256U,
                                /*fill_all_syms=*/false, tbl);
      if (out_off + kPackedLensBytes > cap_limit) return res;
      detail::pack_lens(tbl.len, out_buf + out_off);
      out_off += kPackedLensBytes;
    }
    cwr.init(out_buf, cap_limit, out_off, enc_nt);

    alignas(64) std::array<std::uint32_t, 256> cl{};
    detail::build_cl_table(tbl, cl);
    alignas(64) std::uint8_t cbuf[kChunkBytes];
    alignas(64) std::uint8_t huff_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t hi_tmp[kChunkBytes / 2U + 64U];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    detail::ChunkEsc esc_buf[kMaxChunkEsc];
    const double h_mode = is_se5
                              ? detail::estimate_entropy_bits(use_zero_mask ? cnt_se5_nz : cnt_se5,
                                                              64U, use_zero_mask ? nz_u16_cnt : total_u16)
                              : ((mode == Mode::kFp32Huff10)
                                     ? detail::estimate_entropy_bits(
                                           use_zero_mask ? cnt_fp32_nz : cnt_fp32, 256U,
                                           use_zero_mask ? nz_f32_cnt : total_u32)
                                     : detail::estimate_entropy_bits(
                                           use_zero_mask ? cnt_u16_nz : cnt_u16, 256U,
                                           use_zero_mask ? nz_u16_cnt : total_u16));
    const bool skip_huff = (!is_se5 && h_mode > 7.75);

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }

      const std::uint8_t* work_ptr = in + off;
      std::size_t work_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - work_elems * elem_size;
      const std::uint8_t* tail_src = in + off + work_elems * elem_size;

      if (use_zero_mask) {
        const std::size_t full_elems = (work_elems / 32U) * 32U;
        if (full_elems == 0U) {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(in + off, cbytes)) {
            return res;
          }
          continue;
        }
        tail_bytes = cbytes - full_elems * elem_size;
        tail_src = in + off + full_elems * elem_size;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            (elem_size == 4U)
                ? detail::fp32_zero_compress(in + off, full_elems, mask_tmp, nz_tmp)
                : detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        const std::size_t saved_bytes = (full_elems - nz_elems) * elem_size;
        if (saved_bytes > mask_bytes) {
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
              !cwr.write(mask_tmp, mask_bytes)) {
            return res;
          }
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          const std::uint32_t tag = kChunkDenseNoMask;
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U)) {
            return res;
          }
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      if (work_elems < 16U) {
        if ((work_elems > 0U && !cwr.write(work_ptr, work_elems * elem_size)) ||
            (tail_bytes > 0U && !cwr.write(tail_src, tail_bytes))) {
          return res;
        }
        continue;
      }

      const std::size_t se5_elems = is_se5 ? (work_elems & ~std::size_t{3U}) : work_elems;
      const std::size_t se5_rem_bytes = (work_elems - se5_elems) * elem_size;
      const std::size_t raw_plane = is_se5
                                        ? (se5_elems + se5_elems / 4U + se5_rem_bytes + tail_bytes)
                                        : (work_elems * (elem_size - 1U) + tail_bytes);
      if (cwr.pos() + raw_plane + 4U >= cap_limit) return res;
      if (mode == Mode::kFp32Huff10) {
        detail::split_fp32(work_ptr, work_elems, cbuf, cbuf + work_elems * 2U, hi_tmp);
      } else if (is_se5) {
        detail::split_fp16_se5(work_ptr, se5_elems, cbuf, cbuf + se5_elems, hi_tmp);
        if (se5_rem_bytes > 0U) {
          std::memcpy(cbuf + se5_elems + se5_elems / 4U, work_ptr + se5_elems * elem_size,
                      se5_rem_bytes);
        }
      } else {
        detail::split_u16(work_ptr, work_elems, cbuf, hi_tmp);
      }
      if (tail_bytes > 0U) {
        std::memcpy(cbuf + raw_plane - tail_bytes, tail_src, tail_bytes);
      }

      const std::size_t huff_in_elems = is_se5 ? se5_elems : work_elems;
      const std::size_t raw_sym_bytes = is_se5 ? (se5_elems * 3U / 4U) : huff_in_elems;
      const std::size_t huff_out_cap =
          std::min<std::size_t>(sizeof(huff_tmp), cap_limit - (cwr.pos() + raw_plane + 4U));
      std::size_t esc_count = 0U;
      const std::size_t csz =
          skip_huff
              ? 0U
              : detail::huff4_encode(hi_tmp, huff_in_elems, tbl, cl.data(), is_se5, huff_tmp,
                                     huff_out_cap, esc_buf, esc_count);
      const std::size_t esc_tail_bytes = (esc_count > 0U) ? (2U + esc_count * 3U) : 0U;
      if (csz == 0U || csz + esc_tail_bytes >= raw_sym_bytes || csz > kChunkSizeMask ||
          csz + esc_tail_bytes > huff_out_cap) {
        const std::uint32_t tag = kChunkFlagRaw | static_cast<std::uint32_t>(huff_in_elems);
        if (!cwr.write(cbuf, raw_plane) ||
            !cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
            !cwr.write(hi_tmp, huff_in_elems)) {
          return res;
        }
      } else {
        const std::uint32_t tag =
            ((esc_count == 0U) ? kChunkFlagNoEsc : 0U) | static_cast<std::uint32_t>(csz);
        if (!cwr.write(cbuf, raw_plane) ||
            !cwr.write(reinterpret_cast<const std::uint8_t*>(&tag), 4U) ||
            !cwr.write(huff_tmp, csz)) {
          return res;
        }
        if (esc_count > 0U) {
          const auto ec16 = static_cast<std::uint16_t>(esc_count);
          if (!cwr.write(reinterpret_cast<const std::uint8_t*>(&ec16), 2U)) return res;
          std::uint8_t ep_tmp[kMaxChunkEsc * 3U];
          for (std::size_t e = 0U; e < esc_count; ++e) {
            std::memcpy(ep_tmp + e * 3U, &esc_buf[e].idx, 2U);
            ep_tmp[e * 3U + 2U] = esc_buf[e].val;
          }
          if (!cwr.write(ep_tmp, esc_count * 3U)) return res;
        }
      }
    }
    out_off = cwr.finalize();
  }

  const std::uint64_t exact = static_cast<std::uint64_t>(out_off);
  const std::uint64_t bucket =
      (exact >= kReuseBucketMinBytes)
          ? ((mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4 || mode == Mode::kU16Se5Pal4 ||
              mode == Mode::kFp32Cas4 || mode == Mode::kU16Cas4 || mode == Mode::kU16Se5S22 ||
              mode == Mode::kFp32S24 || mode == Mode::kU16S24 || mode == Mode::kU16Se5S224 ||
              mode == Mode::kFp32S122 || mode == Mode::kU16S122 || mode == Mode::kFp32S224 ||
              mode == Mode::kU16S224 || mode == Mode::kFp32S324 || mode == Mode::kU16S324 ||
              mode == Mode::kU16Se5S324 || mode == Mode::kFp32S44 || mode == Mode::kU16S44 ||
              mode == Mode::kU16Se5S44 || mode == Mode::kFp32Exp8Cas4 ||
              mode == Mode::kU16Exp8Cas4 || mode == Mode::kFp32Exp8S224 ||
              mode == Mode::kU16Exp8S224 || mode == Mode::kFp32Exp8Pal1 ||
              mode == Mode::kU16Exp8Pal1 || mode == Mode::kU16S144 ||
              mode == Mode::kFp32Rans7 || mode == Mode::kU16Rans7 ||
              mode == Mode::kFp32Exp8Rans7 || mode == Mode::kU16Exp8Rans7 ||
              mode == Mode::kU16Se5Rans7)
                 ? UINT64_C(16384)
                 : kReuseBucketBytes)
          : kAlign4K;
  const std::uint64_t stored = detail::align_up_u64(exact, bucket);
  const std::uint64_t min_savings =
      (mode == Mode::kZeroBitmap) ? UINT64_C(4096)
                                  : std::max<std::uint64_t>(UINT64_C(4096), raw_bytes / UINT64_C(20));
  if (stored >= raw_bytes || (raw_bytes - stored) < min_savings ||
      stored > static_cast<std::uint64_t>(out_cap)) {
    return res;
  }
  if (stored > exact) {
    std::memset(out_buf + exact, 0, static_cast<std::size_t>(stored - exact));
  }

  Header hdr{};
  hdr.magic = kMagic;
  hdr.version = kVersion;
  hdr.mode = static_cast<std::uint8_t>(mode);
  hdr.chunk_shift = static_cast<std::uint8_t>(kChunkShift);
  hdr.flags = hdr_flags;
  hdr.chunk_count = static_cast<std::uint32_t>(n_chunks);
  hdr.raw_bytes = raw_bytes;
  hdr.comp_bytes = exact;
  hdr.zero_chunks = zero_chunks;
  std::memcpy(out_buf, &hdr, sizeof(hdr));

  res.compressed = true;
  res.mode = mode;
  res.zero_masked = use_zero_mask;
  res.exact_comp_bytes = exact;
  res.stored_bytes = stored;
  res.zero_chunks = zero_chunks;
  return res;
}

// Strictly validates header, flags, lengths, palette/Huffman tables, masks, escapes, and exact size.
[[nodiscard]] inline bool decompress(const void* comp, std::size_t comp_cap, void* out_dst,
                                     std::uint64_t expected_raw_bytes,
                                     std::uint64_t* out_zero_chunks = nullptr) noexcept {
  if (comp == nullptr || out_dst == nullptr || comp_cap < sizeof(Header)) {
    return false;
  }
  Header hdr{};
  std::memcpy(&hdr, comp, sizeof(hdr));
  if (hdr.magic != kMagic || hdr.version != kVersion || hdr.chunk_shift != kChunkShift ||
      hdr.raw_bytes != expected_raw_bytes || hdr.comp_bytes < sizeof(Header) ||
      hdr.comp_bytes > static_cast<std::uint64_t>(comp_cap) || hdr.raw_bytes == 0U ||
      hdr.raw_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return false;
  }
  if ((hdr.flags & ~(kFlagHasEscapes | kFlagZeroMask)) != 0U) {
    return false;
  }
  const auto mode = static_cast<Mode>(hdr.mode);
  if (mode != Mode::kZeroBitmap && mode != Mode::kFp32Huff10 && mode != Mode::kU16Huff10 &&
      mode != Mode::kFp32Pal4 && mode != Mode::kU16Pal4 && mode != Mode::kU16Se5Huff10 &&
      mode != Mode::kU16Se5Pal4 && mode != Mode::kFp32Cas4 && mode != Mode::kU16Cas4 &&
      mode != Mode::kU16Se5S22 && mode != Mode::kFp32S24 && mode != Mode::kU16S24 &&
      mode != Mode::kU16Se5S224 && mode != Mode::kFp32S122 && mode != Mode::kU16S122 &&
      mode != Mode::kFp32S224 && mode != Mode::kU16S224 && mode != Mode::kFp32S324 &&
      mode != Mode::kU16S324 && mode != Mode::kU16Se5S324 && mode != Mode::kFp32S44 &&
      mode != Mode::kU16S44 && mode != Mode::kU16Se5S44 && mode != Mode::kFp32Exp8Cas4 &&
      mode != Mode::kU16Exp8Cas4 && mode != Mode::kFp32Exp8S224 && mode != Mode::kU16Exp8S224 &&
      mode != Mode::kFp32Exp8Pal1 && mode != Mode::kU16Exp8Pal1 && mode != Mode::kU16S144 &&
      mode != Mode::kFp32Rans7 && mode != Mode::kU16Rans7 && mode != Mode::kFp32Exp8Rans7 &&
      mode != Mode::kU16Exp8Rans7 && mode != Mode::kU16Se5Rans7) {
    return false;
  }
  const bool use_zero_mask = (hdr.flags & kFlagZeroMask) != 0U;
  if (use_zero_mask && mode == Mode::kZeroBitmap) {
    return false;
  }
  if ((hdr.flags & kFlagHasEscapes) != 0U) {
    return false;
  }
  const std::size_t n = static_cast<std::size_t>(hdr.raw_bytes);
  const std::size_t n_chunks = (n + kChunkBytes - 1U) / kChunkBytes;
  if (hdr.chunk_count != static_cast<std::uint32_t>(n_chunks)) {
    return false;
  }
  const std::size_t bitmap_bytes = (n_chunks + 7U) / 8U;
  std::size_t comp_end = static_cast<std::size_t>(hdr.comp_bytes);
  if (sizeof(Header) + bitmap_bytes > comp_end) {
    return false;
  }
  const auto* in = static_cast<const std::uint8_t*>(comp);
  auto* dst = static_cast<std::uint8_t*>(out_dst);
  const std::uintptr_t in_addr = reinterpret_cast<std::uintptr_t>(in);
  const std::uintptr_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
  bool in_place = (in_addr > dst_addr) && (in_addr < dst_addr + n);
  if (in_addr <= dst_addr && in_addr + comp_end > dst_addr) {
    return false;
  }
  std::uint8_t bitmap_copy[512]{};
  const std::uint8_t* bitmap = in + sizeof(Header);
  if (in_place) {
    if (bitmap_bytes > sizeof(bitmap_copy)) {
      return false;
    }
    std::memcpy(bitmap_copy, bitmap, bitmap_bytes);
    bitmap = bitmap_copy;
  }
  std::size_t in_off = sizeof(Header) + bitmap_bytes;
  std::uint8_t tail_stack[kChunkBytes * 2U + 64U];
  CompSlab tail_heap;
  auto stage_if_overlap = [&](std::size_t out_end) noexcept -> bool {
    if (__builtin_expect(!in_place, 1)) {
      return true;
    }
    const std::uintptr_t cur_in = reinterpret_cast<std::uintptr_t>(in) + in_off;
    const std::uintptr_t cur_dst_end = dst_addr + out_end;
    if (__builtin_expect(cur_in >= cur_dst_end, 1)) {
      return true;
    }
    const std::size_t rem = comp_end - in_off;
    if (rem > 0U) {
      if (rem <= sizeof(tail_stack)) {
        std::memmove(tail_stack, in + in_off, rem);
        in = tail_stack;
      } else {
        if (!tail_heap.ensure(rem)) {
          return false;
        }
        std::memmove(tail_heap.data(), in + in_off, rem);
        in = tail_heap.data();
      }
    }
    in_off = 0U;
    comp_end = rem;
    in_place = false;
    return true;
  };
  const bool use_nt =
#if METAFLUX_NVME_CODEC_X86_SIMD
      (n >= (std::size_t{2U} * 1024U * 1024U)) && ((dst_addr & 63U) == 0U) &&
      detail::has_avx512bw();
#else
      false;
#endif
  detail::NtSfenceGuard nt_guard{use_nt};
  if (out_zero_chunks != nullptr) {
    *out_zero_chunks = hdr.zero_chunks;
  }

  if (mode == Mode::kZeroBitmap) {
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) {
          detail::nt_zero_bytes(dst + off, cbytes);
        } else {
          std::memset(dst + off, 0, cbytes);
        }
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      if (cbytes > comp_end - in_off) return false;
      if (use_nt && (cbytes & 63U) == 0U &&
          (!in_place ||
           reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U)) {
        detail::nt_stream_bytes(dst + off, in + in_off, cbytes);
      } else {
        std::memcpy(dst + off, in + in_off, cbytes);
      }
      in_off += cbytes;
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4) {
    const std::size_t elem_size = (mode == Mode::kFp32Pal4) ? 4U : 2U;
    constexpr std::size_t kPalSize = 16U;
    if (kPalSize > comp_end - in_off) return false;
    std::uint8_t code_to_sym[16]{};
    std::memcpy(code_to_sym, in + in_off, kPalSize);
    in_off += kPalSize;
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t pal_elems = work_elems & ~std::size_t{15U};
      const std::size_t rem_bytes = (work_elems - pal_elems) * elem_size;
      if (pal_elems < 16U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t fixed_sz = (elem_size == 4U)
                                         ? (pal_elems * 2U + pal_elems + pal_elems / 2U)
                                         : (pal_elems + pal_elems / 2U);
        if (4U + fixed_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t esc_n = 0U;
        std::memcpy(&esc_n, in + in_off, 4U);
        if (static_cast<std::size_t>(esc_n) >
                comp_end - in_off - 4U - fixed_sz - rem_bytes - tail_bytes ||
            static_cast<std::size_t>(esc_n) > pal_elems) {
          return false;
        }
        const std::uint8_t* p0 = in + in_off + 4U;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (mode == Mode::kFp32Pal4)
                ? detail::fp32_pal4_decode(p0, p0 + pal_elems * 2U, p0 + pal_elems * 3U,
                                           p0 + fixed_sz, esc_n, code_to_sym, pal_elems, work_dst,
                                           can_nt)
                : detail::u16_pal4_decode(p0, p0 + pal_elems, p0 + fixed_sz, esc_n, code_to_sym,
                                          pal_elems, work_dst, can_nt);
        if (!ok) return false;
        std::size_t rd = in_off + 4U + fixed_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + pal_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Exp8Cas4 || mode == Mode::kU16Exp8Cas4) {
    const bool is_fp32 = (mode == Mode::kFp32Exp8Cas4);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (19U > comp_end - in_off) return false;
    std::uint8_t top[19]{};
    std::memcpy(top, in + in_off, 19U);
    in_off += 19U;
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : 0U;
        const std::size_t m7_bytes = (cas_elems / 64U) * 56U;
        const std::size_t plane_sz = lo_bytes + m7_bytes;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t aux_t2 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&aux_t2, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t aux_sz = static_cast<std::size_t>(aux_t2 & 0xFFFFU);
        const std::size_t t2_sz = static_cast<std::size_t>(aux_t2 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > cas_elems ||
            aux_sz > (cas_elems / 64U) * 24U || t2_sz > cas_elems / 2U) {
          return false;
        }
        const std::size_t m_bytes = cas_elems / 8U;
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes + m_bytes > avail) return false;
        if (aux_sz > avail - sgn_bytes - m_bytes) return false;
        if (t2_sz > avail - sgn_bytes - m_bytes - aux_sz) return false;
        if (esc_n > avail - sgn_bytes - m_bytes - aux_sz - t2_sz) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* m0_in = sgn_in + sgn_bytes;
        const std::uint8_t* aux_in = m0_in + m_bytes;
        const std::uint8_t* t2_in = aux_in + aux_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            is_fp32 ? detail::fp32_exp8_cas4_decode(p0, p0 + lo_bytes, sgn_in, sign_mode, m0_in,
                                                    aux_in, aux_sz, t2_in, t2_sz, esc_in, esc_n,
                                                    top, cas_elems, work_dst, can_nt)
                    : detail::u16_exp8_cas4_decode(p0, sgn_in, sign_mode, m0_in, aux_in, aux_sz,
                                                   t2_in, t2_sz, esc_in, esc_n, top, cas_elems,
                                                   work_dst, can_nt);
        if (!ok) return false;
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + m_bytes + aux_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Exp8S224 || mode == Mode::kU16Exp8S224) {
    const bool is_fp32 = (mode == Mode::kFp32Exp8S224);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (21U > comp_end - in_off) return false;
    alignas(64) std::uint8_t dec_lut64[64]{};
    std::memcpy(dec_lut64, in + in_off, 21U);
    in_off += 21U;
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : 0U;
        const std::size_t m7_bytes = (cas_elems / 64U) * 56U;
        const std::size_t plane_sz = lo_bytes + m7_bytes;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t1_t2 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t1_t2, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t t1_sz = static_cast<std::size_t>(t1_t2 & 0xFFFFU);
        const std::size_t t2_sz = static_cast<std::size_t>(t1_t2 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > cas_elems || t1_sz > cas_elems / 4U ||
            t2_sz > cas_elems / 2U) {
          return false;
        }
        const std::size_t m_bytes = cas_elems / 8U;
        const std::size_t b2_t0_bytes = cas_elems / 4U;
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes + b2_t0_bytes > avail) return false;
        if (t1_sz > avail - sgn_bytes - b2_t0_bytes) return false;
        if (t2_sz > avail - sgn_bytes - b2_t0_bytes - t1_sz) return false;
        if (esc_n > avail - sgn_bytes - b2_t0_bytes - t1_sz - t2_sz) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* b2_t0_in = sgn_in + sgn_bytes;
        const std::uint8_t* t1_in = b2_t0_in + b2_t0_bytes;
        const std::uint8_t* t2_in = t1_in + t1_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            is_fp32 ? detail::fp32_exp8_s224_decode(p0, p0 + lo_bytes, sgn_in, sign_mode, b2_t0_in,
                                                    t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                                                    dec_lut64, cas_elems, work_dst, can_nt)
                    : detail::u16_exp8_s224_decode(p0, sgn_in, sign_mode, b2_t0_in, t1_in, t1_sz,
                                                   t2_in, t2_sz, esc_in, esc_n, dec_lut64,
                                                   cas_elems, work_dst, can_nt);
        if (!ok) return false;
        std::size_t rd =
            in_off + 8U + plane_sz + sgn_bytes + b2_t0_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Exp8Pal1 || mode == Mode::kU16Exp8Pal1) {
    const bool is_fp32 = (mode == Mode::kFp32Exp8Pal1);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (2U > comp_end - in_off) return false;
    std::uint8_t top[2]{};
    std::memcpy(top, in + in_off, 2U);
    in_off += 2U;
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : 0U;
        const std::size_t m7_bytes = (cas_elems / 64U) * 56U;
        const std::size_t plane_sz = lo_bytes + m7_bytes;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t esc_word = 0U;
        std::uint32_t zero_pad = 0U;
        std::memcpy(&esc_word, in + in_off, 4U);
        std::memcpy(&zero_pad, in + in_off + 4U, 4U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (zero_pad != 0U || sign_mode > kSignModeMixed || esc_n > detail::kMaxPal1Esc ||
            esc_n > cas_elems) {
          return false;
        }
        const std::size_t m_bytes = cas_elems / 8U;
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
        const std::size_t esc_bytes = esc_n * 3U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes + m_bytes > avail || esc_bytes > avail - sgn_bytes - m_bytes) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* m0_in = sgn_in + sgn_bytes;
        const std::uint8_t* esc_in = m0_in + m_bytes;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            is_fp32 ? detail::fp32_exp8_pal1_decode(p0, p0 + lo_bytes, sgn_in, sign_mode, m0_in,
                                                    esc_in, esc_n, top, cas_elems, work_dst, can_nt)
                    : detail::u16_exp8_pal1_decode(p0, sgn_in, sign_mode, m0_in, esc_in, esc_n, top,
                                                   cas_elems, work_dst, can_nt);
        if (!ok) return false;
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + m_bytes + esc_bytes;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Rans7 || mode == Mode::kU16Rans7 || mode == Mode::kFp32Exp8Rans7 ||
      mode == Mode::kU16Exp8Rans7 || mode == Mode::kU16Se5Rans7) {
    const bool is_fp32 = (mode == Mode::kFp32Rans7 || mode == Mode::kFp32Exp8Rans7);
    const bool is_exp8 = (mode == Mode::kFp32Exp8Rans7 || mode == Mode::kU16Exp8Rans7);
    const bool is_se5 = (mode == Mode::kU16Se5Rans7);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    if (detail::kRans7HeaderBytes > comp_end - in_off) return false;
    detail::Rans7Table tbl{};
    if (!detail::build_rans7_decode_luts(in[in_off], in + in_off + 1U, tbl)) return false;
    in_off += detail::kRans7HeaderBytes;
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    std::uint16_t init_st[detail::kRans7Lanes];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{127U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 128U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : (is_exp8 ? 0U : cas_elems);
        const std::size_t p1_bytes = is_exp8 ? ((cas_elems / 64U) * 56U)
                                             : (is_fp32 ? cas_elems
                                                        : (is_se5 ? (cas_elems / 4U) : 0U));
        const std::size_t plane_sz = lo_bytes + p1_bytes;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t rsz32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&rsz32, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t rans_sz = static_cast<std::size_t>(rsz32);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > cas_elems || rans_sz > cas_elems) {
          return false;
        }
        const std::size_t m_bytes = cas_elems / 8U;
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes + detail::kRans7StateBytes > avail) return false;
        if (rans_sz > avail - sgn_bytes - detail::kRans7StateBytes) return false;
        if (esc_n > avail - sgn_bytes - detail::kRans7StateBytes - rans_sz) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* st_in = sgn_in + sgn_bytes;
        std::memcpy(init_st, st_in, detail::kRans7StateBytes);
        const std::uint8_t* rans_in = st_in + detail::kRans7StateBytes;
        const std::uint8_t* esc_in = rans_in + rans_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        bool ok = false;
        if (mode == Mode::kFp32Rans7) {
          ok = detail::rans7_decode<0>(p0, p0 + lo_bytes, sgn_in, sign_mode, init_st, rans_in,
                                       rans_sz, esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else if (mode == Mode::kU16Rans7) {
          ok = detail::rans7_decode<1>(p0, nullptr, sgn_in, sign_mode, init_st, rans_in, rans_sz,
                                       esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else if (mode == Mode::kFp32Exp8Rans7) {
          ok = detail::rans7_decode<2>(p0, p0 + lo_bytes, sgn_in, sign_mode, init_st, rans_in,
                                       rans_sz, esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else if (mode == Mode::kU16Se5Rans7) {
          ok = detail::rans7_decode<4>(p0, p0 + lo_bytes, sgn_in, sign_mode, init_st, rans_in,
                                       rans_sz, esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else {
          ok = detail::rans7_decode<3>(nullptr, p0, sgn_in, sign_mode, init_st, rans_in, rans_sz,
                                       esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        }
        if (!ok) return false;
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + detail::kRans7StateBytes + rans_sz +
                         esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kU16S144) {
    constexpr std::size_t elem_size = 2U;
    if (31U > comp_end - in_off) return false;
    alignas(64) std::uint8_t dec_lut64[64]{};
    std::memcpy(dec_lut64, in + in_off, 31U);
    in_off += 31U;
    for (int k = 0; k < 31; ++k) {
      if ((dec_lut64[k] & 0x80U) != 0U) return false;
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t plane_sz = cas_elems;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t1_t2 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t1_t2, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t t1_sz = static_cast<std::size_t>(t1_t2 & 0xFFFFU);
        const std::size_t t2_sz = static_cast<std::size_t>(t1_t2 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > cas_elems || t1_sz > cas_elems / 2U ||
            t2_sz > cas_elems / 2U) {
          return false;
        }
        const std::size_t m_bytes = cas_elems / 8U;
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes + m_bytes > avail) return false;
        if (t1_sz > avail - sgn_bytes - m_bytes) return false;
        if (t2_sz > avail - sgn_bytes - m_bytes - t1_sz) return false;
        if (esc_n > avail - sgn_bytes - m_bytes - t1_sz - t2_sz) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* m0_in = sgn_in + sgn_bytes;
        const std::uint8_t* t1_in = m0_in + m_bytes;
        const std::uint8_t* t2_in = t1_in + t1_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::u16_s144_decode(p0, m0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz,
                                     esc_in, esc_n, dec_lut64, cas_elems, work_dst, can_nt)) {
          return false;
        }
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + m_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                     can_nt_z)) {
          return false;
        }
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Cas4 || mode == Mode::kU16Cas4) {
    const std::size_t elem_size = (mode == Mode::kFp32Cas4) ? 4U : 2U;
    if (4U > comp_end - in_off) return false;
    std::uint8_t top[4]{};
    std::memcpy(top, in + in_off, 4U);
    in_off += 4U;
    for (int k = 0; k < 4; ++k) {
      if ((top[k] & 0x80U) != 0U) return false;
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t cas_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t plane_sz = (elem_size == 4U) ? (cas_elems * 3U) : cas_elems;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t aux_sz = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&aux_sz, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > cas_elems ||
            static_cast<std::size_t>(aux_sz) > (cas_elems / 64U) * 24U) {
          return false;
        }
        const std::size_t m_bytes = cas_elems / 8U;
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? m_bytes : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes + m_bytes > avail) return false;
        if (static_cast<std::size_t>(aux_sz) > avail - sgn_bytes - m_bytes) return false;
        if (esc_n > avail - sgn_bytes - m_bytes - aux_sz) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* m0_in = sgn_in + sgn_bytes;
        const std::uint8_t* aux_in = m0_in + m_bytes;
        const std::uint8_t* esc_in = aux_in + aux_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok = (mode == Mode::kFp32Cas4)
                            ? detail::fp32_cas4_decode(p0, p0 + cas_elems * 2U, sgn_in, sign_mode,
                                                       m0_in, aux_in, aux_sz, esc_in, esc_n, top,
                                                       cas_elems, work_dst, can_nt)
                            : detail::u16_cas4_decode(p0, sgn_in, sign_mode, m0_in, aux_in, aux_sz,
                                                      esc_in, esc_n, top, cas_elems, work_dst,
                                                      can_nt);
        if (!ok) return false;
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + m_bytes + aux_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32S24 || mode == Mode::kU16S24) {
    const std::size_t elem_size = (mode == Mode::kFp32S24) ? 4U : 2U;
    if (18U > comp_end - in_off) return false;
    std::uint8_t top[18]{};
    std::memcpy(top, in + in_off, 18U);
    in_off += 18U;
    alignas(64) std::uint8_t dec_lut64[64]{};
    for (int k = 0; k < 18; ++k) {
      if ((top[k] & 0x80U) != 0U) return false;
      dec_lut64[k] = top[k];
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t s24_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - s24_elems) * elem_size;
      if (s24_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t raw_plane = (elem_size == 4U) ? (s24_elems * 3U) : s24_elems;
        const std::size_t b2_bytes = s24_elems / 4U;
        if (8U + raw_plane + b2_bytes + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t2_sz = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t2_sz, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > s24_elems ||
            static_cast<std::size_t>(t2_sz) > (s24_elems / 64U) * 32U) {
          return false;
        }
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (s24_elems / 8U) : 0U;
        const std::size_t avail =
            comp_end - in_off - 8U - raw_plane - b2_bytes - rem_bytes - tail_bytes;
        if (sgn_bytes > avail) return false;
        if (static_cast<std::size_t>(t2_sz) > avail - sgn_bytes) return false;
        if (esc_n > avail - sgn_bytes - t2_sz) return false;
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* b2_t1 = p0 + raw_plane;
        const std::uint8_t* sgn_in = b2_t1 + b2_bytes;
        const std::uint8_t* t2_in = sgn_in + sgn_bytes;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (mode == Mode::kFp32S24)
                ? detail::fp32_s24_decode(p0, p0 + s24_elems * 2U, b2_t1, sgn_in, sign_mode, t2_in,
                                          t2_sz, esc_in, esc_n, dec_lut64, s24_elems, work_dst,
                                          can_nt)
                : detail::u16_s24_decode(p0, b2_t1, sgn_in, sign_mode, t2_in, t2_sz, esc_in, esc_n,
                                         dec_lut64, s24_elems, work_dst, can_nt);
        if (!ok) return false;
        std::size_t rd = in_off + 8U + raw_plane + b2_bytes + sgn_bytes + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + s24_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32S122 || mode == Mode::kU16S122 ||
      mode == Mode::kFp32S224 || mode == Mode::kU16S224) {
    const bool is_fp32 = (mode == Mode::kFp32S122 || mode == Mode::kFp32S224);
    const bool is_s224 = (mode == Mode::kFp32S224 || mode == Mode::kU16S224);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    const std::size_t top_k = is_s224 ? 21U : 7U;
    if (top_k > comp_end - in_off) return false;
    std::uint8_t top[21]{};
    std::memcpy(top, in + in_off, top_k);
    in_off += top_k;
    alignas(64) std::uint8_t dec_lut64[64]{};
    for (std::size_t k = 0U; k < top_k; ++k) {
      if ((top[k] & 0x80U) != 0U) return false;
      dec_lut64[k] = top[k];
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * elem_size;
      if (blk_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t raw_plane = is_fp32 ? (blk_elems * 3U) : blk_elems;
        const std::size_t t0_bytes = is_s224 ? (blk_elems / 4U) : (blk_elems / 8U);
        if (8U + raw_plane + t0_bytes + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t12_u32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t12_u32, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t t1_sz = static_cast<std::size_t>(t12_u32 & 0xFFFFU);
        const std::size_t t2_sz = static_cast<std::size_t>(t12_u32 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        const std::size_t max_t1 = (blk_elems / 64U) * 16U;
        const std::size_t max_t2 = is_s224 ? ((blk_elems / 64U) * 32U) : ((blk_elems / 64U) * 16U);
        if (sign_mode > kSignModeMixed || esc_n > blk_elems || t1_sz > max_t1 || t2_sz > max_t2) {
          return false;
        }
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (blk_elems / 8U) : 0U;
        const std::size_t avail =
            comp_end - in_off - 8U - raw_plane - t0_bytes - rem_bytes - tail_bytes;
        if (sgn_bytes > avail || t1_sz > avail - sgn_bytes || t2_sz > avail - sgn_bytes - t1_sz ||
            esc_n > avail - sgn_bytes - t1_sz - t2_sz) {
          return false;
        }
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* t0_in = p0 + raw_plane;
        const std::uint8_t* sgn_in = t0_in + t0_bytes;
        const std::uint8_t* t1_in = sgn_in + sgn_bytes;
        const std::uint8_t* t2_in = t1_in + t1_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        bool ok = false;
        if (is_fp32) {
          ok = is_s224
                   ? detail::fp32_s122_or_s224_decode<true>(
                         p0, p0 + blk_elems * 2U, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                         t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt)
                   : detail::fp32_s122_or_s224_decode<false>(
                         p0, p0 + blk_elems * 2U, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                         t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt);
        } else {
          ok = is_s224
                   ? detail::u16_s122_or_s224_decode<true>(
                         p0, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                         dec_lut64, blk_elems, work_dst, can_nt)
                   : detail::u16_s122_or_s224_decode<false>(
                         p0, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                         dec_lut64, blk_elems, work_dst, can_nt);
        }
        if (!ok) return false;
        std::size_t rd = in_off + 8U + raw_plane + t0_bytes + sgn_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + blk_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32S324 || mode == Mode::kU16S324 ||
      mode == Mode::kFp32S44 || mode == Mode::kU16S44) {
    const bool is_fp32 = (mode == Mode::kFp32S324 || mode == Mode::kFp32S44);
    const bool is_s44 = (mode == Mode::kFp32S44 || mode == Mode::kU16S44);
    const std::size_t elem_size = is_fp32 ? 4U : 2U;
    const std::size_t top_k = is_s44 ? 30U : 25U;
    if (top_k > comp_end - in_off) return false;
    std::uint8_t top[30]{};
    std::memcpy(top, in + in_off, top_k);
    in_off += top_k;
    alignas(64) std::uint8_t dec_lut64[64]{};
    for (std::size_t k = 0U; k < top_k; ++k) {
      if ((top[k] & 0x80U) != 0U) return false;
      dec_lut64[k] = top[k];
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * elem_size;
      if (blk_elems < 64U) {
        const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                      tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t raw_plane = is_fp32 ? (blk_elems * 3U) : blk_elems;
        const std::size_t t0_bytes = is_s44 ? (blk_elems / 2U) : (blk_elems / 4U + blk_elems / 8U);
        if (8U + raw_plane + t0_bytes + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t12_u32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t12_u32, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t t1_sz = is_s44 ? static_cast<std::size_t>(t12_u32)
                                         : static_cast<std::size_t>(t12_u32 & 0xFFFFU);
        const std::size_t t2_sz = is_s44 ? 0U : static_cast<std::size_t>(t12_u32 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        const std::size_t max_t1 = is_s44 ? ((blk_elems / 64U) * 32U) : ((blk_elems / 64U) * 16U);
        const std::size_t max_t2 = is_s44 ? 0U : ((blk_elems / 64U) * 32U);
        if (sign_mode > kSignModeMixed || esc_n > blk_elems || t1_sz > max_t1 || t2_sz > max_t2) {
          return false;
        }
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (blk_elems / 8U) : 0U;
        const std::size_t avail =
            comp_end - in_off - 8U - raw_plane - t0_bytes - rem_bytes - tail_bytes;
        if (sgn_bytes > avail || t1_sz > avail - sgn_bytes || t2_sz > avail - sgn_bytes - t1_sz ||
            esc_n > avail - sgn_bytes - t1_sz - t2_sz) {
          return false;
        }
        const std::uint8_t* p0 = in + in_off + 8U;
        const std::uint8_t* t0_in = p0 + raw_plane;
        const std::uint8_t* sgn_in = t0_in + t0_bytes;
        const std::uint8_t* t1_in = sgn_in + sgn_bytes;
        const std::uint8_t* t2_in = t1_in + t1_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        bool ok = false;
        if (is_fp32) {
          ok = is_s44
                   ? detail::fp32_s324_or_s44_decode<true>(
                         p0, p0 + blk_elems * 2U, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                         t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt)
                   : detail::fp32_s324_or_s44_decode<false>(
                         p0, p0 + blk_elems * 2U, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                         t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt);
        } else {
          ok = is_s44
                   ? detail::u16_s324_or_s44_decode<true>(
                         p0, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                         dec_lut64, blk_elems, work_dst, can_nt)
                   : detail::u16_s324_or_s44_decode<false>(
                         p0, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                         dec_lut64, blk_elems, work_dst, can_nt);
        }
        if (!ok) return false;
        std::size_t rd = in_off + 8U + raw_plane + t0_bytes + sgn_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + blk_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kU16Se5S324 || mode == Mode::kU16Se5S44) {
    const bool is_s44 = (mode == Mode::kU16Se5S44);
    const std::size_t top_k = is_s44 ? 30U : 25U;
    if (top_k > comp_end - in_off) return false;
    std::uint8_t top[30]{};
    alignas(64) std::uint8_t dec_lut64[64]{};
    std::memcpy(top, in + in_off, top_k);
    in_off += top_k;
    for (std::size_t k = 0U; k < top_k; ++k) {
      if ((top[k] & 0xE0U) != 0U) return false;
      dec_lut64[k] = top[k];
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - full_elems * 2U;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / 2U) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * 2U;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * 2U;
      if (blk_elems < 64U) {
        const std::size_t raw_chunk = work_elems * 2U + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * 2U);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + in_off + work_elems * 2U, tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t raw_m2 = blk_elems + blk_elems / 4U;
        const std::size_t t0_bytes = is_s44 ? (blk_elems / 2U) : (blk_elems / 4U + blk_elems / 8U);
        const std::size_t plane_sz = raw_m2 + t0_bytes;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t12_u32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t12_u32, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t t1_sz = is_s44 ? static_cast<std::size_t>(t12_u32)
                                         : static_cast<std::size_t>(t12_u32 & 0xFFFFU);
        const std::size_t t2_sz = is_s44 ? 0U : static_cast<std::size_t>(t12_u32 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        const std::size_t max_t1 = is_s44 ? ((blk_elems / 64U) * 32U) : ((blk_elems / 64U) * 16U);
        const std::size_t max_t2 = is_s44 ? 0U : ((blk_elems / 64U) * 32U);
        if (sign_mode > kSignModeMixed || esc_n > blk_elems || t1_sz > max_t1 || t2_sz > max_t2) {
          return false;
        }
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (blk_elems / 8U) : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes > avail || t1_sz > avail - sgn_bytes || t2_sz > avail - sgn_bytes - t1_sz ||
            esc_n > avail - sgn_bytes - t1_sz - t2_sz) {
          return false;
        }
        const std::uint8_t* lo_in = in + in_off + 8U;
        const std::uint8_t* m2_in = lo_in + blk_elems;
        const std::uint8_t* t0_in = m2_in + blk_elems / 4U;
        const std::uint8_t* sgn_in = t0_in + t0_bytes;
        const std::uint8_t* t1_in = sgn_in + sgn_bytes;
        const std::uint8_t* t2_in = t1_in + t1_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        const bool ok =
            is_s44 ? detail::se5_s324_or_s44_decode<true>(
                         lo_in, m2_in, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz,
                         esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt)
                   : detail::se5_s324_or_s44_decode<false>(
                         lo_in, m2_in, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz,
                         esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt);
        if (!ok) return false;
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + blk_elems * 2U, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * 2U, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * 2U & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                     can_nt_z)) {
          return false;
        }
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kU16Se5S224) {
    if (21U > comp_end - in_off) return false;
    std::uint8_t top[21]{};
    alignas(64) std::uint8_t dec_lut64[64]{};
    std::memcpy(top, in + in_off, 21U);
    in_off += 21U;
    for (int k = 0; k < 21; ++k) {
      if ((top[k] & 0xE0U) != 0U) return false;
      dec_lut64[k] = top[k];
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - full_elems * 2U;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / 2U) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * 2U;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * 2U;
      if (blk_elems < 64U) {
        const std::size_t raw_chunk = work_elems * 2U + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * 2U);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + in_off + work_elems * 2U, tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t plane_sz = blk_elems + blk_elems / 4U + blk_elems / 4U;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t12_u32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t12_u32, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::size_t t1_sz = static_cast<std::size_t>(t12_u32 & 0xFFFFU);
        const std::size_t t2_sz = static_cast<std::size_t>(t12_u32 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > blk_elems ||
            t1_sz > (blk_elems / 64U) * 16U || t2_sz > (blk_elems / 64U) * 32U) {
          return false;
        }
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (blk_elems / 8U) : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes > avail || t1_sz > avail - sgn_bytes || t2_sz > avail - sgn_bytes - t1_sz ||
            esc_n > avail - sgn_bytes - t1_sz - t2_sz) {
          return false;
        }
        const std::uint8_t* lo_in = in + in_off + 8U;
        const std::uint8_t* m2_in = lo_in + blk_elems;
        const std::uint8_t* b2_t0 = m2_in + blk_elems / 4U;
        const std::uint8_t* sgn_in = b2_t0 + blk_elems / 4U;
        const std::uint8_t* t1_in = sgn_in + sgn_bytes;
        const std::uint8_t* t2_in = t1_in + t1_sz;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::se5_s224_decode(lo_in, m2_in, b2_t0, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                                     t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst,
                                     can_nt)) {
          return false;
        }
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + blk_elems * 2U, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * 2U, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * 2U & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                     can_nt_z)) {
          return false;
        }
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kU16Se5S22) {
    if (6U > comp_end - in_off) return false;
    std::uint8_t top[6]{};
    std::uint8_t dec_lut16[16]{};
    std::memcpy(top, in + in_off, 6U);
    in_off += 6U;
    for (int k = 0; k < 6; ++k) {
      if ((top[k] & 0xE0U) != 0U) return false;
      dec_lut16[k] = top[k];
    }
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - full_elems * 2U;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / 2U) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * 2U;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t s22_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - s22_elems) * 2U;
      if (s22_elems < 64U) {
        const std::size_t raw_chunk = work_elems * 2U + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * 2U);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + in_off + work_elems * 2U, tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t plane_sz = s22_elems + s22_elems / 4U + s22_elems / 4U;
        if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t t2_sz = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t2_sz, in + in_off, 4U);
        std::memcpy(&esc_word, in + in_off + 4U, 4U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        if (sign_mode > kSignModeMixed || esc_n > s22_elems ||
            static_cast<std::size_t>(t2_sz) > (s22_elems / 64U) * 16U) {
          return false;
        }
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (s22_elems / 8U) : 0U;
        const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
        if (sgn_bytes > avail) return false;
        if (static_cast<std::size_t>(t2_sz) > avail - sgn_bytes) return false;
        if (esc_n > avail - sgn_bytes - t2_sz) return false;
        const std::uint8_t* lo_in = in + in_off + 8U;
        const std::uint8_t* m2_in = lo_in + s22_elems;
        const std::uint8_t* b2_in = m2_in + s22_elems / 4U;
        const std::uint8_t* sgn_in = b2_in + s22_elems / 4U;
        const std::uint8_t* t2_in = sgn_in + sgn_bytes;
        const std::uint8_t* esc_in = t2_in + t2_sz;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::se5_s22_decode(lo_in, m2_in, b2_in, sgn_in, sign_mode, t2_in, t2_sz, esc_in,
                                    esc_n, dec_lut16, s22_elems, work_dst, can_nt)) {
          return false;
        }
        std::size_t rd = in_off + 8U + plane_sz + sgn_bytes + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + s22_elems * 2U, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * 2U, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * 2U & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                     can_nt_z)) {
          return false;
        }
      }
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kU16Se5Pal4) {
    constexpr std::size_t kPalSize = 16U;
    if (kPalSize > comp_end - in_off) return false;
    std::uint8_t code_to_sym[16]{};
    std::memcpy(code_to_sym, in + in_off, kPalSize);
    in_off += kPalSize;
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (!stage_if_overlap(off + cbytes)) return false;
      std::size_t full_elems = cbytes / 2U;
      std::size_t tail_bytes = cbytes - full_elems * 2U;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::size_t mask_bytes = 0U;
      std::uint8_t* work_dst = dst + off;

      if (use_zero_mask) {
        full_elems = ((cbytes / 2U) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * 2U;
        if (4U > comp_end - in_off) return false;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + in_off, 4U);
        in_off += 4U;
        if (full_elems == 0U) {
          if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
          std::memcpy(dst + off, in + in_off, cbytes);
          in_off += cbytes;
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          if (work_elems > full_elems) return false;
          mask_bytes = full_elems / 8U;
          if (mask_bytes > comp_end - in_off) return false;
          mask_ptr = in + in_off;
          in_off += mask_bytes;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }

      const std::size_t pal_elems = work_elems & ~std::size_t{3U};
      const std::size_t rem_bytes = (work_elems - pal_elems) * 2U;
      if (pal_elems < 16U) {
        const std::size_t raw_chunk = work_elems * 2U + tail_bytes;
        if (raw_chunk > comp_end - in_off) return false;
        if (work_elems > 0U) std::memcpy(work_dst, in + in_off, work_elems * 2U);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + in_off + work_elems * 2U, tail_bytes);
        }
        in_off += raw_chunk;
      } else {
        const std::size_t fixed_sz = pal_elems + pal_elems / 4U + pal_elems / 2U;
        if (4U + fixed_sz + rem_bytes + tail_bytes > comp_end - in_off) return false;
        std::uint32_t esc_n = 0U;
        std::memcpy(&esc_n, in + in_off, 4U);
        if (static_cast<std::size_t>(esc_n) >
                comp_end - in_off - 4U - fixed_sz - rem_bytes - tail_bytes ||
            static_cast<std::size_t>(esc_n) > pal_elems) {
          return false;
        }
        const std::uint8_t* lo_in = in + in_off + 4U;
        const std::uint8_t* m2_in = lo_in + pal_elems;
        const std::uint8_t* nib_in = m2_in + pal_elems / 4U;
        const std::uint8_t* esc_in = nib_in + pal_elems / 2U;
        const bool can_nt =
            use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::se5_pal4_decode(lo_in, m2_in, nib_in, esc_in, esc_n, code_to_sym, pal_elems,
                                     work_dst, can_nt)) {
          return false;
        }
        std::size_t rd = in_off + 4U + fixed_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + pal_elems * 2U, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * 2U, in + rd, tail_bytes);
          rd += tail_bytes;
        }
        in_off = rd;
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * 2U, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * 2U & 63U) == 0U) &&
            (!in_place ||
             reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
        if (!detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                     can_nt_z)) {
          return false;
        }
      }
    }
    return in_off == comp_end;
  }

  const bool is_se5 = (mode == Mode::kU16Se5Huff10);
  const std::size_t elem_size = (mode == Mode::kFp32Huff10) ? 4U : 2U;
  detail::HuffTables tbl{};
  if (is_se5) {
    if (kPackedLens64Bytes > comp_end - in_off) return false;
    if (!detail::unpack_lens64(in + in_off, tbl.len) ||
        !detail::populate_canonical_codes(tbl, 64U, /*build_dec=*/true)) {
      return false;
    }
    in_off += kPackedLens64Bytes;
  } else {
    if (kPackedLensBytes > comp_end - in_off) return false;
    if (!detail::unpack_lens(in + in_off, tbl.len) ||
        !detail::populate_canonical_codes(tbl, 256U, /*build_dec=*/true)) {
      return false;
    }
    in_off += kPackedLensBytes;
  }

  alignas(64) std::array<std::uint64_t, kHuffDec6Size> dec6{};
  detail::build_dec6_table(tbl, dec6);
  alignas(64) std::uint8_t hi_tmp[kChunkBytes / 2U + 64U];
  alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];

  for (std::size_t c = 0U; c < n_chunks; ++c) {
    const std::size_t off = c * kChunkBytes;
    const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
    if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
      std::memset(dst + off, 0, cbytes);
      continue;
    }
    if (!stage_if_overlap(off + cbytes)) return false;

    std::size_t full_elems = cbytes / elem_size;
    std::size_t tail_bytes = cbytes - full_elems * elem_size;
    std::size_t work_elems = full_elems;
    const std::uint8_t* mask_ptr = nullptr;
    std::size_t mask_bytes = 0U;
    std::uint8_t* work_dst = dst + off;

    if (use_zero_mask) {
      full_elems = ((cbytes / elem_size) / 32U) * 32U;
      tail_bytes = cbytes - full_elems * elem_size;
      if (4U > comp_end - in_off) return false;
      std::uint32_t nz_tag = 0U;
      std::memcpy(&nz_tag, in + in_off, 4U);
      in_off += 4U;
      if (full_elems == 0U) {
        if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return false;
        std::memcpy(dst + off, in + in_off, cbytes);
        in_off += cbytes;
        continue;
      }
      if (nz_tag != kChunkDenseNoMask) {
        work_elems = static_cast<std::size_t>(nz_tag);
        if (work_elems > full_elems) return false;
        mask_bytes = full_elems / 8U;
        if (mask_bytes > comp_end - in_off) return false;
        mask_ptr = in + in_off;
        in_off += mask_bytes;
        work_dst = nz_tmp;
      } else {
        work_elems = full_elems;
      }
    }

    if (work_elems < 16U) {
      const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
      if (raw_chunk > comp_end - in_off) return false;
      if (work_elems > 0U) {
        std::memcpy(work_dst, in + in_off, work_elems * elem_size);
      }
      if (tail_bytes > 0U) {
        std::memcpy(dst + off + full_elems * elem_size, in + in_off + work_elems * elem_size,
                    tail_bytes);
      }
      in_off += raw_chunk;
    } else {
      const std::size_t se5_elems = is_se5 ? (work_elems & ~std::size_t{3U}) : work_elems;
      const std::size_t se5_rem_bytes = (work_elems - se5_elems) * elem_size;
      const std::size_t raw_plane = is_se5
                                        ? (se5_elems + se5_elems / 4U + se5_rem_bytes + tail_bytes)
                                        : (work_elems * (elem_size - 1U) + tail_bytes);
      if (raw_plane + 4U > comp_end - in_off) return false;
      std::uint32_t tag = 0U;
      std::memcpy(&tag, in + in_off + raw_plane, 4U);
      const std::uint32_t csz = tag & kChunkSizeMask;
      const bool is_raw = (tag & kChunkFlagRaw) != 0U;
      const bool no_esc = (tag & kChunkFlagNoEsc) != 0U;
      if (is_raw && no_esc) return false;
      if (static_cast<std::size_t>(csz) > comp_end - (in_off + raw_plane + 4U)) return false;

      const std::uint8_t* huff_src = in + in_off + raw_plane + 4U;
      const std::size_t huff_in_elems = is_se5 ? se5_elems : work_elems;
      const std::uint8_t* hi_ptr = hi_tmp;
      std::size_t esc_tail_bytes = 0U;
      if (is_raw) {
        if (csz != huff_in_elems) return false;
        hi_ptr = huff_src;
      } else {
        if (!detail::huff4_decode_noesc(huff_src, csz, tbl, dec6, hi_tmp, huff_in_elems)) {
          return false;
        }
        if (!no_esc) {
          const std::size_t esc_off = in_off + raw_plane + 4U + csz;
          if (2U > comp_end - esc_off) return false;
          std::uint16_t esc_count = 0U;
          std::memcpy(&esc_count, in + esc_off, 2U);
          if (esc_count == 0U || esc_count > kMaxChunkEsc ||
              static_cast<std::size_t>(esc_count) * 3U > comp_end - (esc_off + 2U)) {
            return false;
          }
          const std::uint8_t* ep = in + esc_off + 2U;
          for (std::uint16_t e = 0U; e < esc_count; ++e) {
            std::uint16_t idx = 0U;
            std::memcpy(&idx, ep, 2U);
            if (idx >= huff_in_elems) return false;
            hi_tmp[idx] = ep[2];
            ep += 3U;
          }
          esc_tail_bytes = 2U + static_cast<std::size_t>(esc_count) * 3U;
        }
      }

      const bool can_nt =
          use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U) &&
          (!in_place ||
           reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
      if (mode == Mode::kFp32Huff10) {
        detail::join_fp32(in + in_off, in + in_off + work_elems * 2U, hi_ptr, work_elems, work_dst,
                          can_nt && (tail_bytes == 0U));
      } else if (is_se5) {
        detail::join_fp16_se5(in + in_off, in + in_off + se5_elems, hi_ptr, se5_elems, work_dst,
                              can_nt && (se5_rem_bytes == 0U) && (tail_bytes == 0U));
        if (se5_rem_bytes > 0U) {
          std::memcpy(work_dst + se5_elems * elem_size, in + in_off + se5_elems + se5_elems / 4U,
                      se5_rem_bytes);
        }
      } else {
        detail::join_u16(in + in_off, hi_ptr, work_elems, work_dst, can_nt && (tail_bytes == 0U));
      }
      if (tail_bytes > 0U) {
        std::memcpy(dst + off + full_elems * elem_size, in + in_off + raw_plane - tail_bytes,
                    tail_bytes);
      }
      in_off += raw_plane + 4U + csz + esc_tail_bytes;
    }

    if (mask_ptr != nullptr) {
      std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
      const bool can_nt_z =
          use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U) &&
          (!in_place ||
           reinterpret_cast<std::uintptr_t>(in) + in_off >= dst_addr + off + cbytes + 64U);
      const bool ok =
          (elem_size == 4U)
              ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                         can_nt_z)
              : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                        can_nt_z);
      if (!ok) return false;
    }
  }
  return in_off == comp_end;
}

// Out-of-place multi-shard chunk-parallel decode for Rans7 modes (m31..m35).
// Strictly requires disjoint comp/out_dst buffers and 32 <= n_chunks <= 512.
// Pre-scans chunk byte boundaries in ~2 us, then invokes:
//   run_parallel(num_shards, decode_range)
// where decode_range(std::size_t c_begin, std::size_t c_end) -> bool decodes
// chunks [c_begin, c_end) into disjoint 64 KiB slices of out_dst.
// Returns: -1 = not eligible (caller should call decompress()), 1 = ok, 0 = corrupt.
template <typename RunParallelFn>
[[nodiscard]] inline int try_decompress_rans7_parallel(
    const void* comp, std::size_t comp_cap, void* out_dst, std::uint64_t expected_raw_bytes,
    std::size_t num_shards, RunParallelFn&& run_parallel,
    std::uint64_t* out_zero_chunks = nullptr) noexcept {
  if (num_shards < 2U || comp == nullptr || out_dst == nullptr || comp_cap < sizeof(Header)) {
    return -1;
  }
  Header hdr{};
  std::memcpy(&hdr, comp, sizeof(hdr));
  if (hdr.magic != kMagic || hdr.version != kVersion || hdr.chunk_shift != kChunkShift ||
      hdr.raw_bytes != expected_raw_bytes || hdr.comp_bytes < sizeof(Header) ||
      hdr.comp_bytes > static_cast<std::uint64_t>(comp_cap) || hdr.raw_bytes == 0U ||
      hdr.raw_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return 0;
  }
  if ((hdr.flags & ~(kFlagHasEscapes | kFlagZeroMask)) != 0U ||
      (hdr.flags & kFlagHasEscapes) != 0U) {
    return 0;
  }
  const auto mode = static_cast<Mode>(hdr.mode);
  if (mode != Mode::kFp32Rans7 && mode != Mode::kU16Rans7 && mode != Mode::kFp32Exp8Rans7 &&
      mode != Mode::kU16Exp8Rans7 && mode != Mode::kU16Se5Rans7) {
    return -1;
  }
  const std::size_t n = static_cast<std::size_t>(hdr.raw_bytes);
  const std::size_t n_chunks = (n + kChunkBytes - 1U) / kChunkBytes;
  constexpr std::size_t kMaxParallelChunks = 512U;
  if (hdr.chunk_count != static_cast<std::uint32_t>(n_chunks)) {
    return 0;
  }
  if (n_chunks < 32U || n_chunks > kMaxParallelChunks) {
    return -1;
  }
  const std::size_t comp_end = static_cast<std::size_t>(hdr.comp_bytes);
  const auto in_addr = reinterpret_cast<std::uintptr_t>(comp);
  const auto dst_addr = reinterpret_cast<std::uintptr_t>(out_dst);
  if (!(in_addr + comp_end <= dst_addr || dst_addr + n <= in_addr)) {
    return -1;
  }
  const std::size_t bitmap_bytes = (n_chunks + 7U) / 8U;
  if (sizeof(Header) + bitmap_bytes + detail::kRans7HeaderBytes > comp_end) {
    return 0;
  }
  const auto* in = static_cast<const std::uint8_t*>(comp);
  auto* dst = static_cast<std::uint8_t*>(out_dst);
  const std::uint8_t* bitmap = in + sizeof(Header);
  std::size_t in_off = sizeof(Header) + bitmap_bytes;

  const bool use_zero_mask = (hdr.flags & kFlagZeroMask) != 0U;
  const bool is_fp32 = (mode == Mode::kFp32Rans7 || mode == Mode::kFp32Exp8Rans7);
  const bool is_exp8 = (mode == Mode::kFp32Exp8Rans7 || mode == Mode::kU16Exp8Rans7);
  const bool is_se5 = (mode == Mode::kU16Se5Rans7);
  const std::size_t elem_size = is_fp32 ? 4U : 2U;

  detail::Rans7Table tbl{};
  if (!detail::build_rans7_decode_luts(in[in_off], in + in_off + 1U, tbl)) {
    return 0;
  }
  in_off += detail::kRans7HeaderBytes;

  std::array<std::size_t, kMaxParallelChunks> chunk_in_offs{};
  for (std::size_t c = 0U; c < n_chunks; ++c) {
    chunk_in_offs[c] = in_off;
    const std::size_t off = c * kChunkBytes;
    const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
    if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
      continue;
    }
    std::size_t full_elems = cbytes / elem_size;
    std::size_t tail_bytes = cbytes - full_elems * elem_size;
    std::size_t work_elems = full_elems;
    if (use_zero_mask) {
      full_elems = ((cbytes / elem_size) / 32U) * 32U;
      tail_bytes = cbytes - full_elems * elem_size;
      if (4U > comp_end - in_off) return 0;
      std::uint32_t nz_tag = 0U;
      std::memcpy(&nz_tag, in + in_off, 4U);
      in_off += 4U;
      if (full_elems == 0U) {
        if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return 0;
        in_off += cbytes;
        continue;
      }
      if (nz_tag != kChunkDenseNoMask) {
        work_elems = static_cast<std::size_t>(nz_tag);
        if (work_elems > full_elems) return 0;
        const std::size_t mask_bytes = full_elems / 8U;
        if (mask_bytes > comp_end - in_off) return 0;
        in_off += mask_bytes;
      } else {
        work_elems = full_elems;
      }
    }
    const std::size_t cas_elems = work_elems & ~std::size_t{127U};
    const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
    if (cas_elems < 128U) {
      const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
      if (raw_chunk > comp_end - in_off) return 0;
      in_off += raw_chunk;
    } else {
      const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : (is_exp8 ? 0U : cas_elems);
      const std::size_t p1_bytes = is_exp8 ? ((cas_elems / 64U) * 56U)
                                           : (is_fp32 ? cas_elems
                                                      : (is_se5 ? (cas_elems / 4U) : 0U));
      const std::size_t plane_sz = lo_bytes + p1_bytes;
      if (8U + plane_sz + rem_bytes + tail_bytes > comp_end - in_off) return 0;
      std::uint32_t rsz32 = 0U;
      std::uint32_t esc_word = 0U;
      std::memcpy(&rsz32, in + in_off, 4U);
      std::memcpy(&esc_word, in + in_off + 4U, 4U);
      const std::size_t rans_sz = static_cast<std::size_t>(rsz32);
      const std::uint32_t sign_mode = esc_word >> kSignModeShift;
      const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
      if (sign_mode > kSignModeMixed || esc_n > cas_elems || rans_sz > cas_elems) {
        return 0;
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (cas_elems / 8U) : 0U;
      const std::size_t avail = comp_end - in_off - 8U - plane_sz - rem_bytes - tail_bytes;
      if (sgn_bytes + detail::kRans7StateBytes > avail) return 0;
      if (rans_sz > avail - sgn_bytes - detail::kRans7StateBytes) return 0;
      if (esc_n > avail - sgn_bytes - detail::kRans7StateBytes - rans_sz) return 0;
      in_off += 8U + plane_sz + sgn_bytes + detail::kRans7StateBytes + rans_sz + esc_n +
                rem_bytes + tail_bytes;
    }
  }
  if (in_off != comp_end) {
    return 0;
  }
  if (out_zero_chunks != nullptr) {
    *out_zero_chunks = hdr.zero_chunks;
  }

  const bool use_nt =
#if METAFLUX_NVME_CODEC_X86_SIMD
      (n >= (std::size_t{2U} * 1024U * 1024U)) && ((dst_addr & 63U) == 0U) &&
      detail::has_avx512bw();
#else
      false;
#endif

  auto decode_range = [&](std::size_t c_begin, std::size_t c_end) noexcept -> bool {
    detail::NtSfenceGuard nt_guard{use_nt};
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    std::uint16_t init_st[detail::kRans7Lanes];
    for (std::size_t c = c_begin; c < c_end; ++c) {
      std::size_t pos = chunk_in_offs[c];
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::uint8_t* work_dst = dst + off;
      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + pos, 4U);
        pos += 4U;
        if (full_elems == 0U) {
          std::memcpy(dst + off, in + pos, cbytes);
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          mask_ptr = in + pos;
          pos += full_elems / 8U;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }
      const std::size_t cas_elems = work_elems & ~std::size_t{127U};
      const std::size_t rem_bytes = (work_elems - cas_elems) * elem_size;
      if (cas_elems < 128U) {
        if (work_elems > 0U) std::memcpy(work_dst, in + pos, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + pos + work_elems * elem_size,
                      tail_bytes);
        }
      } else {
        const std::size_t lo_bytes = is_fp32 ? (cas_elems * 2U) : (is_exp8 ? 0U : cas_elems);
        const std::size_t p1_bytes = is_exp8 ? ((cas_elems / 64U) * 56U)
                                             : (is_fp32 ? cas_elems
                                                        : (is_se5 ? (cas_elems / 4U) : 0U));
        const std::size_t plane_sz = lo_bytes + p1_bytes;
        std::uint32_t rsz32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&rsz32, in + pos, 4U);
        std::memcpy(&esc_word, in + pos + 4U, 4U);
        const std::size_t rans_sz = static_cast<std::size_t>(rsz32);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (cas_elems / 8U) : 0U;
        const std::uint8_t* p0 = in + pos + 8U;
        const std::uint8_t* sgn_in = p0 + plane_sz;
        const std::uint8_t* st_in = sgn_in + sgn_bytes;
        std::memcpy(init_st, st_in, detail::kRans7StateBytes);
        const std::uint8_t* rans_in = st_in + detail::kRans7StateBytes;
        const std::uint8_t* esc_in = rans_in + rans_sz;
        const bool can_nt = use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U);
        bool ok = false;
        if (mode == Mode::kFp32Rans7) {
          ok = detail::rans7_decode<0>(p0, p0 + lo_bytes, sgn_in, sign_mode, init_st, rans_in,
                                       rans_sz, esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else if (mode == Mode::kU16Rans7) {
          ok = detail::rans7_decode<1>(p0, nullptr, sgn_in, sign_mode, init_st, rans_in, rans_sz,
                                       esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else if (mode == Mode::kFp32Exp8Rans7) {
          ok = detail::rans7_decode<2>(p0, p0 + lo_bytes, sgn_in, sign_mode, init_st, rans_in,
                                       rans_sz, esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else if (mode == Mode::kU16Se5Rans7) {
          ok = detail::rans7_decode<4>(p0, p0 + lo_bytes, sgn_in, sign_mode, init_st, rans_in,
                                       rans_sz, esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        } else {
          ok = detail::rans7_decode<3>(nullptr, p0, sgn_in, sign_mode, init_st, rans_in, rans_sz,
                                       esc_in, esc_n, tbl, cas_elems, work_dst, can_nt);
        }
        if (!ok) return false;
        std::size_t rd = pos + 8U + plane_sz + sgn_bytes + detail::kRans7StateBytes + rans_sz +
                         esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + cas_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
        }
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return true;
  };

  const std::size_t eff_shards = std::min<std::size_t>(num_shards, n_chunks / 16U);
  if (eff_shards < 2U) {
    return decode_range(0U, n_chunks) ? 1 : 0;
  }
  return run_parallel(eff_shards, n_chunks, decode_range) ? 1 : 0;
}

// Out-of-place multi-shard chunk-parallel decode for Exp8S224 (m26/m27) & S122/S224 (m14..m17).
// Strictly requires disjoint comp/out_dst buffers and 32 <= n_chunks <= 512.
// Returns: -1 = not eligible (caller should call decompress()), 1 = ok, 0 = corrupt.
template <typename RunParallelFn>
[[nodiscard]] inline int try_decompress_s224_parallel(
    const void* comp, std::size_t comp_cap, void* out_dst, std::uint64_t expected_raw_bytes,
    std::size_t num_shards, RunParallelFn&& run_parallel,
    std::uint64_t* out_zero_chunks = nullptr) noexcept {
  if (num_shards < 2U || comp == nullptr || out_dst == nullptr || comp_cap < sizeof(Header)) {
    return -1;
  }
  Header hdr{};
  std::memcpy(&hdr, comp, sizeof(hdr));
  if (hdr.magic != kMagic || hdr.version != kVersion || hdr.chunk_shift != kChunkShift ||
      hdr.raw_bytes != expected_raw_bytes || hdr.comp_bytes < sizeof(Header) ||
      hdr.comp_bytes > static_cast<std::uint64_t>(comp_cap) || hdr.raw_bytes == 0U ||
      hdr.raw_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return 0;
  }
  if ((hdr.flags & ~(kFlagHasEscapes | kFlagZeroMask)) != 0U ||
      (hdr.flags & kFlagHasEscapes) != 0U) {
    return 0;
  }
  const auto mode = static_cast<Mode>(hdr.mode);
  if (mode != Mode::kFp32Exp8S224 && mode != Mode::kU16Exp8S224 &&
      mode != Mode::kFp32S224 && mode != Mode::kU16S224 &&
      mode != Mode::kFp32S122 && mode != Mode::kU16S122) {
    return -1;
  }
  const std::size_t n = static_cast<std::size_t>(hdr.raw_bytes);
  const std::size_t n_chunks = (n + kChunkBytes - 1U) / kChunkBytes;
  constexpr std::size_t kMaxParallelChunks = 512U;
  if (hdr.chunk_count != static_cast<std::uint32_t>(n_chunks)) {
    return 0;
  }
  if (n_chunks < 32U || n_chunks > kMaxParallelChunks) {
    return -1;
  }
  const std::size_t comp_end = static_cast<std::size_t>(hdr.comp_bytes);
  const auto in_addr = reinterpret_cast<std::uintptr_t>(comp);
  const auto dst_addr = reinterpret_cast<std::uintptr_t>(out_dst);
  if (!(in_addr + comp_end <= dst_addr || dst_addr + n <= in_addr)) {
    return -1;
  }
  const bool use_zero_mask = (hdr.flags & kFlagZeroMask) != 0U;
  const bool is_exp8 = (mode == Mode::kFp32Exp8S224 || mode == Mode::kU16Exp8S224);
  const bool is_s224 =
      is_exp8 || (mode == Mode::kFp32S224 || mode == Mode::kU16S224);
  const bool is_fp32 = (mode == Mode::kFp32Exp8S224 || mode == Mode::kFp32S224 ||
                        mode == Mode::kFp32S122);
  const std::size_t elem_size = is_fp32 ? 4U : 2U;
  const std::size_t top_k = is_s224 ? 21U : 7U;
  const std::size_t bitmap_bytes = (n_chunks + 7U) / 8U;
  if (sizeof(Header) + bitmap_bytes + top_k > comp_end) {
    return 0;
  }
  const auto* in = static_cast<const std::uint8_t*>(comp);
  auto* dst = static_cast<std::uint8_t*>(out_dst);
  const std::uint8_t* bitmap = in + sizeof(Header);
  std::size_t in_off = sizeof(Header) + bitmap_bytes;
  alignas(64) std::uint8_t dec_lut64[64]{};
  if (is_exp8) {
    std::memcpy(dec_lut64, in + in_off, top_k);
  } else {
    for (std::size_t k = 0U; k < top_k; ++k) {
      if ((in[in_off + k] & 0x80U) != 0U) {
        return 0;
      }
      dec_lut64[k] = in[in_off + k];
    }
  }
  in_off += top_k;

  std::array<std::size_t, kMaxParallelChunks> chunk_in_offs{};
  for (std::size_t c = 0U; c < n_chunks; ++c) {
    chunk_in_offs[c] = in_off;
    const std::size_t off = c * kChunkBytes;
    const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
    if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
      continue;
    }
    std::size_t full_elems = cbytes / elem_size;
    std::size_t tail_bytes = cbytes - full_elems * elem_size;
    std::size_t work_elems = full_elems;
    if (use_zero_mask) {
      full_elems = ((cbytes / elem_size) / 32U) * 32U;
      tail_bytes = cbytes - full_elems * elem_size;
      if (4U > comp_end - in_off) return 0;
      std::uint32_t nz_tag = 0U;
      std::memcpy(&nz_tag, in + in_off, 4U);
      in_off += 4U;
      if (full_elems == 0U) {
        if (nz_tag != kChunkDenseNoMask || cbytes > comp_end - in_off) return 0;
        in_off += cbytes;
        continue;
      }
      if (nz_tag != kChunkDenseNoMask) {
        work_elems = static_cast<std::size_t>(nz_tag);
        if (work_elems > full_elems) return 0;
        const std::size_t mask_bytes = full_elems / 8U;
        if (mask_bytes > comp_end - in_off) return 0;
        in_off += mask_bytes;
      } else {
        work_elems = full_elems;
      }
    }
    const std::size_t blk_elems = work_elems & ~std::size_t{63U};
    const std::size_t rem_bytes = (work_elems - blk_elems) * elem_size;
    if (blk_elems < 64U) {
      const std::size_t raw_chunk = work_elems * elem_size + tail_bytes;
      if (raw_chunk > comp_end - in_off) return 0;
      in_off += raw_chunk;
    } else {
      const std::size_t plane_sz =
          is_exp8 ? ((is_fp32 ? (blk_elems * 2U) : 0U) + (blk_elems / 64U) * 56U)
                  : (is_fp32 ? (blk_elems * 3U) : blk_elems);
      const std::size_t t0_bytes = is_s224 ? (blk_elems / 4U) : (blk_elems / 8U);
      if (8U + plane_sz + t0_bytes + rem_bytes + tail_bytes > comp_end - in_off) return 0;
      std::uint32_t t12_u32 = 0U;
      std::uint32_t esc_word = 0U;
      std::memcpy(&t12_u32, in + in_off, 4U);
      std::memcpy(&esc_word, in + in_off + 4U, 4U);
      const std::size_t t1_sz = static_cast<std::size_t>(t12_u32 & 0xFFFFU);
      const std::size_t t2_sz = static_cast<std::size_t>(t12_u32 >> 16U);
      const std::uint32_t sign_mode = esc_word >> kSignModeShift;
      const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
      const std::size_t max_t1 = blk_elems / 4U;
      const std::size_t max_t2 = is_s224 ? (blk_elems / 2U) : (blk_elems / 4U);
      if (sign_mode > kSignModeMixed || esc_n > blk_elems || t1_sz > max_t1 || t2_sz > max_t2) {
        return 0;
      }
      const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (blk_elems / 8U) : 0U;
      const std::size_t avail =
          comp_end - in_off - 8U - plane_sz - t0_bytes - rem_bytes - tail_bytes;
      if (sgn_bytes > avail || t1_sz > avail - sgn_bytes || t2_sz > avail - sgn_bytes - t1_sz ||
          esc_n > avail - sgn_bytes - t1_sz - t2_sz) {
        return 0;
      }
      in_off += 8U + plane_sz + t0_bytes + sgn_bytes + t1_sz + t2_sz + esc_n + rem_bytes +
                tail_bytes;
    }
  }
  if (in_off != comp_end) {
    return 0;
  }
  if (out_zero_chunks != nullptr) {
    *out_zero_chunks = hdr.zero_chunks;
  }

  const bool use_nt =
#if METAFLUX_NVME_CODEC_X86_SIMD
      (n >= (std::size_t{2U} * 1024U * 1024U)) && ((dst_addr & 63U) == 0U) &&
      detail::has_avx512bw();
#else
      false;
#endif

  auto decode_range = [&](std::size_t c_begin, std::size_t c_end) noexcept -> bool {
    detail::NtSfenceGuard nt_guard{use_nt};
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    for (std::size_t c = c_begin; c < c_end; ++c) {
      std::size_t pos = chunk_in_offs[c];
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        if (use_nt && (cbytes & 63U) == 0U) detail::nt_zero_bytes(dst + off, cbytes);
        else std::memset(dst + off, 0, cbytes);
        continue;
      }
      std::size_t full_elems = cbytes / elem_size;
      std::size_t tail_bytes = cbytes - full_elems * elem_size;
      std::size_t work_elems = full_elems;
      const std::uint8_t* mask_ptr = nullptr;
      std::uint8_t* work_dst = dst + off;
      if (use_zero_mask) {
        full_elems = ((cbytes / elem_size) / 32U) * 32U;
        tail_bytes = cbytes - full_elems * elem_size;
        std::uint32_t nz_tag = 0U;
        std::memcpy(&nz_tag, in + pos, 4U);
        pos += 4U;
        if (full_elems == 0U) {
          std::memcpy(dst + off, in + pos, cbytes);
          continue;
        }
        if (nz_tag != kChunkDenseNoMask) {
          work_elems = static_cast<std::size_t>(nz_tag);
          mask_ptr = in + pos;
          pos += full_elems / 8U;
          work_dst = nz_tmp;
        } else {
          work_elems = full_elems;
        }
      }
      const std::size_t blk_elems = work_elems & ~std::size_t{63U};
      const std::size_t rem_bytes = (work_elems - blk_elems) * elem_size;
      if (blk_elems < 64U) {
        if (work_elems > 0U) std::memcpy(work_dst, in + pos, work_elems * elem_size);
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + pos + work_elems * elem_size,
                      tail_bytes);
        }
      } else {
        const std::size_t lo_bytes =
            is_exp8 ? (is_fp32 ? (blk_elems * 2U) : 0U)
                    : (is_fp32 ? (blk_elems * 2U) : blk_elems);
        const std::size_t plane_sz =
            is_exp8 ? (lo_bytes + (blk_elems / 64U) * 56U)
                    : (is_fp32 ? (blk_elems * 3U) : blk_elems);
        const std::size_t t0_bytes = is_s224 ? (blk_elems / 4U) : (blk_elems / 8U);
        std::uint32_t t12_u32 = 0U;
        std::uint32_t esc_word = 0U;
        std::memcpy(&t12_u32, in + pos, 4U);
        std::memcpy(&esc_word, in + pos + 4U, 4U);
        const std::size_t t1_sz = static_cast<std::size_t>(t12_u32 & 0xFFFFU);
        const std::size_t t2_sz = static_cast<std::size_t>(t12_u32 >> 16U);
        const std::uint32_t sign_mode = esc_word >> kSignModeShift;
        const std::size_t esc_n = static_cast<std::size_t>(esc_word & kChunkSizeMask);
        const std::size_t sgn_bytes = (sign_mode == kSignModeMixed) ? (blk_elems / 8U) : 0U;
        const std::uint8_t* p0 = in + pos + 8U;
        const bool can_nt = use_nt && (mask_ptr == nullptr) && ((cbytes & 63U) == 0U);
        bool ok = false;
        if (is_exp8) {
          const std::uint8_t* sgn_in = p0 + plane_sz;
          const std::uint8_t* t0_in = sgn_in + sgn_bytes;
          const std::uint8_t* t1_in = t0_in + t0_bytes;
          const std::uint8_t* t2_in = t1_in + t1_sz;
          const std::uint8_t* esc_in = t2_in + t2_sz;
          ok = is_fp32 ? detail::fp32_exp8_s224_decode(p0, p0 + lo_bytes, sgn_in, sign_mode,
                                                       t0_in, t1_in, t1_sz, t2_in, t2_sz, esc_in,
                                                       esc_n, dec_lut64, blk_elems, work_dst,
                                                       can_nt)
                       : detail::u16_exp8_s224_decode(p0, sgn_in, sign_mode, t0_in, t1_in, t1_sz,
                                                      t2_in, t2_sz, esc_in, esc_n, dec_lut64,
                                                      blk_elems, work_dst, can_nt);
        } else {
          const std::uint8_t* t0_in = p0 + plane_sz;
          const std::uint8_t* sgn_in = t0_in + t0_bytes;
          const std::uint8_t* t1_in = sgn_in + sgn_bytes;
          const std::uint8_t* t2_in = t1_in + t1_sz;
          const std::uint8_t* esc_in = t2_in + t2_sz;
          if (is_fp32) {
            ok = is_s224
                     ? detail::fp32_s122_or_s224_decode<true>(
                           p0, p0 + blk_elems * 2U, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                           t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt)
                     : detail::fp32_s122_or_s224_decode<false>(
                           p0, p0 + blk_elems * 2U, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in,
                           t2_sz, esc_in, esc_n, dec_lut64, blk_elems, work_dst, can_nt);
          } else {
            ok = is_s224
                     ? detail::u16_s122_or_s224_decode<true>(
                           p0, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                           dec_lut64, blk_elems, work_dst, can_nt)
                     : detail::u16_s122_or_s224_decode<false>(
                           p0, t0_in, sgn_in, sign_mode, t1_in, t1_sz, t2_in, t2_sz, esc_in, esc_n,
                           dec_lut64, blk_elems, work_dst, can_nt);
          }
        }
        if (!ok) return false;
        std::size_t rd = pos + 8U + plane_sz + t0_bytes + sgn_bytes + t1_sz + t2_sz + esc_n;
        if (rem_bytes > 0U) {
          std::memcpy(work_dst + blk_elems * elem_size, in + rd, rem_bytes);
          rd += rem_bytes;
        }
        if (tail_bytes > 0U) {
          std::memcpy(dst + off + full_elems * elem_size, in + rd, tail_bytes);
        }
      }
      if (mask_ptr != nullptr) {
        std::memset(nz_tmp + work_elems * elem_size, 0, 64U);
        const bool can_nt_z =
            use_nt && (tail_bytes == 0U) && ((full_elems * elem_size & 63U) == 0U);
        const bool ok =
            (elem_size == 4U)
                ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                           can_nt_z)
                : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off,
                                          can_nt_z);
        if (!ok) return false;
      }
    }
    return true;
  };

  const std::size_t eff_shards = std::min<std::size_t>(num_shards, n_chunks / 16U);
  if (eff_shards < 2U) {
    return decode_range(0U, n_chunks) ? 1 : 0;
  }
  return run_parallel(eff_shards, n_chunks, decode_range) ? 1 : 0;
}

}  // namespace metaflux::storage::tiering::codec

#endif

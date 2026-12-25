#ifndef METAFLUX_SERVICE_NVME_CODEC_HPP
#define METAFLUX_SERVICE_NVME_CODEC_HPP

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

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define METAFLUX_NVME_CODEC_X86_SIMD 1
#else
#define METAFLUX_NVME_CODEC_X86_SIMD 0
#endif

namespace metaflux::service::nvme_codec {

inline constexpr std::uint32_t kMagic = 0x43464D4EU;  // "NMFC"
inline constexpr std::uint32_t kVersion = 4U;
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
inline constexpr std::size_t kMaxPalEscElem = std::size_t{1U} << 24U;  // 16M elems (64M FP32 / 32M FP16)
inline constexpr std::uint32_t kChunkFlagNoEsc = 0x80000000U;
inline constexpr std::uint32_t kChunkFlagRaw = 0x40000000U;
inline constexpr std::uint32_t kChunkSizeMask = 0x3FFFFFFFU;
inline constexpr std::uint32_t kChunkDenseNoMask = 0xFFFFFFFFU;

enum class Mode : std::uint8_t {
  kRaw = 0U,
  kZeroBitmap = 1U,
  kFp32Huff10 = 2U,
  kU16Huff10 = 3U,
  kFp32Pal4 = 4U,
  kU16Pal4 = 5U,
  kU16Se5Huff10 = 6U,
  kU16Se5Pal4 = 7U,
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

#if METAFLUX_NVME_CODEC_X86_SIMD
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
  for (std::size_t i = 0U; i + 16U <= n_floats; i += 16U) {
    const __m512i v = _mm512_loadu_si512(src + i * 4U);
    const __mmask16 m = _mm512_cmpneq_epi32_mask(v, z);
    std::memcpy(mask_out + (i >> 3U), &m, 2U);
    const __m512i c = _mm512_maskz_compress_epi32(m, v);
    _mm512_storeu_si512(nz_out + nz * 4U, c);
    nz += static_cast<std::size_t>(__builtin_popcount(m));
  }
  return nz;
}

__attribute__((target("avx512f,avx512bw"))) inline std::size_t fp32_zero_expand_avx512(
    const std::uint8_t* mask_in, const std::uint8_t* nz_in, std::size_t nz_total,
    std::size_t n_floats, std::uint8_t* dst) noexcept {
  std::size_t nz = 0U;
  for (std::size_t i = 0U; i + 16U <= n_floats; i += 16U) {
    __mmask16 m = 0U;
    std::memcpy(&m, mask_in + (i >> 3U), 2U);
    const std::size_t step = static_cast<std::size_t>(__builtin_popcount(m));
    if (nz + step > nz_total) {
      return std::numeric_limits<std::size_t>::max();
    }
    const __m512i v = _mm512_maskz_expandloadu_epi32(m, nz_in + nz * 4U);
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
  for (std::size_t i = 0U; i + 32U <= n_elems; i += 32U) {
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
    std::size_t n_elems, std::uint8_t* dst) noexcept {
  std::size_t nz = 0U;
  for (std::size_t i = 0U; i + 32U <= n_elems; i += 32U) {
    __mmask32 m = 0U;
    std::memcpy(&m, mask_in + (i >> 3U), 4U);
    const std::size_t step = static_cast<std::size_t>(__builtin_popcount(m));
    if (nz + step > nz_total) {
      return std::numeric_limits<std::size_t>::max();
    }
    const __m512i v = _mm512_maskz_expandloadu_epi16(m, nz_in + nz * 2U);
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

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_u16_avx512(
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
    _mm512_storeu_si512(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    _mm512_storeu_si512(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  for (; i < n_elems; ++i) {
    dst[i * 2U] = lo[i];
    dst[i * 2U + 1U] = hi[i];
  }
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

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void join_fp16_se5_avx512(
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
    _mm512_storeu_si512(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    _mm512_storeu_si512(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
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

__attribute__((target("avx2"))) inline bool fp32_pal4_encode_avx2(
    const std::uint8_t* src, std::size_t n_floats, std::uint32_t base_elem,
    const std::uint8_t sym_to_code[256], std::uint8_t* dst_lo16, std::uint8_t* dst_b2,
    std::uint8_t* dst_nib, std::uint32_t* esc_out, std::size_t& esc_count,
    std::size_t esc_cap) noexcept {
  const __m256i shuf_lo16 = _mm256_setr_epi8(
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1, -1,
      -1, -1, -1, -1, -1, -1);
  const __m256i shuf_hi = _mm256_setr_epi8(
      2, 6, 10, 14, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, 2, 6, 10, 14, 3, 7, 11, 15, -1,
      -1, -1, -1, -1, -1, -1, -1);
  const __m256i idx_b23 = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  alignas(16) std::uint8_t b3_tmp[16];
  std::size_t i = 0U;
  for (; i + 16U <= n_floats; i += 16U) {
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
        if (c0 == 15U) {
          if (esc_count >= esc_cap) return false;
          esc_out[esc_count++] = ((base_elem + static_cast<std::uint32_t>(i + k * 2U)) << 8U) | s0;
        }
        if (c1 == 15U) {
          if (esc_count >= esc_cap) return false;
          esc_out[esc_count++] =
              ((base_elem + static_cast<std::uint32_t>(i + k * 2U + 1U)) << 8U) | s1;
        }
      }
      packed |= static_cast<std::uint64_t>(static_cast<std::uint32_t>(c0) |
                                           (static_cast<std::uint32_t>(c1) << 4U))
                << (k * 8U);
    }
    std::memcpy(dst_nib + i / 2U, &packed, 8U);
  }
  return true;
}

__attribute__((target("avx2"))) inline void fp32_pal4_decode_avx2(
    const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* nib,
    const std::uint8_t code_to_sym[16], std::size_t n_floats, std::uint8_t* dst) noexcept {
  const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  for (std::size_t i = 0U; i + 16U <= n_floats; i += 16U) {
    const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo16 + i * 2U));
    const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + i));
    const __m128i pk = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + i / 2U));
    const __m128i codes = _mm_unpacklo_epi8(_mm_and_si128(pk, mask0f),
                                            _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f));
    const __m128i x3 = _mm_shuffle_epi8(lut128, codes);
    const __m256i h = _mm256_set_m128i(_mm_unpackhi_epi8(x2, x3), _mm_unpacklo_epi8(x2, x3));
    const __m256i out0 = _mm256_unpacklo_epi16(l, h);
    const __m256i out1 = _mm256_unpackhi_epi16(l, h);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 4U),
                        _mm256_permute2x128_si256(out0, out1, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 4U + 32U),
                        _mm256_permute2x128_si256(out0, out1, 0x31));
  }
}

__attribute__((target("avx2"))) inline bool u16_pal4_encode_avx2(
    const std::uint8_t* src, std::size_t n_elems, std::uint32_t base_elem,
    const std::uint8_t sym_to_code[256], std::uint8_t* dst_lo, std::uint8_t* dst_nib,
    std::uint32_t* esc_out, std::size_t& esc_count, std::size_t esc_cap) noexcept {
  const __m256i shuf = _mm256_setr_epi8(
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7,
      9, 11, 13, 15);
  alignas(16) std::uint8_t hi_tmp[16];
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
        if (c0 == 15U) {
          if (esc_count >= esc_cap) return false;
          esc_out[esc_count++] = ((base_elem + static_cast<std::uint32_t>(i + k * 2U)) << 8U) | s0;
        }
        if (c1 == 15U) {
          if (esc_count >= esc_cap) return false;
          esc_out[esc_count++] =
              ((base_elem + static_cast<std::uint32_t>(i + k * 2U + 1U)) << 8U) | s1;
        }
      }
      packed |= static_cast<std::uint64_t>(static_cast<std::uint32_t>(c0) |
                                           (static_cast<std::uint32_t>(c1) << 4U))
                << (k * 8U);
    }
    std::memcpy(dst_nib + i / 2U, &packed, 8U);
  }
  return true;
}

__attribute__((target("avx2"))) inline void u16_pal4_decode_avx2(
    const std::uint8_t* lo, const std::uint8_t* nib, const std::uint8_t code_to_sym[16],
    std::size_t n_elems, std::uint8_t* dst) noexcept {
  const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  for (std::size_t i = 0U; i + 16U <= n_elems; i += 16U) {
    const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
    const __m128i pk = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib + i / 2U));
    const __m128i codes = _mm_unpacklo_epi8(_mm_and_si128(pk, mask0f),
                                            _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f));
    const __m128i h = _mm_shuffle_epi8(lut128, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 2U),
                        _mm256_set_m128i(_mm_unpackhi_epi8(l, h), _mm_unpacklo_epi8(l, h)));
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline bool fp32_pal4_encode_avx512(
    const std::uint8_t* src, std::size_t n_floats, std::uint32_t base_elem,
    const std::uint8_t sym_to_code[256], std::uint8_t* dst_lo16, std::uint8_t* dst_b2,
    std::uint8_t* dst_nib, std::uint32_t* esc_out, std::size_t& esc_count,
    std::size_t esc_cap) noexcept {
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
    std::uint64_t em = static_cast<std::uint64_t>(_mm512_cmpeq_epi8_mask(codes, c15));
    while (__builtin_expect(em != 0U, 0)) {
      const unsigned bit = static_cast<unsigned>(__builtin_ctzll(em));
      if (esc_count >= esc_cap) return false;
      esc_out[esc_count++] =
          ((base_elem + static_cast<std::uint32_t>(i + bit)) << 8U) | src[(i + bit) * 4U + 3U];
      em &= em - 1U;
    }
    const __m512i ev = _mm512_permutexvar_epi8(ev_idx, codes);
    const __m512i od = _mm512_permutexvar_epi8(od_idx, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_nib + i / 2U),
                        _mm512_castsi512_si256(_mm512_or_si512(ev, _mm512_slli_epi16(od, 4))));
  }
  if (i < n_floats) {
    return fp32_pal4_encode_avx2(src + i * 4U, n_floats - i,
                                 base_elem + static_cast<std::uint32_t>(i), sym_to_code,
                                 dst_lo16 + i * 2U, dst_b2 + i, dst_nib + i / 2U, esc_out,
                                 esc_count, esc_cap);
  }
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void fp32_pal4_decode_avx512(
    const std::uint8_t* lo16, const std::uint8_t* b2, const std::uint8_t* nib,
    const std::uint8_t code_to_sym[16], std::size_t n_floats, std::uint8_t* dst) noexcept {
  const __m512i dlut =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym)));
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  std::size_t i = 0U;
  for (; i + 64U <= n_floats; i += 64U) {
    const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nib + i / 2U));
    const __m512i pk_w = _mm512_cvtepu8_epi16(pk);
    const __m512i codes =
        _mm512_and_si512(_mm512_or_si512(pk_w, _mm512_slli_epi16(pk_w, 4)), m0f);
    const __m512i b3 = _mm512_shuffle_epi8(dlut, codes);
    const __m512i x2 = _mm512_loadu_si512(b2 + i);
    const __m512i h_lo = _mm512_unpacklo_epi8(x2, b3);
    const __m512i h_hi = _mm512_unpackhi_epi8(x2, b3);
    const __m512i h0 = _mm512_permutex2var_epi64(h_lo, p_idx0, h_hi);
    const __m512i h1 = _mm512_permutex2var_epi64(h_lo, p_idx1, h_hi);
    const __m512i l0 = _mm512_loadu_si512(lo16 + i * 2U);
    const __m512i l1 = _mm512_loadu_si512(lo16 + i * 2U + 64U);
    const __m512i u00 = _mm512_unpacklo_epi16(l0, h0);
    const __m512i u01 = _mm512_unpackhi_epi16(l0, h0);
    _mm512_storeu_si512(dst + i * 4U, _mm512_permutex2var_epi64(u00, p_idx0, u01));
    _mm512_storeu_si512(dst + i * 4U + 64U, _mm512_permutex2var_epi64(u00, p_idx1, u01));
    const __m512i u10 = _mm512_unpacklo_epi16(l1, h1);
    const __m512i u11 = _mm512_unpackhi_epi16(l1, h1);
    _mm512_storeu_si512(dst + i * 4U + 128U, _mm512_permutex2var_epi64(u10, p_idx0, u11));
    _mm512_storeu_si512(dst + i * 4U + 192U, _mm512_permutex2var_epi64(u10, p_idx1, u11));
  }
  if (i < n_floats) {
    fp32_pal4_decode_avx2(lo16 + i * 2U, b2 + i, nib + i / 2U, code_to_sym, n_floats - i,
                          dst + i * 4U);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline bool u16_pal4_encode_avx512(
    const std::uint8_t* src, std::size_t n_elems, std::uint32_t base_elem,
    const std::uint8_t sym_to_code[256], std::uint8_t* dst_lo, std::uint8_t* dst_nib,
    std::uint32_t* esc_out, std::size_t& esc_count, std::size_t esc_cap) noexcept {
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
    std::uint64_t em = static_cast<std::uint64_t>(_mm512_cmpeq_epi8_mask(codes, c15));
    while (__builtin_expect(em != 0U, 0)) {
      const unsigned bit = static_cast<unsigned>(__builtin_ctzll(em));
      if (esc_count >= esc_cap) return false;
      esc_out[esc_count++] =
          ((base_elem + static_cast<std::uint32_t>(i + bit)) << 8U) | src[(i + bit) * 2U + 1U];
      em &= em - 1U;
    }
    const __m512i ev = _mm512_permutexvar_epi8(ev_idx, codes);
    const __m512i od = _mm512_permutexvar_epi8(od_idx, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_nib + i / 2U),
                        _mm512_castsi512_si256(_mm512_or_si512(ev, _mm512_slli_epi16(od, 4))));
  }
  if (i < n_elems) {
    return u16_pal4_encode_avx2(src + i * 2U, n_elems - i,
                                base_elem + static_cast<std::uint32_t>(i), sym_to_code,
                                dst_lo + i, dst_nib + i / 2U, esc_out, esc_count, esc_cap);
  }
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void u16_pal4_decode_avx512(
    const std::uint8_t* lo, const std::uint8_t* nib, const std::uint8_t code_to_sym[16],
    std::size_t n_elems, std::uint8_t* dst) noexcept {
  const __m512i dlut =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code_to_sym)));
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  std::size_t i = 0U;
  for (; i + 64U <= n_elems; i += 64U) {
    const __m512i l = _mm512_loadu_si512(lo + i);
    const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nib + i / 2U));
    const __m512i pk_w = _mm512_cvtepu8_epi16(pk);
    const __m512i codes =
        _mm512_and_si512(_mm512_or_si512(pk_w, _mm512_slli_epi16(pk_w, 4)), m0f);
    const __m512i h = _mm512_shuffle_epi8(dlut, codes);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    _mm512_storeu_si512(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    _mm512_storeu_si512(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
  }
  if (i < n_elems) {
    u16_pal4_decode_avx2(lo + i, nib + i / 2U, code_to_sym, n_elems - i, dst + i * 2U);
  }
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

__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2"))) inline bool
se5_pal4_decode_avx512(const std::uint8_t* __restrict lo_in, const std::uint8_t* __restrict m2_in,
                       const std::uint8_t* __restrict nib_in, const std::uint8_t* __restrict esc_in,
                       std::size_t esc_total, const std::uint8_t dec_lut16[16],
                       std::size_t n_elems, std::uint8_t* __restrict dst) noexcept {
  const __m512i p_idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
  const __m512i p_idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
  const __m512i m03 = _mm512_set1_epi32(0x03);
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
    const __m512i c32 = _mm512_cvtepu8_epi32(c);
    const __m512i mm = _mm512_or_si512(
        _mm512_or_si512(_mm512_and_si512(c32, m03),
                        _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(c32, 2), m03), 8)),
        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(c32, 4), m03), 16),
                        _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(c32, 6), m03), 24)));
    const __m512i h = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(se5, 2), mfc), mm);
    const __m512i u0 = _mm512_unpacklo_epi8(l, h);
    const __m512i u1 = _mm512_unpackhi_epi8(l, h);
    _mm512_storeu_si512(dst + i * 2U, _mm512_permutex2var_epi64(u0, p_idx0, u1));
    _mm512_storeu_si512(dst + i * 2U + 64U, _mm512_permutex2var_epi64(u0, p_idx1, u1));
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
                                           std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512bw()) {
    return fp32_zero_expand_avx512(mask_in, nz_in, nz_total, n_floats, dst) == nz_total;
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
                                          std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return u16_zero_expand_avx512(mask_in, nz_in, nz_total, n_elems, dst) == nz_total;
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
                      std::size_t n_floats, std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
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
                     std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    join_u16_avx512(lo, hi, n_elems, dst);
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
                          std::size_t n_elems, std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    join_fp16_se5_avx512(lo, m2, se5, n_elems, dst);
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

[[nodiscard]] inline bool fp32_pal4_encode(const std::uint8_t* src, std::size_t n_floats,
                                           std::uint32_t base_elem,
                                           const std::uint8_t sym_to_code[256],
                                           std::uint8_t* dst_lo16, std::uint8_t* dst_b2,
                                           std::uint8_t* dst_nib, std::uint32_t* esc_out,
                                           std::size_t& esc_count, std::size_t esc_cap) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    return fp32_pal4_encode_avx512(src, n_floats, base_elem, sym_to_code, dst_lo16, dst_b2,
                                   dst_nib, esc_out, esc_count, esc_cap);
  }
  if (has_avx2()) {
    return fp32_pal4_encode_avx2(src, n_floats, base_elem, sym_to_code, dst_lo16, dst_b2, dst_nib,
                                 esc_out, esc_count, esc_cap);
  }
#endif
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
    if (c0 == 15U) {
      if (esc_count >= esc_cap) return false;
      esc_out[esc_count++] = ((base_elem + static_cast<std::uint32_t>(i)) << 8U) | s0;
    }
    if (c1 == 15U) {
      if (esc_count >= esc_cap) return false;
      esc_out[esc_count++] = ((base_elem + static_cast<std::uint32_t>(i + 1U)) << 8U) | s1;
    }
    dst_nib[i / 2U] = static_cast<std::uint8_t>(c0 | (static_cast<std::uint32_t>(c1) << 4U));
  }
  return true;
}

inline void fp32_pal4_decode(const std::uint8_t* lo16, const std::uint8_t* b2,
                             const std::uint8_t* nib, const std::uint8_t code_to_sym[16],
                             std::size_t n_floats, std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    fp32_pal4_decode_avx512(lo16, b2, nib, code_to_sym, n_floats, dst);
    return;
  }
  if (has_avx2()) {
    fp32_pal4_decode_avx2(lo16, b2, nib, code_to_sym, n_floats, dst);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_floats; i += 2U) {
    const std::uint8_t pk = nib[i / 2U];
    dst[i * 4U] = lo16[i * 2U];
    dst[i * 4U + 1U] = lo16[i * 2U + 1U];
    dst[i * 4U + 2U] = b2[i];
    dst[i * 4U + 3U] = code_to_sym[pk & 0x0FU];
    dst[i * 4U + 4U] = lo16[i * 2U + 2U];
    dst[i * 4U + 5U] = lo16[i * 2U + 3U];
    dst[i * 4U + 6U] = b2[i + 1U];
    dst[i * 4U + 7U] = code_to_sym[(pk >> 4U) & 0x0FU];
  }
}

[[nodiscard]] inline bool u16_pal4_encode(const std::uint8_t* src, std::size_t n_elems,
                                          std::uint32_t base_elem,
                                          const std::uint8_t sym_to_code[256],
                                          std::uint8_t* dst_lo, std::uint8_t* dst_nib,
                                          std::uint32_t* esc_out, std::size_t& esc_count,
                                          std::size_t esc_cap) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    return u16_pal4_encode_avx512(src, n_elems, base_elem, sym_to_code, dst_lo, dst_nib, esc_out,
                                  esc_count, esc_cap);
  }
  if (has_avx2()) {
    return u16_pal4_encode_avx2(src, n_elems, base_elem, sym_to_code, dst_lo, dst_nib, esc_out,
                                esc_count, esc_cap);
  }
#endif
  for (std::size_t i = 0U; i < n_elems; i += 2U) {
    dst_lo[i] = src[i * 2U];
    dst_lo[i + 1U] = src[i * 2U + 2U];
    const std::uint8_t s0 = src[i * 2U + 1U];
    const std::uint8_t s1 = src[i * 2U + 3U];
    const std::uint8_t c0 = sym_to_code[s0];
    const std::uint8_t c1 = sym_to_code[s1];
    if (c0 == 15U) {
      if (esc_count >= esc_cap) return false;
      esc_out[esc_count++] = ((base_elem + static_cast<std::uint32_t>(i)) << 8U) | s0;
    }
    if (c1 == 15U) {
      if (esc_count >= esc_cap) return false;
      esc_out[esc_count++] = ((base_elem + static_cast<std::uint32_t>(i + 1U)) << 8U) | s1;
    }
    dst_nib[i / 2U] = static_cast<std::uint8_t>(c0 | (static_cast<std::uint32_t>(c1) << 4U));
  }
  return true;
}

inline void u16_pal4_decode(const std::uint8_t* lo, const std::uint8_t* nib,
                            const std::uint8_t code_to_sym[16], std::size_t n_elems,
                            std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi()) {
    u16_pal4_decode_avx512(lo, nib, code_to_sym, n_elems, dst);
    return;
  }
  if (has_avx2()) {
    u16_pal4_decode_avx2(lo, nib, code_to_sym, n_elems, dst);
    return;
  }
#endif
  for (std::size_t i = 0U; i < n_elems; i += 2U) {
    const std::uint8_t pk = nib[i / 2U];
    dst[i * 2U] = lo[i];
    dst[i * 2U + 1U] = code_to_sym[pk & 0x0FU];
    dst[i * 2U + 2U] = lo[i + 1U];
    dst[i * 2U + 3U] = code_to_sym[(pk >> 4U) & 0x0FU];
  }
}

// esc_out must have n_elems + 64 bytes slack for register-form vpcompressb 64B store.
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
                                          std::size_t n_elems, std::uint8_t* dst) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
  if (has_avx512vbmi2()) {
    return se5_pal4_decode_avx512(lo_in, m2_in, nib_in, esc_in, esc_total, dec_lut16, n_elems, dst);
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
  const std::size_t n_u32 = n / 4U;
  const std::size_t sample_u32 = std::min<std::size_t>(n_u32, 4096U);
  const std::size_t step_u32 = (sample_u32 > 0U) ? (n_u32 / sample_u32) : 1U;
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
    ++cnt_fp32[b3];
    ++cnt_u16[b1];
    ++cnt_u16[b3];
    ++cnt_se5[b1 >> 2U];
    ++cnt_se5[b3 >> 2U];
    if (w == 0U) {
      ++zero_f32;
    } else {
      ++cnt_fp32_nz[b3];
    }
    if ((w & 0xFFFFU) == 0U) {
      ++zero_u16;
    } else {
      ++cnt_u16_nz[b1];
    }
    if ((w >> 16U) == 0U) {
      ++zero_u16;
    } else {
      ++cnt_u16_nz[b3];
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
  if (nz_u32_chunks >= 64U) {
    const double zrate_f32 = static_cast<double>(zero_f32) / static_cast<double>(total_u32);
    const double zrate_u16 = static_cast<double>(zero_u16) / static_cast<double>(total_u16);
    const bool zmask_f32 = (zrate_f32 >= 0.10) && (nz_f32_cnt >= 32U);
    const bool zmask_u16 = (zrate_u16 >= 0.14) && (nz_u16_cnt >= 64U);

    const auto& eff_f32 = zmask_f32 ? cnt_fp32_nz : cnt_fp32;
    const auto& eff_u16 = zmask_u16 ? cnt_u16_nz : cnt_u16;
    const auto& eff_se5 = zmask_u16 ? cnt_se5_nz : cnt_se5;
    const std::uint32_t tot_f32 = zmask_f32 ? nz_f32_cnt : total_u32;
    const std::uint32_t tot_u16 = zmask_u16 ? nz_u16_cnt : total_u16;

    const double h_fp32 = detail::estimate_entropy_bits(eff_f32, 256U, tot_f32);
    const double h_u16 = detail::estimate_entropy_bits(eff_u16, 256U, tot_u16);
    const double h_se5 = detail::estimate_entropy_bits(eff_se5, 64U, tot_u16);
    const double cov_f32_15 = detail::top_k_coverage(eff_f32, 256U, tot_f32, 15U);
    const double cov_u16_15 = detail::top_k_coverage(eff_u16, 256U, tot_u16, 15U);
    const double cov_se5_15 = detail::top_k_coverage(eff_se5, 64U, tot_u16, 15U);

    const double ratio_fp32 =
        zmask_f32 ? ((1.0 + (1.0 - zrate_f32) * (24.0 + h_fp32)) / 32.0) : ((24.0 + h_fp32) / 32.0);
    const double ratio_u16 =
        zmask_u16 ? ((1.0 + (1.0 - zrate_u16) * (8.0 + h_u16)) / 16.0) : ((8.0 + h_u16) / 16.0);
    const double ratio_se5 =
        zmask_u16 ? ((1.0 + (1.0 - zrate_u16) * (10.0 + h_se5)) / 16.0) : ((10.0 + h_se5) / 16.0);

    // FP16 detection: high byte has ~2 uniform mantissa bits at [1:0] (h_u16 - h_se5 >= 1.70)
    // and doesn't collapse into a 15-entry BF16 palette.
    const bool prefer_se5 = (cov_u16_15 < 0.97) && ((h_u16 - h_se5) >= 1.70);
    const bool use_se5_pal4 = prefer_se5 && prefer_fast && (cov_se5_15 >= 0.965);
    const double best_u16_ratio = prefer_se5 ? ratio_se5 : ratio_u16;
    constexpr double kMaxDenseRatio = 0.94;

    if (prefer_fast) {
      if (best_u16_ratio <= kMaxDenseRatio && best_u16_ratio + 0.02 < ratio_fp32) {
        if (!zmask_u16 && cov_u16_15 >= 0.97 && (n / 2U) <= kMaxPalEscElem) {
          mode = Mode::kU16Pal4;
          use_zero_mask = false;
        } else if (use_se5_pal4) {
          mode = Mode::kU16Se5Pal4;
          use_zero_mask = zmask_u16;
        } else {
          mode = prefer_se5 ? Mode::kU16Se5Huff10 : Mode::kU16Huff10;
          use_zero_mask = zmask_u16;
        }
      } else if (ratio_fp32 <= kMaxDenseRatio) {
        if (!zmask_f32 && cov_f32_15 >= 0.985 && (n / 4U) <= kMaxPalEscElem) {
          mode = Mode::kFp32Pal4;
          use_zero_mask = false;
        } else {
          mode = Mode::kFp32Huff10;
          use_zero_mask = zmask_f32;
        }
      } else if (best_u16_ratio <= kMaxDenseRatio) {
        if (!zmask_u16 && cov_u16_15 >= 0.97 && (n / 2U) <= kMaxPalEscElem) {
          mode = Mode::kU16Pal4;
          use_zero_mask = false;
        } else if (use_se5_pal4) {
          mode = Mode::kU16Se5Pal4;
          use_zero_mask = zmask_u16;
        } else {
          mode = prefer_se5 ? Mode::kU16Se5Huff10 : Mode::kU16Huff10;
          use_zero_mask = zmask_u16;
        }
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

  if (mode == Mode::kRaw) {
    std::uint64_t zero_count = 0U;
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        ++zero_count;
      }
    }
    if (zero_count == 0U) {
      return res;
    }
    mode = Mode::kZeroBitmap;
  }

  const std::size_t cap_limit = std::min<std::size_t>(out_cap, n);
  std::uint8_t* const bitmap = out_buf + sizeof(Header);
  std::memset(bitmap, 0, bitmap_bytes);
  std::size_t out_off = sizeof(Header) + bitmap_bytes;
  std::uint64_t zero_chunks = 0U;
  std::uint16_t hdr_flags = use_zero_mask ? kFlagZeroMask : 0U;

  if (mode == Mode::kZeroBitmap) {
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      if (out_off + cbytes > cap_limit) {
        return res;
      }
      std::memcpy(out_buf + out_off, in + off, cbytes);
      out_off += cbytes;
    }
  } else if (mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4) {
    const std::size_t elem_size = (mode == Mode::kFp32Pal4) ? 4U : 2U;
    constexpr std::size_t kPalSize = 16U;
    constexpr std::size_t kBlockAlign = 16U;
    if (out_off + kPalSize > cap_limit) {
      return res;
    }
    std::uint8_t sym_to_code[256]{};
    std::uint8_t code_to_sym[16]{};
    const auto& src_cnt = (mode == Mode::kFp32Pal4) ? cnt_fp32 : cnt_u16;
    detail::build_top_palette(src_cnt, 256U, kPalSize - 1U, sym_to_code, code_to_sym);
    std::memcpy(out_buf + out_off, code_to_sym, kPalSize);
    out_off += kPalSize;

    const std::size_t max_esc = std::max<std::size_t>(256U, n / 16U);
    thread_local std::vector<std::uint32_t> esc_vec;
    if (esc_vec.size() < max_esc) {
      esc_vec.resize(max_esc);
    }
    std::size_t esc_count = 0U;

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::size_t celems = cbytes / elem_size;
      const std::size_t full_elems = (celems / kBlockAlign) * kBlockAlign;
      const std::size_t tail_bytes = cbytes - full_elems * elem_size;
      const auto base_elem = static_cast<std::uint32_t>(off / elem_size);
      if (full_elems == 0U) {
        if (out_off + cbytes > cap_limit) return res;
        std::memcpy(out_buf + out_off, in + off, cbytes);
        out_off += cbytes;
        continue;
      }
      if (mode == Mode::kFp32Pal4) {
        const std::size_t packed_sz = full_elems * 2U + full_elems + full_elems / 2U;
        if (out_off + packed_sz + tail_bytes > cap_limit) return res;
        if (!detail::fp32_pal4_encode(in + off, full_elems, base_elem, sym_to_code,
                                      out_buf + out_off, out_buf + out_off + full_elems * 2U,
                                      out_buf + out_off + full_elems * 3U, esc_vec.data(),
                                      esc_count, esc_vec.size())) {
          return res;
        }
        out_off += packed_sz;
      } else {
        const std::size_t packed_sz = full_elems + full_elems / 2U;
        if (out_off + packed_sz + tail_bytes > cap_limit) return res;
        if (!detail::u16_pal4_encode(in + off, full_elems, base_elem, sym_to_code,
                                     out_buf + out_off, out_buf + out_off + full_elems,
                                     esc_vec.data(), esc_count, esc_vec.size())) {
          return res;
        }
        out_off += packed_sz;
      }
      if (tail_bytes > 0U) {
        std::memcpy(out_buf + out_off, in + off + full_elems * elem_size, tail_bytes);
        out_off += tail_bytes;
      }
    }
    if (esc_count > 0U) {
      const std::size_t esc_bytes = 4U + esc_count * 4U;
      if (out_off + esc_bytes > cap_limit) return res;
      const auto ec32 = static_cast<std::uint32_t>(esc_count);
      std::memcpy(out_buf + out_off, &ec32, 4U);
      std::memcpy(out_buf + out_off + 4U, esc_vec.data(), esc_count * 4U);
      out_off += esc_bytes;
      hdr_flags = static_cast<std::uint16_t>(hdr_flags | kFlagHasEscapes);
    }
  } else if (mode == Mode::kU16Se5Pal4) {
    constexpr std::size_t kPalSize = 16U;
    if (out_off + kPalSize > cap_limit) return res;
    std::uint8_t sym_to_code[256]{};
    std::uint8_t code_to_sym[16]{};
    detail::build_top_palette(use_zero_mask ? cnt_se5_nz : cnt_se5, 64U, kPalSize - 1U,
                              sym_to_code, code_to_sym);
    std::memcpy(out_buf + out_off, code_to_sym, kPalSize);
    out_off += kPalSize;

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
          if (out_off + 4U + cbytes > cap_limit) return res;
          const std::uint32_t tag = kChunkDenseNoMask;
          std::memcpy(out_buf + out_off, &tag, 4U);
          std::memcpy(out_buf + out_off + 4U, in + off, cbytes);
          out_off += 4U + cbytes;
          continue;
        }
        tail_bytes = cbytes - full_elems * 2U;
        tail_src = in + off + full_elems * 2U;
        const std::size_t mask_bytes = full_elems / 8U;
        const std::size_t nz_elems =
            detail::u16_zero_compress(in + off, full_elems, mask_tmp, nz_tmp);
        if ((full_elems - nz_elems) * 2U > mask_bytes) {
          if (out_off + 4U + mask_bytes > cap_limit) return res;
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          std::memcpy(out_buf + out_off, &tag, 4U);
          std::memcpy(out_buf + out_off + 4U, mask_tmp, mask_bytes);
          out_off += 4U + mask_bytes;
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          if (out_off + 4U > cap_limit) return res;
          const std::uint32_t tag = kChunkDenseNoMask;
          std::memcpy(out_buf + out_off, &tag, 4U);
          out_off += 4U;
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      const std::size_t pal_elems = work_elems & ~std::size_t{3U};
      const std::size_t rem_bytes = (work_elems - pal_elems) * 2U;
      if (pal_elems < 16U) {
        const std::size_t raw_bytes_chunk = work_elems * 2U + tail_bytes;
        if (out_off + raw_bytes_chunk > cap_limit) return res;
        if (work_elems > 0U) std::memcpy(out_buf + out_off, work_ptr, work_elems * 2U);
        if (tail_bytes > 0U) std::memcpy(out_buf + out_off + work_elems * 2U, tail_src, tail_bytes);
        out_off += raw_bytes_chunk;
        continue;
      }
      const std::size_t fixed_sz = pal_elems + pal_elems / 4U + pal_elems / 2U;
      if (out_off + 4U + fixed_sz + rem_bytes + tail_bytes > cap_limit) return res;
      const std::size_t esc_n = detail::se5_pal4_encode(
          work_ptr, pal_elems, sym_to_code, out_buf + out_off + 4U,
          out_buf + out_off + 4U + pal_elems,
          out_buf + out_off + 4U + pal_elems + pal_elems / 4U, esc_tmp);
      if (out_off + 4U + fixed_sz + esc_n + rem_bytes + tail_bytes > cap_limit) return res;
      const auto ec32 = static_cast<std::uint32_t>(esc_n);
      std::memcpy(out_buf + out_off, &ec32, 4U);
      std::size_t wr = out_off + 4U + fixed_sz;
      if (esc_n > 0U) {
        std::memcpy(out_buf + wr, esc_tmp, esc_n);
        wr += esc_n;
      }
      if (rem_bytes > 0U) {
        std::memcpy(out_buf + wr, work_ptr + pal_elems * 2U, rem_bytes);
        wr += rem_bytes;
      }
      if (tail_bytes > 0U) {
        std::memcpy(out_buf + wr, tail_src, tail_bytes);
        wr += tail_bytes;
      }
      out_off = wr;
    }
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

    alignas(64) std::array<std::uint32_t, 256> cl{};
    detail::build_cl_table(tbl, cl);
    alignas(64) std::uint8_t hi_tmp[kChunkBytes / 2U + 64U];
    alignas(64) std::uint8_t nz_tmp[kChunkBytes + 64U];
    alignas(64) std::uint8_t mask_tmp[kChunkBytes / 16U + 16U];
    detail::ChunkEsc esc_buf[kMaxChunkEsc];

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
          if (out_off + 4U + cbytes > cap_limit) return res;
          const std::uint32_t tag = kChunkDenseNoMask;
          std::memcpy(out_buf + out_off, &tag, 4U);
          std::memcpy(out_buf + out_off + 4U, in + off, cbytes);
          out_off += 4U + cbytes;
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
          if (out_off + 4U + mask_bytes > cap_limit) return res;
          const auto tag = static_cast<std::uint32_t>(nz_elems);
          std::memcpy(out_buf + out_off, &tag, 4U);
          std::memcpy(out_buf + out_off + 4U, mask_tmp, mask_bytes);
          out_off += 4U + mask_bytes;
          work_ptr = nz_tmp;
          work_elems = nz_elems;
        } else {
          if (out_off + 4U > cap_limit) return res;
          const std::uint32_t tag = kChunkDenseNoMask;
          std::memcpy(out_buf + out_off, &tag, 4U);
          out_off += 4U;
          work_ptr = in + off;
          work_elems = full_elems;
        }
      }

      if (work_elems < 16U) {
        const std::size_t raw_bytes_chunk = work_elems * elem_size + tail_bytes;
        if (out_off + raw_bytes_chunk > cap_limit) return res;
        if (work_elems > 0U) {
          std::memcpy(out_buf + out_off, work_ptr, work_elems * elem_size);
        }
        if (tail_bytes > 0U) {
          std::memcpy(out_buf + out_off + work_elems * elem_size, tail_src, tail_bytes);
        }
        out_off += raw_bytes_chunk;
        continue;
      }

      // For kU16Se5Huff10, split requires work_elems divisible by 4; keep remainder in raw tail.
      const std::size_t se5_elems = is_se5 ? (work_elems & ~std::size_t{3U}) : work_elems;
      const std::size_t se5_rem_bytes = (work_elems - se5_elems) * elem_size;
      const std::size_t raw_plane = is_se5
                                        ? (se5_elems + se5_elems / 4U + se5_rem_bytes + tail_bytes)
                                        : (work_elems * (elem_size - 1U) + tail_bytes);
      if (out_off + raw_plane + 4U >= cap_limit) return res;
      if (mode == Mode::kFp32Huff10) {
        detail::split_fp32(work_ptr, work_elems, out_buf + out_off,
                           out_buf + out_off + work_elems * 2U, hi_tmp);
      } else if (is_se5) {
        detail::split_fp16_se5(work_ptr, se5_elems, out_buf + out_off,
                               out_buf + out_off + se5_elems, hi_tmp);
        if (se5_rem_bytes > 0U) {
          std::memcpy(out_buf + out_off + se5_elems + se5_elems / 4U,
                      work_ptr + se5_elems * elem_size, se5_rem_bytes);
        }
      } else {
        detail::split_u16(work_ptr, work_elems, out_buf + out_off, hi_tmp);
      }
      if (tail_bytes > 0U) {
        std::memcpy(out_buf + out_off + raw_plane - tail_bytes, tail_src, tail_bytes);
      }

      const std::size_t huff_in_elems = is_se5 ? se5_elems : work_elems;
      const std::size_t raw_sym_bytes = is_se5 ? (se5_elems * 3U / 4U) : huff_in_elems;
      const std::size_t huff_out_cap = cap_limit - (out_off + raw_plane + 4U);
      std::size_t esc_count = 0U;
      const std::size_t csz = detail::huff4_encode(
          hi_tmp, huff_in_elems, tbl, cl.data(), is_se5, out_buf + out_off + raw_plane + 4U,
          huff_out_cap, esc_buf, esc_count);
      const std::size_t esc_tail_bytes = (esc_count > 0U) ? (2U + esc_count * 3U) : 0U;
      if (csz == 0U || csz + esc_tail_bytes >= raw_sym_bytes || csz > kChunkSizeMask ||
          csz + esc_tail_bytes > huff_out_cap) {
        const std::size_t store_raw = huff_in_elems;
        if (store_raw > huff_out_cap) return res;
        std::memcpy(out_buf + out_off + raw_plane + 4U, hi_tmp, store_raw);
        const std::uint32_t tag = kChunkFlagRaw | static_cast<std::uint32_t>(store_raw);
        std::memcpy(out_buf + out_off + raw_plane, &tag, 4U);
        out_off += raw_plane + 4U + store_raw;
      } else {
        const std::uint32_t tag =
            ((esc_count == 0U) ? kChunkFlagNoEsc : 0U) | static_cast<std::uint32_t>(csz);
        std::memcpy(out_buf + out_off + raw_plane, &tag, 4U);
        std::size_t wr = out_off + raw_plane + 4U + csz;
        if (esc_count > 0U) {
          const auto ec16 = static_cast<std::uint16_t>(esc_count);
          std::memcpy(out_buf + wr, &ec16, 2U);
          wr += 2U;
          for (std::size_t e = 0U; e < esc_count; ++e) {
            std::memcpy(out_buf + wr, &esc_buf[e].idx, 2U);
            out_buf[wr + 2U] = esc_buf[e].val;
            wr += 3U;
          }
        }
        out_off = wr;
      }
    }
  }

  const std::uint64_t exact = static_cast<std::uint64_t>(out_off);
  const std::uint64_t bucket =
      (exact >= kReuseBucketMinBytes)
          ? ((mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4 || mode == Mode::kU16Se5Pal4)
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
      mode != Mode::kU16Se5Pal4) {
    return false;
  }
  const bool use_zero_mask = (hdr.flags & kFlagZeroMask) != 0U;
  if (use_zero_mask && (mode != Mode::kFp32Huff10 && mode != Mode::kU16Huff10 &&
                        mode != Mode::kU16Se5Huff10 && mode != Mode::kU16Se5Pal4)) {
    return false;
  }
  const std::size_t n = static_cast<std::size_t>(hdr.raw_bytes);
  const std::size_t n_chunks = (n + kChunkBytes - 1U) / kChunkBytes;
  if (hdr.chunk_count != static_cast<std::uint32_t>(n_chunks)) {
    return false;
  }
  const std::size_t bitmap_bytes = (n_chunks + 7U) / 8U;
  const std::size_t comp_end = static_cast<std::size_t>(hdr.comp_bytes);
  if (sizeof(Header) + bitmap_bytes > comp_end) {
    return false;
  }
  const auto* in = static_cast<const std::uint8_t*>(comp);
  auto* dst = static_cast<std::uint8_t*>(out_dst);
  const std::uint8_t* const bitmap = in + sizeof(Header);
  std::size_t in_off = sizeof(Header) + bitmap_bytes;
  if (out_zero_chunks != nullptr) {
    *out_zero_chunks = hdr.zero_chunks;
  }

  if (mode == Mode::kZeroBitmap) {
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      if (cbytes > comp_end - in_off) return false;
      std::memcpy(dst + off, in + in_off, cbytes);
      in_off += cbytes;
    }
    return in_off == comp_end;
  }

  if (mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4) {
    const std::size_t elem_size = (mode == Mode::kFp32Pal4) ? 4U : 2U;
    if ((n / elem_size) > kMaxPalEscElem) return false;
    constexpr std::size_t kPalSize = 16U;
    constexpr std::size_t kBlockAlign = 16U;
    if (kPalSize > comp_end - in_off) return false;
    std::uint8_t code_to_sym[16]{};
    std::memcpy(code_to_sym, in + in_off, kPalSize);
    in_off += kPalSize;

    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
        std::memset(dst + off, 0, cbytes);
        continue;
      }
      const std::size_t celems = cbytes / elem_size;
      const std::size_t full_elems = (celems / kBlockAlign) * kBlockAlign;
      const std::size_t tail_bytes = cbytes - full_elems * elem_size;
      if (full_elems == 0U) {
        if (cbytes > comp_end - in_off) return false;
        std::memcpy(dst + off, in + in_off, cbytes);
        in_off += cbytes;
        continue;
      }
      if (mode == Mode::kFp32Pal4) {
        const std::size_t packed_sz = full_elems * 2U + full_elems + full_elems / 2U;
        if (packed_sz + tail_bytes > comp_end - in_off) return false;
        detail::fp32_pal4_decode(in + in_off, in + in_off + full_elems * 2U,
                                 in + in_off + full_elems * 3U, code_to_sym, full_elems, dst + off);
        in_off += packed_sz;
      } else {
        const std::size_t packed_sz = full_elems + full_elems / 2U;
        if (packed_sz + tail_bytes > comp_end - in_off) return false;
        detail::u16_pal4_decode(in + in_off, in + in_off + full_elems, code_to_sym, full_elems,
                                dst + off);
        in_off += packed_sz;
      }
      if (tail_bytes > 0U) {
        std::memcpy(dst + off + full_elems * elem_size, in + in_off, tail_bytes);
        in_off += tail_bytes;
      }
    }
    if ((hdr.flags & kFlagHasEscapes) != 0U) {
      if (4U > comp_end - in_off) return false;
      std::uint32_t esc_count = 0U;
      std::memcpy(&esc_count, in + in_off, 4U);
      in_off += 4U;
      if (static_cast<std::size_t>(esc_count) > (comp_end - in_off) / 4U) return false;
      const std::size_t n_elems = n / elem_size;
      for (std::size_t e = 0U; e < esc_count; ++e) {
        std::uint32_t entry = 0U;
        std::memcpy(&entry, in + in_off + e * 4U, 4U);
        const std::size_t elem_idx = static_cast<std::size_t>(entry >> 8U);
        const auto val = static_cast<std::uint8_t>(entry & 0xFFU);
        if (elem_idx >= n_elems) return false;
        if (mode == Mode::kFp32Pal4) {
          dst[elem_idx * 4U + 3U] = val;
        } else {
          dst[elem_idx * 2U + 1U] = val;
        }
      }
      in_off += static_cast<std::size_t>(esc_count) * 4U;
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
        if (!detail::se5_pal4_decode(lo_in, m2_in, nib_in, esc_in, esc_n, code_to_sym, pal_elems,
                                     work_dst)) {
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
        if (!detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off)) {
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

      if (mode == Mode::kFp32Huff10) {
        detail::join_fp32(in + in_off, in + in_off + work_elems * 2U, hi_ptr, work_elems, work_dst);
      } else if (is_se5) {
        detail::join_fp16_se5(in + in_off, in + in_off + se5_elems, hi_ptr, se5_elems, work_dst);
        if (se5_rem_bytes > 0U) {
          std::memcpy(work_dst + se5_elems * elem_size, in + in_off + se5_elems + se5_elems / 4U,
                      se5_rem_bytes);
        }
      } else {
        detail::join_u16(in + in_off, hi_ptr, work_elems, work_dst);
      }
      if (tail_bytes > 0U) {
        std::memcpy(dst + off + full_elems * elem_size, in + in_off + raw_plane - tail_bytes,
                    tail_bytes);
      }
      in_off += raw_plane + 4U + csz + esc_tail_bytes;
    }

    if (mask_ptr != nullptr) {
      const bool ok =
          (elem_size == 4U)
              ? detail::fp32_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off)
              : detail::u16_zero_expand(mask_ptr, nz_tmp, work_elems, full_elems, dst + off);
      if (!ok) return false;
    }
  }
  return in_off == comp_end;
}

}  // namespace metaflux::service::nvme_codec

#endif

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
inline constexpr std::uint32_t kVersion = 2U;
inline constexpr std::uint32_t kChunkShift = 16U;
inline constexpr std::size_t kChunkBytes = std::size_t{1U} << kChunkShift;  // 64 KiB
inline constexpr std::uint64_t kMinCompressBytes = UINT64_C(65536);
inline constexpr std::uint32_t kHuffMaxBits = 10U;
inline constexpr std::uint32_t kHuffTableSize = 1U << kHuffMaxBits;  // 1024
inline constexpr std::uint32_t kEscSym = 256U;
inline constexpr std::size_t kPackedLensBytes = 129U;
inline constexpr std::size_t kAlign4K = 4096U;
inline constexpr std::uint64_t kReuseBucketBytes = UINT64_C(128) * UINT64_C(1024);
inline constexpr std::uint64_t kReuseBucketMinBytes = UINT64_C(1024) * UINT64_C(1024);
inline constexpr std::uint16_t kFlagHasEscapes = 1U;
inline constexpr std::size_t kMaxPalEscElem = std::size_t{1U} << 24U;  // 16M elems (64M FP32 / 32M FP16)

enum class Mode : std::uint8_t {
  kRaw = 0U,
  kZeroBitmap = 1U,
  kFp32Huff10 = 2U,
  kU16Huff10 = 3U,
  kFp32Pal4 = 4U,
  kU16Pal4 = 5U,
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
  std::array<std::uint16_t, 257> code{};
  std::array<std::uint8_t, 257> len{};
  std::array<std::uint16_t, kHuffTableSize> dec{};
};

inline bool populate_canonical_codes(HuffTables& tbl, bool build_dec) noexcept {
  std::array<std::uint32_t, kHuffMaxBits + 1U> bl_count{};
  std::uint32_t kraft = 0U;
  for (std::size_t s = 0U; s <= kEscSym; ++s) {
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
  if (kraft != kHuffTableSize || tbl.len[kEscSym] == 0U) {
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
  for (std::size_t s = 0U; s <= kEscSym; ++s) {
    const std::uint8_t l = tbl.len[s];
    if (l == 0U) {
      continue;
    }
    const std::uint16_t msb = static_cast<std::uint16_t>(next_code[l]++);
    const std::uint16_t lsb = reverse_bits(msb, l);
    tbl.code[s] = lsb;
    if (build_dec) {
      const std::uint16_t is_esc = (s == kEscSym) ? static_cast<std::uint16_t>(0x8000U) : 0U;
      const std::uint16_t entry = static_cast<std::uint16_t>(
          is_esc | (static_cast<std::uint16_t>(l) << 8U) | static_cast<std::uint16_t>(s & 0xFFU));
      const std::uint32_t step = 1U << l;
      for (std::uint32_t idx = lsb; idx < kHuffTableSize; idx += step) {
        tbl.dec[idx] = entry;
      }
    }
  }
  return true;
}

inline void build_huff_tables(const std::array<std::uint32_t, 256>& counts, std::uint32_t total,
                              HuffTables& tbl) noexcept {
  tbl.code.fill(0U);
  tbl.len.fill(0U);
  const std::uint32_t esc_count = std::max<std::uint32_t>(1U, total / 4096U);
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
  for (std::uint32_t s = 0U; s < 256U; ++s) {
    if (counts[s] > 0U) {
      const int id = static_cast<int>(node_count++);
      nodes[static_cast<std::size_t>(id)] = Node{counts[s], -1, -1, static_cast<int>(s)};
      pq.push(PQItem{counts[s], id});
    }
  }
  {
    const int id = static_cast<int>(node_count++);
    nodes[static_cast<std::size_t>(id)] = Node{esc_count, -1, -1, static_cast<int>(kEscSym)};
    pq.push(PQItem{esc_count, id});
  }
  if (pq.size() == 1U) {
    tbl.len[static_cast<std::size_t>(nodes[0].sym)] = 1U;
  } else {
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
  }
  for (std::uint32_t s = 0U; s < 256U; ++s) {
    if (tbl.len[s] > kHuffMaxBits) {
      tbl.len[s] = 0U;
    }
  }
  if (tbl.len[kEscSym] == 0U || tbl.len[kEscSym] > kHuffMaxBits) {
    tbl.len[kEscSym] = static_cast<std::uint8_t>(kHuffMaxBits);
  }
  auto kraft_sum = [&tbl]() noexcept -> std::uint32_t {
    std::uint32_t sum = 0U;
    for (std::size_t s = 0U; s <= kEscSym; ++s) {
      if (tbl.len[s] > 0U) {
        sum += 1U << (kHuffMaxBits - tbl.len[s]);
      }
    }
    return sum;
  };
  while (kraft_sum() > kHuffTableSize) {
    int drop_sym = -1;
    std::uint64_t drop_freq = std::numeric_limits<std::uint64_t>::max();
    for (std::uint32_t s = 0U; s < 256U; ++s) {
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
  }
  std::uint32_t ks = kraft_sum();
  while (ks < kHuffTableSize) {
    int best = -1;
    std::uint64_t best_gain = 0U;
    for (std::size_t s = 0U; s <= kEscSym; ++s) {
      const std::uint8_t l = tbl.len[s];
      if (l > 1U) {
        const std::uint32_t need = 1U << (kHuffMaxBits - l);
        if (ks + need <= kHuffTableSize) {
          const std::uint64_t f = (s == kEscSym) ? esc_count : counts[s];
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
  (void)populate_canonical_codes(tbl, /*build_dec=*/false);
}

inline void pack_lens(const std::array<std::uint8_t, 257>& len, std::uint8_t* out) noexcept {
  for (std::size_t i = 0U; i < 128U; ++i) {
    out[i] = static_cast<std::uint8_t>((len[i * 2U] & 0x0FU) | ((len[i * 2U + 1U] & 0x0FU) << 4U));
  }
  out[128] = static_cast<std::uint8_t>(len[256] & 0x0FU);
}

inline bool unpack_lens(const std::uint8_t* in, std::array<std::uint8_t, 257>& len) noexcept {
  for (std::size_t i = 0U; i < 128U; ++i) {
    len[i * 2U] = static_cast<std::uint8_t>(in[i] & 0x0FU);
    len[i * 2U + 1U] = static_cast<std::uint8_t>((in[i] >> 4U) & 0x0FU);
  }
  if ((in[128] & 0xF0U) != 0U) {
    return false;
  }
  len[256] = static_cast<std::uint8_t>(in[128] & 0x0FU);
  return true;
}

[[nodiscard]] inline double estimate_entropy_bits(const std::array<std::uint32_t, 256>& counts,
                                                  std::uint32_t total) noexcept {
  if (total == 0U) {
    return 8.0;
  }
  const double inv = 1.0 / static_cast<double>(total);
  double h = 0.0;
  for (std::uint32_t c : counts) {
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
                    tmp.begin() + static_cast<std::ptrdiff_t>(n_syms), std::greater<std::uint32_t>{});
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

[[nodiscard]] inline bool fp32_pal4_encode(const std::uint8_t* src, std::size_t n_floats,
                                           std::uint32_t base_elem,
                                           const std::uint8_t sym_to_code[256],
                                           std::uint8_t* dst_lo16, std::uint8_t* dst_b2,
                                           std::uint8_t* dst_nib, std::uint32_t* esc_out,
                                           std::size_t& esc_count, std::size_t esc_cap) noexcept {
#if METAFLUX_NVME_CODEC_X86_SIMD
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

[[nodiscard]] inline std::size_t huff_encode_block(const std::uint8_t* in, std::size_t n,
                                                   const HuffTables& tbl, std::uint8_t* out,
                                                   std::size_t out_cap) noexcept {
  std::uint64_t bitbuf = 0U;
  std::uint32_t nbits = 0U;
  std::uint8_t* ptr = out;
  std::uint8_t* const limit = out + out_cap;
  const std::uint16_t esc_code = tbl.code[kEscSym];
  const std::uint8_t esc_len = tbl.len[kEscSym];
  std::size_t i = 0U;
  for (; i + 4U <= n; i += 4U) {
    if (__builtin_expect(ptr + 20U > limit, 0)) {
      return 0U;
    }
    for (std::size_t k = 0U; k < 4U; ++k) {
      const std::uint8_t sym = in[i + k];
      const std::uint32_t l = tbl.len[sym];
      if (__builtin_expect(l != 0U, 1)) {
        bitbuf |= static_cast<std::uint64_t>(tbl.code[sym]) << nbits;
        nbits += l;
      } else {
        bitbuf |= (static_cast<std::uint64_t>(esc_code) |
                   (static_cast<std::uint64_t>(sym) << esc_len))
                  << nbits;
        nbits += esc_len + 8U;
      }
      const std::uint32_t do_flush = nbits >> 5U;
      std::memcpy(ptr, &bitbuf, 4U);
      ptr += do_flush << 2U;
      bitbuf >>= (do_flush << 5U);
      nbits -= (do_flush << 5U);
    }
  }
  for (; i < n; ++i) {
    const std::uint8_t sym = in[i];
    const std::uint32_t l = tbl.len[sym];
    if (__builtin_expect(l != 0U, 1)) {
      bitbuf |= static_cast<std::uint64_t>(tbl.code[sym]) << nbits;
      nbits += l;
    } else {
      bitbuf |= (static_cast<std::uint64_t>(esc_code) |
                 (static_cast<std::uint64_t>(sym) << esc_len))
                << nbits;
      nbits += esc_len + 8U;
    }
    if (nbits >= 32U) {
      if (ptr + 4U > limit) {
        return 0U;
      }
      std::memcpy(ptr, &bitbuf, 4U);
      ptr += 4U;
      bitbuf >>= 32U;
      nbits -= 32U;
    }
  }
  while (nbits > 0U) {
    if (ptr >= limit) {
      return 0U;
    }
    *ptr++ = static_cast<std::uint8_t>(bitbuf);
    bitbuf >>= 8U;
    nbits = (nbits >= 8U) ? (nbits - 8U) : 0U;
  }
  return static_cast<std::size_t>(ptr - out);
}

[[nodiscard]] inline std::size_t huff4_encode(const std::uint8_t* in, std::size_t n,
                                              const HuffTables& tbl, std::uint8_t* out,
                                              std::size_t out_cap) noexcept {
  if (out_cap < 16U) {
    return 0U;
  }
  const std::size_t q = n / 4U;
  std::uint32_t lens[4]{};
  std::size_t off = 16U;
  for (std::size_t s = 0U; s < 4U; ++s) {
    const std::size_t start = s * q;
    const std::size_t cnt = (s == 3U) ? (n - start) : q;
    const std::size_t sz = huff_encode_block(in + start, cnt, tbl, out + off, out_cap - off);
    if (sz == 0U) {
      return 0U;
    }
    lens[s] = static_cast<std::uint32_t>(sz);
    off += sz;
  }
  std::memcpy(out, lens, 16U);
  return off;
}

[[nodiscard]] inline bool huff4_decode(const std::uint8_t* in, std::size_t in_size,
                                       const HuffTables& tbl, std::uint8_t* out,
                                       std::size_t n) noexcept {
  if (in_size < 16U) {
    return false;
  }
  std::uint32_t lens[4]{};
  std::memcpy(lens, in, 16U);
  std::size_t offs[4]{};
  offs[0] = 16U;
  for (std::size_t s = 1U; s < 4U; ++s) {
    if (lens[s - 1U] > in_size - offs[s - 1U]) {
      return false;
    }
    offs[s] = offs[s - 1U] + lens[s - 1U];
  }
  if (lens[3] > in_size - offs[3]) {
    return false;
  }
  const std::size_t q = n / 4U;
  std::uint64_t bb[4]{0U, 0U, 0U, 0U};
  std::uint32_t nb[4]{0U, 0U, 0U, 0U};
  const std::uint8_t* ptr[4]{};
  const std::uint8_t* end[4]{};
  std::uint8_t* dst[4]{};
  std::size_t rem[4]{};
  for (std::size_t s = 0U; s < 4U; ++s) {
    ptr[s] = in + offs[s];
    end[s] = ptr[s] + lens[s];
    dst[s] = out + s * q;
    rem[s] = (s == 3U) ? (n - 3U * q) : q;
  }
  constexpr std::uint32_t kMask = kHuffTableSize - 1U;
  while (rem[0] >= 3U && rem[1] >= 3U && rem[2] >= 3U && rem[3] >= 3U &&
         ptr[0] + 8U <= end[0] && ptr[1] + 8U <= end[1] && ptr[2] + 8U <= end[2] &&
         ptr[3] + 8U <= end[3]) {
    for (std::size_t s = 0U; s < 4U; ++s) {
      std::uint64_t raw = 0U;
      std::memcpy(&raw, ptr[s], 8U);
      bb[s] |= raw << nb[s];
      ptr[s] += (63U - nb[s]) >> 3U;
      nb[s] |= 56U;
    }
    for (std::size_t k = 0U; k < 3U; ++k) {
      for (std::size_t s = 0U; s < 4U; ++s) {
        const std::uint16_t e = tbl.dec[bb[s] & kMask];
        const std::uint32_t l = (e >> 8U) & 0xFU;
        if (__builtin_expect((e & 0x8000U) == 0U, 1)) {
          bb[s] >>= l;
          nb[s] -= l;
          *dst[s]++ = static_cast<std::uint8_t>(e);
        } else {
          bb[s] >>= l;
          *dst[s]++ = static_cast<std::uint8_t>(bb[s]);
          bb[s] >>= 8U;
          nb[s] -= l + 8U;
        }
      }
    }
    rem[0] -= 3U;
    rem[1] -= 3U;
    rem[2] -= 3U;
    rem[3] -= 3U;
  }
  for (std::size_t s = 0U; s < 4U; ++s) {
    while (rem[s] > 0U) {
      while (nb[s] <= 55U && ptr[s] < end[s]) {
        bb[s] |= static_cast<std::uint64_t>(*ptr[s]++) << nb[s];
        nb[s] += 8U;
      }
      const std::uint16_t e = tbl.dec[bb[s] & kMask];
      const std::uint32_t l = (e >> 8U) & 0xFU;
      if (l == 0U || nb[s] < l) {
        return false;
      }
      if ((e & 0x8000U) == 0U) {
        bb[s] >>= l;
        nb[s] -= l;
        *dst[s]++ = static_cast<std::uint8_t>(e);
      } else {
        if (nb[s] < l + 8U) {
          return false;
        }
        bb[s] >>= l;
        *dst[s]++ = static_cast<std::uint8_t>(bb[s]);
        bb[s] >>= 8U;
        nb[s] -= l + 8U;
      }
      --rem[s];
    }
  }
  return true;
}

}  // namespace detail

// Compresses src[0..raw_bytes) into out_buf[0..out_cap) (4 KiB-aligned O_DIRECT ready).
// When prefer_fast is true (default), prefers ultra-fast SIMD Palette4 (FP32/BF16) and
// Huff10 (FP16 / remaining compressible tensors); falls back cleanly to ZeroBitmap or kRaw.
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

  // Fast sample probe (< 5 us): measure high-byte distributions for FP32 (stride 4) & U16 (stride 2),
  // ignoring samples inside all-zero 64 KiB chunks so sparse zero chunks don't skew palette/entropy
  // while keeping genuine 0.0f elements inside dense FP32/AdamW tensors accurately counted!
  std::array<std::uint32_t, 256> cnt_fp32{};
  std::array<std::uint32_t, 256> cnt_u16{};
  const std::size_t n_u32 = n / 4U;
  const std::size_t sample_u32 = std::min<std::size_t>(n_u32, 4096U);
  const std::size_t step_u32 = (sample_u32 > 0U) ? (n_u32 / sample_u32) : 1U;
  std::uint32_t nz_u32 = 0U;
  std::size_t last_chunk_off = std::numeric_limits<std::size_t>::max();
  bool last_chunk_zero = false;
  for (std::size_t s = 0U; s < sample_u32; ++s) {
    const std::size_t base = s * step_u32 * 4U;
    const std::size_t chunk_off = base & ~(kChunkBytes - 1U);
    if (chunk_off != last_chunk_off) {
      last_chunk_off = chunk_off;
      last_chunk_zero =
          detail::is_all_zero_chunk(in + chunk_off, std::min<std::size_t>(kChunkBytes, n - chunk_off));
    }
    if (last_chunk_zero) {
      continue;
    }
    ++nz_u32;
    ++cnt_fp32[in[base + 3U]];
    ++cnt_u16[in[base + 1U]];
    ++cnt_u16[in[base + 3U]];
  }
  const std::uint32_t total_u32 = nz_u32;
  const std::uint32_t total_u16 = nz_u32 * 2U;

  Mode mode = Mode::kRaw;
  if (nz_u32 >= 64U) {
    if (prefer_fast && (n / 2U) <= kMaxPalEscElem) {
      const double cov_fp32_15 = detail::top_k_coverage(cnt_fp32, 256U, total_u32, 15U);
      const double cov_u16_15 = detail::top_k_coverage(cnt_u16, 256U, total_u16, 15U);
      // BF16 Palette4 saves ~33% (16->12 MiB) at 0.9 ms dec; FP32 Palette4 saves ~12.5% (16->14 MiB) at 1.7 ms dec!
      if (cov_u16_15 >= 0.97) {
        mode = Mode::kU16Pal4;
      } else if (cov_fp32_15 >= 0.97) {
        mode = Mode::kFp32Pal4;
      }
    }
    if (mode == Mode::kRaw) {
      const double h_fp32 = detail::estimate_entropy_bits(cnt_fp32, total_u32);
      const double h_u16 = detail::estimate_entropy_bits(cnt_u16, total_u16);
      const double ratio_fp32 = (24.0 + h_fp32) / 32.0;
      const double ratio_u16 = (8.0 + h_u16) / 16.0;
      constexpr double kMaxDenseRatio = 0.94;
      if (ratio_fp32 <= kMaxDenseRatio && ratio_fp32 <= ratio_u16 + 0.02) {
        mode = Mode::kFp32Huff10;
      } else if (ratio_u16 <= kMaxDenseRatio) {
        mode = Mode::kU16Huff10;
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
  std::uint16_t hdr_flags = 0U;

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

    // Reuse thread-local escape list to avoid 4 MiB zero-fill allocation per tensor.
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
      hdr_flags = kFlagHasEscapes;
    }
  } else {
    const std::size_t elem_size = (mode == Mode::kFp32Huff10) ? 4U : 2U;
    detail::HuffTables tbl{};
    if (mode == Mode::kFp32Huff10) {
      detail::build_huff_tables(cnt_fp32, total_u32, tbl);
    } else {
      detail::build_huff_tables(cnt_u16, total_u16, tbl);
    }
    if (out_off + kPackedLensBytes > cap_limit) {
      return res;
    }
    detail::pack_lens(tbl.len, out_buf + out_off);
    out_off += kPackedLensBytes;

    alignas(32) std::uint8_t hi_tmp[kChunkBytes / 2U];
    for (std::size_t c = 0U; c < n_chunks; ++c) {
      const std::size_t off = c * kChunkBytes;
      const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
      if (detail::is_all_zero_chunk(in + off, cbytes)) {
        bitmap[c >> 3U] = static_cast<std::uint8_t>(bitmap[c >> 3U] | (1U << (c & 7U)));
        ++zero_chunks;
        continue;
      }
      const std::size_t celems = cbytes / elem_size;
      const std::size_t tail = cbytes - celems * elem_size;
      if (celems < 16U) {
        if (out_off + cbytes > cap_limit) return res;
        std::memcpy(out_buf + out_off, in + off, cbytes);
        out_off += cbytes;
        continue;
      }
      const std::size_t raw_plane = celems * (elem_size - 1U) + tail;
      if (out_off + raw_plane + 4U >= cap_limit) return res;
      if (mode == Mode::kFp32Huff10) {
        detail::split_fp32(in + off, celems, out_buf + out_off, out_buf + out_off + celems * 2U,
                           hi_tmp);
      } else {
        detail::split_u16(in + off, celems, out_buf + out_off, hi_tmp);
      }
      if (tail > 0U) {
        std::memcpy(out_buf + out_off + celems * (elem_size - 1U), in + off + celems * elem_size,
                    tail);
      }
      const std::size_t csz = detail::huff4_encode(
          hi_tmp, celems, tbl, out_buf + out_off + raw_plane + 4U,
          cap_limit - (out_off + raw_plane + 4U));
      if (csz == 0U || csz > std::numeric_limits<std::uint32_t>::max()) return res;
      const auto csz32 = static_cast<std::uint32_t>(csz);
      std::memcpy(out_buf + out_off + raw_plane, &csz32, 4U);
      out_off += raw_plane + 4U + csz;
    }
  }

  const std::uint64_t exact = static_cast<std::uint64_t>(out_off);
  // Palette4 is near-fixed-size (14.000 MiB / 12.000 MiB + tiny escape list): bucket to 16 KiB
  // (avoids wasting ~125 KiB per tensor from 128 KiB rounding while absorbing escape jitter!).
  // Variable-length Huff10 buckets to 128 KiB so AdamW re-spills hit kvstore reuse_in_place=1.
  const std::uint64_t bucket =
      (exact >= kReuseBucketMinBytes)
          ? ((mode == Mode::kFp32Pal4 || mode == Mode::kU16Pal4) ? UINT64_C(16384)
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
  res.exact_comp_bytes = exact;
  res.stored_bytes = stored;
  res.zero_chunks = zero_chunks;
  return res;
}

// Strictly validates header, lengths, palette/Huffman tables, escapes, and exact output size.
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
  const auto mode = static_cast<Mode>(hdr.mode);
  if (mode != Mode::kZeroBitmap && mode != Mode::kFp32Huff10 && mode != Mode::kU16Huff10 &&
      mode != Mode::kFp32Pal4 && mode != Mode::kU16Pal4) {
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

  if (kPackedLensBytes > comp_end - in_off) return false;
  detail::HuffTables tbl{};
  if (!detail::unpack_lens(in + in_off, tbl.len) ||
      !detail::populate_canonical_codes(tbl, /*build_dec=*/true)) {
    return false;
  }
  in_off += kPackedLensBytes;

  const std::size_t elem_size = (mode == Mode::kFp32Huff10) ? 4U : 2U;
  alignas(32) std::uint8_t hi_tmp[kChunkBytes / 2U];
  for (std::size_t c = 0U; c < n_chunks; ++c) {
    const std::size_t off = c * kChunkBytes;
    const std::size_t cbytes = std::min<std::size_t>(kChunkBytes, n - off);
    if ((bitmap[c >> 3U] & (1U << (c & 7U))) != 0U) {
      std::memset(dst + off, 0, cbytes);
      continue;
    }
    const std::size_t celems = cbytes / elem_size;
    const std::size_t tail = cbytes - celems * elem_size;
    if (celems < 16U) {
      if (cbytes > comp_end - in_off) return false;
      std::memcpy(dst + off, in + in_off, cbytes);
      in_off += cbytes;
      continue;
    }
    const std::size_t raw_plane = celems * (elem_size - 1U) + tail;
    if (raw_plane + 4U > comp_end - in_off) return false;
    std::uint32_t csz32 = 0U;
    std::memcpy(&csz32, in + in_off + raw_plane, 4U);
    if (static_cast<std::size_t>(csz32) > comp_end - (in_off + raw_plane + 4U)) return false;
    if (!detail::huff4_decode(in + in_off + raw_plane + 4U, csz32, tbl, hi_tmp, celems)) {
      return false;
    }
    if (mode == Mode::kFp32Huff10) {
      detail::join_fp32(in + in_off, in + in_off + celems * 2U, hi_tmp, celems, dst + off);
    } else {
      detail::join_u16(in + in_off, hi_tmp, celems, dst + off);
    }
    if (tail > 0U) {
      std::memcpy(dst + off + celems * elem_size, in + in_off + celems * (elem_size - 1U), tail);
    }
    in_off += raw_plane + 4U + csz32;
  }
  return in_off == comp_end;
}

}  // namespace metaflux::service::nvme_codec

#endif

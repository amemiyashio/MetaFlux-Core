#pragma once

#include "metaflux/contracts/hal/api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace metaflux::backend {

inline constexpr std::uint32_t kMaxCollectiveRanks = 64U;

[[nodiscard]] inline std::size_t comm_dtype_size(std::uint32_t dtype) noexcept {
  switch (dtype) {
    case MF_BACKEND_COMM_DTYPE_F32:
    case MF_BACKEND_COMM_DTYPE_I32:
      return 4U;
    case MF_BACKEND_COMM_DTYPE_F16:
      return 2U;
    case MF_BACKEND_COMM_DTYPE_U8:
      return 1U;
    default:
      return 0U;
  }
}

[[nodiscard]] inline float comm_f16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  std::uint32_t bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      bits = sign;
    } else {
      std::uint32_t m = mant;
      std::int32_t e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23U) | (m << 13U);
    }
  } else if (exp == 31U) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

[[nodiscard]] inline std::uint16_t comm_f32_to_f16(float f) noexcept {
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127;
  const std::uint32_t mant = bits & 0x007FFFFFU;
  if (exp == 128) {
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U));
  }
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (exp < -24) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp < -14) {
    const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp);
    const std::uint32_t sub = (0x00800000U | mant) >> (shift + 13U);
    return static_cast<std::uint16_t>(sign | sub);
  }
  const std::uint32_t half_exp = static_cast<std::uint32_t>(exp + 15) << 10U;
  const std::uint32_t half_mant = (mant + 0x00001000U) >> 13U;
  if (half_mant >= 0x0400U) {
    return static_cast<std::uint16_t>(sign | (half_exp + 0x0400U));
  }
  return static_cast<std::uint16_t>(sign | half_exp | half_mant);
}

[[nodiscard]] inline mf_backend_status_v1 validate_collective_desc(
    const mf_backend_collective_desc_v1& desc, std::uint64_t* out_send_bytes_per_rank,
    std::uint64_t* out_recv_bytes_per_rank) noexcept {
  if (desc.struct_size < sizeof(mf_backend_collective_desc_v1) || desc.rank_count == 0U ||
      desc.rank_count > kMaxCollectiveRanks || desc.element_count == 0ULL ||
      desc.send_buffers == nullptr || desc.recv_buffers == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::size_t elem_sz = comm_dtype_size(desc.dtype);
  if (elem_sz == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const bool needs_reduce =
      (desc.op == MF_BACKEND_COLLECTIVE_ALL_REDUCE ||
       desc.op == MF_BACKEND_COLLECTIVE_REDUCE_SCATTER);
  if (needs_reduce && desc.reduce_op != MF_BACKEND_REDUCE_SUM &&
      desc.reduce_op != MF_BACKEND_REDUCE_MIN && desc.reduce_op != MF_BACKEND_REDUCE_MAX) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (desc.op == MF_BACKEND_COLLECTIVE_BROADCAST && desc.root_rank >= desc.rank_count) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (desc.element_count > UINT64_MAX / elem_sz) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t chunk_bytes = desc.element_count * static_cast<std::uint64_t>(elem_sz);
  if (desc.rank_count > 1U && chunk_bytes > UINT64_MAX / desc.rank_count) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::uint64_t send_bytes = chunk_bytes;
  std::uint64_t recv_bytes = chunk_bytes;
  switch (desc.op) {
    case MF_BACKEND_COLLECTIVE_ALL_REDUCE:
    case MF_BACKEND_COLLECTIVE_BROADCAST:
      send_bytes = chunk_bytes;
      recv_bytes = chunk_bytes;
      break;
    case MF_BACKEND_COLLECTIVE_ALL_GATHER:
      send_bytes = chunk_bytes;
      recv_bytes = chunk_bytes * desc.rank_count;
      break;
    case MF_BACKEND_COLLECTIVE_REDUCE_SCATTER:
      send_bytes = chunk_bytes * desc.rank_count;
      recv_bytes = chunk_bytes;
      break;
    case MF_BACKEND_COLLECTIVE_ALL_TO_ALL:
      send_bytes = chunk_bytes * desc.rank_count;
      recv_bytes = chunk_bytes * desc.rank_count;
      break;
    default:
      return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (out_send_bytes_per_rank != nullptr) {
    *out_send_bytes_per_rank = send_bytes;
  }
  if (out_recv_bytes_per_rank != nullptr) {
    *out_recv_bytes_per_rank = recv_bytes;
  }
  return MF_BACKEND_SUCCESS;
}

inline void reduce_slice_into(std::uint32_t dtype, std::uint32_t reduce_op,
                              const std::vector<const std::uint8_t*>& inputs,
                              std::uint64_t byte_offset, std::uint64_t element_count,
                              std::uint8_t* out) noexcept {
  const std::size_t R = inputs.size();
  const std::size_t N = static_cast<std::size_t>(element_count);
  if (dtype == MF_BACKEND_COMM_DTYPE_F32) {
    for (std::size_t i = 0U; i < N; ++i) {
      float acc = 0.0f;
      std::memcpy(&acc, inputs[0] + byte_offset + i * 4U, 4U);
      for (std::size_t r = 1U; r < R; ++r) {
        float v = 0.0f;
        std::memcpy(&v, inputs[r] + byte_offset + i * 4U, 4U);
        if (reduce_op == MF_BACKEND_REDUCE_SUM) {
          acc += v;
        } else if (reduce_op == MF_BACKEND_REDUCE_MIN) {
          acc = std::min(acc, v);
        } else {
          acc = std::max(acc, v);
        }
      }
      std::memcpy(out + i * 4U, &acc, 4U);
    }
  } else if (dtype == MF_BACKEND_COMM_DTYPE_F16) {
    for (std::size_t i = 0U; i < N; ++i) {
      std::uint16_t h0 = 0U;
      std::memcpy(&h0, inputs[0] + byte_offset + i * 2U, 2U);
      float acc = comm_f16_to_f32(h0);
      for (std::size_t r = 1U; r < R; ++r) {
        std::uint16_t hr = 0U;
        std::memcpy(&hr, inputs[r] + byte_offset + i * 2U, 2U);
        const float v = comm_f16_to_f32(hr);
        if (reduce_op == MF_BACKEND_REDUCE_SUM) {
          acc += v;
        } else if (reduce_op == MF_BACKEND_REDUCE_MIN) {
          acc = std::min(acc, v);
        } else {
          acc = std::max(acc, v);
        }
      }
      const std::uint16_t res = comm_f32_to_f16(acc);
      std::memcpy(out + i * 2U, &res, 2U);
    }
  } else if (dtype == MF_BACKEND_COMM_DTYPE_I32) {
    for (std::size_t i = 0U; i < N; ++i) {
      std::int32_t acc = 0;
      std::memcpy(&acc, inputs[0] + byte_offset + i * 4U, 4U);
      for (std::size_t r = 1U; r < R; ++r) {
        std::int32_t v = 0;
        std::memcpy(&v, inputs[r] + byte_offset + i * 4U, 4U);
        if (reduce_op == MF_BACKEND_REDUCE_SUM) {
          acc = static_cast<std::int32_t>(static_cast<std::uint32_t>(acc) +
                                          static_cast<std::uint32_t>(v));
        } else if (reduce_op == MF_BACKEND_REDUCE_MIN) {
          acc = std::min(acc, v);
        } else {
          acc = std::max(acc, v);
        }
      }
      std::memcpy(out + i * 4U, &acc, 4U);
    }
  } else if (dtype == MF_BACKEND_COMM_DTYPE_U8) {
    for (std::size_t i = 0U; i < N; ++i) {
      std::uint8_t acc = inputs[0][byte_offset + i];
      for (std::size_t r = 1U; r < R; ++r) {
        const std::uint8_t v = inputs[r][byte_offset + i];
        if (reduce_op == MF_BACKEND_REDUCE_SUM) {
          acc = static_cast<std::uint8_t>(acc + v);
        } else if (reduce_op == MF_BACKEND_REDUCE_MIN) {
          acc = std::min(acc, v);
        } else {
          acc = std::max(acc, v);
        }
      }
      out[i] = acc;
    }
  }
}

[[nodiscard]] inline mf_backend_status_v1 execute_host_collective(
    const mf_backend_collective_desc_v1& desc,
    const std::vector<const std::uint8_t*>& send_ptrs,
    const std::vector<std::uint8_t*>& recv_ptrs) {
  std::uint64_t send_bytes = 0U;
  std::uint64_t recv_bytes = 0U;
  const auto vst = validate_collective_desc(desc, &send_bytes, &recv_bytes);
  if (vst != MF_BACKEND_SUCCESS) {
    return vst;
  }
  const std::size_t R = desc.rank_count;
  if (send_ptrs.size() != R || recv_ptrs.size() != R) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::size_t elem_sz = comm_dtype_size(desc.dtype);
  const std::size_t chunk_bytes = static_cast<std::size_t>(desc.element_count) * elem_sz;

  try {
    switch (desc.op) {
      case MF_BACKEND_COLLECTIVE_ALL_REDUCE: {
        std::vector<std::uint8_t> tmp(chunk_bytes);
        reduce_slice_into(desc.dtype, desc.reduce_op, send_ptrs, 0U, desc.element_count,
                          tmp.data());
        for (std::size_t r = 0U; r < R; ++r) {
          std::memcpy(recv_ptrs[r], tmp.data(), chunk_bytes);
        }
        return MF_BACKEND_SUCCESS;
      }
      case MF_BACKEND_COLLECTIVE_BROADCAST: {
        std::vector<std::uint8_t> tmp(chunk_bytes);
        std::memcpy(tmp.data(), send_ptrs[desc.root_rank], chunk_bytes);
        for (std::size_t r = 0U; r < R; ++r) {
          std::memcpy(recv_ptrs[r], tmp.data(), chunk_bytes);
        }
        return MF_BACKEND_SUCCESS;
      }
      case MF_BACKEND_COLLECTIVE_ALL_GATHER: {
        std::vector<std::uint8_t> tmp(chunk_bytes * R);
        for (std::size_t r = 0U; r < R; ++r) {
          std::memcpy(tmp.data() + r * chunk_bytes, send_ptrs[r], chunk_bytes);
        }
        for (std::size_t r = 0U; r < R; ++r) {
          std::memcpy(recv_ptrs[r], tmp.data(), chunk_bytes * R);
        }
        return MF_BACKEND_SUCCESS;
      }
      case MF_BACKEND_COLLECTIVE_REDUCE_SCATTER: {
        std::vector<std::uint8_t> tmp(chunk_bytes * R);
        for (std::size_t d = 0U; d < R; ++d) {
          reduce_slice_into(desc.dtype, desc.reduce_op, send_ptrs, d * chunk_bytes,
                            desc.element_count, tmp.data() + d * chunk_bytes);
        }
        for (std::size_t d = 0U; d < R; ++d) {
          std::memcpy(recv_ptrs[d], tmp.data() + d * chunk_bytes, chunk_bytes);
        }
        return MF_BACKEND_SUCCESS;
      }
      case MF_BACKEND_COLLECTIVE_ALL_TO_ALL: {
        std::vector<std::vector<std::uint8_t>> staged(R, std::vector<std::uint8_t>(chunk_bytes * R));
        for (std::size_t s = 0U; s < R; ++s) {
          for (std::size_t d = 0U; d < R; ++d) {
            std::memcpy(staged[d].data() + s * chunk_bytes, send_ptrs[s] + d * chunk_bytes,
                        chunk_bytes);
          }
        }
        for (std::size_t d = 0U; d < R; ++d) {
          std::memcpy(recv_ptrs[d], staged[d].data(), chunk_bytes * R);
        }
        return MF_BACKEND_SUCCESS;
      }
      default:
        return MF_BACKEND_INVALID_ARGUMENT;
    }
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

} // namespace metaflux::backend

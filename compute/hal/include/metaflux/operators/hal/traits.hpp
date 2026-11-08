#ifndef METAFLUX_OPERATORS_HAL_TRAITS_HPP
#define METAFLUX_OPERATORS_HAL_TRAITS_HPP

#include <cstddef>
#include <cstdint>
#include <concepts>

namespace metaflux::operators::hal {

/// Concept for hardware Matrix Multiply and Accumulate micro-primitives (e.g. WMMA, AMX, Cooperative Matrix)
template <typename T>
concept HardwareMmaTraits = requires {
  { T::tile_m } -> std::convertible_to<uint32_t>;
  { T::tile_n } -> std::convertible_to<uint32_t>;
  { T::tile_k } -> std::convertible_to<uint32_t>;
  { T::waves_per_group } -> std::convertible_to<uint32_t>;
};

/// Concept for vectorized global-to-scratchpad copy micro-primitives (e.g. 128-bit dwordx4, AVX-512 load)
template <typename T>
concept HardwareCopyTraits = requires {
  { T::vector_bytes } -> std::convertible_to<uint32_t>;
  { T::supports_async_prefetch } -> std::convertible_to<bool>;
};

/// Concept for cross-lane thread reduction and shuffle micro-primitives (e.g. DPP, Wave Shuffle)
template <typename T>
concept HardwareShuffleTraits = requires {
  { T::warp_size } -> std::convertible_to<uint32_t>;
  { T::has_cross_lane_dpp } -> std::convertible_to<bool>;
};

} // namespace metaflux::operators::hal

#endif // METAFLUX_OPERATORS_HAL_TRAITS_HPP

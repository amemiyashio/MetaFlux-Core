#ifndef METAFLUX_STORAGE_TIERING_CODEC_ISA_DISPATCH_HPP
#define METAFLUX_STORAGE_TIERING_CODEC_ISA_DISPATCH_HPP

#include "metaflux/hal/cpu/isa.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include "metaflux/storage/tiering/codec/x86_64/ops.hpp"
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include "metaflux/storage/tiering/codec/arm64/ops.hpp"
#elif defined(__riscv) && (__riscv_xlen == 64) && (defined(__GNUC__) || defined(__clang__))
#include "metaflux/storage/tiering/codec/riscv64/ops.hpp"
#else
#include "metaflux/storage/tiering/codec/scalar/ops.hpp"
#endif

#ifndef METAFLUX_NVME_CODEC_X86_SIMD
#define METAFLUX_NVME_CODEC_X86_SIMD 0
#endif

#ifndef METAFLUX_NVME_CODEC_ARM_NEON
#define METAFLUX_NVME_CODEC_ARM_NEON 0
#endif

#ifndef METAFLUX_NVME_CODEC_RISCV_RVV
#define METAFLUX_NVME_CODEC_RISCV_RVV 0
#endif

#ifndef METAFLUX_STORAGE_CODEC_ISA_NAME
#define METAFLUX_STORAGE_CODEC_ISA_NAME "scalar"
#endif

#endif  // METAFLUX_STORAGE_TIERING_CODEC_ISA_DISPATCH_HPP

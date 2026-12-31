#ifndef METAFLUX_HAL_CPU_ISA_H
#define METAFLUX_HAL_CPU_ISA_H

/*
 * MetaFlux L03 HAL — Multi-ISA CPU Identification Primitives (pure C17).
 *
 * Isolates host CPU architecture selection (x86_64, ARM64, RISC-V 64, generic
 * scalar) inside L03 hal/cpu/ so L04 storage/tiering, L05 compiler/targets/cpu,
 * and L06 compute/kernels/cpu share one canonical ISA contract.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_cpu_isa_t {
  MF_CPU_ISA_GENERIC = 0U,
  MF_CPU_ISA_X86_64 = 1U,
  MF_CPU_ISA_ARM64 = 2U,
  MF_CPU_ISA_RISCV64 = 3U
} mf_cpu_isa_t;

#if defined(__x86_64__) || defined(_M_X64)
#define MF_HOST_CPU_ISA MF_CPU_ISA_X86_64
#define MF_HOST_CPU_ISA_NAME "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define MF_HOST_CPU_ISA MF_CPU_ISA_ARM64
#define MF_HOST_CPU_ISA_NAME "arm64"
#elif defined(__riscv) && (__riscv_xlen == 64)
#define MF_HOST_CPU_ISA MF_CPU_ISA_RISCV64
#define MF_HOST_CPU_ISA_NAME "riscv64"
#else
#define MF_HOST_CPU_ISA MF_CPU_ISA_GENERIC
#define MF_HOST_CPU_ISA_NAME "generic"
#endif

static inline mf_cpu_isa_t mf_hal_cpu_host_isa(void) {
  return MF_HOST_CPU_ISA;
}

static inline const char* mf_hal_cpu_host_isa_name(void) {
  return MF_HOST_CPU_ISA_NAME;
}

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_HAL_CPU_ISA_H */

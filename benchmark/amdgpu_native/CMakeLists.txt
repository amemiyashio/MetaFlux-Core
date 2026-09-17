if(NOT METAFLUX_BUILD_BENCHMARKS)
  return()
endif()

find_program(
  METAFLUX_AMDGPU_CLANG
  NAMES clang
  HINTS /nix/store/*-metaflux-toolchain-llvm-*/bin
)

if(NOT METAFLUX_AMDGPU_CLANG)
  message(STATUS "Clang compiler not found; skipping AMDGPU native GEMM benchmark")
  return()
endif()

set(GEMM_WMMA_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma.cl")
set(GEMM_WMMA_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma.hsaco")

add_custom_command(
  OUTPUT "${GEMM_WMMA_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    "${GEMM_WMMA_CL}"
    -o "${GEMM_WMMA_HSACO}"
  DEPENDS "${GEMM_WMMA_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 WMMA GEMM kernel into HSACO"
  VERBATIM
)

add_custom_target(
  metaflux_amdgpu_native_gemm_hsaco
  DEPENDS "${GEMM_WMMA_HSACO}"
)

add_executable(
  metaflux_amdgpu_native_gemm_benchmark
  gemm_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_native_gemm_benchmark
  metaflux_amdgpu_native_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_native_gemm_benchmark
  PRIVATE MetaFlux::AmdgpuNativeBackend
)

metaflux_configure_target(metaflux_amdgpu_native_gemm_benchmark CXX)

add_test(
  NAME metaflux.benchmark.amdgpu_native.gemm
  COMMAND metaflux_amdgpu_native_gemm_benchmark "${GEMM_WMMA_HSACO}"
)

set_tests_properties(
  metaflux.benchmark.amdgpu_native.gemm
  PROPERTIES
    LABELS "benchmark;amdgpu_native;wmma"
    TIMEOUT 180
    SKIP_RETURN_CODE 77
)

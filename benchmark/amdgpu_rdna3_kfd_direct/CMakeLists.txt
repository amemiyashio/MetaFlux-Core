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
set(GEMM_WMMA_HI_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_hi.hsaco")
set(GEMM_WMMA_PACKED_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_packed.cl")
set(GEMM_WMMA_SMALL_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_small.hsaco")
set(GEMM_WMMA_128_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_128.cl")
set(GEMM_WMMA_BIGTILE_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_bigtile.cl")
set(GEMM_WMMA_BIGTILE_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_bigtile.hsaco")
set(GEMM_WMMA_BK64_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_bk64.cl")
set(GEMM_WMMA_BK64_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_bk64.hsaco")
set(GEMM_WMMA_PINGPONG_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_pingpong.cl")
set(GEMM_WMMA_PINGPONG_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_pingpong.hsaco")
set(GEMM_WMMA_INT8_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_int8.cl")
set(GEMM_WMMA_INT8_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_int8.hsaco")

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

add_custom_command(
  OUTPUT "${GEMM_WMMA_HI_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -DBM=256 -DBN=256 -DBK=32
    "${GEMM_WMMA_PACKED_CL}"
    -o "${GEMM_WMMA_HI_HSACO}"
  DEPENDS "${GEMM_WMMA_PACKED_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 high-intensity WMMA GEMM (256x256x32) into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_SMALL_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    "${GEMM_WMMA_128_CL}"
    -o "${GEMM_WMMA_SMALL_HSACO}"
  DEPENDS "${GEMM_WMMA_128_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 small-shape WMMA GEMM (128x128) into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_BIGTILE_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -DBK=32 -DTILE_X_OVERRIDE=32
    "${GEMM_WMMA_BIGTILE_CL}"
    -o "${GEMM_WMMA_BIGTILE_HSACO}"
  DEPENDS "${GEMM_WMMA_BIGTILE_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 big-tile WMMA GEMM (256x256x32, TILE_X=32) into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_BK64_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -DBM=256 -DBN=256 -DBK=64
    "${GEMM_WMMA_BK64_CL}"
    -o "${GEMM_WMMA_BK64_HSACO}"
  DEPENDS "${GEMM_WMMA_BK64_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 deep-K WMMA GEMM (256x256x64) into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_PINGPONG_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-mad-enable
    -cl-fast-relaxed-math
    -DBM=256 -DBN=256 -DBK=32
    "${GEMM_WMMA_PINGPONG_CL}"
    -o "${GEMM_WMMA_PINGPONG_HSACO}"
  DEPENDS "${GEMM_WMMA_PINGPONG_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 ping-pong double-buffered WMMA GEMM (256x256x32) into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_INT8_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-mad-enable
    -cl-fast-relaxed-math
    -DBM=256 -DBN=256 -DBK=32
    "${GEMM_WMMA_INT8_CL}"
    -o "${GEMM_WMMA_INT8_HSACO}"
  DEPENDS "${GEMM_WMMA_INT8_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 INT8 WMMA GEMM (256x256x32) into HSACO"
  VERBATIM
)

add_custom_target(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
  DEPENDS "${GEMM_WMMA_HSACO}" "${GEMM_WMMA_HI_HSACO}" "${GEMM_WMMA_SMALL_HSACO}"
          "${GEMM_WMMA_BIGTILE_HSACO}" "${GEMM_WMMA_BK64_HSACO}" "${GEMM_WMMA_PINGPONG_HSACO}"
          "${GEMM_WMMA_INT8_HSACO}"
)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark
  gemm_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_multipass_benchmark
  gemm_multipass_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_multipass_benchmark
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_multipass_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_breakthrough_benchmark
  breakthrough_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_breakthrough_benchmark
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_breakthrough_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_test_int8_probe
  test_int8_probe.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_test_int8_probe
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_test_int8_probe CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_test_int4_probe
  test_int4_probe.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_test_int4_probe
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_test_int4_probe CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_int8_benchmark
  int8_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_int8_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_int8_benchmark
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_int8_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_int4_benchmark
  int4_native_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_int4_benchmark
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_int4_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_bf16_benchmark
  bf16_native_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_bf16_benchmark
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_bf16_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_pure_sol
  pure_sol_runner.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_pure_sol
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_pure_sol CXX)



add_test(
  NAME metaflux.benchmark.amdgpu_rdna3_kfd_direct.gemm
  COMMAND metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark "${GEMM_WMMA_HSACO}"
)

set_tests_properties(
  metaflux.benchmark.amdgpu_rdna3_kfd_direct.gemm
  PROPERTIES
    LABELS "benchmark;amdgpu_rdna3_kfd_direct;wmma"
    TIMEOUT 180
    SKIP_RETURN_CODE 77
)

if(NOT METAFLUX_BUILD_BENCHMARKS)
  return()
endif()

if(METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION AND
   TARGET MetaFlux::RuntimeAssembly AND TARGET MetaFlux::CompilerPtx AND
   TARGET MetaFlux::ComputeAmdRdna3Worker AND TARGET MetaFlux::ExecutionAmdKfd)
  add_executable(metaflux_amd_upper_pair amd_upper_pair.cpp)
  target_include_directories(metaflux_amd_upper_pair PRIVATE
    "${PROJECT_SOURCE_DIR}/compute/targets/amd/rdna3/include")
  target_link_libraries(metaflux_amd_upper_pair PRIVATE
    MetaFlux::RuntimeAssembly MetaFlux::CompilerCore MetaFlux::CompilerPtx
    MetaFlux::ComputeAmdRdna3Worker MetaFlux::ExecutionAmdKfd)
  if(TARGET metaflux_adapter_cuda_driver AND EXISTS "${METAFLUX_NVIDIA_HEADER_DIR}/cuda.h")
    target_compile_definitions(metaflux_amd_upper_pair PRIVATE METAFLUX_AMD_UPPER_MANAGED=1)
    target_include_directories(metaflux_amd_upper_pair SYSTEM PRIVATE "${METAFLUX_NVIDIA_HEADER_DIR}")
    target_link_libraries(metaflux_amd_upper_pair PRIVATE metaflux_adapter_cuda_driver)
  endif()
  if(TARGET MetaFlux::ComputeVulkanUni)
    target_compile_definitions(metaflux_amd_upper_pair PRIVATE METAFLUX_AMD_UPPER_VULKAN_UNI=1)
    target_link_libraries(metaflux_amd_upper_pair PRIVATE MetaFlux::ComputeVulkanUni)
  endif()
  metaflux_configure_target(metaflux_amd_upper_pair CXX)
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
set(GEMM_WMMA_FP16_NT_PERSIST_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_fp16_nt_persist.cl")
set(GEMM_WMMA_FP16_NT_PERSIST_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_fp16_nt_persist.hsaco")
set(GEMM_WMMA_FP16_NT_SWIZZLE_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_fp16_nt_swizzle.cl")
set(GEMM_WMMA_FP16_NT_SWIZZLE_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_fp16_nt_swizzle.hsaco")
set(GEMM_WMMA_W8A16_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w8a16.cl")
set(GEMM_WMMA_W8A16_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w8a16.hsaco")
set(GEMM_WMMA_W4A16_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w4a16.cl")
set(GEMM_WMMA_W4A16_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w4a16.hsaco")
set(GEMM_WMMA_W8A8_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w8a8.cl")
set(GEMM_WMMA_W8A8_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w8a8.hsaco")
set(GEMM_WMMA_W4A8_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w4a8.cl")
set(GEMM_WMMA_W4A8_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w4a8.hsaco")
set(GEMM_WMMA_W4A4_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w4a4.cl")
set(GEMM_WMMA_W4A4_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w4a4.hsaco")
set(GEMM_WMMA_W2A8_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w2a8.cl")
set(GEMM_WMMA_W2A8_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w2a8.hsaco")
set(GEMM_WMMA_W2A4_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w2a4.cl")
set(GEMM_WMMA_W2A4_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w2a4.hsaco")
set(GEMM_WMMA_W4A8_NT_CL "${CMAKE_CURRENT_SOURCE_DIR}/gemm_wmma_w4a8_nt.cl")
set(GEMM_WMMA_W4A8_NT_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gemm_wmma_w4a8_nt.hsaco")
set(MEM_BW_DIRECT_STREAM_CL "${CMAKE_CURRENT_SOURCE_DIR}/mem_bw_direct_stream.cl")
set(MEM_BW_DIRECT_STREAM_HSACO "${CMAKE_CURRENT_BINARY_DIR}/mem_bw_direct_stream.hsaco")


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

add_custom_command(
  OUTPUT "${GEMM_WMMA_FP16_NT_PERSIST_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_FP16_NT_PERSIST_CL}"
    -o "${GEMM_WMMA_FP16_NT_PERSIST_HSACO}"
  DEPENDS "${GEMM_WMMA_FP16_NT_PERSIST_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 FP16 NT Persistent L2-resident WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_FP16_NT_SWIZZLE_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_FP16_NT_SWIZZLE_CL}"
    -o "${GEMM_WMMA_FP16_NT_SWIZZLE_HSACO}"
  DEPENDS "${GEMM_WMMA_FP16_NT_SWIZZLE_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 FP16 NT 32-Bank XOR Swizzled WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W8A16_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W8A16_CL}"
    -o "${GEMM_WMMA_W8A16_HSACO}"
  DEPENDS "${GEMM_WMMA_W8A16_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W8A16 Hybrid WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W4A16_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W4A16_CL}"
    -o "${GEMM_WMMA_W4A16_HSACO}"
  DEPENDS "${GEMM_WMMA_W4A16_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W4A16 Hybrid WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W8A8_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W8A8_CL}"
    -o "${GEMM_WMMA_W8A8_HSACO}"
  DEPENDS "${GEMM_WMMA_W8A8_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W8A8 Dual Quantized WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W4A8_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W4A8_CL}"
    -o "${GEMM_WMMA_W4A8_HSACO}"
  DEPENDS "${GEMM_WMMA_W4A8_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W4A8 Dual Quantized WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W4A4_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W4A4_CL}"
    -o "${GEMM_WMMA_W4A4_HSACO}"
  DEPENDS "${GEMM_WMMA_W4A4_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W4A4 Dual Quantized WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W2A8_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W2A8_CL}"
    -o "${GEMM_WMMA_W2A8_HSACO}"
  DEPENDS "${GEMM_WMMA_W2A8_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W2A8 Ultra Quantized WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W2A4_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W2A4_CL}"
    -o "${GEMM_WMMA_W2A4_HSACO}"
  DEPENDS "${GEMM_WMMA_W2A4_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W2A4 Extreme Quantized WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${GEMM_WMMA_W4A8_NT_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${GEMM_WMMA_W4A8_NT_CL}"
    -o "${GEMM_WMMA_W4A8_NT_HSACO}"
  DEPENDS "${GEMM_WMMA_W4A8_NT_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 W4A8-NT Direct Vector WMMA GEMM into HSACO"
  VERBATIM
)

add_custom_command(
  OUTPUT "${MEM_BW_DIRECT_STREAM_HSACO}"
  COMMAND
    ${CMAKE_COMMAND} -E env "NIX_HARDENING_ENABLE="
    "${METAFLUX_AMDGPU_CLANG}"
    -target amdgcn-amd-amdhsa
    -mcpu=gfx1103
    -nogpulib
    -O3
    -cl-std=CL2.0
    "${MEM_BW_DIRECT_STREAM_CL}"
    -o "${MEM_BW_DIRECT_STREAM_HSACO}"
  DEPENDS "${MEM_BW_DIRECT_STREAM_CL}"
  COMMENT "Compiling native RDNA3 gfx1103 direct memory streaming kernels into HSACO"
  VERBATIM
)

add_custom_target(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
  DEPENDS "${GEMM_WMMA_HSACO}" "${GEMM_WMMA_HI_HSACO}" "${GEMM_WMMA_SMALL_HSACO}"
          "${GEMM_WMMA_BIGTILE_HSACO}" "${GEMM_WMMA_BK64_HSACO}" "${GEMM_WMMA_PINGPONG_HSACO}"
          "${GEMM_WMMA_INT8_HSACO}" "${GEMM_WMMA_FP16_NT_PERSIST_HSACO}"
          "${GEMM_WMMA_FP16_NT_SWIZZLE_HSACO}"
          "${GEMM_WMMA_W8A16_HSACO}" "${GEMM_WMMA_W4A16_HSACO}"
          "${GEMM_WMMA_W8A8_HSACO}" "${GEMM_WMMA_W4A8_HSACO}"
          "${GEMM_WMMA_W4A4_HSACO}" "${GEMM_WMMA_W2A8_HSACO}"
          "${GEMM_WMMA_W2A4_HSACO}" "${GEMM_WMMA_W4A8_NT_HSACO}"
          "${MEM_BW_DIRECT_STREAM_HSACO}"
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
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_gemm_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w8a16_benchmark
  w8a16_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w8a16_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w8a16_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w8a16_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w4a16_benchmark
  w4a16_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w4a16_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w4a16_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w4a16_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w8a8_benchmark
  w8a8_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w8a8_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w8a8_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w8a8_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w4a8_benchmark
  w4a8_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w4a8_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w4a8_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w4a8_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w4a4_benchmark
  w4a4_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w4a4_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w4a4_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w4a4_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w2a8_benchmark
  w2a8_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w2a8_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w2a8_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w2a8_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w2a4_benchmark
  w2a4_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w2a4_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w2a4_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w2a4_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_w4a8_nt_benchmark
  w4a8_nt_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_w4a8_nt_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_w4a8_nt_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_w4a8_nt_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark
  mem_bw_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(operation oracle matrix selection)
  add_test(
    NAME metaflux.memory-bandwidth.${operation}
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/mem_bw_acceptance.py" ${operation}
      --binary "$<TARGET_FILE:metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark>"
      --module "${MEM_BW_DIRECT_STREAM_HSACO}"
  )
  set_tests_properties(metaflux.memory-bandwidth.${operation} PROPERTIES
    LABELS "check:memory-bandwidth;amdgpu_rdna3_kfd_direct"
    TIMEOUT 7000 RUN_SERIAL TRUE)
endforeach()
if(TARGET metaflux_serving_selection)
  set_tests_properties(metaflux.memory-bandwidth.selection PROPERTIES
    ENVIRONMENT "METAFLUX_GGML_BACKEND_PATH=$<TARGET_FILE:metaflux_adapter_ggml>;METAFLUX_SELECTION_BINARY=$<TARGET_FILE:metaflux_serving_selection>")
endif()

add_executable(
  metaflux_kfd_submit_overhead_benchmark
  kfd_submit_overhead_benchmark.cpp
)

target_include_directories(
  metaflux_kfd_submit_overhead_benchmark
  PRIVATE
    "${CMAKE_SOURCE_DIR}/platform/gpu/amd-kfd/tests"
    "${CMAKE_SOURCE_DIR}/platform/gpu/amd-kfd/include"
)

target_link_libraries(
  metaflux_kfd_submit_overhead_benchmark
  PRIVATE
    MetaFlux::ExecutionAmdKfd
)

if(DEFINED ENV{ROCM_PATH})
  target_link_options(metaflux_kfd_submit_overhead_benchmark PRIVATE "-Wl,-rpath,$ENV{ROCM_PATH}/lib")
endif()

metaflux_configure_target(metaflux_kfd_submit_overhead_benchmark CXX)

add_custom_command(
  TARGET metaflux_kfd_submit_overhead_benchmark POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "$<TARGET_FILE:metaflux_kfd_submit_overhead_benchmark>"
    "${CMAKE_CURRENT_SOURCE_DIR}/metaflux_kfd_submit_overhead_benchmark"
  COMMENT "Copying metaflux_kfd_submit_overhead_benchmark to source directory"
)

add_test(
  NAME metaflux.kfd-submit-overhead.benchmark
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/kfd_submit_overhead_acceptance.py"
    --binary "$<TARGET_FILE:metaflux_kfd_submit_overhead_benchmark>"
)
set_tests_properties(metaflux.kfd-submit-overhead.benchmark PROPERTIES
  LABELS "check:kfd-submit-overhead;amdgpu_rdna3_kfd_direct"
  TIMEOUT 7000 RUN_SERIAL TRUE)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_breakthrough_benchmark
  breakthrough_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_breakthrough_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_breakthrough_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_test_int8_probe
  test_int8_probe.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_test_int8_probe
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_test_int8_probe CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_test_int4_probe
  test_int4_probe.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_test_int4_probe
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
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
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_int8_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_int4_benchmark
  int4_native_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_int4_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_int4_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_bf16_benchmark
  bf16_native_benchmark.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_bf16_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_bf16_benchmark CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_pure_sol
  pure_sol_runner.cpp
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_pure_sol
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_pure_sol CXX)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_fp16_nt_benchmark
  fp16_nt_native_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_fp16_nt_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_fp16_nt_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_fp16_nt_benchmark CXX)

add_executable(
  test_cluster_barrier
  test_cluster_barrier.cpp
)

target_link_libraries(
  test_cluster_barrier
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(test_cluster_barrier CXX)

add_executable(
  cluster_benchmark
  cluster_benchmark.cpp
)

target_link_libraries(
  cluster_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(cluster_benchmark CXX)


add_test(
  NAME metaflux.benchmark.amdgpu_rdna3_kfd_direct.gemm_fp16_nt_persist
  COMMAND metaflux_amdgpu_rdna3_kfd_direct_fp16_nt_benchmark "${GEMM_WMMA_FP16_NT_PERSIST_HSACO}"
)

set_tests_properties(
  metaflux.benchmark.amdgpu_rdna3_kfd_direct.gemm_fp16_nt_persist
  PROPERTIES
    LABELS "benchmark;amdgpu_rdna3_kfd_direct;wmma;fp16_nt"
    TIMEOUT 180
    SKIP_RETURN_CODE 77
)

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

add_test(
  NAME metaflux.benchmark.amdgpu_rdna3_kfd_direct.mem_bw_l2
  COMMAND metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark "${MEM_BW_DIRECT_STREAM_HSACO}" l2
)

set_tests_properties(
  metaflux.benchmark.amdgpu_rdna3_kfd_direct.mem_bw_l2
  PROPERTIES
    LABELS "benchmark;amdgpu_rdna3_kfd_direct;mem_bw"
    TIMEOUT 420
    SKIP_RETURN_CODE 77
)

add_test(
  NAME metaflux.benchmark.amdgpu_rdna3_kfd_direct.mem_bw_dram
  COMMAND metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark "${MEM_BW_DIRECT_STREAM_HSACO}" dram
)

set_tests_properties(
  metaflux.benchmark.amdgpu_rdna3_kfd_direct.mem_bw_dram
  PROPERTIES
    LABELS "benchmark;amdgpu_rdna3_kfd_direct;mem_bw"
    TIMEOUT 600
    SKIP_RETURN_CODE 77
)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_placement_benchmark
  gemm_placement_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_placement_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_gemm_placement_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_gemm_placement_benchmark CXX)

# Correctness-gate entry: full-output CPU verification of the placement
# harness at a small shape (fast, GPU-light).
add_test(
  NAME metaflux.benchmark.amdgpu_rdna3_kfd_direct.gemm_placement_verify
  COMMAND metaflux_amdgpu_rdna3_kfd_direct_gemm_placement_benchmark
          "${GEMM_WMMA_PINGPONG_HSACO}" gemm_wmma 15 1
)

set_tests_properties(
  metaflux.benchmark.amdgpu_rdna3_kfd_direct.gemm_placement_verify
  PROPERTIES
    LABELS "benchmark;amdgpu_rdna3_kfd_direct;gemm_placement"
    TIMEOUT 300
    SKIP_RETURN_CODE 77
)

add_executable(
  metaflux_amdgpu_rdna3_kfd_direct_paged_attention_placement_benchmark
  paged_attention_placement_benchmark.cpp
)

add_dependencies(
  metaflux_amdgpu_rdna3_kfd_direct_paged_attention_placement_benchmark
  metaflux_amdgpu_rdna3_kfd_direct_gemm_hsaco
)

target_link_libraries(
  metaflux_amdgpu_rdna3_kfd_direct_paged_attention_placement_benchmark
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)

metaflux_configure_target(metaflux_amdgpu_rdna3_kfd_direct_paged_attention_placement_benchmark CXX)

# Single GPU-light entry: full CPU-reference verification on the host run
# plus the carveout latency comparison.
add_test(
  NAME metaflux.benchmark.amdgpu_rdna3_kfd_direct.paged_attention_placement
  COMMAND metaflux_amdgpu_rdna3_kfd_direct_paged_attention_placement_benchmark 12
)

set_tests_properties(
  metaflux.benchmark.amdgpu_rdna3_kfd_direct.paged_attention_placement
  PROPERTIES
    LABELS "benchmark;amdgpu_rdna3_kfd_direct;paged_attention_placement"
    TIMEOUT 420
    SKIP_RETURN_CODE 77
)

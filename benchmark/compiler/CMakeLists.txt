if(NOT METAFLUX_BUILD_COMPILER OR NOT METAFLUX_BUILD_CUDA_PTX_FRONTEND)
  return()
endif()

add_executable(
  bench_compiler_ptx_parse_throughput
  ptx_parse_throughput.cpp
)
target_include_directories(
  bench_compiler_ptx_parse_throughput
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
)
target_link_libraries(
  bench_compiler_ptx_parse_throughput
  PRIVATE
    MetaFlux::CompilerCore
    MetaFlux::CudaPtxFrontend
)
metaflux_configure_target(bench_compiler_ptx_parse_throughput CXX)

add_test(
  NAME metaflux.benchmark.compiler-ptx-parse-throughput
  COMMAND bench_compiler_ptx_parse_throughput 10 50
)
set_tests_properties(
  metaflux.benchmark.compiler-ptx-parse-throughput
  PROPERTIES LABELS "benchmark;benchmark-fast;compiler" TIMEOUT 60
)

add_executable(
  bench_compiler_kernel_ir_emit_latency
  kernel_ir_emit_latency.cpp
)
target_include_directories(
  bench_compiler_kernel_ir_emit_latency
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
)
target_link_libraries(
  bench_compiler_kernel_ir_emit_latency
  PRIVATE
    MetaFlux::CompilerCore
    MetaFlux::CudaPtxFrontend
)
metaflux_configure_target(bench_compiler_kernel_ir_emit_latency CXX)

add_test(
  NAME metaflux.benchmark.compiler-kernel-ir-emit-latency
  COMMAND bench_compiler_kernel_ir_emit_latency 10 50
)
set_tests_properties(
  metaflux.benchmark.compiler-kernel-ir-emit-latency
  PROPERTIES LABELS "benchmark;benchmark-fast;compiler" TIMEOUT 60
)

if(METAFLUX_BUILD_CPU_BACKEND_COMPILER)
  add_executable(
    bench_compiler_jit_compile_latency
    jit_compile_latency.cpp
  )
  target_include_directories(
    bench_compiler_jit_compile_latency
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
  )
  target_link_libraries(
    bench_compiler_jit_compile_latency
    PRIVATE
      MetaFlux::CompilerCore
      MetaFlux::CudaPtxFrontend
      MetaFlux::CpuBackendCompiler
  )
  metaflux_configure_target(bench_compiler_jit_compile_latency CXX)

  add_test(
    NAME metaflux.benchmark.compiler-jit-compile-latency
    COMMAND bench_compiler_jit_compile_latency 2 10
  )
  set_tests_properties(
    metaflux.benchmark.compiler-jit-compile-latency
    PROPERTIES LABELS "benchmark;benchmark-fast;compiler" TIMEOUT 120
  )
endif()

if(NOT METAFLUX_BUILD_CPU_BACKEND_RUNTIME)
  return()
endif()

add_executable(
  bench_cpu_executor_dispatch_latency
  executor_dispatch_latency.cpp
)
target_include_directories(
  bench_cpu_executor_dispatch_latency
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
)
target_link_libraries(
  bench_cpu_executor_dispatch_latency
  PRIVATE MetaFlux::CpuBackendRuntime
)
metaflux_configure_target(bench_cpu_executor_dispatch_latency CXX)

add_test(
  NAME metaflux.benchmark.cpu-executor-dispatch-latency
  COMMAND bench_cpu_executor_dispatch_latency 1 16 64
)
set_tests_properties(
  metaflux.benchmark.cpu-executor-dispatch-latency
  PROPERTIES LABELS "benchmark;benchmark-fast;backend;cpu" TIMEOUT 60
)

if(METAFLUX_BUILD_COMPILER AND METAFLUX_BUILD_CPU_BACKEND_COMPILER AND METAFLUX_BUILD_CUDA_PTX_FRONTEND)
  add_executable(
    bench_cpu_elementwise_throughput
    elementwise_throughput.cpp
  )
  target_include_directories(
    bench_cpu_elementwise_throughput
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
  )
  target_link_libraries(
    bench_cpu_elementwise_throughput
    PRIVATE
      MetaFlux::CpuBackendRuntime
      MetaFlux::CompilerCore
      MetaFlux::CudaPtxFrontend
      MetaFlux::CpuBackendCompiler
  )
  metaflux_configure_target(bench_cpu_elementwise_throughput CXX)

  add_test(
    NAME metaflux.benchmark.cpu-elementwise-throughput
    COMMAND bench_cpu_elementwise_throughput 65536 2 10
  )
  set_tests_properties(
    metaflux.benchmark.cpu-elementwise-throughput
    PROPERTIES LABELS "benchmark;benchmark-fast;backend;cpu" TIMEOUT 120
  )

  add_executable(
    bench_cpu_layernorm_throughput
    layernorm_throughput.cpp
  )
  target_include_directories(
    bench_cpu_layernorm_throughput
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
  )
  target_link_libraries(
    bench_cpu_layernorm_throughput
    PRIVATE
      MetaFlux::CpuBackendRuntime
      MetaFlux::CompilerCore
      MetaFlux::CudaPtxFrontend
      MetaFlux::CpuBackendCompiler
  )
  metaflux_configure_target(bench_cpu_layernorm_throughput CXX)

  add_test(
    NAME metaflux.benchmark.cpu-layernorm-throughput
    COMMAND bench_cpu_layernorm_throughput 64 256 2 5
  )
  set_tests_properties(
    metaflux.benchmark.cpu-layernorm-throughput
    PROPERTIES LABELS "benchmark;benchmark-fast;backend;cpu" TIMEOUT 120
  )
endif()

if(NOT METAFLUX_BUILD_BENCHMARKS)
  return()
endif()

# Pure CUDA / Driver ABI and PTX Compute Benchmarks

# 1. Pure CUDA PTX FMA Throughput across execution modes (Interpreter, Cold-JIT, Warm-JIT, AOT)
if(TARGET MetaFlux::CpuBackendCompiler AND TARGET MetaFlux::CpuBackendRuntime AND
   TARGET MetaFlux::CompilerCore AND TARGET metafluxd)
  add_executable(
    bench_cuda_fma_throughput
    cuda_fma_throughput.cpp
    ../../services/metafluxd/src/compiler_worker_client.cpp
    ../../services/metafluxd/src/compiler_worker_protocol.cpp
    ../../services/metafluxd/src/execution.cpp
  )
  target_include_directories(
    bench_cuda_fma_throughput
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../common"
      "${CMAKE_SOURCE_DIR}/services/metafluxd/src"
  )
  target_compile_definitions(
    bench_cuda_fma_throughput
    PRIVATE METAFLUX_DAEMON_EXECUTABLE="$<TARGET_FILE:metafluxd>"
  )
  target_link_libraries(
    bench_cuda_fma_throughput
    PRIVATE
      MetaFlux::CompilerCore
      MetaFlux::CudaPtxFrontend
      MetaFlux::CpuBackendCompiler
      MetaFlux::CpuBackendRuntime
  )
  metaflux_configure_target(bench_cuda_fma_throughput CXX)
  add_test(NAME metaflux.benchmark.cuda.fma-throughput COMMAND bench_cuda_fma_throughput)
  set_tests_properties(metaflux.benchmark.cuda.fma-throughput PROPERTIES LABELS "benchmark;cuda" TIMEOUT 300)
endif()

# 2. Pure CUDA Driver API Memory & Kernel Launch Benchmarks (requiring libcuda and headers)
if(TARGET metaflux_cuda_provider AND METAFLUX_NVIDIA_HEADER_DIR)
  add_executable(
    bench_cuda_driver_memory_bandwidth
    cuda_memory_benchmark.c
  )
  target_include_directories(
    bench_cuda_driver_memory_bandwidth
    SYSTEM PRIVATE "${METAFLUX_NVIDIA_HEADER_DIR}"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
  )
  target_link_libraries(
    bench_cuda_driver_memory_bandwidth
    PRIVATE metaflux_cuda_provider
  )
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(
    NAME metaflux.benchmark.cuda.driver-memory
    COMMAND
      "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/run_cuda_benchmark.py"
      --daemon $<TARGET_FILE:metafluxd>
      $<TARGET_FILE:bench_cuda_driver_memory_bandwidth>
  )
  set_tests_properties(metaflux.benchmark.cuda.driver-memory PROPERTIES LABELS "benchmark;cuda" TIMEOUT 120)

  add_executable(
    bench_cuda_kernel_launch_latency
    cuda_launch_benchmark.c
  )
  target_include_directories(
    bench_cuda_kernel_launch_latency
    SYSTEM PRIVATE "${METAFLUX_NVIDIA_HEADER_DIR}"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
  )
  target_link_libraries(
    bench_cuda_kernel_launch_latency
    PRIVATE metaflux_cuda_provider
  )
  metaflux_configure_target(bench_cuda_kernel_launch_latency C)
  add_test(
    NAME metaflux.benchmark.cuda.kernel-launch
    COMMAND
      "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/run_cuda_benchmark.py"
      --daemon $<TARGET_FILE:metafluxd>
      $<TARGET_FILE:bench_cuda_kernel_launch_latency>
  )
  set_tests_properties(metaflux.benchmark.cuda.kernel-launch PROPERTIES LABELS "benchmark;cuda" TIMEOUT 120)
endif()

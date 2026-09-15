if(NOT METAFLUX_BUILD_CLIENT_FASTPATH)
  return()
endif()

add_executable(
  bench_fastpath_ring_submit_latency
  ring_submit_latency.c
  ../../tests/performance/milestone_0_1_0_0_ring_audit.c
)
target_include_directories(
  bench_fastpath_ring_submit_latency
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../common"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/performance"
)
target_link_libraries(bench_fastpath_ring_submit_latency PRIVATE MetaFlux::ClientFastpath)
target_link_options(
  bench_fastpath_ring_submit_latency
  PRIVATE
    "LINKER:--wrap=malloc"
    "LINKER:--wrap=calloc"
    "LINKER:--wrap=realloc"
    "LINKER:--wrap=aligned_alloc"
    "LINKER:--wrap=posix_memalign"
    "LINKER:--wrap=pthread_mutex_lock"
    "LINKER:--wrap=pthread_mutex_trylock"
    "LINKER:--wrap=pthread_rwlock_rdlock"
    "LINKER:--wrap=pthread_rwlock_tryrdlock"
    "LINKER:--wrap=pthread_rwlock_wrlock"
    "LINKER:--wrap=pthread_rwlock_trywrlock"
    "LINKER:--wrap=pthread_spin_lock"
    "LINKER:--wrap=pthread_spin_trylock"
)
metaflux_configure_target(bench_fastpath_ring_submit_latency C)

add_test(
  NAME metaflux.benchmark.fastpath-ring-submit-latency
  COMMAND bench_fastpath_ring_submit_latency 16 64 1
)
set_tests_properties(
  metaflux.benchmark.fastpath-ring-submit-latency
  PROPERTIES LABELS "benchmark;benchmark-fast;fastpath;runtime" TIMEOUT 60
)

add_executable(
  bench_fastpath_argument_encode_throughput
  argument_encode_throughput.c
)
target_include_directories(
  bench_fastpath_argument_encode_throughput
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../common"
)
target_link_libraries(bench_fastpath_argument_encode_throughput PRIVATE MetaFlux::ClientFastpath)
metaflux_configure_target(bench_fastpath_argument_encode_throughput C)

add_test(
  NAME metaflux.benchmark.fastpath-argument-encode-throughput
  COMMAND bench_fastpath_argument_encode_throughput 100 1000
)
set_tests_properties(
  metaflux.benchmark.fastpath-argument-encode-throughput
  PROPERTIES LABELS "benchmark;benchmark-fast;fastpath;runtime" TIMEOUT 60
)

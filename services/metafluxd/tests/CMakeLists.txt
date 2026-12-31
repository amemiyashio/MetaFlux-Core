add_executable(metafluxd_cross_process_test client.c)
target_link_libraries(metafluxd_cross_process_test PRIVATE MetaFlux::ClientFastpath)
metaflux_configure_target(metafluxd_cross_process_test C)

add_test(
  NAME metaflux.integration.daemon-cross-process
  COMMAND metafluxd_cross_process_test $<TARGET_FILE:metafluxd>
)
set_tests_properties(
  metaflux.integration.daemon-cross-process
  PROPERTIES LABELS "integration;runtime;daemon" TIMEOUT 60
)

if(METAFLUX_DAEMON_VULKAN_EXECUTION)
  add_test(
    NAME metaflux.integration.daemon-cross-process-vulkan
    COMMAND metafluxd_cross_process_test $<TARGET_FILE:metafluxd> --verify-vulkan
  )
  set_tests_properties(
    metaflux.integration.daemon-cross-process-vulkan
    PROPERTIES LABELS "integration;runtime;daemon;vulkan" TIMEOUT 60
  )

  add_executable(
    metafluxd_spirv_disk_cache_test
    spirv_disk_cache_test.cpp
    ../src/vulkan_spirv_cache.cpp
  )
  target_include_directories(
    metafluxd_spirv_disk_cache_test
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src"
  )
  target_compile_definitions(
    metafluxd_spirv_disk_cache_test
    PRIVATE
      "METAFLUX_PROJECT_VERSION=\"${PROJECT_VERSION}\""
      METAFLUX_DAEMON_VULKAN_EXECUTION=1
  )
  target_link_options(metafluxd_spirv_disk_cache_test PRIVATE "LINKER:--build-id=sha1")
  target_link_libraries(
    metafluxd_spirv_disk_cache_test
    PRIVATE
      MetaFlux::RuntimeSession
      MetaFlux::RuntimeAssembly
      MetaFlux::RuntimeExecution
      MetaFlux::CompilerCore
      MetaFlux::CompilerVulkan
      MetaFlux::ExecutionVulkanWorker
      ZLIB::ZLIB
  )
  metaflux_configure_target(metafluxd_spirv_disk_cache_test CXX)
  add_test(
    NAME metaflux.unit.daemon-spirv-disk-cache
    COMMAND metafluxd_spirv_disk_cache_test $<TARGET_FILE:metafluxd>
  )
  set_tests_properties(
    metaflux.unit.daemon-spirv-disk-cache
    PROPERTIES LABELS "unit;runtime;daemon;vulkan" TIMEOUT 60
  )
endif()

add_executable(metafluxd_noop_stress_test noop_stress.c)
target_link_libraries(metafluxd_noop_stress_test PRIVATE MetaFlux::ClientFastpath)
metaflux_configure_target(metafluxd_noop_stress_test C)

add_test(
  NAME metaflux.stress.daemon-million-noop
  COMMAND metafluxd_noop_stress_test $<TARGET_FILE:metafluxd>
)
set_tests_properties(
  metaflux.stress.daemon-million-noop
  PROPERTIES LABELS "stress;integration;runtime;daemon" TIMEOUT 180
)

add_executable(metafluxd_process_snapshot_test process_snapshot.c)
target_include_directories(
  metafluxd_process_snapshot_test
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_link_libraries(metafluxd_process_snapshot_test PRIVATE MetaFlux::ClientFastpath)
metaflux_configure_target(metafluxd_process_snapshot_test C)

add_test(
  NAME metaflux.integration.daemon-process-snapshot
  COMMAND metafluxd_process_snapshot_test $<TARGET_FILE:metafluxd>
)
set_tests_properties(
  metaflux.integration.daemon-process-snapshot
  PROPERTIES LABELS "integration;runtime;daemon;process-snapshot" TIMEOUT 60
)

add_executable(metafluxd_admission_test admission_test.c)
target_link_libraries(metafluxd_admission_test PRIVATE MetaFlux::ClientFastpath)
metaflux_configure_target(metafluxd_admission_test C)

add_test(
  NAME metaflux.integration.daemon-pre-negotiation-admission
  COMMAND metafluxd_admission_test $<TARGET_FILE:metafluxd>
)
set_tests_properties(
  metaflux.integration.daemon-pre-negotiation-admission
  PROPERTIES LABELS "integration;runtime;daemon;admission" TIMEOUT 60
)

add_executable(
  metafluxd_execution_mode_test
  ../src/compiler_worker_client.cpp
  ../src/compiler_worker_protocol.cpp
  execution_mode_test.cpp
  ../src/execution.cpp
)
target_include_directories(
  metafluxd_execution_mode_test
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_definitions(
  metafluxd_execution_mode_test
  PRIVATE
    METAFLUX_DAEMON_ADD_PTX="${CMAKE_CURRENT_SOURCE_DIR}/../../../compiler/frontends/ptx/corpus/fixtures/positive-add-copy.ptx"
    METAFLUX_DAEMON_EXECUTABLE="$<TARGET_FILE:metafluxd>"
)
target_link_libraries(
  metafluxd_execution_mode_test
  PRIVATE
    MetaFlux::CompilerCore
    MetaFlux::CompilerPtx
    MetaFlux::CompilerCpu
    MetaFlux::ExecutionCpu
)
metaflux_configure_target(metafluxd_execution_mode_test CXX)

add_test(
  NAME metaflux.integration.daemon-execution-modes
  COMMAND metafluxd_execution_mode_test
)
set_tests_properties(
  metaflux.integration.daemon-execution-modes
  PROPERTIES LABELS "integration;runtime;daemon;compiler;cpu" TIMEOUT 180
)

add_executable(
  metafluxd_compiler_worker_test
  ../src/compiler_worker_client.cpp
  ../src/compiler_worker_protocol.cpp
  compiler_worker_test.cpp
  ../src/execution.cpp
)
target_include_directories(
  metafluxd_compiler_worker_test
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
target_compile_definitions(
  metafluxd_compiler_worker_test
  PRIVATE
    METAFLUX_DAEMON_ADD_PTX="${CMAKE_CURRENT_SOURCE_DIR}/../../../compiler/frontends/ptx/corpus/fixtures/positive-add-copy.ptx"
    METAFLUX_DAEMON_CAST_PTX="${CMAKE_CURRENT_SOURCE_DIR}/../../../adapters/cuda/driver/profiles/pytorch-cuda-cpu-v1/cast-i32-f32.ptx"
    METAFLUX_DAEMON_EXP_PTX="${CMAKE_CURRENT_SOURCE_DIR}/../../../adapters/cuda/driver/profiles/pytorch-cuda-cpu-v1/exp-f32.ptx"
    METAFLUX_DAEMON_EXECUTABLE="$<TARGET_FILE:metafluxd>"
)
target_link_libraries(
  metafluxd_compiler_worker_test
  PRIVATE
    MetaFlux::CompilerCore
    MetaFlux::CompilerPtx
    MetaFlux::CompilerCpu
    MetaFlux::ExecutionCpu
)
metaflux_configure_target(metafluxd_compiler_worker_test CXX)

add_test(
  NAME metaflux.integration.daemon-compiler-worker
  COMMAND metafluxd_compiler_worker_test
)
set_tests_properties(
  metaflux.integration.daemon-compiler-worker
  PROPERTIES LABELS "integration;runtime;daemon;compiler;cpu;isolation" TIMEOUT 180
)

add_executable(metafluxd_nvme_tier_test nvme_tier_test.cpp)
target_link_libraries(metafluxd_nvme_tier_test PRIVATE MetaFlux::StorageTiering)
metaflux_configure_target(metafluxd_nvme_tier_test CXX)
add_test(
  NAME metaflux.integration.daemon-nvme-tier
  COMMAND metafluxd_nvme_tier_test $<TARGET_FILE:metafluxd>
)
set_tests_properties(
  metaflux.integration.daemon-nvme-tier
  PROPERTIES LABELS "integration;runtime;daemon;nvme;check:daemon-nvme-tier" TIMEOUT 60
)

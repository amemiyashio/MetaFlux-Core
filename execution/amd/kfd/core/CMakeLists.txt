find_path(HSA_HEADER_DIR NAMES hsa/hsa.h PATHS "$ENV{ROCM_PATH}/include" /opt/rocm/include REQUIRED)
add_library(metaflux_execution_amd_kfd_core STATIC src/core.c)
add_library(MetaFlux::ExecutionAmdKfdCore ALIAS metaflux_execution_amd_kfd_core)
target_include_directories(metaflux_execution_amd_kfd_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(metaflux_execution_amd_kfd_core SYSTEM PUBLIC "${HSA_HEADER_DIR}")
metaflux_configure_target(metaflux_execution_amd_kfd_core C)
metaflux_register_component_graph_entry(
  metaflux_execution_amd_kfd_core execution.amd.kfd.core execution-host C)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  find_package(Threads REQUIRED)
  add_executable(metaflux_kfd_core_test tests/core_test.c)
  target_link_libraries(metaflux_kfd_core_test PRIVATE MetaFlux::ExecutionAmdKfdCore Threads::Threads)
  metaflux_configure_target(metaflux_kfd_core_test C)
  add_test(NAME metaflux.execution-sharing.core COMMAND metaflux_kfd_core_test)
endif()

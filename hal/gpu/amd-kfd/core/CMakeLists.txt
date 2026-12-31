find_path(HSA_HEADER_DIR NAMES hsa/hsa.h PATHS "$ENV{ROCM_PATH}/include" /opt/rocm/include REQUIRED)
add_library(metaflux_execution_amd_kfd_core STATIC src/core.c)
add_library(MetaFlux::ExecutionAmdKfdCore ALIAS metaflux_execution_amd_kfd_core)
add_library(MetaFlux::HalGpuAmdKfdCore ALIAS metaflux_execution_amd_kfd_core)
target_include_directories(metaflux_execution_amd_kfd_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_include_directories(metaflux_execution_amd_kfd_core SYSTEM PUBLIC "${HSA_HEADER_DIR}")
set_target_properties(metaflux_execution_amd_kfd_core PROPERTIES EXPORT_NAME ExecutionAmdKfdCore)
metaflux_configure_target(metaflux_execution_amd_kfd_core C)
metaflux_register_component_graph_entry(
  metaflux_execution_amd_kfd_core platform.gpu.amd-kfd.core execution-host C)
install(TARGETS metaflux_execution_amd_kfd_core EXPORT MetaFluxKfdTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT KfdExecution)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT KfdExecution)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  find_package(Threads REQUIRED)
  add_executable(metaflux_kfd_core_test tests/core_test.c)
  target_link_libraries(metaflux_kfd_core_test PRIVATE MetaFlux::ExecutionAmdKfdCore Threads::Threads)
  metaflux_configure_target(metaflux_kfd_core_test C)
  add_test(NAME metaflux.execution-sharing.core COMMAND metaflux_kfd_core_test)
endif()

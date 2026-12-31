find_package(Threads REQUIRED)
find_path(HSA_HEADER_DIR NAMES hsa/hsa.h PATHS "$ENV{ROCM_PATH}/include" /opt/rocm/include REQUIRED)
add_library(metaflux_execution_amd_kfd_bridge STATIC src/bridge.c src/backend_api.c src/power_policy_state.c)
add_library(MetaFlux::ExecutionAmdKfdBridge ALIAS metaflux_execution_amd_kfd_bridge)
add_library(MetaFlux::HalGpuAmdKfdBridge ALIAS metaflux_execution_amd_kfd_bridge)
target_include_directories(metaflux_execution_amd_kfd_bridge
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${HSA_HEADER_DIR}" "${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(metaflux_execution_amd_kfd_bridge
  PUBLIC MetaFlux::ExecutionAmdKfdCore MetaFlux::BackendPluginApi MetaFlux::AmdPower
  PRIVATE Threads::Threads
)
if(CMAKE_SYSROOT)
  target_link_libraries(metaflux_execution_amd_kfd_bridge PRIVATE ${CMAKE_DL_LIBS})
endif()
set_target_properties(metaflux_execution_amd_kfd_bridge PROPERTIES EXPORT_NAME ExecutionAmdKfdBridge)
metaflux_configure_target(metaflux_execution_amd_kfd_bridge C)
metaflux_register_component_graph_entry(
  metaflux_execution_amd_kfd_bridge platform.gpu.amd-kfd.bridge execution-host C
)
install(TARGETS metaflux_execution_amd_kfd_bridge EXPORT MetaFluxKfdTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT KfdExecution)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT KfdExecution)

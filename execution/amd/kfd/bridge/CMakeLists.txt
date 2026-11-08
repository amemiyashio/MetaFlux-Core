find_package(Threads REQUIRED)
find_path(HSA_HEADER_DIR NAMES hsa/hsa.h PATHS "$ENV{ROCM_PATH}/include" /opt/rocm/include REQUIRED)
include(MetaFluxKfdKernels)
metaflux_embed_kfd_kernels("${CMAKE_CURRENT_BINARY_DIR}/kfd-kernels-blob.h")
add_library(metaflux_execution_amd_kfd_bridge STATIC src/bridge.c src/backend_api.c src/dispatch_queue.c)
add_library(MetaFlux::ExecutionAmdKfdBridge ALIAS metaflux_execution_amd_kfd_bridge)
target_include_directories(metaflux_execution_amd_kfd_bridge
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${HSA_HEADER_DIR}" "${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(metaflux_execution_amd_kfd_bridge
  PUBLIC MetaFlux::ExecutionAmdKfdCore MetaFlux::ComputeAmdRdna3Kernels MetaFlux::BackendPluginApi
  PRIVATE MetaFlux::RuntimeExecution
  PRIVATE Threads::Threads
)
if(CMAKE_SYSROOT)
  target_link_libraries(metaflux_execution_amd_kfd_bridge PRIVATE ${CMAKE_DL_LIBS})
endif()
metaflux_configure_target(metaflux_execution_amd_kfd_bridge C)
metaflux_register_component_graph_entry(
  metaflux_execution_amd_kfd_bridge execution.amd.kfd.bridge execution-host C
)

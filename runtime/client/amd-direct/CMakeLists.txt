include(MetaFluxKfdKernels)
metaflux_embed_kfd_kernels("${CMAKE_CURRENT_BINARY_DIR}/kfd-kernels-blob.h")
add_library(metaflux_runtime_amd STATIC src/context.c)
add_library(MetaFlux::RuntimeAmd ALIAS metaflux_runtime_amd)
target_include_directories(metaflux_runtime_amd
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(metaflux_runtime_amd PUBLIC MetaFlux::ComputeDispatch
  PRIVATE MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::ExecutionAmdKfdBridge MetaFlux::RuntimeExecution)
set_target_properties(metaflux_runtime_amd PROPERTIES EXPORT_NAME RuntimeAmd)
metaflux_configure_target(metaflux_runtime_amd C)
metaflux_register_component_graph_entry(metaflux_runtime_amd runtime.client.amd-direct l07-runtime-client C)
install(TARGETS metaflux_runtime_amd EXPORT MetaFluxRdna3Targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Rdna3Compute)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT Rdna3Compute)

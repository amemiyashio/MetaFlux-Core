include(MetaFluxKfdKernels)
metaflux_embed_kfd_kernels("${CMAKE_CURRENT_BINARY_DIR}/kfd-kernels-blob.h")
add_library(metaflux_runtime_amd STATIC src/context.c)
add_library(MetaFlux::RuntimeAmd ALIAS metaflux_runtime_amd)
target_include_directories(metaflux_runtime_amd PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(metaflux_runtime_amd PUBLIC MetaFlux::ComputeDispatch
  PRIVATE MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::ExecutionAmdKfdBridge MetaFlux::RuntimeExecution)
metaflux_configure_target(metaflux_runtime_amd C)
metaflux_register_component_graph_entry(metaflux_runtime_amd runtime.targets.amd runtime-host C)

add_library(metaflux_compute_amd_rdna3_dispatch STATIC
  src/device_ops.c
  src/matmul_pack.c
  src/matmul_plan.c
  src/matmul_dispatch.c
  src/affine_matmul.c
  src/ops.c
  src/target.c
)
add_library(MetaFlux::ComputeAmdRdna3Dispatch ALIAS metaflux_compute_amd_rdna3_dispatch)
target_include_directories(metaflux_compute_amd_rdna3_dispatch PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(metaflux_compute_amd_rdna3_dispatch
  PUBLIC MetaFlux::OperatorContract MetaFlux::ComputeDispatch PRIVATE MetaFlux::ExecutionAmdKfdBridge MetaFlux::RuntimeExecution m)
set_target_properties(metaflux_compute_amd_rdna3_dispatch PROPERTIES EXPORT_NAME ComputeAmdRdna3Dispatch)
metaflux_configure_target(metaflux_compute_amd_rdna3_dispatch C)
metaflux_register_component_graph_entry(
  metaflux_compute_amd_rdna3_dispatch compute.kernels.amd-rdna3.dispatch l06-compute-kernel C)
install(TARGETS metaflux_compute_amd_rdna3_dispatch EXPORT MetaFluxRdna3Targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Rdna3Compute)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT Rdna3Compute)

# Cross-layer dispatch test registered via compute/tests.cmake after L07 runtime.

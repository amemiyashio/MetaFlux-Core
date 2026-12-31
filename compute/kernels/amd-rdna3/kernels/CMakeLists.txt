add_library(metaflux_compute_amd_rdna3_kernels INTERFACE)
add_library(MetaFlux::ComputeAmdRdna3Kernels ALIAS metaflux_compute_amd_rdna3_kernels)
target_include_directories(metaflux_compute_amd_rdna3_kernels INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
set_target_properties(metaflux_compute_amd_rdna3_kernels PROPERTIES EXPORT_NAME ComputeAmdRdna3Kernels)
metaflux_register_component_graph_entry(
  metaflux_compute_amd_rdna3_kernels compute.kernels.amd-rdna3.blob l06-compute-kernel C
)
install(TARGETS metaflux_compute_amd_rdna3_kernels EXPORT MetaFluxRuntimeTargets COMPONENT Runtime)
install(DIRECTORY ../include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT Runtime)

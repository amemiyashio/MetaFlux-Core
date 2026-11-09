add_library(metaflux_compute_amd_rdna3
  src/gemm_wmma.cpp
  src/decode_gemv.cpp
  src/paged_attention.cpp
  src/flash_attention.cpp
  src/quantized_gemm.cpp
  src/fp8_gemm.cpp
  src/direct_lds_dma.cpp
  src/flash_decoding.cpp
  src/speculative_verifier.cpp
  src/direct_to_kv.cpp
  src/power_steering.cpp
  src/dequant.cpp
)


add_library(MetaFlux::ComputeAmdRdna3 ALIAS metaflux_compute_amd_rdna3)

set_target_properties(
  metaflux_compute_amd_rdna3
  PROPERTIES
    EXPORT_NAME ComputeAmdRdna3
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(
  metaflux_compute_amd_rdna3
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/compute/hal/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_link_libraries(
  metaflux_compute_amd_rdna3
  PUBLIC
    MetaFlux::ComputeAmdRdna3Kernels
    MetaFlux::ComputeCore
    MetaFlux::BackendPluginApi
)

metaflux_register_component_graph_entry(
  metaflux_compute_amd_rdna3
  compute.targets.amd.rdna3
  operator-target
  CXX
)

install(
  TARGETS metaflux_compute_amd_rdna3
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Runtime
)

install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

add_subdirectory(worker)

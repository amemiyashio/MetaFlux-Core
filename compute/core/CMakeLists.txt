add_library(metaflux_compute_core
  src/registry.cpp
  src/tiling.cpp
  src/persistent_scheduler.cpp
  src/micro_pipeline.cpp
  src/packet_chain.cpp
  src/flash_decoding.cpp
  src/speculative_verifier.cpp
  src/sub_byte_quant.cpp
  src/direct_to_kv.cpp
  src/power_steering.cpp
  src/kv_block_allocator.cpp
  src/structured_output.cpp
)


add_library(MetaFlux::ComputeCore ALIAS metaflux_compute_core)

set_target_properties(
  metaflux_compute_core
  PROPERTIES
    EXPORT_NAME ComputeCore
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(
  metaflux_compute_core
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_link_libraries(
  metaflux_compute_core
  PUBLIC
    MetaFlux::OperatorContract
    MetaFlux::ComputeDispatch
    MetaFlux::SharedDeviceLayout
)

metaflux_register_component_graph_entry(
  metaflux_compute_core
  compute.core
  l06-compute-core
  CXX
)

install(
  TARGETS metaflux_compute_core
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

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

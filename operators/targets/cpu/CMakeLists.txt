add_library(metaflux_operator_target_cpu
  src/gemm_cpu.cpp
  src/attention_cpu.cpp
  src/flash_attention_cpu.cpp
  src/flash_decoding_cpu.cpp
  src/speculative_cpu.cpp
  src/dequant_cpu.cpp
  src/direct_to_kv_cpu.cpp
  src/power_steering_cpu.cpp
)

add_library(MetaFlux::OperatorTargetCpu ALIAS metaflux_operator_target_cpu)

set_target_properties(
  metaflux_operator_target_cpu
  PROPERTIES
    EXPORT_NAME OperatorTargetCpu
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(
  metaflux_operator_target_cpu
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../hal/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_link_libraries(
  metaflux_operator_target_cpu
  PUBLIC
    MetaFlux::OperatorCore
    MetaFlux::BackendPluginApi
)

metaflux_register_component_graph_entry(
  metaflux_operator_target_cpu
  operator.target.cpu
  operator-target
  CXX
)

install(
  TARGETS metaflux_operator_target_cpu
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Runtime
)

install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

add_subdirectory(core)
add_subdirectory(targets/amd_rdna3)
add_subdirectory(targets/cpu)

add_library(metaflux_operators INTERFACE)
add_library(MetaFlux::Operators ALIAS metaflux_operators)
set_target_properties(metaflux_operators PROPERTIES EXPORT_NAME Operators)
target_link_libraries(
  metaflux_operators
  INTERFACE
    MetaFlux::OperatorCore
    MetaFlux::OperatorTargetAmdRdna3
    MetaFlux::OperatorTargetCpu
)

install(
  TARGETS metaflux_operators
  EXPORT MetaFluxRuntimeTargets
  COMPONENT Runtime
)

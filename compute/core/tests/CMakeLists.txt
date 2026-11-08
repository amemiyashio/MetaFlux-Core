add_executable(metaflux_compute_core_test operator_core_test.cpp)
target_link_libraries(
  metaflux_compute_core_test
  PRIVATE
    MetaFlux::ComputeCore
    MetaFlux::ComputeAmdRdna3
    MetaFlux::ComputeCpu
)
metaflux_configure_target(metaflux_compute_core_test CXX)
add_test(NAME metaflux.unit.operator-core COMMAND metaflux_compute_core_test)
set_tests_properties(metaflux.unit.operator-core PROPERTIES LABELS "unit;operator")

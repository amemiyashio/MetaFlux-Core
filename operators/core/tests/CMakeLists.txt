add_executable(metaflux_operator_core_test operator_core_test.cpp)
target_link_libraries(
  metaflux_operator_core_test
  PRIVATE
    MetaFlux::OperatorCore
    MetaFlux::OperatorTargetAmdRdna3
    MetaFlux::OperatorTargetCpu
)
metaflux_configure_target(metaflux_operator_core_test CXX)
add_test(NAME metaflux.unit.operator-core COMMAND metaflux_operator_core_test)
set_tests_properties(metaflux.unit.operator-core PROPERTIES LABELS "unit;operator")

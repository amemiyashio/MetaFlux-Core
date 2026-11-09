add_executable(metaflux_compute_core_test operator_core_test.cpp)
if(METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND)
  add_executable(metaflux_registered_compute_test "${PROJECT_SOURCE_DIR}/tests/architecture/registered_compute.cpp")
  target_link_libraries(metaflux_registered_compute_test PRIVATE MetaFlux::ComputeAmdRdna3
    MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::RuntimeAmd MetaFlux::ExecutionAmdKfdBridge)
  metaflux_configure_target(metaflux_registered_compute_test CXX)
  add_test(NAME metaflux.compute-routing.registered COMMAND metaflux_registered_compute_test)
  set_tests_properties(metaflux.compute-routing.registered PROPERTIES
    RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 180 ENVIRONMENT "MF_METAFLUX_WEIGHTS=w4")
endif()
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

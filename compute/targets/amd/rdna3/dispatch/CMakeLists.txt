add_library(metaflux_compute_amd_rdna3_dispatch STATIC src/matmul.c src/affine_matmul.c src/ops.c src/target.c)
add_library(MetaFlux::ComputeAmdRdna3Dispatch ALIAS metaflux_compute_amd_rdna3_dispatch)
target_include_directories(metaflux_compute_amd_rdna3_dispatch PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(metaflux_compute_amd_rdna3_dispatch
  PUBLIC MetaFlux::OperatorContract MetaFlux::ComputeDispatch PRIVATE MetaFlux::ExecutionAmdKfdBridge MetaFlux::RuntimeExecution m)
metaflux_configure_target(metaflux_compute_amd_rdna3_dispatch C)
metaflux_register_component_graph_entry(
  metaflux_compute_amd_rdna3_dispatch compute.targets.amd.rdna3.dispatch compute-dispatch C)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_compute_dispatch_test tests/dispatch_test.c)
  target_link_libraries(metaflux_compute_dispatch_test PRIVATE MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::RuntimeAmd m)
  metaflux_configure_target(metaflux_compute_dispatch_test C)
  add_test(NAME metaflux.compute-routing.w4 COMMAND metaflux_compute_dispatch_test)
  add_test(NAME metaflux.compute-routing.w8 COMMAND metaflux_compute_dispatch_test)
  set_tests_properties(metaflux.compute-routing.w4 PROPERTIES ENVIRONMENT "MF_METAFLUX_WEIGHTS=w4")
  set_tests_properties(metaflux.compute-routing.w8 PROPERTIES ENVIRONMENT "MF_METAFLUX_WEIGHTS=w8")
endif()

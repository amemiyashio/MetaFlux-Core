# Cross-layer compute integration tests registered after L07 runtime is configured.
if(TARGET metaflux_compute_amd_rdna3_dispatch AND TARGET metaflux_runtime_amd)
  add_executable(
    metaflux_compute_dispatch_test
    compute/kernels/amd-rdna3/dispatch/tests/dispatch_test.c
  )
  target_link_libraries(
    metaflux_compute_dispatch_test
    PRIVATE MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::RuntimeAmd m
  )
  metaflux_configure_target(metaflux_compute_dispatch_test C)
  add_test(NAME metaflux.compute-routing.w4 COMMAND metaflux_compute_dispatch_test)
  add_test(NAME metaflux.compute-routing.w8 COMMAND metaflux_compute_dispatch_test)
  set_tests_properties(metaflux.compute-routing.w4 PROPERTIES ENVIRONMENT "MF_METAFLUX_WEIGHTS=w4")
  set_tests_properties(metaflux.compute-routing.w8 PROPERTIES ENVIRONMENT "MF_METAFLUX_WEIGHTS=w8")
endif()

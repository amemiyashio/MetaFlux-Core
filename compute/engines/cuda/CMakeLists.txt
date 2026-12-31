metaflux_add_component(
  ID compute.engines.cuda
  ROLE l06-compute-engine
  OPTION METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH
  DIRECTORY src
  TARGET metaflux_execution_passthrough
  LANGUAGE CXX
)
if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

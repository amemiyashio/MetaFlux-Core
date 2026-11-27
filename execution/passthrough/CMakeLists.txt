metaflux_add_component(
  ID execution.passthrough
  ROLE backend-runtime
  OPTION METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH
  DIRECTORY src
  TARGET metaflux_execution_passthrough
  LANGUAGE CXX
)
if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

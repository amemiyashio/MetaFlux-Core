if(NOT METAFLUX_BUILD_BENCHMARKS)
  return()
endif()

add_subdirectory(fastpath)
add_subdirectory(compiler)
add_subdirectory(cpu_backend)
add_subdirectory(cuda)
add_subdirectory(vulkan)

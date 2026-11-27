# Layer 3: Execution Backend Engines (execution models / API stacks).
# Execution backends depend only on contracts/ (and their target API SDK if
# applicable); execution/native dynamically loads platform/*.so at runtime with
# zero compile-time dependency on platform/.

if(CMAKE_CXX_COMPILER_LOADED)
  add_subdirectory(native)
endif()

if(METAFLUX_BUILD_VULKAN_BACKEND)
  add_subdirectory(vulkan)
endif()

if(METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH)
  add_subdirectory(cuda)
endif()

if(METAFLUX_BUILD_DAEMON)
  add_subdirectory(vulkan/worker)
endif()

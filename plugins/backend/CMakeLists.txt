add_subdirectory(cpu)

if(METAFLUX_BUILD_VULKAN_BACKEND)
  add_subdirectory(vulkan)
endif()

if(METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH)
  add_subdirectory(gpu)
endif()

metaflux_add_component(
  ID backend.amdgpu_native.runtime
  ROLE backend-runtime
  OPTION METAFLUX_BUILD_AMDGPU_NATIVE_BACKEND
  DIRECTORY amdgpu_native
  TARGET metaflux_amdgpu_native_backend
  LANGUAGE CXX
)

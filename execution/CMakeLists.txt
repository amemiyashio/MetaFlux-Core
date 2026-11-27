metaflux_add_component(
  ID execution.cpu ROLE backend-runtime
  OPTION METAFLUX_BUILD_CPU_BACKEND_RUNTIME DIRECTORY cpu
  TARGET metaflux_execution_cpu LANGUAGE CXX
)
if(METAFLUX_BUILD_VULKAN_BACKEND)
  add_subdirectory(vulkan)
endif()
if(METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH)
  add_subdirectory(passthrough)
endif()
if(METAFLUX_BUILD_CUDA_DRIVER_PROVIDER OR METAFLUX_BUILD_LLAMA_BACKEND OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH)
  add_subdirectory(amd/kfd/core)
endif()
if(METAFLUX_BUILD_LLAMA_BACKEND OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH OR METAFLUX_BUILD_CUDA_DRIVER_PROVIDER)
  add_subdirectory(amd/kfd/bridge)
endif()
metaflux_add_component(
  ID execution.amd.kfd ROLE backend-runtime
  OPTION METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND DIRECTORY amd/kfd
  TARGET metaflux_execution_amd_kfd LANGUAGE CXX
)

if(METAFLUX_BUILD_DAEMON)
  add_subdirectory(vulkan/worker)
endif()

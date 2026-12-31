# L03 Hardware Abstraction Layer (pure dlopen plugins, power policy, and C17 binding).
# HAL targets depend strictly on L00 contracts/ and L02 os/ (never upward).

add_subdirectory(binding)

metaflux_add_component(
  ID platform.cpu ROLE backend-runtime
  OPTION METAFLUX_BUILD_CPU_BACKEND_RUNTIME DIRECTORY cpu
  TARGET metaflux_execution_cpu LANGUAGE CXX
)

add_subdirectory(power/amd)

if(
  METAFLUX_BUILD_CUDA_DRIVER_PROVIDER
  OR METAFLUX_BUILD_LLAMA_BACKEND
  OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND
  OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH
)
  add_subdirectory(gpu/amd-kfd/core)
endif()

if(
  METAFLUX_BUILD_LLAMA_BACKEND
  OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND
  OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH
  OR METAFLUX_BUILD_CUDA_DRIVER_PROVIDER
)
  add_subdirectory(gpu/amd-kfd/bridge)
endif()

metaflux_add_component(
  ID platform.gpu.amd-kfd ROLE backend-runtime
  OPTION METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND DIRECTORY gpu/amd-kfd
  TARGET metaflux_execution_amd_kfd LANGUAGE CXX
)

if(METAFLUX_BUILD_VULKAN_UNI_PLATFORM)
  add_subdirectory(gpu/vulkan)
endif()

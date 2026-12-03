# Layer 2: Hardware Platforms (HAL plugins exporting mf_backend_api_v1).
# Platform plugins depend strictly on contracts/ and OS/hardware libraries
# (never on execution/, compute/, or runtime/).

metaflux_add_component(
  ID platform.cpu ROLE backend-runtime
  OPTION METAFLUX_BUILD_CPU_BACKEND_RUNTIME DIRECTORY cpu
  TARGET metaflux_execution_cpu LANGUAGE CXX
)

add_subdirectory(gpu/amd-power)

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
  add_subdirectory(vulkan-uni)
endif()

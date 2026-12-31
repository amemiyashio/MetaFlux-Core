# Cross-layer HAL integration tests registered after L05 compiler, L06 compute,
# and L07 runtime targets are configured.
if(TARGET metaflux_execution_cpu)
  add_subdirectory(hal/cpu/tests)
endif()
if(TARGET metaflux_execution_amd_kfd)
  add_subdirectory(hal/gpu/amd-kfd/tests)
endif()
if(TARGET metaflux_platform_vulkan_uni)
  add_subdirectory(hal/gpu/vulkan/tests)
endif()

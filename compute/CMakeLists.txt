# L06 Compute Layer: mathematical planners/core, offline & native kernel libraries,
# and unified execution engines/workers.

add_subdirectory(core/dispatch)
add_subdirectory(kernels/amd-rdna3/kernels)
if(METAFLUX_BUILD_LLAMA_BACKEND OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH OR METAFLUX_BUILD_CUDA_DRIVER_PROVIDER)
  add_subdirectory(kernels/amd-rdna3/dispatch)
endif()

if(CMAKE_CXX_COMPILER_LOADED)
  add_subdirectory(engines/native)
endif()

if(METAFLUX_BUILD_VULKAN_BACKEND)
  add_subdirectory(engines/vulkan)
endif()

if(METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH)
  add_subdirectory(engines/cuda)
endif()

if(METAFLUX_BUILD_DAEMON)
  add_subdirectory(engines/vulkan/worker)
endif()

if(NOT CMAKE_CXX_COMPILER_LOADED OR NOT METAFLUX_BUILD_COMPUTE_CORE)
  return()
endif()

add_subdirectory(core)
add_subdirectory(kernels/amd-rdna3)
add_subdirectory(engines/amd-rdna3)
add_subdirectory(kernels/cpu)
add_subdirectory(kernels/vulkan)

add_library(metaflux_compute INTERFACE)
add_library(MetaFlux::Compute ALIAS metaflux_compute)
set_target_properties(metaflux_compute PROPERTIES EXPORT_NAME Compute)
target_link_libraries(
  metaflux_compute
  INTERFACE
    MetaFlux::ComputeCore
    MetaFlux::ComputeAmdRdna3
    MetaFlux::ComputeCpu
    MetaFlux::ComputeVulkanUni
)

install(
  TARGETS metaflux_compute
  EXPORT MetaFluxRuntimeTargets
  COMPONENT Runtime
)

add_subdirectory(core/dispatch)
add_subdirectory(targets/amd/rdna3/kernels)
if(METAFLUX_BUILD_CUDA_DRIVER_PROVIDER OR METAFLUX_BUILD_LLAMA_BACKEND OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND)
  add_subdirectory(targets/amd/rdna3/dispatch)
endif()
if(NOT CMAKE_CXX_COMPILER_LOADED)
  return()
endif()

add_subdirectory(core)
add_subdirectory(targets/amd/rdna3)
add_subdirectory(targets/cpu)

add_library(metaflux_compute INTERFACE)
add_library(MetaFlux::Compute ALIAS metaflux_compute)
set_target_properties(metaflux_compute PROPERTIES EXPORT_NAME Compute)
target_link_libraries(
  metaflux_compute
  INTERFACE
    MetaFlux::ComputeCore
    MetaFlux::ComputeAmdRdna3
    MetaFlux::ComputeCpu
)

install(
  TARGETS metaflux_compute
  EXPORT MetaFluxRuntimeTargets
  COMPONENT Runtime
)

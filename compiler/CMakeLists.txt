if(METAFLUX_BUILD_COMPILER)
  add_subdirectory(ir)
endif()
metaflux_add_component(
  ID compiler.frontends.ptx ROLE l05-compiler-frontend
  OPTION METAFLUX_BUILD_CUDA_PTX_FRONTEND DIRECTORY frontends/ptx
  TARGET metaflux_compiler_ptx LANGUAGE CXX
)
metaflux_add_component(
  ID compiler.targets.cpu ROLE l05-compiler-target
  OPTION METAFLUX_BUILD_CPU_BACKEND_COMPILER DIRECTORY targets/cpu
  TARGET metaflux_compiler_cpu LANGUAGE CXX
)
if(METAFLUX_BUILD_VULKAN_BACKEND AND METAFLUX_BUILD_COMPILER)
  add_subdirectory(targets/vulkan)
endif()

if(NOT METAFLUX_BUILD_BENCHMARKS)
  return()
endif()

if(TARGET metaflux_platform_vulkan_uni_plugin AND TARGET metaflux_compute_vulkan_uni)
  add_executable(metaflux_vulkan_uni_perf_bench vulkan_uni_perf_bench.cpp)
  add_dependencies(metaflux_vulkan_uni_perf_bench metaflux_platform_vulkan_uni_plugin)
  target_link_libraries(
    metaflux_vulkan_uni_perf_bench
    PRIVATE
      MetaFlux::ComputeVulkanUni
      MetaFlux::BackendPluginApi
      ${CMAKE_DL_LIBS}
  )
  metaflux_configure_target(metaflux_vulkan_uni_perf_bench CXX)
endif()

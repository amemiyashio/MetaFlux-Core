add_executable(metaflux_compute_vulkan_uni_operators_test vulkan_uni_operators_test.cpp)
add_dependencies(
  metaflux_compute_vulkan_uni_operators_test
  metaflux_platform_vulkan_uni_plugin
)
target_link_libraries(
  metaflux_compute_vulkan_uni_operators_test
  PRIVATE
    MetaFlux::ComputeVulkanUni
    MetaFlux::ComputeDispatch
    MetaFlux::BackendPluginApi
    ${CMAKE_DL_LIBS}
)
metaflux_configure_target(metaflux_compute_vulkan_uni_operators_test CXX)

add_test(
  NAME metaflux.compute.vulkan-uni.operators
  COMMAND
    metaflux_compute_vulkan_uni_operators_test
    $<TARGET_FILE:metaflux_platform_vulkan_uni_plugin>
)
set_tests_properties(
  metaflux.compute.vulkan-uni.operators
  PROPERTIES
    LABELS "compute;vulkan;vulkan-uni;operators"
    RESOURCE_LOCK "metaflux-gfx1103"
    TIMEOUT 180
    ENVIRONMENT "LD_LIBRARY_PATH=${METAFLUX_VULKAN_TEST_LD_LIBRARY_PATH}"
)

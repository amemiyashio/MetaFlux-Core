add_executable(metaflux_platform_vulkan_uni_unit_test vulkan_uni_unit_test.cpp)
target_link_libraries(
  metaflux_platform_vulkan_uni_unit_test
  PRIVATE
    MetaFlux::PlatformVulkanUni
    MetaFlux::ComputeVulkanUni
    MetaFlux::BackendPluginApi
)
target_include_directories(
  metaflux_platform_vulkan_uni_unit_test
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
metaflux_configure_target(metaflux_platform_vulkan_uni_unit_test CXX)

add_test(
  NAME metaflux.platform.vulkan-uni.unit
  COMMAND metaflux_platform_vulkan_uni_unit_test
)
set_tests_properties(
  metaflux.platform.vulkan-uni.unit
  PROPERTIES
    LABELS "platform;vulkan;vulkan-uni;unit"
    RESOURCE_LOCK "metaflux-gfx1103"
    TIMEOUT 120
    ENVIRONMENT "LD_LIBRARY_PATH=${METAFLUX_VULKAN_TEST_LD_LIBRARY_PATH}"
)

find_package(Threads REQUIRED)

add_library(
  metaflux_platform_vulkan_uni STATIC
  src/vk_loader.cpp
  src/uni_device.cpp
  src/uni_memory.cpp
  src/uni_pipeline.cpp
  src/uni_queue.cpp
  src/plugin_c_api.cpp
)
add_library(MetaFlux::PlatformVulkanUni ALIAS metaflux_platform_vulkan_uni)
add_library(MetaFlux::HalGpuVulkan ALIAS metaflux_platform_vulkan_uni)
set_target_properties(
  metaflux_platform_vulkan_uni
  PROPERTIES
    EXPORT_NAME PlatformVulkanUni
    POSITION_INDEPENDENT_CODE ON
)
metaflux_register_component_graph_entry(
  metaflux_platform_vulkan_uni
  platform.vulkan-uni
  platform-runtime
  CXX
)

target_include_directories(
  metaflux_platform_vulkan_uni
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
# Pure dynamic Vulkan loading (dlopen("libvulkan.so.1")): compile with
# VK_NO_PROTOTYPES and keep Vulkan headers private so consumers never inherit
# a hard ELF dependency on libvulkan.so.1.
target_compile_definitions(metaflux_platform_vulkan_uni PRIVATE VK_NO_PROTOTYPES)
target_compile_options(
  metaflux_platform_vulkan_uni
  PRIVATE "SHELL:-isystem ${METAFLUX_VULKAN_INCLUDE_DIR}"
)
target_link_libraries(
  metaflux_platform_vulkan_uni
  PUBLIC MetaFlux::BackendPluginApi
  PRIVATE MetaFlux::AmdPower ${CMAKE_DL_LIBS} Threads::Threads
)
metaflux_configure_target(metaflux_platform_vulkan_uni CXX)

add_library(metaflux_platform_vulkan_uni_plugin SHARED src/plugin_entry.cpp)
set_target_properties(
  metaflux_platform_vulkan_uni_plugin
  PROPERTIES OUTPUT_NAME "metaflux_platform_vulkan_uni"
)
target_link_libraries(
  metaflux_platform_vulkan_uni_plugin
  PRIVATE MetaFlux::PlatformVulkanUni MetaFlux::BackendPluginApi
)
metaflux_configure_target(metaflux_platform_vulkan_uni_plugin CXX)

# Cross-layer tests registered via hal/tests.cmake after compiler/compute/runtime.

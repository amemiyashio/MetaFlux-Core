add_library(
  metaflux_compute_vulkan_uni STATIC
  src/dispatcher.cpp
)
add_library(MetaFlux::ComputeVulkanUni ALIAS metaflux_compute_vulkan_uni)

set_target_properties(
  metaflux_compute_vulkan_uni
  PROPERTIES
    EXPORT_NAME ComputeVulkanUni
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(
  metaflux_compute_vulkan_uni
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_link_libraries(
  metaflux_compute_vulkan_uni
  PUBLIC
    MetaFlux::ComputeCore
    MetaFlux::BackendPluginApi
)

metaflux_configure_target(metaflux_compute_vulkan_uni CXX)
metaflux_register_component_graph_entry(
  metaflux_compute_vulkan_uni
  compute.targets.vulkan-uni
  operator-target
  CXX
)

install(
  TARGETS metaflux_compute_vulkan_uni
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT Runtime
)

install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS AND METAFLUX_BUILD_VULKAN_UNI_PLATFORM)
  add_subdirectory(tests)
endif()

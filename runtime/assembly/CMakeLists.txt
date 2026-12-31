if(METAFLUX_BUILD_DAEMON)
find_package(ZLIB REQUIRED)
add_library(
  metaflux_runtime_assembly STATIC
  src/native.cpp
  src/plugin_provider.cpp
  src/vulkan_spirv_cache.cpp
)
add_library(MetaFlux::RuntimeAssembly ALIAS metaflux_runtime_assembly)
target_include_directories(metaflux_runtime_assembly PUBLIC include)
target_compile_definitions(
  metaflux_runtime_assembly
  PRIVATE "METAFLUX_PROJECT_VERSION=\"${PROJECT_VERSION}\""
)
target_link_libraries(metaflux_runtime_assembly PUBLIC MetaFlux::RuntimeSession
  PRIVATE MetaFlux::RuntimeExecution MetaFlux::RuntimePluginLoader MetaFlux::CompilerCore ZLIB::ZLIB)
if(METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION AND METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND)
  target_compile_definitions(metaflux_runtime_assembly PRIVATE METAFLUX_RUNTIME_AMD=1)
  target_link_libraries(metaflux_runtime_assembly PRIVATE MetaFlux::ComputeAmdRdna3Worker MetaFlux::ExecutionAmdKfd)
else()
  target_compile_definitions(metaflux_runtime_assembly PRIVATE METAFLUX_RUNTIME_AMD=0)
endif()
if(METAFLUX_DAEMON_VULKAN_EXECUTION)
  target_compile_definitions(metaflux_runtime_assembly PRIVATE METAFLUX_RUNTIME_VULKAN=1)
  target_link_libraries(metaflux_runtime_assembly PRIVATE MetaFlux::CompilerVulkan MetaFlux::ExecutionVulkanWorker)
else()
  target_compile_definitions(metaflux_runtime_assembly PRIVATE METAFLUX_RUNTIME_VULKAN=0)
endif()
metaflux_configure_target(metaflux_runtime_assembly CXX)
metaflux_register_component_graph_entry(metaflux_runtime_assembly runtime.assembly l07-runtime-assembly CXX)
endif()
add_library(metaflux_runtime_plugin_loader STATIC src/backend_plugin.cpp)
add_library(MetaFlux::RuntimePluginLoader ALIAS metaflux_runtime_plugin_loader)
target_include_directories(metaflux_runtime_plugin_loader PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(metaflux_runtime_plugin_loader PUBLIC cxx_std_20)
set_target_properties(metaflux_runtime_plugin_loader PROPERTIES EXPORT_NAME RuntimePluginLoader)
target_link_libraries(metaflux_runtime_plugin_loader PUBLIC MetaFlux::BackendPluginApi PRIVATE dl)
metaflux_configure_target(metaflux_runtime_plugin_loader CXX)
metaflux_register_component_graph_entry(metaflux_runtime_plugin_loader runtime.assembly.plugin-loader l07-runtime-assembly CXX)
if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_subdirectory(tests)
endif()
install(TARGETS metaflux_runtime_plugin_loader EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime)
install(FILES include/metaflux/runtime/backend_plugin.hpp
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/metaflux/runtime" COMPONENT Runtime)

find_package(Threads REQUIRED)

add_library(
  metaflux_execution_cpu STATIC
  src/backend.cpp
  src/compiled_kernel.cpp
  src/executor.cpp
  src/interpreter.cpp
  src/placement.cpp
)
add_library(MetaFlux::ExecutionCpu ALIAS metaflux_execution_cpu)
add_library(MetaFlux::HalCpu ALIAS metaflux_execution_cpu)

target_include_directories(
  metaflux_execution_cpu
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_execution_cpu
  PUBLIC MetaFlux::BackendPluginApi
  PRIVATE ${CMAKE_DL_LIBS} Threads::Threads
)
metaflux_configure_target(metaflux_execution_cpu CXX)

add_library(metaflux_execution_cpu_plugin SHARED src/plugin_entry.cpp)
set_target_properties(
  metaflux_execution_cpu_plugin
  PROPERTIES OUTPUT_NAME "metaflux_platform_cpu"
)
target_link_libraries(
  metaflux_execution_cpu_plugin
  PRIVATE MetaFlux::ExecutionCpu MetaFlux::BackendPluginApi
)
metaflux_configure_target(metaflux_execution_cpu_plugin CXX)

# Cross-layer tests registered via hal/tests.cmake after compiler/compute/runtime.

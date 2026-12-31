add_library(metaflux_execution_native STATIC src/native_engine.cpp)
add_library(MetaFlux::ExecutionNative ALIAS metaflux_execution_native)
target_link_libraries(
  metaflux_execution_native
  PUBLIC MetaFlux::BackendPluginApi
  PRIVATE ${CMAKE_DL_LIBS}
)
metaflux_configure_target(metaflux_execution_native CXX)
metaflux_register_component_graph_entry(
  metaflux_execution_native compute.engines.native l06-compute-engine CXX
)

add_library(metaflux_execution_native_plugin SHARED src/native_engine.cpp)
set_target_properties(
  metaflux_execution_native_plugin
  PROPERTIES OUTPUT_NAME "metaflux_exec_native"
)
target_link_libraries(
  metaflux_execution_native_plugin
  PRIVATE MetaFlux::BackendPluginApi ${CMAKE_DL_LIBS}
)
metaflux_configure_target(metaflux_execution_native_plugin CXX)

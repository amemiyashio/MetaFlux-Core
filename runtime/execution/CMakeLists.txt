add_library(metaflux_runtime_execution STATIC src/execution.c)
add_library(MetaFlux::RuntimeExecution ALIAS metaflux_runtime_execution)
target_include_directories(metaflux_runtime_execution PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(metaflux_runtime_execution PUBLIC MetaFlux::BackendPluginApi)
set_target_properties(metaflux_runtime_execution PROPERTIES EXPORT_NAME RuntimeExecution)
metaflux_configure_target(metaflux_runtime_execution C)
metaflux_register_component_graph_entry(metaflux_runtime_execution runtime.execution runtime-execution C)
install(TARGETS metaflux_runtime_execution EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT Runtime)

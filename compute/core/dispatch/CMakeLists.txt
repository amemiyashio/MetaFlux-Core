add_library(metaflux_compute_dispatch STATIC src/dispatch.c src/hw_cost_model.c)
add_library(MetaFlux::ComputeDispatch ALIAS metaflux_compute_dispatch)
target_include_directories(metaflux_compute_dispatch PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(metaflux_compute_dispatch PUBLIC MetaFlux::OperatorContract MetaFlux::BackendPluginApi)
set_target_properties(metaflux_compute_dispatch PROPERTIES EXPORT_NAME ComputeDispatch)
metaflux_configure_target(metaflux_compute_dispatch C)
metaflux_register_component_graph_entry(metaflux_compute_dispatch compute.core.dispatch l06-compute-core C)
install(TARGETS metaflux_compute_dispatch EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT Runtime)

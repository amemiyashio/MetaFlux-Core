add_library(metaflux_runtime_session STATIC src/session.cpp src/provider.cpp)
add_library(MetaFlux::RuntimeSession ALIAS metaflux_runtime_session)
target_include_directories(metaflux_runtime_session PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(metaflux_runtime_session PUBLIC cxx_std_20)
set_target_properties(metaflux_runtime_session PROPERTIES EXPORT_NAME RuntimeSession)
target_link_libraries(metaflux_runtime_session PUBLIC MetaFlux::BackendPluginApi MetaFlux::SharedDeviceLayout)
metaflux_configure_target(metaflux_runtime_session CXX)
metaflux_register_component_graph_entry(metaflux_runtime_session runtime.session l07-runtime-session CXX)
if(BUILD_TESTING AND METAFLUX_BUILD_TESTS AND METAFLUX_BUILD_COMPILER)
  add_subdirectory(tests)
endif()
install(TARGETS metaflux_runtime_session EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT Runtime)

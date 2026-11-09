foreach(kind IN ITEMS valid wrong missing)
  add_library(metaflux_plugin_fixture_${kind} MODULE backend_fixture.c)
  target_link_libraries(metaflux_plugin_fixture_${kind} PRIVATE MetaFlux::BackendPluginApi)
  metaflux_configure_target(metaflux_plugin_fixture_${kind} C)
endforeach()
target_compile_definitions(metaflux_plugin_fixture_wrong PRIVATE FIXTURE_VERSION=99)
target_compile_definitions(metaflux_plugin_fixture_missing PRIVATE FIXTURE_MISSING_SYMBOL=1)
add_executable(metaflux_plugin_loader_test plugin_loader.cpp)
add_library(metaflux_static_plugin_fixture STATIC backend_fixture.c)
target_link_libraries(metaflux_static_plugin_fixture PRIVATE MetaFlux::BackendPluginApi)
metaflux_configure_target(metaflux_static_plugin_fixture C)
target_link_libraries(metaflux_plugin_loader_test PRIVATE MetaFlux::RuntimePluginLoader metaflux_static_plugin_fixture)
add_dependencies(metaflux_plugin_loader_test metaflux_plugin_fixture_valid metaflux_plugin_fixture_wrong metaflux_plugin_fixture_missing)
metaflux_configure_target(metaflux_plugin_loader_test CXX)
add_test(NAME metaflux.architecture-integration.plugin-loader COMMAND metaflux_plugin_loader_test
  $<TARGET_FILE:metaflux_plugin_fixture_valid>
  $<TARGET_FILE:metaflux_plugin_fixture_wrong>
  $<TARGET_FILE:metaflux_plugin_fixture_missing>)
add_test(NAME metaflux.architecture-integration.plugin-sdk
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/sdk.py")
set_tests_properties(metaflux.architecture-integration.plugin-sdk PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)

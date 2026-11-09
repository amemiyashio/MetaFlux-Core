add_library(metaflux_runtime_execution STATIC src/execution.c src/dispatch_queue.c src/measurement.c)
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
if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_runtime_execution_test tests/execution_test.c)
  target_link_libraries(metaflux_runtime_execution_test PRIVATE MetaFlux::RuntimeExecution)
  metaflux_configure_target(metaflux_runtime_execution_test C)
  add_test(NAME metaflux.architecture-integration.runtime-binding COMMAND metaflux_runtime_execution_test)
  add_executable(metaflux_runtime_queue_test tests/queue_test.c)
  target_link_libraries(metaflux_runtime_queue_test PRIVATE MetaFlux::RuntimeExecution)
  metaflux_configure_target(metaflux_runtime_queue_test C)
  add_test(NAME metaflux.execution-queue.lifecycle COMMAND metaflux_runtime_queue_test)
  set_tests_properties(metaflux.execution-queue.lifecycle PROPERTIES
    ENVIRONMENT "MF_REPO_MEMORY_TIMING=1;MF_METAFLUX_ASYNC=0")
endif()

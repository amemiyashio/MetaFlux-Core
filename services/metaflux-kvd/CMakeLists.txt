add_library(
  metaflux_kvd_runtime STATIC
  src/kvd_engine.cpp
  src/kvd_http.cpp
)
add_library(MetaFlux::KvdRuntime ALIAS metaflux_kvd_runtime)

set_target_properties(
  metaflux_kvd_runtime
  PROPERTIES
    EXPORT_NAME KvdRuntime
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_kvd_runtime
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
)
target_link_libraries(
  metaflux_kvd_runtime
  PUBLIC
    MetaFlux::KvTierContract
    MetaFlux::TransportKvStore
    MetaFlux::TransportBlockIo
)

metaflux_configure_target(metaflux_kvd_runtime CXX)
metaflux_register_component_graph_entry(
  metaflux_kvd_runtime
  services.metaflux-kvd.runtime
  l10-service
  CXX
)

add_executable(metaflux_kvd main.cpp)
set_target_properties(
  metaflux_kvd
  PROPERTIES
    OUTPUT_NAME metaflux-kvd
)
target_link_libraries(
  metaflux_kvd
  PRIVATE MetaFlux::KvdRuntime
)
metaflux_configure_target(metaflux_kvd CXX)
metaflux_register_component_graph_entry(
  metaflux_kvd
  services.metaflux-kvd
  l10-service
  CXX
)

install(
  TARGETS metaflux_kvd
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Daemon
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_kvd_persist_test tests/kvd_test.cpp)
  target_link_libraries(
    metaflux_kvd_persist_test
    PRIVATE MetaFlux::KvdRuntime
  )
  metaflux_configure_target(metaflux_kvd_persist_test CXX)
  add_test(
    NAME metaflux.integration.kvd-persist
    COMMAND metaflux_kvd_persist_test
  )
  set_tests_properties(
    metaflux.integration.kvd-persist
    PROPERTIES LABELS "integration;service;nvme;check:kvnvme-persist" TIMEOUT 60
  )

  find_package(Threads REQUIRED)
  add_executable(metaflux_kvd_http_test tests/kvd_http_test.cpp)
  target_link_libraries(
    metaflux_kvd_http_test
    PRIVATE MetaFlux::KvdRuntime Threads::Threads
  )
  metaflux_configure_target(metaflux_kvd_http_test CXX)
  add_test(
    NAME metaflux.integration.kvd-http-proxy
    COMMAND metaflux_kvd_http_test
  )
  set_tests_properties(
    metaflux.integration.kvd-http-proxy
    PROPERTIES LABELS "integration;service;nvme;check:kvnvme-http-proxy" TIMEOUT 60
  )
endif()

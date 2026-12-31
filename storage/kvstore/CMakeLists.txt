find_package(Threads REQUIRED)

add_library(
  metaflux_transport_kvstore STATIC
  src/kvstore.c
  src/kv_pager.c
  src/kv_sparse_router.c
  src/moe_tier.c
)
add_library(MetaFlux::TransportKvStore ALIAS metaflux_transport_kvstore)
add_library(MetaFlux::StorageKvStore ALIAS metaflux_transport_kvstore)

set_target_properties(
  metaflux_transport_kvstore
  PROPERTIES
    EXPORT_NAME TransportKvStore
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_transport_kvstore
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_transport_kvstore
  PUBLIC
    MetaFlux::ContractsStorage
    MetaFlux::StorageBlockIo
  PRIVATE
    Threads::Threads
)

metaflux_configure_target(metaflux_transport_kvstore C)
metaflux_register_component_graph_entry(
  metaflux_transport_kvstore
  transports.kvstore
  execution-host
  C
)

install(
  TARGETS metaflux_transport_kvstore
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_kvstore_test tests/kvstore_test.c)
  target_link_libraries(
    metaflux_kvstore_test
    PRIVATE MetaFlux::TransportKvStore
  )
  metaflux_configure_target(metaflux_kvstore_test C)
  add_test(
    NAME metaflux.transport.kvstore.unit
    COMMAND metaflux_kvstore_test
  )
  set_tests_properties(
    metaflux.transport.kvstore.unit
    PROPERTIES LABELS "transport;unit;nvme;check:transport-kvstore" TIMEOUT 60
  )

  add_executable(metaflux_kv_pager_test tests/kv_pager_test.c)
  target_link_libraries(
    metaflux_kv_pager_test
    PRIVATE MetaFlux::TransportKvStore
  )
  metaflux_configure_target(metaflux_kv_pager_test C)
  add_test(
    NAME metaflux.transport.kv-pager.unit
    COMMAND metaflux_kv_pager_test
  )
  set_tests_properties(
    metaflux.transport.kv-pager.unit
    PROPERTIES LABELS "transport;unit;nvme;check:transport-kv-pager" TIMEOUT 60
  )

  add_executable(metaflux_kv_sparse_router_test tests/kv_sparse_router_test.c)
  target_link_libraries(
    metaflux_kv_sparse_router_test
    PRIVATE MetaFlux::TransportKvStore
  )
  metaflux_configure_target(metaflux_kv_sparse_router_test C)
  add_test(
    NAME metaflux.transport.kv-sparse-router.unit
    COMMAND metaflux_kv_sparse_router_test
  )
  set_tests_properties(
    metaflux.transport.kv-sparse-router.unit
    PROPERTIES LABELS "transport;unit;nvme;check:transport-kv-sparse-router" TIMEOUT 60
  )

  add_executable(metaflux_moe_tier_test tests/moe_tier_test.c)
  target_link_libraries(
    metaflux_moe_tier_test
    PRIVATE MetaFlux::TransportKvStore
  )
  metaflux_configure_target(metaflux_moe_tier_test C)
  add_test(
    NAME metaflux.transport.moe-tier.unit
    COMMAND metaflux_moe_tier_test
  )
  set_tests_properties(
    metaflux.transport.moe-tier.unit
    PROPERTIES LABELS "transport;unit;nvme;check:transport-moe-tier" TIMEOUT 60
  )
endif()

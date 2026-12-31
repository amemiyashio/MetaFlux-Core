add_library(
  metaflux_transport_blockio STATIC
  src/nvme_probe.c
  src/nvme_calibrate.c
  src/nvme_analyzer.c
  src/nvme_profile_cache.c
  src/blockio_uring.c
)
add_library(MetaFlux::TransportBlockIo ALIAS metaflux_transport_blockio)
add_library(MetaFlux::StorageBlockIo ALIAS metaflux_transport_blockio)

set_target_properties(
  metaflux_transport_blockio
  PROPERTIES
    EXPORT_NAME TransportBlockIo
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_transport_blockio
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_transport_blockio
  PUBLIC
    MetaFlux::ContractsStorage
  PRIVATE
    MetaFlux::OsAsyncIo
)

metaflux_configure_target(metaflux_transport_blockio C)
metaflux_register_component_graph_entry(
  metaflux_transport_blockio
  transports.blockio
  execution-host
  C
)

install(
  TARGETS metaflux_transport_blockio
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

add_executable(metaflux_nvme_ctl tools/metaflux_nvme_ctl.c)
set_target_properties(
  metaflux_nvme_ctl
  PROPERTIES
    OUTPUT_NAME metaflux-nvme-ctl
)
target_link_libraries(
  metaflux_nvme_ctl
  PRIVATE MetaFlux::TransportBlockIo
)
metaflux_configure_target(metaflux_nvme_ctl C)
metaflux_register_component_graph_entry(
  metaflux_nvme_ctl
  transports.blockio.ctl
  execution-host
  C
)

install(
  TARGETS metaflux_nvme_ctl
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Daemon
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_nvme_selfcheck_test tests/nvme_selfcheck_test.c)
  target_link_libraries(
    metaflux_nvme_selfcheck_test
    PRIVATE MetaFlux::TransportBlockIo MetaFlux::OsLinuxUring
  )
  metaflux_configure_target(metaflux_nvme_selfcheck_test C)
  add_test(
    NAME metaflux.transport.nvme-selfcheck.unit
    COMMAND metaflux_nvme_selfcheck_test
  )
  set_tests_properties(
    metaflux.transport.nvme-selfcheck.unit
    PROPERTIES LABELS "transport;unit;nvme;check:nvme-selfcheck" TIMEOUT 60
  )

  add_executable(metaflux_blockio_test tests/blockio_test.c)
  target_link_libraries(
    metaflux_blockio_test
    PRIVATE MetaFlux::TransportBlockIo MetaFlux::OsLinuxUring
  )
  metaflux_configure_target(metaflux_blockio_test C)
  add_test(
    NAME metaflux.transport.blockio.unit
    COMMAND metaflux_blockio_test
  )
  set_tests_properties(
    metaflux.transport.blockio.unit
    PROPERTIES LABELS "transport;unit;nvme;check:transport-blockio" TIMEOUT 60
  )
endif()

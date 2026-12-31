add_library(
  metaflux_os_linux_uring STATIC
  src/linux_uring.c
  src/linux_block_sysfs.c
)
add_library(MetaFlux::OsLinuxUring ALIAS metaflux_os_linux_uring)
add_library(MetaFlux::OsAsyncIo ALIAS metaflux_os_linux_uring)

set_target_properties(
  metaflux_os_linux_uring
  PROPERTIES
    EXPORT_NAME OsLinuxUring
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_os_linux_uring
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/os/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

metaflux_configure_target(metaflux_os_linux_uring C)
metaflux_register_component_graph_entry(
  metaflux_os_linux_uring
  os.linux.uring
  execution-host
  C
)

install(
  TARGETS metaflux_os_linux_uring
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_os_linux_uring_test tests/linux_uring_test.c)
  target_link_libraries(metaflux_os_linux_uring_test PRIVATE MetaFlux::OsLinuxUring)
  metaflux_configure_target(metaflux_os_linux_uring_test C)
  add_test(
    NAME metaflux.os.linux.uring.unit
    COMMAND metaflux_os_linux_uring_test
  )
  set_tests_properties(
    metaflux.os.linux.uring.unit
    PROPERTIES LABELS "os;unit;linux-uring;check:os-linux-uring" TIMEOUT 60
  )
endif()

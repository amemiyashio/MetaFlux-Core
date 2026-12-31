find_package(Threads REQUIRED)

add_library(
  metaflux_os_linux_privilege STATIC
  src/privilege.c
)
add_library(MetaFlux::OsLinuxPrivilege ALIAS metaflux_os_linux_privilege)
add_library(MetaFlux::OsPrivilege ALIAS metaflux_os_linux_privilege)

set_target_properties(
  metaflux_os_linux_privilege
  PROPERTIES
    EXPORT_NAME OsLinuxPrivilege
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_os_linux_privilege
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/os/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_os_linux_privilege
  PRIVATE Threads::Threads
)

metaflux_configure_target(metaflux_os_linux_privilege C)
metaflux_register_component_graph_entry(
  metaflux_os_linux_privilege
  os.linux.privilege
  execution-host
  C
)

install(
  TARGETS metaflux_os_linux_privilege
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

add_executable(metaflux_linux_priv_helper tools/metaflux_linux_priv_helper.c)
set_target_properties(
  metaflux_linux_priv_helper
  PROPERTIES
    OUTPUT_NAME metaflux-linux-priv-helper
)
metaflux_configure_target(metaflux_linux_priv_helper C)
metaflux_register_component_graph_entry(
  metaflux_linux_priv_helper
  os.linux.privilege.helper
  execution-host
  C
)

add_executable(metaflux_linux_priv_ctl tools/metaflux_linux_priv_ctl.c)
set_target_properties(
  metaflux_linux_priv_ctl
  PROPERTIES
    OUTPUT_NAME metaflux-priv
)
target_link_libraries(
  metaflux_linux_priv_ctl
  PRIVATE MetaFlux::OsLinuxPrivilege Threads::Threads
)
metaflux_configure_target(metaflux_linux_priv_ctl C)
metaflux_register_component_graph_entry(
  metaflux_linux_priv_ctl
  os.linux.privilege.ctl
  execution-host
  C
)

install(
  TARGETS metaflux_linux_priv_helper
  RUNTIME DESTINATION "${CMAKE_INSTALL_LIBEXECDIR}/metaflux"
  COMPONENT Daemon
)
install(
  TARGETS metaflux_linux_priv_ctl
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Daemon
)
install(
  FILES "${PROJECT_SOURCE_DIR}/packaging/common/99-metaflux-linux-gpu.rules"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/udev/rules.d"
  COMPONENT Daemon
)
install(
  FILES "${PROJECT_SOURCE_DIR}/packaging/common/org.metaflux.linux-privilege.policy"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/polkit-1/actions"
  COMPONENT Daemon
)
install(
  FILES
    "${PROJECT_SOURCE_DIR}/packaging/common/metaflux-linux-priv.tmpfiles"
    "${PROJECT_SOURCE_DIR}/packaging/common/metaflux-linux-priv.sudoers.example"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/metaflux"
  COMPONENT Daemon
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_os_linux_privilege_test tests/privilege_test.c)
  target_link_libraries(
    metaflux_os_linux_privilege_test
    PRIVATE MetaFlux::OsLinuxPrivilege Threads::Threads
  )
  metaflux_configure_target(metaflux_os_linux_privilege_test C)
  add_test(
    NAME metaflux.os.linux.privilege.unit
    COMMAND metaflux_os_linux_privilege_test "$<TARGET_FILE:metaflux_linux_priv_helper>"
  )
  set_tests_properties(
    metaflux.os.linux.privilege.unit
    PROPERTIES LABELS "os;unit;linux-privilege" TIMEOUT 60
  )
endif()

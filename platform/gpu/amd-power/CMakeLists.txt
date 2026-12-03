find_package(Threads REQUIRED)

add_library(
  metaflux_platform_amd_power STATIC
  src/amd_power_profiles.c
  src/amd_power_config.c
  src/amd_power_sysfs.c
)
add_library(MetaFlux::AmdPower ALIAS metaflux_platform_amd_power)

set_target_properties(
  metaflux_platform_amd_power
  PROPERTIES
    EXPORT_NAME AmdPower
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_platform_amd_power
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_platform_amd_power
  PUBLIC MetaFlux::BackendPluginApi
  PRIVATE Threads::Threads
)

metaflux_configure_target(metaflux_platform_amd_power C)
metaflux_register_component_graph_entry(
  metaflux_platform_amd_power
  platform.gpu.amd-power
  execution-host
  C
)

install(
  TARGETS metaflux_platform_amd_power
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

add_executable(metaflux_power_helper tools/metaflux_power_helper.c)
set_target_properties(
  metaflux_power_helper
  PROPERTIES
    OUTPUT_NAME metaflux-power-helper
)
metaflux_configure_target(metaflux_power_helper C)
metaflux_register_component_graph_entry(
  metaflux_power_helper
  platform.gpu.amd-power.helper
  execution-host
  C
)

add_executable(metaflux_power_ctl tools/metaflux_power_ctl.c)
set_target_properties(
  metaflux_power_ctl
  PROPERTIES
    OUTPUT_NAME metaflux-power-ctl
)
target_link_libraries(
  metaflux_power_ctl
  PRIVATE MetaFlux::AmdPower Threads::Threads
)
metaflux_configure_target(metaflux_power_ctl C)
metaflux_register_component_graph_entry(
  metaflux_power_ctl
  platform.gpu.amd-power.ctl
  execution-host
  C
)

install(
  TARGETS metaflux_power_helper
  RUNTIME DESTINATION "${CMAKE_INSTALL_LIBEXECDIR}/metaflux"
  COMPONENT Daemon
)
install(
  TARGETS metaflux_power_ctl
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Daemon
)
install(
  FILES "${PROJECT_SOURCE_DIR}/packaging/common/99-metaflux-amdgpu-power.rules"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/udev/rules.d"
  COMPONENT Daemon
)
install(
  FILES "${PROJECT_SOURCE_DIR}/packaging/common/org.metaflux.power.policy"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/polkit-1/actions"
  COMPONENT Daemon
)
install(
  FILES
    "${PROJECT_SOURCE_DIR}/packaging/common/metaflux-power.tmpfiles"
    "${PROJECT_SOURCE_DIR}/packaging/common/metaflux-power.sudoers.example"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/metaflux"
  COMPONENT Daemon
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_platform_amd_power_test tests/amd_power_test.c)
  target_link_libraries(
    metaflux_platform_amd_power_test
    PRIVATE MetaFlux::AmdPower Threads::Threads
  )
  metaflux_configure_target(metaflux_platform_amd_power_test C)
  add_test(
    NAME metaflux.platform.amd-power.unit
    COMMAND metaflux_platform_amd_power_test "$<TARGET_FILE:metaflux_power_helper>"
  )
  set_tests_properties(
    metaflux.platform.amd-power.unit
    PROPERTIES LABELS "platform;unit;amd-power" TIMEOUT 60
  )
endif()

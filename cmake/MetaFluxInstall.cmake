include(CMakePackageConfigHelpers)

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/MetaFluxConfig.cmake.in"
  "${CMAKE_BINARY_DIR}/MetaFluxConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MetaFlux"
)

write_basic_package_version_file(
  "${CMAKE_BINARY_DIR}/MetaFluxConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMinorVersion
)

install(
  EXPORT MetaFluxRuntimeTargets
  FILE MetaFluxRuntimeTargets.cmake
  NAMESPACE MetaFlux::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MetaFlux"
  COMPONENT Runtime
)

if(TARGET metaflux_execution_amd_kfd_core)
  install(
    EXPORT MetaFluxKfdTargets
    FILE MetaFluxKfdTargets.cmake
    NAMESPACE MetaFlux::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MetaFlux"
    COMPONENT KfdExecution
  )
endif()

if(TARGET metaflux_compute_amd_rdna3_dispatch)
  install(
    EXPORT MetaFluxRdna3Targets
    FILE MetaFluxRdna3Targets.cmake
    NAMESPACE MetaFlux::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MetaFlux"
    COMPONENT Rdna3Compute
  )
endif()

install(
  FILES
    "${CMAKE_BINARY_DIR}/MetaFluxConfig.cmake"
    "${CMAKE_BINARY_DIR}/MetaFluxConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MetaFlux"
  COMPONENT Runtime
)

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)

if(
  NOT TARGET metaflux_compiler_ptx
  OR NOT TARGET metaflux_compiler_cpu
  OR NOT TARGET metaflux_execution_cpu
)
  message(
    FATAL_ERROR
      "metafluxd requires the PTX frontend, CPU backend compiler, and CPU backend runtime"
  )
endif()

add_executable(
  metafluxd
  src/compiler_worker_client.cpp
  src/compiler_worker_process.cpp
  src/compiler_worker_protocol.cpp
  src/execution.cpp
  src/main.cpp
  src/server.cpp
  src/vulkan_execution.cpp
  src/amdgpu_rdna3_kfd_direct_execution.cpp
)
target_compile_definitions(
  metafluxd
  PRIVATE "METAFLUX_PROJECT_VERSION=\"${PROJECT_VERSION}\""
)

option(
  METAFLUX_DAEMON_VULKAN_EXECUTION
  "Route lowered daemon kernels to a Vulkan compute device"
  OFF
)
if(METAFLUX_DAEMON_VULKAN_EXECUTION)
  if(NOT METAFLUX_BUILD_VULKAN_BACKEND OR NOT METAFLUX_VULKAN_SDK_DIR)
    message(
      FATAL_ERROR
        "METAFLUX_DAEMON_VULKAN_EXECUTION requires METAFLUX_BUILD_VULKAN_BACKEND and METAFLUX_VULKAN_SDK_DIR"
    )
  endif()
  target_link_libraries(metafluxd PRIVATE MetaFlux::CompilerVulkan MetaFlux::ExecutionVulkan)
  target_include_directories(
    metafluxd
    PRIVATE "${PROJECT_SOURCE_DIR}/execution/vulkan/src"
            "${METAFLUX_VULKAN_SDK_DIR}/include"
  )
  target_compile_definitions(metafluxd PRIVATE METAFLUX_DAEMON_VULKAN_EXECUTION=1)
endif()

option(
  METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION
  "Route daemon kernels to an AMD GPU RDNA3 compute device over /dev/kfd direct driver"
  ON
)
if(METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION)
  if(TARGET MetaFlux::ExecutionAmdKfd)
    target_link_libraries(metafluxd PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels)
    target_compile_definitions(metafluxd PRIVATE METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION=1)
  endif()
endif()

target_link_libraries(
  metafluxd
  PRIVATE
    MetaFlux::RuntimeCore
    MetaFlux::CompilerCore
    MetaFlux::ClientFastpath
    MetaFlux::CompilerPtx
    MetaFlux::CompilerCpu
    MetaFlux::ExecutionCpu
    Threads::Threads
    ZLIB::ZLIB
)
target_include_directories(
  metafluxd
  PRIVATE "${PROJECT_SOURCE_DIR}/transports/cdev/worker/include"
)
if(TARGET MetaFlux::TransportCdevWorker)
  target_link_libraries(metafluxd PRIVATE MetaFlux::TransportCdevWorker)
  target_compile_definitions(metafluxd PRIVATE METAFLUX_DAEMON_CDEV_BACKEND=1)
endif()
# Keep zlib/libstdcxx discoverable under env-cleared live/root helpers that
# invoke the build-tree daemon without the ambient Nix shell PATH/LD path.
get_filename_component(_metafluxd_zlib_dir "${ZLIB_LIBRARY}" DIRECTORY)
set(_metafluxd_extra_rpath "")
if(METAFLUX_DAEMON_VULKAN_EXECUTION)
  set(_metafluxd_extra_rpath "${METAFLUX_VULKAN_SDK_DIR}/lib;")
endif()
set_target_properties(
  metafluxd
  PROPERTIES
    BUILD_RPATH "${_metafluxd_extra_rpath}${_metafluxd_zlib_dir};$ORIGIN;$ORIGIN/../lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
)
metaflux_configure_target(metafluxd CXX)
metaflux_register_component_graph_entry(
  metafluxd
  services.metafluxd
  daemon
  CXX
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

install(
  TARGETS metafluxd
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT Daemon
)
install(
  FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/../../packaging/common/metafluxd.service"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../packaging/common/metafluxd.socket"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/systemd/system"
  COMPONENT Daemon
)
install(
  FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../packaging/common/metaflux.sysusers"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/sysusers.d"
  RENAME metaflux.conf
  COMPONENT Daemon
)
install(
  FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../packaging/common/metaflux.tmpfiles"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/tmpfiles.d"
  RENAME metaflux.conf
  COMPONENT Daemon
)
install(
  FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../packaging/common/70-metaflux.rules"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/udev/rules.d"
  COMPONENT Daemon
)
install(
  FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../packaging/common/vendor-libraries.conf.example"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/metaflux"
  COMPONENT Daemon
)

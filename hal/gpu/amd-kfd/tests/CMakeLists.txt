find_package(Threads REQUIRED)

add_executable(metaflux_execution_amd_kfd_test test_amdgpu_rdna3_kfd_direct.cpp)
add_executable(metaflux_execution_modules_test "${PROJECT_SOURCE_DIR}/tests/architecture/execution_modules.cpp")
target_include_directories(metaflux_execution_modules_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(metaflux_execution_modules_test PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::RuntimeExecution)
metaflux_configure_target(metaflux_execution_modules_test CXX)
add_test(NAME metaflux.execution-sharing.modules COMMAND metaflux_execution_modules_test)
set_tests_properties(metaflux.execution-sharing.modules PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 120)
target_link_libraries(
  metaflux_execution_amd_kfd_test
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels
)
metaflux_configure_target(metaflux_execution_amd_kfd_test CXX)

add_test(NAME metaflux.execution.amd.kfd COMMAND metaflux_execution_amd_kfd_test)
set_tests_properties(
  metaflux.execution.amd.kfd
  PROPERTIES LABELS "unit;backend;amdgpu_rdna3_kfd_direct" SKIP_RETURN_CODE 77
)

add_executable(
  metaflux_kfd_driver_repair_native_test
  "${PROJECT_SOURCE_DIR}/tests/architecture/worker_lifetime.cpp"
)
target_include_directories(
  metaflux_kfd_driver_repair_native_test
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/compute/engines/amd-rdna3/tests"
    "${PROJECT_SOURCE_DIR}/services/metafluxd/src"
    "${PROJECT_SOURCE_DIR}/compiler/ir/include"
    "${PROJECT_SOURCE_DIR}/runtime/core/include"
    "${PROJECT_SOURCE_DIR}/runtime/client/fastpath/include"
    ${HSA_HEADER_DIR}
)
target_compile_definitions(
  metaflux_kfd_driver_repair_native_test
  PRIVATE
    METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION=1
)
target_link_libraries(
  metaflux_kfd_driver_repair_native_test
  PRIVATE MetaFlux::ComputeAmdRdna3Worker MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels Threads::Threads MetaFlux::CompilerCore MetaFlux::RuntimeCore MetaFlux::ClientFastpath
)
metaflux_configure_target(metaflux_kfd_driver_repair_native_test CXX)

add_test(NAME metaflux.kfd-driver-repair.native COMMAND metaflux_kfd_driver_repair_native_test)
set_tests_properties(
  metaflux.kfd-driver-repair.native
  PROPERTIES
    LABELS "check:kfd-driver-repair;backend;amdgpu_rdna3_kfd_direct"
    RESOURCE_LOCK "metaflux-gfx1103"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

add_test(NAME metaflux.execution-sharing.worker COMMAND metaflux_kfd_driver_repair_native_test)
set_tests_properties(metaflux.execution-sharing.worker PROPERTIES
  RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 600)

add_executable(metaflux_platform_amd_kfd_plugin_test test_amd_kfd_plugin.cpp)
target_link_libraries(
  metaflux_platform_amd_kfd_plugin_test
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::ComputeAmdRdna3Kernels MetaFlux::BackendPluginApi Threads::Threads dl
)
metaflux_configure_target(metaflux_platform_amd_kfd_plugin_test CXX)
add_test(
  NAME metaflux.platform.amd-kfd.plugin
  COMMAND metaflux_platform_amd_kfd_plugin_test $<TARGET_FILE:metaflux_execution_amd_kfd_plugin>
)
set_tests_properties(
  metaflux.platform.amd-kfd.plugin
  PROPERTIES
    LABELS "unit;platform;plugin;amdgpu_rdna3_kfd_direct"
    RESOURCE_LOCK "metaflux-gfx1103"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)

add_executable(metaflux_backend_amdgpu_rdna3_kfd_direct_test test_amdgpu_rdna3_kfd_direct.cpp)
target_link_libraries(
  metaflux_backend_amdgpu_rdna3_kfd_direct_test
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend
)
metaflux_configure_target(metaflux_backend_amdgpu_rdna3_kfd_direct_test CXX)

add_test(NAME metaflux.backend.amdgpu_rdna3_kfd_direct.runtime COMMAND metaflux_backend_amdgpu_rdna3_kfd_direct_test)
set_tests_properties(
  metaflux.backend.amdgpu_rdna3_kfd_direct.runtime
  PROPERTIES LABELS "unit;backend;amdgpu_rdna3_kfd_direct" SKIP_RETURN_CODE 77
)

add_executable(
  metaflux_kfd_driver_repair_native_test
  test_kfd_driver_repair.cpp
  "${PROJECT_SOURCE_DIR}/services/metafluxd/src/amdgpu_rdna3_kfd_direct_execution.cpp"
)
target_include_directories(
  metaflux_kfd_driver_repair_native_test
  PRIVATE
    "${PROJECT_SOURCE_DIR}/services/metafluxd/src"
    "${PROJECT_SOURCE_DIR}/compiler/core/include"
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
  PRIVATE MetaFlux::AmdgpuRdna3KfdDirectBackend Threads::Threads MetaFlux::CompilerCore MetaFlux::RuntimeCore MetaFlux::ClientFastpath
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

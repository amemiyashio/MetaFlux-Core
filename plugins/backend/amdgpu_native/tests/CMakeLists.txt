add_executable(metaflux_amdgpu_native_test test_amdgpu_native.cpp)
target_link_libraries(
  metaflux_amdgpu_native_test
  PRIVATE MetaFlux::AmdgpuNativeBackend
)
metaflux_configure_target(metaflux_amdgpu_native_test CXX)

add_test(NAME metaflux.backend.amdgpu_native.runtime COMMAND metaflux_amdgpu_native_test)
set_tests_properties(
  metaflux.backend.amdgpu_native.runtime
  PROPERTIES LABELS "unit;backend;amdgpu_native" SKIP_RETURN_CODE 77
)

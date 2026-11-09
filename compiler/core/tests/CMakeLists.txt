find_package(Threads REQUIRED)

if(METAFLUX_BUILD_CUDA_PTX_FRONTEND)
  add_executable(metaflux_compute_semantics_test "${PROJECT_SOURCE_DIR}/tests/architecture/compute_semantics.cpp")
  target_link_libraries(metaflux_compute_semantics_test PRIVATE
    MetaFlux::CompilerCore MetaFlux::CompilerPtx MetaFlux::ComputeDispatch)
  if(METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND)
    target_compile_definitions(metaflux_compute_semantics_test PRIVATE METAFLUX_TEST_NATIVE_COMPUTE=1)
    target_link_libraries(metaflux_compute_semantics_test PRIVATE MetaFlux::ComputeAmdRdna3Worker MetaFlux::ExecutionAmdKfd)
    add_test(NAME metaflux.compute-routing.compiler-native COMMAND metaflux_compute_semantics_test --native)
    set_tests_properties(metaflux.compute-routing.compiler-native PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 120)
  endif()
  if(METAFLUX_BUILD_DAEMON)
    target_compile_definitions(metaflux_compute_semantics_test PRIVATE METAFLUX_TEST_RUNTIME_SESSION=1)
    target_link_libraries(metaflux_compute_semantics_test PRIVATE MetaFlux::RuntimeSession)
    if(TARGET MetaFlux::RuntimeAssembly)
      target_compile_definitions(metaflux_compute_semantics_test PRIVATE METAFLUX_TEST_RUNTIME_ASSEMBLY=1)
      target_link_libraries(metaflux_compute_semantics_test PRIVATE MetaFlux::RuntimeAssembly)
    endif()
    add_test(NAME metaflux.architecture-integration.session-cpu COMMAND metaflux_compute_semantics_test --session-cpu)
    if(METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION AND METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND)
      add_test(NAME metaflux.architecture-integration.session-amd COMMAND metaflux_compute_semantics_test --session-amd)
      set_tests_properties(metaflux.architecture-integration.session-amd PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 120)
    endif()
    if(METAFLUX_DAEMON_VULKAN_EXECUTION)
      add_test(NAME metaflux.architecture-integration.session-vulkan COMMAND metaflux_compute_semantics_test --session-vulkan)
      set_tests_properties(metaflux.architecture-integration.session-vulkan PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 120)
    endif()
  endif()
  metaflux_configure_target(metaflux_compute_semantics_test CXX)
  add_test(NAME metaflux.architecture-integration.compiler-semantics COMMAND metaflux_compute_semantics_test)
endif()

add_executable(metaflux_compiler_core_test compiler_core_test.cpp)
target_link_libraries(metaflux_compiler_core_test PRIVATE MetaFlux::CompilerCore)
metaflux_configure_target(metaflux_compiler_core_test CXX)
add_test(NAME metaflux.unit.compiler-core COMMAND metaflux_compiler_core_test)
set_tests_properties(metaflux.unit.compiler-core PROPERTIES LABELS "unit;compiler")

add_executable(metaflux_artifact_cache_test artifact_cache_test.cpp)
target_link_libraries(
  metaflux_artifact_cache_test
  PRIVATE MetaFlux::CompilerCore Threads::Threads
)
metaflux_configure_target(metaflux_artifact_cache_test CXX)
add_test(NAME metaflux.unit.artifact-cache COMMAND metaflux_artifact_cache_test)
set_tests_properties(
  metaflux.unit.artifact-cache
  PROPERTIES LABELS "unit;compiler;cache"
)

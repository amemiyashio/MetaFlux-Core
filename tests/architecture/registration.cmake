# Keep one CMake directory scope for cross-component qualification: include()
# preserves existing source paths, executable locations and test working dirs.

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_test(
    NAME metaflux.architecture.pytorch-readiness
    COMMAND "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/../tools/check-pytorch-cuda-readiness.py"
      "${PROJECT_SOURCE_DIR}"
  )
  add_test(
    NAME metaflux.architecture.pytorch-readiness-selftest
    COMMAND "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/architecture/test-check-pytorch-cuda-readiness.py"
  )
  set_tests_properties(metaflux.architecture.pytorch-readiness
    metaflux.architecture.pytorch-readiness-selftest PROPERTIES LABELS "architecture;compatibility")

  # The harness is specified by its CLI and data contracts and tested
  # from the repository root so imports resolve exactly as they do in agentctl.
  foreach(test_name IN ITEMS
      repo_tests.repo_project.repo_test_contracts
      repo_tests.repo_project.repo_test_plan
      repo_tests.repo_adapters.repo_test_contracts
      repo_tests.repo_adapters.repo_test_runtime
      repo_tests.repo_core.repo_test_challenge
      repo_tests.repo_core.repo_test_policy
      repo_tests.repo_core.repo_test_checks
      repo_tests.repo_core.repo_test_publish
      repo_tests.repo_core.repo_test_schemas
      repo_tests.repo_core.repo_test_scheduler
      repo_tests.repo_core.repo_test_recursive
      repo_tests.repo_core.repo_test_write_boundary
      repo_tests.repo_project.repo_test_namespace
      repo_tests.repo_entry.repo_test_agentctl
      repo_tests.repo_entry.repo_test_admission)
    string(REPLACE "." "-" test_slug "agent.${test_name}")
    add_test(
      NAME "metaflux.harness.${test_slug}"
      COMMAND "${Python3_EXECUTABLE}" -B -m unittest "${test_name}"
    )
    set_tests_properties("metaflux.harness.${test_slug}"
      PROPERTIES ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/.agent" LABELS "harness" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  endforeach()

  add_test(
    NAME metaflux.performance-contracts
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest
      repo_tests.repo_core.repo_test_measurements.RepoPerformanceContractsTests
      repo_tests.repo_core.repo_test_measurements.RepoComputeThroughputAcceptanceTests
  )
  set_tests_properties(metaflux.performance-contracts
    PROPERTIES ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/.agent" LABELS "harness;check:performance-contracts" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

  if(NOT EXISTS "${CMAKE_BINARY_DIR}/metaflux-component-graph.json")
    message(FATAL_ERROR "MetaFlux component graph is missing from the build tree")
  endif()
  add_test(
    NAME metaflux.architecture.component-graph
    COMMAND
      "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../tools/check-component-graph.py"
      "${CMAKE_BINARY_DIR}/metaflux-component-graph.json"
  )
  set_tests_properties(metaflux.architecture.component-graph PROPERTIES LABELS "architecture")

  add_test(
    NAME metaflux.architecture.reference-catalog
    COMMAND
      "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/../references/tools/reference.py"
      --root "${PROJECT_SOURCE_DIR}" verify
  )
  set_tests_properties(metaflux.architecture.reference-catalog
    PROPERTIES LABELS "architecture;reference")
  add_test(
    NAME metaflux.architecture.reference-catalog-selftest
    COMMAND
      "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/../references/tools/test_reference.py"
  )
  set_tests_properties(metaflux.architecture.reference-catalog-selftest
    PROPERTIES LABELS "architecture;reference;unit")

  add_test(
    NAME metaflux.architecture.agent-diagnostics-selftest
    COMMAND
      "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/architecture/test-agent-diagnostics.py"
  )
  set_tests_properties(metaflux.architecture.agent-diagnostics-selftest PROPERTIES LABELS "architecture")

  if(
    TARGET metaflux_runtime_plugin_loader
    AND TARGET metaflux_execution_passthrough_plugin
    AND TARGET metaflux_mock_cuda_driver
  )
    add_executable(metaflux_passthrough_plugin_test architecture/passthrough_plugin.cpp)
    add_dependencies(
      metaflux_passthrough_plugin_test
      metaflux_execution_passthrough_plugin
      metaflux_mock_cuda_driver
    )
    target_link_libraries(
      metaflux_passthrough_plugin_test
      PRIVATE MetaFlux::RuntimePluginLoader ${CMAKE_DL_LIBS}
    )
    metaflux_configure_target(metaflux_passthrough_plugin_test CXX)
    add_test(
      NAME metaflux.architecture-integration.passthrough-plugin
      COMMAND
        metaflux_passthrough_plugin_test
        $<TARGET_FILE:metaflux_execution_passthrough_plugin>
        $<TARGET_FILE:metaflux_mock_cuda_driver>
    )
    set_tests_properties(
      metaflux.architecture-integration.passthrough-plugin
      PROPERTIES LABELS "architecture;backend;plugin"
    )
  endif()

  if(
    TARGET metaflux_runtime_assembly
    AND TARGET metaflux_execution_passthrough_plugin
    AND TARGET metaflux_mock_cuda_driver
    AND TARGET metaflux_execution_cpu_plugin
  )
    add_executable(metaflux_session_plugin_test architecture/session_plugin.cpp)
    add_dependencies(
      metaflux_session_plugin_test
      metaflux_execution_passthrough_plugin
      metaflux_mock_cuda_driver
      metaflux_execution_cpu_plugin
    )
    target_link_libraries(
      metaflux_session_plugin_test
      PRIVATE MetaFlux::RuntimeAssembly MetaFlux::CompilerCore ${CMAKE_DL_LIBS}
    )
    metaflux_configure_target(metaflux_session_plugin_test CXX)
    add_test(
      NAME metaflux.architecture-integration.session-plugin
      COMMAND
        metaflux_session_plugin_test
        $<TARGET_FILE:metaflux_execution_passthrough_plugin>
        $<TARGET_FILE:metaflux_mock_cuda_driver>
        $<TARGET_FILE:metaflux_execution_cpu_plugin>
    )
    set_tests_properties(
      metaflux.architecture-integration.session-plugin
      PROPERTIES LABELS "architecture;backend;plugin"
    )
  endif()

  if(
    TARGET metaflux_runtime_assembly
    AND TARGET metaflux_execution_amd_kfd_plugin
    AND TARGET metaflux_execution_cpu_plugin
    AND TARGET metaflux_compute_amd_rdna3_kernels
  )
    add_executable(metaflux_session_amd_plugin_test architecture/session_amd_plugin.cpp)
    add_dependencies(
      metaflux_session_amd_plugin_test
      metaflux_execution_amd_kfd_plugin
      metaflux_execution_cpu_plugin
    )
    target_link_libraries(
      metaflux_session_amd_plugin_test
      PRIVATE MetaFlux::RuntimeAssembly MetaFlux::CompilerCore MetaFlux::ComputeAmdRdna3Kernels
    )
    metaflux_configure_target(metaflux_session_amd_plugin_test CXX)
    add_test(
      NAME metaflux.architecture-integration.session-amd-plugin
      COMMAND
        metaflux_session_amd_plugin_test
        $<TARGET_FILE:metaflux_execution_amd_kfd_plugin>
        $<TARGET_FILE:metaflux_execution_cpu_plugin>
    )
    set_tests_properties(
      metaflux.architecture-integration.session-amd-plugin
      PROPERTIES LABELS "architecture;backend;plugin;amd" RESOURCE_LOCK "metaflux-gfx1103"
    )
  endif()

  if(
    TARGET metaflux_runtime_assembly
    AND TARGET metaflux_execution_native_plugin
    AND TARGET metaflux_execution_amd_kfd_plugin
    AND TARGET metaflux_execution_cpu_plugin
    AND TARGET metaflux_compute_amd_rdna3_kernels
  )
    add_executable(metaflux_session_native_exec_test architecture/session_native_exec.cpp)
    add_dependencies(
      metaflux_session_native_exec_test
      metaflux_execution_native_plugin
      metaflux_execution_amd_kfd_plugin
      metaflux_execution_cpu_plugin
    )
    target_link_libraries(
      metaflux_session_native_exec_test
      PRIVATE MetaFlux::RuntimeAssembly MetaFlux::CompilerCore MetaFlux::ComputeAmdRdna3Kernels
    )
    metaflux_configure_target(metaflux_session_native_exec_test CXX)
    add_test(
      NAME metaflux.architecture-integration.session-native-exec
      COMMAND
        metaflux_session_native_exec_test
        $<TARGET_FILE:metaflux_execution_native_plugin>
        $<TARGET_FILE:metaflux_execution_amd_kfd_plugin>
        $<TARGET_FILE:metaflux_execution_cpu_plugin>
    )
    set_tests_properties(
      metaflux.architecture-integration.session-native-exec
      PROPERTIES LABELS "architecture;backend;plugin;amd;native" RESOURCE_LOCK "metaflux-gfx1103"
    )
  endif()

  if(
    TARGET metaflux_runtime_assembly
    AND TARGET metaflux_execution_native_plugin
    AND TARGET metaflux_platform_vulkan_uni_plugin
    AND TARGET metaflux_execution_vulkan_plugin
    AND TARGET metaflux_execution_cpu_plugin
    AND TARGET metaflux_compute_vulkan_uni
  )
    add_executable(metaflux_session_vulkan_uni_exec_test architecture/session_vulkan_uni_exec.cpp)
    add_dependencies(
      metaflux_session_vulkan_uni_exec_test
      metaflux_execution_native_plugin
      metaflux_platform_vulkan_uni_plugin
      metaflux_execution_vulkan_plugin
      metaflux_execution_cpu_plugin
    )
    target_link_libraries(
      metaflux_session_vulkan_uni_exec_test
      PRIVATE MetaFlux::RuntimeAssembly MetaFlux::CompilerCore MetaFlux::ComputeVulkanUni
    )
    if(TARGET MetaFlux::CompilerPtx AND TARGET MetaFlux::CompilerVulkan)
      target_compile_definitions(
        metaflux_session_vulkan_uni_exec_test
        PRIVATE METAFLUX_TEST_PTX_TO_VULKAN_UNI=1
      )
      target_link_libraries(
        metaflux_session_vulkan_uni_exec_test
        PRIVATE MetaFlux::CompilerPtx MetaFlux::CompilerVulkan
      )
    endif()
    metaflux_configure_target(metaflux_session_vulkan_uni_exec_test CXX)
    add_test(
      NAME metaflux.architecture-integration.session-vulkan-uni-exec
      COMMAND
        metaflux_session_vulkan_uni_exec_test
        $<TARGET_FILE:metaflux_execution_native_plugin>
        $<TARGET_FILE:metaflux_platform_vulkan_uni_plugin>
        $<TARGET_FILE:metaflux_execution_vulkan_plugin>
        $<TARGET_FILE:metaflux_execution_cpu_plugin>
    )
    set_tests_properties(
      metaflux.architecture-integration.session-vulkan-uni-exec
      PROPERTIES
        LABELS "architecture;backend;plugin;vulkan;vulkan-uni;native"
        RESOURCE_LOCK "metaflux-gfx1103"
        ENVIRONMENT "LD_LIBRARY_PATH=${METAFLUX_VULKAN_TEST_LD_LIBRARY_PATH}"
    )
  endif()

  if(
    METAFLUX_DAEMON_VULKAN_EXECUTION
    AND TARGET MetaFlux::ExecutionVulkanWorker
    AND TARGET MetaFlux::RuntimeExecution
    AND TARGET MetaFlux::TransportKvStore
    AND TARGET MetaFlux::CompilerCore
    AND TARGET MetaFlux::CompilerPtx
    AND TARGET MetaFlux::CompilerVulkan
  )
    add_executable(metaflux_vulkan_worker_nvme_ooc_test architecture/vulkan_worker_nvme_ooc.cpp)
    target_link_libraries(
      metaflux_vulkan_worker_nvme_ooc_test
      PRIVATE
        MetaFlux::ExecutionVulkanWorker
        MetaFlux::RuntimeExecution
        MetaFlux::TransportKvStore
        MetaFlux::CompilerCore
        MetaFlux::CompilerPtx
        MetaFlux::CompilerVulkan
    )
    metaflux_configure_target(metaflux_vulkan_worker_nvme_ooc_test CXX)
    add_test(
      NAME metaflux.architecture-integration.vulkan-worker-nvme-ooc
      COMMAND metaflux_vulkan_worker_nvme_ooc_test
    )
    set_tests_properties(
      metaflux.architecture-integration.vulkan-worker-nvme-ooc
      PROPERTIES
        LABELS "architecture;vulkan;nvme;integration"
        ENVIRONMENT "METAFLUX_VULKAN_EXECUTION=1"
        RESOURCE_LOCK "metaflux-gfx1103"
        TIMEOUT 120
    )
  endif()
endif()

# Source relocation checks are product acceptance, separate from the Harness
# architecture health checks that also run before a source leaf is integrated.
foreach(layout_mode IN ITEMS graph provider vulkan)
  add_test(NAME "metaflux.module-layout.${layout_mode}"
    COMMAND "${Python3_EXECUTABLE}" -B
      "${PROJECT_SOURCE_DIR}/tests/architecture/test_module_layout.py"
      "${layout_mode}" --build "${CMAKE_BINARY_DIR}")
  set_tests_properties("metaflux.module-layout.${layout_mode}"
    PROPERTIES LABELS "check:module-layout" TIMEOUT 1200 RUN_SERIAL TRUE)
endforeach()

add_test(NAME metaflux.architecture-integration.boundaries
  COMMAND "${Python3_EXECUTABLE}" -B
    "${PROJECT_SOURCE_DIR}/tests/architecture/test_layer_boundaries.py"
    --build "${CMAKE_BINARY_DIR}")
set_tests_properties(metaflux.architecture-integration.boundaries PROPERTIES
  LABELS "check:architecture-integration" TIMEOUT 1200 RUN_SERIAL TRUE)

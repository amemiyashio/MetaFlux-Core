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
      agent.repo_tests.repo_project.repo_test_contracts
      agent.repo_tests.repo_project.repo_test_plan
      agent.repo_tests.repo_adapters.repo_test_contracts
      agent.repo_tests.repo_adapters.repo_test_runtime
      agent.repo_tests.repo_core.repo_test_challenge
      agent.repo_tests.repo_core.repo_test_policy
      agent.repo_tests.repo_core.repo_test_checks
      agent.repo_tests.repo_core.repo_test_publish
      agent.repo_tests.repo_core.repo_test_schemas
      agent.repo_tests.repo_core.repo_test_scheduler
      agent.repo_tests.repo_core.repo_test_recursive
      agent.repo_tests.repo_core.repo_test_write_boundary
      agent.repo_tests.repo_project.repo_test_namespace
      agent.repo_tests.repo_entry.repo_test_agentctl
      agent.repo_tests.repo_entry.repo_test_admission)
    string(REPLACE "." "-" test_slug "${test_name}")
    add_test(
      NAME "metaflux.harness.${test_slug}"
      COMMAND "${Python3_EXECUTABLE}" -B -m unittest "${test_name}"
    )
    set_tests_properties("metaflux.harness.${test_slug}"
      PROPERTIES LABELS "harness" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  endforeach()

  add_test(
    NAME metaflux.performance-contracts
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest
      agent.repo_tests.repo_core.repo_test_measurements.RepoPerformanceContractsTests
      agent.repo_tests.repo_core.repo_test_measurements.RepoComputeThroughputAcceptanceTests
  )
  set_tests_properties(metaflux.performance-contracts
    PROPERTIES LABELS "harness;check:performance-contracts" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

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

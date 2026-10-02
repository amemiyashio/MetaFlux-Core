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

  # The rebuilt harness is specified by project/workflow contracts and tested
  # from the repository root so imports resolve exactly as they do in agentctl.
  foreach(test_name IN ITEMS
      agent.tests.project.test_contracts
      agent.tests.adapters.test_contracts
      agent.tests.adapters.test_runtime
      agent.tests.core.test_harness
      agent.tests.core.test_challenge
      agent.tests.core.test_policy
      agent.tests.core.test_publish
      agent.tests.core.test_schemas
      agent.tests.entry.test_agentctl)
    string(REPLACE "." "-" test_slug "${test_name}")
    add_test(
      NAME "metaflux.architecture.${test_slug}"
      COMMAND "${Python3_EXECUTABLE}" -B -m unittest "${test_name}"
    )
    set_tests_properties("metaflux.architecture.${test_slug}"
      PROPERTIES LABELS "architecture" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  endforeach()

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

add_library(metaflux_mock_cuda_driver SHARED mock_cuda_driver.c)
metaflux_configure_target(metaflux_mock_cuda_driver C)

add_executable(metaflux_execution_passthrough_test test_gpu_passthrough.cpp)
add_dependencies(metaflux_execution_passthrough_test metaflux_mock_cuda_driver)
target_link_libraries(
  metaflux_execution_passthrough_test
  PRIVATE MetaFlux::ExecutionPassthrough ${CMAKE_DL_LIBS}
)
metaflux_configure_target(metaflux_execution_passthrough_test CXX)

add_test(
  NAME metaflux.execution.passthrough
  COMMAND metaflux_execution_passthrough_test $<TARGET_FILE:metaflux_mock_cuda_driver>
)
set_tests_properties(metaflux.execution.passthrough PROPERTIES LABELS "unit;backend")

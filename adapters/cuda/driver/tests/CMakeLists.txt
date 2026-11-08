add_executable(
  metaflux_adapter_cuda_driver_semantics_test
  provider_test.c
  ../src/provider.c
  ../src/provider_stubs.c
  ../src/provider_gap_stubs.c
  ../src/dispatch.c
  ${PROJECT_SOURCE_DIR}/execution/amd/kfd/bridge/src/bridge.c
  "${cuda_managed_renames}"
)
target_compile_definitions(
  metaflux_adapter_cuda_driver_semantics_test
  PRIVATE METAFLUX_PROVIDER_TESTING=1
)
target_include_directories(
  metaflux_adapter_cuda_driver_semantics_test
  PRIVATE
    ../include
    "${CMAKE_CURRENT_BINARY_DIR}/.."
    "${CMAKE_CURRENT_SOURCE_DIR}/../../passthrough/src"
    ${HSA_HEADER_DIR}
    "${PROJECT_SOURCE_DIR}/execution/amd/kfd/bridge/include"
)
target_link_libraries(
  metaflux_adapter_cuda_driver_semantics_test
  PRIVATE MetaFlux::ClientFastpath MetaFlux::AdapterCudaPassthrough Threads::Threads ${CMAKE_DL_LIBS}
)
if(METAFLUX_BUILD_CDEV_TRANSPORT)
  target_link_libraries(metaflux_adapter_cuda_driver_semantics_test PRIVATE MetaFlux::TransportCdevClient)
  target_compile_definitions(metaflux_adapter_cuda_driver_semantics_test PRIVATE METAFLUX_PROVIDER_CDEV=1)
else()
  target_compile_definitions(metaflux_adapter_cuda_driver_semantics_test PRIVATE METAFLUX_PROVIDER_CDEV=0)
endif()
metaflux_configure_target(metaflux_adapter_cuda_driver_semantics_test C)

add_library(
  metaflux_adapter_cuda_driver_mode_fixture
  SHARED
    ../src/provider.c
    ../src/provider_stubs.c
    ../src/provider_gap_stubs.c
    ../src/dispatch.c
    ${PROJECT_SOURCE_DIR}/execution/amd/kfd/bridge/src/bridge.c
    "${cuda_managed_renames}"
)
target_compile_definitions(
  metaflux_adapter_cuda_driver_mode_fixture
  PRIVATE METAFLUX_PROVIDER_TESTING=1
)
target_include_directories(
  metaflux_adapter_cuda_driver_mode_fixture
  PRIVATE
    ../include
    "${CMAKE_CURRENT_BINARY_DIR}/.."
      "${CMAKE_CURRENT_SOURCE_DIR}/../../passthrough/src"
    ${HSA_HEADER_DIR}
    "${PROJECT_SOURCE_DIR}/execution/amd/kfd/bridge/include"
)
target_link_libraries(
  metaflux_adapter_cuda_driver_mode_fixture
  PRIVATE MetaFlux::ClientFastpath MetaFlux::AdapterCudaPassthrough Threads::Threads ${CMAKE_DL_LIBS}
)
if(METAFLUX_BUILD_CDEV_TRANSPORT)
  target_link_libraries(metaflux_adapter_cuda_driver_mode_fixture PRIVATE MetaFlux::TransportCdevClient)
  target_compile_definitions(metaflux_adapter_cuda_driver_mode_fixture PRIVATE METAFLUX_PROVIDER_CDEV=1)
else()
  target_compile_definitions(metaflux_adapter_cuda_driver_mode_fixture PRIVATE METAFLUX_PROVIDER_CDEV=0)
endif()
target_link_options(
  metaflux_adapter_cuda_driver_mode_fixture
  PRIVATE "LINKER:--build-id=sha1"
)
set_target_properties(
  metaflux_adapter_cuda_driver_mode_fixture
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME metaflux-cuda-provider-mode-fixture
)
metaflux_configure_target(metaflux_adapter_cuda_driver_mode_fixture C)

add_test(
  NAME metaflux.unit.provider.cuda-semantics
  COMMAND metaflux_adapter_cuda_driver_semantics_test
)
set_tests_properties(
  metaflux.unit.provider.cuda-semantics
  PROPERTIES LABELS "abi;integration;provider" TIMEOUT 30
)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(
  NAME metaflux.abi.provider.cuda-surface-profile
  COMMAND
    "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/validate_surface_profile.py"
    --root "${PROJECT_SOURCE_DIR}"
)
set_tests_properties(
  metaflux.abi.provider.cuda-surface-profile
  PROPERTIES LABELS "abi;provider;profile"
)

add_test(
  NAME metaflux.unit.provider.cuda-install-layout
  COMMAND
    "${CMAKE_COMMAND}"
    "-DINSTALL_SCRIPT=${CMAKE_CURRENT_BINARY_DIR}/../cmake_install.cmake"
    "-DINSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
    "-DLIBRARY_STEM=libcuda"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_install_layout.cmake"
)
set_tests_properties(
  metaflux.unit.provider.cuda-install-layout
  PROPERTIES LABELS "abi;packaging;provider"
)

add_test(
  NAME metaflux.abi.provider.cuda-ptds-exports
  COMMAND
    "${CMAKE_COMMAND}"
    "-DREADELF=${CMAKE_READELF}"
    "-DPROVIDER=$<TARGET_FILE:metaflux_adapter_cuda_driver>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_ptds_exports.cmake"
)
set_tests_properties(
  metaflux.abi.provider.cuda-ptds-exports
  PROPERTIES LABELS "abi;provider"
)

if(METAFLUX_NVIDIA_HEADER_DIR)
  add_executable(metaflux_cuda_ptds_header_smoke ptds_header_smoke.c)
  target_include_directories(
    metaflux_cuda_ptds_header_smoke
    SYSTEM PRIVATE "${METAFLUX_NVIDIA_HEADER_DIR}"
  )
  target_link_libraries(metaflux_cuda_ptds_header_smoke PRIVATE metaflux_adapter_cuda_driver)
  metaflux_configure_target(metaflux_cuda_ptds_header_smoke C)
  add_test(
    NAME metaflux.abi.provider.cuda-ptds-header
    COMMAND metaflux_cuda_ptds_header_smoke
  )
  set_tests_properties(
    metaflux.abi.provider.cuda-ptds-header
    PROPERTIES LABELS "abi;provider"
  )
endif()

include(MetaFluxKfdKernels)
metaflux_embed_kfd_kernels("${CMAKE_CURRENT_BINARY_DIR}/kfd-kernels-blob.h")

add_executable(
  metaflux_kfd_driver_repair_bridge_test
  kfd_driver_repair_bridge_test.c
  ${PROJECT_SOURCE_DIR}/execution/amd/kfd/bridge/src/bridge.c
)
target_include_directories(
  metaflux_kfd_driver_repair_bridge_test
  PRIVATE
    ../src
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${HSA_HEADER_DIR}
    "${PROJECT_SOURCE_DIR}/execution/amd/kfd/bridge/include"
)
target_link_libraries(
  metaflux_kfd_driver_repair_bridge_test
  PRIVATE Threads::Threads ${CMAKE_DL_LIBS} m
)
if(DEFINED ENV{ROCM_PATH})
  target_link_options(metaflux_kfd_driver_repair_bridge_test PRIVATE "-Wl,-rpath,$ENV{ROCM_PATH}/lib")
endif()
metaflux_configure_target(metaflux_kfd_driver_repair_bridge_test C)

add_test(
  NAME metaflux.kfd-driver-repair.bridge
  COMMAND metaflux_kfd_driver_repair_bridge_test
)
set_tests_properties(
  metaflux.kfd-driver-repair.bridge
  PROPERTIES
    LABELS "check:kfd-driver-repair;backend;driver"
    RESOURCE_LOCK "metaflux-gfx1103"
    TIMEOUT 600
)

if(TARGET metaflux_adapter_cuda_driver_mode_fixture)
  target_link_libraries(metaflux_adapter_cuda_driver_mode_fixture PRIVATE MetaFlux::ExecutionAmdKfdCore)
endif()

if(TARGET metaflux_adapter_cuda_driver_semantics_test)
  target_link_libraries(metaflux_adapter_cuda_driver_semantics_test PRIVATE MetaFlux::ExecutionAmdKfdCore)
endif()

if(TARGET metaflux_kfd_driver_repair_bridge_test)
  target_link_libraries(metaflux_kfd_driver_repair_bridge_test PRIVATE MetaFlux::ExecutionAmdKfdCore)
endif()

target_link_libraries(metaflux_adapter_cuda_driver_mode_fixture PRIVATE MetaFlux::ComputeAmdRdna3Native)
target_link_libraries(metaflux_adapter_cuda_driver_semantics_test PRIVATE MetaFlux::ComputeAmdRdna3Native)

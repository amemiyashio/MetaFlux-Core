find_path(
  HSA_HEADER_DIR
  NAMES hsa/hsa.h
  PATHS
    $ENV{ROCM_PATH}/include
    /opt/rocm/include
)

find_library(
  HSA_RUNTIME_LIB
  NAMES hsa-runtime64
  PATHS
    $ENV{ROCM_PATH}/lib
    /opt/rocm/lib
)

find_package(Threads REQUIRED)

add_library(
  metaflux_backend_amdgpu_rdna3_kfd_direct STATIC
  src/device.cpp
  src/memory.cpp
  src/fence.cpp
  src/queue.cpp
  src/kernel.cpp
)
add_library(MetaFlux::AmdgpuRdna3KfdDirectBackend ALIAS metaflux_backend_amdgpu_rdna3_kfd_direct)

target_include_directories(
  metaflux_backend_amdgpu_rdna3_kfd_direct
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    ${HSA_HEADER_DIR}
)
target_link_libraries(
  metaflux_backend_amdgpu_rdna3_kfd_direct
  PUBLIC MetaFlux::BackendPluginApi MetaFlux::OperatorTargetAmdRdna3
  PRIVATE ${CMAKE_DL_LIBS} Threads::Threads ${HSA_RUNTIME_LIB}
)
if(DEFINED ENV{ROCM_PATH})
  target_link_options(metaflux_backend_amdgpu_rdna3_kfd_direct PUBLIC "-Wl,-rpath,$ENV{ROCM_PATH}/lib")
endif()
metaflux_configure_target(metaflux_backend_amdgpu_rdna3_kfd_direct CXX)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

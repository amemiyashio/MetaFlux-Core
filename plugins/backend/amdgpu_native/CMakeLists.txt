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
  metaflux_amdgpu_native_backend STATIC
  src/device.cpp
  src/memory.cpp
  src/fence.cpp
  src/queue.cpp
  src/kernel.cpp
)
add_library(MetaFlux::AmdgpuNativeBackend ALIAS metaflux_amdgpu_native_backend)

target_include_directories(
  metaflux_amdgpu_native_backend
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    ${HSA_HEADER_DIR}
)
target_link_libraries(
  metaflux_amdgpu_native_backend
  PUBLIC MetaFlux::BackendPluginApi
  PRIVATE ${CMAKE_DL_LIBS} Threads::Threads ${HSA_RUNTIME_LIB}
)
metaflux_configure_target(metaflux_amdgpu_native_backend CXX)


if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

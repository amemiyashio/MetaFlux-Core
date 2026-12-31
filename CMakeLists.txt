cmake_minimum_required(VERSION 3.25)

include(cmake/MetaFluxBuildDirectory.cmake)
metaflux_validate_build_directory("${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")

set(METAFLUX_VERSION_FILE "${CMAKE_CURRENT_LIST_DIR}/VERSION")
if(NOT EXISTS "${METAFLUX_VERSION_FILE}")
  message(FATAL_ERROR "MetaFlux version file is missing: ${METAFLUX_VERSION_FILE}")
endif()
file(READ "${METAFLUX_VERSION_FILE}" METAFLUX_PROJECT_VERSION)
string(STRIP "${METAFLUX_PROJECT_VERSION}" METAFLUX_PROJECT_VERSION)
if(
  NOT METAFLUX_PROJECT_VERSION
      MATCHES "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$"
)
  message(
    FATAL_ERROR
      "VERSION must contain exactly three numeric components without leading zeros; got '${METAFLUX_PROJECT_VERSION}'"
  )
endif()

project(
  MetaFluxCore
  VERSION "${METAFLUX_PROJECT_VERSION}"
  DESCRIPTION "MetaFlux compatibility and execution core"
  LANGUAGES C
)

include(CTest)
include(GNUInstallDirs)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(MetaFluxOptions)
include(MetaFluxSourcePolicy)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(
  METAFLUX_BUILD_RUNTIME_CORE
  OR METAFLUX_BUILD_DAEMON
  OR METAFLUX_BUILD_COMPILER
  OR METAFLUX_BUILD_CPU_BACKEND_COMPILER
  OR METAFLUX_BUILD_CPU_BACKEND_RUNTIME
  OR METAFLUX_BUILD_VULKAN_BACKEND
  OR METAFLUX_BUILD_VULKAN_UNI_PLATFORM
  OR METAFLUX_BUILD_CUDA_PTX_FRONTEND
  OR (METAFLUX_BUILD_MEMFD_TRANSPORT AND METAFLUX_BUILD_RUNTIME_CORE)
  OR METAFLUX_BUILD_BENCHMARKS
  OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND
  OR METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH
  OR (METAFLUX_BUILD_LLAMA_BACKEND AND BUILD_TESTING AND METAFLUX_BUILD_TESTS)
)
  enable_language(CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(MetaFluxTargets)
include(MetaFluxBuildManifest)
include(MetaFluxComponentGraph)

# Strict 11-Layer DAG order (L00 -> L10)
add_subdirectory(contracts)  # L00
if(METAFLUX_BUILD_VROOT_MODEL)
  add_subdirectory(kernel)   # L01
endif()
add_subdirectory(os)         # L02

if(METAFLUX_BUILD_VULKAN_BACKEND OR METAFLUX_BUILD_VULKAN_UNI_PLATFORM)
  include(MetaFluxVulkan)
endif()

add_subdirectory(hal)        # L03
add_subdirectory(storage)    # L04
add_subdirectory(compiler)   # L05
add_subdirectory(compute)    # L06

if(
  METAFLUX_BUILD_RUNTIME_CORE
  OR METAFLUX_BUILD_CLIENT_FASTPATH
  OR METAFLUX_BUILD_CUDA_DRIVER_PROVIDER
  OR METAFLUX_BUILD_CUBLAS_PROVIDER
  OR METAFLUX_BUILD_NVML_PROVIDER
  OR METAFLUX_BUILD_DAEMON
  OR METAFLUX_BUILD_LLAMA_BACKEND
  OR METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND
  OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH
)
  add_subdirectory(runtime)  # L07
endif()

if(
  METAFLUX_BUILD_MEMFD_TRANSPORT
  OR METAFLUX_BUILD_CDEV_TRANSPORT
  OR METAFLUX_BUILD_VFIO_USER_TRANSPORT
)
  add_subdirectory(transport) # L08
endif()

add_subdirectory(adapters)   # L09

if(METAFLUX_BUILD_DAEMON)
  add_subdirectory(services) # L10
endif()

if(METAFLUX_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()

metaflux_write_component_graph("${CMAKE_BINARY_DIR}/metaflux-component-graph.json")
include(MetaFluxInstall)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  include(hal/tests.cmake)
  include(compiler/tests.cmake)
  include(compute/tests.cmake)
  add_subdirectory(tests)
endif()

include(MetaFluxFormatting)

set(
  METAFLUX_PROFILE
  "full"
  CACHE STRING
  "Build profile: full, kfd-only, rdna3-compute, ggml-plugin, cuda-compat, runtime-sdk, compiler-only, or daemon-stack"
)
set_property(
  CACHE METAFLUX_PROFILE
  PROPERTY STRINGS full kfd-only rdna3-compute ggml-plugin cuda-compat runtime-sdk compiler-only daemon-stack
)
string(TOLOWER "${METAFLUX_PROFILE}" METAFLUX_PROFILE)

set(_mf_def_runtime_core ON)
set(_mf_def_client_fastpath ON)
set(_mf_def_cuda_driver ON)
set(_mf_def_cublas ON)
set(_mf_def_nvml ON)
set(_mf_def_ptx ON)
set(_mf_def_daemon ON)
set(_mf_def_memfd ON)
set(_mf_def_cdev ON)
set(_mf_def_vfio ON)
set(_mf_def_vroot ON)
set(_mf_def_compiler ON)
set(_mf_def_cpu_compiler ON)
set(_mf_def_cpu_runtime ON)
set(_mf_def_gpu_passthrough ON)
set(_mf_def_amd_kfd ON)
set(_mf_def_rdna3_dispatch ON)
set(_mf_def_compute_core ON)
set(_mf_def_llama OFF)

if(METAFLUX_PROFILE STREQUAL "kfd-only")
  set(_mf_def_runtime_core OFF)
  set(_mf_def_client_fastpath OFF)
  set(_mf_def_cuda_driver OFF)
  set(_mf_def_cublas OFF)
  set(_mf_def_nvml OFF)
  set(_mf_def_ptx OFF)
  set(_mf_def_daemon OFF)
  set(_mf_def_memfd OFF)
  set(_mf_def_cdev OFF)
  set(_mf_def_vfio OFF)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler OFF)
  set(_mf_def_cpu_compiler OFF)
  set(_mf_def_cpu_runtime OFF)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd ON)
  set(_mf_def_rdna3_dispatch OFF)
  set(_mf_def_compute_core OFF)
  set(_mf_def_llama OFF)
elseif(METAFLUX_PROFILE STREQUAL "rdna3-compute")
  set(_mf_def_runtime_core OFF)
  set(_mf_def_client_fastpath OFF)
  set(_mf_def_cuda_driver OFF)
  set(_mf_def_cublas OFF)
  set(_mf_def_nvml OFF)
  set(_mf_def_ptx OFF)
  set(_mf_def_daemon OFF)
  set(_mf_def_memfd OFF)
  set(_mf_def_cdev OFF)
  set(_mf_def_vfio OFF)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler OFF)
  set(_mf_def_cpu_compiler OFF)
  set(_mf_def_cpu_runtime OFF)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd ON)
  set(_mf_def_rdna3_dispatch ON)
  set(_mf_def_compute_core ON)
  set(_mf_def_llama OFF)
elseif(METAFLUX_PROFILE STREQUAL "ggml-plugin")
  set(_mf_def_runtime_core OFF)
  set(_mf_def_client_fastpath OFF)
  set(_mf_def_cuda_driver OFF)
  set(_mf_def_cublas OFF)
  set(_mf_def_nvml OFF)
  set(_mf_def_ptx OFF)
  set(_mf_def_daemon OFF)
  set(_mf_def_memfd OFF)
  set(_mf_def_cdev OFF)
  set(_mf_def_vfio OFF)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler OFF)
  set(_mf_def_cpu_compiler OFF)
  set(_mf_def_cpu_runtime OFF)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd OFF)
  set(_mf_def_rdna3_dispatch ON)
  set(_mf_def_compute_core OFF)
  set(_mf_def_llama ON)
elseif(METAFLUX_PROFILE STREQUAL "cuda-compat")
  set(_mf_def_runtime_core OFF)
  set(_mf_def_client_fastpath ON)
  set(_mf_def_cuda_driver ON)
  set(_mf_def_cublas ON)
  set(_mf_def_nvml ON)
  set(_mf_def_ptx OFF)
  set(_mf_def_daemon OFF)
  set(_mf_def_memfd OFF)
  set(_mf_def_cdev ON)
  set(_mf_def_vfio OFF)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler OFF)
  set(_mf_def_cpu_compiler OFF)
  set(_mf_def_cpu_runtime OFF)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd OFF)
  set(_mf_def_rdna3_dispatch OFF)
  set(_mf_def_compute_core OFF)
  set(_mf_def_llama OFF)
elseif(METAFLUX_PROFILE STREQUAL "runtime-sdk")
  set(_mf_def_runtime_core ON)
  set(_mf_def_client_fastpath ON)
  set(_mf_def_cuda_driver OFF)
  set(_mf_def_cublas OFF)
  set(_mf_def_nvml OFF)
  set(_mf_def_ptx OFF)
  set(_mf_def_daemon OFF)
  set(_mf_def_memfd ON)
  set(_mf_def_cdev ON)
  set(_mf_def_vfio ON)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler OFF)
  set(_mf_def_cpu_compiler OFF)
  set(_mf_def_cpu_runtime OFF)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd OFF)
  set(_mf_def_rdna3_dispatch OFF)
  set(_mf_def_compute_core ON)
  set(_mf_def_llama OFF)
elseif(METAFLUX_PROFILE STREQUAL "compiler-only")
  set(_mf_def_runtime_core OFF)
  set(_mf_def_client_fastpath OFF)
  set(_mf_def_cuda_driver OFF)
  set(_mf_def_cublas OFF)
  set(_mf_def_nvml OFF)
  set(_mf_def_ptx ON)
  set(_mf_def_daemon OFF)
  set(_mf_def_memfd OFF)
  set(_mf_def_cdev OFF)
  set(_mf_def_vfio OFF)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler ON)
  set(_mf_def_cpu_compiler ON)
  set(_mf_def_cpu_runtime ON)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd OFF)
  set(_mf_def_rdna3_dispatch OFF)
  set(_mf_def_compute_core OFF)
  set(_mf_def_llama OFF)
elseif(METAFLUX_PROFILE STREQUAL "daemon-stack")
  set(_mf_def_runtime_core ON)
  set(_mf_def_client_fastpath ON)
  set(_mf_def_cuda_driver OFF)
  set(_mf_def_cublas OFF)
  set(_mf_def_nvml OFF)
  set(_mf_def_ptx ON)
  set(_mf_def_daemon ON)
  set(_mf_def_memfd ON)
  set(_mf_def_cdev ON)
  set(_mf_def_vfio ON)
  set(_mf_def_vroot OFF)
  set(_mf_def_compiler ON)
  set(_mf_def_cpu_compiler ON)
  set(_mf_def_cpu_runtime ON)
  set(_mf_def_gpu_passthrough OFF)
  set(_mf_def_amd_kfd ON)
  set(_mf_def_rdna3_dispatch ON)
  set(_mf_def_compute_core ON)
  set(_mf_def_llama OFF)
elseif(NOT METAFLUX_PROFILE STREQUAL "full")
  message(FATAL_ERROR "Unknown METAFLUX_PROFILE '${METAFLUX_PROFILE}'")
endif()

option(METAFLUX_BUILD_RUNTIME_CORE "Build the ecosystem-neutral runtime core" ${_mf_def_runtime_core})
option(METAFLUX_BUILD_CLIENT_FASTPATH "Build the application-side client fast path" ${_mf_def_client_fastpath})
option(METAFLUX_BUILD_CUDA_DRIVER_PROVIDER "Build the CUDA Driver ABI provider fixture" ${_mf_def_cuda_driver})
option(METAFLUX_BUILD_CUBLAS_PROVIDER "Build the cuBLAS compatibility provider" ${_mf_def_cublas})
option(METAFLUX_BUILD_NVML_PROVIDER "Build the NVML provider fixture" ${_mf_def_nvml})
option(METAFLUX_BUILD_CUDA_PTX_FRONTEND "Build the CUDA PTX compiler frontend fixture" ${_mf_def_ptx})
option(METAFLUX_BUILD_DAEMON "Build the MetaFlux daemon fixture" ${_mf_def_daemon})
option(METAFLUX_BUILD_MEMFD_TRANSPORT "Build the local memfd transport halves" ${_mf_def_memfd})
option(METAFLUX_BUILD_CDEV_TRANSPORT "Build the local cdev transport halves" ${_mf_def_cdev})
option(METAFLUX_BUILD_VFIO_USER_TRANSPORT "Build the static vfio-user transport halves" ${_mf_def_vfio})
option(METAFLUX_BUILD_VROOT_MODEL "Build the host-independent experimental vroot model" ${_mf_def_vroot})
option(METAFLUX_BUILD_COMPILER "Build the compiler core fixture" ${_mf_def_compiler})
option(METAFLUX_BUILD_CPU_BACKEND_COMPILER "Build the CPU backend compiler" ${_mf_def_cpu_compiler})
option(METAFLUX_BUILD_CPU_BACKEND_RUNTIME "Build the CPU backend runtime fixture" ${_mf_def_cpu_runtime})
option(METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH "Build the GPU passthrough backend skeleton" ${_mf_def_gpu_passthrough})
option(METAFLUX_BUILD_VULKAN_BACKEND "Build the Vulkan capability/backend fixture" OFF)
option(
  METAFLUX_BUILD_VULKAN_UNI_PLATFORM
  "Build the universal high-performance Vulkan platform plugin (platform/vulkan-uni)"
  ${METAFLUX_BUILD_VULKAN_BACKEND}
)
if(METAFLUX_BUILD_VULKAN_BACKEND AND NOT METAFLUX_BUILD_VULKAN_UNI_PLATFORM)
  set(METAFLUX_BUILD_VULKAN_UNI_PLATFORM ON CACHE BOOL
      "Build the universal high-performance Vulkan platform plugin (platform/vulkan-uni)" FORCE)
endif()
option(
  METAFLUX_VULKAN_BACKEND_SHARED
  "Build metaflux_execution_vulkan as the packaged shared backend library"
  OFF
)
option(
  METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND
  "Build the native Mesa-free AMD GPU RDNA3 KFD direct backend runtime"
  ${_mf_def_amd_kfd}
)
if(METAFLUX_PROFILE STREQUAL "full" AND NOT METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND)
  set(_mf_def_rdna3_dispatch OFF)
endif()
option(
  METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH
  "Build the native AMD RDNA3 compute operator dispatch library"
  ${_mf_def_rdna3_dispatch}
)
option(
  METAFLUX_BUILD_COMPUTE_CORE
  "Build the C++ compute operator catalog and target registry"
  ${_mf_def_compute_core}
)
option(
  METAFLUX_BUILD_LLAMA_BACKEND
  "Build the standalone ggml/llama.cpp backend plugin (libggml-metaflux.so)"
  ${_mf_def_llama}
)
option(
  METAFLUX_BUILD_LLAMA_VULKAN_BACKEND
  "Build the standalone universal Vulkan ggml/llama.cpp backend plugin (libggml-metaflux-vulkan.so)"
  OFF
)
option(METAFLUX_BUILD_TESTS "Build MetaFlux tests when BUILD_TESTING is enabled" ON)
option(METAFLUX_BUILD_BENCHMARKS "Build MetaFlux performance benchmarks" OFF)

set(
  METAFLUX_VULKAN_SDK_DIR
  ""
  CACHE PATH
  "Vulkan headers and loader output exposed by the pinned Vulkan tool shell"
)

option(METAFLUX_ENABLE_WERROR "Treat project warnings as errors" OFF)
option(METAFLUX_ENABLE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(METAFLUX_ENABLE_COVERAGE "Enable source coverage instrumentation" OFF)
option(METAFLUX_ENABLE_LTO "Enable interprocedural optimization for release builds" OFF)
option(METAFLUX_ENABLE_FRAME_POINTERS "Retain frame pointers for profiling" OFF)
option(METAFLUX_USE_LLD "Select LLD through the Clang compiler driver" ON)
option(
  METAFLUX_COMPILER_LINK_SHARED_LLVM
  "Link compiler workers to the private shared MLIR/LLVM libraries"
  OFF
)

set(
  METAFLUX_PGO_MODE
  "OFF"
  CACHE STRING
  "Project PGO mode: OFF, GENERATE, or USE"
)
set_property(CACHE METAFLUX_PGO_MODE PROPERTY STRINGS OFF GENERATE USE)
string(TOUPPER "${METAFLUX_PGO_MODE}" METAFLUX_PGO_MODE)
set(
  METAFLUX_PGO_RAW_PATTERN
  "${CMAKE_BINARY_DIR}/pgo/%m-%p.profraw"
  CACHE STRING
  "Clang instrumentation output pattern used in GENERATE mode"
)
set(
  METAFLUX_PGO_PROFILE
  ""
  CACHE STRING
  "Merged llvm-profdata input used in USE mode"
)

if(NOT METAFLUX_PGO_MODE MATCHES "^(OFF|GENERATE|USE)$")
  message(FATAL_ERROR "METAFLUX_PGO_MODE must be OFF, GENERATE, or USE")
endif()
if(
  NOT METAFLUX_PGO_MODE STREQUAL "OFF"
  AND (METAFLUX_ENABLE_SANITIZERS OR METAFLUX_ENABLE_COVERAGE)
)
  message(FATAL_ERROR "PGO qualification uses a dedicated non-sanitizer, non-coverage build")
endif()
if(METAFLUX_PGO_MODE STREQUAL "GENERATE")
  if(NOT METAFLUX_PGO_RAW_PATTERN MATCHES "%m")
    message(FATAL_ERROR "METAFLUX_PGO_RAW_PATTERN must contain %m to isolate binary signatures")
  endif()
  if(NOT IS_ABSOLUTE "${METAFLUX_PGO_RAW_PATTERN}")
    message(FATAL_ERROR "METAFLUX_PGO_RAW_PATTERN must be absolute")
  endif()
  if(NOT METAFLUX_PGO_PROFILE STREQUAL "")
    message(FATAL_ERROR "METAFLUX_PGO_PROFILE is valid only in USE mode")
  endif()
  get_filename_component(metaflux_pgo_raw_directory "${METAFLUX_PGO_RAW_PATTERN}" DIRECTORY)
  file(MAKE_DIRECTORY "${metaflux_pgo_raw_directory}")
elseif(METAFLUX_PGO_MODE STREQUAL "USE")
  if(METAFLUX_PGO_PROFILE STREQUAL "" OR NOT EXISTS "${METAFLUX_PGO_PROFILE}")
    message(FATAL_ERROR "METAFLUX_PGO_MODE=USE requires an existing METAFLUX_PGO_PROFILE")
  endif()
  if(NOT IS_ABSOLUTE "${METAFLUX_PGO_PROFILE}")
    message(FATAL_ERROR "METAFLUX_PGO_PROFILE must be absolute")
  endif()
elseif(NOT METAFLUX_PGO_PROFILE STREQUAL "")
  message(FATAL_ERROR "METAFLUX_PGO_PROFILE is valid only in USE mode")
endif()

set(
  METAFLUX_NVIDIA_HEADER_DIR
  ""
  CACHE PATH
  "Directory containing the frozen official cuda.h and nvml.h used by compatibility tests"
)
if(METAFLUX_BUILD_DAEMON AND NOT METAFLUX_BUILD_RUNTIME_CORE)
  message(FATAL_ERROR "METAFLUX_BUILD_DAEMON requires METAFLUX_BUILD_RUNTIME_CORE")
endif()

if(METAFLUX_BUILD_MEMFD_TRANSPORT AND NOT METAFLUX_BUILD_CLIENT_FASTPATH)
  message(FATAL_ERROR "METAFLUX_BUILD_MEMFD_TRANSPORT requires METAFLUX_BUILD_CLIENT_FASTPATH")
endif()

if(METAFLUX_BUILD_DAEMON AND NOT METAFLUX_BUILD_COMPILER)
  message(FATAL_ERROR "METAFLUX_BUILD_DAEMON requires METAFLUX_BUILD_COMPILER")
endif()

if(METAFLUX_BUILD_CUDA_PTX_FRONTEND AND NOT METAFLUX_BUILD_COMPILER)
  message(FATAL_ERROR "METAFLUX_BUILD_CUDA_PTX_FRONTEND requires METAFLUX_BUILD_COMPILER")
endif()

if(METAFLUX_BUILD_CPU_BACKEND_COMPILER AND NOT METAFLUX_BUILD_COMPILER)
  message(FATAL_ERROR "METAFLUX_BUILD_CPU_BACKEND_COMPILER requires METAFLUX_BUILD_COMPILER")
endif()

if(METAFLUX_BUILD_CUBLAS_PROVIDER AND NOT METAFLUX_BUILD_CUDA_DRIVER_PROVIDER)
  message(FATAL_ERROR "METAFLUX_BUILD_CUBLAS_PROVIDER requires METAFLUX_BUILD_CUDA_DRIVER_PROVIDER")
endif()

if(
  (METAFLUX_BUILD_CUDA_DRIVER_PROVIDER OR METAFLUX_BUILD_CUBLAS_PROVIDER OR METAFLUX_BUILD_NVML_PROVIDER)
  AND NOT METAFLUX_BUILD_CLIENT_FASTPATH
)
  message(FATAL_ERROR "CUDA/cuBLAS/NVML providers require METAFLUX_BUILD_CLIENT_FASTPATH")
endif()

if(METAFLUX_ENABLE_SANITIZERS AND METAFLUX_ENABLE_COVERAGE)
  message(FATAL_ERROR "Sanitizer and coverage presets must use separate build trees")
endif()

option(
  METAFLUX_DAEMON_VULKAN_EXECUTION
  "Route lowered daemon kernels to a Vulkan compute device"
  OFF
)

option(
  METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION
  "Route daemon kernels to an AMD GPU RDNA3 compute device over /dev/kfd direct driver"
  ON
)

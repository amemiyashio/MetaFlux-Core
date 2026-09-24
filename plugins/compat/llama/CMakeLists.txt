# The MetaFlux ggml backend plugin: an unmodified llama.cpp loads this through
# its own dynamic-backend path, which is the application-side entry to the
# repository's direct GPU execution. It is built from the client's pinned
# headers so the backend api_version matches the client that loads it.
if(METAFLUX_BUILD_LLAMA_BACKEND)
  if(NOT METAFLUX_LLAMA_CPP_SOURCE)
    message(FATAL_ERROR
      "METAFLUX_BUILD_LLAMA_BACKEND needs METAFLUX_LLAMA_CPP_SOURCE, the directory of the pinned "
      "llama.cpp source named in toolchains/llama-cpp-client-1.json")
  endif()

  # The repository's KFD bridge and kernel code object are what the module
  # executes with, so they are compiled into it rather than reached through the
  # CUDA provider: the loading client is meant to have no CUDA library in its
  # path at all.
  include(MetaFluxKfdKernels)
  metaflux_embed_kfd_kernels("${CMAKE_CURRENT_BINARY_DIR}/kfd-kernels-blob.h")

  set(_kfd_bridge_dir "${PROJECT_SOURCE_DIR}/plugins/compat/cuda/abi/driver/src")
  # The bridge needs the HSA headers and the runtime it loads at run time.
  file(GLOB _hsa_headers "/nix/store/*/include/hsa/hsa.h")
  if(NOT _hsa_headers)
    find_path(_hsa_include_dir NAMES hsa/hsa.h PATHS "$ENV{ROCM_PATH}/include" /opt/rocm/include)
  else()
    list(GET _hsa_headers 0 _hsa_first)
    get_filename_component(_hsa_include_dir "${_hsa_first}" DIRECTORY)
    get_filename_component(_hsa_include_dir "${_hsa_include_dir}" DIRECTORY)
  endif()
  if(NOT _hsa_include_dir)
    message(FATAL_ERROR "the KFD bridge needs the HSA headers; none were found")
  endif()

  # The bridge loads the ROCm runtime at run time, so the module carries the
  # path to it rather than depending on the loader's ambient search path.
  file(GLOB _hsa_runtimes "/nix/store/*/lib/libhsa-runtime64.so.1")
  if(NOT _hsa_runtimes)
    find_library(_hsa_runtime NAMES hsa-runtime64 PATHS "$ENV{ROCM_PATH}/lib" /opt/rocm/lib)
  else()
    list(GET _hsa_runtimes 0 _hsa_runtime)
  endif()
  if(NOT _hsa_runtime)
    message(FATAL_ERROR "the KFD bridge needs libhsa-runtime64.so.1; none was found")
  endif()

  add_library(metaflux_ggml_backend MODULE
    src/ggml_metaflux_backend.c
    src/metaflux_matmul.c
    src/metaflux_ops.c
    src/metaflux_queue.c
    "${_kfd_bridge_dir}/kfd_driver_bridge.c"
  )
  # The bridge loads the runtime with dlopen, so the module carries the search
  # path instead of a link dependency the linker would drop as unused.
  get_filename_component(_hsa_runtime_dir "${_hsa_runtime}" DIRECTORY)
  target_link_options(metaflux_ggml_backend PRIVATE "-Wl,-rpath,${_hsa_runtime_dir}")
  target_include_directories(metaflux_ggml_backend PRIVATE
    "${_kfd_bridge_dir}"
    "${_hsa_include_dir}"
    "${CMAKE_CURRENT_BINARY_DIR}"
  )
  target_include_directories(metaflux_ggml_backend PRIVATE
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
  )
  target_compile_features(metaflux_ggml_backend PRIVATE c_std_17)
  # The plugin is loaded into the client, so it resolves ggml's ABI from the
  # client's own library rather than carrying a second copy.
  target_link_libraries(metaflux_ggml_backend PRIVATE
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
  )
  set_target_properties(metaflux_ggml_backend PROPERTIES
    PREFIX "" OUTPUT_NAME "libggml-metaflux"
  )
  install(TARGETS metaflux_ggml_backend LIBRARY DESTINATION lib)

  # The parity test loads the module exactly as the client does and checks the
  # values it produced against the same arithmetic written out independently.
  add_executable(metaflux_ggml_backend_parity tests/backend_parity.c)
  target_include_directories(metaflux_ggml_backend_parity PRIVATE
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
  )
  target_compile_features(metaflux_ggml_backend_parity PRIVATE c_std_17)
  target_link_libraries(metaflux_ggml_backend_parity PRIVATE
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
    m
    dl
  )
endif()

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

  add_library(metaflux_ggml_backend MODULE
    src/ggml_metaflux_backend.c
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
endif()

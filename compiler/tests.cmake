# Cross-layer compiler integration tests registered after L06 compute and L07 runtime.
if(TARGET metaflux_compiler_core)
  add_subdirectory(compiler/ir/tests)
endif()

add_library(
  metaflux_compiler_core STATIC
  src/cache.cpp
  src/artifact_cache.cpp
  src/io_executor.cpp
  src/relocatable_key.cpp
  src/precompiler.cpp
  src/compiler.cpp
  src/compute.cpp
  src/kernel_ir.cpp
  src/reference.cpp
)
add_library(MetaFlux::CompilerCore ALIAS metaflux_compiler_core)
add_library(MetaFlux::CompilerIr ALIAS metaflux_compiler_core)
target_link_libraries(metaflux_compiler_core PUBLIC MetaFlux::OperatorContract)

target_include_directories(
  metaflux_compiler_core
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_compile_definitions(
  metaflux_compiler_core
  PRIVATE METAFLUX_COMPILER_EPOCH=${METAFLUX_COMPILER_EPOCH}
)
metaflux_configure_target(metaflux_compiler_core CXX)
metaflux_register_component_graph_entry(
  metaflux_compiler_core
  compiler.core
  compiler-core
  CXX
)

# Cross-layer tests registered via compiler/tests.cmake after compute/runtime.

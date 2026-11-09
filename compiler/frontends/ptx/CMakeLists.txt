add_library(metaflux_compiler_ptx STATIC src/frontend.cpp src/parser.cpp)
add_library(MetaFlux::CompilerPtx ALIAS metaflux_compiler_ptx)

target_include_directories(
  metaflux_compiler_ptx
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_link_libraries(metaflux_compiler_ptx PUBLIC MetaFlux::CompilerCore)
metaflux_configure_target(metaflux_compiler_ptx CXX)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

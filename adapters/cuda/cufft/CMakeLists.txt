include(MetaFluxGeneratedFile)
include("${CMAKE_CURRENT_SOURCE_DIR}/../math_exports.cmake")

set(cufft_exports_map "${CMAKE_CURRENT_BINARY_DIR}/cufft.map")
string(
  CONCAT cufft_exports_content
  "libcufft.so.11 {\n  global:\n"
  "${METAFLUX_CUFFT_EXPORTS_SYMBOLS}"
  "  local:\n    *;\n};\n"
)
metaflux_write_if_different("${cufft_exports_map}" "${cufft_exports_content}")

find_package(Threads REQUIRED)

add_library(cufft_so SHARED ../cublas/src/provider.c src/cufft.c)
add_library(MetaFlux::AdapterCudaCufft ALIAS cufft_so)
set_target_properties(
  cufft_so
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cufft
    SOVERSION 11
    VERSION 11.2.1
    VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(
  cufft_so
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../cublas/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../cublas/src"
)
target_link_libraries(
  cufft_so
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  cufft_so
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cufft_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET cufft_so APPEND PROPERTY LINK_DEPENDS "${cufft_exports_map}")
metaflux_configure_target(cufft_so C)
metaflux_register_component_graph_entry(cufft_so adapters.cuda.cufft.abi compat-provider C)

install(
  TARGETS cufft_so
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/metaflux/providers"
  COMPONENT Provider
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_test(
    NAME metaflux.unit.provider.cufft-install-layout
    COMMAND
      "${CMAKE_COMMAND}"
      "-DINSTALL_SCRIPT=${CMAKE_CURRENT_BINARY_DIR}/cmake_install.cmake"
      "-DINSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
      "-DLIBRARY_STEM=libcufft"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/../cublas/tests/check_install_layout.cmake"
  )
  set_tests_properties(
    metaflux.unit.provider.cufft-install-layout
    PROPERTIES LABELS "abi;cufft;packaging;provider"
  )
endif()

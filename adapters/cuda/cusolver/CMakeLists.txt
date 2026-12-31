include(MetaFluxGeneratedFile)
include("${CMAKE_CURRENT_SOURCE_DIR}/../math_exports.cmake")

set(cusolver_exports_map "${CMAKE_CURRENT_BINARY_DIR}/cusolver.map")
string(
  CONCAT cusolver_exports_content
  "libcusolver.so.11 {\n  global:\n"
  "${METAFLUX_CUSOLVER_EXPORTS_SYMBOLS}"
  "  local:\n    *;\n};\n"
)
metaflux_write_if_different("${cusolver_exports_map}" "${cusolver_exports_content}")

find_package(Threads REQUIRED)

add_library(cusolver_so SHARED ../cublas/src/provider.c src/cusolver.c)
add_library(MetaFlux::AdapterCudaCusolver ALIAS cusolver_so)
set_target_properties(
  cusolver_so
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cusolver
    SOVERSION 11
    VERSION 11.7.1
    VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(
  cusolver_so
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../cublas/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../cublas/src"
)
target_link_libraries(
  cusolver_so
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  cusolver_so
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cusolver_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET cusolver_so APPEND PROPERTY LINK_DEPENDS "${cusolver_exports_map}")
metaflux_configure_target(cusolver_so C)
metaflux_register_component_graph_entry(cusolver_so adapters.cuda.cusolver.abi compat-provider C)

install(
  TARGETS cusolver_so
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/metaflux/providers"
  COMPONENT Provider
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_test(
    NAME metaflux.unit.provider.cusolver-install-layout
    COMMAND
      "${CMAKE_COMMAND}"
      "-DINSTALL_SCRIPT=${CMAKE_CURRENT_BINARY_DIR}/cmake_install.cmake"
      "-DINSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
      "-DLIBRARY_STEM=libcusolver"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/../cublas/tests/check_install_layout.cmake"
  )
  set_tests_properties(
    metaflux.unit.provider.cusolver-install-layout
    PROPERTIES LABELS "abi;cusolver;packaging;provider"
  )
endif()

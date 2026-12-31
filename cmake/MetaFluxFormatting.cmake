find_program(METAFLUX_CLANG_FORMAT_EXECUTABLE NAMES clang-format clang-format-22)

file(
  GLOB_RECURSE METAFLUX_FORMAT_SOURCES
  CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/contracts/*.h"
  "${PROJECT_SOURCE_DIR}/os/*.c"
  "${PROJECT_SOURCE_DIR}/os/*.h"
  "${PROJECT_SOURCE_DIR}/hal/*.c"
  "${PROJECT_SOURCE_DIR}/hal/*.h"
  "${PROJECT_SOURCE_DIR}/hal/*.cpp"
  "${PROJECT_SOURCE_DIR}/hal/*.hpp"
  "${PROJECT_SOURCE_DIR}/storage/*.c"
  "${PROJECT_SOURCE_DIR}/storage/*.h"
  "${PROJECT_SOURCE_DIR}/storage/*.cpp"
  "${PROJECT_SOURCE_DIR}/storage/*.hpp"
  "${PROJECT_SOURCE_DIR}/compiler/*.cpp"
  "${PROJECT_SOURCE_DIR}/compiler/*.hpp"
  "${PROJECT_SOURCE_DIR}/compute/*.c"
  "${PROJECT_SOURCE_DIR}/compute/*.h"
  "${PROJECT_SOURCE_DIR}/compute/*.cpp"
  "${PROJECT_SOURCE_DIR}/compute/*.hpp"
  "${PROJECT_SOURCE_DIR}/runtime/*.c"
  "${PROJECT_SOURCE_DIR}/runtime/*.h"
  "${PROJECT_SOURCE_DIR}/runtime/*.cpp"
  "${PROJECT_SOURCE_DIR}/runtime/*.hpp"
  "${PROJECT_SOURCE_DIR}/transport/*.c"
  "${PROJECT_SOURCE_DIR}/transport/*.h"
  "${PROJECT_SOURCE_DIR}/transport/*.cpp"
  "${PROJECT_SOURCE_DIR}/transport/*.hpp"
  "${PROJECT_SOURCE_DIR}/adapters/*.c"
  "${PROJECT_SOURCE_DIR}/adapters/*.h"
  "${PROJECT_SOURCE_DIR}/adapters/*.cpp"
  "${PROJECT_SOURCE_DIR}/adapters/*.hpp"
  "${PROJECT_SOURCE_DIR}/services/*.cpp"
  "${PROJECT_SOURCE_DIR}/services/*.hpp"
  "${PROJECT_SOURCE_DIR}/tests/*.c"
  "${PROJECT_SOURCE_DIR}/tests/*.cpp"
)

if(METAFLUX_CLANG_FORMAT_EXECUTABLE)
  add_custom_target(
    metaflux-format-check
    COMMAND "${METAFLUX_CLANG_FORMAT_EXECUTABLE}" --dry-run --Werror ${METAFLUX_FORMAT_SOURCES}
    COMMENT "Checking C and C++ formatting"
    VERBATIM
  )
else()
  add_custom_target(
    metaflux-format-check
    COMMAND "${CMAKE_COMMAND}" -E echo "clang-format 22 is required for format checks"
    COMMAND "${CMAKE_COMMAND}" -E false
    VERBATIM
  )
endif()


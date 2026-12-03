# Top-level OS Interaction Layer (pure C17, zero upward dependencies).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_subdirectory(linux)
endif()

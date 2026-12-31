add_subdirectory(client)
if(METAFLUX_BUILD_RUNTIME_CORE)
  add_subdirectory(worker)
endif()

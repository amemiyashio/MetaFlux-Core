# L04 Tiered Storage & NVMe Engine Layer.
# Depends strictly on L00 contracts/, L02 os/, and L03 hal/.

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET metaflux_os_linux_uring AND TARGET metaflux_kvtier_contract)
  add_subdirectory(blockio)
  add_subdirectory(kvstore)
  if(CMAKE_CXX_COMPILER_LOADED)
    add_subdirectory(tiering)
  endif()
endif()

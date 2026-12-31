find_package(Threads REQUIRED)

add_library(
  metaflux_storage_tiering STATIC
  src/tiering_info.cpp
)
add_library(MetaFlux::StorageTiering ALIAS metaflux_storage_tiering)

set_target_properties(
  metaflux_storage_tiering
  PROPERTIES
    EXPORT_NAME StorageTiering
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  metaflux_storage_tiering
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/hal/cpu/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_storage_tiering
  PUBLIC
    MetaFlux::StorageKvStore
    MetaFlux::StorageBlockIo
    MetaFlux::ContractsStorage
  PRIVATE
    Threads::Threads
)

metaflux_configure_target(metaflux_storage_tiering CXX)
metaflux_register_component_graph_entry(
  metaflux_storage_tiering
  storage.tiering
  l04-storage-tiering
  CXX
)

install(
  TARGETS metaflux_storage_tiering
  EXPORT MetaFluxRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_executable(metaflux_storage_tiering_test tests/tiering_unit_test.cpp)
  target_link_libraries(
    metaflux_storage_tiering_test
    PRIVATE MetaFlux::StorageTiering Threads::Threads
  )
  metaflux_configure_target(metaflux_storage_tiering_test CXX)
  add_test(
    NAME metaflux.storage.tiering.unit
    COMMAND metaflux_storage_tiering_test
  )
  set_tests_properties(
    metaflux.storage.tiering.unit
    PROPERTIES LABELS "storage;unit;nvme;tiering" TIMEOUT 60
  )
endif()

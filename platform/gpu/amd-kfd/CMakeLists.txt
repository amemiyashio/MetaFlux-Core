find_path(
  HSA_HEADER_DIR
  NAMES hsa/hsa.h
  PATHS
    $ENV{ROCM_PATH}/include
    /opt/rocm/include
)

find_library(
  HSA_RUNTIME_LIB
  NAMES hsa-runtime64
  PATHS
    $ENV{ROCM_PATH}/lib
    /opt/rocm/lib
)

find_package(Threads REQUIRED)

add_library(
  metaflux_execution_amd_kfd STATIC
  src/session.cpp
  src/device.cpp
  src/memory.cpp
  src/fence.cpp
  src/queue.cpp
  src/kernel.cpp
)
add_library(MetaFlux::ExecutionAmdKfd ALIAS metaflux_execution_amd_kfd)

target_include_directories(
  metaflux_execution_amd_kfd
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    ${HSA_HEADER_DIR}
)
target_link_libraries(
  metaflux_execution_amd_kfd
  PUBLIC MetaFlux::ExecutionAmdKfdCore MetaFlux::BackendPluginApi
  PRIVATE ${CMAKE_DL_LIBS} Threads::Threads ${HSA_RUNTIME_LIB}
)
if(DEFINED ENV{ROCM_PATH})
  target_link_options(metaflux_execution_amd_kfd PUBLIC "-Wl,-rpath,$ENV{ROCM_PATH}/lib")
endif()
set_target_properties(metaflux_execution_amd_kfd PROPERTIES EXPORT_NAME ExecutionAmdKfd)
metaflux_configure_target(metaflux_execution_amd_kfd CXX)

add_library(metaflux_execution_amd_kfd_plugin SHARED src/plugin_c_api.cpp)
set_target_properties(
  metaflux_execution_amd_kfd_plugin
  PROPERTIES OUTPUT_NAME "metaflux_platform_amd_kfd"
)
target_link_libraries(
  metaflux_execution_amd_kfd_plugin
  PRIVATE MetaFlux::ExecutionAmdKfd MetaFlux::BackendPluginApi
)
metaflux_configure_target(metaflux_execution_amd_kfd_plugin CXX)
install(TARGETS metaflux_execution_amd_kfd EXPORT MetaFluxKfdTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT KfdExecution)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT KfdExecution)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

add_library(metaflux_execution_passthrough STATIC gpu_passthrough.cpp)
add_library(MetaFlux::ExecutionPassthrough ALIAS metaflux_execution_passthrough)

target_include_directories(
  metaflux_execution_passthrough
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_execution_passthrough
  PUBLIC MetaFlux::BackendPluginApi
  PRIVATE ${CMAKE_DL_LIBS}
)
metaflux_configure_target(metaflux_execution_passthrough CXX)

find_package(Threads REQUIRED)

# The packaged backend is a shared library (packaging/build.py kind
# backend-vulkan); in-tree builds keep the static archive so tests and the
# daemon link it without loader setup. Both delegate directly to Layer 2
# platform/vulkan-uni with zero compile-time libvulkan linkage.
if(METAFLUX_VULKAN_BACKEND_SHARED)
  set(METAFLUX_VULKAN_BACKEND_LIBRARY_TYPE SHARED)
else()
  set(METAFLUX_VULKAN_BACKEND_LIBRARY_TYPE STATIC)
endif()

add_library(
  metaflux_execution_vulkan ${METAFLUX_VULKAN_BACKEND_LIBRARY_TYPE}
  src/plugin_c_api.cpp
)
add_library(MetaFlux::ExecutionVulkan ALIAS metaflux_execution_vulkan)
set_target_properties(metaflux_execution_vulkan PROPERTIES OUTPUT_NAME metaflux_vulkan_backend)
metaflux_register_component_graph_entry(
  metaflux_execution_vulkan execution.vulkan backend-runtime CXX
)

target_include_directories(
  metaflux_execution_vulkan
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/contracts/plugin/backend/v1/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_execution_vulkan
  PRIVATE MetaFlux::PlatformVulkanUni MetaFlux::BackendPluginApi Threads::Threads
)
if(METAFLUX_VULKAN_BACKEND_SHARED)
  # The packaged shared backend stays within the glibc-2.31 generic artifact
  # policy: no private libstdc++/libgcc runtime dependency.
  target_link_options(metaflux_execution_vulkan PRIVATE -static-libstdc++ -static-libgcc)
endif()
metaflux_configure_target(metaflux_execution_vulkan CXX)

if(NOT METAFLUX_VULKAN_BACKEND_SHARED)
  add_library(metaflux_execution_vulkan_plugin SHARED src/plugin_c_api.cpp)
  set_target_properties(
    metaflux_execution_vulkan_plugin
    PROPERTIES OUTPUT_NAME "metaflux_exec_vulkan"
  )
  target_link_libraries(
    metaflux_execution_vulkan_plugin
    PRIVATE MetaFlux::PlatformVulkanUni MetaFlux::BackendPluginApi
  )
  metaflux_configure_target(metaflux_execution_vulkan_plugin CXX)
endif()

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  find_program(
    METAFLUX_GLSLANG_VALIDATOR
    NAMES glslangValidator
    HINTS "${METAFLUX_VULKAN_SDK_DIR}/bin"
  )
  find_program(
    METAFLUX_SPIRV_VAL
    NAMES spirv-val
    HINTS "${METAFLUX_VULKAN_SDK_DIR}/bin"
  )
  set(METAFLUX_VULKAN_PIPELINE_FIXTURE "${CMAKE_CURRENT_BINARY_DIR}/metaflux-pipeline-fixture.spv")
  if(METAFLUX_GLSLANG_VALIDATOR)
    add_custom_command(
      OUTPUT "${METAFLUX_VULKAN_PIPELINE_FIXTURE}"
      COMMAND
        "${METAFLUX_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3
        -S comp -e main -o "${METAFLUX_VULKAN_PIPELINE_FIXTURE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/empty.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/empty.comp"
      VERBATIM
    )
    add_custom_target(metaflux_vulkan_pipeline_fixture
                      DEPENDS "${METAFLUX_VULKAN_PIPELINE_FIXTURE}")
    if(METAFLUX_SPIRV_VAL)
      add_dependencies(metaflux_execution_vulkan metaflux_vulkan_pipeline_fixture)
      add_test(
        NAME metaflux.backend.vulkan-spirv-validation
        COMMAND "${METAFLUX_SPIRV_VAL}" --target-env vulkan1.3
                "${METAFLUX_VULKAN_PIPELINE_FIXTURE}"
      )
      set_tests_properties(
        metaflux.backend.vulkan-spirv-validation
        PROPERTIES LABELS "backend;vulkan;compiler"
                   ENVIRONMENT "LD_LIBRARY_PATH=${METAFLUX_VULKAN_TEST_LD_LIBRARY_PATH}"
      )
    endif()

    set(METAFLUX_VULKAN_FMA_FIXTURE "${CMAKE_CURRENT_BINARY_DIR}/metaflux-fma.spv")
    add_custom_command(
      OUTPUT "${METAFLUX_VULKAN_FMA_FIXTURE}"
      COMMAND
        "${METAFLUX_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3
        -S comp -e main -o "${METAFLUX_VULKAN_FMA_FIXTURE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/fma.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/fma.comp"
      VERBATIM
    )
    add_custom_target(metaflux_vulkan_fma_fixture
                      DEPENDS "${METAFLUX_VULKAN_FMA_FIXTURE}")
    add_executable(
      metaflux_vulkan_fma_profile
      "${PROJECT_SOURCE_DIR}/tests/performance/vulkan_fma_profile.cpp"
    )
    target_include_directories(
      metaflux_vulkan_fma_profile
      PRIVATE "${PROJECT_SOURCE_DIR}/tests/performance"
    )
    target_link_libraries(
      metaflux_vulkan_fma_profile
      PRIVATE MetaFlux::PlatformVulkanUni MetaFlux::BackendPluginApi
    )
    metaflux_configure_target(metaflux_vulkan_fma_profile CXX)
    add_dependencies(metaflux_vulkan_fma_profile metaflux_vulkan_fma_fixture)
  endif()
endif()

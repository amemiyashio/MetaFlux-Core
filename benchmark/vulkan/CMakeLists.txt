if(NOT METAFLUX_BUILD_BENCHMARKS)
  return()
endif()

# Physical-device FMA compute throughput. The executable and its SPIR-V
# fixture are component-owned by the Vulkan backend (decision-0041); this
# layer only registers their benchmark entry.
if(TARGET metaflux_vulkan_fma_profile)
  get_filename_component(bench_vulkan_loader_dir "${METAFLUX_VULKAN_LIBRARY}" DIRECTORY)
  set(bench_vulkan_ld_library_path "${bench_vulkan_loader_dir}")
  foreach(implicit_library_dir IN LISTS CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
    if(implicit_library_dir MATCHES "^/nix/store/")
      string(APPEND bench_vulkan_ld_library_path ":${implicit_library_dir}")
    endif()
  endforeach()
  add_test(
    NAME metaflux.benchmark.vulkan.fma-throughput
    COMMAND
      metaflux_vulkan_fma_profile
      "$<TARGET_FILE_DIR:metaflux_vulkan_fma_profile>/metaflux-fma.spv"
      8388608
      8192
      3
  )
  set_tests_properties(metaflux.benchmark.vulkan.fma-throughput PROPERTIES
    LABELS "benchmark;benchmark-fast;vulkan"
    TIMEOUT 120
    ENVIRONMENT "LD_LIBRARY_PATH=${bench_vulkan_ld_library_path}"
  )
endif()

# LLM-shaped operator throughput (tiled SGEMM, single-head flash-style SDPA,
# RMSNorm, RoPE) on the physical device. The benchmark layer owns the operator
# shaders and the single harness executable; the backend component is only
# linked, never modified.
if(TARGET MetaFlux::VulkanBackend)
  find_program(
    METAFLUX_BENCH_GLSLANG_VALIDATOR
    NAMES glslangValidator
    HINTS "${METAFLUX_VULKAN_SDK_DIR}/bin"
  )
  if(METAFLUX_BENCH_GLSLANG_VALIDATOR)
    set(METAFLUX_BENCH_VULKAN_OPERATOR_SPIRVS "")
    foreach(bench_operator IN ITEMS gemm gemm_f16 gemm_f16_wmma sdpa rmsnorm rope)
      set(bench_operator_spirv
          "${CMAKE_CURRENT_BINARY_DIR}/metaflux-op-${bench_operator}.spv")
      add_custom_command(
        OUTPUT "${bench_operator_spirv}"
        COMMAND
          "${METAFLUX_BENCH_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3
          -S comp -e main -o "${bench_operator_spirv}"
          "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${bench_operator}.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${bench_operator}.comp"
        VERBATIM
      )
      list(APPEND METAFLUX_BENCH_VULKAN_OPERATOR_SPIRVS "${bench_operator_spirv}")
    endforeach()
    add_custom_target(
      metaflux_benchmark_vulkan_operator_spirv
      DEPENDS ${METAFLUX_BENCH_VULKAN_OPERATOR_SPIRVS}
    )
    add_executable(metaflux_vulkan_operator_tflops operator_tflops.cpp)
    target_include_directories(
      metaflux_vulkan_operator_tflops
      PRIVATE "${PROJECT_SOURCE_DIR}/plugins/backend/vulkan/runtime/src"
              "${PROJECT_SOURCE_DIR}/plugins/backend/vulkan/compiler/include"
              "${PROJECT_SOURCE_DIR}/compiler/core/include"
              "${PROJECT_SOURCE_DIR}/tests/performance"
    )
    target_link_libraries(metaflux_vulkan_operator_tflops PRIVATE MetaFlux::VulkanBackend metaflux_vulkan_compiler)
    metaflux_configure_target(metaflux_vulkan_operator_tflops CXX)
    add_dependencies(metaflux_vulkan_operator_tflops metaflux_benchmark_vulkan_operator_spirv)
    get_filename_component(bench_operator_loader_dir "${METAFLUX_VULKAN_LIBRARY}" DIRECTORY)
    set(bench_operator_ld_library_path "${bench_operator_loader_dir}")
    foreach(implicit_library_dir IN LISTS CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
      if(implicit_library_dir MATCHES "^/nix/store/")
        string(APPEND bench_operator_ld_library_path ":${implicit_library_dir}")
      endif()
    endforeach()
    add_test(
      NAME metaflux.benchmark.vulkan.operator-tflops
      COMMAND
        metaflux_vulkan_operator_tflops
        "$<TARGET_FILE_DIR:metaflux_vulkan_operator_tflops>"
    )
    set_tests_properties(metaflux.benchmark.vulkan.operator-tflops PROPERTIES
      LABELS "benchmark;benchmark-slow;vulkan"
      TIMEOUT 900
      ENVIRONMENT "LD_LIBRARY_PATH=${bench_operator_ld_library_path}"
    )
  else()
    message(STATUS "glslangValidator not found; Vulkan operator TFLOPS benchmark skipped")
  endif()
endif()

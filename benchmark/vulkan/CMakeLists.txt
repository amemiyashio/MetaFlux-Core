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

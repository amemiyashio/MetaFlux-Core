# The MetaFlux ggml backend plugin: an unmodified llama.cpp loads this through
# its own dynamic-backend path, which is the application-side entry to the
# repository's direct GPU execution. It is built from the client's pinned
# headers so the backend api_version matches the client that loads it.
if(METAFLUX_BUILD_LLAMA_BACKEND OR METAFLUX_BUILD_LLAMA_VULKAN_BACKEND)
  if(NOT METAFLUX_LLAMA_CPP_SOURCE)
    foreach(_src_cand
        "${PROJECT_SOURCE_DIR}/tmp/build/llama.cpp-source"
        "${PROJECT_SOURCE_DIR}/tmp/build/llama_cpp-backend/llama.cpp-pinned"
    )
      if(EXISTS "${_src_cand}/ggml/include/ggml.h")
        set(METAFLUX_LLAMA_CPP_SOURCE "${_src_cand}")
        break()
      endif()
    endforeach()
  endif()

  if(NOT METAFLUX_LLAMA_CPP_SOURCE OR NOT EXISTS "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include/ggml.h")
    set(METAFLUX_LLAMA_CPP_SOURCE "${PROJECT_SOURCE_DIR}/tmp/build/llama_cpp-backend/llama.cpp-pinned")
    set(_pin_manifest "${PROJECT_SOURCE_DIR}/toolchains/llama-cpp-client-1.json")
    execute_process(
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/materialize_client_headers.py"
        "${_pin_manifest}" "${PROJECT_SOURCE_DIR}/tmp/build/llama_cpp-backend" "${METAFLUX_LLAMA_CPP_SOURCE}"
      RESULT_VARIABLE _mat_rc
    )
    if(NOT _mat_rc EQUAL 0)
      message(FATAL_ERROR "Failed to materialize pinned llama.cpp client headers")
    endif()
  endif()

  if(NOT METAFLUX_LLAMA_CPP_LIBRARY)
    foreach(_lib_cand
        "${PROJECT_SOURCE_DIR}/tmp/build/llama.cpp-client/bin/libggml-base.so"
        "${PROJECT_SOURCE_DIR}/tmp/build/llama.cpp-client/lib/libggml-base.so"
    )
      if(EXISTS "${_lib_cand}")
        set(METAFLUX_LLAMA_CPP_LIBRARY "${_lib_cand}")
        break()
      endif()
    endforeach()
  endif()
  if(NOT METAFLUX_LLAMA_CPP_LIBRARY OR NOT EXISTS "${METAFLUX_LLAMA_CPP_LIBRARY}")
    message(FATAL_ERROR
      "METAFLUX_BUILD_LLAMA_BACKEND/METAFLUX_BUILD_LLAMA_VULKAN_BACKEND needs METAFLUX_LLAMA_CPP_LIBRARY. "
      "Please build the manifest-pinned client in tmp/build/llama.cpp-client using adapters/ggml/build.sh")
  endif()
endif()

if(METAFLUX_BUILD_LLAMA_BACKEND)

  # The repository's KFD bridge and kernel code object are what the module
  # executes with, so they are compiled into it rather than reached through the
  # CUDA provider: the loading client is meant to have no CUDA library in its
  # path at all.

  set(_kfd_bridge_dir "${PROJECT_SOURCE_DIR}/hal/gpu/amd-kfd/bridge/include")
  # Resolve only the declared Flake ROCm environment, never an arbitrary store match.
  find_path(_hsa_include_dir NAMES hsa/hsa.h PATHS "$ENV{ROCM_PATH}/include" NO_DEFAULT_PATH)
  find_library(_hsa_runtime NAMES hsa-runtime64 PATHS "$ENV{ROCM_PATH}/lib" NO_DEFAULT_PATH)
  if(NOT _hsa_include_dir OR NOT _hsa_runtime)
    message(FATAL_ERROR "The task's rocm Nix shell must provide HSA headers and runtime")
  endif()

  add_library(metaflux_adapter_ggml MODULE
    src/ggml_metaflux_backend.c
    src/ggml_metaflux_buffer.c
    src/ggml_metaflux_fusion.c
    src/ggml_metaflux_kvtier.c
    src/metaflux_matmul.c
    src/metaflux_quant.c
    src/metaflux_ops.c
  )
  add_library(MetaFlux::AdapterGgml ALIAS metaflux_adapter_ggml)
  # The bridge loads the runtime with dlopen, so the module carries the search
  # path instead of a link dependency the linker would drop as unused.
  get_filename_component(_hsa_runtime_dir "${_hsa_runtime}" DIRECTORY)
  target_link_options(metaflux_adapter_ggml PRIVATE "-Wl,-rpath,${_hsa_runtime_dir}")
  target_include_directories(metaflux_adapter_ggml PRIVATE
    "${_kfd_bridge_dir}"
    "${_hsa_include_dir}"
    "${CMAKE_CURRENT_BINARY_DIR}"
  )
  target_include_directories(metaflux_adapter_ggml PRIVATE
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
  )
  target_compile_features(metaflux_adapter_ggml PRIVATE c_std_17)
  # The plugin is loaded into the client, so it resolves ggml's ABI from the
  # client's own library rather than carrying a second copy.
  target_link_libraries(metaflux_adapter_ggml PRIVATE
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
    MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::RuntimeAmd MetaFlux::RuntimeExecution
    MetaFlux::ExecutionAmdKfdBridge
    MetaFlux::TransportBlockIo
    MetaFlux::TransportKvStore
  )
  set_target_properties(metaflux_adapter_ggml PROPERTIES
    PREFIX "" OUTPUT_NAME "libggml-metaflux"
  )
  metaflux_register_component_graph_entry(metaflux_adapter_ggml adapters.ggml l09-adapter C)
  install(TARGETS metaflux_adapter_ggml LIBRARY DESTINATION lib)

  if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  # The parity test loads the module exactly as the client does and checks the
  # values it produced against the same arithmetic written out independently.
  add_executable(metaflux_adapter_ggml_parity tests/backend_parity.c)
  target_include_directories(metaflux_adapter_ggml_parity PRIVATE
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
  )
  target_compile_features(metaflux_adapter_ggml_parity PRIVATE c_std_17)
  target_link_libraries(metaflux_adapter_ggml_parity PRIVATE
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
    m
    dl
  )

  add_executable(metaflux_ggml_w4a16_parity tests/test_w4a16_route.c)
  add_executable(metaflux_ggml_affine_parity tests/test_affine_route.c)
  target_include_directories(metaflux_ggml_affine_parity PRIVATE
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include" "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src")
  target_link_libraries(metaflux_ggml_affine_parity PRIVATE "${METAFLUX_LLAMA_CPP_LIBRARY}" m dl)

  add_executable(metaflux_attention_audit_test tests/test_attention_audit.c src/metaflux_ops.c)
  target_include_directories(metaflux_attention_audit_test PRIVATE
    src "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include" "${_kfd_bridge_dir}" "${_hsa_include_dir}")
  target_compile_features(metaflux_attention_audit_test PRIVATE c_std_17)
  target_link_libraries(metaflux_attention_audit_test PRIVATE "${METAFLUX_LLAMA_CPP_LIBRARY}"
    MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::RuntimeAmd MetaFlux::RuntimeExecution m)
  target_link_options(metaflux_attention_audit_test PRIVATE "-Wl,--allow-multiple-definition")

  add_executable(metaflux_rdna3_sampling_batch_invariant_test tests/test_rdna3_sampling_batch_invariant.c)
  target_include_directories(metaflux_rdna3_sampling_batch_invariant_test PRIVATE
    "${_kfd_bridge_dir}" "${_hsa_include_dir}")
  target_compile_features(metaflux_rdna3_sampling_batch_invariant_test PRIVATE c_std_17)
  target_link_options(metaflux_rdna3_sampling_batch_invariant_test PRIVATE "-Wl,-rpath,${_hsa_runtime_dir}")
  target_link_libraries(metaflux_rdna3_sampling_batch_invariant_test PRIVATE
    MetaFlux::ComputeAmdRdna3Dispatch MetaFlux::RuntimeAmd MetaFlux::RuntimeExecution
    MetaFlux::ExecutionAmdKfdBridge m)
  target_include_directories(metaflux_ggml_w4a16_parity PRIVATE
    "${PROJECT_SOURCE_DIR}/compute/kernels/amd-rdna3/dispatch/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
  )
  target_compile_features(metaflux_ggml_w4a16_parity PRIVATE c_std_17)
  target_link_libraries(metaflux_ggml_w4a16_parity PRIVATE
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
    m
    dl
  )

  get_filename_component(_client_lib_dir "${METAFLUX_LLAMA_CPP_LIBRARY}" DIRECTORY)
  find_library(_llama_client_library NAMES llama PATHS "${_client_lib_dir}" NO_DEFAULT_PATH REQUIRED)
  find_library(_ggml_client_library NAMES ggml PATHS "${_client_lib_dir}" NO_DEFAULT_PATH)
  add_executable(metaflux_serving_quality tests/serving_quality.cpp)
  add_executable(metaflux_gpu_residency tests/gpu_residency.cpp)
  target_include_directories(metaflux_gpu_residency PRIVATE "${METAFLUX_LLAMA_CPP_SOURCE}/include" "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include")
  target_compile_features(metaflux_gpu_residency PRIVATE cxx_std_17)
  target_link_libraries(metaflux_gpu_residency PRIVATE "${_llama_client_library}" "${_ggml_client_library}" "${METAFLUX_LLAMA_CPP_LIBRARY}" dl)
  target_include_directories(metaflux_serving_quality PRIVATE "${METAFLUX_LLAMA_CPP_SOURCE}/include" "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include")
  target_compile_features(metaflux_serving_quality PRIVATE cxx_std_17)
  target_link_libraries(metaflux_serving_quality PRIVATE "${_llama_client_library}" "${_ggml_client_library}" "${METAFLUX_LLAMA_CPP_LIBRARY}")
  add_custom_command(TARGET metaflux_serving_quality POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink "${_client_lib_dir}/libggml-cpu.so" "$<TARGET_FILE_DIR:metaflux_serving_quality>/libggml-cpu.so"
  )

  add_executable(metaflux_serving_selection tests/serving_selection.cpp)
  target_include_directories(metaflux_serving_selection PRIVATE "${METAFLUX_LLAMA_CPP_SOURCE}/include" "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include")
  target_compile_features(metaflux_serving_selection PRIVATE cxx_std_17)
  target_link_libraries(metaflux_serving_selection PRIVATE "${_llama_client_library}" "${_ggml_client_library}" "${METAFLUX_LLAMA_CPP_LIBRARY}" dl)

  add_executable(metaflux_kl_self_consistency tests/kl_self_consistency.cpp)
  target_include_directories(metaflux_kl_self_consistency PRIVATE
    "${METAFLUX_LLAMA_CPP_SOURCE}/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
  )
  target_compile_features(metaflux_kl_self_consistency PRIVATE cxx_std_17)
  target_link_libraries(metaflux_kl_self_consistency PRIVATE
    MetaFlux::ComputeDispatch
    "${_llama_client_library}"
    "${_ggml_client_library}"
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
    dl
  )


  if(BUILD_TESTING)
    add_executable(metaflux_kfd_bridge_regression
      tests/kfd_bridge_regression.c
      "${PROJECT_SOURCE_DIR}/hal/gpu/amd-kfd/bridge/src/power_policy_state.c")
    target_include_directories(metaflux_kfd_bridge_regression PRIVATE "${_hsa_include_dir}" "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include" "${PROJECT_SOURCE_DIR}/hal/gpu/amd-kfd/bridge/include")
    target_link_libraries(metaflux_kfd_bridge_regression PRIVATE dl)
    add_test(NAME metaflux.bld
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_serving_build.py")
    set_tests_properties(metaflux.bld PROPERTIES LABELS "check:serving-baseline;check:w4a16-route")
    add_test(NAME metaflux.kver
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernel_blob.py")
    set_tests_properties(metaflux.kver PROPERTIES LABELS "check:serving-baseline")
    add_test(NAME metaflux.ksrc
      COMMAND python3 "${PROJECT_SOURCE_DIR}/compute/kernels/amd-rdna3/tools/generate_kernel_blob.py" --check)
    set_tests_properties(metaflux.ksrc PROPERTIES LABELS "check:serving-baseline")
    add_test(NAME metaflux.kfd COMMAND metaflux_kfd_bridge_regression)
    set_tests_properties(metaflux.kfd PROPERTIES LABELS "check:serving-baseline")

    add_executable(metaflux_scratch_padding_regression tests/scratch_padding_regression.c)
    target_include_directories(metaflux_scratch_padding_regression PRIVATE
      "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
      "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_compile_features(metaflux_scratch_padding_regression PRIVATE c_std_17)
    target_link_libraries(metaflux_scratch_padding_regression PRIVATE
      "${METAFLUX_LLAMA_CPP_LIBRARY}"
      m
      dl
    )
    add_test(NAME metaflux.scratch_pad
      COMMAND metaflux_scratch_padding_regression "$<TARGET_FILE:metaflux_adapter_ggml>")
    set_tests_properties(metaflux.scratch_pad PROPERTIES
      LABELS "check:serving-baseline;check:w4a16-route;check:kfd-driver-repair" RESOURCE_LOCK "metaflux-gfx1103")

    add_executable(metaflux_prefill_mapping_regression
      tests/prefill_mapping_regression.c
      "${PROJECT_SOURCE_DIR}/hal/gpu/amd-kfd/bridge/src/power_policy_state.c")
    target_include_directories(metaflux_prefill_mapping_regression PRIVATE
      "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
      "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${PROJECT_SOURCE_DIR}/hal/gpu/amd-kfd/bridge/include"
    )
    target_compile_features(metaflux_prefill_mapping_regression PRIVATE c_std_17)
    target_link_libraries(metaflux_prefill_mapping_regression PRIVATE
      dl
    )
    add_test(NAME metaflux.prefill_map
      COMMAND metaflux_prefill_mapping_regression)
    set_tests_properties(metaflux.prefill_map PROPERTIES
      LABELS "check:serving-baseline;check:w4a16-route" RESOURCE_LOCK "metaflux-gfx1103")

    add_test(
      NAME metaflux.serving-baseline.parity
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/serving_acceptance.py" parity
        --suite operators --binary "$<TARGET_FILE:metaflux_adapter_ggml_parity>" --module "$<TARGET_FILE:metaflux_adapter_ggml>"
    )
    set_tests_properties(metaflux.serving-baseline.parity PROPERTIES
      LABELS "check:serving-baseline" RESOURCE_LOCK "metaflux-gfx1103"
    )

    add_test(
      NAME metaflux.serving-baseline.direct_route
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/serving_acceptance.py" serving
    )
    set_tests_properties(metaflux.serving-baseline.direct_route PROPERTIES
      LABELS "check:serving-baseline"
      ENVIRONMENT "METAFLUX_GGML_BACKEND_PATH=$<TARGET_FILE:metaflux_adapter_ggml>;METAFLUX_QUALITY_BINARY=$<TARGET_FILE:metaflux_serving_quality>"
      RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 7200
    )

    add_test(
      NAME metaflux.w4a16-route.parity
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/serving_acceptance.py" parity
        --binary "$<TARGET_FILE:metaflux_ggml_w4a16_parity>" --module "$<TARGET_FILE:metaflux_adapter_ggml>"
    )
    set_tests_properties(metaflux.w4a16-route.parity PROPERTIES
      LABELS "check:w4a16-route"
      RESOURCE_LOCK "metaflux-gfx1103"
    )

    add_test(
      NAME metaflux.w4a16-route.direct_route
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/serving_acceptance.py" serving
    )
    set_tests_properties(metaflux.w4a16-route.direct_route PROPERTIES
      LABELS "check:w4a16-route"
      DEPENDS "metaflux.w4a16-route.parity"
      ENVIRONMENT "METAFLUX_GGML_BACKEND_PATH=$<TARGET_FILE:metaflux_adapter_ggml>;METAFLUX_QUALITY_BINARY=$<TARGET_FILE:metaflux_serving_quality>"
      RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 7200
    )
  endif()
  endif()
endif()

if(TARGET metaflux_kfd_bridge_regression)
  target_link_libraries(metaflux_kfd_bridge_regression PRIVATE MetaFlux::ExecutionAmdKfdCore MetaFlux::BackendPluginApi MetaFlux::AmdPower)
endif()

if(TARGET metaflux_prefill_mapping_regression)
  target_link_libraries(metaflux_prefill_mapping_regression PRIVATE MetaFlux::ExecutionAmdKfdCore MetaFlux::BackendPluginApi MetaFlux::AmdPower)
endif()

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS AND TARGET metaflux_adapter_ggml)
  add_test(NAME metaflux.gpu-compute.affine
    COMMAND metaflux_ggml_affine_parity "$<TARGET_FILE:metaflux_adapter_ggml>")
  set_tests_properties(metaflux.gpu-compute.affine PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 600)
  foreach(_audit_case unset zero budget)
    add_test(NAME metaflux.gpu-compute.attention-audit-${_audit_case}
      COMMAND metaflux_attention_audit_test ${_audit_case})
    set_tests_properties(metaflux.gpu-compute.attention-audit-${_audit_case} PROPERTIES TIMEOUT 30)
  endforeach()
  add_test(NAME metaflux.compute-routing.ggml-ops
    COMMAND metaflux_adapter_ggml_parity "$<TARGET_FILE:metaflux_adapter_ggml>")
  add_test(NAME metaflux.compute-routing.sampling-batch-invariant
    COMMAND metaflux_rdna3_sampling_batch_invariant_test)
  set_tests_properties(metaflux.compute-routing.sampling-batch-invariant
    PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 300)
  add_test(NAME metaflux.compute-routing.ggml-w4
    COMMAND metaflux_ggml_w4a16_parity "$<TARGET_FILE:metaflux_adapter_ggml>")
  set_tests_properties(metaflux.compute-routing.ggml-ops metaflux.compute-routing.ggml-w4
    PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 600)
endif()

if(METAFLUX_BUILD_LLAMA_VULKAN_BACKEND)
  if(NOT TARGET MetaFlux::ComputeVulkanUniDirect)
    message(FATAL_ERROR
      "METAFLUX_BUILD_LLAMA_VULKAN_BACKEND requires METAFLUX_BUILD_VULKAN_UNI_PLATFORM=ON "
      "and METAFLUX_BUILD_COMPUTE_CORE=ON")
  endif()

  add_library(metaflux_adapter_ggml_vulkan MODULE
    src/ggml_metaflux_backend.c
    src/ggml_metaflux_buffer.c
    src/ggml_metaflux_fusion.c
    src/ggml_metaflux_kvtier.c
    src/metaflux_matmul.c
    src/metaflux_quant.c
    src/metaflux_ops.c
  )
  add_library(MetaFlux::AdapterGgmlVulkan ALIAS metaflux_adapter_ggml_vulkan)
  target_compile_definitions(metaflux_adapter_ggml_vulkan PRIVATE METAFLUX_GGML_BACKEND_VULKAN=1)
  target_include_directories(metaflux_adapter_ggml_vulkan PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
    "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
  )
  target_compile_features(metaflux_adapter_ggml_vulkan PRIVATE c_std_17)
  target_link_libraries(metaflux_adapter_ggml_vulkan PRIVATE
    "${METAFLUX_LLAMA_CPP_LIBRARY}"
    MetaFlux::ComputeVulkanUniDirect
    MetaFlux::AmdPower
    MetaFlux::TransportBlockIo
    MetaFlux::TransportKvStore
    m
    dl
  )
  set_target_properties(metaflux_adapter_ggml_vulkan PROPERTIES
    PREFIX "" OUTPUT_NAME "libggml-metaflux-vulkan"
    LINKER_LANGUAGE CXX
  )
  # Optional CXX-linked llama.cpp MODULE backend (dlopen'd by llama-server);
  # intentionally outside the pure-C17 adapters.* application-host closure.
  install(TARGETS metaflux_adapter_ggml_vulkan LIBRARY DESTINATION lib)

  if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
    if(NOT TARGET metaflux_adapter_ggml_parity)
      add_executable(metaflux_adapter_ggml_parity tests/backend_parity.c)
      target_include_directories(metaflux_adapter_ggml_parity PRIVATE
        "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
        "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
      )
      target_compile_features(metaflux_adapter_ggml_parity PRIVATE c_std_17)
      target_link_libraries(metaflux_adapter_ggml_parity PRIVATE "${METAFLUX_LLAMA_CPP_LIBRARY}" m dl)
    endif()
    if(NOT TARGET metaflux_ggml_w4a16_parity)
      add_executable(metaflux_ggml_w4a16_parity tests/test_w4a16_route.c)
      target_include_directories(metaflux_ggml_w4a16_parity PRIVATE
        "${PROJECT_SOURCE_DIR}/compute/kernels/amd-rdna3/dispatch/include"
        "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
        "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
      )
      target_compile_features(metaflux_ggml_w4a16_parity PRIVATE c_std_17)
      target_link_libraries(metaflux_ggml_w4a16_parity PRIVATE "${METAFLUX_LLAMA_CPP_LIBRARY}" m dl)
    endif()
    if(NOT TARGET metaflux_ggml_affine_parity)
      add_executable(metaflux_ggml_affine_parity tests/test_affine_route.c)
      target_include_directories(metaflux_ggml_affine_parity PRIVATE
        "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
        "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
      )
      target_compile_features(metaflux_ggml_affine_parity PRIVATE c_std_17)
      target_link_libraries(metaflux_ggml_affine_parity PRIVATE "${METAFLUX_LLAMA_CPP_LIBRARY}" m dl)
    endif()
    add_executable(metaflux_vulkan_affine_parity tests/test_vulkan_affine_parity.c)
    target_include_directories(metaflux_vulkan_affine_parity PRIVATE
      "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
      "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/src"
    )
    target_compile_features(metaflux_vulkan_affine_parity PRIVATE c_std_17)
    target_link_libraries(metaflux_vulkan_affine_parity PRIVATE "${METAFLUX_LLAMA_CPP_LIBRARY}" m dl)
    add_test(NAME metaflux.vulkan-uni.ggml-ops
      COMMAND metaflux_adapter_ggml_parity "$<TARGET_FILE:metaflux_adapter_ggml_vulkan>")
    add_test(NAME metaflux.vulkan-uni.ggml-w4
      COMMAND metaflux_ggml_w4a16_parity "$<TARGET_FILE:metaflux_adapter_ggml_vulkan>")
    add_test(NAME metaflux.vulkan-uni.ggml-affine
      COMMAND metaflux_vulkan_affine_parity "$<TARGET_FILE:metaflux_adapter_ggml_vulkan>")
    set_tests_properties(metaflux.vulkan-uni.ggml-ops metaflux.vulkan-uni.ggml-w4 metaflux.vulkan-uni.ggml-affine
      PROPERTIES RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 600)

    add_executable(metaflux_vulkan_kv_nvme_dma_test tests/test_vulkan_kv_nvme_dma.c)
    target_compile_features(metaflux_vulkan_kv_nvme_dma_test PRIVATE c_std_17)
    target_link_libraries(metaflux_vulkan_kv_nvme_dma_test PRIVATE
      MetaFlux::ComputeVulkanUniDirect
      MetaFlux::TransportKvStore
      MetaFlux::TransportBlockIo
      m
      dl
    )
    set_target_properties(metaflux_vulkan_kv_nvme_dma_test PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME metaflux.vulkan-uni.kv-nvme-dma
      COMMAND metaflux_vulkan_kv_nvme_dma_test)
    set_tests_properties(metaflux.vulkan-uni.kv-nvme-dma
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;integration;check:vulkan-kv-nvme-dma"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 120)

    add_executable(metaflux_vulkan_sparse_moe_e2e_test tests/test_vulkan_sparse_moe_e2e.c)
    target_compile_features(metaflux_vulkan_sparse_moe_e2e_test PRIVATE c_std_17)
    target_link_libraries(metaflux_vulkan_sparse_moe_e2e_test PRIVATE
      MetaFlux::ComputeVulkanUniDirect
      MetaFlux::TransportKvStore
      MetaFlux::TransportBlockIo
      m
      dl
    )
    set_target_properties(metaflux_vulkan_sparse_moe_e2e_test PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME metaflux.vulkan-uni.kv-sparse-moe-e2e
      COMMAND metaflux_vulkan_sparse_moe_e2e_test)
    set_tests_properties(metaflux.vulkan-uni.kv-sparse-moe-e2e
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;moe;integration;check:vulkan-kv-sparse-moe-e2e"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 120)

    add_executable(metaflux_vulkan_64k_nvme_paged_attn_test tests/test_vulkan_64k_nvme_paged_attn.c)
    target_compile_features(metaflux_vulkan_64k_nvme_paged_attn_test PRIVATE c_std_17)
    target_link_libraries(metaflux_vulkan_64k_nvme_paged_attn_test PRIVATE
      MetaFlux::ComputeVulkanUniDirect
      MetaFlux::TransportKvStore
      MetaFlux::TransportBlockIo
      m
      dl
    )
    set_target_properties(metaflux_vulkan_64k_nvme_paged_attn_test PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME metaflux.vulkan-uni.kv-64k-nvme-paged-attn
      COMMAND metaflux_vulkan_64k_nvme_paged_attn_test)
    set_tests_properties(metaflux.vulkan-uni.kv-64k-nvme-paged-attn
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;integration;check:vulkan-kv-64k-nvme-paged-attn"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 180)

    add_executable(metaflux_vulkan_moe_q4k_nvme_test tests/test_vulkan_moe_q4k_nvme.c)
    target_compile_features(metaflux_vulkan_moe_q4k_nvme_test PRIVATE c_std_17)
    target_link_libraries(metaflux_vulkan_moe_q4k_nvme_test PRIVATE
      MetaFlux::ComputeVulkanUniDirect
      MetaFlux::TransportKvStore
      MetaFlux::TransportBlockIo
      m
      dl
    )
    set_target_properties(metaflux_vulkan_moe_q4k_nvme_test PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME metaflux.vulkan-uni.moe-q4k-nvme-tier
      COMMAND metaflux_vulkan_moe_q4k_nvme_test)
    set_tests_properties(metaflux.vulkan-uni.moe-q4k-nvme-tier
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;moe;integration;check:vulkan-moe-q4k-nvme-tier"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 180)

    add_executable(metaflux_vulkan_general_ooc_gemm_nvme_test
      tests/test_vulkan_general_ooc_gemm_nvme.c)
    target_compile_features(metaflux_vulkan_general_ooc_gemm_nvme_test PRIVATE c_std_17)
    target_link_libraries(metaflux_vulkan_general_ooc_gemm_nvme_test PRIVATE
      MetaFlux::ComputeVulkanUniDirect
      MetaFlux::TransportKvStore
      MetaFlux::TransportBlockIo
      m
      dl
    )
    set_target_properties(metaflux_vulkan_general_ooc_gemm_nvme_test PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME metaflux.vulkan-uni.general-ooc-gemm-nvme
      COMMAND metaflux_vulkan_general_ooc_gemm_nvme_test)
    set_tests_properties(metaflux.vulkan-uni.general-ooc-gemm-nvme
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;integration"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 180)

    add_test(NAME metaflux.vulkan-uni.ggml-nvme-integrated
      COMMAND metaflux_adapter_ggml_parity "$<TARGET_FILE:metaflux_adapter_ggml_vulkan>")
    set_tests_properties(metaflux.vulkan-uni.ggml-nvme-integrated
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;ggml;integration;check:vulkan-ggml-nvme-integrated"
                 ENVIRONMENT "METAFLUX_NVME_AUTO=1;METAFLUX_NVME_MOE_TIER=1;METAFLUX_NVME_MOE_EXEC=1;METAFLUX_NVME_MOE_HOT_SLOTS=8;METAFLUX_NVME_SPARSE_EXEC=1;METAFLUX_NVME_SPARSE_MIN_CTX=10000;METAFLUX_VERIFY_NVME_TELEMETRY=1;METAFLUX_NVME_DIR=${CMAKE_CURRENT_BINARY_DIR}/nvme_int_tmp;METAFLUX_NVME_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/nvme_int_tmp"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 600)

    add_test(NAME metaflux.vulkan-uni.ggml-nvme-paged
      COMMAND metaflux_adapter_ggml_parity "$<TARGET_FILE:metaflux_adapter_ggml_vulkan>")
    set_tests_properties(metaflux.vulkan-uni.ggml-nvme-paged
      PROPERTIES LABELS "vulkan;vulkan-uni;nvme;ggml;integration;check:vulkan-ggml-nvme-paged"
                 ENVIRONMENT "METAFLUX_NVME_AUTO=1;METAFLUX_NVME_MOE_TIER=1;METAFLUX_NVME_MOE_EXEC=1;METAFLUX_NVME_MOE_HOT_SLOTS=8;METAFLUX_NVME_PAGED_EXEC=1;METAFLUX_NVME_PAGED_FORCE_COLD=1;METAFLUX_NVME_PAGED_HOT_SLOTS=64;METAFLUX_NVME_SPARSE_MIN_CTX=10000;METAFLUX_VERIFY_NVME_TELEMETRY=1;METAFLUX_NVME_DIR=${CMAKE_CURRENT_BINARY_DIR}/nvme_paged_tmp;METAFLUX_NVME_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/nvme_paged_tmp"
                 RESOURCE_LOCK "metaflux-gfx1103" TIMEOUT 600)
    set_tests_properties(metaflux.vulkan-uni.ggml-w4
      PROPERTIES ENVIRONMENT "MF_METAFLUX_W4_WMMA16=0")
    if(NOT TARGET metaflux_kl_self_consistency)
      get_filename_component(_vk_client_lib_dir "${METAFLUX_LLAMA_CPP_LIBRARY}" DIRECTORY)
      find_library(_vk_llama_client_library NAMES llama PATHS "${_vk_client_lib_dir}" NO_DEFAULT_PATH)
      find_library(_vk_ggml_client_library NAMES ggml PATHS "${_vk_client_lib_dir}" NO_DEFAULT_PATH)
      if(_vk_llama_client_library AND _vk_ggml_client_library)
        add_executable(metaflux_kl_self_consistency tests/kl_self_consistency.cpp)
        target_include_directories(metaflux_kl_self_consistency PRIVATE
          "${METAFLUX_LLAMA_CPP_SOURCE}/include"
          "${METAFLUX_LLAMA_CPP_SOURCE}/ggml/include"
        )
        target_compile_features(metaflux_kl_self_consistency PRIVATE cxx_std_17)
        target_link_libraries(metaflux_kl_self_consistency PRIVATE
          MetaFlux::ComputeDispatch
          "${_vk_llama_client_library}"
          "${_vk_ggml_client_library}"
          "${METAFLUX_LLAMA_CPP_LIBRARY}"
          dl
        )
      endif()
    endif()
  endif()
endif()

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS AND CMAKE_CXX_COMPILER_LOADED)
  add_executable(metaflux_adaptive_draft_policy_test adaptive_draft/policy_test.cpp)
  target_include_directories(metaflux_adaptive_draft_policy_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/adaptive_draft"
  )
  target_compile_features(metaflux_adaptive_draft_policy_test PRIVATE cxx_std_20)
  add_test(NAME metaflux.adapters.ggml.adaptive-draft-policy
    COMMAND metaflux_adaptive_draft_policy_test)
  set_tests_properties(metaflux.adapters.ggml.adaptive-draft-policy
    PROPERTIES LABELS "adapters;ggml;adaptive-draft")
endif()

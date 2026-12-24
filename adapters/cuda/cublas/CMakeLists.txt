include(MetaFluxGeneratedFile)

set(cublas_exports_map "${CMAKE_CURRENT_BINARY_DIR}/cublas.map")
string(
  CONCAT cublas_exports_content
  "libcublas.so.12 {\n  global:\n"
  "    cublasCreate_v2;\n    cublasDestroy_v2;\n"
  "    cublasGetVersion_v2;\n    cublasGetProperty;\n    cublasGetCudartVersion;\n"
  "    cublasSetWorkspace_v2;\n    cublasSetStream_v2;\n    cublasGetStream_v2;\n"
  "    cublasGetPointerMode_v2;\n    cublasSetPointerMode_v2;\n"
  "    cublasGetMathMode;\n    cublasSetMathMode;\n"
  "    cublasGetStatusName;\n    cublasGetStatusString;\n"
  "    cublasSgemm_v2;\n    cublasHgemm;\n    cublasHgemm_v2;\n"
  "    cublasGemmEx;\n    cublasSgemmEx;\n    cublasGemmStridedBatchedEx;\n"
  "    cublasSgemmStridedBatched;\n    cublasSgemv_v2;\n"
  "    cublasDgemm_v2;\n    cublasCgemm_v2;\n    cublasZgemm_v2;\n"
  "    cublasDgemv_v2;\n    cublasCgemv_v2;\n    cublasZgemv_v2;\n"
  "    cublasSdot_v2;\n    cublasDdot_v2;\n    cublasCdotu_v2;\n    cublasCdotc_v2;\n"
  "    cublasZdotu_v2;\n    cublasZdotc_v2;\n    cublasDotEx;\n"
  "    cublasStrsm_v2;\n    cublasDtrsm_v2;\n    cublasCtrsm_v2;\n    cublasZtrsm_v2;\n"
  "    cublasStrsmBatched;\n    cublasDtrsmBatched;\n    cublasCtrsmBatched;\n    cublasZtrsmBatched;\n"
  "    cublasSgelsBatched;\n    cublasDgelsBatched;\n    cublasCgelsBatched;\n    cublasZgelsBatched;\n"
  "    cublasSgeqrfBatched;\n    cublasDgeqrfBatched;\n    cublasCgeqrfBatched;\n    cublasZgeqrfBatched;\n"
  "    cublasSgetrfBatched;\n    cublasDgetrfBatched;\n    cublasCgetrfBatched;\n    cublasZgetrfBatched;\n"
  "    cublasSgetrsBatched;\n    cublasDgetrsBatched;\n    cublasCgetrsBatched;\n    cublasZgetrsBatched;\n"
  "    cublasDgemmStridedBatched;\n    cublasCgemmStridedBatched;\n    cublasZgemmStridedBatched;\n"
  "    cublasSasum_v2;\n    cublasSaxpy_v2;\n    cublasScopy_v2;\n    cublasSnrm2_v2;\n    cublasSscal_v2;\n    cublasSswap_v2;\n"
  "    cublasDasum_v2;\n    cublasDaxpy_v2;\n    cublasDcopy_v2;\n    cublasDnrm2_v2;\n    cublasDscal_v2;\n    cublasDswap_v2;\n"
  "    cublasCaxpy_v2;\n    cublasCcopy_v2;\n    cublasCscal_v2;\n    cublasCswap_v2;\n"
  "    cublasZaxpy_v2;\n    cublasZcopy_v2;\n    cublasZscal_v2;\n    cublasZswap_v2;\n"
  "    cublasIsamax_v2;\n    cublasIdamax_v2;\n    cublasIcamax_v2;\n    cublasIzamax_v2;\n"
  "    cublasIsamin_v2;\n    cublasIdamin_v2;\n    cublasIcamin_v2;\n    cublasIzamin_v2;\n"
  "    cublasSetVectorAsync;\n    cublasGetVectorAsync;\n    cublasSetMatrixAsync;\n    cublasGetMatrixAsync;\n"
  "    cublasSgemmBatched;\n    cublasDgemmBatched;\n    cublasCgemmBatched;\n    cublasZgemmBatched;\n"
  "  local:\n    *;\n};\n"
)
metaflux_write_if_different("${cublas_exports_map}" "${cublas_exports_content}")

set(cublaslt_exports_map "${CMAKE_CURRENT_BINARY_DIR}/cublaslt.map")
string(
  CONCAT cublaslt_exports_content
  "libcublasLt.so.12 {\n  global:\n"
  "    cublasLtCreate;\n    cublasLtDestroy;\n"
  "    cublasLtMatmulDescCreate;\n    cublasLtMatmulDescDestroy;\n"
  "    cublasLtMatmulDescSetAttribute;\n"
  "    cublasLtMatrixLayoutCreate;\n    cublasLtMatrixLayoutDestroy;\n"
  "    cublasLtMatrixLayoutSetAttribute;\n"
  "    cublasLtMatmulPreferenceCreate;\n    cublasLtMatmulPreferenceDestroy;\n"
  "    cublasLtMatmulPreferenceSetAttribute;\n"
  "    cublasLtMatmulAlgoGetHeuristic;\n    cublasLtMatmul;\n"
  "  local:\n    *;\n};\n"
)
metaflux_write_if_different("${cublaslt_exports_map}" "${cublaslt_exports_content}")

string(
  CONCAT cusolver_exports_symbols
  "    cusolverDnCreate;\n"
  "    cusolverDnDestroy;\n"
  "    cusolverDnSetStream;\n"
  "    cusolverDnGetStream;\n"
  "    cusolverDnCreateParams;\n"
  "    cusolverDnDestroyParams;\n"
  "    cusolverDnCreateSyevjInfo;\n"
  "    cusolverDnDestroySyevjInfo;\n"
  "    cusolverDnXsyevjSetTolerance;\n"
  "    cusolverDnXsyevjSetMaxSweeps;\n"
  "    cusolverDnXsyevjSetSortEig;\n"
  "    cusolverDnXsyevjGetSweeps;\n"
  "    cusolverDnXsyevjGetResidual;\n"
  "    cusolverDnCreateGesvdjInfo;\n"
  "    cusolverDnDestroyGesvdjInfo;\n"
  "    cusolverDnXgesvdjSetTolerance;\n"
  "    cusolverDnXgesvdjSetMaxSweeps;\n"
  "    cusolverDnXgesvdjSetSortEig;\n"
  "    cusolverDnXgesvdjGetSweeps;\n"
  "    cusolverDnXgesvdjGetResidual;\n"
  "    cusolverDnSpotrf_bufferSize;\n"
  "    cusolverDnSpotrf;\n"
  "    cusolverDnSpotrfBatched;\n"
  "    cusolverDnSpotrs;\n"
  "    cusolverDnSpotrsBatched;\n"
  "    cusolverDnXpotrf_bufferSize;\n"
  "    cusolverDnXpotrf;\n"
  "    cusolverDnXpotrs;\n"
  "    cusolverDnSgetrf_bufferSize;\n"
  "    cusolverDnSgetrf;\n"
  "    cusolverDnSgetrs;\n"
  "    cusolverDnXgetrf_bufferSize;\n"
  "    cusolverDnXgetrf;\n"
  "    cusolverDnXgetrs;\n"
  "    cusolverDnSgeqrf_bufferSize;\n"
  "    cusolverDnSgeqrf;\n"
  "    cusolverDnXgeqrf_bufferSize;\n"
  "    cusolverDnXgeqrf;\n"
  "    cusolverDnSorgqr_bufferSize;\n"
  "    cusolverDnSorgqr;\n"
  "    cusolverDnSormqr_bufferSize;\n"
  "    cusolverDnSormqr;\n"
  "    cusolverDnSsyevd_bufferSize;\n"
  "    cusolverDnSsyevd;\n"
  "    cusolverDnXsyevd_bufferSize;\n"
  "    cusolverDnXsyevd;\n"
  "    cusolverDnSsyevj_bufferSize;\n"
  "    cusolverDnSsyevj;\n"
  "    cusolverDnSsyevjBatched_bufferSize;\n"
  "    cusolverDnSsyevjBatched;\n"
  "    cusolverDnXsyevBatched_bufferSize;\n"
  "    cusolverDnXsyevBatched;\n"
  "    cusolverDnSgesvd_bufferSize;\n"
  "    cusolverDnSgesvd;\n"
  "    cusolverDnSgesvdj_bufferSize;\n"
  "    cusolverDnSgesvdj;\n"
  "    cusolverDnSgesvdjBatched_bufferSize;\n"
  "    cusolverDnSgesvdjBatched;\n"
  "    cusolverDnSgesvdaStridedBatched_bufferSize;\n"
  "    cusolverDnSgesvdaStridedBatched;\n"
  "    cusolverDnXgesvdp_bufferSize;\n"
  "    cusolverDnXgesvdp;\n"
  "    cusolverDnSsytrf_bufferSize;\n"
  "    cusolverDnSsytrf;\n"
  "    cusolverDnXsytrs_bufferSize;\n"
  "    cusolverDnXsytrs;\n"
  "    cusolverDnDgeqrf_bufferSize;\n"
  "    cusolverDnDgeqrf;\n"
  "    cusolverDnDgesvd_bufferSize;\n"
  "    cusolverDnDgesvd;\n"
  "    cusolverDnDgesvdaStridedBatched_bufferSize;\n"
  "    cusolverDnDgesvdaStridedBatched;\n"
  "    cusolverDnDgesvdj_bufferSize;\n"
  "    cusolverDnDgesvdj;\n"
  "    cusolverDnDgesvdjBatched_bufferSize;\n"
  "    cusolverDnDgesvdjBatched;\n"
  "    cusolverDnDgetrf_bufferSize;\n"
  "    cusolverDnDgetrf;\n"
  "    cusolverDnDgetrs;\n"
  "    cusolverDnDorgqr_bufferSize;\n"
  "    cusolverDnDorgqr;\n"
  "    cusolverDnDormqr_bufferSize;\n"
  "    cusolverDnDormqr;\n"
  "    cusolverDnDpotrf_bufferSize;\n"
  "    cusolverDnDpotrf;\n"
  "    cusolverDnDpotrfBatched;\n"
  "    cusolverDnDpotrs;\n"
  "    cusolverDnDpotrsBatched;\n"
  "    cusolverDnDsyevd_bufferSize;\n"
  "    cusolverDnDsyevd;\n"
  "    cusolverDnDsyevj_bufferSize;\n"
  "    cusolverDnDsyevj;\n"
  "    cusolverDnDsyevjBatched_bufferSize;\n"
  "    cusolverDnDsyevjBatched;\n"
  "    cusolverDnDsytrf_bufferSize;\n"
  "    cusolverDnDsytrf;\n"
  "    cusolverDnCgeqrf_bufferSize;\n"
  "    cusolverDnCgeqrf;\n"
  "    cusolverDnCgesvd_bufferSize;\n"
  "    cusolverDnCgesvd;\n"
  "    cusolverDnCgesvdaStridedBatched_bufferSize;\n"
  "    cusolverDnCgesvdaStridedBatched;\n"
  "    cusolverDnCgesvdj_bufferSize;\n"
  "    cusolverDnCgesvdj;\n"
  "    cusolverDnCgesvdjBatched_bufferSize;\n"
  "    cusolverDnCgesvdjBatched;\n"
  "    cusolverDnCgetrf_bufferSize;\n"
  "    cusolverDnCgetrf;\n"
  "    cusolverDnCgetrs;\n"
  "    cusolverDnCungqr_bufferSize;\n"
  "    cusolverDnCungqr;\n"
  "    cusolverDnCunmqr_bufferSize;\n"
  "    cusolverDnCunmqr;\n"
  "    cusolverDnCpotrf_bufferSize;\n"
  "    cusolverDnCpotrf;\n"
  "    cusolverDnCpotrfBatched;\n"
  "    cusolverDnCpotrs;\n"
  "    cusolverDnCpotrsBatched;\n"
  "    cusolverDnCheevd_bufferSize;\n"
  "    cusolverDnCheevd;\n"
  "    cusolverDnCheevj_bufferSize;\n"
  "    cusolverDnCheevj;\n"
  "    cusolverDnCheevjBatched_bufferSize;\n"
  "    cusolverDnCheevjBatched;\n"
  "    cusolverDnCsytrf_bufferSize;\n"
  "    cusolverDnCsytrf;\n"
  "    cusolverDnZgeqrf_bufferSize;\n"
  "    cusolverDnZgeqrf;\n"
  "    cusolverDnZgesvd_bufferSize;\n"
  "    cusolverDnZgesvd;\n"
  "    cusolverDnZgesvdaStridedBatched_bufferSize;\n"
  "    cusolverDnZgesvdaStridedBatched;\n"
  "    cusolverDnZgesvdj_bufferSize;\n"
  "    cusolverDnZgesvdj;\n"
  "    cusolverDnZgesvdjBatched_bufferSize;\n"
  "    cusolverDnZgesvdjBatched;\n"
  "    cusolverDnZgetrf_bufferSize;\n"
  "    cusolverDnZgetrf;\n"
  "    cusolverDnZgetrs;\n"
  "    cusolverDnZungqr_bufferSize;\n"
  "    cusolverDnZungqr;\n"
  "    cusolverDnZunmqr_bufferSize;\n"
  "    cusolverDnZunmqr;\n"
  "    cusolverDnZpotrf_bufferSize;\n"
  "    cusolverDnZpotrf;\n"
  "    cusolverDnZpotrfBatched;\n"
  "    cusolverDnZpotrs;\n"
  "    cusolverDnZpotrsBatched;\n"
  "    cusolverDnZheevd_bufferSize;\n"
  "    cusolverDnZheevd;\n"
  "    cusolverDnZheevj_bufferSize;\n"
  "    cusolverDnZheevj;\n"
  "    cusolverDnZheevjBatched_bufferSize;\n"
  "    cusolverDnZheevjBatched;\n"
  "    cusolverDnZsytrf_bufferSize;\n"
  "    cusolverDnZsytrf;\n"
)

set(cusolver_exports_map "${CMAKE_CURRENT_BINARY_DIR}/cusolver.map")
string(
  CONCAT cusolver_exports_content
  "libcusolver.so.11 {\n  global:\n"
  "${cusolver_exports_symbols}"
  "  local:\n    *;\n};\n"
)
metaflux_write_if_different("${cusolver_exports_map}" "${cusolver_exports_content}")

string(
  CONCAT cufft_exports_symbols
  "    cufftCreate;\n"
  "    cufftDestroy;\n"
  "    cufftSetAutoAllocation;\n"
  "    cufftXtMakePlanMany;\n"
  "    cufftSetStream;\n"
  "    cufftSetWorkArea;\n"
  "    cufftXtExec;\n"
)

set(cufft_exports_map "${CMAKE_CURRENT_BINARY_DIR}/cufft.map")
string(
  CONCAT cufft_exports_content
  "libcufft.so.11 {\n  global:\n"
  "${cufft_exports_symbols}"
  "  local:\n    *;\n};\n"
)
metaflux_write_if_different("${cufft_exports_map}" "${cufft_exports_content}")

set(provider_exports_map "${CMAKE_CURRENT_BINARY_DIR}/exports.map")
string(
  CONCAT provider_exports_content
  "METAFLUX_CUBLAS_PROVIDER_1 {\n  global:\n    mf_cublas_provider_bootstrap_abi_version;\n};\n"
  "libcublas.so.12 {\n  global:\n"
  "    cublasCreate_v2;\n    cublasDestroy_v2;\n"
  "    cublasGetVersion_v2;\n    cublasGetProperty;\n    cublasGetCudartVersion;\n"
  "    cublasSetWorkspace_v2;\n    cublasSetStream_v2;\n    cublasGetStream_v2;\n"
  "    cublasGetPointerMode_v2;\n    cublasSetPointerMode_v2;\n"
  "    cublasGetMathMode;\n    cublasSetMathMode;\n"
  "    cublasGetStatusName;\n    cublasGetStatusString;\n"
  "    cublasSgemm_v2;\n    cublasHgemm;\n    cublasHgemm_v2;\n"
  "    cublasGemmEx;\n    cublasSgemmEx;\n    cublasGemmStridedBatchedEx;\n"
  "    cublasSgemmStridedBatched;\n    cublasSgemmBatched;\n    cublasSgemv_v2;\n"
  "    cublasDgemm_v2;\n    cublasCgemm_v2;\n    cublasZgemm_v2;\n"
  "    cublasDgemv_v2;\n    cublasCgemv_v2;\n    cublasZgemv_v2;\n"
  "    cublasSasum_v2;\n    cublasSaxpy_v2;\n    cublasScopy_v2;\n"
  "    cublasSnrm2_v2;\n    cublasSscal_v2;\n    cublasSswap_v2;\n"
  "    cublasIsamax_v2;\n    cublasIsamin_v2;\n"
  "    cublasSetVectorAsync;\n    cublasGetVectorAsync;\n"
  "    cublasSetMatrixAsync;\n    cublasGetMatrixAsync;\n"
  "    cublasSdot_v2;\n    cublasDdot_v2;\n    cublasCdotu_v2;\n    cublasCdotc_v2;\n"
  "    cublasZdotu_v2;\n    cublasZdotc_v2;\n    cublasDotEx;\n"
  "    cublasStrsm_v2;\n    cublasDtrsm_v2;\n    cublasCtrsm_v2;\n    cublasZtrsm_v2;\n"
  "    cublasStrsmBatched;\n    cublasDtrsmBatched;\n    cublasCtrsmBatched;\n    cublasZtrsmBatched;\n"
  "    cublasSgelsBatched;\n    cublasDgelsBatched;\n    cublasCgelsBatched;\n    cublasZgelsBatched;\n"
  "    cublasSgeqrfBatched;\n    cublasDgeqrfBatched;\n    cublasCgeqrfBatched;\n    cublasZgeqrfBatched;\n"
  "    cublasSgetrfBatched;\n    cublasDgetrfBatched;\n    cublasCgetrfBatched;\n    cublasZgetrfBatched;\n"
  "    cublasSgetrsBatched;\n    cublasDgetrsBatched;\n    cublasCgetrsBatched;\n    cublasZgetrsBatched;\n"
  "    cublasDgemmStridedBatched;\n    cublasCgemmStridedBatched;\n    cublasZgemmStridedBatched;\n"
  "  local:\n    *;\n} METAFLUX_CUBLAS_PROVIDER_1;\n"
  "libcublasLt.so.12 {\n  global:\n"
  "    cublasLtCreate;\n    cublasLtDestroy;\n"
  "    cublasLtMatmulDescCreate;\n    cublasLtMatmulDescDestroy;\n"
  "    cublasLtMatmulDescSetAttribute;\n"
  "    cublasLtMatrixLayoutCreate;\n    cublasLtMatrixLayoutDestroy;\n"
  "    cublasLtMatrixLayoutSetAttribute;\n"
  "    cublasLtMatmulPreferenceCreate;\n    cublasLtMatmulPreferenceDestroy;\n"
  "    cublasLtMatmulPreferenceSetAttribute;\n"
  "    cublasLtMatmulAlgoGetHeuristic;\n    cublasLtMatmul;\n"
  "} METAFLUX_CUBLAS_PROVIDER_1;\n"
  "libcusolver.so.11 {\n  global:\n"
  "${cusolver_exports_symbols}"
  "} METAFLUX_CUBLAS_PROVIDER_1;\n"
  "libcufft.so.11 {\n  global:\n"
  "${cufft_exports_symbols}"
  "} METAFLUX_CUBLAS_PROVIDER_1;\n"
)
metaflux_write_if_different("${provider_exports_map}" "${provider_exports_content}")

find_package(Threads REQUIRED)

add_library(metaflux_adapter_cuda_cublas SHARED src/provider.c src/cusolver.c src/cufft.c)
add_library(MetaFlux::AdapterCudaCublas ALIAS metaflux_adapter_cuda_cublas)

set_target_properties(
  metaflux_adapter_cuda_cublas
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME metaflux-cublas-provider
    SOVERSION 1
    VERSION 1.0.0
    VISIBILITY_INLINES_HIDDEN YES
)

target_include_directories(
  metaflux_adapter_cuda_cublas
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  metaflux_adapter_cuda_cublas
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  metaflux_adapter_cuda_cublas
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${provider_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET metaflux_adapter_cuda_cublas APPEND PROPERTY LINK_DEPENDS "${provider_exports_map}")
metaflux_configure_target(metaflux_adapter_cuda_cublas C)

add_library(cublas_so SHARED src/provider.c)
set_target_properties(
  cublas_so
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cublas
    SOVERSION 12
    VERSION 12.6.4
    VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(
  cublas_so
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  cublas_so
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  cublas_so
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cublas_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET cublas_so APPEND PROPERTY LINK_DEPENDS "${cublas_exports_map}")
metaflux_configure_target(cublas_so C)

add_library(cublaslt_so SHARED src/provider.c)
set_target_properties(
  cublaslt_so
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cublasLt
    SOVERSION 12
    VERSION 12.6.4
    VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(
  cublaslt_so
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  cublaslt_so
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  cublaslt_so
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cublaslt_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET cublaslt_so APPEND PROPERTY LINK_DEPENDS "${cublaslt_exports_map}")
metaflux_configure_target(cublaslt_so C)

add_library(cusolver_so SHARED src/provider.c src/cusolver.c)
set_target_properties(
  cusolver_so
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cusolver
    SOVERSION 11
    VERSION 11.7.1
    VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(
  cusolver_so
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  cusolver_so
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  cusolver_so
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cusolver_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET cusolver_so APPEND PROPERTY LINK_DEPENDS "${cusolver_exports_map}")
metaflux_configure_target(cusolver_so C)

add_library(cufft_so SHARED src/provider.c src/cufft.c)
set_target_properties(
  cufft_so
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cufft
    SOVERSION 11
    VERSION 11.2.1
    VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(
  cufft_so
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(
  cufft_so
  PRIVATE MetaFlux::ClientProtocol MetaFlux::OperatorContract Threads::Threads "${CMAKE_DL_LIBS}"
)
target_link_options(
  cufft_so
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cufft_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(TARGET cufft_so APPEND PROPERTY LINK_DEPENDS "${cufft_exports_map}")
metaflux_configure_target(cufft_so C)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

install(
  TARGETS metaflux_adapter_cuda_cublas cublas_so cublaslt_so cusolver_so cufft_so
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/metaflux/providers"
  COMPONENT Provider
)

metaflux_register_component_graph_entry(cublas_so adapters.cuda.cublas.abi compat-provider C)
metaflux_register_component_graph_entry(cublaslt_so adapters.cuda.cublaslt.abi compat-provider C)
metaflux_register_component_graph_entry(cusolver_so adapters.cuda.cusolver.abi compat-provider C)
metaflux_register_component_graph_entry(cufft_so adapters.cuda.cufft.abi compat-provider C)

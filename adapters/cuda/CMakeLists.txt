set(METAFLUX_BUILD_CUDA_PASSTHROUGH_HELPER OFF)
if(METAFLUX_BUILD_CUDA_DRIVER_PROVIDER OR METAFLUX_BUILD_NVML_PROVIDER)
  set(METAFLUX_BUILD_CUDA_PASSTHROUGH_HELPER ON)
endif()

metaflux_add_component(
  ID adapters.cuda.passthrough
  ROLE passthrough-helper
  OPTION METAFLUX_BUILD_CUDA_PASSTHROUGH_HELPER
  DIRECTORY passthrough
  TARGET metaflux_adapter_cuda_passthrough
  LANGUAGE C
)

metaflux_add_component(
  ID adapters.cuda.driver
  ROLE application-host
  OPTION METAFLUX_BUILD_CUDA_DRIVER_PROVIDER
  DIRECTORY driver
  TARGET metaflux_adapter_cuda_driver
  LANGUAGE C
)

metaflux_add_component(
  ID adapters.cuda.cublas
  ROLE compat-provider
  OPTION METAFLUX_BUILD_CUBLAS_PROVIDER
  DIRECTORY cublas
  TARGET metaflux_adapter_cuda_cublas
  LANGUAGE C
)

if(METAFLUX_BUILD_CUBLAS_PROVIDER)
  add_subdirectory(cufft)
  add_subdirectory(cusolver)
endif()

metaflux_add_component(
  ID adapters.cuda.nvml
  ROLE management-provider
  OPTION METAFLUX_BUILD_NVML_PROVIDER
  DIRECTORY nvml
  TARGET metaflux_adapter_cuda_nvml
  LANGUAGE C
)

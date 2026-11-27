add_subdirectory(execution)
if(METAFLUX_BUILD_CLIENT_FASTPATH)
  add_subdirectory(client)
endif()

if(METAFLUX_BUILD_RUNTIME_CORE)
  add_subdirectory(core)
endif()

if(METAFLUX_BUILD_RUNTIME_CORE OR METAFLUX_BUILD_DAEMON)
  add_subdirectory(session)
  add_subdirectory(assembly)
endif()

# The C17 host also supplies opaque code to the standalone provider bridge
# regression. Provider libraries themselves keep their client-only link closure.
if(METAFLUX_BUILD_LLAMA_BACKEND OR METAFLUX_BUILD_RDNA3_COMPUTE_DISPATCH OR METAFLUX_BUILD_CUDA_DRIVER_PROVIDER)
  add_subdirectory(targets/amd)
endif()

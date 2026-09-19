metaflux_add_component(
  ID backend.amdgpu_rdna3_kfd_direct.runtime
  ROLE backend-runtime
  OPTION METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND
  DIRECTORY rdna3
  TARGET metaflux_backend_amdgpu_rdna3_kfd_direct
  LANGUAGE CXX
)

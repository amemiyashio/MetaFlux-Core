metaflux_add_component(
  ID transport.shm.client
  ROLE l08-transport-client
  OPTION METAFLUX_BUILD_MEMFD_TRANSPORT
  DIRECTORY client
  TARGET metaflux_transport_memfd_client
  LANGUAGE C
)

metaflux_add_component(
  ID transport.shm.worker
  ROLE l08-transport-worker
  OPTION METAFLUX_BUILD_MEMFD_TRANSPORT
  DIRECTORY worker
  TARGET metaflux_transport_memfd_worker
  LANGUAGE CXX
)

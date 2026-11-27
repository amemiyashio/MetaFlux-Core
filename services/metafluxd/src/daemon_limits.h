#ifndef METAFLUX_SERVICE_DAEMON_LIMITS_H
#define METAFLUX_SERVICE_DAEMON_LIMITS_H

#include <stdint.h>

/* Single source of truth for metafluxd capacity and quota limits. */
#define MF_DAEMON_MEMORY_CAPACITY_BYTES                                                            \
  (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))
#define MF_DAEMON_MAXIMUM_OBJECT_SIZE_BYTES                                                        \
  (UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))
#define MF_DAEMON_MAXIMUM_MAPPED_BYTES                                                             \
  (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))
#define MF_DAEMON_MAXIMUM_OBJECTS UINT32_C(16384)
#define MF_DAEMON_MAXIMUM_GLOBAL_MAPPED_BYTES                                                      \
  (UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))
#define MF_DAEMON_MAXIMUM_GLOBAL_MAPPED_OBJECTS UINT32_C(16384)

#endif

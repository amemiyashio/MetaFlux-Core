#ifndef METAFLUX_BACKEND_BUFFER_H
#define METAFLUX_BACKEND_BUFFER_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#include <cstddef>
typedef std::byte mf_buffer_byte;
#else
typedef unsigned char mf_buffer_byte;
#endif
/* A borrowed in-process view. The caller keeps host storage alive through
 * completion; execution owns any registration/staging and deferred reclamation.
 * This record is never serialized as a client-provided pointer. */
typedef struct mf_buffer_view_v1 {
#ifdef __cplusplus
  mf_buffer_byte* bytes = nullptr;
  size_t size_bytes = 0;
  bool writable = false;
  uint64_t gpu_va = 0;
#else
  mf_buffer_byte* bytes;
  size_t size_bytes;
  bool writable;
  uint64_t gpu_va;
#endif
} mf_buffer_view_v1;
#endif

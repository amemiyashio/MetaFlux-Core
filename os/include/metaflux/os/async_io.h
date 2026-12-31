#ifndef METAFLUX_OS_ASYNC_IO_H
#define METAFLUX_OS_ASYNC_IO_H

/*
 * MetaFlux L02 OS Layer — OS-Neutral Asynchronous Block I/O & Storage Probe API.
 *
 * Pure C17, libc-only surface. Upper layers (such as L04 storage/blockio) include
 * this header instead of OS-specific paths so Linux (io_uring + O_DIRECT), macOS/BSD
 * (kqueue + POSIX AIO), Android, and Windows (IORING / IOCP) backends swap cleanly
 * underneath without leaking OS headers upward.
 */

#if defined(__linux__)
#include "metaflux/os/linux/uring.h"

/* OS-neutral type aliases backed by the active host OS backend. */
typedef mf_os_uring_t       mf_os_async_io_ring_t;
typedef mf_os_uring_op_t    mf_os_async_io_op_t;
typedef mf_os_uring_cqe_t   mf_os_async_io_cqe_t;
typedef mf_os_uring_caps_t  mf_os_async_io_caps_t;
#else
#error "MetaFlux L02 os/async_io.h: host OS backend not yet implemented for this target"
#endif

#endif /* METAFLUX_OS_ASYNC_IO_H */

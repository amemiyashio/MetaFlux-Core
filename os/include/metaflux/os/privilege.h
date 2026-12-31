#ifndef METAFLUX_OS_PRIVILEGE_H
#define METAFLUX_OS_PRIVILEGE_H

/*
 * MetaFlux L02 OS Layer — OS-Neutral Host Privilege Broker API.
 *
 * Pure C17, libc-only surface. Upper layers (such as L03 hal/power) include
 * this header instead of OS-specific paths so Linux (sysfs + udev/polkit/sudo),
 * macOS (IOKit / AuthorizationServices), BSD, and Windows backends stay isolated
 * inside L02 os/<os>/.
 */

#if defined(__linux__)
#include "metaflux/os/linux/privilege.h"

/* OS-neutral type aliases backed by the active host OS backend. */
typedef mf_os_linux_priv_config_t mf_os_priv_config_t;
typedef mf_os_linux_priv_status_t mf_os_priv_status_t;
typedef mf_os_linux_priv_ctx_t    mf_os_priv_ctx_t;
#else
#error "MetaFlux L02 os/privilege.h: host OS backend not yet implemented for this target"
#endif

#endif /* METAFLUX_OS_PRIVILEGE_H */

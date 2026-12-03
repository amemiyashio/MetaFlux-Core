#ifndef METAFLUX_OS_LINUX_PRIVILEGE_H
#define METAFLUX_OS_LINUX_PRIVILEGE_H

/*
 * MetaFlux OS Layer — Thin Linux Privilege Interface (pure C17, POSIX libc only).
 *
 * Scope: STRICTLY Linux OS permission probing, direct-first sysfs writes with
 * bounded EACCES/EPERM elevation fallback to a narrow-allowlist root helper
 * (metaflux-linux-priv-helper), and Linux permission policy installation
 * (udev / systemd-tmpfiles / sudoers / polkit).
 *
 * Zero hardware-vendor or power-policy business logic belongs in os/.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Elevation behavior flags passed per write operation. */
#define MF_OS_PRIV_OPT_ALLOW_HELPER (UINT32_C(1) << 0U)
#define MF_OS_PRIV_OPT_ALLOW_PKEXEC (UINT32_C(1) << 1U)
#define MF_OS_PRIV_OPT_BOOTSTRAP_RULES (UINT32_C(1) << 2U)
#define MF_OS_PRIV_OPT_BOOTSTRAP_WITH_ACPI (UINT32_C(1) << 3U)

/* Result outcome flags returned by mf_os_linux_priv_write_sysfs*. */
#define MF_OS_PRIV_OUT_DIRECT (UINT32_C(1) << 0U)
#define MF_OS_PRIV_OUT_VIA_HELPER (UINT32_C(1) << 1U)
#define MF_OS_PRIV_OUT_RULES_BOOTSTRAPPED (UINT32_C(1) << 2U)
#define MF_OS_PRIV_OUT_HELPER_UNAVAILABLE (UINT32_C(1) << 3U)

/* Rule scope bitmask for grant/revoke operations. */
#define MF_OS_PRIV_SCOPE_GPU_UDEV (UINT32_C(1) << 0U)
#define MF_OS_PRIV_SCOPE_ACPI_TMPFILES (UINT32_C(1) << 1U)
#define MF_OS_PRIV_SCOPE_HELPER_POLICY (UINT32_C(1) << 2U)
#define MF_OS_PRIV_SCOPE_DEFAULT (MF_OS_PRIV_SCOPE_GPU_UDEV | MF_OS_PRIV_SCOPE_HELPER_POLICY)
#define MF_OS_PRIV_SCOPE_ALL \
  (MF_OS_PRIV_SCOPE_GPU_UDEV | MF_OS_PRIV_SCOPE_ACPI_TMPFILES | MF_OS_PRIV_SCOPE_HELPER_POLICY)

typedef struct mf_os_linux_priv_config_t {
  const char* sysfs_root;  /* NULL => "/sys"; non-"/sys" enables hermetic test mode */
  const char* helper_path; /* NULL => auto-discover metaflux-linux-priv-helper */
  uint32_t direct_exec;    /* 1 => exec helper_path directly without sudo/pkexec (tests/setuid) */
} mf_os_linux_priv_config_t;

typedef struct mf_os_linux_priv_status_t {
  uint32_t euid;
  uint32_t in_video_group;
  uint32_t in_render_group;
  uint32_t in_metaflux_group;
  uint32_t helper_found;
  uint32_t helper_sudo_ready;
  uint32_t pkexec_available;
  uint32_t sudo_available;
  char helper_path[512];
} mf_os_linux_priv_status_t;

typedef struct mf_os_linux_priv_ctx_t mf_os_linux_priv_ctx_t;

/* Create / destroy a lightweight Linux privilege broker context. */
mf_os_linux_priv_ctx_t* mf_os_linux_priv_create(const mf_os_linux_priv_config_t* config);
void mf_os_linux_priv_destroy(mf_os_linux_priv_ctx_t* ctx);

/* Discover metaflux-linux-priv-helper executable path. */
bool mf_os_linux_priv_find_helper(const char* override_path, char* out_path, size_t cap);

/* Probe current process Linux group membership, helper binary, and non-interactive sudo readiness. */
void mf_os_linux_priv_probe_status(const mf_os_linux_priv_ctx_t* ctx,
                                   mf_os_linux_priv_status_t* out_status);

/* Check whether an absolute path exists and is directly writable by the current process. */
bool mf_os_linux_priv_can_write_direct(const char* abs_path);

/* Check whether a write to abs_path is plausibly achievable (direct OR via configured helper). */
bool mf_os_linux_priv_can_attempt_write(const mf_os_linux_priv_ctx_t* ctx, const char* abs_path,
                                        uint32_t opt_flags);

/* Write a single value to an allowlisted Linux sysfs node:
 *   1. Direct POSIX open/write (zero fork/exec when udev/tmpfiles or root permits)
 *   2. On EACCES/EPERM, optional one-shot interactive rule bootstrap + direct retry
 *   3. On EACCES/EPERM, non-interactive sudo (or opt-in pkexec) to metaflux-linux-priv-helper
 * Returns 0 on success, or negative errno (-EACCES, -EINVAL, etc.). */
int mf_os_linux_priv_write_sysfs(mf_os_linux_priv_ctx_t* ctx, const char* abs_sysfs_path,
                                 const char* value, uint32_t opt_flags, uint32_t* out_flags);

/* Atomically write a 2-step command pair (e.g. "s 1 1900" then "c", or "r" then "c")
 * to an allowlisted Linux sysfs node in a single helper invocation on EACCES. */
int mf_os_linux_priv_write_sysfs_pair(mf_os_linux_priv_ctx_t* ctx, const char* abs_sysfs_path,
                                      const char* first_value, const char* second_value,
                                      uint32_t opt_flags, uint32_t* out_flags);

/* One-shot interactive elevation (direct / pkexec / sudo) to install or remove
 * MetaFlux Linux permission rules (udev / tmpfiles / sudoers / polkit).
 * method: "auto", "direct", "pkexec", or "sudo". Returns child exit code (0 = ok). */
int mf_os_linux_priv_grant_rules(const mf_os_linux_priv_ctx_t* ctx, uint32_t scope_mask,
                                 const char* method);
int mf_os_linux_priv_revoke_rules(const mf_os_linux_priv_ctx_t* ctx, const char* method);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_OS_LINUX_PRIVILEGE_H */

#ifndef METAFLUX_PLATFORM_AMD_POWER_H
#define METAFLUX_PLATFORM_AMD_POWER_H

#include "metaflux/backend/api.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Known AMD PCI vendor & calibrated Radeon 780M APU PCI device IDs. */
#define MF_AMD_PCI_VENDOR_ID UINT32_C(0x1002)
#define MF_AMD_PCI_DEVICE_RADEON_780M_HAWKPOINT UINT32_C(0x1900)
#define MF_AMD_PCI_DEVICE_RADEON_780M_PHOENIX1 UINT32_C(0x15bf)

#define MF_AMD_PROFILE_ID_780M_HAWKPOINT "amd-radeon-780m-hawkpoint-0x1900"
#define MF_AMD_PROFILE_ID_780M_PHOENIX1 "amd-radeon-780m-phoenix1-0x15bf"
#define MF_AMD_PROFILE_ID_GENERIC_AMD "generic-amd-safe"
#define MF_AMD_PROFILE_ID_GENERIC_NON_AMD "generic-non-amd-userspace"

typedef struct mf_amd_power_device_selector_t {
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t revision_id;
  uint32_t gfx_ip;
  uint32_t is_integrated_apu;
  uint32_t cu_count;
  int32_t drm_render_minor; /* >= 128, or -1 if unknown */
  int32_t drm_card_index;   /* >= 0, or -1 if unknown */
  uint32_t has_pci_bdf;
  uint32_t pci_domain;
  uint32_t pci_bus;
  uint32_t pci_device;
  uint32_t pci_function;
  uint32_t is_kfd_backend; /* 1 for AMD KFD native/bridge, 0 for Vulkan-Uni */
  const char* sysfs_root;  /* NULL => "/sys"; injectable for hermetic tests */
  const char* acpi_profile_path; /* NULL => "<sysfs_root>/firmware/acpi/platform_profile" */
  const char* helper_path; /* NULL => auto-discover metaflux-power-helper; injectable for tests */
  uint32_t helper_direct_exec; /* 1 => exec helper_path directly without sudo/pkexec (tests/setuid) */
} mf_amd_power_device_selector_t;

typedef struct mf_amd_power_controller_t mf_amd_power_controller_t;

/* Initialize a clean default policy (MF_POWER_MODE_AUTO, safe flags). */
void mf_power_policy_init_default(mf_power_policy_v1* out_policy);

/* Match a GPU identity against the calibrated model registry.
 * Returns true if an exact calibrated model matched (e.g. 0x1002:0x1900). */
bool mf_amd_power_match_profile(uint32_t vendor_id, uint32_t device_id, uint32_t gfx_ip,
                                uint32_t is_integrated_apu, const char* override_id,
                                char out_profile_id[MF_POWER_PROFILE_ID_CAPACITY],
                                uint32_t* out_is_exact);

/* Resolve a complete model-scoped preset policy for (mode, efficiency_tier).
 * Never applies 780M-specific watt/MHz constants to non-matched GPUs. */
mf_backend_status_v1 mf_amd_power_resolve_preset(const mf_power_caps_v1* caps, uint32_t mode,
                                                 uint32_t efficiency_tier,
                                                 uint32_t is_kfd_backend,
                                                 mf_power_policy_v1* out_policy);

/* Merge a user/custom policy onto its resolved base preset for the matched model. */
mf_backend_status_v1 mf_amd_power_finalize_policy(const mf_power_caps_v1* caps,
                                                  uint32_t is_kfd_backend,
                                                  const mf_power_policy_v1* requested,
                                                  mf_power_policy_v1* out_resolved);

/* Load a JSON configuration file and overlay matching profiles/devices onto inout_policy. */
mf_backend_status_v1 mf_amd_power_load_config_file(const char* path, const mf_power_caps_v1* caps,
                                                   uint32_t is_kfd_backend,
                                                   mf_power_policy_v1* inout_policy);

/* Overlay METAFLUX_POWER_* (and legacy spin/wait/dpm) environment variables onto inout_policy. */
mf_backend_status_v1 mf_amd_power_apply_env_overrides(const mf_power_caps_v1* caps,
                                                      uint32_t is_kfd_backend,
                                                      mf_power_policy_v1* inout_policy);

/* Overlay key=value comma-separated parameter string (for GGML params / CLI). */
mf_backend_status_v1 mf_amd_power_apply_param_string(const char* params,
                                                     const mf_power_caps_v1* caps,
                                                     uint32_t is_kfd_backend,
                                                     mf_power_policy_v1* inout_policy);

/* End-to-end configuration resolution:
 * Preset -> JSON config (config_path_override or METAFLUX_POWER_CONFIG) -> ENV -> param_overrides. */
mf_backend_status_v1 mf_amd_power_resolve_from_environment(const mf_power_caps_v1* caps,
                                                           uint32_t is_kfd_backend,
                                                           const char* config_path_override,
                                                           const char* param_overrides,
                                                           mf_power_policy_v1* out_policy);

/* Format a concise one-line diagnostic summary for startup logs. */
void mf_amd_power_format_summary(const mf_power_caps_v1* caps, const mf_power_telemetry_v1* tel,
                                 char* out_buf, size_t buf_size);

/* Locate the narrow-allowlist privileged helper (metaflux-power-helper) on this host.
 * Checks override_path -> METAFLUX_POWER_HELPER -> standard libexec install locations ->
 * sibling executable next to the running binary. Returns true if an executable was found. */
bool mf_amd_power_find_helper(const char* override_path, char* out_path, size_t cap);

/* Stateful per-device controller with non-thrashing sysfs actuation and RAII restore. */
mf_amd_power_controller_t* mf_amd_power_create(const mf_amd_power_device_selector_t* selector);
void mf_amd_power_destroy(mf_amd_power_controller_t* ctrl);

mf_backend_status_v1 mf_amd_power_query_caps(mf_amd_power_controller_t* ctrl,
                                             mf_power_caps_v1* out_caps);
mf_backend_status_v1 mf_amd_power_get_policy(mf_amd_power_controller_t* ctrl,
                                             mf_power_policy_v1* out_policy);
mf_backend_status_v1 mf_amd_power_apply_policy(mf_amd_power_controller_t* ctrl,
                                               const mf_power_policy_v1* requested,
                                               mf_power_telemetry_v1* out_telemetry);
mf_backend_status_v1 mf_amd_power_read_telemetry(mf_amd_power_controller_t* ctrl,
                                                 mf_power_telemetry_v1* out_telemetry);
mf_backend_status_v1 mf_amd_power_restore(mf_amd_power_controller_t* ctrl);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_PLATFORM_AMD_POWER_H */

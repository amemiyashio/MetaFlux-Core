#ifndef METAFLUX_BACKEND_POWER_H
#define METAFLUX_BACKEND_POWER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Backend power & efficiency policy contract (pure C17).
 * Designed for model-scoped GPU power profiles (anchored on AMD Radeon 780M
 * PCI 0x1002:0x1900 / gfx1103) while remaining vendor-neutral at the ABI layer. */

#define MF_POWER_MODE_AUTO UINT32_C(0)
#define MF_POWER_MODE_EFFICIENCY UINT32_C(1)
#define MF_POWER_MODE_PERFORMANCE UINT32_C(2)
#define MF_POWER_MODE_CUSTOM UINT32_C(3)

#define MF_POWER_EFF_TIER_AUTO UINT32_C(0)
#define MF_POWER_EFF_TIER_SWEETSPOT UINT32_C(1)
#define MF_POWER_EFF_TIER_ECO_LOW_SCLK UINT32_C(2)

#define MF_POWER_WAIT_AUTO UINT32_C(0)
#define MF_POWER_WAIT_INTERRUPT_C6 UINT32_C(1)
#define MF_POWER_WAIT_HYBRID_SPIN UINT32_C(2)
#define MF_POWER_WAIT_ACTIVE_POLL UINT32_C(3)

#define MF_POWER_DPM_UNCHANGED UINT32_C(0)
#define MF_POWER_DPM_AUTO UINT32_C(1)
#define MF_POWER_DPM_LOW UINT32_C(2)
#define MF_POWER_DPM_HIGH UINT32_C(3)
#define MF_POWER_DPM_MANUAL UINT32_C(4)
#define MF_POWER_DPM_PROFILE_STANDARD UINT32_C(5)
#define MF_POWER_DPM_PROFILE_PEAK UINT32_C(6)

#define MF_POWER_PROFILE_UNCHANGED UINT32_C(0)
#define MF_POWER_PROFILE_BOOTUP_DEFAULT UINT32_C(1)
#define MF_POWER_PROFILE_3D_FULL_SCREEN UINT32_C(2)
#define MF_POWER_PROFILE_POWER_SAVING UINT32_C(3)
#define MF_POWER_PROFILE_VIDEO UINT32_C(4)
#define MF_POWER_PROFILE_VR UINT32_C(5)
#define MF_POWER_PROFILE_COMPUTE UINT32_C(6)

#define MF_POWER_ACPI_PROFILE_UNCHANGED UINT32_C(0)
#define MF_POWER_ACPI_PROFILE_LOW_POWER UINT32_C(1)
#define MF_POWER_ACPI_PROFILE_BALANCED UINT32_C(2)
#define MF_POWER_ACPI_PROFILE_PERFORMANCE UINT32_C(3)

/* Policy behavior flags. */
#define MF_POWER_FLAG_APPLY_SYSFS (UINT32_C(1) << 0U)
#define MF_POWER_FLAG_STRICT_SYSFS (UINT32_C(1) << 1U)
#define MF_POWER_FLAG_PRESERVE_ON_EXIT (UINT32_C(1) << 2U)
#define MF_POWER_FLAG_DRY_RUN (UINT32_C(1) << 3U)
#define MF_POWER_FLAG_NO_THRASH (UINT32_C(1) << 4U)
#define MF_POWER_FLAG_LOCK_MCLK_HIGH (UINT32_C(1) << 5U)
#define MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE (UINT32_C(1) << 6U)
#define MF_POWER_FLAG_EXPLICIT_SPIN_US (UINT32_C(1) << 7U)
#define MF_POWER_FLAG_EXPLICIT_ENERGY_WEIGHT (UINT32_C(1) << 8U)
#define MF_POWER_FLAG_ALLOW_HELPER (UINT32_C(1) << 9U)
#define MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV (UINT32_C(1) << 10U)
#define MF_POWER_FLAG_ALLOW_PKEXEC (UINT32_C(1) << 11U)

/* Hardware & driver power capabilities bitmask (mf_power_caps_v1.capability_flags). */
#define MF_POWER_CAP_WAIT_POLICY (UINT64_C(1) << 0U)
#define MF_POWER_CAP_COST_MODEL (UINT64_C(1) << 1U)
#define MF_POWER_CAP_DPM_LEVEL_READ (UINT64_C(1) << 2U)
#define MF_POWER_CAP_DPM_LEVEL_WRITE (UINT64_C(1) << 3U)
#define MF_POWER_CAP_SCLK_WRITE (UINT64_C(1) << 4U)
#define MF_POWER_CAP_MCLK_WRITE (UINT64_C(1) << 5U)
#define MF_POWER_CAP_OD_SCLK_WRITE (UINT64_C(1) << 6U)
#define MF_POWER_CAP_PPT_CAP_WRITE (UINT64_C(1) << 7U)
#define MF_POWER_CAP_PROFILE_MODE_WRITE (UINT64_C(1) << 8U)
#define MF_POWER_CAP_PLATFORM_PROFILE_WRITE (UINT64_C(1) << 9U)
#define MF_POWER_CAP_POWER_SENSOR (UINT64_C(1) << 10U)
#define MF_POWER_CAP_CLOCK_SENSOR (UINT64_C(1) << 11U)
#define MF_POWER_CAP_TEMP_SENSOR (UINT64_C(1) << 12U)
#define MF_POWER_CAP_PRIVILEGED_HELPER (UINT64_C(1) << 13U)

/* Applied control-plane bitmask (mf_power_telemetry_v1.applied_mask). */
#define MF_POWER_APPLIED_WAIT_POLICY (UINT64_C(1) << 0U)
#define MF_POWER_APPLIED_BATCH_LIMIT (UINT64_C(1) << 1U)
#define MF_POWER_APPLIED_COST_MODEL (UINT64_C(1) << 2U)
#define MF_POWER_APPLIED_DPM_LEVEL (UINT64_C(1) << 3U)
#define MF_POWER_APPLIED_SCLK_MASK (UINT64_C(1) << 4U)
#define MF_POWER_APPLIED_MCLK_MASK (UINT64_C(1) << 5U)
#define MF_POWER_APPLIED_OD_SCLK (UINT64_C(1) << 6U)
#define MF_POWER_APPLIED_PPT_CAP (UINT64_C(1) << 7U)
#define MF_POWER_APPLIED_PROFILE_MODE (UINT64_C(1) << 8U)
#define MF_POWER_APPLIED_PLATFORM_PROFILE (UINT64_C(1) << 9U)
#define MF_POWER_APPLIED_DRY_RUN (UINT64_C(1) << 10U)
#define MF_POWER_APPLIED_VIA_HELPER (UINT64_C(1) << 11U)
#define MF_POWER_APPLIED_UDEV_BOOTSTRAPPED (UINT64_C(1) << 12U)

/* Graceful degradation / diagnostic bitmask (mf_power_telemetry_v1.degraded_mask). */
#define MF_POWER_DEGRADED_NO_SYSFS_DEVICE (UINT64_C(1) << 0U)
#define MF_POWER_DEGRADED_GENERIC_PROFILE (UINT64_C(1) << 1U)
#define MF_POWER_DEGRADED_DPM_PERM (UINT64_C(1) << 2U)
#define MF_POWER_DEGRADED_SCLK_UNSUPPORTED (UINT64_C(1) << 3U)
#define MF_POWER_DEGRADED_MCLK_UNSUPPORTED (UINT64_C(1) << 4U)
#define MF_POWER_DEGRADED_OD_UNSUPPORTED (UINT64_C(1) << 5U)
#define MF_POWER_DEGRADED_PPT_UNSUPPORTED (UINT64_C(1) << 6U)
#define MF_POWER_DEGRADED_PROFILE_UNSUPPORTED (UINT64_C(1) << 7U)
#define MF_POWER_DEGRADED_PLATFORM_PROFILE_PERM (UINT64_C(1) << 8U)
#define MF_POWER_DEGRADED_SYSFS_DISABLED (UINT64_C(1) << 9U)
#define MF_POWER_DEGRADED_HELPER_UNAVAILABLE (UINT64_C(1) << 10U)

#define MF_POWER_MAX_DPM_LEVELS UINT32_C(16)
#define MF_POWER_PROFILE_ID_CAPACITY UINT32_C(64)

typedef struct mf_power_policy_v1 {
  uint32_t struct_size;
  uint32_t mode;                        /* MF_POWER_MODE_* */
  uint32_t base_preset;                 /* For CUSTOM: MF_POWER_MODE_AUTO/EFFICIENCY/PERFORMANCE */
  uint32_t efficiency_tier;             /* MF_POWER_EFF_TIER_* */
  uint32_t flags;                       /* MF_POWER_FLAG_* */
  uint32_t wait_policy;                 /* MF_POWER_WAIT_* */
  uint32_t spin_threshold_us;           /* 0 = immediate C6 sleep; valid when EXPLICIT_SPIN_US or non-AUTO */
  uint32_t dpm_level;                   /* MF_POWER_DPM_* */
  uint32_t power_profile_mode;          /* MF_POWER_PROFILE_* */
  uint32_t acpi_platform_profile;       /* MF_POWER_ACPI_PROFILE_* (opt-in) */
  uint32_t target_ppt_mw;               /* 0 = unchanged */
  uint32_t sclk_min_mhz;                /* 0 = unchanged */
  uint32_t sclk_max_mhz;                /* 0 = uncapped */
  uint32_t mclk_min_mhz;                /* 0 = unchanged; e.g. 937 on 0x1002:0x1900 */
  uint32_t batch_coalesce_limit;        /* 0 = preset default */
  uint32_t cost_model_energy_weight_q8; /* 0..255 Q8.8 energy penalty */
  uint32_t effective_clock_mhz;         /* 0 = auto from preset/caps; feeds hw_cost_model */
  uint32_t inter_batch_pace_us;         /* Optional pacing in us; 0 = off */
  char profile_override[MF_POWER_PROFILE_ID_CAPACITY];
  uint64_t reserved[4];
} mf_power_policy_v1;

typedef struct mf_power_caps_v1 {
  uint32_t struct_size;
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t revision_id;
  uint32_t gfx_ip;
  uint32_t is_integrated_apu;
  uint32_t cu_count;
  uint32_t is_exact_model_match;
  int32_t drm_card_index;
  int32_t drm_render_minor;
  uint64_t capability_flags;
  uint32_t ppt_min_mw;
  uint32_t ppt_max_mw;
  uint32_t ppt_default_mw;
  uint32_t sclk_min_hw_mhz;
  uint32_t sclk_max_hw_mhz;
  uint32_t dpm_sclk_level_count;
  uint32_t dpm_sclk_levels_mhz[MF_POWER_MAX_DPM_LEVELS];
  uint32_t dpm_mclk_level_count;
  uint32_t dpm_mclk_levels_mhz[MF_POWER_MAX_DPM_LEVELS];
  char matched_profile_id[MF_POWER_PROFILE_ID_CAPACITY];
  uint64_t reserved[4];
} mf_power_caps_v1;

typedef struct mf_power_telemetry_v1 {
  uint32_t struct_size;
  uint32_t effective_mode;
  uint32_t effective_efficiency_tier;
  uint32_t effective_wait_policy;
  uint32_t effective_spin_us;
  uint32_t effective_dpm_level;
  uint32_t effective_batch_limit;
  uint32_t effective_energy_weight_q8;
  uint32_t effective_clock_mhz;
  uint32_t is_exact_model_match;
  uint64_t applied_mask;
  uint64_t degraded_mask;
  uint32_t current_power_mw;
  uint32_t current_ppt_cap_mw;
  uint32_t current_sclk_mhz;
  uint32_t current_mclk_mhz;
  uint32_t gpu_busy_percent;
  uint32_t mem_busy_percent;
  int32_t temp_millic;
  uint32_t active_acpi_profile;
  uint64_t sample_time_ns;
  char matched_profile_id[MF_POWER_PROFILE_ID_CAPACITY];
  uint64_t reserved[4];
} mf_power_telemetry_v1;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_BACKEND_POWER_H */

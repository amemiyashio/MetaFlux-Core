#include "metaflux/platform/amd_power.h"

#include <stdio.h>
#include <string.h>

typedef struct mf_amd_model_entry_t {
  const char* profile_id;
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t gfx_ip;
  uint32_t is_apu;
  uint32_t default_cu_count;
  uint32_t peak_sclk_mhz;
  uint32_t sweetspot_eff_clk_mhz;
  uint32_t sweetspot_od_sclk_mhz;
  uint32_t eco_sclk_max_mhz;
  uint32_t mclk_floor_mhz;
  uint32_t sweetspot_ppt_mw;
  uint32_t eco_ppt_mw;
  uint32_t perf_ppt_mw;
  uint32_t sweetspot_energy_weight_q8;
  uint32_t eco_energy_weight_q8;
  uint32_t eff_batch_limit;
  uint32_t perf_batch_limit;
} mf_amd_model_entry_t;

/* Calibrated model-specific profile table.
 * Strictly keyed by PCI (vendor_id, device_id) so Radeon 780M Hawk Point
 * (0x1002:0x1900) sweet-spot parameters never leak onto unrelated AMD GPUs. */
static const mf_amd_model_entry_t kCalibratedModels[] = {
    {
        /* Primary target: Ryzen 7 H 255 / Hawk Point Radeon 780M (RADV PHOENIX)
         * Measured discrete SCLK: {800, 1100, 2600} MHz; MCLK: {400, 937, 937} MHz. */
        .profile_id = MF_AMD_PROFILE_ID_780M_HAWKPOINT,
        .vendor_id = MF_AMD_PCI_VENDOR_ID,
        .device_id = MF_AMD_PCI_DEVICE_RADEON_780M_HAWKPOINT,
        .gfx_ip = 1103U,
        .is_apu = 1U,
        .default_cu_count = 12U,
        .peak_sclk_mhz = 2600U,
        .sweetspot_eff_clk_mhz = 1850U,
        .sweetspot_od_sclk_mhz = 1900U,
        .eco_sclk_max_mhz = 1100U,
        .mclk_floor_mhz = 937U,
        .sweetspot_ppt_mw = 33000U,
        .eco_ppt_mw = 25000U,
        .perf_ppt_mw = 55000U,
        .sweetspot_energy_weight_q8 = 96U,
        .eco_energy_weight_q8 = 128U,
        .eff_batch_limit = 1024U,
        .perf_batch_limit = 512U,
    },
    {
        /* Sibling Phoenix1 Radeon 780M (0x1002:0x15bf, 2700 MHz peak). */
        .profile_id = MF_AMD_PROFILE_ID_780M_PHOENIX1,
        .vendor_id = MF_AMD_PCI_VENDOR_ID,
        .device_id = MF_AMD_PCI_DEVICE_RADEON_780M_PHOENIX1,
        .gfx_ip = 1103U,
        .is_apu = 1U,
        .default_cu_count = 12U,
        .peak_sclk_mhz = 2700U,
        .sweetspot_eff_clk_mhz = 1900U,
        .sweetspot_od_sclk_mhz = 1950U,
        .eco_sclk_max_mhz = 1100U,
        .mclk_floor_mhz = 937U,
        .sweetspot_ppt_mw = 35000U,
        .eco_ppt_mw = 25000U,
        .perf_ppt_mw = 54000U,
        .sweetspot_energy_weight_q8 = 96U,
        .eco_energy_weight_q8 = 128U,
        .eff_batch_limit = 1024U,
        .perf_batch_limit = 512U,
    },
};

static const mf_amd_model_entry_t* find_model_by_id(const char* profile_id) {
  if (profile_id == NULL || profile_id[0] == '\0') {
    return NULL;
  }
  const size_t n = sizeof(kCalibratedModels) / sizeof(kCalibratedModels[0]);
  for (size_t i = 0U; i < n; ++i) {
    if (strcmp(kCalibratedModels[i].profile_id, profile_id) == 0) {
      return &kCalibratedModels[i];
    }
  }
  /* Accept short aliases for convenience. */
  if (strcmp(profile_id, "0x1002:0x1900") == 0 || strcmp(profile_id, "radeon-780m-1900") == 0) {
    return &kCalibratedModels[0];
  }
  if (strcmp(profile_id, "0x1002:0x15bf") == 0 || strcmp(profile_id, "radeon-780m-15bf") == 0) {
    return &kCalibratedModels[1];
  }
  return NULL;
}

static const mf_amd_model_entry_t* find_model_by_pci(uint32_t vendor_id, uint32_t device_id) {
  const size_t n = sizeof(kCalibratedModels) / sizeof(kCalibratedModels[0]);
  for (size_t i = 0U; i < n; ++i) {
    if (kCalibratedModels[i].vendor_id == vendor_id &&
        kCalibratedModels[i].device_id == device_id) {
      return &kCalibratedModels[i];
    }
  }
  return NULL;
}

static void copy_profile_id(char dst[MF_POWER_PROFILE_ID_CAPACITY], const char* src) {
  if (dst == NULL) {
    return;
  }
  memset(dst, 0, MF_POWER_PROFILE_ID_CAPACITY);
  if (src != NULL) {
    snprintf(dst, MF_POWER_PROFILE_ID_CAPACITY, "%s", src);
  }
}

void mf_power_policy_init_default(mf_power_policy_v1* out_policy) {
  if (out_policy == NULL) {
    return;
  }
  memset(out_policy, 0, sizeof(*out_policy));
  out_policy->struct_size = (uint32_t)sizeof(mf_power_policy_v1);
  out_policy->mode = MF_POWER_MODE_AUTO;
  out_policy->base_preset = MF_POWER_MODE_AUTO;
  out_policy->efficiency_tier = MF_POWER_EFF_TIER_AUTO;
  out_policy->flags = MF_POWER_FLAG_APPLY_SYSFS | MF_POWER_FLAG_NO_THRASH |
                      MF_POWER_FLAG_ALLOW_HELPER;
  out_policy->wait_policy = MF_POWER_WAIT_AUTO;
  out_policy->dpm_level = MF_POWER_DPM_UNCHANGED;
  out_policy->power_profile_mode = MF_POWER_PROFILE_UNCHANGED;
  out_policy->acpi_platform_profile = MF_POWER_ACPI_PROFILE_UNCHANGED;
}

bool mf_amd_power_match_profile(uint32_t vendor_id, uint32_t device_id, uint32_t gfx_ip,
                                uint32_t is_integrated_apu, const char* override_id,
                                char out_profile_id[MF_POWER_PROFILE_ID_CAPACITY],
                                uint32_t* out_is_exact) {
  (void)gfx_ip;
  (void)is_integrated_apu;
  if (override_id != NULL && override_id[0] != '\0') {
    const mf_amd_model_entry_t* ov = find_model_by_id(override_id);
    if (ov != NULL) {
      copy_profile_id(out_profile_id, ov->profile_id);
      if (out_is_exact != NULL) {
        *out_is_exact = 1U;
      }
      return true;
    }
    copy_profile_id(out_profile_id, override_id);
    if (out_is_exact != NULL) {
      *out_is_exact = 0U;
    }
    return false;
  }

  const mf_amd_model_entry_t* exact = find_model_by_pci(vendor_id, device_id);
  if (exact != NULL) {
    copy_profile_id(out_profile_id, exact->profile_id);
    if (out_is_exact != NULL) {
      *out_is_exact = 1U;
    }
    return true;
  }

  if (vendor_id == MF_AMD_PCI_VENDOR_ID) {
    copy_profile_id(out_profile_id, MF_AMD_PROFILE_ID_GENERIC_AMD);
  } else {
    copy_profile_id(out_profile_id, MF_AMD_PROFILE_ID_GENERIC_NON_AMD);
  }
  if (out_is_exact != NULL) {
    *out_is_exact = 0U;
  }
  return false;
}

mf_backend_status_v1 mf_amd_power_resolve_preset(const mf_power_caps_v1* caps, uint32_t mode,
                                                 uint32_t efficiency_tier,
                                                 uint32_t is_kfd_backend,
                                                 mf_power_policy_v1* out_policy) {
  if (out_policy == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (mode > MF_POWER_MODE_CUSTOM) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (efficiency_tier > MF_POWER_EFF_TIER_ECO_LOW_SCLK) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  mf_power_policy_init_default(out_policy);
  out_policy->mode = mode;

  const mf_amd_model_entry_t* model = NULL;
  if (caps != NULL) {
    if (caps->matched_profile_id[0] != '\0') {
      model = find_model_by_id(caps->matched_profile_id);
    }
    if (model == NULL) {
      model = find_model_by_pci(caps->vendor_id, caps->device_id);
    }
  }

  const uint32_t eff_tier = (efficiency_tier == MF_POWER_EFF_TIER_AUTO)
                                ? MF_POWER_EFF_TIER_SWEETSPOT
                                : efficiency_tier;

  if (mode == MF_POWER_MODE_AUTO) {
    out_policy->base_preset = MF_POWER_MODE_AUTO;
    out_policy->efficiency_tier = MF_POWER_EFF_TIER_AUTO;
    out_policy->wait_policy = MF_POWER_WAIT_AUTO;
    out_policy->spin_threshold_us = 200U;
    out_policy->dpm_level = MF_POWER_DPM_UNCHANGED;
    out_policy->power_profile_mode = MF_POWER_PROFILE_UNCHANGED;
    out_policy->acpi_platform_profile = MF_POWER_ACPI_PROFILE_UNCHANGED;
    out_policy->batch_coalesce_limit = is_kfd_backend ? 16U : 512U;
    out_policy->cost_model_energy_weight_q8 = 0U;
    out_policy->effective_clock_mhz =
        (model != NULL) ? model->peak_sclk_mhz
                        : ((caps != NULL && caps->sclk_max_hw_mhz > 0U) ? caps->sclk_max_hw_mhz
                                                                        : 0U);
    return MF_BACKEND_SUCCESS;
  }

  if (mode == MF_POWER_MODE_EFFICIENCY) {
    out_policy->base_preset = MF_POWER_MODE_EFFICIENCY;
    out_policy->efficiency_tier = eff_tier;
    out_policy->wait_policy = MF_POWER_WAIT_INTERRUPT_C6;
    out_policy->spin_threshold_us = 0U;
    out_policy->flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US | MF_POWER_FLAG_EXPLICIT_ENERGY_WEIGHT;
    out_policy->batch_coalesce_limit = is_kfd_backend ? 32U : 1024U;

    if (model != NULL) {
      out_policy->batch_coalesce_limit = is_kfd_backend ? 32U : model->eff_batch_limit;
      out_policy->mclk_min_mhz = model->mclk_floor_mhz;
      out_policy->flags |= MF_POWER_FLAG_LOCK_MCLK_HIGH;

      if (eff_tier == MF_POWER_EFF_TIER_ECO_LOW_SCLK) {
        /* 0x1002:0x1900 eco_1100: cap SCLK <= 1100 MHz while locking MCLK = 937 MHz. */
        out_policy->dpm_level = MF_POWER_DPM_MANUAL;
        out_policy->power_profile_mode = MF_POWER_PROFILE_POWER_SAVING;
        out_policy->acpi_platform_profile = MF_POWER_ACPI_PROFILE_LOW_POWER;
        out_policy->target_ppt_mw = model->eco_ppt_mw;
        out_policy->sclk_max_mhz = model->eco_sclk_max_mhz;
        out_policy->effective_clock_mhz = model->eco_sclk_max_mhz;
        out_policy->cost_model_energy_weight_q8 = model->eco_energy_weight_q8;
      } else {
        /* Option A default (sweetspot_standard):
         * Tier 1: PPT=33W / OD SCLK=1900 MHz if unlocked;
         * Tier 2: profile_standard (avoids profile_peak overvolting & preserves 64way throughput);
         * Tier 3: C6 zero-spin + energy-weighted hw_cost_model. */
        out_policy->dpm_level = MF_POWER_DPM_PROFILE_STANDARD;
        out_policy->power_profile_mode = MF_POWER_PROFILE_POWER_SAVING;
        out_policy->acpi_platform_profile = MF_POWER_ACPI_PROFILE_BALANCED;
        out_policy->target_ppt_mw = model->sweetspot_ppt_mw;
        out_policy->sclk_max_mhz = model->sweetspot_od_sclk_mhz;
        out_policy->effective_clock_mhz = model->sweetspot_eff_clk_mhz;
        out_policy->cost_model_energy_weight_q8 = model->sweetspot_energy_weight_q8;
      }
    } else {
      /* Generic fallback for uncalibrated GPUs: NEVER apply 780M watt/MHz constants. */
      out_policy->dpm_level =
          (caps != NULL && caps->vendor_id == MF_AMD_PCI_VENDOR_ID) ? MF_POWER_DPM_AUTO
                                                                    : MF_POWER_DPM_UNCHANGED;
      out_policy->power_profile_mode = MF_POWER_PROFILE_UNCHANGED;
      out_policy->acpi_platform_profile = MF_POWER_ACPI_PROFILE_BALANCED;
      out_policy->target_ppt_mw = 0U;
      out_policy->sclk_max_mhz = 0U;
      out_policy->mclk_min_mhz = 0U;
      out_policy->effective_clock_mhz = 0U;
      out_policy->cost_model_energy_weight_q8 = 80U;
    }
    return MF_BACKEND_SUCCESS;
  }

  if (mode == MF_POWER_MODE_PERFORMANCE) {
    out_policy->base_preset = MF_POWER_MODE_PERFORMANCE;
    out_policy->efficiency_tier = MF_POWER_EFF_TIER_AUTO;
    out_policy->wait_policy =
        is_kfd_backend ? MF_POWER_WAIT_ACTIVE_POLL : MF_POWER_WAIT_HYBRID_SPIN;
    out_policy->spin_threshold_us = 200U;
    out_policy->flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US | MF_POWER_FLAG_EXPLICIT_ENERGY_WEIGHT;
    out_policy->batch_coalesce_limit = is_kfd_backend ? 16U : 512U;
    out_policy->cost_model_energy_weight_q8 = 0U;
    out_policy->acpi_platform_profile = MF_POWER_ACPI_PROFILE_PERFORMANCE;

    if (model != NULL) {
      out_policy->batch_coalesce_limit = is_kfd_backend ? 16U : model->perf_batch_limit;
      /* On integrated AMD APUs (e.g. Hawk Point 0x1002:0x1900), dpm=profile_peak disables
       * SMU SmartShift CPU/GPU power sharing and throttles host CPU packing by ~2.8x;
       * dpm=high holds 2600 MHz solid while keeping Zen4 host threads at full boost! */
      out_policy->dpm_level = model->is_apu ? MF_POWER_DPM_HIGH : MF_POWER_DPM_PROFILE_PEAK;
      out_policy->power_profile_mode = MF_POWER_PROFILE_COMPUTE;
      out_policy->target_ppt_mw = model->perf_ppt_mw;
      out_policy->sclk_max_mhz = 0U; /* uncapped up to 2600/2700 MHz */
      out_policy->mclk_min_mhz = model->mclk_floor_mhz;
      out_policy->effective_clock_mhz = model->peak_sclk_mhz;
    } else {
      out_policy->dpm_level =
          (caps != NULL && caps->vendor_id == MF_AMD_PCI_VENDOR_ID)
              ? (caps->is_integrated_apu ? MF_POWER_DPM_HIGH : MF_POWER_DPM_PROFILE_PEAK)
              : MF_POWER_DPM_UNCHANGED;
      out_policy->power_profile_mode = MF_POWER_PROFILE_UNCHANGED;
      out_policy->target_ppt_mw = 0U;
      out_policy->sclk_max_mhz = 0U;
      out_policy->mclk_min_mhz = 0U;
      out_policy->effective_clock_mhz =
          (caps != NULL && caps->sclk_max_hw_mhz > 0U) ? caps->sclk_max_hw_mhz : 0U;
    }
    return MF_BACKEND_SUCCESS;
  }

  /* MF_POWER_MODE_CUSTOM: default base is AUTO until finalized with caller overrides. */
  out_policy->base_preset = MF_POWER_MODE_AUTO;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_finalize_policy(const mf_power_caps_v1* caps,
                                                  uint32_t is_kfd_backend,
                                                  const mf_power_policy_v1* requested,
                                                  mf_power_policy_v1* out_resolved) {
  if (requested == NULL || out_resolved == NULL ||
      requested->struct_size < sizeof(mf_power_policy_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (requested->mode > MF_POWER_MODE_CUSTOM || requested->base_preset > MF_POWER_MODE_PERFORMANCE ||
      requested->efficiency_tier > MF_POWER_EFF_TIER_ECO_LOW_SCLK ||
      requested->wait_policy > MF_POWER_WAIT_ACTIVE_POLL ||
      requested->dpm_level > MF_POWER_DPM_PROFILE_PEAK ||
      requested->power_profile_mode > MF_POWER_PROFILE_COMPUTE ||
      requested->acpi_platform_profile > MF_POWER_ACPI_PROFILE_PERFORMANCE) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (requested->sclk_min_mhz > 0U && requested->sclk_max_mhz > 0U &&
      requested->sclk_min_mhz > requested->sclk_max_mhz) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  mf_power_caps_v1 eff_caps;
  memset(&eff_caps, 0, sizeof(eff_caps));
  if (caps != NULL) {
    eff_caps = *caps;
  }
  if (requested->profile_override[0] != '\0') {
    (void)mf_amd_power_match_profile(eff_caps.vendor_id, eff_caps.device_id, eff_caps.gfx_ip,
                                     eff_caps.is_integrated_apu, requested->profile_override,
                                     eff_caps.matched_profile_id, &eff_caps.is_exact_model_match);
  }

  const uint32_t preset_mode =
      (requested->mode == MF_POWER_MODE_CUSTOM) ? requested->base_preset : requested->mode;
  mf_power_policy_v1 resolved;
  const mf_backend_status_v1 st = mf_amd_power_resolve_preset(
      &eff_caps, preset_mode, requested->efficiency_tier, is_kfd_backend, &resolved);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  resolved.mode = requested->mode;
  resolved.base_preset = preset_mode;
  if (requested->efficiency_tier != MF_POWER_EFF_TIER_AUTO) {
    resolved.efficiency_tier = requested->efficiency_tier;
  }

  /* Respect caller control flags cleanly (APPLY_SYSFS, STRICT_SYSFS, PRESERVE, DRY_RUN, ACPI,
   * privilege elevation / helper fallback). */
  const uint32_t kCallerFlags =
      MF_POWER_FLAG_APPLY_SYSFS | MF_POWER_FLAG_STRICT_SYSFS | MF_POWER_FLAG_PRESERVE_ON_EXIT |
      MF_POWER_FLAG_DRY_RUN | MF_POWER_FLAG_NO_THRASH | MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE |
      MF_POWER_FLAG_ALLOW_HELPER | MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV | MF_POWER_FLAG_ALLOW_PKEXEC;
  resolved.flags = (resolved.flags & ~kCallerFlags) |
                   (requested->flags & (kCallerFlags | MF_POWER_FLAG_LOCK_MCLK_HIGH));

  if (requested->wait_policy != MF_POWER_WAIT_AUTO) {
    resolved.wait_policy = requested->wait_policy;
    if (requested->wait_policy == MF_POWER_WAIT_INTERRUPT_C6 &&
        (requested->flags & MF_POWER_FLAG_EXPLICIT_SPIN_US) == 0U) {
      resolved.spin_threshold_us = 0U;
    }
  }
  if ((requested->flags & MF_POWER_FLAG_EXPLICIT_SPIN_US) != 0U ||
      (requested->spin_threshold_us > 0U && requested->mode == MF_POWER_MODE_CUSTOM)) {
    resolved.spin_threshold_us = requested->spin_threshold_us > 5000U ? 5000U
                                                                      : requested->spin_threshold_us;
    resolved.flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US;
  }
  if (requested->dpm_level != MF_POWER_DPM_UNCHANGED) {
    resolved.dpm_level = requested->dpm_level;
  }
  if (requested->power_profile_mode != MF_POWER_PROFILE_UNCHANGED) {
    resolved.power_profile_mode = requested->power_profile_mode;
  }
  if (requested->acpi_platform_profile != MF_POWER_ACPI_PROFILE_UNCHANGED) {
    resolved.acpi_platform_profile = requested->acpi_platform_profile;
  }
  if (requested->target_ppt_mw > 0U) {
    resolved.target_ppt_mw = requested->target_ppt_mw;
  }
  if (requested->sclk_min_mhz > 0U) {
    resolved.sclk_min_mhz = requested->sclk_min_mhz;
  }
  if (requested->sclk_max_mhz > 0U) {
    resolved.sclk_max_mhz = requested->sclk_max_mhz;
    if (requested->effective_clock_mhz == 0U) {
      resolved.effective_clock_mhz = requested->sclk_max_mhz;
    }
  }
  if (requested->mclk_min_mhz > 0U) {
    resolved.mclk_min_mhz = requested->mclk_min_mhz;
  }
  if (requested->batch_coalesce_limit > 0U) {
    uint32_t lim = requested->batch_coalesce_limit;
    if (lim > 2048U) {
      lim = 2048U;
    }
    resolved.batch_coalesce_limit = lim;
  }
  if ((requested->flags & MF_POWER_FLAG_EXPLICIT_ENERGY_WEIGHT) != 0U ||
      (requested->cost_model_energy_weight_q8 > 0U && requested->mode == MF_POWER_MODE_CUSTOM)) {
    resolved.cost_model_energy_weight_q8 =
        requested->cost_model_energy_weight_q8 > 255U ? 255U
                                                      : requested->cost_model_energy_weight_q8;
    resolved.flags |= MF_POWER_FLAG_EXPLICIT_ENERGY_WEIGHT;
  }
  if (requested->effective_clock_mhz > 0U) {
    resolved.effective_clock_mhz = requested->effective_clock_mhz;
  }
  if (requested->inter_batch_pace_us > 0U) {
    resolved.inter_batch_pace_us =
        requested->inter_batch_pace_us > 50000U ? 50000U : requested->inter_batch_pace_us;
  }
  if (requested->profile_override[0] != '\0') {
    copy_profile_id(resolved.profile_override, requested->profile_override);
  }

  *out_resolved = resolved;
  return MF_BACKEND_SUCCESS;
}

#define _POSIX_C_SOURCE 200809L

#include "metaflux/platform/amd_power.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int mkdir_p(const char* path) {
  char tmp[1024];
  snprintf(tmp, sizeof(tmp), "%s", path);
  for (char* p = tmp + 1; *p != '\0'; ++p) {
    if (*p == '/') {
      *p = '\0';
      (void)mkdir(tmp, 0755);
      *p = '/';
    }
  }
  return (mkdir(tmp, 0755) == 0 || errno == EEXIST) ? 0 : -1;
}

static int write_str(const char* path, const char* content) {
  FILE* f = fopen(path, "wb");
  if (f == NULL) {
    return -1;
  }
  const size_t len = strlen(content);
  const size_t n = fwrite(content, 1U, len, f);
  fclose(f);
  return n == len ? 0 : -1;
}

static int read_str(const char* path, char* buf, size_t cap) {
  FILE* f = fopen(path, "rb");
  if (f == NULL) {
    return -1;
  }
  const size_t n = fread(buf, 1U, cap - 1U, f);
  fclose(f);
  buf[n] = '\0';
  while (n > 0U && (buf[strlen(buf) - 1U] == '\n' || buf[strlen(buf) - 1U] == '\r')) {
    buf[strlen(buf) - 1U] = '\0';
  }
  return 0;
}

static int create_fake_780m_sysfs(const char* root, int with_ppt, int readonly_dpm) {
  char p[1024];
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0", root);
  if (mkdir_p(p) != 0) return -1;
  snprintf(p, sizeof(p), "%s/firmware/acpi", root);
  if (mkdir_p(p) != 0) return -1;

  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/vendor", root);
  if (write_str(p, "0x1002\n") != 0) return -1;
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/device", root);
  if (write_str(p, "0x1900\n") != 0) return -1;
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/revision", root);
  if (write_str(p, "0xc8\n") != 0) return -1;

  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root);
  if (write_str(p, "auto\n") != 0) return -1;
  if (readonly_dpm) {
    (void)chmod(p, 0444);
  }

  /* Exact real Radeon 780M 0x1002:0x1900 pp_dpm_sclk / pp_dpm_mclk tables. */
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_dpm_sclk", root);
  if (write_str(p, "0: 800Mhz \n1: 1100Mhz \n2: 2600Mhz *\n") != 0) return -1;

  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_dpm_mclk", root);
  if (write_str(p, "0: 400Mhz \n1: 937Mhz *\n2: 937Mhz \n") != 0) return -1;

  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_power_profile_mode", root);
  if (write_str(p,
                "NUM        MODE_NAME\n"
                "  0   BOOTUP_DEFAULT*:\n"
                "  1   3D_FULL_SCREEN :\n"
                "  2     POWER_SAVING :\n"
                "  3            VIDEO :\n"
                "  4               VR :\n"
                "  5          COMPUTE :\n") != 0) {
    return -1;
  }

  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/gpu_busy_percent", root);
  if (write_str(p, "88\n") != 0) return -1;

  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/power1_average", root);
  if (write_str(p, "33500000\n") != 0) return -1;
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/temp1_input", root);
  if (write_str(p, "64000\n") != 0) return -1;

  if (with_ppt) {
    snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/power1_cap", root);
    if (write_str(p, "54000000\n") != 0) return -1;
    snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/power1_cap_min", root);
    if (write_str(p, "15000000\n") != 0) return -1;
    snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/power1_cap_max", root);
    if (write_str(p, "65000000\n") != 0) return -1;
  }

  snprintf(p, sizeof(p), "%s/firmware/acpi/platform_profile", root);
  if (write_str(p, "balanced\n") != 0) return -1;
  snprintf(p, sizeof(p), "%s/firmware/acpi/platform_profile_choices", root);
  if (write_str(p, "low-power balanced performance\n") != 0) return -1;
  return 0;
}

static int test_model_isolation(void) {
  char prof[MF_POWER_PROFILE_ID_CAPACITY];
  uint32_t exact = 0U;

  /* 1. Exact Radeon 780M Hawk Point 0x1002:0x1900 */
  if (!mf_amd_power_match_profile(0x1002U, 0x1900U, 1103U, 1U, NULL, prof, &exact) ||
      exact != 1U || strcmp(prof, MF_AMD_PROFILE_ID_780M_HAWKPOINT) != 0) {
    fprintf(stderr, "FAIL: 0x1002:0x1900 exact profile match failed (%s)\n", prof);
    return 1;
  }

  /* 2. Sibling Phoenix1 0x1002:0x15bf matches its own distinct profile */
  if (!mf_amd_power_match_profile(0x1002U, 0x15bfU, 1103U, 1U, NULL, prof, &exact) ||
      exact != 1U || strcmp(prof, MF_AMD_PROFILE_ID_780M_PHOENIX1) != 0) {
    fprintf(stderr, "FAIL: 0x1002:0x15bf sibling profile match failed (%s)\n", prof);
    return 1;
  }

  /* 3. Uncalibrated dGPU (e.g. RX 7900 XTX 0x1002:0x744c) MUST NOT inherit 780M 33W/1900MHz! */
  if (mf_amd_power_match_profile(0x1002U, 0x744cU, 1100U, 0U, NULL, prof, &exact) || exact != 0U ||
      strcmp(prof, MF_AMD_PROFILE_ID_GENERIC_AMD) != 0) {
    fprintf(stderr, "FAIL: uncalibrated AMD dGPU should use generic-amd-safe (%s)\n", prof);
    return 1;
  }
  mf_power_caps_v1 dgpu_caps;
  memset(&dgpu_caps, 0, sizeof(dgpu_caps));
  dgpu_caps.struct_size = (uint32_t)sizeof(dgpu_caps);
  dgpu_caps.vendor_id = 0x1002U;
  dgpu_caps.device_id = 0x744cU;
  snprintf(dgpu_caps.matched_profile_id, sizeof(dgpu_caps.matched_profile_id), "%s", prof);

  mf_power_policy_v1 dgpu_eff;
  if (mf_amd_power_resolve_preset(&dgpu_caps, MF_POWER_MODE_EFFICIENCY, MF_POWER_EFF_TIER_SWEETSPOT,
                                  0U, &dgpu_eff) != MF_BACKEND_SUCCESS) {
    return 1;
  }
  if (dgpu_eff.target_ppt_mw != 0U || dgpu_eff.sclk_max_mhz != 0U || dgpu_eff.mclk_min_mhz != 0U) {
    fprintf(stderr, "FAIL: 780M constants leaked into generic AMD dGPU policy!\n");
    return 1;
  }
  return 0;
}

static int test_780m_option_a_and_eco_1100(const char* tmp_base) {
  char root[512];
  snprintf(root, sizeof(root), "%s/sysfs_780m_no_ppt", tmp_base);
  if (create_fake_780m_sysfs(root, 0, 0) != 0) {
    fprintf(stderr, "FAIL: could not create fake sysfs at %s\n", root);
    return 1;
  }

  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = 0x1002U;
  sel.device_id = 0x1900U;
  sel.gfx_ip = 1103U;
  sel.is_integrated_apu = 1U;
  sel.cu_count = 12U;
  sel.drm_render_minor = 128;
  sel.drm_card_index = -1;
  sel.sysfs_root = root;

  mf_amd_power_controller_t* ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) {
    fprintf(stderr, "FAIL: mf_amd_power_create failed\n");
    return 1;
  }

  mf_power_caps_v1 caps;
  memset(&caps, 0, sizeof(caps));
  caps.struct_size = (uint32_t)sizeof(caps);
  if (mf_amd_power_query_caps(ctrl, &caps) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if (caps.is_exact_model_match != 1U ||
      strcmp(caps.matched_profile_id, MF_AMD_PROFILE_ID_780M_HAWKPOINT) != 0 ||
      caps.dpm_sclk_level_count != 3U || caps.dpm_sclk_levels_mhz[1] != 1100U ||
      caps.dpm_sclk_levels_mhz[2] != 2600U || caps.dpm_mclk_level_count != 3U ||
      caps.dpm_mclk_levels_mhz[1] != 937U) {
    fprintf(stderr, "FAIL: unexpected 780M caps probe (exact=%u sclk_cnt=%u mclk_cnt=%u)\n",
            caps.is_exact_model_match, caps.dpm_sclk_level_count, caps.dpm_mclk_level_count);
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  /* Option A default: EFFICIENCY + SWEETSPOT (no writable PPT/OD -> falls back to profile_standard). */
  mf_power_policy_v1 pol;
  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_EFFICIENCY;
  pol.efficiency_tier = MF_POWER_EFF_TIER_AUTO;

  mf_power_telemetry_v1 tel;
  memset(&tel, 0, sizeof(tel));
  tel.struct_size = (uint32_t)sizeof(tel);
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  char buf[128];
  char p[1024];
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "profile_standard") != 0) {
    fprintf(stderr, "FAIL: Option A default expected profile_standard, got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if (tel.effective_wait_policy != MF_POWER_WAIT_INTERRUPT_C6 || tel.effective_spin_us != 0U ||
      tel.effective_energy_weight_q8 != 96U || tel.effective_clock_mhz != 1850U) {
    fprintf(stderr, "FAIL: Option A telemetry mismatch (wait=%u spin=%u ew=%u clk=%u)\n",
            tel.effective_wait_policy, tel.effective_spin_us, tel.effective_energy_weight_q8,
            tel.effective_clock_mhz);
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  /* Sub-tier eco_1100 + opt-in ACPI platform_profile: manual + SCLK "0 1" + MCLK "1 2" + POWER_SAVING + low-power. */
  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_EFFICIENCY;
  pol.efficiency_tier = MF_POWER_EFF_TIER_ECO_LOW_SCLK;
  pol.flags |= MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE;
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "manual") != 0) {
    fprintf(stderr, "FAIL: eco_1100 expected dpm=manual, got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_dpm_sclk", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "0 1") != 0) {
    fprintf(stderr, "FAIL: eco_1100 expected pp_dpm_sclk='0 1', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_dpm_mclk", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "1 2") != 0) {
    fprintf(stderr, "FAIL: eco_1100 expected pp_dpm_mclk='1 2' (937MHz lock!), got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_power_profile_mode", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "2") != 0) {
    fprintf(stderr, "FAIL: eco_1100 expected pp_power_profile_mode='2' (POWER_SAVING), got '%s'\n",
            buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/firmware/acpi/platform_profile", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "low-power") != 0) {
    fprintf(stderr, "FAIL: eco_1100 expected acpi platform_profile='low-power', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  /* Switch to PERFORMANCE: dpm=high on APU (avoids SMU13 profile_peak CPU starvation) +
   * spin=200 + energy_weight=0 + clock=2600 + acpi performance. */
  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_PERFORMANCE;
  pol.flags |= MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE;
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "high") != 0) {
    fprintf(stderr, "FAIL: performance on 780M APU expected dpm='high', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/firmware/acpi/platform_profile", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "performance") != 0) {
    fprintf(stderr, "FAIL: performance expected acpi='performance', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if (tel.effective_energy_weight_q8 != 0U || tel.effective_clock_mhz != 2600U ||
      tel.effective_spin_us != 200U) {
    fprintf(stderr, "FAIL: performance telemetry mismatch\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  /* RAII destroy MUST restore original "auto" DPM and "balanced" ACPI profile. */
  mf_amd_power_destroy(ctrl);
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "auto") != 0) {
    fprintf(stderr, "FAIL: RAII restore expected dpm='auto', got '%s'\n", buf);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/firmware/acpi/platform_profile", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "balanced") != 0) {
    fprintf(stderr, "FAIL: RAII restore expected acpi='balanced', got '%s'\n", buf);
    return 1;
  }
  return 0;
}

static int test_ppt_clamp_and_readonly_degrade(const char* tmp_base) {
  char root_ppt[512];
  snprintf(root_ppt, sizeof(root_ppt), "%s/sysfs_780m_ppt", tmp_base);
  if (create_fake_780m_sysfs(root_ppt, 1, 0) != 0) return 1;

  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = 0x1002U;
  sel.device_id = 0x1900U;
  sel.drm_render_minor = 128;
  sel.drm_card_index = -1;
  sel.sysfs_root = root_ppt;

  mf_amd_power_controller_t* ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) return 1;

  /* When PPT is writable, EFFICIENCY sweetspot writes 33000000 uW and uses dpm=auto. */
  mf_power_policy_v1 pol;
  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_EFFICIENCY;
  mf_power_telemetry_v1 tel;
  memset(&tel, 0, sizeof(tel));
  tel.struct_size = (uint32_t)sizeof(tel);
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  char p[1024];
  char buf[128];
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/power1_cap", root_ppt);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "33000000") != 0) {
    fprintf(stderr, "FAIL: expected power1_cap='33000000', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  /* Destroy must restore original 54000000 uW. */
  mf_amd_power_destroy(ctrl);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "54000000") != 0) {
    fprintf(stderr, "FAIL: expected restored power1_cap='54000000', got '%s'\n", buf);
    return 1;
  }

  /* Read-only DPM graceful degradation vs strict failure. */
  char root_ro[512];
  snprintf(root_ro, sizeof(root_ro), "%s/sysfs_780m_ro", tmp_base);
  if (create_fake_780m_sysfs(root_ro, 0, 1) != 0) return 1;
  sel.sysfs_root = root_ro;
  ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) return 1;

  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_PERFORMANCE;
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    fprintf(stderr, "FAIL: readonly sysfs in auto mode must gracefully degrade!\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if ((tel.degraded_mask & MF_POWER_DEGRADED_DPM_PERM) == 0ULL) {
    fprintf(stderr, "FAIL: expected MF_POWER_DEGRADED_DPM_PERM bit set\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  pol.flags |= MF_POWER_FLAG_STRICT_SYSFS;
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) == MF_BACKEND_SUCCESS) {
    fprintf(stderr, "FAIL: strict sysfs on readonly node must fail!\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  mf_amd_power_destroy(ctrl);
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root_ro);
  (void)chmod(p, 0644);
  return 0;
}

static int test_json_env_param_precedence(const char* tmp_base) {
  char cfg_path[512];
  snprintf(cfg_path, sizeof(cfg_path), "%s/power.json", tmp_base);
  const char* json =
      "{\n"
      "  \"version\": 1,\n"
      "  \"mode\": \"efficiency\",\n"
      "  \"devices\": {\n"
      "    \"0x1002:0x1900\": {\n"
      "      \"efficiency\": {\n"
      "        \"ppt_watts\": 31,\n"
      "        \"energy_weight_q8\": 112,\n"
      "        \"batch_limit\": 768\n"
      "      },\n"
      "      \"performance\": {\n"
      "        \"spin_us\": 350\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "}\n";
  if (write_str(cfg_path, json) != 0) return 1;

  mf_power_caps_v1 caps;
  memset(&caps, 0, sizeof(caps));
  caps.struct_size = (uint32_t)sizeof(caps);
  caps.vendor_id = 0x1002U;
  caps.device_id = 0x1900U;
  caps.gfx_ip = 1103U;
  caps.is_exact_model_match = 1U;
  snprintf(caps.matched_profile_id, sizeof(caps.matched_profile_id), "%s",
           MF_AMD_PROFILE_ID_780M_HAWKPOINT);

  unsetenv("METAFLUX_POWER_MODE");
  unsetenv("METAFLUX_POWER_PPT_WATTS");
  unsetenv("METAFLUX_POWER_SPIN_US");

  mf_power_policy_v1 pol;
  if (mf_amd_power_resolve_from_environment(&caps, 0U, cfg_path, NULL, &pol) !=
      MF_BACKEND_SUCCESS) {
    return 1;
  }
  if (pol.mode != MF_POWER_MODE_EFFICIENCY || pol.target_ppt_mw != 31000U ||
      pol.cost_model_energy_weight_q8 != 112U || pol.batch_coalesce_limit != 768U) {
    fprintf(stderr, "FAIL: JSON device-specific resolution mismatch (ppt=%u ew=%u batch=%u)\n",
            pol.target_ppt_mw, pol.cost_model_energy_weight_q8, pol.batch_coalesce_limit);
    return 1;
  }

  /* ENV mode=performance must select the JSON "performance" block (spin_us=350),
   * and param string spin_us=120 must override ENV! */
  setenv("METAFLUX_POWER_MODE", "performance", 1);
  if (mf_amd_power_resolve_from_environment(&caps, 0U, cfg_path, NULL, &pol) !=
      MF_BACKEND_SUCCESS) {
    return 1;
  }
  if (pol.mode != MF_POWER_MODE_PERFORMANCE || pol.spin_threshold_us != 350U) {
    fprintf(stderr, "FAIL: ENV mode did not select JSON performance section (spin=%u)\n",
            pol.spin_threshold_us);
    return 1;
  }

  if (mf_amd_power_resolve_from_environment(&caps, 0U, cfg_path, "spin_us=120", &pol) !=
      MF_BACKEND_SUCCESS) {
    return 1;
  }
  if (pol.spin_threshold_us != 120U) {
    fprintf(stderr, "FAIL: param string did not override JSON/ENV spin_us\n");
    return 1;
  }
  unsetenv("METAFLUX_POWER_MODE");
  return 0;
}

static int test_780m_od_sclk_manual_order(const char* tmp_base) {
  char root[512];
  snprintf(root, sizeof(root), "%s/sysfs_780m_od", tmp_base);
  if (create_fake_780m_sysfs(root, 0, 0) != 0) {
    return 1;
  }
  char od_path[1024];
  snprintf(od_path, sizeof(od_path), "%s/class/drm/renderD128/device/pp_od_clk_voltage", root);
  if (write_str(od_path,
                "OD_SCLK:\n0:        800Mhz\n1:       2600Mhz\nOD_RANGE:\nSCLK:     800Mhz       2600Mhz\n") !=
      0) {
    return 1;
  }

  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = 0x1002U;
  sel.device_id = 0x1900U;
  sel.gfx_ip = 1103U;
  sel.is_integrated_apu = 1U;
  sel.cu_count = 12U;
  sel.drm_render_minor = 128;
  sel.drm_card_index = -1;
  sel.sysfs_root = root;

  mf_amd_power_controller_t* ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) return 1;

  mf_power_policy_v1 pol;
  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_EFFICIENCY;
  pol.efficiency_tier = MF_POWER_EFF_TIER_SWEETSPOT;

  mf_power_telemetry_v1 tel;
  memset(&tel, 0, sizeof(tel));
  tel.struct_size = (uint32_t)sizeof(tel);
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  char dpm_path[1024];
  char mclk_path[1024];
  char buf[128];
  snprintf(dpm_path, sizeof(dpm_path),
           "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root);
  snprintf(mclk_path, sizeof(mclk_path), "%s/class/drm/renderD128/device/pp_dpm_mclk", root);

  if ((tel.applied_mask & MF_POWER_APPLIED_OD_SCLK) == 0ULL ||
      read_str(dpm_path, buf, sizeof(buf)) != 0 || strcmp(buf, "manual") != 0) {
    fprintf(stderr, "FAIL: OD sweetspot expected dpm=manual + OD_SCLK applied (dpm='%s')\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if (read_str(mclk_path, buf, sizeof(buf)) != 0 || strcmp(buf, "1 2") != 0) {
    fprintf(stderr, "FAIL: OD sweetspot expected MCLK floor '1 2', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  if (read_str(od_path, buf, sizeof(buf)) != 0 || strcmp(buf, "c") != 0) {
    fprintf(stderr, "FAIL: OD sweetspot expected final commit 'c', got '%s'\n", buf);
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  mf_amd_power_destroy(ctrl);
  if (read_str(dpm_path, buf, sizeof(buf)) != 0 || strcmp(buf, "auto") != 0) {
    fprintf(stderr, "FAIL: OD destroy did not restore dpm=auto (got '%s')\n", buf);
    return 1;
  }
  return 0;
}

static int run_cmd_status(const char* exe, char* const argv[]) {
  const pid_t pid = fork();
  if (pid < 0) {
    return -1;
  }
  if (pid == 0) {
    const int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      (void)dup2(devnull, STDOUT_FILENO);
      (void)dup2(devnull, STDERR_FILENO);
      if (devnull > STDERR_FILENO) {
        close(devnull);
      }
    }
    execv(exe, argv);
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return -1;
    }
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static int test_helper_security_and_install(const char* tmp_base, const char* helper_bin) {
  if (helper_bin == NULL || helper_bin[0] == '\0') {
    return 0;
  }
  char root[512];
  snprintf(root, sizeof(root), "%s/sysfs_helper_sec", tmp_base);
  if (create_fake_780m_sysfs(root, 1, 0) != 0) {
    return 1;
  }
  char p[1024];
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/pp_od_clk_voltage", root);
  if (write_str(p, "OD_SCLK:\n0: 800Mhz\n1: 2600Mhz\n") != 0) {
    return 1;
  }
  /* Add a non-AMD GPU (NVIDIA 0x10de) at renderD129 to confirm strict vendor rejection. */
  snprintf(p, sizeof(p), "%s/class/drm/renderD129/device", root);
  if (mkdir_p(p) != 0) {
    return 1;
  }
  snprintf(p, sizeof(p), "%s/class/drm/renderD129/device/vendor", root);
  if (write_str(p, "0x10de\n") != 0) return 1;
  snprintf(p, sizeof(p), "%s/class/drm/renderD129/device/power_dpm_force_performance_level", root);
  if (write_str(p, "auto\n") != 0) return 1;

  /* 1. Security rejections: non-AMD vendor, path traversal, shell injection, invalid DPM/OD/ACPI. */
  char* bad1[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"dpm-set",
                  (char*)"renderD129", (char*)"manual", NULL};
  if (run_cmd_status(helper_bin, bad1) == 0) {
    fprintf(stderr, "FAIL: helper accepted non-AMD vendor 0x10de!\n");
    return 1;
  }
  char* bad2[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"dpm-set",
                  (char*)"../renderD128", (char*)"manual", NULL};
  if (run_cmd_status(helper_bin, bad2) == 0) {
    fprintf(stderr, "FAIL: helper accepted path traversal target!\n");
    return 1;
  }
  char* bad3[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"sclk-mask",
                  (char*)"renderD128", (char*)"0; id", NULL};
  if (run_cmd_status(helper_bin, bad3) == 0) {
    fprintf(stderr, "FAIL: helper accepted injected sclk mask!\n");
    return 1;
  }
  char* bad4[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"od-sclk",
                  (char*)"renderD128", (char*)"99999", NULL};
  if (run_cmd_status(helper_bin, bad4) == 0) {
    fprintf(stderr, "FAIL: helper accepted out-of-range od-sclk!\n");
    return 1;
  }
  char* bad5[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"acpi-profile",
                  (char*)"turbo", NULL};
  if (run_cmd_status(helper_bin, bad5) == 0) {
    fprintf(stderr, "FAIL: helper accepted invalid acpi profile!\n");
    return 1;
  }

  /* 2. Valid allowlisted operations + PPT clamping. */
  char* ok1[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"probe",
                 (char*)"renderD128", NULL};
  char* ok2[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"dpm-set",
                 (char*)"renderD128", (char*)"manual", NULL};
  char* ok3[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"sclk-mask",
                 (char*)"renderD128", (char*)"0 1", NULL};
  char* ok4[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"mclk-mask",
                 (char*)"renderD128", (char*)"1 2", NULL};
  char* ok5[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"od-sclk",
                 (char*)"renderD128", (char*)"1900", NULL};
  char* ok6[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"ppt-uw",
                 (char*)"renderD128", (char*)"90000000", NULL};
  char* ok7[] = {(char*)helper_bin, (char*)"--sysfs-root", root, (char*)"acpi-profile",
                 (char*)"low-power", NULL};
  if (run_cmd_status(helper_bin, ok1) != 0 || run_cmd_status(helper_bin, ok2) != 0 ||
      run_cmd_status(helper_bin, ok3) != 0 || run_cmd_status(helper_bin, ok4) != 0 ||
      run_cmd_status(helper_bin, ok5) != 0 || run_cmd_status(helper_bin, ok6) != 0 ||
      run_cmd_status(helper_bin, ok7) != 0) {
    fprintf(stderr, "FAIL: helper rejected valid allowlisted 780M operations\n");
    return 1;
  }

  char buf[128];
  snprintf(p, sizeof(p), "%s/class/drm/renderD128/device/hwmon/hwmon0/power1_cap", root);
  if (read_str(p, buf, sizeof(buf)) != 0 || strcmp(buf, "65000000") != 0) {
    fprintf(stderr, "FAIL: helper did not clamp PPT to power1_cap_max=65000000 (got '%s')\n", buf);
    return 1;
  }

  /* 3. Hermetic install-udev + install-policy + uninstall verification. */
  char udev_d[512], tmpf_d[512], sudo_d[512], polk_d[512], libe_d[512];
  snprintf(udev_d, sizeof(udev_d), "%s/inst/udev", tmp_base);
  snprintf(tmpf_d, sizeof(tmpf_d), "%s/inst/tmpfiles", tmp_base);
  snprintf(sudo_d, sizeof(sudo_d), "%s/inst/sudoers", tmp_base);
  snprintf(polk_d, sizeof(polk_d), "%s/inst/polkit", tmp_base);
  snprintf(libe_d, sizeof(libe_d), "%s/inst/libexec", tmp_base);
  if (mkdir_p(udev_d) != 0 || mkdir_p(tmpf_d) != 0 || mkdir_p(sudo_d) != 0 ||
      mkdir_p(polk_d) != 0 || mkdir_p(libe_d) != 0) {
    return 1;
  }

  char* inst_u[] = {(char*)helper_bin, (char*)"--udev-dir", udev_d, (char*)"--tmpfiles-dir",
                    tmpf_d, (char*)"install-udev", (char*)"--with-acpi-tmpfiles", NULL};
  char* inst_p[] = {(char*)helper_bin, (char*)"--sudoers-dir", sudo_d, (char*)"--polkit-dir",
                    polk_d, (char*)"--libexec-dir", libe_d, (char*)"install-policy",
                    (char*)"--helper-src", (char*)helper_bin, NULL};
  if (run_cmd_status(helper_bin, inst_u) != 0 || run_cmd_status(helper_bin, inst_p) != 0) {
    fprintf(stderr, "FAIL: helper install-udev / install-policy failed\n");
    return 1;
  }

  struct stat st;
  snprintf(p, sizeof(p), "%s/99-metaflux-amdgpu-power.rules", udev_d);
  if (stat(p, &st) != 0) {
    fprintf(stderr, "FAIL: udev rule not installed at %s\n", p);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/metaflux-power.conf", tmpf_d);
  if (stat(p, &st) != 0) {
    fprintf(stderr, "FAIL: acpi tmpfiles not installed at %s\n", p);
    return 1;
  }
  snprintf(p, sizeof(p), "%s/metaflux-power", sudo_d);
  if (stat(p, &st) != 0 || (st.st_mode & 0777) != 0440) {
    fprintf(stderr, "FAIL: sudoers missing or wrong mode (0%o)\n", (unsigned)(st.st_mode & 0777));
    return 1;
  }
  snprintf(p, sizeof(p), "%s/org.metaflux.power.policy", polk_d);
  if (stat(p, &st) != 0) {
    fprintf(stderr, "FAIL: polkit policy missing at %s\n", p);
    return 1;
  }

  char* uninst[] = {(char*)helper_bin, (char*)"--udev-dir", udev_d, (char*)"--tmpfiles-dir",
                    tmpf_d, (char*)"--sudoers-dir", sudo_d, (char*)"--polkit-dir", polk_d,
                    (char*)"uninstall", NULL};
  if (run_cmd_status(helper_bin, uninst) != 0) {
    fprintf(stderr, "FAIL: helper uninstall failed\n");
    return 1;
  }
  snprintf(p, sizeof(p), "%s/99-metaflux-amdgpu-power.rules", udev_d);
  if (stat(p, &st) == 0) {
    fprintf(stderr, "FAIL: uninstall did not remove udev rule\n");
    return 1;
  }
  return 0;
}

static int test_runtime_eacces_helper_fallback_and_raii_restore(const char* tmp_base,
                                                                const char* helper_bin) {
  if (helper_bin == NULL || helper_bin[0] == '\0') {
    return 0;
  }
  char root[512];
  snprintf(root, sizeof(root), "%s/sysfs_eacces_fallback", tmp_base);
  if (create_fake_780m_sysfs(root, 0, 0) != 0) {
    return 1;
  }
  char od_path[1024], dpm_path[1024], mclk_path[1024], acpi_path[1024];
  snprintf(od_path, sizeof(od_path), "%s/class/drm/renderD128/device/pp_od_clk_voltage", root);
  snprintf(dpm_path, sizeof(dpm_path),
           "%s/class/drm/renderD128/device/power_dpm_force_performance_level", root);
  snprintf(mclk_path, sizeof(mclk_path), "%s/class/drm/renderD128/device/pp_dpm_mclk", root);
  snprintf(acpi_path, sizeof(acpi_path), "%s/firmware/acpi/platform_profile", root);

  if (write_str(od_path,
                "OD_SCLK:\n0: 800Mhz\n1: 2600Mhz\nOD_RANGE:\nSCLK: 800Mhz 2600Mhz\n") != 0 ||
      write_str(acpi_path, "performance\n") != 0) {
    return 1;
  }

  /* Make every sysfs actuator node read-only (0444) so direct writes strictly return EACCES! */
  (void)chmod(dpm_path, 0444);
  (void)chmod(od_path, 0444);
  (void)chmod(mclk_path, 0444);
  (void)chmod(acpi_path, 0444);

  /* Create a hermetic mock-elevation wrapper simulating root-owned metaflux-power-helper:
   * temporarily grants u+w on the fake sysfs files, invokes the REAL compiled helper binary,
   * then sets 0444 back so unprivileged direct writes continue to get EACCES. */
  char wrapper[512];
  snprintf(wrapper, sizeof(wrapper), "%s/mock_priv_helper.sh", tmp_base);
  char script[4096];
  snprintf(script, sizeof(script),
           "#!/bin/sh\n"
           "chmod 0644 \"%s\" \"%s\" \"%s\" \"%s\"\n"
           "\"%s\" \"$@\"\n"
           "rc=$?\n"
           "chmod 0444 \"%s\" \"%s\" \"%s\" \"%s\"\n"
           "exit $rc\n",
           dpm_path, od_path, mclk_path, acpi_path, helper_bin, dpm_path, od_path, mclk_path,
           acpi_path);
  if (write_str(wrapper, script) != 0 || chmod(wrapper, 0755) != 0) {
    return 1;
  }

  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = 0x1002U;
  sel.device_id = 0x1900U;
  sel.gfx_ip = 1103U;
  sel.is_integrated_apu = 1U;
  sel.cu_count = 12U;
  sel.drm_render_minor = 128;
  sel.drm_card_index = -1;
  sel.sysfs_root = root;
  sel.helper_path = wrapper;
  sel.helper_direct_exec = 1U;

  mf_amd_power_controller_t* ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) {
    return 1;
  }

  mf_power_caps_v1 caps;
  memset(&caps, 0, sizeof(caps));
  caps.struct_size = (uint32_t)sizeof(caps);
  if (mf_amd_power_query_caps(ctrl, &caps) != MF_BACKEND_SUCCESS ||
      (caps.capability_flags & MF_POWER_CAP_PRIVILEGED_HELPER) == 0ULL) {
    fprintf(stderr, "FAIL: helper capability flag not detected\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  mf_power_policy_v1 pol;
  mf_power_policy_init_default(&pol);
  pol.mode = MF_POWER_MODE_EFFICIENCY;
  pol.efficiency_tier = MF_POWER_EFF_TIER_SWEETSPOT;
  pol.flags |= MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE | MF_POWER_FLAG_ALLOW_HELPER;

  mf_power_telemetry_v1 tel;
  memset(&tel, 0, sizeof(tel));
  tel.struct_size = (uint32_t)sizeof(tel);
  if (mf_amd_power_apply_policy(ctrl, &pol, &tel) != MF_BACKEND_SUCCESS) {
    fprintf(stderr, "FAIL: EACCES -> helper fallback apply_policy failed\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  const uint64_t expected_bits = MF_POWER_APPLIED_VIA_HELPER | MF_POWER_APPLIED_DPM_LEVEL |
                                 MF_POWER_APPLIED_OD_SCLK | MF_POWER_APPLIED_MCLK_MASK |
                                 MF_POWER_APPLIED_PLATFORM_PROFILE;
  if ((tel.applied_mask & expected_bits) != expected_bits) {
    fprintf(stderr, "FAIL: expected helper applied bits 0x%llx, got 0x%llx (degraded=0x%llx)\n",
            (unsigned long long)expected_bits, (unsigned long long)tel.applied_mask,
            (unsigned long long)tel.degraded_mask);
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  char summary[512];
  mf_amd_power_format_summary(&caps, &tel, summary, sizeof(summary));
  if (strstr(summary, "sysfs=applied[helper]") == NULL) {
    fprintf(stderr, "FAIL: expected 'sysfs=applied[helper]' in summary, got: %s\n", summary);
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  char buf[128];
  if (read_str(dpm_path, buf, sizeof(buf)) != 0 || strcmp(buf, "manual") != 0 ||
      read_str(od_path, buf, sizeof(buf)) != 0 || strcmp(buf, "c") != 0 ||
      read_str(mclk_path, buf, sizeof(buf)) != 0 || strcmp(buf, "1 2") != 0 ||
      read_str(acpi_path, buf, sizeof(buf)) != 0 || strcmp(buf, "balanced") != 0) {
    fprintf(stderr, "FAIL: helper fallback did not mutate expected 780M sysfs nodes\n");
    mf_amd_power_destroy(ctrl);
    return 1;
  }

  /* Destroy must AUTOMATICALLY restore DPM + OD + ACPI via the helper despite 0444 mode! */
  mf_amd_power_destroy(ctrl);
  if (read_str(dpm_path, buf, sizeof(buf)) != 0 || strcmp(buf, "auto") != 0) {
    fprintf(stderr, "FAIL: RAII helper restore did not restore dpm=auto (got '%s')\n", buf);
    return 1;
  }
  if (read_str(acpi_path, buf, sizeof(buf)) != 0 || strcmp(buf, "performance") != 0) {
    fprintf(stderr, "FAIL: RAII helper restore did not restore acpi=performance (got '%s')\n", buf);
    return 1;
  }

  /* Restore writable mode so temp dir cleanup never complains. */
  (void)chmod(dpm_path, 0644);
  (void)chmod(od_path, 0644);
  (void)chmod(mclk_path, 0644);
  (void)chmod(acpi_path, 0644);
  return 0;
}

int main(int argc, char** argv) {
  const char* helper_bin = (argc > 1) ? argv[1] : NULL;
  const char* tmpdir = getenv("TMPDIR");
  if (tmpdir == NULL || tmpdir[0] == '\0') {
    tmpdir = ".";
  }
  char base[512];
  snprintf(base, sizeof(base), "%s/mf_amd_power_test_%ld", tmpdir, (long)getpid());
  if (mkdir_p(base) != 0) {
    fprintf(stderr, "FAIL: mkdir_p(%s)\n", base);
    return 1;
  }

  if (test_model_isolation() != 0) return 1;
  if (test_780m_option_a_and_eco_1100(base) != 0) return 2;
  if (test_ppt_clamp_and_readonly_degrade(base) != 0) return 3;
  if (test_json_env_param_precedence(base) != 0) return 4;
  if (test_780m_od_sclk_manual_order(base) != 0) return 5;
  if (test_helper_security_and_install(base, helper_bin) != 0) return 6;
  if (test_runtime_eacces_helper_fallback_and_raii_restore(base, helper_bin) != 0) return 7;

  printf("metaflux.platform.amd-power.unit: ALL PASSED\n");
  return 0;
}

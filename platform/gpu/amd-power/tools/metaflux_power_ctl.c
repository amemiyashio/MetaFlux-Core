#define _POSIX_C_SOURCE 200809L

/*
 * metaflux-power-ctl: AMD GPU power status, mode testing, and convenience
 * delegation to the thin Linux permission layer (os/linux/privilege).
 */

#include "metaflux/platform/amd_power.h"
#include "metaflux/os/linux/privilege.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmd_status(void) {
  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = MF_AMD_PCI_VENDOR_ID;
  sel.drm_render_minor = -1;
  sel.drm_card_index = -1;

  mf_amd_power_controller_t* ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) {
    fprintf(stderr, "metaflux-power-ctl: failed to initialize power controller\n");
    return 1;
  }

  mf_power_caps_v1 caps;
  memset(&caps, 0, sizeof(caps));
  caps.struct_size = (uint32_t)sizeof(caps);
  (void)mf_amd_power_query_caps(ctrl, &caps);

  mf_power_telemetry_v1 tel;
  memset(&tel, 0, sizeof(tel));
  tel.struct_size = (uint32_t)sizeof(tel);
  (void)mf_amd_power_read_telemetry(ctrl, &tel);

  mf_os_linux_priv_status_t pst;
  mf_os_linux_priv_probe_status(NULL, &pst);

  char target_tok[32];
  if (caps.drm_render_minor >= 128) {
    snprintf(target_tok, sizeof(target_tok), "renderD%d", caps.drm_render_minor);
  } else if (caps.drm_card_index >= 0) {
    snprintf(target_tok, sizeof(target_tok), "card%d", caps.drm_card_index);
  } else {
    snprintf(target_tok, sizeof(target_tok), "renderD128");
  }

  printf("MetaFlux AMD Power Status\n");
  printf("  device       : 0x%04x:0x%04x (rev 0x%02x, gfx%u, target=%s)\n", caps.vendor_id,
         caps.device_id, caps.revision_id, caps.gfx_ip, target_tok);
  printf("  profile      : %s [%s]\n", caps.matched_profile_id,
         caps.is_exact_model_match ? "exact-match" : "generic");
  printf("  direct-sysfs : dpm=%s sclk=%s mclk=%s od=%s ppt=%s acpi=%s\n",
         (caps.capability_flags & MF_POWER_CAP_DPM_LEVEL_WRITE) ? "rw" : "ro",
         (caps.capability_flags & MF_POWER_CAP_SCLK_WRITE) ? "rw" : "ro",
         (caps.capability_flags & MF_POWER_CAP_MCLK_WRITE) ? "rw" : "ro",
         (caps.capability_flags & MF_POWER_CAP_OD_SCLK_WRITE) ? "rw" : "ro",
         (caps.capability_flags & MF_POWER_CAP_PPT_CAP_WRITE) ? "rw" : "ro",
         (caps.capability_flags & MF_POWER_CAP_PLATFORM_PROFILE_WRITE) ? "rw" : "ro");
  printf("  linux-priv   : helper=%s (sudo-noninteractive=%s)\n",
         pst.helper_found ? pst.helper_path : "not-found",
         pst.helper_sudo_ready ? "ready" : "not-configured");
  printf("  live-sensors : power=%.2fW sclk=%uMHz mclk=%uMHz busy=%u%% temp=%.1fC acpi=%u\n",
         (double)tel.current_power_mw / 1000.0, tel.current_sclk_mhz, tel.current_mclk_mhz,
         tel.gpu_busy_percent, (double)tel.temp_millic / 1000.0, tel.active_acpi_profile);

  if ((caps.capability_flags & MF_POWER_CAP_DPM_LEVEL_WRITE) == 0ULL && !pst.helper_sudo_ready) {
    printf("  hint         : run 'metaflux-priv grant --with-acpi' (or "
           "'metaflux-power-ctl install --with-acpi') once to enable hardware frequency/STAPM control.\n");
  }

  mf_amd_power_destroy(ctrl);
  return 0;
}

static int cmd_install(int argc, char** argv) {
  uint32_t scope = MF_OS_PRIV_SCOPE_DEFAULT;
  const char* method = "auto";
  for (int i = 0; i < argc; ++i) {
    if (strcmp(argv[i], "--with-acpi") == 0) {
      scope |= MF_OS_PRIV_SCOPE_ACPI_TMPFILES;
    } else if (strcmp(argv[i], "--no-helper-policy") == 0) {
      scope &= ~MF_OS_PRIV_SCOPE_HELPER_POLICY;
    } else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
      method = argv[++i];
    } else {
      fprintf(stderr, "metaflux-power-ctl install: unknown option '%s'\n", argv[i]);
      return 64;
    }
  }
  return mf_os_linux_priv_grant_rules(NULL, scope, method);
}

static int cmd_uninstall(int argc, char** argv) {
  const char* method = "auto";
  for (int i = 0; i < argc; ++i) {
    if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
      method = argv[++i];
    } else {
      fprintf(stderr, "metaflux-power-ctl uninstall: unknown option '%s'\n", argv[i]);
      return 64;
    }
  }
  return mf_os_linux_priv_revoke_rules(NULL, method);
}

static int cmd_apply(int argc, char** argv) {
  if (argc < 1) {
    fprintf(stderr,
            "usage: metaflux-power-ctl apply <auto|efficiency|performance|custom> "
            "[--tier sweetspot|eco_1100] [--allow-acpi] [--elevation auto|off|helper|pkexec|bootstrap] "
            "[--dry-run] [--preserve]\n");
    return 64;
  }
  char params[512];
  size_t pos = 0U;
  int n = snprintf(params, sizeof(params), "mode=%s", argv[0]);
  if (n > 0 && (size_t)n < sizeof(params)) {
    pos = (size_t)n;
  }
  for (int i = 1; i < argc; ++i) {
    const char* kv_fmt = NULL;
    const char* kv_val = NULL;
    if (strcmp(argv[i], "--tier") == 0 && i + 1 < argc) {
      kv_fmt = ",efficiency_tier=%s";
      kv_val = argv[++i];
    } else if (strcmp(argv[i], "--allow-acpi") == 0) {
      kv_fmt = ",allow_platform_profile=%s";
      kv_val = "1";
    } else if (strcmp(argv[i], "--elevation") == 0 && i + 1 < argc) {
      kv_fmt = ",elevation=%s";
      kv_val = argv[++i];
    } else if (strcmp(argv[i], "--dry-run") == 0) {
      kv_fmt = ",dry_run=%s";
      kv_val = "1";
    } else if (strcmp(argv[i], "--preserve") == 0) {
      kv_fmt = ",preserve_on_exit=%s";
      kv_val = "1";
    } else {
      fprintf(stderr, "metaflux-power-ctl apply: unknown option '%s'\n", argv[i]);
      return 64;
    }
    if (pos < sizeof(params)) {
      n = snprintf(params + pos, sizeof(params) - pos, kv_fmt, kv_val);
      if (n > 0 && pos + (size_t)n < sizeof(params)) {
        pos += (size_t)n;
      }
    }
  }

  mf_amd_power_device_selector_t sel;
  memset(&sel, 0, sizeof(sel));
  sel.vendor_id = MF_AMD_PCI_VENDOR_ID;
  sel.drm_render_minor = -1;
  sel.drm_card_index = -1;

  mf_amd_power_controller_t* ctrl = mf_amd_power_create(&sel);
  if (ctrl == NULL) {
    return 1;
  }
  mf_power_caps_v1 caps;
  memset(&caps, 0, sizeof(caps));
  caps.struct_size = (uint32_t)sizeof(caps);
  (void)mf_amd_power_query_caps(ctrl, &caps);

  mf_power_policy_v1 pol;
  if (mf_amd_power_resolve_from_environment(&caps, 0U, NULL, params, &pol) != MF_BACKEND_SUCCESS) {
    mf_amd_power_destroy(ctrl);
    return 1;
  }
  mf_power_telemetry_v1 tel;
  memset(&tel, 0, sizeof(tel));
  tel.struct_size = (uint32_t)sizeof(tel);
  const mf_backend_status_v1 st = mf_amd_power_apply_policy(ctrl, &pol, &tel);

  char summary[512];
  mf_amd_power_format_summary(&caps, &tel, summary, sizeof(summary));
  printf("MetaFlux power: %s\n", summary);
  mf_amd_power_destroy(ctrl);
  return st == MF_BACKEND_SUCCESS ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
    printf("usage: metaflux-power-ctl <status|install|uninstall|apply> [options]\n");
    return argc < 2 ? 64 : 0;
  }
  if (strcmp(argv[1], "status") == 0) {
    return cmd_status();
  }
  if (strcmp(argv[1], "install") == 0) {
    return cmd_install(argc - 2, argv + 2);
  }
  if (strcmp(argv[1], "uninstall") == 0) {
    return cmd_uninstall(argc - 2, argv + 2);
  }
  if (strcmp(argv[1], "apply") == 0) {
    return cmd_apply(argc - 2, argv + 2);
  }
  fprintf(stderr, "metaflux-power-ctl: unknown command '%s'\n", argv[1]);
  return 64;
}

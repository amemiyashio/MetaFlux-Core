#define _POSIX_C_SOURCE 200809L

/*
 * metaflux-power-ctl: user-facing setup, diagnostics, and manual control CLI
 * for MetaFlux AMD GPU power modes (Option A + B).
 *
 * Subcommands:
 *   status                 Inspect detected AMD GPU, profile match, sysfs & helper readiness
 *   install [options]      One-shot interactive elevation (direct/pkexec/sudo) to install
 *                          udev rules (+ optional ACPI tmpfiles + helper sudoers/polkit policy)
 *   uninstall [options]    Remove MetaFlux-managed udev/tmpfiles/sudoers/polkit entries
 *   apply <mode> [options] Apply efficiency/performance/auto/custom policy and print telemetry
 */

#include "metaflux/platform/amd_power.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static int exec_wait(const char* exe, char* const argv[]) {
  const pid_t pid = fork();
  if (pid < 0) {
    return -errno;
  }
  if (pid == 0) {
    execv(exe, argv);
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return -errno;
    }
  }
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  return 1;
}

static bool has_gui_session(void) {
  const char* disp = getenv("DISPLAY");
  const char* way = getenv("WAYLAND_DISPLAY");
  return (disp != NULL && disp[0] != '\0') || (way != NULL && way[0] != '\0');
}

static int run_elevated_helper(const char* method, const char* helper_path,
                               const char* const* helper_args, size_t arg_count) {
  char* argv_buf[24];
  if (arg_count + 4U >= sizeof(argv_buf) / sizeof(argv_buf[0])) {
    return 64;
  }

  const char* chosen = method;
  if (chosen == NULL || strcmp(chosen, "auto") == 0) {
    if (geteuid() == 0) {
      chosen = "direct";
    } else if (has_gui_session() && access("/usr/bin/pkexec", X_OK) == 0) {
      chosen = "pkexec";
    } else if (access("/usr/bin/sudo", X_OK) == 0) {
      chosen = "sudo";
    } else if (access("/usr/bin/pkexec", X_OK) == 0) {
      chosen = "pkexec";
    } else {
      fprintf(stderr, "metaflux-power-ctl: neither root, pkexec, nor sudo is available\n");
      return 1;
    }
  }

  size_t k = 0U;
  const char* exe = helper_path;
  if (strcmp(chosen, "direct") == 0) {
    argv_buf[k++] = (char*)helper_path;
  } else if (strcmp(chosen, "pkexec") == 0) {
    exe = "/usr/bin/pkexec";
    argv_buf[k++] = (char*)"pkexec";
    argv_buf[k++] = (char*)helper_path;
  } else if (strcmp(chosen, "sudo") == 0) {
    exe = "/usr/bin/sudo";
    argv_buf[k++] = (char*)"sudo";
    argv_buf[k++] = (char*)helper_path;
  } else {
    fprintf(stderr, "metaflux-power-ctl: invalid --method '%s'\n", chosen);
    return 64;
  }

  for (size_t i = 0U; i < arg_count; ++i) {
    argv_buf[k++] = (char*)helper_args[i];
  }
  argv_buf[k] = NULL;
  return exec_wait(exe, argv_buf);
}

static bool probe_sudo_n_ready(const char* helper_path, const char* target) {
  if (helper_path == NULL || helper_path[0] == '\0' || access("/usr/bin/sudo", X_OK) != 0) {
    return false;
  }
  char* argv_cmd[] = {(char*)"sudo", (char*)"--non-interactive", (char*)helper_path, (char*)"probe",
                      (char*)target, NULL};
  const pid_t pid = fork();
  if (pid < 0) {
    return false;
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
    execv("/usr/bin/sudo", argv_cmd);
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return false;
    }
  }
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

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

  char helper_path[PATH_MAX];
  const bool have_helper = mf_amd_power_find_helper(NULL, helper_path, sizeof(helper_path));
  char target_tok[32];
  if (caps.drm_render_minor >= 128) {
    snprintf(target_tok, sizeof(target_tok), "renderD%d", caps.drm_render_minor);
  } else if (caps.drm_card_index >= 0) {
    snprintf(target_tok, sizeof(target_tok), "card%d", caps.drm_card_index);
  } else {
    snprintf(target_tok, sizeof(target_tok), "renderD128");
  }
  const bool sudo_ready = have_helper && probe_sudo_n_ready(helper_path, target_tok);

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
  printf("  helper       : %s (sudo-noninteractive=%s)\n",
         have_helper ? helper_path : "not-found", sudo_ready ? "ready" : "not-configured");
  printf("  live-sensors : power=%.2fW sclk=%uMHz mclk=%uMHz busy=%u%% temp=%.1fC acpi=%u\n",
         (double)tel.current_power_mw / 1000.0, tel.current_sclk_mhz, tel.current_mclk_mhz,
         tel.gpu_busy_percent, (double)tel.temp_millic / 1000.0, tel.active_acpi_profile);

  if ((caps.capability_flags & MF_POWER_CAP_DPM_LEVEL_WRITE) == 0ULL && !sudo_ready) {
    printf("  hint         : run 'metaflux-power-ctl install --with-acpi' once to enable "
           "hardware frequency/STAPM control.\n");
  }

  mf_amd_power_destroy(ctrl);
  return 0;
}

static int cmd_install(int argc, char** argv) {
  bool with_acpi = false;
  bool with_policy = true;
  const char* method = "auto";
  for (int i = 0; i < argc; ++i) {
    if (strcmp(argv[i], "--with-acpi") == 0) {
      with_acpi = true;
    } else if (strcmp(argv[i], "--no-helper-policy") == 0) {
      with_policy = false;
    } else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
      method = argv[++i];
    } else {
      fprintf(stderr, "metaflux-power-ctl install: unknown option '%s'\n", argv[i]);
      return 64;
    }
  }

  char helper_path[PATH_MAX];
  if (!mf_amd_power_find_helper(NULL, helper_path, sizeof(helper_path))) {
    fprintf(stderr, "metaflux-power-ctl: could not locate metaflux-power-helper binary\n");
    return 1;
  }

  const char* udev_args[2];
  size_t udev_argc = 0U;
  udev_args[udev_argc++] = "install-udev";
  if (with_acpi) {
    udev_args[udev_argc++] = "--with-acpi-tmpfiles";
  }
  const int rc1 = run_elevated_helper(method, helper_path, udev_args, udev_argc);
  if (rc1 != 0) {
    fprintf(stderr, "metaflux-power-ctl: install-udev failed (exit %d)\n", rc1);
    return rc1;
  }

  if (with_policy) {
    const char* pol_args[3] = {"install-policy", "--helper-src", helper_path};
    const int rc2 = run_elevated_helper(method, helper_path, pol_args, 3U);
    if (rc2 != 0) {
      fprintf(stderr, "metaflux-power-ctl: install-policy failed (exit %d)\n", rc2);
      return rc2;
    }
  }
  return 0;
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
  char helper_path[PATH_MAX];
  if (!mf_amd_power_find_helper(NULL, helper_path, sizeof(helper_path))) {
    fprintf(stderr, "metaflux-power-ctl: could not locate metaflux-power-helper binary\n");
    return 1;
  }
  const char* args[1] = {"uninstall"};
  return run_elevated_helper(method, helper_path, args, 1U);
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

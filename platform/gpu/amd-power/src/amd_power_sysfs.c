#define _POSIX_C_SOURCE 200809L

#include "metaflux/platform/amd_power.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

struct mf_amd_power_controller_t {
  pthread_mutex_t mutex;
  mf_amd_power_device_selector_t selector;
  char sysfs_root[PATH_MAX];
  char device_dir[PATH_MAX];
  char hwmon_dir[PATH_MAX];
  char acpi_profile_path[PATH_MAX];
  char acpi_choices_path[PATH_MAX];
  char target_token[32];
  char helper_path[PATH_MAX];
  int has_sysfs_device;
  int has_hwmon;
  int is_synthetic_sysfs;
  int has_helper;
  int helper_direct_exec;
  int helper_noninteractive_failed;
  int udev_bootstrap_attempted;
  int udev_bootstrapped;

  mf_power_caps_v1 caps;
  mf_power_policy_v1 active_policy;
  uint64_t last_applied_mask;
  uint64_t last_degraded_mask;

  /* Snapshotted original hardware state for exact RAII restore. */
  int captured_dpm;
  char orig_dpm_level[32];
  int did_mutate_dpm;

  int captured_sclk;
  char orig_sclk_mask[64];
  char last_written_sclk_mask[64];
  int did_mutate_sclk;

  int captured_mclk;
  char orig_mclk_mask[64];
  char last_written_mclk_mask[64];
  int did_mutate_mclk;

  int captured_profile_mode;
  char orig_profile_idx[16];
  int did_mutate_profile_mode;

  int captured_od;
  int did_mutate_od;

  int captured_ppt;
  uint32_t orig_ppt_uw;
  int did_mutate_ppt;

  int captured_acpi;
  char orig_acpi_profile[32];
  int did_mutate_acpi;
};

static uint64_t monotonic_now_ns(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0ULL;
  }
  return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static void sleep_ms(uint32_t ms) {
  if (ms == 0U) {
    return;
  }
  struct timespec req;
  req.tv_sec = (time_t)(ms / 1000U);
  req.tv_nsec = (long)((ms % 1000U) * 1000000UL);
  (void)nanosleep(&req, NULL);
}

static int path_exists(const char* path) {
  struct stat st;
  return (path != NULL && path[0] != '\0' && stat(path, &st) == 0) ? 1 : 0;
}

static int path_is_writable(const char* path) {
  return (path != NULL && path[0] != '\0' && access(path, W_OK) == 0) ? 1 : 0;
}

static int read_text_file(const char* path, char* out, size_t cap) {
  if (path == NULL || out == NULL || cap == 0U) {
    return -1;
  }
  out[0] = '\0';
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return -errno;
  }
  size_t total = 0U;
  while (total + 1U < cap) {
    const ssize_t n = read(fd, out + total, cap - 1U - total);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = -errno;
      close(fd);
      return err;
    }
    if (n == 0) {
      break;
    }
    total += (size_t)n;
  }
  close(fd);
  out[total] = '\0';
  return 0;
}

static int write_text_file(const char* path, const char* text) {
  if (path == NULL || text == NULL) {
    return -EINVAL;
  }
  const int fd = open(path, O_WRONLY | O_TRUNC | O_CLOEXEC);
  if (fd < 0) {
    return -errno;
  }
  const size_t len = strlen(text);
  size_t off = 0U;
  while (off < len) {
    const ssize_t n = write(fd, text + off, len - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = -errno;
      close(fd);
      return err;
    }
    off += (size_t)n;
  }
  if (close(fd) != 0) {
    return -errno;
  }
  return 0;
}

static bool has_gui_session(void) {
  const char* disp = getenv("DISPLAY");
  const char* way = getenv("WAYLAND_DISPLAY");
  return (disp != NULL && disp[0] != '\0') || (way != NULL && way[0] != '\0');
}

bool mf_amd_power_find_helper(const char* override_path, char* out_path, size_t cap) {
  if (out_path == NULL || cap == 0U) {
    return false;
  }
  out_path[0] = '\0';

  const char* env_helper = getenv("METAFLUX_POWER_HELPER");
  const char* fixed_candidates[] = {
      override_path,
      env_helper,
      "/usr/libexec/metaflux/metaflux-power-helper",
      "/usr/local/libexec/metaflux-power-helper",
  };
  for (size_t i = 0U; i < sizeof(fixed_candidates) / sizeof(fixed_candidates[0]); ++i) {
    const char* c = fixed_candidates[i];
    if (c != NULL && c[0] != '\0' && access(c, X_OK) == 0) {
      snprintf(out_path, cap, "%s", c);
      return true;
    }
  }

  /* Check sibling next to current executable (e.g. build tree or relocatable bundle). */
  char exe_buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1U);
  if (n > 0) {
    exe_buf[(size_t)n] = '\0';
    char* slash = strrchr(exe_buf, '/');
    if (slash != NULL) {
      *slash = '\0';
      char sib[PATH_MAX];
      const int w1 = snprintf(sib, sizeof(sib), "%s/metaflux-power-helper", exe_buf);
      if (w1 > 0 && (size_t)w1 < sizeof(sib) && access(sib, X_OK) == 0) {
        snprintf(out_path, cap, "%s", sib);
        return true;
      }
      const int w2 =
          snprintf(sib, sizeof(sib), "%s/../libexec/metaflux/metaflux-power-helper", exe_buf);
      if (w2 > 0 && (size_t)w2 < sizeof(sib) && access(sib, X_OK) == 0) {
        snprintf(out_path, cap, "%s", sib);
        return true;
      }
    }
  }
  return false;
}

static int exec_quiet_wait(const char* exe, char* const argv[], bool silence_stdio) {
  if (exe == NULL || access(exe, X_OK) != 0) {
    return -ENOENT;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    return -errno;
  }
  if (pid == 0) {
    if (silence_stdio) {
      const int devnull = open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        (void)dup2(devnull, STDOUT_FILENO);
        (void)dup2(devnull, STDERR_FILENO);
        if (devnull > STDERR_FILENO) {
          close(devnull);
        }
      }
    }
    execv(exe, argv);
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return -errno;
    }
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    return 0;
  }
  return -EACCES;
}

static int try_bootstrap_udev_locked(struct mf_amd_power_controller_t* ctrl, uint32_t flags,
                                     uint64_t* applied_mask) {
  if (ctrl->udev_bootstrap_attempted || !ctrl->has_helper || ctrl->is_synthetic_sysfs) {
    return -EACCES;
  }
  ctrl->udev_bootstrap_attempted = 1;
  const bool interactive_gui = has_gui_session() && access("/usr/bin/pkexec", X_OK) == 0;
  const bool interactive_tty = (isatty(STDIN_FILENO) == 1) && access("/usr/bin/sudo", X_OK) == 0;
  if (!interactive_gui && !interactive_tty) {
    return -EACCES;
  }
  const bool with_acpi = (flags & MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE) != 0U;
  char* argv_buf[8];
  size_t k = 0U;
  const char* exe = NULL;
  if (interactive_gui) {
    exe = "/usr/bin/pkexec";
    argv_buf[k++] = (char*)"pkexec";
  } else {
    exe = "/usr/bin/sudo";
    argv_buf[k++] = (char*)"sudo";
  }
  argv_buf[k++] = ctrl->helper_path;
  argv_buf[k++] = (char*)"install-udev";
  if (with_acpi) {
    argv_buf[k++] = (char*)"--with-acpi-tmpfiles";
  }
  argv_buf[k] = NULL;
  const int rc = exec_quiet_wait(exe, argv_buf, false);
  if (rc == 0) {
    ctrl->udev_bootstrapped = 1;
    if (applied_mask != NULL) {
      *applied_mask |= MF_POWER_APPLIED_UDEV_BOOTSTRAPPED;
    }
  }
  return rc;
}

/* Invoke narrow-allowlist metaflux-power-helper for a single hardware knob action.
 * Never invokes a shell; uses sudo --non-interactive by default (and optional pkexec if enabled). */
static int invoke_helper_action_locked(struct mf_amd_power_controller_t* ctrl,
                                       const char* action, const char* target_or_null,
                                       const char* value, uint32_t flags,
                                       uint64_t* applied_mask, uint64_t* degraded_mask) {
  if (!ctrl->has_helper || action == NULL || value == NULL) {
    if (degraded_mask != NULL) {
      *degraded_mask |= MF_POWER_DEGRADED_HELPER_UNAVAILABLE;
    }
    return -EACCES;
  }

  /* Mode 1: direct exec (setuid / root / hermetic unit-test mock helper). */
  if (ctrl->helper_direct_exec || geteuid() == 0) {
    char* argv_buf[8];
    size_t k = 0U;
    argv_buf[k++] = ctrl->helper_path;
    if (ctrl->is_synthetic_sysfs) {
      argv_buf[k++] = (char*)"--sysfs-root";
      argv_buf[k++] = ctrl->sysfs_root;
    }
    argv_buf[k++] = (char*)action;
    if (target_or_null != NULL && target_or_null[0] != '\0') {
      argv_buf[k++] = (char*)target_or_null;
    }
    argv_buf[k++] = (char*)value;
    argv_buf[k] = NULL;
    const int rc = exec_quiet_wait(ctrl->helper_path, argv_buf, true);
    if (rc == 0 && applied_mask != NULL) {
      *applied_mask |= MF_POWER_APPLIED_VIA_HELPER;
    }
    return rc;
  }

  /* Mode 2: non-interactive sudo allowlist (never prompts or blocks headless servers;
   * never invoked for synthetic test sysfs because root helper only targets real /sys). */
  if (!ctrl->is_synthetic_sysfs && !ctrl->helper_noninteractive_failed &&
      access("/usr/bin/sudo", X_OK) == 0) {
    char* argv_buf[10];
    size_t k = 0U;
    argv_buf[k++] = (char*)"sudo";
    argv_buf[k++] = (char*)"--non-interactive";
    argv_buf[k++] = ctrl->helper_path;
    argv_buf[k++] = (char*)action;
    if (target_or_null != NULL && target_or_null[0] != '\0') {
      argv_buf[k++] = (char*)target_or_null;
    }
    argv_buf[k++] = (char*)value;
    argv_buf[k] = NULL;
    const int rc = exec_quiet_wait("/usr/bin/sudo", argv_buf, true);
    if (rc == 0) {
      if (applied_mask != NULL) {
        *applied_mask |= MF_POWER_APPLIED_VIA_HELPER;
      }
      return 0;
    }
    ctrl->helper_noninteractive_failed = 1;
  }

  /* Mode 3: opt-in interactive pkexec (only when explicitly requested via flag/env). */
  if ((flags & MF_POWER_FLAG_ALLOW_PKEXEC) != 0U && has_gui_session() &&
      access("/usr/bin/pkexec", X_OK) == 0) {
    char* argv_buf[8];
    size_t k = 0U;
    argv_buf[k++] = (char*)"pkexec";
    argv_buf[k++] = ctrl->helper_path;
    argv_buf[k++] = (char*)action;
    if (target_or_null != NULL && target_or_null[0] != '\0') {
      argv_buf[k++] = (char*)target_or_null;
    }
    argv_buf[k++] = (char*)value;
    argv_buf[k] = NULL;
    const int rc = exec_quiet_wait("/usr/bin/pkexec", argv_buf, false);
    if (rc == 0) {
      if (applied_mask != NULL) {
        *applied_mask |= MF_POWER_APPLIED_VIA_HELPER;
      }
      return 0;
    }
  }

  if (degraded_mask != NULL) {
    *degraded_mask |= MF_POWER_DEGRADED_HELPER_UNAVAILABLE;
  }
  return -EACCES;
}

/* Unified hardware sysfs writer:
 *   1) Direct POSIX write (fast zero-overhead path when udev rules or root apply)
 *   2) On EACCES/EPERM, optional one-shot udev bootstrap (if explicitly opted in) + retry
 *   3) Automatic non-interactive metaflux-power-helper fallback (if MF_POWER_FLAG_ALLOW_HELPER) */
static int write_knob_locked(struct mf_amd_power_controller_t* ctrl, const char* sysfs_path,
                             const char* value, const char* helper_action, bool include_target,
                             uint32_t flags, uint64_t* applied_mask, uint64_t* degraded_mask) {
  int rc = write_text_file(sysfs_path, value);
  if (rc == 0) {
    return 0;
  }
  if (rc != -EACCES && rc != -EPERM) {
    return rc;
  }
  if ((flags & MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV) != 0U) {
    if (try_bootstrap_udev_locked(ctrl, flags, applied_mask) == 0) {
      rc = write_text_file(sysfs_path, value);
      if (rc == 0) {
        return 0;
      }
    }
  }
  if ((flags & MF_POWER_FLAG_ALLOW_HELPER) != 0U && helper_action != NULL) {
    const char* target = include_target ? ctrl->target_token : NULL;
    if (include_target && (target == NULL || target[0] == '\0')) {
      return rc;
    }
    return invoke_helper_action_locked(ctrl, helper_action, target, value, flags, applied_mask,
                                       degraded_mask);
  }
  return rc;
}

static int write_od_sclk_locked(struct mf_amd_power_controller_t* ctrl, const char* od_path,
                                const char* mhz_or_reset, uint32_t flags,
                                uint64_t* applied_mask, uint64_t* degraded_mask) {
  char cmd[64];
  const char* first_write = NULL;
  if (strcmp(mhz_or_reset, "reset") == 0) {
    first_write = "r";
  } else {
    snprintf(cmd, sizeof(cmd), "s 1 %s", mhz_or_reset);
    first_write = cmd;
  }
  int rc = write_text_file(od_path, first_write);
  if (rc == 0) {
    rc = write_text_file(od_path, "c");
    if (rc == 0) {
      return 0;
    }
  }
  if (rc != -EACCES && rc != -EPERM) {
    return rc;
  }
  if ((flags & MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV) != 0U) {
    if (try_bootstrap_udev_locked(ctrl, flags, applied_mask) == 0) {
      if (write_text_file(od_path, first_write) == 0 && write_text_file(od_path, "c") == 0) {
        return 0;
      }
    }
  }
  if ((flags & MF_POWER_FLAG_ALLOW_HELPER) != 0U && ctrl->target_token[0] != '\0') {
    return invoke_helper_action_locked(ctrl, "od-sclk", ctrl->target_token, mhz_or_reset, flags,
                                       applied_mask, degraded_mask);
  }
  return rc;
}

static void trim_ws(char* s) {
  if (s == NULL) {
    return;
  }
  size_t len = strlen(s);
  while (len > 0U && isspace((unsigned char)s[len - 1U])) {
    s[--len] = '\0';
  }
  size_t lead = 0U;
  while (s[lead] != '\0' && isspace((unsigned char)s[lead])) {
    ++lead;
  }
  if (lead > 0U) {
    memmove(s, s + lead, len - lead + 1U);
  }
}

static int read_u32_file(const char* path, uint32_t* out_val) {
  char buf[128];
  const int rc = read_text_file(path, buf, sizeof(buf));
  if (rc != 0) {
    return rc;
  }
  trim_ws(buf);
  if (buf[0] == '\0') {
    return -EINVAL;
  }
  char* end = NULL;
  const unsigned long v = strtoul(buf, &end, 0);
  if (end == buf) {
    return -EINVAL;
  }
  *out_val = (uint32_t)v;
  return 0;
}

static int read_i32_file(const char* path, int32_t* out_val) {
  char buf[128];
  const int rc = read_text_file(path, buf, sizeof(buf));
  if (rc != 0) {
    return rc;
  }
  trim_ws(buf);
  if (buf[0] == '\0') {
    return -EINVAL;
  }
  char* end = NULL;
  const long v = strtol(buf, &end, 0);
  if (end == buf) {
    return -EINVAL;
  }
  *out_val = (int32_t)v;
  return 0;
}

static void join_path(char* out, size_t cap, const char* dir, const char* leaf) {
  if (out == NULL || cap == 0U) {
    return;
  }
  if (dir == NULL || dir[0] == '\0') {
    out[0] = '\0';
    return;
  }
  snprintf(out, cap, "%s/%s", dir, leaf);
}

/* Parse amdgpu pp_dpm_sclk / pp_dpm_mclk format:
 *   "0: 800Mhz *\n1: 1100Mhz \n2: 2600Mhz\n"
 * Extracts frequencies (MHz), active frequency, and active index mask string. */
static uint32_t parse_dpm_clock_table(const char* text, uint32_t out_mhz[MF_POWER_MAX_DPM_LEVELS],
                                      uint32_t* out_active_mhz, char* out_active_mask,
                                      size_t mask_cap) {
  uint32_t count = 0U;
  if (out_active_mhz != NULL) {
    *out_active_mhz = 0U;
  }
  if (out_active_mask != NULL && mask_cap > 0U) {
    out_active_mask[0] = '\0';
  }
  if (text == NULL) {
    return 0U;
  }
  size_t mask_pos = 0U;
  const char* line = text;
  while (*line != '\0' && count < MF_POWER_MAX_DPM_LEVELS) {
    const char* nl = strchr(line, '\n');
    const size_t llen = (nl != NULL) ? (size_t)(nl - line) : strlen(line);
    char lbuf[128];
    const size_t copy = llen < sizeof(lbuf) - 1U ? llen : sizeof(lbuf) - 1U;
    memcpy(lbuf, line, copy);
    lbuf[copy] = '\0';

    unsigned int idx = 0U;
    unsigned int mhz = 0U;
    if (sscanf(lbuf, " %u : %u", &idx, &mhz) == 2 && idx < MF_POWER_MAX_DPM_LEVELS) {
      out_mhz[idx] = (uint32_t)mhz;
      if (idx + 1U > count) {
        count = idx + 1U;
      }
      if (strchr(lbuf, '*') != NULL) {
        if (out_active_mhz != NULL) {
          *out_active_mhz = (uint32_t)mhz;
        }
        if (out_active_mask != NULL && mask_cap > 0U) {
          const int written = snprintf(out_active_mask + mask_pos,
                                       mask_cap > mask_pos ? mask_cap - mask_pos : 0U, "%s%u",
                                       mask_pos > 0U ? " " : "", idx);
          if (written > 0 && mask_pos + (size_t)written < mask_cap) {
            mask_pos += (size_t)written;
          }
        }
      }
    }
    if (nl == NULL) {
      break;
    }
    line = nl + 1;
  }
  return count;
}

static const char* dpm_level_to_sysfs_str(uint32_t level) {
  switch (level) {
    case MF_POWER_DPM_AUTO:
      return "auto";
    case MF_POWER_DPM_LOW:
      return "low";
    case MF_POWER_DPM_HIGH:
      return "high";
    case MF_POWER_DPM_MANUAL:
      return "manual";
    case MF_POWER_DPM_PROFILE_STANDARD:
      return "profile_standard";
    case MF_POWER_DPM_PROFILE_PEAK:
      return "profile_peak";
    default:
      return NULL;
  }
}

static uint32_t sysfs_str_to_dpm_level(const char* s) {
  if (s == NULL) {
    return MF_POWER_DPM_UNCHANGED;
  }
  if (strcmp(s, "auto") == 0) return MF_POWER_DPM_AUTO;
  if (strcmp(s, "low") == 0) return MF_POWER_DPM_LOW;
  if (strcmp(s, "high") == 0) return MF_POWER_DPM_HIGH;
  if (strcmp(s, "manual") == 0) return MF_POWER_DPM_MANUAL;
  if (strcmp(s, "profile_standard") == 0) return MF_POWER_DPM_PROFILE_STANDARD;
  if (strcmp(s, "profile_peak") == 0) return MF_POWER_DPM_PROFILE_PEAK;
  return MF_POWER_DPM_UNCHANGED;
}

static const char* profile_mode_keyword(uint32_t mode) {
  switch (mode) {
    case MF_POWER_PROFILE_BOOTUP_DEFAULT:
      return "BOOTUP_DEFAULT";
    case MF_POWER_PROFILE_3D_FULL_SCREEN:
      return "3D_FULL_SCREEN";
    case MF_POWER_PROFILE_POWER_SAVING:
      return "POWER_SAVING";
    case MF_POWER_PROFILE_VIDEO:
      return "VIDEO";
    case MF_POWER_PROFILE_VR:
      return "VR";
    case MF_POWER_PROFILE_COMPUTE:
      return "COMPUTE";
    default:
      return NULL;
  }
}

/* Parse amdgpu pp_power_profile_mode table to find numeric index for a profile keyword
 * and the currently active index (marked with '*'). */
static int find_power_profile_index(const char* table_text, const char* keyword, char* out_idx,
                                    size_t idx_cap, char* out_active_idx, size_t active_cap) {
  if (out_idx != NULL && idx_cap > 0U) {
    out_idx[0] = '\0';
  }
  if (out_active_idx != NULL && active_cap > 0U) {
    out_active_idx[0] = '\0';
  }
  if (table_text == NULL) {
    return 0;
  }
  int found = 0;
  const char* line = table_text;
  while (*line != '\0') {
    const char* nl = strchr(line, '\n');
    const size_t llen = (nl != NULL) ? (size_t)(nl - line) : strlen(line);
    char lbuf[256];
    const size_t copy = llen < sizeof(lbuf) - 1U ? llen : sizeof(lbuf) - 1U;
    memcpy(lbuf, line, copy);
    lbuf[copy] = '\0';

    unsigned int idx = 0U;
    char name[64];
    if (sscanf(lbuf, " %u %63s", &idx, name) == 2 && isdigit((unsigned char)lbuf[strspn(lbuf, " \t")])) {
      /* Strip trailing ':' or '*' from name token if attached. */
      if (out_active_idx != NULL && active_cap > 0U && strchr(lbuf, '*') != NULL) {
        snprintf(out_active_idx, active_cap, "%u", idx);
      }
      if (keyword != NULL && strstr(lbuf, keyword) != NULL) {
        if (out_idx != NULL && idx_cap > 0U) {
          snprintf(out_idx, idx_cap, "%u", idx);
        }
        found = 1;
      }
    }
    if (nl == NULL) {
      break;
    }
    line = nl + 1;
  }
  return found;
}

static const char* acpi_profile_to_str(uint32_t prof) {
  switch (prof) {
    case MF_POWER_ACPI_PROFILE_LOW_POWER:
      return "low-power";
    case MF_POWER_ACPI_PROFILE_BALANCED:
      return "balanced";
    case MF_POWER_ACPI_PROFILE_PERFORMANCE:
      return "performance";
    default:
      return NULL;
  }
}

static uint32_t str_to_acpi_profile(const char* s) {
  if (s == NULL) return MF_POWER_ACPI_PROFILE_UNCHANGED;
  if (strcmp(s, "low-power") == 0) return MF_POWER_ACPI_PROFILE_LOW_POWER;
  if (strcmp(s, "balanced") == 0) return MF_POWER_ACPI_PROFILE_BALANCED;
  if (strcmp(s, "performance") == 0) return MF_POWER_ACPI_PROFILE_PERFORMANCE;
  return MF_POWER_ACPI_PROFILE_UNCHANGED;
}

static int acpi_choice_supported(const char* choices_path, const char* target) {
  if (target == NULL) {
    return 0;
  }
  char buf[256];
  if (read_text_file(choices_path, buf, sizeof(buf)) != 0) {
    /* If choices file absent, allow trying target directly if profile file exists. */
    return 1;
  }
  const size_t tlen = strlen(target);
  const char* p = buf;
  while (*p != '\0') {
    while (*p != '\0' && isspace((unsigned char)*p)) {
      ++p;
    }
    const char* start = p;
    while (*p != '\0' && !isspace((unsigned char)*p)) {
      ++p;
    }
    const size_t tok_len = (size_t)(p - start);
    if (tok_len == tlen && strncmp(start, target, tlen) == 0) {
      return 1;
    }
  }
  return 0;
}

static int find_hwmon_dir(const char* device_dir, char* out_dir, size_t cap) {
  char hwmon_base[PATH_MAX];
  join_path(hwmon_base, sizeof(hwmon_base), device_dir, "hwmon");
  DIR* d = opendir(hwmon_base);
  if (d == NULL) {
    return 0;
  }
  struct dirent* ent = NULL;
  int found = 0;
  while ((ent = readdir(d)) != NULL) {
    if (strncmp(ent->d_name, "hwmon", 5) == 0) {
      snprintf(out_dir, cap, "%s/%s", hwmon_base, ent->d_name);
      found = 1;
      break;
    }
  }
  closedir(d);
  return found;
}

static int verify_and_pick_device_dir(struct mf_amd_power_controller_t* ctrl, const char* cand_dir) {
  if (!path_exists(cand_dir)) {
    return 0;
  }
  char vpath[PATH_MAX];
  char dpath[PATH_MAX];
  uint32_t vid = 0U;
  uint32_t did = 0U;
  join_path(vpath, sizeof(vpath), cand_dir, "vendor");
  join_path(dpath, sizeof(dpath), cand_dir, "device");
  const int have_v = (read_u32_file(vpath, &vid) == 0);
  const int have_d = (read_u32_file(dpath, &did) == 0);

  if (have_v && ctrl->selector.vendor_id != 0U && vid != ctrl->selector.vendor_id) {
    return 0;
  }
  if (have_d && ctrl->selector.device_id != 0U && did != ctrl->selector.device_id) {
    return 0;
  }
  if (have_v && ctrl->selector.vendor_id == 0U && vid != MF_AMD_PCI_VENDOR_ID) {
    return 0;
  }

  snprintf(ctrl->device_dir, sizeof(ctrl->device_dir), "%s", cand_dir);
  if (have_v) {
    ctrl->caps.vendor_id = vid;
  }
  if (have_d) {
    ctrl->caps.device_id = did;
  }
  char rpath[PATH_MAX];
  join_path(rpath, sizeof(rpath), cand_dir, "revision");
  uint32_t rev = 0U;
  if (read_u32_file(rpath, &rev) == 0) {
    ctrl->caps.revision_id = rev;
  }
  return 1;
}

static void discover_sysfs_device(struct mf_amd_power_controller_t* ctrl) {
  char cand[PATH_MAX];
  ctrl->has_sysfs_device = 0;

  /* 1. Exact renderD<minor> from Vulkan VK_EXT_physical_device_drm or KFD topology. */
  if (ctrl->selector.drm_render_minor >= 0) {
    snprintf(cand, sizeof(cand), "%s/class/drm/renderD%d/device", ctrl->sysfs_root,
             ctrl->selector.drm_render_minor);
    if (verify_and_pick_device_dir(ctrl, cand)) {
      ctrl->has_sysfs_device = 1;
      ctrl->caps.drm_render_minor = ctrl->selector.drm_render_minor;
    }
  }

  /* 2. Exact PCI BDF from VK_EXT_pci_bus_info. */
  if (!ctrl->has_sysfs_device && ctrl->selector.has_pci_bdf) {
    snprintf(cand, sizeof(cand), "%s/bus/pci/devices/%04x:%02x:%02x.%x", ctrl->sysfs_root,
             ctrl->selector.pci_domain, ctrl->selector.pci_bus, ctrl->selector.pci_device,
             ctrl->selector.pci_function);
    if (verify_and_pick_device_dir(ctrl, cand)) {
      ctrl->has_sysfs_device = 1;
    }
  }

  /* 3. Explicit DRM card index. */
  if (!ctrl->has_sysfs_device && ctrl->selector.drm_card_index >= 0) {
    snprintf(cand, sizeof(cand), "%s/class/drm/card%d/device", ctrl->sysfs_root,
             ctrl->selector.drm_card_index);
    if (verify_and_pick_device_dir(ctrl, cand)) {
      ctrl->has_sysfs_device = 1;
      ctrl->caps.drm_card_index = ctrl->selector.drm_card_index;
    }
  }

  /* 4. Fallback scan of <sysfs_root>/class/drm/renderD* and card* matching exact vendor+device. */
  if (!ctrl->has_sysfs_device &&
      (ctrl->selector.vendor_id == 0U || ctrl->selector.vendor_id == MF_AMD_PCI_VENDOR_ID)) {
    char drm_dir[PATH_MAX];
    snprintf(drm_dir, sizeof(drm_dir), "%s/class/drm", ctrl->sysfs_root);
    DIR* d = opendir(drm_dir);
    if (d != NULL) {
      struct dirent* ent = NULL;
      while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "renderD", 7) == 0) {
          snprintf(cand, sizeof(cand), "%s/%s/device", drm_dir, ent->d_name);
          if (verify_and_pick_device_dir(ctrl, cand)) {
            ctrl->has_sysfs_device = 1;
            ctrl->caps.drm_render_minor = atoi(ent->d_name + 7);
            break;
          }
        }
      }
      if (!ctrl->has_sysfs_device) {
        rewinddir(d);
        while ((ent = readdir(d)) != NULL) {
          if (strncmp(ent->d_name, "card", 4) == 0 && strchr(ent->d_name, '-') == NULL &&
              isdigit((unsigned char)ent->d_name[4])) {
            snprintf(cand, sizeof(cand), "%s/%s/device", drm_dir, ent->d_name);
            if (verify_and_pick_device_dir(ctrl, cand)) {
              ctrl->has_sysfs_device = 1;
              ctrl->caps.drm_card_index = atoi(ent->d_name + 4);
              break;
            }
          }
        }
      }
      closedir(d);
    }
  }

  if (ctrl->has_sysfs_device) {
    ctrl->has_hwmon = find_hwmon_dir(ctrl->device_dir, ctrl->hwmon_dir, sizeof(ctrl->hwmon_dir));
    if (ctrl->caps.drm_render_minor >= 128) {
      snprintf(ctrl->target_token, sizeof(ctrl->target_token), "renderD%d",
               ctrl->caps.drm_render_minor);
    } else if (ctrl->selector.has_pci_bdf) {
      snprintf(ctrl->target_token, sizeof(ctrl->target_token), "%04x:%02x:%02x.%x",
               ctrl->selector.pci_domain, ctrl->selector.pci_bus, ctrl->selector.pci_device,
               ctrl->selector.pci_function);
    } else if (ctrl->caps.drm_card_index >= 0) {
      snprintf(ctrl->target_token, sizeof(ctrl->target_token), "card%d", ctrl->caps.drm_card_index);
    }
  }
}

static void probe_capabilities_locked(struct mf_amd_power_controller_t* ctrl) {
  ctrl->caps.struct_size = (uint32_t)sizeof(mf_power_caps_v1);
  ctrl->caps.capability_flags = MF_POWER_CAP_WAIT_POLICY | MF_POWER_CAP_COST_MODEL;

  if (ctrl->has_sysfs_device) {
    char p[PATH_MAX];
    char buf[1024];

    join_path(p, sizeof(p), ctrl->device_dir, "power_dpm_force_performance_level");
    if (path_exists(p)) {
      ctrl->caps.capability_flags |= MF_POWER_CAP_DPM_LEVEL_READ;
      if (path_is_writable(p)) {
        ctrl->caps.capability_flags |= MF_POWER_CAP_DPM_LEVEL_WRITE;
      }
    }

    join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_sclk");
    if (read_text_file(p, buf, sizeof(buf)) == 0) {
      ctrl->caps.capability_flags |= MF_POWER_CAP_CLOCK_SENSOR;
      ctrl->caps.dpm_sclk_level_count =
          parse_dpm_clock_table(buf, ctrl->caps.dpm_sclk_levels_mhz, NULL, NULL, 0U);
      if (ctrl->caps.dpm_sclk_level_count > 0U) {
        ctrl->caps.sclk_min_hw_mhz = ctrl->caps.dpm_sclk_levels_mhz[0];
        ctrl->caps.sclk_max_hw_mhz =
            ctrl->caps.dpm_sclk_levels_mhz[ctrl->caps.dpm_sclk_level_count - 1U];
      }
      if (path_is_writable(p)) {
        ctrl->caps.capability_flags |= MF_POWER_CAP_SCLK_WRITE;
      }
    }

    join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_mclk");
    if (read_text_file(p, buf, sizeof(buf)) == 0) {
      ctrl->caps.dpm_mclk_level_count =
          parse_dpm_clock_table(buf, ctrl->caps.dpm_mclk_levels_mhz, NULL, NULL, 0U);
      if (path_is_writable(p)) {
        ctrl->caps.capability_flags |= MF_POWER_CAP_MCLK_WRITE;
      }
    }

    join_path(p, sizeof(p), ctrl->device_dir, "pp_od_clk_voltage");
    if (path_is_writable(p)) {
      ctrl->caps.capability_flags |= MF_POWER_CAP_OD_SCLK_WRITE;
    }

    join_path(p, sizeof(p), ctrl->device_dir, "pp_power_profile_mode");
    if (path_is_writable(p)) {
      ctrl->caps.capability_flags |= MF_POWER_CAP_PROFILE_MODE_WRITE;
    }

    if (ctrl->has_hwmon) {
      uint32_t uw = 0U;
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_average");
      if (path_exists(p)) {
        ctrl->caps.capability_flags |= MF_POWER_CAP_POWER_SENSOR;
      } else {
        join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_input");
        if (path_exists(p)) {
          ctrl->caps.capability_flags |= MF_POWER_CAP_POWER_SENSOR;
        }
      }
      join_path(p, sizeof(p), ctrl->hwmon_dir, "temp1_input");
      if (path_exists(p)) {
        ctrl->caps.capability_flags |= MF_POWER_CAP_TEMP_SENSOR;
      }
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap");
      if (path_is_writable(p)) {
        ctrl->caps.capability_flags |= MF_POWER_CAP_PPT_CAP_WRITE;
      }
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap_min");
      if (read_u32_file(p, &uw) == 0) {
        ctrl->caps.ppt_min_mw = uw / 1000U;
      }
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap_max");
      if (read_u32_file(p, &uw) == 0) {
        ctrl->caps.ppt_max_mw = uw / 1000U;
      }
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap_default");
      if (read_u32_file(p, &uw) == 0) {
        ctrl->caps.ppt_default_mw = uw / 1000U;
      }
    }
  }

  if (path_is_writable(ctrl->acpi_profile_path)) {
    ctrl->caps.capability_flags |= MF_POWER_CAP_PLATFORM_PROFILE_WRITE;
  }
  if (ctrl->has_helper) {
    ctrl->caps.capability_flags |= MF_POWER_CAP_PRIVILEGED_HELPER;
  }

  /* Match exact GPU model profile now that sysfs vendor/device are verified. */
  (void)mf_amd_power_match_profile(ctrl->caps.vendor_id, ctrl->caps.device_id, ctrl->caps.gfx_ip,
                                   ctrl->caps.is_integrated_apu, NULL,
                                   ctrl->caps.matched_profile_id, &ctrl->caps.is_exact_model_match);
  if (ctrl->caps.gfx_ip == 0U && ctrl->caps.vendor_id == MF_AMD_PCI_VENDOR_ID &&
      (ctrl->caps.device_id == MF_AMD_PCI_DEVICE_RADEON_780M_HAWKPOINT ||
       ctrl->caps.device_id == MF_AMD_PCI_DEVICE_RADEON_780M_PHOENIX1)) {
    ctrl->caps.gfx_ip = 1103U;
    ctrl->caps.is_integrated_apu = 1U;
    if (ctrl->caps.cu_count == 0U) {
      ctrl->caps.cu_count = 12U;
    }
  }
}

/* Build space-separated pp_dpm_* index mask (e.g. "0 1" for SCLK <= 1100, or "1 2" for MCLK >= 937). */
static int build_dpm_mask(const uint32_t levels[MF_POWER_MAX_DPM_LEVELS], uint32_t count,
                          uint32_t min_mhz, uint32_t max_mhz, char* out_mask, size_t cap) {
  if (count == 0U || out_mask == NULL || cap == 0U) {
    return 0;
  }
  out_mask[0] = '\0';
  size_t pos = 0U;
  uint32_t matched = 0U;

  for (uint32_t i = 0U; i < count; ++i) {
    const uint32_t f = levels[i];
    if (min_mhz > 0U && f < min_mhz) {
      continue;
    }
    if (max_mhz > 0U && f > max_mhz) {
      continue;
    }
    const int n = snprintf(out_mask + pos, cap > pos ? cap - pos : 0U, "%s%u",
                           pos > 0U ? " " : "", i);
    if (n > 0 && pos + (size_t)n < cap) {
      pos += (size_t)n;
      ++matched;
    }
  }

  /* If bounds matched nothing, pick the single nearest safe state. */
  if (matched == 0U) {
    uint32_t fallback_idx = (min_mhz > 0U) ? (count - 1U) : 0U;
    snprintf(out_mask, cap, "%u", fallback_idx);
    matched = 1U;
  }
  return (int)matched;
}

static int apply_dpm_level_locked(struct mf_amd_power_controller_t* ctrl, uint32_t target_dpm,
                                  int dry_run, int no_thrash, uint32_t flags,
                                  uint64_t* applied_mask, uint64_t* degraded_mask) {
  const char* target_str = dpm_level_to_sysfs_str(target_dpm);
  if (target_str == NULL) {
    return 0;
  }
  char p[PATH_MAX];
  join_path(p, sizeof(p), ctrl->device_dir, "power_dpm_force_performance_level");

  char current[64];
  const int have_cur = (read_text_file(p, current, sizeof(current)) == 0);
  if (have_cur) {
    trim_ws(current);
    if (!ctrl->captured_dpm) {
      snprintf(ctrl->orig_dpm_level, sizeof(ctrl->orig_dpm_level), "%s", current);
      ctrl->captured_dpm = 1;
    }
    if (no_thrash && strcmp(current, target_str) == 0) {
      *applied_mask |= MF_POWER_APPLIED_DPM_LEVEL;
      return 0;
    }
  }

  if (dry_run) {
    *applied_mask |= MF_POWER_APPLIED_DPM_LEVEL | MF_POWER_APPLIED_DRY_RUN;
    return 0;
  }

  const int wrc = write_knob_locked(ctrl, p, target_str, "dpm-set", true, flags, applied_mask,
                                    degraded_mask);
  if (wrc != 0) {
    *degraded_mask |= MF_POWER_DEGRADED_DPM_PERM;
    return wrc;
  }
  ctrl->did_mutate_dpm = 1;
  /* Switching DPM level resets kernel manual SCLK/MCLK masks, so clear cached mask state. */
  ctrl->last_written_sclk_mask[0] = '\0';
  ctrl->last_written_mclk_mask[0] = '\0';
  *applied_mask |= MF_POWER_APPLIED_DPM_LEVEL;
  if (!ctrl->is_synthetic_sysfs &&
      (target_dpm == MF_POWER_DPM_PROFILE_PEAK || target_dpm == MF_POWER_DPM_HIGH)) {
    sleep_ms(15U);
  }
  return 0;
}

static void populate_telemetry_locked(struct mf_amd_power_controller_t* ctrl,
                                      mf_power_telemetry_v1* out) {
  memset(out, 0, sizeof(*out));
  out->struct_size = (uint32_t)sizeof(mf_power_telemetry_v1);
  out->effective_mode = ctrl->active_policy.mode;
  out->effective_efficiency_tier = ctrl->active_policy.efficiency_tier;
  out->effective_wait_policy = ctrl->active_policy.wait_policy;
  out->effective_spin_us = ctrl->active_policy.spin_threshold_us;
  out->effective_dpm_level = ctrl->active_policy.dpm_level;
  out->effective_batch_limit = ctrl->active_policy.batch_coalesce_limit;
  out->effective_energy_weight_q8 = ctrl->active_policy.cost_model_energy_weight_q8;
  out->effective_clock_mhz = ctrl->active_policy.effective_clock_mhz;
  out->is_exact_model_match = ctrl->caps.is_exact_model_match;
  out->applied_mask = ctrl->last_applied_mask;
  out->degraded_mask = ctrl->last_degraded_mask;
  snprintf(out->matched_profile_id, sizeof(out->matched_profile_id), "%s",
           ctrl->caps.matched_profile_id);
  out->sample_time_ns = monotonic_now_ns();

  if (ctrl->has_sysfs_device) {
    char p[PATH_MAX];
    char buf[1024];
    uint32_t val = 0U;

    join_path(p, sizeof(p), ctrl->device_dir, "power_dpm_force_performance_level");
    if (read_text_file(p, buf, sizeof(buf)) == 0) {
      trim_ws(buf);
      const uint32_t cur_dpm = sysfs_str_to_dpm_level(buf);
      if (cur_dpm != MF_POWER_DPM_UNCHANGED) {
        out->effective_dpm_level = cur_dpm;
      }
    }

    join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_sclk");
    if (read_text_file(p, buf, sizeof(buf)) == 0) {
      uint32_t tmp[MF_POWER_MAX_DPM_LEVELS];
      uint32_t active_mhz = 0U;
      (void)parse_dpm_clock_table(buf, tmp, &active_mhz, NULL, 0U);
      out->current_sclk_mhz = active_mhz;
    }

    join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_mclk");
    if (read_text_file(p, buf, sizeof(buf)) == 0) {
      uint32_t tmp[MF_POWER_MAX_DPM_LEVELS];
      uint32_t active_mhz = 0U;
      (void)parse_dpm_clock_table(buf, tmp, &active_mhz, NULL, 0U);
      out->current_mclk_mhz = active_mhz;
    }

    join_path(p, sizeof(p), ctrl->device_dir, "gpu_busy_percent");
    if (read_u32_file(p, &val) == 0) {
      out->gpu_busy_percent = val;
    }

    join_path(p, sizeof(p), ctrl->device_dir, "mem_busy_percent");
    if (read_u32_file(p, &val) == 0) {
      out->mem_busy_percent = val;
    }

    if (ctrl->has_hwmon) {
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_average");
      if (read_u32_file(p, &val) == 0) {
        out->current_power_mw = val / 1000U;
      } else {
        join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_input");
        if (read_u32_file(p, &val) == 0) {
          out->current_power_mw = val / 1000U;
        }
      }
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap");
      if (read_u32_file(p, &val) == 0) {
        out->current_ppt_cap_mw = val / 1000U;
      }
      if (out->current_sclk_mhz == 0U) {
        join_path(p, sizeof(p), ctrl->hwmon_dir, "freq1_input");
        if (read_u32_file(p, &val) == 0) {
          out->current_sclk_mhz = val / 1000000U;
        }
      }
      int32_t temp = 0;
      join_path(p, sizeof(p), ctrl->hwmon_dir, "temp1_input");
      if (read_i32_file(p, &temp) == 0) {
        out->temp_millic = temp;
      }
    }
  }

  char abuf[64];
  if (read_text_file(ctrl->acpi_profile_path, abuf, sizeof(abuf)) == 0) {
    trim_ws(abuf);
    out->active_acpi_profile = str_to_acpi_profile(abuf);
  }
}

mf_amd_power_controller_t* mf_amd_power_create(const mf_amd_power_device_selector_t* selector) {
  struct mf_amd_power_controller_t* ctrl =
      (struct mf_amd_power_controller_t*)calloc(1U, sizeof(*ctrl));
  if (ctrl == NULL) {
    return NULL;
  }
  if (pthread_mutex_init(&ctrl->mutex, NULL) != 0) {
    free(ctrl);
    return NULL;
  }

  if (selector != NULL) {
    ctrl->selector = *selector;
  } else {
    ctrl->selector.drm_render_minor = -1;
    ctrl->selector.drm_card_index = -1;
  }

  ctrl->caps.vendor_id = ctrl->selector.vendor_id;
  ctrl->caps.device_id = ctrl->selector.device_id;
  ctrl->caps.revision_id = ctrl->selector.revision_id;
  ctrl->caps.gfx_ip = ctrl->selector.gfx_ip;
  ctrl->caps.is_integrated_apu = ctrl->selector.is_integrated_apu;
  ctrl->caps.cu_count = ctrl->selector.cu_count;
  ctrl->caps.drm_card_index = ctrl->selector.drm_card_index;
  ctrl->caps.drm_render_minor = ctrl->selector.drm_render_minor;

  if (ctrl->selector.sysfs_root != NULL && ctrl->selector.sysfs_root[0] != '\0') {
    snprintf(ctrl->sysfs_root, sizeof(ctrl->sysfs_root), "%s", ctrl->selector.sysfs_root);
    ctrl->is_synthetic_sysfs = (strcmp(ctrl->sysfs_root, "/sys") != 0) ? 1 : 0;
  } else {
    snprintf(ctrl->sysfs_root, sizeof(ctrl->sysfs_root), "/sys");
    ctrl->is_synthetic_sysfs = 0;
  }

  if (ctrl->selector.acpi_profile_path != NULL && ctrl->selector.acpi_profile_path[0] != '\0') {
    snprintf(ctrl->acpi_profile_path, sizeof(ctrl->acpi_profile_path), "%s",
             ctrl->selector.acpi_profile_path);
    snprintf(ctrl->acpi_choices_path, sizeof(ctrl->acpi_choices_path), "%s_choices",
             ctrl->selector.acpi_profile_path);
  } else {
    snprintf(ctrl->acpi_profile_path, sizeof(ctrl->acpi_profile_path),
             "%s/firmware/acpi/platform_profile", ctrl->sysfs_root);
    snprintf(ctrl->acpi_choices_path, sizeof(ctrl->acpi_choices_path),
             "%s/firmware/acpi/platform_profile_choices", ctrl->sysfs_root);
  }

  ctrl->helper_direct_exec = ctrl->selector.helper_direct_exec ? 1 : 0;
  if (!ctrl->is_synthetic_sysfs ||
      (ctrl->selector.helper_path != NULL && ctrl->selector.helper_path[0] != '\0')) {
    if (mf_amd_power_find_helper(ctrl->selector.helper_path, ctrl->helper_path,
                                 sizeof(ctrl->helper_path))) {
      ctrl->has_helper = 1;
    }
  }

  discover_sysfs_device(ctrl);
  probe_capabilities_locked(ctrl);
  (void)mf_amd_power_resolve_preset(&ctrl->caps, MF_POWER_MODE_AUTO, MF_POWER_EFF_TIER_AUTO,
                                    ctrl->selector.is_kfd_backend, &ctrl->active_policy);
  return ctrl;
}

static mf_backend_status_v1 restore_locked(struct mf_amd_power_controller_t* ctrl) {
  mf_backend_status_v1 result = MF_BACKEND_SUCCESS;
  char p[PATH_MAX];
  const uint32_t rflags = ctrl->active_policy.flags &
                          (MF_POWER_FLAG_ALLOW_HELPER | MF_POWER_FLAG_ALLOW_PKEXEC);

  if (ctrl->did_mutate_acpi && ctrl->captured_acpi && ctrl->orig_acpi_profile[0] != '\0') {
    if (write_knob_locked(ctrl, ctrl->acpi_profile_path, ctrl->orig_acpi_profile, "acpi-profile",
                          false, rflags, NULL, NULL) != 0) {
      result = MF_BACKEND_INTERNAL_ERROR;
    }
    ctrl->did_mutate_acpi = 0;
  }

  if (ctrl->has_sysfs_device) {
    if (ctrl->did_mutate_ppt && ctrl->captured_ppt && ctrl->has_hwmon) {
      char num[32];
      snprintf(num, sizeof(num), "%u", ctrl->orig_ppt_uw);
      join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap");
      if (write_knob_locked(ctrl, p, num, "ppt-uw", true, rflags, NULL, NULL) != 0) {
        result = MF_BACKEND_INTERNAL_ERROR;
      }
      ctrl->did_mutate_ppt = 0;
    }

    if (ctrl->did_mutate_od) {
      join_path(p, sizeof(p), ctrl->device_dir, "pp_od_clk_voltage");
      (void)write_od_sclk_locked(ctrl, p, "reset", rflags, NULL, NULL);
      ctrl->did_mutate_od = 0;
    }

    if (ctrl->did_mutate_dpm || ctrl->did_mutate_sclk || ctrl->did_mutate_mclk ||
        ctrl->did_mutate_profile_mode) {
      const char* restore_dpm =
          (ctrl->captured_dpm && ctrl->orig_dpm_level[0] != '\0') ? ctrl->orig_dpm_level : "auto";
      join_path(p, sizeof(p), ctrl->device_dir, "power_dpm_force_performance_level");
      if (write_knob_locked(ctrl, p, restore_dpm, "dpm-set", true, rflags, NULL, NULL) != 0) {
        result = MF_BACKEND_INTERNAL_ERROR;
      }
      if (strcmp(restore_dpm, "manual") == 0) {
        if (ctrl->did_mutate_profile_mode && ctrl->captured_profile_mode &&
            ctrl->orig_profile_idx[0] != '\0') {
          join_path(p, sizeof(p), ctrl->device_dir, "pp_power_profile_mode");
          (void)write_knob_locked(ctrl, p, ctrl->orig_profile_idx, "profile-mode", true, rflags,
                                  NULL, NULL);
        }
        if (ctrl->did_mutate_sclk && ctrl->captured_sclk && ctrl->orig_sclk_mask[0] != '\0') {
          join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_sclk");
          (void)write_knob_locked(ctrl, p, ctrl->orig_sclk_mask, "sclk-mask", true, rflags, NULL,
                                  NULL);
        }
        if (ctrl->did_mutate_mclk && ctrl->captured_mclk && ctrl->orig_mclk_mask[0] != '\0') {
          join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_mclk");
          (void)write_knob_locked(ctrl, p, ctrl->orig_mclk_mask, "mclk-mask", true, rflags, NULL,
                                  NULL);
        }
      }
      ctrl->did_mutate_dpm = 0;
      ctrl->did_mutate_sclk = 0;
      ctrl->did_mutate_mclk = 0;
      ctrl->did_mutate_profile_mode = 0;
      ctrl->last_written_sclk_mask[0] = '\0';
      ctrl->last_written_mclk_mask[0] = '\0';
    }
  }
  return result;
}

void mf_amd_power_destroy(mf_amd_power_controller_t* ctrl) {
  if (ctrl == NULL) {
    return;
  }
  pthread_mutex_lock(&ctrl->mutex);
  if ((ctrl->active_policy.flags & MF_POWER_FLAG_PRESERVE_ON_EXIT) == 0U) {
    (void)restore_locked(ctrl);
  }
  pthread_mutex_unlock(&ctrl->mutex);
  pthread_mutex_destroy(&ctrl->mutex);
  free(ctrl);
}

mf_backend_status_v1 mf_amd_power_query_caps(mf_amd_power_controller_t* ctrl,
                                             mf_power_caps_v1* out_caps) {
  if (ctrl == NULL || out_caps == NULL || out_caps->struct_size < sizeof(mf_power_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ctrl->mutex);
  *out_caps = ctrl->caps;
  pthread_mutex_unlock(&ctrl->mutex);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_get_policy(mf_amd_power_controller_t* ctrl,
                                             mf_power_policy_v1* out_policy) {
  if (ctrl == NULL || out_policy == NULL || out_policy->struct_size < sizeof(mf_power_policy_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ctrl->mutex);
  *out_policy = ctrl->active_policy;
  pthread_mutex_unlock(&ctrl->mutex);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_apply_policy(mf_amd_power_controller_t* ctrl,
                                               const mf_power_policy_v1* requested,
                                               mf_power_telemetry_v1* out_telemetry) {
  if (ctrl == NULL || requested == NULL || requested->struct_size < sizeof(mf_power_policy_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  pthread_mutex_lock(&ctrl->mutex);

  /* Refresh match if explicit profile_override changed. */
  if (requested->profile_override[0] != '\0') {
    (void)mf_amd_power_match_profile(ctrl->caps.vendor_id, ctrl->caps.device_id, ctrl->caps.gfx_ip,
                                     ctrl->caps.is_integrated_apu, requested->profile_override,
                                     ctrl->caps.matched_profile_id,
                                     &ctrl->caps.is_exact_model_match);
  }

  mf_power_policy_v1 resolved;
  const mf_backend_status_v1 fst = mf_amd_power_finalize_policy(
      &ctrl->caps, ctrl->selector.is_kfd_backend, requested, &resolved);
  if (fst != MF_BACKEND_SUCCESS) {
    pthread_mutex_unlock(&ctrl->mutex);
    return fst;
  }

  uint64_t applied = MF_POWER_APPLIED_WAIT_POLICY | MF_POWER_APPLIED_BATCH_LIMIT |
                     MF_POWER_APPLIED_COST_MODEL;
  uint64_t degraded = 0ULL;
  if (ctrl->caps.is_exact_model_match == 0U && resolved.mode != MF_POWER_MODE_AUTO) {
    degraded |= MF_POWER_DEGRADED_GENERIC_PROFILE;
  }

  const int dry_run = (resolved.flags & MF_POWER_FLAG_DRY_RUN) != 0U;
  const int no_thrash = (resolved.flags & MF_POWER_FLAG_NO_THRASH) != 0U;
  const int strict_sysfs = (resolved.flags & MF_POWER_FLAG_STRICT_SYSFS) != 0U;
  const int apply_sysfs = (resolved.flags & MF_POWER_FLAG_APPLY_SYSFS) != 0U;
  int strict_failure = 0;

  if (dry_run) {
    applied |= MF_POWER_APPLIED_DRY_RUN;
  }

  if (resolved.mode == MF_POWER_MODE_AUTO) {
    /* Switching back to AUTO restores any previously mutated hardware knobs cleanly. */
    if (!dry_run && (ctrl->did_mutate_dpm || ctrl->did_mutate_ppt || ctrl->did_mutate_od ||
                     ctrl->did_mutate_acpi)) {
      (void)restore_locked(ctrl);
    }
  } else if (!apply_sysfs) {
    degraded |= MF_POWER_DEGRADED_SYSFS_DISABLED;
  } else if (!ctrl->has_sysfs_device) {
    degraded |= MF_POWER_DEGRADED_NO_SYSFS_DEVICE;
    if (strict_sysfs) {
      strict_failure = 1;
    }
  } else {
    char p[PATH_MAX];
    char buf[1024];

    /* Step A: Continuous sweet-spot knobs (PPT power1_cap & OD pp_od_clk_voltage) if available. */
    int used_continuous_knob = 0;

    if (resolved.target_ppt_mw > 0U) {
      if (ctrl->has_hwmon) {
        join_path(p, sizeof(p), ctrl->hwmon_dir, "power1_cap");
        if (path_exists(p)) {
          uint32_t cur_uw = 0U;
          if (!ctrl->captured_ppt && read_u32_file(p, &cur_uw) == 0) {
            ctrl->orig_ppt_uw = cur_uw;
            ctrl->captured_ppt = 1;
          }
          uint32_t want_mw = resolved.target_ppt_mw;
          if (ctrl->caps.ppt_min_mw > 0U && want_mw < ctrl->caps.ppt_min_mw) {
            want_mw = ctrl->caps.ppt_min_mw;
          }
          if (ctrl->caps.ppt_max_mw > 0U && want_mw > ctrl->caps.ppt_max_mw) {
            want_mw = ctrl->caps.ppt_max_mw;
          }
          const uint32_t want_uw = want_mw * 1000U;
          if (no_thrash && read_u32_file(p, &cur_uw) == 0 && cur_uw == want_uw) {
            applied |= MF_POWER_APPLIED_PPT_CAP;
            used_continuous_knob = 1;
          } else if (dry_run) {
            applied |= MF_POWER_APPLIED_PPT_CAP;
            used_continuous_knob = 1;
          } else {
            char num[32];
            snprintf(num, sizeof(num), "%u", want_uw);
            if (write_knob_locked(ctrl, p, num, "ppt-uw", true, resolved.flags, &applied,
                                  &degraded) == 0) {
              ctrl->did_mutate_ppt = 1;
              applied |= MF_POWER_APPLIED_PPT_CAP;
              used_continuous_knob = 1;
            } else {
              degraded |= MF_POWER_DEGRADED_PPT_UNSUPPORTED;
            }
          }
        } else {
          degraded |= MF_POWER_DEGRADED_PPT_UNSUPPORTED;
        }
      } else {
        degraded |= MF_POWER_DEGRADED_PPT_UNSUPPORTED;
      }
    }

    /* Step B: Optional pp_od_clk_voltage exact MHz soft-cap (e.g. 1900 MHz sweetspot or
     * 1100 MHz eco_1100 or custom sclk_max_mhz on Hawk Point SMU13 0x1002:0x1900).
     * Linux amdgpu_set_pp_od_clk_voltage() requires DPM level == "manual" prior to writing
     * "s 1 <mhz>" / "c", and remaining in "manual" keeps the OD ceiling active until restore. */
    int used_od_knob = 0;
    if (resolved.sclk_max_mhz > 0U &&
        (resolved.mode == MF_POWER_MODE_EFFICIENCY || resolved.mode == MF_POWER_MODE_CUSTOM)) {
      join_path(p, sizeof(p), ctrl->device_dir, "pp_od_clk_voltage");
      const bool can_try_od =
          path_is_writable(p) ||
          (path_exists(p) &&
           (dry_run || (ctrl->has_helper && (resolved.flags & MF_POWER_FLAG_ALLOW_HELPER) != 0U) ||
            (resolved.flags & MF_POWER_FLAG_AUTO_BOOTSTRAP_UDEV) != 0U));
      if (can_try_od) {
        const int od_dpm_rc = apply_dpm_level_locked(ctrl, MF_POWER_DPM_MANUAL, dry_run, no_thrash,
                                                     resolved.flags, &applied, &degraded);
        if (od_dpm_rc == 0) {
          if (dry_run) {
            applied |= MF_POWER_APPLIED_OD_SCLK;
            used_continuous_knob = 1;
            used_od_knob = 1;
          } else {
            char mhz_str[32];
            snprintf(mhz_str, sizeof(mhz_str), "%u", resolved.sclk_max_mhz);
            if (write_od_sclk_locked(ctrl, p, mhz_str, resolved.flags, &applied, &degraded) == 0) {
              ctrl->captured_od = 1;
              ctrl->did_mutate_od = 1;
              applied |= MF_POWER_APPLIED_OD_SCLK;
              used_continuous_knob = 1;
              used_od_knob = 1;
            } else {
              degraded |= MF_POWER_DEGRADED_OD_UNSUPPORTED;
            }
          }
        } else {
          degraded |= MF_POWER_DEGRADED_OD_UNSUPPORTED;
        }
      } else {
        degraded |= MF_POWER_DEGRADED_OD_UNSUPPORTED;
      }
    }

    /* Step C: Determine target DPM level & discrete SCLK/MCLK actuation.
     * On 0x1002:0x1900 (Option A):
     *   - When continuous OD SCLK cap succeeded (1900 MHz sweetspot, 1100 MHz eco_1100, or
     *     custom sclk_max_mhz), KEEP DPM=manual so the SMU13 OD ceiling stays active!
     *   - Else if PPT succeeded in sweetspot, DPM=auto lets SMU govern inside 33W.
     *   - Else sweetspot falls back to profile_standard; eco_1100 falls back to manual +
     *     pp_dpm_sclk/mclk masks.
     *   - PERFORMANCE: profile_peak (2600 MHz SCLK + 937 MHz MCLK). */
    uint32_t target_dpm = resolved.dpm_level;
    if (used_od_knob) {
      target_dpm = MF_POWER_DPM_MANUAL;
    } else if (resolved.mode == MF_POWER_MODE_EFFICIENCY &&
               resolved.efficiency_tier == MF_POWER_EFF_TIER_SWEETSPOT && used_continuous_knob &&
               (requested->dpm_level == MF_POWER_DPM_UNCHANGED ||
                requested->dpm_level == MF_POWER_DPM_PROFILE_STANDARD)) {
      target_dpm = MF_POWER_DPM_AUTO;
    }

    const int dpm_rc = apply_dpm_level_locked(ctrl, target_dpm, dry_run, no_thrash, resolved.flags,
                                              &applied, &degraded);
    if (dpm_rc != 0 && strict_sysfs) {
      strict_failure = 1;
    }

    if (target_dpm == MF_POWER_DPM_MANUAL && dpm_rc == 0) {
      /* Step C1: pp_power_profile_mode (only valid in manual mode). */
      const char* kw = profile_mode_keyword(resolved.power_profile_mode);
      if (kw != NULL) {
        join_path(p, sizeof(p), ctrl->device_dir, "pp_power_profile_mode");
        if (read_text_file(p, buf, sizeof(buf)) == 0) {
          char want_idx[16];
          char active_idx[16];
          if (find_power_profile_index(buf, kw, want_idx, sizeof(want_idx), active_idx,
                                       sizeof(active_idx))) {
            if (!ctrl->captured_profile_mode && active_idx[0] != '\0') {
              snprintf(ctrl->orig_profile_idx, sizeof(ctrl->orig_profile_idx), "%s", active_idx);
              ctrl->captured_profile_mode = 1;
            }
            if (no_thrash && active_idx[0] != '\0' && strcmp(active_idx, want_idx) == 0) {
              applied |= MF_POWER_APPLIED_PROFILE_MODE;
            } else if (dry_run) {
              applied |= MF_POWER_APPLIED_PROFILE_MODE;
            } else if (write_knob_locked(ctrl, p, want_idx, "profile-mode", true, resolved.flags,
                                         &applied, &degraded) == 0) {
              ctrl->did_mutate_profile_mode = 1;
              applied |= MF_POWER_APPLIED_PROFILE_MODE;
            } else {
              degraded |= MF_POWER_DEGRADED_PROFILE_UNSUPPORTED;
            }
          } else {
            degraded |= MF_POWER_DEGRADED_PROFILE_UNSUPPORTED;
          }
        } else {
          degraded |= MF_POWER_DEGRADED_PROFILE_UNSUPPORTED;
        }
      }

      /* Step C2: pp_dpm_sclk discrete frequency mask (skip when continuous OD cap already governs SCLK). */
      if (!used_od_knob && (resolved.sclk_min_mhz > 0U || resolved.sclk_max_mhz > 0U)) {
        join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_sclk");
        if (read_text_file(p, buf, sizeof(buf)) == 0) {
          uint32_t lvls[MF_POWER_MAX_DPM_LEVELS];
          char active_mask[64];
          uint32_t cnt =
              parse_dpm_clock_table(buf, lvls, NULL, active_mask, sizeof(active_mask));
          if (cnt == 0U && ctrl->caps.dpm_sclk_level_count > 0U) {
            cnt = ctrl->caps.dpm_sclk_level_count;
            memcpy(lvls, ctrl->caps.dpm_sclk_levels_mhz, cnt * sizeof(uint32_t));
          }
          if (!ctrl->captured_sclk && active_mask[0] != '\0') {
            snprintf(ctrl->orig_sclk_mask, sizeof(ctrl->orig_sclk_mask), "%s", active_mask);
            ctrl->captured_sclk = 1;
          }
          char want_mask[64];
          if (build_dpm_mask(lvls, cnt, resolved.sclk_min_mhz, resolved.sclk_max_mhz, want_mask,
                             sizeof(want_mask)) > 0) {
            if (no_thrash && ctrl->last_written_sclk_mask[0] != '\0' &&
                strcmp(ctrl->last_written_sclk_mask, want_mask) == 0) {
              applied |= MF_POWER_APPLIED_SCLK_MASK;
            } else if (dry_run) {
              applied |= MF_POWER_APPLIED_SCLK_MASK;
            } else if (write_knob_locked(ctrl, p, want_mask, "sclk-mask", true, resolved.flags,
                                         &applied, &degraded) == 0) {
              ctrl->did_mutate_sclk = 1;
              snprintf(ctrl->last_written_sclk_mask, sizeof(ctrl->last_written_sclk_mask), "%s",
                       want_mask);
              applied |= MF_POWER_APPLIED_SCLK_MASK;
            } else {
              degraded |= MF_POWER_DEGRADED_SCLK_UNSUPPORTED;
              if (strict_sysfs) {
                strict_failure = 1;
              }
            }
          }
        } else {
          degraded |= MF_POWER_DEGRADED_SCLK_UNSUPPORTED;
        }
      }

      /* Step C3: pp_dpm_mclk bandwidth protection (937 MHz floor on 0x1002:0x1900). */
      if ((resolved.flags & MF_POWER_FLAG_LOCK_MCLK_HIGH) != 0U && resolved.mclk_min_mhz > 0U) {
        join_path(p, sizeof(p), ctrl->device_dir, "pp_dpm_mclk");
        if (read_text_file(p, buf, sizeof(buf)) == 0) {
          uint32_t lvls[MF_POWER_MAX_DPM_LEVELS];
          char active_mask[64];
          uint32_t cnt =
              parse_dpm_clock_table(buf, lvls, NULL, active_mask, sizeof(active_mask));
          if (cnt == 0U && ctrl->caps.dpm_mclk_level_count > 0U) {
            cnt = ctrl->caps.dpm_mclk_level_count;
            memcpy(lvls, ctrl->caps.dpm_mclk_levels_mhz, cnt * sizeof(uint32_t));
          }
          if (!ctrl->captured_mclk && active_mask[0] != '\0') {
            snprintf(ctrl->orig_mclk_mask, sizeof(ctrl->orig_mclk_mask), "%s", active_mask);
            ctrl->captured_mclk = 1;
          }
          char want_mask[64];
          if (build_dpm_mask(lvls, cnt, resolved.mclk_min_mhz, 0U, want_mask, sizeof(want_mask)) >
              0) {
            if (no_thrash && ctrl->last_written_mclk_mask[0] != '\0' &&
                strcmp(ctrl->last_written_mclk_mask, want_mask) == 0) {
              applied |= MF_POWER_APPLIED_MCLK_MASK;
            } else if (dry_run) {
              applied |= MF_POWER_APPLIED_MCLK_MASK;
            } else if (write_knob_locked(ctrl, p, want_mask, "mclk-mask", true, resolved.flags,
                                         &applied, &degraded) == 0) {
              ctrl->did_mutate_mclk = 1;
              snprintf(ctrl->last_written_mclk_mask, sizeof(ctrl->last_written_mclk_mask), "%s",
                       want_mask);
              applied |= MF_POWER_APPLIED_MCLK_MASK;
            } else {
              degraded |= MF_POWER_DEGRADED_MCLK_UNSUPPORTED;
            }
          }
        } else {
          degraded |= MF_POWER_DEGRADED_MCLK_UNSUPPORTED;
        }
      }
    }

    /* Step D: Opt-in ACPI platform_profile actuator (controls APU STAPM/PPT wall). */
    if ((resolved.flags & MF_POWER_FLAG_ALLOW_PLATFORM_PROFILE) != 0U &&
        resolved.acpi_platform_profile != MF_POWER_ACPI_PROFILE_UNCHANGED) {
      const char* want_acpi = acpi_profile_to_str(resolved.acpi_platform_profile);
      if (want_acpi != NULL && path_exists(ctrl->acpi_profile_path) &&
          acpi_choice_supported(ctrl->acpi_choices_path, want_acpi)) {
        char cur_acpi[64];
        if (read_text_file(ctrl->acpi_profile_path, cur_acpi, sizeof(cur_acpi)) == 0) {
          trim_ws(cur_acpi);
          if (!ctrl->captured_acpi) {
            snprintf(ctrl->orig_acpi_profile, sizeof(ctrl->orig_acpi_profile), "%s", cur_acpi);
            ctrl->captured_acpi = 1;
          }
          if (no_thrash && strcmp(cur_acpi, want_acpi) == 0) {
            applied |= MF_POWER_APPLIED_PLATFORM_PROFILE;
          } else if (dry_run) {
            applied |= MF_POWER_APPLIED_PLATFORM_PROFILE;
          } else if (write_knob_locked(ctrl, ctrl->acpi_profile_path, want_acpi, "acpi-profile",
                                       false, resolved.flags, &applied, &degraded) == 0) {
            ctrl->did_mutate_acpi = 1;
            applied |= MF_POWER_APPLIED_PLATFORM_PROFILE;
          } else {
            degraded |= MF_POWER_DEGRADED_PLATFORM_PROFILE_PERM;
            if (strict_sysfs) {
              strict_failure = 1;
            }
          }
        } else {
          degraded |= MF_POWER_DEGRADED_PLATFORM_PROFILE_PERM;
        }
      } else {
        degraded |= MF_POWER_DEGRADED_PLATFORM_PROFILE_PERM;
      }
    }
  }

  ctrl->active_policy = resolved;
  ctrl->last_applied_mask = applied;
  ctrl->last_degraded_mask = degraded;

  if (out_telemetry != NULL && out_telemetry->struct_size >= sizeof(mf_power_telemetry_v1)) {
    populate_telemetry_locked(ctrl, out_telemetry);
  }

  pthread_mutex_unlock(&ctrl->mutex);
  return strict_failure ? MF_BACKEND_UNSUPPORTED : MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_read_telemetry(mf_amd_power_controller_t* ctrl,
                                                 mf_power_telemetry_v1* out_telemetry) {
  if (ctrl == NULL || out_telemetry == NULL ||
      out_telemetry->struct_size < sizeof(mf_power_telemetry_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ctrl->mutex);
  populate_telemetry_locked(ctrl, out_telemetry);
  pthread_mutex_unlock(&ctrl->mutex);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_amd_power_restore(mf_amd_power_controller_t* ctrl) {
  if (ctrl == NULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ctrl->mutex);
  const mf_backend_status_v1 st = restore_locked(ctrl);
  (void)mf_amd_power_resolve_preset(&ctrl->caps, MF_POWER_MODE_AUTO, MF_POWER_EFF_TIER_AUTO,
                                    ctrl->selector.is_kfd_backend, &ctrl->active_policy);
  ctrl->last_applied_mask = 0ULL;
  ctrl->last_degraded_mask = 0ULL;
  pthread_mutex_unlock(&ctrl->mutex);
  return st;
}

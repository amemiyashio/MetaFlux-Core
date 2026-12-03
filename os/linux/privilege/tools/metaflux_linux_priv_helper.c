#define _POSIX_C_SOURCE 200809L

/*
 * metaflux-linux-priv-helper: razor-thin, pure C17, libc-only Linux permission
 * helper for MetaFlux (zero hardware-policy business logic, zero shell exec).
 *
 * Exposes strictly 4 Linux OS privilege primitives:
 *   1. check                          Verify authorization & print euid
 *   2. write-sysfs <path> <v1> [v2]   Write validated value(s) to allowlisted Linux sysfs node
 *   3. grant-rules [--scope ...]      Atomically install udev/tmpfiles/sudoers/polkit rules
 *   4. revoke-rules                   Cleanly remove MetaFlux-managed permission rules
 *
 * Security invariants:
 *   - When geteuid() == 0, ALL path override flags are strictly rejected (exit 64).
 *   - Every write-sysfs path is canonicalized with realpath(), checked against a
 *     hardcoded kernel sysfs filename+prefix allowlist, and values are syntax-validated.
 *   - Sudoers files are syntax-checked with `visudo -cf` before atomic rename.
 */

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static const char* kUdevRuleName = "99-metaflux-linux-gpu.rules";
static const char* kLegacyUdevRuleName = "99-metaflux-amdgpu-power.rules";
static const char* kTmpfilesName = "metaflux-linux-priv.conf";
static const char* kLegacyTmpfilesName = "metaflux-power.conf";
static const char* kSudoersName = "metaflux-linux-priv";
static const char* kLegacySudoersName = "metaflux-power";
static const char* kPolkitName = "org.metaflux.linux-privilege.policy";
static const char* kLegacyPolkitName = "org.metaflux.power.policy";
static const char* kHelperName = "metaflux-linux-priv-helper";
static const char* kLegacyHelperName = "metaflux-power-helper";

static const char* kUdevRuleContent =
    "# Managed by MetaFlux (os/linux/privilege).\n"
    "# Grants group 'video' (and 'render' via ACL when available) write access to\n"
    "# DRM GPU power/clock sysfs nodes so unprivileged processes run direct-write\n"
    "# with zero runtime fork/exec overhead.\n"
    "ACTION==\"add|change\", SUBSYSTEM==\"drm\", KERNEL==\"card[0-9]*\", "
    "ATTRS{vendor}==\"0x1002\", "
    "RUN+=\"/bin/sh -c '"
    "for f in power_dpm_force_performance_level pp_dpm_sclk pp_dpm_mclk "
    "pp_od_clk_voltage pp_power_profile_mode; do "
    "[ -e /sys$devpath/device/$f ] && chgrp video /sys$devpath/device/$f && "
    "chmod 0664 /sys$devpath/device/$f && "
    "(command -v setfacl >/dev/null 2>&1 && setfacl -m g:render:rw /sys$devpath/device/$f || true); done; "
    "for h in /sys$devpath/device/hwmon/hwmon*/power1_cap; do "
    "[ -e $h ] && chgrp video $h && chmod 0664 $h && "
    "(command -v setfacl >/dev/null 2>&1 && setfacl -m g:render:rw $h || true); done'\"\n";

static const char* kAcpiTmpfilesContent =
    "# Managed by MetaFlux (os/linux/privilege).\n"
    "# Grants group 'video' write access to ACPI platform_profile.\n"
    "z /sys/firmware/acpi/platform_profile 0664 root video -\n";

static const char* kPolkitXmlTemplate =
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
    "<!DOCTYPE policyconfig PUBLIC\n"
    " \"-//freedesktop//DTD PolicyKit Policy Configuration 1.0//EN\"\n"
    " \"http://www.freedesktop.org/standards/PolicyKit/1/policyconfig.dtd\">\n"
    "<policyconfig>\n"
    "  <vendor>MetaFlux</vendor>\n"
    "  <vendor_url>https://github.com/MetaFlux-Core</vendor_url>\n"
    "  <action id=\"org.metaflux.linux-privilege.helper\">\n"
    "    <description>MetaFlux Linux hardware permission helper</description>\n"
    "    <message>Authentication is required to update Linux hardware permission or sysfs controls</message>\n"
    "    <defaults>\n"
    "      <allow_any>auth_admin</allow_any>\n"
    "      <allow_inactive>auth_admin</allow_inactive>\n"
    "      <allow_active>auth_admin_keep</allow_active>\n"
    "    </defaults>\n"
    "    <annotate key=\"org.freedesktop.policykit.exec.path\">%s</annotate>\n"
    "  </action>\n"
    "</policyconfig>\n";

typedef struct priv_roots_t {
  const char* sysfs_root;
  const char* udev_dir;
  const char* tmpfiles_dir;
  const char* sudoers_dir;
  const char* polkit_dir;
  const char* libexec_dir;
} priv_roots_t;

static int join_path(char* dst, size_t cap, const char* a, const char* b) {
  const int n = snprintf(dst, cap, "%s/%s", a, b);
  return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static void trim_ws(char* s) {
  size_t len = strlen(s);
  while (len > 0U && isspace((unsigned char)s[len - 1U])) {
    s[--len] = '\0';
  }
  size_t lead = 0U;
  while (s[lead] != '\0' && isspace((unsigned char)s[lead])) {
    ++lead;
  }
  if (lead > 0U) {
    memmove(s, s + lead, strlen(s + lead) + 1U);
  }
}

static int read_small_file(const char* path, char* out, size_t cap) {
  out[0] = '\0';
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return -errno;
  }
  size_t tot = 0U;
  while (tot + 1U < cap) {
    const ssize_t n = read(fd, out + tot, cap - 1U - tot);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int e = errno;
      close(fd);
      return -e;
    }
    if (n == 0) {
      break;
    }
    tot += (size_t)n;
  }
  close(fd);
  out[tot] = '\0';
  return 0;
}

static bool parse_u32_strict(const char* s, uint32_t* out) {
  if (s == NULL || s[0] == '\0' || !isdigit((unsigned char)s[0])) {
    return false;
  }
  char* end = NULL;
  errno = 0;
  const unsigned long v = strtoul(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v > UINT32_MAX) {
    return false;
  }
  *out = (uint32_t)v;
  return true;
}

static bool read_u32_file(const char* path, uint32_t* out) {
  char buf[64];
  if (read_small_file(path, buf, sizeof(buf)) != 0) {
    return false;
  }
  trim_ws(buf);
  char* end = NULL;
  errno = 0;
  const unsigned long v = strtoul(buf, &end, 0);
  if (errno != 0 || end == buf || *end != '\0' || v > UINT32_MAX) {
    return false;
  }
  *out = (uint32_t)v;
  return true;
}

static int write_sysfs_raw(const char* path, const char* value) {
  const int fd = open(path, O_WRONLY | O_TRUNC | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    return -errno;
  }
  const size_t len = strlen(value);
  const ssize_t w = write(fd, value, len);
  const int saved = errno;
  if (close(fd) != 0 && w == (ssize_t)len) {
    return -errno;
  }
  if (w != (ssize_t)len) {
    return saved != 0 ? -saved : -EIO;
  }
  return 0;
}

static bool validate_dpm_mask(const char* mask) {
  if (mask == NULL || mask[0] == '\0' || strlen(mask) > 48U) {
    return false;
  }
  const char* p = mask;
  uint32_t count = 0U;
  while (*p != '\0') {
    if (!isdigit((unsigned char)*p)) {
      return false;
    }
    uint32_t val = 0U;
    uint32_t digs = 0U;
    while (isdigit((unsigned char)*p)) {
      val = val * 10U + (uint32_t)(*p - '0');
      ++p;
      ++digs;
      if (digs > 2U || val >= 16U) {
        return false;
      }
    }
    if (++count > 16U) {
      return false;
    }
    if (*p == ' ') {
      ++p;
      if (*p == '\0') {
        return false;
      }
    } else if (*p != '\0') {
      return false;
    }
  }
  return count > 0U;
}

static bool validate_od_value(const char* val) {
  if (val == NULL || val[0] == '\0') {
    return false;
  }
  if (strcmp(val, "r") == 0 || strcmp(val, "c") == 0) {
    return true;
  }
  /* Allow strict "s <0..7> <300..4000>" command syntax only. */
  if (val[0] == 's' && val[1] == ' ' && isdigit((unsigned char)val[2]) && val[3] == ' ') {
    const uint32_t idx = (uint32_t)(val[2] - '0');
    uint32_t mhz = 0U;
    return idx <= 7U && parse_u32_strict(val + 4, &mhz) && mhz >= 300U && mhz <= 4000U;
  }
  return false;
}

static bool acpi_choice_supported(const char* dir_path, const char* want) {
  char choices[PATH_MAX];
  if (join_path(choices, sizeof(choices), dir_path, "platform_profile_choices") != 0) {
    return false;
  }
  char buf[256];
  if (read_small_file(choices, buf, sizeof(buf)) != 0) {
    return false;
  }
  const size_t wlen = strlen(want);
  const char* p = buf;
  while (*p != '\0') {
    while (*p != '\0' && isspace((unsigned char)*p)) {
      ++p;
    }
    const char* tok = p;
    while (*p != '\0' && !isspace((unsigned char)*p)) {
      ++p;
    }
    if ((size_t)(p - tok) == wlen && strncmp(tok, want, wlen) == 0) {
      return true;
    }
  }
  return false;
}

static bool parent_has_pci_gpu_vendor(const char* dir_path) {
  char vpath[PATH_MAX];
  uint32_t vendor = 0U;
  if (join_path(vpath, sizeof(vpath), dir_path, "vendor") == 0 && read_u32_file(vpath, &vendor)) {
    /* Allow known GPU PCI vendors (AMD 0x1002, Intel 0x8086, NVIDIA 0x10de). */
    return vendor == 0x1002U || vendor == 0x8086U || vendor == 0x10deU;
  }
  return false;
}

/* Narrow Linux sysfs allowlist validator & executor. */
static int handle_write_sysfs(const priv_roots_t* roots, const char* raw_path, const char* v1,
                              const char* v2) {
  if (raw_path == NULL || raw_path[0] != '/' || strstr(raw_path, "..") != NULL || v1 == NULL) {
    return 64;
  }

  char root_real[PATH_MAX];
  char target_real[PATH_MAX];
  if (realpath(roots->sysfs_root, root_real) == NULL || realpath(raw_path, target_real) == NULL) {
    return 1;
  }
  const size_t rlen = strlen(root_real);
  if (strncmp(target_real, root_real, rlen) != 0 || target_real[rlen] != '/') {
    fprintf(stderr, "metaflux-linux-priv-helper: path escapes sysfs root\n");
    return 64;
  }

  const char* slash = strrchr(target_real, '/');
  if (slash == NULL || slash == target_real) {
    return 64;
  }
  const char* base = slash + 1;
  char dir_path[PATH_MAX];
  const size_t dlen = (size_t)(slash - target_real);
  if (dlen >= sizeof(dir_path)) {
    return 64;
  }
  memcpy(dir_path, target_real, dlen);
  dir_path[dlen] = '\0';

  const bool is_real_sysfs = (strcmp(root_real, "/sys") == 0);

  /* Case 1: ACPI platform_profile (strict exact path). */
  if (strcmp(base, "platform_profile") == 0) {
    char expected[PATH_MAX];
    if (snprintf(expected, sizeof(expected), "%s/firmware/acpi/platform_profile", root_real) <= 0 ||
        strcmp(target_real, expected) != 0 || v2 != NULL) {
      return 64;
    }
    if ((strcmp(v1, "low-power") != 0 && strcmp(v1, "balanced") != 0 &&
         strcmp(v1, "performance") != 0) ||
        !acpi_choice_supported(dir_path, v1)) {
      return 64;
    }
    return write_sysfs_raw(target_real, v1) == 0 ? 0 : 1;
  }

  /* All remaining allowlisted nodes must live under /sys/devices/ on a real host. */
  if (is_real_sysfs && strncmp(target_real, "/sys/devices/", 13) != 0) {
    return 64;
  }

  /* Case 2: hwmon power1_cap (clamped strictly to sibling hardware min/max). */
  if (strcmp(base, "power1_cap") == 0) {
    if (v2 != NULL) {
      return 64;
    }
    uint32_t uw = 0U;
    if (!parse_u32_strict(v1, &uw) || uw < 5000000U || uw > 400000000U) {
      return 64;
    }
    /* Verify hwmon directory sits under a real PCI GPU device (<dev>/hwmon/hwmonN). */
    const char* hw_slash = strrchr(dir_path, '/');
    if (hw_slash == NULL || strncmp(hw_slash + 1, "hwmon", 5) != 0) {
      return 64;
    }
    char parent_hw[PATH_MAX];
    const size_t ph_len = (size_t)(hw_slash - dir_path);
    memcpy(parent_hw, dir_path, ph_len);
    parent_hw[ph_len] = '\0';
    const char* dev_slash = strrchr(parent_hw, '/');
    if (dev_slash == NULL || strcmp(dev_slash + 1, "hwmon") != 0) {
      return 64;
    }
    char dev_dir[PATH_MAX];
    const size_t dd_len = (size_t)(dev_slash - parent_hw);
    memcpy(dev_dir, parent_hw, dd_len);
    dev_dir[dd_len] = '\0';
    if (!parent_has_pci_gpu_vendor(dev_dir)) {
      return 64;
    }
    char pmin[PATH_MAX], pmax[PATH_MAX];
    uint32_t hw_min = 0U, hw_max = 0U;
    if (join_path(pmin, sizeof(pmin), dir_path, "power1_cap_min") == 0 &&
        read_u32_file(pmin, &hw_min) && hw_min > 0U && uw < hw_min) {
      uw = hw_min;
    }
    if (join_path(pmax, sizeof(pmax), dir_path, "power1_cap_max") == 0 &&
        read_u32_file(pmax, &hw_max) && hw_max > 0U && uw > hw_max) {
      uw = hw_max;
    }
    char num[32];
    snprintf(num, sizeof(num), "%u", uw);
    return write_sysfs_raw(target_real, num) == 0 ? 0 : 1;
  }

  /* Case 3: PCI GPU device sysfs attributes (require sibling PCI GPU vendor file). */
  if (!parent_has_pci_gpu_vendor(dir_path)) {
    return 64;
  }

  if (strcmp(base, "power_dpm_force_performance_level") == 0) {
    if (v2 != NULL ||
        (strcmp(v1, "auto") != 0 && strcmp(v1, "low") != 0 && strcmp(v1, "high") != 0 &&
         strcmp(v1, "manual") != 0 && strcmp(v1, "profile_standard") != 0 &&
         strcmp(v1, "profile_peak") != 0)) {
      return 64;
    }
    return write_sysfs_raw(target_real, v1) == 0 ? 0 : 1;
  }

  if (strcmp(base, "pp_dpm_sclk") == 0 || strcmp(base, "pp_dpm_mclk") == 0) {
    if (v2 != NULL || !validate_dpm_mask(v1)) {
      return 64;
    }
    return write_sysfs_raw(target_real, v1) == 0 ? 0 : 1;
  }

  if (strcmp(base, "pp_power_profile_mode") == 0) {
    uint32_t idx = 0U;
    if (v2 != NULL || !parse_u32_strict(v1, &idx) || idx > 15U) {
      return 64;
    }
    char num[16];
    snprintf(num, sizeof(num), "%u", idx);
    return write_sysfs_raw(target_real, num) == 0 ? 0 : 1;
  }

  if (strcmp(base, "pp_od_clk_voltage") == 0) {
    if (!validate_od_value(v1) || (v2 != NULL && !validate_od_value(v2))) {
      return 64;
    }
    if (write_sysfs_raw(target_real, v1) != 0) {
      return 1;
    }
    if (v2 != NULL && write_sysfs_raw(target_real, v2) != 0) {
      return 1;
    }
    return 0;
  }

  fprintf(stderr, "metaflux-linux-priv-helper: sysfs node '%s' is not allowlisted\n", base);
  return 64;
}

static int run_fixed_exec(const char* exe, char* const argv[]) {
  if (access(exe, X_OK) != 0) {
    return -ENOENT;
  }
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
  return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -EIO;
}

static int atomic_write_file(const char* dir, const char* filename, const char* content,
                             mode_t mode) {
  char final_path[PATH_MAX], tmp_path[PATH_MAX];
  if (join_path(final_path, sizeof(final_path), dir, filename) != 0) {
    return -ENAMETOOLONG;
  }
  const int n = snprintf(tmp_path, sizeof(tmp_path), "%s/.%s.tmp.%ld", dir, filename, (long)getpid());
  if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
    return -ENAMETOOLONG;
  }
  const int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
  if (fd < 0) {
    return -errno;
  }
  const size_t len = strlen(content);
  size_t off = 0U;
  while (off < len) {
    const ssize_t w = write(fd, content + off, len - off);
    if (w < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int e = errno;
      close(fd);
      unlink(tmp_path);
      return -e;
    }
    off += (size_t)w;
  }
  (void)fchmod(fd, mode);
  (void)fsync(fd);
  if (close(fd) != 0 || rename(tmp_path, final_path) != 0) {
    const int e = errno;
    unlink(tmp_path);
    return -e;
  }
  return 0;
}

static int copy_exec_atomic(const char* src_path, const char* dst_dir, const char* dst_name) {
  char src_real[PATH_MAX], dst_final[PATH_MAX], dst_tmp[PATH_MAX];
  if (realpath(src_path, src_real) == NULL ||
      join_path(dst_final, sizeof(dst_final), dst_dir, dst_name) != 0) {
    return -errno;
  }
  if (strcmp(src_real, dst_final) == 0) {
    return 0;
  }
  const int n = snprintf(dst_tmp, sizeof(dst_tmp), "%s/.%s.tmp.%ld", dst_dir, dst_name, (long)getpid());
  if (n <= 0 || (size_t)n >= sizeof(dst_tmp)) {
    return -ENAMETOOLONG;
  }
  const int sfd = open(src_real, O_RDONLY | O_CLOEXEC);
  if (sfd < 0) {
    return -errno;
  }
  const int dfd = open(dst_tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0755);
  if (dfd < 0) {
    const int e = errno;
    close(sfd);
    return -e;
  }
  char buf[16384];
  for (;;) {
    const ssize_t r = read(sfd, buf, sizeof(buf));
    if (r < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int e = errno;
      close(sfd);
      close(dfd);
      unlink(dst_tmp);
      return -e;
    }
    if (r == 0) {
      break;
    }
    size_t off = 0U;
    while (off < (size_t)r) {
      const ssize_t w = write(dfd, buf + off, (size_t)r - off);
      if (w < 0) {
        if (errno == EINTR) {
          continue;
        }
        const int e = errno;
        close(sfd);
        close(dfd);
        unlink(dst_tmp);
        return -e;
      }
      off += (size_t)w;
    }
  }
  close(sfd);
  (void)fchmod(dfd, 0755);
  if (close(dfd) != 0 || rename(dst_tmp, dst_final) != 0) {
    const int e = errno;
    unlink(dst_tmp);
    return -e;
  }
  return 0;
}

static void reload_linux_rules_if_root(const char* tmpfiles_path) {
  if (geteuid() != 0) {
    return;
  }
  const char* udevadm = access("/usr/bin/udevadm", X_OK) == 0 ? "/usr/bin/udevadm" : "/sbin/udevadm";
  if (access(udevadm, X_OK) == 0) {
    char* a1[] = {(char*)"udevadm", (char*)"control", (char*)"--reload-rules", NULL};
    char* a2[] = {(char*)"udevadm", (char*)"trigger", (char*)"--subsystem-match=drm", NULL};
    char* a3[] = {(char*)"udevadm", (char*)"settle", (char*)"--timeout=3", NULL};
    (void)run_fixed_exec(udevadm, a1);
    (void)run_fixed_exec(udevadm, a2);
    (void)run_fixed_exec(udevadm, a3);
  }
  if (tmpfiles_path != NULL && tmpfiles_path[0] != '\0') {
    const char* stmp = access("/usr/bin/systemd-tmpfiles", X_OK) == 0 ? "/usr/bin/systemd-tmpfiles"
                                                                      : "/bin/systemd-tmpfiles";
    if (access(stmp, X_OK) == 0) {
      char* a4[] = {(char*)"systemd-tmpfiles", (char*)"--create", (char*)tmpfiles_path, NULL};
      (void)run_fixed_exec(stmp, a4);
    }
  }
}

static int handle_grant_rules(const priv_roots_t* roots, bool is_root, int argc, char** argv) {
  const char* scope = "all";
  const char* helper_src = NULL;
  for (int i = 0; i < argc; ++i) {
    if (strcmp(argv[i], "--scope") == 0 && i + 1 < argc) {
      scope = argv[++i];
    } else if (strcmp(argv[i], "--helper-src") == 0 && i + 1 < argc) {
      helper_src = argv[++i];
    } else {
      return 64;
    }
  }
  const bool do_gpu = (strcmp(scope, "all") == 0 || strcmp(scope, "gpu") == 0 ||
                       strcmp(scope, "gpu+acpi") == 0 || strcmp(scope, "gpu+policy") == 0);
  const bool do_acpi = (strcmp(scope, "all") == 0 || strcmp(scope, "gpu+acpi") == 0);
  const bool do_policy = (strcmp(scope, "all") == 0 || strcmp(scope, "gpu+policy") == 0);
  if (!do_gpu && !do_acpi && !do_policy) {
    return 64;
  }

  char p[PATH_MAX];
  if (do_gpu) {
    if (atomic_write_file(roots->udev_dir, kUdevRuleName, kUdevRuleContent, 0644) != 0) {
      return 1;
    }
    if (join_path(p, sizeof(p), roots->udev_dir, kLegacyUdevRuleName) == 0) {
      (void)unlink(p);
    }
  }

  char tmpfiles_full[PATH_MAX];
  tmpfiles_full[0] = '\0';
  if (do_acpi) {
    if (atomic_write_file(roots->tmpfiles_dir, kTmpfilesName, kAcpiTmpfilesContent, 0644) != 0) {
      return 1;
    }
    if (join_path(p, sizeof(p), roots->tmpfiles_dir, kLegacyTmpfilesName) == 0) {
      (void)unlink(p);
    }
    (void)join_path(tmpfiles_full, sizeof(tmpfiles_full), roots->tmpfiles_dir, kTmpfilesName);
  }

  if (do_policy) {
    if (helper_src != NULL) {
      if (copy_exec_atomic(helper_src, roots->libexec_dir, kHelperName) != 0) {
        return 1;
      }
    }
    char installed_helper[PATH_MAX];
    if (join_path(installed_helper, sizeof(installed_helper), roots->libexec_dir, kHelperName) !=
        0) {
      return 1;
    }
    char sudoers_buf[1024];
    const int sn = snprintf(
        sudoers_buf, sizeof(sudoers_buf),
        "# Managed by MetaFlux (os/linux/privilege).\n"
        "# Narrow passwordless allowlist for Linux sysfs & permission helper.\n"
        "%%video ALL=(root) NOPASSWD: %s\n"
        "%%render ALL=(root) NOPASSWD: %s\n"
        "%%metaflux ALL=(root) NOPASSWD: %s\n",
        installed_helper, installed_helper, installed_helper);
    if (sn <= 0 || (size_t)sn >= sizeof(sudoers_buf)) {
      return 1;
    }
    if (atomic_write_file(roots->sudoers_dir, ".metaflux-linux-priv.staged", sudoers_buf, 0440) !=
        0) {
      return 1;
    }
    char staged_path[PATH_MAX], final_sudoers[PATH_MAX];
    (void)join_path(staged_path, sizeof(staged_path), roots->sudoers_dir,
                    ".metaflux-linux-priv.staged");
    (void)join_path(final_sudoers, sizeof(final_sudoers), roots->sudoers_dir, kSudoersName);
    if (is_root) {
      const char* visudo = access("/usr/sbin/visudo", X_OK) == 0 ? "/usr/sbin/visudo"
                                                                 : "/usr/bin/visudo";
      if (access(visudo, X_OK) == 0) {
        char* av[] = {(char*)"visudo", (char*)"-cf", staged_path, NULL};
        if (run_fixed_exec(visudo, av) != 0) {
          unlink(staged_path);
          return 1;
        }
      }
    }
    if (rename(staged_path, final_sudoers) != 0) {
      unlink(staged_path);
      return 1;
    }
    if (join_path(p, sizeof(p), roots->sudoers_dir, kLegacySudoersName) == 0) {
      (void)unlink(p);
    }

    char polkit_xml[2048];
    const int pn = snprintf(polkit_xml, sizeof(polkit_xml), kPolkitXmlTemplate, installed_helper);
    struct stat pst;
    if (pn > 0 && (size_t)pn < sizeof(polkit_xml) && stat(roots->polkit_dir, &pst) == 0 &&
        S_ISDIR(pst.st_mode)) {
      (void)atomic_write_file(roots->polkit_dir, kPolkitName, polkit_xml, 0644);
      if (join_path(p, sizeof(p), roots->polkit_dir, kLegacyPolkitName) == 0) {
        (void)unlink(p);
      }
    }
    if (join_path(p, sizeof(p), roots->libexec_dir, kLegacyHelperName) == 0) {
      (void)unlink(p);
    }
  }

  reload_linux_rules_if_root(tmpfiles_full);
  printf("granted scope=%s\n", scope);
  return 0;
}

static int handle_revoke_rules(const priv_roots_t* roots) {
  const struct {
    const char* dir;
    const char* name;
  } files[] = {
      {roots->udev_dir, kUdevRuleName},
      {roots->udev_dir, kLegacyUdevRuleName},
      {roots->tmpfiles_dir, kTmpfilesName},
      {roots->tmpfiles_dir, kLegacyTmpfilesName},
      {roots->sudoers_dir, kSudoersName},
      {roots->sudoers_dir, kLegacySudoersName},
      {roots->polkit_dir, kPolkitName},
      {roots->polkit_dir, kLegacyPolkitName},
  };
  char p[PATH_MAX];
  for (size_t i = 0U; i < sizeof(files) / sizeof(files[0]); ++i) {
    if (join_path(p, sizeof(p), files[i].dir, files[i].name) == 0) {
      (void)unlink(p);
    }
  }
  reload_linux_rules_if_root(NULL);
  printf("revoked metaflux linux privilege rules\n");
  return 0;
}

int main(int argc, char** argv) {
  priv_roots_t roots = {
      .sysfs_root = "/sys",
      .udev_dir = "/etc/udev/rules.d",
      .tmpfiles_dir = "/etc/tmpfiles.d",
      .sudoers_dir = "/etc/sudoers.d",
      .polkit_dir = "/usr/share/polkit-1/actions",
      .libexec_dir = "/usr/local/libexec",
  };
  const bool is_root = (geteuid() == 0);
  int i = 1;
  while (i < argc && strncmp(argv[i], "--", 2) == 0) {
    if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      printf("usage: metaflux-linux-priv-helper <check|write-sysfs|grant-rules|revoke-rules>\n");
      return 0;
    }
    if (is_root) {
      fprintf(stderr, "metaflux-linux-priv-helper: path overrides forbidden as root\n");
      return 64;
    }
    if (i + 1 >= argc) {
      return 64;
    }
    const char* opt = argv[i];
    const char* val = argv[i + 1];
    if (strcmp(opt, "--sysfs-root") == 0) {
      roots.sysfs_root = val;
    } else if (strcmp(opt, "--udev-dir") == 0) {
      roots.udev_dir = val;
    } else if (strcmp(opt, "--tmpfiles-dir") == 0) {
      roots.tmpfiles_dir = val;
    } else if (strcmp(opt, "--sudoers-dir") == 0) {
      roots.sudoers_dir = val;
    } else if (strcmp(opt, "--polkit-dir") == 0) {
      roots.polkit_dir = val;
    } else if (strcmp(opt, "--libexec-dir") == 0) {
      roots.libexec_dir = val;
    } else {
      return 64;
    }
    i += 2;
  }

  if (i >= argc) {
    return 64;
  }
  const char* action = argv[i++];

  if (strcmp(action, "check") == 0) {
    printf("ok euid=%u\n", (unsigned)geteuid());
    return 0;
  }
  if (strcmp(action, "write-sysfs") == 0) {
    if (i + 1 >= argc || i + 3 < argc) {
      return 64;
    }
    const char* path = argv[i];
    const char* v1 = argv[i + 1];
    const char* v2 = (i + 2 < argc) ? argv[i + 2] : NULL;
    return handle_write_sysfs(&roots, path, v1, v2);
  }
  if (strcmp(action, "grant-rules") == 0) {
    return handle_grant_rules(&roots, is_root, argc - i, argv + i);
  }
  if (strcmp(action, "revoke-rules") == 0) {
    return handle_revoke_rules(&roots);
  }
  return 64;
}

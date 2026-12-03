#define _POSIX_C_SOURCE 200809L

/*
 * metaflux-power-helper: narrow-allowlist privileged executor for MetaFlux
 * AMD GPU power management (Option A + B).
 *
 * Security invariants:
 * - Pure C17 / POSIX libc only; zero system()/popen()/shell invocations.
 * - When running as root (geteuid() == 0), refuses any path override flags
 *   (--sysfs-root / --udev-dir / --tmpfiles-dir / --sudoers-dir / --polkit-dir /
 *   --libexec-dir) so unprivileged callers cannot redirect root writes.
 * - Validates every DRM/PCI target via realpath() under /sys/devices/ and
 *   verifies PCI vendor == 0x1002 (AMD) before touching any hardware node.
 * - Strictly validates every DPM level, SCLK/MCLK mask, OD MHz range,
 *   PPT hardware clamp, and ACPI platform_profile choice.
 */

#include <ctype.h>
#include <dirent.h>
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

static const char* kDefaultSysfsRoot = "/sys";
static const char* kDefaultUdevDir = "/etc/udev/rules.d";
static const char* kDefaultTmpfilesDir = "/etc/tmpfiles.d";
static const char* kDefaultSudoersDir = "/etc/sudoers.d";
static const char* kDefaultPolkitDir = "/usr/share/polkit-1/actions";
static const char* kDefaultLibexecDir = "/usr/local/libexec";

static const char* kUdevRuleFilename = "99-metaflux-amdgpu-power.rules";
static const char* kTmpfilesFilename = "metaflux-power.conf";
static const char* kSudoersFilename = "metaflux-power";
static const char* kPolkitFilename = "org.metaflux.power.policy";
static const char* kHelperBinaryName = "metaflux-power-helper";

static const char* kCanonicalUdevRuleContent =
    "# Managed by MetaFlux (metaflux-power-helper).\n"
    "# Grants group 'video' (and 'render' via ACL when available) write access to\n"
    "# AMD GPU (vendor 0x1002) DPM/OD/PPT sysfs knobs (including Radeon 780M\n"
    "# 0x1002:0x1900 / 0x1002:0x15bf) so unprivileged MetaFlux processes can run\n"
    "# efficiency/performance modes directly without runtime fork/exec overhead.\n"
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

static const char* kCanonicalAcpiTmpfilesContent =
    "# Managed by MetaFlux (metaflux-power-helper).\n"
    "# Opt-in ACPI platform_profile write access for group 'video'/'render' so MetaFlux\n"
    "# can switch APU STAPM/PPT power envelope (low-power/balanced/performance)\n"
    "# and restore the original state on exit.\n"
    "z /sys/firmware/acpi/platform_profile 0664 root video -\n";

static const char* kCanonicalPolkitPolicyContent =
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
    "<!DOCTYPE policyconfig PUBLIC\n"
    " \"-//freedesktop//DTD PolicyKit Policy Configuration 1.0//EN\"\n"
    " \"http://www.freedesktop.org/standards/PolicyKit/1/policyconfig.dtd\">\n"
    "<policyconfig>\n"
    "  <vendor>MetaFlux</vendor>\n"
    "  <vendor_url>https://github.com/MetaFlux-Core</vendor_url>\n"
    "  <action id=\"org.metaflux.power.helper\">\n"
    "    <description>Apply MetaFlux AMD GPU power mode</description>\n"
    "    <message>Authentication is required to configure AMD GPU power settings</message>\n"
    "    <defaults>\n"
    "      <allow_any>auth_admin</allow_any>\n"
    "      <allow_inactive>auth_admin</allow_inactive>\n"
    "      <allow_active>auth_admin_keep</allow_active>\n"
    "    </defaults>\n"
    "    <annotate key=\"org.freedesktop.policykit.exec.path\">%s</annotate>\n"
    "  </action>\n"
    "</policyconfig>\n";

typedef struct helper_paths_t {
  const char* sysfs_root;
  const char* udev_dir;
  const char* tmpfiles_dir;
  const char* sudoers_dir;
  const char* polkit_dir;
  const char* libexec_dir;
} helper_paths_t;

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
    memmove(s, s + lead, strlen(s + lead) + 1U);
  }
}

static int join_path(char* dst, size_t cap, const char* a, const char* b) {
  const int n = snprintf(dst, cap, "%s/%s", a, b);
  return (n > 0 && (size_t)n < cap) ? 0 : -1;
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
      const int e = errno;
      close(fd);
      return -e;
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

static int write_sysfs_file(const char* path, const char* value) {
  if (path == NULL || value == NULL) {
    return -EINVAL;
  }
  const int fd = open(path, O_WRONLY | O_TRUNC | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    return -errno;
  }
  const size_t len = strlen(value);
  const ssize_t written = write(fd, value, len);
  const int saved = errno;
  if (close(fd) != 0 && written == (ssize_t)len) {
    return -errno;
  }
  if (written != (ssize_t)len) {
    return saved != 0 ? -saved : -EIO;
  }
  return 0;
}

static int read_u32_file(const char* path, uint32_t* out) {
  char buf[64];
  if (read_text_file(path, buf, sizeof(buf)) != 0) {
    return -1;
  }
  trim_ws(buf);
  if (buf[0] == '\0') {
    return -1;
  }
  char* end = NULL;
  errno = 0;
  const unsigned long v = strtoul(buf, &end, 0);
  if (errno != 0 || end == buf || *end != '\0' || v > UINT32_MAX) {
    return -1;
  }
  *out = (uint32_t)v;
  return 0;
}

static bool parse_strict_u32(const char* s, uint32_t* out) {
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

static bool is_valid_pci_bdf(const char* s) {
  /* Strict DDDD:BB:DD.F lowercase/uppercase hex check (length 12). */
  if (s == NULL || strlen(s) != 12U) {
    return false;
  }
  const int hex_pos[] = {0, 1, 2, 3, 5, 6, 8, 9, 11};
  for (size_t i = 0U; i < sizeof(hex_pos) / sizeof(hex_pos[0]); ++i) {
    if (!isxdigit((unsigned char)s[hex_pos[i]])) {
      return false;
    }
  }
  return s[4] == ':' && s[7] == ':' && s[10] == '.';
}

/* Resolve and validate an AMD GPU sysfs device directory from a strict target token:
 *   - renderD<128..255>
 *   - card<0..63>
 *   - <DDDD:BB:DD.F>
 * Confirms realpath stays inside <sysfs_root> (and /sys/devices/ for real /sys)
 * and confirms vendor == 0x1002. */
static int resolve_amd_device_dir(const char* sysfs_root, const char* target,
                                  char out_dir[PATH_MAX], uint32_t* out_device_id) {
  if (sysfs_root == NULL || target == NULL || target[0] == '\0' || strchr(target, '/') != NULL ||
      strstr(target, "..") != NULL) {
    return -EINVAL;
  }

  char cand[PATH_MAX];
  if (strncmp(target, "renderD", 7) == 0) {
    uint32_t minor = 0U;
    if (!parse_strict_u32(target + 7, &minor) || minor < 128U || minor > 255U) {
      return -EINVAL;
    }
    const int n = snprintf(cand, sizeof(cand), "%s/class/drm/renderD%u/device", sysfs_root, minor);
    if (n <= 0 || (size_t)n >= sizeof(cand)) {
      return -ENAMETOOLONG;
    }
  } else if (strncmp(target, "card", 4) == 0) {
    uint32_t idx = 0U;
    if (!parse_strict_u32(target + 4, &idx) || idx > 63U) {
      return -EINVAL;
    }
    const int n = snprintf(cand, sizeof(cand), "%s/class/drm/card%u/device", sysfs_root, idx);
    if (n <= 0 || (size_t)n >= sizeof(cand)) {
      return -ENAMETOOLONG;
    }
  } else if (is_valid_pci_bdf(target)) {
    const int n = snprintf(cand, sizeof(cand), "%s/bus/pci/devices/%s", sysfs_root, target);
    if (n <= 0 || (size_t)n >= sizeof(cand)) {
      return -ENAMETOOLONG;
    }
  } else {
    return -EINVAL;
  }

  char root_real[PATH_MAX];
  if (realpath(sysfs_root, root_real) == NULL) {
    return -errno;
  }
  if (realpath(cand, out_dir) == NULL) {
    return -errno;
  }

  const size_t rlen = strlen(root_real);
  if (strncmp(out_dir, root_real, rlen) != 0 || (out_dir[rlen] != '/' && out_dir[rlen] != '\0')) {
    return -EACCES;
  }
  if (strcmp(root_real, "/sys") == 0) {
    if (strncmp(out_dir, "/sys/devices/", 13) != 0) {
      return -EACCES;
    }
  }

  char vpath[PATH_MAX];
  if (join_path(vpath, sizeof(vpath), out_dir, "vendor") != 0) {
    return -ENAMETOOLONG;
  }
  uint32_t vendor = 0U;
  if (read_u32_file(vpath, &vendor) != 0 || vendor != 0x1002U) {
    return -EPERM;
  }
  if (out_device_id != NULL) {
    char dpath[PATH_MAX];
    uint32_t dev_id = 0U;
    if (join_path(dpath, sizeof(dpath), out_dir, "device") == 0 &&
        read_u32_file(dpath, &dev_id) == 0) {
      *out_device_id = dev_id;
    } else {
      *out_device_id = 0U;
    }
  }
  return 0;
}

static bool is_allowed_dpm_level(const char* lvl) {
  return strcmp(lvl, "auto") == 0 || strcmp(lvl, "low") == 0 || strcmp(lvl, "high") == 0 ||
         strcmp(lvl, "manual") == 0 || strcmp(lvl, "profile_standard") == 0 ||
         strcmp(lvl, "profile_peak") == 0;
}

static bool is_valid_dpm_mask(const char* mask) {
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
    uint32_t digits = 0U;
    while (isdigit((unsigned char)*p)) {
      val = val * 10U + (uint32_t)(*p - '0');
      ++p;
      ++digits;
      if (digits > 2U || val >= 16U) {
        return false;
      }
    }
    ++count;
    if (count > 16U) {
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

static bool find_hwmon_dir(const char* device_dir, char out[PATH_MAX]) {
  char base[PATH_MAX];
  if (join_path(base, sizeof(base), device_dir, "hwmon") != 0) {
    return false;
  }
  DIR* d = opendir(base);
  if (d == NULL) {
    return false;
  }
  struct dirent* ent = NULL;
  bool found = false;
  while ((ent = readdir(d)) != NULL) {
    if (strncmp(ent->d_name, "hwmon", 5) == 0 && isdigit((unsigned char)ent->d_name[5])) {
      if (join_path(out, PATH_MAX, base, ent->d_name) == 0) {
        found = true;
        break;
      }
    }
  }
  closedir(d);
  return found;
}

static bool acpi_choice_allowed(const char* choices_path, const char* want) {
  char buf[256];
  if (read_text_file(choices_path, buf, sizeof(buf)) != 0) {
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
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    return 0;
  }
  return -EIO;
}

static int atomic_write_file(const char* dir, const char* filename, const char* content,
                             mode_t mode) {
  char final_path[PATH_MAX];
  char tmp_path[PATH_MAX];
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
  if (fsync(fd) != 0) {
    /* Non-fatal on tmpfs/virtual filesystems, ignore EINVAL/EROFS. */
  }
  if (close(fd) != 0) {
    const int e = errno;
    unlink(tmp_path);
    return -e;
  }
  if (rename(tmp_path, final_path) != 0) {
    const int e = errno;
    unlink(tmp_path);
    return -e;
  }
  return 0;
}

static int copy_executable_atomic(const char* src_path, const char* dst_dir, const char* dst_name) {
  char src_real[PATH_MAX];
  if (realpath(src_path, src_real) == NULL) {
    return -errno;
  }
  struct stat st;
  if (stat(src_real, &st) != 0 || !S_ISREG(st.st_mode)) {
    return -EINVAL;
  }
  char dst_final[PATH_MAX];
  char dst_tmp[PATH_MAX];
  if (join_path(dst_final, sizeof(dst_final), dst_dir, dst_name) != 0) {
    return -ENAMETOOLONG;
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
  if (close(dfd) != 0) {
    const int e = errno;
    unlink(dst_tmp);
    return -e;
  }
  if (rename(dst_tmp, dst_final) != 0) {
    const int e = errno;
    unlink(dst_tmp);
    return -e;
  }
  return 0;
}

static void reload_udev_if_root(bool with_tmpfiles, const char* tmpfiles_file) {
  if (geteuid() != 0) {
    return;
  }
  const char* udevadm = access("/usr/bin/udevadm", X_OK) == 0 ? "/usr/bin/udevadm" : "/sbin/udevadm";
  if (access(udevadm, X_OK) == 0) {
    char* argv_reload[] = {(char*)"udevadm", (char*)"control", (char*)"--reload-rules", NULL};
    char* argv_trig_drm[] = {(char*)"udevadm", (char*)"trigger", (char*)"--subsystem-match=drm",
                             NULL};
    char* argv_settle[] = {(char*)"udevadm", (char*)"settle", (char*)"--timeout=3", NULL};
    (void)run_fixed_exec(udevadm, argv_reload);
    (void)run_fixed_exec(udevadm, argv_trig_drm);
    (void)run_fixed_exec(udevadm, argv_settle);
  }
  if (with_tmpfiles && tmpfiles_file != NULL) {
    const char* stmp = access("/usr/bin/systemd-tmpfiles", X_OK) == 0 ? "/usr/bin/systemd-tmpfiles"
                                                                      : "/bin/systemd-tmpfiles";
    if (access(stmp, X_OK) == 0) {
      char* argv_tmp[] = {(char*)"systemd-tmpfiles", (char*)"--create", (char*)tmpfiles_file, NULL};
      (void)run_fixed_exec(stmp, argv_tmp);
    }
  }
}

static void print_usage(void) {
  fprintf(stderr,
          "usage: metaflux-power-helper <action> [args...]\n"
          "actions:\n"
          "  probe <target>\n"
          "  dpm-set <target> <auto|low|high|manual|profile_standard|profile_peak>\n"
          "  sclk-mask <target> <space-separated-indices>\n"
          "  mclk-mask <target> <space-separated-indices>\n"
          "  profile-mode <target> <0..15>\n"
          "  od-sclk <target> <mhz|reset>\n"
          "  ppt-uw <target> <micro_watts>\n"
          "  acpi-profile <low-power|balanced|performance>\n"
          "  install-udev [--with-acpi-tmpfiles]\n"
          "  install-policy [--helper-src PATH]\n"
          "  uninstall\n");
}

int main(int argc, char** argv) {
  helper_paths_t paths;
  paths.sysfs_root = kDefaultSysfsRoot;
  paths.udev_dir = kDefaultUdevDir;
  paths.tmpfiles_dir = kDefaultTmpfilesDir;
  paths.sudoers_dir = kDefaultSudoersDir;
  paths.polkit_dir = kDefaultPolkitDir;
  paths.libexec_dir = kDefaultLibexecDir;

  const bool is_root = (geteuid() == 0);
  int i = 1;
  while (i < argc && strncmp(argv[i], "--", 2) == 0) {
    const char* opt = argv[i];
    if (strcmp(opt, "--help") == 0 || strcmp(opt, "-h") == 0) {
      print_usage();
      return 0;
    }
    if (is_root) {
      fprintf(stderr, "metaflux-power-helper: path overrides are forbidden when running as root\n");
      return 64;
    }
    if (i + 1 >= argc) {
      fprintf(stderr, "metaflux-power-helper: missing argument for %s\n", opt);
      return 64;
    }
    const char* val = argv[i + 1];
    if (strcmp(opt, "--sysfs-root") == 0) {
      paths.sysfs_root = val;
    } else if (strcmp(opt, "--udev-dir") == 0) {
      paths.udev_dir = val;
    } else if (strcmp(opt, "--tmpfiles-dir") == 0) {
      paths.tmpfiles_dir = val;
    } else if (strcmp(opt, "--sudoers-dir") == 0) {
      paths.sudoers_dir = val;
    } else if (strcmp(opt, "--polkit-dir") == 0) {
      paths.polkit_dir = val;
    } else if (strcmp(opt, "--libexec-dir") == 0) {
      paths.libexec_dir = val;
    } else {
      fprintf(stderr, "metaflux-power-helper: unknown option: %s\n", opt);
      return 64;
    }
    i += 2;
  }

  if (i >= argc) {
    print_usage();
    return 64;
  }

  const char* action = argv[i++];

  if (strcmp(action, "probe") == 0) {
    if (i >= argc) {
      return 64;
    }
    char dev_dir[PATH_MAX];
    uint32_t dev_id = 0U;
    const int rc = resolve_amd_device_dir(paths.sysfs_root, argv[i], dev_dir, &dev_id);
    if (rc != 0) {
      fprintf(stderr, "metaflux-power-helper: probe failed (%d)\n", rc);
      return 1;
    }
    printf("ok vendor=0x1002 device=0x%04x path=%s\n", dev_id, dev_dir);
    return 0;
  }

  if (strcmp(action, "dpm-set") == 0) {
    if (i + 1 >= argc) {
      return 64;
    }
    const char* target = argv[i];
    const char* level = argv[i + 1];
    if (!is_allowed_dpm_level(level)) {
      fprintf(stderr, "metaflux-power-helper: rejected dpm level: %s\n", level);
      return 64;
    }
    char dev_dir[PATH_MAX];
    if (resolve_amd_device_dir(paths.sysfs_root, target, dev_dir, NULL) != 0) {
      return 1;
    }
    char p[PATH_MAX];
    if (join_path(p, sizeof(p), dev_dir, "power_dpm_force_performance_level") != 0) {
      return 1;
    }
    const int rc = write_sysfs_file(p, level);
    if (rc != 0) {
      fprintf(stderr, "metaflux-power-helper: dpm-set write failed (%d)\n", rc);
      return 1;
    }
    return 0;
  }

  if (strcmp(action, "sclk-mask") == 0 || strcmp(action, "mclk-mask") == 0) {
    if (i + 1 >= argc) {
      return 64;
    }
    const char* target = argv[i];
    const char* mask = argv[i + 1];
    if (!is_valid_dpm_mask(mask)) {
      fprintf(stderr, "metaflux-power-helper: rejected clock mask: %s\n", mask);
      return 64;
    }
    char dev_dir[PATH_MAX];
    if (resolve_amd_device_dir(paths.sysfs_root, target, dev_dir, NULL) != 0) {
      return 1;
    }
    char p[PATH_MAX];
    const char* node = (strcmp(action, "sclk-mask") == 0) ? "pp_dpm_sclk" : "pp_dpm_mclk";
    if (join_path(p, sizeof(p), dev_dir, node) != 0) {
      return 1;
    }
    if (write_sysfs_file(p, mask) != 0) {
      return 1;
    }
    return 0;
  }

  if (strcmp(action, "profile-mode") == 0) {
    if (i + 1 >= argc) {
      return 64;
    }
    const char* target = argv[i];
    uint32_t idx = 0U;
    if (!parse_strict_u32(argv[i + 1], &idx) || idx > 15U) {
      return 64;
    }
    char dev_dir[PATH_MAX];
    if (resolve_amd_device_dir(paths.sysfs_root, target, dev_dir, NULL) != 0) {
      return 1;
    }
    char p[PATH_MAX];
    char num[16];
    snprintf(num, sizeof(num), "%u", idx);
    if (join_path(p, sizeof(p), dev_dir, "pp_power_profile_mode") != 0) {
      return 1;
    }
    return write_sysfs_file(p, num) == 0 ? 0 : 1;
  }

  if (strcmp(action, "od-sclk") == 0) {
    if (i + 1 >= argc) {
      return 64;
    }
    const char* target = argv[i];
    const char* val = argv[i + 1];
    char dev_dir[PATH_MAX];
    if (resolve_amd_device_dir(paths.sysfs_root, target, dev_dir, NULL) != 0) {
      return 1;
    }
    char p[PATH_MAX];
    if (join_path(p, sizeof(p), dev_dir, "pp_od_clk_voltage") != 0) {
      return 1;
    }
    if (strcmp(val, "reset") == 0) {
      if (write_sysfs_file(p, "r") != 0 || write_sysfs_file(p, "c") != 0) {
        return 1;
      }
      return 0;
    }
    uint32_t mhz = 0U;
    if (!parse_strict_u32(val, &mhz) || mhz < 300U || mhz > 4000U) {
      fprintf(stderr, "metaflux-power-helper: rejected od-sclk value: %s\n", val);
      return 64;
    }
    char cmd[64];
    snprintf(cmd, sizeof(cmd), "s 1 %u", mhz);
    if (write_sysfs_file(p, cmd) != 0 || write_sysfs_file(p, "c") != 0) {
      return 1;
    }
    return 0;
  }

  if (strcmp(action, "ppt-uw") == 0) {
    if (i + 1 >= argc) {
      return 64;
    }
    const char* target = argv[i];
    uint32_t uw = 0U;
    if (!parse_strict_u32(argv[i + 1], &uw) || uw < 5000000U || uw > 400000000U) {
      fprintf(stderr, "metaflux-power-helper: rejected ppt-uw value\n");
      return 64;
    }
    char dev_dir[PATH_MAX];
    if (resolve_amd_device_dir(paths.sysfs_root, target, dev_dir, NULL) != 0) {
      return 1;
    }
    char hwmon_dir[PATH_MAX];
    if (!find_hwmon_dir(dev_dir, hwmon_dir)) {
      return 1;
    }
    char pmin[PATH_MAX];
    char pmax[PATH_MAX];
    char pcap[PATH_MAX];
    uint32_t hw_min = 0U;
    uint32_t hw_max = 0U;
    if (join_path(pmin, sizeof(pmin), hwmon_dir, "power1_cap_min") == 0 &&
        read_u32_file(pmin, &hw_min) == 0 && hw_min > 0U && uw < hw_min) {
      uw = hw_min;
    }
    if (join_path(pmax, sizeof(pmax), hwmon_dir, "power1_cap_max") == 0 &&
        read_u32_file(pmax, &hw_max) == 0 && hw_max > 0U && uw > hw_max) {
      uw = hw_max;
    }
    if (join_path(pcap, sizeof(pcap), hwmon_dir, "power1_cap") != 0) {
      return 1;
    }
    char num[32];
    snprintf(num, sizeof(num), "%u", uw);
    return write_sysfs_file(pcap, num) == 0 ? 0 : 1;
  }

  if (strcmp(action, "acpi-profile") == 0) {
    if (i >= argc) {
      return 64;
    }
    const char* prof = argv[i];
    if (strcmp(prof, "low-power") != 0 && strcmp(prof, "balanced") != 0 &&
        strcmp(prof, "performance") != 0) {
      fprintf(stderr, "metaflux-power-helper: rejected acpi profile: %s\n", prof);
      return 64;
    }
    char p_prof[PATH_MAX];
    char p_choices[PATH_MAX];
    if (snprintf(p_prof, sizeof(p_prof), "%s/firmware/acpi/platform_profile", paths.sysfs_root) <=
            0 ||
        snprintf(p_choices, sizeof(p_choices), "%s/firmware/acpi/platform_profile_choices",
                 paths.sysfs_root) <= 0) {
      return 1;
    }
    if (!acpi_choice_allowed(p_choices, prof)) {
      fprintf(stderr, "metaflux-power-helper: acpi choice '%s' unsupported by firmware\n", prof);
      return 1;
    }
    return write_sysfs_file(p_prof, prof) == 0 ? 0 : 1;
  }

  if (strcmp(action, "install-udev") == 0) {
    bool with_acpi = false;
    for (; i < argc; ++i) {
      if (strcmp(argv[i], "--with-acpi-tmpfiles") == 0) {
        with_acpi = true;
      } else {
        return 64;
      }
    }
    if (atomic_write_file(paths.udev_dir, kUdevRuleFilename, kCanonicalUdevRuleContent, 0644) !=
        0) {
      fprintf(stderr, "metaflux-power-helper: failed to write udev rule in %s\n", paths.udev_dir);
      return 1;
    }
    char tmpfiles_full[PATH_MAX];
    tmpfiles_full[0] = '\0';
    if (with_acpi) {
      if (atomic_write_file(paths.tmpfiles_dir, kTmpfilesFilename, kCanonicalAcpiTmpfilesContent,
                            0644) != 0) {
        fprintf(stderr, "metaflux-power-helper: failed to write tmpfiles entry in %s\n",
                paths.tmpfiles_dir);
        return 1;
      }
      (void)join_path(tmpfiles_full, sizeof(tmpfiles_full), paths.tmpfiles_dir, kTmpfilesFilename);
    }
    reload_udev_if_root(with_acpi, tmpfiles_full[0] != '\0' ? tmpfiles_full : NULL);
    printf("installed udev=%s/%s%s\n", paths.udev_dir, kUdevRuleFilename,
           with_acpi ? " tmpfiles=enabled" : "");
    return 0;
  }

  if (strcmp(action, "install-policy") == 0) {
    const char* helper_src = NULL;
    for (; i < argc; ++i) {
      if (strcmp(argv[i], "--helper-src") == 0 && i + 1 < argc) {
        helper_src = argv[++i];
      } else {
        return 64;
      }
    }
    if (helper_src != NULL) {
      if (copy_executable_atomic(helper_src, paths.libexec_dir, kHelperBinaryName) != 0) {
        fprintf(stderr, "metaflux-power-helper: failed to install helper binary into %s\n",
                paths.libexec_dir);
        return 1;
      }
    }
    char installed_helper[PATH_MAX];
    if (join_path(installed_helper, sizeof(installed_helper), paths.libexec_dir,
                  kHelperBinaryName) != 0) {
      return 1;
    }
    char sudoers_content[1024];
    const int sn = snprintf(
        sudoers_content, sizeof(sudoers_content),
        "# Managed by MetaFlux (metaflux-power-helper).\n"
        "# Narrow passwordless allowlist for AMD GPU power tuning & RAII restore.\n"
        "%%video ALL=(root) NOPASSWD: %s\n"
        "%%render ALL=(root) NOPASSWD: %s\n"
        "%%metaflux ALL=(root) NOPASSWD: %s\n",
        installed_helper, installed_helper, installed_helper);
    if (sn <= 0 || (size_t)sn >= sizeof(sudoers_content)) {
      return 1;
    }

    /* Stage sudoers file and verify with visudo -cf when running as root before atomic install. */
    if (atomic_write_file(paths.sudoers_dir, ".metaflux-power.staged", sudoers_content, 0440) !=
        0) {
      fprintf(stderr, "metaflux-power-helper: failed to stage sudoers in %s\n", paths.sudoers_dir);
      return 1;
    }
    char staged_path[PATH_MAX];
    char final_sudoers[PATH_MAX];
    (void)join_path(staged_path, sizeof(staged_path), paths.sudoers_dir, ".metaflux-power.staged");
    (void)join_path(final_sudoers, sizeof(final_sudoers), paths.sudoers_dir, kSudoersFilename);
    if (is_root) {
      const char* visudo = access("/usr/sbin/visudo", X_OK) == 0 ? "/usr/sbin/visudo"
                                                                 : "/usr/bin/visudo";
      if (access(visudo, X_OK) == 0) {
        char* argv_visudo[] = {(char*)"visudo", (char*)"-cf", staged_path, NULL};
        if (run_fixed_exec(visudo, argv_visudo) != 0) {
          unlink(staged_path);
          fprintf(stderr, "metaflux-power-helper: visudo validation failed; aborting\n");
          return 1;
        }
      }
    }
    if (rename(staged_path, final_sudoers) != 0) {
      unlink(staged_path);
      return 1;
    }

    char polkit_xml[2048];
    const int pn =
        snprintf(polkit_xml, sizeof(polkit_xml), kCanonicalPolkitPolicyContent, installed_helper);
    if (pn > 0 && (size_t)pn < sizeof(polkit_xml)) {
      struct stat pst;
      if (stat(paths.polkit_dir, &pst) == 0 && S_ISDIR(pst.st_mode)) {
        (void)atomic_write_file(paths.polkit_dir, kPolkitFilename, polkit_xml, 0644);
      }
    }
    printf("installed policy helper=%s sudoers=%s\n", installed_helper, final_sudoers);
    return 0;
  }

  if (strcmp(action, "uninstall") == 0) {
    char p[PATH_MAX];
    if (join_path(p, sizeof(p), paths.udev_dir, kUdevRuleFilename) == 0) {
      (void)unlink(p);
    }
    if (join_path(p, sizeof(p), paths.tmpfiles_dir, kTmpfilesFilename) == 0) {
      (void)unlink(p);
    }
    if (join_path(p, sizeof(p), paths.sudoers_dir, kSudoersFilename) == 0) {
      (void)unlink(p);
    }
    if (join_path(p, sizeof(p), paths.polkit_dir, kPolkitFilename) == 0) {
      (void)unlink(p);
    }
    reload_udev_if_root(false, NULL);
    printf("uninstalled metaflux power rules and policy\n");
    return 0;
  }

  fprintf(stderr, "metaflux-power-helper: unknown action: %s\n", action);
  return 64;
}

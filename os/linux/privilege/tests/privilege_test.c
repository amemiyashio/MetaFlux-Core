#define _POSIX_C_SOURCE 200809L

#include "metaflux/os/linux/privilege.h"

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

static int write_str(const char* path, const char* s) {
  FILE* f = fopen(path, "w");
  if (f == NULL) return -1;
  fputs(s, f);
  return fclose(f);
}

static int read_str(const char* path, char* buf, size_t cap) {
  FILE* f = fopen(path, "r");
  if (f == NULL) return -1;
  const size_t n = fread(buf, 1U, cap - 1U, f);
  fclose(f);
  buf[n] = '\0';
  while (n > 0U && (buf[strlen(buf) - 1U] == '\n' || buf[strlen(buf) - 1U] == '\r')) {
    buf[strlen(buf) - 1U] = '\0';
  }
  return 0;
}

static int run_status(const char* exe, char* const argv[]) {
  const pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    const int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      (void)dup2(devnull, STDOUT_FILENO);
      (void)dup2(devnull, STDERR_FILENO);
      if (devnull > STDERR_FILENO) close(devnull);
    }
    execv(exe, argv);
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: metaflux_os_linux_privilege_test <helper_bin>\n");
    return 2;
  }
  const char* helper_bin = argv[1];
  const char* tmpdir = getenv("TMPDIR");
  if (tmpdir == NULL || tmpdir[0] == '\0') tmpdir = ".";

  char base[512], sysfs[512], dev[640], hwmon[700], acpi[640], outside[640];
  snprintf(base, sizeof(base), "%s/mf_os_linux_priv_test_%ld", tmpdir, (long)getpid());
  snprintf(sysfs, sizeof(sysfs), "%s/sys", base);
  snprintf(dev, sizeof(dev), "%s/devices/pci0000:00/0000:00:08.1", sysfs);
  snprintf(hwmon, sizeof(hwmon), "%s/hwmon/hwmon0", dev);
  snprintf(acpi, sizeof(acpi), "%s/firmware/acpi", sysfs);
  snprintf(outside, sizeof(outside), "%s/outside_secret", base);

  if (mkdir_p(hwmon) != 0 || mkdir_p(acpi) != 0) return 1;

  char p_vendor[768], p_dpm[768], p_od[768], p_sclk[768], p_ppt[768], p_pmax[768], p_acpi[768],
      p_choices[768], p_uevent[768];
  snprintf(p_vendor, sizeof(p_vendor), "%s/vendor", dev);
  snprintf(p_dpm, sizeof(p_dpm), "%s/power_dpm_force_performance_level", dev);
  snprintf(p_od, sizeof(p_od), "%s/pp_od_clk_voltage", dev);
  snprintf(p_sclk, sizeof(p_sclk), "%s/pp_dpm_sclk", dev);
  snprintf(p_ppt, sizeof(p_ppt), "%s/power1_cap", hwmon);
  snprintf(p_pmax, sizeof(p_pmax), "%s/power1_cap_max", hwmon);
  snprintf(p_acpi, sizeof(p_acpi), "%s/platform_profile", acpi);
  snprintf(p_choices, sizeof(p_choices), "%s/platform_profile_choices", acpi);
  snprintf(p_uevent, sizeof(p_uevent), "%s/uevent", dev);

  if (write_str(p_vendor, "0x1002\n") != 0 || write_str(p_dpm, "auto\n") != 0 ||
      write_str(p_od, "OD_SCLK:\n0: 800Mhz\n1: 2600Mhz\n") != 0 ||
      write_str(p_sclk, "0: 800Mhz\n") != 0 || write_str(p_ppt, "54000000\n") != 0 ||
      write_str(p_pmax, "65000000\n") != 0 || write_str(p_acpi, "performance\n") != 0 ||
      write_str(p_choices, "low-power balanced performance\n") != 0 ||
      write_str(p_uevent, "ok\n") != 0 || write_str(outside, "secret\n") != 0) {
    return 1;
  }

  /* 1. Helper security rejections: outside sysfs root, non-allowlisted file, injection, bad OD/ACPI. */
  char* b1[] = {(char*)helper_bin, (char*)"--sysfs-root", sysfs, (char*)"write-sysfs", outside,
                (char*)"hacked", NULL};
  char* b2[] = {(char*)helper_bin, (char*)"--sysfs-root", sysfs, (char*)"write-sysfs", p_uevent,
                (char*)"hacked", NULL};
  char* b3[] = {(char*)helper_bin, (char*)"--sysfs-root", sysfs, (char*)"write-sysfs", p_sclk,
                (char*)"0; id", NULL};
  char* b4[] = {(char*)helper_bin, (char*)"--sysfs-root", sysfs, (char*)"write-sysfs", p_od,
                (char*)"s 1 99999", (char*)"c", NULL};
  char* b5[] = {(char*)helper_bin, (char*)"--sysfs-root", sysfs, (char*)"write-sysfs", p_acpi,
                (char*)"turbo", NULL};
  if (run_status(helper_bin, b1) == 0 || run_status(helper_bin, b2) == 0 ||
      run_status(helper_bin, b3) == 0 || run_status(helper_bin, b4) == 0 ||
      run_status(helper_bin, b5) == 0) {
    fprintf(stderr, "FAIL: helper allowed forbidden write\n");
    return 1;
  }

  /* 2. Direct fast path via broker (zero fork/exec). */
  mf_os_linux_priv_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.sysfs_root = sysfs;
  mf_os_linux_priv_ctx_t* direct_ctx = mf_os_linux_priv_create(&cfg);
  uint32_t out_flags = 0U;
  if (mf_os_linux_priv_write_sysfs(direct_ctx, p_dpm, "high", MF_OS_PRIV_OPT_ALLOW_HELPER,
                                   &out_flags) != 0 ||
      (out_flags & MF_OS_PRIV_OUT_DIRECT) == 0U) {
    fprintf(stderr, "FAIL: direct write fast-path failed\n");
    mf_os_linux_priv_destroy(direct_ctx);
    return 1;
  }
  /* Synthetic isolation: read-only file without explicit helper must NOT call host sudo. */
  (void)chmod(p_dpm, 0444);
  if (mf_os_linux_priv_write_sysfs(direct_ctx, p_dpm, "auto", MF_OS_PRIV_OPT_ALLOW_HELPER,
                                   &out_flags) == 0) {
    fprintf(stderr, "FAIL: synthetic ctx unexpectedly succeeded on 0444 without injected helper\n");
    mf_os_linux_priv_destroy(direct_ctx);
    return 1;
  }
  mf_os_linux_priv_destroy(direct_ctx);

  /* 3. Read-only (0444) EACCES -> thin helper fallback (single & 2-step pair + PPT clamp + ACPI). */
  (void)chmod(p_od, 0444);
  (void)chmod(p_ppt, 0444);
  (void)chmod(p_acpi, 0444);

  char wrapper[512];
  snprintf(wrapper, sizeof(wrapper), "%s/mock_priv.sh", base);
  char script[4096];
  snprintf(script, sizeof(script),
           "#!/bin/sh\n"
           "chmod 0644 \"%s\" \"%s\" \"%s\" \"%s\"\n"
           "\"%s\" \"$@\"\n"
           "rc=$?\n"
           "chmod 0444 \"%s\" \"%s\" \"%s\" \"%s\"\n"
           "exit $rc\n",
           p_dpm, p_od, p_ppt, p_acpi, helper_bin, p_dpm, p_od, p_ppt, p_acpi);
  if (write_str(wrapper, script) != 0 || chmod(wrapper, 0755) != 0) return 1;

  cfg.helper_path = wrapper;
  cfg.direct_exec = 1U;
  mf_os_linux_priv_ctx_t* priv_ctx = mf_os_linux_priv_create(&cfg);
  if (mf_os_linux_priv_write_sysfs(priv_ctx, p_dpm, "manual", MF_OS_PRIV_OPT_ALLOW_HELPER,
                                   &out_flags) != 0 ||
      (out_flags & MF_OS_PRIV_OUT_VIA_HELPER) == 0U) {
    fprintf(stderr, "FAIL: EACCES helper fallback failed for dpm\n");
    return 1;
  }
  if (mf_os_linux_priv_write_sysfs_pair(priv_ctx, p_od, "s 1 1900", "c",
                                        MF_OS_PRIV_OPT_ALLOW_HELPER, &out_flags) != 0 ||
      (out_flags & MF_OS_PRIV_OUT_VIA_HELPER) == 0U) {
    fprintf(stderr, "FAIL: EACCES helper pair fallback failed for od\n");
    return 1;
  }
  if (mf_os_linux_priv_write_sysfs(priv_ctx, p_ppt, "90000000", MF_OS_PRIV_OPT_ALLOW_HELPER,
                                   &out_flags) != 0 ||
      mf_os_linux_priv_write_sysfs(priv_ctx, p_acpi, "balanced", MF_OS_PRIV_OPT_ALLOW_HELPER,
                                   &out_flags) != 0) {
    fprintf(stderr, "FAIL: EACCES helper fallback failed for ppt/acpi\n");
    return 1;
  }
  mf_os_linux_priv_destroy(priv_ctx);

  char buf[128];
  if (read_str(p_dpm, buf, sizeof(buf)) != 0 || strcmp(buf, "manual") != 0 ||
      read_str(p_od, buf, sizeof(buf)) != 0 || strcmp(buf, "c") != 0 ||
      read_str(p_ppt, buf, sizeof(buf)) != 0 || strcmp(buf, "65000000") != 0 ||
      read_str(p_acpi, buf, sizeof(buf)) != 0 || strcmp(buf, "balanced") != 0) {
    fprintf(stderr, "FAIL: unexpected sysfs contents after helper writes\n");
    return 1;
  }

  /* 4. grant-rules & revoke-rules hermetic install test. */
  char udev_d[512], tmpf_d[512], sudo_d[512], polk_d[512], libe_d[512];
  snprintf(udev_d, sizeof(udev_d), "%s/inst/udev", base);
  snprintf(tmpf_d, sizeof(tmpf_d), "%s/inst/tmpfiles", base);
  snprintf(sudo_d, sizeof(sudo_d), "%s/inst/sudoers", base);
  snprintf(polk_d, sizeof(polk_d), "%s/inst/polkit", base);
  snprintf(libe_d, sizeof(libe_d), "%s/inst/libexec", base);
  if (mkdir_p(udev_d) != 0 || mkdir_p(tmpf_d) != 0 || mkdir_p(sudo_d) != 0 ||
      mkdir_p(polk_d) != 0 || mkdir_p(libe_d) != 0) {
    return 1;
  }
  char* gr[] = {(char*)helper_bin, (char*)"--udev-dir", udev_d, (char*)"--tmpfiles-dir", tmpf_d,
                (char*)"--sudoers-dir", sudo_d, (char*)"--polkit-dir", polk_d,
                (char*)"--libexec-dir", libe_d, (char*)"grant-rules", (char*)"--scope",
                (char*)"all", (char*)"--helper-src", (char*)helper_bin, NULL};
  if (run_status(helper_bin, gr) != 0) {
    fprintf(stderr, "FAIL: grant-rules failed\n");
    return 1;
  }
  struct stat st;
  char chk[640];
  snprintf(chk, sizeof(chk), "%s/99-metaflux-linux-gpu.rules", udev_d);
  if (stat(chk, &st) != 0) return 1;
  snprintf(chk, sizeof(chk), "%s/metaflux-linux-priv.conf", tmpf_d);
  if (stat(chk, &st) != 0) return 1;
  snprintf(chk, sizeof(chk), "%s/metaflux-linux-priv", sudo_d);
  if (stat(chk, &st) != 0 || (st.st_mode & 0777) != 0440) return 1;
  snprintf(chk, sizeof(chk), "%s/org.metaflux.linux-privilege.policy", polk_d);
  if (stat(chk, &st) != 0) return 1;

  char* rv[] = {(char*)helper_bin, (char*)"--udev-dir", udev_d, (char*)"--tmpfiles-dir", tmpf_d,
                (char*)"--sudoers-dir", sudo_d, (char*)"--polkit-dir", polk_d,
                (char*)"revoke-rules", NULL};
  if (run_status(helper_bin, rv) != 0) {
    fprintf(stderr, "FAIL: revoke-rules failed\n");
    return 1;
  }
  snprintf(chk, sizeof(chk), "%s/99-metaflux-linux-gpu.rules", udev_d);
  if (stat(chk, &st) == 0) return 1;

  (void)chmod(p_dpm, 0644);
  (void)chmod(p_od, 0644);
  (void)chmod(p_ppt, 0644);
  (void)chmod(p_acpi, 0644);
  printf("metaflux.os.linux.privilege.unit: ALL PASSED\n");
  return 0;
}

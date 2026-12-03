#define _POSIX_C_SOURCE 200809L

#include "metaflux/os/linux/privilege.h"

#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <limits.h>
#include <pthread.h>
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

struct mf_os_linux_priv_ctx_t {
  pthread_mutex_t mutex;
  char sysfs_root[PATH_MAX];
  char helper_path[PATH_MAX];
  int is_synthetic;
  int has_helper;
  int direct_exec;
  int sudo_noninteractive_failed;
  int bootstrap_attempted;
};

static bool has_gui_session(void) {
  const char* disp = getenv("DISPLAY");
  const char* way = getenv("WAYLAND_DISPLAY");
  return (disp != NULL && disp[0] != '\0') || (way != NULL && way[0] != '\0');
}

static bool user_in_group(const char* group_name) {
  struct group* gr = getgrnam(group_name);
  if (gr == NULL) {
    return false;
  }
  if (getegid() == gr->gr_gid) {
    return true;
  }
  const int n = getgroups(0, NULL);
  if (n <= 0 || n > 1024) {
    return false;
  }
  gid_t list[1024];
  const int got = getgroups(n, list);
  for (int i = 0; i < got; ++i) {
    if (list[i] == gr->gr_gid) {
      return true;
    }
  }
  return false;
}

static int direct_write_file(const char* path, const char* text) {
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

static int exec_wait_status(const char* exe, char* const argv[], bool silence_stdio) {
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
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  return 1;
}

bool mf_os_linux_priv_find_helper(const char* override_path, char* out_path, size_t cap) {
  if (out_path == NULL || cap == 0U) {
    return false;
  }
  out_path[0] = '\0';

  const char* env_priv = getenv("METAFLUX_LINUX_PRIV_HELPER");
  const char* env_legacy = getenv("METAFLUX_POWER_HELPER");
  const char* fixed[] = {
      override_path,
      env_priv,
      env_legacy,
      "/usr/libexec/metaflux/metaflux-linux-priv-helper",
      "/usr/local/libexec/metaflux-linux-priv-helper",
  };
  for (size_t i = 0U; i < sizeof(fixed) / sizeof(fixed[0]); ++i) {
    const char* c = fixed[i];
    if (c != NULL && c[0] != '\0' && access(c, X_OK) == 0) {
      snprintf(out_path, cap, "%s", c);
      return true;
    }
  }

  /* Check sibling next to running executable (build tree / relocatable bundle). */
  char exe_buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1U);
  if (n > 0) {
    exe_buf[(size_t)n] = '\0';
    char* slash = strrchr(exe_buf, '/');
    if (slash != NULL) {
      *slash = '\0';
      const char* rels[] = {
          "metaflux-linux-priv-helper",
          "../libexec/metaflux/metaflux-linux-priv-helper",
          "../../../os/linux/privilege/metaflux-linux-priv-helper",
      };
      for (size_t i = 0U; i < sizeof(rels) / sizeof(rels[0]); ++i) {
        char cand[PATH_MAX];
        const int w = snprintf(cand, sizeof(cand), "%s/%s", exe_buf, rels[i]);
        if (w > 0 && (size_t)w < sizeof(cand) && access(cand, X_OK) == 0) {
          snprintf(out_path, cap, "%s", cand);
          return true;
        }
      }
    }
  }
  return false;
}

mf_os_linux_priv_ctx_t* mf_os_linux_priv_create(const mf_os_linux_priv_config_t* config) {
  struct mf_os_linux_priv_ctx_t* ctx = (struct mf_os_linux_priv_ctx_t*)calloc(1U, sizeof(*ctx));
  if (ctx == NULL) {
    return NULL;
  }
  if (pthread_mutex_init(&ctx->mutex, NULL) != 0) {
    free(ctx);
    return NULL;
  }

  if (config != NULL && config->sysfs_root != NULL && config->sysfs_root[0] != '\0') {
    snprintf(ctx->sysfs_root, sizeof(ctx->sysfs_root), "%s", config->sysfs_root);
    ctx->is_synthetic = (strcmp(ctx->sysfs_root, "/sys") != 0) ? 1 : 0;
  } else {
    snprintf(ctx->sysfs_root, sizeof(ctx->sysfs_root), "/sys");
    ctx->is_synthetic = 0;
  }

  ctx->direct_exec = (config != NULL && config->direct_exec != 0U) ? 1 : 0;

  /* Hermetic isolation guard: synthetic test roots NEVER auto-discover the real host helper. */
  const char* ov = (config != NULL) ? config->helper_path : NULL;
  if (!ctx->is_synthetic || (ov != NULL && ov[0] != '\0')) {
    if (mf_os_linux_priv_find_helper(ov, ctx->helper_path, sizeof(ctx->helper_path))) {
      ctx->has_helper = 1;
    }
  }
  return ctx;
}

void mf_os_linux_priv_destroy(mf_os_linux_priv_ctx_t* ctx) {
  if (ctx == NULL) {
    return;
  }
  pthread_mutex_destroy(&ctx->mutex);
  free(ctx);
}

bool mf_os_linux_priv_can_write_direct(const char* abs_path) {
  return (abs_path != NULL && abs_path[0] != '\0' && access(abs_path, W_OK) == 0);
}

bool mf_os_linux_priv_can_attempt_write(const mf_os_linux_priv_ctx_t* ctx, const char* abs_path,
                                        uint32_t opt_flags) {
  if (abs_path == NULL || abs_path[0] == '\0') {
    return false;
  }
  if (access(abs_path, W_OK) == 0) {
    return true;
  }
  struct stat st;
  if (stat(abs_path, &st) != 0) {
    return false;
  }
  if (ctx != NULL && ctx->has_helper &&
      (opt_flags & (MF_OS_PRIV_OPT_ALLOW_HELPER | MF_OS_PRIV_OPT_BOOTSTRAP_RULES)) != 0U) {
    return true;
  }
  return false;
}

void mf_os_linux_priv_probe_status(const mf_os_linux_priv_ctx_t* ctx,
                                   mf_os_linux_priv_status_t* out_status) {
  if (out_status == NULL) {
    return;
  }
  memset(out_status, 0, sizeof(*out_status));
  out_status->euid = (uint32_t)geteuid();
  out_status->in_video_group = user_in_group("video") ? 1U : 0U;
  out_status->in_render_group = user_in_group("render") ? 1U : 0U;
  out_status->in_metaflux_group = user_in_group("metaflux") ? 1U : 0U;
  out_status->sudo_available = (access("/usr/bin/sudo", X_OK) == 0) ? 1U : 0U;
  out_status->pkexec_available = (access("/usr/bin/pkexec", X_OK) == 0) ? 1U : 0U;

  char hpath[PATH_MAX];
  hpath[0] = '\0';
  bool found = false;
  if (ctx != NULL && ctx->has_helper) {
    snprintf(hpath, sizeof(hpath), "%s", ctx->helper_path);
    found = true;
  } else {
    found = mf_os_linux_priv_find_helper(NULL, hpath, sizeof(hpath));
  }
  if (found) {
    out_status->helper_found = 1U;
    snprintf(out_status->helper_path, sizeof(out_status->helper_path), "%s", hpath);
    if (out_status->sudo_available && (ctx == NULL || !ctx->is_synthetic)) {
      char* argv_chk[] = {(char*)"sudo", (char*)"--non-interactive", hpath, (char*)"check", NULL};
      if (exec_wait_status("/usr/bin/sudo", argv_chk, true) == 0) {
        out_status->helper_sudo_ready = 1U;
      }
    }
  }
}

static int invoke_helper_write_locked(struct mf_os_linux_priv_ctx_t* ctx,
                                      const char* abs_sysfs_path, const char* first_val,
                                      const char* second_val, uint32_t opt_flags,
                                      uint32_t* out_flags) {
  if (!ctx->has_helper) {
    if (out_flags != NULL) {
      *out_flags |= MF_OS_PRIV_OUT_HELPER_UNAVAILABLE;
    }
    return -EACCES;
  }

  /* Channel 1: direct exec (root, setuid, or hermetic test mock helper). */
  if (ctx->direct_exec || geteuid() == 0) {
    char* argv_buf[10];
    size_t k = 0U;
    argv_buf[k++] = ctx->helper_path;
    if (ctx->is_synthetic) {
      argv_buf[k++] = (char*)"--sysfs-root";
      argv_buf[k++] = ctx->sysfs_root;
    }
    argv_buf[k++] = (char*)"write-sysfs";
    argv_buf[k++] = (char*)abs_sysfs_path;
    argv_buf[k++] = (char*)first_val;
    if (second_val != NULL) {
      argv_buf[k++] = (char*)second_val;
    }
    argv_buf[k] = NULL;
    if (exec_wait_status(ctx->helper_path, argv_buf, true) == 0) {
      if (out_flags != NULL) {
        *out_flags |= MF_OS_PRIV_OUT_VIA_HELPER;
      }
      return 0;
    }
    return -EACCES;
  }

  /* Channel 2: non-interactive sudo allowlist (never prompts/blocks headless servers). */
  if (!ctx->is_synthetic && !ctx->sudo_noninteractive_failed &&
      access("/usr/bin/sudo", X_OK) == 0) {
    char* argv_buf[10];
    size_t k = 0U;
    argv_buf[k++] = (char*)"sudo";
    argv_buf[k++] = (char*)"--non-interactive";
    argv_buf[k++] = ctx->helper_path;
    argv_buf[k++] = (char*)"write-sysfs";
    argv_buf[k++] = (char*)abs_sysfs_path;
    argv_buf[k++] = (char*)first_val;
    if (second_val != NULL) {
      argv_buf[k++] = (char*)second_val;
    }
    argv_buf[k] = NULL;
    if (exec_wait_status("/usr/bin/sudo", argv_buf, true) == 0) {
      if (out_flags != NULL) {
        *out_flags |= MF_OS_PRIV_OUT_VIA_HELPER;
      }
      return 0;
    }
    ctx->sudo_noninteractive_failed = 1;
  }

  /* Channel 3: explicit opt-in interactive pkexec (GUI sessions only). */
  if (!ctx->is_synthetic && (opt_flags & MF_OS_PRIV_OPT_ALLOW_PKEXEC) != 0U && has_gui_session() &&
      access("/usr/bin/pkexec", X_OK) == 0) {
    char* argv_buf[10];
    size_t k = 0U;
    argv_buf[k++] = (char*)"pkexec";
    argv_buf[k++] = ctx->helper_path;
    argv_buf[k++] = (char*)"write-sysfs";
    argv_buf[k++] = (char*)abs_sysfs_path;
    argv_buf[k++] = (char*)first_val;
    if (second_val != NULL) {
      argv_buf[k++] = (char*)second_val;
    }
    argv_buf[k] = NULL;
    if (exec_wait_status("/usr/bin/pkexec", argv_buf, false) == 0) {
      if (out_flags != NULL) {
        *out_flags |= MF_OS_PRIV_OUT_VIA_HELPER;
      }
      return 0;
    }
  }

  if (out_flags != NULL) {
    *out_flags |= MF_OS_PRIV_OUT_HELPER_UNAVAILABLE;
  }
  return -EACCES;
}

static int run_elevated_action(const char* helper_path, const char* method,
                               const char* const* args, size_t arg_count) {
  if (helper_path == NULL || helper_path[0] == '\0' || arg_count > 12U) {
    return 64;
  }
  const char* chosen = method;
  if (chosen == NULL || chosen[0] == '\0' || strcmp(chosen, "auto") == 0) {
    if (geteuid() == 0) {
      chosen = "direct";
    } else if (has_gui_session() && access("/usr/bin/pkexec", X_OK) == 0) {
      chosen = "pkexec";
    } else if (access("/usr/bin/sudo", X_OK) == 0) {
      chosen = "sudo";
    } else if (access("/usr/bin/pkexec", X_OK) == 0) {
      chosen = "pkexec";
    } else {
      return 127;
    }
  }

  char* argv_buf[16];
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
    return 64;
  }
  for (size_t i = 0U; i < arg_count; ++i) {
    argv_buf[k++] = (char*)args[i];
  }
  argv_buf[k] = NULL;
  const int rc = exec_wait_status(exe, argv_buf, false);
  return rc < 0 ? 1 : rc;
}

static int try_bootstrap_locked(struct mf_os_linux_priv_ctx_t* ctx, uint32_t opt_flags,
                                uint32_t* out_flags) {
  if (ctx->bootstrap_attempted || !ctx->has_helper || ctx->is_synthetic) {
    return -EACCES;
  }
  ctx->bootstrap_attempted = 1;
  if (!has_gui_session() && isatty(STDIN_FILENO) != 1) {
    return -EACCES;
  }
  const char* args[4];
  size_t n = 0U;
  args[n++] = "grant-rules";
  args[n++] = "--scope";
  args[n++] = ((opt_flags & MF_OS_PRIV_OPT_BOOTSTRAP_WITH_ACPI) != 0U) ? "gpu+acpi" : "gpu";
  if (run_elevated_action(ctx->helper_path, "auto", args, n) == 0) {
    if (out_flags != NULL) {
      *out_flags |= MF_OS_PRIV_OUT_RULES_BOOTSTRAPPED;
    }
    return 0;
  }
  return -EACCES;
}

int mf_os_linux_priv_write_sysfs_pair(mf_os_linux_priv_ctx_t* ctx, const char* abs_sysfs_path,
                                      const char* first_value, const char* second_value,
                                      uint32_t opt_flags, uint32_t* out_flags) {
  if (out_flags != NULL) {
    *out_flags = 0U;
  }
  if (abs_sysfs_path == NULL || first_value == NULL) {
    return -EINVAL;
  }

  /* Fast path: direct POSIX write (microsecond-scale, zero fork/exec). */
  int rc = direct_write_file(abs_sysfs_path, first_value);
  if (rc == 0 && second_value != NULL) {
    rc = direct_write_file(abs_sysfs_path, second_value);
  }
  if (rc == 0) {
    if (out_flags != NULL) {
      *out_flags |= MF_OS_PRIV_OUT_DIRECT;
    }
    return 0;
  }
  if (ctx == NULL || (rc != -EACCES && rc != -EPERM)) {
    return rc;
  }

  pthread_mutex_lock(&ctx->mutex);
  if ((opt_flags & MF_OS_PRIV_OPT_BOOTSTRAP_RULES) != 0U) {
    if (try_bootstrap_locked(ctx, opt_flags, out_flags) == 0) {
      rc = direct_write_file(abs_sysfs_path, first_value);
      if (rc == 0 && second_value != NULL) {
        rc = direct_write_file(abs_sysfs_path, second_value);
      }
      if (rc == 0) {
        if (out_flags != NULL) {
          *out_flags |= MF_OS_PRIV_OUT_DIRECT;
        }
        pthread_mutex_unlock(&ctx->mutex);
        return 0;
      }
    }
  }
  if ((opt_flags & MF_OS_PRIV_OPT_ALLOW_HELPER) != 0U) {
    rc = invoke_helper_write_locked(ctx, abs_sysfs_path, first_value, second_value, opt_flags,
                                    out_flags);
  }
  pthread_mutex_unlock(&ctx->mutex);
  return rc;
}

int mf_os_linux_priv_write_sysfs(mf_os_linux_priv_ctx_t* ctx, const char* abs_sysfs_path,
                                 const char* value, uint32_t opt_flags, uint32_t* out_flags) {
  return mf_os_linux_priv_write_sysfs_pair(ctx, abs_sysfs_path, value, NULL, opt_flags, out_flags);
}

int mf_os_linux_priv_grant_rules(const mf_os_linux_priv_ctx_t* ctx, uint32_t scope_mask,
                                 const char* method) {
  char hpath[PATH_MAX];
  if (ctx != NULL && ctx->has_helper) {
    snprintf(hpath, sizeof(hpath), "%s", ctx->helper_path);
  } else if (!mf_os_linux_priv_find_helper(NULL, hpath, sizeof(hpath))) {
    return 127;
  }
  const bool want_gpu = (scope_mask & MF_OS_PRIV_SCOPE_GPU_UDEV) != 0U;
  const bool want_acpi = (scope_mask & MF_OS_PRIV_SCOPE_ACPI_TMPFILES) != 0U;
  const bool want_pol = (scope_mask & MF_OS_PRIV_SCOPE_HELPER_POLICY) != 0U;

  const char* scope_str = "all";
  if (want_gpu && !want_acpi && !want_pol) {
    scope_str = "gpu";
  } else if (want_gpu && want_acpi && !want_pol) {
    scope_str = "gpu+acpi";
  } else if (want_gpu && !want_acpi && want_pol) {
    scope_str = "gpu+policy";
  }

  const char* args[5];
  size_t n = 0U;
  args[n++] = "grant-rules";
  args[n++] = "--scope";
  args[n++] = scope_str;
  if (want_pol) {
    args[n++] = "--helper-src";
    args[n++] = hpath;
  }
  return run_elevated_action(hpath, method, args, n);
}

int mf_os_linux_priv_revoke_rules(const mf_os_linux_priv_ctx_t* ctx, const char* method) {
  char hpath[PATH_MAX];
  if (ctx != NULL && ctx->has_helper) {
    snprintf(hpath, sizeof(hpath), "%s", ctx->helper_path);
  } else if (!mf_os_linux_priv_find_helper(NULL, hpath, sizeof(hpath))) {
    return 127;
  }
  const char* args[1] = {"revoke-rules"};
  return run_elevated_action(hpath, method, args, 1U);
}

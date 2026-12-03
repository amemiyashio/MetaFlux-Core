#define _POSIX_C_SOURCE 200809L

/*
 * metaflux-priv: thin Linux permission diagnostic & rule setup CLI (os/ layer).
 * Strictly manages Linux OS permissions (udev / tmpfiles / sudoers / polkit).
 */

#include "metaflux/os/linux/privilege.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static int cmd_status(void) {
  mf_os_linux_priv_ctx_t* ctx = mf_os_linux_priv_create(NULL);
  mf_os_linux_priv_status_t st;
  mf_os_linux_priv_probe_status(ctx, &st);

  printf("MetaFlux OS Linux Privilege Status\n");
  printf("  euid         : %u\n", st.euid);
  printf("  groups       : video=%u render=%u metaflux=%u\n", st.in_video_group,
         st.in_render_group, st.in_metaflux_group);
  printf("  helper       : %s (sudo-noninteractive=%s)\n",
         st.helper_found ? st.helper_path : "not-found",
         st.helper_sudo_ready ? "ready" : "not-configured");
  printf("  elevators    : sudo=%s pkexec=%s\n", st.sudo_available ? "yes" : "no",
         st.pkexec_available ? "yes" : "no");
  printf("  acpi-profile : %s\n",
         mf_os_linux_priv_can_write_direct("/sys/firmware/acpi/platform_profile") ? "rw" : "ro");
  mf_os_linux_priv_destroy(ctx);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
    printf("usage: metaflux-priv <status|grant|revoke> [options]\n"
           "  status\n"
           "  grant  [--with-acpi] [--no-helper-policy] [--method auto|direct|pkexec|sudo]\n"
           "  revoke [--method auto|direct|pkexec|sudo]\n");
    return argc < 2 ? 64 : 0;
  }

  if (strcmp(argv[1], "status") == 0) {
    return cmd_status();
  }

  if (strcmp(argv[1], "grant") == 0) {
    uint32_t scope = MF_OS_PRIV_SCOPE_DEFAULT;
    const char* method = "auto";
    for (int i = 2; i < argc; ++i) {
      if (strcmp(argv[i], "--with-acpi") == 0) {
        scope |= MF_OS_PRIV_SCOPE_ACPI_TMPFILES;
      } else if (strcmp(argv[i], "--no-helper-policy") == 0) {
        scope &= ~MF_OS_PRIV_SCOPE_HELPER_POLICY;
      } else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
        method = argv[++i];
      } else {
        fprintf(stderr, "metaflux-priv grant: unknown option '%s'\n", argv[i]);
        return 64;
      }
    }
    return mf_os_linux_priv_grant_rules(NULL, scope, method);
  }

  if (strcmp(argv[1], "revoke") == 0) {
    const char* method = "auto";
    for (int i = 2; i < argc; ++i) {
      if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
        method = argv[++i];
      } else {
        fprintf(stderr, "metaflux-priv revoke: unknown option '%s'\n", argv[i]);
        return 64;
      }
    }
    return mf_os_linux_priv_revoke_rules(NULL, method);
  }

  fprintf(stderr, "metaflux-priv: unknown command '%s'\n", argv[1]);
  return 64;
}

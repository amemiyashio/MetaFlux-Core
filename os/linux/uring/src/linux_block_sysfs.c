#define _GNU_SOURCE

#include "metaflux/os/linux/uring.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#include <unistd.h>

static bool read_text_file(const char* path, char* buf, size_t cap) {
  if (!path || !buf || cap == 0U) {
    return false;
  }
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }
  ssize_t n = read(fd, buf, cap - 1U);
  close(fd);
  if (n < 0) {
    return false;
  }
  buf[n] = '\0';
  while (n > 0 && isspace((unsigned char)buf[n - 1])) {
    buf[--n] = '\0';
  }
  char* start = buf;
  while (*start && isspace((unsigned char)*start)) {
    ++start;
  }
  if (start != buf) {
    memmove(buf, start, strlen(start) + 1U);
  }
  return true;
}

static bool read_u64_file(const char* path, uint64_t* out_val) {
  char buf[64];
  if (!read_text_file(path, buf, sizeof(buf)) || buf[0] == '\0') {
    return false;
  }
  char* end = NULL;
  errno = 0;
  unsigned long long v = strtoull(buf, &end, 0);
  if (errno != 0 || end == buf) {
    return false;
  }
  *out_val = (uint64_t)v;
  return true;
}

static bool read_i32_file(const char* path, int32_t* out_val) {
  char buf[64];
  if (!read_text_file(path, buf, sizeof(buf)) || buf[0] == '\0') {
    return false;
  }
  char* end = NULL;
  errno = 0;
  long v = strtol(buf, &end, 0);
  if (errno != 0 || end == buf) {
    return false;
  }
  *out_val = (int32_t)v;
  return true;
}

static uint32_t parse_gtps_x10(const char* text) {
  if (!text || text[0] == '\0') {
    return 0U;
  }
  char* end = NULL;
  double v = strtod(text, &end);
  if (end == text || v <= 0.0) {
    return 0U;
  }
  return (uint32_t)(v * 10.0 + 0.5);
}

static void parse_meminfo(const char* proc_root, uint64_t* total_out, uint64_t* avail_out) {
  char path[512];
  snprintf(path, sizeof(path), "%s/meminfo", proc_root);
  FILE* fp = fopen(path, "r");
  if (!fp) {
    return;
  }
  char line[256];
  while (fgets(line, sizeof(line), fp)) {
    unsigned long long kb = 0ULL;
    if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
      *total_out = (uint64_t)kb * UINT64_C(1024);
    } else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      *avail_out = (uint64_t)kb * UINT64_C(1024);
    }
  }
  fclose(fp);
}

static void parse_mounts_and_swaps(const char* proc_root, const char* dir_path,
                                   const char* base_block, char fs_type[24],
                                   uint32_t* is_root_shared) {
  char resolved[PATH_MAX];
  const char* target_dir = dir_path;
  if (dir_path && realpath(dir_path, resolved) != NULL) {
    target_dir = resolved;
  }

  char path[512];
  snprintf(path, sizeof(path), "%s/mounts", proc_root);
  FILE* fp = fopen(path, "r");
  size_t best_match_len = 0U;
  if (fp) {
    char dev[128], mnt[256], fst[64];
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
      if (sscanf(line, "%127s %255s %63s", dev, mnt, fst) != 3) {
        continue;
      }
      if (base_block && base_block[0] != '\0' && strstr(dev, base_block) != NULL) {
        if (strcmp(mnt, "/") == 0 || strcmp(mnt, "/boot") == 0 || strcmp(mnt, "/var") == 0) {
          *is_root_shared = 1U;
        }
      }
      if (target_dir && target_dir[0] == '/') {
        size_t mlen = strlen(mnt);
        if (mlen > best_match_len && strncmp(target_dir, mnt, mlen) == 0 &&
            (mlen == 1U || target_dir[mlen] == '\0' || target_dir[mlen] == '/')) {
          best_match_len = mlen;
          snprintf(fs_type, 24U, "%s", fst);
        }
      }
    }
    fclose(fp);
  }

  if (base_block && base_block[0] != '\0') {
    snprintf(path, sizeof(path), "%s/swaps", proc_root);
    fp = fopen(path, "r");
    if (fp) {
      char line[256];
      while (fgets(line, sizeof(line), fp)) {
        if (strstr(line, base_block) != NULL) {
          *is_root_shared = 1U;
          break;
        }
      }
      fclose(fp);
    }
  }
}

static void find_hwmon_temp(const char* ctrl_dir, int32_t* out_temp_mc) {
  char hwmon_dir[640];
  snprintf(hwmon_dir, sizeof(hwmon_dir), "%s/hwmon", ctrl_dir);
  DIR* d = opendir(hwmon_dir);
  if (!d) {
    /* Also check ctrl_dir/device/hwmon on some kernels */
    snprintf(hwmon_dir, sizeof(hwmon_dir), "%s/device/hwmon", ctrl_dir);
    d = opendir(hwmon_dir);
    if (!d) {
      return;
    }
  }
  struct dirent* ent;
  while ((ent = readdir(d)) != NULL) {
    if (strncmp(ent->d_name, "hwmon", 5U) != 0) {
      continue;
    }
    char tpath[800];
    snprintf(tpath, sizeof(tpath), "%s/%s/temp1_input", hwmon_dir, ent->d_name);
    int32_t mc = -1;
    if (read_i32_file(tpath, &mc) && mc > 0) {
      *out_temp_mc = mc;
      break;
    }
  }
  closedir(d);
}

static void strip_partition_suffix(const char* name, char out_base[32]) {
  snprintf(out_base, 32U, "%s", name ? name : "");
  /* nvme0n1p2 -> nvme0n1 */
  if (strncmp(out_base, "nvme", 4U) == 0) {
    char* p = strrchr(out_base, 'p');
    if (p && p > out_base + 4 && isdigit((unsigned char)p[1])) {
      *p = '\0';
    }
  }
}

static void extract_nvme_ctrl_name(const char* block_name, char ctrl[32]) {
  ctrl[0] = '\0';
  if (!block_name || strncmp(block_name, "nvme", 4U) != 0) {
    return;
  }
  const char* n = strchr(block_name + 4, 'n');
  if (!n) {
    snprintf(ctrl, 32U, "%s", block_name);
    return;
  }
  size_t len = (size_t)(n - block_name);
  if (len >= 32U) {
    len = 31U;
  }
  memcpy(ctrl, block_name, len);
  ctrl[len] = '\0';
}

int mf_os_probe_block_facts(const char* dir_path, const char* sysfs_root, const char* proc_root,
                            const char* override_block_name, mf_os_block_facts_t* out_facts) {
  if (!out_facts) {
    return -EINVAL;
  }
  memset(out_facts, 0, sizeof(*out_facts));
  out_facts->numa_node = -1;
  out_facts->temp_millicelsius = -1;

  const char* sys_root = (sysfs_root && sysfs_root[0] != '\0') ? sysfs_root : "/sys";
  const char* prc_root = (proc_root && proc_root[0] != '\0') ? proc_root : "/proc";

  struct utsname uts;
  if (uname(&uts) == 0) {
    snprintf(out_facts->kernel_release, sizeof(out_facts->kernel_release), "%s", uts.release);
  }

  /* Query directory filesystem stats (walk up to nearest existing parent if needed). */
  char probe_dir[512];
  probe_dir[0] = '\0';
  if (dir_path && dir_path[0] != '\0') {
    snprintf(probe_dir, sizeof(probe_dir), "%s", dir_path);
    struct stat st;
    while (stat(probe_dir, &st) != 0) {
      char* slash = strrchr(probe_dir, '/');
      if (!slash || slash == probe_dir) {
        snprintf(probe_dir, sizeof(probe_dir), ".");
        if (stat(probe_dir, &st) != 0) {
          probe_dir[0] = '\0';
        }
        break;
      }
      *slash = '\0';
    }
    if (probe_dir[0] != '\0') {
      out_facts->dev_major = major(st.st_dev);
      out_facts->dev_minor = minor(st.st_dev);
      struct statvfs sv;
      if (statvfs(probe_dir, &sv) == 0) {
        out_facts->fs_total_bytes = (uint64_t)sv.f_blocks * (uint64_t)sv.f_frsize;
        out_facts->fs_avail_bytes = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
      }
    }
  }

  parse_meminfo(prc_root, &out_facts->host_mem_total_bytes, &out_facts->host_mem_avail_bytes);

  char sysctl_path[512];
  snprintf(sysctl_path, sizeof(sysctl_path), "%s/sys/kernel/io_uring_disabled", prc_root);
  uint64_t disabled = 0ULL;
  if (read_u64_file(sysctl_path, &disabled)) {
    out_facts->io_uring_disabled_sysctl = (uint32_t)disabled;
  }

  /* Resolve underlying block device name (e.g. "nvme0n1"). */
  char base_block[32];
  base_block[0] = '\0';
  if (override_block_name && override_block_name[0] != '\0') {
    strip_partition_suffix(override_block_name, base_block);
  } else if (out_facts->dev_major > 0U) {
    char dev_link[512];
    char target[512];
    snprintf(dev_link, sizeof(dev_link), "%s/dev/block/%u:%u",
             sys_root, out_facts->dev_major, out_facts->dev_minor);
    ssize_t len = readlink(dev_link, target, sizeof(target) - 1U);
    if (len > 0) {
      target[len] = '\0';
      const char* bn = strrchr(target, '/');
      bn = bn ? (bn + 1) : target;
      strip_partition_suffix(bn, base_block);
    }
  }
  snprintf(out_facts->block_name, sizeof(out_facts->block_name), "%s", base_block);

  parse_mounts_and_swaps(prc_root, probe_dir, base_block, out_facts->fs_type,
                         &out_facts->is_root_or_shared_os);

  if (base_block[0] == '\0') {
    return 0;
  }

  /* Read block queue attributes from <sys_root>/block/<base_block>/queue/. */
  char qpath[640];
  uint64_t v = 0ULL;
  snprintf(qpath, sizeof(qpath), "%s/block/%s/queue/logical_block_size", sys_root, base_block);
  if (read_u64_file(qpath, &v)) out_facts->logical_block_bytes = (uint32_t)v;
  snprintf(qpath, sizeof(qpath), "%s/block/%s/queue/physical_block_size", sys_root, base_block);
  if (read_u64_file(qpath, &v)) out_facts->physical_block_bytes = (uint32_t)v;
  snprintf(qpath, sizeof(qpath), "%s/block/%s/queue/max_hw_sectors_kb", sys_root, base_block);
  if (read_u64_file(qpath, &v)) out_facts->max_hw_sectors_kb = (uint32_t)v;
  snprintf(qpath, sizeof(qpath), "%s/block/%s/queue/nr_requests", sys_root, base_block);
  if (read_u64_file(qpath, &v)) out_facts->nr_requests = (uint32_t)v;
  snprintf(qpath, sizeof(qpath), "%s/block/%s/queue/io_poll", sys_root, base_block);
  if (read_u64_file(qpath, &v)) out_facts->io_poll_enabled = (uint32_t)(v != 0ULL);
  snprintf(qpath, sizeof(qpath), "%s/block/%s/queue/rotational", sys_root, base_block);
  if (read_u64_file(qpath, &v)) out_facts->is_rotational = (uint32_t)(v != 0ULL);

  /* If NVMe namespace, probe <sys_root>/class/nvme/<ctrl>/. */
  char ctrl[32];
  extract_nvme_ctrl_name(base_block, ctrl);
  if (ctrl[0] != '\0') {
    char ctrl_dir[512];
    snprintf(ctrl_dir, sizeof(ctrl_dir), "%s/class/nvme/%s", sys_root, ctrl);
    struct stat cst;
    if (stat(ctrl_dir, &cst) == 0) {
      out_facts->is_nvme = 1U;
      char p[640];
      char txt[64];
      snprintf(p, sizeof(p), "%s/model", ctrl_dir);
      (void)read_text_file(p, out_facts->model, sizeof(out_facts->model));
      snprintf(p, sizeof(p), "%s/firmware_rev", ctrl_dir);
      (void)read_text_file(p, out_facts->firmware, sizeof(out_facts->firmware));
      snprintf(p, sizeof(p), "%s/serial", ctrl_dir);
      (void)read_text_file(p, out_facts->serial, sizeof(out_facts->serial));
      snprintf(p, sizeof(p), "%s/address", ctrl_dir);
      (void)read_text_file(p, out_facts->pci_bdf, sizeof(out_facts->pci_bdf));
      snprintf(p, sizeof(p), "%s/state", ctrl_dir);
      if (read_text_file(p, txt, sizeof(txt))) {
        out_facts->controller_live = (strcmp(txt, "live") == 0) ? 1U : 0U;
      } else {
        out_facts->controller_live = 1U; /* Older/synthetic sysfs without state file */
      }
      snprintf(p, sizeof(p), "%s/queue_count", ctrl_dir);
      if (read_u64_file(p, &v)) out_facts->queue_count = (uint32_t)v;
      snprintf(p, sizeof(p), "%s/sqsize", ctrl_dir);
      if (read_u64_file(p, &v)) out_facts->sqsize = (uint32_t)v;

      /* PCIe attributes under ctrl_dir/device/ */
      snprintf(p, sizeof(p), "%s/device/vendor", ctrl_dir);
      if (read_u64_file(p, &v)) out_facts->pci_vendor_id = (uint32_t)v;
      snprintf(p, sizeof(p), "%s/device/device", ctrl_dir);
      if (read_u64_file(p, &v)) out_facts->pci_device_id = (uint32_t)v;
      snprintf(p, sizeof(p), "%s/device/numa_node", ctrl_dir);
      (void)read_i32_file(p, &out_facts->numa_node);
      snprintf(p, sizeof(p), "%s/device/current_link_speed", ctrl_dir);
      if (read_text_file(p, txt, sizeof(txt))) {
        out_facts->pcie_gen_gtps_x10 = parse_gtps_x10(txt);
      }
      snprintf(p, sizeof(p), "%s/device/current_link_width", ctrl_dir);
      if (read_u64_file(p, &v)) out_facts->pcie_lanes = (uint32_t)v;

      find_hwmon_temp(ctrl_dir, &out_facts->temp_millicelsius);
    }
  } else {
    /* Non-NVMe block device: mark live if block sysfs exists. */
    out_facts->controller_live = (out_facts->logical_block_bytes > 0U) ? 1U : 0U;
  }

  return 0;
}

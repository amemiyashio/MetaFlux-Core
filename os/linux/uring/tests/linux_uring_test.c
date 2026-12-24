#define _GNU_SOURCE

#include "metaflux/os/linux/uring.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void write_str(const char* path, const char* content) {
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  assert(fd >= 0);
  size_t len = strlen(content);
  assert(write(fd, content, len) == (ssize_t)len);
  close(fd);
}

static void mkdir_p(const char* path) {
  char tmp[512];
  snprintf(tmp, sizeof(tmp), "%s", path);
  for (char* p = tmp + 1; *p; ++p) {
    if (*p == '/') {
      *p = '\0';
      (void)mkdir(tmp, 0700);
      *p = '/';
    }
  }
  (void)mkdir(tmp, 0700);
}

static void test_hermetic_sysfs_probe(void) {
  char root_tmpl[] = "mf_uring_sysfs_XXXXXX";
  char* root = mkdtemp(root_tmpl);
  assert(root != NULL);

  char path[640];
  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue", root);
  mkdir_p(path);
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/device", root);
  mkdir_p(path);
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/hwmon/hwmon3", root);
  mkdir_p(path);
  snprintf(path, sizeof(path), "%s/proc/sys/kernel", root);
  mkdir_p(path);

  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue/logical_block_size", root);
  write_str(path, "512\n");
  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue/physical_block_size", root);
  write_str(path, "512\n");
  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue/max_hw_sectors_kb", root);
  write_str(path, "128\n");
  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue/nr_requests", root);
  write_str(path, "256\n");
  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue/io_poll", root);
  write_str(path, "0\n");
  snprintf(path, sizeof(path), "%s/sys/block/nvme0n1/queue/rotational", root);
  write_str(path, "0\n");

  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/model", root);
  write_str(path, "WD_BLACK SN7100 1TB   \n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/firmware_rev", root);
  write_str(path, "7615M0WD\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/serial", root);
  write_str(path, "S123456789\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/address", root);
  write_str(path, "0000:02:00.0\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/state", root);
  write_str(path, "live\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/queue_count", root);
  write_str(path, "17\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/sqsize", root);
  write_str(path, "1023\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/device/vendor", root);
  write_str(path, "0x15b7\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/device/device", root);
  write_str(path, "0x5045\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/device/numa_node", root);
  write_str(path, "-1\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/device/current_link_speed", root);
  write_str(path, "16.0 GT/s PCIe\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/device/current_link_width", root);
  write_str(path, "4\n");
  snprintf(path, sizeof(path), "%s/sys/class/nvme/nvme0/hwmon/hwmon3/temp1_input", root);
  write_str(path, "43000\n");

  snprintf(path, sizeof(path), "%s/proc/meminfo", root);
  write_str(path, "MemTotal:       32099440 kB\nMemAvailable:   15419268 kB\n");
  snprintf(path, sizeof(path), "%s/proc/mounts", root);
  write_str(path, "/dev/nvme0n1p2 / xfs rw 0 0\n");
  snprintf(path, sizeof(path), "%s/proc/swaps", root);
  write_str(path, "/dev/nvme0n1p3 partition 3670012 0 10\n");
  snprintf(path, sizeof(path), "%s/proc/sys/kernel/io_uring_disabled", root);
  write_str(path, "0\n");

  char sys_root[512], proc_root[512];
  snprintf(sys_root, sizeof(sys_root), "%s/sys", root);
  snprintf(proc_root, sizeof(proc_root), "%s/proc", root);

  mf_os_block_facts_t facts;
  assert(mf_os_probe_block_facts(root, sys_root, proc_root, "nvme0n1p2", &facts) == 0);
  assert(strcmp(facts.block_name, "nvme0n1") == 0);
  assert(facts.is_nvme == 1U);
  assert(facts.is_rotational == 0U);
  assert(facts.is_root_or_shared_os == 1U);
  assert(facts.controller_live == 1U);
  assert(strcmp(facts.model, "WD_BLACK SN7100 1TB") == 0);
  assert(strcmp(facts.firmware, "7615M0WD") == 0);
  assert(strcmp(facts.pci_bdf, "0000:02:00.0") == 0);
  assert(facts.pci_vendor_id == 0x15b7U);
  assert(facts.pci_device_id == 0x5045U);
  assert(facts.pcie_gen_gtps_x10 == 160U);
  assert(facts.pcie_lanes == 4U);
  assert(facts.logical_block_bytes == 512U);
  assert(facts.queue_count == 17U);
  assert(facts.sqsize == 1023U);
  assert(facts.temp_millicelsius == 43000);
  assert(facts.host_mem_total_bytes == UINT64_C(32099440) * 1024ULL);
  assert(facts.host_mem_avail_bytes == UINT64_C(15419268) * 1024ULL);

  /* Clean up temporary fixture directory */
  char rm_cmd[640];
  snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", root);
  assert(system(rm_cmd) == 0);
}

static void test_uring_rw_roundtrip(void) {
  mf_os_uring_caps_t caps;
  mf_os_uring_probe_caps(&caps);
  assert(caps.io_uring_supported == 1U);

  char file_tmpl[] = "mf_uring_io_XXXXXX";
  int tmp_fd = mkstemp(file_tmpl);
  assert(tmp_fd >= 0);
  close(tmp_fd);

  int fd = -1, used_direct = 0;
  assert(mf_os_open_direct(file_tmpl, 1, &fd, &used_direct) == 0);
  assert(fd >= 0);

  const uint32_t chunk = 65536U;
  assert(mf_os_preallocate(fd, (uint64_t)chunk * 2ULL) == 0);
  /* Incremental range extension without rescanning from offset 0. */
  assert(mf_os_preallocate_range(fd, (uint64_t)chunk * 2ULL, (uint64_t)chunk * 2ULL) == 0);
  struct stat st_range;
  assert(fstat(fd, &st_range) == 0 && (uint64_t)st_range.st_size >= (uint64_t)chunk * 4ULL);
  assert(mf_os_preallocate_range(-1, 0ULL, chunk) == -EINVAL);
  assert(mf_os_preallocate_range(fd, 0ULL, 0ULL) == -EINVAL);

  mf_os_uring_t* ring = NULL;
  assert(mf_os_uring_create(16U, 0U, 0U, &ring) == 0);
  assert(mf_os_uring_sq_capacity(ring) >= 16U);
  assert(mf_os_uring_register_files(ring, &fd, 1U) == 0);

  uint8_t* wbuf = (uint8_t*)mf_os_aligned_alloc(4096U, chunk);
  uint8_t* rbuf = (uint8_t*)mf_os_aligned_alloc(4096U, chunk);
  assert(wbuf && rbuf);
  for (uint32_t i = 0U; i < chunk; ++i) {
    wbuf[i] = (uint8_t)((i * 37U + 13U) & 0xFFU);
    rbuf[i] = 0U;
  }

  void* reg_bases[2] = {wbuf, rbuf};
  size_t reg_lens[2] = {chunk, chunk};
  int fixed_ok = (mf_os_uring_register_buffers(ring, reg_bases, reg_lens, 2U) == 0);

  mf_os_uring_op_t wop = fixed_ok ? MF_OS_URING_OP_WRITE_FIXED : MF_OS_URING_OP_WRITE;
  mf_os_uring_op_t rop = fixed_ok ? MF_OS_URING_OP_READ_FIXED : MF_OS_URING_OP_READ;

  assert(mf_os_uring_prep_rw(ring, wop, 0, wbuf, chunk, chunk, 0U,
                             MF_OS_URING_SQE_FIXED_FILE | MF_OS_URING_SQE_LOW_IOPRIO, 101ULL) == 0);
  assert(mf_os_uring_submit_and_wait(ring, 1U) == 1);
  mf_os_uring_cqe_t cqe;
  assert(mf_os_uring_drain_cq(ring, &cqe, 1U) == 1U);
  assert(cqe.user_data == 101ULL);
  assert(cqe.res == (int32_t)chunk);

  assert(mf_os_uring_prep_rw(ring, rop, 0, rbuf, chunk, chunk, 1U,
                             MF_OS_URING_SQE_FIXED_FILE, 202ULL) == 0);
  assert(mf_os_uring_submit_and_wait(ring, 1U) == 1);
  assert(mf_os_uring_drain_cq(ring, &cqe, 1U) == 1U);
  assert(cqe.user_data == 202ULL);
  assert(cqe.res == (int32_t)chunk);
  assert(memcmp(wbuf, rbuf, chunk) == 0);

  mf_os_uring_destroy(ring);
  mf_os_aligned_free(wbuf);
  mf_os_aligned_free(rbuf);
  close(fd);
  unlink(file_tmpl);
}

static void test_truncate_and_punch_hole(void) {
  assert(mf_os_truncate(-1, 4096U) == -EINVAL);
  assert(mf_os_truncate(0, UINT64_MAX) == -EOVERFLOW);
  assert(mf_os_punch_hole(-1, 0U, 4096U) == -EINVAL);
  assert(mf_os_punch_hole(0, 0U, 0U) == -EINVAL);
  assert(mf_os_punch_hole(0, UINT64_MAX, 4096U) == -EOVERFLOW);

  char tmpl[] = "mf_uring_trunc_hole_XXXXXX";
  int tfd = mkstemp(tmpl);
  assert(tfd >= 0);
  close(tfd);

  int fd = -1, used_direct = 0;
  assert(mf_os_open_direct(tmpl, 1, &fd, &used_direct) == 0);
  assert(fd >= 0);

  const uint32_t kBlock = 65536U;
  const uint64_t kTotal = (uint64_t)kBlock * 3ULL;
  assert(mf_os_preallocate(fd, kTotal) == 0);

  uint8_t* wbuf = (uint8_t*)mf_os_aligned_alloc(4096U, kTotal);
  uint8_t* rbuf = (uint8_t*)mf_os_aligned_alloc(4096U, kTotal);
  assert(wbuf != NULL && rbuf != NULL);
  memset(wbuf, 0x3AU, kBlock);
  memset(wbuf + kBlock, 0x5BU, kBlock);
  memset(wbuf + (size_t)kBlock * 2U, 0x7CU, kBlock);
  assert(pwrite(fd, wbuf, kTotal, 0) == (ssize_t)kTotal);

  /* Punch middle 64 KiB hole while keeping file size unchanged. */
  int ph_rc = mf_os_punch_hole(fd, kBlock, kBlock);
  assert(ph_rc == 0 || ph_rc == -EOPNOTSUPP);
  struct stat st;
  assert(fstat(fd, &st) == 0 && (uint64_t)st.st_size == kTotal);
  if (ph_rc == 0) {
    memset(rbuf, 0xFF, kTotal);
    assert(pread(fd, rbuf, kTotal, 0) == (ssize_t)kTotal);
    for (uint32_t i = 0U; i < kBlock; ++i) {
      assert(rbuf[i] == 0x3AU);
      assert(rbuf[kBlock + i] == 0x00U);
      assert(rbuf[(size_t)kBlock * 2U + i] == 0x7CU);
    }
  }

  /* Partial truncate to 64 KiB preserves leading block and shrinks st_size. */
  assert(mf_os_truncate(fd, kBlock) == 0);
  assert(fstat(fd, &st) == 0 && (uint64_t)st.st_size == kBlock);
  memset(rbuf, 0, kBlock);
  assert(pread(fd, rbuf, kBlock, 0) == (ssize_t)kBlock);
  for (uint32_t i = 0U; i < kBlock; ++i) {
    assert(rbuf[i] == 0x3AU);
  }

  /* Truncate to 0 and cleanly re-preallocate. */
  assert(mf_os_truncate(fd, 0ULL) == 0);
  assert(fstat(fd, &st) == 0 && st.st_size == 0);
  assert(mf_os_preallocate_range(fd, 0ULL, kBlock) == 0);
  assert(fstat(fd, &st) == 0 && (uint64_t)st.st_size == kBlock);

  mf_os_aligned_free(wbuf);
  mf_os_aligned_free(rbuf);
  close(fd);
  unlink(tmpl);
}

int main(void) {
  test_hermetic_sysfs_probe();
  test_uring_rw_roundtrip();
  test_truncate_and_punch_hole();
  printf("[PASS] metaflux.os.linux.uring.unit\n");
  return 0;
}

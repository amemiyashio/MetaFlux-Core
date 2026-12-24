#ifndef METAFLUX_OS_LINUX_URING_H
#define METAFLUX_OS_LINUX_URING_H

/*
 * MetaFlux OS Layer — Thin Linux io_uring & Block Device Probe Primitives
 * (pure C17, POSIX/Linux libc only, zero liburing or upward dependencies).
 *
 * Scope: STRICTLY raw Linux io_uring syscalls (setup/enter/register), O_DIRECT
 * file helpers, and read-only Linux sysfs/procfs/rlimit/statvfs facts.
 * Zero KV semantics, zero NVMe tuning policy, zero hardware heuristics.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Ring creation flags */
#define MF_OS_URING_FLAG_SQPOLL       (UINT32_C(1) << 0U)
#define MF_OS_URING_FLAG_IOPOLL       (UINT32_C(1) << 1U)
#define MF_OS_URING_FLAG_COOP_TASKRUN (UINT32_C(1) << 2U)

/* Per-SQE operation types */
typedef enum mf_os_uring_op_t {
  MF_OS_URING_OP_READ = 0U,
  MF_OS_URING_OP_WRITE = 1U,
  MF_OS_URING_OP_READ_FIXED = 2U,
  MF_OS_URING_OP_WRITE_FIXED = 3U,
  MF_OS_URING_OP_FSYNC = 4U
} mf_os_uring_op_t;

/* Per-SQE submission flags */
#define MF_OS_URING_SQE_FIXED_FILE (UINT32_C(1) << 0U)
#define MF_OS_URING_SQE_LOW_IOPRIO (UINT32_C(1) << 1U)

typedef struct mf_os_uring_cqe_t {
  uint64_t user_data;
  int32_t  res;
  uint32_t flags;
} mf_os_uring_cqe_t;

typedef struct mf_os_uring_caps_t {
  uint32_t io_uring_supported;
  uint32_t sqpoll_supported;
  uint32_t iopoll_supported;
  uint32_t single_mmap;
  uint64_t rlimit_memlock_cur;
  uint64_t rlimit_memlock_max;
} mf_os_uring_caps_t;

typedef struct mf_os_block_facts_t {
  char     block_name[32];
  char     model[64];
  char     firmware[24];
  char     serial[40];
  char     pci_bdf[24];
  char     fs_type[24];
  char     kernel_release[48];
  uint32_t dev_major;
  uint32_t dev_minor;
  uint32_t pci_vendor_id;
  uint32_t pci_device_id;
  uint32_t pcie_gen_gtps_x10;
  uint32_t pcie_lanes;
  uint32_t logical_block_bytes;
  uint32_t physical_block_bytes;
  uint32_t max_hw_sectors_kb;
  uint32_t nr_requests;
  uint32_t queue_count;
  uint32_t sqsize;
  int32_t  numa_node;
  uint32_t is_nvme;
  uint32_t is_rotational;
  uint32_t is_root_or_shared_os;
  uint32_t io_poll_enabled;
  uint32_t controller_live;
  int32_t  temp_millicelsius; /* -1 if unavailable */
  uint32_t io_uring_disabled_sysctl;
  uint64_t fs_total_bytes;
  uint64_t fs_avail_bytes;
  uint64_t host_mem_total_bytes;
  uint64_t host_mem_avail_bytes;
} mf_os_block_facts_t;

typedef struct mf_os_uring_t mf_os_uring_t;

/* Probe Linux io_uring syscall support and current RLIMIT_MEMLOCK without touching disk. */
void mf_os_uring_probe_caps(mf_os_uring_caps_t* out_caps);

/* Create/destroy an io_uring instance (entries rounded up by kernel; flags = MF_OS_URING_FLAG_*). */
int  mf_os_uring_create(uint32_t entries, uint32_t flags, uint32_t sq_idle_ms,
                        mf_os_uring_t** out_ring);
void mf_os_uring_destroy(mf_os_uring_t* ring);

uint32_t mf_os_uring_sq_capacity(const mf_os_uring_t* ring);
uint32_t mf_os_uring_sq_space_left(const mf_os_uring_t* ring);

/* Register/unregister fixed files and fixed I/O buffers. Returns 0 or negative errno. */
int mf_os_uring_register_files(mf_os_uring_t* ring, const int* fds, uint32_t count);
int mf_os_uring_unregister_files(mf_os_uring_t* ring);
int mf_os_uring_register_buffers(mf_os_uring_t* ring, void* const* bases,
                                 const size_t* lengths, uint32_t count);
int mf_os_uring_unregister_buffers(mf_os_uring_t* ring);

/* Enqueue one SQE into the submission ring (does not enter kernel until submit). */
int mf_os_uring_prep_rw(mf_os_uring_t* ring, mf_os_uring_op_t op, int fd_or_slot,
                        void* buf, uint32_t len, uint64_t offset, uint16_t buf_index,
                        uint32_t sqe_flags, uint64_t user_data);

/* Flush queued SQEs and optionally wait for at least min_complete CQEs. Returns submitted count or -errno. */
int mf_os_uring_submit_and_wait(mf_os_uring_t* ring, uint32_t min_complete);

/* Drain up to max_cqes ready completions without blocking. Returns number drained. */
uint32_t mf_os_uring_drain_cq(mf_os_uring_t* ring, mf_os_uring_cqe_t* out_cqes, uint32_t max_cqes);

/* Direct I/O file & alignment helpers. */
int   mf_os_open_direct(const char* path, int create_rw, int* out_fd, int* out_used_direct);
int   mf_os_preallocate(int fd, uint64_t byte_len);
int   mf_os_preallocate_range(int fd, uint64_t offset, uint64_t len);
int   mf_os_truncate(int fd, uint64_t byte_len);
int   mf_os_punch_hole(int fd, uint64_t offset, uint64_t len);
void* mf_os_aligned_alloc(size_t alignment, size_t size);
void  mf_os_aligned_free(void* ptr);
uint64_t mf_os_monotonic_ns(void);

/* Read-only Linux sysfs/procfs/statvfs factual probe for the storage backing dir_path.
 * sysfs_root (NULL => "/sys") and proc_root (NULL => "/proc") are injectable for hermetic tests.
 * If override_block_name != NULL (tests), bypasses stat(dir_path) dev-major/minor lookup. */
int mf_os_probe_block_facts(const char* dir_path, const char* sysfs_root, const char* proc_root,
                            const char* override_block_name, mf_os_block_facts_t* out_facts);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_OS_LINUX_URING_H */

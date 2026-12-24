#define _GNU_SOURCE

#include "metaflux/os/linux/uring.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/falloc.h>
#include <linux/io_uring.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

/* Linux IOPRIO encoding: Best-Effort class (2), lowest priority (7). */
#define MF_OS_IOPRIO_BE_LOW ((uint16_t)((2U << 13U) | 7U))

struct mf_os_uring_t {
  int fd;
  uint32_t setup_flags;
  uint32_t single_mmap;
  void* sq_ring_ptr;
  size_t sq_ring_sz;
  void* cq_ring_ptr;
  size_t cq_ring_sz;
  struct io_uring_sqe* sqes;
  size_t sqes_sz;

  uint32_t* sq_head;
  uint32_t* sq_tail;
  uint32_t* sq_mask;
  uint32_t* sq_entries;
  uint32_t* sq_flags;
  uint32_t* sq_array;

  uint32_t* cq_head;
  uint32_t* cq_tail;
  uint32_t* cq_mask;
  uint32_t* cq_entries;
  struct io_uring_cqe* cqes;

  uint32_t local_sq_tail;
  uint32_t unsubmitted;
  int files_registered;
  int buffers_registered;
  int coop_taskrun;
};

static long sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
  return syscall(__NR_io_uring_setup, entries, p);
}

static long sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
  return syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, (size_t)0U);
}

static long sys_io_uring_register(int fd, uint32_t opcode, const void* arg, uint32_t nr_args) {
  return syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

uint64_t mf_os_monotonic_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

void* mf_os_aligned_alloc(size_t alignment, size_t size) {
  if (alignment < sizeof(void*)) {
    alignment = sizeof(void*);
  }
  if (size == 0U) {
    size = alignment;
  }
  void* ptr = NULL;
  if (posix_memalign(&ptr, alignment, size) != 0) {
    return NULL;
  }
  return ptr;
}

void mf_os_aligned_free(void* ptr) {
  free(ptr);
}

void mf_os_uring_probe_caps(mf_os_uring_caps_t* out_caps) {
  if (!out_caps) {
    return;
  }
  memset(out_caps, 0, sizeof(*out_caps));

  struct rlimit rl;
  if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
    out_caps->rlimit_memlock_cur = (rl.rlim_cur == RLIM_INFINITY) ? UINT64_MAX : (uint64_t)rl.rlim_cur;
    out_caps->rlimit_memlock_max = (rl.rlim_max == RLIM_INFINITY) ? UINT64_MAX : (uint64_t)rl.rlim_max;
  }

  struct io_uring_params p;
  memset(&p, 0, sizeof(p));
  int fd = (int)sys_io_uring_setup(8U, &p);
  if (fd >= 0) {
    out_caps->io_uring_supported = 1U;
    out_caps->single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) ? 1U : 0U;
    close(fd);
  } else {
    return;
  }

  memset(&p, 0, sizeof(p));
  p.flags = IORING_SETUP_SQPOLL;
  p.sq_thread_idle = 100U;
  fd = (int)sys_io_uring_setup(8U, &p);
  if (fd >= 0) {
    out_caps->sqpoll_supported = 1U;
    close(fd);
  }

  memset(&p, 0, sizeof(p));
  p.flags = IORING_SETUP_IOPOLL;
  fd = (int)sys_io_uring_setup(8U, &p);
  if (fd >= 0) {
    out_caps->iopoll_supported = 1U;
    close(fd);
  }
}

int mf_os_uring_create(uint32_t entries, uint32_t flags, uint32_t sq_idle_ms,
                       mf_os_uring_t** out_ring) {
  if (!out_ring || entries == 0U) {
    return -EINVAL;
  }
  *out_ring = NULL;
  if (entries < 8U) {
    entries = 8U;
  }

  struct io_uring_params p;
  memset(&p, 0, sizeof(p));
  if ((flags & MF_OS_URING_FLAG_SQPOLL) != 0U) {
    p.flags |= IORING_SETUP_SQPOLL;
    p.sq_thread_idle = (sq_idle_ms > 0U) ? sq_idle_ms : 1000U;
  }
  if ((flags & MF_OS_URING_FLAG_IOPOLL) != 0U) {
    p.flags |= IORING_SETUP_IOPOLL;
  }
  int used_coop = 0;
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
  if ((flags & MF_OS_URING_FLAG_COOP_TASKRUN) != 0U &&
      (flags & MF_OS_URING_FLAG_SQPOLL) == 0U) {
    p.flags |= IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
    used_coop = 1;
  }
#endif

  int fd = (int)sys_io_uring_setup(entries, &p);
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
  if (fd < 0 && used_coop && errno == EINVAL) {
    memset(&p, 0, sizeof(p));
    if ((flags & MF_OS_URING_FLAG_IOPOLL) != 0U) {
      p.flags |= IORING_SETUP_IOPOLL;
    }
    used_coop = 0;
    fd = (int)sys_io_uring_setup(entries, &p);
  }
#endif
  if (fd < 0) {
    return -errno;
  }

  mf_os_uring_t* r = (mf_os_uring_t*)calloc(1U, sizeof(*r));
  if (!r) {
    close(fd);
    return -ENOMEM;
  }
  r->fd = fd;
  r->setup_flags = flags;
  r->single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) ? 1U : 0U;
  r->coop_taskrun = used_coop;

  size_t sq_sz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
  size_t cq_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
  if (r->single_mmap) {
    if (cq_sz > sq_sz) {
      sq_sz = cq_sz;
    }
    cq_sz = sq_sz;
  }

  r->sq_ring_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        fd, IORING_OFF_SQ_RING);
  if (r->sq_ring_ptr == MAP_FAILED) {
    int err = -errno;
    r->sq_ring_ptr = NULL;
    mf_os_uring_destroy(r);
    return err;
  }
  r->sq_ring_sz = sq_sz;

  if (r->single_mmap) {
    r->cq_ring_ptr = r->sq_ring_ptr;
    r->cq_ring_sz = sq_sz;
  } else {
    r->cq_ring_ptr = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          fd, IORING_OFF_CQ_RING);
    if (r->cq_ring_ptr == MAP_FAILED) {
      int err = -errno;
      r->cq_ring_ptr = NULL;
      mf_os_uring_destroy(r);
      return err;
    }
    r->cq_ring_sz = cq_sz;
  }

  r->sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
  r->sqes = (struct io_uring_sqe*)mmap(NULL, r->sqes_sz, PROT_READ | PROT_WRITE,
                                       MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (r->sqes == MAP_FAILED) {
    int err = -errno;
    r->sqes = NULL;
    mf_os_uring_destroy(r);
    return err;
  }

  uint8_t* sq_base = (uint8_t*)r->sq_ring_ptr;
  uint8_t* cq_base = (uint8_t*)r->cq_ring_ptr;
  r->sq_head = (uint32_t*)(void*)(sq_base + p.sq_off.head);
  r->sq_tail = (uint32_t*)(void*)(sq_base + p.sq_off.tail);
  r->sq_mask = (uint32_t*)(void*)(sq_base + p.sq_off.ring_mask);
  r->sq_entries = (uint32_t*)(void*)(sq_base + p.sq_off.ring_entries);
  r->sq_flags = (uint32_t*)(void*)(sq_base + p.sq_off.flags);
  r->sq_array = (uint32_t*)(void*)(sq_base + p.sq_off.array);

  r->cq_head = (uint32_t*)(void*)(cq_base + p.cq_off.head);
  r->cq_tail = (uint32_t*)(void*)(cq_base + p.cq_off.tail);
  r->cq_mask = (uint32_t*)(void*)(cq_base + p.cq_off.ring_mask);
  r->cq_entries = (uint32_t*)(void*)(cq_base + p.cq_off.ring_entries);
  r->cqes = (struct io_uring_cqe*)(void*)(cq_base + p.cq_off.cqes);

  r->local_sq_tail = *r->sq_tail;
  *out_ring = r;
  return 0;
}

void mf_os_uring_destroy(mf_os_uring_t* ring) {
  if (!ring) {
    return;
  }
  if (ring->buffers_registered) {
    (void)mf_os_uring_unregister_buffers(ring);
  }
  if (ring->files_registered) {
    (void)mf_os_uring_unregister_files(ring);
  }
  if (ring->sqes) {
    munmap(ring->sqes, ring->sqes_sz);
  }
  if (ring->cq_ring_ptr && !ring->single_mmap) {
    munmap(ring->cq_ring_ptr, ring->cq_ring_sz);
  }
  if (ring->sq_ring_ptr) {
    munmap(ring->sq_ring_ptr, ring->sq_ring_sz);
  }
  if (ring->fd >= 0) {
    close(ring->fd);
  }
  free(ring);
}

uint32_t mf_os_uring_sq_capacity(const mf_os_uring_t* ring) {
  return ring ? *ring->sq_entries : 0U;
}

uint32_t mf_os_uring_sq_space_left(const mf_os_uring_t* ring) {
  if (!ring) {
    return 0U;
  }
  uint32_t head = __atomic_load_n(ring->sq_head, __ATOMIC_ACQUIRE);
  uint32_t used = ring->local_sq_tail - head;
  uint32_t cap = *ring->sq_entries;
  return (used < cap) ? (cap - used) : 0U;
}

int mf_os_uring_register_files(mf_os_uring_t* ring, const int* fds, uint32_t count) {
  if (!ring || !fds || count == 0U) {
    return -EINVAL;
  }
  if (ring->files_registered) {
    (void)mf_os_uring_unregister_files(ring);
  }
  if (sys_io_uring_register(ring->fd, IORING_REGISTER_FILES, fds, count) < 0) {
    return -errno;
  }
  ring->files_registered = 1;
  return 0;
}

int mf_os_uring_unregister_files(mf_os_uring_t* ring) {
  if (!ring || !ring->files_registered) {
    return 0;
  }
  ring->files_registered = 0;
  if (sys_io_uring_register(ring->fd, IORING_UNREGISTER_FILES, NULL, 0U) < 0) {
    return -errno;
  }
  return 0;
}

int mf_os_uring_register_buffers(mf_os_uring_t* ring, void* const* bases,
                                 const size_t* lengths, uint32_t count) {
  if (!ring || !bases || !lengths || count == 0U || count > 1024U) {
    return -EINVAL;
  }
  if (ring->buffers_registered) {
    (void)mf_os_uring_unregister_buffers(ring);
  }
  struct iovec* iovs = (struct iovec*)calloc(count, sizeof(*iovs));
  if (!iovs) {
    return -ENOMEM;
  }
  for (uint32_t i = 0U; i < count; ++i) {
    iovs[i].iov_base = bases[i];
    iovs[i].iov_len = lengths[i];
  }
  long rc = sys_io_uring_register(ring->fd, IORING_REGISTER_BUFFERS, iovs, count);
  int err = (rc < 0) ? -errno : 0;
  free(iovs);
  if (err == 0) {
    ring->buffers_registered = 1;
  }
  return err;
}

int mf_os_uring_unregister_buffers(mf_os_uring_t* ring) {
  if (!ring || !ring->buffers_registered) {
    return 0;
  }
  ring->buffers_registered = 0;
  if (sys_io_uring_register(ring->fd, IORING_UNREGISTER_BUFFERS, NULL, 0U) < 0) {
    return -errno;
  }
  return 0;
}

int mf_os_uring_prep_rw(mf_os_uring_t* ring, mf_os_uring_op_t op, int fd_or_slot,
                        void* buf, uint32_t len, uint64_t offset, uint16_t buf_index,
                        uint32_t sqe_flags, uint64_t user_data) {
  if (!ring) {
    return -EINVAL;
  }
  if (mf_os_uring_sq_space_left(ring) == 0U) {
    return -ENOSPC;
  }
  uint32_t idx = ring->local_sq_tail & *ring->sq_mask;
  struct io_uring_sqe* sqe = &ring->sqes[idx];
  memset(sqe, 0, sizeof(*sqe));
  switch (op) {
    case MF_OS_URING_OP_READ:
      sqe->opcode = IORING_OP_READ;
      break;
    case MF_OS_URING_OP_WRITE:
      sqe->opcode = IORING_OP_WRITE;
      break;
    case MF_OS_URING_OP_READ_FIXED:
      sqe->opcode = IORING_OP_READ_FIXED;
      sqe->buf_index = buf_index;
      break;
    case MF_OS_URING_OP_WRITE_FIXED:
      sqe->opcode = IORING_OP_WRITE_FIXED;
      sqe->buf_index = buf_index;
      break;
    case MF_OS_URING_OP_FSYNC:
      sqe->opcode = IORING_OP_FSYNC;
      break;
    default:
      return -EINVAL;
  }
  if ((sqe_flags & MF_OS_URING_SQE_FIXED_FILE) != 0U) {
    sqe->flags |= IOSQE_FIXED_FILE;
  }
  if ((sqe_flags & MF_OS_URING_SQE_LOW_IOPRIO) != 0U) {
    sqe->ioprio = MF_OS_IOPRIO_BE_LOW;
  }
  sqe->fd = fd_or_slot;
  sqe->off = offset;
  sqe->addr = (uint64_t)(uintptr_t)buf;
  sqe->len = len;
  sqe->user_data = user_data;

  ring->sq_array[idx] = idx;
  ring->local_sq_tail++;
  ring->unsubmitted++;
  return 0;
}

int mf_os_uring_submit_and_wait(mf_os_uring_t* ring, uint32_t min_complete) {
  if (!ring) {
    return -EINVAL;
  }
  uint32_t to_submit = ring->unsubmitted;
  if (to_submit > 0U) {
    __atomic_store_n(ring->sq_tail, ring->local_sq_tail, __ATOMIC_RELEASE);
    ring->unsubmitted = 0U;
  }

  uint32_t enter_flags = 0U;
  if ((ring->setup_flags & MF_OS_URING_FLAG_SQPOLL) != 0U) {
    if ((__atomic_load_n(ring->sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) != 0U) {
      enter_flags |= IORING_ENTER_SQ_WAKEUP;
    }
    if (min_complete > 0U) {
      enter_flags |= IORING_ENTER_GETEVENTS;
    }
    if (enter_flags == 0U) {
      return (int)to_submit;
    }
    long rc;
    do {
      rc = sys_io_uring_enter(ring->fd, 0U, min_complete, enter_flags);
    } while (rc < 0 && errno == EINTR);
    return (rc < 0) ? -errno : (int)to_submit;
  }

  if (min_complete > 0U || (ring->setup_flags & MF_OS_URING_FLAG_IOPOLL) != 0U) {
    enter_flags |= IORING_ENTER_GETEVENTS;
  }
  if (to_submit == 0U && enter_flags == 0U) {
    return 0;
  }
  long rc;
  do {
    rc = sys_io_uring_enter(ring->fd, to_submit, min_complete, enter_flags);
  } while (rc < 0 && errno == EINTR);
  return (rc < 0) ? -errno : (int)rc;
}

uint32_t mf_os_uring_drain_cq(mf_os_uring_t* ring, mf_os_uring_cqe_t* out_cqes, uint32_t max_cqes) {
  if (!ring || !out_cqes || max_cqes == 0U) {
    return 0U;
  }
  uint32_t head = *ring->cq_head;
  uint32_t tail = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
#if defined(IORING_SQ_TASKRUN)
  if (head == tail && ring->coop_taskrun &&
      (__atomic_load_n(ring->sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_TASKRUN) != 0U) {
    (void)sys_io_uring_enter(ring->fd, 0U, 0U, IORING_ENTER_GETEVENTS);
    tail = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
  }
#endif
  uint32_t count = 0U;
  while (head != tail && count < max_cqes) {
    struct io_uring_cqe* cqe = &ring->cqes[head & *ring->cq_mask];
    out_cqes[count].user_data = cqe->user_data;
    out_cqes[count].res = cqe->res;
    out_cqes[count].flags = cqe->flags;
    ++head;
    ++count;
  }
  if (count > 0U) {
    __atomic_store_n(ring->cq_head, head, __ATOMIC_RELEASE);
  }
  return count;
}

int mf_os_open_direct(const char* path, int create_rw, int* out_fd, int* out_used_direct) {
  if (!path || !out_fd) {
    return -EINVAL;
  }
  *out_fd = -1;
  if (out_used_direct) {
    *out_used_direct = 0;
  }
  int base_flags = (create_rw ? (O_RDWR | O_CREAT) : O_RDONLY) | O_CLOEXEC;
  int fd = open(path, base_flags | O_DIRECT, 0600);
  if (fd >= 0) {
    *out_fd = fd;
    if (out_used_direct) {
      *out_used_direct = 1;
    }
    return 0;
  }
  if (errno == EINVAL || errno == EOPNOTSUPP) {
    fd = open(path, base_flags, 0600);
    if (fd >= 0) {
      *out_fd = fd;
      return 0;
    }
  }
  return -errno;
}

int mf_os_preallocate(int fd, uint64_t byte_len) {
  if (fd < 0 || byte_len == 0U) {
    return -EINVAL;
  }
  if (fallocate(fd, 0, 0, (off_t)byte_len) == 0) {
    return 0;
  }
  if (errno == EOPNOTSUPP || errno == ENOSYS) {
    if (ftruncate(fd, (off_t)byte_len) == 0) {
      return 0;
    }
  }
  return -errno;
}

int mf_os_preallocate_range(int fd, uint64_t offset, uint64_t len) {
  if (fd < 0 || len == 0U) {
    return -EINVAL;
  }
  if (offset > (uint64_t)INT64_MAX || len > (uint64_t)INT64_MAX - offset) {
    return -EOVERFLOW;
  }
  if (fallocate(fd, 0, (off_t)offset, (off_t)len) == 0) {
    return 0;
  }
  if (errno == EOPNOTSUPP || errno == ENOSYS) {
    const off_t end_off = (off_t)(offset + len);
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size >= end_off) {
      return 0;
    }
    if (ftruncate(fd, end_off) == 0) {
      return 0;
    }
  }
  return -errno;
}

int mf_os_truncate(int fd, uint64_t byte_len) {
  if (fd < 0) {
    return -EINVAL;
  }
  if (byte_len > (uint64_t)INT64_MAX) {
    return -EOVERFLOW;
  }
  while (ftruncate(fd, (off_t)byte_len) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return -errno;
  }
  return 0;
}

int mf_os_punch_hole(int fd, uint64_t offset, uint64_t len) {
  if (fd < 0 || len == 0U) {
    return -EINVAL;
  }
  if (offset > (uint64_t)INT64_MAX || len > (uint64_t)INT64_MAX - offset) {
    return -EOVERFLOW;
  }
#if defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
  while (fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)offset, (off_t)len) !=
         0) {
    if (errno == EINTR) {
      continue;
    }
    return -errno;
  }
  return 0;
#else
  return -EOPNOTSUPP;
#endif
}

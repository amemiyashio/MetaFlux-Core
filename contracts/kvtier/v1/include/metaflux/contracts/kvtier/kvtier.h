#ifndef METAFLUX_CONTRACTS_KVTIER_KVTIER_H
#define METAFLUX_CONTRACTS_KVTIER_KVTIER_H

/*
 * MetaFlux Layer 0 Contract — KV-on-NVMe Tiering, Async Block I/O, and
 * NVMe Self-Check / Calibration / Optimal Configuration ABI (v1, pure C17).
 *
 * Design invariants:
 *   - Pure C17 header with zero upward links and zero SDK dependencies.
 *   - Per-request status occupies an isolated 64-byte cache line (inspired by
 *     MFlashKV IoStatus) to prevent false sharing across worker/accelerator cores.
 *   - Key namespace supports KV chunks (P1/P2) and reserves MoE expert weights (P4).
 */

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MF_KVTIER_SCHEMA_VERSION UINT32_C(1)
#define MF_NVME_MAX_CALIB_POINTS UINT32_C(24)

/* Key namespace selector (reserves MoE expert weight tiering for P4 without ABI break). */
typedef enum mf_kv_namespace_t {
  MF_KV_NS_KV_PREFIX = 0U,
  MF_KV_NS_KV_VIRTUAL = 1U,
  MF_KV_NS_MOE_EXPERT = 2U
} mf_kv_namespace_t;

typedef enum mf_kv_io_op_t {
  MF_KV_IO_READ = 0U,
  MF_KV_IO_WRITE = 1U
} mf_kv_io_op_t;

typedef enum mf_kv_io_code_t {
  MF_KV_IO_PENDING = 0U,
  MF_KV_IO_SUCCESS = 1U,
  MF_KV_IO_DEVICE_ERROR = 2U,
  MF_KV_IO_TRANSPORT_ERROR = 3U,
  MF_KV_IO_NOT_COMPLETED = 4U
} mf_kv_io_code_t;

/* 32-byte chunk request descriptor (file offset + caller-owned 4 KiB-aligned buffer). */
typedef struct mf_kv_chunk_req_v1 {
  uint64_t file_offset;
  void*    buffer;
  uint32_t byte_len;
  uint32_t flags;
  uint64_t user_tag;
} mf_kv_chunk_req_v1;

/* Isolated 64-byte per-request status record (matches MFlashKV cache-line discipline). */
typedef struct mf_kv_status_v1 {
  alignas(64) uint32_t code;       /* mf_kv_io_code_t */
  int32_t  os_errno;               /* 0 on success, positive errno on failure */
  uint32_t bytes_transferred;
  uint32_t latency_us;
  uint64_t user_tag;
  uint8_t  reserved[40];
} mf_kv_status_v1;

typedef struct mf_kv_batch_v1 {
  const mf_kv_chunk_req_v1* items;
  const uint32_t*           count_ptr; /* indirect scalar for graph-replay compatibility */
  uint32_t                  capacity;
  uint32_t                  op;        /* mf_kv_io_op_t */
  mf_kv_status_v1*          results;
  uint64_t                  deadline_ns;
} mf_kv_batch_v1;

/* Content-addressed chunk key for persistent prefix & virtual KV store. */
typedef struct mf_kv_key_v1 {
  uint64_t model_hash;
  uint64_t prefix_hash;
  uint32_t layer_id;
  uint32_t chunk_index;
  uint16_t kv_dtype;
  uint16_t namespace_id; /* mf_kv_namespace_t */
  uint32_t reserved;
} mf_kv_key_v1;

/* ---------------- NVMe Self-Check, Calibration & Optimal Config ABI ---------------- */

typedef enum mf_nvme_health_state_t {
  MF_NVME_HEALTH_HEALTHY = 0U,        /* Full tiering eligible (persist + tiered decode) */
  MF_NVME_HEALTH_DEGRADED = 1U,       /* Eligible with throttled/degraded parameters */
  MF_NVME_HEALTH_READ_ONLY_ONLY = 2U, /* Read existing cache only; writes inhibited */
  MF_NVME_HEALTH_UNAVAILABLE = 3U     /* Bypass NVMe cleanly; fallback to RAM-only */
} mf_nvme_health_state_t;

typedef enum mf_nvme_io_engine_t {
  MF_NVME_ENGINE_PREAD = 0U,
  MF_NVME_ENGINE_IO_URING = 1U
} mf_nvme_io_engine_t;

typedef enum mf_nvme_dma_mode_t {
  MF_NVME_DMA_STAGED_COPY = 0U,   /* Anonymous RAM + parallel memcpy into GPU buffer */
  MF_NVME_DMA_IMPORTED_HOST = 1U, /* Anonymous RAM imported as GPU ImportedHost (zero-copy) */
  MF_NVME_DMA_DIRECT_GPU = 2U     /* Direct O_DIRECT DMA into GPU/KFD buffer (S1 verified) */
} mf_nvme_dma_mode_t;

typedef enum mf_nvme_tier_mode_t {
  MF_NVME_TIER_DISABLED = 0U,
  MF_NVME_TIER_PERSIST_ONLY = 1U,
  MF_NVME_TIER_FULL_TIERED = 2U
} mf_nvme_tier_mode_t;

/* Calibration point flags */
#define MF_NVME_CALIB_FLAG_FIXED_BUF (UINT32_C(1) << 0U)
#define MF_NVME_CALIB_FLAG_SQPOLL    (UINT32_C(1) << 1U)
#define MF_NVME_CALIB_FLAG_SEQ       (UINT32_C(1) << 2U)

/* Decision / degradation reason bitmask (for explainable startup diagnostics). */
#define MF_NVME_REASON_ROTATIONAL_DISK     (UINT64_C(1) << 0U)
#define MF_NVME_REASON_CONTROLLER_NOT_LIVE (UINT64_C(1) << 1U)
#define MF_NVME_REASON_NO_IO_URING         (UINT64_C(1) << 2U)
#define MF_NVME_REASON_NO_O_DIRECT         (UINT64_C(1) << 3U)
#define MF_NVME_REASON_MEMLOCK_CAPPED      (UINT64_C(1) << 4U)
#define MF_NVME_REASON_LOW_DISK_SPACE      (UINT64_C(1) << 5U)
#define MF_NVME_REASON_THERMAL_WARN        (UINT64_C(1) << 6U)
#define MF_NVME_REASON_SMART_WEAR_WARN     (UINT64_C(1) << 7U)
#define MF_NVME_REASON_PCIE_DOWNGRADED     (UINT64_C(1) << 8U)
#define MF_NVME_REASON_RW_INTERFERENCE     (UINT64_C(1) << 9U)
#define MF_NVME_REASON_ROOT_SHARED_OS_DISK (UINT64_C(1) << 10U)
#define MF_NVME_REASON_CACHE_HIT           (UINT64_C(1) << 11U)
#define MF_NVME_REASON_CALIBRATED_LIVE     (UINT64_C(1) << 12U)
#define MF_NVME_REASON_STATIC_FALLBACK     (UINT64_C(1) << 13U)
#define MF_NVME_REASON_DIRECT_GPU_DMA      (UINT64_C(1) << 14U)
#define MF_NVME_REASON_LOW_BANDWIDTH_DISK  (UINT64_C(1) << 15U)

typedef struct mf_nvme_device_info_v1 {
  uint32_t struct_size;
  uint32_t schema_version;
  char     model[64];
  char     firmware[24];
  char     serial[40];
  char     pci_bdf[24];
  char     fs_type[24];
  char     kernel_release[48];
  char     block_name[32];       /* e.g. "nvme0n1" */
  uint32_t pci_vendor_id;
  uint32_t pci_device_id;
  uint32_t pcie_gen_gtps_x10;    /* e.g. 160 => 16.0 GT/s */
  uint32_t pcie_lanes;           /* e.g. 4 */
  uint32_t logical_block_bytes;  /* 512 or 4096 */
  uint32_t physical_block_bytes;
  uint32_t max_hw_sectors_kb;
  uint32_t queue_count;
  uint32_t sqsize;
  int32_t  numa_node;
  uint32_t is_nvme;
  uint32_t is_rotational;
  uint32_t is_root_or_shared_os;
  uint32_t io_poll_enabled;
  uint32_t controller_live;
  int32_t  temp_millicelsius;    /* -1 if unknown */
  uint32_t smart_available;
  uint32_t smart_pct_used;       /* 0..100+ */
  uint32_t smart_avail_spare;    /* 0..100 */
  uint32_t io_uring_enabled;
  uint32_t sqpoll_supported;
  uint32_t o_direct_supported;
  uint32_t direct_gpu_dma_probed;
  uint32_t direct_gpu_dma_ok;
  uint64_t rlimit_memlock_bytes;
  uint64_t fs_total_bytes;
  uint64_t fs_avail_bytes;
  uint64_t host_mem_total_bytes;
  uint64_t host_mem_avail_bytes;
} mf_nvme_device_info_v1;

typedef struct mf_nvme_calib_point_v1 {
  uint32_t block_bytes;
  uint32_t queue_depth;
  uint32_t is_write;
  uint32_t flags; /* MF_NVME_CALIB_FLAG_* */
  uint32_t bw_mbps;
  uint32_t iops;
  uint32_t p50_us;
  uint32_t p99_us;
} mf_nvme_calib_point_v1;

typedef struct mf_nvme_calib_metrics_v1 {
  uint32_t struct_size;
  uint32_t schema_version;
  uint32_t valid;
  uint32_t seq_read_mbps;
  uint32_t seq_write_mbps;
  uint32_t rw_interference_p99_x100; /* 100 => 1.00x (no interference) */
  uint32_t fixed_buf_gain_pct;
  uint32_t sqpoll_gain_pct;
  uint32_t calib_bytes_written;
  uint32_t calib_duration_ms;
  uint32_t point_count;
  mf_nvme_calib_point_v1 points[MF_NVME_MAX_CALIB_POINTS];
} mf_nvme_calib_metrics_v1;

typedef struct mf_nvme_policy_bounds_v1 {
  uint32_t struct_size;
  uint32_t target_p99_us;            /* 0 => default 1200 us */
  uint32_t min_chunk_bytes;          /* 0 => default 4096 */
  uint32_t max_chunk_bytes;          /* 0 => default 262144 */
  uint32_t knee_bw_ratio_pct;        /* 0 => default 75 (% of peak random read BW) */
  uint32_t max_read_qd;              /* 0 => default 32 */
  uint32_t max_write_qd;             /* 0 => default 8 */
  uint32_t min_free_disk_pct;        /* 0 => default 15 */
  uint64_t min_free_disk_bytes;      /* 0 => default 32 GiB */
  uint64_t max_disk_quota_bytes;     /* 0 => default 100 GiB */
  uint64_t max_hot_pool_bytes;       /* 0 => auto from MemAvailable (35%, capped 8 GiB) */
  uint64_t max_daily_write_bytes;    /* 0 => default 200 GiB/day */
  uint32_t thermal_warn_millic;      /* 0 => default 75000 (75 C) */
  uint32_t thermal_crit_millic;      /* 0 => default 85000 (85 C) */
  uint32_t allow_gpu_imported_host;  /* 1 => prefer IMPORTED_HOST when S1 fails */
} mf_nvme_policy_bounds_v1;

typedef struct mf_nvme_optimal_config_v1 {
  uint32_t struct_size;
  uint32_t schema_version;
  uint32_t health_state;              /* mf_nvme_health_state_t */
  uint32_t effective_tier_mode;       /* mf_nvme_tier_mode_t */
  uint32_t io_engine;                 /* mf_nvme_io_engine_t */
  uint32_t dma_mode;                  /* mf_nvme_dma_mode_t */
  uint32_t chunk_bytes;
  uint32_t read_qd;
  uint32_t write_qd;
  uint32_t write_ioprio_low;
  uint32_t use_o_direct;
  uint32_t use_fixed_buffers;
  uint32_t fixed_buffer_budget_bytes;
  uint32_t use_sqpoll;
  uint32_t use_iopoll;
  uint32_t prefetch_chunks_ahead;
  uint32_t min_sparse_ctx_tokens;
  uint32_t expected_chunk_p50_us;
  uint32_t expected_chunk_bw_mbps;
  uint64_t hot_pool_bytes;
  uint64_t disk_quota_bytes;
  uint64_t daily_write_budget_bytes;
  uint64_t reason_flags;              /* MF_NVME_REASON_* */
  uint64_t calibrated_epoch_sec;
  char     fingerprint_hex[65];
} mf_nvme_optimal_config_v1;

typedef struct mf_nvme_selfcheck_report_v1 {
  uint32_t                  struct_size;
  uint32_t                  schema_version;
  uint32_t                  from_cache;
  uint32_t                  calibration_ran;
  char                      target_dir[512];
  char                      cache_path[512];
  mf_nvme_device_info_v1    device;
  mf_nvme_calib_metrics_v1  metrics;
  mf_nvme_optimal_config_v1 config;
} mf_nvme_selfcheck_report_v1;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(mf_kv_chunk_req_v1) == 32U, "mf_kv_chunk_req_v1 must be 32 bytes");
_Static_assert(sizeof(mf_kv_status_v1) == 64U, "mf_kv_status_v1 must be 64 bytes");
_Static_assert(alignof(mf_kv_status_v1) == 64U, "mf_kv_status_v1 must be 64-byte aligned");
_Static_assert(sizeof(mf_kv_key_v1) == 32U, "mf_kv_key_v1 must be 32 bytes");
#elif defined(__cplusplus)
static_assert(sizeof(mf_kv_chunk_req_v1) == 32U, "mf_kv_chunk_req_v1 must be 32 bytes");
static_assert(sizeof(mf_kv_status_v1) == 64U, "mf_kv_status_v1 must be 64 bytes");
static_assert(alignof(mf_kv_status_v1) == 64U, "mf_kv_status_v1 must be 64-byte aligned");
static_assert(sizeof(mf_kv_key_v1) == 32U, "mf_kv_key_v1 must be 32 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_KVTIER_KVTIER_H */

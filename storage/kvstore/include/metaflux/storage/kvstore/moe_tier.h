#ifndef METAFLUX_TRANSPORTS_MOE_TIER_H
#define METAFLUX_TRANSPORTS_MOE_TIER_H

/*
 * MetaFlux Transport Layer (P4) — MoE Expert Weight NVMe Tiering Engine
 * (pure C17, reusing MF_KV_NS_MOE_EXPERT + mf_nvme_optimal_config_v1 +
 * ImportedHost zero-copy GPU BDA + dual-ring io_uring blockio).
 *
 * Enables 32 GiB UMA APUs (e.g. Radeon 780M) to serve large sparse MoE models
 * larger than physical RAM by keeping Zipfian-hot experts in a bounded GPU/RAM
 * ImportedHost slab and streaming cold Top-K routed experts asynchronously from
 * NVMe overlapped with layer attention / previous-layer FFN.
 */

#include <stddef.h>
#include <stdint.h>

#include "metaflux/contracts/storage/storage.h"
#include "metaflux/storage/kvstore/kv_pager.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MF_MOE_MAX_TOPK 32U
/* Bit 30 of hot_slot_id indicates the expert resides directly in the Zero-Copy
 * GPU-Direct Host-DRAM L2 slab (l2_gpu_va + (slot & 0x3FFFFFFF) * expert_bytes_aligned). */
#define MF_MOE_SLOT_L2_BIT 0x40000000U

typedef struct mf_moe_tier mf_moe_tier_t;

typedef struct mf_moe_tier_opts_s {
  const char* tier_dir;
  const char* cache_dir; /* optional */
  const mf_nvme_optimal_config_v1* explicit_config; /* NULL => auto resolve */
  mf_kv_gpu_register_fn gpu_register;
  void* gpu_register_ctx;
  uint32_t num_layers;
  uint32_t num_experts_per_layer;
  uint32_t expert_bytes;            /* aligned up to 4096 internally */
  uint32_t hot_expert_slots;        /* 0 => derive from hot_pool_bytes */
  uint8_t verify_crc32_on_load;     /* 1 => validate CRC32 after NVMe DMA */
  uint8_t quick_calibrate;
  uint8_t skip_calibration;
  uint8_t l2_gpu_direct;            /* 1 => register l2_base via gpu_register for 0B L2 hits */
  uint64_t l2_cache_bytes;          /* 0 => disabled; >0 => 2MiB-THP Host-DRAM L2 cache */
  mf_kv_gpu_unregister_fn gpu_unregister;
  void* l1_external_host_ptr;       /* optional caller-owned GPU-native HostCached/ReBAR L1 slab */
  uint64_t l1_external_gpu_va;      /* GPU BDA of l1_external_host_ptr */
  uint32_t l1_promote_threshold;    /* 0 => off; >=2 => promote Zipfian-hot L2 experts to L1 slab */
} mf_moe_tier_opts_t;

typedef struct mf_moe_expert_view_s {
  void* host_ptr;
  uint64_t gpu_va;
  uint32_t hot_slot_id;
  uint32_t layer_id;
  uint32_t expert_id;
  uint32_t byte_len;
  uint8_t was_hot_hit;
  uint8_t reserved[7];
} mf_moe_expert_view_t;

typedef struct mf_moe_tier_stats_s {
  uint32_t num_layers;
  uint32_t num_experts_per_layer;
  uint32_t expert_bytes_aligned;
  uint32_t hot_expert_slots;
  uint32_t resident_experts;
  uint32_t pinned_experts;
  uint32_t stored_experts;
  uint32_t namespace_id; /* always MF_KV_NS_MOE_EXPERT */
  uint64_t hot_slab_bytes;
  uint64_t base_gpu_va;
  uint64_t hot_hits;
  uint64_t cold_loads;
  uint64_t evictions;
  uint64_t bytes_dma_read;
  uint64_t bytes_dma_written;
  uint8_t gpu_va_registered;
  uint8_t using_io_uring;
  uint8_t using_o_direct;
  uint8_t l2_gpu_va_registered;
  uint32_t l2_expert_slots;
  uint32_t l2_resident_experts;
  uint64_t l2_cache_bytes;
  uint64_t l2_gpu_va;
  uint64_t l2_hits;
  uint64_t l2_zero_copy_hits;
  uint64_t l1_promotions;
  uint8_t l1_external_backing;
  uint8_t reserved_stats[7];
} mf_moe_tier_stats_t;

typedef struct mf_moe_prefetch_handle_s {
  uint32_t layer_id;
  uint32_t req_count;
  uint32_t io_count;
  uint32_t io_count_indirect;
  uint32_t active;
  uint32_t req_expert_ids[MF_MOE_MAX_TOPK];
  uint32_t req_global_idx[MF_MOE_MAX_TOPK];
  uint32_t req_slot_id[MF_MOE_MAX_TOPK];
  uint8_t req_was_hit[MF_MOE_MAX_TOPK];
  uint32_t io_global_idx[MF_MOE_MAX_TOPK];
  uint32_t io_l2_slot[MF_MOE_MAX_TOPK];
  mf_kv_chunk_req_v1 io_reqs[MF_MOE_MAX_TOPK];
  mf_kv_status_v1 io_statuses[MF_MOE_MAX_TOPK];
  mf_kv_batch_v1 batch;
} mf_moe_prefetch_handle_t;

void mf_moe_tier_opts_init_default(mf_moe_tier_opts_t* out_opts,
                                   const char* tier_dir, uint32_t num_layers,
                                   uint32_t num_experts_per_layer,
                                   uint32_t expert_bytes);

int mf_moe_tier_open(const mf_moe_tier_opts_t* opts, mf_moe_tier_t** out_tier);
void mf_moe_tier_close(mf_moe_tier_t* tier);

/* Persist an expert's weight tensor into the cold NVMe store (read-only after load). */
int mf_moe_tier_store_expert(mf_moe_tier_t* tier, uint32_t layer_id,
                             uint32_t expert_id, const void* weight_data,
                             uint32_t byte_len);

/* Bulk-persist contiguous experts [start_expert, start_expert + count) via
 * double-buffered anonymous-RAM staging and coalesced async io_uring writes. */
int mf_moe_tier_store_experts_batch(mf_moe_tier_t* tier, uint32_t layer_id,
                                    uint32_t start_expert, uint32_t count,
                                    const void* base_weights,
                                    size_t expert_stride_bytes,
                                    uint32_t byte_len);

/* Stage 1 (Non-blocking): Submit async NVMe->ImportedHost DMA for cold experts
 * in layer_id's Top-K routed set; hot experts are pinned immediately. */
int mf_moe_tier_begin_prefetch(mf_moe_tier_t* tier, uint32_t layer_id,
                               const uint32_t* expert_ids, uint32_t top_k,
                               uint64_t deadline_ns,
                               mf_moe_prefetch_handle_t* out_handle);

/* Stage 2: Wait for in-flight NVMe DMAs and return GPU-visible expert views. */
int mf_moe_tier_finish_prefetch(mf_moe_tier_t* tier,
                                mf_moe_prefetch_handle_t* handle,
                                mf_moe_expert_view_t* out_views);

/* Release pins acquired during prefetch after layer FFN completes. */
int mf_moe_tier_unpin_experts(mf_moe_tier_t* tier, uint32_t layer_id,
                              const uint32_t* expert_ids, uint32_t top_k);

void mf_moe_tier_get_stats(const mf_moe_tier_t* tier,
                           mf_moe_tier_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_TRANSPORTS_MOE_TIER_H */

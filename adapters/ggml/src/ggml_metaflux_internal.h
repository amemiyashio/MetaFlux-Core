/* Internal modular interface for the MetaFlux ggml backend plugin. */
#ifndef METAFLUX_GGML_INTERNAL_H
#define METAFLUX_GGML_INTERNAL_H

#include "ggml-backend-impl.h"
#include "metaflux_backend_bridge.h"
#include "metaflux/contracts/storage/storage.h"
#include "metaflux/storage/kvstore/kv_pager.h"
#include "metaflux/storage/kvstore/kv_sparse_router.h"
#include "metaflux/storage/kvstore/moe_tier.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define METAFLUX_BACKEND_NAME "MetaFlux"
#define METAFLUX_DEVICE_NAME  "MetaFlux0"
#define METAFLUX_DEVICE_DESC  METAFLUX_DEVICE_DESC_IMPL

#define MF_GRAPH_USE_SLOTS 16384U

typedef struct {
    const struct ggml_tensor * tensor;
    uint32_t count;
    uint32_t gen;
} mf_use_entry_t;

typedef struct {
    mf_use_entry_t * entries;
    uint32_t mask;
    uint32_t gen;
    bool valid;
} mf_use_table_t;

typedef struct mf_ggml_kvtier_telemetry_v1 {
    uint32_t struct_size;
    uint32_t nvme_resolved;
    uint32_t nvme_active;
    uint32_t pager_active;
    uint32_t router_active;
    uint32_t moe_tier_active;
    uint32_t chunk_bytes;
    uint32_t min_sparse_ctx_tokens;
    uint32_t max_n_kv_seen;
    uint32_t reserved;
    uint64_t pager_gpu_va;
    uint64_t moe_gpu_va;
    uint64_t attn_nodes_observed;
    uint64_t sparse_threshold_hits;
    uint64_t moe_nodes_observed;
} mf_ggml_kvtier_telemetry_v1;

typedef struct mf_ggml_kvtier_sparse_stats_v1 {
    uint32_t struct_size;
    uint32_t sparse_exec_enabled;
    uint32_t top_k_cold;
    uint32_t page_tokens;
    uint32_t min_sparse_ctx_tokens;
    uint32_t active_layers;
    uint64_t pages_indexed;
    uint64_t sparse_exec_dispatches;
    uint64_t dense_bypass_dispatches;
    uint64_t tokens_evaluated_total;
    uint64_t tokens_selected_total;
    uint64_t compact_k_gpu_va;
    uint64_t compact_v_gpu_va;
} mf_ggml_kvtier_sparse_stats_v1;

typedef struct mf_ggml_kvtier_moe_stats_v1 {
    uint32_t struct_size;
    uint32_t moe_exec_enabled;
    uint32_t hot_expert_slots;
    uint32_t stored_experts;
    uint64_t moe_exec_dispatches;
    uint64_t hot_hits;
    uint64_t cold_loads;
    uint64_t evictions;
    uint64_t bytes_dma_read;
    uint64_t base_gpu_va;
    uint64_t spec_prefetches;
    uint64_t spec_experts_prefetched;
    uint64_t spec_experts_hit;
} mf_ggml_kvtier_moe_stats_v1;

typedef struct mf_ggml_kvtier_paged_stats_v1 {
    uint32_t struct_size;
    uint32_t paged_exec_enabled;
    uint32_t page_bytes;
    uint32_t hot_slot_count;
    uint32_t resident_pages;
    uint32_t cold_pages;
    uint64_t paged_exec_dispatches;
    uint64_t pages_packed;
    uint64_t hot_hits;
    uint64_t cold_faults;
    uint64_t clean_evictions_skipped;
    uint64_t dirty_writebacks;
    uint64_t bytes_dma_read;
    uint64_t bytes_dma_written;
    uint64_t base_gpu_va;
    uint64_t spec_prefetches;
    uint64_t spec_pages_prefetched;
    uint64_t spec_pages_hit;
} mf_ggml_kvtier_paged_stats_v1;

/* Device/bridge lifecycle (ggml_metaflux_backend.c) */
bool metaflux_bridge_up(void);

/* Integrated NVMe KV & MoE tiering (ggml_metaflux_kvtier.c) */
void metaflux_kvtier_init_once(bool force_resolve);
const mf_nvme_optimal_config_v1 * metaflux_ggml_nvme_config(void);
const mf_nvme_selfcheck_report_v1 * metaflux_ggml_nvme_report(void);
mf_kv_pager_t * metaflux_ggml_kv_pager(void);
mf_kv_sparse_router_t * metaflux_ggml_kv_sparse_router(void);
mf_moe_tier_t * metaflux_ggml_moe_tier(uint32_t num_layers, uint32_t num_experts, uint32_t expert_bytes);
void metaflux_kvtier_observe_attention(const struct ggml_tensor * attn_node);
void metaflux_kvtier_observe_moe(const struct ggml_tensor * moe_node);
void metaflux_ggml_kvtier_telemetry(mf_ggml_kvtier_telemetry_v1 * out);
void metaflux_ggml_kvtier_sparse_stats(mf_ggml_kvtier_sparse_stats_v1 * out);
void metaflux_ggml_kvtier_moe_stats(mf_ggml_kvtier_moe_stats_v1 * out);
void metaflux_ggml_kvtier_paged_stats(mf_ggml_kvtier_paged_stats_v1 * out);
bool metaflux_kvtier_sparse_exec_enabled(void);
bool metaflux_kvtier_paged_exec_enabled(void);
bool metaflux_kvtier_try_sparse_attention(struct ggml_tensor * node, uint64_t dst_f16_va);
bool metaflux_kvtier_try_sparse_attention_had(struct ggml_tensor * node,
                                              const struct ggml_tensor * had_mat,
                                              uint64_t dst_f16_va);
bool metaflux_kvtier_try_sparse_attention_had_ex(struct ggml_tensor * node,
                                                 const struct ggml_tensor * had_mat,
                                                 uint64_t dst_va,
                                                 bool dst_is_f16);
bool metaflux_kvtier_try_moe_mul_mat_id(struct ggml_tensor * node);
void metaflux_kvtier_end_graph(void);

/* Host-visible KFD buffer type & parallel/async transfers (ggml_metaflux_buffer.c) */
ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev);
void metaflux_buffer_copy_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
void metaflux_buffer_copy_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size);
uint64_t mf_buffer_host_write_generation(void);

/* Norm/elementwise predicates & graph fusion matchers (ggml_metaflux_fusion.c) */
bool metaflux_ranges_disjoint(const void * a, size_t a_bytes, const void * b, size_t b_bytes);
bool metaflux_norm_shape(const struct ggml_tensor * node, uint32_t * rows, uint32_t * hidden, float * eps);
bool metaflux_elementwise_shape(const struct ggml_tensor * node, uint32_t * elements);
bool metaflux_elementwise_ranges_ok(const struct ggml_tensor * node);
bool metaflux_dispatch_norm(struct ggml_tensor * node);
bool metaflux_dispatch_elementwise(struct ggml_tensor * node);
bool metaflux_dispatch_norm_fused_mul(struct ggml_tensor * norm, struct ggml_tensor * mul, struct ggml_tensor * gamma);
bool metaflux_dispatch_norm_fused_mul_f16(struct ggml_tensor * norm, struct ggml_tensor * mul,
                                          struct ggml_tensor * gamma, uint64_t f16_va);
bool metaflux_dispatch_add_norm_mul(struct ggml_tensor * add, struct ggml_tensor * norm,
                                    struct ggml_tensor * mul, struct ggml_tensor * gamma);
bool metaflux_dispatch_add_norm_mul_f16(struct ggml_tensor * add, struct ggml_tensor * norm,
                                        struct ggml_tensor * mul, struct ggml_tensor * gamma,
                                        uint64_t f16_va);

void mf_use_table_build(mf_use_table_t * tbl, const struct ggml_cgraph * cgraph, int n_nodes);

bool metaflux_can_fuse_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                const mf_use_table_t * uses, struct ggml_tensor ** out_gamma);
bool metaflux_can_fuse_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                    const mf_use_table_t * uses, struct ggml_tensor ** out_gamma);
bool metaflux_can_fuse_add_norm_mul_ex(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                       const mf_use_table_t * uses, bool f16_only_out,
                                       struct ggml_tensor ** out_gamma);
bool metaflux_sole_w4_matmul_consumers(const struct ggml_cgraph * cgraph, int next_index,
                                       int n_nodes, int last_exec,
                                       const struct ggml_tensor * out_tensor,
                                       const mf_use_table_t * uses, bool allow_m1);
bool metaflux_can_fuse_sampling_top_k(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                      const mf_use_table_t * uses,
                                      struct ggml_tensor ** out_topk,
                                      struct ggml_tensor ** out_vals,
                                      const struct ggml_tensor ** out_logits,
                                      const struct ggml_tensor ** out_bias_vals,
                                      const struct ggml_tensor ** out_bias_idxs,
                                      int * out_end_idx);
bool metaflux_can_fuse_matmul_bias(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                   const mf_use_table_t * uses, struct ggml_tensor ** out_bias);
bool metaflux_can_fuse_gate_up_swiglu(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                      const mf_use_table_t * uses,
                                      struct ggml_tensor ** out_gate,
                                      struct ggml_tensor ** out_up,
                                      struct ggml_tensor ** out_glu);
typedef struct {
    uint32_t count;
    struct ggml_tensor * mm[3];
    struct ggml_tensor * bias[3];
    struct ggml_tensor * dst[3];
    int mm_idx[3];
    int end_idx[3];
    int redirect_proj;
    struct ggml_tensor * redirect_rope;
    bool redirect_rope_is_kv;
} mf_qkv_fusion_t;
bool metaflux_can_fuse_qkv(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                           int last_exec, const mf_use_table_t * uses, bool allow_bias,
                           mf_qkv_fusion_t * out);
bool metaflux_can_fuse_matmul_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                           const mf_use_table_t * uses,
                                           struct ggml_tensor ** out_residual,
                                           struct ggml_tensor ** out_gamma);
bool metaflux_can_fuse_rope_kv(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                               const mf_use_table_t * uses,
                               struct ggml_tensor ** out_view,
                               struct ggml_tensor ** out_kv,
                               int * out_kv_index);
bool metaflux_can_fuse_attn_f16(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                int last_exec, const mf_use_table_t * uses, bool allow_m1,
                                struct ggml_tensor ** out_view);
bool metaflux_can_fuse_attn_had_f16(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                    int last_exec, const mf_use_table_t * uses, bool allow_m1,
                                    const struct ggml_tensor ** out_had_mat,
                                    struct ggml_tensor ** out_view, int * out_end_idx);
bool metaflux_can_fuse_attn_had_f32(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                    int last_exec, const mf_use_table_t * uses,
                                    const struct ggml_tensor ** out_had_mat,
                                    struct ggml_tensor ** out_mm, int * out_end_idx);
bool metaflux_can_fuse_small_f32_matmul_f16(const struct ggml_cgraph * cgraph, int index,
                                            int n_nodes, int last_exec,
                                            const mf_use_table_t * uses, bool allow_m1,
                                            struct ggml_tensor ** out_view, int * out_end_idx);
bool metaflux_can_fuse_small_f32_matmul_kv(const struct ggml_cgraph * cgraph, int index,
                                           int n_nodes, int last_exec, const mf_use_table_t * uses,
                                           struct ggml_tensor ** out_kv, int * out_kv_idx,
                                           bool * out_immediate);
bool metaflux_can_fuse_rope_small_f32_matmul(const struct ggml_cgraph * cgraph, int index,
                                             int n_nodes, int last_exec,
                                             const mf_use_table_t * uses,
                                             struct ggml_tensor ** out_mm,
                                             struct ggml_tensor ** out_kv,
                                             int * out_end_idx);
struct ggml_tensor * metaflux_find_sole_prefill_attn_for_q(
    const struct ggml_cgraph * cgraph, int rg_end_idx, int n_nodes, int last_exec,
    const mf_use_table_t * uses, bool allow_m1, struct ggml_tensor * rg_mm);
struct ggml_tensor * metaflux_find_sole_prefill_q_rope_for_qkv(
    const struct ggml_cgraph * cgraph, int q_end_idx, const struct ggml_tensor * q_dst,
    int n_nodes, int last_exec, const mf_use_table_t * uses, bool allow_m1);
struct ggml_tensor * metaflux_find_sole_prefill_v_mm_for_qkv(
    const struct ggml_cgraph * cgraph, int v_end_idx, const struct ggml_tensor * v_dst,
    int n_nodes, int last_exec, const mf_use_table_t * uses);

#endif

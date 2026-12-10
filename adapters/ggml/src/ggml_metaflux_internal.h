/* Internal modular interface for the MetaFlux ggml backend plugin. */
#ifndef METAFLUX_GGML_INTERNAL_H
#define METAFLUX_GGML_INTERNAL_H

#include "ggml-backend-impl.h"
#include "metaflux_backend_bridge.h"
#include "metaflux/contracts/kvtier/kvtier.h"
#include "metaflux/transports/kv_pager.h"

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

/* Device/bridge lifecycle (ggml_metaflux_backend.c) */
bool metaflux_bridge_up(void);
const mf_nvme_optimal_config_v1 * metaflux_ggml_nvme_config(void);
const mf_nvme_selfcheck_report_v1 * metaflux_ggml_nvme_report(void);
mf_kv_pager_t * metaflux_ggml_kv_pager(void);

/* Host-visible KFD buffer type & parallel/async transfers (ggml_metaflux_buffer.c) */
ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev);
void metaflux_buffer_copy_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
void metaflux_buffer_copy_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size);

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

#endif

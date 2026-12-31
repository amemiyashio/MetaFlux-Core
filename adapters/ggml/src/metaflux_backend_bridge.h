/* Unified execution bridge selector for the MetaFlux ggml adapter.
 *
 * Default build: routes to native AMD RDNA3 KFD direct execution.
 * METAFLUX_GGML_BACKEND_VULKAN=1: routes the exact same adapter graph executor,
 * fusion matchers, and weight caches onto universal pure Vulkan 1.3 (vulkan-uni).
 */
#ifndef METAFLUX_GGML_BACKEND_BRIDGE_H
#define METAFLUX_GGML_BACKEND_BRIDGE_H

#ifdef METAFLUX_GGML_BACKEND_VULKAN

#include "metaflux/compute/kernels/vulkan/direct_dispatch.h"

#define METAFLUX_DEVICE_DESC_IMPL "MetaFlux universal Vulkan-Uni execution"

#define MF_PACK_SRC_Q4_K MF_VK_PACK_SRC_Q4_K
#define MF_PACK_SRC_Q6_K MF_VK_PACK_SRC_Q6_K

#define mf_runtime_amd_init                 mf_vk_direct_init
#define mf_runtime_amd_context              mf_vk_direct_context
#define mf_kfd_bridge_generation            mf_vk_direct_generation
#define mf_kfd_bridge_is_wedged             mf_vk_direct_is_wedged
#define mf_kfd_bridge_alloc                 mf_vk_direct_alloc
#define mf_kfd_bridge_free                  mf_vk_direct_free
#define mf_kfd_bridge_register_host_range   mf_vk_direct_register_host_range
#define mf_kfd_bridge_resolve_host          mf_vk_direct_resolve_host

#define mf_queue_begin_graph                mf_vk_queue_begin_graph
#define mf_queue_graph_epoch                mf_vk_queue_graph_epoch
#define mf_queue_set_graph_async            mf_vk_queue_set_graph_async
#define mf_queue_set_graph_final            mf_vk_queue_set_graph_final
#define mf_queue_is_graph_async             mf_vk_queue_is_graph_async
#define mf_queue_flush                      mf_vk_queue_flush
#define mf_queue_submit_async               mf_vk_queue_submit_async
#define mf_queue_queued                     mf_vk_queue_queued
#define mf_queue_flushes                    mf_vk_queue_flushes
#define mf_queue_wait_seconds               mf_vk_queue_wait_seconds
#define mf_repo_measurement_start           mf_vk_measurement_start
#define mf_repo_measurement_transfer        mf_vk_measurement_transfer

#define mf_compute_invoke                   mf_compute_vk_invoke
#define mf_compute_invoke_format            mf_compute_vk_invoke_format
#define mf_compute_weights_are_w4           mf_compute_vk_weights_are_w4
#define mf_compute_pack_weight              mf_compute_vk_pack_weight
#define mf_compute_pack_weight_gpu          mf_compute_vk_pack_weight_gpu
#define mf_compute_release_weight           mf_compute_vk_release_weight
#define mf_compute_pack_affine              mf_compute_vk_pack_affine
#define mf_compute_pack_affine_u4           mf_compute_vk_pack_affine_u4
#define mf_compute_pack_affine_i6           mf_compute_vk_pack_affine_i6
#define mf_compute_pack_affine_i6_block256  mf_compute_vk_pack_affine_i6_block256
#define mf_compute_pack_affine_u4_gpu       mf_compute_vk_pack_affine_u4_gpu
#define mf_compute_pack_affine_i6_block256_gpu mf_compute_vk_pack_affine_i6_block256_gpu
#define mf_compute_release_affine           mf_compute_vk_release_affine
#define mf_compute_activation_scratch       mf_compute_vk_activation_scratch
#define mf_compute_activation_scratch_va    mf_compute_vk_activation_scratch_va
#define mf_compute_reserve_activation_f16   mf_compute_vk_reserve_activation_f16
#define mf_compute_commit_activation_f16    mf_compute_vk_commit_activation_f16
#define mf_compute_lookup_activation_f16    mf_compute_vk_lookup_activation_f16
#define mf_compute_sample_fixed_f32         mf_vk_sample_fixed_f32
#define mf_compute_rejection_sample_f32     mf_vk_rejection_sample_f32

#define mf_power_query_caps                 mf_vk_query_power_caps
#define mf_power_get_policy                 mf_vk_get_power_policy
#define mf_power_set_policy                 mf_vk_set_power_policy
#define mf_power_read_telemetry             mf_vk_read_power_telemetry
#define mf_power_restore                    mf_vk_restore_power
#define MF_BRIDGE_IS_KFD                    0U

#else

#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include "metaflux/hal/binding/queue.h"
#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/runtime/client/amd_direct.h"

#define METAFLUX_DEVICE_DESC_IMPL "MetaFlux direct KFD execution on gfx1103"

#define mf_power_query_caps                 mf_kfd_bridge_query_power_caps
#define mf_power_get_policy                 mf_kfd_bridge_get_power_policy
#define mf_power_set_policy                 mf_kfd_bridge_set_power_policy
#define mf_power_read_telemetry             mf_kfd_bridge_read_power_telemetry
#define mf_power_restore                    mf_kfd_bridge_restore_power
#define mf_queue_submit_async()             ((void)0)
#define MF_BRIDGE_IS_KFD                    1U

#endif /* METAFLUX_GGML_BACKEND_VULKAN */

#endif /* METAFLUX_GGML_BACKEND_BRIDGE_H */

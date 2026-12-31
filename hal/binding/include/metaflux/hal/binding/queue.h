/* Dispatch coordination over a borrowed execution binding.
 * Production launches wait individually. MF_METAFLUX_ASYNC=1 is diagnostic:
 * queued matmul experiments failed full-model repeatability on gfx1103.
 * Callers must drain before host access, resize, release or rebinding. A failed
 * drain quarantines that binding until its execution owner replaces it.
 */
#ifndef METAFLUX_RUNTIME_EXECUTION_QUEUE_H
#define METAFLUX_RUNTIME_EXECUTION_QUEUE_H
#include "metaflux/contracts/hal/execution.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
bool mf_queue_bind(const mf_backend_binding_v1 *, uint32_t depth);
bool mf_queue_launch(uint64_t kernel, const void *args, size_t size, uint32_t grid_x, uint32_t grid_y,
                     uint32_t grid_z, uint16_t block_x, uint16_t block_y, uint16_t block_z,
                     uint32_t group_segment_size);
bool mf_queue_enqueue(uint64_t kernel, const void *args, size_t size, uint32_t grid_x, uint32_t grid_y,
                      uint32_t grid_z, uint16_t block_x, uint16_t block_y, uint16_t block_z,
                      uint32_t group_segment_size);
bool mf_queue_enqueue_flags(uint64_t kernel, const void *args, size_t size, uint32_t grid_x, uint32_t grid_y,
                            uint32_t grid_z, uint16_t block_x, uint16_t block_y, uint16_t block_z,
                            uint32_t group_segment_size, uint32_t launch_flags);
void mf_queue_set_graph_async(bool enabled);
void mf_queue_set_graph_final(bool enabled);
bool mf_queue_is_graph_async(void);
void mf_queue_begin_graph(void);
uint64_t mf_queue_graph_epoch(void);
bool mf_queue_flush(void);
double mf_queue_now(void);
uint64_t mf_queue_queued(void);
uint64_t mf_queue_flushes(void);
double mf_queue_wait_seconds(void);
/* Opt-in host timings, not physical DRAM traffic or GPU execution time.
 * Legacy two-counter layout: host buffer copies; submit + completion waits.
 * Separate queue layout: submit ns, wait ns, submit attempts, drain attempts.
 * Counters aggregate all threads; sample when the queue is idle for consistency.
 */
uint64_t mf_repo_measurement_start(void);
void mf_repo_measurement_transfer(uint64_t started);
void mf_repo_measurement_queue(uint64_t started, bool waiting);
void mf_repo_measurement_snapshot(uint64_t counters[2]);
void mf_repo_queue_measurement_snapshot(uint64_t counters[4]);
#endif

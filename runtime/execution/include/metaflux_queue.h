/* Dispatch coordination over the neutral execution contract.
 *
 * A dispatch is worth more than the wait that used to follow it: the backend's
 * per-dispatch cost was dominated by synchronizing after every node, so a whole
 * graph's dispatches are queued here and synchronized once. One hardware queue
 * runs its packets in order, so waiting for the last queued dispatch proves every
 * earlier one finished, and a node's result is written by its kernel straight
 * into the tensor the client reads, with no host round trip in between.
 *
 * The execution owner supplies the binding and queue capacity. This module
 * drains before half that capacity is occupied and validates generation before
 * every submission and wait. An unbound coordinator with no work is idle.
 */

#ifndef METAFLUX_RUNTIME_EXECUTION_QUEUE_H
#define METAFLUX_RUNTIME_EXECUTION_QUEUE_H

#include "metaflux/backend/execution.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Queues a dispatch, draining first when the signal pool is nearly spent. */
bool mf_queue_bind(const mf_backend_binding_v1*,uint32_t depth);
bool mf_queue_launch(uint64_t kernel, const void *args, size_t size, uint32_t grid_x, uint32_t grid_y,
                     uint32_t grid_z, uint16_t block_x, uint16_t block_y, uint16_t block_z,
                     uint32_t group_segment_size);

/* Waits for everything queued so far. Called once at the end of a graph. */
bool mf_queue_flush(void);

/* Monotonic seconds, shared so every timing in this module uses one clock. */
double mf_queue_now(void);

uint64_t mf_queue_queued(void);
uint64_t mf_queue_flushes(void);
double mf_queue_wait_seconds(void);

/* Opt-in acceptance probes; counters measure buffer memcpy and synchronous
 * submit-to-completion calls, not physical DRAM traffic. */
uint64_t mf_repo_measurement_start(void);
void mf_repo_measurement_transfer(uint64_t started);
void mf_repo_measurement_snapshot(uint64_t counters[2]);

#endif /* METAFLUX_RUNTIME_EXECUTION_QUEUE_H */

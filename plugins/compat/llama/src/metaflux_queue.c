/* Dispatch queueing for the MetaFlux ggml backend; see the header for why. */

#define _POSIX_C_SOURCE 200809L

#include "metaflux_queue.h"

#include "kfd_driver_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <time.h>

static uint64_t g_queued;
static uint64_t g_queued_total;
static uint64_t g_flushes;
static double g_wait_seconds;

double mf_queue_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

void mf_queue_flush(void) {
    if (g_queued == 0) {
        return;
    }
    const double started = mf_queue_now();
    const int sync_failed = mf_kfd_bridge_sync();
    g_wait_seconds += mf_queue_now() - started;
    g_flushes++;
    g_queued = 0;
    if (sync_failed != 0) {
        fprintf(stderr, "MetaFlux backend: a dispatch did not complete; the queue is wedged and no "
                        "further dispatch will be sent\n");
    }
}

bool mf_queue_launch(uint64_t kernel, const void *args, size_t size, uint32_t grid_x, uint32_t grid_y,
                     uint32_t grid_z, uint16_t block_x, uint16_t block_y, uint16_t block_z,
                     uint32_t group_segment_size) {
    if (mf_kfd_bridge_is_wedged()) {
        return false;
    }
    /* Dispatching without waiting exposed a race measured at roughly one long
     * generation in seven: the output is correct for a while and then abruptly
     * turns to garbage, across weight modes and registration strategies, while
     * the identical runs with a wait after every dispatch were clean in every
     * attempt - so the fault sits in the asynchronous window, not in the
     * kernels. Waiting costs about four percent of decode rate, so the safe
     * order is the default; MF_METAFLUX_ASYNC=1 opts into the queued mode for
     * the attribution work that will isolate it. */
    static int async_mode = -1;
    if (async_mode < 0) {
        const char * value = getenv("MF_METAFLUX_ASYNC");
        async_mode = (value != NULL && strcmp(value, "1") == 0) ? 1 : 0;
    }
    if (!async_mode) {
        mf_queue_flush();
        return mf_kfd_bridge_launch_kernel(kernel, args, size, grid_x, grid_y, grid_z, block_x, block_y,
                                           block_z, group_segment_size, 1) != 0;
    }
    const uint32_t depth = mf_kfd_bridge_queue_depth();
    if (depth > 1U && g_queued + 1U >= depth / 2U) {
        mf_queue_flush();
    }
    if (mf_kfd_bridge_launch_kernel(kernel, args, size, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                                    group_segment_size, 0) == 0) {
        return false;
    }
    g_queued++;
    g_queued_total++;
    return true;
}

uint64_t mf_queue_queued(void) {
    return g_queued_total;
}

uint64_t mf_queue_flushes(void) {
    return g_flushes;
}

double mf_queue_wait_seconds(void) {
    return g_wait_seconds;
}

/* Queue submission and completion coordination over a borrowed backend binding. */

#define _POSIX_C_SOURCE 200809L

#include "metaflux_queue.h"

#include "metaflux/runtime/execution.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <time.h>
#include <stdatomic.h>

static _Thread_local uint64_t g_queued;
static uint64_t g_queued_total;
static uint64_t g_flushes;
static double g_wait_seconds;
static atomic_uint_fast64_t g_repo_transfer_ns;
static atomic_uint_fast64_t g_repo_submit_ns;
static atomic_int g_repo_measurement_enabled = -1;

static _Thread_local mf_runtime_execution execution_context;
static _Thread_local uint32_t queue_depth;
bool mf_queue_bind(const mf_backend_binding_v1* binding,uint32_t depth) {
    if (!binding || !depth) return false;
    if (execution_context.binding.generation!=binding->generation ||
        execution_context.binding.instance!=binding->instance ||
        execution_context.binding.queue!=binding->queue) {
        if (g_queued) { g_queued=0;return false; }
        if (mf_runtime_execution_bind(&execution_context,binding)!=MF_BACKEND_SUCCESS) return false;
    }
    queue_depth=depth;
    return mf_runtime_execution_validate(&execution_context,MF_BACKEND_CAP_LAUNCH)==MF_BACKEND_SUCCESS;
}
static mf_runtime_execution* bound_context(void) {
    return mf_runtime_execution_validate(&execution_context,MF_BACKEND_CAP_LAUNCH)==MF_BACKEND_SUCCESS
        ? &execution_context : NULL;
}
static bool submit_kernel(uint64_t kernel,const void* args,size_t size,
    uint32_t gx,uint32_t gy,uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,uint32_t lds,bool wait) {
    mf_runtime_execution* context=bound_context();
    if (!context) return false;
    mf_backend_launch_v1 request={0};
    request.struct_size=sizeof(request);request.module=1;request.kernel_id=kernel;
    request.argument_bytes=args;request.argument_size=size;
    request.grid[0]=gx;request.grid[1]=gy;request.grid[2]=gz;
    request.block[0]=bx;request.block[1]=by;request.block[2]=bz;
    request.dynamic_shared_bytes=lds;
    if (mf_runtime_submit(context,&request,1)!=MF_BACKEND_SUCCESS) return false;
    return !wait || mf_runtime_wait(context,1,UINT64_MAX)==MF_BACKEND_SUCCESS;
}

uint64_t mf_repo_measurement_start(void) {
    int enabled = atomic_load_explicit(&g_repo_measurement_enabled, memory_order_relaxed);
    if (enabled < 0) {
        enabled = getenv("MF_REPO_MEMORY_TIMING") != NULL;
        atomic_store_explicit(&g_repo_measurement_enabled, enabled, memory_order_relaxed);
    }
    if (!enabled) return 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * UINT64_C(1000000000) + (uint64_t) ts.tv_nsec;
}

void mf_repo_measurement_transfer(uint64_t started) {
    if (started) atomic_fetch_add_explicit(&g_repo_transfer_ns, mf_repo_measurement_start() - started, memory_order_relaxed);
}

void mf_repo_measurement_snapshot(uint64_t counters[2]) {
    counters[0] = atomic_load_explicit(&g_repo_transfer_ns, memory_order_relaxed);
    counters[1] = atomic_load_explicit(&g_repo_submit_ns, memory_order_relaxed);
}

double mf_queue_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

bool mf_queue_flush(void) {
    if (g_queued == 0) {
        return !execution_context.binding.generation || bound_context()!=NULL;
    }
    const double started = mf_queue_now();
    mf_runtime_execution* context=bound_context();
    const int sync_failed = !context || mf_runtime_wait(context,1,UINT64_MAX)!=MF_BACKEND_SUCCESS;
    g_wait_seconds += mf_queue_now() - started;
    g_flushes++;
    g_queued = 0;
    if (sync_failed != 0) {
        fprintf(stderr, "MetaFlux backend: a dispatch did not complete; the queue is wedged and no "
                        "further dispatch will be sent\n");
    }
    return sync_failed == 0;
}

bool mf_queue_launch(uint64_t kernel, const void *args, size_t size, uint32_t grid_x, uint32_t grid_y,
                     uint32_t grid_z, uint16_t block_x, uint16_t block_y, uint16_t block_z,
                     uint32_t group_segment_size) {
    if (!bound_context()) {
        return false;
    }
    /* Synchronous dispatch is the default. MF_METAFLUX_ASYNC=1 enables queued
     * dispatch for separate diagnostics; completion waits alone do not prove
     * correctness of kernel addresses or memory registration lifetimes. */
    static int async_mode = -1;
    if (async_mode < 0) {
        const char * value = getenv("MF_METAFLUX_ASYNC");
        async_mode = (value != NULL && strcmp(value, "1") == 0) ? 1 : 0;
    }
    if (!async_mode) {
        if (!mf_queue_flush()) return false;
        const uint64_t started = mf_repo_measurement_start();
        const bool result = submit_kernel(kernel, args, size, grid_x, grid_y, grid_z, block_x, block_y,
                                                      block_z, group_segment_size, 1) != 0;
        if (started) atomic_fetch_add_explicit(&g_repo_submit_ns, mf_repo_measurement_start() - started, memory_order_relaxed);
        return result;
    }
    const uint32_t depth = queue_depth;
    if (depth > 1U && g_queued + 1U >= depth / 2U) {
        if (!mf_queue_flush()) return false;
    }
    if (submit_kernel(kernel, args, size, grid_x, grid_y, grid_z, block_x, block_y, block_z,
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

/* Queue submission and completion coordination over a borrowed backend binding. */
#define _POSIX_C_SOURCE 200809L
#include "metaflux/hal/binding/queue.h"
#include "metaflux/hal/binding/execution.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdatomic.h>

static _Thread_local uint64_t g_queued;
static _Thread_local bool g_failed;
static _Thread_local bool g_graph_async;
static _Thread_local bool g_graph_final;
static _Thread_local bool g_graph_start;
static _Thread_local uint64_t g_graph_epoch;
static _Thread_local mf_runtime_execution execution_context;
static _Thread_local uint32_t queue_depth;
static atomic_uint_fast64_t g_queued_total, g_flushes, g_wait_ns;
double mf_queue_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
static mf_runtime_execution *bound_context(void) {
    return !g_failed &&
        mf_runtime_execution_validate(&execution_context, MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_EVENTS) == MF_BACKEND_SUCCESS
        ? &execution_context : NULL;
}
bool mf_queue_bind(const mf_backend_binding_v1 *binding, uint32_t depth) {
    if (!binding || !depth) return false;
    if (execution_context.binding.generation != binding->generation ||
        execution_context.binding.instance != binding->instance ||
        execution_context.binding.queue != binding->queue ||
        execution_context.binding.api != binding->api) {
        /* Never switch an in-flight borrowed binding. The owner retains memory
         * after device loss; a later bind may install a fresh generation. */
        if (g_queued && !mf_queue_flush()) return false;
        if (mf_runtime_execution_bind(&execution_context, binding) != MF_BACKEND_SUCCESS) return false;
        g_failed = false;
    }
    queue_depth = depth;
    return bound_context() != NULL;
}
bool mf_queue_flush(void) {
    if (!g_queued) return !g_failed && (!execution_context.binding.generation || bound_context() != NULL);
    const double started = mf_queue_now();
    const uint64_t measured = mf_repo_measurement_start();
    mf_runtime_execution *context = bound_context();
    const bool ok = context && mf_runtime_wait(context, 1, UINT64_MAX) == MF_BACKEND_SUCCESS;
    mf_repo_measurement_queue(measured, true);
    atomic_fetch_add_explicit(&g_wait_ns, (uint64_t)((mf_queue_now() - started) * 1e9), memory_order_relaxed);
    atomic_fetch_add_explicit(&g_flushes, 1, memory_order_relaxed);
    g_queued = 0;
    if (!ok) g_failed = true; /* No reuse of scratch or submissions after a failed drain. */
    return ok;
}
void mf_queue_set_graph_async(bool enabled) {
    if (!enabled) {
        g_graph_async = false;
        g_graph_final = false;
        return;
    }
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("MF_METAFLUX_GRAPH_ASYNC");
        cached = (!v || strcmp(v, "0") != 0) ? 1 : 0;
    }
    g_graph_async = cached != 0;
    g_graph_final = false;
}
void mf_queue_set_graph_final(bool enabled) {
    g_graph_final = enabled && g_graph_async;
}
bool mf_queue_is_graph_async(void) {
    return g_graph_async;
}
void mf_queue_begin_graph(void) {
    ++g_graph_epoch;
    g_graph_start = true;
}
uint64_t mf_queue_graph_epoch(void) {
    return g_graph_epoch;
}
bool mf_queue_launch(uint64_t kernel, const void *args, size_t size, uint32_t gx, uint32_t gy,
                     uint32_t gz, uint16_t bx, uint16_t by, uint16_t bz, uint32_t lds) {
    if (g_graph_async) {
        return mf_queue_enqueue_flags(kernel, args, size, gx, gy, gz, bx, by, bz, lds,
                                      MF_BACKEND_LAUNCH_AGENT_COHERENCE);
    }
    mf_runtime_execution *context = bound_context();
    if (!context) return false;
    const char *value = getenv("MF_METAFLUX_ASYNC");
    const bool queued = value && strcmp(value, "1") == 0;
    /* Keep one slot even for a tiny queue. Bridge submission also owns
     * kernarg-ring wrap protection independently of this completion limit. */
    const uint32_t limit = queue_depth > 2U ? queue_depth / 2U : 1U;
    if ((!queued || g_queued >= limit) && !mf_queue_flush()) {
        return false;
    }
    mf_backend_launch_v1 request = {0};
    request.struct_size = sizeof(request); request.module = 1; request.kernel_id = kernel;
    request.argument_bytes = args; request.argument_size = size;
    request.grid[0] = gx; request.grid[1] = gy; request.grid[2] = gz;
    request.block[0] = bx; request.block[1] = by; request.block[2] = bz;
    request.dynamic_shared_bytes = lds;
    const uint64_t started = mf_repo_measurement_start();
    const bool submitted = mf_runtime_submit(context, &request, 1) == MF_BACKEND_SUCCESS;
    mf_repo_measurement_queue(started, false);
    if (!submitted) return false;
    ++g_queued;
    if (queued) atomic_fetch_add_explicit(&g_queued_total, 1, memory_order_relaxed);
    return queued || mf_queue_flush();
}
bool mf_queue_enqueue_flags(uint64_t kernel, const void *args, size_t size, uint32_t gx, uint32_t gy,
                            uint32_t gz, uint16_t bx, uint16_t by, uint16_t bz, uint32_t lds,
                            uint32_t launch_flags) {
    static int pipe_cached = -1;
    if (pipe_cached < 0) {
        const char *pipe = getenv("MF_METAFLUX_INTRA_PIPE");
        pipe_cached = (!pipe || strcmp(pipe, "0") != 0) ? 1 : 0;
    }
    if (pipe_cached == 0) {
        return mf_queue_launch(kernel, args, size, gx, gy, gz, bx, by, bz, lds);
    }
    static int flags_cached = -1;
    if (flags_cached < 0) {
        const char *flags_env = getenv("MF_METAFLUX_AQL_FLAGS");
        flags_cached = (!flags_env || strcmp(flags_env, "0") != 0) ? 1 : 0;
    }
    if (flags_cached == 0) {
        launch_flags = 0U;
    }
    mf_runtime_execution *context = bound_context();
    if (!context) return false;
    const uint32_t limit = queue_depth > 8U ? (queue_depth - 8U)
                                            : (queue_depth > 2U ? queue_depth / 2U : 1U);
    if (g_queued >= limit && !mf_queue_flush()) {
        return false;
    }
    static int defer_db_cached = -1;
    if (defer_db_cached < 0) {
        const char *db_env = getenv("MF_METAFLUX_DEFER_DOORBELL");
        defer_db_cached = (!db_env || strcmp(db_env, "0") != 0) ? 1 : 0;
    }
    static int no_comp_cached = -1;
    if (no_comp_cached < 0) {
        const char *nc_env = getenv("MF_METAFLUX_NO_COMPLETION");
        no_comp_cached = (!nc_env || strcmp(nc_env, "0") != 0) ? 1 : 0;
    }
    if (g_queued == 0 || g_graph_start) {
        /* First dispatch after any host/queue sync or new graph boundary must acquire
         * system coherence so coarse-grained L2-cached allocations observe host writes. */
        launch_flags &= ~MF_BACKEND_LAUNCH_AGENT_COHERENCE;
        g_graph_start = false;
    }
    if (g_graph_final) {
        /* Final node in a graph enforces a full AQL barrier, releases SYSTEM coherence,
         * arms a real completion signal, and rings doorbell immediately. */
        launch_flags &= ~(MF_BACKEND_LAUNCH_NO_COMPLETION | MF_BACKEND_LAUNCH_AGENT_COHERENCE |
                          MF_BACKEND_LAUNCH_DEFER_DOORBELL | MF_BACKEND_LAUNCH_NO_BARRIER);
    }
    if (g_graph_async && !g_graph_final) {
        if (defer_db_cached != 0 && g_queued > 0 &&
            (launch_flags & MF_BACKEND_LAUNCH_AGENT_COHERENCE) != 0U) {
            launch_flags |= MF_BACKEND_LAUNCH_DEFER_DOORBELL;
        }
        if (no_comp_cached != 0 && (g_queued + 1U) < limit) {
            launch_flags |= MF_BACKEND_LAUNCH_NO_COMPLETION;
        }
    }
    mf_backend_launch_v1 request = {0};
    request.struct_size = sizeof(request); request.module = 1; request.kernel_id = kernel;
    request.argument_bytes = args; request.argument_size = size;
    request.grid[0] = gx; request.grid[1] = gy; request.grid[2] = gz;
    request.block[0] = bx; request.block[1] = by; request.block[2] = bz;
    request.dynamic_shared_bytes = lds;
    request.flags = launch_flags;
    const uint64_t started = mf_repo_measurement_start();
    const bool submitted = mf_runtime_submit(context, &request, 1) == MF_BACKEND_SUCCESS;
    mf_repo_measurement_queue(started, false);
    if (!submitted) return false;
    ++g_queued;
    atomic_fetch_add_explicit(&g_queued_total, 1, memory_order_relaxed);
    return true;
}
bool mf_queue_enqueue(uint64_t kernel, const void *args, size_t size, uint32_t gx, uint32_t gy,
                      uint32_t gz, uint16_t bx, uint16_t by, uint16_t bz, uint32_t lds) {
    return mf_queue_enqueue_flags(kernel, args, size, gx, gy, gz, bx, by, bz, lds, 0U);
}
uint64_t mf_queue_queued(void) { return atomic_load_explicit(&g_queued_total, memory_order_relaxed); }
uint64_t mf_queue_flushes(void) { return atomic_load_explicit(&g_flushes, memory_order_relaxed); }
double mf_queue_wait_seconds(void) { return (double)atomic_load_explicit(&g_wait_ns, memory_order_relaxed) * 1e-9; }

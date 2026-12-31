/* Optional host timing storage, independent of the queue implementation. */
#define _POSIX_C_SOURCE 200809L
#include "metaflux/hal/binding/queue.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

static atomic_uint_fast64_t g_repo_transfer_ns, g_repo_submit_ns;
static atomic_uint_fast64_t g_repo_host_submit_ns, g_repo_host_wait_ns;
static atomic_uint_fast64_t g_repo_launches, g_repo_waits;
static atomic_int g_repo_measurement_enabled = -1;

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
void mf_repo_queue_measurement_snapshot(uint64_t counters[4]) {
    counters[0] = atomic_load_explicit(&g_repo_host_submit_ns, memory_order_relaxed);
    counters[1] = atomic_load_explicit(&g_repo_host_wait_ns, memory_order_relaxed);
    counters[2] = atomic_load_explicit(&g_repo_launches, memory_order_relaxed);
    counters[3] = atomic_load_explicit(&g_repo_waits, memory_order_relaxed);
}

void mf_repo_measurement_queue(uint64_t started, bool waiting) {
    if (!started) return;
    const uint64_t elapsed = mf_repo_measurement_start() - started;
    atomic_fetch_add_explicit(waiting ? &g_repo_host_wait_ns : &g_repo_host_submit_ns, elapsed, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_repo_submit_ns, elapsed, memory_order_relaxed);
    atomic_fetch_add_explicit(waiting ? &g_repo_waits : &g_repo_launches, 1, memory_order_relaxed);
}

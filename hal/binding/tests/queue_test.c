#define _POSIX_C_SOURCE 200809L
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/hal/binding/queue.h"
#include <assert.h>
#include <string.h>
#include <stdlib.h>

static uint64_t generation = 1;
static unsigned submitted, waits, pending_count;
static bool fail_submit, fail_wait, replace_during_wait;
static int output;
static struct args { int multiplier, addend; } pending[32];
static uint64_t current_generation(mf_backend_instance_v1 instance) {
    assert(instance == 1); return generation;
}
static mf_backend_status_v1 submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                  const mf_backend_launch_v1 *launch, mf_backend_event_v1 event) {
    assert(instance == 1 && queue == 1 && event == 1 && launch->kernel_id == 9);
    ++submitted;
    if (fail_submit) return MF_BACKEND_BUSY;
    assert(pending_count < 32 && launch->argument_size == sizeof(pending[0]));
    memcpy(&pending[pending_count++], launch->argument_bytes, sizeof(pending[0]));
    return MF_BACKEND_SUCCESS;
}
static mf_backend_status_v1 wait_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                      uint64_t timeout) {
    assert(instance == 1 && event == 1 && timeout == UINT64_MAX);
    ++waits;
    if (fail_wait) return MF_BACKEND_TIMEOUT;
    for (unsigned i = 0; i < pending_count; ++i)
        output = output * pending[i].multiplier + pending[i].addend;
    pending_count = 0;
    if (replace_during_wait) ++generation;
    return MF_BACKEND_SUCCESS;
}
static bool launch(int multiplier, int addend) {
    struct args args = {multiplier, addend};
    return mf_queue_launch(9, &args, sizeof(args), 1, 1, 1, 1, 1, 1, 0);
}
int main(void) {
    assert(mf_queue_flush());
    mf_backend_api_v1 api = {0};
    api.header = (mf_backend_api_header_v1){MF_BACKEND_ABI_VERSION_1, sizeof(api),
                                          MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_EVENTS, 0};
    api.submit = submit; api.wait_event = wait_event;
    mf_backend_binding_v1 binding = {sizeof(binding), MF_BACKEND_TARGET_CPU, &api, 1, 1, 1, 1, current_generation};
    assert(mf_queue_bind(&binding, 64));
    assert(launch(1, 2) && output == 2 && waits == 1); /* Production is synchronous. */
    assert(setenv("MF_METAFLUX_ASYNC", "1", 1) == 0); /* Mock diagnostic path only. */
    assert(launch(3, 1) && launch(2, 4) && output == 2 && waits == 1);
    assert(mf_queue_flush() && output == 18 && waits == 2); /* Ordered argument copies. */
    assert(launch(1, 5));
    fail_submit = true;
    assert(!launch(1, 100) && mf_queue_flush());
    assert(output == 23 && pending_count == 0); /* Earlier work still drained. */
    fail_submit = false;
    for (unsigned depth = 1; depth <= 4; ++depth) {
        assert(mf_queue_bind(&binding, depth));
        for (int i = 0; i < 9; ++i) assert(launch(1, 1));
        assert(mf_queue_flush());
    }
    assert(output == 59);
    assert(launch(1, 1));
    fail_wait = true;
    assert(!mf_queue_flush() && !launch(1, 1));
    assert(!mf_queue_bind(&binding, 64)); /* Same generation stays quarantined. */
    fail_wait = false; pending_count = 0; ++generation; binding.generation = generation;
    assert(mf_queue_bind(&binding, 64) && launch(1, 1));
    replace_during_wait = true;
    assert(!mf_queue_flush() && !launch(1, 1));
    replace_during_wait = false; binding.generation = generation;
    assert(mf_queue_bind(&binding, 64) && launch(1, 1));
    ++generation;
    assert(!launch(1, 1) && !mf_queue_flush()); /* Device loss before drain. */
    pending_count = 0; binding.generation = generation;
    assert(mf_queue_bind(&binding, 64));
    assert(setenv("MF_METAFLUX_ASYNC", "0", 1) == 0);
    assert(launch(1, 1));
    uint64_t legacy[2], detail[4];
    mf_repo_measurement_snapshot(legacy); mf_repo_queue_measurement_snapshot(detail);
    assert(legacy[1] == detail[0] + detail[1] && detail[0] > 0 && detail[1] > 0);
    assert(detail[2] == submitted && detail[3] == waits + 1);
    return 0;
}

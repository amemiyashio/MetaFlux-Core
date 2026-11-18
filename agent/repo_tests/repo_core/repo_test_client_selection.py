"""Exercise native timing counters with a synthetic completion bridge, no GPU."""
from pathlib import Path
import json
import os
import subprocess
import tempfile
import unittest


class RepoClientSelectionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(__file__).resolve().parents[3]
        adapter = root / ("adapters/ggml" if (root / "adapters/ggml/src/metaflux_matmul.h").is_file() else "plugins/compat/llama_cpp")
        bridge = root / ("execution/amd/kfd/bridge/include" if (root / "execution/amd/kfd/bridge/include/kfd_driver_bridge.h").is_file() else "plugins/compat/cuda/abi/driver/src")
        queue = root / "runtime/execution/src/dispatch_queue.c"
        runtime_queue = queue.is_file()
        if not runtime_queue:
            queue = root / "execution/amd/kfd/bridge/src/dispatch_queue.c"
        if not queue.is_file():
            queue = adapter / "src/metaflux_queue.c"
        queue_include = (root / "runtime/execution/include" if runtime_queue else
                         bridge if (bridge / "metaflux_queue.h").is_file() else adapter / "src")
        directory = Path(cls.directory.name)
        source = directory / "probe.c"
        probe = r'''
#define _POSIX_C_SOURCE 200809L
#include "metaflux_queue.h"
#include "kfd_driver_bridge.h"
#include <stdio.h>
#include <time.h>
int mf_kfd_bridge_sync(void) { return 0; }
uint32_t mf_kfd_bridge_queue_depth(void) { return 1024; }
int mf_kfd_bridge_is_wedged(void) { return 0; }
uint64_t mf_kfd_bridge_launch_kernel(uint64_t k, const void *a, size_t s,
    uint32_t x, uint32_t y, uint32_t z, uint16_t bx, uint16_t by, uint16_t bz,
    uint32_t lds, int wait) {
    struct timespec delay = {0, 3000000}; nanosleep(&delay, NULL);
    return wait == 1;
}
int main(void) {
    uint64_t before[2], after[2]; mf_repo_measurement_snapshot(before);
    uint64_t started = mf_repo_measurement_start();
    struct timespec delay = {0, 2000000}; nanosleep(&delay, NULL);
    mf_repo_measurement_transfer(started);
    if (!mf_queue_launch(1, NULL, 0, 1, 1, 1, 1, 1, 1, 0)) return 1;
    mf_repo_measurement_snapshot(after);
    printf("{\"transfer_ns\":%llu,\"completion_ns\":%llu}\n",
        (unsigned long long)(after[0]-before[0]), (unsigned long long)(after[1]-before[1]));
    return 0;
}
'''
        extra_sources = []
        extra_includes = []
        if runtime_queue:
            # Exercise the production neutral coordinator with a real backend
            # binding. Completion time is measured in wait, after submission.
            start = probe.index('#include "kfd_driver_bridge.h"')
            end = probe.index('int main(void)', start)
            probe = probe[:start] + r'''
#include "metaflux/runtime/execution.h"
#include <stdio.h>
#include <time.h>
static uint64_t generation(mf_backend_instance_v1 owner) { return owner; }
static mf_backend_status_v1 submit(mf_backend_instance_v1 owner,mf_backend_queue_v1 queue,
    const mf_backend_launch_v1* request,mf_backend_event_v1 event) {
    return owner==1 && queue==1 && request->kernel_id==1 && event==1
        ? MF_BACKEND_SUCCESS : MF_BACKEND_INVALID_ARGUMENT;
}
static mf_backend_status_v1 wait(mf_backend_instance_v1 owner,mf_backend_event_v1 event,uint64_t timeout) {
    (void)owner;(void)event;(void)timeout;
    struct timespec delay={0,3000000};nanosleep(&delay,NULL);return MF_BACKEND_SUCCESS;
}
static const mf_backend_api_v1 api={
    .header={MF_BACKEND_ABI_VERSION_1,sizeof(mf_backend_api_v1),MF_BACKEND_CAP_LAUNCH|MF_BACKEND_CAP_EVENTS,0},
    .submit=submit,.wait_event=wait};
''' + probe[end:]
            probe = probe.replace('int main(void) {', '''int main(void) {
    const mf_backend_binding_v1 binding={sizeof(binding),MF_BACKEND_TARGET_AMD_RDNA3,&api,1,1,1,1,generation};
    if (!mf_queue_bind(&binding,1024)) return 2;''')
            extra_sources = [
                str(root / "runtime/execution/src/execution.c"),
                str(root / "runtime/execution/src/measurement.c"),
            ]
            extra_includes = ["-I" + str(root / "contracts/plugin/backend/v1/include")]
        source.write_text(probe)
        cls.binary = directory / "probe"
        result = subprocess.run(["cc", "-std=c17", "-I" + str(queue_include),
            "-I" + str(bridge), str(source),
            str(queue), *extra_sources, *extra_includes, "-o", str(cls.binary)],
            capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_probe(self, enabled):
        env = dict(os.environ, MF_METAFLUX_ASYNC="0")
        env.pop("MF_REPO_MEMORY_TIMING", None)
        if enabled:
            env["MF_REPO_MEMORY_TIMING"] = "1"
        return json.loads(subprocess.check_output([self.binary], env=env, text=True))

    def test_enabled_probe_measures_actual_copy_and_completion_intervals(self):
        measured = self.run_probe(True)
        self.assertGreaterEqual(measured["transfer_ns"], 2000000)
        self.assertGreaterEqual(measured["completion_ns"], 3000000)

    def test_disabled_probe_does_not_report_measurements(self):
        self.assertEqual(self.run_probe(False), {"transfer_ns": 0, "completion_ns": 0})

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
        queue = root / "execution/amd/kfd/bridge/src/dispatch_queue.c"
        if not queue.is_file():
            queue = adapter / "src/metaflux_queue.c"
        queue_include = bridge if (bridge / "metaflux_queue.h").is_file() else adapter / "src"
        directory = Path(cls.directory.name)
        source = directory / "probe.c"
        source.write_text(r'''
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
''')
        cls.binary = directory / "probe"
        result = subprocess.run(["cc", "-std=c17", "-I" + str(queue_include),
            "-I" + str(bridge), str(source),
            str(queue), "-o", str(cls.binary)],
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

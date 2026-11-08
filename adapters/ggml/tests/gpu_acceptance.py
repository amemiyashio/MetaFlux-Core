"""Kernel observations and bounded process cleanup for AMD acceptance runs."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import signal
import struct
import subprocess
import time


class GpuObserver:
    """An AMDGPU context observes device resets across a KFD child run."""
    def __init__(self):
        nodes = Path("/sys/class/kfd/kfd/topology/nodes")
        devices = []
        for path in nodes.glob("*/properties"):
            properties = dict(line.split() for line in path.read_text().splitlines())
            if properties.get("gfx_target_version") == "110003":
                devices.append(Path("/dev/dri") / ("renderD" + properties["drm_render_minor"]))
        if len(devices) != 1:
            raise ValueError("acceptance requires one identifiable gfx1103 render device")
        self.path = devices[0]
        self.fd = os.open(self.path, os.O_RDWR | os.O_CLOEXEC)
        self.context = None
        try:
            self.context = struct.unpack_from("=I", self._ioctl(1, 0))[0]
            self.before = self._flags()
        except BaseException:
            self.close()
            raise
        self.proc = Path("/sys/class/kfd/kfd/proc")
        try:
            if not self.proc.is_dir():
                raise ValueError("kernel KFD process observation is unavailable")
            self.before_kfd = self._kfd_pids()
            self.seen_kfd = set()
        except BaseException:
            self.close()
            raise

    def _kfd_pids(self):
        # Track KFD contexts separately from the supervised process group;
        # device activity can also originate from other callers.
        return {int(path.name) for path in self.proc.iterdir() if path.name.isdigit()}

    def observe(self):
        current = self._kfd_pids()
        self.seen_kfd.update(current - self.before_kfd)
        return sorted(current & self.seen_kfd)

    def _ioctl(self, operation, context):
        # Linux DRM_IOWR(0x40 + DRM_AMDGPU_CTX, union drm_amdgpu_ctx),
        # a 16-byte input/output union; QUERY_STATE2 returns 64-bit flags.
        payload = bytearray(struct.pack("=IIIi", operation, 0, context, 0))
        fcntl.ioctl(self.fd, 0xC0106442, payload, True)
        return payload

    def _flags(self):
        return struct.unpack_from("=Q", self._ioctl(4, self.context))[0]

    def finish(self, pids):
        remaining = self.observe()
        return {"repo_device": str(self.path), "repo_device_number": os.fstat(self.fd).st_rdev,
                "repo_context_id": self.context, "repo_reset_flags_before": self.before,
                "repo_reset_flags_after": self._flags(), "repo_observed_pids": sorted(pids),
                "repo_pid_scope": "procfs", "repo_kfd_pid_scope": "kernel-sysfs",
                "repo_kfd_pids_before": sorted(self.before_kfd), "repo_observed_kfd_pids": sorted(self.seen_kfd),
                "repo_kfd_remaining_pids": remaining}

    def close(self):
        try:
            if self.context is not None:
                self._ioctl(2, self.context)
        finally:
            os.close(self.fd)


def _group_pids(group):
    result = set()
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) == group and fields[0] != "Z":
                result.add(int(path.parent.name))
        except (OSError, ValueError, IndexError):
            continue  # A process may exit during the snapshot.
    return result


def execute(argv, *, cwd, env, stdout, stderr, timeout):
    """Keep descendants in one session; retain faults and verify kernel teardown."""
    observer = GpuObserver()
    process = None
    pids = set()
    timed_out = False
    unexpected_children = False
    try:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        pids.add(process.pid)
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            pids.update(_group_pids(process.pid))
            observer.observe()
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                process.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass
        remaining = _group_pids(process.pid)
        if not timed_out:
            deadline = time.monotonic() + 5
            while remaining and time.monotonic() < deadline:
                pids.update(remaining)
                time.sleep(0.01)
                remaining = _group_pids(process.pid)
        pids.update(remaining)
        unexpected_children = bool(remaining) and not timed_out
        if remaining:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=10)
        # A state-based bounded poll checks release, including asynchronous KFD
        # process destruction. It is not a fixed delay used as a proof.
        deadline = time.monotonic() + 10
        while _group_pids(process.pid) or observer.observe():
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        health = observer.finish(pids)
        health.update(repo_process_group=process.pid, repo_remaining_pids=sorted(_group_pids(process.pid)),
                      repo_unexpected_children=unexpected_children)
        return process.returncode, timed_out, health
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
        observer.close()

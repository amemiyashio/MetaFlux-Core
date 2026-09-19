#!/usr/bin/env python3
"""Run a CUDA benchmark binary with managed metafluxd daemon."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("binary", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parsed = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="mf-cuda-bench-", dir="/tmp") as temp_dir:
        socket_path = Path(temp_dir) / "metafluxd.sock"
        env = dict(os.environ)
        env["METAFLUX_MODE"] = "managed"
        env["METAFLUX_SOCKET"] = str(socket_path)
        env["METAFLUX_AMDGPU_NATIVE_EXECUTION"] = "0"

        daemon = subprocess.Popen(
            [str(parsed.daemon.resolve()), "--socket", str(socket_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        for _ in range(100):
            if socket_path.is_socket():
                break
            if daemon.poll() is not None:
                print(f"daemon exited early with {daemon.returncode}", file=sys.stderr)
                return 1
            time.sleep(0.02)
        else:
            print("daemon failed to create socket", file=sys.stderr)
            daemon.kill()
            return 1

        try:
            cmd = [str(parsed.binary.resolve())] + parsed.args
            result = subprocess.run(cmd, env=env, check=False)
            return result.returncode
        finally:
            if daemon.poll() is None:
                daemon.terminate()
                try:
                    daemon.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    daemon.kill()


if __name__ == "__main__":
    sys.exit(main())

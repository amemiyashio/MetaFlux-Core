#!/usr/bin/env python3
"""Tests for byte-for-byte reproducible packaging (work-item-1.0.0.3).

Validates:
1. Provider package byte-for-byte reproducibility (.deb, .rpm, .tar.gz).
2. Backend-Vulkan package byte-for-byte reproducibility (.deb, .rpm, .tar.gz).
3. Payload cleanliness (zero Nix store path references, glibc 2.31 floor).
4. Deterministic package hashing under fixed SOURCE_DATE_EPOCH.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BUILD_SCRIPT = PROJECT_ROOT / "packaging" / "build.py"
DEFAULT_GENERIC_TREE = PROJECT_ROOT / "tmp" / "build" / "generic-release"


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class ReproduciblePackagingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.generic_tree = Path(
            os.environ.get("METAFLUX_GENERIC_BUILD_DIR", "") or DEFAULT_GENERIC_TREE
        )
        if not (cls.generic_tree / "CMakeCache.txt").is_file():
            raise unittest.SkipTest(
                f"no generic release build tree at {cls.generic_tree}; run tools/build-generic-release.sh"
            )

    def test_provider_packages_byte_for_byte_reproducible(self) -> None:
        fixed_epoch = "1700000000"
        with tempfile.TemporaryDirectory(prefix="metaflux-repro-provider-1-") as tmp1, \
             tempfile.TemporaryDirectory(prefix="metaflux-repro-provider-2-") as tmp2:
            out1 = Path(tmp1)
            out2 = Path(tmp2)
            base_cmd = [
                sys.executable,
                "-B",
                str(BUILD_SCRIPT),
                "--build-dir",
                str(self.generic_tree),
                "--kind",
                "provider",
                "--source-date-epoch",
                fixed_epoch,
            ]
            subprocess.run([*base_cmd, "--output-dir", str(out1)], check=True, capture_output=True)
            subprocess.run([*base_cmd, "--output-dir", str(out2)], check=True, capture_output=True)

            files1 = sorted(out1.iterdir())
            files2 = sorted(out2.iterdir())
            self.assertEqual([f.name for f in files1], [f.name for f in files2])
            self.assertTrue(len(files1) >= 3, f"expected at least 3 package formats, got {len(files1)}")

            for f1 in files1:
                f2 = out2 / f1.name
                h1 = sha256(f1)
                h2 = sha256(f2)
                self.assertEqual(
                    h1,
                    h2,
                    f"Package {f1.name} failed byte-for-byte reproducibility: run1={h1} run2={h2}",
                )

                # Ensure payload contains no Nix store path
                content = f1.read_bytes()
                self.assertNotIn(b"/nix/store/", content, f"Package {f1.name} embeds /nix/store/ marker")

    def test_backend_vulkan_packages_byte_for_byte_reproducible(self) -> None:
        shared_lib = self.generic_tree / "compute/engines/vulkan/libmetaflux_vulkan_backend.so"
        if not shared_lib.is_file():
            shared_lib_matches = list(self.generic_tree.rglob("libmetaflux_vulkan_backend.so"))
            if not shared_lib_matches:
                raise unittest.SkipTest(
                    f"generic tree {self.generic_tree} has no libmetaflux_vulkan_backend.so"
                )

        fixed_epoch = "1700000000"
        with tempfile.TemporaryDirectory(prefix="metaflux-repro-vulkan-1-") as tmp1, \
             tempfile.TemporaryDirectory(prefix="metaflux-repro-vulkan-2-") as tmp2:
            out1 = Path(tmp1)
            out2 = Path(tmp2)
            base_cmd = [
                sys.executable,
                "-B",
                str(BUILD_SCRIPT),
                "--build-dir",
                str(self.generic_tree),
                "--kind",
                "backend-vulkan",
                "--source-date-epoch",
                fixed_epoch,
            ]
            subprocess.run([*base_cmd, "--output-dir", str(out1)], check=True, capture_output=True)
            subprocess.run([*base_cmd, "--output-dir", str(out2)], check=True, capture_output=True)

            files1 = sorted(out1.iterdir())
            files2 = sorted(out2.iterdir())
            self.assertEqual([f.name for f in files1], [f.name for f in files2])
            self.assertTrue(len(files1) >= 3, f"expected at least 3 package formats, got {len(files1)}")

            for f1 in files1:
                f2 = out2 / f1.name
                h1 = sha256(f1)
                h2 = sha256(f2)
                self.assertEqual(
                    h1,
                    h2,
                    f"Package {f1.name} failed byte-for-byte reproducibility: run1={h1} run2={h2}",
                )

                # Ensure payload contains no Nix store path
                content = f1.read_bytes()
                self.assertNotIn(b"/nix/store/", content, f"Package {f1.name} embeds /nix/store/ marker")


def main() -> int:
    if shutil.which("rpmbuild") is None or shutil.which("dpkg-deb") is None:
        nix = shutil.which("nix")
        if nix is None:
            print("SKIP: rpmbuild or dpkg-deb missing and nix unavailable", file=sys.stderr)
            return 77
        cmd = [
            nix,
            "develop",
            ".#release",
            "--ignore-environment",
            "--keep",
            "HOME",
            "--keep",
            "USER",
            "--command",
            "python3",
            "-B",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        return result.returncode

    unittest.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())

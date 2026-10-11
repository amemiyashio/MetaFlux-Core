#!/usr/bin/env python3
"""Reject incomparable or stale serving builds before hardware measurements."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("serving_acceptance", HERE / "serving_acceptance.py")
acceptance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acceptance)


class ServingBuildTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=acceptance.ROOT / "agent/agent_tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        patched = patch.object(acceptance, "ROOT", self.root)
        patched.start()
        self.addCleanup(patched.stop)
        self.build = self.root / "tmp/build/release"
        self.module = self.build / "plugins/compat/llama_cpp/libggml-metaflux.so"
        self.module.parent.mkdir(parents=True)
        self.module.write_bytes(b"checked-backend")
        self.cache = self.build / "CMakeCache.txt"
        self.cache.write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={self.root}\n")

    def frozen(self):
        capsule = self.root / "agent/agent_tmp/serving-baseline/fixed"
        capsule.mkdir(parents=True)
        backend = capsule / self.module.name
        backend.write_bytes(self.module.read_bytes())
        cache = capsule / "CMakeCache.txt"
        cache.write_bytes(self.cache.read_bytes())
        manifest = {"repo_build_type": "Release", "repo_build_cache_path": str(cache.relative_to(self.root)),
                    "repo_build_cache_digest": acceptance.repo_file_digest(cache),
                    "repo_backend_path": str(backend.relative_to(self.root)),
                    "repo_backend_digest": acceptance.repo_file_digest(backend)}
        return capsule, manifest

    def test_release_is_accepted(self):
        self.assertEqual(acceptance._release_build_cache(self.module), self.cache)
        capsule, manifest = self.frozen()
        self.assertEqual(acceptance._baseline_build_cache(manifest, capsule), capsule / "CMakeCache.txt")

    def test_debug_is_rejected(self):
        self.cache.write_text(f"CMAKE_BUILD_TYPE:STRING=Debug\nCMAKE_HOME_DIRECTORY:INTERNAL={self.root}\n")
        with self.assertRaisesRegex(ValueError, "Release backend"):
            acceptance._release_build_cache(self.module)

    def test_missing_provenance_is_rejected(self):
        self.cache.unlink()
        with self.assertRaisesRegex(ValueError, "no CMake build provenance"):
            acceptance._release_build_cache(self.module)

    def test_other_source_tree_is_rejected(self):
        self.cache.write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={self.root / 'other'}\n")
        with self.assertRaisesRegex(ValueError, "source differs"):
            acceptance._release_build_cache(self.module)

    def test_old_baseline_type_is_rejected(self):
        capsule, manifest = self.frozen()
        manifest.pop("repo_build_type")
        with self.assertRaisesRegex(ValueError, "requalified as Release"):
            acceptance._baseline_build_cache(manifest, capsule)

    def test_changed_cache_is_rejected(self):
        capsule, manifest = self.frozen()
        (capsule / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Debug\n")
        with self.assertRaisesRegex(ValueError, "provenance digest"):
            acceptance._baseline_build_cache(manifest, capsule)

    def test_false_release_manifest_is_rejected(self):
        capsule, manifest = self.frozen()
        cache = capsule / "CMakeCache.txt"
        cache.write_text("CMAKE_BUILD_TYPE:STRING=Debug\n")
        manifest["repo_build_cache_digest"] = acceptance.repo_file_digest(cache)
        with self.assertRaisesRegex(ValueError, "not Release"):
            acceptance._baseline_build_cache(manifest, capsule)

    def test_changed_backend_is_rejected(self):
        capsule, manifest = self.frozen()
        (capsule / self.module.name).write_bytes(b"another-build")
        with self.assertRaisesRegex(ValueError, "backend differs"):
            acceptance._baseline_build_cache(manifest, capsule)

    def test_external_cache_reference_is_rejected(self):
        capsule, manifest = self.frozen()
        manifest["repo_build_cache_path"] = str(self.cache.relative_to(self.root))
        with self.assertRaisesRegex(ValueError, "immutable capsule"):
            acceptance._baseline_build_cache(manifest, capsule)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Materialize the pinned llama.cpp client headers.

The client resolves ggml backends from shared objects and compares a module's
backend api_version with its own compile-time constant, so the MetaFlux backend
module must be built from the same client revision. This fetches that revision's
source archive, checks it against the hash pinned in
toolchains/llama-cpp-client-1.json and extracts the headers the module needs.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tarfile
import urllib.request


def digest(path: pathlib.Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _instrument_acceptance(source_dir: pathlib.Path) -> None:
    """Expose the pinned client's actual server timing, without changing math."""
    header = source_dir / "tools/cli/cli-context.h"
    source = source_dir / "tools/cli/cli-context.cpp"
    replacements = {
        header: [("    double predicted_per_second = 0.0;",
                  "    double predicted_per_second = 0.0;\n    int predicted_n = 0;\n    double predicted_ms = 0.0;")],
        source: [("#include <algorithm>", "#include <algorithm>\n#include <cstdio>\n#include <cstdlib>"),
                 ('            timings.predicted_per_second = t.value("predicted_per_second", 0.0);',
                  '            timings.predicted_per_second = t.value("predicted_per_second", 0.0);\n'
                  '            timings.predicted_n = t.value("predicted_n", 0);\n'
                  '            timings.predicted_ms = t.value("predicted_ms", 0.0);'),
                 ("        if (params.show_timings) {",
                  '        if (std::getenv("MF_REPO_ACCEPTANCE_TIMING")) {\n'
                  '            const json raw = {{"repo_generated_tokens", timings.predicted_n},\n'
                  '                              {"repo_decode_elapsed_ms", timings.predicted_ms}};\n'
                  '            std::fprintf(stderr, "\\nMF_REPO_TIMING %s\\n", raw.dump().c_str());\n'
                  '        }\n\n        if (params.show_timings) {')],
    }
    for path, changes in replacements.items():
        text = path.read_text()
        for old, new in changes:
            if text.count(old) != 1:
                raise ValueError(f"pinned client telemetry anchor changed: {path}: {old}")
            text = text.replace(old, new, 1)
        path.write_text(text)


def _find_cached_archive(expected: str, search_dirs: list[pathlib.Path]) -> pathlib.Path | None:
    for search_dir in search_dirs:
        for candidate in search_dir.glob("**/llama.cpp-pinned.tar.gz"):
            if candidate.is_file() and digest(candidate) == expected:
                return candidate
    return None


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] in {"--cache-valid", "--record-cache"}:
        manifest, client = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
        stamp = client / "repo-client-build.json"
        try:
            files = {p.name: digest(p) for p in sorted((client / "bin").iterdir()) if p.is_file()}
            current = {"repo_manifest_digest": digest(manifest), "repo_telemetry_digest": digest(pathlib.Path(__file__)),
                       "repo_build_recipe_digest": digest(pathlib.Path(__file__).with_name("build.sh")),
                       "repo_nix_inputs": {str(p.relative_to(manifest.parent.parent)): digest(p) for p in sorted([
                           manifest.parent.parent / "flake.nix", manifest.parent.parent / "flake.lock",
                           *(manifest.parent.parent / "nix").rglob("*.nix")])},
                       "repo_files": files}
            if sys.argv[1] == "--record-cache":
                stamp.write_text(json.dumps(current, sort_keys=True) + "\n")
                return 0
            return 0 if "llama-cli" in files and "llama-server" in files and json.loads(stamp.read_text()) == current else 1
        except (OSError, ValueError):
            return 1
    extract_all = "--extract-all" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--extract-all"]
    if len(args) != 3:
        print("usage: materialize_client_headers.py [--extract-all] MANIFEST BUILD_DIR SOURCE_DIR", file=sys.stderr)
        return 2
    manifest = json.loads(pathlib.Path(args[0]).read_text())
    build_dir = pathlib.Path(args[1])
    source_dir = pathlib.Path(args[2])
    build_dir.mkdir(parents=True, exist_ok=True)

    archive = build_dir / "llama.cpp-pinned.tar.gz"
    expected = manifest["source"]["sha256"]
    if digest(archive) != expected:
        # Search local workspace cache before network download
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        search_dirs = [
            build_dir.parent,
            repo_root / "tmp",
        ]
        cached = _find_cached_archive(expected, search_dirs)
        if cached:
            import shutil
            shutil.copy2(cached, archive)
        else:
            with urllib.request.urlopen(manifest["source"]["url"]) as response, archive.open("wb") as out:
                out.write(response.read())
    actual = digest(archive)
    if actual != expected:
        print(f"pinned source hash mismatch: {actual} != {expected}", file=sys.stderr)
        return 1

    source_dir.mkdir(parents=True, exist_ok=True)
    if extract_all:
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                parts = member.name.split("/")
                if len(parts) > 1:
                    member.name = "/".join(parts[1:])
                    tar.extract(member, path=source_dir, filter="data")
        _instrument_acceptance(source_dir)
        print(f"full client source materialized in {source_dir} from {manifest['installed_client']['commit']}")
        return 0

    # A trailing slash means the whole directory, which is how the client's
    # include set is taken without listing every header it may pull in.
    directories = [path for path in manifest["required_paths"] if path.endswith("/")]
    files = [path for path in manifest["required_paths"] if not path.endswith("/")]
    found: list[str] = []
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            relative = "/".join(member.name.split("/")[1:])
            if not any(relative == path or relative.startswith(path) for path in directories + files):
                continue
            member.name = relative
            tar.extract(member, path=source_dir, filter="data")
            found.append(relative)
    missing = [path for path in files if path not in found]
    missing += [path for path in directories if not any(name.startswith(path) for name in found)]
    if missing:
        print(f"pinned source is missing {missing}", file=sys.stderr)
        return 1
    print(f"client headers materialized in {source_dir} from {manifest['installed_client']['commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: materialize_client_headers.py MANIFEST BUILD_DIR SOURCE_DIR", file=sys.stderr)
        return 2
    manifest = json.loads(pathlib.Path(sys.argv[1]).read_text())
    build_dir = pathlib.Path(sys.argv[2])
    source_dir = pathlib.Path(sys.argv[3])
    build_dir.mkdir(parents=True, exist_ok=True)

    archive = build_dir / "llama.cpp-pinned.tar.gz"
    expected = manifest["source"]["sha256"]
    if digest(archive) != expected:
        with urllib.request.urlopen(manifest["source"]["url"]) as response, archive.open("wb") as out:
            out.write(response.read())
    actual = digest(archive)
    if actual != expected:
        print(f"pinned source hash mismatch: {actual} != {expected}", file=sys.stderr)
        return 1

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

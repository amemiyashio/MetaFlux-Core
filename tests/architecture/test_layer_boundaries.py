#!/usr/bin/env python3
"""Check the configured production edges and the implementation they connect."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from test_module_layout import ROOT, graph, run, vulkan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    by_id = graph(args.build)
    edges = {tuple(edge) for edge in json.loads(
        (args.build / "metaflux-component-graph.json").read_text())["edges"]}
    required = {
        ("adapters.ggml", "compute.targets.amd.rdna3.dispatch"),
        ("adapters.cuda.driver", "compute.targets.amd.rdna3.native"),
        ("compute.targets.amd.rdna3.dispatch", "execution.amd.kfd.bridge"),
        ("compute.targets.amd.rdna3.native", "execution.amd.kfd.bridge"),
        ("execution.amd.kfd.bridge", "execution.amd.kfd.core"),
        ("execution.amd.kfd", "execution.amd.kfd.core"),
        ("compute.targets.amd.rdna3.worker", "execution.amd.kfd"),
        ("services.metafluxd", "compute.targets.amd.rdna3.worker"),
        ("services.metafluxd", "execution.vulkan.worker"),
    }
    assert required <= edges, sorted(required - edges)
    for source, target in edges:
        if source.startswith("execution."):
            assert target not in {"compute.targets.cpu", "compute.targets.amd.rdna3"}, (source, target)
    for path in (ROOT / "services/metafluxd/src").glob("*"):
        if path.suffix not in {".cpp", ".hpp"}:
            continue
        text = path.read_text()
        assert "#include <hsa/" not in text and "#include <vulkan/" not in text, path
        assert "hsa_queue_create(" not in text and "vkCreateComputePipelines(" not in text, path
    for path in (ROOT / "compute/targets/amd/rdna3/dispatch/src").glob("*.c"):
        assert "ggml" not in path.read_text().lower(), path
    bridge = (ROOT / "execution/amd/kfd/bridge/src/bridge.c").read_text()
    assert "mf_kernel_aliases" not in bridge
    for root in ("execution/amd/kfd/src", "execution/cpu/src"):
        for path in (ROOT / root).glob("*.cpp"):
            assert "register_all_" not in path.read_text(), path
    # This route must compile without the daemon's private headers.
    commands = json.loads((args.build / "compile_commands.json").read_text())
    shared = [item for item in commands
              if "/execution/amd/kfd/core/src/core.c" in item["file"]]
    assert len(shared) == 1 and "-std=c17" in shared[0]["command"], shared
    assert by_id["compute.targets.amd.rdna3.dispatch"]["language"] == "C"
    assert by_id["compute.targets.amd.rdna3.worker"]["language"] == "CXX"
    # Rebuild the optional service route as well as the default stub. The Vulkan
    # module-layout build uses the same pinned SDK and independently checks ABI.
    from agent.repo_engine.repo_environment import RepoEnvironmentSpec, repo_nix_command
    context = json.loads((ROOT / "agent/agent_tmp/harness/repo-scheduler.json").read_text())
    vulkan()
    build = ROOT / "tmp/build/module-layout-vulkan"
    spec = RepoEnvironmentSpec("vulkan", context["repo_flake_revision"], "")
    run(repo_nix_command(ROOT, spec, [
        "cmake", "-S", str(ROOT), "-B", str(build), "-DMETAFLUX_BUILD_DAEMON=ON",
        "-DMETAFLUX_BUILD_CUDA_PTX_FRONTEND=ON",
        "-DMETAFLUX_BUILD_CPU_BACKEND_COMPILER=ON",
        "-DMETAFLUX_BUILD_CPU_BACKEND_RUNTIME=ON",
        "-DMETAFLUX_DAEMON_VULKAN_EXECUTION=ON"]))
    run(repo_nix_command(ROOT, spec, [
        "cmake", "--build", str(build), "--parallel", "2", "--target", "metafluxd"]))
    optional = graph(build)
    assert "execution.vulkan.worker" in optional
    print("Actual compute/execution/host ownership and optional Vulkan service build verified")


if __name__ == "__main__":
    main()

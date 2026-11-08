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
        ("adapters.cuda.driver", "runtime.client-fastpath"),
        ("adapters.ggml", "runtime.execution"),
        ("compute.core", "compute.dispatch"),
        ("compiler.core", "contracts.operator"),
        ("compute.targets.amd.rdna3.dispatch", "execution.amd.kfd.bridge"),
        ("compute.targets.amd.rdna3.dispatch", "compute.dispatch"),
        ("compute.targets.amd.rdna3.dispatch", "runtime.execution"),
        ("compute.targets.amd.rdna3.worker", "compute.dispatch"),
        ("compute.targets.amd.rdna3.worker", "runtime.execution"),
        ("runtime.execution", "contracts.backend-plugin-api"),
        ("execution.amd.kfd.bridge", "execution.amd.kfd.core"),
        ("execution.amd.kfd", "execution.amd.kfd.core"),
        ("compute.targets.amd.rdna3.worker", "execution.amd.kfd"),
        ("services.metafluxd", "compute.targets.amd.rdna3.worker"),
        ("services.metafluxd", "execution.vulkan.worker"),
        ("services.metafluxd", "runtime.execution"),
    }
    assert required <= edges, sorted(required - edges)
    for source, target in edges:
        if source.startswith("execution."):
            assert not target.startswith("runtime."), (source, target)
            assert not target.startswith("compute.") or target.endswith(".kernels"), (source, target)
        if source.startswith("adapters.cuda."):
            assert not target.startswith(("execution.", "compute.targets.")), (source, target)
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
    provider = (ROOT / "adapters/cuda/driver/src/provider.c").read_text()
    assert "mf_kfd_bridge_" not in provider and "native_symbols.h" not in provider
    queue = (ROOT / "runtime/execution/src/dispatch_queue.c").read_text()
    assert "mf_runtime_submit(" in queue and "mf_runtime_wait(" in queue
    assert "mf_kfd_bridge_" not in queue
    assert not (ROOT / "execution/amd/kfd/bridge/src/dispatch_queue.c").exists()
    for path in (ROOT / "compute/targets/amd/rdna3/worker").rglob("*.cpp"):
        text = path.read_text()
        assert "#include <hsa/" not in text and "hsa_amd_memory_lock(" not in text, path
        assert "mf_compute_invoke(" in text and "mf_runtime_submit(" in text, path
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
        "-DMETAFLUX_DAEMON_VULKAN_EXECUTION=ON",
        "-DBUILD_TESTING=ON", "-DMETAFLUX_BUILD_TESTS=ON"]))
    run(repo_nix_command(ROOT, spec, [
        "cmake", "--build", str(build), "--parallel", "2", "--target", "metafluxd",
        "metaflux_vulkan_worker_test"]))
    optional = graph(build)
    assert "execution.vulkan.worker" in optional
    # This configured route must produce a real result and preserve device/module
    # ownership after the callers release them. Absence or skips fail this gate.
    runtime = RepoEnvironmentSpec("vulkan-runtime", context["repo_flake_revision"], "")
    run(repo_nix_command(ROOT, runtime, [
        "ctest", "--test-dir", str(build), "-R",
        "^metaflux.architecture-integration.vulkan-worker$", "--verbose",
        "--output-on-failure", "--no-tests=error"]))
    print("Actual compute/execution/host ownership and Vulkan output/lifetime verified")


if __name__ == "__main__":
    main()

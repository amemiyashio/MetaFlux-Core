#!/usr/bin/env python3
"""Exercise configured v0.3 11-layer module ownership, C17 closures and optional builds."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".agent"))

CANONICAL_ELEVEN_ROOTS = (
    'contracts', 'kernel', 'os', 'hal', 'storage',
    'compiler', 'compute', 'runtime', 'transport', 'adapters', 'services',
)
LEGACY_REMOVED_ROOTS = (
    'plugins', 'operators', 'platform', 'execution', 'transports', 'linux-kernel-drivers',
)


def run(argv: list[str]) -> str:
    print('+', shlex.join(argv), flush=True)
    result = subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    print(result.stdout, flush=True)
    if result.returncode:
        raise AssertionError(f'command exited {result.returncode}')
    return result.stdout


def graph(build: Path) -> dict[str, dict]:
    document = json.loads((build / 'metaflux-component-graph.json').read_text())
    run([sys.executable, '-B', str(ROOT / 'tools/check-component-graph.py'),
         str(build / 'metaflux-component-graph.json')])
    by_id = {item['id']: item for item in document['components']}
    legacy_prefixes = tuple(root + '/' for root in LEGACY_REMOVED_ROOTS)
    for item in by_id.values():
        identity, directory = item['id'], item['source_dir']
        assert not directory.startswith(legacy_prefixes), item
        assert item.get('layer', '').startswith('L'), item
        top_root = identity.split('.', 1)[0]
        assert top_root in CANONICAL_ELEVEN_ROOTS, item
        assert directory == top_root or directory.startswith(top_root + '/'), item
    edges: dict[str, set[str]] = {identity: set() for identity in by_id}
    for source, target in document['edges']:
        edges[source].add(target)
    # Check the complete transitive application closure, including indirect edges.
    for identity, item in by_id.items():
        if not identity.startswith('adapters.'):
            continue
        pending, visited = [identity], set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            assert by_id[current]['language'] == 'C', (identity, current)
            assert by_id[current]['role'] != 'l10-service', (identity, current)
            pending.extend(edges[current])
    return by_id


def source_graph(build: Path) -> None:
    for legacy in LEGACY_REMOVED_ROOTS:
        assert not (ROOT / legacy).exists(), f'superseded {legacy}/ root remains'
    for canonical in CANONICAL_ELEVEN_ROOTS:
        assert (ROOT / canonical).is_dir(), f'missing canonical layer root {canonical}/'
    by_id = graph(build)
    required = {
        'contracts.hal', 'contracts.operator', 'contracts.protocol.client',
        'contracts.shared.device', 'contracts.storage',
        'os.linux.privilege', 'os.linux.uring',
        'hal.cpu', 'hal.binding', 'hal.power.amd',
        'hal.gpu.amd-kfd', 'hal.gpu.amd-kfd.bridge', 'hal.gpu.amd-kfd.core',
        'storage.blockio', 'storage.kvstore', 'storage.tiering',
        'compiler.ir', 'compiler.frontends.ptx', 'compiler.targets.cpu',
        'compute.core', 'compute.core.dispatch', 'compute.engines.native',
        'compute.kernels.amd-rdna3', 'compute.kernels.amd-rdna3.blob',
        'runtime.core', 'runtime.session', 'runtime.assembly',
        'transport.shm.client', 'transport.shm.worker',
        'adapters.cuda.driver', 'adapters.cuda.cublas', 'adapters.cuda.nvml',
        'adapters.cuda.cublas.abi', 'adapters.cuda.cublaslt.abi',
        'adapters.cuda.cufft.abi', 'adapters.cuda.cusolver.abi', 'adapters.ggml',
        'services.metafluxd',
    }
    assert required <= by_id.keys(), sorted(required - by_id.keys())
    commands = json.loads((build / 'compile_commands.json').read_text())
    legacy_prefixes = tuple(root + '/' for root in LEGACY_REMOVED_ROOTS)
    bridge_commands = []
    for command in commands:
        source = Path(command['file']).resolve()
        relative = source.relative_to(ROOT).as_posix()
        assert not relative.startswith(legacy_prefixes), relative
        assert source.is_file(), source
        if relative == 'hal/gpu/amd-kfd/bridge/src/bridge.c':
            bridge_commands.append(command['command'])
        if '/metaflux_adapter_' in command['command'] or relative.startswith('adapters/ggml/src/'):
            assert '-std=c17' in command['command'], command
            assert source.suffix == '.c', source
    # Test fixtures compile private bridge state deliberately; production clients
    # must consume the one registered execution library instead of recompiling it.
    production = [cmd for cmd in bridge_commands if '/tests/' not in cmd]
    assert len(production) == 1, production
    assert 'metaflux_execution_amd_kfd_bridge.dir' in production[0], production
    for relative, expected in {
        'compute/kernels/amd-rdna3/kernels/native.cl':
            '1ee82d16d8dec103dd8d7c0155b6c6e5460cab93bdb1e908de2a602054511a66',
        'compute/kernels/amd-rdna3/include/metaflux/compute/kernels/amd_rdna3/native_kernels_blob.hpp':
            '1588870c101bb37a04ee53fe9cf07851f7d35215a0e014284299993bbb03629e',
    }.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    print('Configured v0.3 11-layer ownership, transitive C17 closure and original kernel bytes verified')


def provider() -> None:
    build = ROOT / 'tmp/build/module-layout-provider'
    run(['cmake', '--preset', 'provider', '-B', str(build)])
    run(['cmake', '--build', str(build), '--parallel', '2'])
    by_id = graph(build)
    assert not any(item['language'] == 'CXX' for item in by_id.values()), by_id
    # These existing ABI gates inspect actual DT_NEEDED, SONAME, exports and
    # bootstrap calls for all three providers, rather than inferring from CMake.
    run(['ctest', '--test-dir', str(build), '-R', r'^metaflux\.abi\.provider\.',
         '--output-on-failure', '--no-tests=error'])
    print('Independent provider-only build and binary ABI checks passed')


def vulkan() -> None:
    from repo_engine.repo_environment import RepoEnvironmentSpec, repo_flake_revision, repo_nix_command
    scheduler_path = ROOT / '.agent/agent_tmp/harness/repo-scheduler.json'
    flake_rev = (json.loads(scheduler_path.read_text())['repo_flake_revision']
                 if scheduler_path.is_file() else repo_flake_revision(ROOT))
    spec = RepoEnvironmentSpec('vulkan', flake_rev, '')
    build = ROOT / 'tmp/build/module-layout-vulkan'
    options = {
        'CMAKE_C_COMPILER': 'clang', 'CMAKE_CXX_COMPILER': 'clang++',
        'METAFLUX_ENABLE_WERROR': 'ON', 'BUILD_TESTING': 'OFF',
        'METAFLUX_BUILD_VULKAN_BACKEND': 'ON', 'METAFLUX_BUILD_COMPILER': 'ON',
        'METAFLUX_VULKAN_BACKEND_SHARED': 'ON',
        'METAFLUX_BUILD_CUDA_DRIVER_PROVIDER': 'OFF', 'METAFLUX_BUILD_CUBLAS_PROVIDER': 'OFF',
        'METAFLUX_BUILD_NVML_PROVIDER': 'OFF', 'METAFLUX_BUILD_CUDA_PTX_FRONTEND': 'OFF',
        'METAFLUX_BUILD_CPU_BACKEND_COMPILER': 'OFF', 'METAFLUX_BUILD_CPU_BACKEND_RUNTIME': 'OFF',
        'METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND': 'OFF',
        'METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH': 'OFF', 'METAFLUX_BUILD_DAEMON': 'OFF',
        'METAFLUX_BUILD_LLAMA_BACKEND': 'OFF',
    }
    # Let the declared Vulkan shell supply its pinned SDK, without a host search.
    configure = ['python3', '-B', '-c',
        'import os,subprocess,sys; subprocess.run(sys.argv[1:]+["-DMETAFLUX_VULKAN_SDK_DIR="+os.environ["VULKAN_SDK"]],check=True)',
        'cmake', '-S', str(ROOT), '-B', str(build), '-G', 'Ninja',
        *[f'-D{key}={value}' for key, value in options.items()]]
    run(repo_nix_command(ROOT, spec, configure))
    run(repo_nix_command(ROOT, spec, ['cmake', '--build', str(build), '--parallel', '2',
                                    '--target', 'metaflux_execution_vulkan', 'metaflux_compiler_vulkan']))
    by_id = graph(build)
    assert {'hal.gpu.vulkan', 'compute.engines.vulkan', 'compiler.targets.vulkan'} <= by_id.keys(), by_id
    assert (build / 'compute/engines/vulkan/libmetaflux_vulkan_backend.so').is_file()
    print('Vulkan runtime and compiler built and registered with preserved packaged library name')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('graph', 'provider', 'vulkan'))
    parser.add_argument('--build', type=Path)
    args = parser.parse_args()
    if args.mode == 'graph':
        assert args.build is not None
        source_graph(args.build)
    elif args.mode == 'provider':
        provider()
    else:
        vulkan()


if __name__ == '__main__':
    main()

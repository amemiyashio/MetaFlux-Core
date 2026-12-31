#!/usr/bin/env python3
"""Validate the MetaFlux v0.3 11-layer (L00..L10) component dependency graph.

Consumes the JSON written by cmake/MetaFluxComponentGraph.cmake at configure
time and enforces six strict architectural invariants:

1. 6-way 1-to-1 bijection: every component's layer (L00..L10), role prefix
   (l00-*..l10-*), component id prefix (<layer_dir>.*), and top-level
   source_dir (<layer_dir>/...) must agree 1-to-1.
2. Strict 11-layer unidirectional whitelist: every edge (source -> target) must
   satisfy target_layer in ALLOWED_LAYER_DEPS[source_layer].
3. Acyclic DAG: topological cycle check over the complete component graph.
4. Language wall: a C component may never link a CXX component, and every
   L09 adapters.* component's entire transitive closure must be pure C.
5. Client/service orthogonality: L10 services may never link L09 adapters or
   L06 compute engines; client-side L08/L09/L07-client components may never
   link L10 services.
6. Fine-grained ADR boundaries:
   - L07 runtime.session links only L00 contracts.
   - L07 runtime.assembly.plugin-loader links only L00 contracts.
   - L06 compute.engines.native links zero L03 hal.* components (pure dlopen).
   - L05 compiler may link at most L03 hal.cpu (never GPU HALs).
   - L10 services.metafluxd never links L06 compute.* or L03 hal.binding.
   - L09 adapters.cuda.* never links L03 hal.* or L06 compute.*.

Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LAYER_TO_ROOT: dict[int, str] = {
    0: "contracts",
    1: "kernel",
    2: "os",
    3: "hal",
    4: "storage",
    5: "compiler",
    6: "compute",
    7: "runtime",
    8: "transport",
    9: "adapters",
    10: "services",
}

ROLE_TO_LAYER: dict[str, int] = {
    "l00-contract": 0,
    "l01-kernel": 1,
    "l02-os": 2,
    "l03-hal-c": 3,
    "l03-hal-plugin": 3,
    "l03-hal-binding": 3,
    "l04-storage-c": 4,
    "l04-storage-tiering": 4,
    "l05-compiler-ir": 5,
    "l05-compiler-frontend": 5,
    "l05-compiler-target": 5,
    "l06-compute-core": 6,
    "l06-compute-kernel": 6,
    "l06-compute-engine": 6,
    "l07-runtime-core": 7,
    "l07-runtime-session": 7,
    "l07-runtime-assembly": 7,
    "l07-runtime-client": 7,
    "l08-transport-client": 8,
    "l08-transport-worker": 8,
    "l09-adapter": 9,
    "l10-service": 10,
}

# Strict unidirectional layer dependency whitelist (target_layer <= source_layer).
ALLOWED_LAYER_DEPS: dict[int, set[int]] = {
    0: set(),                             # L00 contracts: zero dependencies
    1: {0},                               # L01 kernel: L00 UAPI only
    2: {0, 2},                            # L02 os: pure C17 libc-only + intra-L02
    3: {0, 2, 3},                         # L03 hal: L00, L02, intra-L03
    4: {0, 2, 3, 4},                      # L04 storage: L00, L02, L03, intra-L04
    5: {0, 3, 5},                         # L05 compiler: L00, L03(hal.cpu only), intra-L05
    6: {0, 3, 4, 5, 6},                   # L06 compute: L00, L03..L05, intra-L06
    7: {0, 2, 3, 5, 6, 7},                # L07 runtime (session restricted to {0})
    8: {0, 2, 7, 8},                      # L08 transport: L00, L02, L07, intra-L08
    9: {0, 2, 3, 4, 6, 7, 8, 9},          # L09 adapters: STRICT C17 closure, NO L05/L10
    10: {0, 2, 3, 4, 5, 7, 8, 10},        # L10 services: NO L06, NO L09!
}

CLIENT_SIDE_ROLES: frozenset[str] = frozenset({
    "l07-runtime-client",
    "l08-transport-client",
    "l09-adapter",
})


def _detect_cycles(nodes: list[str], adjacency: dict[str, list[str]]) -> list[list[str]]:
    state: dict[str, int] = {node: 0 for node in nodes}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in adjacency.get(node, ()):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
            elif nxt_state == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(nodes):
        if state[node] == 0:
            dfs(node)
    return cycles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="path to metaflux-component-graph.json")
    arguments = parser.parse_args()

    try:
        document = json.loads(arguments.graph.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"error: cannot load {arguments.graph}: {error}", file=sys.stderr)
        return 1

    components = document.get("components")
    edges = document.get("edges")
    if not isinstance(components, list) or not components:
        print("error: graph contains no components", file=sys.stderr)
        return 1
    if not isinstance(edges, list):
        print("error: graph has no edges array", file=sys.stderr)
        return 1

    by_id: dict[str, dict] = {}
    errors: list[str] = []

    for entry in components:
        comp_id = entry.get("id", "")
        if comp_id in by_id:
            errors.append(f"duplicate component id in graph: {comp_id}")
            continue
        by_id[comp_id] = entry

        role = entry.get("role", "")
        layer_num = ROLE_TO_LAYER.get(role)
        if layer_num is None:
            errors.append(f"component {comp_id} has unknown v0.3 role '{role}'")
            continue

        expected_layer = f"L{layer_num:02d}"
        actual_layer = entry.get("layer")
        if actual_layer != expected_layer:
            errors.append(
                f"component {comp_id} layer mismatch: expected '{expected_layer}' for role "
                f"'{role}', got '{actual_layer}'"
            )

        expected_root = LAYER_TO_ROOT[layer_num]
        source_dir = entry.get("source_dir", "")
        top_dir = source_dir.split("/", 1)[0] if source_dir else ""
        if top_dir != expected_root:
            errors.append(
                f"bijection violation: component {comp_id} ({expected_layer}, role '{role}') "
                f"lives in '{source_dir}', expected top-level root '{expected_root}/'"
            )
        id_prefix = comp_id.split(".", 1)[0]
        if id_prefix != expected_root:
            errors.append(
                f"bijection violation: component {comp_id} ({expected_layer}) id prefix "
                f"'{id_prefix}' does not match layer root '{expected_root}'"
            )

        if layer_num == 2 and entry.get("language") != "C":
            errors.append(f"L02 os component {comp_id} must be pure C17, got '{entry.get('language')}'")
        if layer_num == 9 and entry.get("language") != "C":
            errors.append(f"L09 adapter component {comp_id} must be pure C17, got '{entry.get('language')}'")

    adjacency: dict[str, list[str]] = {cid: [] for cid in by_id}
    for source_id, target_id in edges:
        source = by_id.get(source_id)
        target = by_id.get(target_id)
        if source is None or target is None:
            errors.append(f"edge {source_id} -> {target_id} references an unknown component")
            continue

        adjacency[source_id].append(target_id)

        source_role = source["role"]
        target_role = target["role"]
        source_layer = ROLE_TO_LAYER.get(source_role)
        target_layer = ROLE_TO_LAYER.get(target_role)
        if source_layer is None or target_layer is None:
            continue

        allowed_layers = ALLOWED_LAYER_DEPS[source_layer]
        if target_layer not in allowed_layers:
            errors.append(
                f"layer violation: {source_id} (L{source_layer:02d}, role '{source_role}') links "
                f"{target_id} (L{target_layer:02d}, role '{target_role}'); "
                f"L{source_layer:02d} may only depend on {sorted(f'L{x:02d}' for x in allowed_layers)}"
            )

        if source["language"] == "C" and target["language"] == "CXX":
            errors.append(
                f"language wall violated: C component {source_id} links CXX component {target_id}"
            )

        if source_role in CLIENT_SIDE_ROLES and target_role == "l10-service":
            errors.append(f"client-side component {source_id} links L10 service {target_id}")

        # Fine-grained ADR boundaries.
        if source_id == "runtime.session" and target_layer != 0:
            errors.append(
                f"ADR-004 violation: runtime.session may only link L00 contracts, linked {target_id}"
            )
        if source_id == "runtime.assembly.plugin-loader" and target_layer != 0:
            errors.append(
                f"ADR-004 violation: runtime.assembly.plugin-loader may only link L00 contracts, "
                f"linked {target_id}"
            )
        if source_id == "compute.engines.native" and target_layer == 3:
            errors.append(
                f"ADR-003/004 violation: compute.engines.native must dlopen L03 hal plugins, "
                f"never link {target_id} at compile time"
            )
        if source_layer == 5 and target_layer == 3 and target_id != "hal.cpu":
            errors.append(
                f"L05 compiler component {source_id} may only link L03 hal.cpu, linked {target_id}"
            )
        if source_layer == 10 and target_role == "l03-hal-binding":
            errors.append(
                f"ADR-004 violation: L10 service {source_id} may not bypass L07 runtime to link "
                f"L03 binding {target_id}"
            )
        if source_id.startswith("adapters.cuda.") and target_layer in {3, 6}:
            errors.append(
                f"adapters.cuda.* component {source_id} must not link hardware/compute component {target_id}"
            )
        if source_role == "l08-transport-client" and target_role == "l08-transport-worker":
            errors.append(
                f"transport split violation: client {source_id} links worker {target_id}"
            )

    # Topological cycle check across the full component graph.
    for cycle in _detect_cycles(list(by_id.keys()), adjacency):
        errors.append("dependency cycle detected: " + " -> ".join(cycle))

    # Full transitive pure-C17 closure check for every L09 adapter component (ADR-005).
    for comp_id, entry in sorted(by_id.items()):
        if entry.get("role") != "l09-adapter":
            continue
        pending = [comp_id]
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            cur_entry = by_id[current]
            if cur_entry.get("language") != "C":
                errors.append(
                    f"ADR-005 C17 closure violated: L09 adapter {comp_id} transitively links "
                    f"non-C component {current} ({cur_entry.get('language')})"
                )
            if cur_entry.get("role") == "l10-service":
                errors.append(
                    f"client/service wall violated: L09 adapter {comp_id} transitively links "
                    f"L10 service {current}"
                )
            pending.extend(adjacency.get(current, ()))

    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        print(
            f"component graph validation failed with {len(errors)} error(s)",
            file=sys.stderr,
        )
        return 1

    layer_counts: dict[str, int] = {}
    for entry in components:
        lbl = entry.get("layer", "?")
        layer_counts[lbl] = layer_counts.get(lbl, 0) + 1
    summary = ", ".join(f"{k}:{layer_counts[k]}" for k in sorted(layer_counts))
    print(
        f"component graph: ok ({len(components)} component(s) across "
        f"{len(layer_counts)} layer(s) [{summary}], {len(edges)} acyclic edge(s))"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

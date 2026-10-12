"""Replay W4 route logs without confusing quality and generation scopes."""
from __future__ import annotations

from collections import Counter
import re
from typing import Iterable


REPO_ROUTE_PROJECTIONS = frozenset({"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
_EVENT = re.compile(r"^MF_ROUTE_(TARGET|DISPATCH) w4=(\d+) m=(\d+) n=(\d+) k=(\d+)(?: weight=(\S+))?$")
_WEIGHT = re.compile(r"blk\.(\d+)\.([a-z_]+)\.weight")
_RETAINED = re.compile(r"^MF_ROUTE_RETAINED weight=(\S+)$")


def _graph_events(events: list[tuple], expected_layers: set[int]):
    """Replay the pinned single-sequence graph, including output-row pruning."""
    expected = {f"blk.{layer}.{projection}.weight" for layer in expected_layers
                for projection in REPO_ROUTE_PROJECTIONS}
    first_query = f"blk.{min(expected_layers)}.attn_q.weight"
    targets, dispatched = Counter(), Counter()
    phase = None
    pending = []

    def finish():
        if phase is None:
            return
        if targets != dispatched:
            raise ValueError("raw graph target and dispatch identities differ")
        names = Counter(identity[0] for identity in dispatched.elements())
        if set(names) != expected or any(count != 1 for count in names.values()):
            raise ValueError("raw graph has incomplete or duplicate layer/projection coverage")

    for kind, identity in events:
        name, m, _, _ = identity
        if kind == "TARGET" and name == first_query:
            finish()
            for item in pending:
                yield phase, item
            pending = []
            targets, dispatched = Counter(), Counter()
            # The query input defines the graph's token batch. A last-layer
            # FFN can have m=1 after output-row selection in the same prefill.
            phase = "prefill" if m > 1 else "decode"
        if phase is None:
            raise ValueError("raw graph lacks its first query layer/projection")
        if kind == "TARGET":
            targets[identity] += 1
        else:
            dispatched[identity] += 1
            pending.append(identity)
    finish()
    for item in pending:
        yield phase, item


def _scope(logs: Iterable[str], *, require_named: bool, expected_layers: set[int], phases: tuple[str, ...]) -> dict:
    totals = Counter()
    weights = {"prefill": Counter(), "decode": Counter()}
    retained = Counter()
    for log in logs:
        targets, dispatched = Counter(), Counter()
        events = []
        process_weights = {"prefill": set(), "decode": set()}
        for line in log.splitlines():
            # The client streams tokens without a newline. A complete stderr
            # event can therefore follow token text in the captured pipe.
            position = line.find("MF_ROUTE_")
            if position < 0:
                continue
            line = line[position:]
            if line.startswith("MF_ROUTE_RETAINED "):
                match = _RETAINED.fullmatch(line)
                if match is None:
                    raise ValueError("malformed CPU retention event")
                retained[match[1]] += 1
                continue
            if not line.startswith(("MF_ROUTE_TARGET ", "MF_ROUTE_DISPATCH ")):
                raise ValueError("malformed raw route event")
            match = _EVENT.fullmatch(line)
            if match is None:
                raise ValueError("malformed raw route event")
            kind, w4, m, n, k, name = match.groups()
            if w4 != "1" or min(int(m), int(n), int(k)) <= 0:
                raise ValueError("raw route event changed W4 arithmetic or has invalid dimensions")
            if require_named and (not name or _WEIGHT.fullmatch(name) is None):
                raise ValueError("raw route event lacks a transformer weight identity")
            identity = (name, int(m), int(n), int(k))
            events.append((kind, identity))
            if kind == "TARGET":
                targets[identity] += 1
            else:
                dispatched[identity] += 1
        # A target event is emitted before execution, a dispatch after success.
        # Compare each process independently; another run cannot fill a gap.
        if require_named or targets:
            if targets != dispatched:
                raise ValueError("raw route targets and successful dispatch identities differ")
        classified = (_graph_events(events, expected_layers) if require_named else
                      (("prefill" if identity[1] >= 16 else "decode", identity)
                       for kind, identity in events if kind == "DISPATCH"))
        for phase, identity in classified:
            totals[f"repo_{phase}_dispatches"] += 1
            name = identity[0]
            if name:
                weights[phase][name] += 1
                process_weights[phase].add(name)
        if require_named:
            for phase in phases:
                layers = {}
                for name in process_weights[phase]:
                    match = _WEIGHT.fullmatch(name)
                    layers.setdefault(int(match[1]), set()).add(match[2])
                if set(layers) != expected_layers or any(values != REPO_ROUTE_PROJECTIONS for values in layers.values()):
                    raise ValueError(f"raw process {phase} has incomplete layer/projection coverage")
        fallback = log.count("matmul not claimed")
        if fallback:
            raise ValueError("raw route contains an undeclared fallback")
        totals["repo_target_ops"] += sum(targets.values()) if targets else sum(dispatched.values())
        totals["repo_w4_dispatches"] += sum(dispatched.values())
    return {key: totals[key] for key in ("repo_target_ops", "repo_w4_dispatches", "repo_prefill_dispatches", "repo_decode_dispatches")} | {
        "repo_fallbacks": 0,
        "repo_phase_basis": "single-sequence-query-graph" if require_named else "unverified-batch-shape",
        "repo_prefill_weight_dispatches": dict(sorted(weights["prefill"].items())),
        "repo_decode_weight_dispatches": dict(sorted(weights["decode"].items())),
        "repo_cpu_retained_ops": sum(retained.values()), "repo_cpu_retained_weights": dict(sorted(retained.items())),
    }


def repo_summarize_route(quality_logs: Iterable[str], inference_logs: Iterable[str], *,
                         model_layers: int | None = None, require_named: bool = False) -> dict:
    """Return scoped counts and only the layer coverage observed in raw logs."""
    if require_named and (type(model_layers) is not int or model_layers < 2):
        raise ValueError("route lacks measured model layer count")
    expected = set(range(1, model_layers)) if type(model_layers) is int and model_layers > 1 else set()
    quality = _scope(quality_logs, require_named=require_named, expected_layers=expected, phases=("prefill",))
    inference = _scope(inference_logs, require_named=require_named, expected_layers=expected, phases=("prefill", "decode"))
    observed = []
    for scope, phase in ((quality, "prefill"), (inference, "prefill"), (inference, "decode")):
        projections = {}
        for name in scope[f"repo_{phase}_weight_dispatches"]:
            match = _WEIGHT.fullmatch(name)
            if match:
                projections.setdefault(int(match[1]), set()).add(match[2])
        observed.append(projections)
    verified = bool(expected) and all(
        set(layers) == expected
        and all(projections == REPO_ROUTE_PROJECTIONS for projections in layers.values())
        for layers in observed
    )
    if require_named and not verified:
        raise ValueError("named route trace has incomplete layer/projection coverage")
    retained_weights = {f"blk.0.{projection}.weight" for projection in REPO_ROUTE_PROJECTIONS} | {"output.weight"}
    if require_named and set(quality["repo_cpu_retained_weights"]) != retained_weights:
        raise ValueError("quality trace has incomplete or undeclared CPU retention")
    if require_named and (not quality["repo_prefill_dispatches"] or not inference["repo_prefill_dispatches"]
                          or not inference["repo_decode_dispatches"]):
        raise ValueError("scoped route lacks quality prefill or generation prefill/decode coverage")
    return {
        "repo_target_ops": quality["repo_target_ops"] + inference["repo_target_ops"],
        "repo_w4_dispatches": quality["repo_w4_dispatches"] + inference["repo_w4_dispatches"],
        "repo_fallbacks": 0,
        "repo_quality": quality,
        "repo_inference": inference,
        "repo_layer_coverage": {
            "repo_verified": verified,
            "repo_model_layers": model_layers,
            "repo_expected_gpu_layers": sorted(expected),
            "repo_quality_projections": {str(k): sorted(v) for k, v in sorted(observed[0].items())},
            "repo_inference_projections": {
                "repo_prefill": {str(k): sorted(v) for k, v in sorted(observed[1].items())},
                "repo_decode": {str(k): sorted(v) for k, v in sorted(observed[2].items())},
            },
        },
    }


__all__ = ["REPO_ROUTE_PROJECTIONS", "repo_summarize_route"]

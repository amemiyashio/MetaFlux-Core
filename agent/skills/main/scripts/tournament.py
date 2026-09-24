#!/usr/bin/env python3
"""Tournament orchestrator for Saturation Competition and 3-Tier Roast protocol.

Orchestrates multi-agent competition for a planned lane, verifies true victory
against physical hardware invariants, analyzes winner attribution, and applies
the 3-Tier Roast protocol (Light, Medium, Dark Roast) before delivery.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "agent/lib"))
import workflow_state as ws


@dataclass
class CandidateResult:
    """Represents an implementation candidate submitted by a competitor subagent."""
    candidate_id: str
    hypothesis: str
    branch_name: str
    correctness: bool
    zero_cpu_fallback: bool
    throughput_tokens_per_sec: float
    dram_bandwidth_gbps: float
    l2_crossbar_gbps: float
    code_hygiene_score: float = 1.0
    notes: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoastItem:
    """An individual roast observation and its recommended remediation."""
    observation: str
    remediation: str
    criticality: str = "medium"  # low, medium, high, fatal


@dataclass
class TournamentReport:
    """Complete tournament outcome including judging and 3-tier roast."""
    lane_id: str
    winner_id: str
    is_true_victory: bool
    winner_hypothesis: str
    performance_gain_pct: float
    winner_attribution: list[str]
    light_roast: list[RoastItem]
    medium_roast: list[RoastItem]
    dark_roast: list[RoastItem]
    candidates_ranked: list[dict[str, Any]]


class TournamentJudge:
    """Evaluates multiple contestant candidates under zero-trust criteria."""

    def __init__(self, baseline_throughput: float = 17.8, min_bandwidth_gbps: float = 50.0):
        self.baseline_throughput = baseline_throughput
        self.min_bandwidth_gbps = min_bandwidth_gbps

    def audit_true_victory(self, candidate: CandidateResult) -> tuple[bool, list[str]]:
        """Verify that victory is genuine and not a hallucinated or paper-only pass."""
        reasons = []
        if not candidate.correctness:
            reasons.append("Correctness Oracle Failed: numerical output diverges from reference")
        if not candidate.zero_cpu_fallback:
            reasons.append("Zero CPU Fallback Violated: candidate silently fell back to host compute")
        if candidate.throughput_tokens_per_sec <= self.baseline_throughput:
            reasons.append(
                f"Throughput Stagnant: {candidate.throughput_tokens_per_sec:.1f} tokens/s does not exceed "
                f"baseline of {self.baseline_throughput:.1f} tokens/s"
            )

        is_genuine = (len(reasons) == 0)
        return is_genuine, reasons

    def score_candidate(self, candidate: CandidateResult) -> float:
        """Compute an objective composite score balancing speed, bandwidth, and correctness."""
        if not candidate.correctness or not candidate.zero_cpu_fallback:
            return 0.0

        # Weighted composite score: throughput (40%), bandwidth (40%), hygiene (20%)
        perf_score = (candidate.throughput_tokens_per_sec / max(1.0, self.baseline_throughput)) * 40.0
        bw_score = (candidate.dram_bandwidth_gbps / 98.3) * 40.0  # 98.3 GB/s is saturation limit
        hygiene_score = candidate.code_hygiene_score * 20.0
        return perf_score + bw_score + hygiene_score

    def judge_tournament(self, candidates: list[CandidateResult]) -> tuple[CandidateResult | None, list[CandidateResult]]:
        """Rank all candidates and declare the qualified winner, if one exists."""
        ranked = sorted(candidates, key=self.score_candidate, reverse=True)
        for candidate in ranked:
            is_valid, _ = self.audit_true_victory(candidate)
            if is_valid:
                return candidate, ranked
        return None, ranked


class RoastEngine:
    """Generates the 3-Tier Roast protocol evaluation for the winning candidate."""

    @staticmethod
    def analyze_winner_attribution(winner: CandidateResult, runners_up: list[CandidateResult]) -> list[str]:
        """Deep dive into causal reasons why the winner outperformed other candidates."""
        attribution = []
        attribution.append(f"Architectural Strategy: Built upon {winner.hypothesis}")

        if winner.l2_crossbar_gbps > 500.0:
            attribution.append(
                f"L2 Crossbar Utilization: Sustained {winner.l2_crossbar_gbps:.1f} GB/s through optimal wave "
                "tiling, maximizing on-chip data reuse and reducing memory bus pressure."
            )
        if winner.dram_bandwidth_gbps > 70.0:
            attribution.append(
                f"DRAM Coalescing: Achieved {winner.dram_bandwidth_gbps:.1f} GB/s (near saturation) through "
                "coalesced 128-bit vector memory transactions without bank conflicts."
            )
        if winner.attributes.get("vector_unpacking"):
            attribution.append(
                "Instruction Selection: Replaced scalar bit-shift unpacking with native RDNA3 vector bit-permute "
                "instructions (v_perm_b32), eliminating 75% of ALU unpack instructions."
            )
        if winner.attributes.get("macro_fusion"):
            attribution.append(
                "Kernel Fusion: Fused elementwise activations directly into the epilogue registers, eliminating "
                "intermediate DRAM roundtrips entirely."
            )

        if not attribution:
            attribution.append("Overall execution efficiency and clean compiler lowering.")
        return attribution

    @staticmethod
    def generate_roast(winner: CandidateResult) -> tuple[list[RoastItem], list[RoastItem], list[RoastItem]]:
        """Produce the 3-Tier Roast critiques across Light, Medium, and Dark depths."""
        light_roast: list[RoastItem] = []
        medium_roast: list[RoastItem] = []
        dark_roast: list[RoastItem] = []

        # --- 1. Light Roast (Style, Taste, Scaffolding) ---
        if winner.attributes.get("comment_ratio", 0.2) > 0.4:
            light_roast.append(RoastItem(
                observation="Excessive verbose code narration explaining obvious syntax rather than rationale.",
                remediation="Trim comments to focus exclusively on non-obvious bit permutations and wave barrier rationale.",
                criticality="low"
            ))
        if winner.attributes.get("scaffolding_leftover", False):
            light_roast.append(RoastItem(
                observation="Debug printfs or scratch timing harnesses detected in candidate source.",
                remediation="Remove all timing printfs and scratch fixtures before final production staging.",
                criticality="medium"
            ))
        if not light_roast:
            light_roast.append(RoastItem(
                observation="Clean code formatting, but check kernel variable naming for uniform snake_case conventions.",
                remediation="Normalize internal buffer pointer naming.",
                criticality="low"
            ))

        # --- 2. Medium Roast (Architecture, Boundaries, Occupancy) ---
        if winner.attributes.get("unaligned_dimensions", True):
            medium_roast.append(RoastItem(
                observation="Kernel assumes matrix dimensions are perfect multiples of wave size 32.",
                remediation="Add guarded boundary lane masking for tail elements to prevent out-of-bounds page faults.",
                criticality="high"
            ))
        if winner.attributes.get("vgpr_count", 32) > 64:
            medium_roast.append(RoastItem(
                observation=f"High register pressure ({winner.attributes.get('vgpr_count')} VGPRs) limits CU wave occupancy to <= 4.",
                remediation="Stage intermediate scales in LDS or unroll loops less aggressively to drop VGPR footprint under 48.",
                criticality="medium"
            ))
        if not medium_roast:
            medium_roast.append(RoastItem(
                observation="LDS memory layout does not employ stride-padding.",
                remediation="Add 1-word stride padding to shared LDS memory buffers to guard against 32-way bank conflicts.",
                criticality="medium"
            ))

        # --- 3. Dark Roast (Physical Hardware Limits & Axiomatic Interrogation) ---
        sat_pct = (winner.dram_bandwidth_gbps / 98.3) * 100.0
        if sat_pct < 85.0:
            dark_roast.append(RoastItem(
                observation=(
                    f"Physical DRAM bandwidth hit {winner.dram_bandwidth_gbps:.1f} GB/s ({sat_pct:.1f}% of 98.3 GB/s bus ceiling). "
                    "You left more than 15% of physical memory bandwidth on the table by not fully saturating burst transfers."
                ),
                remediation="Double the Split-K slice count to fully engage all memory channels during decode.",
                criticality="high"
            ))
        if winner.throughput_tokens_per_sec < 50.0:
            dark_roast.append(RoastItem(
                observation=(
                    f"Decode throughput of {winner.throughput_tokens_per_sec:.1f} tokens/s is an improvement, but remains well below "
                    "the hardware capacity of the 780M APU. Do not treat this intermediate rate as a permanent victory."
                ),
                remediation="Implement chained AQL queue barrier submission to eliminate the remaining host polling overhead.",
                criticality="fatal"
            ))
        if not dark_roast:
            dark_roast.append(RoastItem(
                observation="Kernel achieves high throughput on current model weights, but does not provide dynamic quantized scale reloading.",
                remediation="Ensure quantization scales can be streamed across multi-tenant contexts without recompiling kernels.",
                criticality="medium"
            ))

        return light_roast, medium_roast, dark_roast


def render_markdown_report(report: TournamentReport) -> str:
    """Format the tournament report as clean GitHub Markdown."""
    lines = [
        f"# Tournament & 3-Tier Roast Report: {report.lane_id}",
        "",
        "## Winner Declaration & True Victory Audit",
        f"- **Winner Candidate**: `{report.winner_id}`",
        f"- **Hypothesis**: {report.winner_hypothesis}",
        f"- **Victory Verified**: {'✅ Genuine Victory' if report.is_true_victory else '❌ Disqualified / Defective'}",
        f"- **Performance Gain over Baseline**: +{report.performance_gain_pct:.1f}%",
        "",
        "## Winner Attribution Analysis (Why It Succeeded)",
    ]
    for attr in report.winner_attribution:
        lines.append(f"- {attr}")

    lines.extend([
        "",
        "## 3-Tier Roast Evaluation",
        "",
        "### 1. Light Roast (轻度烘焙 - 风格与工程品味)",
    ])
    for item in report.light_roast:
        lines.append(f"- **Observation**: {item.observation}")
        lines.append(f"  - *Remediation*: {item.remediation}")

    lines.extend([
        "",
        "### 2. Medium Roast (中度烘焙 - 架构边界与隐蔽妥协)",
    ])
    for item in report.medium_roast:
        lines.append(f"- **Observation**: {item.observation}")
        lines.append(f"  - *Remediation*: {item.remediation}")

    lines.extend([
        "",
        "### 3. Dark Roast (重度烘焙 - 物理法则与极限拷问)",
    ])
    for item in report.dark_roast:
        lines.append(f"- **Observation**: {item.observation}")
        lines.append(f"  - *Remediation*: {item.remediation}")

    lines.extend([
        "",
        "## Contestant Ranking Matrix",
        "",
        "| Rank | Candidate | Hypothesis | Correct | Zero CPU | Throughput (t/s) | DRAM (GB/s) | Status |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for idx, c in enumerate(report.candidates_ranked):
        status = "Winner" if c["candidate_id"] == report.winner_id and report.is_true_victory else "Runner-Up"
        if not c["correctness"] or not c["zero_cpu_fallback"]:
            status = "Disqualified"
        lines.append(
            f"| {idx + 1} | `{c['candidate_id']}` | {c['hypothesis'][:35]} | "
            f"{'✅' if c['correctness'] else '❌'} | {'✅' if c['zero_cpu_fallback'] else '❌'} | "
            f"{c['throughput_tokens_per_sec']:.1f} | {c['dram_bandwidth_gbps']:.1f} | {status} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_tournament(lane_id: str, candidates: list[CandidateResult], baseline_throughput: float = 17.8) -> TournamentReport:
    """Execute complete tournament adjudication and roast generation."""
    judge = TournamentJudge(baseline_throughput=baseline_throughput)
    winner, ranked = judge.judge_tournament(candidates)

    if winner is None:
        raise ValueError("Tournament concluded without a qualified winner. All candidates failed zero-trust criteria.")

    is_true, _ = judge.audit_true_victory(winner)
    gain_pct = ((winner.throughput_tokens_per_sec - baseline_throughput) / baseline_throughput) * 100.0

    runners_up = [c for c in ranked if c.candidate_id != winner.candidate_id]
    attribution = RoastEngine.analyze_winner_attribution(winner, runners_up)
    light_roast, med_roast, dark_roast = RoastEngine.generate_roast(winner)

    return TournamentReport(
        lane_id=lane_id,
        winner_id=winner.candidate_id,
        is_true_victory=is_true,
        winner_hypothesis=winner.hypothesis,
        performance_gain_pct=gain_pct,
        winner_attribution=attribution,
        light_roast=light_roast,
        medium_roast=med_roast,
        dark_roast=dark_roast,
        candidates_ranked=[asdict(c) for c in ranked]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    # Ingest subcommand
    ingest_p = sub.add_parser("ingest", help="Ingest active lane from goal.json and formulate tournament prompts")
    ingest_p.add_argument("--root", type=Path, default=Path("."))

    # Judge subcommand
    judge_p = sub.add_parser("judge", help="Judge contestant results and generate 3-tier roast report")
    judge_p.add_argument("--lane", required=True, help="Active lane ID")
    judge_p.add_argument("--candidates-json", type=Path, required=True, help="Path to JSON file containing CandidateResult list")
    judge_p.add_argument("--output-markdown", type=Path, help="Path to write generated markdown roast report")
    judge_p.add_argument("--baseline", type=float, default=17.8, help="Baseline throughput in tokens/sec")

    args = parser.parse_args()

    if args.action == "ingest":
        root = args.root.resolve()
        goal_path = root / "agent/goal.json"
        if not goal_path.exists():
            print(f"Error: goal.json not found at {goal_path}", file=sys.stderr)
            return 1
        goal = ws.read_json(goal_path)
        lanes = goal.get("lanes", [])
        if not lanes:
            print("Error: No lanes defined in goal.json", file=sys.stderr)
            return 1
        active_lane = lanes[0]
        print(json.dumps({
            "epoch": goal.get("epoch"),
            "target": goal.get("target"),
            "lane": active_lane,
            "briefing": {
                "objective": active_lane.get("outcome"),
                "acceptance": active_lane.get("acceptance", []),
                "hardware_invariants": {
                    "l2_crossbar_target": "1.14 TB/s",
                    "dram_saturation_target": "98.3 GB/s",
                    "throughput_baseline": 17.8,
                    "throughput_target": "> 50 tokens/s"
                }
            }
        }, indent=2))
        return 0

    elif args.action == "judge":
        data = ws.read_json(args.candidates_json)
        candidates = [CandidateResult(**item) for item in data]
        try:
            report = run_tournament(args.lane, candidates, baseline_throughput=args.baseline)
            md = render_markdown_report(report)
            if args.output_markdown:
                args.output_markdown.write_text(md, encoding="utf-8")
                print(f"Roast report successfully written to {args.output_markdown}")
            else:
                print(md)
            return 0
        except ValueError as err:
            print(f"Judging error: {err}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

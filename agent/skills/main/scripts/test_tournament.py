#!/usr/bin/env python3
"""Unit tests for the Saturation Competition and 3-Tier Roast Tournament harness."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tournament


class TestTournamentJudge(unittest.TestCase):
    """Tests for zero-trust judging, true victory auditing, and candidate ranking."""

    def setUp(self) -> None:
        self.judge = tournament.TournamentJudge(baseline_throughput=17.8, min_bandwidth_gbps=50.0)

    def test_audit_true_victory_genuine(self) -> None:
        c = tournament.CandidateResult(
            candidate_id="agent-alpha",
            hypothesis="Split-K + Vectorized Unpack",
            branch_name="agent-alpha-branch",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=58.4,
            dram_bandwidth_gbps=84.2,
            l2_crossbar_gbps=750.0,
            code_hygiene_score=1.0,
        )
        is_true, reasons = self.judge.audit_true_victory(c)
        self.assertTrue(is_true)
        self.assertEqual(reasons, [])

    def test_audit_true_victory_disqualifications(self) -> None:
        # Fails correctness
        c_incorrect = tournament.CandidateResult(
            candidate_id="agent-bad-math",
            hypothesis="Fast but wrong",
            branch_name="bad-math",
            correctness=False,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=80.0,
            dram_bandwidth_gbps=90.0,
            l2_crossbar_gbps=800.0,
        )
        is_true, reasons = self.judge.audit_true_victory(c_incorrect)
        self.assertFalse(is_true)
        self.assertTrue(any("Correctness Oracle Failed" in r for r in reasons))

        # Fails CPU fallback
        c_fallback = tournament.CandidateResult(
            candidate_id="agent-cheater",
            hypothesis="Hidden CPU compute",
            branch_name="cheater",
            correctness=True,
            zero_cpu_fallback=False,
            throughput_tokens_per_sec=70.0,
            dram_bandwidth_gbps=10.0,
            l2_crossbar_gbps=20.0,
        )
        is_true, reasons = self.judge.audit_true_victory(c_fallback)
        self.assertFalse(is_true)
        self.assertTrue(any("Zero CPU Fallback Violated" in r for r in reasons))

        # Stagnant throughput (at or below baseline)
        c_stagnant = tournament.CandidateResult(
            candidate_id="agent-slow",
            hypothesis="Baseline unchanged",
            branch_name="slow",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=17.5,
            dram_bandwidth_gbps=60.0,
            l2_crossbar_gbps=100.0,
        )
        is_true, reasons = self.judge.audit_true_victory(c_stagnant)
        self.assertFalse(is_true)
        self.assertTrue(any("Throughput Stagnant" in r for r in reasons))

    def test_score_candidate(self) -> None:
        c_good = tournament.CandidateResult(
            candidate_id="agent-fast",
            hypothesis="Fast",
            branch_name="fast",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=35.6,  # 2x baseline -> 80.0
            dram_bandwidth_gbps=49.15,       # ~0.5 saturation -> 20.0
            l2_crossbar_gbps=200.0,
            code_hygiene_score=1.0,          # 20.0
        )
        score = self.judge.score_candidate(c_good)
        self.assertAlmostEqual(score, 120.0, delta=1.0)

        c_bad = tournament.CandidateResult(
            candidate_id="agent-fail",
            hypothesis="Fail",
            branch_name="fail",
            correctness=False,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=100.0,
            dram_bandwidth_gbps=90.0,
            l2_crossbar_gbps=800.0,
        )
        self.assertEqual(self.judge.score_candidate(c_bad), 0.0)

    def test_judge_tournament_winner_selection(self) -> None:
        c1 = tournament.CandidateResult(
            candidate_id="c1",
            hypothesis="Slow baseline",
            branch_name="b1",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=20.0,
            dram_bandwidth_gbps=55.0,
            l2_crossbar_gbps=100.0,
        )
        c2 = tournament.CandidateResult(
            candidate_id="c2",
            hypothesis="Fastest valid",
            branch_name="b2",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=62.0,
            dram_bandwidth_gbps=85.0,
            l2_crossbar_gbps=700.0,
        )
        c3 = tournament.CandidateResult(
            candidate_id="c3",
            hypothesis="Fastest invalid",
            branch_name="b3",
            correctness=True,
            zero_cpu_fallback=False,  # Disqualified
            throughput_tokens_per_sec=90.0,
            dram_bandwidth_gbps=90.0,
            l2_crossbar_gbps=900.0,
        )

        winner, ranked = self.judge.judge_tournament([c1, c2, c3])
        self.assertIsNotNone(winner)
        self.assertEqual(winner.candidate_id, "c2")
        self.assertEqual(len(ranked), 3)

    def test_judge_tournament_no_winner(self) -> None:
        c_bad = tournament.CandidateResult(
            candidate_id="bad",
            hypothesis="Disqualified",
            branch_name="bad",
            correctness=False,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=100.0,
            dram_bandwidth_gbps=90.0,
            l2_crossbar_gbps=800.0,
        )
        winner, ranked = self.judge.judge_tournament([c_bad])
        self.assertIsNone(winner)
        self.assertEqual(len(ranked), 1)


class TestRoastEngine(unittest.TestCase):
    """Tests for winner attribution analysis and 3-Tier Roast generation."""

    def test_winner_attribution(self) -> None:
        winner = tournament.CandidateResult(
            candidate_id="winner",
            hypothesis="Vectorized Unpack & Macro Fusion",
            branch_name="winner-b",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=65.0,
            dram_bandwidth_gbps=82.0,
            l2_crossbar_gbps=650.0,
            attributes={"vector_unpacking": True, "macro_fusion": True},
        )
        attrs = tournament.RoastEngine.analyze_winner_attribution(winner, [])
        self.assertTrue(any("Vectorized Unpack" in a for a in attrs))
        self.assertTrue(any("L2 Crossbar Utilization" in a for a in attrs))
        self.assertTrue(any("DRAM Coalescing" in a for a in attrs))
        self.assertTrue(any("Instruction Selection" in a for a in attrs))
        self.assertTrue(any("Kernel Fusion" in a for a in attrs))

    def test_generate_roast_all_tiers(self) -> None:
        winner = tournament.CandidateResult(
            candidate_id="winner",
            hypothesis="Split-K",
            branch_name="winner-b",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=42.0,  # Below 50 t/s -> Dark roast trigger
            dram_bandwidth_gbps=75.0,        # < 85% saturation -> Dark roast trigger
            l2_crossbar_gbps=400.0,
            attributes={
                "comment_ratio": 0.5,           # > 0.4 -> Light roast trigger
                "scaffolding_leftover": True,    # Light roast trigger
                "unaligned_dimensions": True,   # Medium roast trigger
                "vgpr_count": 80,               # > 64 -> Medium roast trigger
            },
        )
        light, med, dark = tournament.RoastEngine.generate_roast(winner)

        # Verify Light Roast
        self.assertTrue(any("Excessive verbose code narration" in item.observation for item in light))
        self.assertTrue(any("Debug printfs or scratch timing harnesses" in item.observation for item in light))

        # Verify Medium Roast
        self.assertTrue(any("perfect multiples of wave size 32" in item.observation for item in med))
        self.assertTrue(any("High register pressure" in item.observation for item in med))

        # Verify Dark Roast
        self.assertTrue(any("Physical DRAM bandwidth" in item.observation for item in dark))
        self.assertTrue(any("Decode throughput" in item.observation for item in dark))


class TestTournamentIntegrationAndCLI(unittest.TestCase):
    """Tests for run_tournament end-to-end execution, report rendering, and CLI commands."""

    def test_run_tournament_and_render_markdown(self) -> None:
        c1 = tournament.CandidateResult(
            candidate_id="c1",
            hypothesis="Split-K + Wave32",
            branch_name="branch-1",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=55.0,
            dram_bandwidth_gbps=80.0,
            l2_crossbar_gbps=600.0,
            attributes={"vgpr_count": 44, "unaligned_dimensions": False},
        )
        c2 = tournament.CandidateResult(
            candidate_id="c2",
            hypothesis="Naive Loop",
            branch_name="branch-2",
            correctness=True,
            zero_cpu_fallback=True,
            throughput_tokens_per_sec=22.0,
            dram_bandwidth_gbps=40.0,
            l2_crossbar_gbps=150.0,
        )

        report = tournament.run_tournament("lane-test", [c1, c2], baseline_throughput=17.8)
        self.assertEqual(report.winner_id, "c1")
        self.assertTrue(report.is_true_victory)
        self.assertGreater(report.performance_gain_pct, 100.0)

        md = tournament.render_markdown_report(report)
        self.assertIn("# Tournament & 3-Tier Roast Report: lane-test", md)
        self.assertIn("## Winner Declaration & True Victory Audit", md)
        self.assertIn("## Winner Attribution Analysis", md)
        self.assertIn("### 1. Light Roast", md)
        self.assertIn("### 2. Medium Roast", md)
        self.assertIn("### 3. Dark Roast", md)
        self.assertIn("## Contestant Ranking Matrix", md)
        self.assertIn("`c1`", md)
        self.assertIn("`c2`", md)

    def test_run_tournament_no_winner_raises(self) -> None:
        c_bad = tournament.CandidateResult(
            candidate_id="bad",
            hypothesis="Broken",
            branch_name="bad-b",
            correctness=False,
            zero_cpu_fallback=False,
            throughput_tokens_per_sec=0.0,
            dram_bandwidth_gbps=0.0,
            l2_crossbar_gbps=0.0,
        )
        with self.assertRaises(ValueError):
            tournament.run_tournament("lane-fail", [c_bad])

    def test_cli_ingest(self) -> None:
        with patch.object(sys, "argv", ["tournament.py", "ingest", "--root", str(tournament.ROOT)]):
            with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
                ret = tournament.main()
                self.assertEqual(ret, 0)
                out = mock_stdout.getvalue()
                data = json.loads(out)
                self.assertIn("epoch", data)
                self.assertIn("lane", data)
                self.assertIn("briefing", data)
                self.assertIn("hardware_invariants", data["briefing"])

    def test_cli_judge(self) -> None:
        candidates_data = [
            {
                "candidate_id": "agent-1",
                "hypothesis": "Test Hypothesis",
                "branch_name": "b1",
                "correctness": True,
                "zero_cpu_fallback": True,
                "throughput_tokens_per_sec": 60.0,
                "dram_bandwidth_gbps": 82.0,
                "l2_crossbar_gbps": 650.0,
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "candidates.json"
            json_file.write_text(json.dumps(candidates_data), encoding="utf-8")
            md_file = Path(tmpdir) / "report.md"

            cli_args = [
                "tournament.py", "judge",
                "--lane", "lane-cli-test",
                "--candidates-json", str(json_file),
                "--output-markdown", str(md_file),
                "--baseline", "17.8"
            ]
            with patch.object(sys, "argv", cli_args):
                ret = tournament.main()
                self.assertEqual(ret, 0)
                self.assertTrue(md_file.exists())
                content = md_file.read_text(encoding="utf-8")
                self.assertIn("# Tournament & 3-Tier Roast Report: lane-cli-test", content)


if __name__ == "__main__":
    unittest.main()

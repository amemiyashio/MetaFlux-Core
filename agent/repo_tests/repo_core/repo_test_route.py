"""Route scopes and layer coverage must survive independent trace replay."""
import unittest

from agent.repo_engine.repo_route import REPO_ROUTE_PROJECTIONS, repo_summarize_route


def _trace(m):
    lines = []
    for projection in ("attn_q", "attn_v", "attn_k", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        fields = f"w4=1 m={m} n=128 k=256 weight=blk.1.{projection}.weight"
        lines.extend(["MF_ROUTE_TARGET " + fields, "MF_ROUTE_DISPATCH " + fields])
    return "\n".join(lines) + "\n"


def _quality():
    names = [f"blk.0.{p}.weight" for p in sorted(REPO_ROUTE_PROJECTIONS)] + ["output.weight"]
    return _trace(128) + "\n".join("MF_ROUTE_RETAINED weight=" + n for n in names) + "\n"


class RepoRouteTests(unittest.TestCase):
    def test_quality_and_generation_stage_counts_have_separate_scopes(self):
        result = repo_summarize_route([_quality()], [_trace(40) + _trace(1)], model_layers=2, require_named=True)
        self.assertEqual(result["repo_target_ops"], 21)
        self.assertEqual(result["repo_quality"]["repo_prefill_dispatches"], 7)
        self.assertEqual(result["repo_inference"]["repo_prefill_dispatches"], 7)
        self.assertEqual(result["repo_inference"]["repo_decode_dispatches"], 7)
        self.assertEqual(result["repo_inference"]["repo_target_ops"], 14)
        self.assertTrue(result["repo_layer_coverage"]["repo_verified"])
        self.assertEqual(result["repo_quality"]["repo_cpu_retained_ops"], 8)

    def test_unnamed_historical_trace_does_not_prove_layers(self):
        log = "MF_ROUTE_DISPATCH w4=1 m=128 n=128 k=256\n"
        result = repo_summarize_route([log], [log])
        self.assertFalse(result["repo_layer_coverage"]["repo_verified"])
        self.assertEqual(result["repo_inference"]["repo_phase_basis"], "unverified-batch-shape")
        with self.assertRaisesRegex(ValueError, "weight identity"):
            repo_summarize_route([log], [log], model_layers=2, require_named=True)

    def test_prefill_tail_ffn_single_row_keeps_its_graph_phase(self):
        def pruned(m):
            return "\n".join(line.replace(f"m={m} ", "m=1 ") if ".ffn_" in line else line
                             for line in _trace(m).splitlines()) + "\n"
        result = repo_summarize_route([_quality()], [pruned(2) + pruned(40) + _trace(1)],
                                      model_layers=2, require_named=True)
        self.assertEqual(result["repo_inference"]["repo_prefill_dispatches"], 14)
        self.assertEqual(result["repo_inference"]["repo_decode_dispatches"], 7)
        self.assertTrue(result["repo_layer_coverage"]["repo_verified"])
        self.assertEqual(result["repo_inference"]["repo_phase_basis"], "single-sequence-query-graph")

    def test_one_graph_cannot_supply_another_graph_missing_projection(self):
        missing_prefill = "\n".join(line for line in _trace(40).splitlines() if "ffn_down" not in line)
        with self.assertRaisesRegex(ValueError, "graph.*layer/projection"):
            repo_summarize_route([_quality()], [missing_prefill + "\n" + _trace(1)],
                                 model_layers=2, require_named=True)

    def test_duplicate_graph_projection_and_cross_graph_dispatch_are_rejected(self):
        extra = "\n".join(line for line in _trace(1).splitlines() if "ffn_down" in line) + "\n"
        bad = _trace(1) + extra
        with self.assertRaisesRegex(ValueError, "duplicate layer/projection"):
            repo_summarize_route([_quality()], [_trace(40) + bad], model_layers=2, require_named=True)
        delayed = next(line for line in _trace(40).splitlines() if line.startswith("MF_ROUTE_DISPATCH") and "ffn_down" in line)
        first = _trace(40).replace(delayed + "\n", "")
        second = _trace(1)
        second = second.replace(second.splitlines()[1] + "\n", second.splitlines()[1] + "\n" + delayed + "\n")
        with self.assertRaisesRegex(ValueError, "graph target and dispatch identities differ"):
            repo_summarize_route([_quality()], [first + second], model_layers=2, require_named=True)

    def test_streamed_token_prefix_preserves_complete_route_events(self):
        inference = _trace(40) + _trace(1)
        prefixed = "\n".join("token" + line for line in inference.splitlines())
        expected = repo_summarize_route([_quality()], [inference], model_layers=2, require_named=True)
        self.assertEqual(repo_summarize_route([_quality()], [prefixed], model_layers=2, require_named=True), expected)

    def test_missing_wrong_or_duplicate_dispatch_identity_is_rejected(self):
        good = _trace(1)
        for bad in (good.replace("MF_ROUTE_DISPATCH", "lost", 1),
                    good.replace("weight=blk.1.attn_k.weight", "weight=blk.2.attn_k.weight", 1),
                    good + good.splitlines()[1] + "\n"):
            with self.subTest(bad=bad[:80]), self.assertRaisesRegex(ValueError, "identities differ"):
                repo_summarize_route([_quality()], [bad], model_layers=2, require_named=True)

    def test_one_process_cannot_supply_another_process_missing_dispatch(self):
        fields = "w4=1 m=1 n=128 k=256 weight=blk.1.attn_q.weight\n"
        with self.assertRaisesRegex(ValueError, "identities differ"):
            repo_summarize_route([_quality()], ["MF_ROUTE_TARGET " + fields, "MF_ROUTE_DISPATCH " + fields],
                                 model_layers=2, require_named=True)

    def test_missing_layer_projection_model_or_cpu_retention_is_rejected(self):
        reduced = "\n".join(line for line in _trace(1).splitlines() if "ffn_down" not in line)
        for quality, inference, layers, reason in (
            (_quality(), [_trace(40) + reduced], 2, "layer/projection"),
            (_quality(), [_trace(40) + _trace(1)], 3, "layer/projection"),
            (_quality(), [_trace(40) + _trace(1)], None, "model layer"),
            (_quality().replace("MF_ROUTE_RETAINED weight=output.weight", "omitted"), [_trace(40) + _trace(1)], 2, "CPU retention"),
            (_quality(), [_trace(40) + _trace(1), "no route events"], 2, "layer/projection"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                repo_summarize_route([quality], inference, model_layers=layers, require_named=True)

    def test_malformed_or_wrong_arithmetic_and_fallback_fail(self):
        for bad in (_trace(1).replace("w4=1", "w4=0"), _trace(1).replace("n=128", "n=0"),
                    _trace(1).replace("m=1", "m=bad"), _trace(1) + "matmul not claimed\n"):
            with self.subTest(bad=bad[:80]), self.assertRaises(ValueError):
                repo_summarize_route([_quality()], [bad], model_layers=2, require_named=True)


if __name__ == "__main__":
    unittest.main()

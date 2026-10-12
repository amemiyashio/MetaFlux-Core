"""Route scopes and layer coverage must survive independent trace replay."""
import unittest

from agent.repo_engine.repo_route import REPO_ROUTE_PROJECTIONS, repo_summarize_route


def _trace(m):
    lines = []
    for projection in sorted(REPO_ROUTE_PROJECTIONS):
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
        with self.assertRaisesRegex(ValueError, "weight identity"):
            repo_summarize_route([log], [log], model_layers=2, require_named=True)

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

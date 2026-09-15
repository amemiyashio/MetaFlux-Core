#!/usr/bin/env python3
"""Self-tests for the stock-PyTorch CUDA CPU frontier gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


RUNNER = Path(__file__).with_name("run_pytorch_cuda_cpu_frontier.py")
SPEC = importlib.util.spec_from_file_location("pytorch_cuda_cpu_frontier", RUNNER)
assert SPEC is not None and SPEC.loader is not None
frontier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frontier)

EXPECTED_COMPILED_SUBSET = [
    "add-i32",
    "sub-i32",
    "mul-i32",
    "add-f32",
    "sub-f32",
    "mul-f32",
    "div-f32",
    "neg-i32",
    "fill-i32",
    "scalar-add-i32",
    "scalar-mul-i32",
    "alpha-add-i32",
    "abs-i32",
    "abs-f32",
    "sqrt-f32",
    "eq-i32",
    "gt-i32",
    "lt-f32",
    "sum-i32",
    "sum-i64",
    "sum-f32",
    "mean-f32",
    "max-i32",
    "min-i32",
    "cast-i32-f32",
    "strided-contiguous-copy-u32",
    "concat-u32",
    "relu-f32",
    "clamp-min-nonzero-f32",
    "clamp-min-negative-f32",
    "matmul-f32",
    "matmul-rect-f32",
    "linear-no-bias-f32",
    "addmm-f32",
    "linear-bias-f32",
    "softmax-f32",
    "softmax-f32-nonlast",
    "sigmoid-f32",
    "arange-i64",
    "arange-start-i64",
    "arange-step-i64",
    "arange-negstep-i64",
    "arange-large-start-i64",
    "arange-large-negative-start-i64",
    "arange-large-step-i64",
    "arange-large-negstep-i64",
    "exp-f32",
    "clamp-min-i32",
    "exp-f64",
    "sigmoid-f64",
    "silu-f32",
    "silu-f64",
    "layernorm-f32",
    "layernorm-f64",
    "rmsnorm-f32",
    "rmsnorm-f64",
    "layernorm-f16",
    "layernorm-bf16",
    "rmsnorm-f16",
    "rmsnorm-bf16",
]


class CpuFrontierEvidenceTests(unittest.TestCase):
    def test_executor_evidence_binds_client_request_and_actual_mode(self) -> None:
        entries = [{"id": "exp-f32", "compiled": {},
                    "expected_requests": ["baseline:elementwise-exp-f32:1:2:module-load"]}]
        cases = {"exp-f32": {"application": {"pid": 123}, "provider": {"launches": 1}}}
        trace = (
            "MF_CPU_EXECUTION pid=123 session=2 request=9 module=4 generation=1 "
            "operation=37 executor=cpu-compiled status=complete\n"
        )
        frontier.qualify_executors(trace, entries, cases, "cold-jit")
        self.assertEqual(cases["exp-f32"]["daemon_executions"][0]["request"], "9")
        for broken in (
            "", trace.replace("pid=123", "pid=124"),
            trace.replace("cpu-compiled", "cpu-interpreter"),
            trace.replace("status=complete", "status=failed"),
            trace.replace("operation=37", "operation=0"),
            trace.replace("operation=37", "operation=30"),
            trace.replace("module=4", "module=0"), trace + trace,
        ):
            with self.subTest(trace=broken), self.assertRaisesRegex(RuntimeError, "executor evidence"):
                frontier.qualify_executors(broken, entries, cases, "cold-jit")
        frontier.qualify_executors(
            trace.replace("cpu-compiled", "cpu-interpreter"), entries, cases, "interpreter"
        )

    def test_existing_alpha_trace_resolves_to_protocol_identity(self) -> None:
        entries = [{"id": "alpha-add-i32", "compiled": {},
                    "expected_requests": ["baseline:elementwise-alpha-add-i32:1:2:module-load"]}]
        cases = {"alpha-add-i32": {"application": {"pid": 123}, "provider": {"launches": 1}}}
        trace = (
            "MF_CPU_EXECUTION pid=123 session=2 request=9 module=4 generation=1 "
            "operation=11 executor=cpu-compiled status=complete\n"
        )
        frontier.qualify_executors(trace, entries, cases, "cold-jit")
        with self.assertRaisesRegex(RuntimeError, "executor evidence"):
            frontier.qualify_executors(trace.replace("operation=11", "operation=1"), entries, cases, "cold-jit")

    def test_repository_corpus_matches_pinned_profile(self) -> None:
        corpus = frontier.load_corpus(frontier.CORPUS, frontier.CLIENT_MANIFEST)
        self.assertEqual(len(corpus["cases"]), len(EXPECTED_COMPILED_SUBSET))
        self.assertEqual(len(corpus["gaps"]), 0)
        self.assertEqual(corpus["execution_modes"], list(frontier.EXECUTION_MODES))
        self.assertTrue(corpus["scope"]["library_boundary_closed"])
        self.assertTrue(corpus["scope"]["exit_gate_complete"])
        self.assertEqual(corpus["scope"]["compiled_subset"], EXPECTED_COMPILED_SUBSET)
        self.assertEqual(corpus["cases"][-22]["id"], "arange-i64")
        self.assertEqual(corpus["cases"][-21]["id"], "arange-start-i64")
        self.assertEqual(corpus["cases"][-20]["id"], "arange-step-i64")
        self.assertEqual(corpus["cases"][-19]["id"], "arange-negstep-i64")
        self.assertEqual(corpus["cases"][-18]["id"], "arange-large-start-i64")
        self.assertEqual(corpus["cases"][-17]["id"], "arange-large-negative-start-i64")
        self.assertEqual(corpus["cases"][-16]["id"], "arange-large-step-i64")
        self.assertEqual(corpus["cases"][-15]["id"], "arange-large-negstep-i64")
        self.assertEqual(corpus["cases"][-14]["id"], "exp-f32")
        self.assertEqual(corpus["cases"][-13]["id"], "clamp-min-i32")
        self.assertEqual(corpus["cases"][-12]["id"], "exp-f64")
        self.assertEqual(corpus["cases"][-11]["id"], "sigmoid-f64")
        self.assertEqual(corpus["cases"][-10]["id"], "silu-f32")
        self.assertEqual(corpus["cases"][-9]["id"], "silu-f64")
        self.assertEqual(corpus["cases"][-8]["id"], "layernorm-f32")
        self.assertEqual(corpus["cases"][-7]["id"], "layernorm-f64")
        self.assertEqual(corpus["cases"][-6]["id"], "rmsnorm-f32")
        self.assertEqual(corpus["cases"][-5]["id"], "rmsnorm-f64")
        self.assertEqual(corpus["cases"][-4]["id"], "layernorm-f16")
        self.assertEqual(corpus["cases"][-3]["id"], "layernorm-bf16")
        self.assertEqual(corpus["cases"][-2]["id"], "rmsnorm-f16")
        self.assertEqual(corpus["cases"][-1]["id"], "rmsnorm-bf16")
        self.assertEqual(corpus["cases"][-24]["id"], "softmax-f32-nonlast")
        self.assertEqual(corpus["cases"][-25]["id"], "softmax-f32")
        self.assertEqual(corpus["cases"][-26]["id"], "linear-bias-f32")
        self.assertEqual(
            corpus["cases"][-26]["expected_library_calls"], ["lt-matmul-bias-f32"]
        )
        self.assertEqual(corpus["cases"][-27]["id"], "addmm-f32")
        self.assertEqual(corpus["cases"][-27]["expected_library_calls"], ["sgemm-f32"])
        self.assertEqual(corpus["cases"][-28]["id"], "linear-no-bias-f32")
        self.assertEqual(corpus["cases"][-29]["id"], "matmul-rect-f32")
        self.assertEqual(corpus["cases"][-30]["id"], "matmul-f32")
        self.assertEqual(
            corpus["cases"][-30]["aot_miss_error"],
            "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling `cublasSgemm( handle, opa, opb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc)`",
        )
        self.assertEqual(
            frontier.compiled_ptx(
                next(entry for entry in corpus["cases"] if entry["id"] == "matmul-f32")
            ),
            frontier.ROOT
            / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/matmul-f32.ptx",
        )
        self.assertEqual(
            frontier.compiled_ptx(
                next(entry for entry in corpus["cases"] if entry["id"] == "matmul-rect-f32")
            ),
            frontier.ROOT
            / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/matmul-rect-f32.ptx",
        )
        self.assertEqual(
            frontier.compiled_ptx(
                next(entry for entry in corpus["cases"] if entry["id"] == "linear-no-bias-f32")
            ),
            frontier.ROOT
            / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/linear-f32.ptx",
        )
        self.assertEqual(
            frontier.compiled_ptx(
                next(entry for entry in corpus["cases"] if entry["id"] == "addmm-f32")
            ),
            frontier.ROOT
            / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/addmm-f32.ptx",
        )
        self.assertEqual(
            frontier.compiled_ptx(
                next(entry for entry in corpus["cases"] if entry["id"] == "linear-bias-f32")
            ),
            frontier.ROOT
            / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/linear-bias-f32.ptx",
        )
        self.assertEqual(corpus["cases"][-31]["id"], "clamp-min-negative-f32")
        self.assertEqual(len(corpus["gaps"]), 0)
        compiled_entries = [entry for entry in corpus["cases"] if "compiled" in entry]
        compiled_sources = [
            source
            for entry in compiled_entries
            for source in frontier.compiled_ptx_sources(entry)
        ]
        self.assertEqual(len(compiled_entries), 60)
        self.assertEqual(len(set(compiled_sources)), 53)
        sqrt = next(entry for entry in compiled_entries if entry["id"] == "sqrt-f32")
        self.assertEqual(
            frontier.compiled_ptx(sqrt),
            frontier.ROOT
            / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/sqrt-f32.ptx",
        )

    def test_arange_boundary_oracles_cover_signed_word_carry(self) -> None:
        corpus = frontier.load_corpus(frontier.CORPUS, frontier.CLIENT_MANIFEST)
        entries = {entry["id"]: entry for entry in corpus["cases"]}
        parameters = {
            "arange-large-start-i64": (9223372036854775804, 1),
            "arange-large-negative-start-i64": (-9223372036854775807, 1),
            "arange-large-step-i64": (4294967295, 4294967297),
            "arange-large-negstep-i64": (-1, -4294967297),
        }
        for case_id, (start, step) in parameters.items():
            expected = entries[case_id]["oracle"]["expected"]
            self.assertEqual(expected, [start + index * step for index in range(len(expected))])
            self.assertTrue(all(-(1 << 63) <= value < (1 << 63) for value in expected))
        self.assertEqual(entries["arange-large-step-i64"]["oracle"]["expected"][1] & 0xFFFFFFFF, 0)
        self.assertEqual(entries["arange-large-negstep-i64"]["oracle"]["expected"][1] & 0xFFFFFFFF, 0xFFFFFFFE)

    def test_provider_evidence_preserves_request_order(self) -> None:
        evidence = frontier.parse_provider_evidence(
            "MF_LAUNCH f=0x1 grid=1x128\n"
            "MF_PYTORCH_BASELINE_MODULE artifact=0x1\n"
            "MF_PYTORCH_BASELINE_WARM_HIT operation=cast-copy-i64 variant=0\n"
            "MF_PYTORCH_BASELINE_REQUEST profile=baseline operation=cast-copy-i64 "
            "version=1 kernel-ir=2 lifetime=module-load\n"
            "MF_PYTORCH_BASELINE_MODULE artifact=0x2\n"
            "MF_PYTORCH_BASELINE_REQUEST profile=baseline operation=reduce-sum-i64 "
            "version=1 kernel-ir=2 lifetime=module-load\n"
            "MF_CUBLAS_REQUEST operation=sgemm-f32 rows=2 columns=2 inner=2\n"
            "MF_CUBLAS_REQUEST operation=lt-matmul-bias-f32 rows=2 columns=2 inner=2\n"
        )
        self.assertEqual(
            evidence["requests"],
            [
                "baseline:cast-copy-i64:1:2:module-load",
                "baseline:reduce-sum-i64:1:2:module-load",
            ],
        )
        self.assertEqual(evidence["module_loads"], 2)
        self.assertEqual(evidence["warm_cache_hits"], 1)
        self.assertEqual(
            evidence["library_calls"], ["sgemm-f32", "lt-matmul-bias-f32"]
        )
        self.assertEqual(evidence["local_execution"], 0)

    def test_provider_evidence_exposes_forbidden_local_execution(self) -> None:
        evidence = frontier.parse_provider_evidence("MF_SEMANTIC relu\n")
        self.assertEqual(evidence["local_execution"], 1)

    def test_provider_evidence_counts_only_explicit_warm_identity_hits(self) -> None:
        evidence = frontier.parse_provider_evidence(
            "MF_PYTORCH_BASELINE_WARM_HIT operation=elementwise-add-i32 variant=0\n"
            "MF_PYTORCH_BASELINE_MODULE artifact=0x1\n"
        )
        self.assertEqual(evidence["warm_cache_hits"], 1)

    def test_daemon_statistics_require_one_record(self) -> None:
        line = (
            "metafluxd: cpu-execution mode=interpreter compiler-requests=0 cache-hits=0 "
            "cache-misses=0 loaded-modules=2 host-address-space-registrations=1 "
            "direct-host-source-operations=2 direct-host-source-bytes=24 "
            "direct-host-destination-operations=1 direct-host-destination-bytes=8\n"
        )
        statistics = frontier.parse_daemon_statistics(line)
        self.assertEqual(statistics["loaded_modules"], 2)
        self.assertEqual(statistics["compiler_requests"], 0)
        self.assertEqual(statistics["cache_hits"], 0)
        self.assertEqual(statistics["cache_misses"], 0)
        self.assertEqual(statistics["destination_operations"], 1)
        frontier.require_execution_statistics(statistics, "interpreter", 0, 0, 0, 2)
        with self.assertRaisesRegex(RuntimeError, "statistics drifted"):
            frontier.require_execution_statistics(statistics, "cold-jit", 1, 0, 1, 2)
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            frontier.parse_daemon_statistics("")

    def test_compiled_cache_identity_is_exactly_one_versioned_key(self) -> None:
        identity = "mf-cache-v1-" + "a" * 64
        with tempfile.TemporaryDirectory() as temporary:
            metadata = Path(temporary) / "epoch-1" / "metadata.v1"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(f"cache_key={identity}\n", encoding="utf-8")
            self.assertEqual(frontier.cache_identity(Path(temporary)), identity)
            second = Path(temporary) / "other" / "metadata.v1"
            second.parent.mkdir(parents=True)
            second.write_text(f"cache_key={'mf-cache-v1-' + 'b' * 64}\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                frontier.cache_identity(Path(temporary))

    def test_compiled_cache_identities_accept_expected_many_kernel_set(self) -> None:
        first_identity = "mf-cache-v1-" + "a" * 64
        second_identity = "mf-cache-v1-" + "b" * 64
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory, identity in (("first", first_identity), ("second", second_identity)):
                metadata = root / directory / "metadata.v1"
                metadata.parent.mkdir(parents=True)
                metadata.write_text(f"cache_key={identity}\n", encoding="utf-8")
            self.assertEqual(
                frontier.cache_identities(root, 2), [first_identity, second_identity]
            )
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                frontier.cache_identities(root, 1)

    def test_compiled_ptx_must_be_repository_relative(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid compiled PTX path"):
            frontier.compiled_ptx({"id": "bad", "compiled": {"ptx": "/tmp/bad.ptx"}})
        with self.assertRaisesRegex(ValueError, "escapes the repository"):
            frontier.compiled_ptx({"id": "bad", "compiled": {"ptx": "../bad.ptx"}})

    def test_stable_aot_gap_requires_exact_first_line(self) -> None:
        frontier.require_stable_gap(
            {"result": "gap", "error": frontier.STABLE_AOT_MISS + "\ndetail"},
            frontier.STABLE_AOT_MISS,
        )
        with self.assertRaisesRegex(RuntimeError, "gap drifted"):
            frontier.require_stable_gap(
                {"result": "gap", "error": "different"}, frontier.STABLE_AOT_MISS
            )

    def test_client_cpu_pin_selects_lowest_effective_cpu(self) -> None:
        with (
            mock.patch.object(frontier.os, "sched_getaffinity", return_value={11, 3, 7}),
            mock.patch.object(frontier.os, "sched_setaffinity") as set_affinity,
        ):
            original, evidence = frontier.pin_client_cpu()
        self.assertEqual(original, {11, 3, 7})
        self.assertEqual(evidence, {"original_cpu_count": 3, "selected_cpu": 3})
        set_affinity.assert_called_once_with(0, {3})

    def test_corpus_rejects_duplicate_case_identifier(self) -> None:
        client = {"python": {"version": "3.13.15"}, "profiles": {"baseline": {
            "torch_version": "2.11.0+cu126", "cuda_version": "12.6"
        }}}
        corpus = {
            "schema_version": 1,
            "status": "frontier-not-frozen",
            "execution_modes": list(frontier.EXECUTION_MODES),
            "client": {"python": "3.13.15", "torch": "2.11.0+cu126", "cuda": "12.6"},
            "cases": [
                {"id": "same", "oracle": {}, "expected_requests": ["request"]},
                {"id": "same", "oracle": {}, "expected_requests": ["request"]},
            ],
            "gaps": [{"id": "gap", "status": "frontier-gap", "expected_error": "error"}],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            client_path = root / "client.json"
            corpus_path = root / "corpus.json"
            client_path.write_text(json.dumps(client), encoding="utf-8")
            corpus_path.write_text(json.dumps(corpus), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                frontier.load_corpus(corpus_path, client_path)

    def test_corpus_rejects_compiled_subset_drift(self) -> None:
        corpus = json.loads(frontier.CORPUS.read_text(encoding="utf-8"))
        corpus["scope"]["compiled_subset"] = []
        with tempfile.TemporaryDirectory() as temporary:
            corpus_path = Path(temporary) / "corpus.json"
            corpus_path.write_text(json.dumps(corpus), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "compiled-subset"):
                frontier.load_corpus(corpus_path, frontier.CLIENT_MANIFEST)

    def test_source_provenance_binds_revision_and_tree_state(self) -> None:
        revision = "f92304e55d9849de5c3694a4755dbcf22418b3e5"
        with mock.patch.object(
            frontier.subprocess,
            "run",
            side_effect=(
                subprocess.CompletedProcess(["git"], 0, stdout=f"{revision}\n", stderr=""),
                subprocess.CompletedProcess(["git"], 0, stdout=" M provider.c\n", stderr=""),
            ),
        ):
            self.assertEqual(
                frontier.source_provenance(), {"revision": revision, "tree_state": "dirty"}
            )

    def test_partition_waves_groups_shared_ptx_sources(self) -> None:
        entries = [
            {"id": "a", "compiled": {"ptx": "kernel1.ptx"}},
            {"id": "b", "compiled": {"ptx": "kernel2.ptx"}},
            {"id": "c", "compiled": {"ptx": "kernel1.ptx"}},
            {"id": "d", "compiled": {"ptx": ["kernel3.ptx", "kernel4.ptx"]}},
            {"id": "e", "compiled": {"ptx": "kernel2.ptx"}},
            {"id": "gap", "status": "frontier-gap"},
        ]
        with mock.patch.object(frontier.Path, "is_file", return_value=True):
            waves = frontier.partition_waves(entries)
        self.assertEqual(len(waves), 2)
        self.assertEqual([entry["id"] for entry in waves[0]], ["a", "b", "d", "gap"])
        self.assertEqual([entry["id"] for entry in waves[1]], ["c", "e"])


if __name__ == "__main__":
    unittest.main()

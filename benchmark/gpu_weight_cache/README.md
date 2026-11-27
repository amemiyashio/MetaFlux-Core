# GPU weight-cache placement experiment

This probe compares fine-grained and coarse-grained HSA weight allocations using
an **unchanged, explicitly supplied MetaFlux ggml module**. Both modes execute
the module's production W4 cast/GEMV/WMMA/reduction path. A separate fixed-prompt
model A/B applies the same placement with a benchmark-only interposer.

The probe packs identical signed, exactly representable inputs, verifies every
packed nibble and scale, checks 66 independent double-precision dot products per
weight allocation with the existing energy-probe normalized tolerance of 1e-4,
and compares all coarse outputs bit-for-bit with their fine-placement controls.
Output poisoning and post-timing checks reject stale results. M=1, 16 and 512
exercise scalar GEMV, four-row reuse, and WMMA respectively. Timed calls include
the existing cast, synchronization and multirow CPU output copy. CPU input
preparation, initial HSA copy, references and output verification occur outside
the timed interval. HSA chooses the initial copy mechanism; the probe makes no
claim that this setup transfer is a GPU compute kernel.

Cases use 288 KiB packed weights, 16 rotating 288 KiB allocations (4.5 MiB),
and a 3584×18944 matrix (36.421875 MiB packed weights and scales). Repeated
addresses test residency; rotating addresses test a larger working set without
changing the kernel. All original fine allocations stay alive for parity checks,
so this experiment does not measure minimum application memory usage.

## Running

From the repository root, compile inside the pinned ROCm environment:

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop .#rocm --ignore-environment --keep HOME --keep USER \
  --keep TMPDIR --keep TMP --keep TEMP --keep XDG_CACHE_HOME --command \
  clang -O3 -std=c17 -I contracts/operator/v1/include \
  -I contracts/plugin/backend/v1/include -I platform/gpu/amd-kfd/core/include \
  benchmark/gpu_weight_cache/probe.c -lm -ldl -o .agent/agent_tmp/gpu-cache-probe
```

Use the same hook and Nix prefix to invoke `python3 -B
benchmark/gpu_weight_cache/run.py --root ABS_REPOSITORY --output NEW_OUTPUT_DIR
--probe ABS_PROBE --module ABS_MODULE`. Read-only /sys and /proc grants are
required by the repository's existing telemetry policy; declare those paths on
the hook. The fixed client dependency is
`tmp/bench/20261109-system-baseline/inputs/client/libggml-base.so`.
`--smoke` runs a short correctness pair; `--case M N K WEIGHTS` narrows the
cases. Existing output directories are rejected. Full runs use three repetitions
and alternate placement order, with a 5-second window per case.

`analyze.py` recomputes the checked 2026-11-10 matrix and hashes from retained
evidence; `--verify` compares the recomputation with `results.json` and requires
the report. Formal acceptance runs through the repository Harness.

Power is the reported amdgpu PPT **SoC** estimate, including CPU, integrated over
the same monotonic timing interval. Both raw power channels are retained;
`power1_input` is diagnostic because prior load measurements exposed zero and
near-zero discontinuities. There is no idle subtraction or wall-power claim.
No performance counters establish L2 hit rates. Coarse allocation, hot addresses,
and higher throughput alone do not establish a cache-specific causal speedup.

## Fixed-model A/B

`weight_shim.c` interposes only packing and release of immutable W4 weights.
It retains original allocations for ownership, copies weights and scales into
coarse HSA memory, verifies every staged byte through an HSA copy back to fine
memory, and changes only the device addresses in the weight record. Allocation
or transfer failure aborts the experiment. It logs every migrated weight; the
runner rejects a candidate that did not actually migrate the model's weights.
The extra fine copy makes this unsuitable as a production memory policy.

Compile with the same hook/Nix prefix:
`clang -O3 -std=c17 -shared -fPIC -I contracts/operator/v1/include
-I platform/gpu/amd-kfd/core/include benchmark/gpu_weight_cache/weight_shim.c
-ldl -lpthread -o .agent/agent_tmp/weight-shim.so`.
Then run `run_model.py --root ABS_REPOSITORY --output NEW_OUTPUT_DIR
--shim ABS_SHIM` with read-only telemetry path declarations. It freezes the
existing module, shim, runner and client/model hashes and runs fine/c1,
coarse/c1, coarse/c16, fine/c16, three measured request groups each.

The delivered Qwen2.5-7B Q4_K_M fixture, 128 generated tokens, seed 42,
temperature 0, disabled prompt reuse, one CPU thread, zero polling, GPU compute,
and synchronous submission match the earlier energy qualification. All 102
measured outputs must match the established text hash. This is one fresh server
process per mode/concurrency, not a broad prompt, logit, or perplexity campaign.
The experiment is not promoted into the production runtime.

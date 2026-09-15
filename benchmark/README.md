# MetaFlux Performance Benchmarks

This directory contains standalone micro-benchmarks measuring latency, throughput,
and dispatch overhead across MetaFlux boundary layers.

## Boundaries and Ownership

- `tests/` owns correctness qualification and pass/fail assertions.
- `tests/performance/` owns milestone-specific integration evidence harnesses.
- `benchmark/` owns reproducible performance micro-benchmarks. Benchmarks assert
  functional correctness for verification, but make **no timing-threshold assertions**
  that could cause false test failures on varying host hardware.

Outputs are written exclusively under `tmp/bench/` (gitignored).

## Directory Structure

- `common/`: `bench.h` measurement header (extending `tests/performance/benchmark_common.h`),
  `bench_runner.py` result aggregator.
- `fastpath/`: Client ring submit latency and argument block encode throughput.
- `compiler/`: PTX parser throughput, Kernel IR emission latency, JIT compilation latency.
- `cpu_backend/`: Elementwise kernel throughput, LayerNorm/RMSNorm throughput, and executor
  dispatch latency across all four execution modes (interpreter, cold-jit, warm-jit, aot).

End-to-end Python-based compatibility layer benchmarks are planned as follow-up work.

## Running Benchmarks

Configure and build using the dedicated `bench` preset:

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command cmake --preset bench
nix develop . --ignore-environment --keep HOME --keep USER --command cmake --build --preset bench
nix develop . --ignore-environment --keep HOME --keep USER --command ctest --test-dir tmp/build/bench -L benchmark --output-on-failure
```

CTest labels:
- `benchmark`: All benchmark executables.
- `benchmark-fast`: Benchmarks completing in under 30 seconds.
- `benchmark-slow`: Larger matrix or high-iteration benchmarks.

# Live End-to-End KV-on-NVMe Serving Benchmark (`metaflux-kvd --serve` + `llama-server` Vulkan-Uni)

- **Date**: 2026-12-10
- **Host**: AMD Ryzen 7 H 255 / Radeon 780M UMA (`32 GiB` DDR5), Linux `7.3.0-5-cachyos`, `WD_BLACK SN7100 1TB` (XFS root `/`)
- **Model**: `Qwen2.5-7B-Instruct-Q4_K_M` (`f16` KV cache, `-fa on`, `-ngl 99`, `--device MetaFlux0`, `libggml-metaflux-vulkan.so`)
- **Sidecar Proxy**: `metaflux-kvd --serve` (`-O3`, auto NVMe self-check + fingerprinted profile cache + slicing-by-8 CRC32 + `io_uring` `O_DIRECT` `kvstore`)

## Test Protocol (True Full-Process Cold Restart)

1. Start fresh `llama-server` + `metaflux-kvd --serve` (`METAFLUX_NVME_AUTO=1`).
2. Issue `POST /completion` with `kv_prefix_key` for `4,096` and `8,192` tokens (`n_predict=8, temperature=0, seed=42`). On cache miss, `metaflux-kvd` forwards to `llama-server` and automatically persists the warmed KV slot to NVMe `kvstore` (`live_bytes = 705,650,688 B` ≈ `673 MiB` across both slots) with atomic `fsync` + `rename` index commit.
3. **Terminate both `llama-server` and `metaflux-kvd` completely** (zero RAM/GPU KV state remains).
4. Start fresh `llama-server` + fresh `metaflux-kvd --serve`. `metaflux-kvd` starts with **`from_cache: 1` (`cache-hit`)** and reloads the persisted NVMe index immediately.
5. Re-issue `POST /completion` with the same `kv_prefix_key` + 1 new continuation token. `metaflux-kvd` transparently restores the bit-exact slot from NVMe `kvstore` into `llama-server` before forwarding `/completion`.

## Measured Live Results

| Context | Phase | GPU `prompt_n` | GPU `prompt_ms` (TTFT) | End-to-End Wall (incl. 8 decode + NVMe I/O) | TTFT Speedup | E2E Wall Speedup |
|---|---|---:|---:|---:|---:|---:|
| **4,096 tok** (`~224 MiB` KV) | Cold Prefill + Async NVMe Save | `3,968` | `6,220.8 ms` | `6,853.3 ms` | 1.0x | 1.0x |
| **4,096 tok** (+1 tok) | **Warm Full-Restart (NVMe Restore)** | **`1`** | **`99.0 ms`** | **`1,267.6 ms`** *(best `1,111.6 ms`)* | **62.8x** | **5.4x–6.6x** |
| **8,192 tok** (`~448 MiB` KV) | Cold Delta Prefill + Async NVMe Save | `4,095` | `8,738.2 ms` *(~15.0s full 8K)* | `9,982.7 ms` | 1.0x | 1.0x |
| **8,192 tok** (+1 tok) | **Warm Full-Restart (NVMe Restore)** | **`1`** | **`126.2 ms`** | **`1,666.7 ms`** | **69.3x** *(~119x full 8K)* | **6.0x** *(~9.6x full 8K)* |

### Startup Auto-Config Diagnostic (Phase 2 Warm Restart)

```text
metaflux-kvd: NVMe[WD_BLACK SN7100 1TB | 0000:02:00.0 | HEALTHY | cache-hit]:
  mode=FULL_TIERED engine=io_uring dma=IMPORTED_HOST chunk=64KiB rQD=32 wQD=4
  fixed=2048KiB sqpoll=0 hot_pool=6.4GiB quota=77.2GiB
  (seqR=4501MB/s chunkBW=5216MB/s p50=362us)
```

### Optimization Progression (8K Full-Restart E2E Wall & Cold Overhead)

| Revision | 4K Cold Wall | 8K Cold Wall | 8K Warm-Restart Wall | Key Change |
|---|---:|---:|---:|---|
| v1 (bit-by-bit CRC32, QD=1, sync save) | `8,796.7 ms` | `13,037.3 ms` | `3,292.9 ms` | Initial baseline |
| v2 (Slicing-by-8 CRC32 + `-O3` bulk read) | `7,289.9 ms` | `10,387.9 ms` | `2,237.6 ms` | Eliminated software CRC32 bottleneck |
| **v3 (1 MiB × QD=16 parallel `io_uring` + single-copy fd I/O + async background persist)** | **`6,853.3 ms`** | **`9,982.7 ms`** | **`1,666.7 ms`** | **2.0x faster 8K warm restore; zero cold NVMe write blocking; 50% lower peak RAM** |

- Also supports automatic `/v1/chat/completions` system-message prefix hashing (zero client changes for OpenAI SDKs) and transparent `stream: true` SSE pass-through.

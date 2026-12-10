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
| **4,096 tok** (`~224 MiB` KV) | Cold Prefill + Auto-Save | `3,968` | `6,352.4 ms` | `7,289.9 ms` | 1.0x | 1.0x |
| **4,096 tok** (+1 tok) | **Warm Full-Restart (NVMe Restore)** | **`1`** | **`101.6 ms`** | **`1,111.6 ms`** | **62.5x** | **6.6x** |
| **8,192 tok** (`~448 MiB` KV) | Cold Delta Prefill + Auto-Save | `4,095` | `8,891.0 ms` *(~15.2s full 8K)* | `10,387.9 ms` | 1.0x | 1.0x |
| **8,192 tok** (+1 tok) | **Warm Full-Restart (NVMe Restore)** | **`1`** | **`128.6 ms`** | **`2,237.6 ms`** | **69.2x** *(~118x full 8K)* | **4.6x** *(~7.2x full 8K)* |

### Startup Auto-Config Diagnostic (Phase 2 Warm Restart)

```text
metaflux-kvd: NVMe[WD_BLACK SN7100 1TB | 0000:02:00.0 | HEALTHY | cache-hit]:
  mode=FULL_TIERED engine=io_uring dma=IMPORTED_HOST chunk=64KiB rQD=32 wQD=8
  fixed=2048KiB sqpoll=0 hot_pool=6.1GiB quota=77.2GiB
  (seqR=4134MB/s chunkBW=5059MB/s p50=366us)
```

### Bottleneck Diagnosis & Optimization Impact

- Upgrading `kvstore` / `moe_tier` from bit-by-bit software CRC32 + `std::istreambuf_iterator` to **pure-C17 Slicing-by-8 LUT CRC32** + bulk `ifstream::read()` cut 4K warm-restart end-to-end latency from `2,395.7 ms` down to **`1,111.6 ms`** (**2.15x faster**), and 8K warm-restart from `3,292.9 ms` down to **`2,237.6 ms`**.
- Remaining warm-restart wall time (~`1.0s` for 4K / `2.1s` for 8K) is dominated by `llama-server`'s temp-file slot import copy + 8-token decode (~`400 ms`); direct in-process `mf_kv_pager_t` (`ImportedHost` zero-copy BDA) eliminates the temp-file copy completely in P2–P3 native paging paths.

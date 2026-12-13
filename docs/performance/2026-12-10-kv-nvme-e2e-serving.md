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

## v4 Integrated `metafluxd` + Zero-Disk `memfd` IPC + 16K / 4-Tenant Live E2E (2026-12-10)

All optimizations below run directly inside `services/metafluxd` (`--nvme-auto`, `-O3`) paired with stock `llama-server` loading `libggml-metaflux-vulkan.so` (`METAFLUX_NVME_AUTO=1`, `METAFLUX_NVME_MOE_TIER=1`) and zero-modification OpenAI `/v1/chat/completions` (`stream: true` SSE):

- **Zero-disk `memfd` IPC**: `O_DIRECT io_uring` (`2 MiB × QD=16`) reads/writes directly into/from a 4-bucket persistent-mapped `memfd` pool (`MAP_SHARED`, pre-warmed on daemon restart) exposed to `llama-server` via cached `/proc/<pid>/fd/<mfd>` symlinks inside `--slot-save-path`.
- **3-way ILP Hardware SSE4.2 CRC32C**: v2 4 KiB-aligned records (`kvstore.c`) verify integrity via runtime-dispatched 3-lane `crc32q` + GF(2) shift-matrix combine (pure C17 Slicing-by-8 fallback on non-SSE4.2 CPUs).
- **HTTP/1.1 Keep-Alive + `TCP_NODELAY` + Slot Residency Fast Path**: persistent upstream socket reuse and `0 ms` skip when the same `(model, prefix_key)` is already resident in `slot_id`.

### 1. Pure IPC Latency Breakdown (`8,053` tokens = `440.5 MiB` `f16` KV Slot)

| Operation | Disk Bounce + SW CRC32 (v3) | `memfd` Pool + 3-Way HW CRC32C (v4) | Speedup |
|---|---:|---:|---:|
| `/v1/kv/restore` NVMe read + CRC (`nvme_read_ms`) | `1,016.4 ms` / `774.3 ms` | **`122.3 ms`** (warm mapped) | **`6.3x – 8.3x`** |
| `/v1/kv/restore` Total NVMe → GPU (`total_ms`) | `1,071.2 ms` / `859.9 ms` | **`206.9 ms`** (`2.13 GB/s` E2E) | **`4.2x – 5.2x`** |
| `/v1/kv/save` Upstream export (`upstream_save_ms`) | `1,661.2 ms` | **`173.8 ms`** | **`9.6x`** |
| `/v1/kv/save` Total (`total_ms`) | `2,201.0 ms` | **`342.8 ms`** (`168.9 ms` NVMe write) | **`6.4x`** |

### 2. 16K + 4-Tenant Multi-Context Switching on 1 GPU Slot (`Qwen2.5-7B-Instruct-Q4_K_M`, `-c 18432`, `-np 1`)

Four isolated tenants (`7,594 + 9,033 + 8,066 + 16,234 = 40,927` tokens = **`2,240.7 MiB` (`2.19 GiB`) live `f16` KV cache on NVMe**) persisted asynchronously in Phase 1, followed by **full `SIGTERM` kill & cold restart of both `metafluxd` and `llama-server`** (`0 B` RAM/GPU KV left), then live SSE `stream: true` cross-tenant switching:

| Step (Stock OpenAI `/v1/chat/completions`, `stream: true`) | Cold GPU Prefill | Warm SSE First-Token Latency (TTFT) | Speedup vs Cold Prefill | Tenant Secret Verified |
|---|---:|---:|---:|---|
| `#1` Cold-Restart → `T_16K_D` (`16,234` tok, `~900 MiB`, pre-warmed `memfd`) | `39,337.1 ms` | **`891.5 ms`** | **`44.1x`** | `MF-DELTA-16K-NVME` (PASS) |
| `#2` Switch `16K → T_8K_A` (`7,594` tok) | `14,051.0 ms` | **`565.5 ms`** | **`24.8x`** | `MF-ALPHA-780M` (PASS) |
| `#3` Switch `8K_A → T_8K_B` (`9,033` tok) | `17,529.2 ms` | **`553.3 ms`** | **`31.7x`** | `MF-BRAVO-URING` (PASS) |
| `#4` Switch `8K_B → T_8K_C` (`8,066` tok) | `15,222.8 ms` | **`490.7 ms`** | **`31.0x`** | `MF-CHARLIE-MEMFD` (PASS) |
| `#5` Switch `8K_C → T_16K_D` (`16,234` tok) | `39,337.1 ms` | **`845.9 ms`** | **`46.5x`** | `MF-DELTA-16K-NVME` (PASS) |
| `#6` Multi-Turn Resident `T_16K_D` (`0 ms` IPC fast path) | `39,337.1 ms` | **`411.3 ms`** | **`95.6x`** | `MF-DELTA-16K-NVME` (PASS) |

- Live `libggml-metaflux-vulkan.so` telemetry confirmed automatic sparse tier arming at `n_kv=16384 (>= 8192), pager_gpu_va=0xffff800353400000` with `cache-hit` NVMe profile reload.

### 3. In-Process `ggml` DeepSelect Sparse KV Execution A/B (16K Middle-Needle, `Qwen2.5-7B-Instruct-Q4_K_M`)

Exercising the **100% GPU-resident 4-stage DeepSelect pipeline** (`ggml_kv_sparse_score_f16.comp` → `deep_select_topk_f32.comp` → `ggml_flash_attn_gqa128_sparse.comp` → `ggml_flash_attn_gqa128_combine.comp`, `METAFLUX_NVME_SPARSE_EXEC=1`, `METAFLUX_NVME_SPARSE_TOPK=24`, GQA subspace-isolated `128`-dim `f16` GPU landmark cache, zero CPU-GPU flushes, zero CPU gather, full Vulkan UniGraph replay) with a secret passkey (`MF-NEEDLE-DEEPSELECT-16K`) planted in the **middle (~token 8,000)** of a `16,248`-token prompt (outside both sinks and recent window):

| Mode | Avg Attended Tokens / Layer | KV Reduction | Middle-Needle Retrieval | 64-tok Decode Speed | Speedup vs Dense |
|---|---:|---:|---|---:|---:|
| CPU-Side DeepSelect Sparse (v4a, 28 flushes + CPU gather) | `2,017` | `8.1x` | `MF-NEEDLE-DEEPSELECT-16K` (PASS) | `8.59 tok/s` (`7,330.3 ms`) | `0.51x` |
| Dense 16K Baseline (`METAFLUX_NVME_SPARSE_EXEC=0`, UniGraph) | `16,384` | `1.0x` | `MF-NEEDLE-DEEPSELECT-16K` (PASS) | `16.88 tok/s` (`3,731.4 ms`) | `1.00x` |
| **GPU-Resident 4-Stage DeepSelect Sparse (v4b, UniGraph)** | **`2,048`** (`1,764` dispatches, `28` layers) | **`8.0x`** | **`MF-NEEDLE-DEEPSELECT-16K` (PASS)** | **`19.39 tok/s` (`3,248.7 ms`)** | **`+14.9%` (`2.26x` vs CPU-Sparse)** |

- **Synthetic 16K CTest (`metaflux.vulkan-uni.ggml-nvme-integrated`)**: `16,384 -> 2,048` tokens (`8.0x`), planted page-100 needle `worst_needle_err = 0.001006` (`PASS`), `59` validated MFSPV2 SPIR-V kernels.
- **Bandwidth analysis**: On Radeon 780M UMA (`4.4 GiB` Q4_K_M weights ≈ `44 ms/tok` floor), 16K Dense pays `+15.2 ms/tok` for `939 MiB/tok` KV reads; GPU-resident DeepSelect cuts attended KV `8.0x` (`117 MiB/tok`) inside the same replayed UniGraph (`~51.5 ms/tok`, `19.39 tok/s`) with lossless middle-needle recall and near-constant decode speed scaling to 32K–64K.

### 4. Live 28K–32K Scaling Proof & Live `MUL_MAT_ID` MoE NVMe Expert Tiering

#### 28K (`-c 32768`, `-b 1024 -ub 256`, `27,970` tokens = `1,530.4 MiB` single KV slot, middle needle `MF-NEEDLE-DEEPSELECT-32K`)

| Metric | Dense Baseline (`SPARSE_EXEC=0`) | GPU-Resident 4-Stage DeepSelect (`SPARSE_EXEC=1`) | Delta / Speedup |
|---|---:|---:|---:|
| Cold 28K Prefill (`27,970` tok) | `84,484.8 ms` (`84.5 s`) | — (restored from `1.50 GiB` NVMe `memfd` slot) | — |
| Cold-Restart 28K SSE `stream: true` TTFT | `84,484.8 ms` (cold) | **`1,803.0 ms`** (`MF-NEEDLE-DEEPSELECT-32K` ✓) | **`46.9x` TTFT** |
| Attended KV Tokens / Layer | `28,160` | **`2,048`** (`2,128` dispatches, `28` layers) | **`13.8x` KV reduction** |
| 64-tok Decode Speed | `15.11 tok/s` (`4,170.4 ms`) | **`19.33 tok/s` (`3,259.4 ms`)** | **`+27.9%` faster than Dense** |
| 16K → 28K Decode Speed Flatness | `16.88 → 15.11 tok/s` (`-10.5%`) | **`19.39 → 19.33 tok/s` (`-0.3%`, O(1) flat!)** | Middle needle 100% PASS |

#### Live `GGML_OP_MUL_MAT_ID` MoE Expert NVMe Tiering (`METAFLUX_NVME_MOE_EXEC=1`, `metaflux.vulkan-uni.ggml-nvme-integrated`)

- `adapters/ggml/src/ggml_metaflux_kvtier.c` (`metaflux_kvtier_try_moe_mul_mat_id`) streams cold routed experts via `mf_moe_tier_t` (`io_uring` `O_DIRECT` → `ImportedHost` GPU BDA hot slab `va=0xffff800108200000`), remaps `ids` to resident `hot_slot_id`s, and invokes `ggml_mul_mat_id_f16` directly on GPU.
- Verified on live Radeon 780M + WD_BLACK SN7100 (`16` experts across F16 & F32 layers sharing `8` hot slots): `cold_loads=12`, `evictions=4`, `dma_read=786,432 B`, **`worst=1.192e-06` PASS** for both F16 (`b_ne1=1`) and F32 (`b_ne1=2`).

### 5. Live 64K-Context 28-Layer NVMe-Paged Streaming FlashAttention (`metaflux.vulkan-uni.kv-64k-nvme-paged-attn`)

Direct indirect slot-interleaved NVMe-paged FlashAttention (`ggml_flash_attn_gqa128_sparse.comp` `bit6 = IS_NVME_PAGED_SLAB`, exposed via `mf_vk_direct_nvme_paged_flash_attn`) reading directly from `mf_kv_pager_t`'s bounded `ImportedHost` GPU BDA hot slab (`zero CPU gather`, `zero staging copy`), driven by `mf_kv_sparse_pipeline_t` double-buffered `io_uring` `O_DIRECT` layer-overlapped prefetch on live **AMD Radeon 780M + WD_BLACK SN7100 1TB** (`Qwen2.5-7B-Instruct` exact geometry: `28` layers, `28` Q / `4` KV heads, `D=128`, `F16` KV, `64` tok/page = `128 KiB`/page):

| Metric | Live Measured Value |
|---|---|
| Virtual 64K KV Address Space | `65,536` tokens × `28` layers = **`3.50 GiB`** (`28,672` virtual page landmarks indexed) |
| Bounded `ImportedHost` GPU BDA Hot Slab | **`16 MiB`** (`128` hot slots × `128 KiB`) → **`224x` virtual context-to-VRAM expansion** |
| Physical Cold NVMe Store Populated | `1,792` pages = **`224.0 MiB`** (`14.0x` physical overcommit; `100%` cold `resident_pages == 0` before decode) |
| Sparse Attention Selection / Layer | `32` pages/layer (`2` sinks + `24` cold Top-K + `6` recent = `2,048` tok, **`32.0x` KV reduction**) |
| **Steady-State 28-Layer 64K Cold Decode Pass** | **`32.62 ms`** (`1.17 ms/layer`, `112.0 MiB` cold `io_uring` `O_DIRECT` DMA, **`3.35 GB/s`** sustained end-to-end NVMe→GPU→FlashAttention) |
| Pager Efficiency (`896` cold faults / pass) | **`768` clean LRU evictions skipped**, **`0` dirty writebacks** (zero write amplification) |
| Numerical Parity (all `28 × 28 × 128 = 100,352` floats) | **`worst_f64_ref_err = 5.245e-06`** vs float64 CPU FlashAttention reference |
| Planted 64K Needle Recall (tokens `6,400..54,784`) | **`28/28` layers PASS**, **`worst_64k_needle_err = 1.207e-03`** |

### 6. Live Real-Model 16K NVMe-Paged Streaming Inside Stock `llama-server` (`METAFLUX_NVME_PAGED_EXEC=1`, `Qwen2.5-7B-Instruct-Q4_K_M`)

End-to-end live `GGML_OP_FLASH_ATTN_EXT` integration in `adapters/ggml/src/ggml_metaflux_kvtier.c` (`mf_kv_pager_t` + `O(layer_pages)` zero-malloc `mf_kv_sparse_router_t` + deferred-unpin double-buffered `hot_slot_ids` + `mf_vk_direct_nvme_paged_flash_attn_ex` with per-slot exact `f16` mask & `dst_f16_va` fused activation) running stock `llama-server` on **`Qwen2.5-7B-Instruct-Q4_K_M`** (`-c 18432`, `16,248` prompt tokens = `~889 MiB` KV across 28 layers, middle needle `MF-NEEDLE-DEEPSELECT-16K` at ~token 8,000):

| Mode (`METAFLUX_NVME_PAGED_EXEC=1`) | Bounded GPU BDA Hot Slab | Physical NVMe Overcommit | Steady 64-tok Decode | Hot-Hit Rate / Real NVMe DMA (`3,528` dispatches) | Middle Needle |
|---|---:|---:|---:|---|---|
| **16K Ultra-Bounded (`HOT_SLOTS=128`, `SPEC=0`)** | **`16 MiB`** (`128 × 128 KiB`) | **`55.6x`** (`889 MiB` KV) | **`8.70 tok/s`** (`7,245.5 ms`) | `4,135` hot hits, `110,665` faults, **`13,833.1 MiB` (`13.51 GiB`) DMA** | `MF-NEEDLE-DEEPSELECT-16K` (2/2 PASS) |
| **16K Cross-Layer Spec-Overlap + Zero-Tail-WriteAmp + `rQD=32` (`HOT_SLOTS=128`, `SPEC=1`)** | **`16 MiB`** (`128 × 128 KiB`) | **`55.6x`** (`889 MiB` KV) | **`12.06 tok/s`** (`5,224.6 ms`, **`+83.8%` vs v1!**) | **`spec_overlap=3,375 (83.9% hit)`**, **`writebacks=7,280` (0 decode tail wb!)**, **`15.16 GiB` DMA** | `MF-E2E-AUDIT-16K` (2/2 PASS) |
| **25.5K Cross-Layer Spec-Overlap (`-c 32768`, `HOT_SLOTS=128`, `SPEC=1`)** | **`16 MiB`** (`128 × 128 KiB`) | **`87.3x`** (`1.36 GiB` KV) | **`8.94 tok/s`** (`7,049.2 ms`, **`-1.8%` O(1) flat!**) | **`spec_overlap=3,375 (82.9% hit)`**, `125,980` clean evicts, **`15.83 GiB` DMA** (`12.8x` KV red.) | `MF-NEEDLE-DEEPSELECT-32K` (2/2 PASS) |
| **16K Working-Set Cached (`HOT_SLOTS=1024`)** | **`128 MiB`** (`1,024 × 128 KiB`) | **`7.0x`** (`889 MiB` KV) | **`12.32 tok/s`** (`5,112.9 ms`) | **`87.6%` hot hits (`100,646` hits / `14,266` faults)**, **`1,783.2 MiB` DMA** | `MF-NEEDLE-DEEPSELECT-16K` (2/2 PASS) |

- **Synthetic 16K CTest (`metaflux.vulkan-uni.ggml-nvme-paged`)**: `METAFLUX_NVME_PAGED_EXEC=1 METAFLUX_NVME_PAGED_FORCE_COLD=1 METAFLUX_NVME_PAGED_HOT_SLOTS=64` (`8 MiB` slab) + `METAFLUX_NVME_MOE_EXEC=1`: `16,384 -> 2,048` tok (`8.0x`), `cold_faults=32`, `dma_read=4.0 MiB`, **`worst_needle_err = 0.001006` PASS** (`0.52 s`).
- **Hot-path optimization impact**: Replacing `mf_kv_sparse_router_select()`'s `O(65,536)` dual full-table scan with an `O(layer_pages)` zero-malloc intrusive list, eliminating the 2nd per-layer `mf_queue_flush()` via deferred unpin (`56 → 28` GPU syncs/tok), and preserving shared prefix pages across multi-turn prompts lifted live `16 MiB` decode by **`+31.7%`** (`6.56 → 8.64 tok/s`) and `128 MiB` decode by **`+86.7%`** (`6.60 → 12.32 tok/s`).

### 7. Quantized MoE Expert NVMe Tiering (`F16`, `F32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`)

Extended RDNA3 Wave32 `ggml_mul_mat_id_f16.comp` (`pc.flags & 7u`: `0=F16, 1=F32, 2=Q8_0, 3=Q4_0, 4=Q4_K, 5=Q6_K`, zero CPU dequantization) and `adapters/ggml` (`metaflux_ops.c` + size-bucketed `mf_moe_tier_t` in `ggml_metaflux_kvtier.c` + hot-slot invalidation on expert overwrite in `transports/kvstore/src/moe_tier.c`):

- **All-6-Format `GGML_OP_MUL_MAT_ID` NVMe Streaming Parity + Intra-Layer Exact Overlap (`metaflux.vulkan-uni.ggml-nvme-integrated`, `72` cold experts across 9 mixed-quant layers sharing `8` hot slots, `cold_loads=48`, `evictions=40`, `dma_read=3.00 MiB`)**:
  - `f16` (`worst=1.907e-06`), `f32` (`worst=2.384e-06`), `q8_0` (`worst=1.907e-06`), `q4_0` (`worst=1.550e-06`), `q4_k` (`worst=1.431e-06`), `q6_k` (`worst=1.669e-06`) — **6/6 PASS**.
  - **2-token `gate(Q4_K) → up(Q4_K) → mul → down(Q6_K)` pipeline** with completely disjoint expert routes (`{1,5}` → `{2,6}`): deferred-unpin + exact intra-layer shared-`ids` async NVMe prefetch overlap achieved **`spec_overlap=2 (4/4 hit = 100.0% exact)`**, **`worst = 2.098e-05` PASS**.
- **Real-Scale `Qwen3-30B-A3B-Q4_K_M` MoE NVMe Benchmark (`metaflux.vulkan-uni.moe-q4k-nvme-tier`)**:
  - Geometry: `4` MoE layers × `64` `Q4_K` experts `[K=2048, N=768]` (`864 KiB`/expert, `3.55x` smaller than `F16`) = **`216.0 MiB` cold NVMe** streaming through a bounded **`13.5 MiB` (`16` hot slots) `ImportedHost` GPU BDA hot slab (`16.0x` physical MoE overcommit)** with double-buffered layer-overlapped Top-8 routing (`32` cold expert loads = `27.0 MiB` `io_uring` `O_DIRECT` DMA).
  - **Steady-state 4-layer cold `Q4_K` streaming + GPU GEMV**: **`5.04 ms`** (`1.26 ms/layer`, **`5.23 GB/s`** sustained end-to-end NVMe→GPU→`Q4_K` GEMV throughput — saturating WD_BLACK SN7100 peak!), `24,576` floats verified vs float64 CPU `Q4_K` reference (**`worst_err = 2.670e-05` PASS**).

## 12. Live 6-Stage Paged X-Ray, Runner-Up + `L_last→L0` Spec-Prefetch & 28K `94.1x` Overcommit Audit

After eliminating tail-page write amplification (`mf_kv_pager_discard_page()`) and raising `kv_pager` / `moe_tier` single-wave `io_uring` `read_qd` (`>= 48` / `>= 32`, `sqpoll=0` default), we instrumented a 6-stage per-layer microsecond profiler (`flush`, `spec_reap`, `pack`, `route`, `delta_io`, `dispatch+spec_launch`) in `adapters/ggml/src/ggml_metaflux_kvtier.c` and resolved the next two dominant bottlenecks:

1. **Runner-up speculative NVMe prefetch (`+12` runner-up pages = up to `43` pages/layer via `mf_kv_sparse_router_select_ex()` + single-wave `rQD >= 48`)**: raises cross-layer speculative hit rate from **`83.9%` → `93.7%`** at 16K (**`92.1%`** at 28K) while `spec_reap` stays **`5 us/layer`** (100% hidden behind Layer `L-1` GPU compute).
2. **`L_last → L0` inter-token wrap-around prefetch**: launches Layer 0's speculative NVMe wave on Layer 27 so Layer 0 DMA hides behind `lm_head` + sampling (`spec_overlap = 3,527 / 3,528 = 99.97%` at 16K; `2,603 / 2,604 = 99.96%` at 28K), cutting synchronous `delta_io` by **`-52.1%`** (`284 → 136 us/layer` at 16K).
3. **Inline `O(M log K)` min-heap Top-K selection (`select_top_k_desc`)** in `transports/kvstore/src/kv_sparse_router.c`: replaces full `O(M log M)` `qsort()` (`route`: `93 → 81–84 us/layer`).

### Live Stock `llama-server` 3-Path + 28K `94.1x` Overcommit E2E Audit (`Qwen2.5-7B-Instruct-Q4_K_M`, Radeon 780M + WD_BLACK SN7100)

| Path / Configuration | Context / KV Size | GPU KV Slab | Cold / Restart TTFT | Steady Decode (`tok/s`) | Spec Overlap & Hit % | Per-Layer Profile (`us/layer`: `flush / reap / route / delta_io`) | Write Amp / Needle Recall |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **Dense Baseline** (`-c 16384`) | `16,258` tok (`889.5 MiB`) | Full VRAM | `37,627.9 ms` (cold) | `17.12 tok/s` | — | — | `memfd` `slot_symlinks=1`, `0` disk files / **PASS** |
| **Cold Restart + Sparse GPU** (`METAFLUX_NVME_SPARSE_EXEC=1`) | `16,384 → 2,048` (`8.0x`) | Full VRAM | **`814.1 ms` (`46.2x`)** | **`19.68 tok/s` (`+15.0%`)** | `dense_bypasses=0` | 100% GPU UniGraph (`replays=123`) | SSE + Turn 2 **PASS** |
| **16K Live NVMe-Paged (v1 baseline)** | `16,282` tok (`889.5 MiB`) | `16.0 MiB` (`55.6x`) | — | `6.56 tok/s` | `0%` | Synchronous cold read | `3,468` extra tail writes / PASS |
| **16K Live NVMe-Paged (zero write-amp + `rQD=32`)** | `16,282` tok (`889.5 MiB`) | `16.0 MiB` (`55.6x`) | — | `12.06 tok/s` | `3,375 (83.9%)` | `2040 / 5 / 93 / 284` | `writebacks=7,280 == pages_indexed` / PASS |
| **16K Live NVMe-Paged (+12 runner-up + `L27→L0` + heap)** | `16,282 → 1,991` (`8.2x`) | `16.0 MiB` (`55.6x`) | — | `12.39–12.40 tok/s` (Turn 1 `9.80`) | `3,527/3,528 (93.7%)` | `1983 / 5 / 84 / 136` (`dispatch=446`) | `writebacks=7,280 == pages_indexed` / 2/2 PASS |
| **16K Live NVMe-Paged (+`READ_FIXED` + 0-syscall CQ + `fallocate` + L1 LRU + `wQD=16` bulk pack)** | `16,282 → 1,991` (`8.2x`) | `16.0 MiB` (`55.6x`) | — | `12.79 tok/s` (Turn 1 `11.83`) | `3,527/3,528 (93.7%)` | `1874 / 5 / 84 / 133` (`pack=179`, `dispatch=324`) | `writebacks=7,280 == pages_indexed` / 2/2 PASS |
| **16K Live NVMe-Paged (+`kick_async` GPU/NVMe overlap)** | `16,282 → 1,991` (`8.2x`) | `16.0 MiB` (`55.6x`) | — | `13.71 tok/s` (Turn 1 `12.19`) | `3,527/3,528 (93.7%)` | `1718 / 4 / 82 / 129` (`dispatch=367`) | `writebacks=7,280 == pages_indexed` / 2/2 PASS |
| **16K Live NVMe-Paged (+L2 dense router + async `spec_io` + `+24` runner-ups, `rQD=64`)** | `16,282 → 1,991` (`8.2x`) | **`16.0 MiB` (`55.6x`)** | — | **`15.82 tok/s` (`2.41x` vs v1, `92.7%` of full-VRAM dense `17.07`; Turn 1 `13.57–13.88 tok/s`)** | **`3,527/3,528 (96.9% hit)`** | **`1761 / 5 / 23 / 79`** (`delta_io -39%`, `dispatch=77`) | `writebacks=7,280 == pages_indexed` (`0` warnings) / **2/2 PASS** |
| **28K Live NVMe-Paged (`-c 32768`, `94.1x` overcommit!)** | **`27,531 → 1,996` (`13.8x`, `1,506.2 MiB`)** | **`16.0 MiB` (`94.1x`)** | `82,199.9 ms` (cold) | **`15.53 tok/s` (BEATS full-VRAM 28K dense `15.11 tok/s` by `+2.8%`!; Turn 1 `12.22 tok/s`)** | **`2,603/2,604 (95.5% hit)`** | **`1767 / 5 / 32 / 107`** (`delta_io -32%`, `dispatch=77`) | `writebacks=12,208 == pages_indexed` (`0` warnings) / **2/2 PASS** |
| **Multi-Tenant `16K × 2` (`A→B→A→B`, `108.5x` overcommit)** | `15,324 + 15,776` tok (`1,736.0 MiB` paged) | `16.0 MiB` (`108.5x`) | `3.77–3.80 s` wall | `15.77 / 15.97 tok/s` (hot return A / B) | `4,174/4,256 (95.4% hit)` | `1738 / 5 / 21 / 122` (`tenants=2(hits=2,evicts=0)`) | `writebacks=13,888 == pages_indexed` / **4/4 PASS** |
| **4-Tenant `16K × 4` (`A→B→C→D→A→C`, `213.9x` overcommit!)** | **`61,860` tok (`3,423.0 MiB` = `3.34 GiB` paged)** | **`16.0 MiB` (`213.9x`)** | **`3.78 s` wall (restore + 48 tok)** | **`15.98 / 16.00 tok/s` (hot return A / C)** | **`5,352/5,488 (97.8% hit)`** | **`1776 / 5 / 24 / 78`** (`dispatch=77`, `tenants=4(hits=2,evicts=0)`) | `writebacks=27,384 == pages_indexed` (`36.8 GiB` DMA, `0` warnings) / **6/6 PASS** |
| **LRU Eviction & Clean Re-Ingest (`2 GiB` cold cap, `A→B→C→B→A`)** | `3 × 15.5K` tok (`METAFLUX_NVME_PAGED_COLD_CAP_MIB=2048`) | **`16.0 MiB`** | `3.73 s` (hot B) / `4.24 s` (re-ingest A) | **`16.08 tok/s` (hot B) / `13.68 tok/s` (re-ingest A)** | **`4,651/4,760 (97.9% hit)`** | **`1777 / 5 / 23 / 75`** (`tenants=2(hits=1,evicts=2)`) | `writebacks=27,048 == pages_indexed` (`31.9 GiB` DMA, `0` warnings) / **5/5 PASS** |
| **28.7K Ultra-Tight `8.0 MiB` Slab (`64` slots, `196.4x` single-tenant overcommit + `3.5 GiB` THP Prewarm + 4-Thread Parallel Pack!)** | **`28,697 → 2,022` (`14.2x`, `1,571.1 MiB` KV)** | **`8.0 MiB` (`196.4x`)** | **`1,506.5 ms` SSE TTFT (`-35.3%` vs `2,329.9 ms`! `58.4x` vs `88.0 s` cold)** | **`15.41–15.47 tok/s` (BEATS full-VRAM 28K dense `15.11` by `+2.0–2.4%` in `196x` less VRAM!)** | **`2,155/2,156 (84.0% hit)`** | **`1706 / 4 / 30 / 255`** (**`pack=291` `-33.1%`**, `dispatch=53`, `hot_slots=64`) | **`writebacks=12,572 == pages_indexed` (`1,571.5 MiB` exact, `0` Turn-2 repacks, `0` warnings) / 2/2 PASS** |
| **Standard OpenAI RAG `user`-Message Cold-Restart SSE (`sort_keys=True`, 3 distinct Qs)** | `16,005 → 2,013` (`8.0x`, `876.8 MiB` auto-cached) | **`16.0 MiB` (`54.8x`)** | **`882.1 ms` SSE TTFT (`41.7x` vs `36.7 s` cold)** | **`15.62 tok/s`** (`kvstore_hits=1`, `slot_resident_skips=1`) | **`1,959/1,960 (97.5% hit)`** | **`1768 / 5 / 23 / 85`** (`dispatch=77`) | `writebacks=7,112 == pages_indexed` (`0` warnings) / **2/2 PASS** |
| **Pure-SSE Turn-1 Auto-Save + Concurrent `/health` & `/v1/nvme/status` Audit (+4-Thread Parallel Pack + F16 LUT)** | `15,729 → 2,014` (`7.8x`, **`861.3 MiB` auto-cached on `stream:true` miss!**) | **`16.0 MiB` (`53.8x`)** | **`724.0 ms` SSE TTFT (`49.4x` vs `35.8 s` cold!)** | `4.04 s` wall (`48` SSE tok; **19/19 concurrent probes during 35.8s prefill: max `1.34 ms`, 0 fail**) | **`1,315/1,316 (97.8% hit)`** | **`1776 / 6 / 24 / 74`** (**`pack=271` `-37.3%` vs `432`**, `dispatch=81`) | `writebacks=6,888 == pages_indexed` (`0` warnings) / **2/2 PASS** |
| **6-Turn Multi-Turn Branching (Shorter/Longer/Append) + Mid-Stream SSE Abort Audit** | `13,643 → 2,013` (`6.7x`, `A→shorter B→longer C→append D→abort→E`) | **`16.0 MiB` (`49.7x`)** | **`392.7 ms` append / `635.8–648.8 ms` branch SSE TTFT (`45–75x` vs `29.4 s` cold)** | **Post-abort `/health`+status `1.01 ms`** (`slot_resident_skips=4`, `20.1 GiB` DMA read) | **`2,883/2,884 (96.4% hit)`** | **`1762 / 6 / 20 / 75`** (`dispatch=75`) | **`writebacks=6,356 == pages_indexed` (`0` full-doc repacks, `0` warnings) / 6/6 PASS** |
| **Drop-In OpenAI (`/v1/models`, CORS `204`, Array Content Blocks) + 2-Client Concurrent Burst + Cold-Restart SSE** | `12,803 → 2,000` (`6.4x`, **`701.2 MiB` auto-cached from array blocks**) | **`16.0 MiB` (`43.8x`)** | **`676.5 ms` cold-restart SSE TTFT (`39.7x` vs `26.9 s` cold)** | **Client 2 coalesced onto Client 1 slot (`1,640.7 ms` post-C1, `slot_resident_skips=1`); 15/15 `/v1/models`+`/health` probes max `2.06 ms`** | **`783/784 (98.1% hit)`** | **`1801 / 5 / 21 / 80`** (`dispatch=81`) | **`writebacks=5,600 == pages_indexed` (`0` warnings) / 3/3 PASS** |
| **43K Live `-c 65536` GPU-Native Cody-Waite YaRN (`2.30 GiB` Single-Tenant KV in `16 MiB` Slab, `147.0x` Overcommit!)** | **`42,982 → 2,021` (`21.3x`, `2,352.2 MiB` KV)** | **`16.0 MiB` (`147.0x`)** | **`1,818.7–1,820.1 ms` SSE TTFT (`92.9–93.6x` vs `170.3 s` cold!)** | **`15.53–15.70 tok/s` (`+2.8–3.9%` FASTER than full-VRAM 28K dense `15.11` at `1.54x` longer ctx & `147x` less VRAM!)** | **`2,547/2,548 (95.3% hit)`** | **`1779 / 12 / 43 / 102`** (**`pack=394` `2.35 GB/s`**, `dispatch=80`) | **`writebacks=18,844 == pages_indexed` (`17.5 GiB` DMA, YaRN `pos=65535` err `3.78e-5`, `0` warnings) / 3/3 PASS** |
| **26.9K Live `Q8_0` KV Cache (+WMMA CoopMat `Q8_0/Q4_0` FlashAttn-2 + AMDGPU CS Guard)** | **`26,885 → 2,013` (`13.4x`, `782.0 MiB` `Q8_0` vs `1,470.3 MiB` `F16` = `1.88x` smaller!)** | **`16.0 MiB` (`91.9x` vs F16)** | **`967.9–983.2 ms` SSE TTFT (`82.1x` vs `80.7 s` WMMA cold; prefill `3.24x` faster vs `261.4 s` scalar: `333.0 tok/s`!)** | **`15.16–15.21 tok/s`** (`dense_bypasses=0`, WMMA `Q8_0`/`Q4_0` err `1.44e-4`/`3.48e-5`) | **`2,631/2,632 (94.3–94.4% hit)`** | **`1789 / 6 / 38 / 112`** (`pack=283–309`, `dispatch=78`) | **`writebacks=11,816 == pages_indexed` (`18.1 GiB` DMA, `0` warnings) / 3/3 PASS** |
| **43K Live `-c 65536` YaRN `Q8_0` KV Cache (WMMA CoopMat `Q8_0` + `16 MiB` Slab, `1.88x` Smaller KV Slot!)** | **`42,967 → 2,019` (`21.3x`, `1,249.6 MiB` `Q8_0` vs `2,349.8 MiB` `F16` = `1.88x` smaller!)** | **`16.0 MiB` (`146.9x` vs F16)** | **`1,505.1 ms` SSE TTFT (`126.6x` vs `190.6 s` WMMA cold; `-17.3%` faster vs 43K F16 `1,820.1 ms`!)** | **`14.76 tok/s`** (`dense_bypasses=0`, `cold_prefill = 225.4 tok/s`, `0` AMDGPU CS timeouts) | **`2,687/2,688 (90.8% hit)`** | **`1798 / 5 / 49 / 159`** (`pack=461`, `dispatch=81`) | **`writebacks=18,816 == pages_indexed` (`18.9 GiB` DMA, `0` warnings) / 3/3 PASS** |
| **43.6K Live `-c 65536` YaRN Native Quantized `52 KiB` `K=Q8_0/V=Q4_0` in `6.5 MiB` GPU Slab (`367.3x` Overcommit vs F16!)** | **`43,654 → 2,013` (`21.7x`, `971.0 MiB` vs `2,387.3 MiB` `F16` = `2.46x` smaller!)** | **`6.5 MiB` (`367.3x` vs F16!)** | **`745.2 ms` SUB-SECOND SSE TTFT (`232.4x` vs `173.2 s` cold; `nvme+crc=178.0 ms` + `memfd=118.7 ms` + `suffix=448.5 ms`; wall `3.34→2.66 s` `-20.6%`!)** | **`16.22 tok/s` (`+7.3%` FASTER than full-VRAM 28K F16 dense `15.11` at `1.56x` ctx & `367x` less VRAM!)** | **`2,407/2,408 (92.5% hit)`** | **`1721 / 6 / 47 / 104`** (**`pack=188` `-56.4%`**, `dispatch=49`) | **`writebacks=19,152 == pages_indexed` (`972.6 MiB` written / `6.81 GiB` read `-59.4%`!, `0` warnings) / 3/3 PASS** |
| **26.9K Live `Q8_0` KV + 100% GPU-Resident 4-Stage DeepSelect (`METAFLUX_NVME_SPARSE_EXEC=1`, UniGraph)** | **`26,875 → 2,048` (`13.2x`, `781.6 MiB` `Q8_0` vs `1,469.7 MiB` `F16` = `1.88x` smaller!)** | `781.6 MiB` (`Q8_0` VRAM) | **`955.1 ms` SSE TTFT (`93.7x` vs `89.5 s` WMMA cold; `-47.0%` vs 28K F16 `1,803 ms`!)** | **`19.14 tok/s` (`+26.7%` FASTER than full-VRAM 28K F16 dense `15.11` in `1.88x` less VRAM!)** | `dense_bypasses=0` | 100% GPU UniGraph (`91` flushes across `16,827` decode ops!) | `0` warnings / **3/3 PASS** |
| **43.6K Live `-c 65536` YaRN `K=Q8_0 / V=Q4_0` + 100% GPU-Resident DeepSelect (`< 1 GiB` KV!)** | **`43,650 → 2,048` (`21.4x`, `970.9 MiB` vs `2,387.1 MiB` `F16` = `2.46x` smaller!)** | `970.9 MiB` (`< 1 GiB` VRAM) | **`1,457.9 ms` SSE TTFT (`138.3x` vs `201.7 s` WMMA cold; 320B shared sys disambiguated!)** | **`18.69 tok/s` (`+23.7%` FASTER than 28K F16 dense `15.11` at `1.56x` ctx & `2.46x` less VRAM!)** | `dense_bypasses=0` | 100% GPU UniGraph (`88` flushes across `16,260` decode ops!) | `0` warnings / **3/3 PASS** |
| **60.5K Live FULL `-c 65536` YaRN Native Quantized `52 KiB` `K=Q8_0/V=Q4_0` in `6.5 MiB` GPU Slab (`509.2x` Overcommit vs F16 + AVX-512F Router + `spec_cap=48`!)** | **`60,496 → 2,015` (`30.0x`, `1,346.0 MiB` vs `3,308.4 MiB` `F16` = `2.46x` smaller!)** | **`6.5 MiB` (`509.2x` vs F16!!)** | **`964.5 ms` SUB-SECOND SSE TTFT (`304.1x` vs `293.3 s` cold; `nvme+crc=228.3 ms` + `memfd=175.8 ms` + `suffix=560.4 ms`; wall `3.91→3.01 s` `-23.0%`!)** | **`16.04–16.14 tok/s` (`+6.2–6.8%` FASTER than full-VRAM 28K F16 dense `15.11` at `2.16x` ctx & `509x` less VRAM!!)** | **`2,351/2,352 (88.2% hit)`** (`dma_read` `-14.0%` to **`6.02 GiB`**!) | **`1715 / 6 / 49 / 139`** (**`route=49` `-16.9%`**, **`pack=287` `-49.3%`**, `dispatch=50`) | **`writebacks=26,488 == pages_indexed` (`1,345.1 MiB` written / `6.02 GiB` read `-65.0%` vs F16!, `0` warnings) / 3/3 PASS** |
| **6-Tenant `27K × 6` (`161.6K` Virtual Tokens, `8.63 GiB` F16-Equiv KV) in ONE `6.5 MiB` GPU Slab (`1,358.9x` Physical Multi-Tenant VRAM Overcommit!!)** | **`161,611` virtual tok (`8,832.6 MiB` F16-equiv / `3,593.1 MiB` native `52 KiB` NVMe, `70,756` active virtual pages > old `65,536` ceiling!)** | **`6.5 MiB` (`1,358.9x` vs F16!!)** | **`298.0–317.3 ms` hot-return 18-tok suffix (`56.7–60.4 tok/s`)** | **`15.93–16.04 tok/s` across ALL 3 hot returns (`ALPHA 16.03`, `GAMMA 15.93`, `EPSILON 16.04`)!** | **`6,363 (91.0% hit)`** | **`1774 / 7 / 43 / 156`** (`pack=313`, `dispatch=77`, **`tenants=6(hits=3,evicts=0)`**, `0` TDR resets!) | **`writebacks=70,756 == pages_indexed` (`16.0 GiB` DMA read, `3.51 GiB` written, `0` warnings) / 9/9 PASS** |
| **Concurrent Multi-Slot (`-np 2`) Continuous Batching (`4 × 12K` = `47.4K` Virtual KV, `K=Q8_0/V=Q4_0`, `metafluxd` Auto-Slot Proxy + Wave32 Zero-LDS `ROWS2` W4/Affine GEMV!)** | **`4` tenants (`1,056 MiB` NVMe, `2` concurrent slots, `56` GPU-Sparse layers = `28 × 2`)** | `~540 MiB` (`2` active slots) | **Wave 1 (2× Cold Restore): `311.1 / 671.7 ms` (`37–80x`); Wave 2 (Resident+Restore): `382.2 / 621.9 ms` (`40–70x`)** | **`33.53–34.75 tok/s` AGGREGATE (`+4.6–6.4%` vs `32.07–32.65` pre-`ROWS2`! `17.24–18.26 tok/s` per stream, `25.0x` vs old `ne[3]` CPU fallback `1.39 tok/s`!)** | `dense_bypasses=0` (`9,520` GPU-Sparse dispatches!) | **`179` flushes across `155,772` ops (`wait=9.661 s`); `4.40 s` true parallel overlap; `num_slots=2`, `max_concurrent_slots=2`, `slot_resident_skips=1`** | `0` warnings / **8/8 PASS** |
| **NEW: 4-Slot Concurrent (`-np 4 -c 65536`) Continuous Batching (`4 × 11K` = `42.6K` Virtual KV, `K=Q8_0/V=Q4_0` + Wave32 Zero-LDS `ROWS4` W4/Affine GEMV + Fused F32→F16 Read!)** | **`4` tenants (`948.6 MiB` NVMe, `4` concurrent slots, `112` GPU-Sparse layers = `28 × 4`)** | `~950 MiB` (`4` active slots) | **Wave 1 (4× Cold Restore): `308.9–1,281.1 ms` (`19–78x`); Wave 2 (4× Resident): `846.4–847.0 ms` lockstep** | **Wave 1: `52.22 tok/s` / Wave 2 Steady: `57.58 tok/s` AGGREGATE (`14.77–15.41 tok/s` per stream, `3.01x` single-stream `19.14 tok/s` hardware ceiling!!)** | `dense_bypasses=0` (`20,552` GPU-Sparse dispatches, `11,222 → 2,048` `5.5x`!) | **`207` flushes across `227,839` ops; `5.20–5.45 s` simultaneous 4-way stream overlap; `num_slots=4`, `max_concurrent_slots=4`, `slot_resident_skips=4`** | `0` warnings / **12/12 PASS** |
| **60.5K Live FULL `-c 65536` YaRN `K=Q8_0 / V=Q4_0` + GPU-Sparse WMMA Suffix + Pipelined `io_uring`/CRC32C + 8-Thr NT `copy_set`!** | **`60,506 → 2,048` (`29.6x`, `1,345.6 MiB` vs `3,308.9 MiB` `F16` = `2.46x` smaller!)** | `1,345.6 MiB` (`1.31 GiB` VRAM) | **`966.4 ms` SUB-SECOND SSE TTFT (`-899.6 ms`/`-48.2%` vs `1,866.0 ms`! `297.4x` vs `287.4 s` cold; `nvme+crc=217.1 ms` `6.05 GB/s` `-28.9%` + `memfd=192.5 ms` `6.83 GB/s` + `suffix+tok=556.8 ms`; resident `n_q=28` `489.7–494.5 ms` `-39.3%`!)** | **`18.83–18.91 tok/s` (`+24.6–25.1%` FASTER than 28K F16 dense `15.11` at `2.16x` ctx & `2.46x` less VRAM!)** | `dense_bypasses=0` | 100% GPU UniGraph (`94` flushes across `17,394` decode ops; `sparse_dispatches=2,576`; 36-tok SSE wall `2.40 s`) | `0` warnings / **3/3 PASS** |
| **GQA-Grouped Multi-Head CoopMat (`pack_heads=2/4`, bit 12/13) + `4×`-Unrolled `Q8_0` Scorer (`MF_VK_PROFILE=1` `n_q=22` `13.8K` + `60.5K` `6.5 MiB` Slab Re-Check)** | `13.8K` `n_q=22` suffix (`MF_VK_PROFILE=1`) & `60,496 → 2,015` (`30.0x`, `6.5 MiB` Slab) | `6.5 MiB` (`509.2x` vs F16) | **`ggml_flash_attn_gqa128_coopmat`: `26.15 → 21.38 ms` (`-18.2%`, `934→764 us/layer`); `ggml_kv_sparse_score_f16`: `7.57 → 6.46 ms` (`-14.7%`); `n_q=22` `294.8 ms` (`74.6 tok/s`); 60.5K SSE TTFT `977.2 ms` (`297.0x`)** | **`16.05 tok/s`** at 60.5K (`6.5 MiB` Slab, `route=48 us`, `delta_io=139 us`, `spec_overlap=2,351 / 88.2%`) | `dense_bypasses=0` | `pack_heads=2` (`n_q=17..32`) & `pack_heads=4` (`n_q=4..16`, `3.5×` less KV dequant on Qwen `group=7`!) | Parity **`0.000e+00`** (`n_q=28, 12, 6` odd `group=7`) / **3/3 PASS** |

- **64K Streaming Benchmark Re-Check (`metaflux.vulkan-uni.kv-64k-nvme-paged-attn`)**: With `READ_FIXED` + 0-syscall CQ + `64 MiB` `fallocate` + L1 LRU + `kick_async`, steady 28-layer 64K cold decode dropped from `29.13 ms (3.76 GB/s)` to **`24.21 ms` (`0.86 ms/layer`, `4.52 GB/s`, `+20.3%` speedup)**, `28/28` 64K needles PASS, `worst_f64_ref_err = 5.245e-06`.

- **Empirical Linux `amdgpu` + RADV Physical Host-RAM Overcommit Audit**: Tested `mmap(MAP_ANONYMOUS)` + `VK_EXT_external_memory_host` (`AMDGPU_GEM_USERPTR`) + page-aligned `madvise(MADV_DONTNEED)` on 35.2K `K=Q8_0/V=Q4_0` live `llama-server` serving. While `madvise(MADV_DONTNEED)` returned `0` on `747.2 MiB` (95.4% of KV) and both deep-interior passkeys recalled accurately via the `6.5 MiB` NVMe slab, Linux `amdgpu`'s MMU notifier (`amdgpu_mn`) invalidated the live BDA `USERPTR` BO, causing RADV's global BDA BO list to trigger `hmm_range_fault` re-population on every subsequent `vkQueueSubmit` (leaving only `117.6 MiB` net `VmRSS` drop and inducing a `~60 ms/layer` re-fault stall -> `0.44 tok/s`). Consequently, multi-tenant host-RAM overcommit stays on our proven `O(1)`-slot NVMe pager (`6 tenants / 161.6K tok / 8.63 GiB` in 1 slot + `6.5 MiB` GPU slab at `16.0 tok/s`), and future single-process physical host-RAM overcommit on RADV must use Vulkan Sparse Residency (`VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT` + `vkQueueBindSparse` + `vkFreeMemory`) rather than `USERPTR + MADV_DONTNEED`.

- **Milestone Result**: Combining **GQA-grouped multi-head WMMA CoopMat (`pack_heads=2/4`)** in `ggml_flash_attn_gqa128_coopmat.comp` (`-18.2%` on `n_q=22`, up to `3.5×` less KV dequant on `n_q=4..16`, odd `group=7` parity `0.000e+00`) and **`4×`-unrolled `Q8_0` landmark building** in `ggml_kv_sparse_score_f16.comp` (`-14.7%`), alongside runtime-dispatched **AVX-512F/AVX2+FMA `dot_f32`** in `kv_sparse_router.c`, **`262,144`-page / `8 GiB` cold-cap multi-tenant scaling** (`virt_budget=224,000`), **9-page full-K tenant prefix hashing**, **per-page self-fingerprinting**, **non-blocking per-layer `flush_queue` for heavy `n_q >= 256` CoopMat prefills**, and **`spec_cap=48` (`want_extra=16`)** drives **6-Tenant `27K × 6` (`161,611` virtual tokens = `8.63 GiB` F16-equiv KV, `70,756` active virtual pages) through ONE `6.5 MiB` GPU Slab (`1,358.9x` physical multi-tenant VRAM overcommit)** at **`15.93–16.04 tok/s`** zero-repack hot returns (`tenants=6(hits=3,evicts=0)`, `writebacks=70,756 == pages_indexed`, **9/9 PASS**, `0` warnings, `0` TDR), while **60.5K (`6.5 MiB` Slab, `509.2x`)** achieves **`964.5–977.2 ms` sub-second SSE TTFT (`297–304x`)**, **`16.04–16.05 tok/s`**, `route=48–49 us/layer`, and **`6.02 GiB` NVMe read DMA (`-65.0%` vs F16)**.
- **Cross-Preset Regression**: `11/11` `dev` CTests + `12/12` `vulkan-uni` CTests (**`23/23` PASS**, incl. dense `pack_heads=1/2/4` `K=Q8_0/V=Q4_0` CoopMat parity `2.85e-5..3.10e-5`, sparse `pack_heads=2/4` odd `group=7` `n_q=28, 12, 6` hardware parity **`0.000e+00`**, AVX-512F/AVX2+FMA `dot_f32` router regression, and `52 KiB` native quantized NVMe-paged GPU slab parity `1.479e-05`) + `agentctl --json index --repo-verify` (`0` errors, `37` checks).

- **Hot-Slot Sweep at 60.5K (`K=Q8_0/V=Q4_0`, `METAFLUX_NVME_PAGED_HOT_SLOTS`)**: Same audit, only the GPU-visible slab size changed.

  | Slots (slab) | `hot_hits` / `cold_faults` | `dma_read` | `delta_io` | `dispatch+spec` | `flush` | Decode |
  |---|---|---|---|---|---|---|
  | 128 (`6.5 MiB`) | 67,184 / 118,605 | `6,022.9 MiB` | `142 us` | `51 us` | `1,718 us` | **`15.98 tok/s`** |
  | 1,024 (`52 MiB`) | 67,432 / 118,357 | `6,010.3 MiB` | `144 us` | `182 us` | `1,807 us` | `14.59 tok/s` |
  | 4,096 (`208 MiB`) | **180,611 / 5,178** | **`262.9 MiB` (`-95.6%`)** | **`40 us`** | `676 us` | `2,992 us` | `8.61 tok/s` |

  Findings: (1) the pager is plain LRU and the 28-layer decode is a cyclic scan of ~2,200 pages (`≈79` pages/layer incl. spec prefetch), so LRU gives no benefit until slots exceed the whole working set (1,024 slots = same hit rate as 128); (2) once the working set fits (4,096), NVMe reads drop `95.6%` and `delta_io` `-72%`, but decode gets `46%` slower because the GPU kernel now gathers pages scattered over a `208 MiB` imported-host range (`flush`/GPU time `+74%`) — consistent with, but not proven to be, GPU address-translation (TLB) pressure from the large imported mapping. Conclusion: keep the GPU slab small; a separate host-DRAM page cache between NVMe and the slab is the way to cut NVMe reads without enlarging the GPU-visible range (est. ceiling `≈ +4–5%` decode, large NVMe-bandwidth saving for multi-tenant).

- **Host-DRAM L2 Page Cache Tier (`kv_pager.c`, `METAFLUX_NVME_L2_MB`, default `192`) + L2-Aware Runner-Up Filter (`mf_kv_pager_filter_l2_misses`)**: A CLOCK-evicted DRAM cache keyed by cold slot sits between NVMe and the (unchanged, `6.5 MiB`) GPU-visible slab; hits are served by an out-of-lock `memcpy` into the hot slot, and every cold-slot rewrite/free invalidates its entry. Live 60.5K `K=Q8_0/V=Q4_0` audit (same session, 128 slots): `dma_read` **`6,022.9 → 287.9 MiB` (`-95.2%`)**, `l2_hits=112,935`, `delta_io` **`142 → 66 us/layer`**, decode **`15.98 → 16.23 tok/s` (`+1.6%`)**, SSE TTFT `958.4 → 965.3 ms` (unchanged), 3/3 recall PASS. Adding `mf_kv_pager_filter_l2_misses()` to skip speculatively copying L2-warm runner-ups into the `6.5 MiB` slab cut `cold_faults` / `clean_evicts` by **`-21.4%`** (`118,605 → 93,188` / `93,061`, saving `1.29 GiB` of redundant DRAM→slab `memcpy`) at `dma_read=293.3 MiB` and `16.19 tok/s` (`spec_overlap` `88.2% → 77.1%`, `delta_io` `66 → 81 us` as promoted L2-hit runner-ups copy synchronously instead of asynchronously, 3/3 recall PASS). Compared with simply enlarging the slab (`4096` slots: same NVMe saving but `8.61 tok/s`), the L2 tier keeps the GPU-visible range small. Unit test `test_dram_l2_cache_hits_and_invalidation` covers hits with zero NVMe reads, invalidation on rewrite, and `mf_kv_pager_filter_l2_misses`.

- **Wave32 Zero-LDS / Zero-Barrier `M = 2 / 4` W4A16 & Affine GEMV + Fused F32→F16 Activation Read (`ggml_gemv_w4a16_rows.comp`, `ggml_gemv_affine.comp`, `direct_dispatch.cpp`)**: Added `SPEC_ROWS_CAP = 2 / 4` and `SPEC_A_F32 = 0 / 1` specialization pipelines (with `required_subgroup_size = 32` in `generate_spirv_bundle.py`, 4-`uvec4` load clauses, vectorized `I8Vec4Buf`/`Uvec2Buf` `Q6_K` scales, and zero LDS / zero workgroup barriers using `subgroupBroadcast` + `subgroupAdd`), plus fused F32→F16 activation reads for `M <= 4` in `dispatch_matmul_fused`, `dispatch_ffn_swiglu`, and `dispatch_matmul_residual_norm`. Verified `12/12` GPU CTests (`metaflux.vulkan-uni.ggml-w4` & `ggml-affine` hardware parity on `M = 1, 2, 4, 15, 16, 64, 128`) and live multi-slot `Qwen2.5-7B-Q4_K_M` serving on Radeon 780M (`DDR5-5600`):
  - **`-np 2` (2-slot concurrent)**: Wave 1 **`32.07 → 33.53 tok/s` (`+4.6%`)**, Wave 2 **`32.65 → 34.75 tok/s` (`+6.4%`)**, `8/8` PASS, `0` warnings.
  - **`-np 4` (4-slot concurrent, `-c 65536`)**: Wave 1 (4× cold NVMe restore) **`52.22 tok/s`**, Wave 2 (4× resident steady `M=4`) **`57.58 tok/s`** (`14.77–15.41 tok/s` per stream, **`3.01x`** the single-stream `19.14 tok/s` bandwidth ceiling!), `5.20–5.45 s` simultaneous 4-way overlap, `num_slots=4`, `max_concurrent_slots=4`, `slot_resident_skips=4`, `12/12` PASS, `0` warnings.

# KV-on-NVMe Phase-0 Hardware Baseline (Radeon 780M + WD_BLACK SN7100 1TB)

Date: `2026-12-10`
Host: `AMD Ryzen 7 H 255 w/ Radeon 780M Graphics`, Linux `7.3.0-5-cachyos`, `32 GiB` DDR5 (`~15.4 GiB` available, `zram0` `~9.2 GiB` in use), `RLIMIT_MEMLOCK = 8 MiB`.
Storage: Single `Western Digital WD_BLACK SN7100 1TB` (`0x15b7:0x5045`, PCIe `16.0 GT/s x4`, `931.5 GiB`, XFS root `/`, `299 GiB` free, `lbs=512`, `io_poll=0`, `io_uring_disabled=0`).

## 1. NVMe `io_uring` + `O_DIRECT` Microbenchmark

| Pattern | Block Size | QD | Flags | Throughput (MB/s) | IOPS | p50 (µs) | p99 (µs) |
|---|---:|---:|---|---:|---:|---:|---:|
| Seq Read | 1 MiB | 8 | default | **6,849.6** | 6,532 | 1,196.8 | 1,585.1 |
| Seq Read | 1 MiB | 32 | default | **7,027.1** | 6,702 | 4,707.7 | 5,468.8 |
| Seq Write | 1 MiB | 8 | default | **6,348.2** | 6,054 | 1,262.1 | 2,485.1 |
| Rand Read | 4 KiB | 1 | default | 66.7 | 16,287 | 59.4 | 96.2 |
| Rand Read | 4 KiB | 32 | fixed | 830.0 | 202,648 | 137.7 | 224.4 |
| Rand Read | 4 KiB | 128 | sqpoll+fixed | 1,454.2 | 355,026 | 317.0 | 516.5 |
| Rand Read | 16 KiB | 32 | fixed | 1,776.8 | 108,445 | 268.3 | 499.9 |
| **Rand Read** | **64 KiB** | **32** | **fixed** | **5,278.5** | **80,544** | **344.3** | **1,002.1** |
| **Rand Read** | **128 KiB** | **16** | **fixed** | **5,514.4** | **42,071** | **350.3** | **841.8** |
| Rand Read | 256 KiB | 32 | default | 5,602.8 | 21,373 | 1,493.6 | 2,260.7 |
| Rand Write | 4 KiB | 32 | fixed | 677.0 | 165,282 | 157.9 | 365.7 |
| Rand Write | 64 KiB | 32 | fixed | 4,733.6 | 72,229 | 364.5 | 1,563.7 |

**Takeaways**:
- 4 KiB random reads are IOPS-bound (`0.83–1.45 GB/s`); `>= 64 KiB` hits the bandwidth knee (`5.28–5.51 GB/s`, `p50 ~344–350 µs`, `p99 <= 1.0 ms`).
- Registering `>= 8 MiB` fixed buffers triggers `ENOMEM` because `ulimit -l = 8 MiB`. The auto-tuner MUST cap `fixed_buffer_budget_bytes <= rlimit_memlock / 2`.

## 2. Qwen2.5-7B-Instruct-Q4_K_M Prefill vs Slot Restore (Vulkan-Uni)

Measured under `nix develop .#vulkan-runtime` (`-fa on`, `f16` KV):

| Prompt Tokens | KV Bytes | Prefill Time | Prefill TPS | Slot Save | Slot Restore | Speedup vs Prefill | Post-Restore `prompt_n` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 224.1 MiB | 6,960.9 ms | 588.4 tok/s | 679.1 ms | **28.9 ms** | **241.1x** | 1 |
| 16,384 | 896.2 MiB | 42,793.5 ms | 382.9 tok/s | 1,071.3 ms | **353.5 ms** | **121.1x** | 1 |

- Even at true cold `O_DIRECT` NVMe speed (`~7.0 GB/s`), reading `896.2 MiB` takes `~134 ms` vs `42,793 ms` prefill (**~319x** faster).
- Note: At `n_tokens > 18,432` with `-ub 512`, a single compute submission tripped the Linux `amdgpu` job watchdog (`radv/amdgpu: CS cancelled`). Smaller ubatches or chunked KV restore avoids long single-submission compute jobs.

## 3. Spike S1: `O_DIRECT` Directly into Vulkan-Uni GPU Buffers

Measured on live `AMD Radeon 780M Graphics (RADV PHOENIX)` (`VK_EXT_external_memory_host = 1`):

| Vulkan Memory Tier | 4 KiB Aligned | `O_DIRECT` Write | `O_DIRECT` Read | Bit-Exact Match |
|---|---:|---|---|---:|
| `RebarUnified` (`vkMapMemory`) | Yes | `-1` (`EFAULT`) | `65536` | No (`VM_PFNMAP`) |
| `HostCached` (`vkMapMemory`) | Yes | `-1` (`EFAULT`) | `65536` | No (`VM_PFNMAP`) |
| **`ImportedHost` (`posix_memalign` + `VK_EXT_external_memory_host`)** | **Yes** | **`65536` (OK)** | **`65536` (OK)** | **Yes (100%)** |

**Architecture Decision**: On Radeon 780M UMA, KV hot-pool buffers backed by 4 KiB-aligned anonymous RAM and imported into Vulkan via `MemoryTier::ImportedHost` support **true single-DMA zero-copy NVMe ↔ GPU I/O** with `O_DIRECT`.

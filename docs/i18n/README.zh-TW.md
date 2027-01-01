# MetaFlux Core

[English](../../README.md) | [简体中文](README.zh-CN.md) | **繁體中文** | [日本語](README.ja.md) | [한국어](README.ko.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [Español](README.es.md) | [Русский](README.ru.md)

> **通用算力相容與執行底座**\
> 透過穩定的 C ABI 支援應用程式跨硬體平台執行，著重於單機高吞吐量與三層儲存（`L1 ↔ L2 ↔ NVMe`）超賣。

[v0.1.0](../../VERSION) · [快速入門](#快速入門) · [執行路徑與相容性](#執行路徑與相容性) · [系統架構](#系統架構) · [效能實測](#效能實測) · [里程碑](#里程碑與迭代進度) · [文件索引](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core 面向**跨廠商、跨架構的多裝置異質運算**。它將應用程式介面與硬體後端分離，讓 PyTorch、`llama.cpp` 等應用程式沿用既有的 CUDA 或 `ggml` 介面。目標是讓同一份應用程式碼能在 CPU、整合式 GPU 與獨立 GPU 上執行支援的運算，並盡可能降低執行時的額外負擔。

原生執行引擎透過穩定的 C ABI 動態載入多個硬體外掛，將各外掛提供的裝置列在同一份清單中。[多裝置整合測試](../../tests/architecture/session_native_exec.cpp)在同一個工作階段中分別向 CPU 與 AMD RDNA 3 GPU 提交運算，並驗證兩者的結果。Vulkan-Uni 也已在 Radeon 780M 上通過實機驗證。[外掛介面](../architecture/plugin-architecture.md)預留了擴充至 ARM64、RISC-V、FPGA 與 NPU 的空間。

當模型權重與 KV 快取超出 GPU 可用記憶體時，儲存引擎會在 **GPU 緩衝池、主機記憶體與 NVMe** 之間按需遷移與預先載入資料。這樣的分層設計旨在充分利用算力與各層儲存頻寬，盡可能提高端對端吞吐量。

## 快速入門

以下步驟適用於 x86-64 Linux。請先安裝 Nix，啟用 `nix-command` 和 `flakes`，再從儲存庫根目錄進入開發環境。

```sh
nix develop .
```

進入開發環境後，建置相容函式庫並執行測試。

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

建置結果位於 `tmp/build/provider/`。請確認 CTest 找到測試並顯示 `100% tests passed`。這組測試檢查函式庫載入、符號匯出及部分 CUDA API 行為。實際 GPU 執行需另以對應的後端測試驗證。

## 執行路徑與相容性

| 應用程式 | 執行方式 | 已驗證範圍 |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | CUDA 相容層透過跨行程通訊將請求交給 `metafluxd`，由執行階段選擇後端。 | 原版 PyTorch `2.11.0+cu126` 在 Vulkan 上通過 19 項端對端測試，涵蓋推論與訓練。 |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml` 在應用程式行程內呼叫 AMD 或 Vulkan 後端，無需啟動 `metafluxd`。 | 已在 Radeon 780M 上驗證 Qwen2.5 推論。GPU 執行支援取決於運算子、張量形狀、資料型別及記憶體配置。 |

依符號清單統計，[CUDA Driver](../../adapters/cuda/driver/symbols.def) 的 200 個介面中已實作 161 個，[NVML](../../adapters/cuda/nvml/symbols.def) 的 131 個介面中已實作 50 個，其餘為存根。cuDNN、Triton 與 `torch.compile`（Inductor）的支援仍不完整。[相容性說明](../architecture/module-capabilities.md)

## 系統架構

![MetaFlux Core 系統架構圖，呈現 CUDA 託管與 ggml 直連兩條路徑、運算引擎、硬體外掛及分層儲存](../architecture/metaflux-core.png)

箭頭表示執行時的呼叫方向。`L00` 至 `L10` 對應原始碼分層。儲存層級 `L1`、`L2`、`L3` 分別指 GPU 緩衝區集區、主機記憶體與 NVMe。

執行階段透過具版本管理的 C ABI 載入硬體外掛。編譯器將支援的 PTX 轉換為 Kernel IR，再為 CPU 或 Vulkan 產生程式碼。執行引擎與硬體外掛可各自擴充。

| 層級 | 目錄 | 核心職責 |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | 跨邊界版本化 C ABI（`hal`、`operator`、`storage`、`protocol`、`shared`、`driver/linux`），`Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Ring-0 主機核心模組與虛擬 PCI/vroot 模型（`kernel/linux/{cdev,vpci,vroot,tests}`） |
| **L02** | [os](../../os/README.md) | 純 C17 `libc`-only 主機 OS 原語（`metaflux/os/{async_io,privilege}.h`、`os/linux/{privilege,uring}`） |
| **L03** | [hal](../../hal/README.md) | 硬體平台外掛（`cpu`、`gpu/amd-kfd`、`gpu/vulkan`、`power/amd`）與純 C17 `hal/binding` |
| **L04** | [storage](../../storage/README.md) | 分層記憶體與 NVMe 引擎（`blockio`、`kvstore/{pager,sparse,moe}`、多 ISA `tiering` 編解碼與驅逐） |
| **L05** | [compiler](../../compiler/README.md) | PTX 前端、Kernel IR（`ir`）、持久化快取及 CPU / Vulkan SPIR-V 目標程式碼生成 |
| **L06** | [compute](../../compute/README.md) | 數學規劃（`core`）、核心庫（`kernels/*`）與執行引擎（`engines/{native,vulkan,amd-rdna3,cuda}`） |
| **L07** | [runtime](../../runtime/README.md) | 中立 `core`、無廠商 `session`、`assembly`（外掛載入與快速分派）及純 C17 `client/` |
| **L08** | [transport](../../transport/README.md) | 純 IPC 與遠端傳輸（`shm`、`cdev`、`vfio-user`，按 `client/` 與 `worker/` 拆分） |
| **L09** | [adapters](../../adapters/README.md) | 純 C17 生態前端（`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`、`ggml`） |
| **L10** | [services](../../services/README.md) | 長生命週期常駐服務（`metafluxd`、`metaflux-kvd`、`metaflux-vfio-userd`，禁止直連 `L06`/`L09`） |

## 效能實測

**測試平台** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| 工作負載 | 測試條件 | 實測結果 |
| --- | --- | --- |
| Qwen2.5-7B | 單一 RAG 請求，使用 Qwen2.5-0.5B 進行推測解碼 | `54.35 tok/s` |
| Qwen2.5-7B | 64 個並行請求的總吞吐量 | `388.82 tok/s` |
| ResNet-50 | 4 層 3×3 FP16 卷積總耗時 | `2.843 ms` |
| 32 GiB · NVMe | 獨立執行，第 3 次讀取 | `7.791 GB/s` |
| 80 GiB · NVMe | 冷載入 | `6.06 GB/s` |
| 80 GiB · NVMe | 第 3 次讀取 | `7.206 GB/s` |

儲存吞吐量以工作負載處理的資料量計算，壓縮會影響磁碟實際讀取量。單一請求與多路並行的生成速率來自不同測試設定。詳見[模型推論紀錄](../architecture/module-capabilities.md)與[運算核心及分層儲存報告](../performance/2026-12-10-kv-nvme-e2e-serving.md)。

## 里程碑與迭代進度

目前著重於 **M4 的 PyTorch 相容性**與 **M5 的單機吞吐量最佳化**。Batch 221 已完成驗證，下一輪為 Batch 222。下表列出[發展藍圖](../roadmap.md)中的各階段進度，版本號代表[目標版本](../release-versioning.md)。

| 里程碑 | 版本線 | 核心目標與交付物 | 目前狀態 | 適配進度 |
| --- | --- | --- | --- | --- |
| **M1 — 基礎底座與核心 ABI** | `v0.1.0` | 版本化 `L00` C ABI、純 C17 CUDA/cuBLAS/NVML 提供者、CPU Kernel IR `interpreter`/`jit`/`aot`、`metafluxd` memfd 傳輸、`nixos`/`deb`/`rpm`/`tar` 發行打包 | **已完成** | `100%` — `libcuda.so.1` 純 C17 閉包與 `v0.1.0` 底座已驗證 |
| **M2 — 傳輸、核心模組與生命週期** | `v0.1.1` – `v0.1.2` | 本機 `cdev` 與客端 `vfio-user` 傳輸、generation/epoch 生命週期模型、Ring-0 `cdev`/`vpci`/`vroot` 核心模組 | **基本完成** | `90%` — 生命週期模型與本機傳輸已驗證 · `metaflux-vfio-userd` 生產裝配持續推進 |
| **M3 — Vulkan 執行與 11 層架構收斂** | `v0.1.3` | 嚴格 11 層單向 DAG `L00 → L10`、雙層自描述外掛 ABI `mf_backend_api_v1`、MLIR → SPIR-V 1.6 零溢位編譯器、`L02 os/` 與 `L03 hal/` 拆分 | **已完成** | `100%` — `check-component-graph` `3/3`、`metafluxd` 零靜態 Vulkan/HSA 依賴、`249` 個零溢位 SPIR-V 核心 |
| **M4 — Stock PyTorch CUDA-on-Vulkan 端到端** | `v0.1.4` | 未改版 Stock PyTorch `2.11.0+cu126` 推論與訓練：eager、CUDA Graph、Transformer、GPT-2/Llama、AMP FP16/BF16、SDPA/GQA、直接 CoopMat Conv2D | **進行中** | `85%` — `19/19` E2E 測試零 CPU fallback、SyncVal `3/3` 含 Conv2D、CUDA `161/200` 與 NVML `50/131` 符號 · `cuDNN`/Inductor/長尾 stub 開放 |
| **M5 — 單機吞吐量最佳化與三層 NVMe 引擎** | `v0.1.5` | AMD RDNA3 `gfx1103` 與 Vulkan-Uni 吞吐量最佳化、速率優先 `L1 ↔ L2 ↔ NVMe` `io_uring` 分層引擎、平行編解碼/驅逐、統一 `./scripts/metaflux` CLI | **進行中** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`、`80 GiB` Pass 2–3 `7.19–7.21 GB/s`、`Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`、CLI `39/39` 測試 · 下一步 Batch 222 `#244..#249` 與 `soak` |
| **M6 — 長穩、打包矩陣與發布就緒** | `v0.1.6` / `v0.1.8` | 全量 19 負載 SyncVal、4–24 小時混合 `soak` 與 pSLC fold 抖動韌性、可重現打包/VM 矩陣、30B+ MoE 長期服務 | **規劃中** | `20%` — `soak` CLI 與打包管線已就緒 · `v0.1.8` 需全量就緒與人工顯式簽核後進入 |
| **M7 — 多廠商與異質算力擴展** | `v0.1.9+` / `v0.2` | AMD 獨顯與 Intel/NVIDIA 實體 Vulkan 矩陣、基於穩定 C ABI 的 ARM/RISC-V/FPGA/NPU HAL 外掛與更廣生態前端 | **規劃中** | `10%` — 外掛 ABI 與中立 `L00–L07` 邊界已凍結 · 跨廠商實體矩陣開放 |

## 開發與貢獻

如果 MetaFlux Core 對你有幫助，歡迎在 GitHub 上為專案加顆星（Star）。也歡迎提交 Pull Request，修正問題、新增功能或改善文件。

提交變更時，請列出受影響的執行路徑、重現步驟與測試結果。若涉及效能，請附上硬體、驅動程式、輸入規模及相同環境下的基準數據。

[原始碼結構](../architecture/repo-layout.md) · [外掛介面](../architecture/plugin-architecture.md) · [測試指南](../../tests/README.md) · [開發工具](../../tools/README.md)

[發展藍圖](../roadmap.md) · [封裝與部署](../../packaging/README.md) · [版本管理](../release-versioning.md) · [研究資料](../../references/README.md)

## 開源專案致謝

以下專案為 MetaFlux Core 提供了開發工具、相容性測試對象與演算法設計參考。

| 專案 | 定位與參考內容 |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | 高效 Multi-head Latent Attention（MLA）解碼與分頁 KV Cache 核心設計參考 |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | 稀疏注意力（MSA2）與非同步 4 KiB NVMe 分層 KV Cache 軟硬體協同設計參考 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | 訪存感知分塊精確注意力演算法參考 |
| [PyTorch](https://github.com/pytorch/pytorch) | 主要運算與 CUDA 相容目標生態（`2.11.0+cu126`） |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | 推論前端、跨平台張量執行階段與量化生態參考 |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | 編譯器基礎設施、MLIR 方言體系與 CPU 程式碼產生工具鏈 |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | 可攜式 GPU 運算標頭檔、驗證工具與 SPIR-V 生態 |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | 開源 Vulkan 驅動程式（`gfx1103` / PHOENIX）與分層驅動架構先例 |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | 可重現建置環境與固定工具鏈封裝 |

## 授權條款

MetaFlux Core 採用 [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE)。另有授權聲明的內容適用各自的條款。

本專案公開原始碼。授權條款第 2 條依行為界定排除對象。未被排除的使用者可依授權條款使用、修改、再散布及銷售本著作。

## 致謝

本專案由 **Funcity Mushroom Robot Team** 出品。

特別感謝我的主管，讓我能用 20% 的工作時間探索自己的想法，也為 MetaFlux Core 專案提供了研發經費。

同時感謝 Google DeepMind、DeepSeek、MiniMax 與 Z.ai 提供的技術支援。

## 聯絡方式

如果你對 MetaFlux Core 有任何疑問或建議，歡迎來信至 <siliconwanderer@icloud.com>。

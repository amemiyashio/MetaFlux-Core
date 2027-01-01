# MetaFlux Core

[English](../../README.md) | **简体中文** | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [Español](README.es.md) | [Русский](README.ru.md)

> **通用算力兼容与执行底座**\
> 以稳定的 C ABI 支持应用跨硬件平台运行，面向单机高吞吐与三级存储超卖（`L1 ↔ L2 ↔ NVMe`）。

[v0.1.0](../../VERSION) · [快速上手](#快速上手) · [执行路径与兼容性](#执行路径与兼容性) · [系统架构](#系统架构) · [性能实测](#性能实测) · [里程碑](#里程碑与迭代进度) · [文档索引](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core 面向**跨厂商、跨架构的多设备异构计算**。它将应用接口与硬件后端解耦，让 PyTorch、`llama.cpp` 等应用沿用现有的 CUDA 或 `ggml` 接口。目标是让同一套应用代码以尽可能低的运行时开销，在 CPU、集成 GPU 和独立 GPU 上执行受支持的算子。

原生执行引擎通过稳定的 C ABI 动态加载多个硬件插件，统一枚举各插件提供的设备。[多设备集成测试](../../tests/architecture/session_native_exec.cpp)在同一会话中分别向 CPU 和 AMD RDNA 3 GPU 提交计算，并校验两端的结果。Vulkan-Uni 也已在 Radeon 780M 上通过实机验证。[插件接口](../architecture/plugin-architecture.md)为 ARM64、RISC-V、FPGA 和 NPU 预留了扩展空间。

当模型权重和 KV 缓存超出 GPU 可用内存时，存储引擎会在 **GPU 缓冲池、主机内存和 NVMe** 之间按需迁移和预取数据。这样的分层设计旨在充分利用算力和各级存储带宽，尽可能提高端到端吞吐量。

## 快速上手

以下步骤适用于 x86-64 Linux。请先安装 Nix，启用 `nix-command` 和 `flakes`，然后在仓库根目录打开开发环境。

```sh
nix develop .
```

进入开发环境后，构建兼容库并运行测试。

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

构建产物位于 `tmp/build/provider/`。请确认 CTest 找到了测试并输出 `100% tests passed`。这组测试检查库加载、符号导出和部分 CUDA API 的行为。要确认计算是否在 GPU 上执行，还需运行对应后端的测试。

## 执行路径与兼容性

| 应用入口 | 调用方式 | 已验证的范围 |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | CUDA 适配层通过进程间通信把请求交给 `metafluxd`，由运行时选择后端。 | 原版 PyTorch `2.11.0+cu126` 在 Vulkan 上通过了 19 项端到端测试，覆盖推理和训练。 |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml` 在应用进程内调用 AMD 或 Vulkan 后端，无需启动 `metafluxd`。 | 已在 Radeon 780M 上验证 Qwen2.5 推理。GPU 执行支持取决于算子、张量形状、数据类型和内存布局。 |

按符号清单统计，[CUDA Driver](../../adapters/cuda/driver/symbols.def) 的 200 个接口中已实现 161 个，[NVML](../../adapters/cuda/nvml/symbols.def) 的 131 个接口中已实现 50 个，其余为占位实现。项目尚未完整支持 cuDNN、Triton 和 `torch.compile`（Inductor）。[查看兼容性说明](../architecture/module-capabilities.md)

## 系统架构

![MetaFlux Core 系统架构图，展示 CUDA 托管与 ggml 直连两条路径、计算引擎、硬件插件和分层存储](../architecture/metaflux-core.png)

图中的箭头表示运行时调用方向。`L00` 到 `L10` 对应源码分层，存储引擎中的 `L1`、`L2`、`L3` 分别指 GPU 缓冲池、主机内存和 NVMe。

运行时通过版本化 C ABI 加载硬件插件。编译器将支持的 PTX 转换为 Kernel IR，再为 CPU 或 Vulkan 生成代码。执行引擎与硬件插件可以分别扩展。

| 层级 | 目录 | 核心职责 |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | 跨边界版本化 C ABI（`hal`、`operator`、`storage`、`protocol`、`shared`、`driver/linux`），`Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Ring-0 宿主内核模块与虚拟 PCI/vroot 模型（`kernel/linux/{cdev,vpci,vroot,tests}`） |
| **L02** | [os](../../os/README.md) | 纯 C17 `libc`-only 宿主原语（`metaflux/os/{async_io,privilege}.h`，`os/linux/{privilege,uring}`） |
| **L03** | [hal](../../hal/README.md) | 硬件平台插件（`cpu`、`gpu/amd-kfd`、`gpu/vulkan`、`power/amd`）与纯 C17 `hal/binding` |
| **L04** | [storage](../../storage/README.md) | 分层内存与 NVMe 引擎（`blockio`、`kvstore/{pager,sparse,moe}`、多 ISA `tiering` 编解码与驱逐） |
| **L05** | [compiler](../../compiler/README.md) | PTX 前端、Kernel IR（`ir`）、持久化缓存及 CPU / Vulkan SPIR-V 目标代码生成 |
| **L06** | [compute](../../compute/README.md) | 数学规划（`core`）、算子库（`kernels/*`）与执行引擎（`engines/{native,vulkan,amd-rdna3,cuda}`） |
| **L07** | [runtime](../../runtime/README.md) | 中立 `core`、无厂商 `session`、`assembly`（插件加载与快速分派）及纯 C17 `client/` |
| **L08** | [transport](../../transport/README.md) | 纯 IPC 与远端传输（`shm`、`cdev`、`vfio-user`，按 `client/` 与 `worker/` 拆分） |
| **L09** | [adapters](../../adapters/README.md) | 纯 C17 生态前端（`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`、`ggml`） |
| **L10** | [services](../../services/README.md) | 长生命周期守护进程（`metafluxd`、`metaflux-kvd`、`metaflux-vfio-userd`，禁止直连 `L06`/`L09`） |

## 性能实测

**测试平台** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| 工作负载 | 测试条件 | 实测结果 |
| --- | --- | --- |
| Qwen2.5-7B | 单路 RAG 请求，使用 Qwen2.5-0.5B 投机解码 | `54.35 tok/s` |
| Qwen2.5-7B | 64 路并发，所有请求合计 | `388.82 tok/s` |
| ResNet-50 | 4 层 3×3 FP16 卷积耗时之和 | `2.843 ms` |
| 32 GiB · NVMe | 独立运行，第 3 遍读取 | `7.791 GB/s` |
| 80 GiB · NVMe | 冷加载 | `6.06 GB/s` |
| 80 GiB · NVMe | 第 3 遍读取 | `7.206 GB/s` |

存储吞吐量按工作负载处理的数据量计算，压缩会影响实际读盘量。单路生成速度与多路总吞吐量采用不同测试配置。详见 [模型推理记录](../architecture/module-capabilities.md) 和 [算子与分层存储报告](../performance/2026-12-10-kv-nvme-e2e-serving.md)。

## 里程碑与迭代进度

当前重点是 **M4 的 PyTorch 兼容性**和 **M5 的单机吞吐量优化**。Batch 221 已完成验证，下一轮为 Batch 222。下表列出[路线图](../roadmap.md)中的各阶段进度，版本号表示[目标版本](../release-versioning.md)。

| 里程碑 | 版本线 | 核心目标与交付物 | 当前状态 | 适配进度 |
| --- | --- | --- | --- | --- |
| **M1 — 基础底座与核心 ABI** | `v0.1.0` | 版本化 `L00` C ABI、纯 C17 CUDA/cuBLAS/NVML 提供者、CPU Kernel IR `interpreter`/`jit`/`aot`、`metafluxd` memfd 传输、`nixos`/`deb`/`rpm`/`tar` 发行打包 | **已完成** | `100%` — `libcuda.so.1` 纯 C17 闭包与 `v0.1.0` 底座已验证 |
| **M2 — 传输、内核模块与生命周期** | `v0.1.1` – `v0.1.2` | 本地 `cdev` 与客端 `vfio-user` 传输、generation/epoch 生命周期模型、Ring-0 `cdev`/`vpci`/`vroot` 内核模块 | **基本完成** | `90%` — 生命周期模型与本地传输已验证 · `metaflux-vfio-userd` 生产装配持续推进 |
| **M3 — Vulkan 执行与 11 层架构收敛** | `v0.1.3` | 严格 11 层单向 DAG `L00 → L10`、双层自描述插件 ABI `mf_backend_api_v1`、MLIR → SPIR-V 1.6 零溢出编译器、`L02 os/` 与 `L03 hal/` 拆分 | **已完成** | `100%` — `check-component-graph` `3/3`、`metafluxd` 零静态 Vulkan/HSA 依赖、`249` 个零溢出 SPIR-V 核 |
| **M4 — Stock PyTorch CUDA-on-Vulkan 端到端** | `v0.1.4` | 未改版 Stock PyTorch `2.11.0+cu126` 推理与训练：eager、CUDA Graph、Transformer、GPT-2/Llama、AMP FP16/BF16、SDPA/GQA、直接 CoopMat Conv2D | **进行中** | `85%` — `19/19` E2E 测试零 CPU fallback、SyncVal `3/3` 含 Conv2D、CUDA `161/200` 与 NVML `50/131` 符号 · `cuDNN`/Inductor/长尾 stub 开放 |
| **M5 — 单机吞吐量优化与三级 NVMe 引擎** | `v0.1.5` | AMD RDNA3 `gfx1103` 与 Vulkan-Uni 吞吐量优化、速率优先 `L1 ↔ L2 ↔ NVMe` `io_uring` 分层引擎、并行编解码/驱逐、统一 `./scripts/metaflux` CLI | **进行中** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`、`80 GiB` Pass 2–3 `7.19–7.21 GB/s`、`Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`、CLI `39/39` 测试 · 下一步 Batch 222 `#244..#249` 与 `soak` |
| **M6 — 长稳、打包矩阵与发布就绪** | `v0.1.6` / `v0.1.8` | 全量 19 负载 SyncVal、4–24 小时混合 `soak` 与 pSLC fold 抖动韧性、可复现打包/VM 矩阵、30B+ MoE 长期服务 | **规划中** | `20%` — `soak` CLI 与打包流水线已就绪 · `v0.1.8` 需全量就绪与人工显式签核后进入 |
| **M7 — 多厂商与异构算力扩展** | `v0.1.9+` / `v0.2` | AMD 独显与 Intel/NVIDIA 物理 Vulkan 矩阵、基于稳定 C ABI 的 ARM/RISC-V/FPGA/NPU HAL 插件与更广生态前端 | **规划中** | `10%` — 插件 ABI 与中立 `L00–L07` 边界已冻结 · 跨厂商物理矩阵开放 |

## 开发与贡献

如果 MetaFlux Core 对你有帮助，欢迎在 GitHub 上给项目点个 Star。也欢迎提交 Pull Request，修复问题、添加功能或改进文档。

提交变更时，请说明受影响的执行路径、复现步骤和测试结果。涉及性能时，请附上硬件、驱动、输入规模和同一环境下的基线数据。

[源码布局](../architecture/repo-layout.md) · [插件接口](../architecture/plugin-architecture.md) · [测试指南](../../tests/README.md) · [开发工具](../../tools/README.md)

[路线图](../roadmap.md) · [打包与部署](../../packaging/README.md) · [版本规则](../release-versioning.md) · [研究资料](../../references/README.md)

## 开源项目鸣谢

以下项目为 MetaFlux Core 提供了开发工具、兼容性测试对象和算法设计参考。

| 项目 | 定位与参考内容 |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | 高效 Multi-head Latent Attention（MLA）解码与分页 KV Cache 内核设计参考 |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | 稀疏注意力（MSA2）与异步 4 KiB NVMe 分层 KV Cache 软硬件协同设计参考 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | 访存感知分块精确注意力算法参考 |
| [PyTorch](https://github.com/pytorch/pytorch) | 主要计算与 CUDA 兼容目标生态（`2.11.0+cu126`） |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | 推理前端、跨平台张量运行时与量化生态参考 |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | 编译器基础设施、MLIR 方言体系与 CPU 代码生成工具链 |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | 可移植 GPU 计算头文件、验证工具与 SPIR-V 生态 |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | 开源 Vulkan 驱动（`gfx1103` / PHOENIX）及分层驱动架构先例 |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | 可复现构建环境与固定工具链封装 |

## 许可证

MetaFlux Core 采用 [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE)。另有许可声明的内容适用各自的条款。

本项目公开源代码。许可证第 2 条按行为界定排除对象。未被排除的用户可依照许可条款使用、修改、再分发和销售本作品。

## 致谢

本项目由 **Funcity Mushroom Robot Team** 出品。

特别感谢我的主管，支持我拿出 20% 的工作时间探索自己的想法，也为 MetaFlux Core 项目提供了研发经费。

同时感谢 Google DeepMind、DeepSeek、MiniMax 和 Z.ai 提供的技术支持。

## 联系方式

如果你对 MetaFlux Core 有疑问或建议，欢迎发邮件至 <siliconwanderer@icloud.com>。

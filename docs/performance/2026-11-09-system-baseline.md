# 当前系统综合实测 · 2026-11-09

本报告是当前系统的实测基线，覆盖真实模型推理、W4 GEMM 与内存操作。运行时生产源码未改动；原性能目标及历史失败保持原状态。

## 环境与可复现输入

- 源码基线：`bb0123488a0b10fb52cfdc7f37153c7cdbde23d3`；Release / ThinLTO，固定 Nix rocm 工具链。
- CPU：AMD Ryzen 7 H 255 w/ Radeon 780M Graphics；有效逻辑 CPU 数 16；推理线程数固定为 8。
- GPU：Radeon 780M / gfx1103；直接 KFD 路径。系统驱动、内存、温度/功耗快照见 machine-before/after。未调整系统功耗、频率或内核。
- 模型：Qwen2.5-7B-Instruct Q4_K_M，两片 GGUF；完整模型和二进制 SHA-256 见 input-identities.json。
- 客户端：固定 llama.cpp b29c606e；使用前次交付归档中的客户端包并逐文件校验。MetaFlux 模块、算子测试和微基准由当前源码重新构建。
- 本轮测试范围是 ggml 直连路线与 KFD 微基准；不涵盖 CUDA 服务链、Vulkan、VFIO/Guest、训练或全部框架。

## 模型推理结果

同一提示词：`Explain how rotary position embeddings work in a transformer.` 固定 seed=42、temperature=0、context=512、生成 128 tokens、ignore-eos、no-repack。CPU 使用 device=none / ngl=0；MetaFlux 使用 MetaFlux0 / ngl=28 / W4。

每个后端先执行一轮不计分预热，再运行三轮独立进程；轮次交替 CPU/MetaFlux 顺序。计分阶段关闭逐算子路由追踪。使用客户端原始生成 token 数与毫秒计时计算 decode，而不是从四舍五入的 UI 数字反推。

| 后端 | 计分轮数 | decode 中位数（token/s） | decode 范围 | prompt 中位数（token/s） | 整个进程中位耗时（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 3 | 5.900 | 5.757–5.920 | 7.2 | 29.14 |
| MetaFlux | 3 | 10.169 | 10.131–10.174 | 40.9 | 41.16 |

MetaFlux / CPU 的 decode 中位数比值为 **1.723×**。这是三轮观测，未计算置信区间，也不构成正式性能晋级。

MetaFlux 每次新进程权重打包中位数为 **23.967 秒**。生成阶段的加速应与启动/打包成本分开看；短请求可能仍有更长总耗时。

进程总耗时包括模型加载、打包、内部预热、prompt、decode 和退出。文件缓存未强制清空，故它不是严格磁盘冷启动或首 token 延迟；本轮也未测常驻服务的跨请求打包复用。

| 轮次 | 后端 | 实际 token 数 | decode ms | token/s | 进程秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | cpu | 128 | 22233.393 | 5.757 | 30.947 |
| 1 | metaflux | 128 | 12634.695 | 10.131 | 42.351 |
| 2 | metaflux | 128 | 12581.325 | 10.174 | 41.164 |
| 2 | cpu | 128 | 21620.202 | 5.920 | 29.144 |
| 3 | cpu | 128 | 21693.138 | 5.900 | 28.814 |
| 3 | metaflux | 128 | 12586.871 | 10.169 | 38.681 |

## W4 GEMM 微基准

这是独立的 `gemm_wmma_w4a16.cl`：FP16 激活 × signed INT4 权重，F32 输出。它与模型使用的 group32 打包/dispatch 路线分别计量。每种矩阵先检查 66 个输出点（包含边界点），相对误差阈值 1e-3，再预热 5 次、计时 20 次。不是全矩阵逐元素校验。

| M × N × K | 报告 p50（ms） | 报告吞吐（TFLOP/s） | 抽样最大相对误差 |
| --- | ---: | ---: | ---: |
| 8192 × 8192 × 8192 | 101.828 | 10.798 | 0 |
| 4096 × 4096 × 4096 | 13.890 | 9.895 | 0 |
| 8192 × 4096 × 4096 | 27.012 | 10.176 | 0 |
| 4096 × 11008 × 4096 | 36.875 | 10.017 | 0 |
| 4096 × 4096 × 11008 | 31.174 | 11.848 | 0 |

基准原始 stdout 保留其统计输出；该可执行程序未导出全部 20 个原始计时值。其标为 p95 的值实际取排序最后一项，本报告不将该值当作可靠 p95。基准根据矩阵/分块公式打印的“DRAM Bandwidth”是流量估算，不是物理 DRAM 计数器，本报告不采用它作为带宽成绩。

## 内存操作带宽

每个配置一次预热、20 个原始计时样本。read 带全量位置相关 fingerprint；copy/triad 在计时后校验输出 fingerprint。时间包含 GPU 提交/等待；CPU read 是单线程校验读取，带计算开销，不代表 CPU memcpy 极限。

GB/s 使用十进制单位：read=单输入字节数，copy=读+写两倍，triad=两读一写三倍，除以样本耗时中位数。1 MiB 是每个数组大小，多个数组的总工作集更大；这里称小工作集，不凭尺寸宣称 L2 全驻留。64 MiB 为大工作集，亦未使用硬件计数器归因物理 DRAM。

| 执行端 | 内存池 | 每数组大小 | 操作 | 有效样本 | 中位延迟（µs） | 有效带宽（GB/s） |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| cpu | host | 1 MiB | read | 20 | 372.807 | 2.813 |
| gpu | shared-host | 1 MiB | read | 20 | 67.675 | 15.494 |
| gpu | shared-host | 1 MiB | copy | 20 | 121.103 | 17.317 |
| gpu | shared-host | 1 MiB | triad | 20 | 154.347 | 20.381 |
| gpu | coarse | 1 MiB | read | 20 | 66.488 | 15.771 |
| gpu | coarse | 1 MiB | copy | 20 | 100.326 | 20.903 |
| gpu | coarse | 1 MiB | triad | 20 | 111.605 | 28.186 |
| cpu | host | 64 MiB | read | 20 | 22971.527 | 2.921 |
| gpu | shared-host | 64 MiB | read | 20 | 2624.487 | 25.570 |
| gpu | shared-host | 64 MiB | copy | 20 | 1864.627 | 71.981 |
| gpu | shared-host | 64 MiB | triad | 20 | 2558.595 | 78.686 |
| gpu | coarse | 64 MiB | read | 20 | 2680.885 | 25.032 |
| gpu | coarse | 64 MiB | copy | 20 | 1828.418 | 73.406 |
| gpu | coarse | 64 MiB | triad | 20 | 2550.287 | 78.943 |

## 正确性、稳定性与限制

- 共执行 26 个测试进程；失败/跳过项：无。
- ggml norm/mul/add 与 W4 路由回归、边界/缩放用例的原始结果分别保存在 operator-parity、w4-route-parity 日志。
- 每个进程使用既有 GPU observer 记录 reset flags、KFD 上下文和子进程清理，所有健康状态见 commands.json。GPU 工作串行并持有仓库共享设备锁。
- 真实生成文本保留在 inference-*.stdout；本轮未跑完整 8704-token perplexity/质量语料，所以文本可读和算子校验不等于模型质量等价证明。
- 运行于当前桌面主机，非隔离实验室环境；保留系统负载与内存快照。没有把小工作集、估算流量或微基准 TFLOPS 换算成整模型性能。
- 原来的 >50 token/s 目标、20 对正式性能对比和固定质量约束保持原验收口径。本报告不替代这些资格。

## 结果判断

生成阶段确有加速，但“生成吞吐更高”和“整个短请求更快”在本次测量中是两个不同结论。
新进程打包是已直接测出的显著开销，适合优先验证常驻模型复用后的请求时延收益。
本轮只测新进程，没有把常驻复用收益计入成绩。

独立 W4 GEMM 吞吐与整模型 decode 属于不同路径和工作负载，二者的差距尚未通过
逐算子/调度/内存流量分析归因。正式 >50 token/s 目标仍未达到，后续优化应在本轮
原始数据基础上做定位，而非根据微基准峰值推算整模型速度。

## 原始证据与复现

[结构化结果与文件哈希](../../tmp/bench/20261109-system-baseline/results.json)、[全部命令及退出状态](../../tmp/bench/20261109-system-baseline/commands.json)、[测量脚本](../../tmp/bench/20261109-system-baseline/measure.py)、[输入身份](../../tmp/bench/20261109-system-baseline/input-identities.json)、[主机快照](../../tmp/bench/20261109-system-baseline/machine-before.json)。

上述本机证据保存在忽略目录 tmp/bench/20261109-system-baseline；不随 Git 拉取传播。客户端、MetaFlux 模块、微基准二进制与 HSACO 已复制到该目录的 inputs，工作树清理后仍保留。复现实验应使用新的输出目录，并通过仓库 Nix/任务入口，保留相同参数和原始输出。首次构建因仅提取公共头文件而缺少 ggml-quants.h；补齐同一固定版本完整源包后构建通过，失败日志亦保留，生产源码未修改。

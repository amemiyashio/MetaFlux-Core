# 模块分层与职责命名

| 字段 | 内容 |
| --- | --- |
| 状态 | 职责设计；源码目录与构建名称已迁移，正式验收以 Goal 为准 |
| 范围 | 职责边界、模块名称、依赖关系、部署方式和迁移映射 |
| 产品状态来源 | `agent/repo-goal.json` 与现有任务生命周期 |

本设计采用用户选择的职责命名：`adapters`、`compiler`、`compute`、
`execution`、`transports`、`services`。`contracts` 与 `runtime` 保留各自的
接口和协调职责。源码位置见[当前目录图](repo-layout.md)。下文的完整计算
路径仍表达最终职责；目录搬迁与硬件复用、算子贯通分别验收。

## 模块边界

| 模块 | 职责 | 输出 |
| --- | --- | --- |
| `adapters` 应用适配 | CUDA、cuBLAS、NVML、ggml 的 ABI、对象和语义转换；识别应用张量、布局和别名约束 | 中立算子请求、编译输入、资源与管理请求 |
| `runtime` 执行协调 | 上下文、资源引用、流顺序、依赖、能力匹配和设备放置；客户端快路径 | 已绑定执行环境的算子、kernel、copy 与同步请求 |
| `compiler` 编译系统 | 前端解析、规范 IR、验证、变换、目标生成、产物身份和缓存兼容规则 | 可执行产物或识别出的算子调用 |
| `compute` 算子计算 | 真实算子算法、数值策略、权重表示与打包、分块、归约、融合和数学 kernel | kernel、资源引用、启动参数与依赖 |
| `execution` 硬件执行 | 设备、内存、代码模块、队列、事件、提交、完成和底层资源回收 | 操作系统及硬件上的执行操作 |
| `transports` 传输 | 连接、映射、通知、队列接入及控制消息编码 | 保持计算语义的请求和完成记录 |
| `services` 服务宿主 | 注册、策略、generation、租约、会话、worker 和编译任务的进程级协调 | 授权后的执行环境和控制结果 |
| `contracts` 接口契约 | 中立记录、C ABI、编码协议、共享布局和 Linux UAPI | 各边界共同依赖的版本化定义 |

`compute` 决定如何计算，`execution` 决定如何在设备上执行。权重的数学
表示和打包由 `compute` 拥有；物理分配和映射由 `execution` 拥有；资源
可见性、引用与失效由 `runtime` 和服务生命周期协调。后端能力是设备事实，
算子选择结合请求和这些能力；模型名称不进入底层驱动。

## 计算路径

```mermaid
flowchart TB
    APP[应用与框架] --> AD[adapters：生态语义转换]
    AD --> RT[runtime：请求、资源与执行计划]
    RT -->|已知算子| CO[compute：算法、布局、融合]
    RT -->|通用 kernel / 图变换| IR[compiler：IR 验证与优化]
    IR -->|识别出的计算| CO
    IR --> CG[compiler targets：目标代码生成]
    CG --> ART[产物缓存 / AOT]
    ART --> EX[execution：模块、内存、队列与提交]
    CO --> EX
    RT -->|copy / 同步| EX
    EX --> CPU[CPU / OS 线程与内存]
    EX --> VK[Vulkan / ICD]
    EX --> AMD[AMD KFD / HSA / AQL]
```

已知算子直接选择已有实现。编译器可以把识别出的算子交给 `compute`，
或为通用 kernel 生成目标代码。解释执行保留在 CPU 执行器中。
算子执行入口的成功状态对应实际计算和它声明的完成语义；规划入口返回
规划结果，参数检查通过与设备完成分别表达。

## 目标目录

```text
contracts/                    # ABI、协议、共享布局、UAPI、算子描述符
adapters/
  cuda/
    driver/                   # CUDA Driver API
    cublas/                   # cuBLAS / cuBLASLt
    nvml/                     # NVML
    passthrough/              # 厂商库调用适配
  ggml/                       # ggml ABI；固定 llama.cpp 客户端集成
runtime/
  client/                     # 应用侧队列与控制接入
  core/                       # 中立注册、资源与生命周期机制
  execution/                  # C17 backend binding、generation、提交与等待顺序
compiler/
  core/                       # 规范 IR、验证、变换和产物身份
  frontends/ptx/              # PTX 到中立 IR
  targets/cpu/                # MLIR / LLVM / ELF
  targets/vulkan/             # MLIR / SPIR-V
compute/
  core/                       # 算子注册、选择及通用规划
  hal/                        # MMA、向量搬运和跨 lane 计算微原语
  targets/cpu/                # CPU 算子实现
  targets/amd/rdna3/          # RDNA3 算法、打包及数学 kernel
execution/
  cpu/                        # 解释器、本机代码执行与 CPU 资源
  vulkan/                     # pipeline、buffer、queue 与完成
  amd/kfd/                    # KFD/HSA 资源、代码对象与 AQL
  passthrough/                # 已有厂商执行透传组件
transports/
  memfd/                      # client / worker
  cdev/                       # client / worker
  vfio-user/                  # guest / server / live
services/
  metafluxd/                  # 控制权威及可内嵌的执行 worker
  metaflux-vfio-userd/         # 虚机执行宿主
linux-kernel-drivers/         # Linux Kbuild 模块，保留独立构建边界
```

这是源码职责树。新增编译目标、GPU 架构或
算子实现按实际工作引入。`plugins` 的现有职责分别归入 `adapters` 和
`execution`，编译器实现集中到 `compiler`。RDNA3 表示计算架构，KFD 表示
硬件访问机制，分别归属 `compute/targets/amd/rdna3` 与 `execution/amd/kfd`。

## 原路径到职责模块的迁移映射

| 当前实现 | 目标归属 |
| --- | --- |
| `plugins/compat/cuda/abi/driver/` | `adapters/cuda/driver/` |
| `plugins/compat/cuda/libraries/cublas/` | `adapters/cuda/cublas/` |
| `plugins/compat/cuda/management/nvml/` | `adapters/cuda/nvml/` |
| `plugins/compat/cuda/passthrough/` | `adapters/cuda/passthrough/` |
| `plugins/compat/llama_cpp/` 的 ggml 适配和客户端集成 | `adapters/ggml/` |
| ggml 实现中的通用权重打包、算法选择与算子分派 | `compute/targets/amd/rdna3/` |
| `plugins/compat/cuda/compiler/ptx/` | `compiler/frontends/ptx/` |
| `plugins/backend/cpu/compiler/` | `compiler/targets/cpu/` |
| `plugins/backend/vulkan/compiler/` | `compiler/targets/vulkan/` |
| `operators/core/`、`operators/hal/`、CPU targets | 对应的 `compute/core/`、`compute/hal/`、`compute/targets/cpu/` |
| `operators/targets/amd_rdna3/` | `compute/targets/amd/rdna3/`，用真实执行实现替换占位成功行为 |
| AMD backend 中的数学 `.cl` kernel | `compute/targets/amd/rdna3/`，按算子组织 |
| `plugins/backend/amd/direct/rdna3/` 中设备、内存、队列与代码对象 | `execution/amd/kfd/` |
| CUDA Driver 目录中的 `kfd_driver_bridge.c/.h` | `execution/amd/kfd/` |
| `plugins/backend/cpu/runtime/` | `execution/cpu/` |
| `plugins/backend/vulkan/runtime/` | `execution/vulkan/` |
| `plugins/backend/gpu/` 的已有透传骨架 | `execution/passthrough/`，保留原实现成熟度 |
| daemon 中的算子识别、布局与 kernel 参数组装 | 按职责移交 `compiler` 或 `compute`；服务保留会话与调用协调 |

目标位置依据源文件职责拆分，同一旧目录可以分流到多个模块。
当前 [ggml 构建](../../adapters/ggml/CMakeLists.txt)将打包、W4/W8
GEMM/GEMV/Split-K、norm、RoPE 和 attention 参数交给
[C17 compute dispatch](../../compute/targets/amd/rdna3/dispatch/CMakeLists.txt)；
ggml 的进程内路线通过中立 compute 调用进入该实现。CUDA provider 通过
客户端队列、transport 和 worker 执行，资源与复制也遵循同一条路径。
provider 中原有的本地 KFD 内存副本和按符号名称选择数学 kernel 的旁路已移除，
避免复制与执行使用不同的资源所有者。execution bridge 与 C++ KFD Session 复用
[C17 执行核心](../../execution/amd/kfd/core/CMakeLists.txt)的设备发现、分配、
代码对象、AQL 预留及 signal 等待机制，各调用方保留自己的资源所有权。

服务通过 [RDNA3 worker](../../compute/targets/amd/rdna3/worker/CMakeLists.txt)
执行现有目标算子，通过 [Vulkan worker](../../execution/vulkan/worker/CMakeLists.txt)
消费编译器产生的中立 VulkanProgram。服务只做请求、会话和模块协调。KFD Session 拥有 pin、暂存、队列、代码模块
引用和超时后延迟回收；Vulkan launch 拥有对应的设备、模块和暂存资源。
`runtime/execution` 校验借用 binding 的 generation，并负责提交、等待和完成记账。
execution 通过 backend C ABI 提供设备机制，不反向链接 runtime。

编译器对已验证 IR 的完整数据流识别 AddU32，输出中立语义记录；名称相似、
不同运算、地址步长或分支条件均不作为替代依据。启动范围、别名或可写性不符合
该计算实现时，保留通用 kernel 路径；已提交的原生执行失败直接上报。
CPU 解释器、JIT 和 AOT 仍由各自真实执行路径承担。

既有 C++ 注册器可接收相同的 compute context：已实现的 W4 描述符调用真实
打包矩阵计算，成功对应数值输出与完成。当前支持范围是 F32 输入/输出、
offset-binary I4 权重、group32、规定的紧凑行主序形状及对齐；其余模式返回
Unsupported。规划接口保留独立语义，参数检查通过不计为计算完成。
这些是源码边界，正式通过记录仍由 Goal 的验收结果决定。

```mermaid
flowchart LR
    GG[adapters/ggml] --> CC[compute core：中立 C17 调用]
    CU[adapters/cuda] --> CL[runtime client / transport]
    CL --> SV[services/metafluxd：请求协调]
    SV --> IR[compiler：验证 IR]
    IR -->|语义证明| CC
    SV -->|已知算子| CC
    CC --> CD[compute RDNA3 dispatch：C17]
    CC --> CW[compute RDNA3 worker：C++]
    CD --> RT[runtime execution：generation / 提交 / 等待]
    CW --> RT
    RT -->|backend binding| BR[execution KFD bridge：C17]
    RT -->|backend binding| KW[execution KFD Session：C++]
    BR --> KC[execution KFD core：C17]
    KW --> KC
    IR --> CV[compiler Vulkan]
    CV --> VP[contracts VulkanProgram]
    VP --> VW[execution Vulkan worker]
    RT -->|backend binding| VW
```

## 组件与构建命名

组件 ID 使用点分层级，CMake 使用 `MetaFlux::<职责><对象>`，内部目标使用
`metaflux_<职责>_<对象>`。子模块名称表达生态、输出目标或访问机制；
`core` 只用于真正共享的机制。

| 模块 | 组件 ID 示例 | CMake 示例 |
| --- | --- | --- |
| CUDA Driver 适配 | `adapters.cuda.driver` | `MetaFlux::AdapterCudaDriver` |
| ggml 适配 | `adapters.ggml` | `MetaFlux::AdapterGgml` |
| PTX 编译前端 | `compiler.frontends.ptx` | `MetaFlux::CompilerPtx` |
| CPU 编译目标 | `compiler.targets.cpu` | `MetaFlux::CompilerCpu` |
| 中立计算调用 | `compute.dispatch` | `MetaFlux::ComputeDispatch` |
| 中立执行协调 | `runtime.execution` | `MetaFlux::RuntimeExecution` |
| 通用算子机制 | `compute.core` | `MetaFlux::ComputeCore` |
| RDNA3 计算实现 | `compute.targets.amd.rdna3` | `MetaFlux::ComputeAmdRdna3` |
| 应用侧 RDNA3 分派 | `compute.targets.amd.rdna3.dispatch` | `MetaFlux::ComputeAmdRdna3Dispatch` |
| RDNA3 worker 计算 | `compute.targets.amd.rdna3.worker` | `MetaFlux::ComputeAmdRdna3Worker` |
| 共享 KFD 执行核心 | `execution.amd.kfd.core` | `MetaFlux::ExecutionAmdKfdCore` |
| AMD KFD 执行 | `execution.amd.kfd` | `MetaFlux::ExecutionAmdKfd` |
| CPU 执行 | `execution.cpu` | `MetaFlux::ExecutionCpu` |
| cdev 传输客户端 | `transports.cdev.client` | `MetaFlux::TransportCdevClient` |

这些名称用于当前构建目标与生成图。对外 CUDA、NVML、
cuBLAS、ggml 符号、SONAME、版本化 ABI 与协议字段保持各自兼容合同。
内部目录、组件和目标更名使用显式映射；公开 C ABI 的修改需要独立的
兼容决策。WGP、LDS、SLC 等调优参数属于目标实现配置，中立请求保留
数学语义、精度要求、布局和能力需求。

## 依赖与语言边界

- `contracts` 无实现依赖。编码协议使用固定宽度字段、句柄与偏移；
  进程内 C ABI 单独规定指针与所有权。
- `adapters` 通过中立契约连接运行时；前端可使用 `compiler/core`，
  应用侧 provider 保持独立于 MLIR/LLVM。
- `compute` 使用执行契约提交工作。`execution` 只初始化硬件和执行资源，
  算子注册与选择在计算层及执行宿主完成。
- `runtime/core` 保持中立。目标选择与模块装配在执行宿主完成，后端私有
  类型通过明确边界封装。
- `transports` 实现通信和映射。`services` 装配运行时、编译器、计算和执行
  模块，并承担控制权威；稳态计算可直接经过数据队列。
- 应用侧保留 C17 链接闭包。direct 路线复用现有 C 实现，将共享计算与
  KFD 核心抽成 C17 组件；C++ 注册和 RAII 封装留在 worker 闭包。
  direct 组合内的目标显式登记，并检查动态装载带来的真实依赖。

CMake 链接图校验覆盖组件登记和依赖方向；另外检查源码归属、私有头跨界
和实际调用。现有图只导出已登记目标之间的链接，见
[图生成器](../../cmake/MetaFluxComponentGraph.cmake)和
[角色检查](../../tools/check-component-graph.py)。

## 两种执行宿主

```mermaid
flowchart LR
    AP[应用] --> AD[adapters]
    AD --> CR[客户端运行时]
    CR --> IP[进程内组合：compute + execution]
    CR --> TC[transport client]
    TC <-->|共享队列 / 映射 / 通知| TW[transport worker]
    TW --> WR[worker：runtime + compute + execution]
    AUTH[metafluxd：注册、策略、generation、租约] -.控制与授权.-> CR
    AUTH -.控制与授权.-> WR
    IP --> HW[硬件]
    WR --> HW
```

一个 generation 对应一个获授权的执行资源所有者；服务管理授权与撤销。
进程内 direct 与 daemon worker 复用计算和硬件执行实现。编译 worker
负责冷编译隔离，暖缓存和 AOT 执行复用已验证产物。控制与数据平面的
既有资格限制继续由各合同和任务记录表达。

## 源码迁移顺序与完成条件

1. **路径与构建命名。** 按映射搬迁文件，同步 CMake、include、工具链、
   打包、owner 卡和架构检查。核对文件内容、公开导出与产物组成，保留
   冻结二进制和原始证据的历史路径。
2. **共享硬件执行核心。** 将 C KFD bridge 从 compat 移入 `execution`；
   核对 C/C++ 队列、内存、signal 和销毁行为，逐段复用已验证实现。
   验证超时、引用、CPU/GPU 可见性、失败和资源归还。
3. **贯通真实 W4 算子路径。** ggml 转换张量语义，`compute` 负责打包、
   GEMM/GEMV 和 Split-K，`execution` 负责资源和提交。验证真实输出、
   dispatch、数值与完整生成成本后，再迁移其他算子。
4. **缩小服务适配器。** 将算子参数和目标识别交给计算或编译模块，服务
   调用执行契约。移除被替代的占位执行器、重复封装和失效分支。
5. **按实际路径验证分层。** 覆盖 C17 provider 闭包、后端 ABI、两种宿主、
   编译缓存、生命周期和目标要求的设备验收。新组件出现在生成图中；规划
   测试与真实结果测试分别验证各自声明的行为。

本文不建立第二套进度台账。源码迁移先读实际实现，再按源、测试和构建
路径规划。冻结任务的范围、失败预算与依赖由现有生命周期处理；目标
目录名不追溯改写原始失败，也不产生新的正式通过记录。

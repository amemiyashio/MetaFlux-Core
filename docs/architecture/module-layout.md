# 职责架构与插件装配

本文描述源码的职责、装配与生命周期。正式验收及集成状态以 `.agent/repo-goal.json` 和任务生命周期为准。

## 总体结构

应用适配、运行协调、编译/数学实现、设备执行构成职责层次。
contracts 定义边界，transports 提供连接，services 承载管理策略。
这些模块不是一条必须逐层经过的串行流水线。

```mermaid
flowchart TB
  A[应用] --> AD[adapters · API 与对象转换]
  AD --> L[进程内宿主]
  AD --> CL[runtime/client]
  CL --> T[transports] --> S[services · 权限、对象与缓存策略]
  L --> R[runtime/session · 会话与调用协调]
  S --> R
  H[runtime/assembly · 显式宿主装配] -.注入 ProviderRegistry.-> R
  H -.组合.-> C[compiler · IR 与代码生成]
  H -.组合.-> M[compute · 算法与数学内核]
  H -.创建独立 owner.-> E[execution · 设备、内存、队列与回收]
  R -->|准备与能力匹配| P[Provider / PreparedCall]
  P --> C
  P --> M
  P --> Q[runtime/execution · 中立绑定、提交与等待]
  M --> Q
  Q --> E
  P -->|CPU artifact| E
  K[contracts · ABI、操作记录与协议] -.定义边界.-> R
  K -.定义边界.-> E
```

箭头描述调用和产物关系。链接依赖单独验证：
`RuntimeSession` 仅依赖 BackendPluginApi 和 SharedDeviceLayout；
具体 compiler/compute/execution 依赖由 `RuntimeAssembly` 承担。
execution 不反向链接 runtime 或 compute。

## 模块与源码位置

| 模块 | 内部内容 | 边界 |
| --- | --- | --- |
| adapters | CUDA/cuBLAS/NVML、ggml API、张量与参数转换 | 不拥有服务端设备队列 |
| runtime/core | 对象注册、协议中立生命周期与恢复机制 | 不识别数学内核 |
| runtime/session | ProviderRegistry 快照、Kernel、Session、参数视图与结果 | 不包含 AMD/Vulkan 类型、环境探测或编译实现 |
| runtime/assembly | 默认原生 Provider 装配、独立设备 owner、backend 动态库加载 | 宿主显式调用；无全局设备注册器 |
| runtime/targets/amd | 进程内 C17 上下文和代码包装配 | 保留轻量应用依赖闭包 |
| runtime/execution | C17 binding、generation、submit/wait、图队列协调 | 不调用 KFD 特有接口 |
| compiler | PTX、Kernel IR、验证、已证明语义、CPU/SPIR-V 代码生成 | 交付产物，不持有设备队列 |
| compute | 操作分派、算法、布局、打包、融合和目标数学内核 | 使用注入的 execution owner |
| execution | CPU、AMD KFD/HSA、Vulkan 的资源、队列、事件与回收 | 接收不透明代码产物 |
| contracts | backend C ABI、数学记录、参数视图、协议与 Linux UAPI | 不创建设备或插件实例 |
| transports | memfd、cdev、vfio-user 的连接、映射和通知 | 不决定数学实现 |
| services | 客户端对象、权限、配额、CPU 编译/缓存和进程策略 | 使用装配入口与统一 Session，不分支启动 GPU |
| linux-kernel-drivers | cdev、PCI、vroot | 独立 Kbuild；不承担数学计算 |

模块内部各职责按代码规模组织，不要求每个概念对应新目录。
cuBLAS/NVML 继续位于 adapters/cuda 生态内；不建立集中容纳所有实现的 plugins 根目录。

## 实例、调用与资源

1. 宿主创建 ProviderRegistry，注册顺序就是显式优先级。默认装配顺序保持 AMD、Vulkan、CPU。
2. Session 对注册表取快照。后续注册不改变现有会话；提供者状态由宿主决定是否共享。
3. prepare 根据 Program/MathematicalOperation 能力筛选提供者。准备得到的候选都属于本次 Kernel。
4. launch 一次规范化标量/缓冲视图，按顺序调用 supports；只有首个支持当前参数的候选执行。
5. 一旦进入候选 launch，错误直接返回，不再执行下一候选。取消与跨会话 Kernel 在调用前拒绝。
6. Kernel 保留提供者；先销毁 PreparedCall，再释放提供者。原生 PreparedCall 另持有执行路线与模块。
7. 服务侧 CPU artifact 通过 CpuKernel.owner 保活。轻量借用模式仍可用，调用方必须覆盖 Kernel 生命周期。
8. Execution 依据实际完成证明回收设备资源；超时或逻辑取消不代表设备工作已经停止。

| 对象 | 所有者 |
| --- | --- |
| 插件库、实例装配和配置 | 宿主 |
| 会话身份、调用状态和借用参数 | runtime |
| 编译产物与缓存策略 | compiler 生成；宿主/缓存持有 |
| 算法与数学准备状态 | compute |
| 内存、代码对象、队列、信号 | execution |
| 连接、映射和通知 | transports |

## 插件边界

- **构建期扩展**：Provider/PreparedCall 是同一工具链内的 C++ 能力接口。
  compiler IR 不经动态 ABI 传递。CPU/AMD/Vulkan 原生提供者目前静态装配。
- **动态 backend 扩展**：RuntimePluginLoader 从宿主显式路径加载
  `mf_backend_get_api_v1`，复用既有版本化 C ABI；静态表使用 builtin 入口。
  校验版本、表大小、所需能力和广告能力的必需回调。
- BackendInstance 保留库对象和 host API 表。上下文、模块及在途资源包装器须保留该实例，
  才能在最后一个资源释放后销毁实例并卸载库。
- 加载器不自动把任意 backend 接入 PTX 或数学请求。宿主需提供匹配的产物、参数编码及能力适配。
  当前没有目录扫描、进程内热升级或独立动态 IR 优化插件。
- Adapter 和 Transport 的扩展继续遵守各自 API/协议及构建边界，不被强行包装成同一个 Provider 类。

细节与接入示例见 [plugin-architecture.md](plugin-architecture.md)。

## 产品主线与临时验证链

产品主线负责让现有应用通过 MetaFlux 的兼容接口和运行时使用设备。当前托管路径
已有有界的 CPU 编译和执行资格。以下是对应的宿主装配关系，具体执行能力以验收为准。

```text
CUDA/cuBLAS -> runtime/client -> transport -> metafluxd
  -> CPU 编译/缓存策略
  -> runtime/assembly 装配的 runtime/session
  -> Provider / PreparedCall
  -> compute 或通用 CPU/Vulkan 产物执行 -> execution
```

### AMD 直连与上层接入

AMD 直连的长期职责是通过 KFD/HSA 原生执行，为上层提供低开销的设备资源管理、
代码加载、队列提交、完成和回收。驱动探针用于测这些环节各自的开销和可达性能。
固定版本的 llama.cpp/ggml 是当前阶段的临时整模验证入口，它绕过服务与
C++ Provider 选择，让真实模型直接使用这套能力，测量其可达吞吐、延迟和能效。

```mermaid
flowchart LR
    P[原生驱动微基准] --> H[KFD / HSA 队列与 GPU]
    G[llama.cpp / ggml 临时整模验证] --> D[runtime AMD C17 宿主]
    D --> M[compute C17 / runtime execution] --> K
    U[MetaFlux 上层兼容与运行时] -.整链接入性能待验证.-> K
    K --> H
```

C17 与 C++ owner 共享底层设备、分配、代码加载、AQL、等待与生命周期判定规则；
各自保留资源上下文。代码包由 compute 拥有，宿主注入，execution 加载并保活。
已覆盖的 AMD Provider 和算子提交证明了局部接入能力。上层在真实负载上能保留
多少直连收益，仍需整链测量。

上层接入追求相对原生提交的**稳态零额外开销**。条件允许时，在建会话、注册资源和
准备调用时完成能力选择、校验与参数准备，重复提交复用预备资源。比较时对齐内核、
输入、内存布局与驻留、提交批量和完成语义，保留正确性与错误传播检查。稳态增量以
测量不确定性为尺度，同时记录首次请求与整链耗时，便于定位额外的准备、搬运、
提交或等待成本。

| 证据 | 回答的问题 |
| --- | --- |
| 原生驱动微基准 | 提交、执行、等待或内存访问各自的成本与当前可达性能 |
| ggml 直连整模 | 在固定模型与请求条件下，底层能力转化成的吞吐、延迟与能效 |
| 上层接入对照（待验证） | 同等执行与完成语义下，接入后的额外开销及整模收益保留程度 |

现有 [直连实测与反例](../performance/amd-direct-lessons.md) 和 [ggml 验证入口](../../adapters/ggml/README.md)
提供前两类参照。具体数值目标和验收状态由 Goal 与对应任务管理。

## 成熟度与验证

CPU、AMD、可选 Vulkan 的实际输出和生命周期由现有架构验收覆盖；
新增 runtime-providers 与 plugin-loader 回归验证能力选择、无重试失败、实例保活及 ABI 拒绝。
构建图验证会话核心的中立依赖、服务装配边界和 C17 应用闭包。

VFIO-user、PCI、vroot 的完整 guest 到设备执行链仍按阶段集成；
源码组件存在不等于生产部署资格。vroot 保持实验性。
旧性能任务、失败证据和冻结数学内核保持原结论，本次不获取旧吞吐验收进度。

完整目录索引见 [repo-layout.md](repo-layout.md)。

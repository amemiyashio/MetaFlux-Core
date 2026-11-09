# 模块分层与职责命名

本文描述当前源码的职责和调用关系。收敛改动的正式验收及集成状态以 `agent/repo-goal.json` 和任务生命周期为准。

## 四层主链与三个侧面

八个顶层目录不是八层。主调用链分成四层，编译和算子计算处于同一层；共享契约、请求通道和进程宿主从侧面支撑它。

| 层次 | 模块 | 唯一责任 |
| --- | --- | --- |
| 应用入口 | `adapters` | CUDA/cuBLAS/NVML/ggml ABI、对象、张量与参数转换 |
| 执行协调 | `runtime` | 后端准备、参数统一、路线选择、generation 绑定、提交与等待 |
| 计算实现 | `compiler`、`compute` | compiler 处理通用 kernel；compute 决定数学算法、布局、打包、分块和融合 |
| 设备机制 | `execution` | 设备、映射、代码对象、队列、事件、完成证明和回收 |
| 共享定义 | `contracts` | ABI、协议、共享布局和数学请求，不持有设备资源 |
| 请求通道 | `transports` | 连接、映射、通知及请求/完成传送 |
| 进程宿主 | `services` | 协议验证、权限、注册、编译策略、缓存和进程生命周期 |

Linux 内核模块另由 `linux-kernel-drivers` 和 Kbuild 管理。

## 逻辑架构

```mermaid
flowchart TB
  A[adapters · 应用语义与 ABI] --> R[runtime · 执行协调]
  R -->|通用 kernel| C[compiler · IR 与目标产物]
  R -->|数学请求| M[compute · 算法、布局与数学 kernel]
  C -->|证明出的数学语义| M
  C -->|可执行产物| R
  M --> Q[runtime/execution · binding / submit / wait]
  R -->|GPU 产物、复制与同步| Q
  R -->|已准备 CPU artifact| E
  Q --> E[execution · 资源、队列、完成与回收]
  S[services · 进程宿主与策略] -.承载.-> R
  T[transports · 请求与完成通道] -.接入.-> S
  K[contracts · 共享 ABI 与记录] -.定义边界.-> R
  K -.定义边界.-> C
  K -.定义边界.-> M
  K -.定义边界.-> E
```

箭头表达请求和产物流向。链接依赖进一步区分宿主装配与中立提交库：`runtime/session` 可以组合具体实现，`runtime/execution` 只依赖 backend 契约。execution 不反向链接 runtime 或数学 compute。

## 两种部署

```mermaid
flowchart LR
  subgraph P[应用进程 · C17 闭包]
    GG[llama.cpp / ggml] --> GA[ggml adapter]
    GA --> RH[runtime/targets/amd · 上下文与代码包装配]
    RH --> CM[compute · RDNA3 数学实现]
    CM --> RQ[runtime/execution]
    RQ --> CE[execution · C17 KFD owner]
    CA[CUDA / cuBLAS adapter] --> CQ[客户端队列]
  end
  CQ --> TR[transport]
  subgraph D[服务进程]
    TR --> H[metafluxd · 协议、权限与编译缓存策略]
    H --> RS[runtime/session · 统一 launch]
    RS --> MC[compute · 已知数学实现]
    RS --> GE[CPU / Vulkan 通用产物执行]
    MC --> WQ[runtime/execution]
    WQ --> KE[execution · 独立 KFD session]
  end
  CE --> GPU[GPU / OS]
  KE --> GPU
  GE --> GPU
```

两种部署保留各自的资源所有者。C17 bridge 和 C++ Session 共享设备发现、分配、代码加载、AQL、等待以及 generation/完成判断规则，各自持有队列、映射和回收状态。超时不会被视作完成，未完成工作保留代码、参数和映射。运行时会话创建独立 AMD/Vulkan owner，compute 接收宿主传入的执行会话。

## 当前入口与所有者

| 位置 | 当前职责 / 入口 |
| --- | --- |
| `runtime/session` | `Session::prepare/launch`：后端准备、一次标量/缓冲视图转换、路线选择、等待与结果映射 |
| `runtime/targets/amd` | `mf_runtime_amd_init/context`：C17 上下文装配；将数学代码包作为不透明字节传给 execution |
| `runtime/execution` | backend binding、generation、提交/等待记账和图队列顺序；不认识数学内核 |
| `compiler/core` | 中立 IR、验证、产物身份及经过证明的计算语义 |
| `compiler/frontends/ptx` | PTX 解析 |
| `compiler/targets/{cpu,vulkan}` | CPU ELF / SPIR-V 目标生成 |
| `compute/core/dispatch` | 中立数学调用与参数形式校验 |
| `compute/core` | C++ 注册、选择和规划辅助；规划结果与执行结果分开 |
| `compute/targets/amd/rdna3/dispatch` | C17 权重表示、打包和原生数学执行 |
| `compute/targets/amd/rdna3/worker` | 目标准备和计算参数生成；接收宿主注入的 execution Session |
| `compute/targets/amd/rdna3/kernels` | 数学 kernel 与固定代码包的源码归属 |
| `execution/amd/kfd/core` | C17 共享机制和独立 owner 的生命周期判断规则 |
| `execution/amd/kfd/bridge` | 直接执行 owner；接收不透明代码对象，不嵌入数学包 |
| `execution/amd/kfd` | C++ Session、设备、映射、暂存、模块、队列及延迟回收 |
| `execution/{cpu,vulkan}` | 通用 CPU 解释/本机产物，以及 Vulkan 资源和 pipeline 执行 |
| `services/metafluxd` | 客户端对象、权限、编译/缓存和进程策略；launch 委托 runtime session |
| `adapters/{ggml,cuda}` | 应用生态语义与 ABI 展示 |
| `transports/{memfd,cdev,vfio-user}` | 部署场景中的传输两端 |

模块名、CMake target 和组件 ID 按职责对应，例如 `MetaFlux::RuntimeSession` / `runtime.session`、`MetaFlux::RuntimeAmd` / `runtime.targets.amd`。目录中的 worker 描述部署位置，不进入公共数学操作枚举。

## 请求与生命周期边界

- 数学身份使用 GEMM、ADD、NORM、ROPE、ATTENTION、FFN 等；`argument_format` 单独说明 native、descriptor、prepared 参数形式。
- 公共 compute 契约不含 worker 身份、模块指针或 grid/block。目标私有的预备调用保留现有原生算子的启动几何兼容逻辑。
- 跨进程只传协议记录和资源 ID。`mf_buffer_view_v1`、CPU artifact 和 backend binding 是进程内借用，持有者覆盖提交与完成周期。
- 数学代码由 compute 拥有，宿主决定装配哪个代码包，execution 负责加载和保活代码对象。
- compute 公开接口不暴露 KFD fence、memory pool 或故障注入钩子；回归通过测试目录的私有访问器观察 execution owner。
- C++ 注册接口明确接收 `mf_compute_context*`。成功对应声明的执行/完成语义，尚未实现的模式返回 Unsupported。
- 经过证明的 AddU32 可以进入 compute；不匹配的通用 kernel 保留解释、JIT、AOT 和 Vulkan 产物路线。

## 验证入口

`module-layout` 验证模块图、C17 闭包和独立 provider/Vulkan 构建；`execution-sharing` 验证独立 owner、提交失败、generation、超时保留与回收；`compute-routing` 验证 W4/W8、ggml 数值、描述符分派和不透明代码注入；`architecture-integration` 验证统一 CPU/AMD 会话、可选 Vulkan 会话、ABI、通用解释/JIT/AOT 及跨进程执行。

旧性能任务的失败、证据和冻结内核保持其原有结论，本次收敛单独验收。源码目录索引见 [repo-layout.md](repo-layout.md)。

# 模块能力与未完成边界

本页架构扫描基线为 `2b57e2d7`（2026-11-09）；2026-11-10 对照已交付
`ecc6ae84` 补充 ggml/AMD GPU 路径与模型证据。扫描覆盖 adapters、runtime、
compiler、compute、execution、contracts、transports、services、linux-kernel-drivers
的源码入口、CMake 注册、测试和说明。本页解释能力，不建立第二份任务进度账本；
产品目标与正式验收仍由 [Goal](../../.agent/repo-goal.json)及其证据管理。
本次文档扫描未重新执行硬件验收。

[W4 并发实测报告](../performance/2026-11-10-gpu-midsize.md)覆盖 W4 M16–31
分派及 attention LDS 修复，包含数值、真实生成和设备健康证据。
单路约 15.29 token/s，十六路合计约 50.33 token/s；后者包含预填充，
且每槽容量仅 256 token。该结果未关闭单流 >50 token/s 或长上下文资格目标。
核心数学走 GPU，CPU 仍承担 GET_ROWS 与客户端控制；GPU busy 约 93%
不等于有效算力利用率或硬件极限。

这些数字来自临时 ggml 直连验证链，用于建立 AMD 原生执行在真实负载下的性能参照。
上层兼容与运行时接入 AMD 后的额外稳态开销，仍需在同等内核、资源布局和同步条件下
配对测量。定义与测量口径见 [AMD 直连与上层接入](module-layout.md#amd-直连与上层接入)。

2026-11-19 的直连验证补充了 I8 分片投影的职责边界。ggml 将量化权重、输入输出视图和矩阵尺寸传给 compute；
AMD dispatch 按有效行数和 K 分片数选择现有内核，5～8 行可在同一工作组内复用解码后的权重。
KFD 沿用已有提交与完成路径。实测中的空槽补位发生在客户端投递请求时，属于服务负载对照。
见 [RDNA3 数学目标](../../compute/targets/amd/rdna3/README.md)和[直连实测报告](../performance/2026-11-19-i8-decode-study.md)。

## 怎样理解完成度

分层、职责命名、Session/Assembly 分离及版本化加载入口已经落地。
架构调整已交付，与所有算法、插件和部署方式都完成验收，是不同结论。
状态按具体调用路径判断，同一模块可以包含多种状态：

| 状态 | 含义 | 证据边界 |
| --- | --- | --- |
| 有界可执行 | 有实际调用、输出/完成处理及回归 | 仅覆盖明确输入、设备与环境 |
| 规划/接缝 | 类型、校验、模型或注入接口存在 | 注册项或算法名称不等于算法执行 |
| 实验骨架 | 部分调用接通，关键语义尚缺 | 编译、枚举、返回 success 不等于数值与完成正确 |
| 待整链验收 | 局部实现存在，部署组合证据尚缺 | 模型、组件、真实设备与应用证据分别判断 |

## 当前结构

```mermaid
flowchart TD
    A[CUDA / NVML / cuBLAS adapters] --> C[runtime client]
    C --> T[memfd / cdev 有界路径]
    T --> S[metafluxd 宿主与对象策略]
    S --> F[compiler PTX / Kernel IR / CPU / SPIR-V]
    S --> H[runtime assembly]
    F --> H
    H --> R[runtime session / Provider]
    R --> P[PreparedCall]
    P --> M[compute 已支持数学路径]
    P --> E[execution CPU / AMD / Vulkan]
    M --> E
    G[ggml 临时整模验证] --> D[runtime AMD C17 直连宿主]
    D --> M
    L[显式 C ABI 动态库加载] -.需要宿主适配.-> H
    V[vfio-userd 控制协议服务器] -.尚缺生产执行装配.-> H
    K[PCI / vroot 展示与传输] -.尚缺对应整链资格.-> V
```

实线表示已有路由组合，仍受各模块参数和开关限制；虚线表示待接入或待验收关系。
contracts 提供跨边界记录，不是顺序执行节点。ggml 直连不经过服务，也不要求 C++ Provider。

## 逐模块扫描

| 模块 | 当前能力与状态 | 未完成范围与完成条件 |
| --- | --- | --- |
| [adapters/cuda](../../adapters/cuda/README.md) | 有界 Driver、NVML、cuBLAS/cuBLASLt；C17 应用闭包；独立 vendor 模式 | API 导出与行为覆盖分开；新增功能需参数、错误、生命周期及真实应用回归 |
| [adapters/ggml](../../adapters/ggml/README.md) | AMD 原生执行的临时整模验证入口；固定客户端 ABI，按 shape/dtype 认领 matmul、norm、add/mul、GLU、RoPE、attention 等 | 模型、长序列与吞吐各自验收，旧性能失败证据保留。上层接入性能需要同负载独立对照 |
| [runtime/session](../../runtime/session/README.md) | 注册快照、能力选择、prepare/launch、取消/跨会话检查、owner 保活 | 同工具链 C++ 接缝；顺序选择不是通用多设备优化器，shared_ptr 不构成并发保证 |
| [runtime/assembly](../../runtime/assembly/README.md) | 静态 CPU/AMD/Vulkan 原生组合；C ABI 显式加载与独立 SDK 消费 | 原生提供者尚非统一动态包；外部 backend 需产物/参数/资源适配，无自动发现和热升级 |
| runtime/core、client、execution | 有界共享视图、代际/租约、消息和执行绑定 | 宿主负责策略；所有 transport 的生产替换/恢复不因核心模型通过而完成 |
| [compiler](../../compiler/README.md) | PTX→Kernel IR、CPU 编译、有界 SPIR-V、已证明语义转数学路径 | 通用 Graph IR/全图优化尚非完整产品能力；manifest/profile 不等于完整 PTX/CUDA |
| [compute/core、CPU](../../compute/targets/cpu/README.md) | 注册、tiling、pipeline 模型；executor 可转交 context | 无 context 的多个 executor 校验后返回 Unsupported；CPU IR 执行与 CPU 算子库完备性分开 |
| [compute/AMD](../../compute/targets/amd/rdna3/README.md) | 原生 bundle、C17 dispatch、worker prepared 路径及有界 W4 descriptor GEMM | FP8、W2/W3、Direct-LDS、FlashDecoding、speculative 等命名/模型不证明对应入口已运行 |
| [execution](../../execution/README.md) CPU / AMD | 代码加载、资源、队列、完成处理；C17/C++ KFD 共享低层机制 | owner 保留独立资源；C17 bridge 仍有既有全局状态，不等于通用多实例/调度能力 |
| [execution/vulkan](../../execution/vulkan/README.md) | 有界 SPIR-V/device/queue/timeline；可选 Session/worker | 固定 GPU 上下文的 stock PyTorch、物理导入矩阵、多厂商/驱动变化及失效 soak 需独立验收 |
| [execution/passthrough](../../execution/passthrough/README.md) | 实验骨架：探测、枚举、部分模块加载/启动 | 启动错误丢弃，同步直接 success，COPY 未实现，资源回调缺失；先补语义和回归 |
| [contracts](../../contracts/README.md) | C ABI、编码协议、共享内存、UAPI 分区；生成记录和版本检查 | 版本/字段存在不等于提供者兑现功能；0.x 扩展资格单独判断 |
| [transports/memfd](../../transports/memfd/README.md) | 实际客户端共享内存路径；worker 生命周期 fixture | 生产生命周期宿主接线、重启/QMP/反复代际切换仍待对应资格 |
| [transports/cdev](../../transports/cdev/README.md) | cdev/broker、映射/等待、注册内存、COPY/LAUNCH 接缝、daemon CPU region COPY | GPU 导入、物理 DMA master、故障/原生兼容矩阵与资源引用整链资格仍开放 |
| [transports/vfio-user](../../transports/vfio-user/README.md) | guest encoder/ring、注入 doorbell、DMA ledger、QMP 关联组件 | QEMU 生产接线、MSI-X、真实 backend 引用排空和客体执行未由 fixture 证明 |
| [services/metafluxd](../../services/metafluxd/README.md) | 本地对象/缓存策略、编译 worker、显式 Session 装配 | GPU 准备仍有 CPU 路径；完整固定后端框架执行和跨进程 worker 各自验收 |
| [services/metaflux-vfio-userd](../../services/metaflux-vfio-userd/README.md) | Unix socket 控制服务，调用 VfioUserServer::process_once | 当前只链接 TransportVfioUserServer；尚缺 authority/lease/backend/session 生产装配 |
| [linux-kernel-drivers](../../linux-kernel-drivers/README.md) | core 有 cdev/broker；pci 有静态 BAR/MSI-X 预留与通知；vroot 有 root/config 模型 | PCI ring/DMA/interrupt-arm 分阶段；vroot 无 BAR/IRQ profile 与 guest PCI 分开 |

## 关键缺口的源码依据

### 兼容 API

[Driver symbols.def](../../adapters/cuda/driver/symbols.def)有 151 项 IMPLEMENTED、
49 项 TYPED_STUB；[NVML symbols.def](../../adapters/cuda/nvml/symbols.def)
有 50 项 IMPLEMENTED、81 项 TYPED_STUB。这是两个文件的分类计数，非支持率，
也不涵盖全部辅助导出和内部表。IMPLEMENTED 仍受参数/profile 限制；stub 返回值
应看包装实现，部分查询使用默认值。以
[Driver profile](../../adapters/cuda/driver/profiles/pytorch-cuda-cpu-v1.json)及对应应用测试
界定支持范围，不能从符号数量推导任意模型/训练支持。

### 数学规划与真正执行

[CPU GEMM](../../compute/targets/cpu/src/gemm_cpu.cpp)及
[RDNA3 GEMM](../../compute/targets/amd/rdna3/src/gemm_wmma.cpp)在有 context 时
先调用 execute_context；无 context 时即使校验/规划完成，也可返回 Unsupported。
[operator_core_test](../../compute/core/tests/operator_core_test.cpp)明确断言该结果。
这类测试成功不代表 GEMM/融合 kernel 已执行；注入 context 的真实能力由其实现决定。

[AMD descriptor dispatch](../../compute/targets/amd/rdna3/dispatch/src/target.c)
接受 GEMM 的精确 W4 子集：offset-binary group32，alpha=1、beta=0，
无转置/epilogue/zero-point，F32/I4/F32、rank=2、row-major、默认 strides，
K 为 256 倍数、N 为 128 倍数，并检查维度上界、地址和 generation。
[registered_compute](../../tests/architecture/registered_compute.cpp)覆盖真实输出及
FP8/过期代际拒绝。native 参数路径另支持 norm、add/mul/GLU、RoPE、attention；
所以通用 descriptor attention 尚未接入，与直连 attention 已运行并不矛盾。

[RDNA3 src](../../compute/targets/amd/rdna3/src)部分 get_*_kernel_source 只返回
含设计注释的 OpenCL 外壳。真实资产在
[kernels/native.cl](../../compute/targets/amd/rdna3/kernels/native.cl)及其生成 bundle。
同名 benchmark、规划模型和返回源码字符串不证明注册 executor 已接通。
补全一个算法需选定入口/参数格式，实现数值输出、拒绝和生命周期回归，再做应用验收。

### 两个 passthrough

[adapter vendor helper](../../adapters/cuda/passthrough/README.md)是 C17 库选择和
防递归机制。[execution 骨架源码](../../execution/passthrough/src/gpu_passthrough.cpp)
则将 submit 的驱动返回折成 0、忽略 queue/event、同步不等待、copy 返回 Unsupported，
却声明 LAUNCH/COPY；context/queue/memory 回调也缺失。
按当前[加载器校验](../../runtime/assembly/src/backend_plugin.cpp)，该能力表会被拒绝。
直接调用其导出接口仍有上述缺口，success 不能作为实际完成证明。
默认构建 ON 表示编译骨架，不表示加入默认 Registry 或通过设备验收。

### 插件化剩余工作

[Provider 与 backend C ABI](plugin-architecture.md)已分离。独立 C fixture 证明了
加载器的 ABI/能力校验与实例保活，SDK 测试证明了独立安装消费；这些不证明
AMD/Vulkan 原生提供者已动态打包。后续宜选一个真实后端完成独立包、显式选择、
artifact/参数适配、资源销毁和部署验收，再决定是否需要自动发现、升级和隔离。
frontend、transport、应用 adapter 各有输入与 ABI，不必都继承 Provider。

### 设备、模型与部署

Vulkan capability 的 unavailable 分支可能正常退出，应查看实际设备与 submit/completion
证据。VFIO injected doorbell、QMP 组件、live libvfio-user fixture 与生产 daemon
是不同路径；当前 daemon 的
[CMake](../../services/metaflux-vfio-userd/CMakeLists.txt)和
[main](../../services/metaflux-vfio-userd/main.cpp)构成控制协议服务。
PCI MSI-X 预留不等于完整队列中断/重置；vroot host model 默认 ON 不等于实验
内核模块默认启用。GPU timeout 后 pending/deferred 回收是生命周期机制，不是 TODO。

## 建议收敛顺序

| 顺序 | 工作方向 | 所属模块与完成条件 |
| --- | --- | --- |
| 1 | 消除假成功和声明错配 | execution/passthrough：真实错误传播、函数/参数解析、资源表、等待与数值/失败回归 |
| 2 | 固化已运行主路径 | adapters/runtime/compute/execution：按 API、格式、shape、dtype、设备明确能力，验证输出、拒绝和生命周期 |
| 3 | 闭合一个真实动态插件 | assembly + 选定 execution：独立包、显式加载、产物适配、实例/资源销毁与部署验收 |
| 4 | 按应用需求补数学入口 | compute：逐项实现有用途的 descriptor/native 入口，保持数学职责归属 |
| 5 | 分别推进部署与性能资格 | transports/services/kernel 完成对应整链；吞吐按原任务的环境、数值及目标验收 |

这是基于源码的技术建议，未自动创建这些实现任务或更改其验收结果。
[control-and-data-plane](control-and-data-plane.md)仍是 Proposed 设计记录。
目录齐全、默认构建 ON、文档补齐与测试绿色，均不替代具体产品和吞吐验收。

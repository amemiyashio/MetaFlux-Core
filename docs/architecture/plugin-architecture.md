# 插件能力、装配与生命周期

本页记录已经实现的接入机制。正式产品验收状态见 Goal。

## 两种扩展接口

| 接口 | 用途 | 兼容范围 |
| --- | --- | --- |
| runtime Provider / PreparedCall | 将编译、数学或设备执行能力接入 Session | 同一构建和 C++ 工具链；版本号用于结构语义校验 |
| mf_backend_api_v1 | 静态或动态 backend 的设备/资源/执行操作 | 版本化 C ABI，不传 C++ 对象和 compiler IR |

ProviderRegistry 注册时检查空对象、空 ID、重复 ID、接口版本和能力位。
顺序由宿主决定；Session 取注册表快照。注册表及 Session 的准备/执行由宿主串行使用，
不会因为使用 shared_ptr 就自动获得并发安全；不同会话默认装配独立原生 owner。

## 构建期能力接入

实现 Provider::descriptor/prepare，并返回实现 PreparedCall 的对象。
descriptor 声明 Program 或 MathematicalOperation；prepare 精确判断请求是否支持。
PreparedCall::supports 判断启动参数，不得提交或修改应用数据；
launch 一旦调用，其结果即是本次执行结果，失败不触发另一个实现。

```cpp
metaflux::runtime::ProviderRegistry providers;
std::string diagnostic;
if (!providers.add(custom_provider, diagnostic)) {
    // 将注册错误交给宿主配置处理。
}
metaflux::runtime::Session session(providers);
```

纯 Session 默认仅注册 CPU callback 提供者；需要默认原生组合的宿主使用
make_default_registry()。metafluxd 已显式使用该装配入口。
宿主也可调用 make_amd_provider()/make_vulkan_provider()/make_cpu_provider()
按需组合和排序；未编入的原生能力工厂返回空对象。
新能力实现不应给 session.cpp 添加按设备名称判断的分支。

## 动态 backend 接入

链接 MetaFlux::RuntimePluginLoader，显式指定库路径与所需能力：

```cpp
auto plugin = metaflux::runtime::BackendPlugin::load(
    configured_path, MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_EVENTS, diagnostic);
if (!plugin) {
    // 处理 ABI、能力或加载错误。
}
mf_backend_host_api_v1 host{};
host.abi_version = MF_BACKEND_ABI_VERSION_1;
host.struct_size = sizeof(host);
auto instance = plugin->create(host, diagnostic);
```

库导出 mf_backend_get_api_v1。创建实例失败时应由插件清理创建过程中产生的临时资源。
host API 表由实例复制并稳定保存；host_context 和 extensions 指向的宿主对象须保持有效。
所有设备资源包装器保留 shared_ptr<BackendInstance>，销毁资源后才释放它。
实例销毁回调发生在 dlclose 之前。仅丢弃最初的 plugin 变量不会卸载在用代码。

该入口加载宿主选择的本地代码，不提供隔离。每个执行引擎和硬件驱动插件均通过
`api->header.extensions` 上的 `mf_backend_descriptor_ext_v1` 自描述其 `backend_id`、
后端类别（`NATIVE_HARDWARE` / `PORTABLE_API` / `HOST_REFERENCE`）、设备类型
（`device_kind`: `CPU` / `GPU` / `FPGA` / `NPU`）、目标架构（`target_arch`:
`GENERIC` / `X86_64` / `ARM64` / `RISCV64` / `AMD_RDNA3` / `NVIDIA_CUDA` /
`VULKAN_SPIRV` / `FPGA`）、参数编码与可接受产物格式：

- **Layer 3 执行模型插件（`execution/`）**：
  - `[NATIVE_HARDWARE]` `libmetaflux_exec_native.so`（`exec-native`，零编译期平台耦合；通过 `METAFLUX_NATIVE_PLATFORMS=/path/a.so:/path/b.so` 动态加载并聚合任意 Layer 2 硬件平台插件，透传 `AMD_HSACO | KERNEL_IR | PTX | SPIRV` 并自动完成 `PACKED_48B`/`CPU_BLOCK_V1` 参数翻译与事件模拟）
  - `[NATIVE_HARDWARE · GPU/NVIDIA_CUDA]` `libmetaflux_exec_cuda.so`（`nvidia-cuda`，`PTX`）
  - `[PORTABLE_API · GPU/VULKAN_SPIRV]` `libmetaflux_exec_vulkan.so` / `libmetaflux_vulkan_backend.so`（`vulkan-portable`，`SPIRV`，内部直接委托 Layer 2 `platform/vulkan-uni` 并透传 `MF_BACKEND_EXT_VULKAN_UNI_V1`）
- **Layer 2 硬件平台插件（`platform/`）**：
  - `[NATIVE_HARDWARE · GPU/AMD_RDNA3]` `libmetaflux_platform_amd_kfd.so`（`amd-kfd`，`AMD_HSACO`）
  - `[PORTABLE_API · GPU/VULKAN_SPIRV]` `libmetaflux_platform_vulkan_uni.so`（`vulkan-uni`，`SPIRV` / `MFSPV2`，纯 `dlopen("libvulkan.so.1")`、独立 Async Compute 队列、`SlotTable` + `shared_mutex` 多队列无锁热路径、3 层 ReBAR/DeviceLocal/零拷贝 `VK_EXT_external_memory_host` Slab 池与 4 槽流水线 Staging 环、BDA+256B PushConst、Wave32 `VK_KHR_cooperative_matrix`、细粒度 RAW/WAW/WAR 屏障消除、命令图捕获与单次重放、`vkCmdFillBuffer` 零系统调用用户态自旋等待与持久化 `VkPipelineCache`）
  - `[HOST_REFERENCE · CPU/GENERIC]` `libmetaflux_platform_cpu.so`（`cpu-reference`，`KERNEL_IR`）
  - 未来新增 `platform/cpu/{x86,arm,riscv}`、`platform/fpga/`、`platform/npu/` 仅需导出同一 `mf_backend_api_v1`，无需改动 `execution/` 或 `runtime/`。

`make_plugin_provider()` 与 `make_registry_from_plugins()` 可按显式插件列表组装
`ProviderRegistry` 并接入 `runtime::Session`；宿主（包括 `metafluxd`）可通过环境变量
`METAFLUX_BACKEND_PLUGINS=/path/a.so:/path/b.so`（以及 `METAFLUX_BACKEND_PLUGINS_STRICT=1`）
在启动时切换到纯动态插件装配，无需静态链接各厂商后端。热卸载、热升级和目录自动发现不在当前机制范围内。

## 构建与安装

MetaFlux::RuntimeSession 与 MetaFlux::RuntimePluginLoader 可随 Runtime 安装和导出，
不需要启用 daemon 或 GPU 后端。公开头文件要求 C++20。
默认原生 RuntimeAssembly 是宿主组合组件，随服务构建，不作为独立稳定动态 ABI。
现有 C17 RuntimeExecution、AMD 直连宿主及 provider-only 应用闭包保持独立。

## 验证

- runtime-providers：能力过滤、优先级、实际输出、拒绝后的选择、失败后不重试、
  F64 兼容边界、取消、跨会话拒绝、注册快照、CPU artifact 和提供者保活。
- plugin-loader：独立 C 动态库、错误版本/缺少符号/缺少回调/能力不匹配、
  实例创建失败、不同实例身份、真实回调输出及库对象保活。
- passthrough-plugin / session-plugin：通过 `BackendPlugin::load()`、`make_registry_from_plugins()`
  与 `METAFLUX_BACKEND_PLUGINS` 加载 `libmetaflux_exec_cuda.so` + `libmetaflux_platform_cpu.so`，
  验证自描述元数据（含 `device_kind` / `target_arch`）、能力过滤、多插件顺序回退、启动失败不重试与依赖逆序回收（mock 驱动回归）。
- session-amd-plugin：在真实 `gfx1103` 硬件上通过 `make_registry_from_plugins()` 动态加载
  `libmetaflux_platform_amd_kfd.so` + `libmetaflux_platform_cpu.so`，验证 HSACO 真机执行与 CPU 回退。
- session-native-exec：在真实 `gfx1103` 硬件上验证 2 层零编译耦合插件链
  `runtime::Session -> libmetaflux_exec_native.so -> METAFLUX_NATIVE_PLATFORMS (libmetaflux_platform_amd_kfd.so : libmetaflux_platform_cpu.so)` 的多设备聚合、双目标执行与逆序卸载。
- session-cpu / session-amd / session-vulkan：现有真实执行路径的输出和生命周期。
- 构建图及 provider-only ABI：防止核心反向依赖目标实现，防止 C17 应用引入 C++。
- plugin-sdk：关闭 daemon、编译器和 GPU 后端后构建安装 Runtime，
  由独立 CMake 工程通过 find_package 消费导出的会话与加载器。

# AMD Radeon 780M (`0x1002:0x1900` / `gfx1103`) 驱动功耗与能效模式配置指南

MetaFlux 在 `platform/vulkan-uni`（RADV）与 `platform/gpu/amd-kfd`（原生直驱 / Bridge）两条 AMD 驱动路径上统一实现了由纯 C17 扩展 `MF_BACKEND_EXT_POWER_V1` 驱动的 **效能优先（`efficiency`）**、**性能优先（`performance`）**、**自动均衡（`auto`）** 与 **自定义（`custom`）** 模式。

## 1. 精确型号绑定与隔离

内置甜点区档案严格按 PCI `(vendor_id, device_id)` 绑定：

| 档案 ID | PCI 标识 | 实测频率与带宽特性 |
|---|---|---|
| `amd-radeon-780m-hawkpoint-0x1900` | `0x1002:0x1900` | Ryzen 7 H 255 / Hawk Point 780M（`gfx1103`, 12 CU），`pp_dpm_sclk={800, 1100, 2600} MHz`，`pp_dpm_mclk={400, 937} MHz`，本机实测存在 `pp_od_clk_voltage`（`OD_RANGE: 800..2600 MHz`）与 `acpi/platform_profile`（`low-power balanced performance`），无 `power1_cap` / `pp_power_profile_mode` |
| `amd-radeon-780m-phoenix1-0x15bf` | `0x1002:0x15bf` | Phoenix1 780M（`gfx1103`, 12 CU，2700 MHz 峰值） |
| `generic-amd-safe` | 其他未标定 AMD GPU | 仅应用安全通用等待/代价模型与 `auto`/`profile_peak`，绝不误用 780M 专属 33W/1900MHz 参数 |

## 2. 模式与 `0x1002:0x1900` 专属控制策略

- **`auto`（默认）**：不主动改写硬件 DPM/PPT/ACPI 节点，维持既有默认等待与调度行为。
- **`efficiency`（效能优先，默认子档 `sweetspot`）**：
  - **Plane 1（零权限）**：`C6_INTERRUPT_WAIT`（`spin_us=0`，Vulkan 直走 `vkWaitSemaphores`、KFD `spins=0` + `HSA_WAIT_STATE_BLOCKED`），让 Zen4 CPU 进入 C6 休眠；增大合批上限（Vulkan `1024` / KFD `defer_db=32`）。
  - **Plane 2（零权限）**：`hw_cost_model` 注入甜点等效频率 `1850 MHz` 与能耗权重 `energy_weight_q8=96`，抑制低收益 `split_k` 与多余 DRAM 往返（同时严格服从 `METAFLUX_BATCH_INVARIANT=1`）。
  - **Plane 3（可选 sysfs，只读自动优雅降级）**：优先使用 `power1_cap=33W` / `pp_od_clk_voltage=1900 MHz`；若固件未开放连续限功/OD，则自动走 `profile_standard`（避开 `profile_peak` 高压拉满，同时不损伤 16/64 路高并发吞吐）。
- **`efficiency` + `METAFLUX_POWER_EFFICIENCY_TIER=eco_1100`（小并发极致节能子档）**：
  - 写入 `manual` + `pp_power_profile_mode=POWER_SAVING` + `pp_dpm_sclk="0 1"`（封顶 `1100 MHz`）+ **`pp_dpm_mclk="1 2"`（强锁 `937 MHz` 满带宽，严防掉到 `400 MHz` 拖垮带宽受限解码）**。
- **`performance`（性能优先）**：
  - **Plane 1**：低延迟混合自旋（Vulkan `200 µs`；KFD `ACTIVE_POLL`）。
  - **Plane 2**：`2600 MHz` 满频标定 + `energy_weight_q8=0`（纯最小延迟目标）。
  - **Plane 3**：集成 APU (`0x1002:0x1900` / `0x15bf`) 使用 **`power_dpm_force_performance_level=high`** + 可选 `ACPI performance`（实机验证：APU 不可用 `profile_peak`，否则 SMU 会破坏 CPU/GPU 共享 TDP 平衡并拖慢 Zen4 构图 2.8×；`dpm=high` 满频锁住 `2600 MHz` 同时保持 CPU 满血，`64way` 吞吐飙至 **`362.19 TPS`**，比 `profile_peak` 快 **+47.5%**；独立 AMD dGPU 仍保留 `profile_peak`）。
- **退出自动还原**：所有修改的硬件节点在上下文/进程退出时由 RAII 自动逆序恢复初始状态（除非设置 `METAFLUX_POWER_PRESERVE_ON_EXIT=1`）。

## 3. 配置方式与优先级

优先级由高到低：**Runtime C/C++ API > CLI / GGML `params` > 环境变量 > JSON 配置文件 > 内置型号档案**。

### 3.1 环境变量速查（通用 `llama-server` / `metafluxd` / 插件）

| 变量 | 可选值 / 示例 | 说明 |
|---|---|---|
| `METAFLUX_POWER_MODE` | `auto` \| `efficiency` \| `performance` \| `custom` | 切换功耗模式 |
| `METAFLUX_POWER_EFFICIENCY_TIER` | `sweetspot`（默认） \| `eco_1100` | `0x1002:0x1900` 效能子档 |
| `METAFLUX_POWER_CONFIG` | `docs/operations/metaflux-power.radeon-780m-1900.json` | 型号特定 JSON 配置文件路径 |
| `METAFLUX_POWER_PPT_WATTS` | `33` / `55` | 目标封装功耗上限（W） |
| `METAFLUX_POWER_SCLK_MAX_MHZ` | `1900` / `1100` / `0` | SCLK 上限（0 表示不封顶） |
| `METAFLUX_POWER_MCLK_MIN_MHZ` | `937` | 最低 MCLK 保护（防止内存降频） |
| `METAFLUX_POWER_WAIT_POLICY` | `auto` \| `c6` \| `hybrid` \| `active` | 宿主等待策略 |
| `METAFLUX_POWER_SPIN_US` | `0`..`5000` | 自旋窗口（µs） |
| `METAFLUX_POWER_ENERGY_WEIGHT` | `0`..`255` | `hw_cost_model` 能耗权重 Q8.8 |
| `METAFLUX_POWER_BATCH_LIMIT` | `1`..`2048` | 命令合批上限 |
| `METAFLUX_POWER_SYSFS` | `auto` \| `off` \| `strict` | `off`=纯用户态，`auto`=降级，`strict`=只读报错 |
| `METAFLUX_POWER_ELEVATION` | `auto`（默认） \| `off` \| `helper` \| `pkexec` \| `bootstrap` | 遇 `EACCES` 权限处理策略：`auto`/`helper` 自动回退非交互 `metaflux-linux-priv-helper`；`pkexec` 允许桌面弹窗；`bootstrap` 首次交互装 udev；`off` 仅直写 |
| `METAFLUX_POWER_AUTO_BOOTSTRAP_UDEV` | `0`（默认） \| `1` | 显式启用运行态首次遇 `EACCES` 自动通过 `pkexec`/`sudo` 安装 udev 规则后重试直写 |
| `METAFLUX_LINUX_PRIV_HELPER` | `/usr/local/libexec/metaflux-linux-priv-helper` | 指定极薄 Linux 权限层 helper 绝对路径（默认自动发现，也兼容 `METAFLUX_POWER_HELPER`） |
| `METAFLUX_POWER_ALLOW_PLATFORM_PROFILE` | `0`（默认） \| `1` | 显式授权操作 ACPI `platform_profile`（退出自动还原） |
| `METAFLUX_POWER_PRESERVE_ON_EXIT` | `0`（默认） \| `1` | 退出时保留当前硬件态 |
| `METAFLUX_POWER_DRY_RUN` | `0` \| `1` | 仅计算并记录计划动作，不写入 sysfs |
| `METAFLUX_POWER_VERBOSE` | `0` \| `1` | 强制在 `auto` 模式下也输出功耗诊断行 |

### 3.2 极薄 OS 权限层（`os/linux/privilege` · 方案 A + B）

所有 Linux OS 权限与提权细节（`udev`、`tmpfiles`、`sudoers`、`polkit`、`EACCES` 回退）统一收口在位于 `platform/` 之外的独立顶层 OS 交互层 `os/linux/privilege` 中（零硬件/功耗业务语义），`platform/gpu/amd-power` 只做纯功耗策略消费：

```sh
# 1. 查看当前 Linux 组权限、helper 与 sysfs 可写状态
metaflux-priv status
metaflux-power-ctl status

# 2. 一次性授权安装 udev + ACPI tmpfiles + 窄白名单 sudoers/Polkit
#    （自动选用 direct / pkexec / sudo；之后运行态直写微秒级完成，零弹窗）
metaflux-priv grant --with-acpi

# 3. 也可在交互式运行态通过 opt-in 环境变量首跑自动安装 udev 并立刻重试直写：
METAFLUX_POWER_MODE=efficiency METAFLUX_POWER_AUTO_BOOTSTRAP_UDEV=1 llama-server ...

# 4. 一键回收所有 MetaFlux 托管的 Linux 权限规则
metaflux-priv revoke
```

> **安全边界**：`metaflux-linux-priv-helper` 为纯 C17 仅依赖 `libc.so.6` 的零 shell 二进制，仅暴露 4 个 Linux 权限原语（`check` / `write-sysfs` / `grant-rules` / `revoke-rules`）；root 态严禁路径覆盖参数，所有 `write-sysfs` 均按硬编码内核 sysfs 路径+值白名单校验，sudoers 经 `visudo -cf` 校验后原子落盘。打包模板统一位于 `packaging/common/99-metaflux-linux-gpu.rules`、`metaflux-linux-priv.tmpfiles`、`org.metaflux.linux-privilege.policy`、`metaflux-linux-priv.sudoers.example` 与 `packaging/nixos/module.nix`。

### 3.3 `metafluxd` 命令行示例

```sh
metafluxd --power-mode efficiency --power-config docs/operations/metaflux-power.radeon-780m-1900.json
metafluxd --power-mode efficiency --power-efficiency-tier eco_1100 --power-allow-platform-profile --power-elevation auto
metafluxd --power-mode performance
```

### 3.4 `llama-server` + `libggml-metaflux-vulkan.so` / `libggml-metaflux.so` 示例

```sh
# 效能优先（默认 sweetspot_standard）
METAFLUX_POWER_MODE=efficiency GGML_BACKEND_PATH=.../libggml-metaflux-vulkan.so llama-server ...

# 1~8 路极致低功耗（1100 MHz SCLK + 937 MHz 满带宽 MCLK）
METAFLUX_POWER_MODE=efficiency METAFLUX_POWER_EFFICIENCY_TIER=eco_1100 llama-server ...

# 性能优先
METAFLUX_POWER_MODE=performance llama-server ...
```

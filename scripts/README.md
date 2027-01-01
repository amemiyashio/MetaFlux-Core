# `scripts/` — MetaFlux 统一项目控制面与 CLI (`metaflux` / `mfctl`)

`scripts/metaflux` 是面向日常单机研发与运维的统一命令行入口，底层实现位于 `scripts/mfctl/`。它将仓库既有的脚本、构建预设、测试目标、守护进程、NVMe 控制工具、Nix GC 与只读 Harness 查询收口到一致的 CLI 契约、JSON 输出信封与退出码中。

---

## 设计边界 / Design Boundaries

- **纯 Python 3 标准库实现（Zero third-party dependencies）**：只依赖 Python 3 标准库，无需额外 virtualenv 或 pip 安装。
- **薄控制面（Thin delegation layer）**：不复制业务逻辑，直接委派给既有权威实现：
  - `tools/`（例如 `check-component-graph.py`、`nix-gc.sh`、诊断/校验脚本）
  - `packaging/build.py` 与 `packaging/launcher/metaflux-run`
  - `metaflux_nvme_ctl` 等已构建原生二进制
  - `cmake` / `ctest`（统一驱动 `tmp/build/*` 预设）
  - 只读 `.agent/repo_entry/repo_agentctl.py`（仅 `inspect`、`index`、`--verify` 等只读查询；不绕过 Harness 准入或修改 `.agent/repo-goal.json`）
- **独立于构建图与 11 层 DAG**：`scripts/` 不参与 CMake 构建，不属于 `L00 -> L10` 分层 DAG，也不注册或修改 `tests/architecture/registration.cmake`。
- **默认安全**：破坏性目录清理默认 dry-run，需显式 `--apply`，且强制拒绝受保护目录。

## 目录结构 / Layout

| 路径 | 职责 |
| --- | --- |
| `scripts/metaflux` | 可执行 CLI 入口（薄启动器，调用 `mfctl`） |
| `scripts/mfctl/` | 纯 stdlib 控制面子模块（参数解析、JSON 信封、子命令委派） |
| `scripts/tests/test_mfctl_unit.py` | 控制面单元测试（离线 mock/契约验证） |
| `scripts/tests/test_mfctl_smoke.py` | 只读端到端冒烟测试（调用真实 `scripts/metaflux` CLI） |
| `scripts/README.md` | 本文档 |

---

## 全局选项 / Global Flags

全局选项既可放在子命令之前，也可放在子命令之后（例如 `./scripts/metaflux --json status` 与 `./scripts/metaflux status --json` 均返回合法 JSON）：

| 选项 | 说明 |
| --- | --- |
| `--json` | 输出 JSON envelope v1（便于脚本、CI 与 Agent 解析） |
| `--dry-run` | 仅打印/返回将要执行的命令与检查计划，不产生副作用 |
| `--verbose` | 输出更详细的底层命令与诊断上下文 |
| `--nix` | 通过固定 Nix 开发环境执行底层命令 |
| `--version` | 输出 CLI 版本号并退出 |
| `-h`, `--help` | 输出命令帮助并退出 |

---

## 命令参考 / Command Reference

| 命令 | 语法 | 说明 |
| --- | --- | --- |
| `doctor` | `doctor [--quick] [--build-profile wc\|vu\|provider]` | 环境、工具链、GPU/驱动与关键构建目录自检；`--quick` 跳过耗时探测 |
| `env` | `env [--shell default\|vulkan-runtime\|pytorch-baseline]` | 展示当前或指定 Nix shell 配置、关键环境变量与可执行路径 |
| `status` | `status` | 汇总工作区状态、主要构建目录、守护进程与近期诊断摘要 |
| `build` | `build [all\|wc\|vu\|provider\|<preset>] [--jobs N] [--target T] [--configure]` | 调用 CMake 预设构建单目标或批量目标；`--configure` 强制重新配置 |
| `clean` | `clean <target> [--apply]` | 清理 `tmp/build/<target>`；默认仅预览，须 `--apply` 才实际删除。**受保护目录**（强制拒绝，退出码 `2`）：`dev`、`generic-release`、`release`、`vulkan`、`vulkan-uni`、`vulkan-worker-check` |
| `test` | `test <cli\|provider\|vu\|wc\|pytorch\|pytorch-one\|all> [--filter REGEX]` | 运行对应测试套件或 CTest 子集，支持 `--filter` 正则过滤 |
| `graph` | `graph [all\|wc\|vu\|provider] [--layout]` | 委派 `tools/check-component-graph.py` 校验 `L00 -> L10` 分层 DAG；`--layout` 附加目录布局检查 |
| `syncval` | `syncval [core\|pytorch] [--filter REGEX]` | 在 Vulkan SyncVal 校验层下运行核心或 PyTorch 回归测试 |
| `audit` | `audit [elf\|symbols\|contributors\|all]` | 执行 ELF 依赖检查、导出符号检查与提交者身份审计 |
| `daemon` | `daemon <start\|stop\|status\|logs> [metafluxd\|kvd]` | 启停、查看状态与日志（`metafluxd`、`kvd`） |
| `nvme` | `nvme <probe\|self-check\|show-config\|fstrim-status>` | 委派 `metaflux_nvme_ctl` 进行 NVMe 探测、自检、配置与 fstrim 状态查看 |
| `run` | `run [opts] -- <cmd...>` | 委派 `packaging/launcher/metaflux-run` 在受控运行时环境下启动目标命令 |
| `bench` | `bench <215\|217\|conv2d\|vision\|all19> [--out PATH] [--compare PATH]` | 运行指定基准项，支持结果落盘 (`--out`) 与基线对比 (`--compare`) |
| `soak` | `soak [--duration SEC] [--workload mixed\|nvme\|pytorch\|daemon] [--interval SEC] [--max-iters N] [--out PATH]` | 运行长时间稳定性 soak 循环并可选导出 JSON/报告 |
| `nix` | `nix <status\|doctor\|pin\|prune\|run>` | 委派 `tools/nix-gc.sh` 与 Nix GC 工具执行状态检查、固定 GC root 与清理 |
| `git` | `git <status\|check-identity\|commit\|push-all>` | 仓库 Git 状态、提交者身份校验、规范化提交与多远端推送 |
| `package` | `package <complete\|provider>` | 委派 `packaging/build.py` 构建完整包或 provider 包 |
| `harness` | `harness <inspect\|index\|verify-index>` | 只读委派 `.agent/repo_entry/repo_agentctl.py` 查看 Harness 状态、索引与索引一致性校验 |

---

## JSON 输出信封 / JSON Envelope v1

使用 `--json` 时，stdout 输出单个合法 JSON 对象：

```json
{
  "schema_version": 1,
  "command": "status",
  "ok": true,
  "exit_code": 0,
  "duration_ms": 12.4,
  "data": {},
  "errors": []
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `schema_version` | `int` | 固定为 `1` |
| `command` | `string` | 解析后的子命令标识（如 `status`、`doctor`、`clean`） |
| `ok` | `bool` | 是否执行成功（与 `exit_code == 0` 一致） |
| `exit_code` | `int` | 与进程退出码一致 |
| `duration_ms` | `number` | 命令执行耗时（毫秒，非负） |
| `data` | `object` | 命令结构化输出载荷 |
| `errors` | `list` | 失败或告警时的结构化错误信息列表 |

---

## 退出码 / Exit Codes

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `1` | 运行时失败（构建/测试/检查/子进程返回非零） |
| `2` | 用法或策略错误（非法参数、受保护目录拒绝清理等） |
| `3` | 依赖或前置环境缺失（工具、构建目录或二进制不可用） |
| `130` | 用户中断（`SIGINT`） |

---

## Agent Hook 包装说明 / `repo_write_hook.py` Note

在仓库 Agent 会话中执行任何 shell 命令时，必须经由 `.agent/repo_entry/repo_write_hook.py` 包装（Codex/Claude 的 `PreToolUse` hook 会自动改写；直接终端调用需手动加上前缀）：

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- ./scripts/metaflux --json status
python3 -B .agent/repo_entry/repo_write_hook.py -- ./scripts/metaflux --json doctor --quick
python3 -B .agent/repo_entry/repo_write_hook.py -- ./scripts/metaflux --dry-run --json build all
```

`scripts/metaflux harness ...` 仅执行只读查询（`inspect`、`index`、`verify-index`）；正式产品任务执行与交付仍须通过 Harness `run --repo-execute`、`settle` 与 `deliver`。

---

## 日常单机运维示例 / Copy-Paste Examples

```sh
# 1. 快速健康检查与工作区总览
./scripts/metaflux doctor --quick
./scripts/metaflux status
./scripts/metaflux status --json

# 2. 预览与执行构建（仅示例）
./scripts/metaflux --dry-run build all
./scripts/metaflux build wc --jobs 8
./scripts/metaflux build provider --target all --configure

# 3. 清理过期构建目录（默认预览；受保护目录会被 exit 2 拒绝）
./scripts/metaflux clean b999-test
./scripts/metaflux clean b999-test --apply
./scripts/metaflux clean vulkan-worker-check --apply   # 拒绝：exit 2

# 4. 架构图、测试与 SyncVal
./scripts/metaflux graph all --layout
./scripts/metaflux test cli
./scripts/metaflux test pytorch --filter "linear"
./scripts/metaflux syncval core --filter "copy"

# 5. 审计、守护进程与 NVMe 探测
./scripts/metaflux audit all
./scripts/metaflux daemon status metafluxd
./scripts/metaflux daemon logs kvd
./scripts/metaflux nvme probe
./scripts/metaflux nvme show-config

# 6. 通过 metaflux-run 启动命令、基准与 soak
./scripts/metaflux run -- env
./scripts/metaflux bench 215 --out tmp/bench-215.json
./scripts/metaflux --dry-run soak --duration 60 --workload mixed --interval 5

# 7. Nix 卫生、Git 身份检查、打包与只读 Harness
./scripts/metaflux nix status
./scripts/metaflux git check-identity
./scripts/metaflux --dry-run package provider
./scripts/metaflux harness inspect
./scripts/metaflux harness verify-index

# 8. 交互式控制台、实时看板、快捷别名、补全与全局安装
./scripts/metaflux                     # 在 TTY 下直接进入交互控制控制台
./scripts/metaflux shell               # 显式打开交互控制台（支持 Tab 补全与数字菜单 1..9）
./scripts/metaflux watch --interval 2  # 实时刷新状态、磁盘条与温度看板
./scripts/metaflux check               # 一键快检（doctor + graph all + audit elf + git）
./scripts/metaflux up                  # 快捷启动 metafluxd（down 停止，ps 查看状态）
./scripts/metaflux --no-color doctor   # 关闭 ANSI 彩色输出
./scripts/metaflux install-cli         # 预览安装软链到 ~/.local/bin/metaflux（加 --apply 生效）
eval "$(./scripts/metaflux completion bash)"   # 或 zsh / fish
```

### 可选配置文件 / Optional CLI Config

可按需在仓库根目录 `.metaflux.toml` 或 `${XDG_CONFIG_HOME:-~/.config}/metaflux/cli.toml` 存放本地默认项（纯 stdlib `tomllib` 解析，缺失时零影响）。

---

## 验证 / Verification

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  python3 -B -m unittest discover -s scripts/tests -p 'test_mfctl_*.py' -v
```

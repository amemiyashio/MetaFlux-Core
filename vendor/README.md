# 第三方 GPU 诊断组件

在仓库根目录执行 `vendor/materialize-gpu-tools --check`。Nix 将已固定版本的供应商包链接到
`vendor/gpu-tools/`，其中 `bin/` 是可执行入口。Git 跟踪包定义和安装脚本；生成的包目录是本机的 Nix GC root。
每个包目录都指向完整的 Nix 包输出。

| 包目录（相对于 `vendor/gpu-tools/`） | 用途 | 版本 |
| --- | --- | --- |
| `amd/rocr-runtime` | HSA 运行库，提供队列 profiling 和 dispatch 硬件起止时间 | 7.2.3 |
| `amd/rocminfo` | 枚举 GPU agent、CU 和系统时间戳频率 | 7.2.3 |
| `amd/rocprofiler-sdk` | ROCprofiler SDK，提供 `rocprofv3` 与 `rocprofv3-avail` | 7.2.3 |
| `umio-yasuno/amdgpu_top` | 采样 AMDGPU 的 GRBM、GRBM2 和传感器 | 0.11.5 |

AMD 包使用项目 `flake.lock` 固定的 nixpkgs。`amdgpu_top` 使用单独锁定的 nixpkgs 快照，以匹配原始 780M 诊断的工具版本。
本机上一轮实测中，ROCr 可读取 dispatch 时间，ROCprofiler-SDK 7.2.3 对 gfx1103 的 PMC 枚举为空。

```sh
vendor/gpu-tools/bin/rocminfo
vendor/gpu-tools/bin/rocprofv3 --list-avail
vendor/gpu-tools/bin/amdgpu_top --apu --single -J -n 1
```

已有诊断回放按 `PATH` 查找板级采样器。可为单次回放指定供应商目录。

```sh
PATH="$PWD/vendor/gpu-tools/bin:$PATH" python3 -B tmp/bench/20261118-gfx1103-hwdiag/replay.py tmp/bench/hwdiag-vendor-repeat
```

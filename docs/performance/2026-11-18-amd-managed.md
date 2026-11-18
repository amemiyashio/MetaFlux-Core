# 托管 CUDA 到 AMD 的完整链路基线 · 2026-11-18

继 [Session 到原生 worker 的配对测量](2026-11-18-amd-upper.md) 后，本轮纳入 CUDA Driver
适配、memfd 提交和 `metafluxd`。目标是测出该组合在单请求同步完成语义下的额外成本，
为 [AMD 上层接入设计](../architecture/module-layout.md#amd-直连与上层接入) 提供基线。

## 测量边界

- 原生组从 `ExecutionRoute::launch` 调用 AMD worker。托管组调用 `cuLaunchKernel` 后立刻
  `cuStreamSynchronize`，经 `metafluxd` 和 `RuntimeSession` 到同一 AMD AddU32 实现。
- 用相同 PTX 文件、输入、逻辑网格和完成语义，分别处理 63 和 4095 个元素。托管组使用
  CUDA 分配对象，原生组使用宿主缓冲。两条路径各自完成所需的底层缓冲准备和队列操作。
- 每个计分区间连续执行 256 次。每区间更新输入、设置末尾哨兵，并在计时窗口外核对读回。
  每种追踪模式各三个新客户端/daemon 进程，每个进程、每种规模含 20 对交替区间。
- 全链路 wall 计时从已经准备好的缓冲开始，包含提交至同步完成。另记录托管 `cuLaunchKernel`
  入口到返回的累计耗时。后者反映 API 入队返回，剩余 wall 包含同步、跨进程协调、执行及
  少量计时循环开销。线程 CPU 时间只覆盖客户端线程，远端 daemon 的 CPU 成本另行归因。
- 对开启和关闭 daemon 逐请求追踪分别测量，固定同一设备、缓冲大小和请求顺序规则。
  追踪组要求全部 warmup 及计分请求都出现唯一的 AMD 完成记录。

## 结果

下表为关闭逐请求追踪的基线，每种规模 60 对区间，单位为每次调用的微秒。
各模式列取区间均值的中位数，增量列取配对差值的中位数。

| 元素 | 原生同步完成 | CUDA 入队返回 | 托管同步完成 | 托管配对增量 | 配对增量 p10–p90 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 63 | 9.35 | 3.56 | 2115.57 | +2106.04 | 2101.96–2109.68 |
| 4095 | 10.58 | 3.56 | 2117.73 | +2106.72 | 2102.70–2110.82 |

托管客户端线程 CPU 时间约为 56.9 μs/次，配对增量为 +47.61 和 +46.45 μs。
开启逐请求追踪时，托管同步完成约为 2121.84 和 2125.49 μs，与关闭时的各组中位数
分别相差 +6.28 和 +7.76 μs。连续三个追踪运行各记录 10,752 次唯一 AMD 完成，
总计 32,256 次，全部区间的数值及哨兵通过校验。关闭追踪的运行采用相同请求与设备配置。

## 空闲等待的定位

[`metafluxd` 的 Session 循环](../../services/metafluxd/src/server.cpp)先尝试消费 ring，
空闲时对控制 socket 执行最长 2 ms 的 `poll`。客户端向 memfd ring 发布时使用共享
futex 状态通知等待读取者。当前 Session 睡在控制 socket 上，收到新的 ring 请求后，
仍可能等到控制 socket 超时才再次消费共享队列。

单独对原 CUDA Add/Copy 用例做系统调用追踪时，daemon 工作线程对控制 socket 的
`poll(..., 2)` 等待了 2.083 ms 后超时，随后记录第 7 个请求的 AMD 完成，再执行
futex 唤醒并返回完成。该轨迹用于定位等待，表中时间来自无 syscall 追踪运行。
两种规模的完整链路都多出约 2.106 ms，下一阶段应验证提交队列可以直接唤醒服务执行，
并在同样的同步条件下复测。此基线覆盖单个在途请求，批量队列与整模推理另行测量。

参考数据保存在 `tmp/bench/amd-managed-baseline/`，包含全部模式与独立 syscall 日志。
`result.json` SHA256 为 `85dd267f30a1e4a907e2023384a5ef711c6796f2e1d8f859f6ab01e7d8907a50`。
`poll.strace` SHA256 为 `e1e9ab0486ed421e30aac0172590d0da57aecc9284acdac5ce1811d398c9810f`。

## 复现

```sh
python3 -B agent/repo_entry/repo_write_hook.py -- \
  nix develop . --ignore-environment --keep HOME --keep USER --command \
  python3 -B benchmark/amdgpu_rdna3_kfd_direct/amd_upper_pair.py --check-managed
```

以 Release/LTO 配置构建并启用 AMD worker。客户端通过私有目录内的空缺设备路径选择
memfd 回退。脚本在 `tmp/bench/`
保留每轮 CSV、客户端输出、daemon 日志以及汇总 JSON。

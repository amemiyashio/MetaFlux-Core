# 常驻推理、饱和度定位与空图修复 · 2026-11-09

这轮实验沿用已归档的 Qwen2.5-7B / ggml / MetaFlux 同步 KFD 路线，实际运行常驻服务、并发请求、不同输入长度和固定 token 图重放。初始测量保留原生产源码，随后根据实测失败修复 ggml 空节点处理，并复验失败场景。原 >50 token/s 目标未晋级。

以下常驻、输入长度、并发、设备状态和重放表为**修复前基线**；后面的修复与复验记录单独给出修复后结果。失败原始文件完整保留，未用后续成功覆盖。

## 修复前：常驻模型带来的实际收益

每个服务一次 64-token 请求预热，随后短提示词生成 128 tokens，重复三次。API 请求明确关闭 prompt cache，全部计分请求 cache_n=0；权重与服务进程保持常驻。

| 后端 | decode token/s | 首段文本延迟 秒 | 完整请求 秒 | 含 prompt 的吞吐 token/s |
| --- | ---: | ---: | ---: | ---: |
| CPU，1 slot | 5.768 | 5.572 | 27.590 | 4.639 |
| MetaFlux，1 slot | 9.984 | 0.940 | 13.667 | 9.366 |

表中为三次观测中位数。相同本轮协议下，MetaFlux decode / CPU 为 **1.731×**，完整请求耗时比 CPU / MetaFlux 为 **2.019×**。

从启动进程到 health ready：CPU **3.013 秒**，MetaFlux **26.556 秒**；每个启动配置只采样一次。MetaFlux 启动后复用同一模型成功完成七个请求（含预热），随后 512-token 请求失败；短请求未重复承担启动打包。

上轮独立 MetaFlux 进程中位耗时 41.164 秒；本轮常驻短请求 13.667 秒。这是不同生命周期口径，体现复用意义，不作为同条件 kernel 加速比。本轮客户端 API 的 decode 用 127 个生成步骤 / predicted_ms（首 token 来自 prompt logits）；上轮 CLI 为其自身计时口径，也不将二者的小差异视为实现提速。

## 修复前：输入长度扫描

40/128-token 各三次重复，输出均为 128 tokens。512-token 首次请求失败，随后两次原计划重复未执行，另起服务做带失败节点追踪的独立复现。40-token 为同一格式化聊天提示词，128/512-token 为固定仓库语料的精确 token 前缀；内容与长度同时改变。

| 输入 token 数 | decode token/s | 首段文本延迟 秒 | 完整请求 秒 | 含 prompt 的吞吐 token/s |
| --- | ---: | ---: | ---: | ---: |
| 40 | 9.984 | 0.940 | 13.667 | 9.366 |
| 128 | 9.964 | 1.519 | 14.257 | 8.978 |
| 512 | 失败 | — | — | — |

## 修复前：并发扫描

同一 4-slot 服务，分别提交 1/2/4 个同时到达的请求，三轮顺序为 1→2→4、4→2→1、1→2→4；每请求生成 128 tokens。总吞吐 = 全部实际输出 token / 从同时放行到全部请求结束的墙钟时间，包含 prompt、调度和传输。它与单请求 decode 分开报告。

| 并发 | 每请求 decode 中位数 token/s | 首段文本延迟 秒 | 全组结束 秒 | 总吞吐 token/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 8.502 | 1.153 | 16.100 | 7.950 |
| 2 | 5.019 | 1.760 | 27.044 | 9.466 |
| 4 | 失败 | — | — | — |

成功配置先汇总同组请求，再取三轮中位数；4 路三轮全部失败，未记录有效吞吐。原始请求级数据完整保留。4-slot 服务启动和内存容量配置与 1-slot 不同，主并发比较使用同一个 4-slot 服务。并发收益仅适用于此短提示词、128-token 输出负载，尚未构成一般负载下的容量/SLO 保证。

## 修复前运行状态：是否跑满

以 100 ms 目标间隔读取 gfx1103 对应 sysfs 状态和服务进程 CPU 时间。下表只使用全部请求已出现首段文本之后到组结束的样本，减少 prompt 阶段混入。GPU busy 为整设备驱动采样；CPU 核数等效为进程 CPU 秒 / 墙钟秒，包含计算、轮询及线程池活动。

每组先汇总，再对三组的 busy 均值、频率中位数和 CPU 等效核数取中位数；温度列取所有计分组的最高值。

| 配置 | GPU busy 均值 % | GPU 频率中位数 MHz | 进程 CPU 核数等效 | 温度最高值 °C |
| --- | ---: | ---: | ---: | ---: |
| CPU 单请求 | 0.06 | 800 | 8.00 | 64 |
| MetaFlux 单请求 | 69.48 | 985 | 5.30 | 59 |
| MetaFlux 4-slot，并发 1 | 67.40 | 800 | 7.87 | 61 |
| MetaFlux 4-slot，并发 2 | 66.12 | 837 | 7.99 | 63 |

GPU busy 不是 CU 占用率、算力利用率或 DRAM 带宽利用率；较高 busy 也可能包含访存等待。频率不是固定控制变量，动态功耗策略保持原状。采集的 power1_average/input 亦保留原值，但未校准传感器域，不用于宣称 GPU 单独功耗或能效。CPU 进程占用还包含 KFD/线程池等待，不直接等同于 CPU fallback 算子成本。

## 修复前固定 token 重放：拷贝与提交到完成

使用现有 serving_selection.cpp，MF_REPO_MEMORY_TIMING=1、MF_METAFLUX_ASYNC=0。每配置独立进程两次；加载/打包与预热在计时窗外。prefill 一次处理固定 512 tokens；decode 在固定 128-token prompt 后执行 256 个逐 token 步骤。该工具检查末次全部 logits 为有限值；这项检查不等价于与参考模型逐元素或质量一致。

| 重放 | ubatch | 秒（两次中位数） | token/s | buffer copy % | submit→fence % | 未归入两计数器 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| client-prefill | 64 | 失败，2 次均无有效计时 | — | — | — | — |
| client-prefill | 128 | 失败，2 次均无有效计时 | — | — | — | — |
| client-decode | 64 | 失败，2 次均无有效计时 | — | — | — | — |
| client-decode | 128 | 30.199 | 8.477 | 0.01 | 72.22 | 27.76 |

submit→fence 是主机侧围住同步提交及等待的累计时间，包含驱动提交、GPU 执行和等待完成；它不是纯调度税，也不是纯 GPU kernel 时间。buffer copy 仅覆盖已有埋点，余项包括 CPU 算子、图调度、采样外的数据处理等；本轮未将余项进一步精确归因。埋点打开本身也有开销，故与无埋点常驻生成分开看。

## 已修复的实际故障

512-token 输入的独立追踪定位到 `GGML_OP_ADD`，F32，`ne=3584,0,1,1`。首个不需要输出 logits 的 microbatch 产生零行残差节点；原 ggml adapter 接收其形状，执行时又因元素数为零返回失败，继而报 graph_compute=-1 / llama_decode=-3。4 路短请求合计 160 prompt tokens、以及 ubatch=64 下 128-token 预热，均跨越 microbatch，重现了同类失败。成功的 40/128-token 单批次原始记录及所有失败文件均保留。

修复仅在 `metaflux_backend_graph_compute` 的节点循环加入 `ggml_is_empty(node)` 跳过逻辑，遵循固定客户端 CPU 后端已有的空张量 no-op 语义；数学 kernel、队列同步和张量布局均未改动。新增回归通过真实 ggml API 构建空 ADD/MUL 图，不分配存储；再把空节点放在正常加法前后，重复执行并校验正常输出及输入未被修改。

同一新增回归二进制加载旧模块：既有数值项通过，空图项复现失败，退出 1；加载修复模块：空图、混合图、既有 norm/elementwise/masked-attention 全部通过，退出 0。W4 路由回归也通过。旧模块预期失败是负对照，未记成旧功能成功。

## 修复后的真实模型复验

使用独立输出目录及重新构建的 MetaFlux 模块，客户端和模型保持相同。单 slot 运行一次短请求对照、三次 512-token 输入；4-slot 运行三次四请求并发。各服务先预热一次。全部实际请求生成指定 token 数、cache_n=0、未截断。

| 场景 | 修复前 | 修复后 | 每请求 decode token/s | 首段文本 秒 | 全组结束 秒 | 总吞吐 token/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 单 slot，40-token 输入 | 正常 | 1/1 组成功 | 9.121 | 0.924 | 14.847 | 8.621 |
| 单 slot，512-token 输入 | 原始及独立复现均失败 | 3/3 组成功 | 8.404 | 6.598 | 21.711 | 5.896 |
| 4-slot，4 路并发 | 3 组均失败 | 3/3 组成功 | 3.004 | 3.487 | 45.753 | 11.191 |

修复后 4 路生成期间，三轮 GPU busy 均值为 65.00–65.90%，进程 CPU 为 7.90–8.00 核等效。并发恢复可用并未使 GPU 持续满忙。

三次配置给出中位数；短请求对照仅一次，生成文本与修复前同配置首轮逐字相同，未据此作完整质量等价、性能回归或提速判定。本修复解决执行正确性边界，不宣称提高原来已成功路径的吞吐。修复后没有重新扫描所有 CPU/1/2 路配置，也没有将不同采样窗口的性能差异归因于五行空节点检查。

固定 token 重放已对 prefill/decode × ubatch 64/128 各重新执行两次，八次全部完成并通过末次 logits 有限值检查：

| 重放 | ubatch | 修复前 | 修复后 秒 | token/s | buffer copy % | submit→fence % | 其余 % |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| client-prefill | 64 | 2/2 失败 | 9.550 | 53.611 | 0.02 | 64.36 | 35.62 |
| client-prefill | 128 | 2/2 失败 | 6.716 | 76.238 | 0.02 | 53.91 | 46.07 |
| client-decode | 64 | 2/2 失败 | 30.390 | 8.424 | 0.01 | 72.29 | 27.70 |
| client-decode | 128 | 2/2 成功 | 30.164 | 8.487 | 0.01 | 72.09 | 27.90 |

修复后共 13 个受监督作业：1 个旧模块负对照、2 个修复模块数值回归、2 个服务复验和 8 个固定 token 重放。除负对照预期退出 1，其他全部退出 0；无超时、设备 reset、KFD 残留或子进程残留。上述图重放仍不是完整质量等价验收。

## 判断与下一步优化顺序

1. **常驻模型已证明有价值。** 模型加载和打包只在服务启动阶段承担，后续请求复用；推荐命令已指向修复后的归档模块。
2. **先补执行边界，再扩大吞吐。** 本次跨 microbatch 的空节点故障已经修复并经过真实失败场景复验。以后增加上下文、多序列或不同模型时，应保留相应图形状和输出正确性检查。
3. **单流尚无“跑满”证据。** 初始单流 GPU busy 约 69.5%，动态频率明显变化；这说明设备并非持续繁忙，但并未识别算力、访存、驱动或 CPU 的独立上限。4-slot 配置的 1/2 路 CPU 进程活动接近 8 核等效，并发 2 路仅带来约 19% 总吞吐提升，扩大并发存在延迟代价。
4. **下一轮应细分提交等待和 CPU 图执行。** 固定重放的 buffer-copy 埋点占比很小；submit→fence 计时占主要部分，却包含 GPU 执行。应进一步区分实际 kernel 时间、host 提交/等待、图切换与 CPU 算子，优先优化测到的大项。本轮没有直接启用尚属诊断路径的异步模式。
5. **性能与质量目标保持原口径。** 并发总吞吐不等于单流 decode，短期复验不等于持续 >50 token/s；完整 PPL/质量与正式成对性能资格仍保留，未用这些实验替代。

[修复后结构化结果与 SHA-256](../../tmp/bench/20261109-resident-saturation-fixed/results.json)、[修复后命令和健康记录](../../tmp/bench/20261109-resident-saturation-fixed/executions.json)、[源码差异、输入与二进制身份](../../tmp/bench/20261109-resident-saturation-fixed/input-identities.json)、[旧模块负对照](../../tmp/bench/20261109-resident-saturation-fixed/regression-old-module.stdout)、[修复模块回归](../../tmp/bench/20261109-resident-saturation-fixed/regression-fixed-module.stdout)、[512-token 原始失败节点](../../tmp/bench/20261109-resident-saturation/metaflux-slots1-probe512-server.stderr)。

## 配置、复现与证据

- 初始生产源码基线 bcd8cb13e13cd8377a4b4b52654d627a433899ee；工具链为仓库固定 Nix rocm。初始 MetaFlux 模块和完整客户端包复用上一轮输入并逐文件 SHA-256 校验；修复后重新构建模块及回归测试，源码差异与文件哈希见修复后 input-identities.json。诊断图重放工具的源码保持原样。
- Qwen2.5-7B-Instruct Q4_K_M 两片模型；身份沿用上一轮完整模型哈希，见 input-identities.json。本轮未再次全量哈希模型文件。
- 每 slot context=1024，batch=512，ubatch=128，threads=8；MetaFlux0 / ngl=28 / W4，同步模式；CPU 为 device=none / ngl=0。seed=42，temperature=0，ignore_eos=true，cache_prompt=false。
- 固定 token 重放的 context=512，ubatch=64/128，与常驻服务分开记录。
- 设备工作持有仓库共享 GPU 锁串行执行；使用现有 gpu_acceptance observer 检查 reset flags、KFD 残留及子进程清理。桌面其他活动未隔离，100 ms 主机采样会引入少量额外负载。
- 修复前共 3 个常驻服务测量作业、8 个固定 token 重放进程，另加 1 个 512-token 失败诊断服务。失败列表见初始结构化结果；失败项不算作吞吐成绩。全部进程无超时，reset flags 为零、无残留；成功请求的 token 数和 cache 条件通过。没有进行 20 对正式性能资格对比或完整 8704-token 质量验收。

推荐先采用模型常驻的单请求配置，启动参数与本轮已实测完全对应：

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop .#rocm --ignore-environment --keep HOME --keep USER \
  --keep TMPDIR --keep TMP --keep TEMP --keep XDG_CACHE_HOME --command env \
  LD_LIBRARY_PATH="$PWD/tmp/bench/20261109-system-baseline/inputs/client" \
  METAFLUX_CLIENT_DIR="$PWD/tmp/bench/20261109-system-baseline/inputs/client" \
  GGML_BACKEND_PATH="$PWD/tmp/bench/20261109-resident-saturation-fixed/libggml-metaflux.so" \
  MF_METAFLUX_WEIGHTS=w4 MF_METAFLUX_ASYNC=0 \
  tmp/bench/20261109-system-baseline/inputs/client/llama-server \
  -m benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8081 --device MetaFlux0 -ngl 28 \
  -t 8 -tb 8 -c 1024 -np 1 -b 512 -ub 128 --no-repack --no-webui
```

正式复现实验使用新输出目录，按 resident-worker.py 中的请求体、预热和采样协议执行；并发配置为 -c 4096 -np 4。上述客户端归档和原始证据在本机忽略目录中，不随 Git 拉取分发。应保持同一固定客户端 ABI；完整命令、端口、环境和响应在各 server result 内。

[结构化结果及文件哈希](../../tmp/bench/20261109-resident-saturation/results.json)、[测量驱动](../../tmp/bench/20261109-resident-saturation/run-experiments.py)、[常驻请求与采样](../../tmp/bench/20261109-resident-saturation/resident-worker.py)、[进程健康记录](../../tmp/bench/20261109-resident-saturation/executions.json)、[输入身份](../../tmp/bench/20261109-resident-saturation/input-identities.json)。逐请求 SSE、完整文本、100 ms telemetry、stdout/stderr 均由 results.json 的 SHA-256 清单引用。

相关实现入口：[ggml 图执行](../../adapters/ggml/src/ggml_metaflux_backend.c)、[同步提交计时](../../runtime/execution/src/dispatch_queue.c)、[KFD bridge](../../execution/amd/kfd/bridge/src/bridge.c)、[固定 token 测量](../../adapters/ggml/tests/serving_selection.cpp)。

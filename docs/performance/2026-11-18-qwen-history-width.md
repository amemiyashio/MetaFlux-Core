# Qwen 单模型历史候选与并发实测

目标模型为 Qwen2.5-7B-Instruct Q4_K_M，设备为 Radeon 780M/gfx1103。服务端、MetaFlux 模块、
模型分片沿用上一轮自动草稿实验的冻结输入。KFD/HSA 是模型的 GPU 执行路径。
三个模式都只加载一份 7B 模型，卸载 29/29 层并打包 189 份权重。
两组历史候选在 CPU 上查找最近 4 个 token 的匹配后缀，最多取 7 或 15 个候选，交给目标模型验证。
这移除了第二个模型、草稿 KV、在线校准和补齐。历史搜索、目标验证和提交同步仍占用时间。

## 单请求

三组轮换启动顺序和提示顺序，共 9 个新服务进程，27 个计分响应，每个生成 128 个 token。
共用单 CPU 线程、零轮询、同步队列、相同 prompt cache 设置与贪心采样。
每个响应的 token ID 和文本与冻结普通解码一致。设备健康、进程退出与超时检查均通过。
下表的绝对值是三个进程的中位数，吞吐与能耗增减是三次组内比值的中位数。

| 请求 | 候选上限 | 解码 token/s | 整请求 token/s | 配对整请求变化 | SoC J/token 变化 | 整请求 GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| explain | direct | 14.49 | 13.44 | +0.00% | +0.00% | 93.4% |
| explain | 7 | 14.82 | 13.72 | +2.07% | -1.20% | 93.4% |
| explain | 15 | 14.80 | 13.71 | +1.98% | -1.05% | 93.5% |
| code | direct | 14.44 | 13.35 | +0.00% | +0.00% | 93.4% |
| code | 7 | 16.34 | 14.95 | +12.00% | -8.90% | 93.1% |
| code | 15 | 15.94 | 14.60 | +9.51% | -6.74% | 93.1% |
| copy | direct | 13.60 | 9.47 | +0.00% | +0.00% | 93.8% |
| copy | 7 | 39.04 | 17.23 | +81.66% | -43.12% | 93.7% |
| copy | 15 | 38.39 | 17.08 | +80.55% | -42.82% | 93.9% |

7 候选时，服务端记录的生成候选函数平均耗时范围为每次 2.08–2.17 微秒，
以每进程累计计时除以调用次数，包含预热。这个计数只覆盖生成候选函数。整请求指标还覆盖
验证多余候选、请求准备、采样和同步。GPU busy 是驱动读数，峰值算力和物理带宽利用率需要独立计数。

## 多请求

另用相同的 7B 模型、客户端和适配器，在普通解码下分别启动 4、8、16 个槽位。总上下文为 4096。
每种配置启动一个进程，预热后各跑两轮同时到达的解释请求，每请求 128 个 token。此处衡量总吞吐与
单请求速度的权衡。两个轮次共用一个已预热进程。

| 并发 | 总吞吐 token/s（两轮） | 每请求解码 token/s（轮内中位数） | GPU busy（两轮） | 输出一致请求数 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 40.30 / 40.30 | 11.82 / 11.51 | 89.10 / 91.65% | 8/8 |
| 8 | 52.05 / 53.32 | 7.65 / 7.68 | 90.58 / 92.20% | 16/16 |
| 16 | 53.13 / 53.03 | 3.73 / 3.79 | 91.66 / 93.26% | 32/32 |

## 使用与复核

单路使用 `adapters/ggml/serve-qwen-history.sh MODEL.gguf` 即可启动。它直接 exec 服务端，默认定位项目标准构建产物。
独立启动此入口的代码请求生成了与基线相同的 128 个 token 和文本，并成功接受历史候选。
该次响应、服务端日志和退出健康记录在 `tmp/bench/20261118-qwen-history-width/launcher/`。
要复用本机计分二进制，在项目的 ROCm 开发环境中运行以下命令。

```sh
GGML_BACKEND_PATH="$PWD/tmp/bench/20261118-gpu-native-draft/inputs/native-norm.so" \
METAFLUX_CLIENT_DIR="$PWD/tmp/build/llama.cpp-adaptive-draft/client/bin" \
adapters/ggml/serve-qwen-history.sh \
  benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
```

在本轮短请求中，7 个候选使三种负载的整请求吞吐均高于直接解码和 15 候选。
需要服务多个独立请求时，普通解码的 8 路与 16 路总吞吐接近。8 路下每请求解码速度约为 16 路的两倍。
并发计分使用普通解码参数 `--spec-type none -np 8 -c 4096`，8 路历史候选的吞吐仍待独立测量。

在当前原生 Qwen 启动命令中，移除独立草稿模型参数，使用以下服务端参数可启用 7 个历史候选。
完整客户端参数和环境见原始数据的 `pair0-7/configuration.json`。普通解码使用 `--spec-type none`。

```sh
--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 7
```

同一固定 ROCm 开发环境中运行 `python3 -B benchmark/gpu_weight_cache/history_width.py --run --output tmp/bench/history-repeat` 可重做单路计分。

原始单路结果位于 `tmp/bench/20261118-qwen-history-width/v1/results.json`，SHA256 为 `8841c8a76bba6579f19da52b12a7447b813cdc1ada7c2667c88f73a16d0b3d04`。
并发结果位于 `tmp/bench/20261118-qwen-history-width/parallel/result.json`，SHA256 为 `fa9fecd9d536a8776c99756a93fa83e2edf18a3e5db8ddbc2c90b5c8d2397fdc`。
同目录上一级保留并发采集脚本，各槽位目录保留流式输出、完整请求、配置、功耗及设备健康。

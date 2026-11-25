# AMD direct 性能实验经验

首批蒸馏日期：2026-11-08。范围：历史带宽工作树及其保留的开发实验、
性能诊断、MLPerf Client 接入和存储清理证据。本文是经验说明，不是新的
产品验收、合同变更或正式恢复授权；也没有重新运行 GPU 实验。

有数值冲突时，从原始执行输出及 frozen 身份核对到同条件汇总，再看报告
解释；后续修正与原失败一起阅读。本文的收益表可进一步核对
[LDS 原始汇总][lds-raw]、[归约完整对照][reduce-raw]、
[greedy 完整对照][greedy-raw]及[空节点完整对照][empty-raw]。

## 先确认比较的是哪条执行路径

历史记录至少包含普通 M1、单请求多 token 验证、双请求聚合、原生算子微测
和带插桩回放。它们回答的问题不同。

| 结果类型 | 可比较的内容 | 常见误用 |
|---|---|---|
| 普通 M1 | 同输入、上下文、精度和生成算法下的真实逐 token 生成 | 把 M16 验证吞吐当作普通 M1 |
| M4/M8/M16 验证 | 已计入草稿、验证、接受、采样和 KV 回滚的实际提交 token/s | 用验证位置数代替最终生成 token 数 |
| 多请求聚合 | 总完成 token / 所有请求的共同墙钟区间 | 相加各自 token/s，或用最长单进程耗时替代共同区间 |
| 原生算子 | 固定形状、网格、数值策略和缓存准备下的局部时间 | 把局部倍率直接当作整模型倍率 |
| profiler / shadow replay | 热点定位、计数资格和局部行为 | 把插桩或同步回放速率当作未插桩产品速率 |

例如，历史保留的 **125.933672 token/s** 属于 W4/M16 验证生成，
不是原始精度全模型通用加速或普通 M1 结果。[缓存推广审计][cache-analysis]
指出，当时适配器仍存在 F16/F32 权重 GPU matmul 覆盖缺口；既有 W4 重打包
也与原 GGUF 的无损数值等价是两件事。候选与旧 MetaFlux 逐位一致，证明的
是该对照所用表示和计算一致。[归因审计][attribution]

2026-11-08 的 b8ff3fee 长输入观测可作一个明确的绝对速度参照：

| 模型 / 固定输入 | 热态普通 M1 均值 | 热态 TTFT 均值 | 热态整请求均值 |
|---|---:|---:|---:|
| Phi-4-mini / 3418 输入 token | 25.819 token/s | 12.343 s | 17.263 s |
| Llama-3.1 / 3526 输入 token | 14.189 token/s | 21.687 s | 30.639 s |

协议是每模型一次预热、五次完整 128-token 生成；这是同版本观测，
不是新的 A/B 收益。结果绑定 frozen 二进制及历史工作树中的共享修改，
不等同于 clean main 或官方 MLPerf 总分。[原始结果][current-raw]、[解释][current]

## 已有实际效果的机制

以下是不同历史基线下的独立结果，倍率没有跨版本相乘。

| 机制 | 实际观察 | 可复用的经验及边界 |
|---|---|---|
| M16 FFN LDS 行距调整 | 固定完整生成配对收益约 +6.31% | 消费者读取布局和 bank 分布确实影响全模型；M4/M8/M1 的活跃行模式需独立验证。[LDS][lds] |
| 通用 M16 布局及 Q6 FP32 quad staging | 118.575827 → 125.933672 token/s；配对 +6.205%，95% 区间约 [+6.138%, +6.263%]；整进程效率 +1.577% | 收益来自片上操作数组织，保留原运算顺序；这组结果属于验证生成。[LDS][lds] |
| M16 gate/up producer 内按原顺序归约 | 108.354977 → 111.250210 token/s；配对 +2.672%；整进程效率 +0.639% | 消除 partial 写回及后续读取有实效；原生流水 +17.47% 仅推广成约 +2.67% 生成收益。543,162,368 字节是每调用减少的逻辑搬运量。[归约推广][reduce] |
| 独立 AMDGPU MEMORY 策略 | 原发行版内核对照中 M1 中位 21.191081 → 21.599569；20 对配对 +1.9366%，95% 区间 [+1.6709%, +2.2014%] | 同 kernel 工作量下有小幅驱动策略收益；owner 释放、错误路径、退出恢复是实现的一部分。[驱动实机记录][driver] |
| IHV GPU greedy 接入及 persistent-Q prefill | 五对完整长输入进程：整轮因子 1.085350，TTFT 1.118981，M1 1.017395 | sampler 实际绑定后，M1 的异步 logits 请求从 513024 字节降至 4 字节；这是组合的算子/接入收益，并非单独 sampler 或 Linux 驱动收益。[GPU greedy][greedy] |
| 空输出节点的 GPU placement / 零输入 PAD | 五对整进程因子 1.045129、TTFT 1.077748；M1 因子 0.998242，区间 [0.990003, 1.002809] | 空计算被 CPU 接管时仍可能触发大权重暂存。修正 capability 可消除真实无用工作；本项改善 prefill/整轮，没有建立 M1 kernel 加速。[空工作][empty] |

归约推广还有配置边界：首次强制加载 M16 image 的 M1/M8 护栏失败记录仍有效；
后续默认配置护栏是单独声明的条件，不覆盖首次失败，也不构成所有配置的
无回退结论。[归约推广][reduce]

空节点修复中，同一 selected prefill call 的 `ggml_get` 请求从
35 次 / 1,590,192,920 字节降至 8 次 / 2,840 字节。这些是软件接口请求，
多个探针层的字节相互重叠，物理 DRAM 节省量需另测。[空工作][empty]

## 缓存推广的有效前提

1. **先找到实际重复消费。** 一块 B tile 被 R 个已就绪消费者使用，且旧路径
   确实冷读 R 次，才有从 R×b 向 b 字节外部读取靠近的空间。大模型可分块，
   要放入并保留的是活跃 tile 窗口，而非整个模型。M1 中尚未产生的后续
   token 具有真实依赖，不是已经就绪的复用消费者。[缓存推广审计][cache-analysis]
2. **外部流量接近一次读取后，转查片上供给。** 同步 FFN shadow 中 gate/up、
   down 的 GL2 external / logical weight 分别约 1.0032、1.0163；
   仍有操作数准备、地址计算、寄存器搬移和依赖开销。GL2 接近一次权重读取
   没有排除 LDS/VGPR 内优化。[资源审计][ffn]
3. **容量、并发和生命周期一起核算。** LDS padding、双缓冲、累加器与
   VGPR 存活量共同决定驻留；更少 LDS 字节不保证更多有效并发。
   coarse 分配也没有把完整模型钉在 L2。[缓存推广审计][cache-analysis]
4. **推广按算子条件选择。** 现有 dtype、shape、stride、对齐、别名和 FP
   策略能表达适用范围。经验中的路径仍沿已有 contracts、operators、
   compiler、AMD direct backend 和 compat 责任边界组织，不新增模型感知驱动层。

历史 UMC237 测到大工作集持续读参考约 95.028 GB/s，普通 M1 约
21.23–21.28 token/s、每 token 物理读约 4.18–4.19 GB，读服务约
88.9–89.0 GB/s。按相同流量简单外推到该参考仅约 22.70 token/s；
约 6.81% 是条件估算，不是硬件严格上限。[物理供给][physical]

这组 UMC 是全系统 CAS 载荷，包含 CPU/后台等流量。它排除了“这一历史
M1 工作负载存在数倍整模型 DRAM 读取放大”的证据基础；它不代表所有模型、
新版本、所有上下文长度都已达到同一个上限。降低真实必需字节、建立新的合法
复用，或消除已测到的计算/依赖成本，才会改变该条件预算。

## 已试过而未建立净收益的方向

“撤回”描述记录中的具体实现和基线；新证据可以开启不同实现，旧失败保留。

| 历史尝试 | 结果和教训 | 再研究前需要的新证据 |
|---|---|---|
| M1 同 wave 两段权重改相邻读取 | 生成因子 0.999081；整进程 0.994958，已撤回 | 原运行中确有请求/消费空洞，且候选能减少临界耗时。[cache450][adjacent] |
| M16 FFN ping-pong / barrier 调整 | 原生 gate/up、down 约 +1.22%/+2.19%；完整生成因子 0.986976，未保留 | 当前 retained 基线上的实际 load/consume 依赖证据；已有读算重叠需先排除重复实现。[宽流水][wide] |
| Q6 从 16 行拆为两个 8 行 pass | 106.58 → 64.50 token/s；VGPR 85 → 118，LDS 减半也未受益 | 实际 ISA 活跃区间、解码次数和占用率，不能只看源码数组大小。[Q6 尝试][q6-attempts] |
| Q6 最终 cross-lane register shuffle | 位级结果一致；原生因子 1.01349，95% 区间含 1，未推广 | 该交换在完整调用中有足够可回收份额。[LDS 后审计][post-lds] |
| M16 LDS 改造直接推广 M4/M8 | 原生 M4/M8 约 +11.30%/+19.29%；最终 M4 完整生成 +2.0714%，M8 +2.3233%，均未达到原 3% 开发保留门槛 | 对应生产 route 的完整调用占比及新机制；初始混合候选的较好一对没有被删去。[LDS][lds] |
| FFN 跨 partition lookahead | 99 → 107 VGPR，原生 gate/up/down 回退，未保留 | 当前 padded 基线下具体的依赖链和资源机会。[资源审计][ffn] |
| 全面将 inline-asm WMMA 换 compiler intrinsic | 编译后 down 达 120 VGPR，超过预先声明的 112 筛查线；未运行 GPU | 先通过实际代码生成资源筛查；数值与吞吐仍未测。[资源审计][ffn] |
| decode 触发稳定 PEAK 状态 | 四对负向终止：M1 21.264 → 20.746 token/s；已恢复 AUTO | 区分功耗/时钟/门控策略，PEAK 名称本身不是收益依据。[PEAK][peak] |

这些经验支持“先算全模型机会预算，再决定是否进入完整对照”，并不支持
为了取得正结果而追加样本、忽略较慢样本或改变原门槛。

## 已纠正的旧推断

| 旧推断或旧工具限制 | 后续证据与可复用结论 |
|---|---|
| 双 M16 聚合约 142.11 token/s、稳定 1.33× | 旧数值未证明共同生成区间；共同单调时钟五对结果为单进程均值 107.9002、双进程聚合 115.6324，因子 1.071391，95% [1.029040, 1.115484]。旧报告不再作为有效聚合吞吐依据。[共同窗口][dual] |
| M16 宽调用也只有约 46 ms | 全程按宽度对齐后：旧基线 M1 kernel 和约 43.52 ms、M16 约 89.49 ms。旧窗口混入窄调用。宽减窄的差不是独立测量的计算阶段，不能据加法推出普遍串行化或承诺 185 token/s。[宽流水][wide] |
| Q6 WAIT_ANY 约 80% 意味 GPU 空闲 / LDS 是唯一主因 | WAIT_ANY 是聚合波前等待口径；VMEM issue 也非端口利用率。Q6 宽路径使用标量 FP32 FMA，套 FP16 峰值会失真。先做事件资格、同窗口和资源归因。[Q6 口径][q6-attempts] |
| Q6 LDS 计数一直不可用 | 后续修正事件编程/回读后已得到有效窗口，bank conflict 为 0；这没有证明 LDS 总延迟为 0。同步 fine-shadow 约 55.9 ms 与产品约 20.24 ms 不同，不混算服务率。[LDS 后审计][post-lds] |
| 小 shape 正确就说明大 shape 的两侧网格公平 | 四个历史 fixture 的候选多启动一倍工作组，半数在 guard 返回；输出比较仍有效，旧局部倍率的严格同网格解释已撤销。产品完整模型对照使用正确网格，相关完整生成结果未被该错误否定。[网格修正][grid] |
| 校准通过就能接收所有实际投影计数 | cache449 证明长预热后的正控制可有效；cache451 的实际投影仍出现零 SQ / 重复 GL2，全部拒收。正控制不追认旧失效样本，也不提供失效的唯一根因。[长预热][calibration]、[投影失败][pmc-fail] |
| 去掉 llama 就能释放所有 host wait | 对齐的历史验证生成中 GPU kernel 区间并集占 92.838%；删除其余所有区间的乐观固定-work 上限仅 1.077148×。host wait 包含 GPU 实际工作，余量也不是全归上游 llama。[归因审计][attribution] |
| 源码恢复就等于运行二进制恢复 | copy2 带回旧 mtime 曾使 Ninja 保留候选输出；恢复后需要重建并核对实际库/嵌入 image 身份。最初错误恢复记录仍保留。[LDS][lds] |

计数与时间的四种量始终分别呈现：逻辑操作数载荷、GL2 外部请求、UMC CAS
物理载荷、CPU 接口请求。嵌套 timer 或探针层不相加；GPU 区间重叠时用
并集。剥离 LDS/barrier 或用常量激活的诊断变体改变了工作，适合定位，
其吞吐不算原计算的产品收益。

## 接入和生命周期带来的经验

- 算子存在、源码分支存在、动态库加载成功、实际 dispatch 生效是四个不同
  证明。GPU greedy 的实测接入记录同时给出了绑定、PAD/ARGMAX dispatch
  和回读变化；只检查环境开关或 symbol 无法替代它。[GPU greedy][greedy]
- capability 声明会影响调度、CPU fallback 和隐藏搬运。零输出节点虽不执行
  数学工作，其 placement 仍可能引发权重 materialization；先看真实
  allocation/copy 路径再讨论换前端。[空工作][empty]
- 资源驻留优化要覆盖 CPU 改写、GPU producer→consumer、别名、输出回读、
  reset、释放和复用。驱动策略要覆盖独占 owner、同伴 busy、TERM、SIGKILL
  和恢复 AUTO；实验提速不代替资源归还证明。[驱动实机记录][driver]
- MLPerf Client 的 `Benchmark Success`、参考输出验证和完整质量资格分别
  记录。Custom 路线的 `Results Verified=false` 原样保留；缺少参考覆盖
  不等于已知 mismatch，已知 mismatch 也不因缺覆盖而消失。MMLU/IFEval
  仅准备完成时仍无质量通过结论。[接入审计][integration]、[空工作][empty]
- 保存的 decoded text 和 callback 数一致，比“每轮完整 token-ID 逐位一致”
  证据弱。上游只保留每题一份 decoded 输出时，说明对应边界，避免扩大承诺。
- 实际库可能包含工作树中共享的未提交实现。精确复现依赖 frozen 的源码、
  客户端、库、kernel image、输入和配置身份，不能仅凭一个 commit 名称。

## 正式失败留下的经验

第三次原合同正式运行中，serving-baseline 和 w4a16-route 通过，
memory-bandwidth 仍因 selection 在 7000.03 秒触发原 7000 秒期限而失败。
120 个选择执行完成 119 个；decode 最后一轮缺一个计时/执行记录，已有
完整 prefill 结果没有补足这轮 decode 对照。整个任务保持未交付。
[正式汇总][formal]、[未完成样本摘要][timeout]

前一次旧 baseline 出现过退出码为 0、实际生成不足 256 token 且带
Compute error 的样本。因此 exit0、没有 reset、warmup 完成与完整成功生成
分别检查；baseline/client 的身份相同也不自动证明其执行健康。
[前次原始汇总][prior-formal]

这段历史保留旧合同三次与后续合同三次失败。样本不全、输出错误、GPU
执行失败与测量基础设施失败分别解释；经验整理、缓存清理和开发筛查
都没有改变原失败、合同、validation revision 4 或预算。

## 下次尝试前的最短检索流程

1. 在本文找到同机制的正例、负例和后续修正，打开其原始结果及 frozen 记录；
   先确认该实现是否已存在于实际工作树和二进制。
2. 在同一完整生成内按调用宽度、shape、上下文和投影归属定位，得到临界区间
   占比 f。局部加速 s 的理想整机因子为 `1 / ((1-f) + f/s)`；它只是机会预算。
   cache451 的历史 M1 gate/up+down 占约 68.73%，不是当前所有模型的固定份额。
3. 只为缺失的因果问题加一个诊断；正控制、实际窗口、输出和计数资格通过后
   才引用指标。已有原始数据足以回答时先离线分析。
4. 用实际 launch tuple、LDS/VGPR/溢出和完整输出筛查一个具体候选，再做
   预先固定的完整生成对照，同时记录整轮成本。开发的五对协议和正式合同的
   二十对协议各自保持，不互相替代。[正式失败][formal]
5. 保留或撤回精确候选；撤回时核对实际运行库身份，保存负结果、误判和校准
   失败。下一次重开应有新的因果证据或实际实现差异。

## 清理与经验存放

旧源代码状态由 Git 历史保留；可重建的 `.o`、`.pch`、编译探针和重复依赖
缓存可以清理。独有原始测量、失败、验收输出、冻结身份和预算记录仍有研究价值。
不再登记的目录也可能只剩这些证据，目录退出不自动代表内容无价值。

硬链接与 XFS reflink 会使按路径累计的 `du`/`st_blocks` 重复计数。实际释放
量取清理窗口的可用空间差，并注明并发写入的影响；逐字节相同数据共享存储
时，路径、内容与元数据可保持不变。重复输入删除前的保留副本和 SHA 映射
留在[清理回执][cleanup]。经验文档没有取代原始样本，也不用于重置失败预算。

## 原始证据入口

以下链接全部指向仓库内原位置；历史记录中的早期推断以本文列出的后续修正
一并阅读。开发结果不自动变成正式接受进度。

[current]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/current-performance-b8ff3fee-20261108/report.md
[current-raw]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/current-performance-b8ff3fee-20261108/results.json
[lds]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/fp32-lds-family-20261106/report.md
[lds-raw]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/fp32-lds-family-20261106/final-summary.json
[reduce]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/reduce-promotion-20261106/report.md
[reduce-raw]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/reduce-audit-20261106/full/results.json
[driver]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/kernel251/stock-module264/report.md
[greedy]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/gpu-greedy-ihv-20261108/report.md
[greedy-raw]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/gpu-greedy-ihv-20261108/fixed-five-pairs/results.json
[empty]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/empty-work-20261108/report.md
[empty-raw]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/empty-work-20261108/fixed-five-pairs/results.json
[cache-analysis]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/generic-cache-promotion-analysis-20261107/report.md
[physical]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/physical237/report.md
[ffn]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/ffn-resource-audit-20261107/report.md
[adjacent]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/cache450/report.md
[wide]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/wide-pipeline-20261106/report.md
[q6-attempts]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/q6-attempts-20261106.md
[post-lds]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/post-lds-audit-20261106/report.md
[peak]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/pstate241/report.md
[dual]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/dual-window-20261106/report.md
[grid]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/native-grid-erratum-20261106/report.md
[calibration]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/cache449/report.md
[pmc-fail]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/cache451/report.md
[attribution]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/llama-attribution-20261107/report.md
[integration]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/hardware-benchmark-alignment-20261107/integration-completion-audit.md
[formal]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/selector-repair-formal-summary.json
[timeout]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/selector-repair-memory-timeout-summary.json
[prior-formal]: ../../.agent/agent_tmp/diagnostics/bandwidth-acceptance-20261021/client-repair-formal-summary.json
[cleanup]: ../../.agent/agent_tmp/diagnostics/retired-directories-cleanup-20261108/report.md

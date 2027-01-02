# 灵猫墨韵 0.2 | Inkcat 0.2

[简体中文](./README.md) | [English](./README_en.md) | [0.2 架构与 T4 算子优化](./docs/architecture-0.2.md) | [v0.1 归档与权重发布](./docs/v0.1-archive.md)

[![Version](https://img.shields.io/badge/version-0.2.0--dev-10b981.svg)](./CHANGELOG.md)
[![v0.1%20Release](https://img.shields.io/badge/Inkcat%200.1-archived%20%26%20released-6366f1.svg)](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)
[![Python](https://img.shields.io/badge/python-3.9%2B-38bdf8.svg)](./pyproject.toml)
[![Core%20Deps](https://img.shields.io/badge/core%20CLI-0%20external%20deps-f59e0b.svg)](./pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b.svg)](./LICENSE)

**灵猫墨韵 0.2（Inkcat 0.2）** 聚焦于在 **免费 Colab Tesla T4（16 GB, Turing `sm_75`）** 上通过针对性无损算子优化，把模型参数量从 `v0.1` 的 `126M` 大幅扩充至 **`513M`（T4 主力全参档）与 `1.07B`（T4 Adafactor 全参档）**，核心达成**流畅、诗意的纯古文聊天能力**（用户现代文/文言提问，模型以文言文回复并擅长写诗、改诗与文言写作）。

> **寻找 v0.1 代码或权重？**
> `灵猫墨韵 0.1（Inkcat 0.1）` 126M 古文基座检查点已正式发布于 [GitHub Release `inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)，`v0.1` 全量代码永久封存于 [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1) 分支。详见 [v0.1 归档说明](./docs/v0.1-archive.md)。

---

## 0.2 当前目标 vs. 0.3+ 后续规划

- **`Inkcat 0.2`（当前主力 · Colab T4）**：**纯古文聊天能力**（`文言聊天 / 写诗 / 改诗 / 文言写作`）+ 调大参数量（`513M` / `1.07B`）+ Tesla T4（`sm_75`）针对性算子与显存优化。
- **`0.3+`（后续规划 · T4 不够用后切至 `Mac mini M5P 64G` / `Mac Studio M2U 192G`）**：扩展至多语言、`3B`/`7B` 基座、识图（AnyRes Vision）、工具调用、显式推理（RLVR/GRPO）与多轮 Agent（相关合约模块已预留在 `src/inkcat/` 中，不分散 `0.2` 训练算力）。

---

## Tesla T4 (`sm_75`) 针对性算子与显存优化

`src/inkcat/kernels.py`、`src/inkcat/model.py` 与 `src/inkcat/trainer_t4.py` 针对 T4（无 BF16、无 FlashAttention-2 `sm_80+`、15 GiB 有效显存）落地了全套无损优化，同时通过延迟导入 `torch` 保持 CLI 与纯标准库测试零第三方依赖：

1. **分块交叉熵（`chunked_cross_entropy`）**：按序列分块（默认 `chunk_size=256`）计算 LM Head 投影与交叉熵，反向传播逐块重算，不让所有 vocabulary 激活同时保留到 backward。单 logits 缓冲区的理论尺寸在 `seq=1024` 为全量的 **1/4**（`seq=2048` 为 **1/8**）；损失与梯度等价通过真实 CPU PyTorch 验证，CUDA 峰值显存仍需实测。
2. **融合 QKV + GQA + MemEff SDPA（`FusedGQAAttention`）**：单次 `w_qkv` GEMM 提升 `sm_75` Tensor Core 利用率，搭配 6:1 / 8:1 GQA 与 `SDPBackend.EFFICIENT_ATTENTION` 避免 `O(L²)` 注意力矩阵落显存，并支持增量 KV Cache 聊天解码。
3. **融合 SwiGLU（`FusedSwiGLU`）与原生 RMSNorm（`FusedRMSNorm`）**：合并 `gate`/`up` 投影为单次 GEMM，PyTorch ≥ 2.4 自动走 `F.rms_norm`，全维度按 64/128/256 对齐。
4. **预缓存 RoPE（`RotaryEmbedding`）**：同一 native decoder 的等配置层共享一份 FP32 CPU 角度和当前设备/精度的连续 `cos/sin` 缓存；精度/设备转换丢弃派生缓存，按原始角度重建，避免 half→double 舍入污染。独立模型/attention 不共享所有权，不增加 checkpoint 键；返回的缓存视图应只读。
5. **T4 专属优化器（`build_t4_optimizer`）**：`513M` 主力档优先 CUDA `AdamW(fused=True)`；`1.07B` 极限档使用内置 `MemoryEfficientAdafactor`，矩阵二阶矩按行/列存 FP32（`4 × (rows + cols)` bytes），不是固定每参数 1 byte。恢复低精度模型时仍保留原始 FP32 二阶矩，矩阵更新复用一个 FP32 临时缓冲。 每次 Adafactor 更新先批量标量检查所有活跃梯度、参数、live moment 与组参数；正常 FP32 路径保持原公式及单矩阵 scratch，危险数值先用有界 FP64 blocks 验证可表示的新 moment/目标权重，有限大梯度的平方/均值累加不再直接污染 FP32 状态。实际不可表示则在已识别输入的提交前拒绝，不能把任意硬件故障视作事务回滚。`adamw8bit` 的缺依赖/CPU 回退显式警告，实际实现写入训练及 benchmark 报告；T4 的执行与峰值显存仍需实测。
6. **FP16 AMP + `GradScaler` + 逐层梯度检查点 + 聊天响应掩码**：仅对助手古文回复与 `<|eos|>` 计算损失（提示词 `-100` 掩码），支持原子检查点读写（`weights_only=True`）。

---

## 调大后的参数档位与硬件内存预算

| 模型预设 | 估算参数量 | 目标硬件 | 优化器与精度（`chunked_ce=true`） | 估算张量预算（非实测峰值） | 可用预算 | 定位 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| **`inkcat-0.2-t4-500m`** | **~513M** | **Colab Tesla T4 16G** | FP16 + Fused AdamW (`seq=1024, mb=2`) | **`7.91 GiB`** | `13.6 GiB` | **0.2 T4 主力全参档**（v0.1 的 4×） |
| **`inkcat-0.2-t4-1b`** | **~1.07B** | **Colab Tesla T4 16G** | FP16 + Adafactor (`seq=1024, mb=1`) | **`8.19 GiB`** | `13.6 GiB` | **0.2 T4 极限全参档**（v0.1 的 8.5×） |
| `inkcat-0.2-3b` | ~2.97B | Mac mini M5P 64G | BF16 LoRA (`r=16, seq=4096`) | `8.43 GiB` | `48.0 GiB` | 后续 `0.3+` 多语言/多模态扩展档 |
| `inkcat-0.2-7b` | ~6.27B | Mac Studio M2U 192G | BF16 全参 AdamW (`seq=4096`) | `97.63 GiB` | `153.6 GiB` | 后续 `0.3+` 旗舰全参档 |

> 注：表中 T4 = FP32 权重与梯度 + FP16 AMP 计算，按实际优化器持久张量和启发式 activation/logits 估算；1.07B Adafactor 持久二阶矩约 3.14 MiB。不含临时 workspace、allocator/CUDA runtime、AMP 转换缓存及 SDPA Math fallback 的额外内存。`fits_hardware` 是估算对预算的比较，不是实测通过；MLX/LoRA 档仍是假设规划。所有离线规划与单测均恒保 `quality_passed=false`，不替代真实 Colab T4 端到端训练及人工文学/对话质量验收。

---

## 3 秒极速体验

```bash
git clone https://github.com/Luckycat133/train_a_model.git
cd train_a_model
pip install --no-deps -e .

# 1. 环境自检
inkcat doctor --json

# 2. 查看 Colab T4 513M（Fused AdamW）与 1.07B（Adafactor）显存与训练方案
inkcat plan --model inkcat-0.2-t4-500m --hardware colab-t4-16g --seq-len 1024 --batch-size 2 --optimizer adamw --json
inkcat plan --model inkcat-0.2-t4-1b   --hardware colab-t4-16g --seq-len 1024 --batch-size 1 --optimizer adafactor --json
```

在 Colab T4（或带 PyTorch 环境）上运行完整算子与模型校验：`pip install -e ".[torch,dev]" && pytest -q`。

## 运行设备与精度

`pretrain`、`sft`、`benchmark` 和 `eval-chat` 统一接受 `--device auto/cpu/cuda/cuda:N` 与 `--precision auto/fp16/fp32`。`auto` 在 CUDA 可用时固定当前 GPU 编号，否则 CPU；明确指定不可用 CUDA 不静默降级。CPU 默认 FP32，CUDA 默认 FP16 AMP，显式 FP32 关闭 autocast（不受外部 AMP 上下文影响）。`cuda:N` 的 AMP、优化器、同步、显存统计与设备名统一绑定选定 GPU。报告区分实测 allocator 峰值与 CPU 未测；benchmark 同时提供初始化/预热与计时峰值，`peak_vram_mb` 取二者较大值（单位 MiB），预热须完成真实更新。离线模拟 CUDA 路由不能替代 T4 实机验证。

## 监督目标感知的损失头

训练仍按原序列 chunk（默认 256）计算全局有效 shifted target 的平均 CE，不改变 SFT 监督位置、预训练 dense 窗口或公开 logits/KV 语义。纯掩码 chunk 不投影 vocabulary，部分掩码 chunk 先 gather 非 `-100` 真实目标对应的 hidden 行，再做 native final RMSNorm 与 LM head；分块投影/CE/逐 token norm 在反向重算，避免保留整份 shifted hidden 副本或所有词表激活。自定义 norm 仍先处理完整输入。FP16/BF16 logits 的 CE 与跨块累加用 FP32，避免有限平均损失被半精度 sum 溢出；纯忽略 batch 保留精确零梯度。屏蔽位置的坏值不进入该损失头，但这不是对因果 decoder 中所有 NaN 的隔离承诺。

**有限范围内的平均损失**：原生 CE sum 普通路径与 AMP 顺序不变；有限 FP32/BF16/FP64 logits 可能让单 token NLL 或跨 chunk 总和先溢出，但平均值仍可表示。仅遇到正无穷总和时，按原有效 chunk 重算中心化 log-partition 与有界 gap，先缩放再累加；升精度只作用于 token 向量，不建立 FP64 词表缓冲，极少数 FP64 边界由精确标量算术校正值并保留梯度。实际不可表示或非法 CE 仍为非有限值并被训练/验证拒绝。FP16 投影有可证明的 FP32 sum 范围，不新增此判定的宿主同步；shifted 目标范围检查共用原计数同步。训练报告的有限 loss×token 总和超界时用精确加权累计，验证流式精确加权，既不把有限均值误报 Inf 也不因权重先下溢丢失小量。真实 CPU 微型回归覆盖单 token/跨块、BF16 autocast、梯度及边界；不表示修复投影自身溢出或已实测 T4/MPS 性能。

CPU 合成 B=2、shifted 长度 16、词表 41 的样本中，实际投影从 32 行降至 4 个有效目标（1,312→164 logits 元素，反向同样重算 4 行）；完整 shifted hidden 拷贝的消除由真实 saved-tensor backing 指针核对。既有 dense/CPU AMP 梯度等价回归保留。显存 planner 仍按 dense 最坏情况估算；未测 T4 显存峰值或端到端吞吐，所有报告仍 `quality_passed=false`。

## 原生生成与缓存

`generate` 的 prefill 只计算最后一个位置的 final norm 和 LM head logits（公开 `forward` 默认仍返回所有位置；可用 `logits_to_keep=N` 请求尾部 N 个位置），不减少完整 prompt 的 Transformer/KV 计算。6:1 GQA 公共缓存实际只占 K/V 自身 storage，不再让 V view 持有整个 fused QKV；原生生成使用会话内压缩 KV buffer，容量按需几何扩展且受 prompt + generation budget 限制，避免每个 token 重拷全缓存。生成结果一次分配，重复惩罚增量维护 seen-token mask，已结束行停止采样；混合子模块 train/eval 状态在成功/异常后逐个恢复。旧 forward override 与公共 tuple cache 保留兼容。真实 CPU 小张量已验证 logits、缓存、固定种子抽样等价与实际 storage 缩减；尚非 T4 峰值显存、速度或文学质量实测。

**增量 GQA 注意力**：单 token 解码（无 attention dropout）将同一 KV 组的多个 query 头折成 SDPA 的独立 query rows，仅以原压缩 K/V 前缀参与 attention，不再每步复制 6/8 份完整历史，不使用手写 softmax 或新的 GQA backend。多 token causal prefill/chunk decode 与随机 dropout 路径仍保留既有 repeat 布局，T4 EFFICIENT/MATH 选择及回退不变。真实 CPU B=2、KV=2、前缀+本 token 长度 20、head_dim=8、FP32 中，SDPA K/V 实际入参 backing 总量分别由 30,720B→5,120B（6:1）、40,960B→5,120B（8:1）；持久压缩缓存仍为 5,120B，native reserve 前缀 view 直接共享其 backing。不等同 GPU allocator 峰值或吞吐实测。

私有 generation buffer 核对每层唯一所有者、实际 prefix storage/offset/stride、长度、容量、float dtype 与 device；所有可预检的层状态错误在第一层追加前拒绝。扩容须完成旧前缀与新增 K/V 全部复制才交换 backing；失败不覆盖原前缀。普通 tuple cache 仍可独立使用，非连续 dense cache 合法。私有 buffer 只检查身份和视图，不是内容哈希或跨线程事务；模型执行中途异常由整次生成丢弃请求局部缓存。

## 本地古文聊天 CLI

`python -m inkcat.chat_cli --checkpoint model_fp16.pt --tokenizer-path vocab.json --device auto`（或 `python -m inkcat.colab_runner chat ...`）可开启本地 REPL；用 `--prompt "春風何處？"` 单轮输出，`--json` 输出结构化诊断。支持 `/history`、`/reset`、`/quit`，输入阶段 Ctrl-C 退出、生成阶段取消本轮。历史仅保存纯文本 user/assistant，拒绝正文保留控制标记及不一致的 pending user；一次生成核对 prompt/单行整数 ID/词表范围/正预算后才提交，重置或历史改变期间的旧回复不覆盖新会话。每个 session 单独累计 seed turn index，`/reset` 可复现固定 seed 首轮；上下文按模型与 session 较小上限扣除生成预算，仅按完整旧轮裁剪本次 prompt，不丢弃尚在 history 上限内的记录。CPU/CUDA/MPS 设备路由显式；MPS 固定 FP32，若设备 generator 不支持则仅在可保存恢复 MPS RNG 时做 seeded fallback。MPS 调用路径仅合成测试，未作 Mac/GPU 实测；所有生成诊断仍 `quality_passed=false`。

## 本地 Web Playground

`python -m inkcat.chat_server --checkpoint model_fp16.pt --tokenizer-path vocab.json --device auto`（同样可用 `python -m inkcat.colab_runner serve ...`），默认仅监听 `http://127.0.0.1:8765/`。每次打开页面获得独立、有界、仅内存的会话 token；刷新是新会话，闲置旧会话可能淘汰。显式 `session` 后端才支持隔离，原无 token 的回环调用仍保留默认会话；任意旧后端若无该契约，页面明确提示共享会话且不提供隔离 token。

浏览器以 `X-Inkcat-Session` 传递 token，直接 API 可先 GET `/api/session` 再调用 `/api/chat`、`/api/reset`、`/api/health`。支持 token 范围内每轮可选整数 `request_id`，从 `next_request_id`（新会话 1）按顺序提交。相同最近 ID 与等价输入返回同一完整回执，不重新生成；旧/冲突/跳号 ID 返回 409，reset 清除旧回执并推进序号。页面自动使用序号，断链时冻结原请求可“重试上一轮”，同时保留新草稿；先收到有效回执才加入 transcript。仅内存保持最近一次成功回执，不是持久化事务；刷新、淘汰或进程中止后需新会话。旧无 token API 不保证断链重放。

真实引擎先在独立草稿 ChatSession 生成，核对单轮内容、计数、EOS、诊断与 JSON 后才与活动会话版本一起提交；坏回复或中途 reset 不留下幽灵轮次。单模型串行推理，独立注册表锁保持 health/新页面/会话 reset 响应，最多 8 个已入场/排队 chat、32 个 HTTP handler、64 个会话，活跃会话不淘汰，过载返回 503；关闭时拒绝待提交草稿，不承诺中断原生模型调用。仍拒绝不匹配 Host/Origin/Fetch-Site、歧义长度、非严格 JSON 与无效 Unicode。显式 `--allow-remote` 仅用于可信网络，非回环 API 需 session token，但它**不是认证或 TLS**，勿公开互联网。CPU tiny 与真实回环 fake backend 验证，不是生产部署、Mac GPU 或文学质量验收。

## 多轮古文 SFT 与可见目标预检

`sft` / `preflight-data` 默认只监督末轮助手回复；显式 `--supervise-all-turns` 监督每一轮助手正文及 EOS，system/user/tool_response、助手头及模板分隔符始终掩码。Unicode 与旧 whitespace 编码共用模板边界，普通未闭合的 `<|` 文本不会吞掉后续 EOS；合法旧特征及 hash 保持一致。文本 JSONL 支持纯文本角色历史，非空 images/tool_calls 明确拒绝（不是静默丢弃或实现 0.3 多模态）；直接 Message API 仍可渲染原有合法结构化 tool call，拒绝其 JSON 中的控制标记、非有限数和无效 Unicode。评估面板支持 system 历史并排除最终参考答案，严格解析文本 JSON。

全轮监督预检除完整编码样本重叠外，还检查实际左截断后相同因果前缀及同一监督段（包括短对话是长对话已监督前缀的情况），第 64 条之后的验证数据也检查；仅拒绝确切重叠，不保证近重复/作品来源独立。保留历史 source-level `all_unknown_reply_examples`，新增 `effective_reply_content_targets`、`effective_unknown_reply_content_targets`、`effective_all_unknown_reply_examples`、`eos_only_supervised_examples` 反映实际保留的正文目标，避免把仅 EOS 的损失误作正文训练。所有报告仍为 `quality_passed=false`。

**数据源一致性与 packed 批次 IO**：packed、SFT、vocab、评估面板和通用 audit 共用正规文件身份快照；POSIX 在打开时先设 nonblocking 并核对实际 descriptor，再恢复普通读，避免 stat 后替换 FIFO 卡住。原允许指向正规训练/词表文件的 symlink 仍支持，audit 仍拒绝 symlink。JSONL 按有界块解析 CR/LF/CRLF（包括跨块分隔符/纯 CR 文件），保留物理行号及原始字节 SHA；孤立 surrogate（包括键/metadata）、非有限值、重复键和超过 512 层 JSON nesting 明确拒绝，audit 不把 bool 算作整数 ID。SFT 同时绑定 train/val/vocab 快照并在联合预检完成时复查，packed+vocab 也复查；训练读的是已验证的实际数据。不是跨主机文件写锁，也不能防止任意外部同时原地改写。

预训练按原小端 uint16、非重叠 L+1 窗口和固定 seed 顺序，一次 checked descriptor 读取整个 microbatch；验证共享一个 checked descriptor，完整 batch/验证读结束再核对身份。相同的 packed input/labels 使用同一个只读 long tensor，无重复 x/y 列表拼接和 tensor 复制；SFT 独立 mask labels 不变。真实 tiny CPU 一步（2 个 microbatch，每批 3 窗，另 2 个验证窗）源文件 opens 从 9 降至 4（预检/训练/验证），18 个有效 target 与旧游标口径不变。未测生产 Drive/FUSE 时延或 T4 吞吐。

## 会话进度与恢复

空 checkpoint 目录时，`pretrain --init-checkpoint <weights.pt>` 或 SFT 同名选项仅初始化权重，重新开始 step/cursor/optimizer，记录源 artifact provenance；已有完整续训 checkpoint 优先，不把 init 的源 optimizer/步数当作续训。训练选项、输出路径和数据在模型分配前校验。有效请求若在设备/模型/优化器等 setup 阶段失败，状态 JSON 明示 `phase`、失败原因和未验证的 checkpoint candidate，不沿用上次 completed；非法数据、seed 或恢复身份不符仍拒绝且不覆盖旧状态。`step`、`window_cursor` 与 `tokens_seen` 仅在成功且核对过目标数的完整累积窗口一起推进；`observed_trainer_step` 单列实际观察的内部步数，`checkpoint_step` 单列已保存步数。新 checkpoint 记录当前会话 segment ledger，校验数据游标、实际监督 target 数及 saved batch/accum；兼容合法旧游标并标明验证范围。`outcome` 区分目标完成、已在目标及无更新请求。

checkpoint、JSON/status/数据审计和 FP16 导出共用文件 staging、payload fsync 与原子名称提交；支持目录 fsync 的文件系统再同步即时父目录。runner 新编号用原子 no-clobber，不仅依赖保存前 exists；不支持该能力的挂载应使用本地 checkpoint＋Zero-FUSE 同步。目录同步真实失败发生在名称已可见之后，明确标记耐久未确认，runner 保留前一恢复点且不剪旧；文件系统明确不支持目录同步则告警，仅文件同步，不声称分布式/断电耐久。FP16 旧 sidecar 保持可见直至新 sidecar 原子替换，只有尚未提交权重时才回滚；权重已可见的目录同步失败不误回滚新匹配 sidecar。

同一云主机的 checkpoint 目录及 status 路径使用本地进程 advisory lock，相互重叠的 writer 拒绝进入，不在 Drive 留下需手工清理的锁；检测到已有同名新 checkpoint 时拒绝覆盖。这不是跨所有 Colab VM 的分布式锁，仍须为同一 Drive 检查点目录指定唯一 writer。

生成采样保留普通 FP32 penalty、中心化温度、top-k/nucleus 和 seeded 抽样；有限中间越界/下溢先升 FP64，罕见极端按宿主精确有理差与排名回退，不误丢候选或制造 ties。EOS 尚未有结束行时不再逐步 gather 全词表，仅 partial batch gather；零生成预算仍验证输入ID。真实 tiny CPU 验证，非 T4/MPS 性能实测。

现役 native pretrain/SFT/benchmark/chat/eval 模型持久权重明确 FP32，不依赖调用方 Torch 默认 dtype（公开直接构造器仍可显式选择 device/dtype）。在 CPU/CUDA 推理及已核验完整 RNG 的 AdamW/SGD/Adafactor 续训中，先构造 meta 布局并直接分配目标设备参数，不先初始化整份即将覆盖的 CPU 随机权重；完成所有键/形状的 strict copy 前不能 forward/generate 或通过 T4Trainer 训练/保存，不接管文件映射 storage。fresh、weights-only 阶段初始化、无 RNG 旧续训及未覆盖的 backend 保留原种子初始化序列；weights-only 阶段先安装 CPU 权重，再移动至所选设备。仅 tiny CPU 验证，未测 CUDA/MPS 分配峰值。

完整续训检查点的 schema/模型形状、seed、数据指纹、词表声明、账本与 RNG 格式先于模型分配核对；随后用同一文件快照恢复 live 参数及优化器，不再重复反序列化。标准 Torch ZIP 在 Linux 可核对的 proc-fd 路径上使用私有 mmap；无该能力或调用方设置共享/未知映射策略时，明确 `mmap=False` 并从已检查的文件句柄 eager 读取，均强制 `weights_only=True`。ZIP magic、反序列化、manifest 与 FP16 绑定校验复用 regular/nonempty descriptor 校验，POSIX 非阻塞 open 避免被 FIFO 替换后挂死，ZIP metadata 与映射 tensor storage 始终使用已固定的源 inode。旧非 ZIP 仅在安装的 PyTorch 安全 loader 支持时 eager 读取；PyTorch 2.16 已明确拒绝该容器，Inkcat 提示提供标准 ZIP checkpoint，不退回不安全 pickle。`checkpoint_read_basis` 明示读取方式。恢复后保留的 CPU optimizer storage 与源文件解除别名；检测到恢复期间文件变化即拒绝，部分应用失败的 trainer 禁止继续。保存交给 Torch 逐 storage 序列化，不先复制全模型到 CPU。只验证 CPU 小型张量和文件契约，非生产 T4/Drive 实测；共享目录仍需唯一 writer，不允许原地改写正在读取的文件或并发更改 Torch 全局 mmap 设置；非 Linux eager 可能需要更多主机内存。

已知 AdamW、SGD 与 Adafactor 的完整 checkpoint 在模型分配前核对已初始化的 moment/step、必要字段及算法参数；实际 live 恢复前再核对参数位置、dtype 和目标有限范围。允许合法空状态及旧标量 step（必须可在计数 dtype 上继续递增），旧无参数名仍在 live 阶段按位置校验；设备派发标志仍按当前设备恢复。GradScaler 保存/恢复验证完整字段、可表示的正 scale、增长/回退及 int32 计数，运行时无效 scale 不再推进更新。保存前拒绝已检测的非有限 Inkcat 权重、已知优化器坏状态或 scaler 坏字段，原 checkpoint 不被替换。moment/权重的有限/范围检查使用标量归约，不复制整份 moment；检查仅在 checkpoint 边界而非每次正常更新，不保证任意数值或外部自定义优化器都安全。8-bit 后端仍按原身份/形状校验，未进行实际 bitsandbytes/CUDA 测试。

## Zero-FUSE 本地快照同步

`inkcat.colab_sync` 是零第三方依赖的 backend 注入接口；它不自动登录或访问 Drive/S3。训练可在本地磁盘写 committed checkpoint/status，由调用者的 `SyncBackend` 同步临时快照。两类文件均先核对 regular/nonempty、打开文件身份、长度及 ctime/mtime 后 staging，上传不读正在被替换的 live path；rename 同大小同 mtime 也能识别。一个 manager 固定一个 checkpoint 训练根目录，禁止跨流沿用远端指针。新 receipt 仅核验远端字节数（非 hash/readback 保证），核验成功后才轮换并重试已确认被替代的旧 ID，同 ID 不删除。清理失败、待重试 ID、错误计数均可观察；backend 应提供同步读取、稳定对象 ID 与幂等 trash，仍须唯一 writer，不是跨 VM 事务。后台 loop 的 `stop(timeout=...)` 等待同一 worker 的唯一最终 flush；超时明确抛出 `TimeoutError`、worker 仍继续，可再次 stop 获取结果，不并发开启第二次同步。全部回归使用合成文件及假 backend，未操作真实云服务。

## 随机数与续训复现

训练边界按实际 shifted targets 归一化并裁剪梯度。普通 dense 梯度保留原乘法与 Torch native clip 顺序；有限大梯度的 native L2 溢出、target factor 放大越界或标量系数下溢时，改用有界 FP64 chunk 的缩放范数直接生成可表示的 clipped gradient，而不是误报 AMP overflow 或将可恢复梯度抹零。真实非有限梯度仍在 AMP 下缩减 loss scale、原窗口 RNG 回放；若溢出未实际降低 scale，明确失败并阻断训练/保存。双版 tiny CPU 验证，稀有 fallback 非生产 T4 性能实测。

新完整检查点保存 Python、Torch CPU 与所选 CUDA 设备的 RNG 状态，以及学习率/梯度累积/窗口/梯度检查点等更新配置。合法旧 checkpoint 无 RNG 时仍可恢复，但明确报告 `rng_resume_basis=legacy_rng_unavailable`；跨设备或 Torch 版本变化同样提示限制，修改训练参数时列出 `resume_settings_changes` 而不擅自阻断合理续跑。AMP 溢出重放窗口时恢复该窗口的 RNG，保持同批随机掩码/抽样；状态记录 `session_rng_replayed_windows`。训练样本按种子、阶段、步数与 prompt 派生独立采样 seed；评估按种子、类别与 prompt 派生，固定面板换序不改变同一提示的抽样流。`sampling_seed_hex` 给出精确可复制的 64 位种子。训练、评估及 benchmark 退出时恢复调用方 Python 与 Torch CPU/所选 CUDA RNG，不重新 seed 其他 GPU。仅验证这些 RNG 和更新配置契约，不承诺任意硬件、Torch 版本、并发线程或外部 NumPy/私有生成器的位级复现。

## 权重产物导出与核验

```bash
python -m inkcat.colab_runner export-fp16 --checkpoint checkpoint_step_000100.pt --preset inkcat-0.2-t4-500m --output model_fp16.pt --config-output model_config.json
python -m inkcat.colab_runner verify-export --weights model_fp16.pt --config model_config.json
```

`export-fp16`、`eval-chat` 与 SFT 初始化统一检查模型结构、已声明 preset、step、模型规格及已记录的词表指纹；拒绝缺失/多余、非法 dtype、非有限或转换溢出的权重。不分配完整模型来验证导出形状，标准 Torch ZIP 权重按需映射；旧非 ZIP 实体文件仅在运行时支持安全 `weights_only=True` 时读取，否则明确拒绝并提示标准 ZIP。原始 state dict 与无 schema 的旧 wrapper 兼容，但仅能校验形状及现有声明，未知 step 不伪造为已训练步数。可选配置 sidecar 包含权重文件 SHA-256 和字节数；`verify-export` 不依赖 Torch，只验证文件对绑定，不代表训练质量。FP16 导出仅含权重，不能作为完整优化器/训练续跑检查点。

---

## 仓库结构

```text
├── src/inkcat/
│   ├── config.py        # 513M / 1.07B / 2.97B / 6.27B 模型预设、硬件画像与分块 CE 内存估算
│   ├── kernels.py       # T4 (sm_75) 融合算子：Chunked CE、FusedGQAAttention、FusedSwiGLU、FusedRMSNorm、Adafactor
│   ├── model.py         # InkcatForCausalLM（Pre-RMSNorm + GQA + RoPE + SwiGLU + 梯度检查点 + KV Cache 生成）
│   ├── trainer_t4.py    # Colab T4 FP16 AMP + 梯度累积 + 古文聊天 -100 掩码 SFT + 原子检查点引擎
│   ├── weight_artifacts.py # 共享权重校验、FP16 导出、文件对 SHA-256 核验
│   ├── chat_template.py # 统一对话模板与特殊 Token 契约
│   ├── data.py          # 数据集校验与审计清单
│   ├── training.py      # 训练计划与检查点清单生成
│   ├── cli.py           # `inkcat` / `lingmao` 零依赖 CLI
│   └── vision.py / tools.py / reasoning.py / agent.py  # 0.3+ 预留扩展合约模块
├── tests/               # 纯标准库回归 + 真实 PyTorch CPU 算子/模型/梯度等价测试
└── docs/                # 0.2 架构说明与 v0.1 归档索引
```

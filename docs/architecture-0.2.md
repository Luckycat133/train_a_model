# Inkcat 0.2 架构与 Tesla T4 (`sm_75`) 算子优化说明

`Inkcat 0.2` 以「纯标准库合约/规划层 + 延迟加载的 T4 针对性 PyTorch 算子引擎」分层设计：日常开发与 CLI 保持零第三方依赖，在 Colab T4（或 Linux CPU CI）加载 PyTorch 时启用全套无损显存与算子优化。

## 1. 参数量重估与 Tensor Core 对齐（`src/inkcat/config.py`）

全部张量维度均按 `64 / 128 / 256` 对齐（匹配 Turing `sm_75` FP16 Tensor Core 最佳吞吐），词表在 16,539 古文字表 + 对话控制 Token 基础上向上对齐至 `16,576`（`259 × 64`）：

- **`inkcat-0.2-t4-500m`（~513M，0.2 Colab T4 主力全参档）**：20 层、`hidden=1536`、24 Q 头 / 4 KV 头（6:1 GQA、`head_dim=64`）、`intermediate=4096`、权值共享。FP16 + Fused AdamW + 分块 CE + 梯度检查点下，估算张量预算 **`7.91 GiB`**（按 `seq=1024, mb=2`，非实测峰值）。
- **`inkcat-0.2-t4-1b`（~1.07B，0.2 Colab T4 极限全参档）**：24 层、`hidden=2048`、32 Q 头 / 4 KV 头（8:1 GQA）、`intermediate=5504`、权值共享。FP16 + `MemoryEfficientAdafactor` + 分块 CE + 梯度检查点下，估算张量预算 **`8.19 GiB`**（按 `seq=1024, mb=1`，非实测峰值）。
- **`inkcat-0.2-3b`（~2.97B）与 `inkcat-0.2-7b`（~6.27B）**：面向未来切换至 `Mac mini M5P 64G` / `Mac Studio M2U 192G` 的 `0.3+` 多语言与多模态扩展档。

`plan` 默认当前 Torch 文本档用 `seq_len=1024`（CPU FP32、T4 FP16 AMP），检查 packed 预训练真实输入 `seq_len+1` / SFT 输入 `seq_len` 的上下文限制及梯度累积参数；最终 RMSNorm 也计入参数量。当前 AMP 不把持久权重/梯度改为半精度，二者均为 FP32；AdamW 有两份 FP32 moment 及每个张量一个 scalar step，SGD 默认无 momentum，Adafactor 按原张量的行/列或非矩阵全量精确计数（1.07B 持久矩约 3.14 MiB）；离线未知 CUDA `adamw8bit` 实现时保留 FP32 AdamW 预算，CPU 按 Adafactor 回退计。`memory_estimate_basis`、`parameter_storage_precision`、`optimizer_state_basis`、`model_input_seq_len` 明示估算口径，未来 MLX/LoRA/视觉方案仍为假设。activation 仍为启发式；未计入临时 workspace、allocator/runtime、AMP 转换缓存和 SDPA Math fallback，因此 `fits_hardware` 只是张量预算比较，不是 CUDA 峰值测试或训练可用性验收。

## 2. Tesla T4 (`sm_75`) 无损算子优化（`src/inkcat/kernels.py` & `model.py`）

1. **分块交叉熵（`chunked_cross_entropy`）**：将序列切成 `chunk_size=256` 小块逐块做 LM Head 投影与交叉熵，反向逐块重算，避免原先 autograd 将所有 vocabulary 激活保留到 backward。按全局有效非 `-100` token 数归一化；全掩码时 hidden 与 LM head 均有精确零梯度。单 logits 缓冲区理论尺寸在 `seq=1024` 为全量的 1/4（2048 为 1/8）；真实 CPU saved-tensor、损失及梯度对照验证该契约，非 CUDA 峰值显存实测。
2. **融合 QKV + GQA + MemEff SDPA（`FusedGQAAttention`）**：将 Q/K/V 合并为单次 GEMM；T4 `sm_75` 允许 Efficient Attention 及必要的 Math fallback，其他设备沿用 PyTorch 默认路由。推理缓存仅保存压缩 KV 头，核对每层形状/设备/精度及跨层位置长度；训练未请求缓存时不返回它。Math fallback 的峰值 VRAM 未在 T4 实测。
3. **融合 SwiGLU（`FusedSwiGLU`）与原生 RMSNorm（`FusedRMSNorm`）**：单次 `w_gate_up` 投影输出 `2 × intermediate_size`，`PyTorch >= 2.4` 自动走 `F.rms_norm`。
4. **预缓存 RoPE（`RotaryEmbedding`）**：保留 FP32 CPU 原始角度，按需自动扩容；重复调用复用当前设备/精度的非持久化缓冲区，不增加 checkpoint 键。缓存不在 inference_mode 下创建不可反向保存的 tensor。模型核对偶数 head dim、上下文长度和 labels 形状；packed 预训练需 `seq_len+1 <= max_position_embeddings`，SFT/benchmark 需 `seq_len <= max_position_embeddings`。批生成已结束的行仅用 EOS 填充并停止抽样，非法参数/无效 logits 明确拒绝，生成结束或失败均恢复调用前 train/eval 模式。
5. **内置 `MemoryEfficientAdafactor` 与 CUDA `AdamW(fused=True)`**：自动分离 `decay` / `no_decay` 参数组（不对 1D 归一化与偏置施加权重衰减）。Adafactor 保持 FP32 二阶矩，断点恢复时直接从原 checkpoint 值恢复，不经低精度参数 dtype 截断；检查状态形状、step、可表示性、有限非负矩，以及所有参数组的超参，异常明确拒绝。极小梯度平方下溢时使用二阶矩 epsilon 下限，避免放大成异常更新。矩阵更新复用平方梯度缓冲；CPU profiler 原四个整矩阵分配降到一个，普通参数更新、矩及断点后续更新在小张量回归中验证，未测 CUDA 峰值。可选 `adamw8bit` 缺依赖或 CPU 路径明确警告后回退 Adafactor，构造失败不再被伪装成缺依赖；未知优化器名拒绝。训练及 benchmark 同时报告请求名、实际 `optimizer_impl` 与 `optimizer_fused`（构造后参数组的 fused 选项，并非 CUDA kernel trace）。

### 原生生成的 prefill、KV 生命周期与采样

- `InkcatForCausalLM.forward` 默认 logits 接口/训练 CE/公共 tuple KV cache 保持不变，新增 `logits_to_keep` 整数（0=全量，正数为当前输入最后 N 个位置，不和 labels 同用）。原生 `generate` 每轮只需 1 个 logits 位置，先截取 final norm 输入再做 LM head；prefill 全部 attention/MLP/KV 计算不变。真实 CPU 两行、32 token、127 vocab 的 logits backing 32,512 bytes → 1,016 bytes；生产 16,576 vocab、1024 token、单行 FP16 单 logits 缓冲理论为 32.375 MiB → 32.375 KiB，**不是**总 GPU 峰值。
- 旧公共首轮 V 是 fused QKV split view，即使 shape 仅压缩 KV heads，也可能保留整份 QKV storage，单 token 即使视图 contiguous 亦然。现在明确独立紧凑存储；真实 CPU 6:1 GQA、B=2/L=9/D=8 的 V backing 4,608 bytes → 576 bytes，K/V shape 与数值不变。显式传入 past 时每层必须有合法 K/V pair，不允许全 None 被误判无 prefix。
- 原生 generate 专属临时压缩 KV buffer 仅在 `eval + no_grad` 使用，按预算上限、初始小 reserve 和几何增长扩容，写入新位置而非逐 token cat 既有历史。SDPA 仍使用原 Efficient Attention/Math 兼容路径，GQA 扩展在算子时仍可能物化；未声称 CUDA backend、速度及峰值实测。公共 forward/cache 仍可独立使用，旧 forward override 不接收内部新参数。KV buffer 不进入模型 state_dict，生成退出释放；预先保留少量容量，结束早时可能有未用 cache 容量，不声称任意 EOS 下总显存皆最小。
- 生成 token buffer 一次分配，早结束时返回紧凑前缀；重复惩罚用批量 seen-token mask 增量维护，不逐步 unique/sort 历史。采样仍基于实际有效 logits，保留 top-k threshold ties 与 top-p 行为；极端有限温度使用适当宽 dtype 和稳定中心化，避免 FP32 下正温度舍入为 0/inf，负无穷屏蔽仍保留。显式校验 ID、输出 logits shape/device/dtype，按 batch EOS 完成行停止抽样。成功/异常时恢复每个子模块原 train/eval flag（含混合模式）。CPU 测试对照完整前缀与增长 cache、绑/未绑权、1/3/6 KV 头及 FP32/FP64/FP16/BF16，固定 generator 对照旧全量投影/rowwise 采样；浮点 kernel 形状变化只保证数值容差内吻合，不承诺跨设备/版本逐 bit 或任意近阈值抽样相同。

## 3. Colab T4 训练与古文聊天 SFT 引擎（`src/inkcat/trainer_t4.py`）

- 支持 `pretrain` 与古文聊天 `sft` 双模式；SFT 采用 `enable_thinking=False` 对齐 `0.2` 古文聊天格式，默认把历史多轮作为上下文，仅监督最后一轮助手回复与 `<|eos|>`；`--supervise-all-turns` 显式监督每轮助手正文和 EOS，始终屏蔽助手头、其他角色正文/EOS 与模板分隔符。Unicode 与旧 whitespace 编码共用模板与掩码边界，未闭合的普通 `<|` 文本不会吞模板 EOS，合法旧特征及 hash 不变。若左截断移除了整段提示词，保留的首 token 仍仅作上下文；有且仅有可预测的后续 token 算入监督数。Colab 读取原有 `{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}` 文本 JSONL 格式，接受 system/user/assistant 及历史 tool_response 角色，末轮不是助手、空监督回复、无效角色/Unicode、正文中混入控制标记、非空结构化 images/tool_calls 都报文件及行号，不静默丢弃。已有直接 Message API 合法 tool call 仍按原模板渲染，但拒绝其 JSON 中注入控制标记、非有限数或无效 Unicode；未开启 0.3 多模态训练。预训练的原始 token 窗口格式不变。
- 训练读取前可用零依赖 `python -m inkcat.colab_runner preflight-data --train-bin train.bin --seq-len 1024 --val-windows 32`，或 `preflight-data --train-jsonl train.jsonl --val-jsonl val.jsonl --tokenizer-path vocab.json`；正式训练复用同一预检。Packed 保留既有小端 uint16、非重叠 L+1 窗口和尾部验证切分，整个流（包括未使用尾 token）检查 ID、固定文件身份并计算原有 SHA-256；每次窗口读取核对快照，报告未使用尾 token/跨窗转移。如提供词表，另外检查 token ID 实际存在于词表。训练与验证中完全相同的 packed 窗口或 SFT 模型可见样本明确报错（SFT 含第 64 条以后未抽样的验证记录）；SFT 读取所有行、拒绝重复 JSON 键/损坏 UTF-8/非有限数和读取中改变的数据，报告截断目标、未知目标、同分区重复及验证抽样数量，不自行删除训练记录。全轮监督另按左截断后的实际因果输入前缀及连续监督位置索引（增量哈希、命中精确比对），即使短行与长行完整特征 hash 不同，也能拒绝同一已监督回复；默认末轮模式保留完整样本检查。保留 source-level `all_unknown_reply_examples`，有效正文目标数、未知正文目标数、全未知有效回复及仅 EOS 样本分别记录，排除左截断造成的误读。原有 SHA 与历史游标口径不变；报告仅验证确切内容重叠，不证明作品/来源独立、近重复清洗或原始分片来源正确，也不生成或改写数据。所有报告 `quality_passed=false`。
- `device_runtime.py` 统一固定设备（`auto` 解析当前 CUDA 编号或 CPU；`cuda`/`cuda:N` 检查可用性及索引，拒绝不支持的 backend/无效编号）与计算精度：命令 `--precision auto/fp16/fp32`，CPU FP32，CUDA 默认 FP16 AMP，显式 FP32 关闭 ambient autocast。训练 FP16 只在前向启用 autocast + GradScaler，backward/optimizer 在禁用 ambient autocast 的上下文；改变已构造 trainer 的 AMP 策略须新建 trainer。生成使用一个持续的 autocast 上下文复用权重转换缓存，不每 token 重新开启，显式 FP32 也传递到生成。legacy RMSNorm fallback 保留 FP64 输入的 FP64 累积、低精度用 FP32 累积。CPU 真实小张量验证数值与上下文，CUDA 设备调用边界仅合成测试。
- 设备选定后训练/benchmark 使用实际索引做 optimizer CUDA 路由、同步、峰值统计及 GPU 名称/SM/总显存查询；`peak_vram_mb` 历史键的单位为 MiB，范围是当前进程该设备 allocator 的 allocated 峰值，不是全部 GPU/其他进程占用，CPU `peak_vram_measured=false`。训练会话在模型分配前重置该设备峰值；benchmark 记录 baseline、setup/warmup 和 timed 两段峰值并取最大值，预热须真实完成一次更新（AMP overflow bounded retry），计时失败仍保留已观测预热峰以及故障阶段；无效单条 benchmark 不会吞掉其他条目。CUDA 调用传参、预热与异常统计在合成设备边界核验，未测真实 T4 峰值或速度。
- 训练继续采用梯度累积、梯度范数裁剪、`zero_grad(set_to_none=True)` 与同目录临时文件 + `fsync` + `os.replace` 原子检查点（回载强制 `weights_only=True`）。新 checkpoint 标明 runtime device/compute precision；跨精度恢复警告并按新精度重建 scaler，不把旧设备的 built-in AdamW/SGD fused/foreach/capturable 派发选项覆盖新 trainer 的构造策略，保留已保存算法超参与状态；外部 optimizer 必须绑定移动后的模型参数，已有 dense moment 不得留在其他设备。
- Colab 续训仅从完整 `inkcat-t4-checkpoint-v1` 恢复：核对文件步数、阶段/模型/优化器、模型键与张量形状、优化器参数组及已知状态形状，并使用真实保存的游标和随机种子。新检查点额外绑定参数名与优化器组内顺序，避免同形参数的位置错配；旧合法 v1 无参数名时警告且保留位置/形状验证，旧 `adamw8bit` 无实现名时只接受能核对的非空状态格式。新检查点绑定启动时的训练数据指纹及窗口/切分配置；旧 v1 没有指纹时明确警告后按其有效游标续跑，不能声称已核验旧数据身份。SFT 初始化权重是独立入口，不复用预训练优化器和步数。只有梯度累积边界可以保存；每次成功推进至会话目标时先保存再评估，状态 JSON 中 `checkpoint_step` 表示已保存的重启步数（可能落后于内存中的 `step`），失败尽力记录 `failed` 及错误。保留数为 0 时不裁剪；损坏或歧义编号拒绝自动选择，不静默回退。此契约不保证跨硬件位级重现或进程被强制杀死后仍能写状态。
- 恢复 AdamW/SGD/Adafactor 时，在廉价身份/账本/随机性检查后、实际模型分配前验证已知 optimizer 的 group 参数、moment 数值/必要键及整数 step；合法懒初始化空状态和旧整数/浮点整值 step 继续支持，AdamW 计数须可实际加一而非饱和或回绕。已声明参数名可在分配前核对状态形状，legacy 无名仍由 live 位置绑定；live 应用前核对实际参数 dtype，防止宽 dtype 的有限 moment 转窄后溢出。二阶矩非负、所有已知 moment 有限；使用 min/max 标量归约，不构造整份 bool/转换 moment。GradScaler 的五字段、正且实际舍入后倒数也可表示的 FP32 scale、growth/backoff 和 int32 tracker/interval 均预检，更新边界的非法 scale 阻断提交。实际发布 checkpoint 之前也检验 Inkcat 权重与已知状态；失败保留原文件。新校验仅在保存/恢复及 scale 边界，不每步扫描所有权重，未声称能验证任意外部 optimizer/AMP 加速器；bitsandbytes 仍保留原身份/结构检查。CPU 两版小型回归，不替代 T4 实测。
- 梯度累积按实际 `labels[:, 1:]` 非 `-100` 目标 token 的总数归一化；在 FP16 下先用有界参考分母累积 token 加权梯度，AMP unscale 后按真实窗口目标数重归一化再裁剪，与合批 token 平均 CE 对齐。短尾可通过 `T4Trainer.train_step(batch, flush=True)` 明确结算，不完整窗口禁止保存；全掩码窗口不调用优化器（防止假步数及权衰）。只有成功优化器更新前进 global_step/LR；AMP 溢出重放原窗口，保留已提交游标，连续 16 次终止而非死循环。非 AMP 非有限梯度、部分 backward/optimizer 失败会阻止继续训练或保存，直至有效检查点重新恢复，并重新创建可能受损的 GradScaler。
- 训练报告的监督 token 数与 CE 的 `labels[:, 1:]`、`-100` 掩码一致，步内/会话损失按有效目标加权。`tokens_seen_basis` 标明累计口径，旧预训练 L+1 窗口计数仅在能准确核对时换算，否则标记混合旧口径；`session_target_tokens` 包括已完成的重试微批次处理量，`session_applied_target_tokens` 只统计成功更新的目标，累计游标/目标数仅在成功更新后提交。历史 AMP 旧步数不能追溯实际更新，`step_basis` 明示混合旧口径。验证 NLL 按有效目标 token 加权，PPL 为真实 `exp(NLL)`，不可表示时为 null 并标明 `val_ppl_overflow`。状态保留 `val_step` / `samples_step` 区分陈旧评估；benchmark 的 `tok_s` 为输入 token 吞吐，`supervised_tok_s` 为目标 token 吞吐，`sec_per_step` 以微批次计时，warmup 独立结算累积边界后再计时，并报告真实 `optimizer_updates`、跳过窗口与尾部未结算微批次数。
- `eval-chat` 接受原来的单提示和有效 SFT 多轮 JSONL，末轮助手参考答案不进入生成输入；支持 system 历史并严格解析文本 JSON；拒绝空面板、无效角色/Unicode、控制标记、非空结构化 images/tool_calls、歧义 JSON、非法采样参数或越界上下文。评估严格加载完整权重，Han 指标包含当前 Unicode 字库中的扩展/兼容汉字；可见字符串指标之外，报告生成、解码、未知/未映射和非结束控制 token 的个数及覆盖率（排除末尾 EOS 的分母），避免隐藏无效生成。训练样本也记录该诊断。JSON 报告只写有限值并原子替换，禁止覆盖源数据/权重；数值异常不标为通过，始终 `quality_passed=false`。

### 会话预检、提交账本与失败阶段（`session_runtime.py`）

- 在读数据/加载 Torch/构造模型前核对 optimizer、chunk、warmup、整型 batch/accum/窗口、有限 LR、输出路径及模型命名张量规格等无须模型的信息；非法数据与恢复 seed/fingerprint 等契约错误仍保持旧 status 文件不变。有效请求的操作性 setup 故障（设备、目录、模型/优化器/权重恢复等实际运行错误）写 `failed`、具体 `phase` 及仅候选的 checkpoint（区分是否已发现；未验证时 `step/checkpoint_step` 为 null），GPU 能查询时最佳努力记录观察的 allocator peak。实际运行失败另有 `training` / `checkpoint_save` / `checkpoint_retention` / `validation` / `sampling` 阶段。
- 每个 microbatch 核对合法整数 cursor 增量、实际目标标签数、bool stepped/boundary 与已应用 target 数。Packed 每窗口目标数为 seq_len；SFT 依据 `labels[:,1:]` 的有效目标数及固定 shuffle 顺序用前缀和/循环计算（无需从头迭代巨大 cursor）。`step/cursor/tokens_seen` 只在完整且已验证成功窗口一起提交，`observed_trainer_step` 单独报告已观察的内部 optimizer step；若更新之后的指标校验故障，不把未提交的窗口报告为完整进度。`checkpoint_step` 仍是已验证/成功保存的文件步数。
- 新 checkpoint `progress_ledger` 绑定本会话起点的 step/cursor/targets 及 micro_batch/grad_accum；保存和续训均核对 segment 的实际成功更新数、cursor 与按原数据预期的 target 增量，shifted_targets 口径还核对累计计数，checkpoint metadata 中 ledger 批次参数须与原 saved update settings 一致。下次会话允许改变批次参数并建立新 segment；旧有可靠 fingerprint 的 shifted 数据仍可核对 target，其他合法旧 checkpoint 明示 `legacy_cursor_only`，不能核对的历史计数保留标记 legacy 混合口径，而不是静默重算。`outcome` 分别标记 `target_completed`、`already_at_target` 与 `no_updates_requested`。
- 同主机使用本地临时目录 OS advisory lock（实际 Linux 独立进程回归）同时锁 checkpoint 目录及 status canonical path，异常退出释放，不在 Drive 留持久锁标记。检测到新步已有 checkpoint 时拒绝覆写，锁冲突不会覆盖其他会话状态。它不能协调不同 Colab VM 或不遵守锁的外部写者；共享 Drive 必须由用户安排唯一 writer，不能当成分布式事务。

### 完整续训 artifact IO 与预检（`artifact_io.py`）

- 全量训练续跑、权重读取共用源文件 regular/nonempty、ZIP magic、inode/size/mtime/ctime 快照和 CPU `weights_only=True` 反序列化；直接 trainer API 明确拒绝关闭 weights-only。标准 ZIP 默认 private mmap，不为拒绝无效 metadata 而预先复制全部权重/optimizer；旧非 ZIP 仅在当前安全 loader 支持时 eager；PyTorch 2.16 的 weights-only 非 ZIP 拒绝转为明确格式错误，提示标准 ZIP checkpoint、不重试不安全 pickle。仅识别该明确格式拒绝，不吞掉损坏或不支持 pickle global 的异常。调用方把 Torch 全局 mmap 设为共享时安全 eager，不改变全局配置。新状态/返回 `checkpoint_read_basis=private_mmap/eager_cpu`，fresh 时为 null。
- Runner 在模型分配前检查 v1 完整封装、step/阶段/模型/optimizer 声明、命名模型形状、saved update settings、seed、训练数据 fingerprint、游标/目标 ledger、全部已知词表声明及 RNG 格式；仅读取一次 artifact，把同一已检快照传给 trainer。Live 阶段仍严格核对实际参数组/状态形状、模型值/目标 dtype、optimizer/scaler 及 RNG，防止对不同模型误恢复。源文件变化在加载、进入/完成 state 应用边界检查；若已发生部分应用，trainer 保持阻断。旧合法缺失字段的兼容与警告不变。
- Private mmap 是写时复制，不代表外部原地改写后的不可变内容。恢复后仅复制实际 optimizer 仍引用的 CPU 源 storage，已转入 CUDA 的大矩无需再复制；共享 backing storage 的 view 保持同一新 storage。在真实 CPU 小型回归中，旧映射直用会让外部改写的 moment 变为 999，解除别名后原值不变。小型 48 MiB 三 storage 文件只读 metadata 的 Linux RSS 增量，eager 为 50,832 KiB、mmap 为 1,668 KiB（非完整恢复峰值或 CUDA/Drive 性能结果）。保存不显式构造整模型 CPU 副本，交给 Torch ZIP 按 storage 序列化；实际 GPU→CPU 传输/峰值尚未实测。快照不是防恶意并发或底层文件系统错误的事务/hash 保证，禁止读取中原地覆盖，跨 VM 仍须唯一 writer。

### 本地古文聊天会话与生成边界（`chat_cli.py`）

- `ChatSession` 的内部历史只含文本 user/assistant；所有暴露的 Message 对象独立复制，拒绝正文保留控制 token（包括普通字符生成后拼成保留标记）及不同的 pending user，空/已完成历史不伪造无 user 的 assistant prompt。单轮 prepare 由模型与 session context 较小上限扣除 generation budget，按完整最旧轮裁剪，保留用户 history 上限内的数据。prepare 捕获 revision 与本 session 的绝对已完成轮数；只有同一 revision 的合法完整回复才能提交，reset/并发改历史导致旧回复明确拒绝。
- 固定 seed 仍使用原 SHA 派生口径，但轮数来自当前 session 而非 engine 全局；stateless 也独立累计，session.reset 清零。聊天引擎加串行数值/RNG scope（不声称隔离任意外部 Torch 线程），checkpoint 模型 CPU 初始化不消耗调用者 RNG。MPS FP32 autocast 指向 MPS（无支持时无需禁用），本地 generator 不支持时先 snapshot MPS RNG，再 seeded sampling，成功/异常均恢复；缺状态恢复 API 明确拒绝。只做 CPU 真数值与合成 MPS 路由/状态调用验证，未运行 Mac。
- `chat` 单轮 CLI 在加载完整模型前核对生成预算及实际可见 prompt token 数。chat、eval-chat、训练固定样本共用 `generated_suffix`，核对单行 shape、整数 ID、完整原 prompt、模型 vocab 范围及至少一个生成 token/预算；合法未映射的词表 ID 仍计未知，不把无效输出伪装成文学质量。chat 计时包含生成结果读回 host 后的设备同步；REPL 生成中 Ctrl-C 取消本轮，输入阶段退出。所有离线报告 `quality_passed=false`。

### 本地 Web Playground 与 HTTP 会话边界（`chat_server.py`）

- Standalone `python -m inkcat.chat_server` 与 runner `serve` 共用参数/预检；默认回环，生成预算越界先拒绝，不分配模型。保留原直接回环无 token 默认会话 API；浏览器每页/GET API session mint 独立随机 token 和 R22 ChatSession，最多64个内存会话按最近访问淘汰，未识别 token 返回410，不能回退到他人历史。token 隔离会话而非用户认证；显式远程可信网络才允许绑定，非回环 API 必须有 token，不提供 TLS/访问控制，不可公开互联网。模型操作串行，每个 session 独立 seed/重置。
- 请求 Host/port 必须匹配监听策略，存在 Origin/Fetch-Site 时拒绝跨源/站 API mutation；不提供跨源 preflight；chat 仅 JSON media type，严格 Content-Length 唯一性、Transfer-Encoding、大小、GET 无 body、socket 读 timeout，拒绝重复键/NaN/Infinity/非法 Unicode，JSON null 返回400而非无响应。未消费 body 的错误主动关闭连接，engine 无效结果返回有限 JSON 500，不向客户端泄漏内部异常路径。CSP nonce、HTML 单次替换及 textContent 保留离线页面边界。
- 页内成功响应才 append 成对 transcript；错误保留草稿并提示连接中断可能已提交，刷新启动新会话。CPU tiny 真模型验证两页 seed/reset 隔离，其他均合成回环 HTTP，未接触外部服务或生产模型。

### Zero-FUSE 同步生命周期（`colab_sync.py`）

- `SyncBackend` 仍是调用者注入的纯标准库协议，无内置云端鉴权/网络访问。状态 JSON 及 checkpoint 均先用受控临时文件复制，校验源 lstat/fstat regular、非空、dev/ino/size/mtime/ctime 与实际写入字节，支持时以 O_NOFOLLOW/O_NONBLOCK 防 symlink/FIFO 替换。复制过程中察觉修改/删除时不上传，下次重试；复制结束后 live 原文件即使被正常 prune/replace，backend 仍读同一快照。status dedup 按路径、远端名及完整文件身份，不只 mtime/size。后台快照临时文件不进入候选 checkpoint 编号。
- 一个 manager 绑定一个 canonical checkpoint 根和观察到的目录 inode；其他根明确拒绝，同名目录换 inode 不轮换。操作锁序列化整个 run_once（receipt/步数对应同一次事务），状态锁独立，慢 backend 不阻塞 snapshot/计数。远端回执仅 size-verified，确认 newer 上传后才推进 pointer，再 trash 已被替代的 ID；失败保留 pending 并重试，最新 ID 若复用永不删除。要求 backend ID 稳定、trash 幂等及调用者唯一 writer，不宣称远端 hash 验证、分布式锁或进程重启后持久化重试队列。staging 清理是 best effort，失败显式计数/路径，不撤销已验证 receipt。
- 定时及最终 flush 同一 worker 执行；`stop(timeout)` 涵盖等待当前同步和最终 flush，超时抛 TimeoutError 但 worker 未取消、可再次 stop；stop 幂等直到下一次 start，停止中拒绝 restart。周期性未捕获异常单独记录，最终异常返回给 stop 调用者。没有并发第二次 flush 或取消正在进行的 backend 请求的保证。所有这些均以本地合成文件/注入假 backend 验证，未访问 Drive、S3 或真实生产 checkpoint。

### 随机性、续训与采样隔离（`randomness.py`）

- `seed` 严格接受 Torch 可表示的整数（`[-2**63, 2**64-1]`），不把布尔/小数静默截断；packed 原有 `random.Random(seed)` 排列不变。新 full-state v1 增加 `rng_state_dict`（Python、本进程 Torch CPU、所选 CUDA 的 byte state 与设备/Torch 版本），恢复前以独立生成器验证格式和状态，不以损坏 RNG 替换 live 权重。完整恢复成功后再设置随机状态，若设置失败尝试恢复先前 RNG，并沿用 trainer 失败后禁止更新/保存的契约。旧 v1 无 RNG 允许但警告，跨 CPU/CUDA 只恢复可用部分、跨索引/版本明确口径；这只保证已保存边界的 RNG 延续，不保证此前历史或 CUDA/其他版本位级一致。
- `update_settings` 记录实际 LR schedule / warmup / max steps / micro/accum / seq/chunk / clipping / checkpointing / AMP 配置，续训报告 `resume_settings_basis` 与 `resume_settings_changes`。合法的学习率或预算调整可继续，不伪称与原配置等价；旧无完整设置的检查点明确 `legacy_partial_settings`。实际 CPU 随机目标回归对比 uninterrupted 与重启后下一步 loss、权重及 Python/Torch 随机 draws；当前代码默认模型无 dropout 不掩盖旧契约对随机层失效的事实。
- AMP 每个待结算窗口开头捕获 RNG，overflow 清梯度/退 scale 后重置随机状态；runner 只提交成功窗口的数据游标与目标数，同时记 `session_rng_replayed_windows`。失败的 backward/optimizer 仍要求重新加载有效检查点；随机性隔离不让部分更新可继续。
- 训练/评估/benchmark 在有效预检后使用所选设备的临时 RNG scope 并在成功/异常退出时恢复调用者 Python/CPU/所选 CUDA 的状态，真实 Torch 不再调用全设备 `manual_seed`。训练评估及样本使用独立派生 seed（稳定 SHA-256 namespace/payload；样本含 seed/阶段/step/prompt IDs，eval 含 seed/category/prompt IDs），每个提示独立 `torch.Generator`，`sampling_seed_hex` 保存完整 64 位值。改变评估频率、prompt 顺序或会话拆分不会把样本 RNG 泄漏到后续训练；默认直接 `model.generate` 未提供 generator 时仍沿用当前全局 RNG。合成 CUDA 单设备调用测试只验证路由，没有真实 GPU 数值/速度结果。此契约面向串行单进程 runner，不保证并发线程共享随机状态、外部 NumPy/私有 RNG 或非确定性内核的复现。

## 4. 权重产物与可追溯导出（`weight_artifacts.py`）

- `export-fp16`、`eval-chat`、SFT 初始化共用权重读取契约；完整训练续跑仍由 v1 full-state checkpoint 验证独立处理。纯标准库按 `ModelSpec` 生成真实命名张量布局（含最终 norm 和未绑权 LM head），导出校验不分配完整模型。严格核对键、形状、声明 preset/schema/step/模型规格；新 runner 使用实际自定义 spec 名，不再默认错标为 500M。旧 raw state dict、无 schema wrapper 与合法旧 v1 仍可用于权重装载，历史 500M custom alias 只在明确自定义 spec 且无新规格声明时警告后按形状检查。未知来源的模型身份与步数明确记录，不因重新导出生成规格而将旧形状-only 来源升级为已验证规格；旧 FP16 step=0 无标记时不能证明实际 step 零。
- 所有读取使用 `weights_only=True`、CPU；标准 PyTorch ZIP 使用 `mmap=True`，只保留模型张量引用，避免先把训练优化器的所有持久状态复制到 heap；旧非 ZIP 文件仅在当前 Torch 支持安全读取时兼容；PyTorch 2.16 明确拒绝该容器时提示重新提供标准 ZIP，绝不关闭 weights-only。验证文件 regular/nonempty、读取前后 inode/size/mtime/ctime 快照，拒绝已发现的替换/修改；调用方应确保 checkpoint 不被原地覆盖，mmap 不能防御任意并发破坏。导出每个张量复制到紧凑独立 FP16 存储（已有 FP16 view 不会连带保存大 backing storage），拒绝非 dense real floating、NaN/Inf 或转换后溢出；评估/初始化在模型分配前检查 finite，Inkcat 全量续跑也在改 live 权重前检查目标 dtype 的有限表示。
- 新训练检查点包含真实 `model_spec`，SFT 已记录 tokenizer map 的 SHA-256，预训练若提供词表也记录且无词表续跑时保留旧已知值。导出透传已知词表指纹；eval/SFT init 遇同大小不同映射的已知冲突会拒绝，旧无指纹仅记录 `tokenizer_verified=false`。SFT init 只加载权重，不复用源 optimizer/scaler、step 或游标，日志记录初始化来源；旧训练 resume 仍按真实旧游标兼容。
- FP16 文件与可选 config 分别同目录 staging + fsync；先准备二者，配置发布后以权重的 `os.replace` 为提交点。一般失败回滚旧 sidecar、保留旧权重；若回滚也失败则明确报告保留的 backup 位置。两路径不可能跨文件系统原子提交，进程被杀死或外部同时改动仍可能留下不一致配对。新 sidecar 带权重的字节数及 SHA-256，零依赖 `python -m inkcat.colab_runner verify-export --weights model_fp16.pt --config model_config.json` 核对字节绑定，不解读 Torch 内部内容或证明配置真实性。`build_checkpoint_manifest` 同样分块流式 SHA-256、拒绝空文件/非法名步数/读取中修改，`metadata_basis=caller_declared` 明示并未解析训练元数据。所有导出、核验与评估报告 `quality_passed=false`。

## 5. 0.3+ 预留扩展模块

`vision.py`、`tools.py`、`reasoning.py`、`agent.py` 与 `data.py` 保持精简、零外部依赖与 100% 离线测试覆盖，为后续在 `Mac mini M5P 64G` / `Mac Studio M2U 192G` 上扩展多语言、识图、工具调用、推理与 Agent 预留统一接口。

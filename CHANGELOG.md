# 更新日志

本项目遵循[语义化版本](https://semver.org/lang/zh-CN/)规范。

> `v0.1` 时代（`0.1.0` 至 `0.10.38`）的完整变更记录与源码永久封存于 [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1) 分支及 [`inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1) 发布页。

## [0.2.0-dev] - 2026-12-29

- **目标收敛与参数量重新评估调大**：明确 `Inkcat 0.2` 以 **Colab Tesla T4（16 GB, `sm_75`）** 为主力算力、以**纯古文聊天能力**（聊天/写诗/改诗/文言写作）为核心交付目标（多语言/识图/工具调用/推理/Agent 保留为 `0.3+` 后续规划）；将模型档位大幅调大为 `inkcat-0.2-t4-500m`（~513M，T4 主力全参 Fused AdamW 张量预算 `7.91 GiB`）、`inkcat-0.2-t4-1b`（~1.07B，T4 极限全参 Adafactor 张量预算 `8.19 GiB`）、`inkcat-0.2-3b`（~2.97B，后续 M5P 64G）与 `inkcat-0.2-7b`（~6.27B，后续 M2U 192G）。
- **新增 Tesla T4（`sm_75`）针对性无损算子优化与完整训练引擎**：
  - `src/inkcat/kernels.py`：实现分块交叉熵 `chunked_cross_entropy`（`seq=1024` 时单 logits 缓冲尺寸理论 4×，2048 时 8×；CPU 损失与梯度等价验证）、融合 QKV + GQA + MemEff SDPA（`FusedGQAAttention`）、融合 SwiGLU（`FusedSwiGLU`）、原生 RMSNorm（`FusedRMSNorm`）、预缓存 `RotaryEmbedding`、零外部依赖 `MemoryEfficientAdafactor` 与 CUDA `AdamW(fused=True)` 工厂；采用延迟导入保持 CLI 与纯标准库零依赖。
  - `src/inkcat/model.py`：新增 `InkcatForCausalLM`（Pre-RMSNorm + GQA + RoPE + SwiGLU + 权值共享 + 逐层梯度检查点 + KV Cache 生成）。
  - `src/inkcat/trainer_t4.py`：新增 `T4Trainer`、`T4TrainConfig`、余弦预热学习率与古文聊天 `-100` 提示掩码编码器，支持 FP16 AMP + `GradScaler`、梯度累积、吞吐/峰值显存统计与原子 `weights_only=True` 检查点读写。
  - 更新 `src/inkcat/config.py`、`src/inkcat/training.py` 与 `src/inkcat/cli.py`：支持 `adamw`/`adamw8bit`/`adafactor`/`sgd` 显存建模、`chunked_ce` 开关与 T4 自动 FP16 精度解析。
- **优化器与规划口径校正**：Adafactor FP32 二阶矩恢复、极小梯度下溢保护、单矩阵 scratch 复用、明确优化器 fallback 与报告实现名；新 checkpoint 绑定优化器参数名顺序。重新按 FP32 持久参数/梯度与实际 moment 形状预算，校验模型实际输入上下文；张量预算非 CUDA 峰值实测。
- **权重产物与文件对核验**：统一 export/eval/SFT 初始化的权重形状与声明身份验证，FP16 紧凑转换和有限值保护，源 checkpoint 快照与 ZIP mmap；配置/权重 staging、失败回滚与纯标准库 `verify-export` SHA-256 绑定核验，保留合法旧格式及明确来源限制。
- **设备与精度运行契约**：固定 CUDA 真实索引、显式 FP32/FP16 AMP、生成单 autocast 作用域、跨设备 optimizer 派发恢复、legacy RMSNorm FP64 累积与 benchmark setup/warmup/timed 峰值与失败阶段，区分 CPU 未测和合成 CUDA 验证。
- **随机性与会话续训**：完整 checkpoint 保存 Python/CPU/所选 CUDA RNG 和更新配置，明确旧版本/设备与设置变化；AMP overflow 回放窗口同时恢复 RNG，训练样本与评估 prompt 使用独立派生种子，run scope 不改调用者全局 RNG。
- **训练会话提交账本**：模型分配前配置校验，操作性 setup 故障分阶段报告，严格验证 microbatch/cursor/target 与成功更新边界；持久化可核对的 segment ledger、区分观察/提交/保存步数及零更新结果，同主机目录/状态 writer 锁与已检测 checkpoint 冲突拒绝。
- **完整续训 IO 与分配前预检**：统一私有 ZIP mmap、安全旧格式读取及文件快照；模型分配前核对恢复身份/账本/词表/RNG 等元数据，同一 artifact 继续严格 live restore，解除恢复后仍映射的 CPU optimizer storage 别名，保存避免全模型 CPU 预拷贝。
- **原生生成与 KV 生命周期**：prefill 尾位置投影、紧凑公共 KV backing 与预算内几何扩容的生成专属缓存，预分配输出和 seen-token mask，极端温度与 logits 契约防错，恢复每个子模块模式，保留旧 forward/公共 tuple cache。CPU 实测存储及数值对照，非 T4 峰值/速度结论。
- **Torch 安全格式兼容**：PyTorch 2.16 不再以 weights-only 读取非 ZIP 容器，统一捕获该明确拒绝并提示标准 ZIP；旧安全 loader 仍兼容实际非 ZIP，raw/legacy wrapper 的 ZIP 逻辑格式不受影响，无不安全 pickle 回退。
- **Zero-FUSE 同步安全与生命周期**：status/ckpt 统一身份快照、拒绝 symlink/跨训练根轮换、可观测清理及待重试旧 ID，慢 I/O 不阻塞状态观察，同一 worker 单次最终 flush 且 stop timeout 有界；纯本地 fake backend 回归。
- **本地古文聊天会话契约**：文本保留标记校验、Message 防御性复制、session 独立 seed/预算与 revision 提交，模型加载前 prompt 预检，chat/eval/样本共享生成输出校验；CPU/MPS RNG 与 FP32 路由、生成取消边界回归（MPS 仅合成）。
- **Web Playground / 并行初始化合并**：恢复 pretrain weights-only init CLI 与完整 provenance，保留 R22 生成校验；同源/Host/HTTP framing 安全、严格 JSON、浏览器独立有界会话、草稿/错误边界、runner serve 别名。
- **多轮 SFT 模板、目标与切分契约**：统一 Unicode/legacy 模板和掩码，防止半截控制标记吞 EOS，拒绝结构化 payload 注入及文本 JSONL 静默丢附件；全轮监督按实际可见前缀/监督段检查 train/val 泄漏，新增有效正文/未知/仅 EOS 诊断，eval 支持 system 历史及严格文本 JSON，正常旧特征与恢复指纹保持一致。
- **优化器/AMP 数值持久态契约**：已知 AdamW/SGD/Adafactor moment、step、算法组参数与 GradScaler 预检/恢复/保存一致，检查实际 destination dtype 范围、非法 scale 及非有限权重，失败不覆盖既有 checkpoint；标量归约无整份 moment 转换，保留合法旧状态及当前设备派发，CPU 双版验证。
- **Web 会话与请求生命周期**：显式隔离契约、独立草稿验证后版本提交，非法响应/reset/关闭不留幽灵轮次；注册表/模型锁分离、有界 HTTP/模型入场、活跃 pin、token 顺序单回执断链重放与前端草稿恢复。回环并发/真实小型 CPU 回归，不是生产认证或部署。
- **监督目标感知损失头**：按原 chunk 跳过无监督投影、部分掩码先 gather 真正目标，native final RMSNorm 与 CE/LM head 同时反向重算、取消整份 shifted hidden 副本；显式半精度模型 CE 与累计 FP32，掩码坏值不污染 head，保留 dense/公开 logits/自定义 norm 与原 AMP 位级回归。CPU 投影行数及梯度实证，不代替 T4 峰值/速度。
- **增量 GQA 与私有 KV 所有权**：单 token 同组 query rows 直接读原压缩 K/V，不重复历史 backing；多 token causal/dropout/T4 SDPA policy 不变。全层 private prefix/容量预检、不同 buffer 所有权、dtype/shape 拒绝与扩容提交边界；真实 CPU 数值/梯度/抽样与 storage 验证，非 T4 峰值或速率。
- **数据源快照与 packed 批次读取**：POSIX nonblocking descriptor 防 stat/open FIFO 替换，统一有界 CR/LF/CRLF/hash 与严格 Unicode/JSON，train/val/vocab 联合身份复核；packed 保持旧 seed/游标/窗口，单批源 descriptor、验证流式与共享 causal token tensor，tiny CPU 实测 opens 9→4，未测生产 FUSE/T4。
- **权重产物 descriptor 读边界**：统一 checkpoint/manifest/FP16 config 的非阻塞身份校验，Linux private mmap 固定已打开 inode 供 Torch metadata 与 storage 二次打开；无法固定路径/共享策略明确禁止 mmap，兼容安全旧容器且不改变全局配置。真实 CPU 复现旧 FIFO 挂死、同大小文件切换读错 99（原值 3）及 ambient 共享映射修改源字节；新读法明确拒绝已检测切换、不改源字节。非 Linux 安全 eager，非生产 T4/Drive 验收。
- **RoPE 位置缓存所有权与精度生命周期**：native decoder 等配置层共用独立 model-local CPU FP32 master 和单 typed pair；module remap 丢弃派生值，防旧 key half/bfloat16→double 复用舍入角度；成对发布、防并发 dtype 混读、增长/复制失败保护及 FP32 频率校验。tiny CPU 实测 3 层 master/typed backing 各减至 1/3，同 seed 权重/RNG、loss、梯度及抽样不变；非 T4 峰值/速度实测。
- **Native 模型物化与权重安装**：显式 FP32 持久参数，修 ambient 半精度加载有限值变 Inf/宽 dtype 不符报告；CPU/CUDA 推理及合法完整 RNG 续训 meta 布局直接目标分配，strict copy 前禁止使用和保存、保持 optimizer 参数身份及文件 storage 隔离。fresh/weights-only/旧无 RNG 保留历史 seed，weights-only CPU 安装后搬运；tiny CPU 实证累计随机初始化元素 7,424→0，fresh 权重/RNG 与基线一致，未测生产 GPU 峰值。
- **归一化梯度与 AMP 裁剪边界**：保持普通 native 乘法/clip 链，有限大梯度的范数溢出、target factor 越界及标量下溢走有界 FP64 chunk 缩放范数，保正确更新而非失败/假跳过；真非有限仍缩减 AMP scale 并重播，未实际降 scale 明确阻断。双版 CPU 实证，非生产 T4 性能。
- **Adafactor 数值活跃态与更新范围**：全体活跃参数/梯度/矩标量预检，正常 FP32 公式与单矩阵 scratch/已绑定 moment storage 不变；危险有限平方、mean 累加、EMA、row 归约、衰减和目标 dtype 用有界 FP64 块核对并更新，实际不可表示或损坏 live state 在提交前拒绝。CPU 小张量数值及 workspace 回归，不是生产GPU性能或任意故障事务。
- **测试配置恢复兼容**：Torch 动态 mmap 配置测试使用显式值恢复 context，避免 pytest 9.2 monkeypatch undo 错误删除实际配置 key 导致后续 deserializer 回归误失败；原真实 MAP_SHARED/weights-only 与恢复断言保留并加强。
- **采样有限数值及 EOS 活跃行**：提取 sampler，保普通原顺序/seed/阈值ties；中间 finite 溢出/下溢先升 FP64、罕见极端用精确有理差与排名回退，修极端温度和重复惩罚误遮罩/误排行。全活跃 EOS 批不 gather 全词表，部分结束行保持原抽样顺序；零预算仍核对 ID。CPU 微型实证，非生产GPU性能。
- **本地文件发布提交边界**：共用 sync staging/descriptor 身份复核/目录同步、runner 新 checkpoint 原子 no-clobber；可见提交后目录错误单列耐久未确认并保留上一恢复点，目录不支持时明确告警。FP16 备份不先移除旧sidecar，权重可见与否决定回滚，区分可见回滚后目录同步失败；实际CPU/本地文件故障注入，不是跨文件/Drive事务。
- **监督 CE 有限均值与计量总和**：原 native sum/AMP 顺序与 sparse/remat 保持，正无穷总和才用中心化 partition、二幂缩放 gap、token-sized 宽精度与必要精确边界回退，避免可表示均值被单 token/跨 chunk 溢出误伤；实际 FP16 投影不增加判定同步，shifted ID 计数同步预检。训练有限 raw sum 越界转精确加权，验证流式精确加权避免微小贡献先下溢。真实 CPU 极值/梯度/AMP 验证，非 T4/MPS 性能或模型质量实测。
- **双轨 CI 验证**：纯标准库 76 项回归在 Python 3.9/3.11/3.12 全绿；新增 `.github/workflows/ci.yml` `torch-cpu-kernels` 作业，在真实 PyTorch CPU 上验证分块 CE 梯度等价、融合算子前反向、KV Cache 一致性、Adafactor 与原子检查点恢复（恒保 `quality_passed=false`）。

## [inkcat-v0.1] - 2026-12-29（归档发布 · 基于 `v0.10.38`）

- 正式将 Stage R5 第二遍完结终局检查点（126M 参数，第 18,312 步，旧域 PPL `45.8249` / 新域 `250.5355`，5 题 `rep8=0.0000`、`rep4≈1.20%`）打包为 `灵猫墨韵 0.1（Inkcat 0.1）` 发布至 [GitHub Release `inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)，全量 `v0.1` 代码封存于 `archive/v0.1` 分支。

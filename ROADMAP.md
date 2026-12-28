# 灵猫墨韵：交付状态与路线图

## 当前维护入口 — 2026-12-13

### 0.10.38 Stage R6 纯古文文学筛选、GPU SFT 引擎与 Stage R5 收官

新增纯标准库[Stage R6 纯古文文学语料筛选与 SFT 种子构造器](scripts/classical_eval/literary_corpus_curator.py)（`lingmao curate`，整块剔除史志与 `redirect_to` 空桩、按细分文学白名单保留原字并做固定词表 OOV 审计、构造聊天/写诗/改诗/文言写作四类 SFT 种子，恒保 `quality_passed=false`，[离线回归](tests/test_classical_eval_literary_curator.py) 27 项全绿），纳入 `.github/workflows/ci.yml` `baseline`/`stdlib-py39`（30 套纯标准库测试）与 `lingmao` CLI（24 项命令，[离线回归](tests/test_classical_ops_cli.py) 48 项全绿）；升级 [src/training/sft_trainer.py](src/training/sft_trainer.py) 支持单卡 CUDA AMP（`float16`/`bfloat16` + `GradScaler`）、真实梯度累积、梯度检查点、原子 `weights_only=True` 检查点读写与四类纯古文 SFT 提示模板（[tests/test_sft_trainer_classical.py](tests/test_sft_trainer_classical.py)）。同步记录 Stage R5 第二遍 `18,312 / 18,312` 步完整收官实绩（`step 18,056` 旧域 PPL `45.8249`）。冻结训练源/数据/检查点保持不变；离线筛选与单元测试不替代真实 T4 运行或人工文学质量验收。

### 0.10.37 古文样本繁简字形/EOS 剖析、收尾辅助模块去重与 AST 门禁

为[古文样本质量检视器](scripts/classical_eval/sample_inspector.py)新增纯标准库 70 组互斥繁简特征字对剖析（`script_profile`：`trad_hits`/`simp_hits`/`trad_ratio`/`script_label`/`han_ratio`）与严格布尔分母 `eos_rate`，并在[阶段收尾打包器](scripts/classical_eval/epoch_closeout.py)的 Markdown 摘要中安全渲染 `inspect`/`compare` 双模式字形与自然停顿指标（恒保 `quality_passed=false`）；彻底去重 [epoch_closeout_helpers.py](scripts/classical_eval/epoch_closeout_helpers.py) 中 8 处重复顶层定义，在 [test_extracted_submodules.py](tests/test_extracted_submodules.py) 新增纯标准库 AST 零重复定义守卫并纳入 `.github/workflows/ci.yml` `baseline` 与 `stdlib-py39`（29 套纯标准库测试）。冻结训练源/数据/检查点保持不变；离线检视与单元测试不替代真实 T4 运行或人工文学质量验收。

### 0.10.36 收尾打包样本集成与 6 阶段 `lingmao demo`

将[古文样本复读高亮检视器](scripts/classical_eval/sample_inspector.py)接入[原子化阶段收尾打包器](scripts/classical_eval/epoch_closeout.py)（支持 `--samples`/`--baseline-samples`/`--no-sample-html`、`sample-report.html` 纳入 `SHA256SUMS` 校验、基线 `rep4==0` 安全渲染与辅助路径符号链接拒绝，[离线回归](tests/test_classical_eval_epoch_closeout.py) 38 项全绿），并升级 `lingmao demo` 为 6 阶段全流程演练（同步生成 `dashboard.html` 与 `sample_report.html`，纳入 CI `baseline`/`stdlib-py39` 双轨校验，[离线回归](tests/test_classical_ops_cli.py) 47 项全绿）。冻结训练源/数据/检查点保持不变；离线检视与单元测试不替代真实 T4 运行或人工文学质量验收。

### 0.10.35 古文复读高亮检视器与全量 Python 3.9 CI 门禁

新增纯标准库[古文样本质量与复读高亮检视器](scripts/classical_eval/sample_inspector.py)（`lingmao samples`，支持单份检视与双臂并排零 CDN HTML5 对照、4-gram/8-gram 重复区间高亮与 `distinct_2`/`distinct_4` 多样性指标，恒保 `quality_passed=false`，[离线回归](tests/test_classical_eval_sample_inspector.py) 25 项通过）；彻底补齐全部 28 套纯标准库测试的 Python 3.9 兼容并在 `.github/workflows/ci.yml` 新增独立 `stdlib-py39` 作业永久验证 20/20 `lingmao` 工具与零依赖安装。冻结训练源/数据/检查点保持不变；离线检视与单元测试不替代真实 T4 运行或人工文学质量验收。

### 0.10.34 阶段收尾原子打包、全量 `lingmao` CLI 目录与零依赖 CI 基线加固

新增纯标准库[阶段/轮次原子收尾打包与防篡改校验器](scripts/classical_eval/epoch_closeout.py)（输出 `classical-epoch-closeout-v1`、`closeout-summary.md`、`dashboard.html` 与 `SHA256SUMS`，强制拒绝对外路径泄漏、未追踪文件、符号链接与 `NaN`/`Infinity`，[离线回归](tests/test_classical_eval_epoch_closeout.py) 28 项通过）；将全仓 19 个纯标准库运维/评测工具全部接入统一 `lingmao` CLI 并新增 `lingmao list` 与 `lingmao demo --json`（[离线回归](tests/test_classical_ops_cli.py) 46 项通过），修复 `stage_trajectory.py --help` 未转义 `%` 缺陷，并在 `.github/workflows/ci.yml` `baseline` 作业接入全部 23 套纯标准库测试与零依赖安装实机冒烟。冻结训练源/数据/检查点保持不变；离线测试与打包不替代真实 T4 运行或质量验收。

### 0.10.33 统一 `lingmao` CLI、零依赖交互看板与演示资产

新增 PEP 621 零依赖打包 [pyproject.toml](pyproject.toml)、统一命令行 [scripts/classical_ops.py](scripts/classical_ops.py)（`lingmao doctor`、`lingmao demo` ~4 ms 5 阶段演练与子命令透传，[离线回归](tests/test_classical_ops_cli.py) 19 项通过）、零外部 CDN 交互式 HTML5 看板 [scripts/classical_eval/dashboard.py](scripts/classical_eval/dashboard.py)（[离线回归](tests/test_classical_eval_dashboard.py) 20 项通过）以及 1080p 演示视频/动图与中英文首页重构。冻结训练源/数据/检查点保持不变；离线测试与演练不替代真实 T4 运行或质量验收。

### 0.10.32 配额断连账本校验与跨阶段双域里程碑对照

新增纯标准库[配额与断连事件账本校验汇总器](scripts/colab_r4/quota_ledger.py)（输出 `t4-quota-summary-v1`，严格区分非限额断连与明确限额、兼容历史省略 `explicit_limit` 记录并支持原子追加，[离线回归](tests/test_colab_quota_ledger.py) 21 项通过）与[跨阶段双域里程碑与父基线对照器](scripts/classical_eval/milestone_comparator.py)（输出 `classical-milestone-comparison-v1`，支持 `runtime_policy`/整型 `cudnn_version` 跨运行时漂移标记、千步斜率与双域背离告警，[离线回归](tests/test_classical_eval_milestone_comparator.py) 21 项通过）。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 运行或质量验收。

### 0.10.31 检查点盘点与保守保留规划及离线评测盲评包

新增纯标准库[云端检查点盘点与保守保留规划器](scripts/colab_r4/checkpoint_inventory.py)（输出 `t4-checkpoint-inventory-v1` 与 `t4-checkpoint-retention-plan-v1`，执行缺步/重步/体积离群审计与零破坏保留规划，[离线回归](tests/test_colab_checkpoint_inventory.py) 21 项通过）与[离线评测节奏与盲评包生成器](scripts/classical_eval/eval_cadence_planner.py)（输出 `classical-eval-cadence-v1` 与 `classical-blind-review-packet-v1`，隔离异常候选并支持确定性零泄漏盲评包与解盲键核验，[离线回归](tests/test_classical_eval_eval_cadence_planner.py) 21 项通过）。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 运行或质量验收。

### 0.10.30 跨运行时权重迁移溯源与双域阶段轨迹对照

新增纯标准库[跨运行时权重迁移溯源校验器](scripts/colab_r4/migration_provenance.py)（输出 `t4-migration-receipt-v1` 与 `t4-migration-provenance-v1`，校验 `weights_only` 无状态携带与归一化隔离防碰撞，[离线回归](tests/test_colab_migration_provenance.py) 18 项通过）与[双域验证及面板轨迹对照工具](scripts/classical_eval/stage_trajectory.py)（输出 `classical-stage-trajectory-v1`，支持逐步与累计回归告警及 Markdown 摘要，[离线回归](tests/test_classical_eval_stage_trajectory.py) 19 项通过）。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 消融运行或质量验收。

### 0.10.29 回执与配额账本校验器及确定性消融归档

新增纯标准库[阶段回执与配额账本 Schema 校验器](scripts/colab_r4/receipt_validator.py)（输出 `t4-receipt-validation-v1`，核验回执/清单/配额账本单调性、`explicit_limit` 语义与公仓泄漏，[离线回归](tests/test_colab_receipt_validator.py) 14 项通过）与[离线消融产物确定性归档与校验器](scripts/colab_r4/ablation_archive.py)（输出 `t4-ablation-archive-index-v1` 与 `t4-ablation-archive-verify-v1`，支持目录与固定时间戳 `.zip` 打包、路径穿越/符号链接拒绝与跨产物身份核验，[离线回归](tests/test_colab_ablation_archive.py) 12 项通过）。冻结训练源/数据/检查点保持不变；离线测试与归档校验不替代真实 T4 消融运行或质量验收。

### 0.10.28 消融离线预演报告与跨检查点面板回归趋势

新增纯标准库[消融离线预演报告生成器](scripts/colab_r4/ablation_dry_run_report.py)（联合 `readiness_check.py`、`ablation_orchestrator.py` 与 `ablation_runner.py` 输出 `t4-ablation-dry-run-report-v1` 与 Markdown 启动清单，[离线回归](tests/test_colab_ablation_dry_run_report.py) 9 项通过）与[跨检查点面板回归趋势分析](scripts/classical_eval/panel_regression.py)（基于 `panels.diagnose()` 输出 `classical-panel-snapshot-v1`、`classical-panel-comparison-v1` 与 `classical-panel-trend-v1`，[离线回归](tests/test_classical_eval_panel_regression.py) 10 项通过）。冻结训练源/数据/检查点保持不变；离线测试与预演报告不替代真实 T4 消融运行或质量验收。

### 0.10.27 受控 T4 消融端到端编排与启动前就绪检查

新增纯标准库[消融编排与结果审计器](scripts/colab_r4/ablation_orchestrator.py)（串联 `ablation_plan.py`、`ablation_runner.py`、`ablation_bridge.py` 输出 `t4-ablation-bundle-v1` 与 `t4-ablation-audit-v1`，[离线回归](tests/test_colab_ablation_orchestrator.py) 13 项通过）与[遍末边界及消融启动前就绪检查](scripts/colab_r4/readiness_check.py)（输出 `t4-readiness-report-v1`，就绪/未就绪退出码 `0`/`2`，[离线回归](tests/test_colab_readiness_check.py) 42 项通过）。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 消融运行或质量验收。

### 0.10.26 受控 T4 消融工作区执行器与防篡改清单

新增纯标准库[受控 T4 消融工作区执行器](scripts/colab_r4/ablation_runner.py)，基于 `t4-ablation-plan-v1` 合同物化对齐 `scripts/continue_classical.py` 字段与 `--pilot-updates`/`--full-stage` 边界的隔离 `control`/`treatment` 阶段计划与命令，并生成不可覆盖的 SHA-256 工作区清单与防篡改校验；[离线回归](tests/test_colab_ablation_runner.py) 13 项通过。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 消融运行或质量验收。

### 0.10.25 消融评测门控桥接与按种子配对续写对照

新增纯标准库[消融门控桥接](scripts/classical_eval/ablation_bridge.py)，把 `classical-eval-report-v1`、双域验证回执与原始预测按同一检查点严格绑定后接入 `evaluate_ablation_gate`，提供 7 类续写故障按 `(item_id, seed)` 的 `resolved`/`added` 拆解与 `t4-ablation-verdict-v1` 规范裁决；[离线回归](tests/test_classical_eval_ablation_bridge.py) 11 项通过。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 消融运行或质量验收。

### 0.10.24 非相邻复沓诊断与受控 T4 消融契约

[评测诊断](scripts/classical_eval/panels.py)新增 `find_refrain_repeats`（非相邻句尾复沓与短主语框架，`refrain_repeat` 增量提示，[离线回归](tests/test_classical_eval_panels.py) 32 项通过）；新增纯标准库[受控 T4 消融计划与晋级门禁](scripts/colab_r4/ablation_plan.py)（支持 `han_local` 与 `epoch_window_shifts`/`allow_extra_window` 防碰撞隔离契约及保守晋级门禁，[合成回归](tests/test_colab_ablation_plan.py) 52 项通过）。冻结训练源/数据/检查点保持不变；离线测试不替代真实 T4 消融运行或质量验收。

### 0.10.23 古文评测诊断与退役检查点离线拷贝

[评测诊断](scripts/classical_eval/panels.py)在 `diagnose()` 中按原始偏移追加周期性重复、密集书名号标题重出与交替/插槽条款模板三类复核提示，不改既有训练身份；[离线回归](tests/test_classical_eval_panels.py) 29 项通过。[退役检查点拷贝](scripts/colab_r4/eval_copy.py) 改为纯标准库独立拷贝，校验退役云端点身份，并加安静窗口/保存窗口守护与按步目标计数；[合成回归](tests/test_colab_eval_copy.py) 72 项，两套离线套件 Python 3.12 下合计 154 项通过。冻结训练源/数据/检查点保持不变；离线测试不替代实时 T4 恢复、双域验证或语义质量验收。

### 0.10.22 记录间局部重出核查

用[局部匹配模块](src/corpus/local_matches.py)回查新增和继承的条目。逐对检查命中位置附近的全文，区分重录、同事异文与套语。命中只提供复核依据。[操作说明](docs/data/classical-corpus.md#记录间局部重出核查01022)

### 0.10.21 末批余量与切口移动

用[分窗核查工具](docs/data/classical-corpus.md#末批余量内的额外窗口01021)比较不同计划的同篇前文覆盖。在相同初始权重、数据和预算下，后续分别核对恢复、重复、文意连续性与吞吐。

### 0.10.20 显式行首 ◎ 只读分篇核查

对整卷隔离的底本，用[分篇核查模块](src/corpus/sections.py)找出独立篇题。按原页回查篇首与篇尾，排除跨篇误拼和段落重收，再核对与评测材料的重合。详见[操作说明](docs/data/classical-corpus.md#显式行首分篇核查01020)。

### 0.10.19 局部重复训练对照

保留零权重对照，先比较相同原文中跨句读的重复、正常排比和引用。选取同一检查点、相同词表和训练目标预算，只在独立小实验里启用 `han_local`。验收时分别检查跨断点的完整状态、两组验证损失、补字与指定底本异文排序、长段连贯性和提前结束率。单独的候选计数不作为启用条件。

### 0.10.13 训练切口对照

在独立新阶段固定相同权重、词表、训练流、种子和有效目标预算。先关闭重复惩罚，在短流上对比固定切口与按遍移动切口。断点分别放在非零位移的遍中和遍末，比较恢复后的完整状态。再核对两组验证、补字和异文排序、长段续写。原训练保持冻结。

### 0.10.12 续训核验与重复惩罚对照

新阶段先核对实际恢复回执、首条计数与下一次云端保存。重复惩罚保留零权重对照，在相同起点、语料、目标字数和采样条件下试验非零权重。逐项核对复读、短输出、连贯性及两组验证损失。冻结阶段不替换源码。

### 0.10.11 古文独立评测

用[只读评测](scripts/classical_eval/README.md)比较同一批开发题上的查表结果和不同训练步的表现。补字与异文排序关注按作品汇总的增益，长段续写另做匿名配对盲评。保持最终测试封存，列出训练暴露风险、样本不均与语义复核中的未决问题。

### 0.10.10 古文对照与检查点

分页感知摄入、重复损失与文档隔离已经汇合。[Colab 续训控制](scripts/colab_r4/README.md)与[独立 MLX 试训](experiments/classical_mlx/README.md)分开保存，不互换权重。后续比较完整验证集、汉字预测、贪心复读及同量数据的二元基线。保留语料授权和分割审查，质量验收仍开放。

### 历史维护入口 — 2026-12-09

当前重构分支定位仍为 **Experimental — Preparing for Archive**。分支在 `2026-11-15` 审查后已完成两轮有界 CPU 工程收敛与职责解耦；下方 `2026-11-15` 矩阵及 `R0–R3` 条目作为历史审查快照保留，不再表示这些基础接口尚未实现。当前工程证据与分层边界统一见 [实验报告](EXPERIMENT_REPORT.md#current-engineering-evidence--2026-11-29)，执行门禁见 [VALIDATION](docs/development/VALIDATION.md)。

- **已落地的有界 CPU 工程能力（仅限单进程 CPU 合成数据门禁）**：
  - Tokenizer 整数 ID 契约、数据准备与清洗 URL 后正文及标点保留（`1fd15c18`）、best-fit 打包实际已用槽边界（`c5648280`）、格式化/清洗同源软硬链覆写保护（`samestat`）、以及多源下载器重试/校验和/断点续传与防路径穿越归档解包（`src/data/downloaders.py`）。
  - 模型架构规格（`ModelArchitectureConfig`，显式 `ValueError` 校验兼容 `python -O`）与训练运行预设（`TrainingConfig` / `TrainingPreset`）已解耦；`src/trainer.py` 与 `src/training/`（`base_trainer.py`、`pretrain.py`、`sft_trainer.py`、`rl_trainer.py`）通过 `src/training/runtime.py` 共享设备解析、AdamW 分组与安全 fused 回退、梯度裁剪与 GradScaler 步进、恢复指纹、MLA 预训练权重解析、因果语言模型损失/数据构建及指标记录。
  - `MultiHeadLatentAttention`（MLA）已在 `src/model.py` 实现联合低秩潜空间 KV 缓存与解耦共享 RoPE 键，并通过 CPU FP32 全序列与 prefill/decode 分段等价性及缓存字节压缩回归（`tests/test_mla_cpu.py`）。
  - 单进程 CPU 完成 epoch 精确续训恢复（`tests/test_cpu_training.py`）与基于真实预训练 checkpoint 重载的实验性 CPU SFT 微调及精确推理权重往返（`tests/test_sft_cpu_smoke.py`、`benchmarks/micro_mla_sft.py`）已通过离线回归。
- **尚未验证 / 仍保持开放的独立边界（严禁由 CPU 合成门禁外推）**：
  - 公开 `src.run` 入口与 `src/training/` 实验性训练器虽已共享底层 `runtime` 原语，但各自承担 CLI 与原型验证职责，不能包装为已验收的多卡生产训练平台。
  - CI 包含 `baseline`、`tokenizer-id`、`cpu-training` 三项；分支 `1fd15c1` 的 [CI 46256505396](https://github.com/Luckycat133/train_a_model/actions/runs/46256505396) 与 `6f72b3a` 的 [CI 47383504485](https://github.com/Luckycat133/train_a_model/actions/runs/47383504485) 为对应历史提交的运行记录，不替代新提交的检查。
  - 真实授权语料预训练与作品级去重切分、SentencePiece BPE/Unigram 训练验收、CUDA/MPS/多卡分布式执行、`torch.compile` Inductor 实际加速收益、真实偏好语料 RL（DPO/GRPO）闭环质量验收、held-out 语言模型质量指标（G6）以及历史大体积权重清理仍未验收。

### 2026-12-09 — 独立阶段续训与当前外部调度

用户授权在已备份 v3 研究库上继续清洗准入及 base model 质量优化。0.10.4 新增独立 `scripts/continue_classical.py`：新阶段从核验过的 v2 模型权重显式 warm start，重置优化器/调度器/scaler/数据游标/RNG，绑定新的运行、数据、计划、源码和父检查点身份；同阶段才完整恢复，并支持多 epoch。冻结 v2 单遍及原指纹保持不变。新阶段 GPU、保存恢复、全留出集和生成质量证据仍须逐项取得，不能继承 v2 工程结论。用法及门禁见[阶段续训](docs/data/classical-corpus.md#阶段续训0104)。

当前外部授权任务每天北京时间 15:00 触发一次；先跟进原作业，资源可用时在阶段诊断基础上持续有意义的训练至 Colab usage limit 或资源回收，之后复盘，次日续训。完整检查点按最多 250 步或 300 秒在更新边界同步保存；强制回收后不承诺还能补存。单阶段、单遍完成和撞限均不自动删除或停用任务，只有用户明确要求才停止。下方“任务已删除”仅记录原 v2 收尾时的历史动作，已被这次持续质量目标与调度指示覆盖；训练软件本身不管理外部定时任务。

### 2026-12-08 — 冻结 v2 完整单遍与 held-out 评估

- 免费 T4 / `torch 2.14.1+cu130` 从最新 8750 步经下载 SHA 核验后真实 GPU 续训，9120 updates / 74707867 targets，remaining 0、`pass_complete=true`、退出 0；9000/9120 完整检查点自动 Drive 保存成功。冻结源、数据、词表、模型与指纹不变，未混入 v3 review 新增语料。
- 完整 validation 727369 targets：NLL 3.931152 / PPL 50.9656；test 287398 targets：NLL 4.028126 / PPL 56.1556。推理严格加载及有限 CUDA logits 通过；五个 prompt 生成仍重复、语义/事实不可靠，工程完成不等于语言质量通过或指令能力。
- 本次只补最后 370 步 / 3027968 tokens，约 381.816 秒含保存/小评估/生成，非整轮从零耗时。完整权重、推理权重及结果已保存至 Drive 且独立元数据一致；最终完整检查点已在 Colab 同 Torch 环境由新 Store 完整重新下载并通过 SHA/完整状态/采样器核验，读回不额外更新优化器；Mac 本次未形成最终完整 checkpoint 副本。自动续训任务已满足停止条件并删除，当前聊天保留，未宣称仓库归档完成。原 667/1skip 和 CI 是先前代码门禁，本次未重跑；[完整证据与限制](docs/data/classical-corpus.md#冻结v2完整单遍结果2026-12-08)。

### 2026-12-07 — 0.10.3 Drive 多分块上传修复（历史）

- 免费 T4（`torch 2.14.1+cu130`）已从第 1000 步恢复至 1250 步（10240000 tokens），观察约 14.5k tokens/s、峰值 7.45 GiB。首次多分块上传因裸 `httplib2.Http` 误处理 HTTP 308 而抛出 `RedirectMissingLocation`；保存屏障停止进程，保住第 1000 步云端及第 1250 步本地完整状态。
- 用官方 `build_http` 修正传输后，真实第 1250 步完整检查点已补传，独立 Drive 连接器大小/MD5 核对通过，无须重跑 250 步。永久 `build_drive_service` helper 统一上传适配配置，不改冻结训练源码 `2a5d9b6`、数据或指纹。
- 小于单个分块的旧 CPU 验收没有覆盖中间分块 308；真实 loopback 多分块传输四项已实际通过，非 mock、非 skip。2026-12-07 整套 667 项通过、1 项 CUDA-only 跳过，退出 0。修复 bundle 已上传并核验 MD5。
- 真实 GPU 多分块闭环已通过：重新下载服务端 1250 步并核验 SHA，1500 步完整状态自动上传并经服务端 size/MD5/`complete=true` 确认后继续，已观察到 1625 步；独立 Drive 连接器核对通过。该作业在 2026-12-07 约北京时间 17:56 被 Colab 以 `inactivity or maximum duration` 断开，具体原因未能区分，未重连/重启；最后观测 8850 步，云端最新完整点 8750 步，已单线程独立完整下载并通过哈希、完整状态及采样器加载核验；Mac 仅做读取验证，当时 8750 步 GPU 实际续训尚未执行、单遍未完成；该点已于 2026-12-08 在同指纹下恢复并完成，未固定回退 1000；固定目标验证不替代最终完整 held-out 评估。

### 2026-12-06 — 0.10.2 古文研究数据库扩充

- 继续当前任务内的收集与清洗：新增 26 + 79 个 review 来源版本，保留 6413 份完整源文件 / 63771937 原始字符。统一库 130 个全文版本（25 approved + 105 review）、780782 行：377107 条完整源记录 / 194965726 原始字符，403675 派生段落，总行含 7583 溯源父记录。目录 10148 个条目中已取得固定全文的 KR_ID 为 128 个，覆盖仍不完整。
- 新增事务合并、溯源审计、独立质量覆盖层及全局规范化精确指纹索引，命令见[数据库说明](docs/data/classical-corpus.md#研究数据库扩充0102)。保留古注待审；缺字占位和明确卷题/目录/卷尾保守排除；candidate/精确代表项不等于训练批准，不宣称已完成全库近重复去重。
- 新来源全部 review，不进入冻结 v2 续训身份。后续先完成语言/许可复核与作品/近重复簇隔离，再建立新快照和门禁。Kanripo 组织许可声明不能代替逐本审核。软件回归与数据库质量结果分别记录。
- 当前免费 GPU 仍受 usage limits 限制；继续数据整理，不购买算力、不切换账号、不增加后台自动化。原训练恢复点和历史实验保持原身份。

### 2026-12-06 — 0.10.1 Drive 自动检查点

- 独立[续训入口](scripts/pretrain_classical_durable.py) 每 250 步同步保存完整状态；Drive API 服务端大小和 MD5 校验通过后提交完成标志。失败停止继续训练，已保存旧点保留。
- 查询同运行、同指纹的最新云端完成记录；下载 SHA-256 校验失败时回退更早完好点并记录原因。突发终止仍可能重跑最后最多 250 步及在途保存覆盖的进度，未承诺零丢失。
- 原训练源码仍固定 `2a5d9b66def189b17970223ef8ae0517940fb307`，不改模型、采样器与恢复指纹。真实 Colab CPU 云端保存/下载及 2+2 vs 4 全状态精确恢复已通过；第 1000 步完整检查点已按新流程上传并由独立 Drive 连接器读回核对。本地整套 593 项通过、1 项 CUDA-only 跳过（2 条已有 SyntaxWarning）。
- GPU 重连仍提示 usage limits，全量续训尚未启动；CPU 云端通过不替代 GPU 端到端验收。没有新增后台自动化、付费算力或账号切换。

### 2026-12-06 — 0.10.0 有界古典语料研究管线（归档前收尾）

新增用户授权的有界古典语料研究管线，非主 CLI 替换，不提交权重和数据；保留已有归档历史定位，归档验收条件不变。v2 事实置顶，v1 历史事实保留：

- v2 语料：25 个固定来源版本；370694 条完整源文记录 / 131033789 原始字符，84757 派生段落；数据库共 455451 行（含 1170 条 provenance_only 父记录），准入 410403 行，quarantine 45048 行含 1170 父记录，不可等同全部是脏数据；catalogue 候选 10148 条并非全文全获取。v2 快照 400465 条 / 75322172 字符（train 392950 / 74314918，validation 4106 / 723264，test 3409 / 283990），字符词表 16539，train 74707868 tokens；原文 + 父子段落位置溯源，Kanripo `--paragraphs` 仅隔离坏段并保持 book work_id，清洗版本族 与同 source 策略必须一致。
- v1 语料（历史保留）：8 个固定来源版本，369917 条原始记录 / 117513562 字符；8131 条隔离，361786 条准入，合并后保留 356869 条 / 70949151 字符；pack uint16 字符词表 15914，训练 69294909 tokens。
- 命令边界：`src/corpus` CLI `--out` 为目录而非 `snapshot.json`；CPU 示例使用 `--tiny`；新增 `--checkpoint-ratio` 默认 1，允许 0..1，与配置及恢复指纹绑定，本轮 T4 已实测不同重算比例；数值和速度证据见下文。
- 门禁与质量：源码固定 `2a5d9b66def189b17970223ef8ae0517940fb307`；GitHub Actions 47614296120 三 job 成功；摄入防护版本 `ef46597` 本地回归 577 项通过、1 项 CUDA-only 跳过；Actions 47619192860 三个 job 通过。训练仍固定上述源码。四门禁 corpus_audit/cpu_resume/gpu_resume/gpu_pilot 按数据身份及收据通过；GPU 同 source tiny 无重算 FP16，2+2 vs 4 精确恢复，状态一致。pilot 300 updates/2457600 tokens，226.36 sec，验证 65536 targets NLL 9.839299→5.810269，生成仍重复/语义欠连贯，工程门禁通过不等于语言质量通过。
- 全量实验：Colab 免费 GPU 配额耗尽，最后观察到 4225/9120 步、34611099/74707867 tokens；全量未完成，未做最终完整验证集/测试集评估。第 4000 步固定 65536 目标验证 NLL 为 4.253155；4000 步检查点下载失败，可可靠恢复至第 1000 步（8192000 tokens），完整检查点和推理权重另存实验产物。

### 2026-12-11 — 0.10.5 严格确定性策略

新阶段准备入口提前启用严格 PyTorch 算法策略，并将 CUDA workspace、实际运行时标志和策略源码绑定恢复指纹；CPU 门禁绑定相关源码及测试。CPU 连续/分段全状态精确恢复及策略拒绝路径已通过，新源码真实 CUDA/Drive 门禁仍待独立回执。旧 runner、旧阶段产物与外部调度规则保留。

### 2026-12-11 — 0.10.7 显式分页感知数据身份

为未来独立语料快照增加 Kanripo paragraph 的显式 page-aware-v2 策略，保留 legacy 默认与审计重建身份；去除独立页标行造成的假空段，保留真正诗/公式/段落结构。9550新TRAIN/856候选的只读计数与64条/16作品实读已发现分页截词及跨片引文归属问题，不宣称全量语义判定或生成改善。新模式的模型效果 **NOT_RUN**；当前 source `e29dcd0b` 与 stage2 冻结数据、检查点和外部调度不变。后续须独立快照/准入/阶段和相称评估，不能改旧指纹硬恢复。详见[语料指南](docs/data/classical-corpus.md#kanripo-分页感知摄入0107)。

### 2026-12-11 — 0.10.6 检查点效率候选

新阶段完整云端恢复后复用已下载并核验 SHA 的原始字节，不再初始重复上传同一步；本地恢复与 warm start 保留保存，冲突目标拒绝覆盖。网络分块默认 64 MiB、可配置且有界，保留同步校验与严格恢复策略。本地 tiny CPU 全状态恢复和官方 SDK 本地 308/503 回归通过；实际 Drive 数值门禁与传输基准仍须下一阶段独立执行，不承诺提速，也不修改已部署 source58 或旧阶段指纹。详见[阶段指南](docs/data/classical-corpus.md#检查点恢复与网络分块0106)。

## 历史计划 — 2026-11-15

审查日期：2026-11-15。源码基线：`01a5b3b9faf04ff0a70bfdbbd2ee97f76c5a2c4f`。
定位：**Experimental — Preparing for Archive**。该节记录当时的规范与审查基线，不代表当前分支仍缺失 `MultiHeadLatentAttention` 或单进程 CPU SFT 路径。

### 状态口径

“存在”仅指源码/入口存在；“阻断”表示发现会阻止执行或破坏语义的具体问题；“未验收”表示缺少目标环境证据；“已验证”必须限定命令、环境和 commit。不得用实现比例推算交付比例。详细证据见 [审查记录](docs/archive/audits/AUDIT_2026-11-15.md)，验收定义见 [门禁](docs/development/VALIDATION.md)。

### 历史交付矩阵（2026-11-15）

| 领域 | 2026-11-15 实现事实 | 当时验收状态与边界 |
|---|---|---|
| CLI 与轻量 CI | `src.run`、quick preset、两个 CLI 测试存在 | 基线历史 CI 成功；只证明源码编译/CLI，不证明训练 |
| 数据清洗 | `processors/`、`src/data/` 存在；抽查了 `TextCleaner` | 部分实现，语料来源/授权/去重和切分未审计验收；繁转简与换行策略有缺口 |
| Tokenizer | 最大匹配原型、字符词表 builder、vocab JSON 读写 | 阻断：字符串 token 与整数 ID 契约冲突；字符词表不覆盖默认词组；`train()` no-op |
| 主预训练入口 | `src.trainer.train_model`、`LMDataset`、`SimpleTransformer` | 阻断：AMP/scaler、监控与保存路径问题；quick 未获真训练验收 |
| modern/legacy 注意力 | RoPE、SwiGLU、RMSNorm、GQA/SWA 分支存在 | 阻断：SDPA 轴、mask、cache 位置/头数；legacy 无显式因果 mask |
| MLA | 配置常量、调试脚本与测试引用存在 | 当时未交付（后续已在当前分支 `src/model.py` 补齐 CPU FP32 实现与潜空间缓存回归） |
| 新 pretrain/SFT trainer | `src/training/` 类与数据原型存在 | 当时阻断（后续已在当前分支补齐单进程 CPU 预训练/SFT 与 Accelerate 完成 epoch 回归） |
| 保存与恢复 | 两套 checkpoint helper 存在 | 当时阻断（后续已在当前分支补齐单进程 CPU 完成 epoch 指纹/清单校验恢复） |
| MoE / gradient checkpointing | 实验分支存在 | 当时存在维度/API 契约缺陷（后续已补齐 CPU FP32 数值与重计算回归，仍无 GPU 性能证明） |
| GPU / MPS / Accelerate / compile | 相关分支、示例与 benchmark 存在 | 未验收；无目标 GPU/多卡硬件、混合精度或编译加速实测证明 |
| 质量评估与权重发布 | 评估代码和历史实验文档存在 | 无独立验证的 held-out 质量结论或公开权重 URL；不发布性能提升数字 |

### R0 — 校正事实与规范（2026-11-15 文档交付）

新增项目专用 skill、状态矩阵、审查记录和验证规范；纠正 architecture、训练规范、README 与实验报告的当前承诺。通用上游 skill 和 lock 保持不变。

### R1 — 恢复可信的最小工程基线（历史批次记录）

> 当前状态注记：R1a–R1d 对应的单进程 CPU FP32 整数 Tokenizer、因果注意力/缓存、完成 epoch 恢复与双目录离线 `pytest` 门禁已在当前重构分支落地；真实语料与 GPU 环境仍独立未验收。

| 顺序 | 工作包 | 验收证据要求 |
|---|---|---|
| R1a | 统一配置来源与 tokenizer 整数 ID 接口；拒绝静默 fallback；固定小数据及 seed | G0/G1；词表/ID 范围、未知字、round-trip、错误路径、有效样本数量 |
| R1b | 修复 SDPA 轴与 mask，legacy 因果性、RoPE/cache/GQA；基础模型默认不启用未验收优化 | G2；手写参考前向/梯度对齐、过去依赖、未来不泄漏、cache 等价 |
| R1c | 修复 CPU/AMP 分支、监控、checkpoint 写入/发现/恢复与更新步计数 | G3；真实至少两次更新，保存重载，连续训练对比分段恢复 |
| R1d | CI 加入真实 CPU 模型/数据/训练回归；完整收集两个测试目录并管理硬件分类 | 明确测试清单、失败/跳过原因及日志，不用缩小收集范围伪造全绿 |

### R2 — 小型、可测量的 SFT（历史批次记录）

> 当前状态注记：单进程 CPU 原型 SFT（可变长 collator、assistant-only 掩码、单次位移、预训练 checkpoint 显式加载与重载等价性）已在 `src/training/sft_trainer.py` 与 `tests/test_sft_cpu_smoke.py` 验证；真实任务语料微调质量（G6）与多卡/GPU SFT 仍未验收。

统一主 trainer/原型 trainer 的接口，先修复构造函数和 logits 契约；补可变长 collator、assistant-only 标签、一次位移、EOS、截断与空监督处理。完成真实预训练 checkpoint 到 SFT 的加载，记录初始化来源，禁止从随机初始化运行后称为微调。

### R3 — 架构研究与规模化（条件性计划，不是承诺）

> 当前状态注记：`MultiHeadLatentAttention` 的潜空间缓存结构、CPU FP32 prefill/decode 等价性及缓存字节压缩门禁已在 `src/model.py` 与 `tests/test_mla_cpu.py` 实现，但尚未在 GPU 上通过吞吐/显存基准（G5）或真实语料质量对照（G6），不得宣称推理加速或规模化训练收益。

BPE/Unigram 使用何种后端、词表大小与 byte fallback 要通过 G1/G6 的语料覆盖和等预算对照决定，不能把最大匹配原型改名当作实现。MoE、RL、量化、compile、多卡和服务化分别设置独立门禁。从零预训练扩大规模之前，必须先冻结合法数据版本、token 预算、硬件/费用上限、停机标准与 held-out 评估。

### 归档与重启决策

归档验收要求：权重明确不可用或提供经审核的外链/哈希；smoke 必须在合规环境实测通过，失败时记录事实并保持门禁阻断；最终限制与数据责任记录完整；历史权重清理须在另行授权、备份和协调后完成，未完成时保持该条件开放。不得未经授权强推或改变仓库归档状态。

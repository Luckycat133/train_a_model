# 古文独立评测

用两项实际用途检查模型。每项保留原始输出和分项结果，复读报警只用来安排复核。评分程序不会把 `quality_passed` 设为真。

| 用途 | 输入与对照 | 结果的含义 |
| --- | --- | --- |
| 补字与异文排序 | 补字给左 32 字和右 16 字。异文给左右各 16 字，以及按 Unicode 排序的两个单字选项。两类都与冻结训练文本的相邻字查表结果对比。 | 补字报告首选、前五、候选覆盖率、平均倒数排名和作品平均首选率。异文按用字对照、需结合语境、字典或字形关联三组分别统计与指定底本的一致率。需另查不同底本、异体字和转录差错。 |
| 长段续写 | 固定 64 字开头，每题用 1733、2309 两个种子各续写最多 256 个字符。 | 检查汉字长度、无汉字、复述提示、跨种子相同、循环、句式和八字重复。人物、因果、论旨和段落收束由读者盲评。 |

## 冻结输入与答案

在任何模型预测前按作品和作者分组，独立记录作者核验、语料来源、重叠检查和摘要。程序检查作品编号互斥，无法凭编号发现笔名或同书异名。`classical-eval-input-v1` 只含题目、分组、词表与筛查摘要。每组至少包含一道补字、一道异文和一道续写。输入明确标记 `training_approved=false`，不放答案、出处位置或版本方向。

在独立环境用 [concordance.py](concordance.py) 的 `context_of`、`concordance` 和 `with_baseline` 从已核对摘要的 uint16 小端训练流计算查表结果。先看左右相同且只隔一个字的次数，再看单侧匹配次数之和、候选字频和词表编号。标点、换行和篇末符都不会被跨过。补字从全部汉字取前 32 名。异文只查两个选项。将查表顺序和私有参照保存在 `classical-eval-label-v1`，按题号绑定输入摘要。题目和答案格式示例见[合成测试](../../tests/test_classical_eval_protocol.py)。

## 在核实的免费 T4 上只读推理

推理只开放 `dev`。使用可信完整检查点，工作目录是它绑定的原始训练源码根。将本目录单独放在 `$TOOLS/scripts/classical_eval/`，工具根中不放 `src`、训练脚本或 `scripts/__init__.py`。用新进程读取冻结源码。不要用新版仓库覆盖训练环境。只传开发题目，保留独立的文件摘要记录。把输出先写到本地支持硬链接的目录，确认完整后再上传。

```sh
cd "$FROZEN_SOURCE"
PYTHONPATH="$TOOLS" python -B -m scripts.classical_eval.infer \
  --inputs "$DEV" --inputs-sha256 "$DEV_SHA" --tokenizer "$TOKENIZER" \
  --checkpoint "$POINT" --checkpoint-sha256 "$POINT_SHA" \
  --fingerprint "$FP" --updates "$STEP" --out "$OUTPUT"
```

程序检查设备、可用显存、PyTorch 和运行策略、恢复指纹、词表、源文件摘要及实际导入路径。使用 `weights_only=True`，仅把模型参数装入推理模型。没有训练、联网下载或优化器更新。在 64、128、319 字位置检查缓存与完整前缀分布，任一总变差距离超过 0.02 便中止。该阈值只筛查明显的实现偏差。输出同时记录探测差异、计时、峰值已分配显存和评测源码摘要。

补字先根据左文取 32 个汉字，同时记录未限制的首选字。再对每个候选加上右侧 16 字的条件对数概率之和，题目答案不会补进候选池。异文直接比较两个选项。长段续写采用增量 KV 缓存、温度 0.8、top-k 40、无 BOS、逐题固定随机流。屏蔽 pad、unk、bos，保留 EOS，不加重复惩罚。应保持批大小和题序一致。

独立开发集推理可选 `--verify-variant-order`，在正常推理完成后仅对异文题交换两候选的批次位置并重新调用模型。开启时输出新增 `variant_reversal`（含交换后的 `items` 与独立耗时 `seconds`），原 `eval_seconds` 仍只记录主推理耗时，原始输入保持排序且默认行为不变。

## 私下评分与复核

从独立记录取得题目、答案、预测和检查点摘要以及预期步数与指纹。不可用待验文件自己的声明替代。可在不安装模型依赖的机器上评分。

```sh
python -B -m scripts.classical_eval.protocol \
  --inputs "$DEV" --inputs-sha256 "$DEV_SHA" \
  --labels "$KEY" --labels-sha256 "$KEY_SHA" \
  --predictions "$OUTPUT" --predictions-sha256 "$OUTPUT_SHA" \
  --checkpoint-sha256 "$POINT_SHA" --fingerprint "$FP" \
  --updates "$STEP" --out "$REPORT"
```

评分拒绝缺题、候选数量或概率非法、排序矛盾和身份不匹配。落盘采用同目录临时文件、同步、独占链接，不覆盖历史结果。保留每组的题数、作品数和按作品平均的准确率，避免单一大部头决定结论。最终测试在开发与选点期间保持封存。

若预测包含 `variant_reversal`，评分额外输出 `variant_order`，按候选字对齐得分。仅用左文的 `left` 和结合右文的 `joint` 分别统计排名反转（`strict_flips`）、仅一次平局（`tie_changes`）、两次均平局（`both_tied`）和逐字得分变化（`score_changes`、`max_abs_logp_delta`）。两次都能分出高低的题数为 `strict_pairs`。一致率 `agreement_when_strict` 仅以这些题为分母，分母为零时返回 `null`。另查未限制的下一字是否改变（`raw_next_changes`）。缺少复测的旧结果不输出该字段，也不计为通过。

## 单独复核旧的五题样本

```sh
python -B -m scripts.classical_eval.panels "$ARCHIVE"/shared-*-samples-*.json \
  --fingerprint "$FP" --out "$PANEL_REPORT"
```

旧样本固定五个题头，种子取 12345 加题号，最多 120 字。题目、长度、步数、指纹和采样策略须一致。程序保留旧标记，另查短句连用、密集相似句首、连续单字和短语循环。排比与复沓可能是有意修辞，逐条回看原文再判断。五题面板与 256 字续写的采样条件不同，单独汇报。

## 消融门控桥接（`ablation_bridge.py`）

将两臂的 `classical-eval-report-v1` 与校验回执严格绑定同一检查点身份（`checkpoint_sha256`、`fingerprint`、`updates`、`complete: true`），提取 `old_ppl`、`new_ppl`、`cloze_top1`、按作品/组加权的 `variant_acc` 与续写计数后，调用 `evaluate_ablation_gate` 生成 `t4-ablation-verdict-v1`（`quality_passed` 恒为 `false`，附带 `verdict_sha256`）。提供 `compare_paired_continuations` 按 `(item_id, seed)` 统计循环、短收束、空输出与重复模式及 `by_seed` 分组；CLI 在 `--out` 已存在时拒绝覆盖，并按 `gate.promote` 返回 `0` 或 `1`。

## 跨检查点面板回归对照与趋势分析（`panel_regression.py`）

基于 `panels.diagnose()` 对单个检查点样本生成确定性 `classical-panel-snapshot-v1` 快照（`analyze_panel_snapshot`，汇总 `loop`、`short_eos`、`periodic_review`、`book_title_dense`、`alternating_template`、`refrain_repeat` 计数/比率与 `rep4` 统计，附带 `snapshot_sha256`）；支持两快照按题号配对对照（`compare_panel_snapshots` 输出 `classical-panel-comparison-v1`，统计每类线索的 `resolved`/`added`/`unchanged`、`rep4` 变化、`regressed_cues`/`improved_cues`）以及按严格递增 `updates` 串联 ≥2 个快照的跨步趋势摘要（`summarize_panel_trend` 输出 `classical-panel-trend-v1`，含 `trend_sha256` 与 `worst_regression`）。所有输出均保持 `quality_passed=false`，CLI 提供 `--compare` 与 `--trend` 并以独占写入方式保护 `--out`。

## 双域验证与面板跨里程碑轨迹对照（`stage_trajectory.py`）

纯标准库实现跨里程碑双域验证（`old`/`new` 域 NLL/PPL 与 `targets` 计数）及可选面板重复率（支持内联 `panel` 或 `classical-panel-snapshot-v1` 与真实验证回执 `receipt.{updates,run_id,sha256}` 兼容）轨迹对比（`compare_stage_trajectory`、`render_trajectory_markdown`、`verify_stage_trajectory`）：强制步数严格递增，计算逐步及首尾累计变化、最优点定位并按保守阈值发出相邻与累计回归告警（`old-ppl-regression`、`new-ppl-regression`、`rep4-regression`、`cumulative-*-regression`、`split-targets-changed`），输出带 `trajectory_sha256` 且 `quality_passed=false` 的 `classical-stage-trajectory-v1` 报告。CLI 提供 `--compare-trajectory`（原子独占 `--json-out`/`--md-out`）与 `--verify`，按清洁/告警/输入错误返回 `0`/`1`/`2`。

## 离线评测节奏规划与确定性盲评包生成器（`eval_cadence_planner.py`）

纯标准库实现独立只读评测候选检查点筛选（`select_eval_candidates`，输出 `classical-eval-cadence-v1`，强制核验 `complete=true`、64 位摘要与指纹匹配并将未完成、坏摘要、指纹不符及重步检查点隔离进 `ineligible`，按整千步距与最新完整点跳过已评测步）与配对盲评包生成（`build_blind_review_packet`、`render_blind_review_markdown`、`verify_blind_packet`）：强制 1 对 1 题号与提示一致，使用固定种子确定性将两臂续写分配至 `Candidate A`/`Candidate B` 并通过词边界标签扫描阻断臂名泄漏，分别输出零臂标识盲评包 `classical-blind-review-packet-v1`（`quality_passed=false`）、独立解盲键 `classical-blind-review-key-v1`（绑定 `packet_sha256`）与 Markdown 盲评表。CLI 提供 `select-candidates`、`build-blind-packet`（多文件独占写入失败自动回滚）与 `verify-packet`。

## 跨阶段双域里程碑与父基线对照器（`milestone_comparator.py`）

纯标准库实现目标阶段双域验证轨迹与可选冻结父基线的跨阶段对照（`load_receipt`、`compare_milestones`、`render_comparison_markdown`）：自动提取 `runtime_policy`/`runtime`（兼容整型 `cudnn_version`）并在跨运行时（如 cuDNN 漂移）时显式标记 `cross_runtime_reference=true`、`runtime_differences` 与提示，绝不混淆跨运行时对照与同指纹等价；计算相对首点与父基线的双域 PPL/NLL 差值与百分比、最优点（含平局步数决胜）、总体与末段千步归一化斜率、双域背离告警（默认 `0.5%`）与分片 SHA-256 漂移告警，输出带 `comparison_sha256` 且 `quality_passed=false` 的 `classical-milestone-comparison-v1` 与 Markdown 报告。CLI 支持 `--milestones`、`--milestones-dir`、`--parent`、`--output`、`--markdown`、`--fail-on-alert`（独占写入，返回 `0`/`1`/`2`）。

## 零外部依赖交互式 HTML5 看板与统一 CLI（`dashboard.py` & `scripts/classical_ops.py`）

- [dashboard.py](dashboard.py)（`classical-dashboard-v1`）：纯标准库将 `milestone_comparator` 报告及可选配额汇总/消融摘要渲染为单个零 CDN、零外链的 HTML5 页面，内置深浅双色 `color-scheme`、纯 SVG 双域 PPL 折线图（含防重叠刻度与父基线参考徽章）、轻量级悬浮提示、无障碍响应式表格与严格 HTML 转义（恒保 `quality_passed=false`）。
- [../classical_ops.py](../classical_ops.py)（`lingmao` CLI）：通过 `pyproject.toml` 注册为 `lingmao`，提供 `doctor`、`list`、`demo`（~5 ms 跑通 6 阶段合成演练并生成 `dashboard.html` 与 `sample_report.html`）以及全部 21 个纯标准库子命令透传。

## 古文样本复读高亮检视与双臂对照器（`sample_inspector.py`）

- [sample_inspector.py](sample_inspector.py)（`classical-sample-inspection-v1` / `classical-sample-comparison-v1`，亦可通过 `lingmao samples` 调用）：纯标准库解析 Stage R5 `stats.rows` 与历史 `samples`/`items` 续写样本，精确标出重复 4-gram/8-gram 区间并输出 `distinct_2`/`distinct_4`、繁简字形剖面（`script_profile`：70 组互斥特征字对统计与 `han_ratio`）、严格布尔分母自然停顿率（`eos_rate`）与短收束统计；支持终端高亮与零 CDN 深浅双色 HTML5 单页检视或双臂并排对照报告（严格防 XSS、basename 路径脱敏、恒保 `quality_passed=false`）。

## 原子化阶段/轮次收尾打包与防篡改校验器（`epoch_closeout.py`）

- [epoch_closeout.py](epoch_closeout.py)（`classical-epoch-closeout-v1` / `classical-epoch-closeout-verify-v1`，亦可通过 `lingmao closeout` 调用）：单命令串联 `stage_trajectory`、`milestone_comparator`、`dashboard`、`quota_ledger`、`checkpoint_inventory` 与可选 `sample_inspector`（`--samples`/`--baseline-samples`），在目标目录原子落盘 `closeout-report.json`（含 epoch 进度与剩步计算、basename 路径脱敏、恒保 `quality_passed=false`）、`closeout-summary.md`、`dashboard.html`、`sample-report.html` 及 `SHA256SUMS`；`verify` 子命令核验必需产物摘要、阻断路径穿越/符号链接/未追踪文件及 `NaN`/`Infinity` 注入。

## Stage R6 纯古文文学语料筛选与 SFT 种子构造器（`literary_corpus_curator.py`）

- [literary_corpus_curator.py](literary_corpus_curator.py)（`classical-literary-curation-v1` / `classical-sft-seed-v1`，亦可通过 `lingmao curate` 调用）：纯标准库实现 `classify`、`curate` 与 `build-sft` 子命令；整块剔除史藏/史志/方志/医藏与 `redirect_to` 空重定向桩，按细分文学白名单（`ci_qu`/`poetics_criticism`/`literary_anthology`/`arts_aesthetics`/`classical_notes`/`poetry`）原样保留古文字形（`orthography_preserved=true`），按固定词表校验字符 OOV 率并拒绝符号链接与非有限 JSON；`build-sft` 确定性构造聊天（`chat`）、写诗（`compose_poem`）、改诗（`revise_poem`，以真诗作目标并标记 `synthetic_draft=true`）与文言写作（`classical_writing`）四类样本（恒保 `quality_passed=false`）。

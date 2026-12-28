# 更新日志

本项目遵循[语义化版本](https://semver.org/lang/zh-CN/)规范。

## Unreleased

- Audit sync for squash-merged PR #23 (`725f6c7` on `main`, 2026-12-26): unified MLA config validation (`src/config/validator.py`, `src/model_config.py`), hardened `api/server.py` and `scripts/download_data.py`, moved root scripts into `scripts/` (with root `tokenizer.py` compatibility shim), and consolidated `test/` into `tests/` (superseding the earlier `refactor/audit-20261220` / `f4d2be9` snapshot note).
- Documented contract boundaries for `src/training/sft_trainer.py:175` (`SFTTrainer.__init__` single-process CPU guard), `src/evaluation/base_evaluator.py:286` (`BaseEvaluator._evaluate` abstract hook), and `src/data/base_dataset.py:123` (`BaseDataset._process_single_item` abstract hook).
- Harden `CheckpointManager.restore_training_state` to raise `RuntimeError` on optimizer/scheduler state restoration failure, ignore transient dotfiles and `*.tmp` artifacts during manifest validation, and sample head/tail/strided indices in `compute_resume_fingerprint`.
- Harden `api/server.py` to reject booleans in `validate_generation_params`, deduplicate terminal SSE `done` frames in `generate_stream_endpoint`, and wrap streaming inference in `iter_sse_events` with sanitized SSE error frames.
- Remove import-time `download.log` file handler in `scripts/download_data.py`, harden `_resolve_output_path` and atomic temp-file writes, return a boolean status from `_save_checkpoint`, and reject trailing-slash URLs in `download_multiple`.
- Sort discovered `**/*.jsonl` directory inputs in `src/dataset.py` for deterministic ordering, harden `compute_resume_fingerprint` in `src/training/runtime.py` with `blake2b` sample hashing and non-list/mapping dataset fallbacks, and verify `--model_save_dir` output directory creation in `.github/workflows/ci.yml`.
- Harden `src/trainer.py` `evaluate_model` batch accounting (track `evaluated_batches` and `skipped_batches`, return `inf` when all batches are skipped), add `expected_fingerprint` and `restore_rng` guards to `CheckpointManager.load` in `src/training/checkpoint_manager.py`, and read `model_config` architecture metadata when loading checkpoints in `scripts/quantize_model.py`.
- Convert `scripts/prepare_data.py` Unicode regex to a raw string literal, update `tokenizer.py` archive-status docstring, add `__all__` in `processor.py`, and clear Ruff lint checks across owned scripts/tests.
- Add `ruff.toml` (`ruff==0.9.10` in CI baseline) with `refactor/*` push trigger and concurrency cancellation; fix `tests/tokenizer.py` undefined/shadowed names, remove unused variables across legacy test scripts, and sync relative documentation links.

## [0.10.38] - 2026-12-28

- 新增纯标准库 Stage R6 纯古文诗意语料筛选与 SFT 种子构造器 `scripts/classical_eval/literary_corpus_curator.py`（`lingmao curate`，支持 `classify`、`curate` 与 `build-sft` 子命令；27 项离线测试全绿）：整块剔除史藏/史志/方志/医藏等非文学语料，按细分文学白名单（`ci_qu`/`poetics_criticism`/`literary_anthology`/`arts_aesthetics`/`classical_notes`/`poetry`）分类并显式隔离 `redirect_to` 空重定向桩文件，原样保留古文字形（`orthography_preserved=true`），按固定词表校验字符 OOV 率与非有限数/符号链接安全门禁（`classical-literary-curation-v1` / `classical-sft-seed-v1`，恒保 `quality_passed=false`）；`build-sft` 支持诗词与古今对照输入确定性生成聊天（`chat`）、写诗（`compose_poem`）、改诗（`revise_poem`，以真诗作目标并标记 `synthetic_draft=true`）与文言写作（`classical_writing`）四类样本，且接入 `.github/workflows/ci.yml` 的 `baseline` 与 `stdlib-py39`（30 套纯标准库测试）。
- 升级实验性 `src/training/sft_trainer.py` 以面向免费单卡 T4 与纯古文 SFT：解除 CPU-only 限制，新增 CUDA AMP（`float16`/`bfloat16` + `GradScaler`，CPU 路径使用 `nullcontext()`）、真实梯度累积（严格正整数校验）、梯度检查点与原子检查点读写（`save_sft_checkpoint` / `load_sft_checkpoint` 强制 `weights_only=True`），并新增零依赖四类纯古文 SFT 提示模板（`CLASSICAL_SFT_TASKS` 与 `format_classical_sft_prompt` 硬上限截断；见 `tests/test_sft_trainer_classical.py`）。
- 扩展统一 `lingmao` CLI（`scripts/classical_ops.py`，48 项离线测试全绿）至 24 项命令（含 21 个纯标准库评测与运维工具，新增 `lingmao curate`）；同步 Stage R5 第二遍完整收官实绩（`18,312 / 18,312` 步完结，里程碑 `step 18,056` 旧域 PPL 再创全历史新低 **`45.8249`**、较冻结 R4d 父点 `-1.0701`，新域 `250.5355`、`step 17,056` 为 `249.8719`，`18,312` 步五题样本 `rep8=0.0000`、`rep4≈1.20%`）。冻结活跃 R4d 与已完结 Stage R5 训练源码、数据与检查点均保持不变；离线筛选、单元测试与单点 PPL 不替代真实 T4 运行或人工文学质量验收。

## [0.10.37] - 2026-12-28

- 增强纯标准库古文样本质量检视器 `scripts/classical_eval/sample_inspector.py`（33 项离线测试全绿）：内置 70 组严格互斥的高频繁简特征字对（`TRAD_SIMP_PAIRS`）与 `analyze_script_profile()`，在单份检视（`inspect`）与双臂对照（`compare`）的 JSON、终端摘要及零 CDN HTML5 报告中补充 `script_profile`（`trad_hits`/`simp_hits`/`trad_ratio`/`script_label`/`han_ratio`）与基于显式布尔分母的 `eos_rate`（拒绝将非布尔字符串/整型强转为 `ended_eos`，恒保 `quality_passed=false`）。
- 清理 `scripts/classical_eval/epoch_closeout_helpers.py` 中 8 处重构遗留重复顶层定义并修正模块文档字符串位置；在 `scripts/classical_eval/epoch_closeout.py` 的 `closeout-summary.md` 中新增安全转义的繁简字形/EOS 摘要（兼容 `inspect` 与 `compare` 双模式，无裸字典或反引号注入）。
- 在 `tests/test_extracted_submodules.py` 新增纯标准库 AST 门禁（`test_extracted_modules_have_no_duplicate_top_level_definitions`）守卫已拆分辅助模块零重复顶层定义，并将该套件接入 `.github/workflows/ci.yml` 的 `baseline` 与 `stdlib-py39`（29 套纯标准库测试）；冻结活跃 R4d 训练源码、数据与检查点均保持不变。

## [0.10.36] - 2026-12-27

- 将古文样本质量检视器 `sample_inspector.py` 集成入原子化阶段收尾打包器 `scripts/classical_eval/epoch_closeout.py`（38 项离线测试全绿）：`build` 子命令新增 `--samples`、`--baseline-samples` 与 `--no-sample-html`，支持单份检视与双臂并排对照，自动在 `closeout-report.json` 与 `closeout-summary.md` 写入 `sample_summary`（妥善处理基线 `rep4==0` 的 `None`/`N/A` 相对变化率）、原子写出零 CDN `sample-report.html` 并纳入 `SHA256SUMS` 防篡改校验，同时补全 `parent`/`checkpoint_inventory`/`quota_ledger`/`ablation` 等辅助输入路径的符号链接拒绝保护（恒保 `quality_passed=false`）。
- 升级统一命令 `lingmao demo`（`scripts/classical_ops.py`；47 项离线测试全绿）为 6 阶段端到端合成演练：新增 Stage 6 `sample_inspector` 古文复读对比并同步输出 `sample_comparison.json` 与 `sample_report.html`；`.github/workflows/ci.yml` `baseline` 与 `stdlib-py39` 双作业同步校验 `sample_report.html` 非空生成。
- 同步最新 Stage R5 真实双域验证里程碑 `step 16,056`（旧域 `45.8425` / 新域 `250.2934`，同步数较冻结 R4d 父点 `-1.0525 / -0.5617`）；冻结活跃 R4d 训练源码、数据与检查点均保持不变，离线演示与单元测试不替代真实 T4 运行或人工文学质量验收。

## [0.10.35] - 2026-12-26

- 新增纯标准库古文样本质量与复读高亮检视器 `scripts/classical_eval/sample_inspector.py`（`lingmao samples`，`inspect` / `compare` 子命令；25 项离线测试通过）：兼容 Stage R5 `stats.rows` 与历史 `samples`/`items` 格式，精确计算 `rep4`/`rep8`、`distinct_2`/`distinct_4`、汉字占比、短收束与合并重复区间，支持终端 ANSI/无色高亮与零 CDN 深浅双色 HTML5 单页/双臂并排对照报告（严格防 XSS、basename 隐私脱敏、拒绝符号链接与 `NaN`/`Infinity`、恒保 `quality_passed=false`）。
- 彻底补齐全部 28 套纯标准库评测/运维测试的 Python 3.9 兼容性（替换 `protocol.py` 中 Python 3.11 专用 `hashlib.file_digest` 及 `test_classical_reuse.py`/`test_classical_eval_concordance.py` 中 3.10+ 语法），并在 `.github/workflows/ci.yml` 新增独立 `stdlib-py39` 作业永久守卫 Python 3.9+ 零依赖安装、28 套纯标准库测试与全量 `lingmao` CLI（20/20 工具）冒烟。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线样本检视与单元测试不替代真实 T4 运行或人工文学质量验收。

## [0.10.34] - 2026-12-26

- 新增纯标准库原子化阶段/轮次收尾打包与防篡改校验器 `scripts/classical_eval/epoch_closeout.py`（`build_closeout_bundle`、`verify_closeout_bundle` 与 `build`/`verify` CLI；28 项离线测试通过）：单命令联动 `stage_trajectory`、`milestone_comparator`、`dashboard`、`quota_ledger` 与 `checkpoint_inventory`，输出 `closeout-report.json`（`classical-epoch-closeout-v1`、`quality_passed=false`）、`closeout-summary.md`、`dashboard.html` 与 `SHA256SUMS`；校验阶段强制核验必需产物摘要覆盖、未追踪文件、符号链接拒绝、严格防 `NaN`/`Infinity` 与 basename 路径脱敏。
- 全面补全 `lingmao` 统一纯标准库命令行 `scripts/classical_ops.py`（46 项离线测试通过）：将全仓 19 个纯标准库评测与运维工具全部纳入透传目录，新增 `lingmao list [--category] [--json]` 分类命令索引、全模块 `lingmao doctor`（19/19）与 `lingmao demo --json`（`lingmao-demo-summary-v1`），修复 `stage_trajectory.py --help` 中未转义 `%` 导致的 `argparse` 崩溃，并加固透传 `SystemExit` 退出码归一化。
- 加固 `.github/workflows/ci.yml` `baseline` 作业：在零 PyTorch/NumPy 环境下自动执行全部 23 套纯标准库运维/评测测试、验证 `pip install --no-deps -e .` 零依赖安装以及 `lingmao doctor`/`list`/`demo`/`closeout --help` 实机冒烟。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线收尾打包与单元测试不替代真实 T4 运行或语义质量验收。

## [0.10.33] - 2026-12-26

- 新增现代 PEP 621 零依赖打包配置 `pyproject.toml`（核心运维与评测零外部依赖，提供 `[train]` 与 `[dev]` 可选扩展及 `lingmao` 命令入口）。
- 新增统一纯标准库命令行入口 `scripts/classical_ops.py`（`lingmao doctor`、`lingmao demo` ~4 ms 端到端 5 阶段合成演练与交互看板生成，以及 `trajectory`/`compare`/`quota`/`inventory`/`validate`/`dashboard` 子命令透传；19 项离线测试通过）。
- 新增零外部 CDN 交互式 HTML5 训练与评测看板生成器 `scripts/classical_eval/dashboard.py`（`classical-dashboard-v1`，纯 SVG 双域折线图含防重叠横轴刻度与父基线徽章、受控消融与配额卡片、严格 HTML 转义、深浅双色 `color-scheme` 与无障碍响应式表格，保持 `quality_passed=false`；20 项离线测试通过）。
- 升级中英文首页文档（`README.md`、`README_en.md`），并新增 1080p 演示视频 `docs/assets/demo_showcase.mp4`、GitHub 动图 `docs/assets/demo_showcase.gif` 与零依赖离线交互样本 `docs/assets/sample_dashboard.html`。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线演练与单元测试不替代真实 T4 运行或语义质量验收。

## [0.10.32] - 2026-12-25

- 新增纯标准库 Colab GPU 配额与断连事件账本校验汇总器 `scripts/colab_r4/quota_ledger.py`（`validate_event`、`load_ledger`、`summarize_ledger`、`append_event` 与 `validate`/`summarize`/`append` CLI）：严格区分非限额断连与明确额度拒绝（兼容历史省略 `explicit_limit` 的 JSONL 记录并拒绝矛盾布尔值）、校验真实 T4 设备证据、核查时间戳单调与重入、统计闭合受限观测间隔、未闭合受限时间戳与连续非限额断连计数，始终保持 `fixed_reset_time_known=false` 并支持同目录临时文件原子写入（21 项离线测试通过）。
- 新增纯标准库跨阶段双域里程碑与父基线对照器 `scripts/classical_eval/milestone_comparator.py`（`load_receipt`、`compare_milestones`、`render_comparison_markdown` 与 CLI）：支持 `runtime_policy`（含整型 `cudnn_version`）溯源比对并在跨运行时（如 cuDNN 漂移）时显式标记 `cross_runtime_reference=true` 与 `runtime_differences`；计算相对首点与父基线的双域 PPL/NLL 变化、最优点定位、千步归一化斜率、双域背离告警与分片 SHA-256 漂移告警，保持 `quality_passed=false` 与确定性 `comparison_sha256`（21 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试与账本/里程碑工具不替代真实 T4 运行或语义质量验收。

## [0.10.31] - 2026-12-21

- 新增纯标准库云端检查点盘点与保守保留规划器 `scripts/colab_r4/checkpoint_inventory.py`（`audit_checkpoint_inventory`、`plan_conservative_retention`、`verify_inventory_report` 与 `audit`/`plan-retention`/`verify` CLI）：核验检查点完整性、64 位摘要、`run_id`/`fingerprint` 一致性、同摘要/冲突摘要重步、按步距缺口与有限阈值体积离群，并生成纯建议性保守保留计划（`dry_run=true`、`destructive_action_taken=false`、`quality_passed=false`，自动保护第 0 步、整千里程碑与最近 `keep_latest` 个非重复完整点，将未完成/重复/异常回执转入 `manual_review`；21 项离线测试通过）。
- 新增纯标准库离线评测节奏规划与确定性盲评包生成器 `scripts/classical_eval/eval_cadence_planner.py`（`select_eval_candidates`、`build_blind_review_packet`、`render_blind_review_markdown`、`verify_blind_packet` 与 `select-candidates`/`build-blind-packet`/`verify-packet` CLI）：按步距与完整性隔离异常/重步检查点筛选只读评测候选（`classical-eval-cadence-v1`），并以固定种子生成零臂标识泄漏的 `Candidate A/B` 盲评包（`classical-blind-review-packet-v1`、`quality_passed=false`）、绑定 `packet_sha256` 的独立解盲键（`classical-blind-review-key-v1`）及多文件写入失败自动回滚保护（21 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试与规划/盲评工具不替代真实 T4 运行或语义质量验收。

## [0.10.30] - 2026-12-20

- 新增纯标准库跨运行时权重迁移溯源校验器 `scripts/colab_r4/migration_provenance.py`（`build_migration_receipt`、`verify_migration_provenance` 与 `build-receipt`/`verify-migration` CLI）：构建并核验跨运行时（如 cuDNN/CUDA/PyTorch 漂移）仅迁移权重的 `t4-migration-receipt-v1` 与 `t4-migration-provenance-v1`（`quality_passed=false`），强制检查父检查点完整与摘要一致、`migration_mode=="weights_only"`、禁止携带优化器/调度器/数据流状态、归一化 `run_id`/`fingerprint`/`namespace` 防碰撞、运行时差异摘要及公仓泄漏扫描，支持 `--out` 独占写入（18 项离线测试通过）。
- 新增纯标准库双域验证与面板跨里程碑轨迹对照工具 `scripts/classical_eval/stage_trajectory.py`（`normalize_milestone`、`compare_stage_trajectory`、`render_trajectory_markdown`、`verify_stage_trajectory` 与 `--compare-trajectory`/`--verify` CLI）：支持直接兼容真实双域验证回执 `receipt.{updates,run_id,sha256}` 与 `classical-panel-snapshot-v1`，强制步数严格递增并检查评估目标数漂移，提供逐步与多步累计回归告警、确定性 Markdown 摘要与防篡改 `trajectory_sha256`（`quality_passed=false`；19 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试与溯源/轨迹工具不替代真实 T4 运行或语义质量验收。

## [0.10.29] - 2026-12-20

- 新增纯标准库阶段回执与配额账本 Schema 校验器 `scripts/colab_r4/receipt_validator.py`（`validate_receipt_payload`、`validate_manifest_payload`、`validate_quota_ledger_payload`、`validate_bundle_payload`、`scan_text_for_leaks` 与 `validate-receipt`/`validate-manifest`/`validate-quota-ledger`/`validate-bundle`/`leak-scan` CLI）：核验阶段/验证回执、消融清单与配额账本 JSON/JSONL 的 Schema 一致性、步数/时间戳单调性、`explicit_limit` 布尔语义与 `kind=="limit"` 匹配及公仓泄漏扫描（排除标准 32/40/64 位小写十六进制摘要误报），输出带 `report_sha256` 的 `t4-receipt-validation-v1` 报告（14 项离线测试通过）。
- 新增纯标准库离线消融产物确定性归档与防篡改校验器 `scripts/colab_r4/ablation_archive.py`（`pack_ablation_archive`、`verify_ablation_archive`、`inspect_ablation_archive` 与 `pack`/`verify`/`inspect` CLI）：将消融契约、清单、预演报告、面板趋势与审计裁决打包为目录或固定时间戳（`2020-01-01 00:00:00`）的字节级可复现 `.zip` 归档，生成 `archive-index.json`（`t4-ablation-archive-index-v1`）与 `SHA256SUMS`，并在校验时拒绝 zip 路径穿越、重复条目与目录符号链接，核验摘要/大小/Schema 与按角色对齐的跨产物身份一致性（`t4-ablation-archive-verify-v1`，`quality_passed=false`；12 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试与归档校验不替代真实 T4 消融运行或语义质量验收。

## [0.10.28] - 2026-12-20

- 新增纯标准库受控 T4 消融离线预演报告生成器 `scripts/colab_r4/ablation_dry_run_report.py`（`build_ablation_dry_run_report`、`render_dry_run_markdown`、`verify_dry_run_report` 与 `--generate`/`--verify-report` CLI）：联合 `readiness_check.py`、`ablation_orchestrator.py` 与 `ablation_runner.py` 校验遍末边界就绪、消融工作区启动前检查与可选 `t4-ablation-bundle-v1` 回执，提取 `control`/`treatment` 阶段计划差异（含非预期分歧告警）与双臂命令，输出防篡改 `t4-ablation-dry-run-report-v1` JSON（`quality_passed` 恒为 `false`、`offline_dry_run=true`、`report_sha256`）及确定性 Markdown 启动清单，支持原子独占 `--json-out`/`--md-out`（9 项离线测试通过）。
- 新增纯标准库跨检查点面板回归对照与趋势分析模块 `scripts/classical_eval/panel_regression.py`（`analyze_panel_snapshot`、`compare_panel_snapshots`、`summarize_panel_trend` 与 `--compare`/`--trend` CLI）：基于 `panels.diagnose()` 生成 `classical-panel-snapshot-v1`（统计 6 类重复/复沓线索比率及 `rep4` 汇总）、按题号配对对照 `classical-panel-comparison-v1`（`resolved`/`added`/`unchanged`、`regressed_cues`/`improved_cues`）及严格递增步数的跨步趋势 `classical-panel-trend-v1`（含 `worst_regression` 与 `trend_sha256`），全部产物保持 `quality_passed` 恒为 `false` 并支持原子独占 `--out`（10 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试与预演报告不替代真实 T4 消融运行或语义质量验收。

## [0.10.27] - 2026-12-19

- 新增纯标准库端到端离线消融编排与结果审计模块 `scripts/colab_r4/ablation_orchestrator.py`（`plan_and_prepare_ablation`、`audit_ablation_outcome` 与 `--prepare-bundle`/`--audit-outcome` CLI）：串联 `ablation_plan.py`、`ablation_runner.py` 与 `scripts/classical_eval/ablation_bridge.py`，输出防覆盖 `t4-ablation-bundle-v1` 回执（含 `spec_sha256`/`manifest_sha256`/`bundle_sha256`）并在结果审计前强制校验工作区完整性、双臂检查点防碰撞及数据身份一致，产出 `quality_passed` 恒为 `false` 的 `t4-ablation-audit-v1` 确定性裁决（13 项离线测试通过）。
- 新增纯标准库遍末边界与消融启动前就绪检查模块 `scripts/colab_r4/readiness_check.py`（`check_epoch_boundary_readiness`、`check_ablation_preflight` 与 `--check-epoch`/`--check-ablation-preflight` CLI）：以参数化目标更新步数核验完整检查点摘要/计数、进度余量及活跃/陈旧运行冲突，并联合 `verify_ablation_workspace` 核对父检查点一致与双臂目录/运行 ID 隔离，输出规范 `t4-readiness-report-v1` JSON（就绪返回退出码 `0`，未就绪返回 `2`；42 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试不替代真实 T4 消融运行或语义质量验收。

## [0.10.26] - 2026-12-19

- 新增纯标准库受控 T4 消融工作区执行器 `scripts/colab_r4/ablation_runner.py`（`materialize_arm_stage_plan`、`build_arm_command`、`prepare_ablation_workspace`、`verify_ablation_workspace` 与 `--prepare`/`--verify-workspace` CLI）：基于 `ablation_plan.py` 合同物化对齐 `scripts/continue_classical.py` 字段的隔离 `control`/`treatment` 阶段计划（保留 `parent.model`/`parent.tokenizer_sha256`，映射 `repetition_weight`/`repetition_scope`/`epoch_window_shifts`/`allow_extra_window` 且严禁对照组继承处理组参数）、生成经 `continue_classical.py` 参数解析核验的独立命令（`--pilot-updates` 与 `--full-stage` 显式边界、`--folder-id` 绑定）并输出防覆盖 SHA-256 清单与防篡改校验（13 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试不替代真实 T4 消融运行或语义质量验收。

## [0.10.25] - 2026-12-18

- 新增纯标准库消融评测门控桥接模块 `scripts/classical_eval/ablation_bridge.py`（`extract_arm_metrics`、`compare_paired_continuations`、`build_ablation_verdict` 与 CLI），将 `classical-eval-report-v1` 与双域验证回执按同一检查点身份（`sha256`/`fingerprint`/`updates`/`complete=true`）严格绑定后接入 `evaluate_ablation_gate`，输出不可覆盖的规范裁决 `t4-ablation-verdict-v1`（`quality_passed` 恒为 `false`，含 `verdict_sha256`）以及按 `(item_id, seed)` 拆解的 7 类续写故障配对变化与 `by_seed` 分布（11 项离线测试通过）。
- 冻结活跃 R4d 训练源码、数据与检查点均保持不变；离线单元测试不替代真实 T4 消融运行或语义质量验收。

## [0.10.24] - 2026-12-17

- 升级 `scripts/classical_eval/panels.py`：新增 `find_refrain_repeats` 探测非相邻句尾复沓（`clause_refrain`，去除句末语气词后跨 ≥4 句重复的 3–6 字实词尾串）与跨句短主语框架（`subject_frame`，含可选句首虚词且排除 `曰`/`云` 对话标记），以增量复核标记 `refrain_repeat` 集成进 `diagnose()`（32 项测试通过）。
- 新增纯标准库受控 T4 消融计划与晋级门禁校验模块 `scripts/colab_r4/ablation_plan.py`（`build_ablation_spec`、`verify_ablation_spec`、`evaluate_ablation_gate` 与 `--build`/`--verify`/`--gate` CLI），强制隔离对照组/实验组与冻结活跃训练流并校验双域 PPL、补字、异文与循环/早停门禁（52 项离线测试通过）。
- 冻结的活跃 R4d 训练源码、数据与检查点均保持不变；离线测试不替代真实 T4 消融运行或质量验收。

## [0.10.23] - 2026-12-15

- 新增纯 Python 重复探测：`find_periodic_repeats`（偏移保留周期重复）、`find_book_title_repeats`（密集书名重复）与 `find_alternating_templates`（交错/分槽条款模板循环），以 `periodic_review`、`book_title_dense`、`alternating_template` 标记加项集成进 `diagnose()`，既有逻辑保持不变（29 个测试通过）。
- 新增纯标准库的隔离检查点复制与已退役云检查点获取帮助函数（`StreamSchedule`、`EvalCopyPolicy`、`compute_target_count`、`verify_cloud_point_identity`、`copy_for_inference`、`fetch_retired_checkpoint`、`check_quiet_window`、`select_checkpoint_source`、`wait_for_save_window`），不硬编码步骤或云盘 ID（72 个离线测试通过）。
- 冻结的活跃 R4d 训练源、快照与训练流保持不变；离线测试不替代真实 GPU 恢复或质量验收。

## [0.10.22] - 2026-12-13

- 新增独立可选的跨记录局部查重模块 `src/corpus/local_matches.py`，支持在单条记录内匹配连续 12 个码点完全一致，或最长侧至少 24 且编辑比例至多 20%、或至少 32 且至多 25%（最多 8 次编辑）的局部片段并返回复核证据。既有冻结快照、数据、训练器与分词器均保持不变。

## [0.10.21] - 2026-12-13

- 续训计划新增可选的 `allow_extra_window`，配合 `epoch_window_shifts` 使用。原本有多窗且末批未满时，切口移动多出的一行会纳入现有批次容量，每遍有效目标、批次数与更新步数维持不变。默认行为不变，开启后需使用独立训练指纹并重新核验恢复，训练效果待验证。

- 离线覆盖核查可输出每遍的窗口数与微批数。`cpu_resume` 回执新增采样器和两份分窗测试的摘要校验。

## [0.10.20] - 2026-12-13

- 新增只读工具 `audit_sections`，按原文行首的 `◎` 分篇。它核对来源摘要，列出每篇标题、正文的码点位置和篇章摘要，单独标记缺字及残篇疑点。保留原文，供逐篇核对。既有清洗、训练和恢复路径保持不变。

## [0.10.19] - 2026-12-13

- 续训计划新增可选的 `repetition_scope=han_local`。匹配时可以跳过指定句读和空白，候选字离当前位置越远，所需的相同前文越长。窗口仍按原始词元计数。只在正确目标是汉字时计算，排除正确字。默认权重为零，已有阶段继续使用原源码和指纹。训练效果待验证。

## [0.10.18] - 2026-12-13

- 修复 `scripts/prepare_data.py` 的无效转义警告，保持正则匹配范围不变。`prepare_data.log` 延迟到首次写入时打开。

## [0.10.17] - 2026-12-13

- 增加只读的[训练集整段复查](scripts/audit_classical_reuse.py)。可校验训练文件和单字映射表的 SHA-256，查找至少 12 字的整段包含及至少 24 字的整段单字替换，输出命中行号和归一化坐标。

## [0.10.16] - 2026-12-13

- Kanripo 段落导入新增可选参数 `--kanripo-quarantine-headings`，按原位置识别仅含独立 Org 标题的段落并隔离保存，同时保留来源记录与独立审计复核。默认开关、已发布语料及模型均保持不变。

## [0.10.15] - 2026-12-13

- 续训计划可设 `repetition_scope=han_content`，要求正权重且 `3 <= repetition_ngram <= context`。前缀至少含两个汉字才会筛选负例。程序保留原文精确匹配，仅对汉字负例取平均。默认范围仍为 `all`、默认权重仍为零。旧阶段沿用原源码和配置，生成质量待验证。

## [0.10.14] - 2026-12-12

- 独立开发评测新增可选参数 `--verify-variant-order`。在常规推理完成后交换每道异文题的两项位置，重新计算模型分数，分列严格反转、平局与逐字分数变化。默认行为不变，仍可读取旧结果。

## [0.10.13] - 2026-12-12

- 训练计划支持用 `epoch_window_shifts` 按遍移动切口，保持目标数与洗牌顺序。恢复时校验当遍切口、排列、游标与计数。默认切法和已部署训练保持不变。
- 新增[窗口覆盖核查](scripts/audit_classical_windows.py)，统计各遍看够指定长度前文的目标位置。

## [0.10.12] - 2026-12-12

- 未来训练阶段新增 Drive 恢复前绑定来源，持久化真实下载回执并核验，查找检查点时拒绝冲突与不完整分页。
- 可选重复损失在负例概率舍入到 1 时保住梯度，并分别记录交叉熵与加权损失。默认权重仍为零，已部署训练保持原指纹。

## [0.10.11] - 2026-12-12

- 新增 [古文只读评测](scripts/classical_eval/README.md)。补字与指定底本异文排序分别对照查表基线，长段续写单独检查复读和连贯性。两项用途分别验收。
- 将开发集推理、私有答案评分和旧样本复核分开。核对检查点、题目、标签、概率与排序，拒绝覆盖结果和打开封存测试集推理。短语和句式重复仅用于筛选复核样本。

## [0.10.10] - 2026-12-12

- 整合分页清洗（Kanripo page-aware）与 R4 训练策略（文档级因果掩码与重复控制），并同步版本常量至 `0.10.10`。
- 新增独立的 `experiments/classical_mlx` 从零训练/恢复与汉字诊断代码（MLX 默认不启动训练），以及 `scripts/colab_r4` 的 CUDA 控制脚本。
- 通过 129 项离线测试，覆盖分片恢复、收据、分页摄入、CLI、数据合并和检查点接口。此次交付未部署到 Colab，未在本机训练。历史试训的汉字预测和生成质量未通过。

## [0.10.9] - 2026-12-12

- `src/corpus/repetition.py` 优化 `repetition_loss` 的候选归一：按包含候选的唯一位置聚合 logit 行，同一位置的多个候选尾共享该位置词表行的 log-sum-exp 分母，负似然项（`-log1p(-p)`，FP32）仅在有候选位置上计算；`weight=0` 时训练数值与原交叉熵完全一致。
- `scripts/continue_classical.py` 新增文档级因果隔离：`plan` 可选字段 `isolate_documents`（必须为布尔值；开启时要求父模型 `mode=modern`，否则拒绝），开启后按 EOS（token 3）将输入切为文档片段，训练与验证 logits 经 `stage_logits` 叠加同片段掩码，并把 `attention_policy=causal-eos-start-v1` 写入 stage config；EOS 仅作为下一文档首个输入，不作为上一文档的预测目标，LF 与未知 token 仍留在上下文；生成记录新增 `generated_tokens` 与 `ended_eos`。非零 `repetition_weight` 仍绑定 `repetition_ngram`/`repetition_window` 并改变 stage 指纹。
- 工程边界：本条目仅记录上述代码改动，未进行 GPU 训练，GPU 数值与模型质量均未验证，不作为训练结果或质量门禁通过的证据。

## [0.10.8] - 2026-12-12

- 重复 n-gram 辅助 unlikelihood 已实现（`src/corpus/repetition.py` + `tests/test_classical_repetition.py`）：默认 `repetition_weight=0.0` 关闭，开启时 `repetition_ngram`/`repetition_window` 与 weight 一并写入 stage config 并绑定到指纹（即新 stage 身份）。规则：位置 t 时 x[t] 已可见、y[t] 为下一 token；N-gram 用当前最后 N-1 个输入 token 去匹配历史已完成的 N-gram 前缀，其历史尾 token（j<=t）作负样本；ID 0..3 的特殊 token 重置候选历史；真实 target 被排除，不惩罚古文合法复现的金标；候经过去重；ignored target（-100）不加 loss；aux 返回各位置 mean negative loss 的总和（`-log1p(-p)`，FP32 数值稳定），与 SUM CE 及 optimizer 有效 token 归约一致，weight=0 时训练数值与原交叉熵完全一致。这是本地教师强制候选启发式，不是语义判断，也不是序列级采样 unlikelihood。
- `scripts/continue_classical.py` plan 可选字段 `repetition_weight`/`repetition_ngram`/`repetition_window` 已绑定：weight=0 时 config 不携带 repetition 字段，两次 prepare 指纹相同且可精确恢复；非零设置写入 config 后指纹改变（新 stage），非法非零设置（如负 weight）被拒绝。`plan` 保留必填 `format=classical-continuation-plan-v1`、`run_id`、`parent`（`sha256`/`fingerprint`/`model`/`tokenizer_sha256`）、`data_identity`、`admission_report_sha256`、`diagnosis`、`epochs`、`context`、`batch`、`accumulation`、`seed`、`learning_rate`、`warmup_updates`、`checkpoint_ratio`，可选 `max_validation_nll_increase`（默认 0.35）。warm start 仅迁移父模型权重，优化器/调度器/scaler/数据游标/RNG 重新初始化；同阶段中断后恢复完整状态，旧 v2 指纹和历史检查点不改写；`--resume` 与 Drive 自动发现互斥，`--revision` 可额外锁定源码 commit。`source_revision` 与 `source_hashes` 绑定到 config，新源码 revision 会改变，不能声称新源码对旧 checkpoint 指纹不变。
- 工程边界（2026-12-12，仅记录计划与边界，不记录训练结果）：2026-12-12 Colab 明确 usage limit，GPU 尚未启动、模型质量未验；拟在 cleaned v2（316 已处置 / 50+26 重复处理后）数据上从第 7004 步权重建立新 stage，**不得**以旧 exact-resume 标识换数据——数据身份变更须绑定新 stage 指纹与新准入。context 512 / batch 8 / accum 2 / lr 1e-5 是待 T4 实测计划，非已测显存，不得作为门禁证据。分页 EOS→LF 对照只限有原 pb 证据且连续、同 parent/source/work/split，保留行内 LF 与终 EOS，不跨排除 gap。主代理正运行重复/恢复/runtime 测试及 cleaned-v2 真实子样本 tiny CPU 训练（不是 126M GPU 成果），不编造训练结果或 pytest 通过数。

## [0.10.7] - 2026-12-11

- 新增显式 `--kanripo-page-aware`，仅允许 Kanripo 与 `--paragraphs` 同用；分页新增处理仅移除独立 `pb` 标记行及其自身换行，保留正文单 LF、真实空段、诗、公式和缺字标记，保留 parent 原文与 prepared 偏移。新 pipeline 为 `classical-clean-v2+kanripo-paragraph-page-aware-v2`；legacy 默认、旧 metadata 与 v1 prepared/hash 不变。
- 按完整存储 pipeline/metadata 重建数据库与快照审计，未知前缀或冲突版本失败退出；派生记录缺父指针仍强制验父链，offset 拒绝 bool、负数和越界；新模式仅供未来独立数据/阶段，不重写当前 source `e29dcd0b`、stage2 冻结输入或旧恢复指纹，不自动批准或启动训练。
- 只读诊断覆盖新 TRAIN 9550 与候选856，核477个 parent、实际阅读64条/16作品：印刷分页与部分切词/数值截断已有证据；5个固定真实生成的重复变化仅作信号，未证明分页是唯一原因。新模式的模型质量或生成改善 **NOT_RUN**。新增分页/审计回归最终72例；最终整仓离线门禁 **805 passed / 1既有CUDA-only skipped**，61.14秒、退出0。版本契约定向另1 passed、退出0；这些不是模型/GPU验收。

## [0.10.6] - 2026-12-11

- 新阶段云端恢复仅在完整下载 SHA-256 已核验、服务端完成收据与状态/路径/大小一致时复用原检查点字节，原子硬链接为本地规范文件并写入 `latest.json`，避免重新上传同一步。本地恢复、新 warm start 和仅元数据收据仍保守保存；冲突文件拒绝覆盖。信号停止仍保留有效检查点与收据，新更新仍按最多 250 步或 300 秒同步保存。
- Drive 网络分块默认 64 MiB，可配置为 256 KiB..64 MiB 的 256 KiB 倍数；阶段 CLI `--drive-chunk-mib` 接受整数 1..64。哈希读块保持 8 MiB；使用官方 SDK 公开非流式分块接口，避免 503 重试复用已耗尽流。64 MiB 为项目缓冲上限，并非 Google 限制。
- 旧实现的重复初始上传/信号/分块三项回归先失败；修复后定向 67 项通过，另有冲突文件/软链两项通过，覆盖真实 tiny CPU 精确恢复、故障协议替身与官方 SDK 本地 HTTP 308/503。新源码须新阶段/新指纹和新门禁收据；未以本地结果宣称真实 GPU/Drive 验收或传输提速，已部署旧阶段不改写。
- 最终整仓离线门禁退出 0：733 passed / 1 CUDA-only skipped，80.65 秒；两条已有 `prepare_data.py` SyntaxWarning 未改动。

## [0.10.5] - 2026-12-11

- 新阶段 `continue_classical.py` 在 `prepare()` 即启用严格确定性策略：`torch.use_deterministic_algorithms(True, warn_only=False)`，固定 cuDNN deterministic/benchmark，并在 CUDA 初始化前设置唯一的 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；冲突值、过晚首次设置或配置后运行时标志漂移均报错。CPU 不更改或要求 CUDA 环境配置。
- 实际策略、GPU/后端/精度标志与策略模块 SHA 纳入阶段配置和恢复指纹。CPU 恢复门禁还绑定策略版本、策略源码及两条相关测试源码 SHA；旧阶段检查点及旧门禁不能冒充新策略精确恢复。冻结 v2 runner 与已有阶段产物不改写。
- 新策略控制流程、真实 CPU 连续/分段恢复及版本契约回归 40 项通过（22.26 秒）。这些控制流程替身与 CPU 结果不等于新源码 CUDA/Drive 数值验收；真实 GPU 全状态 `torch.equal` 门禁仍需独立回执，不放宽误差容限。

## [0.10.4] - 2026-12-09

- 新增独立的 `scripts/continue_classical.py` 阶段续训入口：固定计划记录父检查点 SHA/指纹、兼容模型与词表、准入报告、数据身份及新训练计划；仅迁移父模型权重，明确重置优化器、调度器、scaler、数据游标及 RNG。旧 `pretrain_classical.py` 单遍历史不改写，新阶段不冒充同指纹精确恢复。
- 同阶段支持完整状态恢复及多 epoch 覆盖；最多每 250 步或 300 秒在更新边界同步上传，复用 0.10.3 官方 Drive 传输，服务端大小/MD5/完成标记通过后才继续。保存、数值或兼容性失败停止当前训练；可处理信号尽力保存，后端强杀不承诺事后补存。
- 阶段门禁要求已审语料报告及可核验文件 SHA；有界 pilot 与正式阶段共用计划身份，正式执行另需 CPU 恢复、GPU 恢复和 GPU pilot 收据。固定验证与生成用于诊断，验证明显退化时停止当前阶段；阶段完成不等于语言质量验收。
- 同步当前外部调度约定：每天北京时间 15:00 一次，跟进原作业；有意义的阶段衔接持续至 Colab 资源限制，复盘后次日续训。原 v2 单遍完成不再是删除或停用任务的条件，定时任务仅由用户明确决定停止。新增阶段 GPU 与语言质量证据仍须分别取得，不继承历史 v2 结论。

## [0.10.3] - 2026-12-07

- 2026-12-08 实测收尾：冻结 v2 从最新 8750 步真实 GPU 恢复至 9120 updates / 74707867 targets，remaining 0、`pass_complete=true`、退出 0；9000/9120 完整状态自动 Drive 保存成功。完整 held-out validation/test NLL 为 3.931152/4.028126、PPL 为 50.9656/56.1556；推理严格加载与有限 CUDA logits 通过，实际生成仍重复且语义/事实不可靠，不能称为语言质量或指令能力通过。
- 本次仅续训最后 370 步 / 3027968 tokens，约 381.816 秒包含保存/小评估/生成，非整轮从零耗时；冻结身份未变，未纳入 v3 review 新增语料。最终完整检查点与结果已 Drive 保存并独立核对元数据，新 Store 在 Colab / Torch 2.14.1+cu130 完整重新下载最终检查点，SHA、weights-only 完整状态解码与 sampler 严格恢复通过（cursor 291828、remaining 0），未执行额外 optimizer step；Mac 本次未取回最终完整 checkpoint。667/1skip 与旧 CI 仅是先前代码门禁，本次未重跑；原中断和恢复记录保留如下。

- 修复 Drive 8 MiB 分块续传的传输配置：`build_drive_service` 使用官方 `googleapiclient.http.build_http`，避免裸 `httplib2.Http` 将上传进度 HTTP 308 当作需要 `Location` 的重定向而抛出 `RedirectMissingLocation`。续训入口复用该 helper，仅改上传适配层，不改冻结模型源码 `2a5d9b6`、数据或恢复指纹。
- 真实 T4（`torch 2.14.1+cu130`）已从第 1000 步恢复至 1250 步，累计 10240000 tokens，约 14.5k tokens/s、峰值显存 7.45 GiB。首次多分块自动上传失败时，保存屏障停止进程，保留第 1000 步云端点和第 1250 步本地完整临时文件。修正传输后，1250 步检查点 1513318411 bytes 已补传，独立 Drive 连接器核对大小和 MD5 通过，无须重跑这 250 步。
- 原 70237-byte CPU 云端验收小于一个分块，没有覆盖中间分块的 HTTP 308；真实 loopback 多分块传输四项均实际通过，使用 Google SDK 和本地 HTTP 服务，非 mock、非 skip。本轮整套 667 项通过、1 项 CUDA-only 跳过，退出 0（2 条已有 `prepare_data` SyntaxWarning）。
- 新增锁定的 `requirements-drive.txt` 供适配器与真实传输回归安装；CPU CI 安装该文件，baseline 不增加此依赖。0.10.3 修复 bundle 已上传并核验 MD5。
- 真实 GPU 多分块自动保存闭环通过：新进程重新下载服务端 1250 步并校验 SHA，1500 步的 1513318411-byte 完整检查点经保存屏障自动上传，服务端 size/MD5 一致并写入 `complete=true` 后继续训练，已观察到 1625 步；独立 Drive 连接器亦核对 1500 步大小/MD5。该作业随后中断，1500 步固定 65536 目标验证 NLL 为 4.782824993，不是最终完整 held-out 评估。

- 历史中断：2026-12-07 约北京时间 17:56，Colab 以 `inactivity or maximum duration` 断开，无法进一步确定原因；未重连或重启。同一作业最后观测 8850 步 / 72499099 tokens，云端最新完整点为 8750 步 / 71679899 tokens，Drive 连接器与 rclone 元数据一致，现有 rclone 单线程重试已独立完整取回 8750 步，大小/MD5/SHA、完整状态和采样器严格加载核验通过；Mac 仅读取验证，未做优化器更新或第 8750 步 GPU 实际续训。单遍及最终完整 held-out 评估未完成；后续从同指纹最新完好点继续，不固定回退 1000。至少最后观测 100 步未保存，仍可能重跑最后 250 步间隔及在途保存覆盖的进度；冻结 v2 身份未变，未纳入 v3 语料。

## [0.10.2] - 2026-12-06

- 扩充独立古文研究库：130 个固定全文来源版本（25 个原 approved、105 个新增 review），377107 条完整源文记录 / 194965726 原始字符、403675 派生段落，共 780782 行，含 7583 条溯源父记录。新增两批 26 + 79 个版本、6413 份完整源文件 / 63771937 原始字符；目录 10148 条中已取得固定全文的 KR_ID 为 128 个，未声称收齐全部古文。
- 新增 `src.corpus merge --incoming`、`audit`、`quality`、`index`：保留来源状态和原文溯源，独立质量覆盖层隔离缺字占位、明确卷题/目录/卷尾；密集古注保留待审。全局精确索引是候选去重视图，不等于训练批准，也不证明近重复清除。
- 新增数据不进入冻结 v2 快照、词表或现有第 1000 步检查点续训身份；缺失、过期或文本哈希变化的质量覆盖层不得绕过准入。逐来源许可声明不是逐本法律审核。
- 写入数据的操作在同一事务中使派生索引/覆盖层失效；准入核验和读取使用同一 SQLite 读快照。有覆盖层时遇到缺表、陈旧、缺行或哈希不符拒绝准入，完全没有覆盖层的旧库保留原行为。搜索继续包含 review 和隔离原文，不混同训练准入。
- 软件验收：Python 3.12 / Torch 2.15，本轮最终整套 660 项通过、1 项 CUDA-only 跳过，退出 0，包含 SQLite 读快照保护。
- 实库流程完成，退出 0：全行 SHA、外键和段落父链偏移核验通过，质量规则覆盖层及精确索引已建立。精确候选归并为 671090 组，13944 条精确重复行；未执行全库近重复去重。新 105 个来源仍为 review，候选排除与旧隔离存在重叠，不把规则检查当作语言质量批准，详见[实库核验结果](docs/data/classical-corpus.md#实库工程核验结果)。
- 二批 79 个来源的 Git 树/逐文件 SHA、原文与清洗 SHA、父链偏移、SQLite 与私有备份复摄入幂等、便携备份和归档回读已核验。免费 GPU 仍提示 usage limits，未新增训练、付费算力、账号切换或后台自动化。

## [0.10.1] - 2026-12-06

- 新增独立 [Drive 检查点适配器](scripts/drive_checkpointing.py) 与[续训入口](scripts/pretrain_classical_durable.py)。每 250 步同步上传完整训练状态，Drive 服务端大小和 MD5 校验通过后才写入完成标志；保存失败抛错停止，已有检查点保留。
- 恢复时查询同一运行、同一指纹的已完成云端记录；下载后校验 SHA-256，损坏的最新点回退至更早的完好点并记录拒绝原因。突发终止仍可能重跑最后最多 250 步及在途保存覆盖的进度，不承诺零丢失。
- 适配器仅在单个训练进程内包装 `torch.save`，不改冻结训练源码 `2a5d9b66def189b17970223ef8ae0517940fb307`、模型、采样器或检查点指纹。软件版本更新不迁移现有训练身份。
- 验收：新增 16 项保存协议与冻结 runner 集成回归，覆盖上传失败停止、参数别名绕过拒绝、源码缓存混用拒绝及 HTTP 重试不改变训练随机流；本地整套 593 项通过、1 项 CUDA-only 跳过，退出 0（有 2 条已有 SyntaxWarning）。
- 真实云端：用户授权后，在 Colab `torch 2.14.1+cpu` 上完成 70237-byte tiny Transformer 完整检查点上传、服务端大小/MD5 核对、删除本地文件后由新 Store 查询/下载及 SHA-256 校验；2+2 步续训与连续 4 步的模型、优化器、调度器、scaler、采样器、RNG 和计数精确一致。真实第 1000 步检查点 1513318411 bytes 亦已用新 Store 上传，独立 Drive 连接器核对大小与 MD5 一致。
- GPU 重连仍提示 usage limits，未启动全量续训；上述 CPU 云端验收不替代 GPU 端到端验证。无后台自动化，未购买算力，未更换账号。0.10.0 的语料与训练记录保留如下。

## [0.10.0] - 2026-12-06

### v2（当前交付，置顶）
- 有界古典语料研究管线 v2（非主 CLI 替换，不提交权重和数据）：25 个固定来源版本；370694 条完整源文记录 / 131033789 原始字符，84757 派生段落；数据库共 455451 行（含 1170 条 provenance_only 父记录），准入 410403 行，quarantine 45048 行含 1170 父记录，不可等同全部是脏数据；catalogue 候选 10148 条并非全文全获取。
- v2 快照 400465 条 / 75322172 字符（train 392950 / 74314918 chars，validation 4106 / 723264，test 3409 / 283990），字符词表 16539，train 74707868 tokens；原文 + 父子段落位置溯源，Kanripo `--paragraphs` 仅隔离坏段并保持 book work_id，清洗版本族 与同 source 策略必须一致。
- 命令边界：`src/corpus` CLI `--out` 为目录而非 `snapshot.json`；CPU 示例使用 `--tiny`；新增 `--checkpoint-ratio` 默认 1，允许 0..1，与配置及恢复指纹绑定，本轮 T4 已实测不同重算比例；数值和速度证据见下文。本次 free T4 显存充足显式 `--checkpoint-ratio 0`；对比 v2 ratio 0.5 compute 12629 tokens/s，跨数据基准不宣称严格提速。
- 质量状态：源码固定 `2a5d9b66def189b17970223ef8ae0517940fb307`；GitHub Actions 47614296120 三 job 成功；摄入防护版本 `ef46597` 本地回归 577 项通过、1 项 CUDA-only 跳过；Actions 47619192860 三个 job 通过。这是独立的软件侧回归，训练仍固定上述源码。GPU 同 source tiny 无重算 FP16，2+2 vs 4 精确恢复，所有状态一致（见最终收据）。四门禁 corpus_audit/cpu_resume/gpu_resume/gpu_pilot 按数据身份 `70da51b10bfd8e69f5dce3a1c6f9af325fe87b1c074f1cd0b411ff9f9bfcbbf4` 及收据通过。v2 模型 125983899 参数，context256 batch32 accum1 checkpoint-ratio0；基准 compute14752 tokens/s，GPU peak 7.472 GiB。pilot 300 updates / 2457600 tokens，226.36 sec（含最终 save/eval/generation），验证 65536 targets NLL 9.839299 → 5.810269，生成仍重复/语义欠连贯，工程门禁通过不等于语言质量通过。
- 摄入安全：`ingest_tree` 新增上游 Git 固定树文件归属检查，未跟踪/忽略但匹配语料模式的文件不得冒用 `repo@revision` 身份；真实 fixture 回归通过（合成 Git 提交后新增未跟踪古文文件，摄入拒绝并整体回滚）。实际封存 v2 的 25 来源 24154 个不同原文件路径全部核对在其固定上游树中，无需更换数据/重启训练。本改动只加强后续摄入，不改已验收训练版本/CI 历史。
- 全量实验：Colab 免费 GPU 配额耗尽，最后观察到 4225/9120 步、34611099/74707867 tokens；全量未完成，未做最终完整验证集/测试集评估。第 4000 步固定 65536 目标验证 NLL 为 4.253155；4000 步检查点下载失败，可可靠恢复至第 1000 步（8192000 tokens），完整检查点和推理权重另存实验产物。
- GitHub Actions 47613008419 对 6eebec4 三 job 成功（历史）。语料与权重由实验产物单独保存。

### v1 历史事实（保留）
- 有界古典语料研究管线 v1：目录候选 10148 条并非全部下载；8 个固定来源版本，369917 条原始记录 / 117513562 字符；8131 条隔离（译文 / PUA / 可疑密集校注），361786 条准入，经精确 + MinHash 合并后保留 356869 条 / 70949151 字符，原文 SQLite 保留；繁简仅用于指纹，按作品 + 重复簇隔离分割，单轮无放回 tail 覆盖；pack uint16 字符词表 15914，训练 69294909 tokens；`scripts/pretrain_classical.py pack` 要求已密封的 classical-training-snapshot-v1 快照，`train` 仅支持单 epoch，source/config/data/runtime 完整检查点恢复，T4 native FP16。
- 真实 CPU 恢复 5 项测试通过；新 GPU 试训与全量训练尚未执行，corpus_audit / cpu_resume / gpu_resume / gpu_pilot 四门禁未全通过，不宣称 GPU 或语言质量通过，不把 loss 下降等同可用语言能力。
- 修正 AMP 跳步漏训窗口、事务提前提交与预算结束状态混淆；HTML 清洗 v2 增加注释隔离及变换哈希，不改写封存的 v1 数据。
- 默认配置更新为 0.10.0，修正此前 0.9.7 发布记录与默认值 0.9.6 的漂移。

## [0.9.7] - 2026-12-02

- 修复 best-fit 打包将满长度文档写入已有槽而丢失 token 的问题，统一按实际已用槽索引并只在文档间计算分隔符空间。
- 去除按文档总数预分配的空槽及重复槽记录，减少打包扫描和内存占用；用合成数据验证，未运行真实语料训练。

## [0.9.6] - 2026-11-29

- 修复数据准备脚本 URL 字符类把连字符解释为 ASCII 范围的问题，避免将 URL 后的 `^`、`<`、`>` 及其后正文一起替换；显式保留既有路径、查询、端口和 IPv6 方括号支持。
- 邮箱后缀只接受英文字母，不再将 `|` 当作后缀字母。原有占位符、替换开关、Unicode 过滤和空白处理策略不变；这两个模式仍是清洗启发式，不是完整 URL/邮箱验证器。
- 新增仅使用合成文本的清洗回归，导入脚本产生的日志隔离到测试临时目录；未执行真实训练或处理真实语料。

## [0.9.5] - 2026-11-29

- 统一格式化器的写入前同源检查，拒绝输入路径、软链和硬链接别名，防止流式转换清空原始数据；其他输出沿用原有覆盖、权限和软链跟随行为。
- 修复 JSON 对象、前导空白及使用 `.json` 后缀的 JSONL 格式识别；识别 JSONL 时无需预先加载整个语料。
- 句子格式化启用 `add_metadata` 时写出原字段、句子列表及句子数量，并按输出记录计数。
- 统一现代注意力的缓存布局、RoPE 历史偏移和 SDPA/eager mask 语义；legacy 普通与重算路径使用一致的因果 mask。
- 梯度检查点开关及比例应用到实际层；训练外与现代缓存解码绕过重算。编译回归使用 PyTorch 公开接口及 CPU eager backend。
- MoE 辅助损失按真实专家 ID 统计并按路由 token 数归一，覆盖普通与 checkpoint 重算的输出和梯度一致性。
- 修复可选 Accelerate 的真实优化器/调度器更新和显式分母累积，增加单进程 CPU 完成 epoch 恢复的归属、配置及文件校验 manifest；拒绝缺失 manifest 的旧目录，语料身份由调用方保证。
- 迁移测试中的固定工作目录与无效模拟假设，修复同名测试覆盖及返回 False 却被判通过的用例；CPU CI 执行两个测试目录，并将 pytest 测试返回值警告定向升级为失败；将旧架构审查保留为历史并更新当前工程证据，移除未经实测的性能数字。

## [0.9.4] - 2026-11-29

- 修复 Wiki 分类、随机页面与诗词下载入口漏传筛选条件和数量上限。诗词上限为零时不读取远端文件。
- 仅使用内置指标的普通多样性评估可单遍读取输入。自定义指标按原顺序使用同一个数据集，流式评估按批统计 n-gram。
- `train_usable_model.py` 训练和生成现在能读取模型默认返回的 logits 张量。CPU 单层模型用例验证训练、按轮/最佳/最终三个 checkpoint 的参数往返和单步生成，兼容带缓存的元组输出。
- 统一清洗、增强与流式多样性的初始统计。

## [0.9.3] - 2026-11-29

- 数据集合并会为缺少末尾换行的输入补充分隔符，统计实际记录数，避免两条合法 JSON 记录拼成一条无效记录。
- CPU CI 新增数据管线与单次遍历评测的回归用例。

## [0.9.2] - 2026-11-29

- 单次遍历评估数据即可计算困惑度、BPC 与准确率，支持只可消费一次的迭代器。
- 数据管道同时支持裸子命令与帮助中的双横线写法。预览在写入前返回，清洗与分词直接报告实际处理的行数，分词使用随仓词表的真实 ID。
- main 的微型基准 CI 制品名称从本次生成的指标中读取版本。v0.9.1 的发布包、复现步骤和校验记录保留原版本。

## [0.9.1] - 2026-11-27

- 新增固定合成夹具的 CPU 微型 MLA 预训、SFT 与留出评测；两次独立运行对比 checkpoint、配置、指标与 SHA-256。
- 产物含可用 `weights_only=True` 加载的推理 checkpoint，不包含训练恢复状态或生产语料；微型指标不能代表真实模型质量。

## [0.9.0] - 2026-11-27

- 可选分组 MLA：联合低秩 K/V、独立旋转位置键、绝对偏移及压缩缓存。CPU 门禁验证显式投影的数值对照、分块解码、反向更新及完成 epoch 精确恢复。
- 有界 SFT 从检查点恢复 MLA 架构元数据，门禁比较保存／加载后的逐项 logits，并检查实际生成输入包含响应前缀。
- 历史版本据可达提交核对：0.1.0（初始已记录里程碑，`4e55117`）；0.8.5（现代组件，`fd3cb81`）。源码版本不代表已经发布制品。

### 前期工程补齐

### 新增

- 轻量 CLI 合约测试 `tests/test_cli_contract.py` 与 GitHub Actions 基线 CI（`.github/workflows/ci.yml`：源码编译 `python -m compileall -q src` + `pytest -q tests/test_cli_contract.py`）。
- `src/run.py` 快捷入口参数与稳定别名：`--quick`（基于 `examples/quick_train.jsonl` 的 1 epoch CPU 烟雾训练）、`--train`（`--train_file` 别名）、`--save_dir`（`--model_save_dir` 别名）、`--resume`、`--resume_from`、`--clean_before_run` 与 `--config`。
- 归档准备说明与证据边界文档：`EXPERIMENT_REPORT.md`、`model_weights/README.md`。
- 项目级 Agent 入口与技能路由：`AGENTS.md`、`CLAUDE.md`、`.agents/SKILLS.md` 与 `lingmao-experiment-closeout` 等项目级 skills。

### 变更

- 将 `README.md` 收敛为归档前可复现工程入口，明确烟雾测试与真实质量评估、以及权重不入库的边界。
- 修复 `docs/data/README.md`、`docs/experiments/README.md` 与 `docs/experiments/quickstart.md` 中的相对路径与失效 `file:///workspace/` 链接。

## [0.8.5] - 2026-04-05

### 新增

- ✨ **Modern模式架构**：RoPE + SwiGLU + GQA支持
- 🔧 **实验平台**：完整的配置管理和验证系统
- 📊 **评估模块**：多样性和LM指标评估
- 🎯 **量化工具**：AWQ量化支持
- 📝 **多语言文档**：中英文双语文档

### 修复

- 修复了ClassicalTokenizer的贪婪最大匹配问题
- 优化了数据加载的内存使用
- 修复了梯度检查点的实现

### 优化

- 实现了内存映射数据集
- 优化了训练循环性能
- 改进了日志记录

## [0.1.0] - 2025-04-23

### 新增

- 初始版本的数据处理脚本
- 基础的配置文件系统
- 日志记录功能
- 命令行参数解析

# 灵猫墨韵 | Lingmao Moyun

[简体中文](./README.md) | [English](./README_en.md)

[![Version](https://img.shields.io/badge/version-0.10.38-10b981.svg)](./CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.9%2B-38bdf8.svg)](./pyproject.toml)
[![Ops%2FEval%20Deps](https://img.shields.io/badge/ops%20%26%20eval%20deps-0%20external%20(pure%20stdlib)-f59e0b.svg)](./pyproject.toml)
[![Offline%20Tests](https://img.shields.io/badge/offline%20tests-1%2C750%2B%20passing-10b981.svg)](./tests/)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b.svg)](./LICENSE)

**面向古文 126M 从零预训练（From-Scratch Pretraining）的开源实验平台，以及零外部依赖、毫秒级响应的可复现训练运维、双域评测与交互可视化工具套件。**

- **又快又好用**：核心运维、配额账本、跨运行时溯源、双域评测与交互式 HTML5 看板 **零第三方依赖**（纯 Python 3.9+ 标准库），`lingmao demo` 一行命令 **~5 ms** 跑完 6 阶段全流程并生成零 CDN 离线看板 `dashboard.html` 与古文复读对比页 `sample_report.html`。
- **免费单卡 T4 实战验证**：全套工具在免费 Colab Tesla T4（cuDNN 漂移、小时级断连、严格确定性恢复、受控消融）真实训练中打磨成型，而非纸面 Mock。
- **科学保守口径**：绝不把烟雾测试或单点 PPL 包装成最终语言质量验收；所有自动化工具恒保 `quality_passed: false`，并在跨 cuDNN 运行时对照时强制标注 `cross_runtime_reference: true`。

---

## 演示预览（18 秒速览：CLI 4.4 ms 全流程 + 零 CDN 交互看板）

![Lingmao Moyun Demo Showcase](./docs/assets/demo_showcase.gif)

> 高清 1080p 视频：[docs/assets/demo_showcase.mp4](./docs/assets/demo_showcase.mp4) · 离线交互看板样本：[docs/assets/sample_dashboard.html](./docs/assets/sample_dashboard.html)（下载后直接浏览器打开，零外部网络请求）。

---

## 3 秒极速体验（无需 GPU / 无需安装 PyTorch）

```bash
git clone https://github.com/Luckycat133/train_a_model.git
cd train_a_model
# 推荐先在虚拟环境内安装，或直接免安装运行 python3 -m scripts.classical_ops
pip install -e . --no-deps

# 1. 环境自检（<100 ms）
lingmao doctor

# 2. 一键跑完 6 阶段离线演练 + 生成交互式 HTML5 看板与样本复读对比页（~5 ms，加 --open 自动用浏览器打开）
lingmao demo --out-dir ./demo_out
```

也可免安装直接运行：`python3 -m scripts.classical_ops demo --out-dir ./demo_out`。

| 统一 CLI 子命令 | 功能说明 | 底层模块 |
| --- | --- | --- |
| `lingmao doctor` | 极速环境自检与纯标准库工具盘点 | `scripts/classical_ops.py` |
| `lingmao demo` | 合成 6 阶段端到端演练 + 生成 `dashboard.html` 与 `sample_report.html` | `scripts/classical_ops.py` |
| `lingmao list` | 按分类列出全部 24 个内置及纯标准库子命令与就绪状态 | `scripts/classical_ops.py` |
| `lingmao curate` | Stage R6 纯古文文学语料去史志筛选、词表 OOV 审计与四类 SFT 种子构造 | `scripts/classical_eval/literary_corpus_curator.py` |
| `lingmao closeout` | 阶段/轮次原子收尾打包与 `SHA256SUMS` 防篡改校验 | `scripts/classical_eval/epoch_closeout.py` |
| `lingmao samples` | 古文续写样本复读高亮检视与双臂并排零 CDN HTML 对照 | `scripts/classical_eval/sample_inspector.py` |
| `lingmao trajectory` | 跨里程碑双域 PPL 与面板回归轨迹分析 | `scripts/classical_eval/stage_trajectory.py` |
| `lingmao compare` | 跨阶段里程碑与父基线对照（含跨 cuDNN 溯源保护） | `scripts/classical_eval/milestone_comparator.py` |
| `lingmao dashboard` | 生成零 CDN 交互式 SVG 双域折线图与无障碍数据表 | `scripts/classical_eval/dashboard.py` |
| `lingmao quota` | Colab GPU 配额与非限额断连账本校验汇总 | `scripts/colab_r4/quota_ledger.py` |
| `lingmao inventory` | 云端检查点完整性盘点与零破坏保留规划（`dry_run=true`） | `scripts/colab_r4/checkpoint_inventory.py` |
| `lingmao validate` | 回执/清单 Schema 校验与公仓隐私泄漏扫描 | `scripts/colab_r4/receipt_validator.py` |

如需完整 PyTorch 模型训练依赖：

```bash
pip install -e ".[train]"
```

---

## 真实 126M 古文基座预训练实绩（免费 Colab T4）

- **架构与数据**：126M 参数从零训练 Transformer（12 层、768 维、12 头、16,539 词表、权值共享），约 7,500 万 token 清洗古文语料。
- **受控重复抑制消融（200 步 126M 真实 T4 对照）**：`han_local`（`repetition_weight=0.1`）将 5 题面板 4-gram 复读率 `rep4` 从 `1.183%` 降至 **`0.610%`（-48.5%）**，同时旧域 PPL 持平、新域 PPL 小幅改善。
- **Stage R5 第二遍完结双域验证轨迹（跨 `cuDNN 92900 -> 92400` 隔离权重迁移，`18,312 / 18,312` 步完整收官，`stage_trajectory` 0 告警）**：

| 阶段里程碑 | 旧域验证 PPL（727,369） | 新域验证 PPL（60,847） | 相对冻结父点（`46.8950 / 250.8551`） | 状态说明 |
| --- | ---: | ---: | --- | --- |
| R5 step `200` | `46.9689` | `252.8597` | `+0.0739 / +2.0046` | `han_local` 消融胜出起点 |
| R5 step `6,000` | `46.3106` | `250.8497` | `-0.5844 / -0.0054` | 首次双域全面超越冻结父点参考线 |
| R5 step `7,000` | `46.2440` | **`249.3818`** | `-0.6510 / -1.4733` | 新域首次击穿 `250.0`（全阶段新域最低） |
| R5 step `13,056` | `45.9465` | `249.8305` | `-0.9485 / -1.0246` | 旧域首次击穿 `46.0` + 第二遍重破新域 `250.0` |
| R5 step `17,056` | `45.8473` | `249.8719` | `-1.0477 / -0.9832` | 尾段再次击穿新域 `250.0` |
| R5 step `18,056` | **`45.8249`** | `250.5355` | **`-1.0701 / -0.3196`** | 全历史最低旧域 PPL（随后 `18,312` 步完整收官，5 题 `rep8=0.0000`、`rep4≈1.20%`） |

> 注：上述数字为真实验证集 PPL，跨 cuDNN 版本比较仅供趋势参考；`quality_passed=false`，人工盲评与完整开发集评测独立进行。

---

## 数据抓取与本地 CPU 烟雾训练

数据下载器支持按分类和页数获取 Wiki 内容，按朝代和首数选择诗词。例如 `WikiDownloader(language="zh").download_by_category("唐朝", max_pages=5)` 或 `PoetryDownloader().download_song(max_poems=10)`。诗词上限为 `None` 时读取选定朝代的全部文件，为 `0` 时写入空结果并跳过抓取。

`scripts/train_usable_model.py` 支持在 CPU 上训练、加载生成的 checkpoint 并续写短文本。按轮保存的 checkpoint 含优化器状态，最佳模型保存轮次和训练损失，最终模型仅保存参数和模型配置。

## 0.10.38 Stage R6 纯古文文学筛选、GPU SFT 引擎与 Stage R5 收官（2026-12-28）

新增纯标准库[Stage R6 纯古文诗意语料筛选与 SFT 种子构造器](scripts/classical_eval/literary_corpus_curator.py)（`lingmao curate`，提供 `classify`/`curate`/`build-sft` 子命令，剔除史志与 `redirect_to` 空桩、按细分文学白名单保原字过滤、执行固定词表 OOV 审计并生成聊天/写诗/改诗/文言写作四类种子，恒保 `quality_passed=false`；[离线回归](tests/test_classical_eval_literary_curator.py) 27 项全绿）；升级 [src/training/sft_trainer.py](src/training/sft_trainer.py) 支持单卡 CUDA AMP（`float16`/`bfloat16` + `GradScaler`）、真实梯度累积、梯度检查点、原子 `weights_only=True` 检查点读写与四类纯古文 SFT 提示模板（[tests/test_sft_trainer_classical.py](tests/test_sft_trainer_classical.py)）；同步将 `lingmao` CLI 扩展至 24 项命令（[离线回归](tests/test_classical_ops_cli.py) 48 项全绿）并将 `baseline`/`stdlib-py39` CI 扩展至 30 套纯标准库测试，记录 Stage R5 第二遍 `18,312 / 18,312` 步完整收官实绩。冻结训练源、数据与检查点未动；离线筛选与单元测试不替代真实 T4 运行或人工文学质量验收。

## 0.10.36 收尾打包样本集成与 6 阶段 `lingmao demo`（2026-12-27）

将[古文样本复读高亮检视器](scripts/classical_eval/sample_inspector.py)无缝接入[原子化阶段收尾打包器](scripts/classical_eval/epoch_closeout.py)（新增 `--samples`、`--baseline-samples` 与 `--no-sample-html`，将 `sample-report.html` 自动纳入 `SHA256SUMS` 防篡改校验并补全全部辅助输入路径的符号链接拒绝保护，[离线回归](tests/test_classical_eval_epoch_closeout.py) 38 项全绿）；同时将 [lingmao demo](scripts/classical_ops.py) 升级为 6 阶段全流程演练（新增 Stage 6 古文复读对照并输出 `sample_report.html`，[离线回归](tests/test_classical_ops_cli.py) 47 项全绿），并在 `.github/workflows/ci.yml` 的 `baseline` 与 `stdlib-py39` 作业双轨验证。冻结训练源、数据与检查点未动；离线打包与单元测试不替代真实 T4 运行或人工文学质量验收。

## 0.10.35 古文复读高亮检视器与全量 Python 3.9 CI 门禁（2026-12-26）

新增纯标准库[古文样本质量与复读高亮检视器](scripts/classical_eval/sample_inspector.py)（`lingmao samples`，支持 `inspect`/`compare` 双模式、4-gram/8-gram 重复片段终端与零 CDN HTML5 高亮、`distinct_2`/`distinct_4` 与汉字占比统计、严格防 XSS 与 basename 隐私脱敏，恒保 `quality_passed=false`；[离线回归](tests/test_classical_eval_sample_inspector.py) 25 项通过）；同时修复 [protocol.py](scripts/classical_eval/protocol.py) 及历史测试中最后 3 处 Python 3.10+/3.11+ 兼容缺口，在 [.github/workflows/ci.yml](.github/workflows/ci.yml) 新增独立 `stdlib-py39` 作业永久验证全部 28 套纯标准库测试与 20/20 `lingmao` 工具在 Python 3.9+ 零依赖通过。冻结训练源、数据与检查点未动；离线检视与单元测试不替代真实 T4 运行或人工文学质量验收。

## 0.10.34 阶段收尾原子打包、全量 `lingmao` CLI 目录与零依赖 CI 基线加固（2026-12-26）

新增纯标准库[阶段/轮次原子收尾打包与防篡改校验器](scripts/classical_eval/epoch_closeout.py)（`classical-epoch-closeout-v1` / `verify-v1`，一键联动轨迹、里程碑对照、交互看板、配额账本与检查点盘点并生成 `SHA256SUMS`，强制拒绝对外路径泄漏、未追踪文件、符号链接与 `NaN`/`Infinity` 并恒保 `quality_passed=false`；[离线回归](tests/test_classical_eval_epoch_closeout.py) 28 项通过）；将全仓全部 19 个纯标准库工具纳入统一 `lingmao` CLI 并新增 `lingmao list` 分类索引与 `lingmao demo --json`（[离线回归](tests/test_classical_ops_cli.py) 46 项通过，同时修复 [stage_trajectory.py](scripts/classical_eval/stage_trajectory.py) `--help` 未转义 `%` 缺陷）；并在 [.github/workflows/ci.yml](.github/workflows/ci.yml) `baseline` 作业接入全部 23 套纯标准库测试与零依赖安装实机冒烟。冻结训练源、数据与检查点未动；离线打包与单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.33 统一 `lingmao` CLI、零依赖交互看板与 1080p 演示视频（2026-12-26）

新增现代 PEP 621 零依赖打包配置 [pyproject.toml](pyproject.toml)、统一命令行入口 [scripts/classical_ops.py](scripts/classical_ops.py)（提供 `lingmao doctor`、`lingmao demo` ~4 ms 5 阶段一键演练及全子命令透传；[离线回归](tests/test_classical_ops_cli.py) 19 项通过）、零外部 CDN 交互式 HTML5 看板生成器 [scripts/classical_eval/dashboard.py](scripts/classical_eval/dashboard.py)（纯 SVG 双域折线图、防重叠刻度、父基线参考徽章、消融/配额卡片与遵循 Modern Web Guidance 的深浅双色及响应式无障碍表格；[离线回归](tests/test_classical_eval_dashboard.py) 20 项通过），并配套生成 1080p 演示视频 [demo_showcase.mp4](docs/assets/demo_showcase.mp4)、动图 [demo_showcase.gif](docs/assets/demo_showcase.gif) 与交互样本 [sample_dashboard.html](docs/assets/sample_dashboard.html)。冻结训练源、数据与检查点未动；离线演示与单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.32 配额断连账本校验与跨阶段双域里程碑对照（2026-12-25）

新增纯标准库[配额与断连事件账本校验汇总器](scripts/colab_r4/quota_ledger.py)（`validate_event`、`load_ledger`、`summarize_ledger`、`append_event`，严格区分非限额断连与明确额度拒绝、兼容历史省略 `explicit_limit` 记录、校验 T4 设备证据与时间戳单调并输出 `t4-quota-summary-v1`、`fixed_reset_time_known=false`；[离线回归](tests/test_colab_quota_ledger.py) 21 项通过）以及[跨阶段双域里程碑与父基线对照器](scripts/classical_eval/milestone_comparator.py)（`load_receipt`、`compare_milestones`、`render_comparison_markdown`，兼容 `runtime_policy` 与整型 `cudnn_version` 并在跨运行时漂移时显式标记 `cross_runtime_reference=true`，输出千步斜率、双域背离与分片摘要漂移告警及 `quality_passed=false` 的 `classical-milestone-comparison-v1`；[离线回归](tests/test_classical_eval_milestone_comparator.py) 21 项通过）。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.31 检查点盘点与保守保留规划及离线评测盲评包（2026-12-21）

新增纯标准库[云端检查点盘点与保守保留规划器](scripts/colab_r4/checkpoint_inventory.py)（`audit_checkpoint_inventory`、`plan_conservative_retention`、`verify_inventory_report`，核验完整性、重步冲突、步距缺口与体积离群并生成 `dry_run=true` 的保守保留建议，输出 `t4-checkpoint-inventory-v1` 与 `t4-checkpoint-retention-plan-v1`；[离线回归](tests/test_colab_checkpoint_inventory.py) 21 项通过）以及[离线评测节奏规划与确定性盲评包生成器](scripts/classical_eval/eval_cadence_planner.py)（`select_eval_candidates`、`build_blind_review_packet`、`render_blind_review_markdown`、`verify_blind_packet`，隔离异常/重步检查点并生成带独立解盲键和写入回滚保护的零臂标识盲评包 `classical-blind-review-packet-v1`；[离线回归](tests/test_classical_eval_eval_cadence_planner.py) 21 项通过）。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.30 跨运行时权重迁移溯源与双域阶段轨迹对照（2026-12-20）

新增纯标准库[跨运行时权重迁移溯源校验器](scripts/colab_r4/migration_provenance.py)（`build_migration_receipt`、`verify_migration_provenance`，强制核验父检查点完整与摘要、`weights_only` 无状态携带、归一化 `run_id`/`fingerprint`/`namespace` 隔离、运行时差异摘要与公仓泄漏扫描，输出 `t4-migration-receipt-v1` 与 `t4-migration-provenance-v1`；[离线回归](tests/test_colab_migration_provenance.py) 18 项通过）以及[双域验证与面板跨里程碑轨迹对照工具](scripts/classical_eval/stage_trajectory.py)（`compare_stage_trajectory`、`render_trajectory_markdown`、`verify_stage_trajectory`，兼容真实双域验证回执与 `classical-panel-snapshot-v1`，输出带逐步及累计漂移告警和 `trajectory_sha256` 的 `classical-stage-trajectory-v1`；[离线回归](tests/test_classical_eval_stage_trajectory.py) 19 项通过）。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.29 回执与配额账本校验器及确定性消融归档（2026-12-20）

新增纯标准库[阶段回执与配额账本 Schema 校验器](scripts/colab_r4/receipt_validator.py)（`validate_receipt_payload`、`validate_manifest_payload`、`validate_quota_ledger_payload`、`validate_bundle_payload`、`scan_text_for_leaks`，核验 Schema 版本、步数/时间戳单调性、`explicit_limit` 与 `kind=="limit"` 一致性及公仓泄漏，输出 `t4-receipt-validation-v1` 报告；[离线回归](tests/test_colab_receipt_validator.py) 14 项通过）以及[离线消融产物确定性归档与防篡改校验器](scripts/colab_r4/ablation_archive.py)（`pack_ablation_archive`、`verify_ablation_archive`、`inspect_ablation_archive`，支持目录与固定时间戳 `.zip` 字节级复现打包、路径穿越/重复条目/符号链接拒绝、摘要与 `SHA256SUMS` 校验及按角色对齐的跨产物身份一致性核查，输出 `t4-ablation-archive-index-v1` 与 `quality_passed=false` 的 `t4-ablation-archive-verify-v1`；[离线回归](tests/test_colab_ablation_archive.py) 12 项通过）。冻结训练源、数据与检查点未动；离线单元测试与归档校验不替代真实 T4 运行或语义质量验收。

## 0.10.28 消融离线预演报告与跨检查点面板回归趋势（2026-12-20）

新增纯标准库[受控 T4 消融离线预演报告生成器](scripts/colab_r4/ablation_dry_run_report.py)（`build_ablation_dry_run_report`、`render_dry_run_markdown`、`verify_dry_run_report`，联合 `readiness_check.py`、`ablation_orchestrator.py` 与 `ablation_runner.py` 汇总遍末就绪、工作区启动前核验、双臂阶段计划差异与命令，输出带 `report_sha256` 且 `quality_passed=false` 的 `t4-ablation-dry-run-report-v1` 及 Markdown 清单；[离线回归](tests/test_colab_ablation_dry_run_report.py) 9 项通过）以及[跨检查点面板回归趋势工具](scripts/classical_eval/panel_regression.py)（`analyze_panel_snapshot`、`compare_panel_snapshots`、`summarize_panel_trend`，基于 `panels.diagnose()` 输出 `classical-panel-snapshot-v1`、`classical-panel-comparison-v1` 与严格递增步数的 `classical-panel-trend-v1`，均保持 `quality_passed=false`；[离线回归](tests/test_classical_eval_panel_regression.py) 10 项通过）。冻结训练源、数据与检查点未动；离线单元测试与预演报告不替代真实 T4 运行或语义质量验收。

## 0.10.27 受控 T4 消融端到端编排与启动前就绪检查（2026-12-19）

新增纯标准库[消融端到端编排与审计器](scripts/colab_r4/ablation_orchestrator.py)（`plan_and_prepare_ablation`、`audit_ablation_outcome`，串联 `ablation_plan.py`、`ablation_runner.py` 与 `ablation_bridge.py`，输出不可覆盖的 `t4-ablation-bundle-v1` 回执与 `quality_passed=false` 的 `t4-ablation-audit-v1` 确定性裁决；[离线回归](tests/test_colab_ablation_orchestrator.py) 13 项通过）以及[遍末边界与消融启动前就绪检查](scripts/colab_r4/readiness_check.py)（`check_epoch_boundary_readiness`、`check_ablation_preflight`，核验检查点完整性、目标更新进度、运行冲突、父检查点一致性与双臂隔离，输出 `t4-readiness-report-v1` 并按就绪状态返回 `0`/`2`；[离线回归](tests/test_colab_readiness_check.py) 42 项通过）。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.26 受控 T4 消融工作区执行器与防篡改清单（2026-12-19）

新增纯标准库[受控 T4 消融工作区执行器](scripts/colab_r4/ablation_runner.py)（`materialize_arm_stage_plan`、`build_arm_command`、`prepare_ablation_workspace`、`verify_ablation_workspace`），把 `t4-ablation-plan-v1` 合同物化为对齐 `scripts/continue_classical.py` 字段的隔离 `control`/`treatment` 阶段计划（保留 `parent.model`/`tokenizer_sha256`，映射 `repetition_weight`/`repetition_scope`/`epoch_window_shifts`/`allow_extra_window`）与绑定独立目录和 `--pilot-updates`/`--full-stage` 边界的命令行，并写入不可覆盖的 `t4-ablation-workspace-v1` SHA-256 清单与防篡改校验；[离线回归](tests/test_colab_ablation_runner.py) 13 项通过。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.25 消融评测门控桥接与按种子配对续写对照（2026-12-18）

新增纯标准库[消融评测门控桥接](scripts/classical_eval/ablation_bridge.py)（`extract_arm_metrics`、`compare_paired_continuations`、`build_ablation_verdict`），强制核验 `classical-eval-report-v1` 与双域验证回执的同一检查点身份（拒绝跨步错配、未完成回执与自比较），按 `(item_id, seed)` 统计 7 类续写故障的 `resolved`/`added` 变化并生成带 `verdict_sha256` 的规范裁决 `t4-ablation-verdict-v1`（`quality_passed=false`）；[离线回归](tests/test_classical_eval_ablation_bridge.py) 11 项通过。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 运行或语义质量验收。

## 0.10.24 非相邻复沓诊断与受控 T4 消融契约（2026-12-17）

[古文独立评测诊断](scripts/classical_eval/panels.py)新增 `find_refrain_repeats`，以增量复核标记 `refrain_repeat` 捕获非相邻句尾复沓（`clause_refrain`）与跨句短主语框架（`subject_frame`，排除 `曰`/`云` 对话标记与纯虚词串），[离线回归](tests/test_classical_eval_panels.py) 32 项通过。新增纯标准库[受控 T4 消融计划与晋级门禁](scripts/colab_r4/ablation_plan.py)（`build_ablation_spec`、`verify_ablation_spec`、`evaluate_ablation_gate`），为 `han_local` 重复抑制与 `epoch_window_shifts`/`allow_extra_window` 小预算对照提供防碰撞契约与保守晋级门禁，[合成回归](tests/test_colab_ablation_plan.py) 52 项通过。冻结训练源、数据与检查点未动；离线单元测试不替代真实 T4 训练、双域验证或语义质量验收。

## 0.10.23 古文评测诊断与退役检查点离线拷贝（2026-12-15）

[古文独立评测诊断](scripts/classical_eval/panels.py)在 `diagnose()` 中新增保留原始偏移的周期性重复（`find_periodic_repeats`）、密集书名号标题重出（`find_book_title_repeats`）和交替/插槽条款模板循环（`find_alternating_templates`），均作为增量复核提示，不构成质量结论；[离线回归](tests/test_classical_eval_panels.py) 29 项通过。[退役检查点拷贝](scripts/colab_r4/eval_copy.py) 改为纯标准库的独立离线拷贝，验证退役云端检查点身份，并加安静窗口/保存窗口守护与按步概括的目标计数；[合成回归](tests/test_colab_eval_copy.py) 72 项，古典评测与 Colab 离线套件 Python 3.12 下合计 154 项通过。冻结的训练源、数据与检查点未动；离线单元测试不替代 T4 实时恢复、双域验证或语义质量验收。

## 0.10.22 记录间局部重出核查（2026-12-13）

两篇长文可能只重合一小段，分散的改字还会打断连续匹配。[局部匹配模块](src/corpus/local_matches.py)在两条独立记录中查找连续 12 字相同或编辑距离较小的片段。调用方先用相同规则规范化两侧并保留原文坐标映射。每对记录最多返回一个例子，供逐条复核。[操作实例与边界](docs/data/classical-corpus.md#记录间局部重出核查01022)

## 0.10.21 用末批空行移动切口（2026-12-13）

新阶段计划可将 `allow_extra_window` 与 `epoch_window_shifts` 一同启用。末批未满且原本有多个窗口时，切口可移动得更远。每遍的目标总数、微批数和计划更新步数保持不变。此选项默认关闭，开启前须复核新指纹的恢复结果。[示例与核查方法](docs/data/classical-corpus.md#末批余量内的额外窗口01021)

## 0.10.20 显式行首 ◎ 只读分篇核查（2026-12-13）

[分篇核查模块](src/corpus/sections.py)适用于原文用行首 `◎` 标明篇名的底本。一篇有缺字时，可按原始坐标复核同卷的其他篇章。工具只输出坐标、摘要和疑点，所有篇章仍需审查。[示例和复验方法](docs/data/classical-corpus.md#显式行首分篇核查01020)

## 0.10.19 跨句读识别局部重复（2026-12-13）

[续训计划](scripts/continue_classical.py)可以用 `repetition_scope=han_local` 试验局部汉字重复惩罚。匹配时跳过指定的句读和空白，回看范围按原始词元计数。相隔越远，需要匹配的前文越长。正确目标字始终排除。默认权重为零，已有训练阶段保持原配置。详见[规则、例子和恢复边界](docs/data/classical-corpus.md#跨句读识别局部重复01019)。

## 0.10.17 训练集内部段落复现审计（2026-12-13）

[审计脚本](scripts/audit_classical_reuse.py)在单份训练 JSONL 中查整段重出和只差一字的记录。它核对文件与正文摘要，输出统计和行号，保留原文供版本复查。[操作示例与匹配范围](docs/data/classical-corpus.md#训练集内部段落复现审计01017)列出了字数门槛和可选的繁简映射。

## 0.10.16 隔离 Kanripo 独立标题行（2026-12-13）

使用 `--kind kanripo --paragraphs` 导入时可加 `--kanripo-quarantine-headings`，兼容 `--kanripo-page-aware`。只有整段来自原卷明确标出的 Org 题行时才会隔离。独立题行仍保留原文和出处，同文的正文段和标题后紧接正文的段落会留下。

无星号卷名、表格和混合段需要另审。切换策略时建议用新库重新导入，同一文档 ID 的来源记录不可覆盖。默认导入和已有训练阶段保持不变。操作示例及审计方法见[独立标题行隔离](docs/data/classical-corpus.md#kanripo-独立标题行隔离01016)。

## 0.10.15 只对汉字重复候选施加惩罚（2026-12-13）

续训计划可设 `repetition_scope=han_content`。在当前前缀含至少两个汉字时，程序按原始字符精确匹配上下文，保留标点，只把汉字列为负例。该选项要求正权重且 `3 <= repetition_ngram <= context`。默认范围仍为 `all`，默认权重为零。

切换范围需开启独立阶段。旧阶段的恢复仍须沿用原计划、原源码和原数据。该选项对生成质量的影响待验证，详见[候选筛选与示例](docs/data/classical-corpus.md#汉字负例)。

## 0.10.14 异文候选顺序复测（2026-12-12）

[古文独立评测](scripts/classical_eval/README.md)可用 `--verify-variant-order` 检查选项次序是否影响异文判断。程序交换每对候选字的位置并再次运行模型，分别报告平局、排名反转和逐字分数变化。旧结果仍可评分，未复测的结果不计为通过。

## 0.10.13 古文训练窗口覆盖（2026-12-12）

下述限制适用于原模式，`allow_extra_window` 关闭。默认按固定长度切窗，每遍打乱顺序。新阶段可用 `epoch_window_shifts` 为每遍指定一个非负整数，将内部切口向左移动。固定各遍的种子后，两种切法的窗口编号顺序相同。首尾不拼接，每个目标恰好出现一次。每遍最多移动尾窗的空位数，只有一个窗口时只能取零。更换计划需要重新验证恢复与训练效果。

[离线核查](scripts/audit_classical_windows.py)只读取打包训练流。下面的例子要求上下文长度为 512 且尾窗至少有 260 个空位。比较每个目标在三遍中看到足够同篇前文的次数，并核对各遍合计。详见[实验记录](EXPERIMENT_REPORT.md)。

```sh
python -m scripts.audit_classical_windows --train-bin "$TRAIN_BIN" --sha256 "$TRAIN_SHA" \
  --context 512 --shifts 0 130 260 --history 16 64 128 192 256 320 384 512
```

## 0.10.12 古文恢复与损失记录（2026-12-12）

[续训驱动](scripts/colab_r4/README.md)在新阶段核对预选云端检查点、实际恢复回执和恢复后的首条计数。同一进度有冲突文件、搜索结果不完整或工作进程退回旧点时中止。已部署的旧阶段仍按原版本运行。

可选的重复惩罚修复了高置信度误预测时梯度消失的问题。默认权重为零。启用时分别记录交叉熵、每个有效目标的加权惩罚和总损失，跳过的更新不计入成功步。

## 0.10.11 古文独立评测（2026-12-12）

[评测工具](scripts/classical_eval/README.md)分别检查两项用途。补字与指定底本异文排序分别对照相邻字查表结果。长段续写使用固定题目和双种子，单独复核语义连贯性和复读。开发集和封存测试集按作品、作者分开。推理入口仅接受已核验 T4 上的开发集。离线诊断和评分无需加载模型。

复查 55 条历史生成，旧规则逐条标记 5 条。新增检查识别 8 条强循环信号和 12 条普通复核线索。实际质量仍需逐条判读。

## 0.10.10 古文训练和恢复

- [Colab R4 续训控制](scripts/colab_r4/README.md)按受信清单核验上一阶段和 Drive 检查点，保留共享上下文与文档隔离两组试验。私有文件 ID 由部署者提供。
- [独立 MLX 试训](experiments/classical_mlx/README.md)包含随机初始化、全参数更新、分片重组和汉字诊断。默认不启动训练。仅复核检查点文件时只需 Python 标准库。
- [实验报告](EXPERIMENT_REPORT.md)区分历史实测和仓库版测试。0.10.8、0.10.9 下方的配额描述是当时的记录，后续 R4d 已在 T4 上启动。两项试验均未通过生成质量评估。

## 显式 Kanripo 分页感知摄入（0.10.7）

`src.corpus ingest --kind kanripo --paragraphs --kanripo-page-aware` 为未来独立数据快照提供分页感知模式：移除独立 `pb` 标记整行及其行结束符，避免印刷分页留下假空段；保留正文单换行、真实空段、诗与公式结构，不自动把所有短行连成散文。默认 legacy 路径及旧身份保持不变，重建审计按已存储的 pipeline/metadata 区分版本，未知或冲突策略拒绝继续。

该模式不重写原库、冻结快照或当前 source `e29dcd0b` 的 stage2，不自动准入、打包或训练。分页与切词诊断不等于已证明生成退化的单一原因；新模式的模型效果 **NOT_RUN**。用法、身份与证据边界见[语料指南](docs/data/classical-corpus.md#kanripo-分页感知摄入0107)。

## 新阶段检查点效率（0.10.6）

完整云端下载通过 SHA-256 校验后，阶段入口复用该点为本地初始检查点，避免同一步再次序列化与上传。Drive 网络分块默认 64 MiB，可用 `--drive-chunk-mib 8` 等整数 1..64 调整；哈希仍用 8 MiB 读块。新优化器更新继续受同步服务端校验屏障保护。本地回归不代表实际传输提速，新源码须独立新阶段和 GPU/Drive 门禁；详见 [阶段指南](docs/data/classical-corpus.md#检查点恢复与网络分块0106)。

## 新阶段严格确定性（0.10.5）

新 `continue_classical.py` 在准备阶段启用 PyTorch 严格确定性；CUDA 首次配置必须早于初始化，固定 cuBLAS workspace，已初始化或标志漂移的进程会拒绝继续。策略与源码进入阶段指纹，旧阶段不得直接当作同指纹恢复。冻结 v2 路径保持原身份。CPU 精确恢复回归已通过；新源码的 GPU/Drive 精确恢复结果需单独实测，见 [阶段指南](docs/data/classical-corpus.md)。

## 0.10.8 可选 plan 字段与重复 n-gram 辅助边界（2026-12-12）

续训入口 `scripts/continue_classical.py` 必须提供 `--plan <stage-plan.json>`。计划采用 `classical-continuation-plan-v1`，写明 `run_id`、父检查点的 `sha256`、`fingerprint`、`model` 与 `tokenizer_sha256`，还须给出 `data_identity`、`admission_report_sha256`、`diagnosis`、`epochs`、`context`、`batch`、`accumulation`、`seed`、`learning_rate`、`warmup_updates`、`checkpoint_ratio`。可选的 `max_validation_nll_increase` 默认为 0.35。重复惩罚的权重、连续字符数和回看窗口分别由 `repetition_weight`、`repetition_ngram`、`repetition_window` 控制，默认值依次为 0.0、4、64。

开启新阶段时仅迁移父模型权重，重置优化器、调度器、梯度缩放器、采样游标和随机状态。同阶段中断则恢复完整状态。`--resume` 与 Drive 自动发现互斥，`--revision` 可额外锁定源码提交。参数见 `python scripts/continue_classical.py --help`，计划与准入条件见[阶段续训](docs/data/classical-corpus.md#阶段续训0104)。

重复 n-gram 辅助 unlikelihood（`src/corpus/repetition.py`）：默认关闭；位置 t 时 x[t] 已可见、y[t] 为下一 token，N-gram 用当前最后 N-1 个输入 token 匹配历史已完成 N-gram 前缀，历史尾 token（j<=t）作负样本；ID 0..3 特殊 token 重置候选历史，真实 target 被排除，候经过去重，ignored target 不加 loss；aux 返回各位置 mean negative loss 总和（`-log1p(-p)`），与 SUM CE 及 optimizer 有效 token 归约一致，weight=0 时训练数值与原交叉熵完全一致；不是语义判断，也不是序列级采样 unlikelihood。

边界（2026-12-12，仅记录计划与边界，不记录训练结果）：2026-12-12 Colab 明确 usage limit，GPU 尚未启动、质量未验；拟在 cleaned v2（316 已处置 / 50+26 重复处理后）数据上从第 7004 步权重建立新 stage，**不得**以旧 exact-resume 标识换数据；context 512 / batch 8 / accum 2 / lr 1e-5 是待 T4 实测计划，非已测显存；分页 EOS→LF 对照只限有原 pb 证据且连续、同 parent/source/work/split，保留行内 LF 与终 EOS，不跨排除 gap。主代理正运行重复/恢复/runtime 测试及 cleaned-v2 真实子样本 tiny CPU 训练（不是 126M GPU 成果），不编造训练结果或 pytest 通过数。

## 0.10.9 文档隔离与重复损失稀疏计算（2026-12-12）

`scripts/continue_classical.py` plan 新增可选布尔字段 `isolate_documents`，默认 `false`，非布尔值拒绝：
- 置 `true` 要求父模型 `mode` 为 `modern`：EOS（id 3）作为下一文档的首输入，前一 token 仍预测 EOS，LF 与未知 token 保留在上下文中不截断；注意力在同文档掩码与因果掩码间取交，config 写入 `attention_policy=causal-eos-start-v1` 并绑定指纹（新 stage 身份）。
- 训练与抽样验证同策略；推理生成仍用原始采样，仅额外记录 `generated_tokens` / `ended_eos`；恢复时 `isolate_documents` 与计划/指纹须一致，切换后拒绝原指纹恢复。
- `src/corpus/repetition.py` 重复 n-gram 辅助 loss 采用稀疏归一化：仅含实际候选的行做归一化，多尾共享分母与词表行，CPU 测试对照稠密计算检查损失和梯度；默认关闭，weight=0 时训练数值与原交叉熵完全一致。

历史边界（0.10.9 提交时）：当时 Colab 达到用量上限，GPU 尚未启动、模型质量未验；不改变冻结 v2 数据、词表或指纹，不作为 GPU/质量门禁证据。

## 快速验证

安装完整训练依赖后运行：

```bash
python -m pip install -r requirements.txt
python -m src.run --quick --no_cuda
```

`--quick` 使用仓库内公开样例，运行 1 个 epoch 的小模型并把输出写入已忽略的 `quick_runs/`。它只验证数据加载、模型构建、训练循环和保存路径，不代表实际生成质量。

自定义数据使用 JSONL，每行包含 `text`、`content`、`body` 或 `paragraphs` 字段之一：

```bash
python -m src.run --train your-data.jsonl --epochs 10 --save_dir quick_runs/custom
```

继续最新检查点（或使用 `--resume_from <checkpoint>` 精确指定某个检查点）：

```bash
python -m src.run --train your-data.jsonl --resume
```

查看全部真实可用参数（由 [src/run.py](src/run.py) 定义）：

```bash
python -m src.run --help
```

当前训练结果（2026-12-08）：冻结 v2 在免费 T4 / `torch 2.14.1+cu130` 从最新第 8750 步真实恢复，已完成 9120 updates / 74707867 next-token targets，剩余窗口 0、`pass_complete=true`、退出 0；第 9000、9120 步完整状态均自动保存至 Drive。完整 held-out 验证 NLL 3.931152 / PPL 50.9656，测试 NLL 4.028126 / PPL 56.1556；推理权重严格加载和有限 CUDA logits 检查通过。五个实际 prompt 生成仍重复，语义和事实不可靠，尚不构成语言质量通过，也不是指令模型。本轮仅补完最后 370 步，约 381.816 秒包含保存、小评估和生成，不是整轮从零耗时；冻结数据、词表、源码和指纹未变，v3 新增 review 语料未混入，单遍完成不等于覆盖全部古文。最终完整检查点已由 Colab 同 Torch 环境的新 Store 从 Drive 完整重新下载并通过 SHA、完整状态解码和采样器严格恢复；该读回未执行额外优化器步，Mac 没有本次最终完整检查点副本，详细指标、哈希与证据边界见[完整单遍结果](docs/data/classical-corpus.md#冻结v2完整单遍结果2026-12-08)。

0.10.3 修复 Drive 多分块上传传输：2026-12-07 的免费 T4 已从第 1000 步恢复至第 1250 步（10240000 tokens，约 14.5k tokens/s，峰值 7.45 GiB）。首次自动上传因 HTTP 308 被误当作重定向而停止；保存屏障保住第 1000 步云端点及第 1250 步本地完整临时文件。修正传输后，第 1250 步完整检查点已补传并经独立 Drive 连接器核对大小和 MD5，无须重跑这 250 步。2026-12-07 本地整套 667 项通过、1 项 CUDA-only 跳过，退出 0。真实 GPU 自动保存闭环也已通过：从云端 1250 步重新下载并核验 SHA，1500 步完整状态自动上传且服务端确认完成后，训练随后继续越过 1625 步；后续中断状态见下文，详见[多分块上传修复](docs/data/classical-corpus.md#drive-多分块上传修复0103)。

历史中断状态（2026-12-07，已于次日恢复完成）：同一作业最后观测到 8850 步 / 72499099 tokens，约北京时间 17:56 Colab 显示 `Runtime disconnected`，提示原因是 `inactivity or maximum duration`，无法确定具体是哪一项；当时尚未重连或重启。当时云端最新确认完整的检查点为 8750 步 / 71679899 tokens，Drive 连接器与 rclone 独立元数据一致；已用现有 rclone 单线程独立完整取回，并通过大小、MD5、SHA-256、完整状态及采样器加载核验；Mac 上仅做读取验证，当时第 8750 步实际 GPU 续训尚未执行，单遍与最终完整 held-out 评估尚未完成；后续已按同指纹最新完好点恢复，而非固定退回第 1000 步。至少最后观测的 100 步未保存，实际可能重跑最后最多 250 步间隔及在途保存覆盖的进度。冻结 v2 数据、词表、模型、源码和指纹保持不变，未纳入新增 v3 语料。

Drive 适配器使用前安装 `python -m pip install -r requirements-drive.txt`；运行整套测试也需此依赖。真实 loopback 多分块传输四项均已执行通过，使用 Google SDK 和本地 HTTP 服务，不是 mock，也未跳过；保留的两条已有 `prepare_data` SyntaxWarning 不影响该轮退出 0；本次文档收尾未重跑该软件门禁。

0.10.2 扩充古文研究数据库：统一库保存 130 个全文来源版本（原 25 个 approved + 新增 105 个 review），共 780782 行。新增两批保留 6413 份完整源文件、63771937 原始字符，全部待审；目录 10148 个条目中已取得固定全文的 KR_ID 为 128 个，不能称已收齐古文。新增 `merge/audit/quality/index` 命令，独立质量覆盖层与全局精确重复索引不改变原文，也不批准新来源进入训练。用法与计数口径见[数据库扩充](docs/data/classical-corpus.md#研究数据库扩充0102)。

0.10.2 软件整套回归已通过（包含同一 SQLite 读快照保护）：Python 3.12 / Torch 2.15，660 项通过、1 项 CUDA-only 跳过，退出 0。统一库全行 SHA、外键、父链偏移核验及质量规则覆盖、精确重复索引流程均已完成；这不等于语言质量批准，也未执行全库近重复去重。新增来源仍全部 review。搜索保留 review 和隔离原文，训练准入单独遵守质量覆盖层；精确计数见[实库核验结果](docs/data/classical-corpus.md#实库工程核验结果)。

0.9.7 修复 best-fit 数据打包的槽索引和分隔符空间计算，避免满长度文档覆盖先前文档；验证命令：`python -m pytest -q tests/test_packed_dataset_boundaries.py`。

0.10.1 新增[自动 Drive 检查点续训入口](scripts/pretrain_classical_durable.py)：每 250 步上传完整状态，服务端大小和 MD5 核对通过后才确认保存；失败即停止继续训练。恢复时选择同指纹的最新完好云端检查点，下载 SHA-256 不符则回退并记录原因。旧点保留；突发终止仍可能重跑最后一个保存间隔及在途保存覆盖的进度。

真实 Colab CPU 已通过 Drive 上传、服务端校验、删除本地副本后重新下载和精确 2+2 步恢复；第 1000 步完整检查点也已用新流程上传并独立读回核对。本地整套 593 项通过、1 项 CUDA-only 跳过。免费 GPU 重连仍提示 usage limits，全量续训尚未启动；CPU 验收不代表 GPU 端到端已通过。适配器保持训练源 `2a5d9b6` 和原恢复指纹。用法与边界见 [Drive 自动检查点](docs/data/classical-corpus.md#drive-自动检查点0101)。

0.10.0 新增用户授权的有界古典语料研究管线：v2 保存 25 个固定来源版本、370694 条完整源文 / 131033789 原始字符，另保留 84757 派生段落。清洗去重后封存 400465 条 / 75322172 字符，训练分区为 74707868 tokens，字符词表 16539。四项工程门禁通过，生成仍重复、语义欠连贯。

2026-12-06 历史全量训练状态：Colab 免费 GPU 配额耗尽，最后观察到 4225/9120 步、34611099/74707867 tokens；全量未完成，未做最终完整验证集/测试集评估。第 4000 步固定 65536 目标验证 NLL 为 4.253155；4000 步检查点下载失败，可可靠恢复至第 1000 步（8192000 tokens），完整检查点和推理权重另存实验产物。

v1 历史与逐项证据见 [CHANGELOG.md](CHANGELOG.md) 和 [docs/data/classical-corpus.md](docs/data/classical-corpus.md)。语料与权重单独保存，不提交至仓库。

## 数据格式化

`python -m src.data.formatters --input source.json --output formatted.jsonl` 支持 JSON 数组、对象和 JSONL 转换；`--type sentence` 按句输出，`SentenceFormatter(add_metadata=True)` 则保留原字段并新增句子列表及数量。详情见[格式化器用法](docs/data/formats.md#格式化器用法)。

所有文件格式化入口拒绝输入和输出指向同一个文件（包含软链、硬链接），请指定独立的输出文件。已有的其他输出文件会被覆盖，保留权限并继续跟随输出软链；失败不提供原子回滚，并发操作期间不要替换输入/输出路径。

`scripts/prepare_data.py` 的 `DataCleaner` 在 0.9.6 修复 URL 字符范围和邮箱后缀误匹配，保留 `[URL]` / `[EMAIL]` 占位符及原有清洗选项。0.10.18 修复正则字符串的转义警告，筛选范围不变。导入脚本不再打开空日志，命令行首次写入时才创建 `prepare_data.log`。通用筛选规则会移除部分扩展区汉字，需要保留原字的古籍请使用古文专用流程。

用 `python -m pytest -q tests/test_prepare_data_cleaner.py` 运行合成样本回归，需要 pytest 和 tqdm。测试仅覆盖列明的替换规则，无法验证所有 URL 或邮箱格式，也不改变语料授权或模型质量验收结论。

## 数据与权重边界

- `.pt`、`.pth`、`.ckpt` 和 `model_weights/` 中的新二进制文件不进入 Git。
- 只分发明确标注的微型基准 checkpoint（见 [制品范围与复现](model_weights/README.md)）；没有发布生产模型权重。
- 外部权重发布必须记录数据版本、配置、指标、限制与 SHA-256。
- 历史中的旧权重尚未清除；历史改写需要先完成备份与设备协调，当前 PR 不执行强推。

详见 [model_weights/README.md](model_weights/README.md)。

## 验证范围与入口

当前 [CI](.github/workflows/ci.yml) 含 CLI、Tokenizer ID、真实 CPU 训练及完成 epoch 恢复、MLA 数值和 SFT 门禁。历史 [验证回执](docs/development/VALIDATION.md) 仅适用于各自提交。以下命令使用仓库内小样本，不下载语料或调用 API：

```bash
python -m src.run --quick --no_cuda --use_mla --mla_latent_dim 8 --mla_num_latent_heads 2 --save_dir quick_runs/mla
python -m pytest -q tests/test_cpu_training.py tests/test_mla_cpu.py tests/test_sft_cpu_smoke.py
```

MLA 是现代模式的可选开关，默认架构及已有非 MLA 断点不变；不与滑窗同用。组数须整除查询头数与联合潜维。压缩 cache 是每层 `[B,T,G,R/G]` 联合潜变量与 `[B,T,P]` 旋转位置键，只有当 `R + P` 小于常规 K/V 宽度时才减少缓存元素。SFT 以 `SFTTrainer.from_pretrained` 的有界 CPU 测试为证，不把旧实验脚本、GPU/分布式或模型质量作为已验证能力。

0.9.5 本地整仓离线门禁为 430 项通过、1 项 CUDA 性能测试跳过；当前分支 `6c24a37`（2026-12-23）已强化服务端、清理脚本、配置与训练运行时，并延续了检查点恢复报错、清单临时文件忽略与恢复指纹采样。SFT、评测与数据集基类契约边界（`src/training/sft_trainer.py:175`、`src/evaluation/base_evaluator.py:286`、`src/data/base_dataset.py:123`）见[实验报告](EXPERIMENT_REPORT.md)。包括真实 CPU 的 attention/cache、checkpoint 重算、MoE 及可选 Accelerate 积累/完成 epoch 恢复；不包含 GPU、多进程或模型质量验收。Accelerate 恢复要求本项目 manifest，调用方仍须保证语料身份不变。复现环境与边界见[实验报告](EXPERIMENT_REPORT.md)。

仅限 `BaseTrainer` 的 Accelerate 模式：首次完整终态保存为 `final/`，以后保留原目录并另存为 `final-<唯一后缀>/`。恢复最近一次终态请使用该次完成日志中的完整路径，不能把 `final/` 当作最新指针。自动恢复仍只查找已完成的 epoch。各进程须共用同一保存目录，不启用 Accelerate 自动命名。

- CLI 入口：[src/run.py](src/run.py)
- [公共配置常量](src/config/_defaults.py)由[包入口](src/config/__init__.py)和[旧文件入口](src/config.py)复用。按文件路径加载旧入口时，梯度检查点与编译选项沿用旧默认值。
- CLI 合约测试：[tests/test_cli_contract.py](tests/test_cli_contract.py)（另含数据下载与脚本回归：[tests/test_data_downloaders_and_scripts.py](tests/test_data_downloaders_and_scripts.py)、训练运行时与 API 回归：[tests/test_training_runtime_and_api.py](tests/test_training_runtime_and_api.py)）
- 最终结论、已知缺口和归档条件：[EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)
- 版本变更记录：[CHANGELOG.md](CHANGELOG.md)
- 文档总索引与数据/实验指南：[docs/README.md](docs/README.md) · [docs/data/README.md](docs/data/README.md) · [docs/experiments/README.md](docs/experiments/README.md) · [docs/experiments/quickstart.md](docs/experiments/quickstart.md)

## 有界古典语料研究管线（0.10.4）

本管线为用户授权的有界研究管线，非主 CLI 替换，不启动主训练入口，不提交权重和数据。研究数据库扩充与冻结 v2 训练身份分开，v1/v2 历史事实保留，详见 [docs/data/classical-corpus.md](docs/data/classical-corpus.md)。

0.10.4 新增独立的[阶段续训入口](scripts/continue_classical.py)：从已核验父检查点仅迁移兼容模型权重，显式重置优化器、调度器、scaler、采样器和 RNG，使用新的运行、数据、计划及源码指纹；这次迁移称为 warm start。同阶段中断后恢复完整状态，支持跨 epoch，并按最多 250 步或 300 秒的先到条件在更新边界同步保存。Drive 服务端大小、MD5 和完成标记确认前不继续，失败即停止。旧 v2 单遍入口与历史指纹保持独立。

先使用固定计划和已审语料执行有界 GPU pilot，核验完整保存、重新下载与恢复后，才能带门禁收据执行 `--full-stage`。阶段结束后需比较固定验证、生成与旧 v2 回归，再决定下一阶段；不凭 epoch 完成或 PPL 降低宣称质量通过。新阶段的 GPU 恢复、吞吐、显存与质量结果须由其各自实测回执证明，旧 v2 证据不自动继承。计划格式、命令和门禁见[阶段续训](docs/data/classical-corpus.md#阶段续训0104)。

外部授权调度为每天北京时间 15:00 一次：已有作业运行时跟进同一作业，健康训练持续至 Colab 使用限制或资源回收；阶段完成后先诊断并推进有意义的后续阶段。单阶段、单遍完成或撞限均不得自动删除、停用定时任务，只有用户明确要求才停止。保存依靠训练中的同步检查点；后端强制回收后无法保证补存。

v2 语料（冻结训练数据）：25 个固定来源版本，370694 条完整源文记录 / 131033789 原始字符，84757 派生段落；数据库 455451 行（含 1170 provenance_only 父记录），准入 410403 行，quarantine 45048 行含 1170 父记录，不可等同全部是脏数据；catalogue 候选 10148 条并非全文全获取。v2 快照 400465 条 / 75322172 字符（train 392950 / 74314918，validation 4106 / 723264，test 3409 / 283990），字符词表 16539，train 74707868 tokens；原文 + 父子段落位置溯源，Kanripo `--paragraphs` 仅隔离坏段并保持 book work_id，清洗版本族 与同 source 策略一致。

v1 语料（历史保留）：8 个固定来源版本，369917 条原始记录 / 117513562 字符；合并后保留 356869 条 / 70949151 字符；pack uint16 字符词表 15914，训练 69294909 tokens。

命令边界（`src/corpus/__main__.py` 明确：此 CLI 永不启动训练，`--db` 必填，`--out` 为目录而非 `snapshot.json`）：

```bash
python -m src.corpus --db corpus.db ingest --kind poetry --root ./corpus_root --status review
python -m src.corpus --db corpus.db catalogue --root ./corpus_root
python -m src.corpus --db corpus.db search "查询关键词" --limit 10
python -m src.corpus --db corpus.db snapshot --out ./sealed_corpus
python -m src.corpus --db corpus.db stats

# research.db 须先通过 SQLite backup 从现有库生成独立副本
# 在独立研究数据库中合并待审来源，再重建质量覆盖层和精确索引
python -m src.corpus --db research.db merge --incoming additions_review.db
python -m src.corpus --db research.db audit
python -m src.corpus --db research.db quality
python -m src.corpus --db research.db index
```

预训练打包与训练（`scripts/pretrain_classical.py`，单 epoch，T4 native FP16；CPU 示例使用 `--tiny`）：

```bash
python scripts/pretrain_classical.py pack --corpus ./sealed_corpus
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --device cpu --tiny --max-updates 300
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --resume ./run_out/checkpoint_step_....pt
```

门禁与质量边界：`pack` 校验封存快照和 SHA-256；`--full-corpus` 要求语料核查、CPU 恢复、GPU 恢复、GPU 试训四项门禁通过。`--checkpoint-ratio` 默认 1、允许 0..1，与恢复指纹绑定；本次 T4 显存充足，实测后设为 0。

pilot 完成 300 步 / 2457600 tokens，耗时 226.36 秒；固定 65536 目标验证 NLL 从 9.839299 降至 5.810269。生成质量仍需改进；首次完整一遍训练曾因上述配额问题中断，冻结 v2 已于 2026-12-08 续训完成，完整评估见上文。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。

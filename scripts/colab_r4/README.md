# Colab R4 续训控制

本目录整理历史 R4d 驱动，不会变更已部署的 Notebook 或既有任务。它使用已批准的私有部署清单和指定版本的训练源码。运行前先核对原作业、日志及云端收据，已有作业时继续观察，不重复启动。

- [启动入口](colab_launch_clean_r4d.py) 在指定的 Colab GPU 运行时单独执行。先由操作者确认免费 T4，程序只能检查设备和软件环境，无法判定账单或预测配额刷新。没有 CPU 训练回退。该入口使用 Colab 自带的 Google 授权流程。
- [驱动](run_clean_stage_r4d.py) 在独立锁内核对部署清单 SHA-256、父检查点、数据包、修订补丁和 Git 版本。按清单检出训练代码，旧 R4d 以 `a93c0f9` 为基线。目录内同名脚本已做参数化和代码整理，不能沿用旧驱动哈希。
- [上下文对照](within_probe.py) 仅在同一部署上评估指定的 `parent`、`shared` 或 `isolated` 权重，检查前缀交换对预测的影响。执行该探针会在已配置的部署目录中创建一份评估报告并核验 SHA-256。
- [离线测试](../../tests/test_colab_r4.py) 只用合成收据、样本与临时文件。测试通过不能证明云端已恢复或生成达标。
- [检查点复制](eval_copy.py) 纯标准库实现：按步数泛化的流目标数计算、云端检查点身份核验、本地/退役云端检查点源选择、带磁盘空间与摘要校验的独立复制、以及可注入时钟与休眠的保存窗口等待。配套[离线测试](../../tests/test_colab_eval_copy.py) 仅用合成 ID、摘要与临时文件，不含真实 Drive ID 或私有路径。
- [受控 T4 消融计划与提升门禁](ablation_plan.py) 纯标准库实现：从已验证的父检查点构建确定性的对照 vs 处理组消融合同（`build_ablation_spec`），输出规范 JSON 与 `spec_sha256`；严格合同校验（`verify_ablation_spec`，拒绝运行 ID/目录碰撞、父检查点与数据/协议不一致、非法预算与权重/窗口参数、摘要不匹配）；配对结果的保守提升门禁（`evaluate_ablation_gate`，`old_ppl`/`new_ppl`、`cloze_top1`、`variant_acc`、`loop_count`、`short_eos_count`）。配套[离线测试](../../tests/test_colab_ablation_plan.py) 仅用合成 ID、摘要与临时文件，不含真实 Drive ID 或私有路径。CLI 提供 `--build`、`--verify`、`--gate` 三种模式。
- [受控 T4 消融工作区执行器](ablation_runner.py) 纯标准库实现：基于 `ablation_plan.py` 合同物化对齐 `continue_classical.py` 字段的隔离 `control` / `treatment` 阶段计划（`materialize_arm_stage_plan`，映射 `repetition_weight`/`repetition_scope`/`epoch_window_shifts`/`allow_extra_window` 并保留父模型与分词器摘要）、生成绑定独立目录与 `--pilot-updates`/`--full-stage` 边界的训练命令（`build_arm_command`）、准备不可覆盖工作区与 SHA-256 清单（`prepare_ablation_workspace`）、校验防篡改与隔离边界（`verify_ablation_workspace`）。配套[离线测试](../../tests/test_colab_ablation_runner.py) 仅用合成 ID、摘要与临时文件。CLI 提供 `--prepare` 与 `--verify-workspace`。
- [受控 T4 消融编排与结果审计器](ablation_orchestrator.py) 纯标准库实现：串联 `ablation_plan.py`、`ablation_runner.py` 与 `scripts/classical_eval/ablation_bridge.py` 形成端到端离线编排（`plan_and_prepare_ablation` 生成防覆盖的 `t4-ablation-bundle-v1` 回执并绑定 `spec_sha256`/`manifest_sha256`/`bundle_sha256`；`audit_ablation_outcome` 先复验工作区完整性与双臂检查点身份防碰撞，再调用配对门禁产出 `quality_passed=false` 的 `t4-ablation-audit-v1` 裁决）。配套[离线测试](../../tests/test_colab_ablation_orchestrator.py) 仅用合成数据与临时目录。CLI 提供 `--prepare-bundle` 与 `--audit-outcome`。
- [遍末边界与消融启动前就绪检查](readiness_check.py) 纯标准库实现：提供无硬编码步数与无真实 ID 的遍末检查点边界校验（`check_epoch_boundary_readiness`，核验 `complete=true`、摘要与计数完整性、目标更新进度与活跃运行冲突）及消融工作区启动前核验（`check_ablation_preflight`，调用 `verify_ablation_workspace` 并核对父检查点一致与双臂目录/运行 ID 隔离），输出规范 `t4-readiness-report-v1` 报告。配套[离线测试](../../tests/test_colab_readiness_check.py) 仅用合成数据与临时目录。CLI 提供 `--check-epoch` 与 `--check-ablation-preflight`（就绪退出码 `0`，未就绪退出码 `2`）。
- [受控 T4 消融离线预演报告生成器](ablation_dry_run_report.py) 纯标准库实现：联合 `readiness_check.py`、`ablation_orchestrator.py` 与 `ablation_runner.py` 复验遍末边界就绪、消融启动前检查、工作区完整性与可选 `t4-ablation-bundle-v1` 回执，提取 `control` 与 `treatment` 阶段计划差异（`repetition_weight`、`repetition_scope`、`epoch_window_shifts`、`allow_extra_window`、`run_id` 及非预期分歧告警）与双臂命令，输出带 `report_sha256`、`quality_passed=false`、`offline_dry_run=true` 的规范 `t4-ablation-dry-run-report-v1` 报告及确定性 Markdown 启动清单（`render_dry_run_markdown`、`verify_dry_run_report`）。配套[离线测试](../../tests/test_colab_ablation_dry_run_report.py) 仅用合成数据与临时目录。CLI 提供 `--generate`（独占写入 `--json-out`/`--md-out`，就绪/未就绪退出码 `0`/`2`）与 `--verify-report`。
- [阶段回执与配额账本 Schema 校验器](receipt_validator.py) 纯标准库实现：校验阶段/验证回执、消融工作区清单、配额账本 JSON/JSONL 快照（含 `counts`、区间时间戳单调性及 `explicit_limit` 布尔语义与 `kind=="limit"` 一致性）、消融打包回执与公仓泄漏扫描（邮箱、本地主目录路径、Drive 风格 ID 与凭据模式，并排除标准 32/40/64 位小写十六进制摘要误报），输出带 `report_sha256` 的规范 `t4-receipt-validation-v1` 报告（退出码 `0`/`1`/`2`）。配套[离线测试](../../tests/test_colab_receipt_validator.py) 14 项通过，仅用合成/脱敏夹具。CLI 提供 `validate-receipt`、`validate-manifest`、`validate-quota-ledger`、`validate-bundle`、`leak-scan`。
- [离线消融产物确定性归档与防篡改校验器](ablation_archive.py) 纯标准库实现：将 `ablation_spec`/`manifest`/`dry_run_report`/`panel_trend`/`audit_verdict` 与附加产物确定性打包为目录或固定时间戳（`2020-01-01 00:00:00`）`.zip` 归档，附带 `archive-index.json`（`t4-ablation-archive-index-v1`）与 `SHA256SUMS`；校验模式核对 SHA-256 与字节长度、`SHA256SUMS`/索引一致性、路径穿越与重复成员及目录符号链接拒绝、声明 Schema 格式与按角色对齐的跨产物 `run_id`/`spec_sha256`/`data_identity` 一致性（`t4-ablation-archive-verify-v1`，`quality_passed=false`）。配套[离线测试](../../tests/test_colab_ablation_archive.py) 12 项通过，仅用合成数据与临时目录。CLI 提供 `pack`、`verify`、`inspect`。
- [跨运行时权重迁移溯源校验器](migration_provenance.py) 纯标准库实现：构建并校验跨运行时（如 cuDNN/CUDA/PyTorch 版本漂移）仅迁移权重的规范回执 `t4-migration-receipt-v1` 与溯源报告 `t4-migration-provenance-v1`（`quality_passed=false`），强制核验父检查点 `complete=true` 与 64 位摘要、`migration_mode=="weights_only"`、禁止携带优化器/调度器/数据流位置状态、归一化 `run_id`/`fingerprint`/`namespace` 隔离防碰撞与公仓泄漏扫描，支持独占写入 `--out` 与 `--require-runtime-drift`。配套[离线测试](../../tests/test_colab_migration_provenance.py) 18 项通过，仅用合成夹具。CLI 提供 `build-receipt` 与 `verify-migration`。
- [云端检查点盘点与保守保留规划器](checkpoint_inventory.py) 纯标准库实现：对云端检查点回执执行完整性、摘要、`run_id`/`fingerprint` 一致性、同摘要/冲突摘要重步、按步距缺口与异常体积离群审计（`t4-checkpoint-inventory-v1`，含公仓泄漏扫描），并生成纯建议性保守保留计划（`t4-checkpoint-retention-plan-v1`，`dry_run=true`、`destructive_action_taken=false`、`quality_passed=false`；默认保护第 0 步、整千里程碑、最近 `keep_latest` 个非重复完整点及手动保护步，并将未完成、重复/冲突及异常步转入 `manual_review`），支持报告防篡改校验与原子独占 `--out`。配套[离线测试](../../tests/test_colab_checkpoint_inventory.py) 21 项通过，仅用合成夹具。CLI 提供 `audit`、`plan-retention`、`verify`。
- [配额与断连事件账本校验汇总器](quota_ledger.py) 纯标准库实现：面向 JSONL 配额日志（`t4-quota-ledger-v1`）执行严格事件校验（区分 `t4_granted`/`t4_observed`/`disconnected`/`limit`/`no_attempt`/`other`，要求真实 T4 设备证据，严格隔离非限额断连与明确 `usage limits`，兼容历史省略 `explicit_limit` 字段并拒绝矛盾布尔值），核查时间戳单调与重入，汇总闭合受限观测间隔、未闭合受限记录与连续非限额断连计数（`t4-quota-summary-v1`，`fixed_reset_time_known=false`），支持原子追加写入。配套[离线测试](../../tests/test_colab_quota_ledger.py) 21 项通过，仅用合成夹具。CLI 提供 `validate`、`summarize`、`append`。

## 0.10.12 的恢复顺序

1. 确认只有一个作业，核对清单和完整分页。遇到同一更新步及尝试次数对应不同内容，先核查两份原件，保留记录。单个文件损坏可在预选前回退至完整点。
2. 使用支持 `resume_pin` 的新版训练器时，驱动按所选回执生成 `--expected-cloud-point`。该值绑定文件 ID、目录、名称、阶段、指纹、双摘要、大小和三个计数。预选后发生变化即停止。
3. 恢复进程完成下载校验和状态加载后，在输出目录写入 `restore-<摘要>.json`，输出 `DRIVE_CHECKPOINT_RESTORED`。驱动核对回执与云端原件，单独归档。首条记录应为 `migration=false`，步数、尝试次数、目标数和指纹应一致。继续检查下一份 `DRIVE_CHECKPOINT_VERIFIED` 及其实际进度。
4. 原部署没有上述新事件。旧作业沿用其锁定版本与恢复证据。切换源码需要新阶段身份及独立恢复测试。

## 私有运行参数

在 Notebook 的运行环境中配置下列值，不要提交真实 ID、凭据、部署文件或数据。清单、驱动文件和校验值应从可信的独立记录获取。

| 环境变量 | 用途 |
|---|---|
| `R4_DEPLOYMENT_ID`、`R4_DEPLOYMENT_SHA256` | 私有部署清单的 Drive 文件及摘要 |
| `R4_DRIVER_ID`、`R4_DRIVER_SHA256` | 已审核的本版驱动文件及摘要 |
| `R4_PARENT_FOLDER_ID` | 父阶段 Drive 检查点目录 |

清单需包含固定的 `source_revision`、`source_files`、`parent`、`data_archive`、`fragment_patch`、`data_files`、`arm_folders` 和 `folder_id`。启动器将校验值与父目录传给驱动。原启动记录、运行时、工作目录或权重身份有冲突时，先核对状态，不能直接删除锁或启动记录。

两组试验先核对 GPU 恢复和第 68 步试训结果，再在相同验证口径下比较重复、早停和损失。续训中按 100 步或 180 秒的设置保存。仅在校验本地及 Drive 内容、保存位置、训练身份后清理较早的 Colab 临时文件，保留最近三份。Drive 原件不在清理范围内。完整评估与训练日志分开记录，阶段完成不会自动认定质量合格。

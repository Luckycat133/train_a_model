# 更新日志

本项目遵循[语义化版本](https://semver.org/lang/zh-CN/)规范。

## Unreleased

- Snapshot synced to `refactor/audit-20261220` (`f4d2be9` — resolve validator lint errors, sync docs, and harden config; supersedes the earlier `b7bea72`, `85d0dd1`, and `74f0c7a` notes, as of 2026-12-23).
- Documented contract boundaries for `src/training/sft_trainer.py:175` (`SFTTrainer.__init__` single-process CPU guard), `src/evaluation/base_evaluator.py:286` (`BaseEvaluator._evaluate` abstract hook), and `src/data/base_dataset.py:123` (`BaseDataset._process_single_item` abstract hook).
- Harden `CheckpointManager.restore_training_state` to raise `RuntimeError` on optimizer/scheduler state restoration failure, ignore transient dotfiles and `*.tmp` artifacts during manifest validation, and sample head/tail/strided indices in `compute_resume_fingerprint`.
- Harden `api/server.py` to reject booleans in `validate_generation_params`, deduplicate terminal SSE `done` frames in `generate_stream_endpoint`, and wrap streaming inference in `iter_sse_events` with sanitized SSE error frames.
- Remove import-time `download.log` file handler in `scripts/download_data.py`, harden `_resolve_output_path` and atomic temp-file writes, return a boolean status from `_save_checkpoint`, and reject trailing-slash URLs in `download_multiple`.
- Sort discovered `**/*.jsonl` directory inputs in `src/dataset.py` for deterministic ordering, harden `compute_resume_fingerprint` in `src/training/runtime.py` with `blake2b` sample hashing and non-list/mapping dataset fallbacks, and verify `--model_save_dir` output directory creation in `.github/workflows/ci.yml`.
- Harden `src/trainer.py` `evaluate_model` batch accounting (track `evaluated_batches` and `skipped_batches`, return `inf` when all batches are skipped), add `expected_fingerprint` and `restore_rng` guards to `CheckpointManager.load` in `src/training/checkpoint_manager.py`, and read `model_config` architecture metadata when loading checkpoints in `scripts/quantize_model.py`.
- Convert `scripts/prepare_data.py` Unicode regex to a raw string literal, update `tokenizer.py` archive-status docstring, add `__all__` in `processor.py`, and clear Ruff lint checks across owned scripts/tests.
- Add `ruff.toml` (`ruff==0.9.10` in CI baseline) with `refactor/*` push trigger and concurrency cancellation; fix `tests/tokenizer.py` undefined/shadowed names, remove unused variables across legacy test scripts, and sync relative documentation links.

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

# 更新日志

本项目遵循[语义化版本](https://semver.org/lang/zh-CN/)规范。

> `v0.1` 时代（`0.1.0` 至 `0.10.38`）的全部完整变更记录与源码已永久归档于 [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1) 分支及 [`inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1) 发布页。

## [0.2.0-dev] - 2026-12-29

- **主目录全面切换至 Inkcat 0.2（灵猫墨韵 0.2）**：将历史 `v0.1` 古文 126M 单语训练代码完整归档至 `archive/v0.1` 分支并清理主目录旧文件，主仓库切换到面向 **多语言、识图、工具调用、推理与 Agent** 的全新模块化结构（包名 `inkcat`，保留 `lingmao` 命令别名）。
- **新增纯标准库 `src/inkcat/` 核心架构（10 个模块，Python 3.9+ 零外部依赖）**：
  - `config.py`：提供 `inkcat-0.2-nano`/`mini`/`base`/`pro` 多档 GQA+SwiGLU+RoPE 模型预设、`m5p-64g`（Mac mini M5P 64G）/`m2u-192g`（Mac Studio M2U 192G）/`colab-t4-16g`/`cpu-dev` 硬件画像与 BF16/LoRA 解析内存估算器。
  - `chat_template.py`：统一 14 项特殊控制 Token（思考、识图、工具调用与工具返回）渲染与容错解析。
  - `vision.py`：AnyRes 动态高分辨率切片与 2×2 空间合并视觉 Token 预算规划器。
  - `tools.py`：严格 JSON Schema 参数校验工具注册表与异常隔离执行器。
  - `reasoning.py`：`<|think|>` 轨迹解析与 4 类确定性 RLVR/GRPO 校验器。
  - `agent.py`：步数受控的多轮 `think → tool_call → tool_response → answer` Agent 闭环与 JSONL 轨迹导出。
  - `data.py` 与 `training.py`：五域（`classical`/`multilingual`/`vision`/`tool_use`/`reasoning_agent`）数据集审计、五阶段训练规划与检查点 SHA-256 清单生成器（恒保 `quality_passed=false`）。
  - `cli.py`：提供 `inkcat doctor`、`plan`、`vision-plan`、`audit-data` 与亚毫秒级 `agent-demo` 端到端演练命令。
- **测试与 CI 焕新**：新增 59 项纯标准库回归测试（[tests/](tests/)）与精简快速的 Python 3.9/3.11/3.12 全矩阵 CI 门禁（[.github/workflows/ci.yml](.github/workflows/ci.yml)）。

## [inkcat-v0.1] - 2026-12-29（归档发布 · 基于 `v0.10.38`）

- 正式将 Stage R5 第二遍完结终局检查点（126M 参数，第 18,312 步，150,006,264 训练目标，旧域 PPL `45.8249` / 新域 `250.5355`，`han_local` 抑制后 5 题 `rep8=0.0000`、`rep4≈1.20%`）打包为 `灵猫墨韵 0.1（Inkcat 0.1）` 发布至 [GitHub Release `inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)（含 265 MB FP16 推理权重 `inkcat-0.1-126m-fp16.pt`、16,539 词表 `tokenizer.json`、`model_config.json`、`MODEL_CARD.md` 与 `SHA256SUMS`），并将完整 `v0.1` 代码库归档于 `archive/v0.1` 分支。

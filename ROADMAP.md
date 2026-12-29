# 灵猫墨韵 0.2（Inkcat 0.2）扩展路线图

> `v0.1`（126M 纯古文从零预训练）已全量归档于 [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1) 并发布检查点 [`inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)。本文档规划 `Inkcat 0.2` 从核心契约到 Apple Silicon 统一内存训练的五阶段演进路线。

## 算力策略

- **不再耗尽免费 Colab T4 额度**：日常开发、合约测试与小规模验证保持纯离线/零费用推进；大吞吐持续训练留待切换到本地 Apple Silicon 统一内存设备执行。
- **目标训练硬件**：
  - **Mac mini M5P 64G**（`m5p-64g`，可用预算 ~48 GB，推荐 `mlx` 后端）：适合 `inkcat-0.2-mini`（~695M）全参 BF16 预训练与 `inkcat-0.2-base`（~1.62B）LoRA/QLoRA 多模态与推理微调。
  - **Mac Studio M2U 192G**（`m2u-192g`，可用预算 ~153.6 GB，推荐 `mlx` 后端）：适合 `inkcat-0.2-base`（~1.62B）与 `inkcat-0.2-pro`（~3.97B）全参 BF16 预训练、视觉对齐、长上下文 RLVR 推理与 Agent 轨迹微调。

---

## 分阶段里程碑

### 阶段 0（已完成 · `0.2.0-dev`）：主目录切换与纯标准库核心契约
- 完成 `v0.1` 全量归档与 `inkcat-v0.1` 检查点发布。
- 落地 `src/inkcat/` 10 个零外部依赖核心模块（配置与内存规划、14 特殊 Token 模板、AnyRes 识图切片、工具 Schema 注册表、显式推理校验器、多轮 Agent 闭环、五域数据审计、五阶段训练规划与 `inkcat` CLI），59 项离线回归测试在 Python 3.9/3.11/3.12 全绿。

### 阶段 1（`0.2.1`）：多语言 + 古文统一 BPE 词表与 MLX/PyTorch Backbone
- 构建支持中文（现代+古文）、英文、日文及代码/JSON 结构的字节级 BPE 词表（65,536 词表，内嵌全部 14 项特殊控制 Token）。
- 实现共享权重的 `MLX`（Apple Silicon 主力）与 `PyTorch`（MPS/CUDA/CPU 兼容）RoPE + GQA + SwiGLU + RMSNorm 模型前向/反向与原子检查点互转。
- 将已备齐的 8,900 万字非史志纯古文语料作为 `classical` 域融入多语言预训练配比。

### 阶段 2（`0.2.2`）：识图（Vision）编码器与多模态对齐
- 接入轻量级视觉编码器（SigLIP/ViT 风格）+ 2×2 空间合并 MLP 投影器，实现 `vision.py` 的 AnyRes 动态切块与 `<|image_start|><|image_pad|><|image_end|>` 特征注入。
- 在 `vision_align` 阶段冻结主干训练投影层，再进入图文混合指令微调（含古籍书影、OCR、图表与通用图文问答）。

### 阶段 3（`0.2.3`）：工具调用（Tool Calling）与结构化输出
- 构造覆盖函数调用、多工具编排、参数纠错与拒答的多语言工具调用 SFT 数据集。
- 将 `tools.py` 严格 JSON Schema 校验器接入离线评测，量化工具选择准确率、参数合法率与容错恢复率。

### 阶段 4（`0.2.4`）：显式推理（Reasoning）与可验证强化学习（RLVR / GRPO）
- 基于 `<|think|>...</|/think|>` 格式执行推理冷启动 SFT，随后使用 `reasoning.py` 中的确定性校验器（数学、代码/计算、格律诗韵与工具调用格式）开展低内存 GRPO/RLVR 训练。

### 阶段 5（`0.2.5`）：多轮 Agent 能力与端到端评测闭环
- 结合 `agent.py` 多轮执行环采集真实工具交互与自我纠错轨迹（`AgentTrajectory` JSONL），执行 `agent_sft` 与多步环境评测。
- 在 `Mac mini M5P 64G` / `Mac Studio M2U 192G` 上产出可复现推理权重并发布 `Inkcat 0.2`。

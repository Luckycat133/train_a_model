# 灵猫墨韵（Inkcat）演进路线图

> `v0.1`（126M 纯古文基座）已封存于 [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1) 并发布 [`inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)。

## 算力与存储策略

- **0.2 阶段主力算力**：继续使用免费 **Colab Tesla T4（16 GB, `sm_75`）** 每日自动推进，榨干 T4 算子与显存效率；等 T4 算力/显存不再够用时，再切换至 **Mac mini M5P 64G** 或 **Mac Studio M2U 192G**。
- **精简存储原则**：代码只用 Git 分支与 Release 封存，不再在本地做代码/旧权重冗余备份；Google Drive 仅存放活跃训练数据与有效检查点。

---

## `Inkcat 0.2`（当前聚焦 · Colab T4 古文聊天）

### 阶段 0.2.0（已完成）：T4 算子优化、参数扩档与训练引擎
- 将参数规模从 `126M` 重新评估并调大至 **`513M`（T4 主力全参 Fused AdamW，张量预算约 7.91 GiB）** 与 **`1.07B`（T4 全参 Adafactor，张量预算约 8.19 GiB）**，并规划后续 **`2.97B` / `6.27B`** 档位。
- 落地 `kernels.py`、`model.py`、`trainer_t4.py`（Chunked CE、Fused QKV+GQA MemEff SDPA、Fused SwiGLU、Fused RMSNorm、预缓存 RoPE、Adafactor/Fused AdamW、FP16 AMP + 梯度检查点 + 古文聊天 `-100` 响应掩码 + 原子 `weights_only=True` 检查点），通过纯标准库回归 + 真实 PyTorch CPU CI 算子与梯度等价验证。

### 阶段 0.2.1（进行中 · Colab T4）：纯古文预训练与诗意域强化
- 在免费 Colab T4 上基于 `8,984 万` 非史志纯古文 token（诗词、文总集、四库别集、诗话、词话、艺藏、子部诸子/笔记）+ 冻结 R4b 语料开展 `inkcat-0.2-t4-500m`（及 `1.07B` 压测对照）预训练，验证实测 T4 吞吐（`tok/s`）与峰值显存。

### 阶段 0.2.2（`0.2` 收官目标 · Colab T4）：纯古文聊天 SFT 与对话验收
- 使用已去漏的 `48,121` 条四类古文 SFT 数据（`聊天` 11,570 + `改诗/诗话品评` 16,551 + `写诗` 10,000 + `文言写作` 10,000）执行全参 SFT。
- 达成 **`Inkcat 0.2` 交付标准**：用户以现代简体中文或文言提问时，模型能自然、流畅、富于诗意地以纯文言文对话、作诗、润色诗句与文言行文。

---

## `Inkcat 0.3+`（后续规划 · 切换 `Mac mini M5P 64G` / `Mac Studio M2U 192G`）

待 `0.2` 达成古文聊天目标且单卡 T4 不足时，按需依次开启以下扩展（对应纯标准库合约模块已预留在 `src/inkcat/`）：
1. **多语言 65k BPE 词表与 `3B`/`7B` 基座**（`MLX` 后端）
2. **识图（AnyRes Vision 编码器与多模态对齐）**（`vision.py`）
3. **工具调用（JSON Schema 强校验函数调用）**（`tools.py`）
4. **显式推理（`<|think|>` + RLVR/GRPO 可验证强化学习）**（`reasoning.py`）
5. **多轮 Agent 能力与端到端轨迹训练**（`agent.py`）

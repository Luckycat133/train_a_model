# 灵猫墨韵 0.2 | Inkcat 0.2

[简体中文](./README.md) | [English](./README_en.md) | [0.2 架构说明](./docs/architecture-0.2.md) | [v0.1 归档与权重发布](./docs/v0.1-archive.md)

[![Version](https://img.shields.io/badge/version-0.2.0--dev-10b981.svg)](./CHANGELOG.md)
[![v0.1%20Release](https://img.shields.io/badge/Inkcat%200.1-archived%20%26%20released-6366f1.svg)](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)
[![Python](https://img.shields.io/badge/python-3.9%2B-38bdf8.svg)](./pyproject.toml)
[![Core%20Deps](https://img.shields.io/badge/core%20deps-0%20external%20(pure%20stdlib)-f59e0b.svg)](./pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b.svg)](./LICENSE)

**灵猫墨韵 0.2（Inkcat 0.2）** 是从 `v0.1` 纯古文 126M 从零预训练阶段全面跃迁的新一代多模态通用基座与 Agent 工程架构。主目录已切换为全新的模块化 `0.2` 代码，面向 **多语言、识图（Vision）、工具调用（Tool Calling）、显式推理（Reasoning）与 Agent 闭环**，并为后续切换至 **Apple Silicon 统一内存（Mac mini M5P 64G / Mac Studio M2U 192G）** 训练做好内存建模、后端抽象与数据契约准备。

> **寻找 v0.1 代码或权重？**
> `灵猫墨韵 0.1（Inkcat 0.1）` 126M 古文基座检查点（Stage R5 Epoch 2 完结第 18,312 步，FP16 推理权重 + 词表 + 模型卡 + `SHA256SUMS`）已正式发布于 [GitHub Release `inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)，`v0.1` 全量代码永久归档于 [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1) 分支。详见 [v0.1 归档说明](./docs/v0.1-archive.md)。

---

## 核心能力蓝图（Inkcat 0.2）

| 能力维度 | 核心模块 | 当前状态（`0.2.0-dev`） |
| --- | --- | --- |
| **多语言 + 古文基座** | `src/inkcat/config.py`, `src/inkcat/chat_template.py` | RoPE + GQA + SwiGLU + RMSNorm 多档模型预设（`nano`/`mini`/`base`/`pro`）与统一 14 项特殊 Token 契约 |
| **识图（Vision）** | `src/inkcat/vision.py` | AnyRes 动态高分辨率切片 + 2×2 空间合并视觉 Token 预算规划器 |
| **工具调用（Tools）** | `src/inkcat/tools.py` | 严格 JSON Schema 参数校验（拒绝布尔充整型）与异常隔离执行注册表 |
| **显式推理（Reasoning）** | `src/inkcat/reasoning.py` | `<\|think\|>...</\|think\|>` 解析与确定性 RLVR/GRPO 校验器（格式/精确匹配/数值容差/工具序列） |
| **Agent 闭环** | `src/inkcat/agent.py` | 多轮 `think → tool_call → tool_response → answer` 步数受控执行环与 JSONL 轨迹导出 |
| **统一数据契约** | `src/inkcat/data.py` | 覆盖 `classical` / `multilingual` / `vision` / `tool_use` / `reasoning_agent` 五域的零泄漏审计与原子清单落盘 |
| **Apple Silicon 算力规划** | `src/inkcat/training.py`, `src/inkcat/cli.py` | 针对 `Mac mini M5P 64G` 与 `Mac Studio M2U 192G` 的 BF16/LoRA 内存估算、MLX/PyTorch 后端路由与检查点清单 |

---

## 3 秒极速体验（零外部依赖，Python 3.9+）

```bash
git clone https://github.com/Luckycat133/train_a_model.git
cd train_a_model
pip install --no-deps -e .

# 1. 环境与硬件预设自检
inkcat doctor --json

# 2. 规划 Apple Silicon 训练方案（Mac mini M5P 64G / Mac Studio M2U 192G）
inkcat plan --model inkcat-0.2-mini --hardware m5p-64g --json
inkcat plan --model inkcat-0.2-base --hardware m5p-64g --lora-rank 16 --json
inkcat plan --model inkcat-0.2-pro  --hardware m2u-192g --json

# 3. 规划 1080p 图像的 AnyRes 切片与视觉 Token 预算
inkcat vision-plan --width 1920 --height 1080 --json

# 4. 运行亚毫秒级端到端 Reasoning + Tool Calling + Agent 闭环演示（~0.12 ms）
inkcat agent-demo --json
```

也可兼容使用 `lingmao` 别名，或在安装可选后端后扩展训练能力：`pip install -e ".[mlx]"` / `pip install -e ".[torch]"` / `pip install -e ".[vision]"`。

---

## Apple Silicon 统一内存训练预算参考

| 模型预设 | 估算参数量 | 目标硬件 | 模式（`seq_len=4096, mb=2`） | 估算峰值内存 | 可用预算 | 推荐后端 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `inkcat-0.2-mini` | ~695M | **Mac mini M5P 64G** | 全参 BF16 + 梯度检查点 | `~8.90 GB` | `48.0 GB` | `mlx` |
| `inkcat-0.2-base` | ~1.62B | **Mac mini M5P 64G** | BF16 LoRA (`r=16`) | `~5.09 GB` | `48.0 GB` | `mlx` |
| `inkcat-0.2-pro` | ~3.97B | **Mac Studio M2U 192G** | 全参 BF16 + 梯度检查点 | `~47.76 GB` | `153.6 GB` | `mlx` |

> 注：以上为 `inkcat plan` 基于解析公式给出的保守估算，用于架构选型与防 OOM 规划；所有离线工具恒保 `quality_passed=false`，不替代真实设备训练吞吐与端到端质量验收。

---

## 仓库结构

```text
├── src/inkcat/              # Inkcat 0.2 纯标准库核心包（10 个模块，零强制第三方依赖）
│   ├── config.py            # 模型与硬件预设（m5p-64g / m2u-192g / colab-t4-16g / cpu-dev）及内存估算
│   ├── chat_template.py     # 多语言/识图/推理/工具调用统一 14 特殊 Token 与渲染解析
│   ├── vision.py            # AnyRes 图像切片与视觉 Token 规划
│   ├── tools.py             # JSON Schema 强校验工具注册与安全执行器
│   ├── reasoning.py         # 显式思考轨迹解析与 RLVR/GRPO 校验器
│   ├── agent.py             # 多轮 Agent 循环与 JSONL 轨迹导出
│   ├── data.py              # 五域统一数据集审计与原子清单落盘
│   ├── training.py          # 五阶段训练规划与检查点 SHA-256 清单
│   └── cli.py               # `inkcat` / `lingmao` 统一 CLI
├── tests/                   # 59 项纯标准库离线回归测试（Python 3.9 / 3.11 / 3.12 全绿）
├── docs/                    # 0.2 架构说明与 v0.1 完整归档索引
├── pyproject.toml           # PEP 621 零依赖打包配置
└── .github/workflows/ci.yml # Python 3.9 / 3.11 / 3.12 自动化门禁
```

---

## 路线图与变更记录

- 详细阶段规划与算力迁移路径见 [ROADMAP.md](./ROADMAP.md) 与 [docs/architecture-0.2.md](./docs/architecture-0.2.md)。
- 历史版本与 `v0.1` 归档记录见 [CHANGELOG.md](./CHANGELOG.md) 与 [docs/v0.1-archive.md](./docs/v0.1-archive.md)。

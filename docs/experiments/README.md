# 实验使用指南

更新：2026-11-29。项目定位为 **Experimental — Preparing for Archive**。本指南区分公开 CLI、原型 trainer 和已执行的工程验收；当前结果见[实验报告](../../EXPERIMENT_REPORT.md)，验收要求见 [G0–G6](../development/VALIDATION.md)。

旧版指南中的固定加速倍数、显存节省比例、千卡线性扩展及硬件推荐没有本仓库实测依据，已移除。是否启用优化取决于对应代码路径和数值、设备验收，不应一次打开所有开关。

## 公开 CPU 训练入口

从仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python -m src.run --help
python -m src.run --quick --no_cuda
```

`--quick` 使用随仓微型数据，只验证读取、真实更新和保存流程，不下载全量语料，也不代表模型质量。输出默认进入已忽略的 `quick_runs/`。使用自己的 JSONL 与隔离输出目录：

```bash
python -m src.run --train your-data.jsonl --epochs 1 --save_dir quick_runs/custom
```

恢复时优先提供确定的 checkpoint：

```bash
python -m src.run --train your-data.jsonl --resume_from quick_runs/custom/model_epoch_1.pt --save_dir quick_runs/custom
```

已验收范围是完成 epoch 边界的恢复，不是任意 batch 的中途恢复。参数、词表及数据需与 checkpoint 匹配；不要把只加载参数的 warm start 称为精确续训。

## 实验分支与配置

| 入口 | 配置与边界 |
|---|---|
| `python -m src.run` | [argparse 参数](../../src/run.py) 和平铺 YAML；CLI 显式参数优先。支持现代模型的可选 MLA，不提供 SFT/RL 子命令。 |
| `src.training.pretrain` | 独立原型 trainer；不能以其配置示例推定公开 CLI 能识别同名参数。 |
| `SFTTrainer.from_pretrained` | 从来源明确的 checkpoint 初始化；[CPU 回归](../../tests/test_sft_cpu_smoke.py) 验证初始权重身份、response-only 损失、更新和重新加载。 |
| `src.training.rl_trainer` | DPO/GRPO 原型；类与配置存在不代表偏好对齐、PPO或模型收益已验收。 |
| [嵌套配置 schema](../../src/config/schema.py) | 与 [BaseTrainer 的 TrainingConfig](../../src/training/base_trainer.py) 是不同契约，字段不能直接互换。 |

[预训练配置](../../config/pretrain.yaml)、[SFT 配置](../../config/sft.yaml)、[RL 配置](../../config/rl.yaml) 与 [validator](../../src/config/validator.py) 保留为原型入口参考。先确认调用者实际读取哪些字段，避免将未消费的 YAML 当作已生效设置。共享常量来自 `src/config/_defaults.py`，旧文件加载入口保留各自明确的默认值。

## 可选执行策略

### 梯度检查点

模型支持 `use_checkpoint` 兼容入口与 `gradient_checkpointing` 开关。现代模型按 `gradient_checkpointing_ratio` 对最前面的 `floor(层数 × 比例)` 层重算；比例范围为 0–1。legacy encoder 仅支持整段开启/关闭（比例 1/0），不提供虚构的逐层开关。

原型 `TrainingConfig` 使用 `use_gradient_checkpointing` 与 `gradient_checkpointing_ratio`。例如在配置对象上设置：

```python
from src.training.base_trainer import TrainingConfig

config = TrainingConfig(
    use_gradient_checkpointing=True,
    gradient_checkpointing_ratio=0.5,
)
```

这仅构造原型 trainer 的配置，不会自动修改公开 CLI 或已有模型。训练时还需由对应 trainer 应用。eval 与 no-grad 路径不执行重算，现代模型的缓存解码也绕过重算。CPU 前向/梯度一致性检查不能证明 GPU 显存节省比例。

### 编译

模型遵循 PyTorch `nn.Module.compile`，不提供旧测试假定的私有 `_compiled`、`decompile()` 或额外返回模型对象。原型 `TrainingConfig` 使用 `compile_model`、`compile_mode` 和 `compile_backend`；schema 中的 `use_compile` 是另一入口的字段。

使用 CPU `eager` backend 的回归用于验证调用、输出和梯度契约，不代表 Inductor/CUDA 加速。真实后端需另外记录冷启动、稳态速度、硬件及数值差异。

### Accelerate、AMP 与设备

Accelerate 是原型 trainer 的可选依赖，公开 CLI 并不因此自动支持多卡。CPU 单进程验证、GPU 混合精度和多进程 DDP 应分别给出结果。当前 `accelerate==1.16.0` 回归使用真实 CPU 参数更新、积累和完成 epoch 的精确恢复；整仓候选为430通过、1项CUDA性能测试跳过。分母缺省为microbatch等权，显式 `loss_weight` 必须为正有限值，已有SFT `num_tokens` 可作为分母。Accelerate恢复要求带manifest的本项目epoch目录；调用方仍须保证语料身份不变，loader形状和checkpoint校验和不能识别同形状语料内容变化。GPU、多进程与手动trainer精确恢复不在此验收范围，环境和结果见实验报告。

选择 AMP、batch、上下文长度和重算策略时，先跑同一小数据的基线并测量当前设备峰值；没有实测证据时不承诺固定速度或内存收益。数据、预算与停止条件未明确时，不启动无上限训练。

## 复现记录与交付

每次运行记录源码 commit、Python/PyTorch/可选库版本、设备与精度、seed、解析后的配置、数据与 tokenizer 身份、训练/验证划分、参数更新数及输出路径。日志和文件命名以实际调用路径为准，不能仅从示例目录推定已保存。

先使用[格式化器](../data/formats.md#格式化器用法)和数据门禁保护原件，再做有界训练验证。完整离线测试命令为 `python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests test`，需完整测试依赖；[CI](../../.github/workflows/ci.yml) 区分轻量格式/词表检查与 CPU 全套。通过测试不等于发布模型：权重外发、数据许可、质量评估和历史清理各自保留独立验收。

## 相关资源

- [工程规范](../../BEST_PRACTICES.md)和[架构边界](../en/architecture.md)
- [预训练示例](../../examples/pretrain_example.py)、[SFT 示例](../../examples/sft_example.py)、[评估示例](../../examples/eval_example.py)：原型参考，不替代公开 CLI 帮助
- [快速开始参考](quickstart.md)：使用前核对实际入口和当前实验报告

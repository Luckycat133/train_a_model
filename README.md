# 灵猫墨韵 | Lingmao Moyun

> **Status: Experimental — Preparing for Archive**

古典中文语言模型训练工程实验。当前目标是保存可复现的工程经验并完成安全收尾，不再提交模型权重，也不把烟雾测试描述成模型质量证明。

数据下载器支持按分类和页数获取 Wiki 内容，按朝代和首数选择诗词。例如 `WikiDownloader(language="zh").download_by_category("唐朝", max_pages=5)` 或 `PoetryDownloader().download_song(max_poems=10)`。诗词上限为 `None` 时读取选定朝代的全部文件，为 `0` 时写入空结果并跳过抓取。

`scripts/train_usable_model.py` 支持在 CPU 上训练、加载生成的 checkpoint 并续写短文本。按轮保存的 checkpoint 含优化器状态，最佳模型保存轮次和训练损失，最终模型仅保存参数和模型配置。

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

0.9.7 修复 best-fit 数据打包的槽索引和分隔符空间计算，避免满长度文档覆盖先前文档；验证命令：`python -m pytest -q tests/test_packed_dataset_boundaries.py`。

## 数据格式化

`python -m src.data.formatters --input source.json --output formatted.jsonl` 支持 JSON 数组、对象和 JSONL 转换；`--type sentence` 按句输出，`SentenceFormatter(add_metadata=True)` 则保留原字段并新增句子列表及数量。详情见[格式化器用法](docs/data/formats.md#格式化器用法)。

所有文件格式化入口拒绝输入和输出指向同一个文件（包含软链、硬链接），请指定独立的输出文件。已有的其他输出文件会被覆盖，保留权限并继续跟随输出软链；失败不提供原子回滚，并发操作期间不要替换输入/输出路径。

`scripts/prepare_data.py` 的 `DataCleaner` 在 0.9.6 中修复 URL 字符范围和邮箱后缀误匹配，保留 `[URL]` / `[EMAIL]` 占位符及现有清洗选项。仅验证合成文本：`python -m pytest -q tests/test_prepare_data_cleaner.py`（需要 pytest、tqdm）。这不是完整 URL/邮箱校验，也不改变语料授权或模型质量验收结论。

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

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。

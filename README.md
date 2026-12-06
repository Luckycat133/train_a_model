# 灵猫墨韵 | Lingmao Moyun

> **Status: Experimental — Preparing for Archive**

古典中文语言模型训练工程实验。当前目标是保存可复现的工程经验并完成安全收尾，不再提交模型权重，也不把烟雾测试描述成模型质量证明。

数据下载器支持按分类和页数获取 Wiki 内容，按朝代和首数选择诗词。例如 `WikiDownloader(language="zh").download_by_category("唐朝", max_pages=5)` 或 `PoetryDownloader().download_song(max_poems=10)`。诗词上限为 `None` 时读取选定朝代的全部文件，为 `0` 时写入空结果并跳过抓取。

`train_usable_model.py` 支持在 CPU 上训练、加载生成的 checkpoint 并续写短文本。按轮保存的 checkpoint 含优化器状态，最佳模型保存轮次和训练损失，最终模型仅保存参数和模型配置。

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

0.10.0 新增用户授权的有界古典语料研究管线（非主 CLI 替换，v2 置顶，v1 历史保留，不提交权重和数据）：v2 语料 25 个固定来源版本，370694 条完整源文记录 / 131033789 原始字符，84757 派生段落，数据库 455451 行（含 1170 provenance_only 父记录），准入 410403 行，v2 快照 400465 条 / 75322172 字符，字符词表 16539，train 74707868 tokens；v1 语料 8 个固定来源版本，369917 条原始记录 / 117513562 字符，合并后保留 356869 条 / 70949151 字符，pack uint16 字符词表 15914，训练 69294909 tokens。四门禁 corpus_audit/cpu_resume/gpu_resume/gpu_pilot 按数据身份及收据通过；GPU 同 source tiny 无重算 FP16 精确恢复状态一致；全量训练从 300 步 checkpoint 继续 RUNNING，目标 9120 updates/74707867 targets，未完成；工程门禁通过，语言质量尚未通过。详见 [CHANGELOG.md](CHANGELOG.md) 与 [docs/data/classical-corpus.md](docs/data/classical-corpus.md)。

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

0.9.5 本地整仓离线门禁为430项通过、1项CUDA性能测试跳过。包括真实CPU的attention/cache、checkpoint重算、MoE及可选Accelerate积累/完成epoch恢复；不包含GPU、多进程或模型质量验收。Accelerate恢复要求本项目manifest，调用方仍须保证语料身份不变。复现环境与边界见[实验报告](EXPERIMENT_REPORT.md)。

- CLI 入口：[src/run.py](src/run.py)
- [公共配置常量](src/config/_defaults.py)由[包入口](src/config/__init__.py)和[旧文件入口](src/config.py)复用。按文件路径加载旧入口时，梯度检查点与编译选项沿用旧默认值。
- CLI 合约测试：[tests/test_cli_contract.py](tests/test_cli_contract.py)
- 最终结论、已知缺口和归档条件：[EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)
- 版本变更记录：[CHANGELOG.md](CHANGELOG.md)
- 文档总索引与数据/实验指南：[docs/README.md](docs/README.md) · [docs/data/README.md](docs/data/README.md) · [docs/experiments/README.md](docs/experiments/README.md) · [docs/experiments/quickstart.md](docs/experiments/quickstart.md)

## 有界古典语料研究管线（0.10.0）

本管线为用户授权的有界研究管线，非主 CLI 替换，不启动主训练入口，不提交权重和数据。v2 事实置顶，v1 历史事实保留，详见 [docs/data/classical-corpus.md](docs/data/classical-corpus.md)。

v2 语料（当前交付）：25 个固定来源版本，370694 条完整源文记录 / 131033789 原始字符，84757 派生段落；数据库 455451 行（含 1170 provenance_only 父记录），准入 410403 行，quarantine 45048 行含 1170 父记录，不可等同全部是脏数据；catalogue 候选 10148 条并非全文全获取。v2 快照 400465 条 / 75322172 字符（train 392950 / 74314918，validation 4106 / 723264，test 3409 / 283990），字符词表 16539，train 74707868 tokens；原文 + 父子段落位置溯源，Kanripo `--paragraphs` 仅隔离坏段并保持 book work_id，清洗版本族 与同 source 策略一致。

v1 语料（历史保留）：8 个固定来源版本，369917 条原始记录 / 117513562 字符；合并后保留 356869 条 / 70949151 字符；pack uint16 字符词表 15914，训练 69294909 tokens。

命令边界（`src/corpus/__main__.py` 明确：此 CLI 永不启动训练，`--db` 必填，`--out` 为目录而非 `snapshot.json`）：

```bash
python -m src.corpus --db corpus.db ingest --kind poetry --root ./corpus_root --status review
python -m src.corpus --db corpus.db catalogue --root ./corpus_root
python -m src.corpus --db corpus.db search "查询关键词" --limit 10
python -m src.corpus --db corpus.db snapshot --out ./sealed_corpus
python -m src.corpus --db corpus.db stats
```

预训练打包与训练（`scripts/pretrain_classical.py`，单 epoch，T4 native FP16；CPU 示例使用 `--tiny`）：

```bash
python scripts/pretrain_classical.py pack --corpus ./sealed_corpus
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --device cpu --tiny --max-updates 300
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --resume ./run_out/checkpoint_step_....pt
```

门禁与质量边界：`pack` 要求密封快照 `classical-training-snapshot-v1` 且分割文件 SHA-256 与清单匹配；`--full-corpus` 要求四门禁全部通过。新增 `--checkpoint-ratio` 默认 1，允许 0..1，与配置及恢复指纹绑定；本次 free T4 已通过 GPU 恢复验证并实测不同重算比例，显存充足时显式设为 0。四门禁已按数据身份及收据通过；pilot 300 updates/2457600 tokens，226.36 sec，验证 65536 targets NLL 9.839299→5.810269，生成仍重复/语义欠连贯，工程门禁通过不等于语言质量通过。全量从 300 步 checkpoint 继续，免费 Colab GPU 配额中断，实际最后观察 updates=4225/9120、tokens 34611099/74707867，未完成全量，未做最终全量验证集/测试集评估；最近固定 65536 targets 验证 4000 步 NLL 4.253155410289764；实际可靠本地恢复检查点只有 1000 步（8192000 tokens），4000 步下载 74% 失败，不能宣称恢复到 4000。Colab 提示 Cannot connect to GPU backend/usage limits，Manage sessions 无活动，不购买、不切账号、无定时任务；不推测恢复时间，不称全部古文，结果待验收，保持实验状态；不提交权重和数据。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。

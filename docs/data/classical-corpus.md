# 古典语料研究管线（0.10.0）

## 定位

本管线为用户授权的有界古典语料研究管线，属 0.10.0 新增，**非主训练 CLI 替换**。它不启动 `src.run` 主训练入口，不提交模型权重和语料数据，不把 loss 下降等同可用语言能力。保留已有归档历史定位，归档验收条件不变。

## 语料事实（2026-12-06）

- 目录候选 10148 条，并非全部下载。
- 8 个固定来源版本：369917 条原始记录 / 117513562 字符。
- 隔离 8131 条（译文 / PUA / 可疑密集校注）；361786 条准入。
- 经精确去重 + MinHash 近似去重合并后，保留 356869 条 / 70949151 字符。
- 原文 SQLite 保留；繁简中文仅用于指纹，不作为训练正文转换依据。
- 按作品 + 重复簇隔离划分 train/validation/test；单轮无放回 tail 覆盖。
- 新训练 pack：uint16 字符词表 15914；训练 69294909 tokens。

## 命令与边界

语料目录/封口操作（`src/corpus/__main__.py`：此 CLI 永不启动训练，`--db` 必填）：

```bash
python -m src.corpus --db corpus.db ingest --kind poetry --root ./corpus_root --status review
python -m src.corpus --db corpus.db catalogue --root ./corpus_root
python -m src.corpus --db corpus.db search "查询关键词" --limit 10
python -m src.corpus --db corpus.db snapshot --out ./sealed_corpus
python -m src.corpus --db corpus.db stats
```

预训练打包与训练（`scripts/pretrain_classical.py`，在仓库根目录运行，单 epoch，T4 native FP16）：

```bash
# 打包：要求已密封的 classical-training-snapshot-v1 快照，train/validation/test SHA-256 须与清单匹配
python scripts/pretrain_classical.py pack --corpus ./sealed_corpus

# 试训（单 epoch，CPU，最多 300 步；非 full-corpus 时 pilot 上限 300 步）
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --device cpu --tiny --max-updates 300

# 从检查点续训（需 fingerprint 与源/配置/数据/运行时一致；--full-corpus 要求四门禁全部为 True）
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --resume ./run_out/checkpoint_step_....pt
```

## 质量门禁与已知边界

- `pack` 要求快照字段 `snapshot == 'classical-training-snapshot-v1'`，并校验 `train/validation/test` SHA-256；不匹配则拒绝打包。
- `--full-corpus` 要求 `training_approval.json` 中 corpus_audit / cpu_resume / gpu_resume / gpu_pilot 四门禁全部为 True。
- 当前：真实 CPU 恢复 5 项测试通过；新 GPU 试训与全量训练尚未执行，四门禁未全通过；不宣称 GPU 性能或语言模型质量通过。
- 不提交 `.pt`/`.pth`/`.ckpt` 权重，不提交语料；历史权重清理须在另行授权、备份与协调后完成。

## 相关文档

安装额外语料依赖：`python -m pip install -r requirements-corpus.txt`。
核查封存快照：`python scripts/audit_classical_snapshot.py --db corpus.db --snapshot ./sealed_corpus --out ./audit.json`。

来源为 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)、[NiuTrans](https://github.com/NiuTrans/Classical-Modern) 和 [Kanripo](https://github.com/kanripo) 中已固定版本的文本。逐来源许可、revision、原文与变换记录保留在数据库和快照清单中。

近重复流程参考 [DataTrove MinHash](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py)，使用字符 n-gram，候选经精确 Jaccard ≥0.85 确认。LSH 可能漏检，不能证明没有任何近重复泄漏。本轮保守隔离会排除含有效正文的整条长文，约 40% 原始字符未进入训练快照，原文仍可复审。

封存的首版数据使用 `classical-clean-v1`。代码中的 `classical-clean-v2` 补充 HTML 注释隔离及 HTML 变换哈希记录；已核查首版获准记录没有 HTML 注释、script/style 标签，不修改封存数据。后续 v2 摄入应使用新数据库；快照拒绝混合清洗版本。

AMP 溢出会降低缩放并重试同一窗口，恢复 dropout RNG；成功后才计入 token 和学习率更新。预算到期写 `state=paused` 及停止原因；只有整遍覆盖完成才为 `complete`。输入校验与全量门禁在 `python -O` 下仍生效。全量许可还须绑定 packed 数据身份。

- [CHANGELOG.md](../../CHANGELOG.md) — 0.10.0 变更记录
- [EXPERIMENT_REPORT.md](../../EXPERIMENT_REPORT.md) — 工程证据与收尾状态
- [ROADMAP.md](../../ROADMAP.md) — 交付状态与路线图
- [README.md](../../README.md) — 主 CLI 与快速验证入口

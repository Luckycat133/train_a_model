# 古典语料研究管线（0.10.22）

## 记录间局部重出核查（0.10.22）

两篇长文可能只重合一小段。若在 24 个字中均匀替换 4 个字，最长相同片段可能只有 4 字，要求连续 5 字相同就会漏检。[局部查重工具](../../src/corpus/local_matches.py)单独比较每对记录，保留现有快照和训练配置。

`LocalMatchIndex(passages)` 接受稳定的字符串 ID 到文本的映射。每次给 `find(source)` 传一条待查文本。对两侧用相同的规则规范化，并保留与原文的坐标映射。工具在宽 192、步长 161 的重叠区块中按三字片段的出现次数筛查。每个不超过 32 字的区间都完整落在至少一个块内。

| 规则 | 条件 |
|---|---|
| `exact12` | 连续 12 个码点相同 |
| `local_edit` | 两侧片段的较长者记为 w，编辑距离记为 e。e 最多为 8，且满足 (w ≥ 24 且 5e ≤ w) 或 (w ≥ 32 且 4e ≤ w) |

局部对齐可分别在长度 24、25、30、32 处检查 4、5、6、8 次编辑的预算。较短一侧可能只有 20 字。每对记录最多给出一个满足条件的 `LocalHit`，按索引插入顺序返回。`indexed_span` 和 `source_span` 是传入字符串中从零起的左闭右开区间。命中区间可能在词中间结束，也可能有更长的重合。工具不拼接相邻记录，不做篇内或语义去重。请对照上下文决定是否保留。以下用例只演示接口，第二组刻意改字。

```python
from src.corpus.local_matches import LocalMatchIndex

# 调用方先对双端做同法规范化，并自行维护规范化坐标到原文的映射
index = LocalMatchIndex({
    "rec_a": "子曰學而時習之不亦說乎有朋自遠方來",
    "rec_b": "子曰巧言令色鮮矣仁曾子曰吾日三省吾身為人謀而不忠乎",
})

# 1) 连续 12 码点完全一致 -> exact12
hits_exact = index.find("前文略去子曰學而時習之不亦說乎有後文另起")
assert len(hits_exact) == 1
assert hits_exact[0].record_id == "rec_a"
assert hits_exact[0].rule == "exact12"

# 2) 无 12 字全同切片，但局部编辑在预算内 -> local_edit
hits_edit = index.find("旁引子曰巧言令色鮮矣仁曾子云吾日三省吾身為人計而不忠乎後略")
assert len(hits_edit) == 1
assert hits_edit[0].record_id == "rec_b"
assert hits_edit[0].rule == "local_edit"
```

## 末批余量内的额外窗口（0.10.21）

当各遍都从相同位置切窗时，靠近切口的字每遍都只能看到很短的前文。新阶段可以试用下列计划片段，让切口在不同遍移动。如果尾窗的空位不够，`allow_extra_window` 允许用末批剩下的行容纳一个额外窗口。

```json
{
  "context": 8,
  "batch": 3,
  "epochs": 3,
  "epoch_window_shifts": [0, 7, 4],
  "allow_extra_window": true
}
```

例如，28 个词元产生 27 个预测目标。原来需要 4 行，末行有 5 个空位。位移 7 时，5 行各有 1、8、8、8、2 个有效目标。三遍分别需要 4、5、4 行，每遍仍为两个微批。每个目标每遍出现一次，首尾不拼接。

- 训练只从阶段计划 JSON 读取该选项。必须是布尔值，默认关闭。开启时必须显式列出每遍的整数位移。
- 只有原本至少两行且末批未满时，位移上限才可放宽至 `context - 1`。其他情况仍以原尾窗空位为限，单行只能为零。
- 额外行会改变洗牌结果和逐次更新的有效目标数。如果两端短窗恰好单独构成一个微批，采样器会将其中一行与另一批的完整行交换。总微批数和计划更新步数不变。开启后日志含 `windows_this_epoch`。
- 更换采样器或计划需独立指纹和新的恢复证明。新版 `cpu_resume` 回执要记录 `sampler_sha256`，并在原有两份测试之外将 `tests/test_classical_windows.py`、`tests/test_classical_window_capacity.py` 纳入 `test_source_hashes`。部署时须包含四份测试，按 `runner.cpu_resume_evidence_sources()` 校验。旧回执不能沿用。

以下命令在符合上述长度、记录末尾为 EOS 的示例流上离线核查。同篇前文覆盖只衡量可见位置，不能据此推断模型质量或耗时。

```sh
python -m scripts.audit_classical_windows --train-bin "$TRAIN_BIN" --sha256 "$TRAIN_SHA" \
  --context 8 --shifts 0 7 4 --history 1 4 8 --batch 3 --allow-extra-window
```

对照 `windows_per_epoch` 与 `batches_per_epoch`。省略 `--batch` 时保留旧报告格式，此时不能传 `--allow-extra-window`。见[分窗回归](../../tests/test_classical_window_capacity.py)和[完整状态恢复回归](../../tests/test_classical_continuation_cpu.py)。

## 显式行首分篇核查（0.10.20）

[audit_sections](../../src/corpus/sections.py) 适用于原书以行首 `◎` 标明篇题的底本。请用 `path.read_bytes().decode("utf-8")` 保留原始换行。传入整份原文和独立记录的 SHA-256 小写十六进制摘要。摘要能校验内容一致性，版本和出处还需查底本。

返回的 `marked-sections-v1` 报告不含正文。坐标以解码后的 Unicode 码点为单位，从零开始，结束位置不含在内。

- `text[start0:end0]` 含题行和正文，排除末尾空白。该切片的 UTF-8 摘要为 `sha256`。原字、异体、变体选择符、段内空格和换行均保留。
- 文本起点的字节顺序标记（BOM）单列为前文，紧接的 `◎` 仍视作行首。其余行首可以是文本起点或原始 `\r`、`\n`、`\r\n` 后的位置。行内或缩进后的 `◎` 不切分。标题截止到 `title_end0`，正文从题行第一个换行符后的 `body_start0` 开始，后续空行仍在正文内。无正文时两者均为 `end0`。空题也会切开前文。无题前文含非空白字符时记为 `ordinal=0`，两个标题相关位置均为 `None`。
- `prefix`、`invalid_title`、`no_body`、`unfinished` 提示无题前文、题名或正文缺少汉字、句末可能不完整。`embedded_marker` 和 `nested_marker` 提示原文中另有 `◎`，或篇内出现 `○`、`△`，应核对层级。题行带句末标点或分号时，`suspect_title` 提醒检查题名与正文间是否丢失换行。
- `placeholder` 标出半角问号、方框、缺字符 `〓`、替换符和私用区字符。`component` 标出常见独立偏旁、部首或表意描述符，字书中的偏旁可能是原文。所有标记仅供复核，工具不猜字。即使标记为空，`training_approved` 仍为 `False`。已有清洗、快照和训练路径保持原样。

```python
import hashlib
from src.corpus.sections import audit_sections

raw = "◎甲傳\r\n昔人嘗言之。\r\n"
digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
report = audit_sections(raw, digest)
first = report["sections"][0]
assert raw[first["start0"]:first["end0"]] == "◎甲傳\r\n昔人嘗言之。"
assert report["training_approved"] is False
```

聚焦离线测试见 [test_corpus_sections.py](../../tests/test_corpus_sections.py)，可运行 `python -m pytest -q tests/test_corpus_sections.py`。

## 跨句读识别局部重复（0.10.19）

[候选生成器](../../src/corpus/repetition.py)为[续训脚本](../../scripts/continue_classical.py)的可选损失项提供负例。新计划中可设 `repetition_scope=han_local`。选择该范围需要正的 `repetition_weight`，并满足 `3 <= repetition_ngram <= context`。默认范围仍为 `all`，默认权重为零。原始字符、切窗、标签和解码方式均不变。

例如，输入“有不善，”后换行，接着写“有不”，正确的下一字是“同”。当 `repetition_ngram=3`、`repetition_window=64` 时，两处“有不”相距三个汉字，前一次紧接的“善”可作负例。若正确字就是“善”，它会从候选中剔除。若目标是逗号，整个位置跳过。

- 在位置 `t` 只读至 `x[t]`。保留原字形，跳过 `，。！？、；：,.;:!?` 和普通空格、全角空格、换行、回车、水平制表符。其他非汉字以及特殊词元 0 至 3 都清空历史，不能跨样本或篇末。原有的 `han_content` 仍按包含标点的原序列匹配。
- 回看范围按原始位置 `t - repetition_window < j <= t` 计算。在投影后的汉字序列里，先前的字与待预测字距离为 `d`。二者需要至少 `max(repetition_ngram - 1, ceil(d / 2))` 个相同的连续前字。每次出现独立核对，较近的一次未满足条件时，较远的一次仍可能满足。同位置按字去重，剔除正确字后再取平均。
- 只对目标为汉字的位置计算。候选也只能是汉字。适合做训练对照，仍可能影响正常引语和排比。候选覆盖率无法直接预测生成质量。计时须区分候选生成和完整训练。
- 范围、源码及计划参与指纹。已有检查点使用原始源码、原始计划恢复。改变策略应另建阶段和云端目录，按原流程核对权重迁移、连续与断点恢复、两域损失和固定提示生成。

离线检查可运行 `python -m pytest -q tests/test_classical_repetition_local.py tests/test_classical_repetition_scope.py`。带张量的损失、训练和恢复测试见 [test_classical_repetition.py](../../tests/test_classical_repetition.py)。

## 训练集内部段落复现审计（0.10.17）

[audit_classical_reuse.py](../../scripts/audit_classical_reuse.py) 在单份训练 JSONL 中找出整段重出和仅差一字的段落。检查只读，离线运行，用标准输出返回统计和命中坐标。脚本在临时目录索引归一化文本，不加载模型。

```bash
python scripts/audit_classical_reuse.py \
  --train ./sealed_corpus/train.jsonl \
  --train-sha256 "$TRAIN_JSONL_SHA256"
```

必须提供 `--train` 和 `--train-sha256`。摘要是文件原始字节的 64 位小写十六进制 SHA-256。每行是一个 JSON 对象，字段名不能重复。`split` 必须为 `train`，`doc_id` 是唯一非空字符串，`text` 必须含非空白字符，`clean_sha256` 对应正文 UTF-8 原字节。

比较前依次做 NFKC、筛出汉字、按可选单字表转换。报告中 `unicode_version` 和 `non_han_pattern` 记录 Unicode 版本和过滤范围，其中保留 〇 与汉字扩展区，排除易经卦符。需要合查繁简或异体时同时提供 `--character-map` 和 `--map-sha256`。字表每行用制表符隔开一个来源字和候选字，候选之间用空格隔开，取首个单字。忽略空行和以 `#` 开头的行。同一来源字只能出现一次。省略这两个选项时只做 NFKC 和汉字筛选。

|结果字段|统计范围|
|---|---|
|`below_minimum`|少于 12 字，跳过匹配|
|`contained`|至少 12 字的整条记录在另一条记录中连续出现|
|`one_substitution`|至少 24 字的整条记录与另一条记录中的等长片段刚好相差一字，且没有完整包含命中|
|`flagged_rows`|以上两类命中行的总数。每条查询行最多计一次|

较短的记录作为查询行。两条等长时，以较晚的行作为查询行。命中可能来自同书重录、引用或底本异文。对照行也可能命中第三条记录，不能把全部命中行直接作为删除清单。结果只覆盖同一分区内的整段匹配，无法据此排除局部引用、增删字、调序、语义相似或跨集泄漏。

`--sample-limit` 控制示例数量，默认 5，设为 0 只看汇总。行号 `line`、`host_line` 从 1 开始。`start` 和 `end` 是在对照行归一化汉字串中的零起点范围，右端不含。`changed_offset` 为查询串中不同字的零起点位置，完整包含时为 `null`。不能直接把这些位置用作原文字节偏移。

## Kanripo 独立标题行隔离（0.10.16）

`--kanripo-quarantine-headings` 要求 `--kind kanripo --paragraphs`，可与 `--kanripo-page-aware` 同用。以下示例假定已在本地固定 `KR4h0001` 版本并使用独立的研究库。来源保持待审状态，命令不会启动训练。

```bash
python -m src.corpus --db ./research-headings.sqlite ingest \
  --kind kanripo --root ./KR4h0001 --status review \
  --paragraphs --kanripo-page-aware --kanripo-quarantine-headings
```

程序只识别行首一个或多个 `*` 后接空格或制表符的题行。允许末尾有一个 `¶`。含其他 `¶`、小于号或半角及全角竖线的行留待单独审核。按原文位置回放分段后，某段的所有可见字符都来自这类题行时，才写入 `kanripo_heading_only` 并隔离该段。数据库仍保留原卷、清洗文本、出处、`prepared_offsets` 与 `kanripo_heading_policy=kanripo-org-standalone-v1`。

没有星号的卷名、表格和标题后紧接正文的混合段需要另行审阅。正文中重现的同字句不会因题名同文而被排除，规则也不依据段落长短。

相同来源、记录和处理版本对应相同的文档 ID。更改隔离策略后元数据发生变化，复用已有记录会触发不可覆盖检查。建议另建库重新导入，复核后再决定训练准入。`audit` 根据父文核对题行位置、段落标识和隔离标记。`scripts/audit_classical_snapshot.py` 还会核对已收入快照的段落是否符合所记录的策略。默认摄入行为和已有快照保持不变。

## 汉字负例

0.10.15 在 `scripts/continue_classical.py` 的必填 `--plan` 中加入可选字段 `repetition_scope`。默认值 `all` 沿用原候选范围，`repetition_weight` 默认仍为零。要试验 `han_content`，计划中必须有正权重并满足 `3 <= repetition_ngram <= context`。分词器须在特殊 ID 0 到 3 以外包含单汉字。下列规则只用于可选辅助损失。

1. 用最后 N−1 个可见 token 匹配历史上已完成的 N 元组前缀。严格保留原字、标点和换行。前缀中至少有两个汉字才考虑这个位置。
2. 从回看窗口内的不同尾字中去掉特殊符号、非汉字和当前正确答案。用剩余负例数对本位置的惩罚取平均。没有负例的位置惩罚为零。交叉熵照常计算，标点仍参与预测与归一化。
3. 例如 N 为 4，历史中见过“甲，乙丙”和“甲，乙。”，当前读到“甲，乙”。若正确答案是“丁”，只将“丙”列为负例，此位置的分母为 1。若正确答案是“丙”，负例为空。当前读到“甲。乙”时，上述两处均不匹配。

只有选择 `han_content` 才会单独写入 `config['repetition_scope']`。完整计划始终参与计算阶段指纹，所以显式写入 `all` 和省略该字段也可能产生不同指纹。恢复已有阶段必须保留原始计划、数据、源码及运行环境，试验其他设置需要独立的阶段目录与标识。

[Welleck 等人的负例训练](https://arxiv.org/abs/1908.04319)和[DITTO 对句子循环的研究](https://arxiv.org/abs/2206.02369)提供了研究背景。这里的汉字筛选是本项目的实验规则。候选数量只表示可参与计算的位置和负例数量。对实际梯度和生成质量的影响仍需用同条件训练和原始续写对照验证。

## 0.10.10 实验边界

以下早期配额和训练进度为各版本当时的记录。实际 R4d 用 `a93c0f9` 训练源码在 T4 上运行过，详见[实验报告](../../EXPERIMENT_REPORT.md)。[Colab 部署脚本](../../scripts/colab_r4/README.md)和[独立 MLX 实验](../../experiments/classical_mlx/README.md)只共用经过核验的 R4 语料和字符表。两者的权重、优化器、评估窗口和进度不能互换。

## 定位

本管线为用户授权的有界古典语料研究管线，属 0.10.0 新增，**非主训练 CLI 替换**。它不启动 `src.run` 主训练入口，不提交模型权重和语料数据，不把 loss 下降等同可用语言能力。保留已有归档历史定位，归档验收条件不变。扩充后的研究数据库不替换冻结 v2 训练数据，v1/v2 历史事实保留。

## 0.10.8 重复 n-gram 辅助与阶段续训边界（2026-12-12）

本节只记录已实现的工程能力与计划边界，不记录训练结果：

- 重复 n-gram 辅助 unlikelihood 已实现（`src/corpus/repetition.py` + `tests/test_classical_repetition.py`）：默认 `repetition_weight=0.0` 关闭，开启时 `repetition_ngram`/`repetition_window` 与 weight 一并写入 stage config 并绑定到指纹（即新 stage 身份）。位置 t 时 x[t] 已可见、y[t] 为下一 token；N-gram 用当前最后 N-1 个输入 token 去匹配历史已完成的 N-gram 前缀，其历史尾 token（j<=t）作负样本；ID 0..3 的特殊 token 重置候选历史；真实 target 被排除，不惩罚古文合法复现的金标；候经过去重；ignored target（-100）不加 loss；aux 返回各位置 mean negative loss 的总和（`-log1p(-p)`，FP32 数值稳定），与 SUM CE 及 optimizer 有效 token 归约一致，weight=0 时训练数值与原交叉熵完全一致。这是本地教师强制候选启发式，不是语义判断，也不是序列级采样 unlikelihood。
- `scripts/continue_classical.py` plan 可选字段 `repetition_weight`/`repetition_ngram`/`repetition_window` 已绑定：weight=0 时 config 不携带 repetition 字段，两次 prepare 指纹相同且可精确恢复；非零设置写入 config 后指纹改变（新 stage），非法非零设置被拒绝。`plan` 保留必填 `format=classical-continuation-plan-v1`、`run_id`、`parent`（`sha256`/`fingerprint`/`model`/`tokenizer_sha256`）、`data_identity`、`admission_report_sha256`、`diagnosis`、`epochs`、`context`、`batch`、`accumulation`、`seed`、`learning_rate`、`warmup_updates`、`checkpoint_ratio`，可选 `max_validation_nll_increase`（默认 0.35）。warm start 仅迁移父模型权重，优化器/调度器/scaler/数据游标/RNG 重新初始化；同阶段中断后恢复完整状态，旧 v2 指纹和历史检查点不改写；`--resume` 与 Drive 自动发现互斥，`--revision` 可额外锁定源码 commit。`source_revision` 与 `source_hashes` 绑定到 config，新源码 revision 会改变，不能声称新源码对旧 checkpoint 指纹不变。
- 工程边界（2026-12-12）：2026-12-12 Colab 明确 usage limit，GPU 尚未启动、模型质量未验；拟在 cleaned v2（316 已处置 / 50+26 重复处理后）数据上从第 7004 步权重建立新 stage，**不得**以旧 exact-resume 标识换数据——数据身份变更须绑定新 stage 指纹与新准入。context 512 / batch 8 / accum 2 / lr 1e-5 是待 T4 实测计划，非已测显存，不得作为门禁证据。分页 EOS→LF 对照只限有原 pb 证据且连续、同 parent/source/work/split，保留行内 LF 与终 EOS，不跨排除 gap。主代理正运行重复/恢复/runtime 测试及 cleaned-v2 真实子样本 tiny CPU 训练（不是 126M GPU 成果），不编造训练结果或 pytest 通过数。

## 0.10.9 文档隔离与重复损失稀疏计算（2026-12-12）

本节只记录工程行为与计划边界，不记录训练结果；GPU 尚未启动（2026-12-12 Colab usage limit），模型质量未验。

### 文档隔离 `isolate_documents`

`scripts/continue_classical.py` plan 新增可选布尔字段 `isolate_documents`，默认 `false`：
- 置 `true` 要求父模型 `mode` 为 `modern`，否则拒绝；EOS（id 3）作为下一文档的首输入，前一 token 仍预测 EOS，LF 与未知 token 保留在上下文中不截断；模型注意力在文档内掩码与因果掩码求交。
- 训练与抽样验证走同一 `stage_logits` 策略；推理生成仍用原始采样，额外记录 `generated_tokens` 与 `ended_eos`。
- 恢复时计划、源码、数据与运行时指纹须一致：切换 `isolate_documents` 后以 `--resume` 续训会被拒绝，需显式开启新阶段；config 绑定 `attention_policy=causal-eos-start-v1`。
- 不改变冻结 v2 数据、词表或恢复指纹，不作为 GPU/质量门禁证据。

### 重复损失稀疏计算

`src/corpus/repetition.py` 的重复 n-gram 辅助 unlikelihood 采用稀疏归一化：仅对含实际候选的位置行做归一化，同位置多个可能尾部共享一个分母与一行词表；CPU 测试对照稠密计算检查损失和梯度。损失本身保持可选（`repetition_weight=0` 默认关闭，config 不携带 repetition 字段，两次 prepare 指纹相同且可精确恢复）。

## Kanripo 分页感知摄入（0.10.7）

`--kanripo-page-aware` 仅对 `ingest --kind kanripo --paragraphs` 有效，其他组合失败退出。示例使用全新的独立研究库和已有固定版本来源；命令不下载来源、不创建训练阶段：

```bash
python -m src.corpus --db ./research-page-aware.sqlite ingest \
  --kind kanripo --root ./pinned-kanripo-book --status review \
  --paragraphs --kanripo-page-aware
```

legacy 仍为默认模式，保留旧 metadata、`classical-clean-v2+kanripo-paragraph-v1` 和 v1 prepared/hash。显式模式使用 `classical-clean-v2+kanripo-paragraph-page-aware-v2`，parent 的 `metadata.source_preparation_version` 为 `kanripo-page-aware-v2`。同一已有来源不能悄悄改解析策略；已有库或快照须按其存储的 pipeline 与 metadata 重建父文及偏移，仅接受完整的两种既定 pipeline，未知前缀、非字符串或互相冲突的声明失败退出，不用仅后缀匹配或新算法猜测旧 hash。

新模式沿用既有 header、页标/行标和标题标记清理；针对分页，额外移除独立 `pb` 标记的整行及该行自身行结束符，避免移除页标后遗留双 LF 被当作段落。标题标记后的空白处理也不再吞并随后的真实空行。正文原有单 LF、真实空段、诗/公式布局和 gaiji 标记保留，不执行通用软换行拼接、不猜加标点。parent 原文保留；未移除部分的 CRLF 在 prepared 身份中保留，后续通用清洗仍按既有版本记录 CRLF/LF 归一等操作。子片偏移始终指向对应策略的 prepared parent，不能直接套到 raw 或另一版本正文；数据库与封存快照审计共用 `rebuild_kanripo_prepared` 重建，要求父子 pipeline 相同。派生记录按 record_id/pipeline 识别，不因 metadata 的父指针被删除而绕过父链校验；prepared_offsets 必须是两个非 bool 整数且满足 `0 <= start < end <= len(body)`，负数、越界或缺失偏移失败退出。

本轮只读诊断核477个 parent，覆盖 stage1 新 TRAIN 9550 条与剔原15条 primary holds 后的候选856条；实际阅读64条/16作品及前后文，未人工通读全856。9550片头与9547片尾紧邻原 `pb`，候选856片头尾亦如此，证明印刷分页来源，不等于这些边界全部语义错误。原始 `長短廣狭不¶\n<pb:…>¶\n齊然` 显示“不|齊”被拆，另有切词、跨片数值与《食經》题名落在前片而配方落在后片的归属风险。目录、诗、算题/答/术与古注仍须分辨；消除假空段不能自动解决来源准入或引文范围。

同 T4 设置的5个固定 prompt/seed 真实输出中，去 LF 的额外重复4gram占比7.57%→20.95%、8gram0.86%→12.00%；v2 本来已有短句换行，个别 prompt 也有改善。这里只是小样本退化信号，不是换行因果对照，不能声称此补丁提升生成质量。新模式模型效果 **NOT_RUN**。

只允许在未来明确的新数据快照和新阶段使用该模式。当前 source `e29dcd0b` 与 stage2 冻结输入继续保持原身份，不改旧库、快照、清洗结果、已保存检查点或指纹，不自动摄入全部 review、批准、打包或训练。即使同 parent，也不得跨被排除的实质 gap 合并；将来的额外软行合并须保留原文、offset 与变换见证，另行验证。

最终新增分页/审计用例72项。主代理最终整仓离线门禁（`tests test`）实际 **805 passed / 1既有CUDA-only skipped**，61.14秒、退出0；日志为外部实验产物 `work/v3-stage-20261211/page_aware_final_gate.log`。覆盖完整 pipeline 身份、bool/负数/越界偏移与删父指针绕审计的拒绝路径；版本契约定向另1 passed、1.46秒、退出0。这些验证 CPU 摄入/重建/兼容行为，不是模型或 GPU 质量门禁。

## 检查点恢复与网络分块（0.10.6）

`restore_latest` 仅在同运行、同指纹、服务端完整元数据核验及实际下载 SHA-256 核验通过后返回 `fresh_download_sha256_verified=true` 和实际 `downloaded_path`。阶段入口再核对收据完成标记、fingerprint、updates/attempts/tokens、路径、文件大小和 SHA，将原始下载文件硬链接为规范本地检查点后更新 `latest.json`，不重新序列化或上传同一步。既有目标必须为 SHA 一致的普通文件；软链或字节冲突直接失败。恢复目录位于输出目录内，要求本地文件系统支持硬链接，失败时停止，不虚构已保存点。

本地 `--resume`、新阶段 warm start、没有新鲜下载证明的收据仍走原初始保存屏障。初始阶段收到可处理信号，结果仍引用已有完整检查点及云端收据；下一次实际优化器更新后按最多 250 步或 300 秒在更新边界同步保存，服务端 size/MD5/complete 通过后才继续。恢复至首次新更新前不会因时间边界再上传原点。强制回收仍可能损失最后未保存间隔。

Drive Store 的 `chunk_bytes` 默认 64 MiB，接受 256 KiB..64 MiB 且必须是 256 KiB 倍数；阶段 CLI `--drive-chunk-mib` 接受整数 1..64。Google 官方要求除末块外为 [256 KiB 倍数](https://developers.google.com/workspace/drive/api/guides/manage-uploads#http---multiple-requests)；64 MiB 上限是本项目有界缓冲策略，并非 Google 硬限制。上传经官方 SDK 公开非流式 `getbytes` 接口按块读取，可重放有界字节块，避免 503 重试同一已耗尽 stream；中间 308、有限重试、预生成 ID 幂等与完整校验仍保留。哈希读取保持 8 MiB，网络块不参与学习计划，但修改过的 adapter/runner/source 仍绑定新阶段指纹和 CPU 测试证据。

本地定向回归 67 项通过，另有两个冲突文件/软链回归通过，覆盖 tiny CPU 精确恢复、故障协议替身和真实官方 SDK 本地 HTTP 308/503；最终整仓离线回归 733 passed / 1 CUDA-only skipped，80.65 秒、退出 0，保留两条已有 SyntaxWarning。这些不是实际 Google Drive 或 CUDA 证明。该补丁只用于将来新阶段，已部署 source58 阶段与旧 runner/指纹不改写；新源码的 GPU/Drive 数值门禁及网络传输实测速率仍须独立验收。

## 严格确定性（0.10.5）

新阶段在 `prepare()` 首先应用 `classical-strict-determinism-v1`：启用 `torch.use_deterministic_algorithms(True, warn_only=False)` 和确定性 cuDNN 设置。CUDA 固定 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；已有其他值不覆盖，首次应用时 CUDA 已初始化则要求新进程。已经成功配置的进程可以重复 prepare，但算法模式、warn-only、cuDNN、填充未初始化内存及精度标志漂移会拒绝继续。CPU 不要求或更改 CUDA 环境。

配置 `runtime_policy` 保存实际生效策略及 GPU/后端/精度信息，`source_hashes` 包含 `scripts/classical_runtime_policy.py`。这些内容共同进入指纹，因此旧策略阶段不能直接作为同指纹恢复；不得修改检查点指纹来绕过。父模型权重迁移仍按显式新阶段计划处理，不改旧 runner 或历史检查点。

此处记录 0.10.5 的旧回执要求，0.10.21 起还需要[采样器和分窗测试摘要](#末批余量内的额外窗口01021)。当时的 `cpu_resume` 报告除实际 `passed`、`exit_code=0` 和执行命令外，须包含 `runner.cpu_resume_evidence_sources()` 返回的 `script_sha256`、`determinism_policy`、`runtime_policy_sha256`、`test_source_hashes`。后者绑定 `tests/test_classical_runtime_policy.py` 与 `tests/test_classical_continuation_cpu.py`，部署时也须包含这两个文件。40 项策略、阶段恢复与版本契约 CPU 回归通过；新源码真实 CUDA/Drive 全状态逐 Tensor 相等仍须独立实测回执。

仅设置 `cudnn.deterministic` 不覆盖全部 CUDA 算子；严格模式会选择确定性实现或报错。参考 [PyTorch 确定性算法](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html) 和 [可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)。该策略不保证跨 PyTorch 版本、GPU 或未验证后端的位级一致，也不把 CPU 通过外推成 GPU 通过。

## 阶段续训（0.10.4）

独立入口 [continue_classical.py](../../scripts/continue_classical.py) 用于经用户授权的 continued base pretraining。冻结 v2 已完成 9120 步 / 74707867 预测目标，完整测试 PPL 56.1556；生成仍重复、语义和事实不可靠，语言质量未通过。不得再次派发同一冻结 v2 单遍并将其称为新增语料优化。

### 阶段身份与迁移

`--plan` JSON 使用 `format=classical-continuation-plan-v1`，包含唯一 `run_id`，父检查点的 `sha256`、`fingerprint`、完整 `model` 配置和 `tokenizer_sha256`，以及 `data_identity`、`admission_report_sha256`、`diagnosis`、`epochs`、`context`、`batch`、`accumulation`、`seed`、`learning_rate`、`warmup_updates` 和 `checkpoint_ratio`。保持父模型形状与冻结词表，`context` 不得超过父模型 `max_len`；该入口不扩词表、不改变模型架构。新数据身份由 train/validation/test 的源文件哈希、packed 文件哈希和词表哈希计算。

首次阶段初始化严格检查父 SHA、父指纹和模型配置，仅载入模型权重。优化器、调度器、scaler、采样器、计数和随机流重新初始化，属于显式 **warm start**。父检查点保留，不改旧指纹。新阶段配置同时绑定计划、源码 revision/文件哈希、数据、词表和 Torch/设备/精度；评估 batch 数、步数间隔、生成长度和固定评估 seed 也纳入指纹。这些身份变化需要新阶段，不能放宽严格恢复检查。GPU pilot 的执行步数上限不改变计划身份。

阶段内部恢复完整模型、优化器、调度器、scaler、Python/NumPy/CPU/CUDA RNG、epoch 与数据游标。同一 epoch 内无放回消费目标，耗尽后用 `seed + epoch` 建立下一遍的确定顺序。恢复同阶段时要求计划、源码、数据和运行时身份一致，不能用更换指纹掩盖不兼容。

### 语料与执行门禁

v3 原库新增来源保持 `review`；训练准入通过独立、可追溯清洗快照决定，不把全部待审来源改为 approved。按作品、异名/异版本和重复内容隔离后再打包，审计 OOV、缺字、目录和模板噪声，保留原文、排除理由及来源。旧 v2 完整测试只作回归，反复调参后不称新盲测；新评估集须保留 v2 未见作品。

`packed/training_approval.json` 的 `data_identity` 必须匹配计划。每个门禁在 `gates` 中为 true，并在 `evidence` 下提供 `{ "file": "packed 内相对路径.json", "sha256": "文件 SHA-256" }`；收据文件须为 JSON 且 `passed=true`。先检查 `corpus_audit`，其报告须绑定相同 `data_identity`，SHA 必须等于计划的 `admission_report_sha256`。`--full-stage` 另检查以下收据内容：

- `cpu_resume`：当前续训脚本的 `script_sha256`、非空的已执行测试 `command`、`exit_code=0`。
- `gpu_pilot` 和 `gpu_resume`：当前阶段 `fingerprint`、`data_identity`、`device=cuda`、相同 `torch_version`、`finite_loss=true` 及正整数 `updates`；`cloud_checkpoint` 须有同指纹和步数、非空 `file_id`、正整数 `bytes`、合法 SHA-256 和 `complete=true`，并声明 `fresh_download_sha256_verified=true`。这些字段应来自真实服务端校验和完整重新下载，不用本地文件存在替代。
- `gpu_resume` 另须 `full_state_restored=true`、非负 `restored_updates` 与正整数 `actual_optimizer_updates_after_restore`；两者之和必须等于报告的 `updates`，证明恢复后实际推进优化器。

入口拒绝不匹配的字段与收据哈希；调用方仍须保留并核验实际命令、日志、云端元数据及恢复证据，不能仅凭手写 `passed=true` 宣称门禁通过。旧 v2 收据不能自动批准当前新阶段。

```bash
# 使用已冻结的 stage-plan.json、已审 packed 与核验过的父检查点。
# 每个阶段使用独立的 Drive 目录和日志目录；先在同一 T4 环境验证有界 pilot。
python scripts/continue_classical.py --plan stage-plan.json --packed ./admitted/packed \
  --parent-checkpoint ./parent_v2_9120.pt --out ./stage-pilot --device cuda \
  --folder-id "$STAGE_DRIVE_FOLDER_ID" --journal-dir ./stage-journal --pilot-updates 4

# 核验 pilot 的完整云端保存、独立下载和实际恢复后，写入真实门禁收据。
# Drive 自动发现该 run/指纹最新完好点；不要同时传 --resume。
python scripts/continue_classical.py --plan stage-plan.json --packed ./admitted/packed \
  --parent-checkpoint ./parent_v2_9120.pt --out ./stage-run --device cuda \
  --folder-id "$STAGE_DRIVE_FOLDER_ID" --journal-dir ./stage-journal --full-stage
```

不使用 Drive 的有界本地测试可通过 `--resume` 显式恢复；生产续训须传 `--folder-id`、`--journal-dir` 并验证真实云端保存。`--revision` 可额外锁定源码 commit。`python scripts/continue_classical.py --help` 给出实际参数。

真实 CUDA 恢复验收入口为 `scripts/verify_classical_stage_live.py --repo REPO --packed PACKED --plan PLAN --parent-checkpoint PARENT --out PROOF_OUT --folder-id STAGE_FOLDER`。它在同一计划下比较连续 4 步与真实 Drive 保存/恢复的 2＋2 步，并从新 Store 完整下载比较全部状态；成功才生成对应 GPU 收据。独占锁、原 operation 记录与运行前云端检查拒绝重复派发。失败或中断后先检查原进程、日志和云端点，勿重复运行 driver。它必须在实际 CUDA 环境执行，源码检查不能代替其结果。

2026-12-09 本地最终离线 `tests test` 门禁为 **681 passed / 1 CUDA-only skipped**，退出 0，37.10 秒；Python 3.12 / Torch 2.15.0 / macOS。初轮发现两条旧版本断言仍固定 0.10.3，同步至 0.10.4 后重新完整运行通过。新增阶段跨 epoch、完整状态恢复、失败保存屏障、时间保存及信号边界均有真实小模型回归；这不等同于新阶段实际 GPU 或语言质量验收。

### 保存、诊断与外部调度

默认 `--save-every 250 --save-seconds 300`，允许更密集，拒绝放宽；在优化器更新边界按先到条件保存，评估或在途上传本身可能耗时。完整状态先同步提交至 Drive，只有服务端大小/MD5/`complete` 核验通过才继续更新；保存失败立即停止。恢复下载核对 SHA，坏点回退留证，旧点不删除。SIGTERM/SIGINT 在运行时仍存活时尽力补存；被强制回收后不能假设还有保存机会，记录最后观测步数、最新已核验点及未保存间隔。

固定验证窗口和五个固定 prompt/seed/采样参数记录阶段变化；默认每 500 步评估，`max_validation_nll_increase` 默认 0.35，可在计划中明确设置，超过相对本阶段初始验证 NLL 的阈值即暂停当前阶段。这是数值退化护栏，不是用户质量验收标准。完整阶段结束后另做全留出目标评估、旧 v2 回归和真实样例审查，报告重复、连贯性、风格与事实可靠性；工程门禁或较低 PPL 均不自动表示达标。

当前外部授权调度（2026-12-08 指示，覆盖下方历史停止范围）：每天北京时间 15:00 仅触发一次，先核对原作业，避免重复派发。资源可用时持续有意义的训练；阶段结束后诊断并衔接下一阶段，直至实际 Colab usage limit 或资源回收。撞限后完成保存核对、日志复盘与代码/数据策略优化，次日 15:00 续训。该调度由外部任务管理，不由训练脚本创建或删除；单阶段结束、单遍完成、质量改善或撞限均不得自动删除/停用，只有用户明确要求才停止。免费配额刷新与低负载时段不作固定保证，不购买算力或绕过限制。

新增阶段的真实 GPU 恢复、云端可取回性、吞吐、显存和语言质量结果，必须记录在该阶段实测回执中；下方 v2 与 0.10.3 的证据仅适用于各自历史版本。

## 冻结v2完整单遍结果（2026-12-08）

免费 T4 / `torch 2.14.1+cu130` 从实时最新第 8750 步完整检查点下载并校验 SHA 后，真实 GPU 续训到 9120 updates / 9120 attempts / 74707867 next-token targets，remaining windows 为 0，`state=complete`、`stop_reason=pass_complete`、`pass_complete=true`，进程退出 0。日志记录第 9000、9120 步均经保存屏障自动上传完整状态并由服务端验证为 complete。冻结训练源 `2a5d9b66def189b17970223ef8ae0517940fb307`、数据身份 `70da51b10bfd8e69f5dce3a1c6f9af325fe87b1c074f1cd0b411ff9f9bfcbbf4`、指纹 `d2fe18270f1711866e5db195d55195e2d3d66fa92f911c61263dc2d911f0568a` 以及词表、模型不变；没有混入 v3 新增 review 语料。完成的是冻结 v2 的一遍，不是全部古文覆盖。

| 完整 held-out 分区 | next-token targets | NLL | Perplexity |
|---|---:|---:|---:|
| validation | 727369 | 3.931151767105142 | 50.965644430240324 |
| test | 287398 | 4.028126151393549 | 56.155585530033086 |

评估完整消费各 packed held-out targets 一次，是 next-character prediction；与此前固定 65536 targets 的小验证区分。推理 FP16 权重严格读回及 CUDA 前向有限 logits 检查通过。五个实际生成 prompt（temperature 0.8、top-k 40、每项最多 120 新 tokens、seed 12345 + prompt index、无 BOS）有表面古文风格，但仍出现重复、语义与事实不可靠；这些数值和样例不是语言质量批准，base model 也没有因此成为指令模型。

本次只补最后 370 updates / 3027968 tokens，`elapsed_seconds=381.81588247` 包含保存、小评估和生成，不是整轮从零训练耗时；平均 optimizer attempt 0.579094363584 秒，peak allocated 7.449779987 GiB、reserved 7.828125 GiB。完整结果及日志为外部实验产物 `续训20261208/result.json`、`full_heldout_evaluation.json`、`full_train.log` 和 `运行记录.json`。

| 最终产物 | 字节数 | SHA-256 |
|---|---:|---|
| 完整第 9120 步 checkpoint | 1513318411 | `50382a1e5e20ee15f34aa99fb0550a4f7153050b07ee5edae19e75fdbf8de532` |
| FP16 推理权重 | 252009872 | `6f2a56b0bd809e1cee0aa37ed85b459622a2a2a74387e38ca864ea8530905ce3` |

完整 checkpoint 的 MD5 为 `c0f1c34f66cb36655b0491ae33761e76`。权重、完整评估、result 和日志已 Drive 保存，独立连接器元数据一致；推理导出严格读回已通过。最终完整 checkpoint 的新 Store 也在 Colab / Torch 2.14.1+cu130 从 Drive 完整重新下载 1513318411 bytes，SHA-256 匹配；`weights_only=True` CPU 解码、全部 `STATE_KEYS` 和模型浮点权重有限检查通过，sampler 严格恢复到 cursor 291828 / remaining 0，证明为 `final_checkpoint_readback.json`。此次读回没有额外执行 optimizer step，实际 8750→9120 的 GPU 优化器续训另有训练日志证明。

Mac 下载最终完整 checkpoint 遇到 rclone 项目限流，没有形成独立本地最终完整检查点；本地已完整取回并核验 252009872-byte 最终推理权重，以及 result、eval、log、config、metrics 和 readback 证明，旧第 8750 步完整本地备份保留。自动续训任务已满足停止条件并删除，当前聊天保留；这不表示仓库归档验收完成。语料和权重不进入 Git。667 passed / 1 CUDA-only skipped 和旧 CI 是先前代码门禁，不是本次重新运行；GPU 续训、全遍完成、完整 held-out 和推理检查是本次分别取得的实测证据。

## Drive 多分块上传修复（0.10.3）

2026-12-07，免费 T4（`torch 2.14.1+cu130`）从第 1000 步恢复并训练到第 1250 步，累计 10240000 tokens，观察速度约 14.5k tokens/s、峰值显存 7.45 GiB。第 1250 步首次自动上传约 1.51 GB 的完整检查点时，裸 `httplib2.Http` 将 Google 续传进度 HTTP 308 当成重定向；该进度应答没有 `Location`，因此抛出 `RedirectMissingLocation`。

保存屏障按设计停止训练进程，第 1000 步云端检查点保留，第 1250 步完整状态仍在本地临时文件。使用官方 `googleapiclient.http.build_http` 修正传输后，真实第 1250 步完整检查点（1513318411 bytes）已补传至 Drive，独立 Drive 连接器核对服务端大小与 MD5 通过；这 250 步不必重跑。

永久修复由 `scripts/drive_checkpointing.py` 的 `build_drive_service` 统一构建官方传输并设置客户端超时，`scripts/pretrain_classical_durable.py` 复用该 helper。保留 TLS 校验及普通重定向行为，不将续传的 308 当作重定向；仅改变上传适配层，不改冻结训练源码 `2a5d9b66def189b17970223ef8ae0517940fb307`、模型、数据、采样器或检查点指纹。

0.10.1 的真实 CPU 云端 tiny 检查点只有 70237 bytes，小于一个 8 MiB 分块，未覆盖中间分块的 308 应答。真实 loopback 多分块传输四项已实际通过：使用 Google SDK 和本地 HTTP 服务，非 mock、非 skip。

适配器及整套测试需先运行 `python -m pip install -r requirements-drive.txt`。该文件锁定 `google-api-python-client==2.203.0`、`google-auth-httplib2==0.4.4`、`httplib2==0.32.1`；CPU CI 安装此依赖，baseline 不安装。2026-12-07 本地整套 667 项通过、1 项 CUDA-only 跳过，退出 0，另有两条已有 `prepare_data` SyntaxWarning，命令为：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests test
```

0.10.3 修复 bundle 已真实上传并核验 MD5，真实 GPU 多分块自动保存闭环随后通过：新进程从服务端重新下载第 1250 步检查点并核验 SHA，继续到 1500 步；保存屏障自动上传 1513318411-byte 完整状态，服务端大小/MD5 核对完成并写入 `complete=true` 后，训练继续，已观察到第 1625 步。独立 Drive 连接器也核对了第 1500 步大小和 MD5。

第 1500 步检查点 SHA-256 为 `686bff9f358668fd4f62dc2bbc4013a24f05b1ac61dcc8929a8de76663e91f14`，MD5 为 `2773872afbf27cc9428d2d19da4a8e62`。本地整套软件、真实 loopback HTTP 四项、真实 GPU 自动保存闭环是分别获得的证据。该作业随后因 Colab 断开而中断，最新状态见下节；1500 步固定 65536 目标验证 NLL 为 4.782824993，不是最终完整 held-out 评估。旧的 CPU、v2 训练和语料验收历史保留如下。

### 2026-12-07 中断与可继续的云端点

以下为 2026-12-07 当日历史；该第 8750 步已于次日在真实 GPU 上恢复并完成单遍，当前结果见上文。同一 GPU 作业从 Drive 第 1250 步恢复后，最后观测到第 8850 步 / 72499099 tokens；约北京时间 17:56，Colab 弹出 `Runtime disconnected`，原因文本为 `inactivity or maximum duration`，不能断言具体是哪一项。当时没有重连或重启。

| 已确认的云端完整检查点 | 记录 |
|---|---|
| 训练进度 | 8750 步 / 71679899 tokens |
| 文件大小 | 1513318411 bytes |
| MD5 | `b55faed11aff7a59523d2db9defabf60` |
| 记录的 SHA-256 | `4222d6f02c3f0bd19574512fac5111fa1aa2e9d4edd8d016278fa593d59f1042` |

Drive 连接器与 rclone 的独立云端元数据一致；现有 rclone 的单线程重试最终独立完整下载了第 8750 步检查点，1513318411-byte 大小、MD5 和 SHA-256 均与上表完全匹配。

此前部分下载入口和首轮并发下载受限，rclone 单线程有界重试最终成功；入口受限不等于文件损坏。

本地 `torch.load(weights_only=True, map_location="cpu")` 成功，全部 `STATE_KEYS`、模型、优化器、调度器、scaler、数据游标及 RNG 字段齐全，模型全部浮点权重有限；8750 updates / 8750 attempts / 71679899 tokens 和恢复指纹一致。`sampler.load_state_dict` 严格恢复成功，cursor 为 280000，剩余 11828 个窗口，验收记录为外部实验产物 `第8750步_独立下载验证.json`。Mac reader Torch 2.15 只做读取核验，没有执行 optimizer step；实际训练环境仍为 Torch 2.14.1+cu130，当时第 8750 步的实际 GPU 优化器续训尚未验证，此前从第 1250 步真实 GPU 下载恢复并续训的证据保留。

至少最后观测的 100 步没有保存在这一点中，不能保证实际只需重跑 100 步；最后最多 250 步保存间隔及在途保存覆盖的进度仍可能重跑。下次恢复应查询同运行/同指纹的最新完好点，下载后核验 SHA，并按既有损坏点回退规则处理，不能固定回退第 1000 步。

截至该历史中断时，单遍目标 74707867 tokens 尚未完成，最终完整 held-out 评估尚未执行；二者已于 2026-12-08 完成，结果见上文。冻结 v2 数据、词表、模型、训练源码及恢复指纹未变，未混入 v3 新增语料。软件 667 passed / 1 CUDA-only skipped，退出 0；提交 `68f53bd` 的 [CI 47778000628](https://github.com/Luckycat133/train_a_model/actions/runs/47778000628) 三个 job 成功。工程门禁通过不等于语言质量通过，也不等于整轮训练完成。

## 研究数据库扩充（0.10.2）

2026-12-06 继续在免费 GPU 无法分配期间收集和整理公开古籍，未购买算力、切换账号或创建后台自动化。统一研究库与冻结 v2 快照分开，新增语料不会混入第 1000 步检查点的续训数据、词表或恢复指纹。

| 范围 | 固定全文来源版本 | 完整源文记录 | 原始字符 | 派生段落 | 数据库总行 |
|---|---:|---:|---:|---:|---:|
| 冻结 v2 来源库 | 25 | 370694 | 131033789 | 84757 | 455451 |
| 增补一批（review） | 26 | 805 | 7537226 | 29701 | 30506 |
| 增补二批（review） | 79 | 5608 | 56394711 | 289217 | 294825 |
| 统一研究库 | 130 | 377107 | 194965726 | 403675 | 780782 |

130 个全文来源版本中，原有 25 个保持 approved，新增 105 个全部保持 review。总行包含 7583 条 `provenance_only` 溯源父记录；这些父记录属于完整源文记录，不应再次加到总数中。来源版本数不等于独立作品数。目录候选仍有 10148 个条目，已取得固定全文的 KR_ID 为 128 个，不能宣称“全部古文”。两批新增共 6413 份完整源文件、63771937 原始字符。

二批从真实 KR-Catalog 题名选择 80 个此前未取得的版本，取得 79 个，范围为 KR1—KR4 的经史子集；`KR1j0001`《爾雅(正文)》远端仓库不可用，失败被保留在获取清单中。该批没有混入 KR5、KR6 或私域对话。每本保留 commit、tree、逐文件 SHA256、许可声明证据和全文父记录；CC-BY-SA-4.0 的组织声明不是逐本法律审查，目录作者/年代也不能证明现代校本已获许可。

新增工具由 `python -m src.corpus --db research.db` 调用。`research.db` 应先通过 SQLite backup 从现有库生成独立副本；`merge` 要求目标和 incoming 都是已存在的语料数据库，不负责新建空目标库：

```bash
# 在独立研究库中合并，incoming 只读；不覆盖冻结训练库
python -m src.corpus --db research.db merge --incoming additions_review.db
python -m src.corpus --db research.db audit
# 合并后重建覆盖层，再重建索引
python -m src.corpus --db research.db quality
python -m src.corpus --db research.db index
```

- `merge` 核对源/文档 schema 和身份冲突，在事务中合并并保留来源状态；重复合并不增加记录。合并使已有质量与精确索引标为 stale，需依次重建。
- `audit` 核验结构、外键、文本哈希和段落溯源关系；结构通过不等于语言质量或许可通过。
- `quality` 建立独立 `quality_annotations` 等覆盖表，不改写已有原文、清洗文本或 flags。规则保守隔离 `ZX`、`⬤` 等缺字占位和明确卷题、目录、卷尾；密集古注保留待审，不静默删括号。
- `index` 为 approved/review 的无原始问题标记、且未被质量覆盖层排除的候选建立规范化精确指纹，提供 `exact_unique_candidates` / `exact_duplicate_groups` 视图。candidate 和精确去重代表项均不等于训练批准；此全局索引没有建立全库近重复或作品级无泄漏结论。

质量覆盖层存在时，训练准入在同一 SQLite 读快照中核对覆盖层身份完整、未过期且文本哈希一致，并排除 `candidate_excluded` 行；缺少相关表、缺行、stale 或哈希变动应拒绝继续。写入数据的操作在同一事务中使派生索引/覆盖层失效。旧库完全没有覆盖层时保留原准入行为，不回写历史记录。搜索仍包含 review 和隔离原文，搜索结果不等于训练准入。扩充数据仍需语言与许可复核、作品及近重复簇隔离，再建立新的快照和训练身份；不能直接挪用冻结 v2 的门禁结论。

二批独立验收已完成逐文件固定 Git 树与内容 SHA、全部原文/清洗文本 SHA、父链偏移、SQLite quick_check/外键检查及私有备份中重摄入的逻辑幂等核验，便携 backup 与源库逻辑一致；压缩归档回读及分卷拼接 SHA 已核验。自动清洗标记为空不等于语言质量通过。

### 实库工程核验结果

注解函数快速路径已与旧实现逐项比较：5620 条真实只读样本的完整 `_annotate` 返回值零差异，`RULE_VERSION` 不变；v2 的 5000 条样本注解函数中位耗时由 2.442 秒降至 0.255 秒（约 9.58 倍），仅代表函数基准，不代表整库流程 wall time 提速。

统一库全流程已完成，退出 0：780782 行的文本 SHA、外键和段落父链偏移核验通过，质量规则覆盖层及规范化精确索引已建立。以下均为可复查的规则和索引统计，不是语言质量或许可批准。

| 指标 | 结果 |
|---|---:|
| 质量注解行 | 773199 |
| 至少含一项质量 flag 的注解行 | 28572 |
| `candidate_excluded` 行 | 19364 |
| 原 flags 为空、被本轮覆盖层新增排除的行 | 3597（旧 approved 724 + review 2873） |
| 精确索引候选行 | 685034 |
| 精确唯一组 / 重复行 | 671090 / 13944 |
| 唯一代表项清洗字符 | 115525988 |
| 其中 review 唯一代表项行 / 清洗字符 | 269535 / 40020083 |

`candidate_excluded` 与已有隔离行重叠，不能把两者相加当作新排除总数；逐项 flag 也可重叠，不能相加当作行数。质量身份为 `633231500b48a09616f76408161c05ced089aa431049e97d97392c7cee43b8ba`。本索引 `near_dedup_performed=false`，没有建立全库近重复清除或作品级无泄漏结论；全部新增 105 个来源仍为 review，review 唯一代表项也不获自动训练准入。

0.10.2 软件验收环境为 Python 3.12 / Torch 2.15，以下命令最终整套 660 项通过、1 项 CUDA-only 跳过，退出 0，包含同一 SQLite 读快照保护；软件测试不代表实库语言质量或许可审查通过。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -W error::pytest.PytestReturnNotNoneWarning tests test
```

## v2 语料事实（2026-12-06，冻结训练数据）

- 25 个固定来源版本；370694 条完整源文记录 / 131033789 原始字符，84757 派生段落。
- 数据库共 455451 行（含 1170 条 provenance_only 父记录），准入 410403 行；quarantine 45048 行含 1170 父记录，**不可等同全部是脏数据**。
- catalogue 候选 10148 条，并非全文全获取。
- v2 快照 400465 条 / 75322172 字符（train 392950 / 74314918 chars，validation 4106 / 723264，test 3409 / 283990）。
- 字符词表 16539；train 74707868 tokens。
- 原文 + 父子段落位置溯源；Kanripo `--paragraphs` 仅隔离坏段，book `work_id` 保持；清洗版本族 必须一致，同 source 策略一致。

## v1 语料事实（历史保留）

- 8 个固定来源版本；369917 条原始记录 / 117513562 字符；8131 条隔离（译文 / PUA / 可疑密集校注），361786 条准入。
- 经精确去重 + MinHash 近似去重合并后，保留 356869 条 / 70949151 字符；原文 SQLite 保留；繁简中文仅用于指纹，不作为训练正文转换依据。
- 按作品 + 重复簇隔离划分 train/validation/test；单轮无放回 tail 覆盖。
- pack uint16 字符词表 15914；训练 69294909 tokens。

## 命令与边界

语料目录/封口操作（`src/corpus/__main__.py`：此 CLI 永不启动训练，`--db` 必填，`--out` 为目录而非 `snapshot.json`）：

```bash
python -m src.corpus --db corpus.db ingest --kind poetry --root ./corpus_root --status review
python -m src.corpus --db corpus.db ingest --kind kanripo --root ./KR2a0001 --status review --paragraphs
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
python scripts/pretrain_classical.py train --packed ./sealed_corpus/packed --out ./run_out --device cpu --tiny --resume ./run_out/checkpoint_step_....pt
```

- 新增 `--checkpoint-ratio`，默认 1，允许 0..1，与配置及恢复指纹绑定；本轮 T4 已实测不同重算比例；数值和速度证据见下文。

## Drive 自动检查点（0.10.1）

使用独立[续训入口](../../scripts/pretrain_classical_durable.py)与 [Drive 保存模块](../../scripts/drive_checkpointing.py)，原训练入口、模型和采样器保持冻结版本。软件 0.10.1 不会更改训练源码 `2a5d9b66def189b17970223ef8ae0517940fb307`、数据身份、词表或恢复指纹。

每 250 步同步上传完整模型、优化器、调度器、AMP scaler、采样位置和 RNG 状态。上传采用分块续传与固定文件身份；服务端大小和 MD5 与本地一致后，才提交完成标志。保存失败抛错，训练不再继续推进；旧检查点保留，不依赖人工下载或临时盘上的 `latest.json` 确认持久保存。

恢复时查询同运行、同指纹的已完成云端记录，选择最新候选，下载后再次校验 SHA-256。最新候选损坏则记录原因并回退更早完好点。突发终止仍可能重跑最后最多 250 步及在途保存覆盖的进度，不能保证未保存进度零丢失。

真实云端验收已在用户明确授权后的 Colab `torch 2.14.1+cpu` 上通过：70237-byte 完整 tiny Transformer 检查点上传后核对服务端大小/MD5，删除本地测试文件，由新 Store 查询、下载并校验 SHA-256；2+2 步恢复与连续 4 步的模型、优化器、调度器、scaler、采样器、Python/NumPy/CPU RNG 和计数精确一致。这是实际 Drive API 调用，不是本地 fake transport。

真实第 1000 步检查点也已从原 19 分卷恢复并核对 SHA-256，再由新 Store 上传为 1513318411-byte 单文件；独立 Drive 连接器读回大小与 MD5 一致。SHA-256：`80cfd93cd4ade3bb91e1c630b6d2f1e2794a52196a9ec465ac50162312207a23`；MD5：`49b72bb94868342e1a84257d0176f62b`。它仍是第 1000 步恢复点，不是第 4225 步权重。

本地新增 16 项协议与冻结 runner 集成回归，包含上传失败停止、参数别名绕过拒绝、缓存源码混用拒绝以及 HTTP 重试 jitter 不改变训练随机流。整套 593 项通过、1 项 CUDA-only 跳过，退出 0，另有 2 条已有 SyntaxWarning。

GPU 重连仍提示 usage limits，全量续训尚未启动；新 notebook 固定训练源 `2a5d9b6`，通过 Drive API 自动恢复和每 250 步同步校验。CPU 可验证准备与云端保存步骤，GPU 门禁阻止在 CPU 上启动大模型训练。上述 CPU 验收不替代 GPU 端到端验收。没有创建后台自动化、购买算力或切换账号。

续训入口的 `--runner` 须指向冻结源码，`--runner-sha256` 须匹配原文件；`--local-out`、恢复点及保存间隔由适配器统一管理，不应在透传训练参数中再次指定。查看完整参数：`python scripts/pretrain_classical_durable.py --help`。

## 质量门禁与已知边界

- `pack` 要求快照字段 `snapshot == 'classical-training-snapshot-v1'`，并校验 `train/validation/test` SHA-256；不匹配则拒绝打包。
- `--full-corpus` 要求 `training_approval.json` 中 corpus_audit / cpu_resume / gpu_resume / gpu_pilot 四门禁全部为 True。
- 四门禁 corpus_audit / cpu_resume / gpu_resume / gpu_pilot 已按数据身份 `70da51b10bfd8e69f5dce3a1c6f9af325fe87b1c074f1cd0b411ff9f9bfcbbf4` 及最终收据通过；GPU 同 source tiny 无重算 FP16，2+2 vs 4 精确恢复，所有状态一致。
- 源码固定 `2a5d9b66def189b17970223ef8ae0517940fb307`；GitHub Actions 47614296120 三 job 成功；摄入防护版本 `ef46597` 本地回归 577 项通过、1 项 CUDA-only 跳过；Actions 47619192860 三个 job 通过。这是独立的软件侧回归，训练仍固定上述源码（GitHub Actions 47613008419 对历史提交 6eebec4 三 job 成功）。
- 不提交 `.pt`/`.pth`/`.ckpt` 权重，不提交语料；历史权重清理须在另行授权、备份与协调后完成。

## 历史实验状态（2026-12-06）

- v2 模型 125983899 参数；context 256，batch 32，accum 1，本次显存充足显式 `--checkpoint-ratio 0`（代码默认仍 1）。基准 compute 14752 tokens/s，GPU peak 7.472 GiB；对比 v2 ratio 0.5 compute 12629 tokens/s，跨数据基准不宣称严格提速。
- pilot：300 updates / 2457600 tokens，226.36 sec（含最终 save/eval/generation）；验证 65536 targets，NLL 9.839299 → 5.810269；生成仍重复、语义欠连贯，工程门禁通过不等于语言质量通过。
- 全量实验：Colab 免费 GPU 配额耗尽，最后观察到 4225/9120 步、34611099/74707867 tokens；全量未完成，未做最终完整验证集/测试集评估。第 4000 步固定 65536 目标验证 NLL 为 4.253155；4000 步检查点下载失败，可可靠恢复至第 1000 步（8192000 tokens），完整检查点和推理权重另存实验产物。
- 不提交 `.pt`/`.pth`/`.ckpt` 权重，不提交语料；历史权重清理须在另行授权、备份与协调后完成。

## 许可、清洗启发式与 LSH 漏检边界

- 来源为 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)、[NiuTrans Classical-Modern](https://github.com/NiuTrans/Classical-Modern) 和 [Kanripo](https://github.com/kanripo) 中已固定版本的文本；逐来源许可、revision、原文与变换记录保留在数据库和快照清单中。
- 摄入安全：`ingest_tree` 新增上游 Git 固定树文件归属检查，未跟踪/忽略但匹配语料模式的文件不得冒用 `repo@revision` 身份；真实 fixture 回归通过（合成 Git 提交后新增未跟踪古文文件，摄入拒绝并整体回滚）。实际封存 v2 的 25 来源 24154 个不同原文件路径全部核对在其固定上游树中，无需更换数据/重启训练。
- 增补一批记录：26 个来源全部为 review；805 条完整原文件 / 7537226 原始字符、29701 派生段落，共 30506 行。已独立备份，未进入封存 v2，后续仍需语言质量复核与跨库近重复处理；本轮统一库扩充见上文。
- 清洗为启发式规则，不能保证所有译文、版本校注或录入错误均已识别。来源许可与清洗记录须随语料保留。
- 近重复流程参考 [DataTrove MinHash](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py)（字符 n-gram，候选经精确 Jaccard ≥0.85 确认）；LSH 可能漏检，不能证明没有任何近重复泄漏。保守隔离会排除含有效正文的整条长文，约 40% 原始字符未进入训练快照，原文仍可复审。
- 封存的首版数据使用 `classical-clean-v1`；`classical-clean-v2` 补充 HTML 注释隔离及 HTML 变换哈希记录，不修改封存的 v1 数据；快照拒绝混合清洗版本。

安装语料依赖：`python -m pip install -r requirements-corpus.txt`。

核查封存快照：`python scripts/audit_classical_snapshot.py --db corpus.db --snapshot ./sealed_corpus --out ./audit.json`。

AMP 溢出会降低缩放并重试同一窗口、恢复 dropout RNG；成功后才计入 token 与学习率更新。预算结束写 `state=paused`，只有整遍覆盖完成才为 `complete`。输入校验与全量门禁在 `python -O` 下仍生效。全量许可须绑定 packed 数据身份，并关联数据核查、CPU/GPU 恢复与正式试训收据。

## 相关文档

- [CHANGELOG.md](../../CHANGELOG.md) — 0.10.3 与历史变更记录
- [EXPERIMENT_REPORT.md](../../EXPERIMENT_REPORT.md) — 工程证据与收尾状态
- [ROADMAP.md](../../ROADMAP.md) — 交付状态与路线图
- [README.md](../../README.md) — 主 CLI 与快速验证入口

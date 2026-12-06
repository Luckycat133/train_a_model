# 更新日志

本项目遵循[语义化版本](https://semver.org/lang/zh-CN/)规范。

## Unreleased

- 对齐开发 Skill 与路线图的当前维护入口，保留 2026-11-15 历史矩阵并明确其已被后续 CPU 工程证据部分替代，避免重复实现已存在的 Tokenizer、MLA 与 SFT 路径。

## [0.10.0] - 2026-12-06

### v2（当前交付，置顶）
- 有界古典语料研究管线 v2（非主 CLI 替换，不提交权重和数据）：25 个固定来源版本；370694 条完整源文记录 / 131033789 原始字符，84757 派生段落；数据库共 455451 行（含 1170 条 provenance_only 父记录），准入 410403 行，quarantine 45048 行含 1170 父记录，不可等同全部是脏数据；catalogue 候选 10148 条并非全文全获取。
- v2 快照 400465 条 / 75322172 字符（train 392950 / 74314918 chars，validation 4106 / 723264，test 3409 / 283990），字符词表 16539，train 74707868 tokens；原文 + 父子段落位置溯源，Kanripo `--paragraphs` 仅隔离坏段并保持 book work_id，清洗版本族 与同 source 策略必须一致。
- 命令边界：`src/corpus` CLI `--out` 为目录而非 `snapshot.json`；CPU 示例使用 `--tiny`；新增 `--checkpoint-ratio` 默认 1，允许 0..1，与配置及恢复指纹绑定，本轮 T4 已实测不同重算比例；数值和速度证据见下文。本次 free T4 显存充足显式 `--checkpoint-ratio 0`；对比 v2 ratio 0.5 compute 12629 tokens/s，跨数据基准不宣称严格提速。
- 质量状态：源码固定 `2a5d9b66def189b17970223ef8ae0517940fb307`；GitHub Actions 47614296120 三 job 成功；摄入防护版本 `ef46597` 本地回归 577 项通过、1 项 CUDA-only 跳过；Actions 47619192860 三个 job 通过。这是独立的软件侧回归，训练仍固定上述源码。GPU 同 source tiny 无重算 FP16，2+2 vs 4 精确恢复，所有状态一致（见最终收据）。四门禁 corpus_audit/cpu_resume/gpu_resume/gpu_pilot 按数据身份 `70da51b10bfd8e69f5dce3a1c6f9af325fe87b1c074f1cd0b411ff9f9bfcbbf4` 及收据通过。v2 模型 125983899 参数，context256 batch32 accum1 checkpoint-ratio0；基准 compute14752 tokens/s，GPU peak 7.472 GiB。pilot 300 updates / 2457600 tokens，226.36 sec（含最终 save/eval/generation），验证 65536 targets NLL 9.839299 → 5.810269，生成仍重复/语义欠连贯，工程门禁通过不等于语言质量通过。
- 摄入安全：`ingest_tree` 新增上游 Git 固定树文件归属检查，未跟踪/忽略但匹配语料模式的文件不得冒用 `repo@revision` 身份；真实 fixture 回归通过（合成 Git 提交后新增未跟踪古文文件，摄入拒绝并整体回滚）。实际封存 v2 的 25 来源 24154 个不同原文件路径全部核对在其固定上游树中，无需更换数据/重启训练。本改动只加强后续摄入，不改已验收训练版本/CI 历史。
- 全量实验：免费 Colab GPU 配额中断。实际最后观察 updates=4225/9120、tokens 34611099/74707867，未完成全量，未做最终全量验证集/测试集评估；最近固定 65536 targets 验证 4000 步 NLL 4.253155410289764；实际可靠本地恢复检查点只有 1000 步（8192000 tokens），4000 步下载 74% 失败，不能宣称恢复到 4000。Colab 提示 Cannot connect to GPU backend/usage limits，Manage sessions 无活动，不购买、不切账号、无定时任务；不推测恢复时间，结果待验收，保持实验状态。
- GitHub Actions 47613008419 对 6eebec4 三 job 成功（历史）。语料与权重由实验产物单独保存。

### v1 历史事实（保留）
- 有界古典语料研究管线 v1：目录候选 10148 条并非全部下载；8 个固定来源版本，369917 条原始记录 / 117513562 字符；8131 条隔离（译文 / PUA / 可疑密集校注），361786 条准入，经精确 + MinHash 合并后保留 356869 条 / 70949151 字符，原文 SQLite 保留；繁简仅用于指纹，按作品 + 重复簇隔离分割，单轮无放回 tail 覆盖；pack uint16 字符词表 15914，训练 69294909 tokens；`scripts/pretrain_classical.py pack` 要求已密封的 classical-training-snapshot-v1 快照，`train` 仅支持单 epoch，source/config/data/runtime 完整检查点恢复，T4 native FP16。
- 真实 CPU 恢复 5 项测试通过；新 GPU 试训与全量训练尚未执行，corpus_audit / cpu_resume / gpu_resume / gpu_pilot 四门禁未全通过，工程门禁通过，语言质量尚未通过。
- 修正 AMP 跳步漏训窗口、事务提前提交与预算结束状态混淆；HTML 清洗 v2 增加注释隔离及变换哈希，不改写封存的 v1 数据。
- 默认配置更新为 0.10.0，修正此前 0.9.7 发布记录与默认值 0.9.6 的漂移。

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

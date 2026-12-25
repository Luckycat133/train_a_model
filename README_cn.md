# My LLM Project

> **Archived / Legacy Overview**: This bilingual summary is kept for link compatibility. The canonical closeout guide, verified commands, and archive boundaries live in [README.md](./README.md) and [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md).

[Canonical README](./README.md) | [English Overview](./README_en.md)

---

## 项目概述

这是一个用于训练和开发大语言模型的项目，包含了完整的数据处理、分词、训练和评估流程。项目采用模块化设计，便于扩展和优化。

---

## 主要功能

- 数据预处理和清洗
- 自定义分词器训练
- 模型训练和优化
- 性能评估和质量控制

---

## 项目结构

```
├── changelog/       # 更新日志
├── collection/      # 数据收集
├── config/          # 配置文件
├── dataset/         # 数据集
├── docs/            # 项目文档
├── model_weights/   # 模型权重
├── processors/      # 数据处理器
└── tests/           # 测试用例
```

### 数据集收集说明

本项目数据集主要来源于公开古籍项目（如 Chinese-Poetry），包括约 5.5 万首唐诗、26 万首宋诗、2.1 万首宋词及其他古典文集。所有数据均经过 OCR 纠错、人工校对、标点和段落优化，并统一异体字处理标准。部分数据集还补全了缺失内容，新增了句法结构、词性和语义标注。数据收集和处理流程详见 [数据相关更新日志](./changelog/cn/for_data.md)。

您可以根据上述数据集来源信息，前往对应的开源仓库下载原始数据，也可以按照本项目提供的流程，自行收集和整理适合自己需求的数据集。

**在开始模型训练前，强烈建议您先运行分词器（tokenizer）相关脚本，完成分词文件的准备。**

---

## 快速开始
1. 安装依赖

   ```bash
   pip install -r requirements.txt
   ```

2. 配置环境

   请参考 [安装指南](./docs/cn/installation_guide.md) 或 [Installation Guide](./docs/en/installation_guide.md)

3. 运行分词器

   ```bash
   python scripts/tokenizer.py
   ```

4. 运行训练

   ```bash
   python -m src.run --quick --no_cuda
   ```

---

## 文档

- [项目概览](./docs/cn/DOCS_cn.md)
- [目录结构说明](./docs/README.md)
- [更新日志](./changelog/cn/)

---

## 许可证

本项目基于 MIT 许可证开源。

---

## 教育用途的大模型训练计划

本章节旨在为初学者和教育工作者提供一套系统、可复现的大语言模型训练实践方案，帮助理解和掌握大模型训练的核心流程。

### 1. 项目目标与教育意义

- 通过亲手实践数据收集、预处理、分词、模型训练与评估，全面了解大模型开发流程。
- 培养数据工程、机器学习、自然语言处理等多学科交叉能力。
- 支持课程教学、科研实验和个人能力提升。

### 2. 数据集准备与收集

1. 参考“数据集收集说明”章节，选择公开古籍项目或自定义文本数据。
2. 按照 [数据相关更新日志](./changelog/cn/for_data.md) 流程，完成 OCR 纠错、人工校对、标注等步骤。
3. 建议整理成标准化的文本格式（如每行为一句、带标签等）。

### 3. 分词器运行与数据预处理

1. 运行分词器脚本：

   ```bash
   python scripts/tokenizer.py
   ```

2. 检查输出的分词文件，确保分词效果符合预期。
3. 可根据需要自定义分词词表或扩展分词规则。

### 4. 模型训练详细流程

1. 配置训练参数（如模型结构、batch size、学习率等），可参考 `config/config.yaml`。
2. 启动训练：

   ```bash
   python -m src.run --quick --no_cuda
   ```

3. 训练过程中可观察 loss、accuracy 等指标，及时调整参数。
4. 支持断点续训和多轮实验。

### 5. 评估与优化方法

1. 使用内置评估脚本或自定义评测集，定期评估模型性能。
2. 分析模型输出，针对性优化数据、模型结构或训练策略。
3. 记录实验日志，便于复现和对比不同方案。

### 6. 复现与扩展建议

- 建议每一步操作均保留脚本和配置，方便他人复现。
- 可尝试不同分词方法、模型结构或数据增强技术，探索最佳实践。
- 鼓励将实验结果整理成报告或教学案例，促进交流与分享。

如需进一步指导，请查阅项目文档或在 Issues 区提问。祝学习愉快！

# Lingmao Moyun (灵猫墨韵)

> **Archived / Legacy Overview**: This bilingual summary is kept for link compatibility. The canonical closeout guide, verified commands, and archive boundaries live in [README.md](./README.md) and [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md).

[English Overview](./README_en.md) | [Canonical README](./README.md)

[![Version](https://img.shields.io/badge/version-0.10.38-10b981.svg)](./CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.9%2B-38bdf8.svg)](./pyproject.toml)
[![Ops%2FEval%20Deps](https://img.shields.io/badge/ops%20%26%20eval%20deps-0%20external%20(pure%20stdlib)-f59e0b.svg)](./pyproject.toml)
[![Offline%20Tests](https://img.shields.io/badge/offline%20tests-1%2C750%2B%20passing-10b981.svg)](./tests/)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b.svg)](./LICENSE)

**From-scratch 126M Classical Chinese LLM pretraining platform paired with a zero-dependency, millisecond-fast reproducible ops, dual-domain evaluation, and interactive HTML5 dashboard toolkit.**

- **Blazing Fast & Zero-Friction**: The entire ops, quota-audit, cross-runtime provenance, dual-domain evaluation, and interactive HTML5 dashboard stack uses **pure Python 3.9+ stdlib only** (`0` external dependencies). Run `lingmao demo` to execute all 6 stages and render offline `dashboard.html` + `sample_report.html` in **~5 ms**.
- **Battle-Tested on Free Colab T4**: Designed for real-world interruptible single-GPU pretraining — strict deterministic resume proofs, cuDNN runtime-drift isolation, non-limit disconnect vs. explicit usage-limit accounting, and controlled repetition-unlikelihood ablation (`-48.5% rep4`).
- **Scientifically Honest Guardrails**: Never markets smoke tests or raw PPL as final generation quality. Every evaluation tool enforces `quality_passed: false` and marks cross-runtime comparisons as `cross_runtime_reference: true`.

---

## Demo Showcase (18s: 4.4 ms CLI Pipeline + Zero-CDN Interactive Dashboard)

![Lingmao Moyun Demo Showcase](./docs/assets/demo_showcase.gif)

> Full 1080p MP4: [docs/assets/demo_showcase.mp4](./docs/assets/demo_showcase.mp4) · Live Offline Sample Dashboard: [docs/assets/sample_dashboard.html](./docs/assets/sample_dashboard.html) (zero network requests).

---

## 3-Second Quickstart (No GPU, No PyTorch Required for Ops & Eval)

```bash
git clone https://github.com/Luckycat133/train_a_model.git
cd train_a_model
# Recommended inside a virtualenv (or run directly without installing via python3 -m scripts.classical_ops)
pip install -e . --no-deps

# 1. Instant environment check & full 24-command catalog (<100 ms)
lingmao doctor
lingmao list

# 2. Full 6-stage offline pipeline + interactive HTML dashboard & sample diff (~5 ms; pass --open to launch in browser)
lingmao demo --out-dir ./demo_out

# 3. Inspect Classical Chinese continuations with repetition highlighting & side-by-side HTML diffs
lingmao samples --help

# 4. Build & verify a tamper-evident stage/epoch closeout bundle (SHA256SUMS + report + dashboard)
lingmao closeout --help

# 5. Curate non-chronicle Classical Chinese literary corpora & build SFT seeds
lingmao curate --help
```

Or run without installing: `python3 -m scripts.classical_ops demo --out-dir ./demo_out`.
For full PyTorch training dependencies: `pip install -e ".[train]"`.

---

## Real 126M Classical Chinese Pretraining Highlights (Free Colab T4)

- **Controlled Repetition Ablation (200-step 126M T4)**: `han_local` (`repetition_weight=0.1`) reduced 4-gram repetition `rep4` from `1.183%` to **`0.610%` (-48.5%)** without harming dual-domain PPL.
- **Stage R5 Epoch 2 Complete Dual-Domain Convergence (`18,312 / 18,312` steps, 0 `stage_trajectory` alerts, cross-runtime `cuDNN 92900 -> 92400` advisory reference)**:

| Milestone | Old-Domain PPL (727,369) | New-Domain PPL (60,847) | Delta vs. Frozen Parent (`46.8950 / 250.8551`) | Highlight |
| --- | ---: | ---: | --- | --- |
| R5 step `200` | `46.9689` | `252.8597` | `+0.0739 / +2.0046` | Winning `han_local` ablation start |
| R5 step `6,000` | `46.3106` | `250.8497` | `-0.5844 / -0.0054` | First dual-domain surpass of parent reference |
| R5 step `7,000` | `46.2440` | **`249.3818`** | `-0.6510 / -1.4733` | First break below `250.0` (best new-domain PPL) |
| R5 step `13,056` | `45.9465` | `249.8305` | `-0.9485 / -1.0246` | First break below `46.0` + Epoch 2 return below `250.0` |
| R5 step `17,056` | `45.8473` | `249.8719` | `-1.0477 / -0.9832` | Late-epoch return below `250.0` |
| R5 step `18,056` | **`45.8249`** | `250.5355` | **`-1.0701 / -0.3196`** | All-time best old-domain PPL (Epoch 2 finished at `18,312`, `rep8=0.0000`, `rep4≈1.20%`) |

---

## Project Overview

This repository provides modular data cleaning, custom tokenization, PyTorch from-scratch training, and pure-stdlib evaluation/ops automation.

---

## Key Features

- Data preprocessing and cleaning
- Custom tokenizer training
- Model training and optimization
- Zero-dependency ops, dual-domain evaluation, and interactive HTML5 dashboarding

---

## Project Structure

```
├── changelog/       # Change logs
├── collection/      # Data collection
├── config/          # Configuration files
├── dataset/         # Datasets
├── docs/            # Project documentation
├── model_weights/   # Model weights
├── processors/      # Data processors
└── tests/           # Test cases
```

### Dataset Collection Instructions

The dataset for this project mainly comes from public ancient book projects (such as Chinese-Poetry), including about 55,000 Tang poems, 260,000 Song poems, 21,000 Song lyrics, and other classical collections. All data has undergone OCR error correction, manual proofreading, punctuation and paragraph optimization, and unified variant character processing standards. Some datasets have also been supplemented with missing content, added syntactic structure, part-of-speech, and semantic annotations. For details on data collection and processing, see [Data-related Changelog](./changelog/en/for_data.md).

You can download the original data from the corresponding open-source repositories based on the dataset source information above, or you can collect and organize datasets suitable for your needs according to the process provided by this project.

**Before starting model training, it is strongly recommended to run the tokenizer-related scripts to prepare the tokenized files.**

---

## Quick Start

1. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

2. Setup environment

   Refer to [Installation Guide](./docs/en/installation_guide.md) or [安装指南](./docs/cn/installation_guide.md)

3. Run the tokenizer

   ```bash
   python scripts/tokenizer.py
   ```

4. Run training

   ```bash
   python -m src.run --quick --no_cuda
   ```

---

## Documentation

- [Roadmap & Status](./ROADMAP.md)
- [Experiment Report](./EXPERIMENT_REPORT.md)
- [Classical Eval Guide](./scripts/classical_eval/README.md)
- [Colab R4/R5 Ops Guide](./scripts/colab_r4/README.md)
- [Directory Structure](./docs/README.md)
- [Change Log](./CHANGELOG.md)

---

## License

This project is open source under the [Apache-2.0 License](./LICENSE).

---

## Educational LLM Training Plan

This section provides a systematic and reproducible large language model (LLM) training plan for beginners and educators, helping to understand and master the core workflow of LLM development.

### 1. Project Goals and Educational Value

- Practice the full process of data collection, preprocessing, tokenization, model training, and evaluation.
- Develop interdisciplinary skills in data engineering, machine learning, and natural language processing.
- Support classroom teaching, research experiments, and personal skill improvement.

### 2. Dataset Preparation and Collection

1. Refer to the "Dataset Collection Instructions" section to select public ancient book projects or your own text data.
2. Follow the [Data-related Changelog](./changelog/en/for_data.md) for OCR correction, manual proofreading, annotation, etc.
3. It is recommended to organize data in a standardized text format (e.g., one sentence per line, with labels if needed).

### 3. Tokenizer Execution and Data Preprocessing

1. Run the tokenizer script:

   ```bash
   python scripts/tokenizer.py
   ```

2. Check the output tokenized files to ensure the results meet expectations.
3. Customize the vocabulary or extend tokenization rules as needed.

### 4. Detailed Model Training Process

1. Configure training parameters (such as model architecture, batch size, learning rate, etc.), see `config/config.yaml` for reference.
2. Start training:

   ```bash
   python -m src.run --quick --no_cuda
   ```

3. Monitor metrics like loss and accuracy during training and adjust parameters as needed.
4. Supports checkpointing and multiple rounds of experiments.

### 5. Evaluation and Optimization Methods

1. Use built-in evaluation scripts or custom test sets to regularly assess model performance.
2. Analyze model outputs and optimize data, model structure, or training strategies accordingly.
3. Record experiment logs for reproducibility and comparison.

### 6. Reproducibility and Extension Suggestions

- Keep scripts and configurations for each step to facilitate reproducibility.
- Try different tokenization methods, model architectures, or data augmentation techniques to explore best practices.
- Summarize experiment results into reports or teaching cases to promote sharing and communication.

For further guidance, please refer to the project documentation or raise questions in the Issues section. Happy learning!
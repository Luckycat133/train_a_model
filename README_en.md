# Inkcat 0.2 (灵猫墨韵 0.2)

[English](./README_en.md) | [简体中文](./README.md) | [0.2 Architecture](./docs/architecture-0.2.md) | [v0.1 Archive](./docs/v0.1-archive.md)

[![Version](https://img.shields.io/badge/version-0.2.0--dev-10b981.svg)](./CHANGELOG.md)
[![v0.1%20Release](https://img.shields.io/badge/Inkcat%200.1-archived%20%26%20released-6366f1.svg)](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1)
[![Python](https://img.shields.io/badge/python-3.9%2B-38bdf8.svg)](./pyproject.toml)
[![Core%20Deps](https://img.shields.io/badge/core%20deps-0%20external%20(pure%20stdlib)-f59e0b.svg)](./pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b.svg)](./LICENSE)

**Inkcat 0.2** is the next-generation modular foundation transitioning from the archived `v0.1` 126M Classical Chinese base checkpoint toward **multilingual understanding, vision, tool calling, explicit reasoning, and multi-turn agentic workflows**, engineered for unified-memory Apple Silicon training (**Mac mini M5P 64G** and **Mac Studio M2U 192G**) alongside CUDA/CPU backends.

> **Looking for Inkcat 0.1 (`灵猫墨韵 0.1`)?**
> The completed 126M Classical Chinese Stage R5 Epoch 2 checkpoint (step `18,312`, FP16 weights + tokenizer + model card + `SHA256SUMS`) is published at [GitHub Release `inkcat-v0.1`](https://github.com/Luckycat133/train_a_model/releases/tag/inkcat-v0.1), and the full `v0.1` codebase is preserved on branch [`archive/v0.1`](https://github.com/Luckycat133/train_a_model/tree/archive/v0.1). See [docs/v0.1-archive.md](./docs/v0.1-archive.md).

## 3-Second Quickstart (Zero External Dependencies, Python 3.9+)

```bash
git clone https://github.com/Luckycat133/train_a_model.git
cd train_a_model
pip install --no-deps -e .

inkcat doctor --json
inkcat plan --model inkcat-0.2-mini --hardware m5p-64g --json
inkcat plan --model inkcat-0.2-pro  --hardware m2u-192g --json
inkcat vision-plan --width 1920 --height 1080 --json
inkcat agent-demo --json
```

Optional training extras: `pip install -e ".[mlx]"`, `pip install -e ".[torch]"`, `pip install -e ".[vision]"`.

## Key Modules (`src/inkcat/`)

- `config.py`: RoPE/GQA/SwiGLU/RMSNorm presets (`nano` ~152M, `mini` ~695M, `base` ~1.62B, `pro` ~3.97B), Apple Silicon & T4 hardware profiles (`m5p-64g`, `m2u-192g`, `colab-t4-16g`, `cpu-dev`), and strict analytical training-memory estimation.
- `chat_template.py`: Unified 14-token multimodal/reasoning/tool chat contract and resilient turn parser.
- `vision.py`: Deterministic AnyRes tiling & merged visual-token budget planner.
- `tools.py`: Strict JSON-schema tool registry (rejects booleans for numeric/integer params) and exception-safe execution wrapper.
- `reasoning.py`: `<|think|>` trace extraction and deterministic RLVR/GRPO verifiers (`FormatVerifier`, `ExactMatchVerifier`, `NumericToleranceVerifier`, `ToolCallVerifier`).
- `agent.py`: Bounded multi-turn `think -> tool_call -> tool_response -> answer` loop with JSONL trajectory export.
- `data.py`: Unified 5-domain (`classical`, `multilingual`, `vision`, `tool_use`, `reasoning_agent`) dataset validator and atomic SHA-256 auditor (`quality_passed=false`).
- `training.py` & `cli.py`: 5-stage training planner, checkpoint manifest builder, and pure-stdlib `inkcat` CLI.

See [ROADMAP.md](./ROADMAP.md), [docs/architecture-0.2.md](./docs/architecture-0.2.md), and [CHANGELOG.md](./CHANGELOG.md).

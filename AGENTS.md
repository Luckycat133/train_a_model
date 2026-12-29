# Agent Entry — Inkcat 0.2 (`train_a_model`)

Read [README.md](README.md), [ROADMAP.md](ROADMAP.md), and [docs/architecture-0.2.md](docs/architecture-0.2.md) before substantive work.

## Active Direction (`Inkcat 0.2` / `0.2.0-dev`)

- **v0.1 Frozen Archive**: `灵猫墨韵 0.1 (Inkcat 0.1)` is released at tag `inkcat-v0.1` and frozen on branch `archive/v0.1`. Do not overwrite or rewrite `archive/v0.1` or `inkcat-v0.1`.
- **0.2 Active Goal**: Achieve fluent, poetic **Classical Chinese Chat** (`文言聊天 / 写诗 / 改诗 / 文言写作`) with scaled-up models (**`inkcat-0.2-t4-500m` ~513M** primary, **`inkcat-0.2-t4-1b` ~1.07B** Adafactor tier) and lossless Tesla T4 (`sm_75`) operator optimizations.
- **0.3+ Future Roadmap**: Multilingual, vision (`识图`), tool calling (`工具调用`), reasoning (`推理`), and agent (`agent`) remain clean future extension tracks (`vision.py`, `tools.py`, `reasoning.py`, `agent.py`).
- **Compute & Storage Policy**:
  - Continue training on **free Colab Tesla T4** until T4 capacity is no longer sufficient; migrate later to **Mac mini M5P 64G** or **Mac Studio M2U 192G** for `3B`/`7B` and `0.3+` capabilities.
  - Keep code archived in Git only (no redundant local backups); store only active datasets and useful checkpoints on Google Drive.

## Quick Entry Pointers

- **Package root**: `src/inkcat/` (pure Python 3.9+ stdlib CLI/contracts with lazy PyTorch imports in `kernels.py`, `model.py`, `trainer_t4.py`).
- **CLI entrypoint**: `inkcat` (alias `lingmao`) -> `inkcat.cli:main` (`doctor`, `plan`, `vision-plan`, `audit-data`, `agent-demo`).
- **Baseline verification**:
  - `python -m compileall -q src tests`
  - `ruff check .`
  - `pytest -q` (runs all pure-stdlib tests locally without PyTorch; `tests/test_t4_kernels_and_model_torch.py` runs in CI `torch-cpu-kernels` on real Linux CPU PyTorch)
- **Safety & honesty invariants**:
  - Never commit model weight binaries (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.bin`), private host paths, Drive IDs, or personal emails.
  - Never force-push or rewrite Git history without explicit user approval.
  - All offline audits, plans, verifiers, and demos must keep `quality_passed=false`.

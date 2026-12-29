# Agent Entry — Inkcat 0.2 (`train_a_model`)

Read [README.md](README.md), [ROADMAP.md](ROADMAP.md), and [docs/architecture-0.2.md](docs/architecture-0.2.md) before substantive work.

## Active Direction (`Inkcat 0.2` / `0.2.0-dev`)

- **v0.1 Frozen Archive**: `灵猫墨韵 0.1 (Inkcat 0.1)` (126M Classical Chinese Stage R5 step `18,312`) is released at tag `inkcat-v0.1` and archived in full on branch `archive/v0.1`. Do not overwrite or rewrite `archive/v0.1` or `inkcat-v0.1`.
- **0.2 Scope**: Build a clean, modular foundation supporting **multilingual + Classical Chinese**, **vision (`识图`)**, **tool calling (`工具调用`)**, **explicit reasoning (`推理`)**, and **multi-turn agent (`agent`)** capabilities.
- **Compute Policy**: Target future heavy training on Apple Silicon unified-memory hardware (**Mac mini M5P 64G** / **Mac Studio M2U 192G**, `mlx` / `torch-mps`). Do **not** exhaust free Colab T4 quota prematurely.

## Quick Entry Pointers

- **Package root**: `src/inkcat/` (pure Python 3.9+ stdlib core, zero mandatory external dependencies; optional `[mlx]`, `[torch]`, `[vision]`, `[dev]` extras in `pyproject.toml`).
- **CLI entrypoint**: `inkcat` (alias `lingmao`) -> `inkcat.cli:main` (`doctor`, `plan`, `vision-plan`, `audit-data`, `agent-demo`).
- **Baseline verification**:
  - `python -m compileall -q src tests`
  - `ruff check .`
  - `pytest -q`
  - Isolated zero-dep install: `pip install --no-deps -e .` + `inkcat doctor --json` + `inkcat agent-demo --json`
- **Safety & honesty invariants**:
  - Never commit model weight binaries (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.bin`), private host paths, Drive IDs, or personal emails.
  - Never force-push or rewrite Git history without explicit user approval.
  - All offline audits, plans, verifiers, and demos must keep `quality_passed=false` and never claim end-to-end model quality from unit tests alone.

## Skill Routing

- Additional curated skills live under `.agents/SKILLS.md`. Load only the Skill matching the current task.

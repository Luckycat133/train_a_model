# Agent entry

Read `README.md`, `EXPERIMENT_REPORT.md`, and `.agents/SKILLS.md` before substantive work. This repository (`Lingmao Moyun` / `train_a_model`) is in **Experimental — Preparing for Archive** status; focus on reproducible engineering evidence and safe closeout rather than starting unbounded pretraining. Preserve existing work, keep changes scoped, and run focused checks proportional to the change.

## Quick Entry Pointers

- **CLI entrypoint**: `src/run.py` (`python -m src.run --help`; smoke path `--quick --no_cuda` writes to `quick_runs/` using `examples/quick_train.jsonl`; explicit checkpoint continuation should prefer `--resume_from` over `--resume`).
- **Configuration defaults** live in `src/config/_defaults.py`. Normal imports use `src/config/__init__.py`. Direct loads of the legacy `src/config.py` retain their own gradient-checkpointing and compile settings. Verify both entry points when changing shared defaults.
- **Lightweight verification (CI baseline)**: `python -m compileall -q src tests scripts`, `python -m ruff check .`, and `pytest -q tests/test_cli_contract.py tests/test_merge_balanced.py tests/test_merge_invalid_input.py tests/test_merge_output_identity.py` (see `.github/workflows/ci.yml`; legacy `test/` suite was consolidated into `tests/`).
- **Evidence & weight boundaries**: never commit new `.pt`/`.pth`/`.ckpt` weights, never rewrite Git history or force-push without explicit approval, and never infer model quality from smoke runs or source compilation (see `model_weights/README.md` and `CHANGELOG.md`).

## Skill Routing

- Training code, tokenizer/evaluation contracts, and engineering review: [train-a-model-development](.agents/skills/train-a-model-development/SKILL.md).
- Default experiment reproduction, checkpoint provenance, report, and archive closeout: `.agents/skills/lingmao-experiment-closeout/SKILL.md`
- Additional curated skills (`pytorch-patterns`, `managing-python-dependencies`, `github-actions`): see `.agents/SKILLS.md`. Load only the Skill matching the current task.
